#!/usr/bin/env python3
"""sched_cpsat.py — Stage B of C-019: CP-SAT RCPSP over fixed emitted DAGs.

Pure consumer of committed candidate JSONs + problem JSONs; no execution,
no timing of real code (load-guard safe; solve-time compute only).

Model (OR-Tools CP-SAT, pinned: ortools==9.15.6755):
- Moldable per-op thread quotas from the Stage A curves (diag_parallel):
  each op i gets optional fixed-size intervals, one per quota q in Q_i,
  sharing one start var; duration(i,q) = time_i(q) is a build-time
  constant; exactly one (i,q) interval is present. Ops with s_i<=1
  (thread-flat) are restricted to q=1.
- AddCumulative rows for THREADS (capacity P=16) and LIVE BYTES
  (capacity = cap arg, or unbounded => report peak). A produced value j
  is held in memory over [end(producer j), max end over consumers)
  (final outputs until makespan); input tensors are always-resident
  baseline (they dominate peak on this corpus, diag_parallel Stage A).
- Objective: minimize makespan C.

Sanity checks (run first, must hold before any number is trusted):
  S1: with all quotas forced to 16, makespan == serial-16 (each op
      consumes all threads => total serialization).
  S2: CP-SAT makespan >= Stage A LB(16) and <= Stage A greedy estimate.
  S3: with quotas forced to 1, makespan == serial-1 (W1).

Fusible-vs-overlappable tail decomposition (pre-recorded trap 3): the
weak-scaling ops are classified as
  lincomb-final        (value is a program output: fusible into the
                        producer's accumulation epilogue)
  lincomb-intermediate (fusible as operand pre-scale of its consumer)
  permute              (fusible into consumer layout)
  contraction          (gemm/reduce/mul — overlappable only)
Reported as shares of serial-16 wall; only the contraction share needs
an executor to fix, the rest is the FUSION rival hypothesis's target.

Usage:
  sched_cpsat.py <problem.json> <candidate.json> [O V]
      [--curve ramp|frontier] [--timelimit SEC] [--memcap serial|none]
      [--json]
"""

import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ortools.sat.python import cp_model  # noqa: E402

import wallmodel  # noqa: E402
from diag_parallel import (P, curve_time, kstar, load, out_elems,  # noqa: E402
                           step_flops, step_wall, tensor_bytes)

QUOTAS = [1, 2, 4, 8, 12, 16]
SCALE = 1_000_000   # seconds -> microseconds (CP-SAT is integer)


def static_levels(n, deps):
    """Level assignment: longest-chain depth over the dependency DAG.
    Level-0 ops depend on nothing; level of i = 1 + max level of deps.
    This is the BSP layering the Stage C encoding uses (levels are
    choice-independent: all candidate covers of an item reference strict
    sub-blocks, so item-DAG depth is a static upper bound)."""
    lvl = [0] * n
    for i in range(n):
        lvl[i] = 1 + max((lvl[d] for d in deps[i]), default=-1)
    return lvl, max(lvl) + 1 if n else 0


def solve_bsp(n, deps, succ, out_b, t1, s16, kst, curve, timelimit_s):
    """Exact BSP-optimal makespan: ops are confined to their level window
    (start >= prefix(ell), end <= prefix(ell+1)); levels execute
    sequentially. Measures the BSP restriction cost vs unrestricted
    CP-SAT. Same quota/cumulative machinery as solve_rcpsp."""
    lvl, L = static_levels(n, deps)
    dur = {}
    Q = []
    for i in range(n):
        qi = [1] if kst[i] == 1 else QUOTAS
        Q.append(qi)
        for q in qi:
            dur[(i, q)] = max(1, int(round(
                curve_time(t1[i], s16[i], q, curve) * SCALE)))
    horizon = sum(max(dur[(i, q)] for q in Q[i]) for i in range(n))

    model = cp_model.CpModel()
    prefix = [model.new_int_var(0, horizon, f"D{l}") for l in range(L)]
    D = [model.new_int_var(0, horizon, f"Dd{l}") for l in range(L)]
    for l in range(L):
        model.add(prefix[l] == sum(D[:l]))
    start = [model.new_int_var(0, horizon, f"s{i}") for i in range(n)]
    endv = [model.new_int_var(0, horizon, f"e{i}") for i in range(n)]
    tivs, tdem = [], []
    for i in range(n):
        pres_i = []
        for q in Q[i]:
            x = model.new_bool_var(f"x_{i}_{q}")
            iv = model.new_optional_interval_var(
                start[i], dur[(i, q)], start[i] + dur[(i, q)], x,
                f"iv_{i}_{q}")
            pres_i.append(x)
            tivs.append(iv)
            tdem.append(q)
        model.add_exactly_one(pres_i)
        model.add(endv[i] == start[i] +
                  sum(x * dur[(i, q)] for x, q in
                      zip(pres_i, Q[i])))
        # confine to level window
        model.add(start[i] >= prefix[lvl[i]])
        model.add(endv[i] <= prefix[lvl[i]] + D[lvl[i]])
    C = model.new_int_var(0, horizon, "C")
    model.add_max_equality(C, endv)
    model.minimize(C)
    model.add_cumulative(tivs, tdem, P)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timelimit_s
    solver.parameters.num_workers = 4
    st = solver.solve(model)
    res = {"status": str(st)}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        res["makespan_s"] = solver.value(C) / SCALE
        res["bound"] = solver.best_objective_bound / SCALE
    return res


def parse_dag(problem, cand, ext):
    steps = cand["values"]
    n = len(steps)
    deps = [set() for _ in range(n)]
    users = defaultdict(list)
    out_b = [0] * n
    tb = tensor_bytes(problem, ext)
    for i, s in enumerate(steps):
        key = "Einsum" if "Einsum" in s else "LinComb"
        _, elems = step_flops(s, ext)
        out_b[i] = 8 * elems
        for a in s[key]["args"]:
            if "Value" in a:
                deps[i].add(a["Value"])
                users[a["Value"]].append(i)
    deps = [sorted(d) for d in deps]
    succ = [sorted(users[i]) for i in range(n)]
    outputs = set(cand.get("outputs", []))
    return steps, n, deps, succ, out_b, tb, outputs


def solve_rcpsp(n, deps, succ, out_b, t1, s16, kst, curve,
                quotas_override, mem_cap_bytes, timelimit_s,
                threads_cap=P):
    """Returns dict(status, makespan_s, peak_mem_bytes, start, end, quota).
    quotas_override: None (moldable from curve) or int q forced for all
    ops (S1/S3 sanity). threads_cap: thread capacity (P normally; 1 for
    the S3 serialization check)."""
    dur = {}   # (i, q) -> int microsec
    Q = []
    for i in range(n):
        if quotas_override is not None:
            qi = [quotas_override]
        elif kst[i] == 1:
            qi = [1]
        else:
            qi = QUOTAS
        Q.append(qi)
        for q in qi:
            dur[(i, q)] = max(1, int(round(
                curve_time(t1[i], s16[i], q, curve) * SCALE)))
    horizon = sum(max(dur[(i, q)] for q in Q[i]) for i in range(n))

    model = cp_model.CpModel()
    start = [model.new_int_var(0, horizon, f"s{i}") for i in range(n)]
    endv = [model.new_int_var(0, horizon, f"e{i}") for i in range(n)]
    present = {}
    tivs = []
    tdem = []
    for i in range(n):
        pres_i = []
        for q in Q[i]:
            x = model.new_bool_var(f"x_{i}_{q}")
            iv = model.new_optional_interval_var(
                start[i], dur[(i, q)], start[i] + dur[(i, q)], x,
                f"iv_{i}_{q}")
            present[(i, q)] = x
            pres_i.append(x)
            tivs.append(iv)
            tdem.append(q)
        model.add_exactly_one(pres_i)
        model.add(endv[i] == start[i] +
                  sum(present[(i, q)] * dur[(i, q)] for q in Q[i]))
    for i in range(n):
        for d in deps[i]:
            model.add(endv[d] <= start[i])

    C = model.new_int_var(0, horizon, "C")
    model.add_max_equality(C, endv)
    model.minimize(C)

    model.add_cumulative(tivs, tdem, threads_cap)

    # memory cumulative (optional cap)
    mivs = []
    mdem = []
    if mem_cap_bytes is not None:
        for j in range(n):
            if out_b[j] == 0:
                continue
            cons = [endv[c] for c in succ[j]] or [C]
            death = model.new_int_var(0, horizon, f"death{j}")
            model.add_max_equality(death, cons)
            msize = model.new_int_var(0, horizon, f"msize{j}")
            model.add(msize == death - endv[j])
            miv = model.new_interval_var(endv[j], msize, death,
                                         f"m{j}")
            mivs.append(miv)
            mdem.append(out_b[j])
        model.add_cumulative(mivs, mdem, mem_cap_bytes)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timelimit_s
    solver.parameters.num_workers = 4
    st = solver.solve(model)
    res = {"status": str(st), "status_enum": int(st)}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        stt = [solver.value(v) for v in start]
        en = [solver.value(v) for v in endv]
        quota = [0] * n
        for i in range(n):
            for q in Q[i]:
                if solver.value(present[(i, q)]):
                    quota[i] = q
        res.update({"makespan_s": solver.value(C) / SCALE,
                    "start": stt, "end": en, "quota": quota,
                    "objective": solver.objective_value / SCALE,
                    "bound": solver.best_objective_bound / SCALE})
        # peak memory from the solution (event sweep, incl. resident)
        events = []
        for j in range(n):
            if out_b[j] == 0:
                continue
            cons = [en[c] for c in succ[j]]
            death = max(cons) if cons else solver.value(C)
            events.append((en[j], 1, out_b[j]))
            events.append((death, 2, -out_b[j]))
        resident = 0  # computed by caller; peak reported as intermediate
        events.sort()
        cur = 0
        peak = 0
        for _, _, d in events:
            cur += d
            peak = max(peak, cur)
        res["peak_mem_intermediate_bytes"] = peak
    return res


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a.split("=")[0][2:]: (a.split("=")[1] if "=" in a else True)
             for a in sys.argv[1:] if a.startswith("--")}
    prob_path, cand_path = args[0], args[1]
    O, V = (int(x) for x in args[2:4]) if len(args) > 2 else (16, 64)
    curve = flags.get("curve", "ramp")
    timelimit = float(flags.get("timelimit", 30))
    memcap_mode = flags.get("memcap", "serial")

    problem, cand = load(prob_path), load(cand_path)
    ext = {0: O, 1: V}
    steps, n, deps, succ, out_b, tb, outputs = parse_dag(problem, cand, ext)
    resident = sum(tb.values())

    wallmodel.set_layout_mode("clean_assumed")
    rates1 = wallmodel.Rates(1)
    rates16 = wallmodel.Rates(16)
    t1 = [0.0] * n
    t16 = [0.0] * n
    tags = [""] * n
    for i, s in enumerate(steps):
        t1[i], t16[i], tags[i] = step_wall(s, ext, rates1, rates16)
    s16 = [t1[i] / t16[i] if t16[i] > 0 else 1.0 for i in range(n)]
    kst = [kstar(s16[i]) for i in range(n)]

    W1 = sum(t1)
    W16 = sum(t16)
    mem_cap = {"serial": _serial_peak(n, deps, out_b, resident),
               "none": None}[memcap_mode]

    # ---- sanity checks
    s1 = solve_rcpsp(n, deps, succ, out_b, t1, s16, kst, curve, 16, None,
                     min(timelimit, 10))
    s3 = solve_rcpsp(n, deps, succ, out_b, t1, s16, kst, curve, 1, None,
                     min(timelimit, 10), threads_cap=1)
    tol = n * 1.5 / SCALE + 1e-9   # per-op microsec rounding
    checks = {"S1_q16_cap16_eq_serial16": abs(s1["makespan_s"] - W16)
              < tol,
              "S3_q1_cap1_eq_serial1": abs(s3["makespan_s"] - W1) < tol}

    # ---- main solve
    res = solve_rcpsp(n, deps, succ, out_b, t1, s16, kst, curve, None,
                      mem_cap, timelimit)
    M = res.get("makespan_s")
    LB = _lb(n, deps, t1, s16, kst, curve)
    # S2: LB <= M <= Stage A greedy (both policies, min)
    from diag_parallel import schedule as _greedy
    greedy_min = min(_greedy(n, deps, succ, t1, s16, kst, curve, pol)[0]
                     for pol in ("equal", "cpfill"))
    if M is not None:
        checks["S2_LB_le_M_le_greedy"] = (LB - tol <= M <=
                                          greedy_min + tol)
    win = W16 / M if M else 0.0
    # BSP restriction cost: exact BSP-optimal makespan on the same DAG
    bsp = solve_bsp(n, deps, succ, out_b, t1, s16, kst, curve,
                    min(timelimit, 60))
    M_bsp = bsp.get("makespan_s")
    rec = {"problem": os.path.basename(prob_path),
           "candidate": os.path.basename(cand_path),
           "curve": curve, "memcap": memcap_mode,
           "n_ops": n, "serial1_s": W1, "serial16_s": W16,
           "LB16_s": LB, "cpsat_makespan_s": M,
           "cpsat_bound_s": res.get("bound"),
           "cpsat_status": res["status"],
           "overlap_win_vs_serial16": win,
           "bsp_makespan_s": M_bsp,
           "bsp_win_vs_serial16": W16 / M_bsp if M_bsp else 0.0,
           "bsp_status": bsp["status"],
           "greedy_min_s": greedy_min,
           "checks": checks,
           "peak_mem_intermediate_mb":
               res.get("peak_mem_intermediate_bytes", 0) / 2**20,
           "resident_mb": resident / 2**20,
           "tail": _tail_decomp(n, tags, outputs, succ, t16)}

    print(f"[{rec['problem']} / {rec['candidate']} / {curve}]")
    print(f"  ops {n}; serial1 {W1:.4f}s; serial16 {W16:.4f}s")
    print(f"  sanity S1 (q16/cap16==serial16): "
          f"{checks['S1_q16_cap16_eq_serial16']}  "
          f"S3 (q1/cap1==serial1): {checks['S3_q1_cap1_eq_serial1']}  "
          f"S2 (LB<=M<=greedy): {checks.get('S2_LB_le_M_le_greedy')}")
    print(f"  CP-SAT status {res['status']}, makespan "
          f"{M if M is not None else float('nan'):.4f}s "
          f"(bound {res.get('bound', 0):.4f}s), LB {LB:.4f}s")
    print(f"  overlap win vs serial-16: {win:.3f}x")
    print(f"  BSP makespan {M_bsp if M_bsp is not None else float('nan'):.4f}s"
          f" (win {W16/M_bsp:.3f}x, status {bsp['status']})" if M_bsp else
          f"  BSP: {bsp['status']}")
    print(f"  peak intermediate mem {rec['peak_mem_intermediate_mb']:.1f} MB"
          f" (+ resident {resident/2**20:.1f} MB)")
    t = rec["tail"]
    tot = sum(t.values()) or 1.0
    print(f"  weak-tail decomposition of serial-16 wall "
          f"(total {tot:.4f}s = 100%):")
    for k_, v_ in sorted(t.items(), key=lambda kv: -kv[1]):
        print(f"    {k_:24s} {v_:8.4f}s {v_/tot*100:5.1f}%")
    if "--json" in sys.argv:
        print(json.dumps(rec))


def _serial_peak(n, deps, out_b, resident):
    last_use = {}
    for i in range(n):
        for d in deps[i]:
            last_use[d] = i
    peak = resident
    for i in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if j <= i and last_use.get(j, -1) >= i)
        peak = max(peak, cur)
    return peak - resident


def _lb(n, deps, t1, s16, kst, curve):
    best_t = [curve_time(t1[i], s16[i], kst[i], curve) for i in range(n)]
    cpb = [0.0] * n
    for i in range(n):
        cpb[i] = best_t[i] + max((cpb[d] for d in deps[i]), default=0.0)
    return max(max(cpb), sum(t1) / P)


def _tail_decomp(n, tags, outputs, succ, t16):
    """Weak-tail decomposition (serial-16 wall shares)."""
    tail = defaultdict(float)
    for i in range(n):
        base = tags[i].split("(")[0]
        if base == "lincomb":
            if i in outputs:
                tail["lincomb-final(fusible)"] += t16[i]
            else:
                tail["lincomb-intermediate(fusible)"] += t16[i]
        elif base == "permute":
            tail["permute(fusible-layout)"] += t16[i]
        elif base == "identity":
            tail["identity"] += t16[i]
        else:
            tail["contraction(overlap-only)"] += t16[i]
    return dict(tail)


if __name__ == "__main__":
    main()
