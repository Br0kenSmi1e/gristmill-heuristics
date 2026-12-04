#!/usr/bin/env python3
"""peakpos.py — C-022: serial peak memory as a position-encoded ILP
currency (HiGHS via scipy.optimize.milp; no CP-SAT).

Phase 1 (this file): FIXED emitted DAG, order free.
  - ops = emitted steps; positions 0..n-1; s_{i,l} binaries
    (assignment polytope, TU); precedence p_j >= p_i + 1 with
    p_i = sum_l l*s_{i,l} (no big-M: every op is present).
  - liveness via partial sums (design rule (c), exact 3-inequality
    AND/OR linearization, no aux vars, no big-M):
      born_{k,t}  = sum_{l<=t} s_{prod(k),l}          (expression)
      nd_{c,t}    = sum_{l>=t} s_{c,l}                (expression:
                                                     consumer c not
                                                     done BEFORE t —
                                                     the value is still
                                                     needed AT t)
      alive_{k,t} <= born_{k,t}
      alive_{k,t} <= sum_{c in consumers(k)} nd_{c,t}
      alive_{k,t} >= born_{k,t} + nd_{c,t} - 1   for each consumer c
    Exact given binary s: born=1 & some nd=1 forces alive=1; born=0 or
    all nd=0 forces alive=0. alive is continuous in [0,1].
    Output values (no consumers): alive = born (sound; R3(a) counts
    them too). The diag_parallel convention EXCLUDES outputs — the
    gate-1 reproduction runs with include_outputs=False.
  - peak rows (design rule (d)): peak >= resident + sum_k b_k
    alive_{k,t} for every position t; objective min peak (reported
    peak is then a safe UPPER bound of the true min-peak only in the
    fractional case; with binary s and exact alive it IS the true
    min-peak over serial orders).

Gates (CLASSES.md C-022):
  G1: pinned to the emitted order (s_{i,i} = 1), the ILP's peak must
      EQUAL diag_parallel's serial peak of the same candidate, and the
      direct post-pass liveness computation, on every candidate.
  G2: free-order min-peak vs emitted-order peak vs R3(a) order-free UB
      (proto.live_ub_candidate + resident) — the three-way comparison.

Usage:
  peakpos.py <problem.json> <candidate.json> [O V]   (one candidate)
  peakpos.py --sweep [O V]   (battery out/ + gristmill baselines)
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
from diag_parallel import out_elems, tensor_bytes  # noqa: E402


def dag_from_candidate(problem, cand, ext):
    """(n, deps, succ, out_b, resident, is_output) of an emitted
    candidate. deps[i] = sorted producer step indices; out_b in bytes;
    resident = sum of input-tensor bytes (always resident, the
    diag_parallel serial convention)."""
    steps = cand["values"]
    n = len(steps)
    deps = [set() for _ in range(n)]
    succ = [[] for _ in range(n)]
    out_b = [0] * n
    tb = tensor_bytes(problem, ext)
    for i, s in enumerate(steps):
        key = "Einsum" if "Einsum" in s else "LinComb"
        code = s[key]["code"]
        out_b[i] = 8 * out_elems(code["output"], code["domains"], ext)
        for a in s[key]["args"]:
            if "Value" in a:
                deps[i].add(a["Value"])
                succ[a["Value"]].append(i)
    deps = [sorted(d) for d in deps]
    is_output = [not succ[i] for i in range(n)]
    return n, deps, succ, out_b, sum(tb.values()), is_output


def serial_peak_direct(order, out_b, succ, resident,
                       include_outputs=False):
    """Exact serial peak under a given execution order (list of step
    indices), diag_parallel convention: at step i (the pos-th executed),
    live = values produced at positions <= pos whose last use is at
    position >= pos; plus resident. Outputs counted only if
    include_outputs."""
    pos_of = {v: p for p, v in enumerate(order)}
    n = len(order)
    last_use = {}
    for j in range(n):
        if succ[j]:
            last_use[j] = max(pos_of[c] for c in succ[j])
        elif include_outputs:
            last_use[j] = n - 1   # live to the end
    peak = resident
    for p in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if pos_of[j] <= p
                             and last_use.get(j, -1) >= p)
        peak = max(peak, cur)
    return peak


def position_peak_ilp(n, deps, succ, out_b, resident, is_output,
                      pinned=None, include_outputs=True,
                      time_limit=120, cap=None):
    """The position-encoded min-peak ILP over the fixed DAG.
    pinned: optional list pos_of[i] fixing s_{i,pos}=1 (encoding
    gate: must reproduce the pinned order's direct peak EXACTLY).
    Returns dict(peak, order, status, nvars, ncons, direct_pinned)."""
    L = n
    # topological position windows: lo[i] = longest chain of
    # predecessors, hi[i] = n-1 - longest chain of successors. Ops can
    # only take positions inside [lo, hi] — a large cut in binaries.
    lo = [0] * n
    for i in range(n):
        lo[i] = 1 + max((lo[d] for d in deps[i]), default=-1)
    hi = [n - 1] * n
    for i in range(n - 1, -1, -1):
        hi[i] = min(hi[i], min((hi[c] for c in succ[i]), default=n) - 1)
    pos_i = {i: range(lo[i], hi[i] + 1) for i in range(n)}
    # var layout: s[i,l] binaries over the window (indexed via sidx);
    # alive[j,t] continuous over the window span of interest; peak last.
    sidx = {}
    k = 0
    for i in range(n):
        for l in pos_i[i]:
            sidx[(i, l)] = k
            k += 1
    ns = k
    aidx = {}
    for j in range(n):
        # alive_{j,t} relevant for t in [lo[j], hi_last_consumer]
        t0 = lo[j]
        t1 = max([hi[c] for c in succ[j]] + [hi[j] if is_output[j]
                                             else lo[j]])
        for t in range(t0, min(t1, n - 1) + 1):
            aidx[(j, t)] = k
            k += 1
    na = k - ns
    aidx_of = defaultdict(list)
    for jt in aidx:
        aidx_of[jt[0]].append(jt)
    PEAK = k
    nvar = PEAK + 1

    tri_r = []
    tri_c = []
    tri_v = []
    lb = []
    ub = []

    def add(coefs, lo_, hi_):
        r = len(lb)
        for j, v in coefs:
            tri_r.append(r)
            tri_c.append(j)
            tri_v.append(v)
        lb.append(-np.inf if lo_ is None else lo_)
        ub.append(np.inf if hi_ is None else hi_)

    def born_le(j, t):
        return [(sidx[(j, l)], 1.0) for l in pos_i[j] if l <= t]

    def nd_ge(c, t):
        return [(sidx[(c, l)], 1.0) for l in pos_i[c] if l >= t]

    # (a) assignment rows
    for i in range(n):
        add([(sidx[(i, l)], 1.0) for l in pos_i[i]], 1.0, 1.0)
    for l in range(L):
        add([(sidx[(i, l)], 1.0) for i in range(n) if (i, l) in sidx],
            0.0, 1.0)
    # (b) precedence: sum_l l s_i >= sum_l l s_d + 1
    for i in range(n):
        for d in deps[i]:
            co = [(sidx[(i, l)], float(l)) for l in pos_i[i]]
            co += [(sidx[(d, l)], -float(l)) for l in pos_i[d]]
            add(co, 1.0, None)
    # (c) liveness
    for j in range(n):
        cons = succ[j]
        if is_output[j] and not include_outputs:
            continue   # diag_parallel serial convention: outputs excluded
        for (jj, t) in aidx_of[j]:
            a = aidx[(j, t)]
            born = born_le(j, t)
            if is_output[j]:
                # alive == born (live to the end once produced)
                add(born + [(a, -1.0)], 0.0, 0.0)
                continue
            # alive <= born
            add([(a, 1.0)] + [(v, -1.0) for v, _c in born], None, 0.0)
            # alive <= sum_c nd_{c,t}, nd_{c,t} = sum_{l>=t} s_{c,l}
            co = [(a, 1.0)]
            for c in cons:
                co += [(v, -1.0) for v, _c in nd_ge(c, t)]
            add(co, None, 0.0)
            # alive >= born + nd_{c,t} - 1 per consumer
            for c in cons:
                co = [(a, 1.0)]
                co += [(v, -1.0) for v, _c in born]
                co += [(v, -1.0) for v, _c in nd_ge(c, t)]
                add(co, -1.0, None)
    # (d) peak rows
    for t in range(L):
        co = [(PEAK, 1.0)]
        for j in range(n):
            if is_output[j] and not include_outputs:
                continue
            if (j, t) in aidx:
                co.append((aidx[(j, t)], -float(out_b[j])))
        add(co, float(resident), None)
    A = coo_matrix((tri_v, (tri_r, tri_c)),
                   shape=(len(lb), nvar)).tocsr()
    cobj = np.zeros(nvar)
    if cap is None:
        cobj[PEAK] = 1.0
    integrality = np.concatenate([np.ones(ns), np.zeros(na + 1)])
    lob = np.zeros(nvar)
    upb = np.ones(nvar)
    upb[PEAK] = cap if cap is not None else np.inf
    # feasibility mode: peak <= cap, no objective
    if pinned is not None:
        for i, p in enumerate(pinned):
            lob[sidx[(i, p)]] = 1.0   # fixes the op via assignment rows
    res = milp(c=cobj, constraints=LinearConstraint(A, np.array(lb),
                                                    np.array(ub)),
               integrality=integrality, bounds=Bounds(lob, upb),
               options={"time_limit": time_limit})
    out = {"status": res.status, "nvars": nvar, "ncons": A.shape[0],
           "mip_gap": getattr(res, "mip_gap", None)}
    if res.x is None:
        out["peak"] = None
        return out
    out["peak"] = float(res.x[PEAK])
    pos_of = {}
    for i in range(n):
        pos_of[i] = sum(l * res.x[sidx[(i, l)]] for l in pos_i[i])
    order = sorted(range(n), key=lambda i: pos_of[i])
    out["order"] = order
    return out


def report(prob_path, cand_path, ext, time_limit=120):
    problem = json.load(open(prob_path))
    cand = json.load(open(cand_path))
    n, deps, succ, out_b, resident, is_output = \
        dag_from_candidate(problem, cand, ext)
    order = list(range(n))
    # post-pass exact, both conventions
    pk_emit = serial_peak_direct(order, out_b, succ, resident,
                                 include_outputs=False)
    pk_emit_out = serial_peak_direct(order, out_b, succ, resident,
                                     include_outputs=True)
    # G1: pinned ILP == direct (both conventions)
    pin = position_peak_ilp(n, deps, succ, out_b, resident, is_output,
                            pinned=order, include_outputs=False)
    pin_out = position_peak_ilp(n, deps, succ, out_b, resident,
                                is_output, pinned=order,
                                include_outputs=True)
    # R3(a) order-free UB (includes outputs) + resident
    r3a = proto.live_ub_candidate(cand, ext) + resident
    # G2: free-order min peak (outputs included — the sound currency);
    # if HiGHS finds no incumbent within the limit, fall back to cap
    # probes (feasibility at factor x emitted): an INFEASIBLE proof at
    # factor f certifies min-peak > f x emitted (sound lower bound);
    # a FEASIBLE probe hands an incumbent order (upper bound).
    free = position_peak_ilp(n, deps, succ, out_b, resident, is_output,
                             include_outputs=True,
                             time_limit=time_limit)
    probes = []
    if free["peak"] is None:
        for factor in (0.99, 0.95, 0.85):
            pr = position_peak_ilp(n, deps, succ, out_b, resident,
                                   is_output, include_outputs=True,
                                   time_limit=time_limit,
                                   cap=pk_emit_out * factor)
            probes.append({"cap_factor": factor,
                           "status": pr["status"],
                           "peak": pr["peak"],
                           "order": pr.get("order")})
            if pr["status"] == 2:
                break   # infeasible: lower bound certified, stop
    rec = {
        "problem": os.path.basename(prob_path),
        "candidate": os.path.basename(cand_path),
        "steps": n,
        "resident_bytes": resident,
        "peak_emitted_direct": pk_emit,
        "peak_emitted_direct_out": pk_emit_out,
        "peak_emitted_pinned_ilp": pin["peak"],
        "peak_emitted_pinned_ilp_out": pin_out["peak"],
        "g1_pass": (pin["peak"] == pk_emit
                    and pin_out["peak"] == pk_emit_out),
        "r3a_ub_bytes": r3a,
        "peak_min_ilp": free["peak"],
        "peak_min_status": free["status"],
        "ilp_nvars": free["nvars"], "ilp_ncons": free["ncons"],
    }
    if free["peak"] is not None:
        rec["minpeak_order"] = free["order"]
        rec["peak_min_direct_check"] = serial_peak_direct(
            free["order"], out_b, succ, resident, include_outputs=True)
        rec["r3a_over_min"] = r3a / free["peak"]
        rec["emitted_over_min"] = pk_emit_out / free["peak"]
    if probes:
        rec["cap_probes"] = [{k: v for k, v in p.items()
                              if k != "order"} for p in probes]
        feas = [p for p in probes if p["peak"] is not None]
        if feas:
            best = min(p["peak"] for p in feas)
            rec["peak_probe_best"] = best
            best_order = next(p["order"] for p in feas
                              if p["peak"] == best)
            rec["peak_probe_best_direct_check"] = serial_peak_direct(
                best_order, out_b, succ, resident, include_outputs=True)
            rec["minpeak_order"] = best_order
        infeas = [p for p in probes if p["status"] == 2]
        if infeas:
            rec["peak_min_lower_bound"] = pk_emit_out * \
                infeas[-1]["cap_factor"]
    return rec


def main():
    if sys.argv[1] == "--sweep":
        ext = {0: int(sys.argv[2]), 1: int(sys.argv[3])} \
            if len(sys.argv) > 3 else {0: 16, 1: 64}
        recs = []
        for p in ["mp3", "ccd", "ccsd", "adc2"]:
            prob = f"{ROOT}/benches/chemistry/{p}.json"
            for cand, tag in [
                    (f"{HERE}/out/{p}_global_sym.json", "ours_sym"),
                    (f"{HERE}/out/{p}_global.json", "ours_nosym"),
                    (f"{ROOT}/benches/candidates/{p}_gristmill.json",
                     "gristmill")]:
                if not os.path.exists(cand):
                    continue
                rec = report(prob, cand, ext)
                rec["tag"] = tag
                recs.append(rec)
                print(f"{p:5s} {tag:12s} n={rec['steps']:4d} "
                      f"G1={'OK' if rec['g1_pass'] else 'FAIL'} "
                      f"emit={rec['peak_emitted_direct_out']/2**20:8.2f}MB "
                      f"min={rec['peak_min_ilp']/2**20 if rec['peak_min_ilp'] else -1:8.2f}MB "
                      f"r3a={rec['r3a_ub_bytes']/2**20:8.2f}MB "
                      f"r3a/min={rec.get('r3a_over_min', 0):.3f} "
                      f"emit/min={rec.get('emitted_over_min', 0):.3f} "
                      f"[{rec['ilp_nvars']}v {rec['ilp_ncons']}c]")
        line = json.dumps({"kind": "c022_phase1", "ext": ext,
                           "results": recs})
        import time
        path = os.path.join(HERE, "trials",
                            time.strftime("%Y%m%d-%H%M%S") + ".jsonl")
        with open(path, "a") as fh:
            fh.write(line + "\n")
        print("logged to", path)
        bad = [r["candidate"] for r in recs if not r["g1_pass"]]
        def _neq(a, b):
            return abs(a - b) > max(1.0, 1e-6 * abs(b))
        bad += [r["candidate"] for r in recs
                if r.get("peak_min_direct_check") is not None
                and _neq(r["peak_min_direct_check"], r["peak_min_ilp"])]
        print("G1 FAILURES:" if bad else "G1 all pass",
              ", ".join(bad) if bad else "")
        sys.exit(1 if bad else 0)
    else:
        prob_path, cand_path = sys.argv[1], sys.argv[2]
        ext = {0: int(sys.argv[3]), 1: int(sys.argv[4])} \
            if len(sys.argv) > 4 else {0: 16, 1: 64}
        rec = report(prob_path, cand_path, ext)
        print(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    main()
