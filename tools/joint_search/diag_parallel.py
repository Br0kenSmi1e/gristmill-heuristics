#!/usr/bin/env python3
"""diag_parallel.py — DAG-parallelism headroom of an emitted candidate.

Pure analysis of a committed candidate JSON + its problem JSON; no
execution, no timing (load-guard safe).

Stage A of C-019 (joint structure x scheduling): extends the original
Brent-bound analysis with per-op time curves time_i(k) derived from the
calibration rates (profiles/calibrate-v2.json via wallmodel.py).

Op model:
  t1_i   wall time priced with t=1 rates   (wallmodel, clean_assumed)
  t16_i  wall time priced with t=16 rates
  s_i    = t1_i / t16_i  per-op 16-thread speedup (class-driven:
           GEMM-class ~5.7-8.5x, slow-GEMM ~8.5x, streaming/permute/
           lincomb ~0.5-2.7x, reductions ~1.0x thread-flat)

Two time_i(k) curve variants bracket the unknown intermediate-thread
scaling (calibration only has t=1 and t=16 records):
  ramp     linear throughput ramp:  throughput(k) = 1 + (s-1)*(k-1)/15,
           so time_i(k) = t1_i / throughput(k)
  frontier perfect scaling to ceil(s) threads, flat beyond:
           time_i(k) = t1_i / min(k, max(1, ceil(s)))
Both agree at k=1 (t1) and, for ramp only, at k=16 (t16); frontier is
optimistic at low k and pessimistic at high k, ramp the reverse. Reality
is bracketed. k*_i = argmin_k time_i(k) (16 for s>1, 1 for s<=1).

Reports:
  FLOP section (original): W, CP, W/CP, Brent(16)/W, width, memory.
  WALL section (new):
    serial wall W1 (t1 rates, clean_assumed)
    class decomposition of W1 (GEMM-class vs streaming/permute/lincomb/
    reduce vs the k*=1 pinned tail)
    CP_best  critical path with per-op best times (makespan LB term)
    LB(16)   = max(CP_best, W1/16) — time-based makespan lower bound
    M_greedy(16) under both curves: event-driven moldable list schedule,
      critical-path-first, round-robin thread water-filling capped at
      k*_i per op; threads freed at op completion. Upper-bound estimate
      of achievable makespan without restructuring.
    parallel peak memory under the ramp-curve schedule.

Usage: diag_parallel.py <problem.json> <candidate.json> [O V] [--json]
"""

import heapq
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import wallmodel  # noqa: E402

P = 16


def load(p):
    with open(p) as f:
        return json.load(f)


def step_flops(step, ext):
    """truthmill convention (proto.step_cost); LinComb ~ (m-1)*out_elems."""
    if "Einsum" in step:
        code = step["Einsum"]["code"]
        labs = set(code["output"])
        for s in code["inputs"]:
            labs |= set(s)
        has_contr = len(code["output"]) < len(labs)
        p = 1
        for l in labs:
            p *= ext[code["domains"][str(l)]]
        return (len(code["inputs"]) - 1 + has_contr) * p, \
            out_elems(code["output"], code["domains"], ext)
    code = step["LinComb"]["code"]
    elems = out_elems(code["output"], code["domains"], ext)
    return (len(step["LinComb"]["args"]) - 1) * elems, elems


def out_elems(output, domains, ext):
    p = 1
    for l in output:
        p *= ext[domains[str(l)]]
    return p


def tensor_bytes(problem, ext):
    """Bytes per input tensor id, from the problem's reference usage."""
    sizes = defaultdict(int)
    for v in problem["reference"]["values"]:
        code = v.get("Einsum", v.get("LinComb"))["code"]
        for arg, inp in zip(
                (v.get("Einsum") or v.get("LinComb"))["args"],
                code["inputs"]):
            if "Tensor" in arg:
                e = 1
                for l in inp:
                    e *= ext[code["domains"][str(l)]]
                sizes[arg["Tensor"]] = max(sizes[arg["Tensor"]], e)
    return {t: 8 * e for t, e in sizes.items()}


# ------------------------------------------------ wall pricing / classes

def step_wall(step, ext, rates1, rates16):
    """Returns (t1, t16, tag). Tags: gemm, slow-ish GEMM reduce-prepass,
    reduce, reduce1, mul, permute, lincomb. Mirrors step_wall_sets'
    mode split (clean_assumed; multi-input einsums priced via DP tree)."""
    if "Einsum" in step:
        code = step["Einsum"]["code"]
        dom = {int(l): d for l, d in code["domains"].items()}
        inputs, output = code["inputs"], code["output"]
        t1 = wallmodel.einsum_wall(inputs, output, dom, ext, rates1,
                                   layout="clean_assumed")
        t16 = wallmodel.einsum_wall(inputs, output, dom, ext, rates16,
                                    layout="clean_assumed")
        if len(inputs) == 1:
            tag = "permute" if list(inputs[0]) != list(output) \
                else "identity"
        else:
            la, lb, out_set = set(inputs[0]), set(inputs[1]), set(output)
            k = len((la & lb) - out_set)
            m = len((la & out_set) - lb)
            n = len((lb & out_set) - la)
            if len(out_set) == 0 and k > 0:
                tag = "reduce"
            elif len(out_set) == 1 and k > 0:
                tag = "reduce1"
            elif m == 0 and n == 0:
                tag = "mul"
            else:
                tag = "gemm"
            if len(inputs) > 2:
                tag += f"({len(inputs)}in-tree)"
        return t1, t16, tag
    op = step["LinComb"]
    code = op["code"]
    dom = {int(l): d for l, d in code["domains"].items()}
    t1 = wallmodel.lincomb_wall(code["inputs"], code["output"], dom, ext,
                                rates1)
    t16 = wallmodel.lincomb_wall(code["inputs"], code["output"], dom, ext,
                                 rates16)
    return t1, t16, "lincomb"


def curve_time(t1, s, k, variant):
    if t1 == 0.0:
        return 0.0
    if variant == "ramp":
        return t1 / (1.0 + (s - 1.0) * (k - 1) / (P - 1))
    # frontier: perfect scaling up to s threads, flat beyond; both
    # curves are anchored at t1 (k=1) and t16 (k=P) and bracket the
    # unknown intermediate scaling (ramp <= frontier at all 1<k<P
    # whenever s<=P)
    return t1 / min(k, max(1.0, s))


def kstar(s):
    return P if s > 1.0 else 1


# ------------------------------------------------------ schedule engine

def schedule(n, deps, succ, t1, s, kst, variant, policy="equal"):
    """Event-driven moldable list schedule at P threads.
    Returns (makespan, start[], end[], alloc[]). Non-preemptive; quota
    fixed at op start. Two allocation policies:
      equal  round-robin thread water-filling over the ready pool
      cpfill critical-path-first order, each op gets min(avail, k*_i)
             fully before the next — protects the critical path, leaves
             leftovers to width ops
    Ops that get no threads wait for the next completion event."""
    # remaining critical-path length per op (per-op best time); deps are
    # backward refs in emitted programs, so a forward pass is exact
    cp_rem = [0.0] * n
    best_t = [curve_time(t1[i], s[i], kst[i], variant) for i in range(n)]
    for i in range(n):
        cp_rem[i] = best_t[i] + max((cp_rem[d] for d in deps[i]),
                                    default=0.0)

    ndeps = [len(d) for d in deps]
    ready = [i for i in range(n) if ndeps[i] == 0]
    start = [0.0] * n
    end = [0.0] * n
    alloc = [0] * n
    running = []   # heap of (end, i)
    used = 0
    tnow = 0.0
    remaining = n
    while remaining:
        ready.sort(key=lambda i: -cp_rem[i])
        alloc_r = {i: 0 for i in ready}
        avail = P - used
        if policy == "equal":
            progressed = True
            while avail > 0 and progressed:
                progressed = False
                for i in ready:
                    if alloc_r[i] < kst[i] and avail > 0:
                        alloc_r[i] += 1
                        avail -= 1
                        progressed = True
        else:  # cpfill
            for i in ready:
                if avail <= 0:
                    break
                a = min(kst[i], avail)
                alloc_r[i] = a
                avail -= a
        waiting = []
        for i in ready:
            if alloc_r[i] > 0:
                start[i] = tnow
                end[i] = tnow + curve_time(t1[i], s[i], alloc_r[i], variant)
                alloc[i] = alloc_r[i]
                used += alloc[i]
                heapq.heappush(running, (end[i], i))
                remaining -= 1
            else:
                waiting.append(i)
        ready = waiting
        if not running:
            break  # deadlock guard (should not happen)
        tnow = running[0][0]
        while running and running[0][0] <= tnow + 1e-12:
            _, i = heapq.heappop(running)
            used -= alloc[i]
            for su in succ[i]:
                ndeps[su] -= 1
                if ndeps[su] == 0:
                    ready.append(su)
    makespan = max(end) if n else 0.0
    return makespan, start, end, alloc


def main():
    prob_path, cand_path = sys.argv[1], sys.argv[2]
    O, V = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 3 else (16, 64)
    problem, cand = load(prob_path), load(cand_path)
    ext = {0: O, 1: V}
    steps = cand["values"]
    n = len(steps)

    flops = [0] * n
    out_b = [0] * n
    deps = [set() for _ in range(n)]
    users = defaultdict(list)
    in_b = [0] * n
    tb = tensor_bytes(problem, ext)
    for i, s in enumerate(steps):
        key = "Einsum" if "Einsum" in s else "LinComb"
        flops[i], elems = step_flops(s, ext)
        out_b[i] = 8 * elems
        for a in s[key]["args"]:
            if "Value" in a:
                deps[i].add(a["Value"])
                users[a["Value"]].append(i)
            else:
                in_b[i] += tb.get(a["Tensor"], 0)

    deps = [sorted(d) for d in deps]
    succ = [sorted(users[i]) for i in range(n)]

    W = sum(flops)
    cp = [0] * n
    for i in range(n):
        cp[i] = flops[i] + (max((cp[d] for d in deps[i]), default=0))
    CP = max(cp)
    brent = max(CP, W / P)

    # ---- wall pricing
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
    W16_serial = sum(t16)   # status quo: ops run serially, internally
                            # at 16 threads (today's executor)
    M = {}
    LBs = {}
    for curve in ("ramp", "frontier"):
        best_t = [curve_time(t1[i], s16[i], kst[i], curve)
                  for i in range(n)]
        cpb = [0.0] * n
        for i in range(n):
            cpb[i] = best_t[i] + max((cpb[d] for d in deps[i]),
                                     default=0.0)
        CP_best = max(cpb)
        LBs[curve] = (CP_best, max(CP_best, W1 / P))
        for pol in ("equal", "cpfill"):
            M[(curve, pol)] = schedule(n, deps, succ, t1, s16, kst,
                                       curve, pol)[0]
    M_best = min(M.values())
    M_worst = max(M.values())
    M_ramp, st_r, en_r, al_r = schedule(n, deps, succ, t1, s16, kst,
                                        "ramp", "equal")

    # class decomposition of serial time
    cls = defaultdict(float)
    cls16 = defaultdict(float)
    pinned = 0.0      # W1 in ops that cannot use >1 thread (s<=1)
    weak1 = 0.0       # W1 in ops with weak thread scaling (s<=3):
    weak16 = 0.0      #   lincomb/permute/mul territory — the tail
    for i in range(n):
        base = tags[i].split("(")[0]
        cls[base] += t1[i]
        cls16[base] += t16[i]
        if kst[i] == 1:
            pinned += t1[i]
        if s16[i] <= 3.0:
            weak1 += t1[i]
            weak16 += t16[i]

    # parallel peak memory under the ramp schedule
    die = [en_r[j] if not succ[j] else max(en_r[s] for s in succ[j])
           for j in range(n)]
    events = []
    for j in range(n):
        events.append((en_r[j], 1, out_b[j]))
        events.append((die[j], 2, -out_b[j]))
    for t_, b in tb.items():
        fu = min((st_r[i] for i in range(n) for a in
                  (steps[i].get("Einsum") or steps[i]["LinComb"])["args"]
                  if a.get("Tensor") == t_), default=None)
        if fu is not None:
            events.append((fu, 1, b))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    peak_par = 0
    for _, _, d in events:
        cur += d
        peak_par = max(peak_par, cur)

    # serial peak (emitted order)
    resident = sum(tb.values())
    last_use = {}
    for i in range(n):
        for d in deps[i]:
            last_use[d] = i
    peak_ser = resident
    for i in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if j <= i and last_use.get(j, -1) >= i)
        peak_ser = max(peak_ser, cur)

    rec = {"problem": os.path.basename(prob_path),
           "candidate": os.path.basename(cand_path),
           "steps": n,
           "W_gflop": W / 1e9, "CP_gflop": CP / 1e9,
           "W_over_CP": W / CP if CP else 0,
           "brent16_ratio": brent / W if W else 0,
           "serial_wall_t1_s": W1,
           "serial16_wall_s": W16_serial,
           "LB16_s": {c: {"CP_best_s": cpb, "LB_s": lb}
                      for c, (cpb, lb) in sorted(LBs.items())},
           "M_s": {f"{c}/{p}": v for (c, p), v in sorted(M.items())},
           "M_best_s": M_best, "M_worst_s": M_worst,
           "overlap_win_best": W16_serial / M_best if M_best else 0,
           "overlap_win_worst": W16_serial / M_worst if M_worst else 0,
           "overlap_headroom_LB":
               {c: W16_serial / lb if lb else 0
                for c, (_, lb) in sorted(LBs.items())},
           "pinned_share_t1": pinned / W1 if W1 else 0,
           "weak_share_t1": weak1 / W1 if W1 else 0,
           "weak_share_t16": weak16 / W16_serial if W16_serial else 0,
           "class_t1_s": dict(cls),
           "class_t16_s": dict(cls16),
           "peak_mem_serial_mb": peak_ser / 2**20,
           "peak_mem_parallel_mb": peak_par / 2**20,
           "resident_inputs_mb": resident / 2**20}

    print(f"steps {n}")
    print(f"W (serial work, GFLOP)      {W/1e9:10.3f}")
    print(f"CP (critical path, GFLOP)   {CP/1e9:10.3f}")
    print(f"W/CP (inf-thread speedup)   {W/CP:10.2f}")
    print(f"Brent(16) / W               {brent/W:10.3f}   "
          f"(FLOP-ideal ceiling)")
    print("--- wall model (t1 rates, clean_assumed) ---")
    print(f"serial wall W1 (s)          {W1:10.4f}")
    print(f"serial-16 wall (s)          {W16_serial:10.4f}   "
          f"(status quo: ops serial, internally 16 threads)")
    for c, (cpb, lb) in sorted(LBs.items()):
        print(f"LB(16) [{c:9s}] (s)       {lb:10.4f}   "
              f"(CP_best {cpb:.4f}); overlap headroom "
              f"{W16_serial/lb:5.2f}x")
    print("M_greedy(16) makespan estimates [curve/policy]:")
    for (c, p), v in sorted(M.items()):
        print(f"  {c:9s}/{p:7s} {v:10.4f} s   overlap win "
              f"{W16_serial/v:5.2f}x")
    print(f"pinned (k*=1) share of W1   {pinned/W1*100:9.1f}%   "
          f"(literally thread-flat ops)")
    print(f"weak (s<=3) share           {weak1/W1*100:9.1f}% of W1; "
          f"{weak16/W16_serial*100:.1f}% of serial-16 wall   "
          f"(idle-thread tail)")
    print("class decomposition of W1:")
    for c, v in sorted(cls.items(), key=lambda kv: -kv[1]):
        print(f"  {c:20s} {v:10.4f} s  {v/W1*100:5.1f}%")
    print(f"peak mem serial   (MB)      {peak_ser/2**20:10.1f}")
    print(f"peak mem parallel (MB)      {peak_par/2**20:10.1f}")
    print(f"resident inputs   (MB)      {resident/2**20:10.1f}")

    if "--json" in sys.argv:
        print(json.dumps(rec))


if __name__ == "__main__":
    main()
