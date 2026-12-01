#!/usr/bin/env python3
"""diag_parallel.py — DAG-parallelism headroom of an emitted candidate.

Pure analysis of a committed candidate JSON + its problem JSON; no
execution, no timing (load-guard safe).

For the step DAG we report:
  W        serial work (sum of per-step FLOPs, truthmill convention)
  CP       critical path (longest dependency chain, work-weighted)
  W/CP     max conceivable speedup with unbounded threads
  Brent(P) max(CP, W/P): the work-conserving lower bound at P threads
  width    parallelism profile: concurrent-work histogram of a list
           schedule (greedy, ready-set driven)
and memory:
  peak_serial   peak live bytes under the emitted (serial) order
  peak_list     peak live bytes under the greedy parallel list schedule
  resident      sum of input tensor bytes (always live assumption)

Interpretation: at P threads the achievable makespan is ~Brent(P) only if
ops partition threads without loss. Ops that internally saturate P threads
(big GEMM-class contractions) gain NOTHING from overlap — overlap wins
only where per-op parallelism is poor (small/streaming ops, the tail).
So also report the W fraction in ops whose work is below a "saturates
16 threads" threshold heuristic.

Usage: diag_parallel.py <problem.json> <candidate.json> [O V]
"""

import json
import sys
from collections import defaultdict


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
    in_b = [0] * n     # input-tensor bytes touched by step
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

    W = sum(flops)
    # critical path (longest chain, flops as t1-proxy work)
    cp = [0] * n
    for i in range(n):
        cp[i] = flops[i] + (max((cp[d] for d in deps[i]), default=0))
    CP = max(cp)

    # width profile: greedy discrete-event sim with unbounded threads;
    # each op takes max(flops,1) ticks (only ratios matter)
    widths = []
    resident = sum(tb.values())
    last_use = {}
    for i in range(n):
        for d in deps[i]:
            last_use[d] = i
    # serial peak (emitted order): output live until last use
    peak_ser = resident
    for i in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if j <= i and last_use.get(j, -1) >= i)
        peak_ser = max(peak_ser, cur)

    import heapq
    heap = []              # (end, step)
    rdy = sorted(i for i in range(n) if not deps[i])
    ndeps = [len(d) for d in deps]
    succ = users
    tnow = 0
    done_ct = 0
    maxwork = 0
    while done_ct < n:
        while rdy:
            i = rdy.pop()
            heapq.heappush(heap, (tnow + max(flops[i], 1), i))
        cur_work = sum(flops[s] for _, s in heap)
        maxwork = max(maxwork, cur_work)
        widths.append((len(heap), cur_work))
        end, i = heapq.heappop(heap)
        tnow = end
        done_ct += 1
        for s in succ[i]:
            ndeps[s] -= 1
            if ndeps[s] == 0:
                rdy.append(s)
        rdy.sort()

    # parallel peak memory: intervals [start, last_use_end] from the sim;
    # rerun the sim recording start/end times
    heap = []
    rdy = sorted(i for i in range(n) if not deps[i])
    ndeps = [len(d) for d in deps]
    done_ct = 0
    tnow = 0
    start = [0] * n
    end = [0] * n
    while done_ct < n:
        while rdy:
            i = rdy.pop()
            start[i] = tnow
            heapq.heappush(heap, (tnow + max(flops[i], 1), i))
        e, i = heapq.heappop(heap)
        tnow = e
        end[i] = e
        done_ct += 1
        for s in succ[i]:
            ndeps[s] -= 1
            if ndeps[s] == 0:
                rdy.append(s)
        rdy.sort()
    # value j is live on [end[j], max end[s] over successors s]
    die = [end[j] if not succ[j] else max(end[s] for s in succ[j])
           for j in range(n)]
    events = []
    for j in range(n):
        events.append((end[j], out_b[j]))
        events.append((die[j], -out_b[j]))
    tload = {}
    for t_, b in tb.items():
        fu = min((start[i] for i in range(n) for a in
                  (steps[i].get("Einsum") or steps[i]["LinComb"])["args"]
                  if a.get("Tensor") == t_), default=None)
        if fu is not None:
            tload[t_] = fu
            events.append((fu, b))
    events.sort(key=lambda e: (e[0], -e[1]))
    cur = 0
    peak_par = 0
    for _, d in events:
        cur += d
        peak_par = max(peak_par, cur)

    P = 16
    brent = max(CP, W / P)
    print(f"steps {n}")
    print(f"W (serial work, GFLOP)      {W/1e9:10.3f}")
    print(f"CP (critical path, GFLOP)   {CP/1e9:10.3f}")
    print(f"W/CP (inf-thread speedup)   {W/CP:10.2f}")
    print(f"Brent(16) / W               {brent/W:10.3f}   "
          f"(best makespan ratio at 16 threads)")
    print(f"max concurrent work (GFLOP) {maxwork/1e9:10.3f}")
    print(f"peak width (ops)            {max(w for w,_ in widths)}")
    print(f"peak mem serial   (MB)      {peak_ser/2**20:10.1f}")
    print(f"peak mem parallel (MB)      {peak_par/2**20:10.1f}")
    print(f"resident inputs   (MB)      {resident/2**20:10.1f}")


if __name__ == "__main__":
    main()
