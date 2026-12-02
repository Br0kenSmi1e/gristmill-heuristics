#!/usr/bin/env python3
"""hooker_benders.py — logic-based Benders with Hooker inference-dual
(value) cuts for C-019 (priority 1 of the 2026-12-01 direction).

Master: the lattice ILP (HiGHS), with an eta makespan variable:
  mode=surrogate: eta = sum_l D_l (BSP surrogate; sound UPPER bound for
                  the same structure — good ordering, no certification)
  mode=floor:     eta >= W1(x)/P (serial wall / threads; valid global
                  LOWER bound — weak but certifiable)
Subproblem: CP-SAT true makespan of the emitted DAG (sched_cpsat).
Cuts (Hooker 2007, magnitude-carrying):
  eta >= M_k - (M_k - LB) * b_k(x),
  b_k = Hamming distance over base vars, LB = W*/P
(W* = serial-objective optimum = the arm's current objective value).
No-good cuts are NOT used (measured insufficient in Stage C).

Per round: solve master, emit, oracle-check at (3,5), CP-SAT true
makespan, add cut. Reports the trajectory (master eta, true M) and the
best structure found. Duplicate detection by emitted cost histogram.

Usage: hooker_benders.py <problem> <curve> <mode> [rounds] [cap_ratio]
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
from bsp_benders import harness_check, true_makespan  # noqa: E402


def main():
    prob_name = sys.argv[1]
    curve = sys.argv[2] if len(sys.argv) > 2 else "ramp"
    mode = sys.argv[3] if len(sys.argv) > 3 else "surrogate"
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    cap_ratio = float(sys.argv[5]) if len(sys.argv) > 5 else None
    ext = {0: 16, 1: 64}
    problem = json.load(open(f"{ROOT}/benches/chemistry/{prob_name}.json"))
    proto.SYMS = problem["symmetries"]

    cap = None
    if cap_ratio is not None:
        grist = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{prob_name}_gristmill.json")), ext)
        cap = cap_ratio * grist

    # valid global lower bound: serial-objective optimum / P
    ser = proto.solve_problem(problem, ext)
    Wstar = ser["obj"]
    LB = Wstar / proto.BSP_P
    print(f"W* (serial obj) = {Wstar:.5f}s; LB = W*/16 = {LB:.5f}s; "
          f"serial structure: eta(D)={ser['obj']:.5f}")

    hooker_cuts = []
    best = None
    hist = []
    for k in range(rounds):
        pack = proto.solve_problem_bsp(problem, ext, curve=curve,
                                       cap=cap, hooker_cuts=hooker_cuts,
                                       floor=(mode == "floor"),
                                       time_limit=180)
        if pack is None:
            print(f"round {k}: master infeasible/timeout — stop")
            break
        st = pack["stats"]
        cand = proto.emit_global(pack, ext)
        cpath = os.path.join(HERE, "out",
                             f"{prob_name}_hooker_{curve}_{mode}.json")
        json.dump(cand, open(cpath, "w"))
        M, Mb, stt, sttb = true_makespan(problem, cand, ext, curve)
        chk = harness_check(
            f"{ROOT}/benches/chemistry/{prob_name}.json", cpath)
        eta = st["eta"]
        hist.append({"round": k, "eta": eta, "true": M, "true_bsp": Mb,
                     "flops": st["flops_at_solution"], "oracle": chk,
                     "status": st["status"],
                     "solve_wall_mode": mode})
        print(f"round {k}: eta {eta:.5f}  true(CP-SAT) {M:.5f}  "
              f"true(BSP) {Mb:.5f}  flops {st['flops_at_solution']:.4g}  "
              f"oracle {chk}")
        if M is not None and (best is None or M < best[0]):
            best = (M, cpath, st["flops_at_solution"], chk)
        hooker_cuts.append((st["chosen_idx"], M, LB))
    if best:
        print(f"\nbest true makespan over rounds: {best[0]:.5f} s "
              f"(flops {best[2]:.4g}, oracle {best[3]})\n  {best[1]}")
    json.dump(hist, open(os.path.join(HERE, "out",
              f"{prob_name}_hooker_{curve}_{mode}_hist.json"), "w"))


if __name__ == "__main__":
    main()
