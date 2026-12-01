#!/usr/bin/env python3
"""bsp_benders.py — minimal logic-based Benders for Stage C (C-019).

Loop: the BSP-ILP master (proto.solve_problem_bsp) proposes a structure
whose surrogate objective is SOUND but lossy at dense levels (measured:
ccd 20-25% pessimism vs post-pass CP-SAT-BSP). The CP-SAT subproblem
(sched_cpsat.solve_rcpsp, unrestricted) prices the TRUE makespan of the
emitted DAG. No-good cuts forbid re-proposing evaluated structures;
after K rounds report the best true makespan found and the sequence.

This is a demonstration of the scaling path named in CLASSES.md
(C-019 Stage C), not a convergence proof: the master surrogate is sound
(>= true for the same structure) but not a global lower bound, so the
stopping rule is a round cap, not optimality certification.

Usage: bsp_benders.py <problem> <curve> [rounds] [cap_ratio]
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
import sched_cpsat  # noqa: E402
import wallmodel  # noqa: E402
from diag_parallel import kstar  # noqa: E402

HARNESS = os.path.join(ROOT, "target", "debug", "harness")


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout)["pass"]


def true_makespan(problem, cand, ext, curve):
    steps, n, deps, succ, out_b, tb, outputs = \
        sched_cpsat.parse_dag(problem, cand, ext)
    wallmodel.set_layout_mode("clean_assumed")
    r1 = wallmodel.Rates(1)
    r16 = wallmodel.Rates(16)
    t1, t16 = [], []
    for i, s in enumerate(steps):
        a, b, _ = sched_cpsat.step_wall(s, ext, r1, r16)
        t1.append(a)
        t16.append(b)
    s16 = [t1[i] / t16[i] if t16[i] > 0 else 1.0 for i in range(n)]
    kst = [kstar(s16[i]) for i in range(n)]
    res = sched_cpsat.solve_rcpsp(n, deps, succ, out_b, t1, s16, kst,
                                  curve, None, None, 60)
    bsp = sched_cpsat.solve_bsp(n, deps, succ, out_b, t1, s16, kst,
                                curve, 60)
    return (res.get("makespan_s"), bsp.get("makespan_s"),
            res["status"], bsp["status"])


def main():
    prob_name = sys.argv[1]
    curve = sys.argv[2] if len(sys.argv) > 2 else "ramp"
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    cap_ratio = float(sys.argv[4]) if len(sys.argv) > 4 else None
    ext = {0: 16, 1: 64}
    problem = json.load(open(f"{ROOT}/benches/chemistry/{prob_name}.json"))
    proto.SYMS = problem["symmetries"]
    cap = None
    if cap_ratio is not None:
        grist = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{prob_name}_gristmill.json")), ext)
        cap = cap_ratio * grist
        print(f"cap: {cap:.4g} ({cap_ratio}x gristmill)")

    cuts = []
    best = None
    hist = []
    for k in range(rounds):
        pack = proto.solve_problem_bsp(problem, ext, curve=curve, cap=cap,
                                       cuts=cuts, time_limit=180)
        if pack is None:
            print(f"round {k}: master infeasible/timeout — stop")
            break
        st = pack["stats"]
        cand = proto.emit_global(pack, ext)
        cpath = os.path.join(HERE, "out", f"{prob_name}_bsp_benders.json")
        json.dump(cand, open(cpath, "w"))
        M, Mb, stt, sttb = true_makespan(problem, cand, ext, curve)
        chk = harness_check(
            f"{ROOT}/benches/chemistry/{prob_name}.json", cpath)
        hist.append({"round": k, "surrogate": pack["obj"], "true": M,
                     "true_bsp": Mb, "flops": st["flops_at_solution"],
                     "oracle": chk, "status": st["status"]})
        print(f"round {k}: surrogate {pack['obj']:.5f}  "
              f"true(CP-SAT) {M:.5f}  true(BSP) {Mb:.5f}  "
              f"flops {st['flops_at_solution']:.4g}  oracle {chk}")
        if M is not None and (best is None or M < best[0]):
            best = (M, cpath, st["flops_at_solution"], chk)
        cuts.append(st["chosen_idx"])
    print(f"\nbest true makespan over rounds: {best[0]:.5f} s "
          f"(flops {best[2]:.4g}, oracle {best[3]})\n  {best[1]}")
    json.dump(hist, open(os.path.join(HERE, "out",
              f"{prob_name}_benders_hist.json"), "w"))


if __name__ == "__main__":
    main()
