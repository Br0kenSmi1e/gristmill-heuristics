#!/usr/bin/env python3
"""c020_traffic.py — C-020 falsifiable prediction: with the traffic term
active in the objective, ccsd-class structures change first (largest
intermediates); mp3/ccd barely move. If nothing changes at (16,64),
that is itself a result — then report the sizes at which it bites.

For each train problem (sym), solve with byte_weight lambda in a sweep
at sizes (16,64), (32,128), (64,256) — R2 re-classifies cache regimes
per solve via ext. Every emitted candidate is oracle-checked at (3,5)
(hard gate). Structure-change metric: chosen-sig multiset digest +
flops + traffic + live UB.

Usage: c020_traffic.py
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402

HARNESS = os.path.join(ROOT, "target", "debug", "harness")
TRAIN = ["mp3", "ccd", "ccsd", "adc2"]
LAMBDAS = [0.0, 1.0, 10.0, 100.0]
SIZES = [(16, 64), (32, 128), (64, 256)]


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout)["pass"]


def main():
    out = []
    for p in TRAIN:
        problem = json.load(open(f"{ROOT}/benches/chemistry/{p}.json"))
        proto.SYMS = problem["symmetries"]
        grist = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{p}_gristmill.json")), {0: 16, 1: 64})
        for sizes in SIZES:
            ext = {0: sizes[0], 1: sizes[1]}
            base = None
            for lam in LAMBDAS:
                pack = proto.solve_problem(problem, ext,
                                           byte_weight=lam)
                prog = proto.emit_global(pack, ext)
                st = pack["stats"]
                cpath = os.path.join(HERE, "out", "c020_tmp.json")
                json.dump(prog, open(cpath, "w"))
                chk = harness_check(
                    f"{ROOT}/benches/chemistry/{p}.json", cpath)
                assert chk, f"oracle FAILED for {p} lam={lam} {sizes}"
                digest = hash(tuple(sorted(map(str, pack["sol"]["x"]))))
                rec = {"problem": p, "sizes": sizes, "lambda": lam,
                       "flops": st["flops_emitted_exact"],
                       "flop_ratio": st["flops_emitted_exact"] / grist,
                       "traffic_bytes": st["traffic_model_bytes"],
                       "traffic_in_l3": st["traffic_in_l3_bytes"],
                       "live_ub_bytes": st["live_ub_model_bytes"],
                       "wall_obj": pack["obj"],
                       "n_intermediates": len(pack["sol"]["x"]),
                       "n_families": len(pack["sol"]["h"]),
                       "digest": digest, "oracle": chk}
                out.append(rec)
                if lam == 0.0:
                    base = rec
                tag = "SAME" if rec["digest"] == base["digest"] else \
                    "CHANGED"
                print(f"{p} {sizes} lambda={lam:6.1f}: {tag} "
                      f"flops {rec['flop_ratio']:.4f} "
                      f"traffic {rec['traffic_bytes']/2**20:.1f}MB "
                      f"live {rec['live_ub_bytes']/2**20:.1f}MB "
                      f"intermediates {rec['n_intermediates']}")
    json.dump(out, open(os.path.join(HERE, "out",
                                     "c020_traffic_sweep.json"), "w"))


if __name__ == "__main__":
    main()
