#!/usr/bin/env python3
"""r3_gap.py — C-020 R3 gap measurement: order-free upper bound (a) vs
emitted-order serial peak (b) for bytes-live.

(a) = sum of bytes of ALL materialized intermediates + resident inputs
     (sound, conservative, order-free — a build-time linear quantity)
(b) = peak live bytes under the emitted serial order (exact for the
     emitted order; the status-quo post-pass check)

Decision rule (CLASSES.md C-020 R3): if (a) is within ~2x of (b) on the
train set, (a) suffices for a constraint row.

Pure JSON analysis, no execution — load-guard safe.
Usage: r3_gap.py [O V]
"""

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from diag_parallel import load, out_elems, tensor_bytes  # noqa: E402

TRAIN = ["mp3", "ccd", "ccsd", "adc2"]


def analyze(problem, cand, ext):
    steps = cand["values"]
    n = len(steps)
    out_b = [0] * n
    deps = [set() for _ in range(n)]
    tb = tensor_bytes(problem, ext)
    for i, s in enumerate(steps):
        key = "Einsum" if "Einsum" in s else "LinComb"
        code = s[key]["code"]
        out_b[i] = 8 * out_elems(code["output"], code["domains"], ext)
        for a in s[key]["args"]:
            if "Value" in a:
                deps[i].add(a["Value"])
    resident = sum(tb.values())
    # (a) order-free upper bound
    a_ub = resident + sum(out_b)
    # (b) serial peak under emitted order
    last_use = {}
    for i in range(n):
        for d in deps[i]:
            last_use[d] = i
    peak = resident
    for i in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if j <= i and last_use.get(j, -1) >= i)
        peak = max(peak, cur)
    return resident, a_ub, peak, n


def main():
    O, V = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (16, 64)
    ext = {0: O, 1: V}
    rows = []
    for p in TRAIN:
        problem = load(f"{ROOT}/benches/chemistry/{p}.json")
        for tag, path in [
                ("nosym", f"{HERE}/out/{p}_global.json"),
                ("sym", f"{HERE}/out/{p}_global_sym.json"),
                ("gristmill", f"{ROOT}/benches/candidates/"
                              f"{p}_gristmill.json")]:
            if not os.path.exists(path):
                continue
            cand = load(path)
            resident, a_ub, peak, n = analyze(problem, cand, ext)
            rows.append((f"{p}/{tag}", n, resident, a_ub, peak,
                         a_ub / peak if peak else 0))
    print(f"{'candidate':22s} {'ops':>4s} {'resident':>9s} {'(a) UB':>9s} "
          f"{'(b) peak':>9s} {'(a)/(b)':>7s}   (MB)")
    for tag, n, res, a_ub, peak, ratio in rows:
        print(f"{tag:22s} {n:4d} {res/2**20:9.1f} {a_ub/2**20:9.1f} "
              f"{peak/2**20:9.1f} {ratio:7.2f}")
    worst = max(r[5] for r in rows)
    print(f"\nworst (a)/(b) on set: {worst:.2f}  "
          f"({'(a) SUFFICES' if worst <= 2.0 else '(a) TOO LOOSE'}"
          " per the ~2x rule)")


if __name__ == "__main__":
    main()
