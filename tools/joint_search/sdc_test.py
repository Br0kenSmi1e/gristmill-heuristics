#!/usr/bin/env python3
"""sdc_test.py — SDC/TU skeleton investigation for C-019 (priority 2 of
the 2026-12-01 direction).

Cong & Zhang (DAC 2006): timing constraints as difference constraints
x_i - x_j <= c are totally unimodular => LP relaxation INTEGRAL for the
pure timing skeleton. The open question recorded in CLASSES.md: can our
time variables get an SDC skeleton (start times + precedence +
level-free resource rows)?

Measured here, on each fixed emitted DAG:
  S0  pure timing skeleton: fixed quotas, precedence only — this is
      exactly SDC/TU; the LP IS longest-path (sanity: == CP bound).
  S1  skeleton + moldable quota selectors (binary per (op, quota)) +
      per-level work/P + concurrent-demand rows, objective min sum D_l
      — solve as MIP (reference) and as LP RELAXATION (integrality off):
      the gap MIP-vs-LP measures how far quota+resource coupling breaks
      the TU skeleton.
A small gap would make the SDC claim relevant (LP-quality timing
skeleton with structure layered on top); a large gap means the
resource/quota rows are TU-breaking and the skeleton is just longest
path. Usage: sdc_test.py <problem.json> <candidate.json> [curve]
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import dok_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import wallmodel  # noqa: E402
import sched_cpsat  # noqa: E402
from diag_parallel import P, curve_time, kstar  # noqa: E402
from sched_cpsat import static_levels  # noqa: E402

QUOTAS = [1, 2, 4, 8, 12, 16]


def main():
    prob_path, cand_path = sys.argv[1], sys.argv[2]
    curve = sys.argv[3] if len(sys.argv) > 3 else "ramp"
    ext = {0: 16, 1: 64}
    problem, cand = json.load(open(prob_path)), json.load(open(cand_path))
    steps, n, deps, succ, out_b, tb, outputs = sched_cpsat.parse_dag(
        problem, cand, ext)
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
    lvl, L = static_levels(n, deps)

    # S0: pure timing skeleton at fixed best quota (SDC/TU: LP == CP)
    cp = [0.0] * n
    for i in range(n):
        bt = curve_time(t1[i], s16[i], kst[i], curve)
        cp[i] = bt + max((cp[d] for d in deps[i]), default=0.0)
    S0 = max(cp)

    # S1: per-level window model with quota selectors
    # vars: x_{i,q} (binary; fractional in LP) then D_l
    nv = 0
    qsel = []
    for i in range(n):
        qs = [q for q in QUOTAS if kst[i] > 1 or q == 1]
        row = []
        for q in qs:
            row.append((nv, q, curve_time(t1[i], s16[i], q, curve)))
            nv += 1
        qsel.append(row)
    D0 = nv
    nv += L
    rows, lo, hi = [], [], []

    def add(coeffs, l, u):
        rows.append(coeffs)
        lo.append(-np.inf if l is None else l)
        hi.append(np.inf if u is None else u)

    for i in range(n):
        add({v: 1.0 for v, _, _ in qsel[i]}, 1.0, 1.0)          # one quota
        add({D0 + lvl[i]: 1.0,
             **{v: -d for v, _, d in qsel[i]}}, 0.0, None)      # D >= dur
    for l in range(L):
        add({D0 + l: 1.0,
             **{v: -q * d / P for i in range(n)
                if lvl[i] == l for v, q, d in qsel[i]}},
            0.0, None)                                        # work/P
        add({v: q for i in range(n)
             if lvl[i] == l for v, q, _ in qsel[i]},
            None, P)                                          # demand
    c = np.zeros(nv)
    c[D0:] = 1.0
    A = dok_matrix((len(rows), nv))
    for ri, coeffs in enumerate(rows):
        for j, v in coeffs.items():
            A[ri, j] = v
    A = A.tocsr()
    # split into eq/ub for linprog (no LinearConstraint support)
    eq_rows = [i for i in range(len(rows)) if lo[i] == 1.0 and hi[i] == 1.0]
    ub_rows = [i for i in range(len(rows))
               if hi[i] != np.inf and lo[i] == -np.inf]
    lo_rows = [i for i in range(len(rows))
               if lo[i] != -np.inf and hi[i] == np.inf]
    A_ub = A[[*ub_rows, *lo_rows]].tocsr()
    b_ub = np.array([hi[i] for i in ub_rows] + [-lo[i] for i in lo_rows])
    A_ub_arr = A_ub.copy()
    A_ub_arr[len(ub_rows):] = -A_ub[len(ub_rows):]
    if eq_rows:
        A_eq = A[eq_rows]
        b_eq = np.array([lo[i] for i in eq_rows])
    else:
        A_eq, b_eq = None, None
    res_lp = linprog(c, A_ub=A_ub_arr, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=[(0, 1)] * (nv - L) + [(0, None)] * L)
    from scipy.optimize import LinearConstraint as LC
    lc = LC(A, np.array(lo), np.array(hi))
    integ = np.ones(nv)
    integ[D0:] = 0.0   # D_l continuous; quota selectors binary
    res_mip = milp(c=c, constraints=lc, integrality=integ,
                   bounds=Bounds(np.zeros(nv),
                                 np.concatenate([np.ones(nv - L),
                                                 np.full(L, np.inf)])),
                   options={"time_limit": 60})
    lp_obj = res_lp.fun if res_lp.status == 0 else None
    mip_obj = res_mip.fun if res_mip.x is not None else None
    gap = (mip_obj / lp_obj - 1.0) if (lp_obj and mip_obj) else None
    print(f"[{os.path.basename(prob_path)} / {os.path.basename(cand_path)}"
          f" / {curve}]")
    print(f"  S0 timing skeleton (TU, LP==CP): {S0:.5f}s")
    print(f"  S1 LP relaxation (fractional quotas): "
          f"{lp_obj if lp_obj is None else round(lp_obj, 5)}")
    print(f"  S1 MIP (integral quotas):          "
          f"{mip_obj if mip_obj is None else round(mip_obj, 5)}")
    print(f"  integrality gap: {gap*100:.1f}%" if gap is not None else
          "  gap: n/a")


if __name__ == "__main__":
    main()
