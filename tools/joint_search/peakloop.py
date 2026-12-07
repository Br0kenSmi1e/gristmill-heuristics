#!/usr/bin/env python3
"""peakloop.py — C-025 peak integration: the propose->probe->cut loop.

Memory scheduling via DECOMPOSITION (extract -> peakpos probe ->
targeted cut), NOT the naive joint (recorded failure: joint
structure x position OOM'd at ccsd, 232k vars, C-022 phase 2).
Parallel module: edits no proto.py code; uses egraph.py extraction
and peakpos.py probes (both verified halves).

The loop:
1. PROPOSE — egraph.py ILP extraction (HiGHS) proposes a structure;
   optional R3(a) order-free live-bytes upper bound as a cheap
   pre-filter ROW in the extraction (C-020; measured 1.05-1.63x
   overestimate — pre-filter only, may exclude fittable structures;
   off by default, measured against the plain loop).
2. PROBE — peakpos.position_peak_ilp on the EXTRACTED DAG (position
   binaries over the CHOSEN ops only). L is DERIVED per candidate
   from the DAG (L = n ops; e-graph battery DAGs: mp3 8, ccd 23,
   ccsd 71, adc2 23) — never a constant. Probe modes:
   - fast path: the emitted order already fits the cap (no probe);
   - neighborhood probe: windows tightened to +/- slack around the
     emitted order (the "warm start" — the emitted order is measured
     within 0.3% of optimal at mp3/ccd/adc2 scale, C-022); ccsd-scale
     cap probes: 3.3s feasible at cap=emit, 0.1-1.3s infeasible in
     the +/-20 neighborhood, >300s inconclusive full-window just below
     the boundary (measured, this entry's untested cell);
   - full-window probe with a time limit (global proof when it
     completes; timeout is recorded, not treated as infeasible for
     cut soundness... the cut is a HEURISTIC directed cut either way:
     the loop is a feasibility loop, plateau-safe, stopping at FIRST
     fit — completeness is not claimed, soundness of EMISSION is
     (every emitted candidate passes the probe + oracle)).
3. CUT — on infeasible probe: the targeted cut from the probe witness
   = the set of values simultaneously live at the peak position of
   the best known (emitted) order: "not all of these co-materialized"
   — sum of their presence expressions <= |S| - 1 in the extraction
   ILP (presence tags logged per emitted value by
   egraph.emit_program's unit_log). Converges faster than
   whole-structure no-goods (measured by iteration count).
4. EMIT in the probe's position order (JSON reorder + ref remap);
   hard self-check: model peak == direct peak of the emitted program
   (byte-exact, C-022 gates), harness verify + oracle.

GATES (CLASSES.md C-025):
  (a) reproduce C-022 byte-exactness on the battery DAGs — the
      reorder round-trip preserves price and verifies, and the
      probe's peak equals the direct peak of the reordered program;
  (b) the ccsd-scale loop completes; probe times recorded either way;
  (c) no battery regression (run_battery.py stays green).
"""

import json
import os
import subprocess
import sys
import time as time_mod
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
import egraph  # noqa: E402
import peakpos  # noqa: E402
import wallmodel  # noqa: E402

HARNESS = os.path.join(ROOT, "target", "debug", "harness")
OUT = os.path.join(HERE, "out")
TRIALS = os.path.join(HERE, "trials")


# ----------------------------------------------------------------------
# reorder: emit in the probe's position order (JSON-level permutation)
# ----------------------------------------------------------------------

def reorder_program(prog, order):
    """Permute the values array by a topological order and remap
    {"Value": k} references. The order is a permutation of
    range(len(values)) that respects the DAG (probe-guaranteed)."""
    values = prog["values"]
    assert sorted(order) == list(range(len(values)))
    newpos = {old: new for new, old in enumerate(order)}
    nvalues = []
    for old in order:
        v = values[old]
        key = "Einsum" if "Einsum" in v else "LinComb"
        args = [{"Value": newpos[a["Value"]]} if "Value" in a else a
                for a in v[key]["args"]]
        nv = dict(v)
        nv[key] = dict(v[key])
        nv[key]["args"] = args
        nvalues.append(nv)
    return {"values": nvalues,
            "outputs": [newpos[o] for o in prog["outputs"]]}


# ----------------------------------------------------------------------
# witness: co-live set at the peak of the best known order
# ----------------------------------------------------------------------

def colive_sets_over_cap(order, out_b, succ, resident, cap,
                         include_outputs=True):
    """All DISTINCT co-live sets at positions whose live-bytes exceed
    the cap (the violation witnesses of this order), as a list of
    (frozenset of value ids, position, live_bytes)."""
    pos_of = {v: p for p, v in enumerate(order)}
    n = len(order)
    last_use = {}
    for j in range(n):
        if succ[j]:
            last_use[j] = max(pos_of[c] for c in succ[j])
        elif include_outputs:
            last_use[j] = n - 1
    seen = set()
    out = []
    for p in range(n):
        live = frozenset(j for j in range(n)
                         if pos_of[j] <= p
                         and last_use.get(j, -1) >= p)
        b_ = resident + sum(out_b[j] for j in live)
        if b_ > cap and live not in seen:
            seen.add(live)
            out.append((live, p, b_))
    return out


def colive_at_peak(order, out_b, succ, resident, include_outputs=True):
    """The value set live at the peak position of `order`, and the
    peak in bytes (diag_parallel convention via serial_peak_direct's
    semantics)."""
    pos_of = {v: p for p, v in enumerate(order)}
    n = len(order)
    last_use = {}
    for j in range(n):
        if succ[j]:
            last_use[j] = max(pos_of[c] for c in succ[j])
        elif include_outputs:
            last_use[j] = n - 1
    best_p, best = -1, resident
    for p in range(n):
        cur = resident + sum(out_b[j] for j in range(n)
                             if pos_of[j] <= p
                             and last_use.get(j, -1) >= p)
        if cur > best:
            best, best_p = cur, p
    live = {j for j in range(n)
            if pos_of[j] <= best_p and last_use.get(j, -1) >= best_p}
    return live, best


# ----------------------------------------------------------------------
# presence expressions: tag -> list of structure var indices (or const)
# ----------------------------------------------------------------------

def presence_terms(builder, tag):
    """Map a unit_log tag to (var indices, const) with presence =
    sum(var values) + const."""
    kind = tag[0]
    if kind == "cls":
        return [builder.x_cls[tag[1]]], 0
    if kind == "trec":
        # presence of the term VALUE, not of the specific recipe —
        # otherwise the solver evades the cut by switching recipes
        # (measured: same peak, cut satisfied, structure unchanged)
        t = builder.term_recs[tag[1]]["term"]
        return [builder.y_term[rid] for rid in builder._trecs[t]], 0
    if kind == "bsum":
        return [builder.bics[tag[1]]["q" + tag[2]]], 0
    if kind == "bcomb":
        return [builder.bics[tag[1]]["va"]], 0
    if kind == "b2sum":
        return [builder.b2s[tag[1]]["q" + tag[2]]], 0
    if kind == "b2comb":
        return [builder.b2s[tag[1]]["va"]], 0
    if kind == "b3sum":
        return [builder.b3s[tag[1]]["q" + tag[2]]], 0
    if kind == "b3comb":
        return [builder.b3s[tag[1]]["va"]], 0
    if kind in ("wsum", "wperm"):
        return [builder.clusters[tag[1]][3]], 0
    if kind == "iperm":
        key = tag[1]
        if key[0] == "z":
            return [builder.y_term[rid]
                    for rid in builder._trecs[key[1]]], 0
        return [builder.bics[key[1][0]]["u"][key[1][1]]], 0
    if kind == "final":
        return [], 1
    raise ValueError(f"unknown tag {tag}")


# ----------------------------------------------------------------------
# staged final reductions (the C-008 remedy the loop diagnoses)
# ----------------------------------------------------------------------

def stage_final_lincombs(prog, min_args=4):
    """Replace each final-output LinComb of k >= min_args args by a
    left-chain of 2-arg LinComb steps (a sum of sums — C-008).
    Value-preserving (same sum; coefficients carried per arg, chain
    links coeff [1,1]); flop-neutral ((k-1)*po adds either way);
    traffic/heavier per-op overhead traded against peak: the chain
    keeps O(2) contribution values live instead of all k.
    Returns a new program (values appended AFTER the originals — the
    chain reads earlier values; the old final lincomb is superseded
    by re-pointing the output and is dropped by the dead-code
    sweep)."""
    values = list(prog["values"])
    outs = set(prog["outputs"])
    remap_out = {}
    for o in prog["outputs"]:
        v = values[o]
        if "LinComb" not in v:
            continue
        op = v["LinComb"]
        k = len(op["args"])
        if k < min_args:
            continue
        code = op["code"]
        # left chain: acc_1 = a0 + a1; acc_i = acc_{i-1} + a_i
        prev = op["args"][0]
        prev_coeff = op["coeff"][0]
        for i in range(1, k):
            cf = [prev_coeff, op["coeff"][i]]
            step = {"LinComb": {
                "coeff": cf,
                "code": {"inputs": [list(code["output"]),
                                    list(code["inputs"][i])],
                         "output": list(code["output"]),
                         "domains": dict(code["domains"])},
                "args": [prev, op["args"][i]]}}
            if i == 1:
                # first link: both args are original contributions
                step["LinComb"]["coeff"] = [op["coeff"][0],
                                            op["coeff"][1]]
                step["LinComb"]["code"]["inputs"] = [
                    list(code["inputs"][0]), list(code["inputs"][1])]
            vid = len(values)
            values.append(step)
            prev = {"Value": vid}
            prev_coeff = [1, 1]
        remap_out[o] = prev["Value"]
    # dead-code sweep: drop values no longer referenced
    new_outputs = [remap_out.get(o, o) for o in prog["outputs"]]
    live = set(new_outputs)
    for i in range(len(values) - 1, -1, -1):
        if i in live:
            v = values[i]
            key = "Einsum" if "Einsum" in v else "LinComb"
            for a in v[key]["args"]:
                if "Value" in a:
                    live.add(a["Value"])
    order = sorted(live)
    newpos = {old: new for new, old in enumerate(order)}
    nvalues = []
    for old in order:
        v = values[old]
        key = "Einsum" if "Einsum" in v else "LinComb"
        nv = {key: dict(v[key])}
        nv[key]["args"] = [{"Value": newpos[a["Value"]]}
                           if "Value" in a else a
                           for a in v[key]["args"]]
        nvalues.append(nv)
    return {"values": nvalues,
            "outputs": [newpos[o] for o in new_outputs]}


def postorder_schedule(prog):
    """A serial order by post-order DFS from the outputs: each value
    is produced just before its consumer needs it (just-in-time).
    For staged (chained) final reductions this interleaves
    contribution production with the chain — the order in which the
    staged reduction's peak benefit is realized."""
    values = prog["values"]
    order = []
    seen = [False] * len(values)

    def visit(i):
        if seen[i]:
            return
        seen[i] = True
        v = values[i]
        key = "Einsum" if "Einsum" in v else "LinComb"
        for a in v[key]["args"]:
            if "Value" in a:
                visit(a["Value"])
        order.append(i)

    for o in prog["outputs"]:
        visit(o)
    # any unreachable values (shouldn't happen after the sweep, but
    # keep the permutation total)
    for i in range(len(values)):
        if not seen[i]:
            order.append(i)
    return order


# ----------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------

def probe_windows(n, deps, succ, order_hint, slack):
    """Tightened [lo, hi] windows: DAG-topological windows intersected
    with +/- slack around the hint (emitted) order — the warm-start
    neighborhood probe."""
    lo = [0] * n
    for i in range(n):
        lo[i] = 1 + max((lo[d] for d in deps[i]), default=-1)
    hi = [n - 1] * n
    for i in range(n - 1, -1, -1):
        hi[i] = min(hi[i], min((hi[c] for c in succ[i]), default=n) - 1)
    if slack is not None:
        lo = [max(lo[i], order_hint[i] - slack) for i in range(n)]
        hi = [min(hi[i], order_hint[i] + slack) for i in range(n)]
    return lo, hi


def position_peak_ilp_windowed(n, deps, succ, out_b, resident,
                               is_output, lo, hi, cap=None,
                               time_limit=120):
    """peakpos.position_peak_ilp with caller-supplied windows
    (monkey-patch-free: reimplemented against peakpos's row scheme)."""
    L = n
    pos_i = {i: range(lo[i], hi[i] + 1) for i in range(n)}
    sidx = {}
    k = 0
    for i in range(n):
        for l in pos_i[i]:
            sidx[(i, l)] = k
            k += 1
    ns = k
    aidx = {}
    for j in range(n):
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
    from scipy.sparse import coo_matrix
    from scipy.optimize import Bounds, LinearConstraint, milp
    tri_r, tri_c, tri_v = [], [], []
    lb, ub = [], []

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

    for i in range(n):
        add([(sidx[(i, l)], 1.0) for l in pos_i[i]], 1.0, 1.0)
    for l in range(L):
        add([(sidx[(i, l)], 1.0) for i in range(n) if (i, l) in sidx],
            0.0, 1.0)
    for i in range(n):
        for d in deps[i]:
            co = [(sidx[(i, l)], float(l)) for l in pos_i[i]]
            co += [(sidx[(d, l)], -float(l)) for l in pos_i[d]]
            add(co, 1.0, None)
    for j in range(n):
        cons = succ[j]
        for (jj, t) in aidx_of[j]:
            a = aidx[(j, t)]
            born = born_le(j, t)
            if is_output[j]:
                add(born + [(a, -1.0)], 0.0, 0.0)
                continue
            add([(a, 1.0)] + [(v, -1.0) for v, _c in born], None, 0.0)
            co = [(a, 1.0)]
            for c in cons:
                co += [(v, -1.0) for v, _c in nd_ge(c, t)]
            add(co, None, 0.0)
            for c in cons:
                co = [(a, 1.0)]
                co += [(v, -1.0) for v, _c in born]
                co += [(v, -1.0) for v, _c in nd_ge(c, t)]
                add(co, -1.0, None)
    for t in range(L):
        co = [(PEAK, 1.0)]
        for j in range(n):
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
    res = milp(c=cobj, constraints=LinearConstraint(A, np.array(lb),
                                                    np.array(ub)),
               integrality=integrality, bounds=Bounds(lob, upb),
               options={"time_limit": time_limit})
    out = {"status": res.status, "nvars": nvar, "ncons": A.shape[0]}
    if res.x is None:
        out["peak"] = None
        out["order"] = None
        return out
    out["peak"] = float(res.x[PEAK])
    pos_of = {i: sum(l * res.x[sidx[(i, l)]] for l in pos_i[i])
              for i in range(n)}
    out["order"] = sorted(range(n), key=lambda i: pos_of[i])
    return out


def peak_loop(problem, ext, cap, objective="wall", depth=3,
              max_iters=15, slack=20, probe_tl=120,
              r3a_prefilter=False, time_limit=300, verbose=True,
              prob_path=None, engine="sat"):
    """engine: "sat" (C-026 vertex-separation, rustsat-CaDiCaL — full
    windows, certificates) or "ilp" (C-025 position-ILP neighborhood
    probes, kept as the cross-validation oracle)."""
    """The propose->probe->cut loop at a peak-memory cap (bytes,
    outputs-included convention). Returns a record dict."""
    log = lambda *a: print(*a) if verbose else None  # noqa: E731
    iters = []
    cut_rows = []          # list of (terms, rhs) in builder var space
    t_start = time_mod.time()
    final = None
    for it in range(max_iters):
        # ---- PROPOSE
        bp = proto.build_problem(problem, ext, group=True)
        b = egraph.Builder(bp, ext, depth=depth)
        b.build()
        if r3a_prefilter:
            terms_r = [(i, b.live[i]) for i in range(b.n)
                       if b.live[i]]
            b.row(terms_r, -np.inf, cap - b.live_const)
        for terms_c, rhs in cut_rows:
            b.row(terms_c, -np.inf, rhs)
        t0 = time_mod.time()
        res = b.solve(time_limit=time_limit, objective=objective)
        solve_s = time_mod.time() - t0
        if res.x is None:
            log(f"[{it}] extraction INFEASIBLE (status {res.status}) "
                f"after {len(cut_rows)} cuts — no structure fits")
            return {"ok": False, "reason": "extraction-infeasible",
                    "iters": iters, "cap": cap}
        sol = b.decode(res.x)
        unit_log = []
        prog = egraph.emit_program(b, sol, unit_log=unit_log)
        n, deps, succ, out_b, resident, is_output = \
            peakpos.dag_from_candidate(problem, prog, ext)
        pk_emit = peakpos.serial_peak_direct(
            list(range(n)), out_b, succ, resident, include_outputs=True)
        # plateau detection: the wall-objective structure plateau can
        # re-emit equal-peak variants indefinitely (C-019's plateau
        # lesson); stop when the peak has not moved for 3 iterations
        recent = [r["emitted_peak"] for r in iters[-3:]]
        if len(recent) == 3 and all(r == recent[0] for r in recent) \
                and pk_emit == recent[0]:
            log(f"[{it}] plateau: emitted peak unchanged for 3+ "
                f"iterations ({pk_emit/2**20:.1f}MB) — cut crawl over "
                f"an equal-objective family")
            # diagnose the witness composition: if the peak co-live
            # set is dominated by final-lincomb inputs (fan-in bound),
            # the remedy is structural at the ASSEMBLY level (C-008
            # staged reductions), invisible to extraction's linear
            # currencies — apply it probe-side and certify
            live, _ = colive_at_peak(list(range(n)), out_b, succ,
                                     resident)
            from collections import Counter as _C
            fan = _C()
            for v in live:
                fan[unit_log[v][0]] += out_b[v]
            nonfinal = sum(bytes_ for k, bytes_ in fan.items()
                           if k != "final")
            log(f"[{it}] witness composition: "
                f"{dict((k, round(v/2**20,1)) for k, v in fan.items())}")
            remedy = None
            prog_s = stage_final_lincombs(prog)
            order_s = postorder_schedule(prog_s)
            prog_s = reorder_program(prog_s, order_s)
            ns, ds, ss, obs, rs, ios = peakpos.dag_from_candidate(
                problem, prog_s, ext)
            pks = peakpos.serial_peak_direct(
                list(range(ns)), obs, ss, rs, include_outputs=True)
            log(f"[{it}] staged-finals remedy: peak "
                f"{pks/2**20:.1f}MB (was {pk_emit/2**20:.1f}MB)")
            remedy = {"staged_peak": pks, "n_staged": ns}
            if pks <= cap:
                t0 = time_mod.time()
                if engine == "sat":
                    import satprobe
                    spr = satprobe.cap_probe(problem, prog_s, ext, cap,
                                             time_limit=probe_tl * 4)
                    pr = {"status": {"sat": 0, "unsat": 2}.get(
                              spr.get("status"), 1),
                          "peak": spr.get("peak"),
                          "order": spr.get("order")}
                else:
                    lo, hi = probe_windows(ns, ds, ss,
                                           list(range(ns)), slack)
                    pr = position_peak_ilp_windowed(
                        ns, ds, ss, obs, rs, ios, lo, hi, cap=cap,
                        time_limit=probe_tl)
                remedy["certify_status"] = pr["status"]
                remedy["certify_s"] = time_mod.time() - t0
                remedy["certify_engine"] = engine
                log(f"[{it}] remedy certify probe: status "
                    f"{pr['status']} ({remedy['certify_s']:.1f}s)")
                if pr["peak"] is not None:
                    iters.append(rec)
                    return {"ok": True, "program": prog_s,
                            "order": pr["order"], "peak": pks,
                            "iters": iters, "cap": cap, "builder": b,
                            "sol": sol, "remedy": "staged-finals",
                            "remedy_rec": remedy,
                            "total_s": time_mod.time() - t_start}
            iters.append(rec)
            return {"ok": False, "reason": "plateau-equal-peak",
                    "iters": iters, "cap": cap, "best_peak": pk_emit,
                    "remedy": remedy}
        rec = {"iter": it, "n": n, "solve_s": solve_s,
               "flops": float(b.cf @ res.x) - b.flop_const,
               "wall": float(b.c @ res.x),
               "emitted_peak": pk_emit, "cuts": len(cut_rows)}
        log(f"[{it}] extract: n={n} flops={rec['flops']:.4g} "
            f"emitted-peak={pk_emit/2**20:.1f}MB cap={cap/2**20:.1f}MB "
            f"({solve_s:.1f}s)")
        # ---- fast path: emitted order already fits
        if pk_emit <= cap:
            rec["probe"] = "skipped (emitted fits)"
            iters.append(rec)
            final = (prog, list(range(n)), pk_emit, b, sol)
            log(f"[{it}] FIT (emitted order)")
            break
        # ---- PROBE
        if engine == "sat":
            import satprobe
            t0 = time_mod.time()
            spr = satprobe.cap_probe(problem, prog, ext, cap,
                                     time_limit=probe_tl)
            probe_s = time_mod.time() - t0
            # normalize to the ILP probe's record shape
            pr = {"status": {"sat": 0, "unsat": 2}.get(
                      spr.get("status"), 1),
                  "peak": spr.get("peak"), "order": spr.get("order"),
                  "nvars": spr.get("nvars")}
            rec["probe_engine"] = "sat"
            rec["probe_solve_s"] = spr.get("solve_s")
        else:
            lo, hi = probe_windows(n, deps, succ, list(range(n)), slack)
            t0 = time_mod.time()
            pr = position_peak_ilp_windowed(n, deps, succ, out_b,
                                            resident, is_output, lo, hi,
                                            cap=cap, time_limit=probe_tl)
            probe_s = time_mod.time() - t0
            rec["probe_engine"] = "ilp"
        rec["probe_s"] = probe_s
        rec["probe_status"] = pr["status"]
        rec["probe_nvars"] = pr["nvars"]
        log(f"[{it}] probe({rec['probe_engine']}): status "
            f"{pr['status']} ({probe_s:.1f}s, {pr['nvars']}v)")
        iters.append(rec)
        if pr["peak"] is not None and pr["peak"] <= cap * (1 + 1e-9):
            # feasible: re-emit in the probe's order
            prog2 = reorder_program(prog, pr["order"])
            n2, deps2, succ2, out_b2, resident2, iso2 = \
                peakpos.dag_from_candidate(problem, prog2, ext)
            pk2 = peakpos.serial_peak_direct(
                list(range(n2)), out_b2, succ2, resident2,
                include_outputs=True)
            # hard self-check (C-022-style): probe order's direct peak
            # == the reordered program's direct peak, byte-exact
            pk_direct_probe = peakpos.serial_peak_direct(
                pr["order"], out_b, succ, resident, include_outputs=True)
            assert pk2 == pk_direct_probe, (pk2, pk_direct_probe)
            rec["peak_probe_var"] = pr["peak"]
            final = (prog2, pr["order"], pk2, b, sol)
            log(f"[{it}] FIT via probe order "
                f"({pk2/2**20:.1f}MB <= cap)")
            break
        # ---- CUT: witnesses = the distinct co-live sets at ALL
        # positions over the cap. C-026: with the SAT engine, the
        # witness order is the MIN-WIDTH order (bisection descent),
        # not the emitted order — the bottleneck set of the best
        # achievable order (a strictly more targeted witness).
        if engine == "sat":
            import satprobe
            t0 = time_mod.time()
            mw = satprobe.minwidth(problem, prog, ext, cap0=pk_emit,
                                   time_limit=probe_tl * 4)
            rec["minwidth_s"] = time_mod.time() - t0
            rec["minwidth_peak"] = mw.get("peak")
            if mw.get("order") is not None:
                worder = mw["order"]
                log(f"[{it}] min-width order peak "
                    f"{mw['peak']/2**20:.1f}MB "
                    f"({rec['minwidth_s']:.1f}s) — witness source")
            else:
                worder = list(range(n))
        else:
            worder = list(range(n))
        # positions over the cap (the witness order's violations).
        # Presence expressions aggregate by SUMMATION (multiplicity
        # matters: the cut counts materialized witness VALUES, and
        # two values can share a presence var — dict-collapse would
        # under-count and the cut would not bite; measured).
        witnesses = colive_sets_over_cap(worder, out_b, succ,
                                         resident, cap)
        ncut = 0
        for live, pos, bytes_ in witnesses:
            agg = defaultdict(float)
            nconst = 0
            for v in sorted(live):
                vs, cst = presence_terms(b, unit_log[v])
                for i in vs:
                    agg[i] += 1.0
                nconst += cst
            terms_c = sorted(agg.items())
            rhs = len(live) - 1 - nconst
            if rhs < 0 or not terms_c:
                continue      # mandatory set — cannot cut
            key = (tuple(terms_c), rhs)
            if key in {(tuple(t), r) for t, r in cut_rows}:
                continue
            cut_rows.append((terms_c, rhs))
            ncut += 1
        log(f"[{it}] cuts added: {ncut} (witnesses "
            f"{len(witnesses)})")
        if ncut == 0:
            log(f"[{it}] no new cut available — plateau at this "
                f"structure family")
            return {"ok": False, "reason": "plateau-no-new-cut",
                    "iters": iters, "cap": cap, "best_peak": pk_emit}
    else:
        return {"ok": False, "reason": "max-iters", "iters": iters,
                "cap": cap}
    prog, order, peak, b, sol = final
    return {"ok": True, "program": prog, "order": order, "peak": peak,
            "iters": iters, "cap": cap, "builder": b, "sol": sol,
            "total_s": time_mod.time() - t_start}


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"pass": False,
                "error": (r.stderr or r.stdout).strip()[:300]}
    d = json.loads(r.stdout)
    return {"pass": d["pass"], "worst_rel_diff": d["worst_rel_diff"]}


def log_trial(rec):
    os.makedirs(TRIALS, exist_ok=True)
    path = os.path.join(TRIALS,
                        time_mod.strftime("%Y%m%d-%H%M%S") + ".jsonl")
    git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                  cwd=ROOT).decode().strip()
    rec = dict(rec)
    rec["git"] = git
    rec["time"] = time_mod.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    print("logged to", path)


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------

def gate_a(ext=None):
    """(a) C-022 byte-exactness reproduction on the battery DAGs.
    Per e-graph battery candidate (train, sym+nosym):
      (i)   PINNED probe (peakpos, C-022's own gate): ILP peak ==
            direct serial peak, byte-exact;
      (ii)  cap-feasibility probe at cap = emitted peak (free order):
            time/status recorded (the C-025 probe cell);
      (iii) if the probe returns an order: the reorder round-trip
            verifies (harness oracle), preserves flops exactly, and
            the reordered program's direct peak == the probe order's
            direct peak (byte-exact)."""
    ext = ext or {0: 16, 1: 64}
    ok = True
    for p in ("mp3", "ccd", "ccsd", "adc2"):
        for sym in (False, True):
            tag = f"{p}_egraph{'_sym' if sym else ''}"
            prob = f"{ROOT}/benches/chemistry/{p}.json"
            cand = os.path.join(OUT, f"egraph_{tag}.json")
            if not os.path.exists(cand):
                continue
            problem = json.load(open(prob))
            c = json.load(open(cand))
            n, deps, succ, out_b, resident, is_output = \
                peakpos.dag_from_candidate(problem, c, ext)
            pk = peakpos.serial_peak_direct(
                list(range(n)), out_b, succ, resident,
                include_outputs=True)
            # (i) pinned == direct, byte-exact
            pin = peakpos.position_peak_ilp(
                n, deps, succ, out_b, resident, is_output,
                pinned=list(range(n)), include_outputs=True,
                time_limit=120)
            pin_ok = pin["peak"] == pk
            # (ii) free-order cap probe at cap = emitted peak
            t0 = time_mod.time()
            pr = position_peak_ilp_windowed(
                n, deps, succ, out_b, resident, is_output,
                *probe_windows(n, deps, succ, list(range(n)), None),
                cap=float(pk), time_limit=120)
            dt = time_mod.time() - t0
            # (iii) round-trip if an order came back
            rt = "n/a"
            if pr["order"] is not None:
                c2 = reorder_program(c, pr["order"])
                n2, d2, s2, ob2, res2, io2 = \
                    peakpos.dag_from_candidate(problem, c2, ext)
                pk2 = peakpos.serial_peak_direct(
                    list(range(n2)), ob2, s2, res2, include_outputs=True)
                pk_probe_direct = peakpos.serial_peak_direct(
                    pr["order"], out_b, succ, resident,
                    include_outputs=True)
                flops_eq = proto.price_candidate(
                    c, ext) == proto.price_candidate(c2, ext)
                tmp = os.path.join(OUT, f"peakloop_rt_{tag}.json")
                json.dump(c2, open(tmp, "w"))
                chk = harness_check(prob, tmp)
                rt = (pk2 == pk_probe_direct and flops_eq
                      and chk["pass"])
                rt = ("OK" if rt else f"FAIL pk2={pk2} "
                      f"pkpd={pk_probe_direct} flops_eq={flops_eq} "
                      f"harness={chk}")
            ok_row = pin_ok and (rt in ("OK", "n/a"))
            ok = ok and ok_row
            print(f"{tag}: n={n} pinned==direct {pin_ok} | cap=emit "
                  f"probe status {pr['status']} {dt:.1f}s | "
                  f"roundtrip {rt} -> {'OK' if ok_row else 'FAIL'}")
    return ok


def gate_b(ext=None, cap_factor=0.90, slack=20, probe_tl=180):
    """(b) the ccsd-scale loop: propose->probe->cut at
    cap = cap_factor x the initial emitted peak. Records probe times
    either way."""
    ext = ext or {0: 16, 1: 64}
    prob = f"{ROOT}/benches/chemistry/ccsd.json"
    problem = egraph.load_problem(prob, True)
    # initial extraction to size the cap
    bp = proto.build_problem(problem, ext, group=True)
    b0 = egraph.Builder(bp, ext, depth=3)
    b0.build()
    res0 = b0.solve()
    sol0 = b0.decode(res0.x)
    prog0 = egraph.emit_program(b0, sol0)
    n0, d0, s0, ob0, res_b0, io0 = peakpos.dag_from_candidate(
        problem, prog0, ext)
    pk0 = peakpos.serial_peak_direct(list(range(n0)), ob0, s0, res_b0,
                                     include_outputs=True)
    cap = pk0 * cap_factor
    print(f"ccsd: n={n0} emitted peak {pk0/2**20:.1f}MB "
          f"resident {res_b0/2**20:.1f}MB cap {cap/2**20:.1f}MB "
          f"({cap_factor}x)")
    rec = peak_loop(problem, ext, cap, slack=slack, probe_tl=probe_tl)
    out = {"kind": "c025_gate_b", "problem": "ccsd", "cap": cap,
           "cap_factor": cap_factor, "initial_peak": pk0,
           "resident": res_b0, "ok": rec["ok"],
           "iters": [{k: v for k, v in it.items()}
                     for it in rec["iters"]],
           "n_iters": len(rec["iters"])}
    if rec["ok"]:
        out["final_peak"] = rec["peak"]
        out["total_s"] = rec["total_s"]
        # verify the final program
        cand = os.path.join(OUT, "peakloop_ccsd.json")
        json.dump(rec["program"], open(cand, "w"))
        chk = harness_check(prob, cand)
        out["harness"] = chk
        out["flops"] = proto.price_candidate(rec["program"], ext)
        out["wall"] = wallmodel.price_candidate_wall(
            rec["program"], ext, proto.wall_rates())
        gbase = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"ccsd_gristmill.json")), ext)
        out["flop_ratio"] = out["flops"] / gbase
        print(f"loop done: {len(rec['iters'])} iters, final peak "
              f"{rec['peak']/2**20:.1f}MB, flops ratio "
              f"{out['flop_ratio']:.4f}, harness {chk['pass']}")
    else:
        out["reason"] = rec.get("reason")
        print(f"loop terminated: {rec.get('reason')} after "
              f"{len(rec['iters'])} iters")
        # the fan-in remedy the loop diagnoses (C-008): stage the
        # final lincombs of the wall-optimal structure, re-measure
        # the peak directly + re-probe at the cap
        if rec.get("best_peak"):
            # stage the finals, then schedule just-in-time (postorder
            # DFS from the outputs interleaves production with the
            # chain), then CERTIFY with a neighborhood probe at the
            # cap around that order
            prog_s = stage_final_lincombs(prog0)
            order_s = postorder_schedule(prog_s)
            prog_s = reorder_program(prog_s, order_s)
            ns, ds, ss, obs, rs, ios = peakpos.dag_from_candidate(
                problem, prog_s, ext)
            pks = peakpos.serial_peak_direct(
                list(range(ns)), obs, ss, rs, include_outputs=True)
            lo, hi = probe_windows(ns, ds, ss, list(range(ns)), slack)
            t0 = time_mod.time()
            pr = position_peak_ilp_windowed(
                ns, ds, ss, obs, rs, ios, lo, hi, cap=cap,
                time_limit=probe_tl)
            probe_s = time_mod.time() - t0
            fl_s = proto.price_candidate(prog_s, ext)
            fl_0 = proto.price_candidate(prog0, ext)
            cand = os.path.join(OUT, "peakloop_ccsd_staged.json")
            json.dump(prog_s, open(cand, "w"))
            chk = harness_check(prob, cand)
            certified = pr["peak"] is not None and pr["peak"] <= cap
            out["remedy"] = {
                "kind": "staged-final-lincombs (C-008) + JIT order",
                "peak": pks, "peak_mb": pks / 2**20,
                "vs_initial": pks / pk0, "fits_cap": pks <= cap,
                "probe_status": pr["status"], "probe_s": probe_s,
                "probe_certified_fit": bool(certified),
                "flops": fl_s, "flop_delta_vs_initial": fl_s - fl_0,
                "harness": chk, "n": ns}
            print(f"C-008 remedy: staged finals + JIT order: peak "
                  f"{pks/2**20:.1f}MB (was {pk0/2**20:.1f}MB), "
                  f"fits cap {pks <= cap}, probe status "
                  f"{pr['status']} ({probe_s:.1f}s), flop delta "
                  f"{fl_s - fl_0}, harness {chk['pass']}")
    return out


def gate_c():
    """(c) no battery regression: run the standard battery."""
    r = subprocess.run(
        [os.path.join(HERE, ".venv", "bin", "python"),
         os.path.join(HERE, "run_battery.py"),
         "C-025 peakloop landed (egraph-only change; regression run)"],
        cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2000:])
    print(r.stderr[-500:] if r.returncode else "")
    return r.returncode == 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "gates"
    if cmd == "loop":
        # ad-hoc: loop <problem> <cap_factor> [slack] [r3a]
        p = sys.argv[2]
        factor = float(sys.argv[3])
        slack = int(sys.argv[4]) if len(sys.argv) > 4 else 20
        r3a = len(sys.argv) > 5 and sys.argv[5] == "r3a"
        prob = egraph.PROBLEMS.get(p) or p
        ext = {0: 16, 1: 64}
        problem = egraph.load_problem(prob, True)
        bp = proto.build_problem(problem, ext, group=True)
        b0 = egraph.Builder(bp, ext, depth=3)
        b0.build()
        prog0 = egraph.emit_program(b0, b0.decode(b0.solve().x))
        n0, d0, s0, ob0, res0, io0 = peakpos.dag_from_candidate(
            problem, prog0, ext)
        pk0 = peakpos.serial_peak_direct(list(range(n0)), ob0, s0,
                                         res0, include_outputs=True)
        cap = pk0 * factor
        rec = peak_loop(problem, ext, cap, slack=slack,
                        r3a_prefilter=r3a)
        out = {"kind": "c025_loop", "problem": p, "factor": factor,
               "cap": cap, "initial_peak": pk0, "r3a": r3a,
               "ok": rec["ok"],
               "n_iters": len(rec["iters"]), "iters": rec["iters"]}
        if rec["ok"]:
            out["final_peak"] = rec["peak"]
            out["total_s"] = rec["total_s"]
            cand = os.path.join(OUT, f"peakloop_{p}.json")
            json.dump(rec["program"], open(cand, "w"))
            out["harness"] = harness_check(prob, cand)
            out["flops"] = proto.price_candidate(rec["program"], ext)
        log_trial(out)
    elif cmd == "gate_a":
        sys.exit(0 if gate_a() else 1)
    elif cmd == "gate_b":
        rec = gate_b()
        log_trial(rec)
        sys.exit(0 if rec["ok"] else 1)
    elif cmd == "gate_c":
        sys.exit(0 if gate_c() else 1)
    elif cmd == "gates":
        ok = gate_a()
        rec = gate_b()
        log_trial(rec)
        ok = ok and rec["ok"]
        ok = gate_c() and ok
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
