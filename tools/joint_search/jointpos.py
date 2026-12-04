#!/usr/bin/env python3
"""jointpos.py — C-022 Phase 2: the JOINT (structure x position) peak
memory encoding in the lattice ILP (HiGHS only, per the C-022/C-023
solver note).

Position layer on top of proto.build_global's structure ILP.
Granularity: one position per VALUE-BIRTH ITEM (candidate sig X_s,
rep value V_t, family rest R_(g,t), S-sum, combine, permute group,
cluster pre-sum, final lincomb) — NOT per cover choice (the
per-choice encoding explodes quadratically: mp3 measured OOM).
Cover-tree choices are ATOMIC units within their item's position
(emission emits each tree consecutively); the choice-dependent
internal transient enters the peak row EXACTLY via a binary x linear
linearization (tw = s_{i,t} * sum_u q_u tr_u — exact since coverage
rows give sum_u q_u <= 1 per item).

Encoding rules (CLASSES.md C-022, verified in design discussion):
  (a) assignment rows: each present item exactly one position; each
      position <= 1 item (assignment polytope, TU);
  (b) precedence p_cons >= p_prod + 1, p = sum_l l*s_l; conditional
      consumers deactivated with big-M = L (tight — NOT the 1e6
      disjunction pathology);
  (c) liveness via partial sums, exact 3-inequality AND/OR
      linearization with condition expressions folded into the same
      row (alive >= born + nd + pres + cond - (2+K)); upper bounds
      over the unconditional potential-consumer set (exact under
      min-peak — nothing forces spurious alive=1);
  (d) peak rows per position; min-peak objective or cap row.
      Conservative direction (overestimate) is correct for memory.

No-op cover ALIASING is exact: a single-atom cover whose leaf already
has the emission order emits no op and no value; its downstream
consumers are routed to the leaf's value with the choice var ANDed
into the condition.

Condition algebra: a consumption event (e, cnd) of value k is active
iff pres_e == 1 AND sum(cnd) == K (K = target value, supplied per
condition). With D = (1 - pres) + (K - cond):
  precedence: p_e - P_k + L*D >= 1
  liveness:   alive >= born + nd + pres + cond - (2 + K)

Modes:
  minpeak: two-phase — min wall (serial objective) -> W*; then min
           peak s.t. wall <= (1+slack)*W*;
  peakcap: min wall s.t. peak <= cap;
  wall:    min wall with the position layer free (sanity: must
           reproduce the serial objective optimum exactly).

Self-check (HARD gate): the program emitted in position order must
verify (harness check), its unit-granular direct peak must equal the
model peak, and the flops/traffic/live self-checks stay exact.

Usage:
  jointpos.py <problem> [wall|minpeak|peakcap] [slack_or_cap] [sym|nosym]
              [timelimit]
"""

import json
import os
import subprocess
import sys
import time as time_mod
from collections import defaultdict

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack, hstack, csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
import wallmodel  # noqa: E402
import peakpos  # noqa: E402

HARNESS = os.path.join(ROOT, "target", "debug", "harness")


# ------------------------------------------------------------ tree analysis

def tree_detail(atoms, out_labels, dom, ext, leaf_orders=None,
                emit_order=None):
    """Analyze the cover's emitted binary tree (the dp2 tree emission
    realizes). Returns (n_steps, transient_bytes, root_bytes):
      n_steps == 0: single-atom NO-OP (nothing emitted; value aliases
                    the leaf);
      n_steps == 1, one atom: relay permute;
      transient = peak internal-intermediate bytes during the tree
      (leaf inputs excluded — accounted globally — root excluded —
      counted at birth)."""
    rates = wallmodel.Rates(1)
    _w, _f, tree, rl = wallmodel.dp_tree_wall(
        [list(a) for a in atoms], list(out_labels), dom, ext, rates,
        proto.step_cost)

    def _b(labels):
        p = 1
        for l in labels:
            p *= ext[dom[l]]
        return 8.0 * p

    if isinstance(tree, int):
        leaf_ord = (list(leaf_orders[0]) if leaf_orders is not None
                    else sorted(atoms[tree]))
        ref_ord = list(emit_order) if emit_order is not None \
            else list(out_labels)
        if leaf_ord == ref_ord:
            return 0, 0.0, 0.0      # no-op: alias
        return 1, 0.0, _b(ref_ord)  # relay permute

    steps = []     # (out_labels, lref, rref); ref = ("leaf",i)|("step",i)

    def _mask(node):
        if isinstance(node, int):
            return 1 << node
        return _mask(node[0]) | _mask(node[1])

    def walk(node):
        if isinstance(node, int):
            return ("leaf", node)
        la = walk(node[0])
        lb = walk(node[1])
        out = sorted(rl(_mask(node)))
        idx = len(steps)
        steps.append((out, la, lb))
        return ("step", idx)

    walk(tree)
    root = len(steps) - 1
    parent = {}
    for i, (_o, la, lb) in enumerate(steps):
        for ref in (la, lb):
            if ref[0] == "step":
                parent[ref[1]] = i
    internal = [i for i in range(len(steps)) if i != root]
    ib = {i: _b(steps[i][0]) for i in internal}
    transient = 0.0
    for i in range(len(steps)):
        live = sum(ib[j] for j in internal
                   if j <= i and parent.get(j, root) > i)
        transient = max(transient, live)
    return len(steps), transient, _b(steps[root][0])


# ------------------------------------------------------------ the model

class JointPos:
    def __init__(self, problem, ext, sym=True, verbose=False,
                 tight_ub=True, l_cap_factor=2.0):
        self.ext = ext
        self.problem = problem
        self.verbose = verbose
        self.tight_ub = tight_ub
        proto.SYMS = problem["symmetries"] if sym else {}
        bp = proto.build_problem(problem, ext)
        self.bp = bp
        t0 = time_mod.time()
        self.ctx = proto.build_global(bp["all_terms"], ext, True, True,
                                      bp["rep_meta"], bp["rep_pout"],
                                      bp["rep_orbit"])
        self._t_build_ctx = time_mod.time() - t0
        # reference structure solve (serial wall optimum): supplies
        # W_ref AND the L cap — the position index space covers
        # l_cap_factor x the reference's present-item count (a
        # documented scoping restriction: joint search is over
        # structures with <= L simultaneously present items; the
        # serial-optimal structure is always feasible).
        n0 = self.ctx["n"]
        A0 = vstack([coo_matrix(rm) for rm in self.ctx["rows"]]).tocsr()
        res0 = milp(c=self.ctx["c"],
                    constraints=LinearConstraint(
                        A0, np.array(self.ctx["lb"]),
                        np.array(self.ctx["ub"])),
                    integrality=np.ones(n0),
                    bounds=Bounds(np.zeros(n0), np.ones(n0)),
                    options={"time_limit": 120})
        self.W_ref = float(res0.fun)
        self._xs_ref = res0.x
        self.l_cap_factor = l_cap_factor
        self._build_events()
        self._build_model()

    def _log(self, *a):
        if self.verbose:
            print(*a, file=sys.stderr, flush=True)

    # ---------------- item/value inventory
    def _build_events(self):
        ctx = self.ctx
        ext = self.ext
        terms = ctx["terms"]
        nx, ny = ctx["nx"], ctx["ny"]
        r0, w0 = ctx["r0"], ctx["w0"]
        rep_meta = ctx["rep_meta"] or {}
        rep_pout = ctx["rep_pout"] or {}
        fam_ctx, fam_sig = ctx["fam_ctx"], ctx["fam_sig"]
        U = ctx["U"]
        E = self.events = []     # items: tag, pres, bytes, tr_choices
        V = self.values = []
        self.ev_id = {}
        self.val_id = {}
        self.aux_tag = []
        aux_idx = {}
        n0 = ctx["n"]

        def aux(tag):
            if tag not in aux_idx:
                aux_idx[tag] = n0 + len(self.aux_tag)
                self.aux_tag.append(tag)
            return aux_idx[tag]

        def add_event(tag, pres):
            """pres: None (always 1) | int (global var) | (dict, K)."""
            self.ev_id[tag] = len(E)
            E.append({"tag": tag, "pres": pres, "bytes": 0.0,
                      "tr_choices": {}})
            return len(E) - 1

        def add_value(tag, bbytes, producer):
            self.val_id[tag] = len(V)
            V.append({"tag": tag, "bytes": bbytes,
                      "producers": [producer] if producer is not None
                      else [], "consumers": []})
            return len(V) - 1

        def nn_of(t):
            meta = rep_meta.get(t)
            if not meta:
                return 0
            return sum(1 for _lt, pi in meta["members"][1:]
                       if not all(p == q for p, q in enumerate(pi)))

        # ---- X_s: values + formation items
        for s in ctx["cand"]:
            rec = U[s]
            b = 8.0
            for l in rec["cfree"]:
                b *= ext[rec["cdom"][l]]
            self.val_id[("X", s)] = len(V)
            V.append({"tag": ("X", s), "bytes": b,
                      "producers": [], "consumers": []})
        # per-choice analysis for transient + cover blocks
        self.choice_tr = {}     # base var -> transient bytes
        self.z_alias = {}
        self.r_alias = {}
        self.x_choices = defaultdict(list)   # sig -> [y var idx]
        for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
            self.x_choices[ys].append(nx + j)
            rec = U[ys]
            atoms = proto._cover_atoms(
                [set(ls) for _, ls in rec["cfactors"]], cover)
            nst, tr, _rb = tree_detail(
                atoms, list(rec["cfree"]), rec["cdom"], ext,
                proto.cover_leaf_orders(cover, rec["cfactors"]),
                list(rec["cfree"]))
            assert nst >= 1
            self.choice_tr[nx + j] = tr
        for s in ctx["cand"]:
            e = add_event(("X", s), ctx["x_idx"][s])
            E[e]["tr_choices"] = {v: self.choice_tr[v]
                                  for v in self.x_choices[s]}
            V[self.val_id[("X", s)]]["producers"].append(e)
            E[e]["bytes"] = 0.0
        # X_s consumers from y covers
        for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
            for b in cover:
                V[self.val_id[("X", b[1])]]["consumers"].append(
                    (self.ev_id[("X", ys)], {nx + j: 1.0}, 1.0))

        # ---- V_t: rep values + z items
        self.zvars_of_t = defaultdict(list)
        for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
            self.zvars_of_t[zt].append(j)
        for t in range(len(terms)):
            _ov, po = rep_pout[t]
            self.val_id[("V", t)] = len(V)
            V.append({"tag": ("V", t), "bytes": po * 8.0,
                      "producers": [], "consumers": []})
        for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
            term = terms[zt]
            atoms = proto._cover_atoms(
                [set(ls) for _, ls in term["factors"]], cover)
            nst, tr, _rb = tree_detail(
                atoms, list(range(term["rank"])), term["dom"], ext,
                proto.cover_leaf_orders(cover, term["factors"]),
                list(range(term["rank"])))
            if nst == 0:
                self.z_alias[nx + ny + j] = \
                    ("X", cover[0][1]) if cover else ("T", None)
                continue
            self.choice_tr[nx + ny + j] = tr
        for t in range(len(terms)):
            real = [nx + ny + j for j in self.zvars_of_t[t]
                    if nx + ny + j not in self.z_alias]
            pres = ({v: 1.0 for v in real}, 1.0) if real else \
                ({0: 1.0}, 0.0)   # never present if only alias covers
            e = add_event(("V", t), ("expr", pres))
            E[e]["tr_choices"] = {v: self.choice_tr[v] for v in real}
            V[self.val_id[("V", t)]]["producers"].append(e)
            # cover-block deps per real choice
            for j in self.zvars_of_t[t]:
                vj = nx + ny + j
                if vj in self.z_alias:
                    continue
                for b in ctx["zvars"][j][1]:
                    V[self.val_id[("X", b[1])]]["consumers"].append(
                        (e, {vj: 1.0}, 1.0))

        # ---- R_(g,t): rest values + items
        pair_vars = defaultdict(list)
        for j, (g, t, ci) in enumerate(ctx["rvars"]):
            pair_vars[(g, t)].append(j)
        for (g, t), js in pair_vars.items():
            _rest, keep, _kt = ctx["rest_info"][(g, t)]
            term = terms[t]
            b = 8.0
            for l in keep:
                b *= ext[term["dom"][l]]
            self.val_id[("R", g, t)] = len(V)
            V.append({"tag": ("R", g, t), "bytes": b,
                      "producers": [], "consumers": []})
        for (g, t), js in pair_vars.items():
            rest, keep, keep_term = ctx["rest_info"][(g, t)]
            term = terms[t]
            real = []
            for j in js:
                cover, _w, _f = ctx["r_cov"][(g, t)][ctx["rvars"][j][2]]
                atoms = proto._cover_atoms(
                    [set(ls) for _, ls in rest], cover)
                nst, tr, _rb = tree_detail(
                    atoms, keep, term["dom"], ext,
                    proto.cover_leaf_orders(cover, rest), keep_term)
                if nst == 0:
                    self.r_alias[r0 + j] = \
                        ("X", cover[0][1]) if cover else ("T", None)
                    continue
                self.choice_tr[r0 + j] = tr
                real.append(r0 + j)
            pres = ({v: 1.0 for v in real}, 1.0) if real else \
                ({0: 1.0}, 0.0)
            e = add_event(("R", g, t), ("expr", pres))
            E[e]["tr_choices"] = {v: self.choice_tr[v] for v in real}
            V[self.val_id[("R", g, t)]]["producers"].append(e)
            for j in js:
                vj = r0 + j
                if vj in self.r_alias:
                    continue
                cover = ctx["r_cov"][(g, t)][ctx["rvars"][j][2]][0]
                for b in cover:
                    V[self.val_id[("X", b[1])]]["consumers"].append(
                        (e, {vj: 1.0}, 1.0))

        # ---- S / combine per (g, ov)
        self.a_members = {}
        for gi, g in enumerate(ctx["hvars"]):
            gsig = g[0]
            for (ov, p_add, _ra, _na, _pc, _rc, _h) in \
                    ctx["comb_detail"][g]:
                members = [r0 + j for j, (g2, t, ci)
                           in enumerate(ctx["rvars"]) if g2 == g
                           and rep_pout[t][0] == ov]
                if not members:
                    continue
                av = aux(("a", g, ov))
                self.a_members[av] = members
                po = next(rep_pout[tt][1] for tt, _, _, _ in fam_ctx[g]
                          if rep_pout[tt][0] == ov)
                es = add_event(("S", g, ov), av)
                E[es]["bytes"] = 0.0
                add_value(("S", g, ov), p_add * 8.0, es)
                ec = add_event(("comb", g, ov), av)
                add_value(("F", g, ov), po * 8.0, ec)
                V[self.val_id[("S", g, ov)]]["consumers"].append(
                    (ec, None, 0.0))
                if gsig in ctx["candset"]:
                    # comb presence (aux a) implies the gsig read
                    V[self.val_id[("X", gsig)]]["consumers"].append(
                        (ec, None, 0.0))
                for j in [m - r0 for m in members]:
                    _g2, t, _ci = ctx["rvars"][j]
                    vj = r0 + j
                    if vj in self.r_alias:
                        tgt = self.r_alias[vj]
                        if tgt[0] == "X":
                            V[self.val_id[tgt]]["consumers"].append(
                                (es, {vj: 1.0}, 1.0))
                            continue
                        else:
                            continue
                    V[self.val_id[("R", g, t)]]["consumers"].append(
                        (es, {vj: 1.0}, 1.0))

        # ---- plain member evals (non-consistent families)
        for gi, g in enumerate(ctx["hvars"]):
            if fam_sig.get(g) is not None:
                continue
            for tt, _, _, _ in fam_ctx[g]:
                meta = rep_meta.get(tt)
                if not meta:
                    continue
                pod = next(pd for pd in self.bp["per_out"]
                           if pd["rep_base"] <= tt
                           < pd["rep_base"] + len(pd["groups"]))
                for lt, pi in meta["members"][1:]:
                    if all(p == q for p, q in enumerate(pi)):
                        continue
                    mterm = pod["terms"][lt]
                    atoms = [list(ls) for _, ls in mterm["factors"]]
                    nst, tr, rb = tree_detail(
                        atoms, list(range(mterm["rank"])),
                        mterm["dom"], ext, None, None)
                    if nst == 0:
                        continue
                    pres = {r0 + j: 1.0
                            for j, (g2, t2, _ci)
                            in enumerate(ctx["rvars"])
                            if g2 == g and t2 == tt}
                    e = add_event(("plain", g, tt, lt),
                                  ("expr", (pres, 1.0)))
                    E[e]["tr_choices"] = {v: tr for v in pres}
                    add_value(("P", g, tt, lt), rb, e)

        # ---- finals, pre-sums, permute groups, item consumption
        clusters_of_item = defaultdict(list)
        for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
                enumerate(ctx["clusters"]):
            for kind, idx in ks:
                clusters_of_item[(kind, idx)].append(ci)
        outs = sorted({ov for ov, _po in rep_pout.values()})
        final_ev = {}
        for ov in outs:
            po = next(po for _t, (o2, po) in rep_pout.items()
                      if o2 == ov)
            e = add_event(("final", ov), None)
            final_ev[ov] = e
            add_value(("OUT", ov), po * 8.0, e)
        for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
                enumerate(ctx["clusters"]):
            e = add_event(("wsum", ov, sig), w0 + ci)
            add_value(("W", ov, sig), po * 8.0, e)
            ep = add_event(("wperm", ov, sig), w0 + ci)
            add_value(("WP", ov, sig), len(sig) * po * 8.0, ep)
            V[self.val_id[("W", ov, sig)]]["consumers"].append(
                (ep, None, 0.0))
            V[self.val_id[("W", ov, sig)]]["consumers"].append(
                (final_ev[ov], None, 0.0))
            V[self.val_id[("WP", ov, sig)]]["consumers"].append(
                (final_ev[ov], None, 0.0))
        nxny = nx + ny
        for t in range(len(terms)):
            ov, po = rep_pout[t]
            direct = {nxny + j: 1.0 for j in self.zvars_of_t[t]}
            for ci in clusters_of_item.get(("z", t), []):
                direct[w0 + ci] = direct.get(w0 + ci, 0.0) - 1.0
            for ci in clusters_of_item.get(("z", t), []):
                _ks, _sv, _sw, _ov, sig, _po, _r = ctx["clusters"][ci]
                # wsum presence (w_C) already implies the read
                V[self.val_id[("V", t)]]["consumers"].append(
                    (self.ev_id[("wsum", _ov, sig)], None, 0.0))
            nn = nn_of(t)
            if nn:
                ep = add_event(("iperm", ("z", t), ov),
                               ("expr", (dict(direct), 1.0)))
                add_value(("IP", ("z", t), ov), nn * po * 8.0, ep)
                V[-1]["consumers"].append(
                    (final_ev[ov], dict(direct), 1.0))
                # iperm presence (direct expr) implies the read
                V[self.val_id[("V", t)]]["consumers"].append(
                    (ep, None, 0.0))
            V[self.val_id[("V", t)]]["consumers"].append(
                (final_ev[ov], dict(direct), 1.0))
            # alias routing through no-op covers to the leaf sig
            for j in self.zvars_of_t[t]:
                vj = nxny + j
                if self.z_alias.get(vj, (None,))[0] != "X":
                    continue
                kval = self.val_id[self.z_alias[vj]]
                cond_f = {vj: 1.0}
                for ci in clusters_of_item.get(("z", t), []):
                    cond_f[w0 + ci] = -1.0
                V[kval]["consumers"].append(
                    (final_ev[ov], dict(cond_f), 1.0))
                for ci in clusters_of_item.get(("z", t), []):
                    _ks, _sv, _sw, _ov, sig, _po, _r = \
                        ctx["clusters"][ci]
                    V[kval]["consumers"].append(
                        (self.ev_id[("wsum", _ov, sig)],
                         {vj: 1.0, w0 + ci: 1.0}, 2.0))
                if nn:
                    V[kval]["consumers"].append(
                        (self.ev_id[("iperm", ("z", t), ov)],
                         dict(cond_f), 1.0))
        # family items
        for gi, g in enumerate(ctx["hvars"]):
            fsig = fam_sig.get(g)
            for (ov, p_add, _ra, _na, _pc, _rc, _h) in \
                    ctx["comb_detail"][g]:
                if ("F", g, ov) not in self.val_id:
                    continue
                po = next(rep_pout[tt][1] for tt, _, _, _ in fam_ctx[g]
                          if rep_pout[tt][0] == ov)
                av = aux_idx[("a", g, ov)]
                if fsig is None:
                    V[self.val_id[("F", g, ov)]]["consumers"].append(
                        (final_ev[ov], {av: 1.0}, 1.0))
                    continue
                direct = {av: 1.0}
                for ci in clusters_of_item.get(("h", g), []):
                    if ctx["clusters"][ci][3] == ov:
                        direct[w0 + ci] = -1.0
                for ci in clusters_of_item.get(("h", g), []):
                    _ks, _sv, _sw, ov2, sig, _po, _r = \
                        ctx["clusters"][ci]
                    if ov2 != ov:
                        continue
                    V[self.val_id[("F", g, ov)]]["consumers"].append(
                        (self.ev_id[("wsum", ov, sig)], None, 0.0))
                ep = add_event(("iperm", ("h", g), ov),
                               ("expr", (dict(direct), 1.0)))
                add_value(("FP", g, ov), len(fsig) * po * 8.0, ep)
                V[-1]["consumers"].append(
                    (final_ev[ov], dict(direct), 1.0))
                V[self.val_id[("F", g, ov)]]["consumers"].append(
                    (ep, None, 0.0))
                V[self.val_id[("F", g, ov)]]["consumers"].append(
                    (final_ev[ov], dict(direct), 1.0))
        # plain member values -> final
        for vv in V:
            if vv["tag"][0] == "P":
                _p, g, tt, lt = vv["tag"]
                ov = rep_pout[tt][0]
                vv["consumers"].append(
                    (final_ev[ov],
                     ({r0 + j: 1.0 for j, (g2, t2, _ci)
                       in enumerate(ctx["rvars"])
                       if g2 == g and t2 == tt}, 1.0)[0], 1.0))
        self.n_aux = len(self.aux_tag)
        self.n0 = n0
        self._log(f"events {len(E)} values {len(V)}")

    # ---------------- windows + matrix build
    def _build_model(self):
        ctx = self.ctx
        E, V = self.events, self.values
        nE, nV = len(E), len(V)
        xs = self._xs_ref
        n0c = ctx["n"]

        def xv(v):
            if v < n0c:
                return xs[v]
            return max((xs[m] for m in self.a_members[v]),
                       default=0.0)

        def pres_val(pres):
            if pres is None:
                return 1.0
            if isinstance(pres, int):
                return xv(pres)
            (expr, _K) = pres[1]
            return sum(c * xv(v) for v, c in expr.items())
        p_ref = sum(1 for e in range(nE)
                    if pres_val(E[e]["pres"]) > 0.5)
        L = min(nE, max(int(self.l_cap_factor * p_ref), p_ref + 4))
        self.L = L
        self._log(f"reference present items {p_ref} -> L={L} "
                  f"(of {nE})")
        U = ctx["U"]
        n0 = self.n0
        naux = self.n_aux
        nx, ny, r0, w0 = ctx["nx"], ctx["ny"], ctx["r0"], ctx["w0"]

        # ---- sound windows
        depth_min = {}
        for s in sorted(ctx["cand"],
                        key=lambda s: len(U[s]["cfactors"])):
            depth_min[s] = min(
                1 + max((depth_min[b[1]] for b in ctx["yvars"][v - nx][1]),
                        default=-1)
                for v in self.x_choices[s]) if self.x_choices[s] else 0
        # note: depth_min[s] = min over y choices of (1 + max block
        # depth) — a sound lower bound on X_s's position.
        # per-item lo: min over the item's choice covers of
        # (1 + max block depth); S/comb/perms/final per the event DAG.
        succ_ev = defaultdict(set)
        pred_min = {}      # event -> min # events before (sound LB)
        for vi, vv in enumerate(V):
            for pe in vv["producers"]:
                for (ce, _cnd, _K) in vv["consumers"]:
                    succ_ev[pe].add(ce)
        lo = [0] * nE
        for e, ev in enumerate(E):
            tag = ev["tag"]
            if tag[0] == "X":
                lo[e] = depth_min[tag[1]]
            elif tag[0] == "V":
                # min over real z choices
                t = tag[1]
                best = None
                for j in self.zvars_of_t[t]:
                    vj = nx + ny + j
                    if vj in self.z_alias:
                        continue
                    d = 1 + max((depth_min[b[1]]
                                 for b in ctx["zvars"][j][1]),
                                default=-1)
                    best = d if best is None else min(best, d)
                lo[e] = best if best is not None else 0
            elif tag[0] == "R":
                g, t = tag[1], tag[2]
                best = None
                for j, (g2, t2, ci) in enumerate(ctx["rvars"]):
                    if (g2, t2) != (g, t) or (r0 + j) in self.r_alias:
                        continue
                    cover = ctx["r_cov"][(g, t)][ci][0]
                    d = 1 + max((depth_min[b[1]] for b in cover),
                                default=-1)
                    best = d if best is None else min(best, d)
                lo[e] = best if best is not None else 0
            elif tag[0] == "S":
                # after >= 1 member rest (min over members: sound)
                g, ov = tag[1], tag[2]
                av = n0 + self.aux_tag.index(("a", g, ov))
                lo[e] = 1 + min(
                    (lo[self.ev_id[("R", ctx["rvars"][m - r0][0],
                                    ctx["rvars"][m - r0][1])]]
                     for m in self.a_members[av]
                     if ("R", ctx["rvars"][m - r0][0],
                         ctx["rvars"][m - r0][1]) in self.ev_id),
                    default=0)
            elif tag[0] == "comb":
                g, ov = tag[1], tag[2]
                lb_ = 1 + lo[self.ev_id[("S", g, ov)]]
                if g[0] in ctx["candset"]:
                    lb_ = max(lb_, 1 + depth_min[g[0]])
                lo[e] = lb_
            elif tag[0] == "wsum":
                lo[e] = 1
            elif tag[0] == "wperm":
                lo[e] = 1 + lo[self.ev_id[("wsum", tag[1], tag[2])]]
            elif tag[0] == "iperm":
                lo[e] = 1
            elif tag[0] == "plain":
                lo[e] = 0
            elif tag[0] == "final":
                lo[e] = 1
        # iterate lo to a fixpoint over the producer->consumer DAG
        # (taking the MIN over producer alternatives for conditional
        # consumers would be unsound; instead only lift consumers by
        # UNCONDITIONAL productions: skip — the static rules above are
        # already sound lower bounds)
        revmin = [0] * nE
        for e in sorted(range(nE), key=lambda e2: -lo[e2]):
            succ = succ_ev.get(e)
            revmin[e] = (1 + min(revmin[s2] for s2 in succ)) \
                if succ else 0
        # NOTE: succ edges are potential (conditional); min over them
        # UNDERESTIMATES the mandatory followers -> hi is a sound
        # overestimate.
        hi = [max(lo[e], L - 1 - revmin[e]) for e in range(nE)]
        self.ev_lo, self.ev_hi = lo, hi

        # ---- variable layout: base | aux | bins | alive | tw | PEAK
        # byte quantities enter the ILP in MB (coefficient scaling;
        # mixing O(1e8) bytes with O(1) positions made HiGHS
        # presolve mis-conclude infeasibility on mp3)
        BS = 2.0 ** -20
        self.BSCALE = BS
        bins = {}
        k = n0 + naux
        for e in range(nE):
            for l in range(lo[e], hi[e] + 1):
                bins[(e, l)] = k
                k += 1
        self.bins = bins
        bins_of = defaultdict(list)
        pos_of = defaultdict(list)
        for (e, l), i in bins.items():
            bins_of[e].append((l, i))
            pos_of[l].append(i)
        self.bins_of = bins_of
        aidx = {}
        aid_of = defaultdict(list)
        for vi, vv in enumerate(V):
            lo_v = min((lo[pe] for pe in vv["producers"]), default=0)
            hi_v = max((hi[ce] for ce, _c, _K in vv["consumers"]),
                       default=L - 1)
            for t in range(lo_v, hi_v + 1):
                aidx[(vi, t)] = k
                aid_of[vi].append((t, k))
                k += 1
        self.aidx = aidx
        self.aid_of = aid_of
        twidx = {}
        tw_of = defaultdict(list)
        for e in range(nE):
            if not E[e]["tr_choices"]:
                continue
            for l, _i in bins_of[e]:
                twidx[(e, l)] = k
                tw_of[e].append((l, k))
                k += 1
        self.twidx = twidx
        PEAK = k
        self.PEAK = PEAK
        nvar = k + 1
        self.nvar = nvar
        self._log(f"bins {len(bins)} alive {len(aidx)} tw {len(twidx)}")

        tri_r, tri_c, tri_v = [], [], []
        lb, ub = [], []

        def add(coefs, lo_, hi_):
            r = len(lb)
            for j, v in coefs:
                if v:
                    tri_r.append(r)
                    tri_c.append(j)
                    tri_v.append(float(v))
            lb.append(-np.inf if lo_ is None else lo_)
            ub.append(np.inf if hi_ is None else hi_)

        def pres_terms(pres):
            """-> (const, [(var, coef)], pmin, pmax): expr = const +
            sum; presence target is 1 (expr == 1 iff present; expr <=
            1 always by structure rows)."""
            if pres is None:
                return 1.0, []
            if isinstance(pres, int):
                return 0.0, [(pres, 1.0)]
            (expr, _K) = pres[1]
            return 0.0, list(expr.items())

        # aux OR rows: a >= r_i; a <= sum r_i
        for ai in range(naux):
            av = n0 + ai
            members = self.a_members[av]
            for v in members:
                add([(av, 1.0), (v, -1.0)], 0.0, None)
            add([(av, 1.0)] + [(v, -1.0) for v in members], None, 0.0)

        # presence + assignment rows per event: sum_l bins = pres
        for e in range(nE):
            bl = [(i, 1.0) for _l, i in bins_of[e]]
            pc, pt = pres_terms(E[e]["pres"])
            add(bl + [(v, -c) for v, c in pt], pc, pc)
        for l in range(L):
            add([(i, 1.0) for i in pos_of[l]], None, 1.0)

        def p_expr(e):
            return [(i, float(l)) for l, i in bins_of[e]]

        def born_terms(vi, t):
            out = []
            for pe in V[vi]["producers"]:
                for l, i in bins_of[pe]:
                    if l <= t:
                        out.append((i, 1.0))
            return out

        def nd_terms(e, t):
            return [(i, 1.0) for l, i in bins_of[e] if l >= t]

        # precedence: p_e - P_k + L*D >= 1 with
        #   D = (1 - pres) + (K - cond)
        # => p_e - P_k - L*pt - L*ct >= 1 - L*(1 - pc + K)
        for vi, vv in enumerate(V):
            prod_terms = []
            for pe in vv["producers"]:
                prod_terms += p_expr(pe)
            for (ce, cnd, K) in vv["consumers"]:
                pc, pt = pres_terms(E[ce]["pres"])
                ct = list(cnd.items()) if cnd else []
                co = (p_expr(ce)
                      + [(v, -c) for v, c in prod_terms]
                      + [(v, -L * c) for v, c in pt]
                      + [(v, -L * c) for v, c in ct])
                add(co, 1.0 - L * (1.0 - pc + K), None)

        # liveness
        for vi, vv in enumerate(V):
            cons = vv["consumers"]
            for t, a in aid_of[vi]:
                born = born_terms(vi, t)
                add([(a, 1.0)] + [(v, -c) for v, c in born], None, 0.0)
                if not cons:
                    add([(a, -1.0)] + [(v, c) for v, c in born],
                        0.0, 0.0)
                    continue
                if self.tight_ub:
                    co = [(a, 1.0)]
                    for (ce, _cnd, _K) in cons:
                        co += [(v, -c) for v, c in nd_terms(ce, t)]
                    add(co, None, 0.0)
                # alive >= born + nd + pres + cond - (2 + K)
                for (ce, cnd, K) in cons:
                    pc, pt = pres_terms(E[ce]["pres"])
                    ct = list(cnd.items()) if cnd else []
                    co = ([(a, 1.0)]
                          + [(v, -c) for v, c in born]
                          + [(v, -c) for v, c in nd_terms(ce, t)]
                          + [(v, -c) for v, c in pt]
                          + [(v, -c) for v, c in ct])
                    add(co, pc - 2.0 - K, None)

        # transient linearization: tw_{e,l} = s_{e,l} * sum_u q_u tr_u
        for e in range(nE):
            trc = E[e]["tr_choices"]
            if not trc:
                continue
            tr_max = max(trc.values())
            if tr_max <= 0:
                continue
            qsum = [(v, tr) for v, tr in trc.items()]
            for l, i in bins_of[e]:
                tw = twidx[(e, l)]
                # tw <= tr_max * s
                add([(tw, 1.0), (i, -tr_max * BS)], None, 0.0)
                # tw <= sum q_u tr_u
                add([(tw, 1.0)] + [(v, -tr * BS) for v, tr in qsum],
                    None, 0.0)
                # tw >= sum q_u tr_u - tr_max (1 - s)
                add([(tw, 1.0), (i, -tr_max * BS)]
                    + [(v, -tr * BS) for v, tr in qsum],
                    -tr_max * BS, None)

        # peak rows
        for t in range(L):
            co = [(PEAK, 1.0)]
            for vi, vv in enumerate(V):
                if (vi, t) in aidx:
                    co.append((aidx[(vi, t)], -vv["bytes"] * BS))
            for (e, l), tw in twidx.items():
                if l == t:
                    co.append((tw, -1.0))
            add(co, float(ctx["resident_bytes"]) * BS, None)

        self._mat = (tri_r, tri_c, tri_v, lb, ub)
        self._log(f"rows {len(lb)}")

    # ---------------- solve
    def _assemble(self, mode, slack, cap, W_ref=None):
        ctx = self.ctx
        n0 = self.n0
        tri_r, tri_c, tri_v, lb, ub = (list(self._mat[0]),
                                       list(self._mat[1]),
                                       list(self._mat[2]),
                                       list(self._mat[3]),
                                       list(self._mat[4]))

        def add(coefs, lo_, hi_):
            r = len(lb)
            for j, v in coefs:
                tri_r.append(r)
                tri_c.append(j)
                tri_v.append(float(v))
            lb.append(-np.inf if lo_ is None else lo_)
            ub.append(np.inf if hi_ is None else hi_)

        cobj = np.zeros(self.nvar)
        if mode == "minpeak":
            add([(j, ctx["c"][j]) for j in range(n0)
                 if ctx["c"][j] != 0], None, (1.0 + slack) * W_ref)
            cobj[self.PEAK] = 1.0
        elif mode == "peakcap":
            for j in range(n0):
                cobj[j] = ctx["c"][j]
            add([(self.PEAK, 1.0)], None, cap * self.BSCALE)
        else:  # wall
            for j in range(n0):
                cobj[j] = ctx["c"][j]
        A_base = vstack([coo_matrix(rm) for rm in ctx["rows"]]).tocsr()
        pad = csr_matrix((A_base.shape[0], self.nvar - A_base.shape[1]))
        A_base = hstack([A_base, pad]).tocsr()
        A_new = coo_matrix((tri_v, (tri_r, tri_c)),
                           shape=(len(lb), self.nvar)).tocsr()
        A = vstack([A_base, A_new]).tocsr()
        lbv = np.array(list(ctx["lb"]) + lb)
        ubv = np.array(list(ctx["ub"]) + ub)
        integrality = np.zeros(self.nvar)
        integrality[:n0 + self.n_aux] = 1.0
        for i in self.bins.values():
            integrality[i] = 1.0
        lob = np.zeros(self.nvar)
        upb = np.ones(self.nvar)
        upb[self.PEAK] = np.inf
        return A, lbv, ubv, cobj, integrality, lob, upb

    def solve(self, mode="minpeak", slack=0.0, cap=None,
              time_limit=300):
        ctx = self.ctx
        n0 = self.n0
        t0 = time_mod.time()
        W_ref = self.W_ref
        A, lbv, ubv, cobj, integrality, lob, upb = \
            self._assemble(mode, slack, cap, W_ref)
        t_build = time_mod.time() - t0
        res = milp(c=cobj,
                   constraints=LinearConstraint(A, lbv, ubv),
                   integrality=integrality,
                   bounds=Bounds(lob, upb),
                   options={"time_limit": time_limit})
        out = {"mode": mode, "status": res.status,
               "build_s": round(t_build, 2), "W_ref": W_ref,
               "mip_gap": getattr(res, "mip_gap", None),
               "nvars": self.nvar, "ncons": int(A.shape[0]),
               "n_events": len(self.events),
               "n_values": len(self.values),
               "L": self.L}
        if res.x is None:
            return out
        self._res = res
        self._xs = res.x
        out["objective"] = float(res.fun)
        out["peak_model"] = float(res.x[self.PEAK]) / self.BSCALE
        out["wall_model"] = float(ctx["c"] @ res.x[:n0])
        out["flops_model"] = float(ctx["cf"] @ res.x[:n0])
        out["wall_ratio_vs_ref"] = out["wall_model"] / W_ref
        # exact post-eval of the peak from structure + positions (the
        # free vars peak/tw/alive need not be tight at a non-optimal
        # incumbent; the accounting they encode, evaluated exactly,
        # is the model's number). Soundness: peak_var >= peak_eval.
        out["peak_eval"] = self.peak_eval()
        out["peak_var_slack"] = out["peak_model"] - out["peak_eval"]
        return out

    # ---------------- exact peak evaluation of a solution
    def peak_eval(self):
        """Exact peak of the current solution: simulate events by
        position; alive sets from born/consumer positions with
        condition exprs evaluated on the structure solution."""
        ctx = self.ctx
        xs = self._xs
        E, V = self.events, self.values

        def val_of(term):
            v, c = term
            return c * xs[v]

        def pres_val(pres):
            if pres is None:
                return 1.0
            if isinstance(pres, int):
                return xs[pres]
            (expr, _K) = pres[1]
            return sum(c * xs[v] for v, c in expr.items())

        def cond_val(cnd):
            if not cnd:
                return 0.0
            return sum(c * xs[v] for v, c in cnd.items())

        pos = {}
        for e in range(len(E)):
            if pres_val(E[e]["pres"]) > 0.5:
                pos[e] = round(sum(l * xs[i]
                                   for l, i in self.bins_of[e]))
        tr_of = {}
        for e in pos:
            tr_of[e] = sum(tr * xs[v]
                           for v, tr in E[e]["tr_choices"].items())
        peak = float(ctx["resident_bytes"])
        for t in range(self.L):
            live = 0.0
            for vi, vv in enumerate(V):
                if not vv["producers"]:
                    continue
                born = any(pe in pos and pos[pe] <= t
                           for pe in vv["producers"]
                           if pres_val(E[pe]["pres"]) > 0.5)
                if not born:
                    continue
                if not vv["consumers"]:
                    live += vv["bytes"]   # output: live to the end
                    continue
                needed = False
                for (ce, cnd, K) in vv["consumers"]:
                    if ce not in pos or pos[ce] < t:
                        continue
                    if cond_val(cnd) >= K - 0.5:
                        needed = True
                        break
                if needed:
                    live += vv["bytes"]
            for e, p in pos.items():
                if p == t:
                    live += tr_of[e]
            peak = max(peak, ctx["resident_bytes"] + live)
        return peak

    # ---------------- emit in position order + self-check
    def emit_ordered(self):
        ctx = self.ctx
        xs = self._xs
        n0 = self.n0
        cand, yvars, zvars = ctx["cand"], ctx["yvars"], ctx["zvars"]
        hvars, rvars = ctx["hvars"], ctx["rvars"]
        nx, ny, h0, r0 = ctx["nx"], ctx["ny"], ctx["h0"], ctx["r0"]
        sol = {
            "fam_ctx": ctx["fam_ctx"], "fam_sig": ctx["fam_sig"],
            "x": {s for i, s in enumerate(cand) if xs[i] > 0.5},
            "y": {ys: cover for j, (ys, cover, _w, _f)
                  in enumerate(yvars) if xs[nx + j] > 0.5},
            "z": {t: cover for j, (t, cover, _w, _f)
                  in enumerate(zvars) if xs[nx + ny + j] > 0.5},
            "h": {hvars[j] for j in range(ctx["nh"])
                  if xs[h0 + j] > 0.5},
            "r": {rvars[j]: ctx["r_cov"][(g, t)][ci][0]
                  for j, (g, t, ci) in enumerate(rvars)
                  if xs[r0 + j] > 0.5},
        }
        pack = {"sol": sol, "U": ctx["U"],
                "all_terms": self.bp["all_terms"],
                "per_out": self.bp["per_out"]}
        unit_log = []
        prog = proto.emit_global(pack, self.ext, unit_log=unit_log)
        assert len(unit_log) == len(prog["values"])
        pos_of_ev = {}
        for e in range(len(self.events)):
            pos_of_ev[e] = sum(l * xs[i] for l, i in self.bins_of[e])
        y_of_sig = {}
        for j, (ys, cover, _w, _f) in enumerate(yvars):
            if xs[nx + j] > 0.5:
                y_of_sig[ys] = j
        g_of_plain = {}
        for (g2, t2, ci) in sol["r"]:
            g_of_plain[t2] = g2

        def event_of(tag):
            k = tag[0]
            if k == "y":
                return self.ev_id[("X", tag[1])]
            if k == "z":
                return self.ev_id[("V", tag[1])]
            if k == "r":
                return self.ev_id[("R", tag[1], tag[2])]
            if k in ("S", "comb"):
                return self.ev_id[(k, tag[1], tag[2])]
            if k == "plain":
                return self.ev_id[("plain", g_of_plain[tag[1]],
                                   tag[1], tag[2])]
            if k == "iperm":
                return self.ev_id[("iperm", tag[1], tag[2])]
            if k in ("wsum", "wperm"):
                return self.ev_id[(k, tag[1], tag[2])]
            if k == "final":
                return self.ev_id[("final", tag[1])]
            raise KeyError(tag)

        order_key = [(pos_of_ev[event_of(tag)], vi)
                     for vi, tag in enumerate(unit_log)]
        perm = sorted(range(len(unit_log)), key=lambda vi:
                      order_key[vi])
        remap = {old: new for new, old in enumerate(perm)}
        new_values = []
        for old in perm:
            v = prog["values"][old]
            key = "Einsum" if "Einsum" in v else "LinComb"
            v2 = {key: {"coeff": v[key]["coeff"],
                        "code": v[key]["code"],
                        "args": [({"Value": remap[a["Value"]]}
                                  if "Value" in a else a)
                                 for a in v[key]["args"]]}}
            new_values.append(v2)
        prog2 = {"values": new_values,
                 "outputs": [remap[o] for o in prog["outputs"]]}
        return prog2, unit_log

    def unit_direct_peak(self, prog, unit_log):
        """Unit-granular direct peak of an emitted program (the model's
        own semantics): walking units in program order, peak at unit u
        = resident + alive root bytes + u's internal transient
        (computed step-level FROM THE PROGRAM). A value is a ROOT of
        its unit iff some consumer sits in another unit or it is a
        program output; unit-internal values are transient."""
        ext = self.ext
        from diag_parallel import out_elems, tensor_bytes
        tb = tensor_bytes(self.problem, ext)
        resident = sum(tb.values())
        values = prog["values"]
        n = len(values)
        vb = []
        for v in values:
            code = v["Einsum" if "Einsum" in v else "LinComb"]["code"]
            vb.append(8 * out_elems(code["output"], code["domains"],
                                    ext))
        uid = [0] * n
        units = []
        cur = None
        for i, tag in enumerate(unit_log):
            if tag != cur:
                units.append(tag)
                cur = tag
            uid[i] = len(units) - 1
        out_set = set(prog["outputs"])
        consumers_ext = [set() for _ in range(n)]
        for i, v in enumerate(values):
            key = "Einsum" if "Einsum" in v else "LinComb"
            for a in v[key]["args"]:
                if "Value" in a:
                    j = a["Value"]
                    if uid[j] != uid[i]:
                        consumers_ext[j].add(uid[i])
        is_root = [bool(consumers_ext[i]) or i in out_set
                   for i in range(n)]
        last_use = {}
        for i in range(n):
            if consumers_ext[i]:
                last_use[i] = max(consumers_ext[i])
            elif i in out_set:
                last_use[i] = len(units) - 1
        peak = float(resident)
        for u, tag in enumerate(units):
            idxs = [i for i in range(n) if uid[i] == u]
            internal = [i for i in idxs if not is_root[i]]
            step_pos = {v: k for k, v in enumerate(idxs)}
            int_last = {}
            for i in idxs:
                key = "Einsum" if "Einsum" in values[i] else "LinComb"
                for a in values[i][key]["args"]:
                    if "Value" in a and uid[a["Value"]] == u:
                        j = a["Value"]
                        int_last[j] = max(int_last.get(j, -1),
                                          step_pos[i])
            tr = 0.0
            for k, i in enumerate(idxs):
                # internal values alive right after step k completes
                live = sum(vb[j] for j in internal
                           if step_pos[j] <= k
                           and int_last.get(j, -1) > k)
                tr = max(tr, live)
            alive_roots = sum(vb[j] for j in range(n)
                              if is_root[j] and uid[j] <= u
                              and last_use.get(j, -1) >= u)
            peak = max(peak, resident + alive_roots + tr)
        return peak

    def check(self, prob_path, out_json=None):
        """Full gate: emit in position order, harness check, flops/
        traffic/live self-checks, model peak == unit direct peak."""
        ctx = self.ctx
        xs = self._xs
        n0 = self.n0
        prog, unit_log = self.emit_ordered()
        rec = {}
        if out_json:
            json.dump(prog, open(out_json, "w"))
            ok, wrd = harness_check(prob_path, out_json)
            rec["harness_pass"] = ok
            rec["worst_rel_diff"] = wrd
        priced = proto.price_candidate(prog, self.ext)
        rec["flops_emitted"] = priced
        rec["flops_model_exact"] = float(ctx["cf"] @ xs[:n0]) - \
            ctx["flop_const"]
        rec["flops_delta"] = rec["flops_model_exact"] - priced
        tr, _tin, _tout = proto.traffic_candidate(prog, self.ext)
        rec["traffic_delta"] = float(ctx["cb"] @ xs[:n0]) + \
            ctx["traffic_const"] - tr
        lv = proto.live_ub_candidate(prog, self.ext) + \
            ctx["resident_bytes"]
        rec["live_ub_delta"] = float(ctx["live_vec"] @ xs[:n0]) + \
            ctx["live_const"] - lv
        rec["peak_direct"] = self.unit_direct_peak(prog, unit_log)
        rec["peak_eval"] = float(self.peak_eval())
        rec["peak_model"] = float(xs[self.PEAK]) / self.BSCALE
        rec["peak_delta"] = rec["peak_eval"] - rec["peak_direct"]
        return rec


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return False, (r.stderr or r.stdout)[:300]
    d = json.loads(r.stdout)
    return d["pass"], d["worst_rel_diff"]


def main():
    prob_name = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "minpeak"
    arg3 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    sym = len(sys.argv) < 5 or sys.argv[4] != "nosym"
    tl = float(sys.argv[5]) if len(sys.argv) > 5 else 300
    problem = json.load(open(f"{ROOT}/benches/chemistry/"
                             f"{prob_name}.json"))
    jp = JointPos(problem, {0: 16, 1: 64}, sym=sym, verbose=True)
    print(f"events {len(jp.events)} values {len(jp.values)} "
          f"L {jp.L} nvar {jp.nvar}")
    if mode == "peakcap":
        out = jp.solve(mode="peakcap", cap=arg3, time_limit=tl)
    elif mode == "minpeak":
        out = jp.solve(mode="minpeak", slack=arg3, time_limit=tl)
    else:
        out = jp.solve(mode="wall", time_limit=tl)
    print(json.dumps(out, indent=2, default=str))
    if jp._xs is not None:
        rec = jp.check(f"{ROOT}/benches/chemistry/{prob_name}.json",
                       os.path.join(HERE, "out",
                                    f"{prob_name}_jp_{mode}.json"))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float)
                              else v) for k, v in rec.items()},
                         indent=2, default=str))


if __name__ == "__main__":
    main()
