#!/usr/bin/env python3
"""mono_cpsat.py — C-021 Phase 1: the FULL joint problem (structure x
scheduling x memory) as ONE monolithic CP-SAT model.

Exact-by-construction (no surrogate): the structure layer is the lattice
ILP's own encoding (proto.build_global rows transcribed 1:1 as CP-SAT
booleans + linear rows — the SAME linear constraints, so the structure
space is identical to the serial ILP's); the scheduling layer is
sched_cpsat's moldable RCPSP but with op presence = structure booleans
and conditional precedence (OnlyEnforceIf on both endpoints' presence);
the memory layer is C-020 R1 traffic (linear, reported + self-checked)
+ live-bytes Cumulative (value held [producer-end, max-consumer-end),
conditional deaths via channeled ends); the Axis-1 FLOP cap row.

Steering (recorded in CLASSES.md C-021): decision strategy branches on
the structure booleans FIRST (commits structure early); hint = the
serial-objective ILP solution.

Op inventory mirrors emission exactly (the Stage C tree-step lesson):
each cover choice realizes its dp2-optimal binary tree of 2-input
steps; S-sums/final-lincombs have CHOICE-LINEAR sizes (n_args is linear
in the member/coverage vars); permute ops carry presence indicators
(p >= chosen - sum cluster w) as in the BSP encoding.

Gates:
  G1 mp3: must reproduce the known joint-optimal makespan EXACTLY
    (0.03157 s ramp / 0.02496 s frontier — Stage B/C cross-validated).
  G2 ccd: must match or beat the CP-SAT post-pass makespan of the
    serial structure (0.06096 ramp / 0.04683 frontier); stall >10 min
    without a competitive incumbent = measured negative.

Usage: mono_cpsat.py <problem> [ramp|frontier] [timelimit_s] [cap_ratio]
"""

import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from ortools.sat.python import cp_model  # noqa: E402

import proto  # noqa: E402
import wallmodel  # noqa: E402
import biclique_gen  # noqa: E402

P = 16
SCALE = 1_000_000   # seconds -> microseconds
HARNESS = os.path.join(ROOT, "target", "debug", "harness")


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return False
    return json.loads(r.stdout)["pass"]


def tree_steps_detail(atoms, out_labels, dom, ext, rates1, rates16):
    """Per-step detail of the dp2-optimal binary tree (shared with
    emission): returns (steps, root_idx_or_None) with steps = list of
    (t1, t16, out_labels, childrefs) where childrefs = tuple of
    ("leaf", atom_idx) | ("step", step_idx)."""
    _w, _f, tree, rl = wallmodel.dp_tree_wall(
        [list(a) for a in atoms], list(out_labels), dom, ext, rates1,
        proto.step_cost)

    def mask(node):
        if isinstance(node, int):
            return 1 << node
        return mask(node[0]) | mask(node[1])

    steps = []

    def walk(node):
        lt, rt = node
        if isinstance(lt, int):
            la, ld = sorted(atoms[lt]), ("leaf", lt)
        else:
            la, ld = walk(lt)
        if isinstance(rt, int):
            lb, rd = sorted(atoms[rt]), ("leaf", rt)
        else:
            lb, rd = walk(rt)
        out = sorted(rl(mask(node)))
        t1 = wallmodel.einsum_wall([la, lb], out, dom, ext, rates1,
                                   layout="clean_assumed")
        t16 = wallmodel.einsum_wall([la, lb], out, dom, ext, rates16,
                                    layout="clean_assumed")
        idx = len(steps)
        steps.append((t1, t16, out, (ld, rd)))
        return out, ("step", idx)

    if isinstance(tree, int):
        return [], None
    walk(tree)
    return steps, len(steps) - 1


class Mono:
    def __init__(self, prob_name, ext, curve="ramp", cap_ratio=1.05,
                 time_limit=600, memory=True):
        self.prob_name = prob_name
        self.ext = ext
        self.curve = curve
        self.time_limit = time_limit
        self.memory = memory
        problem = json.load(
            open(f"{ROOT}/benches/chemistry/{prob_name}.json"))
        proto.SYMS = problem["symmetries"]
        self.problem = problem
        bp = proto.build_problem(problem, ext)
        self.bp = bp
        ctx = proto.build_global(bp["all_terms"], ext, True, True,
                                 bp["rep_meta"], bp["rep_pout"],
                                 bp["rep_orbit"])
        self.ctx = ctx
        grist = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{prob_name}_gristmill.json")), ext)
        self.grist_flops = grist
        self.cap = cap_ratio * grist if cap_ratio else None

        self.rates1 = wallmodel.Rates(threads=1)
        self.rates16 = wallmodel.Rates(threads=16)

        self.ops = []        # op dicts: kind, pres (X indices), t1, t16,
                             # bytes, deps [(op, cond X-idxs)],
                             # fq (fixed quota), size_terms
        self.xtra = []       # CP-SAT-side indicator bools (beyond base)
        self.xtra_rows = []  # channeling rows over (base + xtra) vars
        self._build_inventory()

    # ----------------------------- inventory
    def dur_q(self, t1, t16, q):
        s = t1 / t16 if t16 > 0 else 1.0
        return max(1, int(round(t1 / proto.bsp_throughput(s, q,
                                                          self.curve)
                                * SCALE)))

    def quotas(self, t1, t16):
        s = t1 / t16 if t16 > 0 else 1.0
        return [1] if s <= 1.0 else list(proto.BSP_QUOTAS)

    def add_op(self, kind, pres, t1, t16, out_bytes, deps=(),
               fixed_quota=None, size_terms=None, size_const=0,
               size_s=1.0, src=None):
        idx = len(self.ops)
        self.ops.append({"kind": kind, "pres": list(pres), "t1": t1,
                         "t16": t16, "bytes": out_bytes,
                         "deps": list(deps), "fq": fixed_quota,
                         "size_terms": size_terms,
                         "size_const": size_const, "size_s": size_s,
                         "src": src})
        return idx

    def _build_inventory(self):
        ctx = self.ctx
        ext = self.ext
        terms = ctx["terms"]
        rep_meta = ctx["rep_meta"] or {}
        rep_pout = ctx["rep_pout"] or {}
        fam_ctx, fam_sig = ctx["fam_ctx"], ctx["fam_sig"]
        nx, ny = ctx["nx"], ctx["ny"]
        h0, r0, w0 = ctx["h0"], ctx["r0"], ctx["w0"]
        rates1, rates16 = self.rates1, self.rates16

        def nn_of(t):
            meta = rep_meta.get(t)
            if not meta:
                return 0
            return sum(1 for _lt, pi in meta["members"][1:]
                       if not all(p == q for p, q in enumerate(pi)))

        # ---- formation / eval / rest trees
        self.yroot = {}          # (sig, yvar_j) -> root op idx
        self.yroots_of_sig = defaultdict(list)
        self.zroot = {}          # (t, zvar_j) -> root op idx
        self.zcovers = defaultdict(list)
        self.rroot = {}          # (g, t, ci) -> root op idx
        self._pending_block = []  # (consumer op idx, block sig)

        def register_tree(kind, pres, atom_sets, cover, out_labels, dom,
                          factors, emit_order=None):
            """One op group per tree step; EVERY cover gets a root op:
            single-atom covers become a relay (0-duration pass-through
            when the leaf already has the emitted order, else the
            permute step emission really emits — C-020 semantics).
            Without relays, no-op covers break the precedence chain
            (measured: monolith claimed 0.03105 on mp3 vs true 0.0325).
            Returns op id list (root last)."""
            atoms = proto._cover_atoms(atom_sets, cover)
            nb = len(cover)
            pending = []   # (local step idx, block sig)
            steps, root = tree_steps_detail(atoms, out_labels, dom, ext,
                                            rates1, rates16)
            if root is None:
                orders = proto.cover_leaf_orders(cover, factors)
                ref_ord = list(emit_order) if emit_order is not None \
                    else list(out_labels)
                fired = list(orders[0]) != ref_ord
                if fired:
                    t1 = wallmodel.einsum_wall(
                        [list(orders[0])], ref_ord, dom, ext, rates1,
                        layout="clean_assumed")
                    t16 = wallmodel.einsum_wall(
                        [list(orders[0])], ref_ord, dom, ext, rates16,
                        layout="clean_assumed")
                else:
                    t1 = t16 = 0.0
                ob = 1
                for l in out_labels:
                    ob *= ext[dom[l]]
                if nb == 1:
                    pending.append((0, cover[0][1]))
                oid = self.add_op(kind + "_relay", pres, t1, t16,
                                  8.0 * ob, [], src=(kind, pres[0], -1,
                                                     tuple(out_labels)))
                for (lidx, bsig) in pending:
                    self._pending_block.append((oid, bsig))
                return [oid]
            ids = []
            for si, (t1, t16, out, (ld, rd)) in enumerate(steps):
                deps = []
                for dep in (ld, rd):
                    if dep[0] == "step":
                        deps.append((ids[dep[1]], ()))
                    elif dep[1] < nb:
                        # block leaf: defer to post-pass resolution —
                        # the block's own formation ops may not exist
                        # yet (yvars order is not dependency-sorted;
                        # measured: op94's missing edge on mp3)
                        pending.append((len(ids), cover[dep[1]][1]))
                ob = 1
                for l in out:
                    ob *= ext[dom[l]]
                ids.append(self.add_op(kind, pres, t1, t16, 8.0 * ob,
                                       deps, src=(kind, pres[0], si,
                                                  tuple(out))))
            for (lidx, bsig) in pending:
                self._pending_block.append((ids[lidx], bsig))
            return ids

        # formations
        for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
            rec = ctx["U"][ys]
            ids = register_tree("y", [nx + j],
                                [set(ls) for _, ls in rec["cfactors"]],
                                cover, list(rec["cfree"]), rec["cdom"],
                                rec["cfactors"])
            self.yroot[(ys, j)] = ids[-1]
            self.yroots_of_sig[ys].append((j, ids[-1]))
        # term evals
        for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
            term = terms[zt]
            ids = register_tree("z", [nx + ny + j],
                                [set(ls) for _, ls in term["factors"]],
                                cover, list(range(term["rank"])),
                                term["dom"], term["factors"])
            self.zroot[(zt, j)] = ids[-1]
            self.zcovers[zt].append(j)
        # family rests
        for j, (g, t, ci) in enumerate(ctx["rvars"]):
            cover, _w, _f = ctx["r_cov"][(g, t)][ci]
            rest, keep, keep_term = ctx["rest_info"][(g, t)]
            term = terms[t]
            ids = register_tree("r", [r0 + j],
                                [set(ls) for _, ls in rest], cover,
                                keep, term["dom"], rest,
                                emit_order=keep_term)
            self.rroot[(g, t, ci)] = ids[-1]
        # resolve deferred block deps (every cover root of the sig;
        # presence is automatic on both endpoints)
        for (oid, bsig) in self._pending_block:
            for (yj, rid) in self.yroots_of_sig.get(bsig, []):
                self.ops[oid]["deps"].append((rid, ()))

        # ---- S-sums + combines (per family per output) + plain evals
        self.comb_op = {}
        for gi, g in enumerate(ctx["hvars"]):
            gsig = g[0]
            _body, cfree, cdom = proto.canon_record(gsig)
            for (ov, p_add, rank_add, _na, pcomb, rank_comb, has_cr) \
                    in ctx["comb_detail"][g]:
                po = next(rep_pout[tt][1] for tt, _, _, _ in fam_ctx[g]
                          if rep_pout[tt][0] == ov)
                # S-sum: lincomb over the CHOSEN members' rests —
                # duration is linear in the member-coverage vars.
                # Per-arg unit = wall_add_unit (== lincomb_wall's
                # per-input cost; verified against step_wall), priced
                # at t1 and scaled per quota by the class curve.
                u1 = wallmodel.wall_add_unit(p_add, rank_add, rates1)
                u16 = wallmodel.wall_add_unit(p_add, rank_add, rates16)
                s_lc = u1 / u16 if u16 > 0 else 1.0
                membs = [(g2, t, ci)
                         for (g2, t, ci) in self.rroot
                         if g2 == g and rep_pout[t][0] == ov]
                # per covered rep: 1 + its identity-perm group members
                # ride the S-sum (B-006); non-identity members are
                # standalone. Missing the identity riders underpriced
                # the S-sum (measured: mp3 pinned family, 2 r-vars but
                # 5 actual args).
                def n_id(t):
                    meta = rep_meta.get(t)
                    if not meta:
                        return 1
                    return sum(1 for _lt, pi in meta["members"]
                               if all(p == q for p, q in enumerate(pi)))
                size_terms = [(r0 + ctx["r_idx"][(g2, t, ci)],
                               u1 * n_id(t)) for (g2, t, ci) in membs]
                deps = [(self.rroot[(g2, t, ci)],
                         (h0 + gi,)) for (g2, t, ci) in membs]
                sid = self.add_op(
                    "S", [h0 + gi], 0.0, 0.0, p_add * 8.0, deps,
                    size_terms=size_terms,
                    size_const=0.0,  # lincomb_wall's per-input share
                    # already includes the output write — no const
                    size_s=s_lc, src=("S", gi, ov))
                # combine: exact per-step pricing (set-based) — the
                # GEMM-rate formula misprices reduce-class combines
                # (measured: 0.03us vs 0.5us on mp3's energy combine)
                t0_terms = [tt for tt, _, _, _ in fam_ctx[g]
                            if rep_pout[tt][0] == ov]
                term0 = terms[t0_terms[0]]
                _, cf_rest, out_g = g[:3]
                keep_pos = [p for p in range(term0["rank"])
                            if p not in out_g]
                comb_dom = dict(cdom)
                for p in keep_pos:
                    comb_dom[p] = term0["dom"][p]
                for p in range(term0["rank"]):
                    comb_dom[p] = term0["dom"][p]
                t1c = wallmodel.einsum_wall(
                    [sorted(cfree), sorted(cf_rest) + keep_pos],
                    list(range(term0["rank"])), comb_dom, ext, rates1,
                    layout="clean_assumed")
                t16c = wallmodel.einsum_wall(
                    [sorted(cfree), sorted(cf_rest) + keep_pos],
                    list(range(term0["rank"])), comb_dom, ext, rates16,
                    layout="clean_assumed")
                deps = [(sid, ())]
                if gsig in ctx["candset"]:
                    for (yj, rid) in self.yroots_of_sig.get(gsig, []):
                        deps.append((rid, (h0 + gi,)))
                cid = self.add_op("comb", [h0 + gi], t1c, t16c,
                                  po * 8.0, deps, src=("comb", gi, ov))
                self.comb_op[(g, ov)] = cid
            # plain member evals (non-consistent families only)
            if fam_sig.get(g) is None:
                for tt, _, _, _ in fam_ctx[g]:
                    meta = rep_meta.get(tt)
                    if not meta:
                        continue
                    term = terms[tt]
                    atoms = [list(ls) for _, ls in term["factors"]]
                    steps, root = tree_steps_detail(
                        atoms, list(range(term["rank"])), term["dom"],
                        ext, rates1, rates16)
                    for _lt, pi in meta["members"][1:]:
                        if all(p == q for p, q in enumerate(pi)):
                            continue
                        for ci in range(len(ctx["r_cov"][(g, tt)])):
                            pres = [r0 + ctx["r_idx"][(g, tt, ci)]]
                            if root is None:
                                # single-factor member term: relay op
                                # (emission may still permute it)
                                self.add_op("plain_relay", pres, 0.0,
                                            0.0, 0.0, [])
                                continue
                            ids = []
                            for si, (t1, t16, out, (ld, rd)) in \
                                    enumerate(steps):
                                deps = [(ids[d[1]], ())
                                        for d in (ld, rd)
                                        if d[0] == "step"]
                                ob = 1
                                for l in out:
                                    ob *= ext[term["dom"][l]]
                                ids.append(self.add_op(
                                    "plain", pres, t1, t16, 8.0 * ob,
                                    deps, src=("plain", rep_pout[tt][0])))

        # ---- cluster pre-sums + their orbit permutes
        self.w_op = {}
        for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
                enumerate(ctx["clusters"]):
            k = len(ks)
            m = len(sig)
            u1 = wallmodel.wall_add_unit(po, rank, rates1)
            u16 = wallmodel.wall_add_unit(po, rank, rates16)
            deps = []
            for kind, idx in ks:
                if kind == "z":
                    for cj in self.zcovers.get(idx, []):
                        rid = self.zroot.get((idx, cj))
                        if rid is not None:
                            deps.append((rid, (w0 + ci, nx + ny + cj)))
                else:
                    cop = self.comb_op.get((idx, ov))
                    if cop is not None:
                        deps.append((cop, (w0 + ci,
                                           h0 + ctx["h_idx"][idx])))
            wid = self.add_op("wsum", [w0 + ci], u1 * k, u16 * k,
                              po * 8.0, deps)
            self.w_op[ci] = wid
            for _pi, _rho in sig:
                t1p = wallmodel.permute_wall(po, rank, rates1)
                t16p = wallmodel.permute_wall(po, rank, rates16)
                self.add_op("wperm", [w0 + ci], t1p, t16p, po * 8.0,
                            [(wid, ())], src=("wperm", ov))

        # ---- unclustered-item permutes with indicator bools
        # indicator xtra bool p: p >= chosen_item - sum(w_c containing)
        self.perm_ind = {}
        xtra_of = {}   # (kind, key, ov) -> xtra index
        clusters_of_item = defaultdict(list)
        for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
                enumerate(ctx["clusters"]):
            for kind, idx in ks:
                clusters_of_item[(kind, idx)].append(ci)

        def add_indicator(coeffs_pos, coeffs_neg):
            """p with p >= sum(pos) - sum(neg), p <= pos each,
            p <= 1 - neg each. Returns xtra index."""
            xi = self.ctx["n"] + len(self.xtra)
            self.xtra.append(xi)
            return xi

        for t, cjs in self.zcovers.items():
            ov, po = rep_pout[t]
            nn = nn_of(t)
            if nn == 0:
                continue
            rank = rep_meta.get(t, {}).get("rank", 0)
            xi = add_indicator(None, None)
            xtra_of[("z", t)] = xi
            self.xtra_rows.append(
                ("ind_z", xi, t, list(clusters_of_item.get(("z", t),
                                                           []))))
            for cj in cjs:
                rid = self.zroot.get((t, cj))
                if rid is None:
                    continue
                for _ in range(nn):
                    t1p = wallmodel.permute_wall(po, rank, rates1)
                    t16p = wallmodel.permute_wall(po, rank, rates16)
                    self.perm_ind.setdefault(t, []).append(
                        self.add_op("perm", [xi], t1p, t16p, po * 8.0,
                                    [(rid, (xi,))], src=("perm", ov)))
        for gi, g in enumerate(ctx["hvars"]):
            fsig = fam_sig.get(g)
            if not fsig:
                continue
            ovs = []
            for tt, _, _, _ in fam_ctx[g]:
                ov = rep_pout[tt][0]
                if ov not in ovs:
                    ovs.append(ov)
            for ov in ovs:
                po = next(rep_pout[tt][1] for tt, _, _, _ in fam_ctx[g]
                          if rep_pout[tt][0] == ov)
                rank = rep_meta.get(
                    next(tt for tt, _, _, _ in fam_ctx[g]
                         if rep_pout[tt][0] == ov), {}).get("rank", 0)
                xi = self.ctx["n"] + len(self.xtra)
                self.xtra.append(xi)
                self.xtra_rows.append(
                    ("ind_h", xi, h0 + gi,
                     list(clusters_of_item.get(("h", g), []))))
                cop = self.comb_op.get((g, ov))
                for _ in fsig:
                    t1p = wallmodel.permute_wall(po, rank, rates1)
                    t16p = wallmodel.permute_wall(po, rank, rates16)
                    self.add_op("perm", [xi], t1p, t16p, po * 8.0,
                                [(cop, (xi,))], src=("perm", ov))

        # ---- final lincomb per output (always present; linear size)
        self.final_op = {}
        outs = sorted({ov for ov, _ in rep_pout.values()})
        for ov in outs:
            po = next(po for _, (o2, po) in rep_pout.items() if o2 == ov)
            rank = max(rep_meta.get(t, {}).get("rank", 0)
                       for t in rep_pout if rep_pout[t][0] == ov)
            u1 = wallmodel.wall_add_unit(po, rank, rates1)
            u16 = wallmodel.wall_add_unit(po, rank, rates16)
            unit = u1
            s_lc = u1 / u16 if u16 > 0 else 1.0
            # arg-count linear form (exact, mirrors byte accounting):
            #   z: (1+nn) per cover var;  h: (1+|fsig|) or 1 per output;
            #   plain member evals: +1 per r var per non-id member;
            #   w: -(k-1)(1+m) per cluster
            size_terms = []   # (var, SECONDS per unit x unit count)
            for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
                if rep_pout[zt][0] == ov:
                    size_terms.append((nx + ny + j,
                                       u1 * (1 + nn_of(zt))))
            for gi, g in enumerate(ctx["hvars"]):
                if not any(rep_pout[tt][0] == ov
                           for tt, _, _, _ in fam_ctx[g]):
                    continue
                fsig = fam_sig.get(g)
                na = 1 + len(fsig) if fsig is not None else 1
                size_terms.append((h0 + gi, u1 * na))
            for (g, t, ci) in [k for k in self.rroot
                               if rep_pout[k[1]][0] == ov]:
                if fam_sig.get(g) is None:
                    meta = rep_meta.get(t)
                    nnm = sum(1 for _lt, pi in meta["members"][1:]
                              if not all(p == q for p, q in enumerate(pi))
                              ) if meta else 0
                    if nnm:
                        size_terms.append(
                            (r0 + ctx["r_idx"][(g, t, ci)], u1 * nnm))
            for ci, (ks, _sv, _sw, ov2, sig, _po, _r) in \
                    enumerate(ctx["clusters"]):
                if ov2 == ov:
                    size_terms.append(
                        (w0 + ci, -u1 * ((len(ks) - 1) * (1 + len(sig)))))
            deps = []
            for (t, cj), rid in self.zroot.items():
                if rep_pout[t][0] == ov:
                    deps.append((rid, (nx + ny + cj,)))
            for (g, o2), cid in self.comb_op.items():
                if o2 == ov:
                    deps.append((cid, (h0 + ctx["h_idx"][g],)))
            for ci2, wid in self.w_op.items():
                if ctx["clusters"][ci2][3] == ov:
                    deps.append((wid, (w0 + ci2,)))
            # permutes of THIS output only (over-broad cross-output
            # deps measured: gated the doubles final on singles
            # permutes, +74% on adc2); same for plain member evals
            for oi, o in enumerate(self.ops):
                if o["kind"] in ("perm", "wperm", "plain") and \
                        o.get("src") and o["src"][1] == ov:
                    deps.append((oi, (o["pres"][0],)))
            fid = self.add_op("final", [], 0.0, 0.0, po * 8.0, deps,
                              size_terms=size_terms, size_const=0.0,
                              size_s=s_lc, src=("final", ov))
            self.final_op[ov] = fid
        self.bc = []
        self._build_bicliques()
        self.base_n = self.ctx["n"]
        self.n_xtra = len(self.xtra)

    def _biclique_ops(self, ent):
        """Register the side-sum + combine ops for one biclique
        (Phase-2 mask hierarchy, layer 1). Presence of the sums =
        the activation bit; the combine likewise. Side values come
        from the formation machinery (candidate sigs) or tensors
        (singleton sides)."""
        ctx = self.ctx
        ext = self.ext
        rates1, rates16 = self.rates1, self.rates16
        bi = ent["bi"]
        ov = ent["ov"]
        r_ = ent["rank"]
        po = None
        for t, (o2, po2) in ctx["rep_pout"].items():
            if o2 == ov:
                po = po2
        va = ent.get("va")
        if va is None:
            return
        sums = {}
        for side, nodes in (("L", ent["left"]), ("R", ent["right"])):
            deps = []
            for n in nodes:
                sig = (ent["Ls"] if side == "L" else ent["Rs"])[n]
                if sig in ctx["candset"]:
                    for (yj, rid) in self.yroots_of_sig.get(sig, []):
                        deps.append((rid, (ent["ml" if side == "L"
                                             else "mr"][n],)))
            # variable-size lincomb: one unit per selected node
            _body, cfree, cdom = proto.canon_record(
                (ent["Ls"] if side == "L" else ent["Rs"])[nodes[0]])
            po_side = 1
            for l in cfree:
                po_side *= ext[cdom[l]]
            u1 = wallmodel.wall_add_unit(po_side, len(cfree), rates1)
            u16 = wallmodel.wall_add_unit(po_side, len(cfree), rates16)
            s_lc = u1 / u16 if u16 > 0 else 1.0
            size_terms = [(ent["ml" if side == "L" else "mr"][n], u1)
                          for n in nodes]
            out_b = 8.0 * po_side
            sums[side] = self.add_op(
                f"b{side}sum", [va], 0.0, 0.0, out_b, deps,
                size_terms=size_terms, size_const=u1,
                size_s=s_lc, src=(f"b{side}sum", bi, ov))
        sid_l, sid_r = sums["L"], sums["R"]
        # combine: einsum(left_sum, right_sum) -> range(rank)
        t1c = None
        Lsig = ent["Ls"][ent["left"][0]]
        Rsig = ent["Rs"][ent["right"][0]]
        _b1, cfreeL, cdomL = proto.canon_record(Lsig)
        _b2, cfreeR, cdomR = proto.canon_record(Rsig)
        comb_dom = dict(cdomL)
        comb_dom.update(cdomR)
        term0 = ent["pod"]["terms"][0]
        for p in range(r_):
            comb_dom[p] = term0["dom"][p]
        t1c = wallmodel.einsum_wall(
            [sorted(cfreeL), sorted(cfreeR)], list(range(r_)),
            comb_dom, ext, rates1, layout="clean_assumed")
        t16c = wallmodel.einsum_wall(
            [sorted(cfreeL), sorted(cfreeR)], list(range(r_)),
            comb_dom, ext, rates16, layout="clean_assumed")
        po = 1
        for p in range(r_):
            po *= ext[term0["dom"][p]]
        cid = self.add_op("bcomb", [va], t1c, t16c, 8.0 * po,
                          [(sid_l, ()), (sid_r, ())],
                          src=("bcomb", bi, ov))
        ent["comb_op"] = cid
        ent["sums"] = sums
        # one final-lincomb arg per active biclique
        fid = self.final_op.get(ov)
        if fid is not None:
            u1f = wallmodel.wall_add_unit(po, r_, rates1)
            self.ops[fid]["size_terms"].append((va, u1f))
            self.ops[fid]["deps"].append((cid, (va,)))

    def _build_bicliques(self):
        """Phase 2 (C-021): biclique mask-hierarchy layer-1 in the
        monolith. Per output: rank-one-consistent maximal bicliques of
        the term bipartition graph (biclique_gen — generation is
        unconditional; masks live only at selection). A biclique cover
        realizes term t as (left_sum x right_sum): two variable-size
        lincomb sums + one combine, exactly the family structure with
        BOTH sides summed (the additive layer stays; this ADDS the
        rectangular |left|>=2 factorizations). Emission: canonical side
        values from the formation machinery (or tensors for singleton
        sides); orbit signs folded into the rank-one deltas at
        generation."""
        ctx = self.ctx
        ext = self.ext
        rep_pout = ctx["rep_pout"] or {}
        for pod in self.bp["per_out"]:
            ov = pod["ov"]
            r_ = pod["rank"]
            tms = [self.bp["all_terms"][pod["rep_base"] + k]
                   for k in range(len(pod["groups"]))]
            graphs, bics, keyids, rens = biclique_gen.build_layer1(
                tms, ext)
            if not hasattr(self, "_brens"):
                self._brens = {}
            self._brens.update(rens)
            left_map = {k: {v: k2 for k2, v in g["left"].items()}
                        for k, g in graphs.items()}
            right_map = {k: {v: k2 for k2, v in g["right"].items()}
                         for k, g in graphs.items()}
            for b in bics:
                g = b["graph"]
                Ls = {v: k for k, v in g["left"].items()}
                Rs = {v: k for k, v in g["right"].items()}
                # side sig availability: formation (candidate) or
                # singleton tensor
                def side_ok(sig):
                    if sig in ctx["candset"]:
                        return True
                    body, _cf, _cd = proto.canon_record(sig)
                    return len(body) == 1
                if not all(side_ok(Ls[li]) for li in b["left"]):
                    continue
                if not all(side_ok(Rs[ri]) for ri in b["right"]):
                    continue
                bi = len(self.bc)
                ent = {
                    "ov": ov, "rank": r_, "left": b["left"],
                    "right": b["right"], "Ls": Ls, "Rs": Rs,
                    "alpha": b["alpha"], "beta": b["beta"],
                    "edges": b["edges"], "key": b["key"],
                    "keyids": keyids[b["key"]],
                    "terms": b["terms"], "pod": pod,
                    "bi": bi}
                # allocate bc vars inline (activation, masks, edges)
                ent["va"] = self.ctx["n"] + len(self.xtra)
                self.xtra.append(ent["va"])
                ent["ml"] = {}
                for li in ent["left"]:
                    ent["ml"][li] = self.ctx["n"] + len(self.xtra)
                    self.xtra.append(ent["ml"][li])
                ent["mr"] = {}
                for ri in ent["right"]:
                    ent["mr"][ri] = self.ctx["n"] + len(self.xtra)
                    self.xtra.append(ent["mr"][ri])
                ent["ce"] = {}
                for (li, ri, t, sc) in ent["edges"]:
                    ent["ce"][(li, ri, t)] = self.ctx["n"] + len(self.xtra)
                    self.xtra.append(ent["ce"][(li, ri, t)])
                self.bc.append(ent)
                self._biclique_ops(ent)

    # ----------------------------- solve
    def solve(self, fix_structure=False):
        ctx = self.ctx
        n0 = self.base_n
        nX = n0 + self.n_xtra
        model = cp_model.CpModel()
        X = [model.new_bool_var(f"X{i}") for i in range(nX)]

        # structure rows (1:1 transcription of the lattice ILP).
        # Exception: term-coverage rows (sum z + sum r == 1 per term)
        # are REPLACED by the extended coverage rows with biclique
        # edges (Phase 2) below.
        A = ctx["A_csr"] if "A_csr" in ctx else None
        import scipy.sparse as sp
        rows = ctx["rows"]
        nx_, ny_, nz_ = ctx["nx"], ctx["ny"], ctx["nz"]
        zr0, zr1 = nx_ + ny_, nx_ + ny_ + nz_
        rr0, rr1 = ctx["r0"], ctx["r0"] + ctx["nr"]
        cov_rows = []
        for rmat, lo, hi in zip(rows, ctx["lb"], ctx["ub"]):
            coo = sp.coo_matrix(rmat)
            cols = set(coo.col.tolist())
            is_cov = (abs(lo - 1.0) < 1e-12 and abs(hi - 1.0) < 1e-12
                      and cols and all(
                          (zr0 <= j < zr1) or (rr0 <= j < rr1)
                          for j in cols))
            if is_cov:
                cov_rows.append(rmat)
                continue
            expr = sum(int(round(v)) * X[j] for j, v in zip(coo.col,
                                                            coo.data))
            if lo > -np.inf:
                model.add(expr >= int(round(lo)))
            if hi < np.inf:
                model.add(expr <= int(round(hi)))
        # biclique rows (Phase 2, C-021): activation/masks/sharing/
        # formation linkage/coverage
        for ent in self.bc:
            va = ent["va"]
            for v in list(ent["ml"].values()) + list(ent["mr"].values()):
                model.add(X[v] <= X[va])
            model.add(X[va] <= sum(X[v] for v in ent["ml"].values()))
            model.add(X[va] <= sum(X[v] for v in ent["mr"].values()))
            model.add(sum(X[v] for v in ent["ce"].values()) >= 2 * X[va])
            for (li, ri, t), ce in ent["ce"].items():
                model.add(X[ce] <= X[va])
                model.add(X[ce] <= X[ent["ml"][li]])
                model.add(X[ce] <= X[ent["mr"][ri]])
                model.add(X[ce] >= X[va] + X[ent["ml"][li]]
                          + X[ent["mr"][ri]] - 2)
            # formation linkage: masked side sigs must be formed
            for side, nodes in (("ml", ent["left"]), ("mr", ent["right"])):
                for n in nodes:
                    sig = (ent["Ls"] if side == "ml"
                           else ent["Rs"])[n]
                    if sig in ctx["candset"]:
                        model.add(X[ent[side][n]] <= X[ctx["x_idx"][sig]])
        # extended coverage: sum z + sum r + sum biclique edges == 1
        # per term (replaces the transcribed coverage rows)
        # map term -> its original coverage row's z/r vars
        for rmat in cov_rows:
            coo = sp.coo_matrix(rmat)
            tvars = [(int(j), float(v)) for j, v in zip(coo.col,
                                                        coo.data)]
            # term index from any z var
            tt = None
            for j, _v in tvars:
                if zr0 <= j < zr1:
                    tt = ctx["zvars"][j - zr0][0]
                    break
            if tt is None:
                continue
            expr = sum(int(round(v)) * X[j] for j, v in tvars)
            pod = None
            for ent in self.bc:
                for (li, ri, t), ce in ent["ce"].items():
                    if t == tt:
                        expr = expr + X[ce]
            model.add(expr == 1)
        # xtra indicator channeling rows
        for rec in self.xtra_rows:
            if rec[0] == "ind_z":
                _t, xi, t, wcis = rec
                zvars = [nx_j for nx_j in ()]  # placeholder
                zsum = sum(X[ctx["nx"] + ctx["ny"] + j]
                           for j, (zt, _c, _w, _f)
                           in enumerate(ctx["zvars"]) if zt == t)
                model.add(X[xi] <= zsum)
                for wci in wcis:
                    model.add(X[xi] + X[ctx["w0"] + wci] <= 1)
                model.add(X[xi] >= zsum - sum(X[ctx["w0"] + wci]
                                              for wci in wcis))
            else:
                _t, xi, hidx, wcis = rec
                model.add(X[xi] <= X[hidx])
                for wci in wcis:
                    model.add(X[xi] + X[ctx["w0"] + wci] <= 1)
                model.add(X[xi] >= X[hidx] - sum(X[ctx["w0"] + wci]
                                                 for wci in wcis))
        # FLOP cap (Axis-1)
        if self.cap is not None:
            model.add(sum(int(ctx["cf"][j]) * X[j] for j in range(n0))
                      <= int(self.cap))

        # ---- scheduling layer
        nops = len(self.ops)
        horizon = int(sum(max(o["t1"], 1e-9) for o in self.ops)
                      * SCALE) + 10
        starts = []
        ends = []
        pres_b = []
        tivs, tdem = [], []
        self._qsel_vars = {}
        for oi, o in enumerate(self.ops):
            pres = model.new_bool_var(f"p{oi}")
            if o["pres"]:
                model.add_multiplication_equality(
                    pres, [X[i] for i in o["pres"]])
            else:
                model.add(pres == 1)
            pres_b.append(pres)
            s = model.new_int_var(0, horizon, f"s{oi}")
            e = model.new_int_var(0, horizon, f"e{oi}")
            starts.append(s)
            ends.append(e)
            model.add(s == 0).only_enforce_if(~pres)
            model.add(e == 0).only_enforce_if(~pres)
            if o["size_terms"] is not None:
                # linear-size op (S-sum / final lincomb): duration =
                # (const + sum c_v X_v) / throughput(s_lc, q), rounded
                # per term — per-quota optional intervals share s/e.
                s_lc = o["size_s"]
                qs = self.quotas(1.0, 1.0 / s_lc if s_lc else 1.0)
                qsel = []
                for q in qs:
                    thr = proto.bsp_throughput(s_lc, q, self.curve)
                    cq = max(0, int(round(o["size_const"] / thr
                                          * SCALE)))
                    terms_q = [(v, int(round(c / thr * SCALE)))
                               for v, c in o["size_terms"]]
                    sz = model.new_int_var(0, horizon, f"sz{oi}_{q}")
                    model.add(sz == cp_model.LinearExpr.weighted_sum(
                        [X[v] for v, _cc in terms_q],
                        [cc for _v, cc in terms_q]) + cq)
                    xq = model.new_bool_var(f"q{oi}_{q}")
                    iv = model.new_optional_interval_var(
                        s, sz, e, xq, f"iv{oi}_{q}")
                    tivs.append(iv)
                    tdem.append(q)
                    qsel.append((xq, sz))
                self._qsel_vars[oi] = [(xq, q, sz)
                                       for (xq, sz), q in
                                       zip(qsel, qs)]
                model.add(sum(xq for xq, _ in qsel) == pres)
                # end = start + active duration: enforced by the active
                # optional interval itself (they share s and e)
            elif o["fq"] is not None:
                q = o["fq"]
                d = self.dur_q(o["t1"], o["t16"], q)
                iv = model.new_optional_interval_var(
                    s, d, e, pres, f"iv{oi}")
                tivs.append(iv)
                tdem.append(q)
            else:
                qs = self.quotas(o["t1"], o["t16"])
                qsel = []
                for q in qs:
                    xq = model.new_bool_var(f"q{oi}_{q}")
                    d = self.dur_q(o["t1"], o["t16"], q)
                    iv = model.new_optional_interval_var(
                        s, d, s + d, xq, f"iv{oi}_{q}")
                    tivs.append(iv)
                    tdem.append(q)
                    qsel.append((xq, q, d))
                self._qsel_vars[oi] = qsel
                model.add(sum(xq for xq, _, _ in qsel) == pres)
                model.add(e == s + sum(xq * d for xq, _, d in qsel))
        # conditional precedence
        if not os.environ.get("MONO_NOPREC"):
            for oi, o in enumerate(self.ops):
                for (dep, cond) in o["deps"]:
                    lits = [pres_b[oi], pres_b[dep]] + [X[c] for c in cond]
                    model.add(ends[dep] <= starts[oi]).only_enforce_if(lits)
        # threads
        if not os.environ.get("MONO_NOTHREADS"):
            model.add_cumulative(tivs, tdem, P)
        # memory: value of op oi live [end, death), presence pres
        if self.memory and not os.environ.get("MONO_NOMEM"):
            consumers = defaultdict(list)
            for oi, o in enumerate(self.ops):
                for (dep, _cond) in o["deps"]:
                    consumers[dep].append(oi)
            mivs, mdem = [], []
            C_tmp = model.new_int_var(0, horizon, "Ctmp")
            for oi, o in enumerate(self.ops):
                if o["bytes"] <= 0:
                    continue
                death = model.new_int_var(0, horizon, f"d{oi}")
                ends_c = [ends[c] for c in consumers[oi]]
                model.add_max_equality(death, [ends[oi]] + ends_c)
                msz = model.new_int_var(0, horizon, f"msz{oi}")
                model.add(msz == death - ends[oi])
                miv = model.new_optional_interval_var(
                    ends[oi], msz, death, pres_b[oi],
                    f"m{oi}")
                mivs.append(miv)
                mdem.append(int(o["bytes"]))
            resident = int(ctx["resident_bytes"])
            model.add_cumulative(
                mivs, mdem,
                int(ctx["live_const"]) + int(
                    sum(o["bytes"] for o in self.ops)))
        # makespan
        C = model.new_int_var(0, horizon, "C")
        model.add_max_equality(C, ends)
        model.minimize(C)

        # steering: structure booleans first, take=1 first; hint = the
        # serial-objective ILP structure + k* quotas + the post-pass
        # makespan of the serial structure (recorded steering: seed
        # with the serial solution — improves fast; proving optimality
        # still needs the dual bound)
        model.add_decision_strategy(
            [X[i] for i in range(n0)], cp_model.CHOOSE_FIRST,
            cp_model.SELECT_MAX_VALUE)
        ser = proto.solve_problem(self.problem, self.ext)
        sol = ser["sol"]
        hint = np.zeros(n0)
        for i, s in enumerate(ctx["cand"]):
            hint[i] = 1 if s in sol["x"] else 0
        ymap = {(ys, _repr_key(cover)): j
                for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"])}
        for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
            hint[ctx["nx"] + j] = 1 if sol["y"].get(ys) == cover else 0
        for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
            hint[ctx["nx"] + ctx["ny"] + j] = \
                1 if sol["z"].get(zt) == cover else 0
        for j, g in enumerate(ctx["hvars"]):
            hint[ctx["h0"] + j] = 1 if g in sol["h"] else 0
        for j, (g, t, ci) in enumerate(ctx["rvars"]):
            hint[ctx["r0"] + j] = \
                1 if sol["r"].get((g, t, ci)) is not None and \
                sol["r"][(g, t, ci)] == ctx["r_cov"][(g, t)][ci][0] \
                else 0
        for ci in range(ctx["nw"]):
            ks = ctx["clusters"][ci][0]
            allc = all((idx in sol["z"]) if kind == "z"
                       else (idx in sol["h"]) for kind, idx in ks)
            hint[ctx["w0"] + ci] = 1 if allc else 0
        # s_sigma linkage vars: set iff a family with that sigma chosen
        # (the h <= s row; missing these made the fixed-serial-structure
        # test infeasible — measured)
        for j, g in enumerate(ctx["hvars"]):
            if g in sol["h"]:
                hint[ctx["s0"] + ctx["s_idx"][ctx["fam_sigma"][g]]] = 1
        for i in range(n0):
            model.add_hint(X[i], int(hint[i]))
        if os.environ.get("MONO_FIX_STRUCTURE"):
            for i in range(n0):
                model.add(X[i] == int(hint[i]))
        # quota hints at k* + makespan hint from the post-pass CP-SAT of
        # the serial structure (the steering's recorded seed)
        for oi, o in enumerate(self.ops):
            if oi in self._qsel_vars:
                s16 = o["t1"] / o["t16"] if o["t16"] > 0 else 1.0
                kstar = 16 if s16 > 1.0 else 1
                for xq, q, _d in self._qsel_vars[oi]:
                    model.add_hint(xq, 1 if q == min(
                        kstar, max(qq for _, qq, _ in
                                   self._qsel_vars[oi])) else 0)
        try:
            import sched_cpsat as scp
            prog_ser = proto.emit_global(ser, self.ext)
            steps, nn, deps, succ, out_b, tb, outputs = \
                scp.parse_dag(self.problem, prog_ser, self.ext)
            wallmodel.set_layout_mode("clean_assumed")
            _t1, _t16 = [], []
            for i, s_ in enumerate(steps):
                a, b, _t = scp.step_wall(s_, self.ext, self.rates1,
                                         self.rates16)
                _t1.append(a)
                _t16.append(b)
            s16 = [_t1[i] / _t16[i] if _t16[i] > 0 else 1.0
                   for i in range(nn)]
            from diag_parallel import kstar as _ks
            kst = [_ks(x) for x in s16]
            pp = scp.solve_rcpsp(nn, deps, succ, out_b, _t1, s16, kst,
                                 self.curve, None, None, 60)
            if pp.get("makespan_s"):
                model.add_hint(C, int(round(pp["makespan_s"] * SCALE)))
        except Exception as ex:
            print("hint: post-pass failed:", ex)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.random_seed = 0
        solver.parameters.num_workers = (1 if os.environ.get("MONO_DEBUG")
                                         else 8)
        st = solver.solve(model)
        res = {"status": str(st)}
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            res["makespan_s"] = solver.value(C) / SCALE
            res["bound_s"] = solver.best_objective_bound / SCALE
            res["chosen"] = [i for i in range(n0)
                             if solver.value(X[i]) > 0.5]
            self._sol = (solver, X, pres_b, starts, ends)
            if os.environ.get("MONO_DEBUG"):
                ctx2 = self.ctx
                for oi, o in enumerate(self.ops):
                    if solver.value(pres_b[oi]) > 0.5:
                        srct = o.get("src") or ("?", -1, -1, ())
                        kind, pv, si = srct[0], -1, -1
                        outl = srct[3] if len(srct) > 3 else srct[1:]
                        info = ""
                        if kind in ("y", "y_relay") and pv >= 0:
                            ys, cover, _w, _f = ctx2["yvars"][pv - ctx2["nx"]]
                            info = f"sig={str(ys)[:30]} coverblocks={len(cover)}"
                        elif kind in ("z", "z_relay") and pv >= 0:
                            zt = ctx2["zvars"][pv - ctx2["nx"] - ctx2["ny"]][0]
                            info = f"term={zt}"
                        print(f"  op{oi} {kind:9s} step{si} "
                              f"start={solver.value(starts[oi])/SCALE:.6f} "
                              f"end={solver.value(ends[oi])/SCALE:.6f} "
                              f"deps={sorted(set(d for d,_ in o['deps']))} "
                              f"{info} out={outl}")
        return res, solver, X

    # ----------------------------- emit + verify
    def emit_with_bicliques(self, prog, solver, X):
        """Splice active biclique covers into the emitted program:
        append side-sum lincombs + combines per active biclique and add
        each combine as a contribution to its output's final lincomb.
        (The biclique-covered terms were never z/r-covered, so
        emit_global left them out; this is the emission of the mask
        hierarchy's selections.)"""
        from fractions import Fraction
        ctx = self.ctx
        ext = self.ext
        values = prog["values"]
        # sig -> emitted value id map (formations are emitted first);
        # collision-check by (output labels, #inputs)
        _sigmap = {}
        for vi, v in enumerate(values):
            if "Einsum" not in v:
                continue
            code = v["Einsum"]["code"]
            key = tuple(code["output"])
            _sigmap.setdefault(key, []).append(vi)

        # sig -> emitted value id, by replaying emit_global's formation
        # section exactly (formations are emitted first, in sorted
        # factor-count order, so replay ids match the program's)
        _sig_ref = {}

        def _replay_formations(sol):
            scratch = []
            for s in sorted(sol["x"], key=lambda s: len(ctx["U"][s][
                    "cfactors"])):
                rec = ctx["U"][s]
                cover = sol["y"][s]
                used = frozenset().union(*(b[0] for b in cover)) \
                    if cover else frozenset()
                leaf_info = []
                fsign = 1
                for (idxs, subsig, _free, ren, bsgn) in cover:
                    fsign *= bsgn
                    bref, border = _sig_ref[subsig]
                    ren_inv = {v: k for k, v in ren.items()}
                    leaf_info.append((bref, tuple(ren_inv[c]
                                                  for c in border)))
                for i, (tid, ls) in enumerate(rec["cfactors"]):
                    if i not in used:
                        leaf_info.append(({"Tensor": tid}, tuple(ls)))
                ref, out = proto.emit_binary_tree(
                    scratch, leaf_info, list(rec["cfree"]), rec["cdom"],
                    ext, sign=fsign)
                _sig_ref[s] = (ref, out)

        def _sig_value(sig):
            if sig not in _sig_ref:
                _replay_formations(self._last_sol)
            return _sig_ref[sig][0]
        for ent in self.bc:
            if solver.value(X[ent["va"]]) < 0.5:
                continue
            ov = ent["ov"]
            pod = ent["pod"]
            r_ = ent["rank"]
            ent["_ops"] = []
            new_vals = []
            for side in ("L", "R"):
                sig_map = ent["Ls"] if side == "L" else ent["Rs"]
                mask = ent["ml"] if side == "L" else ent["mr"]
                coeffs = ent["alpha"] if side == "L" else ent["beta"]
                inputs, args, coeffs_out = [], [], []
                # shared frame = the FIRST selected sig's canonical
                # cfree/cdom; all sigs in a GraphKey share the free-label
                # pattern, so the sum's interface domains match
                # positionally (the family S-sum pattern)
                fname = "_frameL" if side == "L" else "_frameR"
                if not ent.get(fname):
                    for n2 in (ent["left"] if side == "L"
                               else ent["right"]):
                        if solver.value(X[mask[n2]]) >= 0.5:
                            _sig0 = sig_map[n2]
                            _body, cfree, cdom = proto.canon_record(
                                _sig0)
                            ent[fname] = (list(cfree), dict(cdom))
                            ent["_sig" + fname[6]] = _sig0
                            break
                frame, fdom = ent[fname]
                for n in ent["left"] if side == "L" else ent["right"]:
                    if solver.value(X[mask[n]]) < 0.5:
                        continue
                    sig = sig_map[n]
                    body, cfree, cdom = proto.canon_record(sig)
                    if len(body) == 1:
                        tid, ls = body[0]
                        sgn = proto.canon_full(
                            [body[0]], cdom, set(cfree))[2] \
                            if proto.SYMS else 1
                        ref = {"Tensor": tid}
                        cur = list(ls)
                        coeffs_out.append(Fraction(coeffs[n]) * sgn)
                    else:
                        ref = _sig_value(sig)
                        cur = list(cfree)
                        coeffs_out.append(Fraction(coeffs[n]))
                    # positional relabeling (the family's S-sum
                    # pattern): the lincomb reads each arg's axes
                    # positionally under the shared frame's ids — no
                    # permute needed; canonical orders correspond
                    # role-wise within a GraphKey
                    args.append(ref)
                    inputs.append(list(frame))
                vid = len(ent["_ops"])
                ent["_ops"].append({"LinComb": {
                    "coeff": [[c.numerator, c.denominator]
                              for c in coeffs_out],
                    "code": {"inputs": inputs,
                             "output": list(frame),
                             "domains": {str(l): fdom[l]
                                        for l in frame}},
                    "args": args}})
                new_vals.append(vid)
            cfreeL, cdomL = ent["_frameL"]
            cfreeR, cdomR = ent["_frameR"]
            tdom = {}
            for _tm in pod["terms"]:
                tdom.update(_tm["dom"])

            def _gin(frame, cdom, side, sig):
                """Returns (labels, label_doms) for the combine input:
                output-position canonical positions keep their term ids
                (pod output ids, pod dom); internal positions get a
                per-biclique synthetic id with the canonical position's
                domain."""
                # canonical position c in the frame: an output position
                # iff its ren maps to a pod output id (< r); internal
                # positions get a per-biclique synthetic id. The ren is
                # keyed by (key, side, sig) — rens from OTHER keys map
                # the same canonical positions to different term ids
                # (measured failure)
                ren = self._brens.get((ent["key"], side, sig), {})
                ren_inv = {v: k for k, v in ren.items()}
                # every canonical position maps to the first covered
                # term's term-space id via ren_inv (the family
                # first_ren_inv pattern); the renaming is
                # domain-preserving by canonicalization
                out = []
                outd = {}
                for c in frame:
                    tid = ren_inv.get(c, c)
                    out.append(tid)
                    outd[str(tid)] = tdom.get(tid, cdom[c])
                return out, outd

            ginL, domL = _gin(cfreeL, cdomL, "L",
                              ent.get("_sigL", ent["Ls"][ent["left"][0]]))
            ginR, domR = _gin(cfreeR, cdomR, "R",
                              ent.get("_sigR", ent["Rs"][ent["right"][0]]))
            comb_dom = dict(domL)
            comb_dom.update(domR)
            for p in range(r_):
                comb_dom[str(p)] = tdom[p]
            vidc = len(ent["_ops"])
            ent["_ops"].append({"Einsum": {
                "coeff": [1, 1],
                "code": {"inputs": [ginL, ginR],
                         "output": list(range(r_)),
                         "domains": comb_dom},
                "args": [{"Value": ("local", new_vals[0])},
                         {"Value": ("local", new_vals[1])}]}})
            ent["emit_cid"] = vidc
        # splice per output: insert each active biclique's ops BEFORE
        # its pod's final lincomb (programs must be topologically
        # ordered — appending after created forward refs, measured)
        by_pod = {}
        for ent in self.bc:
            if "emit_cid" not in ent:
                continue
            oi = [i for i, pod in enumerate(self.bp["per_out"])
                  if pod["ov"] == ent["ov"]][0]
            by_pod.setdefault(oi, []).append(ent)
        out_positions = sorted(prog["outputs"])
        insert_at = {}   # position -> list of (ops, combine_local_idx,
                         # final args to append)
        for oi, pos in enumerate(out_positions):
            if oi in by_pod:
                insert_at[pos] = by_pod[oi]
        new_values = []
        remap = {}
        pending = {}
        for pos in sorted(insert_at):
            pending[pos] = insert_at[pos]
        inserted_map = {}
        for old_i, v in enumerate(values):
            if old_i in pending:
                for ent in pending[old_i]:
                    base = len(new_values)
                    ent["_base"] = base
                    for oj, op in enumerate(ent["_ops"]):
                        new_values.append(op)
                        inserted_map[(ent["bi"], oj)] = base + oj
                    # renumber the inserted ops' internal Value refs
            remap[old_i] = len(new_values)
            if os.environ.get("SPLICE_DEBUG"):
                print(f"[splice] old {old_i} -> new {len(new_values)} "
                      f"(pending at {sorted(pending)})",
                      file=sys.stderr)
            new_values.append(v)
        # renumber remaining refs — ONCE each, tracked to avoid the
        # double-remap bug (an arg value that coincides with an old
        # index must not be remapped twice; measured: 71->74->77)
        done_refs = set()
        for nv, v in enumerate(new_values):
            key = "Einsum" if "Einsum" in v else "LinComb"
            for ai, a in enumerate(v[key]["args"]):
                if "Value" in a and (nv, ai) in done_refs and \
                        os.environ.get("SPLICE_DEBUG") and \
                        a["Value"] in remap:
                    print(f"[renumber-SKIP] nv={nv} ai={ai} would re-remap "
                          f"{a['Value']} -> {remap[a['Value']]}",
                          file=sys.stderr)
                if "Value" in a and (nv, ai) not in done_refs and \
                        a["Value"] in remap:
                    if os.environ.get("SPLICE_DEBUG") and a["Value"] > 60:
                        print(f"[renumber] nv={nv} ai={ai}: "
                              f"{a['Value']} -> {remap[a['Value']]}",
                              file=sys.stderr)
                    a["Value"] = remap[a["Value"]]
                    done_refs.add((nv, ai))
        # THEN resolve local refs of the inserted blocks (must run
        # AFTER the global pass so they aren't re-remapped)
        for ent in self.bc:
            base = ent.get("_base")
            if base is None:
                continue
            for oj in range(len(ent["_ops"])):
                nv = base + oj
                key = "Einsum" if "Einsum" in new_values[nv] \
                    else "LinComb"
                for a in new_values[nv][key]["args"]:
                    if "Value" in a and isinstance(a["Value"], tuple):
                        a["Value"] = base + a["Value"][1]
        # patch final lincombs (now at remapped positions)
        for oi, ents in ((oi2, by_pod.get(oi2)) for oi2 in by_pod):
            pos = out_positions[oi]
            fin = remap[pos]
            for ent in ents:
                cid_new = inserted_map[(ent["bi"], ent["emit_cid"])]
                d = new_values[fin]["LinComb"]
                d["coeff"].append([1, 1])
                d["code"]["inputs"].append(list(range(ent["rank"])))
                d["args"].append({"Value": cid_new})
        prog["values"] = new_values
        prog["outputs"] = [remap[p] for p in prog["outputs"]]
        return new_values

    # ----------------------------- emit + verify
    def emit_and_check(self, chosen):
        ctx = self.ctx
        nx, ny = ctx["nx"], ctx["ny"]
        h0, r0 = ctx["h0"], ctx["r0"]
        cs = set(chosen)
        sol = {
            "fam_ctx": ctx["fam_ctx"],
            "fam_sig": ctx["fam_sig"],
            "x": {s for i, s in enumerate(ctx["cand"]) if i in cs},
            "y": {ys: cover for j, (ys, cover, _w, _f)
                  in enumerate(ctx["yvars"]) if nx + j in cs},
            "z": {t: cover for j, (t, cover, _w, _f)
                  in enumerate(ctx["zvars"]) if nx + ny + j in cs},
            "h": {g for j, g in enumerate(ctx["hvars"]) if h0 + j in cs},
            "r": {ctx["rvars"][j]: ctx["r_cov"][(g, t)][ci][0]
                  for j, (g, t, ci) in enumerate(ctx["rvars"])
                  if r0 + j in cs},
        }
        pack = {"sol": sol, "U": ctx["U"], "all_terms": self.bp[
            "all_terms"], "per_out": self.bp["per_out"]}
        prog = proto.emit_global(pack, self.ext)
        self._last_sol = sol
        return prog


def _repr_key(cover):
    return str(cover)


def main():
    prob_name = sys.argv[1]
    curve = sys.argv[2] if len(sys.argv) > 2 else "ramp"
    timelimit = float(sys.argv[3]) if len(sys.argv) > 3 else 600
    cap_ratio = float(sys.argv[4]) if len(sys.argv) > 4 else 1.05
    mono = Mono(prob_name, {0: 16, 1: 64}, curve=curve,
                cap_ratio=cap_ratio, time_limit=timelimit)
    print(f"ops: {len(mono.ops)}, base vars: {mono.base_n}, "
          f"xtra indicators: {mono.n_xtra}")
    res, solver, X = mono.solve()
    print(f"status {res['status']}")
    if "makespan_s" in res:
        print(f"makespan {res['makespan_s']:.6f}s "
              f"(bound {res['bound_s']:.6f}s)")
        prog = mono.emit_and_check(res["chosen"])
        prog["values"] = mono.emit_with_bicliques(prog, solver, X)
        cpath = os.path.join(HERE, "out",
                             f"{prob_name}_mono_{curve}.json")
        json.dump(prog, open(cpath, "w"))
        ok = harness_check(
            f"{ROOT}/benches/chemistry/{prob_name}.json", cpath)
        flops = proto.price_candidate(prog, {0: 16, 1: 64})
        tr, _, _ = proto.traffic_candidate(prog, {0: 16, 1: 64})
        print(f"oracle {ok}  flops {flops} "
              f"(ratio {flops/mono.grist_flops:.4f}, cap "
              f"{mono.cap:.4g})  traffic {tr/2**20:.1f}MB")
        # consistency gate: post-pass CP-SAT of the SAME emitted DAG —
        # the monolith's internal makespan must not beat the true
        # optimum of its own structure (a lower monolith value = a
        # model leak; the relay/edge lessons of the mp3 debug cycle)
        import sched_cpsat as scp
        from diag_parallel import kstar as _ks
        steps, nn, deps, succ, out_b, tb, outputs = scp.parse_dag(
            mono.problem, prog, mono.ext)
        wallmodel.set_layout_mode("clean_assumed")
        _t1, _t16 = [], []
        for i, s_ in enumerate(steps):
            a, b, _t = scp.step_wall(s_, mono.ext, mono.rates1,
                                     mono.rates16)
            _t1.append(a)
            _t16.append(b)
        s16 = [_t1[i] / _t16[i] if _t16[i] > 0 else 1.0
               for i in range(nn)]
        pp = scp.solve_rcpsp(nn, deps, succ, out_b, _t1, s16,
                             [_ks(x) for x in s16], curve, None, None,
                             120)
        print(f"post-pass of emitted DAG: {pp.get('makespan_s'):.6f}s "
              f"({pp['status']})  vs monolith {res['makespan_s']:.6f}s "
              f"-> ratio {res['makespan_s']/pp.get('makespan_s'):.4f} "
              f"(<1.0 would be a model leak)")


if __name__ == "__main__":
    main()
