#!/usr/bin/env python3
"""egraph.py — C-024 unified e-graph proof-of-concept.

A PARALLEL module (proto.py is NOT edited — the C-023 session works
there). One recursive procedure builds the whole factorization space
as an e-graph:

  bipartition terms -> intern halves as e-classes by fingerprint
  (canonical sig; product nodes AND binary e-nodes appear for free)
  -> group bipartitions by GraphKey -> maximal bicliques WITHIN groups
  only (structure-pruned, never raw-graph, never saving-pruned;
  biclique_gen) -> realize bicliques as side-sum e-classes + a combine
  e-node -> recurse into the side-sum expressions (remains stay at
  their layer) -> depth cap -> base case atoms (raw tensor leaves).

Fingerprint interning everywhere: shared side-sums / shared product
halves merge into one e-class; dedup is what keeps the hierarchy a
DAG, not a tree.

EXTRACTION (ILP, HiGHS only): x per e-class, y per e-node (posted
prices, shape-determined FLOPs/bytes/wall), y_B + side masks per
biclique (e = va AND ml AND mr, exact linearization); constraints:
C1 one recipe per extracted class, C2 closure (y_e <= x_child),
C3 term coverage exactly once (own chain OR biclique membership),
C4 activation threshold >= 2 + support-containment + per-term/node
factor-disjointness. Self-check is a hard gate (model == emitted
accounting, C-020 machinery: flops/traffic/live deltas == 0).

EMISSION: the extracted subgraph IS the program (binary e-nodes ->
Einsum steps; sum e-nodes -> LinComb steps); harness verify + oracle
on every emitted candidate.

GATES: G1 completeness (the scoreboard structures are reachable —
verified by mapping proto's own solution into the e-graph var space,
all rows satisfied, objective equal), G2 extraction parity with the
scoreboard (mp3 0.656 / ccd 0.992 / ccsd 0.935 / adc2 1.000) with
self-check delta == 0 and oracle green, G3 biclique value on ccsd's
rectangles.

Reference implementations: gristmill-rewrites src/biclique/
(graph.rs/mod.rs/search.rs) and biclique_gen.py (layer-1 additive
generator, already in this style). Orbit-ride/cluster/pricing
semantics mirror proto.build_global_biclique (C-023) exactly so the
parity gate is meaningful.

Known POC restrictions (recorded, not silent):
- layer-2 recursion is PER PARENT SIDE (a layer-2 combine mixing two
  parents' nodes is unattributable — the kernel's global B2 works
  because it is a sequential rewrite; joint selection needs the
  per-side granularity). Cross-parent sharing of node PRODUCTS still
  flows through the interned e-classes.
- rank_one_decompose requires integral alpha ratios (mirrors
  biclique_gen; a false rejection is a completeness loss, sound).
"""

import json
import os
import subprocess
import sys
import time as time_mod
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix, vstack

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402  (read-only reuse: canon, pricing, emission utils)
import biclique_gen  # noqa: E402
import wallmodel  # noqa: E402

SYN_BASE = 900000  # synthetic label namespace for biclique frames


def _bytes_of(labels, dom, ext):
    p = 1
    for l in labels:
        p *= ext[dom[l]]
    return 8.0 * p


# =====================================================================
# e-graph core: classes interned by canonical-sig fingerprint
# =====================================================================

class EGraph:
    """Classes = canonical sigs (proto.canon_full fingerprints).
    Class record: {"sig", "body", "cfree", "cdom", "leaf", "nfac",
    "recipes"}. Leaf classes (single factor, no internal contraction)
    are free (raw tensor reads; no x var). Non-leaf classes get x +
    one binary e-node per unordered bipartition of the canonical
    factors; single-factor classes with an internal contraction get
    one unary reduce e-node.

    Binary e-node (recipe) record:
      {"cls", "ca", "cb", "sgn", "la", "lb", "out",
       "flop", "wall", "bytes", "ttime", "inl3", "live", "term"}
    childref = ("leaf", tid, labels tuple)
             | ("cls", cid, ren, sgn)   ren: parent-ns label -> child
                                         canonical id; the emitted
                                         child value's axes are
                                         sorted(child cfree)."""

    def __init__(self, ext, rates):
        self.ext = ext
        self.rates = rates
        self.cid_of = {}
        self.classes = []
        self.recipes = []
        self._work = []

    def intern(self, sig):
        cid = self.cid_of.get(sig)
        if cid is not None:
            return cid
        body, cfree, cdom = proto.canon_record(sig)
        nlab = len(sig[0])
        leaf = len(body) == 1 and len(cfree) == nlab
        cid = len(self.classes)
        self.cid_of[sig] = cid
        self.classes.append({"sig": sig, "body": body, "cfree": cfree,
                             "cdom": cdom, "leaf": leaf,
                             "nfac": len(body), "recipes": []})
        if not leaf:
            self._work.append(cid)
        return cid

    def drain(self):
        """Generate e-nodes for every interned non-leaf class
        (children intern recursively; terminates — children are
        strict factor subsets)."""
        while self._work:
            cid = self._work.pop()
            rec = self.classes[cid]
            if rec["recipes"]:
                continue
            if rec["nfac"] == 1:
                self._reduce_recipe(cid)
            else:
                self._binary_recipes(cid)

    def _child(self, facs, dom, free):
        """One side of a split: raw leaf or interned class. Returns
        (childref, free label set (parent ns), sign)."""
        labs = {l for _, ls in facs for l in ls}
        if len(facs) == 1 and labs <= set(free):
            tid, ls = facs[0]
            return ("leaf", tid, tuple(ls)), frozenset(labs), 1
        sig, ren, sgn = proto.canon_full(facs, dom, free)
        cid = self.intern(sig)
        return ("cls", cid, ren, sgn), frozenset(free), sgn

    def step_price(self, la, lb, out, dom):
        """(flop, wall, bytes, traffic_time, in_l3, live) of one
        binary einsum step. Wall mirrors einsum_wall's clean_assumed
        2-input branch: max(step_wall_sets, dispatch)."""
        ext, rates = self.ext, self.rates
        flop = proto.step_cost([la, lb], out, dom, ext)
        wall = max(wallmodel.step_wall_sets(la, lb, out, dom, ext, rates),
                   rates.dispatch)
        bb = _bytes_of(la, dom, ext) + _bytes_of(lb, dom, ext) + \
            _bytes_of(out, dom, ext)
        max_rank = max(len(out), len(la), len(lb))
        if max_rank >= 5:
            bw = rates.bw_hi_in if bb <= rates.l3_bytes else rates.bw_hi_out
        else:
            bw = rates.bw_lo_in if bb <= rates.l3_bytes else rates.bw_lo_out
        return (flop, wall, bb, bb / bw,
                bb if bb <= rates.l3_bytes else 0.0,
                _bytes_of(out, dom, ext))

    def unary_price(self, ls, out, dom, sgn=1):
        """Single-input einsum (permute/reduce); mirrors einsum_wall's
        single-input branch. Returns the price tuple; a no-op alias
        (identical orders AND sign +1) prices zero and emits nothing."""
        ext, rates = self.ext, self.rates
        flop = proto.step_cost([list(ls)], out, dom, ext)
        if list(ls) == list(out) and sgn == 1:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        bb = _bytes_of(ls, dom, ext) + _bytes_of(out, dom, ext)
        if len(out) >= 5:
            bw = rates.bw_hi_in if bb <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            bw = rates.bw_view
        wall = bb / bw
        if len(out) >= 3:
            wall = max(wall, rates.step_floor_hi)
        max_rank = max(len(out), len(ls))
        if max_rank >= 5:
            tbw = rates.bw_hi_in if bb <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            tbw = rates.bw_lo_in if bb <= rates.l3_bytes else rates.bw_lo_out
        return (flop, wall, bb, bb / tbw,
                bb if bb <= rates.l3_bytes else 0.0,
                _bytes_of(out, dom, ext))

    def _binary_recipes(self, cid):
        rec = self.classes[cid]
        body, cfree, cdom = rec["body"], rec["cfree"], rec["cdom"]
        k = len(body)
        out = sorted(cfree)
        for mask in range(1, 1 << k):
            if not (mask & 1):
                continue            # unordered: factor 0 always in A
            A = [body[i] for i in range(k) if (mask >> i) & 1]
            B = [body[i] for i in range(k) if not (mask >> i) & 1]
            if not B:
                continue
            labsA = {l for _, ls in A for l in ls}
            labsB = {l for _, ls in B for l in ls}
            freeA = labsA & (labsB | set(cfree))
            freeB = labsB & (labsA | set(cfree))
            ca, la, sa = self._child(A, cdom, freeA)
            cb_, lb, sb = self._child(B, cdom, freeB)
            f, w, bb, tt, il3, lv = self.step_price(sorted(la), sorted(lb),
                                                    out, cdom)
            rid = len(self.recipes)
            self.recipes.append({
                "cls": cid, "ca": ca, "cb": cb_, "sgn": sa * sb,
                "la": sorted(la), "lb": sorted(lb), "out": out,
                "splitA": frozenset(i for i in range(k)
                                    if (mask >> i) & 1),
                "flop": f, "wall": w, "bytes": bb, "ttime": tt,
                "inl3": il3, "live": lv, "term": None, "dom": cdom})
            rec["recipes"].append(rid)

    def _reduce_recipe(self, cid):
        rec = self.classes[cid]
        body, cfree, cdom = rec["body"], rec["cfree"], rec["cdom"]
        tid, ls = body[0]
        out = sorted(cfree)
        f, w, bb, tt, il3, lv = self.unary_price(ls, out, cdom)
        rid = len(self.recipes)
        self.recipes.append({
            "cls": cid, "ca": ("leaf", tid, tuple(ls)), "cb": None,
            "sgn": 1, "la": list(ls), "lb": None, "out": out,
            "flop": f, "wall": w, "bytes": bb, "ttime": tt,
            "inl3": il3, "live": lv, "term": None, "dom": cdom})
        rec["recipes"].append(rid)


def term_recipes(eg, t, term):
    """All unordered binary splits of a rep term's written factors;
    children intern in the e-graph. Output order = 0..r-1 (the
    definition's, not canonical)."""
    facs = term["factors"]
    k = len(facs)
    r = term["rank"]
    dom = term["dom"]
    outpos = set(range(r))
    recs = []
    if k == 1:
        tid, ls = facs[0]
        out = list(range(r))
        f, w, bb, tt, il3, lv = eg.unary_price(ls, out, dom)
        recs.append({"cls": None, "term": t,
                     "ca": ("leaf", tid, tuple(ls)), "cb": None, "sgn": 1,
                     "la": list(ls), "lb": None, "out": out,
                     "flop": f, "wall": w, "bytes": bb, "ttime": tt,
                     "inl3": il3, "live": lv, "dom": dom})
        return recs
    for mask in range(1, 1 << k):
        if not (mask & 1):
            continue
        A = [facs[i] for i in range(k) if (mask >> i) & 1]
        B = [facs[i] for i in range(k) if not (mask >> i) & 1]
        if not B:
            continue
        labsA = {l for _, ls in A for l in ls}
        labsB = {l for _, ls in B for l in ls}
        freeA = labsA & (labsB | outpos)
        freeB = labsB & (labsA | outpos)
        ca, la, sa = eg._child(A, dom, freeA)
        cb_, lb, sb = eg._child(B, dom, freeB)
        f, w, bb, tt, il3, lv = eg.step_price(sorted(la), sorted(lb),
                                              list(range(r)), dom)
        recs.append({"cls": None, "term": t, "ca": ca, "cb": cb_,
                     "sgn": sa * sb, "la": sorted(la), "lb": sorted(lb),
                     "out": list(range(r)),
                     "splitA": frozenset(i for i in range(k)
                                         if (mask >> i) & 1),
                     "flop": f, "wall": w,
                     "bytes": bb, "ttime": tt, "inl3": il3, "live": lv,
                     "dom": dom})
    # alias e-node: the WHOLE term body as one shared class (proto's
    # single-block cover — ccsd_lambda's optimum uses it). The term
    # value = the class value read through the renaming (no-op when
    # the canonical order is already the output order).
    fsig, fren, fsgn = proto.canon_full(facs, dom, outpos)
    fcid = eg.intern(fsig)
    if not eg.classes[fcid]["leaf"]:
        fren_inv = {v: kk for kk, v in fren.items()}
        _b, fcfree, _d = proto.canon_record(fsig)
        in_order = [fren_inv[c] for c in sorted(fcfree)]
        f, w, bb, tt, il3, lv = eg.unary_price(in_order,
                                               list(range(r)), dom,
                                               sgn=fsgn)
        recs.append({"cls": None, "term": t, "alias": True,
                     "ca": ("cls", fcid, fren, fsgn), "cb": None,
                     "sgn": fsgn, "la": in_order, "lb": None,
                     "out": list(range(r)),
                     "flop": f, "wall": w, "bytes": bb, "ttime": tt,
                     "inl3": il3, "live": lv, "dom": dom})
    return recs


# =====================================================================
# layer-2 recursion: bicliques of side-sum expressions
# =====================================================================

def _frame_index(roles_sorted, role, occ):
    k = 0
    for i, r2 in enumerate(roles_sorted):
        if r2 == role:
            if k == occ:
                return i
            k += 1
    raise RuntimeError("frame index not found")


def _side_items(nodes, sigs, roles, frame, weight_of):
    """Splittable-node items of one biclique side: per node, the
    canonical record + the fp map (node canonical free position ->
    parent frame position) + the node's side coefficient."""
    items = []
    for nd in nodes:
        sig = sigs[nd]
        body, cfree, cdom = proto.canon_record(sig)
        if len(body) < 2:
            continue
        roles_c = roles[nd]
        occ = {}
        fp = []
        for pos in range(len(cfree)):
            role = roles_c[pos]
            kk = occ.get(role, 0)
            occ[role] = kk + 1
            fp.append(_frame_index(frame, role, kk))
        items.append({"node": nd, "sig": sig, "body": body,
                      "cfree": cfree, "cdom": cdom,
                      "fp": fp, "w": weight_of(nd)})
    return items


def build_layer2(eg, b, side):
    """Layer-2 bicliques over one side of a layer-1 biclique b.

    Items = the side's splittable nodes (nfac >= 2), weight = the
    node's side coeff (alpha for L, beta for R). Node halves intern
    as e-classes (fingerprint dedup). GraphKey = (sorted left roles,
    sorted right roles, contracted pairing) with roles in the PARENT
    frame: ("f", parent frame position) for external axes, ("c", dom)
    for node-internal contracted axes. BK within groups only;
    rank-one filter over w = weight * s_A * s_B (sub-rectangles
    hereditary). Returns a list of B2 descriptors."""
    if side == "L":
        nodes, sigs, roles = b["left"], b["sigsL"], b["rolesL"]
        frame = b["key"][0]
        weight_of = lambda nd: b["alpha"][nd]  # noqa: E731
    else:
        nodes, sigs, roles = b["right"], b["sigsR"], b["rolesR"]
        frame = b["key"][1]
        weight_of = lambda nd: b["beta"][nd]  # noqa: E731

    items = _side_items(nodes, sigs, roles, frame, weight_of)
    out = _bicliques_over_items(eg, items)
    for d in out:
        d["side"] = side
    return out


def _bicliques_over_items(eg, items):
    """The recursive step: GraphKey-grouped bipartition graphs over
    one side-expression's items -> maximal bicliques BK-within-groups
    -> rank-one filter. Returns descriptors (without parent info).
    Node halves intern as e-classes (fingerprint dedup)."""
    if len(items) < 2:
        return []

    graphs = {}
    for it in items:
        body, cfree, cdom = it["body"], it["cfree"], it["cdom"]
        cfpos = {c: j for j, c in enumerate(cfree)}
        k = len(body)
        for mask in range(1, 1 << k):
            if not (mask & 1):
                continue
            A = [body[i] for i in range(k) if (mask >> i) & 1]
            B = [body[i] for i in range(k) if not (mask >> i) & 1]
            if not B:
                continue
            labsA = {l for _, ls in A for l in ls}
            labsB = {l for _, ls in B for l in ls}
            freeA = labsA & (labsB | set(cfree))
            freeB = labsB & (labsA | set(cfree))
            sigA, renA, sA = proto.canon_full(A, cdom, freeA)
            sigB, renB, sB = proto.canon_full(B, cdom, freeB)
            cidA, cidB = eg.intern(sigA), eg.intern(sigB)
            _bA, cfA, _dA = proto.canon_record(sigA)
            _bB, cfB, _dB = proto.canon_record(sigB)
            renA_inv = {v: kk for kk, v in renA.items()}
            renB_inv = {v: kk for kk, v in renB.items()}

            def role_of(l):
                if l in cfpos:
                    return ("f", it["fp"][cfpos[l]])
                return ("c", cdom[l])

            rolesA_c = tuple(role_of(renA_inv[c]) for c in cfA)
            rolesB_c = tuple(role_of(renB_inv[c]) for c in cfB)
            rolesA = tuple(sorted(rolesA_c))
            rolesB = tuple(sorted(rolesB_c))

            def occ_of(roles_c, j):
                role = roles_c[j]
                return sum(1 for j2 in range(j) if roles_c[j2] == role)

            pairing = []
            for l in sorted((labsA & labsB) - set(cfree)):
                cA, cB = renA[l], renB[l]
                jA = list(cfA).index(cA)
                jB = list(cfB).index(cB)
                fiA = _frame_index(rolesA, rolesA_c[jA],
                                   occ_of(rolesA_c, jA))
                fiB = _frame_index(rolesB, rolesB_c[jB],
                                   occ_of(rolesB_c, jB))
                pairing.append((fiA, fiB))
            pairing = tuple(sorted(pairing))
            key = (rolesA, rolesB, pairing)
            gph = graphs.setdefault(key, {"left": {}, "right": {},
                                          "node_roles": {},
                                          "edges": defaultdict(
                                              lambda: {"items": {}})})
            akey = (sigA, rolesA_c)
            bkey = (sigB, rolesB_c)
            ai = gph["left"].setdefault(akey, len(gph["left"]))
            bi = gph["right"].setdefault(bkey, len(gph["right"]))
            gph["node_roles"][("L", ai)] = rolesA_c
            gph["node_roles"][("R", bi)] = rolesB_c
            gph["edges"][(ai, bi)]["items"][it["node"]] = {
                "w": it["w"] * sA * sB}
    for g in graphs.values():
        for ek, e in list(g["edges"].items()):
            byw = defaultdict(list)
            for nd, d in e["items"].items():
                byw[d["w"]].append(nd)
            if len(byw) > 1:
                keep = max(byw.values(), key=len)
                e["items"] = {nd: e["items"][nd] for nd in keep}
    graphs = {k: g for k, g in graphs.items() if g["edges"]}

    out = []
    for key, g in graphs.items():
        L = sorted(g["left"].values())
        R = sorted(g["right"].values())
        adj = defaultdict(set)
        for (ai, bi) in g["edges"]:
            adj[("L", ai)].add(("R", bi))
            adj[("R", bi)].add(("L", ai))
        for bl, br in biclique_gen._maximal_bicliques(L, R, adj):
            bl, br = sorted(bl), sorted(br)
            if len(bl) < 2 and len(br) < 2:
                continue
            edges_cov = [(ai, bi, nd, d["w"]) for ai in bl for bi in br
                         for nd, d in sorted(
                             g["edges"].get((ai, bi),
                                            {"items": {}})["items"].items())]
            if not edges_cov:
                continue
            dec = biclique_gen.rank_one_decompose(
                [(ai, bi, w) for ai, bi, _nd, w in edges_cov], bl, br)
            if dec is None:
                continue
            al, bratios = dec
            out.append({"key": key,
                        "left": bl, "right": br, "graph": g,
                        "alpha": al, "beta": bratios,
                        "edges": [(ai, bi, nd)
                                  for ai, bi, nd, _w in edges_cov]})
    return out


# =====================================================================
# the joint ILP
# =====================================================================

class Builder:
    def __init__(self, bp, ext, depth=2):
        self.bp = bp
        self.ext = ext
        self.depth = depth
        self.rates = proto.wall_rates()
        self.eg = EGraph(ext, self.rates)
        self.terms = bp["all_terms"]
        self.rep_meta = bp["rep_meta"]
        self.rep_pout = bp["rep_pout"]
        self.rep_orbit = bp["rep_orbit"]
        self.vars = {}
        self.n = 0
        self.c, self.cf, self.cb, self.ct, self.cbi, self.live = \
            [], [], [], [], [], []
        self.rows, self.lb, self.ub = [], [], []
        self.term_recs = []       # flat term recipe records
        self._trecs = {}          # t -> [rid]
        self.y_term = {}
        self.y_cls = {}
        self.x_cls = {}
        self.bics = []
        self.b2s = []

    def var(self, key, c=0.0, cf=0.0, cb=0.0, ct=0.0, cbi=0.0, live=0.0):
        i = self.n
        self.vars[key] = i
        self.n += 1
        self.c.append(c)
        self.cf.append(cf)
        self.cb.append(cb)
        self.ct.append(ct)
        self.cbi.append(cbi)
        self.live.append(live)
        return i

    def row(self, terms, lo, hi):
        # stored as a coefficient dict; materialized at solve time
        # (vars are created interleaved with rows, so n is not final
        # here)
        self.rows.append(dict(terms))
        self.lb.append(lo)
        self.ub.append(hi)

    def _t(self, bytes_, rank):
        rates = self.rates
        if rank >= 5:
            bw = rates.bw_hi_in if bytes_ <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            bw = rates.bw_lo_in if bytes_ <= rates.l3_bytes \
                else rates.bw_lo_out
        return bytes_ / bw

    def _acc(self, b, rank):
        """(cb, ct, cbi) triple for b bytes at rank (diagnostic split;
        negative deltas pass through like C-020's acc)."""
        return b, self._t(b, rank), \
            b if b <= self.rates.l3_bytes else 0.0

    def build(self, bic_filter=None):
        t0 = time_mod.time()
        terms = self.terms
        ext = self.ext
        rates = self.rates

        # ---- term recipes (children intern into the e-graph)
        for t, term in enumerate(terms):
            po = self.rep_pout[t][1]
            rank = self.rep_meta[t]["rank"]
            nn = sum(1 for _lt, pi in self.rep_meta[t]["members"][1:]
                     if not all(p == q for p, q in enumerate(pi)))
            addw = wallmodel.wall_add_unit(po, rank, rates)
            permw = wallmodel.permute_wall(po, rank, rates)
            ids = []
            for rec in term_recipes(self.eg, t, term):
                # rep-level constants (C-023 z accounting, charged per
                # chosen recipe — exactly one when prod-covered)
                rec["wall"] += addw * (1 + nn) + permw * nn
                rec["flop"] += po * (1 + nn)
                rec["bytes"] += po * 8.0 * (1 + nn) + po * 16.0 * nn
                rec["ttime"] += self._t(po * 8.0 * (1 + nn), rank) \
                    + self._t(po * 16.0 * nn, rank)
                b1 = po * 8.0 * (1 + nn)
                b2 = po * 16.0 * nn
                rec["inl3"] += (b1 if b1 <= rates.l3_bytes else 0.0) + \
                    (b2 if b2 <= rates.l3_bytes else 0.0)
                rec["live"] += po * 8.0 * nn
                rid = len(self.term_recs)
                rec["_rid"] = rid
                self.term_recs.append(rec)
                ids.append(rid)
            self._trecs[t] = ids

        # ---- layer-1 bicliques per pod (C-023 universe; identical
        # generator inputs => identical objects)
        pods = defaultdict(list)
        for t in range(len(terms)):
            pods[self.rep_pout[t][0]].append(t)
        for ov, tlist in sorted(pods.items()):
            tlist = sorted(tlist)
            local_terms = [terms[t] for t in tlist]
            c_eff = [self.rep_orbit[t][0] for t in tlist]
            _graphs, blist, _ = biclique_gen.build_layer1(
                local_terms, ext, c_eff=c_eff)
            for b in blist:
                g = b["graph"]
                sigsL = {li: k[0] for k, li in g["left"].items()}
                rolesL = {li: k[1] for k, li in g["left"].items()}
                sigsR = {ri: k[0] for k, ri in g["right"].items()}
                rolesR = {ri: k[1] for k, ri in g["right"].items()}
                by_class = defaultdict(list)
                for (li, ri, tl, w) in b["edges"]:
                    tg = tlist[tl]
                    by_class[self.rep_orbit[tg][1]].append((li, ri, tl, w))
                classes = {sigK: edges for sigK, edges in by_class.items()
                           if sigK is not None}
                if not classes:
                    continue
                bic = {"ov": ov, "key": b["key"],
                       "left": b["left"], "right": b["right"],
                       "sigsL": sigsL, "sigsR": sigsR,
                       "rolesL": rolesL, "rolesR": rolesR,
                       "alpha": b["alpha"], "beta": b["beta"],
                       "classes": classes,
                       "rank": local_terms[0]["rank"],
                       "tlist": tlist, "cidL": {}, "cidR": {}}
                for li, sig in sigsL.items():
                    bic["cidL"][li] = self.eg.intern(sig)
                for ri, sig in sigsR.items():
                    bic["cidR"][ri] = self.eg.intern(sig)
                self.bics.append(bic)
        if bic_filter is not None:
            self.bics = [bb for bb in self.bics if bic_filter(bb)]
        self.eg.drain()

        # ---- layer-2 recursion (depth cap)
        if self.depth >= 2:
            for bi, b in enumerate(self.bics):
                for side in ("L", "R"):
                    for b2 in build_layer2(self.eg, b, side):
                        g = b2["graph"]
                        b2["sigsA"] = {ai: k[0]
                                       for k, ai in g["left"].items()}
                        b2["sigsB"] = {bj: k[0]
                                       for k, bj in g["right"].items()}
                        b2["bic"] = bi
                        b2["b2i"] = len(self.b2s)
                        self.b2s.append(b2)
            self.eg.drain()

        # ---- layer-3 recursion: bicliques of layer-2 side sums
        self.b3s = []
        if self.depth >= 3:
            for b2 in self.b2s:
                g = b2["graph"]
                for side in ("L", "R"):
                    sigs = b2["sigsA"] if side == "L" else b2["sigsB"]
                    nodes = b2["left"] if side == "L" else b2["right"]
                    roles = {nd: g["node_roles"][(side, nd)]
                             for nd in nodes}
                    frame = b2["key"][0] if side == "L" else b2["key"][1]
                    wmap = b2["alpha"] if side == "L" else b2["beta"]
                    items = _side_items(nodes, sigs, roles, frame,
                                        lambda nd: wmap[nd])
                    for d in _bicliques_over_items(self.eg, items):
                        d["side"] = side
                        d["parent"] = b2["b2i"]
                        d["b3i"] = len(self.b3s)
                        gg = d["graph"]
                        d["sigsA"] = {ai: k[0]
                                      for k, ai in gg["left"].items()}
                        d["sigsB"] = {bj: k[0]
                                      for k, bj in gg["right"].items()}
                        self.b3s.append(d)
            self.eg.drain()

        self._build_vars_rows()
        self.t_build = time_mod.time() - t0
        return self

    def _frame_doms(self, b, side):
        frame = b["key"][0] if side == "L" else b["key"][1]
        tdom = {}
        for tl in b["tlist"]:
            tdom.update(self.terms[tl]["dom"])
        return {role: (tdom[role[1]] if role[0] == "out" else role[1])
                for role in frame}

    def _build_vars_rows(self):
        terms, ext, rates = self.terms, self.ext, self.rates
        eg = self.eg
        b2_by_side = defaultdict(list)
        for b2 in self.b2s:
            b2_by_side[(b2["bic"], b2["side"])].append(b2["b2i"])
        b3_by_side = defaultdict(list)
        for b3 in self.b3s:
            b3_by_side[(b3["parent"], b3["side"])].append(b3["b3i"])

        # x per non-leaf class, y per class e-node
        for cid, rec in enumerate(eg.classes):
            if not rec["leaf"]:
                self.x_cls[cid] = self.var(("x", cid))
        for rid, rec in enumerate(eg.recipes):
            self.y_cls[rid] = self.var(
                ("y", rid), c=rec["wall"], cf=rec["flop"],
                cb=rec["bytes"], ct=rec["ttime"], cbi=rec["inl3"],
                live=rec["live"])
        # y per term recipe (rep-level constants folded at build)
        for rid, rec in enumerate(self.term_recs):
            self.y_term[rid] = self.var(
                ("yt", rid), c=rec["wall"], cf=rec["flop"],
                cb=rec["bytes"], ct=rec["ttime"], cbi=rec["inl3"],
                live=rec["live"])

        # C1: one recipe per extracted class
        for cid, xi in self.x_cls.items():
            self.row([(xi, 1.0)]
                     + [(self.y_cls[r], -1.0)
                        for r in eg.classes[cid]["recipes"]], 0.0, 0.0)
        # C2: closure y <= x_child (class and term e-nodes)
        def closure_rows(yi, rec):
            for ch in (rec["ca"], rec["cb"]):
                if ch is not None and ch[0] == "cls" \
                        and not eg.classes[ch[1]]["leaf"]:
                    self.row([(yi, 1.0), (self.x_cls[ch[1]], -1.0)],
                             -np.inf, 0.0)
        for rid, rec in enumerate(eg.recipes):
            closure_rows(self.y_cls[rid], rec)
        for rid, rec in enumerate(self.term_recs):
            closure_rows(self.y_term[rid], rec)

        # ---- layer-1 biclique vars (C-023 pricing mirrored)
        for bi, b in enumerate(self.bics):
            r_ = b["rank"]
            po = self.rep_pout[b["tlist"][0]][1]
            _bL, cfreeL, cdomL = proto.canon_record(
                b["sigsL"][b["left"][0]])
            _bR, cfreeR, cdomR = proto.canon_record(
                b["sigsR"][b["right"][0]])
            pL = pR = 1
            for cid_ in cfreeL:
                pL *= ext[cdomL[cid_]]
            for cid_ in cfreeR:
                pR *= ext[cdomR[cid_]]
            pc = 1
            for role in b["key"][0]:
                if role[0] == "ctr":
                    pc *= ext[role[1]]
            has_contr = 1 if any(role[0] == "ctr" for role in b["key"][0]) \
                else 0
            comb_flop = (1 + has_contr) * pc * po
            pcomb = pc * po
            comb_wall = 2.0 * pcomb / rates.r_gemm if has_contr else \
                3.0 * pcomb * 8.0 / rates.bw_mul
            uL = wallmodel.wall_add_unit(pL, len(cfreeL), rates)
            uR = wallmodel.wall_add_unit(pR, len(cfreeR), rates)
            rankL, rankR = len(cfreeL), len(cfreeR)
            b["_pL"], b["_pR"], b["_po"] = pL, pR, po
            b["_comb_flop"] = comb_flop
            b["_uL"], b["_uR"] = uL, uR
            b["_rankL"], b["_rankR"] = rankL, rankR

            cbv = -(pL + pR) * 8.0 + (pL + pR + po) * 8.0 + po * 8.0
            b["va"] = self.var(
                ("va", bi),
                c=comb_wall + wallmodel.wall_add_unit(po, r_, rates)
                - uL - uR,
                cf=float(comb_flop + po - pL - pR),
                cb=cbv, ct=self._t(cbv, r_),
                cbi=cbv if cbv <= rates.l3_bytes else 0.0,
                live=po * 8.0)
            for side, pS, uS, rankS in (("L", pL, uL, rankL),
                                        ("R", pR, uR, rankR)):
                cbq = 2 * pS * 8.0
                b["q" + side] = self.var(
                    ("q", bi, side), c=uS, cf=0.0,
                    cb=cbq, ct=self._t(cbq, rankS),
                    cbi=cbq if cbq <= rates.l3_bytes else 0.0,
                    live=pS * 8.0)
            b["ml"] = {}
            for li in b["left"]:
                cbm = pL * 8.0
                b["ml"][li] = self.var(
                    ("ml", bi, li), c=uL, cf=float(pL),
                    cb=cbm, ct=self._t(cbm, rankL),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b["mr"] = {}
            for ri in b["right"]:
                cbm = pR * 8.0
                b["mr"][ri] = self.var(
                    ("mr", bi, ri), c=uR, cf=float(pR),
                    cb=cbm, ct=self._t(cbm, rankR),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b["u"] = {}
            for sigK in b["classes"]:
                m = len(sigK)
                pw = wallmodel.permute_wall(po, r_, rates)
                cbu = 2 * po * 8.0 * m + po * 8.0 * m
                b["u"][sigK] = self.var(
                    ("u", bi, sigK),
                    c=m * (wallmodel.wall_add_unit(po, r_, rates) + pw),
                    cf=float(m * po),
                    cb=cbu, ct=self._t(cbu, r_),
                    cbi=cbu if cbu <= rates.l3_bytes else 0.0,
                    live=po * 8.0 * m)
            b["e"] = {}
            for sigK, edges in b["classes"].items():
                for (li, ri, tl, w) in edges:
                    b["e"][(li, ri, b["tlist"][tl])] = self.var(
                        ("e", bi, li, ri, b["tlist"][tl]))

        # ---- layer-2 vars and rows
        for b2 in self.b2s:
            b2i = b2["b2i"]
            bi = b2["bic"]
            b = self.bics[bi]
            side = b2["side"]
            pS = b["_pL"] if side == "L" else b["_pR"]
            uS = b["_uL"] if side == "L" else b["_uR"]
            rankS = b["_rankL"] if side == "L" else b["_rankR"]
            rolesL2, rolesR2, pairing = b2["key"]
            fdom = self._frame_doms(b, side)
            pframe = b["key"][0] if side == "L" else b["key"][1]
            pos_dom = [fdom[rl] for rl in pframe]
            b2["_pos_dom"] = pos_dom

            def rd(role):
                # role ("f", fp): domain of parent frame position fp;
                # role ("c", dom): node-internal contracted, dom direct
                return pos_dom[role[1]] if role[0] == "f" else role[1]
            pL2 = pR2 = pc2 = 1
            for role in rolesL2:
                pL2 *= ext[rd(role)]
                if role[0] == "c":
                    pc2 *= ext[rd(role)]
            for role in rolesR2:
                pR2 *= ext[rd(role)]
            has2 = 1 if pc2 > 1 or any(role[0] == "c"
                                       for role in rolesL2) else 0
            comb_flop2 = (1 + has2) * pc2 * pS
            pcomb2 = pc2 * pS
            comb_wall2 = 2.0 * pcomb2 / rates.r_gemm if has2 else \
                3.0 * pcomb2 * 8.0 / rates.bw_mul
            uL2 = wallmodel.wall_add_unit(pL2, len(rolesL2), rates)
            uR2 = wallmodel.wall_add_unit(pR2, len(rolesR2), rates)
            b2["_pL"], b2["_pR"] = pL2, pR2
            b2["_uL"], b2["_uR"] = uL2, uR2
            b2["_comb_flop"] = comb_flop2
            b2["_pS"] = pS
            cbv2 = -(pL2 + pR2) * 8.0 + (pL2 + pR2 + pS) * 8.0 + pS * 8.0
            b2["va"] = self.var(
                ("va2", b2i),
                c=comb_wall2 - uL2 - uR2 + uS,
                cf=float(comb_flop2 - pL2 - pR2 + pS),
                cb=cbv2, ct=self._t(cbv2, rankS),
                cbi=cbv2 if cbv2 <= rates.l3_bytes else 0.0,
                live=pS * 8.0)
            for s2, p2, u2, rk2 in (("L", pL2, uL2, len(rolesL2)),
                                     ("R", pR2, uR2, len(rolesR2))):
                cbq = 2 * p2 * 8.0
                b2["q" + s2] = self.var(
                    ("q2", b2i, s2), c=u2, cf=0.0,
                    cb=cbq, ct=self._t(cbq, rk2),
                    cbi=cbq if cbq <= rates.l3_bytes else 0.0,
                    live=p2 * 8.0)
            b2["ml"] = {}
            for ai in b2["left"]:
                cbm = pL2 * 8.0
                b2["ml"][ai] = self.var(
                    ("ml2", b2i, ai), c=uL2, cf=float(pL2),
                    cb=cbm, ct=self._t(cbm, len(rolesL2)),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b2["mr"] = {}
            for bj in b2["right"]:
                cbm = pR2 * 8.0
                b2["mr"][bj] = self.var(
                    ("mr2", b2i, bj), c=uR2, cf=float(pR2),
                    cb=cbm, ct=self._t(cbm, len(rolesR2)),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b2["e"] = {}
            for (ai, bj, nd) in b2["edges"]:
                b2["e"][(ai, bj, nd)] = self.var(
                    ("e2", b2i, ai, bj, nd), c=-uS, cf=-float(pS),
                    cb=-pS * 8.0, ct=-self._t(pS * 8.0, rankS),
                    cbi=(-pS * 8.0) if pS * 8.0 <= rates.l3_bytes else 0.0)

        # ---- layer-3 vars (bicliques of layer-2 side sums)
        for b3 in self.b3s:
            b3i = b3["b3i"]
            b2 = self.b2s[b3["parent"]]
            pside = b3["side"]
            pS3 = b2["_pL"] if pside == "L" else b2["_pR"]
            uS3 = b2["_uL"] if pside == "L" else b2["_uR"]
            rankS3 = len(b2["key"][0] if pside == "L"
                         else b2["key"][1])
            rolesL3, rolesR3, pairing3 = b3["key"]
            pos_dom2 = b2["_pos_dom"]
            frame2p = b2["key"][0] if pside == "L" else b2["key"][1]

            def rd3(role, _pd=pos_dom2, _f2=frame2p):
                # ("f", i): position i in the parent b2 side's frame;
                # resolve that frame role through the L1 domains
                if role[0] == "f":
                    r2 = _f2[role[1]]
                    return _pd[r2[1]] if r2[0] == "f" else r2[1]
                # ("c", dom): node-internal contracted
                return role[1]
            pL3 = pR3 = pc3 = 1
            for role in rolesL3:
                pL3 *= ext[rd3(role)]
                if role[0] == "c":
                    pc3 *= ext[rd3(role)]
            for role in rolesR3:
                pR3 *= ext[rd3(role)]
            has3 = 1 if any(role[0] == "c" for role in rolesL3) else 0
            comb_flop3 = (1 + has3) * pc3 * pS3
            pcomb3 = pc3 * pS3
            comb_wall3 = 2.0 * pcomb3 / rates.r_gemm if has3 else \
                3.0 * pcomb3 * 8.0 / rates.bw_mul
            uL3 = wallmodel.wall_add_unit(pL3, len(rolesL3), rates)
            uR3 = wallmodel.wall_add_unit(pR3, len(rolesR3), rates)
            b3["_pL"], b3["_pR"] = pL3, pR3
            b3["_uL"], b3["_uR"] = uL3, uR3
            b3["_comb_flop"] = comb_flop3
            b3["_pS"] = pS3
            cbv3 = -(pL3 + pR3) * 8.0 + (pL3 + pR3 + pS3) * 8.0 \
                + pS3 * 8.0
            b3["va"] = self.var(
                ("va3", b3i),
                c=comb_wall3 - uL3 - uR3 + uS3,
                cf=float(comb_flop3 - pL3 - pR3 + pS3),
                cb=cbv3, ct=self._t(cbv3, rankS3),
                cbi=cbv3 if cbv3 <= rates.l3_bytes else 0.0,
                live=pS3 * 8.0)
            for s3, p3, u3, rk3 in (("L", pL3, uL3, len(rolesL3)),
                                     ("R", pR3, uR3, len(rolesR3))):
                cbq = 2 * p3 * 8.0
                b3["q" + s3] = self.var(
                    ("q3", b3i, s3), c=u3, cf=0.0,
                    cb=cbq, ct=self._t(cbq, rk3),
                    cbi=cbq if cbq <= rates.l3_bytes else 0.0,
                    live=p3 * 8.0)
            b3["ml"] = {}
            for ai in b3["left"]:
                cbm = pL3 * 8.0
                b3["ml"][ai] = self.var(
                    ("ml3", b3i, ai), c=uL3, cf=float(pL3),
                    cb=cbm, ct=self._t(cbm, len(rolesL3)),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b3["mr"] = {}
            for bj in b3["right"]:
                cbm = pR3 * 8.0
                b3["mr"][bj] = self.var(
                    ("mr3", b3i, bj), c=uR3, cf=float(pR3),
                    cb=cbm, ct=self._t(cbm, len(rolesR3)),
                    cbi=cbm if cbm <= rates.l3_bytes else 0.0)
            b3["e"] = {}
            for (ai, bj, nd) in b3["edges"]:
                b3["e"][(ai, bj, nd)] = self.var(
                    ("e3", b3i, ai, bj, nd), c=-uS3, cf=-float(pS3),
                    cb=-pS3 * 8.0, ct=-self._t(pS3 * 8.0, rankS3),
                    cbi=(-pS3 * 8.0) if pS3 * 8.0 <= rates.l3_bytes
                    else 0.0)

        # ---- layer-1 biclique rows
        for bi, b in enumerate(self.bics):
            va = b["va"]
            eis = list(b["e"].values())
            self.row([(va, 2.0)] + [(ei, -1.0) for ei in eis],
                     -np.inf, 0.0)
            self.row([(va, 1.0)] + [(b["ml"][li], -1.0)
                                    for li in b["left"]], -np.inf, 0.0)
            self.row([(va, 1.0)] + [(b["mr"][ri], -1.0)
                                    for ri in b["right"]], -np.inf, 0.0)
            for li in b["left"]:
                self.row([(b["ml"][li], 1.0), (va, -1.0)], -np.inf, 0.0)
            for ri in b["right"]:
                self.row([(b["mr"][ri], 1.0), (va, -1.0)], -np.inf, 0.0)
            for sigK, edges in b["classes"].items():
                ui = b["u"][sigK]
                for (li, ri, tl, w) in edges:
                    ei = b["e"][(li, ri, b["tlist"][tl])]
                    for other in (va, b["ml"][li], b["mr"][ri], ui):
                        self.row([(ei, 1.0), (other, -1.0)],
                                 -np.inf, 0.0)
                    self.row([(ei, 1.0), (va, -1.0),
                              (b["ml"][li], -1.0), (b["mr"][ri], -1.0)],
                             -2.0, np.inf)
            # q = [args >= 2]; args = sum m (plain) or the routed
            # expression when the side has layer-2 bicliques
            for side, qv, mvars in (
                    ("L", b["qL"], [b["ml"][li] for li in b["left"]]),
                    ("R", b["qR"], [b["mr"][ri] for ri in b["right"]])):
                b2is = b2_by_side.get((bi, side), [])
                if not b2is:
                    Nside = len(mvars)
                    self.row([(qv, 2.0)] + [(mv, -1.0) for mv in mvars],
                             -np.inf, 0.0)
                    self.row([(qv, -float(Nside - 1))]
                             + [(mv, 1.0) for mv in mvars], -np.inf, 1.0)
                else:
                    routed_eis = []
                    for b2i in b2is:
                        routed_eis += list(self.b2s[b2i]["e"].values())
                    va2s = [self.b2s[b2i]["va"] for b2i in b2is]
                    Nmax = len(mvars) + len(b2is)
                    self.row([(qv, 2.0)] + [(mv, -1.0) for mv in mvars]
                             + [(ei, 1.0) for ei in routed_eis]
                             + [(v, -1.0) for v in va2s], -np.inf, 0.0)
                    self.row([(qv, -float(Nmax - 1))]
                             + [(mv, 1.0) for mv in mvars]
                             + [(ei, -1.0) for ei in routed_eis]
                             + [(v, 1.0) for v in va2s], -np.inf, 1.0)
            for sigK, ui in b["u"].items():
                self.row([(ui, 1.0), (va, -1.0)], -np.inf, 0.0)
            self.row([(ui, 1.0) for ui in b["u"].values()], -np.inf, 1.0)
            # formation linkage: masked side nodes must be formed —
            # unless routed to a layer-2 combine (which reads the
            # node's HALVES, not the node)
            for li in b["left"]:
                cid = b["cidL"][li]
                if cid in self.x_cls:
                    routed = []
                    for b2i in b2_by_side.get((bi, "L"), []):
                        routed += [ei for (ai, bj, nd), ei in
                                   self.b2s[b2i]["e"].items() if nd == li]
                    self.row([(b["ml"][li], 1.0), (self.x_cls[cid], -1.0)]
                             + [(ei, -1.0) for ei in routed]
                             + [], -np.inf, 0.0)
                    # note: x >= m - sum(e2) implemented as
                    # m - x - sum(e2) <= 0
            for ri in b["right"]:
                cid = b["cidR"][ri]
                if cid in self.x_cls:
                    routed = []
                    for b2i in b2_by_side.get((bi, "R"), []):
                        routed += [ei for (ai, bj, nd), ei in
                                   self.b2s[b2i]["e"].items() if nd == ri]
                    self.row([(b["mr"][ri], 1.0), (self.x_cls[cid], -1.0)]
                             + [(ei, -1.0) for ei in routed],
                             -np.inf, 0.0)

        for b2 in self.b2s:
            b2i = b2["b2i"]
            bi = b2["bic"]
            b = self.bics[bi]
            side = b2["side"]
            pm = b["ml"] if side == "L" else b["mr"]
            va2 = b2["va"]
            eis = list(b2["e"].values())
            self.row([(va2, 2.0)] + [(ei, -1.0) for ei in eis],
                     -np.inf, 0.0)
            self.row([(va2, 1.0)] + [(b2["ml"][ai], -1.0)
                                     for ai in b2["left"]], -np.inf, 0.0)
            self.row([(va2, 1.0)] + [(b2["mr"][bj], -1.0)
                                     for bj in b2["right"]], -np.inf, 0.0)
            for ai in b2["left"]:
                self.row([(b2["ml"][ai], 1.0), (va2, -1.0)], -np.inf, 0.0)
            for bj in b2["right"]:
                self.row([(b2["mr"][bj], 1.0), (va2, -1.0)], -np.inf, 0.0)
            for (ai, bj, nd) in b2["edges"]:
                ei = b2["e"][(ai, bj, nd)]
                for other in (va2, b2["ml"][ai], b2["mr"][bj], pm[nd]):
                    self.row([(ei, 1.0), (other, -1.0)], -np.inf, 0.0)
                self.row([(ei, 1.0), (va2, -1.0), (b2["ml"][ai], -1.0),
                          (b2["mr"][bj], -1.0)], -2.0, np.inf)
            for s2, qv, mvars in (
                    ("L", b2["qL"], [b2["ml"][ai] for ai in b2["left"]]),
                    ("R", b2["qR"], [b2["mr"][bj] for bj in b2["right"]])):
                b3is = b3_by_side.get((b2i, s2), [])
                if not b3is:
                    Nside = len(mvars)
                    self.row([(qv, 2.0)] + [(mv, -1.0) for mv in mvars],
                             -np.inf, 0.0)
                    self.row([(qv, -float(Nside - 1))]
                             + [(mv, 1.0) for mv in mvars], -np.inf, 1.0)
                else:
                    routed_eis = []
                    for b3i in b3is:
                        routed_eis += list(self.b3s[b3i]["e"].values())
                    va3s = [self.b3s[b3i]["va"] for b3i in b3is]
                    Nmax = len(mvars) + len(b3is)
                    self.row([(qv, 2.0)] + [(mv, -1.0) for mv in mvars]
                             + [(ei, 1.0) for ei in routed_eis]
                             + [(v, -1.0) for v in va3s], -np.inf, 0.0)
                    self.row([(qv, -float(Nmax - 1))]
                             + [(mv, 1.0) for mv in mvars]
                             + [(ei, -1.0) for ei in routed_eis]
                             + [(v, 1.0) for v in va3s], -np.inf, 1.0)
            # formation linkage: masked halves must be formed — unless
            # routed into a layer-3 combine (x >= m2 - sum e3)
            for ai in b2["left"]:
                cid = eg.cid_of[b2["sigsA"][ai]]
                if cid in self.x_cls:
                    routed = []
                    for b3i in b3_by_side.get((b2i, "L"), []):
                        routed += [ei for (a2, b2_, nd), ei in
                                   self.b3s[b3i]["e"].items()
                                   if nd == ai]
                    self.row([(b2["ml"][ai], 1.0),
                              (self.x_cls[cid], -1.0)]
                             + [(ei, -1.0) for ei in routed],
                             -np.inf, 0.0)
            for bj in b2["right"]:
                cid = eg.cid_of[b2["sigsB"][bj]]
                if cid in self.x_cls:
                    routed = []
                    for b3i in b3_by_side.get((b2i, "R"), []):
                        routed += [ei for (a2, b2_, nd), ei in
                                   self.b3s[b3i]["e"].items()
                                   if nd == bj]
                    self.row([(b2["mr"][bj], 1.0),
                              (self.x_cls[cid], -1.0)]
                             + [(ei, -1.0) for ei in routed],
                             -np.inf, 0.0)

        # per-node routing disjointness (within and across B2s of one
        # parent side): a node is direct or routed exactly once
        routed = defaultdict(list)
        for b2 in self.b2s:
            for (ai, bj, nd), ei in b2["e"].items():
                routed[(b2["bic"], b2["side"], nd)].append(ei)
        for _key, eis in routed.items():
            self.row([(ei, 1.0) for ei in eis], -np.inf, 1.0)

        # ---- layer-3 rows
        for b3 in self.b3s:
            b3i = b3["b3i"]
            b2 = self.b2s[b3["parent"]]
            pm = b2["ml"] if b3["side"] == "L" else b2["mr"]
            va3 = b3["va"]
            eis = list(b3["e"].values())
            self.row([(va3, 2.0)] + [(ei, -1.0) for ei in eis],
                     -np.inf, 0.0)
            self.row([(va3, 1.0)] + [(b3["ml"][ai], -1.0)
                                     for ai in b3["left"]], -np.inf, 0.0)
            self.row([(va3, 1.0)] + [(b3["mr"][bj], -1.0)
                                     for bj in b3["right"]], -np.inf, 0.0)
            for ai in b3["left"]:
                self.row([(b3["ml"][ai], 1.0), (va3, -1.0)], -np.inf, 0.0)
            for bj in b3["right"]:
                self.row([(b3["mr"][bj], 1.0), (va3, -1.0)], -np.inf, 0.0)
            for (ai, bj, nd) in b3["edges"]:
                ei = b3["e"][(ai, bj, nd)]
                for other in (va3, b3["ml"][ai], b3["mr"][bj], pm[nd]):
                    self.row([(ei, 1.0), (other, -1.0)], -np.inf, 0.0)
                self.row([(ei, 1.0), (va3, -1.0), (b3["ml"][ai], -1.0),
                          (b3["mr"][bj], -1.0)], -2.0, np.inf)
            for s3, qv, mvars in (
                    ("L", b3["qL"], [b3["ml"][ai] for ai in b3["left"]]),
                    ("R", b3["qR"], [b3["mr"][bj] for bj in b3["right"]])):
                Nside = len(mvars)
                self.row([(qv, 2.0)] + [(mv, -1.0) for mv in mvars],
                         -np.inf, 0.0)
                self.row([(qv, -float(Nside - 1))]
                         + [(mv, 1.0) for mv in mvars], -np.inf, 1.0)
            for ai in b3["left"]:
                cid = eg.cid_of[b3["sigsA"][ai]]
                if cid in self.x_cls:
                    self.row([(b3["ml"][ai], 1.0),
                              (self.x_cls[cid], -1.0)], -np.inf, 0.0)
            for bj in b3["right"]:
                cid = eg.cid_of[b3["sigsB"][bj]]
                if cid in self.x_cls:
                    self.row([(b3["mr"][bj], 1.0),
                              (self.x_cls[cid], -1.0)], -np.inf, 0.0)

        # per-half routing disjointness at level 3
        routed3 = defaultdict(list)
        for b3 in self.b3s:
            for (ai, bj, nd), ei in b3["e"].items():
                routed3[(b3["parent"], b3["side"], nd)].append(ei)
        for _key, eis in routed3.items():
            self.row([(ei, 1.0) for ei in eis], -np.inf, 1.0)

        # ---- C3: term coverage exactly once (own chain OR biclique
        # membership)
        for t in range(len(terms)):
            yis = [self.y_term[rid] for rid in self._trecs[t]]
            eis = [ei for b in self.bics
                   for (li, ri, tg), ei in b["e"].items() if tg == t]
            self.row([(yi, 1.0) for yi in yis]
                     + [(ei, 1.0) for ei in eis], 1.0, 1.0)

        # ---- clusters (C-012/C-016, mirrored from C-023)
        self.clusters = []
        p_out_of = {ov: po for tt, (ov, po) in self.rep_pout.items()}
        items_by_out = defaultdict(list)
        for t in range(len(terms)):
            sig = self.rep_orbit.get(t, (None, None))[1]
            if sig:
                items_by_out[self.rep_pout[t][0]].append(("z", t, sig))
        for bi, b in enumerate(self.bics):
            for sigK in b["classes"]:
                if sigK:
                    items_by_out[b["ov"]].append(("b", (bi, sigK), sigK))
        for ov, items in items_by_out.items():
            rank_ov = next((self.rep_meta[tt]["rank"]
                            for tt, (o2, _po) in self.rep_pout.items()
                            if o2 == ov), 0)
            for ks, sig in proto.orbit_clusters(
                    [((it[0], it[1]), it[2]) for it in items]):
                k, m = len(ks), len(sig)
                po = p_out_of[ov]
                saving = (k - 1) * m * po
                saving_wall = (k - 1) * m * \
                    wallmodel.wall_add_unit(po, rank_ov, rates)
                tr = po * 8.0 * ((k + 1) - (k - 1) * (1 + m)
                                 - 2 * (k - 1) * m)
                lv = po * 8.0 * ((1 + m) - k * m)
                wi = self.var(("w", len(self.clusters)),
                              c=-saving_wall, cf=-float(saving),
                              cb=tr, ct=self._t(tr, rank_ov),
                              cbi=tr if tr <= rates.l3_bytes else 0.0,
                              live=lv)
                self.clusters.append((ks, sig, ov, wi))
        for ks, sig, ov, wi in self.clusters:
            for kind, idx in ks:
                if kind == "z":
                    self.row([(wi, 1.0)]
                             + [(self.y_term[rid], -1.0)
                                for rid in self._trecs[idx]],
                             -np.inf, 0.0)
                else:
                    self.row([(wi, 1.0),
                              (self.bics[idx[0]]["u"][idx[1]], -1.0)],
                             -np.inf, 0.0)

        # constants (C-020 accounting)
        tb = {}
        for term in terms:
            for tid, ls in term["factors"]:
                tb[tid] = max(tb.get(tid, 0.0),
                              _bytes_of(ls, term["dom"], ext))
        self.resident_bytes = sum(tb.values())
        self.traffic_const = sum(8.0 * po for po in p_out_of.values())
        self.live_const = self.resident_bytes + self.traffic_const
        self.flop_const = float(sum(p_out_of.values()))

        self.c = np.array(self.c)
        self.cf = np.array(self.cf)
        self.cb = np.array(self.cb)
        self.ct = np.array(self.ct)
        self.cbi = np.array(self.cbi)
        self.live = np.array(self.live)

        # G1 lookup indexes: (cid, A-factor-idxs) -> class recipe;
        # (t, A-factor-idxs) -> term recipe
        self.recipe_by_split = {}
        for rid, rec in enumerate(eg.recipes):
            if "splitA" in rec:
                self.recipe_by_split[(rec["cls"], rec["splitA"])] = rid
        self.trecipe_by_split = {}
        for rid, rec in enumerate(self.term_recs):
            if "splitA" in rec:
                self.trecipe_by_split[(rec["term"], rec["splitA"])] = rid
        # child-identity lookup for G1 mapping:
        # (("c", cid) | ("t", t), frozenset{childkeys}) -> rid
        def _ck(ch):
            return ("leaf", ch[1]) if ch[0] == "leaf" else ("cls", ch[1])
        self.recipe_by_children = {}
        for rid, rec in enumerate(eg.recipes):
            if rec["cb"] is not None:
                self.recipe_by_children[
                    (("c", rec["cls"]), frozenset((_ck(rec["ca"]),
                                                  _ck(rec["cb"]))))] = rid
        for rid, rec in enumerate(self.term_recs):
            if rec["cb"] is not None:
                self.recipe_by_children[
                    (("t", rec["term"]), frozenset((_ck(rec["ca"]),
                                                   _ck(rec["cb"]))))] = rid

    # ---- solve / decode
    def solve(self, time_limit=300, objective="wall"):
        rows = []
        for rd in self.rows:
            r = lil_matrix((1, self.n))
            for i, coef in rd.items():
                r[0, i] = coef
            rows.append(r)
        A = vstack(rows).tocsr()
        cobj = self.c if objective == "wall" else self.cf
        return milp(c=cobj,
                    constraints=LinearConstraint(A, self.lb, self.ub),
                    integrality=np.ones(self.n),
                    bounds=Bounds(np.zeros(self.n), np.ones(self.n)),
                    options={"time_limit": time_limit})

    def decode(self, xs):
        sol = {"x": {cid for cid, xi in self.x_cls.items()
                     if xs[xi] > 0.5},
               "y": {rid for rid, yi in self.y_cls.items()
                     if xs[yi] > 0.5},
               "yt": {rid for rid, yi in self.y_term.items()
                      if xs[yi] > 0.5},
               "bics": [], "b2s": [], "b3s": [], "w": set()}
        for bi, b in enumerate(self.bics):
            if xs[b["va"]] < 0.5:
                continue
            sol["bics"].append({
                "bi": bi,
                "left": [li for li in b["left"]
                         if xs[b["ml"][li]] > 0.5],
                "right": [ri for ri in b["right"]
                          if xs[b["mr"][ri]] > 0.5],
                "sigK": next((k for k, ui in b["u"].items()
                              if xs[ui] > 0.5), None)})
        for b2 in self.b2s:
            if xs[b2["va"]] < 0.5:
                continue
            sol["b2s"].append({
                "b2i": b2["b2i"],
                "left": [ai for ai in b2["left"]
                         if xs[b2["ml"][ai]] > 0.5],
                "right": [bj for bj in b2["right"]
                          if xs[b2["mr"][bj]] > 0.5],
                "routed": sorted({nd for (ai, bj, nd), ei
                                  in b2["e"].items() if xs[ei] > 0.5})})
        for b3 in self.b3s:
            if xs[b3["va"]] < 0.5:
                continue
            sol["b3s"].append({
                "b3i": b3["b3i"],
                "left": [ai for ai in b3["left"]
                         if xs[b3["ml"][ai]] > 0.5],
                "right": [bj for bj in b3["right"]
                          if xs[b3["mr"][bj]] > 0.5],
                "routed": sorted({nd for (ai, bj, nd), ei
                                  in b3["e"].items() if xs[ei] > 0.5})})
        sol["w"] = {ci for ci, (_ks, _sig, _ov, wi)
                    in enumerate(self.clusters) if xs[wi] > 0.5}
        return sol


# =====================================================================
# emission: the extracted subgraph IS the program
# =====================================================================

def emit_program(builder, sol, unit_log=None):
    """Emit one Program from a decoded extraction. Binary e-nodes ->
    Einsum steps; sum e-nodes (side assemblies) -> LinComb steps;
    orbit rides + cluster pre-sums + final lincombs mirror
    proto.emit_global's biclique path (block signs fold into e-node
    coeffs here instead of the final lincomb — the rep value emitted
    IS the true term value).

    unit_log (C-025): if a list is passed, it is extended with one
    presence tag per emitted value (parallel to values). Tags:
    ("cls", cid) class formations, ("trec", rid) term recipes,
    ("bsum"/"bcomb", bi[, side]) layer-1 biclique ops,
    ("b2sum"/"b2comb", b2i[, side]), ("b3sum"/"b3comb", b3i[, side]),
    ("iperm", key) item orbit permutes (presence = the item),
    ("wsum"/"wperm", ci) cluster ops (presence = the w var),
    ("final", ov) final lincombs (always present). peakloop.py maps
    tags to structure-var presence expressions for witness cuts."""
    eg = builder.eg
    terms = builder.terms
    values = []

    def _tag(mark, n0):
        if unit_log is not None:
            unit_log.extend([mark] * (len(values) - n0))

    def child_input(ch):
        if ch[0] == "leaf":
            return {"Tensor": ch[1]}, list(ch[2])
        cid, ren = ch[1], ch[2]
        ref, order = sig_ref[cid]
        ren_inv = {v: k for k, v in ren.items()}
        return ref, [ren_inv[c] for c in order]

    def emit_enode(rp, sig_ref):
        """Emit one binary/unary e-node; returns (ref, out labels)."""
        _etag = ("cls", rp["cls"]) if rp["cls"] is not None else \
            ("trec", rp["_rid"])
        dom = rp["dom"]
        if rp["cb"] is None:
            ca = rp["ca"]
            if ca[0] == "leaf":
                ref = {"Tensor": ca[1]}
            else:
                ref = sig_ref[ca[1]][0]
            if list(rp["la"]) != list(rp["out"]) or rp["sgn"] != 1:
                labs = sorted(set(rp["la"]) | set(rp["out"]))
                vid = len(values)
                values.append({"Einsum": {
                    "coeff": [rp["sgn"], 1],
                    "code": {"inputs": [list(rp["la"])],
                             "output": list(rp["out"]),
                             "domains": {str(l): dom[l] for l in labs}},
                    "args": [ref]}})
                if unit_log is not None:
                    unit_log.append(_etag)
                ref = {"Value": vid}
            return ref, tuple(rp["out"])
        refa, la = child_input(rp["ca"])
        refb, lb = child_input(rp["cb"])
        labs = sorted(set(la) | set(lb) | set(rp["out"]))
        vid = len(values)
        values.append({"Einsum": {
            "coeff": [rp["sgn"], 1],
            "code": {"inputs": [la, lb], "output": list(rp["out"]),
                     "domains": {str(l): dom[l] for l in labs}},
            "args": [refa, refb]}})
        if unit_log is not None:
            unit_log.append(_etag)
        return {"Value": vid}, tuple(rp["out"])

    # ---- materialized classes, topo by factor count
    sig_ref = {}
    recipe_of = {}
    for rid in sol["y"]:
        recipe_of[eg.recipes[rid]["cls"]] = rid
    for cid in sorted(sol["x"],
                      key=lambda c: (eg.classes[c]["nfac"], c)):
        ref, order = emit_enode(eg.recipes[recipe_of[cid]], sig_ref)
        sig_ref[cid] = (ref, order)

    trec_of = {}
    for rid in sol["yt"]:
        trec_of[builder.term_recs[rid]["term"]] = rid
    bc_per_pod = defaultdict(list)
    for bd in sol["bics"]:
        bc_per_pod[builder.bics[bd["bi"]]["ov"]].append(bd)
    b2_active = {d["b2i"]: d for d in sol["b2s"]}
    b3_active = {d["b3i"]: d for d in sol.get("b3s", [])}

    def node_ref(sig, cid):
        if cid in sig_ref:
            return sig_ref[cid][0]
        body, _cf, _cd = proto.canon_record(sig)
        assert len(body) == 1
        return {"Tensor": body[0][0]}

    outputs = []
    for pod in builder.bp["per_out"]:
        pod_terms = pod["terms"]
        r = pod["rank"]
        perms, tsigns, groups = pod["perms"], pod["tsigns"], pod["groups"]
        members_of = {m[0]: m for _, m in groups}
        reps = sorted(m[0] for _, m in groups)
        base = pod["rep_base"]
        tdom = {}
        for _tm in pod_terms:
            tdom.update(_tm["dom"])
        contribs = []
        bc_items = []

        # ---- active layer-1 bicliques (inline per pod; no splice)
        for bd in bc_per_pod.get(pod["ov"], []):
            bi = bd["bi"]
            b = builder.bics[bi]
            frameL, frameR, pairing = b["key"]
            side_ref, side_frame = {}, {}
            side_fold = {"L": Fraction(1), "R": Fraction(1)}
            for side, nds in (("L", bd["left"]), ("R", bd["right"])):
                frame = frameL if side == "L" else frameR
                sigs = b["sigsL"] if side == "L" else b["sigsR"]
                roles = b["rolesL"] if side == "L" else b["rolesR"]
                cids = b["cidL"] if side == "L" else b["cidR"]
                coef_of = b["alpha"] if side == "L" else b["beta"]
                flab = list(range(len(frame)))
                fdom = {str(i): (tdom[role[1]] if role[0] == "out"
                                 else role[1])
                        for i, role in enumerate(frame)}
                routed = set()
                b2_here = []
                for b2 in builder.b2s:
                    if b2["bic"] == bi and b2["side"] == side \
                            and b2["b2i"] in b2_active:
                        b2_here.append(b2)
                        routed.update(b2_active[b2["b2i"]]["routed"])
                direct = [nd for nd in nds if nd not in routed]
                args, coeffs, inps = [], [], []
                for nd in direct:
                    args.append(node_ref(sigs[nd], cids[nd]))
                    coeffs.append(coef_of[nd])
                    inps.append(proto.bc_node_axis_fp(
                        sigs[nd], roles[nd], frame,
                        formed=cids[nd] in builder.x_cls))
                for b2 in b2_here:
                    b2ref = emit_b2(builder, values, b2, b,
                                    b2_active[b2["b2i"]], sig_ref, tdom,
                                    b3_active, unit_log=unit_log)
                    args.append(b2ref)
                    coeffs.append(Fraction(1))
                    inps.append(list(flab))
                if len(args) == 1:
                    side_ref[side] = args[0]
                    side_fold[side] = coeffs[0]
                    side_frame[side] = list(inps[0])
                    continue
                vid = len(values)
                values.append({"LinComb": {
                    "coeff": [[c_.numerator, c_.denominator]
                              for c_ in coeffs],
                    "code": {"inputs": [list(x) for x in inps],
                             "output": flab, "domains": fdom},
                    "args": args}})
                _tag(("bsum", bi, side), vid)
                side_ref[side] = {"Value": vid}
                side_frame[side] = flab
            synL, synR = {}, {}
            for k, (fiL, fiR) in enumerate(pairing):
                synL[fiL] = SYN_BASE + k
                synR[fiR] = SYN_BASE + k

            def _gin(side, frame, syn):
                sf = side_frame[side]
                if sorted(sf) == list(range(len(frame))) and \
                        sf != list(range(len(frame))):
                    idxs = [sf[j] for j in range(len(frame))]
                else:
                    idxs = list(range(len(frame)))
                pairs = []
                for i in idxs:
                    role = frame[i]
                    if role[0] == "out":
                        pairs.append((role[1], tdom[role[1]]))
                    else:
                        pairs.append((syn[i], role[1]))
                return pairs

            ginL = _gin("L", frameL, synL)
            ginR = _gin("R", frameR, synR)
            comb_dom = {}
            for l, d in ginL + ginR:
                comb_dom[str(l)] = d
            for p in range(r):
                comb_dom[str(p)] = tdom[p]
            fold = side_fold["L"] * side_fold["R"]
            vid = len(values)
            values.append({"Einsum": {
                "coeff": [fold.numerator, fold.denominator],
                "code": {"inputs": [[p[0] for p in ginL],
                                    [p[0] for p in ginR]],
                         "output": list(range(r)),
                         "domains": comb_dom},
                "args": [side_ref["L"], side_ref["R"]]}})
            _tag(("bcomb", bi), vid)
            bc_items.append(((bi, bd["sigK"]), {"Value": vid},
                             tuple(bd["sigK"] or ())))

        # ---- prod-covered reps
        rep_ref = {}
        gpos = {r0: base + k for k, r0 in enumerate(reps)}
        for k, local_rep in enumerate(reps):
            tg = base + k
            if tg not in trec_of:
                continue
            rp = builder.term_recs[trec_of[tg]]
            ref, _order = emit_enode(rp, sig_ref)
            rep_ref[local_rep] = ref

        # ---- items: orbit rides + clusters + final lincomb
        def rep_parts(local_rep):
            ref = rep_ref[local_rep]
            c_eff = Fraction(0)
            nonid = []
            for t in members_of[local_rep]:
                pi = perms[t]
                sgn = tsigns[t] * tsigns[local_rep] \
                    if t != local_rep else 1
                if all(p == q for p, q in enumerate(pi)):
                    c_eff += pod_terms[t]["coeff"] * sgn
                else:
                    nonid.append((pi, pod_terms[t]["coeff"] * sgn))
            return ref, c_eff, nonid

        items = []
        for local_rep in sorted(rep_ref):
            ref, c_eff, _ = rep_parts(local_rep)
            _, sig = proto.orbit_signature(
                pod_terms, members_of[local_rep], perms, tsigns)
            items.append((("z", gpos[local_rep]), ref, c_eff, sig))
        for bctag, fref, bsig in bc_items:
            items.append((("b", bctag), fref, Fraction(1), bsig))
        cand_items = []
        for local_rep in reps:
            _, sig = proto.orbit_signature(
                pod_terms, members_of[local_rep], perms, tsigns)
            cand_items.append((("z", gpos[local_rep]), sig))
        for bi2, b in enumerate(builder.bics):
            if b["ov"] != pod["ov"]:
                continue
            for sigK in b["classes"]:
                if sigK:
                    cand_items.append((("b", (bi2, sigK)), sigK))
        present = {k for k, _, _, _ in items}
        item_by_key = {k: (ref, bc_, sig) for k, ref, bc_, sig in items}
        clustered = set()
        outdom = {str(l): tdom[l] for l in range(r)}
        for ci in sorted(sol["w"]):
            ks, sig, ov, _wi = builder.clusters[ci]
            if ov != pod["ov"]:
                continue
            if not all(k in present for k in ks):
                continue      # inconsistent with w <= items; guard
            vid = len(values)
            values.append({"LinComb": {
                "coeff": [[item_by_key[k][1].numerator,
                           item_by_key[k][1].denominator] for k in ks],
                "code": {"inputs": [list(range(r))] * len(ks),
                         "output": list(range(r)),
                         "domains": dict(outdom)},
                "args": [item_by_key[k][0] for k in ks]}})
            _tag(("wsum", ci), vid)
            contribs.append(({"Value": vid}, Fraction(1)))
            for pi, rho in sig:
                pi_inv = [pi.index(q) for q in range(r)]
                vid2 = len(values)
                values.append({"Einsum": {
                    "coeff": [1, 1],
                    "code": {"inputs": [list(range(r))],
                             "output": [pi_inv[p] for p in range(r)],
                             "domains": dict(outdom)},
                    "args": [{"Value": vid}]}})
                _tag(("wperm", ci), vid2)
                contribs.append(({"Value": vid2}, rho))
            clustered.update(ks)

        for key, ref, base_cf, sig in items:
            if key in clustered:
                continue
            if base_cf:
                contribs.append((ref, base_cf))
            if sig is None and key[0] == "z":
                _ref, _ce, nonid = rep_parts(
                    [r0 for r0 in rep_ref if gpos[r0] == key[1]][0])
                for pi, cf in nonid:
                    pi_inv = [pi.index(q) for q in range(r)]
                    vid = len(values)
                    values.append({"Einsum": {
                        "coeff": [1, 1],
                        "code": {"inputs": [list(range(r))],
                                 "output": [pi_inv[p] for p in range(r)],
                                 "domains": dict(outdom)},
                        "args": [ref]}})
                    _tag(("iperm", key), vid)
                    contribs.append(({"Value": vid}, cf))
                continue
            for pi, rho in (sig or ()):
                pi_inv = [pi.index(q) for q in range(r)]
                vid = len(values)
                values.append({"Einsum": {
                    "coeff": [1, 1],
                    "code": {"inputs": [list(range(r))],
                             "output": [pi_inv[p] for p in range(r)],
                             "domains": dict(outdom)},
                    "args": [ref]}})
                _tag(("iperm", key), vid)
                contribs.append(({"Value": vid}, rho * base_cf))

        vid = len(values)
        values.append({"LinComb": {
            "coeff": [[cf.numerator, cf.denominator]
                      for _, cf in contribs],
            "code": {"inputs": [list(range(r))] * len(contribs),
                     "output": list(range(r)),
                     "domains": dict(outdom)},
            "args": [ref for ref, _ in contribs]}})
        _tag(("final", pod["ov"]), vid)
        outputs.append(vid)
    return {"values": values, "outputs": outputs}


def emit_b2(builder, values, b2, b, dec, sig_ref, tdom, b3_active=None,
              unit_log=None):
    """Emit one active layer-2 biclique: two side assemblies (direct
    nodes + active layer-3 combines, or skip-fold) + one combine,
    output DIRECTLY in the parent side's frame namespace
    (0..len(frame)-1) so the parent assembly reads it with the
    identity input map. Side-sum internal labels live in a disjoint
    synthetic namespace (SYN_BASE+2000+..) so the combine step can
    use the parent frame ids without collision."""
    side = b2["side"]
    frame = b["key"][0] if side == "L" else b["key"][1]
    rolesL2, rolesR2, pairing = b2["key"]
    _fd = builder._frame_doms(b, side)
    pos_dom = [_fd[rl] for rl in frame]
    g = b2["graph"]
    L2BASE = SYN_BASE + 2000 + 100 * b2["b2i"]
    b3_active = b3_active or {}

    side_ref, side_frame = {}, {}
    side_fold = {"L": Fraction(1), "R": Fraction(1)}
    for s2, nds in (("L", dec["left"]), ("R", dec["right"])):
        frame2 = rolesL2 if s2 == "L" else rolesR2
        sigs = b2["sigsA"] if s2 == "L" else b2["sigsB"]
        coef_of = b2["alpha"] if s2 == "L" else b2["beta"]
        flab2 = [L2BASE + i for i in range(len(frame2))]
        fd2 = {str(L2BASE + i): (pos_dom[role[1]] if role[0] == "f"
                                 else role[1])
               for i, role in enumerate(frame2)}
        routed3 = set()
        b3_here = []
        for b3 in builder.b3s:
            if b3["parent"] == b2["b2i"] and b3["side"] == s2 \
                    and b3["b3i"] in b3_active:
                b3_here.append(b3)
                routed3.update(b3_active[b3["b3i"]]["routed"])
        direct = [nd for nd in nds if nd not in routed3]
        args, coeffs, inps = [], [], []
        for nd in direct:
            sig = sigs[nd]
            cid = builder.eg.cid_of[sig]
            if cid in sig_ref:
                args.append(sig_ref[cid][0])
            else:
                body, _cf, _cd = proto.canon_record(sig)
                assert len(body) == 1
                args.append({"Tensor": body[0][0]})
            coeffs.append(coef_of[nd])
            roles_c = g["node_roles"][(s2, nd)]
            fp = proto.bc_node_axis_fp(sig, roles_c, frame2,
                                       formed=cid in builder.x_cls)
            inps.append([L2BASE + x for x in fp])
        for b3 in b3_here:
            b3ref = emit_b3(builder, values, b3, b2,
                            b3_active[b3["b3i"]], sig_ref,
                            unit_log=unit_log)
            args.append(b3ref)
            coeffs.append(Fraction(1))
            inps.append(list(flab2))
        if len(args) == 1:
            side_ref[s2] = args[0]
            side_fold[s2] = coeffs[0]
            side_frame[s2] = list(inps[0])
            continue
        vid = len(values)
        values.append({"LinComb": {
            "coeff": [[c_.numerator, c_.denominator] for c_ in coeffs],
            "code": {"inputs": inps, "output": flab2, "domains": fd2},
            "args": args}})
        if unit_log is not None:
            unit_log.append(("b2sum", b2["b2i"], s2))
        side_ref[s2] = {"Value": vid}
        side_frame[s2] = flab2

    synL, synR = {}, {}
    for k, (fiL, fiR) in enumerate(pairing):
        synL[fiL] = L2BASE + 50 + k
        synR[fiR] = L2BASE + 50 + k

    def _gin2(s2, frame2, syn):
        sf = side_frame[s2]
        ident = [L2BASE + i for i in range(len(frame2))]
        if sf == ident:
            # summed side: axis i of the value is L2 frame position i
            idxs = list(range(len(frame2)))
        else:
            # skip-folded: sf[j] = L2BASE + (frame position of the
            # arg's native axis j)
            idxs = [x - L2BASE for x in sf]
        pairs = []
        for i in idxs:
            role = frame2[i]
            if role[0] == "f":
                pairs.append((role[1], pos_dom[role[1]]))
            else:
                pairs.append((syn[i], role[1]))
        return pairs

    ginL = _gin2("L", rolesL2, synL)
    ginR = _gin2("R", rolesR2, synR)
    comb_dom = {}
    for l, d in ginL + ginR:
        comb_dom[str(l)] = d
    for fp in range(len(frame)):
        role = frame[fp]
        comb_dom[str(fp)] = tdom[role[1]] if role[0] == "out" \
            else role[1]
    fold = side_fold["L"] * side_fold["R"]
    vid = len(values)
    values.append({"Einsum": {
        "coeff": [fold.numerator, fold.denominator],
        "code": {"inputs": [[p[0] for p in ginL], [p[0] for p in ginR]],
                 "output": list(range(len(frame))),
                 "domains": comb_dom},
        "args": [side_ref["L"], side_ref["R"]]}})
    if unit_log is not None:
        unit_log.append(("b2comb", b2["b2i"]))
    return {"Value": vid}


def emit_b3(builder, values, b3, b2, dec, sig_ref,
              unit_log=None):
    """Emit one active layer-3 biclique: two side sums (or skip-fold)
    + one combine, output DIRECTLY in the parent layer-2 side's label
    namespace (L2BASE(b2)+i) so the parent assembly reads it with the
    identity input map."""
    pside = b3["side"]
    frame2p = b2["key"][0] if pside == "L" else b2["key"][1]
    pos_dom2 = b2["_pos_dom"]
    L2BASE = SYN_BASE + 2000 + 100 * b2["b2i"]
    L3BASE = SYN_BASE + 300000 + 1000 * b3["b3i"]
    plabels = [L2BASE + i for i in range(len(frame2p))]
    rolesL3, rolesR3, pairing3 = b3["key"]
    g = b3["graph"]

    def dom3(role):
        if role[0] == "f":
            r2 = frame2p[role[1]]
            return pos_dom2[r2[1]] if r2[0] == "f" else r2[1]
        return role[1]

    side_ref, side_frame = {}, {}
    side_fold = {"L": Fraction(1), "R": Fraction(1)}
    for s3, nds in (("L", dec["left"]), ("R", dec["right"])):
        frame3 = rolesL3 if s3 == "L" else rolesR3
        sigs = b3["sigsA"] if s3 == "L" else b3["sigsB"]
        coef_of = b3["alpha"] if s3 == "L" else b3["beta"]
        flab3 = [L3BASE + i for i in range(len(frame3))]
        fd3 = {str(L3BASE + i): dom3(role)
               for i, role in enumerate(frame3)}
        args, coeffs, inps = [], [], []
        for nd in nds:
            sig = sigs[nd]
            cid = builder.eg.cid_of[sig]
            if cid in sig_ref:
                args.append(sig_ref[cid][0])
            else:
                body, _cf, _cd = proto.canon_record(sig)
                assert len(body) == 1
                args.append({"Tensor": body[0][0]})
            coeffs.append(coef_of[nd])
            roles_c = g["node_roles"][(s3, nd)]
            fp = proto.bc_node_axis_fp(sig, roles_c, frame3,
                                       formed=cid in builder.x_cls)
            inps.append([L3BASE + x for x in fp])
        if len(args) == 1:
            side_ref[s3] = args[0]
            side_fold[s3] = coeffs[0]
            side_frame[s3] = list(inps[0])
            continue
        vid = len(values)
        values.append({"LinComb": {
            "coeff": [[c_.numerator, c_.denominator] for c_ in coeffs],
            "code": {"inputs": inps, "output": flab3, "domains": fd3},
            "args": args}})
        if unit_log is not None:
            unit_log.append(("b3sum", b3["b3i"], s3))
        side_ref[s3] = {"Value": vid}
        side_frame[s3] = flab3

    synL, synR = {}, {}
    for k, (fiL, fiR) in enumerate(pairing3):
        synL[fiL] = L3BASE + 50 + k
        synR[fiR] = L3BASE + 50 + k

    def _gin3(s3, frame3, syn):
        sf = side_frame[s3]
        ident = [L3BASE + i for i in range(len(frame3))]
        if sf == ident:
            idxs = list(range(len(frame3)))
        else:
            idxs = [x - L3BASE for x in sf]
        pairs = []
        for i in idxs:
            role = frame3[i]
            if role[0] == "f":
                pairs.append((plabels[role[1]], dom3(role)))
            else:
                pairs.append((syn[i], dom3(role)))
        return pairs

    ginL = _gin3("L", rolesL3, synL)
    ginR = _gin3("R", rolesR3, synR)
    comb_dom = {}
    for l, d in ginL + ginR:
        comb_dom[str(l)] = d
    for i, fp in enumerate(plabels):
        comb_dom[str(fp)] = pos_dom2[i]
    fold = side_fold["L"] * side_fold["R"]
    vid = len(values)
    values.append({"Einsum": {
        "coeff": [fold.numerator, fold.denominator],
        "code": {"inputs": [[p[0] for p in ginL], [p[0] for p in ginR]],
                 "output": plabels,
                 "domains": comb_dom},
        "args": [side_ref["L"], side_ref["R"]]}})
    if unit_log is not None:
        unit_log.append(("b3comb", b3["b3i"]))
    return {"Value": vid}


# =====================================================================
# G1 completeness: map proto's own solution into the e-graph var space
# =====================================================================

def g1_check(problem, ext, verbose=True):
    """Prove the scoreboard structures are reachable: take proto's
    solution (default C-023 biclique layer), map every chosen structure
    element to e-graph vars, verify ALL ILP rows are satisfied and the
    objective (wall + flops) reproduces proto's exactly.

    The only nontrivial step is cover -> binary-tree decomposition:
    proto's y/z covers are dp2-optimal trees over block atoms; every
    internal tree node is a factor subset with a context free set,
    hence an interned e-class, and the tree's root split is one of
    its binary e-nodes. A missing class or recipe = an
    incompleteness (reported, gate fails)."""
    rates = proto.wall_rates()
    pack = proto.solve_problem(problem, ext)
    bp = proto.build_problem(problem, ext, group=True)
    b = Builder(bp, ext, depth=3)
    b.build()
    eg = b.eg
    xs = np.zeros(b.n)
    missing = []

    def map_cover(owner_cid, term_t, cover, factors, out_labels, dom):
        """Walk the wall-optimal dp tree of a proto cover and set the
        corresponding x/y vars. Recipes are matched by child identity
        (class cid / leaf tensor id), not by factor indices — the
        class's canonical factor order differs from the owner's."""
        atom_sets = [set(ls) for _, ls in factors]
        atoms = proto._cover_atoms(atom_sets, cover)
        _w, _f, tree, rl = wallmodel.dp_tree_wall(
            atoms, list(out_labels), dom, ext, rates, proto.step_cost)
        used = frozenset().union(*(bl[0] for bl in cover)) if cover \
            else frozenset()
        atom_fidxs = [frozenset(bl[0]) for bl in cover]
        for i in range(len(factors)):
            if i not in used:
                atom_fidxs.append(frozenset([i]))

        def atomask(nd):
            if isinstance(nd, int):
                return 1 << nd
            return atomask(nd[0]) | atomask(nd[1])

        def fidxs(nd):
            if isinstance(nd, int):
                return atom_fidxs[nd]
            return fidxs(nd[0]) | fidxs(nd[1])

        def class_of(F, free_m):
            facs = [factors[i] for i in sorted(F)]
            sig, _ren, _s = proto.canon_full(facs, dom, free_m)
            cid = eg.cid_of.get(sig)
            if cid is None:
                missing.append(("class", str(sig)[:60]))
            return cid

        def childkey(nd):
            fi = fidxs(nd)
            if len(fi) == 1:
                i = next(iter(fi))
                labs = set(factors[i][1])
                if labs <= set(rl(atomask(nd))):
                    return ("leaf", factors[i][0])
            cid = class_of(fi, set(rl(atomask(nd))))
            if cid is not None and cid in b.x_cls:
                xs[b.x_cls[cid]] = 1.0
            return ("cls", cid)

        def find_recipe(owner_key, kL, kR):
            want = frozenset((kL, kR))
            rid = b.recipe_by_children.get((owner_key, want))
            if rid is None:
                missing.append(("recipe", str(owner_key)[:40],
                                str(want)[:60]))
            return rid

        def walk(nd):
            if isinstance(nd, int):
                return
            kL, kR = childkey(nd[0]), childkey(nd[1])
            walk(nd[0])
            walk(nd[1])
            if None in (kL[1],) and kL[0] == "cls":
                return
            if kR[0] == "cls" and kR[1] is None:
                return
            mask_nd = atomask(nd)
            if mask_nd == (1 << len(atoms)) - 1:
                owner_key = ("c", owner_cid) if owner_cid is not None \
                    else ("t", term_t)
                rid = find_recipe(owner_key, kL, kR)
                if rid is not None:
                    if owner_cid is not None:
                        xs[b.y_cls[rid]] = 1.0
                    else:
                        xs[b.y_term[rid]] = 1.0
                return
            cid = class_of(fidxs(nd), set(rl(mask_nd)))
            if cid is None:
                return
            if cid in b.x_cls:
                xs[b.x_cls[cid]] = 1.0
            rid = find_recipe(("c", cid), kL, kR)
            if rid is not None:
                xs[b.y_cls[rid]] = 1.0

        if isinstance(tree, int):
            # single-atom cover: raw-factor no-op/unary (cover empty)
            # or a full-term block -> the alias e-node
            if owner_cid is not None:
                recs = eg.classes[owner_cid]["recipes"]
                if recs:
                    xs[b.y_cls[recs[0]]] = 1.0
            elif term_t is not None:
                if cover:
                    rid = next((rid for rid in b._trecs[term_t]
                                if b.term_recs[rid].get("alias")),
                               None)
                    if rid is None:
                        missing.append(("alias", term_t))
                    else:
                        xs[b.y_term[rid]] = 1.0
                else:
                    xs[b.y_term[b._trecs[term_t][0]]] = 1.0
            return
        walk(tree)

    solp = pack["sol"]
    U = pack["U"]
    for s in solp["x"]:
        rec = U[s]
        cid = eg.cid_of.get(s)
        if cid is None or cid not in b.x_cls:
            missing.append(("xclass", str(s)[:60]))
            continue
        xs[b.x_cls[cid]] = 1.0
        map_cover(cid, None, solp["y"][s], rec["cfactors"],
                  list(rec["cfree"]), rec["cdom"])
    for t, cover in solp["z"].items():
        term = b.terms[t]
        map_cover(None, t, cover, term["factors"],
                  list(range(term["rank"])), term["dom"])

    def find_bic(desc):
        for bi, bb in enumerate(b.bics):
            if bb["ov"] != desc["ov"] or \
                    tuple(map(tuple, bb["key"][0])) != \
                    tuple(map(tuple, desc["frameL"])) or \
                    tuple(map(tuple, bb["key"][1])) != \
                    tuple(map(tuple, desc["frameR"])) or \
                    tuple(map(tuple, bb["key"][2])) != \
                    tuple(map(tuple, desc["pairing"])):
                continue
            ml = [li for li in bb["left"]
                  if any(bb["sigsL"][li] == s
                         for s, _c, _fp in desc["left"])]
            mr = [ri for ri in bb["right"]
                  if any(bb["sigsR"][ri] == s
                         for s, _c, _fp in desc["right"])]
            if len(ml) == len(desc["left"]) and \
                    len(mr) == len(desc["right"]):
                return bi, ml, mr
        return None

    for desc in solp.get("bc", []):
        got = find_bic(desc)
        if got is None:
            missing.append(("bic", str(desc["frameL"])[:40]))
            continue
        bi, ml, mr = got
        bb = b.bics[bi]
        xs[bb["va"]] = 1.0
        for li in ml:
            xs[bb["ml"][li]] = 1.0
        for ri in mr:
            xs[bb["mr"][ri]] = 1.0
        sigK = tuple(desc["orbit_sig"])
        if sigK in bb["u"]:
            xs[bb["u"][sigK]] = 1.0
        for (li, ri, tg), ei in bb["e"].items():
            if li in ml and ri in mr:
                sigK2 = next((k for k, edges in bb["classes"].items()
                              if any(e2[0] == li and e2[1] == ri and
                                     bb["tlist"][e2[2]] == tg
                                     for e2 in edges)), None)
                if sigK2 is not None and tuple(sigK2) == sigK:
                    xs[ei] = 1.0
        xs[bb["qL"]] = 1.0 if len(ml) >= 2 else 0.0
        xs[bb["qR"]] = 1.0 if len(mr) >= 2 else 0.0

    covered_by_bc = set()
    for bi, bb in enumerate(b.bics):
        for (li, ri, tg), ei in bb["e"].items():
            if xs[ei] > 0.5:
                covered_by_bc.add(tg)
    u_chosen = {(bi, sigK) for bi, bb in enumerate(b.bics)
                for sigK, ui in bb["u"].items() if xs[ui] > 0.5}
    for ci, (ks, sig, ov, wi) in enumerate(b.clusters):
        ok = True
        for kind, idx in ks:
            if kind == "z":
                if idx in covered_by_bc or not any(
                        xs[b.y_term[rid]] > 0.5
                        for rid in b._trecs[idx]):
                    ok = False
                    break
            elif (idx[0], idx[1]) not in u_chosen:
                ok = False
                break
        if ok:
            xs[wi] = 1.0

    n_bad = 0
    inv = {i: k for k, i in b.vars.items()}
    for rd, lo, hi in zip(b.rows, b.lb, b.ub):
        v = sum(coef * xs[i] for i, coef in rd.items())
        if v < lo - 1e-6 or v > hi + 1e-6:
            n_bad += 1
            if verbose and n_bad <= 8:
                print("  violated row:", lo, hi, v,
                      {str(inv.get(i, i)): coef
                       for i, coef in rd.items()})
    obj_wall = float(b.c @ xs)
    obj_flop = float(b.cf @ xs) - b.flop_const
    proto_wall = pack["obj"]
    proto_flop = pack["stats"]["flops_emitted_exact"]
    # emit the mapped structure through the e-graph emitter: the
    # self-check must hold on the mapped structure too, and its
    # emitted flops must equal proto's exactly (parity in the exact
    # currency; wall has smooth per-step floor residuals, recorded)
    sol_m = b.decode(xs)
    prog = emit_program(b, sol_m)
    emitted_flops = proto.price_candidate(prog, ext)
    emitted_wall = wallmodel.price_candidate_wall(prog, ext, rates)
    wall_delta = emitted_wall - obj_wall
    flop_delta = obj_flop - emitted_flops
    ok = (n_bad == 0 and not missing
          and abs(flop_delta) < 1.0
          and abs(obj_flop - proto_flop) < 1.0
          and abs(emitted_flops - proto_flop) < 1.0)
    if verbose:
        print(f"G1: rows violated {n_bad}, missing {len(missing)}, "
              f"flops mapped {obj_flop:.0f} emitted {emitted_flops} "
              f"proto {proto_flop:.0f}, wall mapped {obj_wall:.9f} "
              f"proto {proto_wall:.9f} emitted {emitted_wall:.9f} "
              f"(wd {wall_delta:.2e}) "
              f"-> {'PASS' if ok else 'FAIL'}")
        for m in missing[:10]:
            print("  missing:", m)
    return ok


# =====================================================================
# runner: solve + emit + self-check + harness
# =====================================================================

HARNESS = os.path.join(ROOT, "target", "debug", "harness")


def harness_check(problem_json, cand_json):
    r = subprocess.run([HARNESS, "check", problem_json, "--sizes",
                        "0=3,1=5", "--candidate", cand_json],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"pass": False,
                "error": (r.stderr or r.stdout).strip()[:300]}
    d = json.loads(r.stdout)
    return {"pass": d["pass"], "worst_rel_diff": d["worst_rel_diff"]}


def solve_and_emit(problem, ext, time_limit=300, objective="wall",
                   depth=3):
    """Full pipeline: build e-graph -> ILP extract -> emit -> hard
    self-check deltas."""
    t0 = time_mod.time()
    bp = proto.build_problem(problem, ext, group=True)
    b = Builder(bp, ext, depth=depth)
    b.build()
    res = b.solve(time_limit=time_limit, objective=objective)
    if res.x is None:
        return {"ok": False, "status": res.status, "builder": b}
    xs = res.x
    sol = b.decode(xs)
    prog = emit_program(b, sol)
    flops_model = float(b.cf @ xs) - b.flop_const
    priced = proto.price_candidate(prog, ext)
    priced_wall = wallmodel.price_candidate_wall(prog, ext,
                                                  proto.wall_rates())
    tr_actual, _tr_in, _tr_out = proto.traffic_candidate(prog, ext)
    lv_actual = proto.live_ub_candidate(prog, ext) + b.resident_bytes
    return {
        "ok": True, "builder": b, "xs": xs, "sol": sol, "program": prog,
        "status": res.status, "mip_gap": getattr(res, "mip_gap", None),
        "obj_wall": float(b.c @ xs),
        "flops_model": flops_model,
        "emitted_priced": priced, "emitted_wall": priced_wall,
        "wall_delta": priced_wall - float(b.c @ xs),
        "flop_delta": flops_model - priced,
        "traffic_delta": float(b.cb @ xs) + b.traffic_const - tr_actual,
        "live_delta": float(b.live @ xs) + b.live_const - lv_actual,
        "solve_s": time_mod.time() - t0,
        "build_s": b.t_build,
        "n_vars": b.n, "n_rows": len(b.rows),
        "n_classes": len(b.eg.classes), "n_recipes": len(b.eg.recipes),
        "n_bics": len(b.bics), "n_b2s": len(b.b2s),
    }


PROBLEMS = {p: f"{ROOT}/benches/chemistry/{p}.json"
            for p in ("mp3", "ccd", "ccsd", "adc2")}
FIXTURES = {f: f"{HERE}/fixtures/{f}.json"
            for f in ("antisym_test", "antisym_test2", "ccsd_energy",
                      "ccsd_doubles_38_39_40_42_43",
                      "ccsd_doubles_36_37_50_51")}


def load_problem(path, sym=True):
    problem = json.load(open(path))
    proto.SYMS = problem["symmetries"] if sym else {}
    return problem


def cmd_battery(label):
    """The e-graph battery: train problems (sym+nosym) + fixtures +
    held-out (measurement only), harness-checked, hard self-check
    deltas, one trial line in trials/ (kind=egraph-battery)."""
    def load1():
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    load = load1()
    if load > 8:
        print(f"load {load} > 8, refusing (shared machine)")
        sys.exit(1)
    record = {"git": subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT
    ).decode().strip(), "note": label, "load": load,
        "kind": "egraph-battery",
        "time": time_mod.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    fails = []

    def one(path, tag, sym, base_path=None):
        ext = {0: 16, 1: 64}
        problem = load_problem(path, sym)
        out = solve_and_emit(problem, ext)
        if not out["ok"]:
            print(f"{tag}: SOLVE FAILED status {out['status']}")
            fails.append(tag)
            return
        cand = os.path.join(HERE, "out", f"egraph_{tag}.json")
        os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
        json.dump(out["program"], open(cand, "w"))
        check = harness_check(path, cand)
        rec = {"tag": tag, "obj_wall": out["obj_wall"],
               "flops_model": out["flops_model"],
               "emitted_priced": out["emitted_priced"],
               "emitted_wall": out["emitted_wall"],
               "wall_delta": out["wall_delta"],
               "flop_delta": out["flop_delta"],
               "traffic_delta": out["traffic_delta"],
               "live_delta": out["live_delta"],
               "status": out["status"], "mip_gap": out["mip_gap"],
               "build_s": out["build_s"], "solve_s": out["solve_s"],
               "n_vars": out["n_vars"], "n_rows": out["n_rows"],
               "n_classes": out["n_classes"], "n_bics": out["n_bics"],
               "n_b2s": out["n_b2s"], "check": check}
        if base_path:
            base = proto.price_candidate(
                json.load(open(base_path)), ext)
            rec["gristmill_flops"] = base
            rec["ratio"] = out["emitted_priced"] / base
            rec["gristmill_wall_s"] = wallmodel.price_candidate_wall(
                json.load(open(base_path)), ext, proto.wall_rates())
            rec["wall_ratio_model"] = \
                out["emitted_wall"] / rec["gristmill_wall_s"]
        record["results"].append(rec)
        ratio_s = f" ratio {rec['ratio']:.6f}" if "ratio" in rec else ""
        print(f"{tag}:{ratio_s} pass {check['pass']} "
              f"fd {out['flop_delta']} td {out['traffic_delta']:.0f}B "
              f"ld {out['live_delta']:.0f}B wd {out['wall_delta']:.5f}s "
              f"({out['solve_s']:.1f}s)")
        if not check["pass"]:
            fails.append(tag)
        if abs(out["flop_delta"]) > 1.0:
            fails.append(tag + "(flops)")
        if abs(out["traffic_delta"]) > 1.0:
            fails.append(tag + "(traffic)")
        if abs(out["live_delta"]) > 1.0:
            fails.append(tag + "(live)")

    for p in ("mp3", "ccd", "ccsd", "adc2"):
        for sym in (False, True):
            one(PROBLEMS[p], f"{p}_egraph{'_sym' if sym else ''}", sym,
                base_path=f"{ROOT}/benches/candidates/"
                          f"{p}_gristmill.json")
    for f in FIXTURES:
        one(FIXTURES[f], f + "_egraph", True)
    for p in ("ccsd_lambda", "eom_ccsd", "ccsd_t"):
        one(f"{ROOT}/benches/chemistry/{p}.json",
            f"{p}_heldout_egraph", True,
            base_path=f"{ROOT}/benches/candidates/{p}_gristmill.json")
    path = os.path.join(
        HERE, "trials", time_mod.strftime("%Y%m%d-%H%M%S") + ".jsonl")
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print("logged to", path)
    print("FAILURES:" if fails else "all pass",
          ", ".join(fails) if fails else "")
    sys.exit(1 if fails else 0)


def cmd_g3():
    """G3: biclique value on ccsd's rectangles — do they activate in
    the e-graph optimum, and what do they buy? Compares the full
    space vs the stars-only ablation (no |left|>=2 masks possible)
    under the flop objective, all emitted candidates oracle-checked."""
    ext = {0: 16, 1: 64}
    base = proto.price_candidate(
        json.load(open(f"{ROOT}/benches/candidates/"
                       f"ccsd_gristmill.json")), ext)
    for obj in ("wall", "flop"):
        problem = load_problem(PROBLEMS["ccsd"], True)
        out = solve_and_emit(problem, ext, objective=obj)
        sol = out["sol"]
        rect = [d for d in sol["bics"]
                if len(d["left"]) >= 2 and len(d["right"]) >= 2]
        multi = [d for d in sol["bics"] if len(d["left"]) >= 2]
        print(f"[{obj}] ccsd flops {out['flops_model']:.0f} "
              f"(ratio {out['flops_model']/base:.5f}) "
              f"wall {out['obj_wall']:.6f} | active bics "
              f"{len(sol['bics'])}, multi-left {len(multi)}, "
              f"rectangles {len(rect)}, layer-2 active "
              f"{len(sol['b2s'])}, layer-3 active {len(sol['b3s'])}")
        cand = os.path.join(HERE, "out", f"egraph_g3_ccsd_{obj}.json")
        json.dump(out["program"], open(cand, "w"))
        print("  harness:", harness_check(PROBLEMS["ccsd"], cand))
        for d in rect:
            b = out["builder"].bics[d["bi"]]
            print(f"  rectangle bic {d['bi']}: {len(d['left'])}x"
                  f"{len(d['right'])} ov {b['ov']} "
                  f"comb_flop {b['_comb_flop']/1e9:.4f}G")
    # ablations (flop objective)
    problem = load_problem(PROBLEMS["ccsd"], True)
    bp = proto.build_problem(problem, ext, group=True)
    b = Builder(bp, ext, depth=1)
    b.build()
    res = b.solve(objective="flop")
    print(f"[flop, depth1 no-recursion] ccsd model "
          f"{float(b.cf @ res.x) - b.flop_const:.0f}")
    b = Builder(bp, ext, depth=2)
    b.build(bic_filter=lambda bb: len(bb["left"]) < 2
            or len(bb["right"]) < 2)
    res = b.solve(objective="flop")
    print(f"[flop, stars-only ablation] ccsd model "
          f"{float(b.cf @ res.x) - b.flop_const:.0f}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "solve"
    if cmd == "battery":
        cmd_battery(sys.argv[2] if len(sys.argv) > 2 else "")
        return
    if cmd == "g1":
        ok_all = True
        names = sys.argv[2:] or ["mp3", "ccd", "ccsd", "adc2"]
        for name in names:
            path = PROBLEMS.get(name) or FIXTURES.get(name) or name
            problem = load_problem(path, True)
            print(f"== {name} ==")
            ok_all = g1_check(problem, {0: 16, 1: 64}) and ok_all
        sys.exit(0 if ok_all else 1)
    if cmd == "g3":
        cmd_g3()
        return
    if cmd == "solve":
        name = sys.argv[2]
        ext = {0: 16, 1: 64}
        sym = "nosym" not in sys.argv
        obj = "flop" if "flop" in sys.argv else "wall"
        depth = (1 if "depth1" in sys.argv else
                 2 if "depth2" in sys.argv else 3)
        path = PROBLEMS.get(name) or FIXTURES.get(name) or name
        problem = load_problem(path, sym)
        out = solve_and_emit(problem, ext, objective=obj, depth=depth)
        if not out["ok"]:
            print("SOLVE FAILED, status", out["status"])
            sys.exit(1)
        print(f"classes {out['n_classes']} recipes {out['n_recipes']} "
              f"bics {out['n_bics']} b2s {out['n_b2s']} vars "
              f"{out['n_vars']} rows {out['n_rows']} "
              f"status {out['status']} gap {out['mip_gap']} "
              f"build {out['build_s']:.1f}s total {out['solve_s']:.1f}s")
        print(f"flops model {out['flops_model']:.0f} emitted "
              f"{out['emitted_priced']} delta {out['flop_delta']}")
        print(f"wall model {out['obj_wall']:.6f} emitted "
              f"{out['emitted_wall']:.6f} delta {out['wall_delta']:.6f}")
        print(f"traffic delta {out['traffic_delta']:.1f}B "
              f"live delta {out['live_delta']:.1f}B")
        cand = os.path.join(HERE, "out", f"egraph_{name}.json")
        os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
        json.dump(out["program"], open(cand, "w"))
        check = harness_check(path, cand)
        print("harness:", check)


if __name__ == "__main__":
    main()
