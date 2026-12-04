#!/usr/bin/env python3
"""biclique_gen.py — C-021 Phase 2: biclique mask-hierarchy universe.

Port of the reference kernel's structure (gristmill-rewrites
src/biclique/): term bipartitions grouped by GraphKey (left_exts,
right_exts, contracted domain-pattern), nodes = canonical subterm sigs,
edges carry source terms + coeffs; maximal bicliques enumerated
BK-style WITHIN each grouped graph (never over the raw ungrouped graph —
F-005).

MECHANISM semantics (CLASSES.md C-021, do not re-misread):
  (a) GENERATION IS UNCONDITIONAL — no masks in generation; B(l+1) is
      generated from B(l)'s FULL induced rest-graph (rests + untouched
      terms), never from the selected subset.
  (b) MASKS EXIST ONLY AT SELECTION — activation bit + per-side mask
      bits; support-containment between layers; activation threshold
      |m| >= 2; per-term factor-disjointness.
  (c) rank-one soundness is hereditary under masks (free).

This module implements the LAYER-1 universe: per output definition,
the maximal bicliques of the term bipartition graph, with per-node
coefficient deltas (rank-one consistency). Layer-2+ (rest-graph
recursion) reuses the same generator on induced rest problems.

Only maximal bicliques with |left|>=2 or |right|>=2 are kept (a sharing
biclique must share — the reference's has_sharing); singleton-covered
terms stay available for the plain cover layers.
"""

import sys
from collections import defaultdict
from itertools import combinations

HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)

import proto  # noqa: E402


def term_bipartitions(term):
    """All proper nonempty bipartitions of a term's factors:
    (left_factor_indices, right_factor_indices)."""
    n = len(term["factors"])
    out = []
    for size in range(1, n):
        for left in combinations(range(n), size):
            out.append((frozenset(left),
                        frozenset(range(n)) - frozenset(left)))
    return out


def side_sig(facs, term, free):
    """Canonical sig of a side (product of factors) with free labels."""
    return proto.canon_full(facs, term["dom"], free)


def build_layer1(terms, ext, c_eff=None):
    """Layer-1 biclique universe for one output's rep terms.

    c_eff: optional list of identity-folded effective coefficients per
    rep (orbit_signature's c_eff — identity-perm members folded); the
    default is the raw term coeff.

    Edge weights are PER TERM and sign-exact: w(li,ri,t) =
    c_eff(t) * s_L * s_R where s_L/s_R are the canon_full orbit signs
    of the term's side instances vs their canonical forms. The combine
    realizes term t as w(li,ri,t) x L_li x R_ri; the rank-one filter
    runs over these weights.

    FRAME CONSISTENCY (v3, measured on ccd): the side sums read each
    node with per-arg input labels (truthmill args are POSITIONAL —
    verified in expand.rs), so per-node axis order is absorbed at
    emission. What must agree within a graph: (i) the role MULTISET
    per side — each free axis's role ("out", p) | ("ctr", dom); and
    (ii) the role-level pairing of contracted axes. Additionally each
    NODE carries its canonical-order role vector, and a sig appearing
    with two different role vectors is SPLIT into two nodes (the
    combine has one frame; inconsistent node frames would misassign
    axes). GraphKey = (sorted lroles, sorted rroles, pairing over
    frame positions). BK within groups, never raw-graph (F-005).

    Returns (graphs, bicliques, key_ids_map):
      graphs: key -> {"left"/"right": nodekey -> id, "roles_l"/
              "roles_r": sorted role tuples, "pairing": ((fiL, fiR)
              frame-position pairs), "node_roles": ("L", id) -> role
              vector over the node's canonical free order,
              "edges": (li, ri) -> {"terms": {t: w_t}}}
      bicliques: maximal rank-one-consistent node rectangles.
    """
    graphs = {}
    for t, term in enumerate(terms):
        n = len(term["factors"])
        ct = c_eff[t] if c_eff is not None else term["coeff"]
        for left, right in term_bipartitions(term):
            left_facs = [term["factors"][i] for i in sorted(left)]
            right_facs = [term["factors"][i] for i in sorted(right)]
            left_labs = {l for _, ls in left_facs for l in ls}
            right_labs = {l for _, ls in right_facs for l in ls}
            out_labs = set(range(term["rank"]))
            contracted = (left_labs & right_labs) - out_labs
            left_free = (left_labs & (right_labs | out_labs))
            right_free = (right_labs & (left_labs | out_labs))
            lsig, lren, lsgn = side_sig(left_facs, term, left_free)
            rsig, rren, rsgn = side_sig(right_facs, term, right_free)
            r_ = term["rank"]
            lren_inv = {v: k for k, v in lren.items()}
            rren_inv = {v: k for k, v in rren.items()}
            _bL, cfreeL, _cdL = proto.canon_record(lsig)
            _bR, cfreeR, _cdR = proto.canon_record(rsig)

            def role_of(ren_inv, c):
                l = ren_inv[c]
                return ("out", l) if l < r_ else ("ctr", term["dom"][l])

            # canonical-order role vectors (per node)
            lroles_c = tuple(role_of(lren_inv, c) for c in cfreeL)
            rroles_c = tuple(role_of(rren_inv, c) for c in cfreeR)
            lroles = tuple(sorted(lroles_c))
            rroles = tuple(sorted(rroles_c))

            def frame_index(roles_sorted, role, occ):
                k = 0
                for i, r2 in enumerate(roles_sorted):
                    if r2 == role:
                        if k == occ:
                            return i
                        k += 1
                raise RuntimeError("frame index not found")

            def occ_of(roles_c, j):
                role = roles_c[j]
                return sum(1 for j2 in range(j)
                           if roles_c[j2] == role)

            pairing = []
            for l in sorted(contracted):
                cL, cR = lren[l], rren[l]
                jL = list(cfreeL).index(cL)
                jR = list(cfreeR).index(cR)
                fiL = frame_index(lroles, lroles_c[jL],
                                  occ_of(lroles_c, jL))
                fiR = frame_index(rroles, rroles_c[jR],
                                  occ_of(rroles_c, jR))
                pairing.append((fiL, fiR))
            pairing = tuple(sorted(pairing))
            key = (lroles, rroles, pairing)
            gph = graphs.setdefault(key, {"left": {}, "right": {},
                                          "node_roles": {},
                                          "edges": defaultdict(
                                              lambda: {"terms": {}})})
            li_key = (lsig, lroles_c)
            ri_key = (rsig, rroles_c)
            li = gph["left"].setdefault(li_key, len(gph["left"]))
            ri = gph["right"].setdefault(ri_key, len(gph["right"]))
            gph["node_roles"][("L", li)] = lroles_c
            gph["node_roles"][("R", ri)] = rroles_c
            w_t = ct * lsgn * rsgn
            if w_t == 0:
                continue
            gph["edges"][(li, ri)]["terms"][t] = w_t
    # drop empty graphs; split multi-weight edges: terms sharing one
    # edge must have EQUAL weights (the combine slot (li,ri) carries a
    # single alpha*beta coefficient) — keep the plurality weight class;
    # dropped terms stay coverable via other edges/bicliques/z-covers.
    for g in graphs.values():
        for ek, e in list(g["edges"].items()):
            byw = defaultdict(list)
            for t, w in e["terms"].items():
                byw[w].append(t)
            if len(byw) > 1:
                keep = max(byw.values(), key=len)
                e["terms"] = {t: e["terms"][t] for t in keep}
    graphs = {k: g for k, g in graphs.items() if g["edges"]}

    # maximal bicliques per graph (left-closure DFS), then the
    # rank-one filter over the signed per-edge weights
    bicliques = []
    for key, g in graphs.items():
        L = sorted(g["left"].values())
        R = sorted(g["right"].values())
        adj = defaultdict(set)
        for (li, ri) in g["edges"]:
            adj[("L", li)].add(("R", ri))
            adj[("R", ri)].add(("L", li))
        for bl, br in _maximal_bicliques(L, R, adj):
            bl, br = sorted(bl), sorted(br)
            if len(bl) < 2 and len(br) < 2:
                continue
            edges_cov = [(li, ri, t, w)
                         for li in bl for ri in br
                         for t, w in sorted(g["edges"].get(
                             (li, ri), {"terms": {}})["terms"].items())]
            if not edges_cov:
                continue
            dec = rank_one_decompose(
                [(li, ri, w) for li, ri, _t, w in edges_cov], bl, br)
            if dec is None:
                continue
            al, bratios = dec
            terms_cov = sorted({t for _, _, t, _ in edges_cov})
            bicliques.append({"key": key, "left": bl, "right": br,
                              "terms": terms_cov, "graph": g,
                              "alpha": al, "beta": bratios,
                              "edges": edges_cov})
    return graphs, bicliques, {}


def rank_one_decompose(edge_ws, bl, br):
    """edge_ws: [(li, ri, w)] with per-edge weight w (Fraction or int).
    Returns (alpha, beta) dicts with w == alpha[li]*beta[ri] on every
    edge, or None. Sub-rectangles of a rank-one rectangle are rank-one
    (hereditary — masks stay sound)."""
    al = {bl[0]: 1}
    for li in bl[1:]:
        base = next((w for l2, _r2, w in edge_ws if l2 == li), None)
        ref = next((w for l2, _r2, w in edge_ws if l2 == bl[0]), None)
        if base is None or ref in (None, 0) or base % ref != 0:
            return None
        al[li] = base // ref
    bratios = {}
    for ri in br:
        base = next((w for _l2, r2, w in edge_ws if r2 == ri), None)
        if base is None:
            return None
        bratios[ri] = base
    for li, ri, w in edge_ws:
        if w != al[li] * bratios[ri]:
            return None
    return al, bratios


def _maximal_bicliques(L, R, adj):
    """Maximal bicliques via closure enumeration over the SMALLER
    side: for B0 subset of the small side, A = common neighborhood of
    B0, B = common neighborhood of A; (A,B) is maximal iff B == B0's
    closure (B' == B). Every maximal biclique appears (its small side
    is enumerated). The side choice matters exponentially: the
    left-closure DFS over a 40-node left side hung ccsd_lambda
    (measured); right-closure over the 6-node side is trivial.
    adj: ('L',li)/('R',ri) node -> neighbor set."""
    out = set()
    # enumerate over the smaller side
    if len(L) <= len(R):
        small, big = [("L", l) for l in sorted(L)],             [("R", r) for r in sorted(R)]
        swap = False
    else:
        small, big = [("R", r) for r in sorted(R)],             [("L", l) for l in sorted(L)]
        swap = True
    n = len(small)

    def common(nodes):
        """common neighborhood of a set of same-side nodes, on the
        other side"""
        if not nodes:
            return frozenset(big)
        it = iter(nodes)
        c = adj.get(nodes[0] and (nodes[0][0], nodes[0][1]), set())             if False else None
        c = None
        for nd in nodes:
            nb = adj.get(nd, set())
            c = nb if c is None else (c & nb)
        return frozenset(c) if c is not None else frozenset(big)

    # subset enumeration with common-neighborhood pruning
    def rec(i, chosen, common_big):
        if chosen:
            other = common_big
            back = common_nodes(other)
            if back == frozenset(chosen) and other:
                emit(chosen, other)
        if i == n:
            return
        u = small[i]
        c2 = common_big & adj.get(u, set())
        if c2:
            rec(i + 1, chosen + [u], c2)
        rec(i + 1, chosen, common_big)

    def common_nodes(big_side_nodes):
        """common neighborhood of big-side nodes back on the small
        side"""
        c = None
        for nd in big_side_nodes:
            nb = adj.get(nd, set())
            c = nb if c is None else (c & nb)
        return frozenset(c) if c is not None else frozenset(small)

    def emit(chosen, other):
        if swap:
            # chosen are R nodes, other are L nodes
            out.add((frozenset(r for _t, r in other),
                     frozenset(r for _t, r in chosen)))
        else:
            out.add((frozenset(r for _t, r in chosen),
                     frozenset(r for _t, r in other)))

    rec(0, [], frozenset(big))
    return sorted(out)
