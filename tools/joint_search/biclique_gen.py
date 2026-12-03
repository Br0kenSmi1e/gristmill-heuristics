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


def build_layer1(terms, ext):
    """Layer-1 biclique universe for one output's rep terms.

    Returns (graphs, bicliques):
      graphs: key -> {"left": {lsig: ...}, "right": {rsig: ...},
                      "edges": {(li, ri): {"terms": set, "coeff": Fraction}}}
      bicliques: list of dicts with key, left node ids, right node ids,
                 per-node coeff deltas, covered terms.
    """
    # build per-graph edge tables
    graphs = {}
    for t, term in enumerate(terms):
        n = len(term["factors"])
        for left, right in term_bipartitions(term):
            left_facs = [term["factors"][i] for i in sorted(left)]
            right_facs = [term["factors"][i] for i in sorted(right)]
            left_labs = {l for _, ls in left_facs for l in ls}
            right_labs = {l for _, ls in right_facs for l in ls}
            out_labs = set(range(term["rank"]))
            contracted = (left_labs & right_labs) - out_labs
            left_free = (left_labs & (right_labs | out_labs))
            right_free = (right_labs & (left_labs | out_labs))
            lsig, _lren, _lsgn = side_sig(left_facs, term, left_free)
            rsig, _rren, _rsgn = side_sig(right_facs, term, right_free)
            key = (tuple(sorted(term["dom"][l] for l in left_free)),
                   tuple(sorted(term["dom"][l] for l in right_free)),
                   tuple(sorted(term["dom"][l] for l in contracted)))
            gph = graphs.setdefault(key, {"left": {}, "right": {},
                                          "edges": defaultdict(
                                              lambda: {"terms": set(),
                                                       "coeff": 0})})
            li = gph["left"].setdefault(lsig, len(gph["left"]))
            ri = gph["right"].setdefault(rsig, len(gph["right"]))
            e = gph["edges"][(li, ri)]
            e["terms"].add(t)
            e["coeff"] += term["coeff"]
    # drop zero-coeff edges and empty graphs (reference: graph.rs build)
    graphs = {k: g for k, g in graphs.items() if g["edges"]}
    for g in graphs.values():
        g["edges"] = {k: e for k, e in g["edges"].items()
                      if e["coeff"] != 0}
    graphs = {k: g for k, g in graphs.items() if g["edges"]}

    # maximal bicliques per graph via BK on the node-adjacency,
    # keeping the reference's rank-one delta semantics simplified:
    # we enumerate maximal bicliques (node sets) by BK with pivoting.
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
            terms_cov = set()
            for li in bl:
                for ri in br:
                    e = g["edges"].get((li, ri))
                    if e:
                        terms_cov |= e["terms"]
            # rank-one consistency: term coeffs must decompose as
            # coeff(li,ri) = alpha_L(li) * beta_R(ri) over the biclique
            # (the reference kernel's normalize step); keep only
            # consistent bicliques and store the deltas for emission.
            edges_cov = [(li, ri, g["edges"][(li, ri)]["coeff"])
                         for li in bl for ri in br
                         if (li, ri) in g["edges"]]
            al = {bl[0]: 1}
            ok = True
            for li in bl:
                base = next((c for l2, r2, c in edges_cov if l2 == li),
                            None)
                if base is None:
                    ok = False
                    break
                if li != bl[0]:
                    al[li] = base / edges_cov[0][2] if \
                        edges_cov[0][2] else None
            bratios = {}
            for ri in br:
                base = next((c for l2, r2, c in edges_cov if r2 == ri),
                            None)
                if base is None:
                    ok = False
                    break
                bratios[ri] = base
            if ok:
                for li, ri, c in edges_cov:
                    if c != al[li] * bratios[ri]:
                        ok = False
                        break
            if not ok:
                continue   # not rank-one decomposable — skip
            bicliques.append({"key": key, "left": bl, "right": br,
                              "terms": terms_cov, "graph": g,
                              "alpha": al, "beta": bratios})
    return graphs, bicliques


def _maximal_bicliques(L, R, adj):
    """Maximal bicliques via left-subset closure DFS with common-
    neighborhood pruning. adj: ('L',li)/('R',ri) node -> neighbor set.
    A biclique (A,B) with B = common neighborhood of A is right-maximal
    by construction; left-maximal iff no outside left node is adjacent
    to all of B."""
    order = sorted(L)
    # right nodes are ('R', ri)-tagged to match the adjacency keys
    # (untagged ids made every intersection empty — the zero-biclique
    # bug; caught by a toy unit check)
    Rf = frozenset(("R", r) for r in R)
    out = set()

    def rec(i, A, common):
        if A and common:
            leftmax = not any(adj.get(("L", u), set()) >= common
                              for u in order if u not in A)
            if leftmax:
                out.add((frozenset(A),
                         frozenset(r for _t, r in common)))
        if i == len(order):
            return
        u = order[i]
        c2 = common & adj.get(("L", u), set())
        if c2:
            rec(i + 1, A | {u}, c2)
        rec(i + 1, A, common)

    rec(0, frozenset(), Rf)
    return sorted(out)


def main():
    import json
    ROOT = HERE + "/../.."
    for p in ["mp3", "ccd", "ccsd", "adc2"]:
        problem = json.load(open(f"{ROOT}/benches/chemistry/{p}.json"))
        proto.SYMS = problem["symmetries"]
        bp = proto.build_problem(problem, {0: 16, 1: 64})
        for pod in bp["per_out"]:
            terms = [bp["all_terms"][pod["rep_base"] + k]
                     for k in range(len(pod["groups"]))]
            graphs, bicliques = build_layer1(terms, {0: 16, 1: 64})
            rect = [b for b in bicliques
                    if len(b["left"]) >= 2 and len(b["right"]) >= 2]
            print(f"{p}/out{pod['ov']}: {len(terms)} terms -> "
                  f"{len(graphs)} graphs, {len(bicliques)} maximal "
                  f"bicliques ({len(rect)} rectangular)")


if __name__ == "__main__":
    main()
