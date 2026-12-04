#!/usr/bin/env python3
"""Joint-search challenger prototype (stage 1).

ILP (HiGHS via scipy.optimize.milp) over sharing/factoring decisions on the
term-by-subterm structure + exact subset-DP parenthesizer. Pure producer of
truthmill Program (candidate) JSON; no harness changes.

Costs: the objective is v3 wall time (wallmodel.py, rates from
profiles/calibrate-v2.json); the Axis-1 FLOP cap (<=1.05x the same-equation
gristmill baseline) is a linear constraint row (F-018 architecture).
FLOP accounting remains exact (truthmill convention) for the cap and the
scoreboard ratio.

Subcommands:
  analyze  <problem.json> 0=16,1=64            term/collision statistics
  price    <candidate.json> 0=16,1=64          FLOP cost of a candidate
  solve    <problem.json> 0=16,1=64 <out.json> ILP+DP optimize each output,
                                               emit candidate JSON
"""

import json
import os
import sys
import time as time_mod
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

import wallmodel


# -------------------------------------------------- objective configuration
# The ILP objective is v3 wall time (tools/joint_search/wallmodel.py, rates
# from profiles/calibrate-v2.json), subject to the Axis-1 FLOP cap as a
# FLOP cap row was implemented then removed by task decision (see NOTES.md).
WALL_RATES = None


def wall_rates():
    global WALL_RATES
    if WALL_RATES is None:
        WALL_RATES = wallmodel.Rates(threads=1)
    return WALL_RATES


def dp2(atoms, out_labels, dom, ext):
    """Wall-optimal binary tree over `atoms` (label lists); returns
    (wall_s, flop_of_that_tree, tree, result_labels). The tree is shared
    with emission so the ILP prices exactly what gets emitted."""
    return wallmodel.dp_tree_wall(atoms, out_labels, dom, ext,
                                  wall_rates(), step_cost)


def add_units(elems, rank):
    """One lincomb add over `elems` output elements: (wall_s, flop)."""
    return wallmodel.wall_add_unit(elems, rank, wall_rates()), elems


# ------------------------------------------------- C-020 byte accounting

def _cover_atoms(atom_sets, cover):
    """Mirror cover_choices' atom assembly (blocks + uncovered singles)."""
    used = frozenset().union(*(b[0] for b in cover)) if cover \
        else frozenset()
    atoms = [sorted(b[2]) for b in cover]
    for i in range(len(atom_sets)):
        if i not in used:
            atoms.append(sorted(atom_sets[i]))
    return atoms


def dp_tree_traffic(atoms, out_labels, dom, ext, leaf_orders=None,
                    emit_order=None):
    """C-020 R1/R2: bytes moved + regime-split + traffic time of the
    dp2-optimal binary tree that emission realizes for a cover
    (emit_binary_tree shares the tree, and internal node label sets
    equal dp_tree_wall's result_labels — verified by reading
    emit_binary_tree). Returns (bytes, seconds, in_l3_bytes,
    internal_live_bytes) where internal_live_bytes = sum of non-root
    step output bytes (the tree's intermediate values).

    leaf_orders: the emitted label ORDER per atom (blocks: canonical
    border order renamed into parent space; raw factors: written order).
    emit_order: the output order EMISSION uses (rest evals write the
    S-frame order keep_term, not the pricing order keep) — both are
    needed for the single-atom no-op-vs-permute decision, which is
    order-sensitive in emission (r:11 of ccsd pinned this)."""
    rates = wall_rates()
    _w, _f, tree, rl = wallmodel.dp_tree_wall(atoms, list(out_labels),
                                              dom, ext, rates, step_cost)

    def _b(labels):
        p = 1
        for l in labels:
            p *= ext[dom[l]]
        return 8.0 * p

    tb = tt = tin = tlive = 0.0

    def mask(node):
        if isinstance(node, int):
            return 1 << node
        return mask(node[0]) | mask(node[1])

    def walk(node):
        nonlocal tb, tt, tin, tlive
        lt, rt = node
        la = sorted(atoms[lt]) if isinstance(lt, int) else walk(lt)
        lb = sorted(atoms[rt]) if isinstance(rt, int) else walk(rt)
        out = sorted(rl(mask(node)))
        ws = _b(la) + _b(lb) + _b(out)
        tb += ws
        max_rank = max(len(out), len(la), len(lb))
        if max_rank >= 5:
            bw = rates.bw_hi_in if ws <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            bw = rates.bw_lo_in if ws <= rates.l3_bytes \
                else rates.bw_lo_out
        tt += ws / bw
        if ws <= rates.l3_bytes:
            tin += ws
        if mask(node) != (1 << len(atoms)) - 1:
            tlive += _b(out)
        return out

    if isinstance(tree, int):
        # single atom: emission emits nothing iff the leaf already has
        # the emission output order, else one permute (relabel) step.
        leaf_ord = (list(leaf_orders[0]) if leaf_orders is not None
                    else sorted(atoms[tree]))
        ref_ord = list(emit_order) if emit_order is not None \
            else list(out_labels)
        if leaf_ord != ref_ord:
            ws = _b(leaf_ord) + _b(sorted(out_labels))
            tb += ws
            tt += ws / rates.bw_view
            if ws <= rates.l3_bytes:
                tin += ws
        return tb, tt, tin, tlive
    walk(tree)
    return tb, tt, tin, tlive


def cover_leaf_orders(cover, factors):
    """Emitted label order per atom of a cover (aligned with
    _cover_atoms: blocks in cover order, then uncovered factors in
    index order). Block order = canonical border renamed into parent
    space (emission: tuple(ren_inv[c] for c in border)); raw factors
    keep their written order."""
    orders = []
    used = frozenset()
    for b in cover:
        used |= b[0]
        _body, cfree_b, _cdom = canon_record(b[1])
        ren_inv = {v: k for k, v in b[3].items()}
        orders.append(tuple(ren_inv[c] for c in cfree_b))
    for i, (_tid, ls) in enumerate(factors):
        if i not in used:
            orders.append(tuple(ls))
    return orders


# ------------------------------------------------------------------ parsing

SYMS = {}


def parse_terms(problem, out_vid):
    """Fully normalized terms of the definition whose output is `out_vid`.

    The reference program may contain nested sums (a LinComb value used as a
    factor); these are distributed, expanding the term list exactly.
    Each term: coeff (Fraction), factors [(tensor_id, (labels..))], dom
    {label: domain_id}. Free labels are canonical output positions 0..r-1;
    summed labels are fresh ids >= r (term-local)."""
    values = problem["reference"]["values"]
    top = values[out_vid]
    code = top["LinComb"]["code"] if "LinComb" in top else top["Einsum"]["code"]
    r = len(code["output"])

    nxt = [r]          # fresh dummy label counter
    dom = {}           # canonical label -> domain id (per definition)

    def expand_value(vid, pos2canon):
        """-> list of (coeff, [(tensor_id, canonical labels)]) terms."""
        v = values[vid]
        if "LinComb" in v:
            lc = v["LinComb"]
            out_q = {lab: q for q, lab in enumerate(lc["code"]["output"])}
            res = []
            for cf, inp, arg in zip(lc["coeff"], lc["code"]["inputs"],
                                    lc["args"]):
                c = Fraction(*cf)
                # child output axis p sits at canonical position
                # pos2canon[out_q[inp[p]]]
                child_map = {p: pos2canon[out_q[inp[p]]]
                             for p in range(len(inp))}
                if "Tensor" in arg:
                    for p in range(len(inp)):
                        dom.setdefault(child_map[p],
                                       lc["code"]["domains"][str(inp[p])])
                    res.append((c, [(arg["Tensor"], tuple(
                        child_map[p] for p in range(len(inp))))]))
                else:
                    res.extend((c * sc, fs)
                               for sc, fs in
                               expand_value(arg["Value"], child_map))
            return res
        e = v["Einsum"]
        ec = e["code"]
        out_pos = {idx: pos2canon[p] for p, idx in enumerate(ec["output"])}
        local = {}

        def lab(i):
            if i in out_pos:
                l = out_pos[i]
            else:
                if i not in local:
                    local[i] = nxt[0]
                    nxt[0] += 1
                l = local[i]
            dom[l] = ec["domains"][str(i)]
            return l

        res = [(Fraction(*e["coeff"]), [])]
        for arg, inp in zip(e["args"], ec["inputs"]):
            if "Tensor" in arg:
                res = [(c, fs + [(arg["Tensor"], tuple(lab(i) for i in inp))])
                       for c, fs in res]
            else:
                sub = expand_value(arg["Value"],
                                   {p: lab(i) for p, i in enumerate(inp)})
                res = [(c * sc, fs + sfs)
                       for c, fs in res for sc, sfs in sub]
        return res

    terms = []
    for c, fs in expand_value(out_vid, {q: q for q in range(r)}):
        used = {l for _, ls in fs for l in ls} | set(range(r))
        terms.append({"coeff": c, "factors": fs,
                      "dom": {l: dom[l] for l in used}, "rank": r})
    return terms, r


# ------------------------------------------------------------- FLOP pricing

def step_cost(in_label_sets, out_label_set, dom, ext):
    """truthmill FLOP convention: (n_args - 1 + has_contraction) times the
    product of extents over all labels the step mentions."""
    labs = set(out_label_set)
    for s in in_label_sets:
        labs |= set(s)
    n_args = len(in_label_sets)
    has_contr = len(out_label_set) < len(labs)
    p = 1
    for l in labs:
        p *= ext[dom[l]]
    return (n_args - 1 + (1 if has_contr else 0)) * p


def einsum_cost(label_domains, ext):
    p = 1
    for d in label_domains:
        p *= ext[d]
    return 2 * p


def dp_tree(factors, out_labels, dom, ext):
    """Optimal binary parenthesization of an einsum over `factors`
    (list of label tuples), keeping `out_labels`. Returns (cost, tree) with
    tree = int (leaf index) | (ltree, rtree); and result labels per node are
    recomputed by `node_labels`."""
    n = len(factors)
    lab_of = [frozenset(f) for f in factors]
    out = frozenset(out_labels)

    def result_labels(mask):
        inside = frozenset().union(*(lab_of[i] for i in range(n)
                                     if (mask >> i) & 1))
        outside = frozenset().union(*(lab_of[i] for i in range(n)
                                      if not (mask >> i) & 1)) \
            if mask != (1 << n) - 1 else frozenset()
        return inside & (out | outside)

    @lru_cache(maxsize=None)
    def best(mask):
        if mask & (mask - 1) == 0:
            return 0, None
        bc, bsplit = None, None
        sub = (mask - 1) & mask
        while sub:
            other = mask ^ sub
            if other and sub < other:
                c1, _ = best(sub)
                c2, _ = best(other)
                la = result_labels(sub)
                lb = result_labels(other)
                step = step_cost([la, lb], result_labels(mask), dom, ext)
                tot = c1 + c2 + step
                if bc is None or tot < bc:
                    bc, bsplit = tot, (sub, other)
            sub = (sub - 1) & mask
        return bc, bsplit

    full = (1 << n) - 1

    def build(mask):
        if mask & (mask - 1) == 0:
            return mask.bit_length() - 1
        _, (a, b) = best(full if False else mask)
        return (build(a), build(b))

    cost, _ = best(full)
    return cost, build(full), result_labels


# ------------------------------------------------- canonical subterm forms

def sym_orbit(tid, labels, syms):
    """The full signed orbit of a factor's label tuple under the tensor's
    declared signed permutation symmetries: list of (tuple, sign)."""
    gens = syms.get(str(tid), [])
    if not gens:
        return [(tuple(labels), 1)]
    orbit = {(tuple(labels), 1)}
    frontier = [(tuple(labels), 1)]
    while frontier:
        cur, sgn = frontier.pop()
        for g in gens:
            perm, s = g["permutation"], g["sign"]
            nxt = tuple(cur[perm[i]] for i in range(len(cur)))
            ns = sgn * s
            if (nxt, ns) not in orbit:
                orbit.add((nxt, ns))
                frontier.append((nxt, ns))
    return sorted(orbit)


def sym_orbit_min(tid, labels, syms):
    """Reduce a factor's label tuple modulo the tensor's declared signed
    permutation symmetries: return (min label tuple over the orbit, sign of
    the chosen representative relative to the input)."""
    gens = syms.get(str(tid), [])
    if not gens:
        return tuple(labels), 1
    import itertools
    best, bestsign = None, 1
    # orbit = group closure of generators (small; brute force)
    orbit = {(tuple(labels), 1)}
    frontier = [(tuple(labels), 1)]
    while frontier:
        cur, sgn = frontier.pop()
        for g in gens:
            perm, s = g["permutation"], g["sign"]
            nxt = tuple(cur[perm[i]] for i in range(len(cur)))
            ns = sgn * s
            if (nxt, ns) not in orbit:
                orbit.add((nxt, ns))
                frontier.append((nxt, ns))
    for tup, sgn in orbit:
        if best is None or tup < best:
            best, bestsign = tup, sgn
    return best, bestsign


def canon_full(factors, dom, free, syms=None):
    """Returns (sig, ren, sign): canonical isomorphism signature, label
    renaming (original -> canonical id), and the product of per-factor
    orbit signs (instance = sign x canonical, as functions).

    The min is over label bijections x per-factor signed symmetry orbits
    (C-015: mining in the original label space first is NOT canonical).
    Exact and fast: the body is a SORTED multiset, and order statistics
    are monotone per element, so for a fixed renaming the per-factor
    orbit-min in canonical space is the exact joint orbit-min. (Factor
    order is irrelevant to the sorted body; the old factor-permutation
    loop was dead work.) Ties with opposite signs imply a signed
    automorphism, i.e. a zero network, so either choice is sound."""
    if SYMS:
        orbits = [sym_orbit(tid, ls, SYMS) for tid, ls in factors]
    else:
        orbits = [[(tuple(ls), 1)] for _, ls in factors]
    labs = sorted({l for _, ls in factors for l in ls})
    by_attr = defaultdict(list)
    for l in labs:
        by_attr[(dom[l], l in free)].append(l)
    groups = sorted(by_attr.items())          # [((dom,free), [labels])]
    per_group = [list(permutations(ls)) for _, ls in groups]
    attrs = tuple(a for a, ls in groups for _ in ls)

    best = None
    bestren = None
    bestsign = 1
    for combo in _product(per_group):
        ren = {}
        i = 0
        for labels_in_group in combo:
            for l in labels_in_group:
                ren[l] = i
                i += 1
        body_items = []
        sign = 1
        for (tid, _), orb in zip(factors, orbits):
            bt = None
            bs = 1
            for tup, s in orb:
                rt = tuple(ren[l] for l in tup)
                if bt is None or rt < bt:
                    bt, bs = rt, s
            body_items.append((tid, bt))
            sign *= bs
        sig = (attrs, tuple(sorted(body_items)))
        if best is None or sig < best:
            best, bestren, bestsign = sig, ren, sign
    return best, bestren, bestsign


def canon_sig(factors, dom, free, want_map=False, syms=None):
    out = canon_full(factors, dom, free)
    if want_map:
        return out[0], out[1]
    return out[0]


def _canon_sig_core(factors, dom, free):
    labs = sorted({l for _, ls in factors for l in ls})
    by_attr = defaultdict(list)
    for l in labs:
        by_attr[(dom[l], l in free)].append(l)
    groups = sorted(by_attr.items())          # [((dom,free), [labels])]
    per_group = [list(permutations(ls)) for _, ls in groups]
    attrs = tuple(a for a, ls in groups for _ in ls)

    best = None
    bestren = None
    seen = set()
    for fp in permutations(range(len(factors))):
        tids = tuple(factors[i][0] for i in fp)
        if tids in seen:
            continue
        seen.add(tids)
        pf = [factors[i] for i in fp]
        for combo in _product(per_group):
            ren = {}
            i = 0
            for labels_in_group in combo:
                for l in labels_in_group:
                    ren[l] = i
                    i += 1
            body = tuple(sorted(
                (tid, tuple(ren[l] for l in ls)) for tid, ls in pf))
            sig = (attrs, body)
            if best is None or sig < best:
                best, bestren = sig, ren
    return best, bestren


def _product(lists):
    if not lists:
        yield []
        return
    for x in lists[0]:
        for xs in _product(lists[1:]):
            yield [x] + xs


def subterm_pools(terms):
    """All factor subsets of size>=2 per term, with canonical signatures.
    Returns pools[t] = [(frozenset(factor idxs), sig, free_labels)]."""
    pools = []
    for t, term in enumerate(terms):
        k = len(term["factors"])
        pool = []
        for size in range(2, k + 1):
            for idxs in combinations(range(k), size):
                idxs = frozenset(idxs)
                facs = [term["factors"][i] for i in idxs]
                labs = {l for _, ls in facs for l in ls}
                # free = appears outside the subset or in the term output
                outside = set()
                for j, (_, ls) in enumerate(term["factors"]):
                    if j not in idxs:
                        outside |= set(ls)
                outside |= set(range(term["rank"]))
                free = labs & outside
                sig = canon_sig(facs, term["dom"], free)
                pool.append((idxs, sig, frozenset(free)))
        pools.append(pool)
    return pools


# ------------------------------------------------- shared subterm analysis

def term_groups(terms):
    """Group terms equal up to an output-axis permutation. Returns
    (groups, perms): groups = [(tsig, [member term indices])], first member
    is the representative; perms[t][p] = representative output position
    corresponding to member t's output position p."""
    groups = {}
    rens = {}
    signs = {}
    for t, term in enumerate(terms):
        free = set(range(term["rank"]))
        sig, ren, sgn = canon_full(term["factors"], term["dom"], free)
        rens[t] = ren
        signs[t] = sgn
        groups.setdefault(sig, []).append(t)
    perms = {}
    for sig, members in groups.items():
        rep = members[0]
        ren_rep_inv = {v: k for k, v in rens[rep].items()}
        for t in members:
            r = terms[t]["rank"]
            perms[t] = [ren_rep_inv[rens[t][p]] for p in range(r)]
    return [(sig, members) for sig, members in groups.items()], perms, signs


def shared_candidates(terms):
    """Find shareable subterms (canonical sigs occurring in >=2 terms).
    Returns (entries, siginfo):
      entries[t] = [(factor_idx frozenset, sig, free frozenset, ren dict)]
      siginfo[sig] = {"cfactors": canonical factors, "cfree": canonical free
                      ids, "cdom": canonical label -> domain}"""
    pools = []
    sig_terms = defaultdict(set)
    for t, term in enumerate(terms):
        k = len(term["factors"])
        pool = []
        for size in range(2, k + 1):
            for idxs in combinations(range(k), size):
                idxs = frozenset(idxs)
                facs = [term["factors"][i] for i in idxs]
                labs = {l for _, ls in facs for l in ls}
                outside = set(range(term["rank"]))
                for j, (_, ls) in enumerate(term["factors"]):
                    if j not in idxs:
                        outside |= set(ls)
                free = labs & outside
                sig, ren = canon_sig(facs, term["dom"], free, want_map=True)
                pool.append((idxs, sig, free, ren))
                sig_terms[sig].add(t)
        pools.append(pool)
    shared = {s for s, ts in sig_terms.items() if len(ts) >= 2}
    entries = []
    siginfo = {}
    for t, (term, pool) in enumerate(zip(terms, pools)):
        ent = []
        for idxs, sig, free, ren in pool:
            if sig in shared:
                ent.append((idxs, sig, free, ren))
                if sig not in siginfo:
                    facs = [term["factors"][i] for i in idxs]
                    cfactors = tuple(sorted(
                        (tid, tuple(ren[l] for l in ls)) for tid, ls in facs))
                    siginfo[sig] = {
                        "cfactors": cfactors,
                        "cfree": tuple(sorted(ren[l] for l in free)),
                        "cdom": {i: a[0] for i, a in enumerate(sig[0])},
                    }
        entries.append(ent)
    return entries, siginfo


def disjoint_subsets(ent):
    """All pairwise-factor-disjoint subsets of a term's shareable entries."""
    out = [()]
    for e in ent:
        for s in list(out):
            if all(not (e[0] & x[0]) for x in s):
                out.append(s + (e,))
    return out


# ------------------------------------------------- global multi-level ILP
#
# Universe lemma: every intermediate in any valid schedule is a factor subset
# of some term (up to wiring isomorphism), with a free-label set determined by
# a use context (a term, or another intermediate's formation). The universe U
# is the closure of the term-level subsets under that context rule. The ILP
# below is exact over the full product-sharing DAG space: x_s materializes a
# sig, y_{M,S} chooses its formation (disjoint cover by materialized blocks +
# singleton leftovers, DP-priced), z_{t,S} likewise for terms.

def canon_record(sig):
    """Unpack a canon_sig into (cfactors, cfree, cdom)."""
    attrs, body = sig
    cfree = tuple(i for i, a in enumerate(attrs) if a[1])
    cdom = {i: a[0] for i, a in enumerate(attrs)}
    return list(body), cfree, cdom


def subset_sigs(cfactors, cdom, cfree):
    """All proper factor subsets (size>=2) of a canonical record, each with
    its context free set, canonicalized. Yields (frozenset idxs, sig,
    free_in_context, ren, sgn) — free/ren in the record's own label
    namespace; sgn = orbit sign of the block instance vs its canonical
    form (instance = sgn x canonical). NOTE: mining does not commute with
    canonical relabeling, so sgn can be -1 even though the parent's
    factors were orbit-mined in their original term namespace (B-006)."""
    n = len(cfactors)
    for size in range(2, n):
        for idxs in combinations(range(n), size):
            idxs = frozenset(idxs)
            facs = [cfactors[i] for i in idxs]
            labs = {l for _, ls in facs for l in ls}
            outside = set(cfree)
            for j, (_, ls) in enumerate(cfactors):
                if j not in idxs:
                    outside |= set(ls)
            free = labs & outside
            sig, ren, sgn = canon_full(facs, cdom, free)
            yield idxs, sig, free, ren, sgn


def build_universe(terms):
    """Closure of term-level factor subsets under context freeness.
    Returns (U, term_blocks, term_entries) with U: sig -> record;
    term_blocks[t] = [(frozenset idxs, sig)] all subset sigs of term t;
    term_entries[t] = [(frozenset idxs, sig, free, ren)] with maps."""
    U = {}
    work = []
    term_blocks = []
    term_entries = []
    for term in terms:
        k = len(term["factors"])
        blocks = []
        entries = []
        for size in range(2, k + 1):
            for idxs in combinations(range(k), size):
                idxs = frozenset(idxs)
                facs = [term["factors"][i] for i in idxs]
                labs = {l for _, ls in facs for l in ls}
                outside = set(range(term["rank"]))
                for j, (_, ls) in enumerate(term["factors"]):
                    if j not in idxs:
                        outside |= set(ls)
                free = labs & outside
                sig, ren, sgn = canon_full(facs, term["dom"], free)
                blocks.append((idxs, sig))
                entries.append((idxs, sig, free, ren, sgn))
                if sig not in U:
                    work.append(sig)
        term_blocks.append(blocks)
        term_entries.append(entries)
    while work:
        sig = work.pop()
        if sig in U:
            continue
        cfactors, cfree, cdom = canon_record(sig)
        U[sig] = {"cfactors": cfactors, "cfree": cfree, "cdom": cdom}
        for _, subsig, _, _, _ in subset_sigs(cfactors, cdom, cfree):
            if subsig not in U:
                work.append(subsig)
    return U, term_blocks, term_entries


def cover_choices(atom_sets, block_list, out_labels, dom, ext):
    """All ways to cover the term/formation by disjoint candidate blocks;
    returns [(cover, wall_cost, flop_cost)] — wall-optimal tree priced under
    both conventions (flop cost feeds the Axis-1 cap row)."""
    choices = []
    n = len(atom_sets)
    for cover in disjoint_subsets(block_list):
        used = frozenset().union(*(b[0] for b in cover)) if cover \
            else frozenset()
        atoms = [sorted(b[2]) for b in cover]
        for i in range(n):
            if i not in used:
                atoms.append(sorted(atom_sets[i]))
        wall, flop, _, _ = dp2(atoms, list(out_labels), dom, ext)
        choices.append((cover, wall, flop))
    return choices


def sum_group_candidates(terms, term_entries, partial_keep=True,
                         locked=None):
    """Group candidates = cofactor families: (canonical cofactor sig,
    canonical rest-carry split). The cofactor may carry some output labels
    (partial keep); the S space is (canonical g-free labels present in
    rests) + (out positions present in rests), consistent within a key."""
    groups = defaultdict(list)   # key -> [(t, idxs)]
    for t, term in enumerate(terms):
        k = len(term["factors"])
        r = term["rank"]
        outpos = set(range(r))
        for size in range(1, k):
            for idxs in combinations(range(k), size):
                idxs = frozenset(idxs)
                facs = [term["factors"][i] for i in idxs]
                rest = [term["factors"][i] for i in range(k)
                        if i not in idxs]
                labs_g = {l for _, ls in facs for l in ls}
                rest_labels = {l for _, ls in rest for l in ls}
                full = ((labs_g & (rest_labels | outpos)) <= rest_labels
                        and outpos <= rest_labels)
                if not partial_keep and not full:
                    continue
                # partial-keep families are sound only for identity-perm
                # members; locked reps (those with permuted siblings) are
                # restricted to full-keep families
                if locked and t in locked and not full:
                    continue
                free_g = labs_g & (rest_labels | outpos)
                sig, ren, sgn = canon_full(facs, term["dom"], free_g)
                ren_inv = {v: kk for kk, v in ren.items()}
                cf_rest = tuple(sorted(c for c in ren_inv
                                       if ren_inv[c] in rest_labels))
                out_g = tuple(sorted(p for p in range(r)
                                     if p in labs_g
                                     and p not in rest_labels))
                key = (sig, cf_rest, out_g)
                # B-009: one entry per rep per key (the first match);
                # duplicate matches would double-count the S-sum and
                # desync rchoices (last) vs emission rentry (first)
                if any(e[0] == t for e in groups[key]):
                    continue
                groups[key].append((t, idxs, ren, sgn))
    return {key: ctx for key, ctx in groups.items() if len(ctx) >= 2}


def orbit_signature(terms, members, perms, tsigns):
    """Orbit signature of one term group: (c_eff, sig) where c_eff is the
    rep coeff with identity-perm members folded in, and sig = sorted tuple
    of (perm tuple, ratio) for non-identity members, ratio = member's
    needed coeff / c_eff. Two groups with equal sig can share one pre-sum
    whose orbit rides it (C-012); a family whose reps all share one sig
    can be ridden as a whole (C-016)."""
    rep = members[0]
    c_eff = terms[rep]["coeff"]
    nonid = []
    for t in members[1:]:
        pi = perms[t]
        if all(p == q for p, q in enumerate(pi)):
            c_eff += terms[t]["coeff"] * tsigns[t] * tsigns[rep]
        else:
            nonid.append((tuple(pi),
                          terms[t]["coeff"] * tsigns[t] * tsigns[rep]))
    if c_eff == 0:
        return c_eff, None   # degenerate (rep cancels); never cluster
    sig = tuple(sorted((pi, rho / c_eff) for pi, rho in nonid))
    return c_eff, sig


def orbit_clusters(items):
    """items: [(key, sig)]. Returns [([keys], sig)]: disjoint clusters of
    size >= 2 sharing one orbit signature (first-signature-wins in item
    order). Used identically by the ILP pricing and the emitter."""
    by_sig = {}
    for key, sig in items:
        if sig:
            by_sig.setdefault(sig, []).append(key)
    clusters = []
    used = set()
    for sig, ks in by_sig.items():
        ks = [k for k in ks if k not in used]
        if len(ks) >= 2:
            clusters.append((ks, sig))
            used.update(ks)
    return clusters


def build_problem(problem, ext, group=True):
    """Parse + group + C-018 cancellation + rep metadata (shared prefix
    of the solve_problem* family). Returns the context dict."""
    all_terms = []
    owner = []
    per_out = []
    for ov in problem["reference"]["outputs"]:
        terms, r = parse_terms(problem, ov)
        for t in terms:
            t["out_rank"] = r
        if group:
            groups, perms, tsigns = term_groups(terms)
            # C-018: exact cancellation — a group whose identity-folded
            # net coeff is zero and which has no non-identity members is
            # an exact ±-duplicate sum: contributes nothing. Drop it
            # BEFORE the ILP (else we pay full evals for zero).
            drop = set()
            for _sig, members in groups:
                rep = members[0]
                c_eff = terms[rep]["coeff"]
                nonid = False
                for t in members[1:]:
                    if all(p == q for p, q in enumerate(perms[t])):
                        c_eff += terms[t]["coeff"] * tsigns[t] * tsigns[rep]
                    else:
                        nonid = True
                if c_eff == 0 and not nonid:
                    drop.update(members)
            if drop:
                terms = [t for i, t in enumerate(terms) if i not in drop]
                groups, perms, tsigns = term_groups(terms)
                print(f"C-018: dropped {len(drop)} exactly-canceling terms")
            reps = sorted(m[0] for _, m in groups)
            nmemb = {m[0]: len(m) for _, m in groups}
            for t in reps:
                terms[t]["nmemb"] = nmemb[t]
            grouped_terms = [terms[t] for t in reps]
        else:
            groups = [(None, [t]) for t in range(len(terms))]
            perms = {t: list(range(r)) for t in range(len(terms))}
            tsigns = {t: (canon_full(terms[t]["factors"], terms[t]["dom"],
                                     set(range(r)))[2] if SYMS else 1)
                      for t in range(len(terms))}
            grouped_terms = terms
        base = len(all_terms)
        all_terms.extend(grouped_terms)
        owner.extend([ov] * len(grouped_terms))
        per_out.append({"ov": ov, "terms": terms, "rank": r,
                        "groups": groups, "perms": perms, "tsigns": tsigns,
                        "rep_base": base})
    rep_meta = {}
    rep_pout = {}
    rep_orbit = {}
    for pod in per_out:
        base = pod["rep_base"]
        p_out = 1
        for p in range(pod["rank"]):
            p_out *= ext[pod["terms"][0]["dom"][p]]
        for k, (_, members) in enumerate(pod["groups"]):
            rep = members[0]
            rep_meta[base + k] = {
                "members": [(t, pod["perms"][t]) for t in members],
                "rank": pod["rank"],
            }
            rep_pout[base + k] = (pod["ov"], p_out)
            rep_orbit[base + k] = orbit_signature(
                pod["terms"], members, pod["perms"], pod["tsigns"])
    return {"all_terms": all_terms, "per_out": per_out,
            "rep_meta": rep_meta, "rep_pout": rep_pout,
            "rep_orbit": rep_orbit}


def _pack(bp, res):
    (obj, sol, U, stats), _ = res
    return {"obj": obj, "sol": sol, "U": U,
            "all_terms": bp["all_terms"], "per_out": bp["per_out"],
            "stats": stats}


def solve_problem(problem, ext, time_limit=300, sums=True, group=True,
                  partial_keep=True, byte_weight=0.0, live_cap=None,
                  additive=None):
    """One joint ILP over ALL outputs: cross-output sharing via a shared
    universe; term permutation orbits collapsed (representative solved once,
    members ride as free permutes). Serial-sum wall objective
    (+ optional byte_weight x traffic time; optional R3(a) live cap)."""
    if additive is None:
        # C-023: the biclique additive layer SUPERSEDES the family
        # machinery (battery parity + strict wall/cost-space wins;
        # trials/20261204-191450). JS_ADDITIVE=family keeps the old
        # layer available for regression comparison.
        additive = os.environ.get("JS_ADDITIVE", "biclique")
    bp = build_problem(problem, ext, group)
    res = solve_global(bp["all_terms"], ext, time_limit, sums,
                       partial_keep=partial_keep,
                       rep_meta=bp["rep_meta"], rep_pout=bp["rep_pout"],
                       rep_orbit=bp["rep_orbit"], byte_weight=byte_weight,
                       live_cap=live_cap, additive=additive)
    if res[0] is None:
        return None
    return _pack(bp, res)


def solve_problem_bsp(problem, ext, time_limit=300, sums=True,
                      group=True, partial_keep=True, curve="ramp",
                      cap=None, cuts=None, hooker_cuts=None, floor=False,
                      relax=False):
    """Stage-C BSP makespan objective (C_max = sum D_l), same decision
    space as solve_problem; optional Axis-1 FLOP cap row and Benders
    no-good cuts."""
    bp = build_problem(problem, ext, group)
    res = solve_global_bsp(bp["all_terms"], ext, time_limit, sums,
                           partial_keep=partial_keep,
                           rep_meta=bp["rep_meta"],
                           rep_pout=bp["rep_pout"],
                           rep_orbit=bp["rep_orbit"], curve=curve,
                           cap=cap, cuts=cuts, hooker_cuts=hooker_cuts,
                           floor=floor, relax=relax)
    if relax:
        return res
    if res[0] is None:
        return None
    return _pack(bp, res)


def build_global(terms, ext, sums=True,
                 partial_keep=True, rep_meta=None, rep_pout=None,
                 rep_orbit=None):
    """Exact multi-level sharing model for one definition, plus bounded
    sum-intermediate candidates (factor-out groups over rest families).
    Returns the full model context (var tables, costs, rows) WITHOUT
    solving, so multiple objectives can consume it (solve_global serial
    wall; solve_global_bsp the Stage-C BSP makespan encoding)."""
    t0 = time_mod.time()
    U, term_blocks, term_entries = build_universe(terms)

    # use-context count: terms containing the sig + sigs containing it as a
    # proper sub-block
    nctx = defaultdict(int)
    for t, blocks in enumerate(term_blocks):
        for sig in {s for _, s in blocks}:
            nctx[sig] += 1
    sub_of = {}
    for sig, rec in U.items():
        subs = []
        for idxs, subsig, subfree, subren, subsgn in subset_sigs(
                rec["cfactors"], rec["cdom"], rec["cfree"]):
            subs.append((idxs, subsig, subfree, subren, subsgn))
        sub_of[sig] = subs
        for _, ss, _, _, _ in subs:
            nctx[ss] += 1

    cand = [s for s in U if nctx[s] >= 2]
    candset = set(cand)

    # formations per candidate sig
    forms = {}   # sig -> [(cover, cost)]  cover = tuple of (idxs, subsig)
    for s in cand:
        rec = U[s]
        blocks = [(idxs, ss, free_in_m, ren_in_m, sgn_in_m) for
                  idxs, ss, free_in_m, ren_in_m, sgn_in_m in sub_of[s]
                  if ss in candset]
        atom_sets = [set(ls) for _, ls in rec["cfactors"]]
        forms[s] = cover_choices(atom_sets, blocks, rec["cfree"],
                                 rec["cdom"], ext)

    # term-level choices
    tchoices = []
    for t, term in enumerate(terms):
        blocks = [(idxs, sig, free, ren, sgn) for
                  idxs, sig, free, ren, sgn in term_entries[t]
                  if sig in candset]
        atom_sets = [set(ls) for _, ls in term["factors"]]
        tchoices.append(cover_choices(atom_sets, blocks,
                                      list(range(term["rank"])),
                                      term["dom"], ext))

    # ---- sum-intermediate candidates, cross-cofactor sharing:
    # families gamma=(gsig, sigma) with sigma=(cf_rest, out_g); sums S_sigma
    # are shared ACROSS families: s_sigma pure-linkage vars, h_gamma combine
    # vars, r_{gamma,t} per-member rest+add vars.
    # S-sum/combine and final-lincomb costs are PER OUTPUT: a family
    # spanning outputs is emitted once per owning output (B-007).
    rep_owner = {tt: rep_pout[tt][0] for tt in rep_pout} if rep_pout \
        else {}
    fam_ctx_raw = (sum_group_candidates(terms, term_entries,
                                        partial_keep=partial_keep)
                   if sums else {})
    # split each family's context into orbit-signature classes: a class is
    # internally orbit-consistent (C-016), so splitting never loses the
    # orbit ride; members of other classes keep their own variants
    fam_ctx = {}
    for key, ctx in fam_ctx_raw.items():
        if not rep_orbit:
            fam_ctx[key] = ctx
            continue
        by_sign = defaultdict(list)
        for e in ctx:
            by_sign[rep_orbit[e[0]][1]].append(e)
        if len(by_sign) == 1:
            fam_ctx[key] = ctx
        else:
            for ci2, (_sig, es) in enumerate(
                    sorted(by_sign.items(), key=lambda kv: str(kv[0]))):
                if len(es) >= 2:
                    fam_ctx[key + (ci2,)] = es

    # C-016: a family is orbit-consistent if all its covered reps share
    # one orbit signature; then the family result is emitted once and the
    # whole perm orbit rides it via free permutes (no standalone member
    # evals, no S-space bookkeeping for perm members).
    fam_sig = {}
    for gamma, ctx in fam_ctx.items():
        if rep_orbit:
            sigs = {rep_orbit[tt][1] for tt, _, _, _ in ctx}
            if len(sigs) == 1:
                fam_sig[gamma] = next(iter(sigs))
                continue
        fam_sig[gamma] = None

    fams = {}        # gamma -> [t]
    fam_g = {}       # gamma -> gsig
    fam_sigma = {}   # gamma -> sigma
    if sums:
        for key, ctx in fam_ctx.items():
            gsig, cf_rest, out_g = key[:3]
            fams[key] = [t for t, _, _, _ in ctx]
            fam_g[key] = gsig
            fam_sigma[key] = (cf_rest, out_g)
    sigmas = sorted({fam_sigma[g] for g in fams})

    # precompute per-(family, member) rest cost and per-sigma add cost
    rcost_rt = {}    # (gamma, t) -> dp(rest) + one add
    comb_cost = {}   # gamma -> combine + S-add + standalone-member cost
    comb_detail = {} # gamma -> [(ov, p_add, rank_add, n_add_units,
                     #          pcomb, rank_comb, has_cfrest)] (BSP)

    # rests may themselves use materialized product intermediates: each
    # (family, member) gets rest-cover choices, exactly like terms
    rchoices = {}   # (gamma, t) -> [(cover, wall_cost, flop_cost)]
    rest_info = {}  # (gamma, t) -> (rest factors, keep, keep_term)
    for gamma, ctx in fam_ctx.items():
        gsig, cf_rest, out_g = gamma[:3]
        _, cfree, cdom = canon_record(gsig)
        for (tt, idxs, ren, _sg) in ctx:
            term = terms[tt]
            k = len(term["factors"])
            rest = [term["factors"][i] for i in range(k) if i not in idxs]
            rest_labels = {l for _, ls in rest for l in ls}
            keep = sorted({l for _, ls in
                           [term["factors"][i] for i in sorted(idxs)]
                           for l in ls} & rest_labels) + \
                sorted(p for p in range(term["rank"]) if p in rest_labels)
            # eligible blocks: candidate sigs that are subsets of the rest
            rblocks = []
            for size in range(2, len(rest) + 1):
                for cidx in combinations(range(len(rest)), size):
                    cidx = frozenset(cidx)
                    facs = [rest[i] for i in cidx]
                    labs = {l for _, ls in facs for l in ls}
                    outside = set(keep)
                    for j, (_, ls) in enumerate(rest):
                        if j not in cidx:
                            outside |= set(ls)
                    free = labs & outside
                    ssig, sren, ssgn = canon_full(facs, term["dom"], free)
                    if ssig in candset:
                        rblocks.append((cidx, ssig, free, sren, ssgn))
            atom_sets = [set(ls) for _, ls in rest]
            # keep_term: the order EMISSION writes the rest value in
            # (S-frame-renamed cf_rest + kept positions) — the no-op
            # decision is order-sensitive (r:11 of ccsd pinned this).
            ren_inv = {v: k for k, v in ren.items()}
            keep_out = [p for p in range(term["rank"]) if p not in out_g]
            keep_term = [ren_inv[c] for c in cf_rest] + keep_out
            rest_info[(gamma, tt)] = (rest, keep, keep_term)
            rchoices[(gamma, tt)] = cover_choices(atom_sets, rblocks, keep,
                                                  term["dom"], ext)
        # per-output S add + combine costs; only identity-perm members
        # ride in the S-sum (non-identity are standalone, B-006 fix 2)
        comb_cost[gamma] = (0.0, 0)   # (wall, flop)
        comb_detail[gamma] = []       # per-output op accounting (BSP)
        by_out = {}
        for tt, _, _, _ in ctx:
            by_out.setdefault(rep_owner.get(tt), []).append(tt)
        for ov, tts in by_out.items():
            term0 = terms[tts[0]]
            rank0 = (rep_meta or {}).get(tts[0], {}).get("rank",
                                                         term0["rank"])
            p_add = 1     # S-space: cf_rest + keep positions
            for cid in cf_rest:
                p_add *= ext[cdom[cid]]
            pcomb = 1     # combine: cfree + keep positions
            for cid in cfree:
                pcomb *= ext[cdom[cid]]
            n_keep = 0
            for p in range(term0["rank"]):
                if p not in out_g:
                    p_add *= ext[term0["dom"][p]]
                    pcomb *= ext[term0["dom"][p]]
                    n_keep += 1
            rank_add = len(cf_rest) + n_keep
            rank_comb = len(cfree) + n_keep
            n_memb = 0
            for tt in tts:
                n_memb += 1
                meta = (rep_meta or {}).get(tt)
                if meta:
                    n_memb += sum(
                        1 for _lt, pi in meta["members"][1:]
                        if all(p == q for p, q in enumerate(pi)))
            n_add_units = max(0, n_memb - 1)
            comb_detail[gamma].append(
                (ov, p_add, rank_add, n_add_units, pcomb, rank_comb,
                 bool(cf_rest)))
            if os.environ.get("JS_DEBUG"):
                print(f"[comb] gamma={str(gamma)[:60]} p_add={p_add} "
                  f"pcomb={pcomb} n_memb={n_memb} cf_rest={len(cf_rest)} "
                  f"cfree={len(cfree)} n_keep={n_keep} rank0={term0['rank']}",
                  file=sys.stderr)
            cw, cf_ = comb_cost[gamma]
            # Wall accounting for the combine: the flop side charges
            # (2 if cf_rest else 1) * pcomb, and emission realizes ONE step
            # at that flop count. Under the clean-assumed layout that step
            # is a GEMM-class contraction when cf_rest is nonempty
            # (multiply-add convention), else a streaming multiply.
            if cf_rest:
                cw += 2.0 * pcomb / wall_rates().r_gemm
            else:
                cw += 3.0 * pcomb * 8.0 / wall_rates().bw_mul
            # B-010 (C-020 byte gate exposed): S-adds are charged PER
            # CHOSEN MEMBER on the r vars, not per candidate here (the
            # old n_add_units accounting overcounted under partial family
            # coverage — the ccsd 8448-FLOP flop residual was exactly
            # this). h keeps the combine and the first-arg-free FLOP
            # adjustment (-p_add, truthmill (m-1) convention) once per
            # output; NO wall adjustment (the S-sum wall is ~n_memb add
            # units, all charged on r; a negative h wall made the ILP
            # take garbage families — measured on adc2).
            if (2 if cf_rest else 1) * pcomb < p_add:
                # guard: cf_rest not subset of cfree (never seen on the
                # corpus; would make cf negative) — clamp and note
                print(f"B-010 guard: pcomb {pcomb} < p_add {p_add} "
                      f"for {str(gamma)[:60]}", file=sys.stderr)
            cf_ += (2 if cf_rest else 1) * pcomb - p_add
            comb_cost[gamma] = (cw, cf_)
        # B-010 cont'd: non-identity members' standalone plain evals are
        # charged per covered rep on the r vars below (sadd_*), not per
        # candidate here.

    # C-012/C-016 sum-orbit clusters over final-lincomb items: ungrouped
    # output by identical orbit signature. A cluster emits one pre-sum
    # that the whole orbit rides, saving (k-1)*m adds of the output size.
    clusters = []   # (items, saving); items = ("z", rep) | ("h", gamma)
    if rep_orbit and rep_pout:
        p_out_of = {ov: po for tt, (ov, po) in rep_pout.items()}
        items_by_out = defaultdict(list)
        for t in range(len(terms)):
            sig = rep_orbit.get(t, (None, None))[1]
            if sig:
                items_by_out[rep_pout[t][0]].append(("z", t, sig))
        for gamma, ctx in fam_ctx.items():
            sig = fam_sig.get(gamma)
            if sig:
                ovs = []
                for tt, _, _, _ in ctx:
                    ov = rep_pout[tt][0]
                    if ov not in ovs:
                        ovs.append(ov)
                for ov in ovs:
                    items_by_out[ov].append(("h", gamma, sig))
        for ov, items in items_by_out.items():
            rank_ov = next((rep_meta[tt]["rank"]
                            for tt, (o2, _po) in rep_pout.items()
                            if o2 == ov and tt in rep_meta), 0)
            for ks, sig in orbit_clusters(
                    [((it[0], it[1]), it[2]) for it in items]):
                saving = (len(ks) - 1) * len(sig) * p_out_of[ov]
                saving_wall = (len(ks) - 1) * len(sig) * \
                    wallmodel.wall_add_unit(p_out_of[ov], rank_ov,
                                            wall_rates())
                clusters.append((ks, saving, saving_wall, ov, sig,
                                 p_out_of[ov], rank_ov))

    # ---- ILP
    x_idx = {s: i for i, s in enumerate(cand)}
    yvars = []   # (sig, cover, wall, flop)
    for s in cand:
        for cover, w, f in forms[s]:
            yvars.append((s, cover, w, f))
    zvars = []   # (t, cover, wall, flop)
    for t in range(len(terms)):
        for cover, w, f in tchoices[t]:
            zvars.append((t, cover, w, f))
    hvars = sorted(fam_ctx)                    # gamma
    svars = sorted({fam_sigma[g] for g in hvars})
    rvars = [(g, t, ci) for (g, t), chs in rchoices.items()
             for ci in range(len(chs))]

    nx, ny, nz = len(cand), len(yvars), len(zvars)
    nh, ns, nr = len(hvars), len(svars), len(rvars)
    nw = len(clusters)
    n = nx + ny + nz + nh + ns + nr + nw
    h0 = nx + ny + nz
    s0 = h0 + nh
    r0 = s0 + ns
    w0 = r0 + nr
    h_idx = {g: i for i, g in enumerate(hvars)}
    s_idx = {sg: i for i, sg in enumerate(svars)}
    r_idx = {rt: i for i, rt in enumerate(rvars)}
    r_cov = {rt: chs for rt, chs in rchoices.items()}

    # Dual cost vectors: c = v3 wall time (the objective);
    # cf = truthmill-convention FLOPs of the SAME choices (the Axis-1 cap
    # row). Both are linear in the decision variables (F-018 architecture).
    c = np.zeros(n)
    cf = np.zeros(n)
    for j, (_, _, w, f) in enumerate(yvars):
        c[nx + j] = w
        cf[nx + j] = f
    for j, (zt, _, w, f) in enumerate(zvars):
        # final-lincomb add units: an ungrouped rep contributes 1 arg
        # (identity members fold into its coeff) plus one permuted arg
        # per non-identity member (B-007/C-012 exact accounting)
        n_nonid = 0
        meta = (rep_meta or {}).get(zt)
        if meta:
            n_nonid = sum(1 for _lt, pi in meta["members"][1:]
                          if not all(p == q for p, q in enumerate(pi)))
        if rep_pout:
            po = rep_pout[zt][1]
            rank = rep_meta[zt]["rank"] if meta else 0
            # each non-identity member also emits a standalone output
            # permute (FLOP-free but not wall-free; the ccd self-check
            # delta was exactly 8 of these)
            pw = wallmodel.permute_wall(po, rank, wall_rates())
            c[nx + ny + j] = w + (wallmodel.wall_add_unit(po, rank,
                                                          wall_rates())
                                  * (1 + n_nonid)) + pw * n_nonid
            cf[nx + ny + j] = f + po * (1 + n_nonid)
        else:
            c[nx + ny + j] = w
            cf[nx + ny + j] = f
    for j, g in enumerate(hvars):
        # a chosen family contributes 1 final-lincomb arg per owning
        # output (its result); orbit-consistent families (C-016) add one
        # permuted arg per orbit element. B-010: non-consistent members'
        # standalone plain-eval args are charged per covered rep on the
        # r vars, not here.
        lc_units = 0
        lc_wall = 0.0
        if rep_pout:
            fsig = fam_sig.get(g)
            ovs = []
            for tt, _, _, _ in fam_ctx[g]:
                ov, po = rep_pout[tt]
                if ov not in ovs:
                    ovs.append(ov)
            for ov in ovs:
                tt0 = [tt for tt, _, _, _ in fam_ctx[g]
                       if rep_pout[tt][0] == ov][0]
                po = rep_pout[tt0][1]
                rank = rep_meta[tt0]["rank"] if tt0 in rep_meta else 0
                n_args = 1 + len(fsig) if fsig is not None else 1
                lc_units += po * n_args
                lc_wall += wallmodel.wall_add_unit(po, rank,
                                                   wall_rates()) * n_args
        cw, cfl = comb_cost[g]
        c[h0 + j] = cw + lc_wall
        cf[h0 + j] = cfl + lc_units
    # B-010 per-member S-add + standalone plain-eval charges (per
    # CHOSEN member — partial family coverage is priced exactly).
    sadd_w = {}
    sadd_f = {}
    for gamma, ctxf in fam_ctx.items():
        gsig, cf_rest, out_g = gamma[:3]
        _, cfree, cdom = canon_record(gsig)
        for (tt, idxs, _, _) in ctxf:
            term = terms[tt]
            w_acc = 0.0
            f_acc = 0
            if rep_pout:
                ov, po = rep_pout[tt]
                rank = (rep_meta or {}).get(tt, {}).get(
                    "rank", term["rank"])
                # S-arg: one read of the S-space per chosen member
                for (ov2, p_add, rank_add, _na, _pc, _rc, _h) in \
                        comb_detail.get(gamma, []):
                    if ov2 == ov:
                        w_acc += wallmodel.wall_add_unit(
                            p_add, rank_add, wall_rates())
                        f_acc += p_add
                # non-consistent family: standalone plain evals per
                # non-identity member of this rep (+ one final arg each)
                if fam_sig.get(gamma) is None:
                    meta = (rep_meta or {}).get(tt)
                    if meta:
                        for _lt, pi in meta["members"][1:]:
                            if all(p == q for p, q in enumerate(pi)):
                                continue
                            w0_, f0_, _, _ = dp2(
                                [list(ls) for _, ls in term["factors"]],
                                list(range(term["rank"])), term["dom"],
                                ext)
                            w_acc += w0_ + wallmodel.wall_add_unit(
                                po, rank, wall_rates())
                            f_acc += f0_ + po
            sadd_w[(gamma, tt)] = w_acc
            sadd_f[(gamma, tt)] = f_acc
    for j, (g, t, ci) in enumerate(rvars):
        c[r0 + j] = r_cov[(g, t)][ci][1] + sadd_w[(g, t)]
        cf[r0 + j] = r_cov[(g, t)][ci][2] + sadd_f[(g, t)]
    # C-012/C-016 sum-orbit clusters: if every item of a cluster is
    # chosen (reps z-covered, families chosen), the final lincomb merges
    # the orbit over one pre-sum, saving (k-1)*m adds of the output size.
    for ci, (_items, saving, saving_wall, *_meta) in \
            enumerate(clusters):
        c[w0 + ci] = -saving_wall
        cf[w0 + ci] = -saving

    rows, lb, ub = [], [], []
    # exactly one formation per materialized sig
    for i, s in enumerate(cand):
        row = lil_matrix((1, n))
        row[0, i] = 1.0
        for j, (ys, _, _, _) in enumerate(yvars):
            if ys == s:
                row[0, nx + j] = -1.0
        rows.append(row); lb.append(0.0); ub.append(0.0)
    for j, (ys, cover, _, _) in enumerate(yvars):
        for b in cover:
            row = lil_matrix((1, n))
            row[0, nx + j] = 1.0
            row[0, x_idx[b[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
    # term coverage: plain cover OR one family membership
    for t in range(len(terms)):
        row = lil_matrix((1, n))
        for j, (zt, _, _, _) in enumerate(zvars):
            if zt == t:
                row[0, nx + ny + j] = 1.0
        for j, (g, tt, ci) in enumerate(rvars):
            if tt == t:
                row[0, r0 + j] = 1.0
        rows.append(row); lb.append(1.0); ub.append(1.0)
    for j, (zt, cover, _, _) in enumerate(zvars):
        for b in cover:
            row = lil_matrix((1, n))
            row[0, nx + ny + j] = 1.0
            row[0, x_idx[b[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
    # r <= h, r <= x_B for blocks in the rest cover; h <= s; h <= x_g
    for j, (g, t, ci) in enumerate(rvars):
        row = lil_matrix((1, n))
        row[0, r0 + j] = 1.0
        row[0, h0 + h_idx[g]] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        for b in r_cov[(g, t)][ci][0]:
            row = lil_matrix((1, n))
            row[0, r0 + j] = 1.0
            row[0, x_idx[b[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
    for j, g in enumerate(hvars):
        row = lil_matrix((1, n))
        row[0, h0 + j] = 1.0
        row[0, s0 + s_idx[fam_sigma[g]]] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        # B-010: a chosen family must cover >= 1 member (else it is pure
        # waste — and the first-arg-free flop adjustment would be a
        # discount exploit; ccsd_energy fixture exposed this)
        row = lil_matrix((1, n))
        row[0, h0 + j] = 1.0
        for jj, (g2, _t, _ci) in enumerate(rvars):
            if g2 == g:
                row[0, r0 + jj] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        if g[0] in candset:
            row = lil_matrix((1, n))
            row[0, h0 + j] = 1.0
            row[0, x_idx[g[0]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)

    # w_C <= (item chosen): z-sum per rep, h per family
    for ci, (cl_items, _saving, _sw, *_meta) in enumerate(clusters):
        for kind, idx in cl_items:
            row = lil_matrix((1, n))
            row[0, w0 + ci] = 1.0
            if kind == "z":
                for j, (zt, _, _, _) in enumerate(zvars):
                    if zt == idx:
                        row[0, nx + ny + j] = -1.0
            else:
                row[0, h0 + h_idx[idx]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)

    ctx = dict(c=c, cf=cf, rows=rows, lb=lb, ub=ub, n=n, nx=nx, ny=ny,
               nz=nz, nh=nh, ns=ns, nr=nr, nw=nw, h0=h0, s0=s0, r0=r0,
               w0=w0, h_idx=h_idx, s_idx=s_idx, r_idx=r_idx, r_cov=r_cov,
               cand=cand, yvars=yvars, zvars=zvars, hvars=hvars,
               svars=svars, rvars=rvars, clusters=clusters,
               fam_ctx=fam_ctx, fam_sig=fam_sig, U=U, forms=forms,
               tchoices=tchoices, rchoices=rchoices, sub_of=sub_of,
               candset=candset, fams=fams, fam_sigma=fam_sigma,
               comb_cost=comb_cost, comb_detail=comb_detail, terms=terms,
               rest_info=rest_info,
               ext=ext, rep_meta=rep_meta, rep_pout=rep_pout,
               rep_orbit=rep_orbit, x_idx=x_idx, t0=t0)
    byte_accounting(ctx)
    return ctx


def byte_accounting(ctx):
    """C-020 R1/R2/R3(a): per-decision-var bytes-moved (cb), traffic
    time at R2 regime rates (ct), in-L3 bytes (cbi), and bytes-live
    upper-bound (live_vec + live_const), mirroring emission exactly
    (B-010: per-CHOSEN-member family accounting; single-atom no-op
    evals materialize no value). Self-check (hard gate): cb@x +
    traffic_const must equal traffic_candidate(emitted) and
    live_vec@x + live_const must equal live_ub_candidate(emitted) +
    resident. A divergence is a pricing bug — stop and fix."""
    terms = ctx["terms"]
    ext = ctx["ext"]
    rep_meta = ctx["rep_meta"] or {}
    rep_pout = ctx["rep_pout"] or {}
    nx, ny = ctx["nx"], ctx["ny"]
    h0, s0, r0, w0 = ctx["h0"], ctx["s0"], ctx["r0"], ctx["w0"]
    n = ctx["n"]
    fam_ctx, fam_sig = ctx["fam_ctx"], ctx["fam_sig"]
    rates = wall_rates()

    def _b(labels, dom):
        p = 1
        for l in labels:
            p *= ext[dom[l]]
        return 8.0 * p

    def _t(bytes_, rank):
        """R2 traffic time: bytes / regime rate (rank class + L3 knee,
        re-classified per solve via ext)."""
        if rank >= 5:
            bw = rates.bw_hi_in if bytes_ <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            bw = rates.bw_lo_in if bytes_ <= rates.l3_bytes \
                else rates.bw_lo_out
        return bytes_ / bw

    cb = np.zeros(n)
    ct = np.zeros(n)
    cbi = np.zeros(n)
    live = np.zeros(n)
    _dbg = {}

    def acc(idx, b, rank, lv=0.0, tag=None):
        cb[idx] += b
        ct[idx] += _t(b, rank)
        if b <= rates.l3_bytes:
            cbi[idx] += b
        live[idx] += lv
        if tag:
            _dbg[tag] = _dbg.get(tag, 0.0) + b

    # resident inputs (const): max bytes per tensor id over usages
    tb = {}
    for term in terms:
        for tid, ls in term["factors"]:
            tb[tid] = max(tb.get(tid, 0.0), _b(ls, term["dom"]))
    resident = sum(tb.values())
    p_out_of = {}
    for t, (ov, po) in rep_pout.items():
        p_out_of[ov] = po
    rank_of = {t: rep_meta.get(t, {}).get("rank", 0)
               for t in rep_pout}
    # const: final lincomb output writes (one per output)
    traffic_const = sum(8.0 * po for po in p_out_of.values())
    live_const = resident + traffic_const

    def n_nonid(t):
        meta = rep_meta.get(t)
        if not meta:
            return 0
        return sum(1 for _lt, pi in meta["members"][1:]
                   if not all(p == q for p, q in enumerate(pi)))

    def tree_acc(idx, atoms, out_labels, dom, orders, root_bytes, tag,
                 emit_order=None):
        """Traffic of the cover's emitted tree; live = internal steps'
        outputs + the root value IFF an op is actually emitted
        (single-atom no-op covers materialize nothing)."""
        b, t, bi, il = dp_tree_traffic(atoms, out_labels, dom, ext,
                                       orders, emit_order)
        cb[idx] += b
        ct[idx] += t
        cbi[idx] += bi
        _dbg[tag] = _dbg.get(tag, 0.0) + b
        emitted = b > 0.0
        live[idx] += il + (root_bytes if emitted else 0.0)
        return b

    # y vars: formation tree traffic; the root value bytes ride x_s
    # ONLY if an op is emitted (else the sig's value is the atom itself)
    y_root = {}
    for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
        rec = ctx["U"][ys]
        atoms = _cover_atoms([set(ls) for _, ls in rec["cfactors"]],
                             cover)
        rb = _b(sorted(rec["cfree"]), rec["cdom"])
        b = tree_acc(nx + j, atoms, list(rec["cfree"]), rec["cdom"],
                     cover_leaf_orders(cover, rec["cfactors"]), rb, "y")
        y_root[(ys, j)] = (b > 0.0, rb)
    # x vars: charged at solve time via the y linkage — approximated by
    # max over covers (an upper bound; the self-check uses the chosen
    # cover's exact value via y, see finish_solve live check note).
    # NB: for exactness the root bytes ride the y var when emitted.
    # z vars: eval tree + final-lincomb args + permute ops
    for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
        term = terms[zt]
        atoms = _cover_atoms([set(ls) for _, ls in term["factors"]],
                             cover)
        rb = 0.0
        if rep_pout:
            ov, po = rep_pout[zt]
            rb = po * 8.0
        tree_acc(nx + ny + j, atoms, list(range(term["rank"])),
                 term["dom"], cover_leaf_orders(cover, term["factors"]),
                 rb, "z_eval")
        if rep_pout:
            ov, po = rep_pout[zt]
            rank = rank_of[zt]
            nn = n_nonid(zt)
            acc(nx + ny + j, po * 8.0 * (1 + nn), rank, tag="z_args")
            acc(nx + ny + j, po * 16.0 * nn, rank,
                lv=po * 8.0 * nn, tag="z_perm")
    # r vars: rest tree + S-arg read (B-010 per chosen member) +
    # non-consistent-family standalone plain member evals
    for j, (g, t, ci) in enumerate(ctx["rvars"]):
        cover, _w, _f = ctx["r_cov"][(g, t)][ci]
        rest, keep, keep_term = ctx["rest_info"][(g, t)]
        term = terms[t]
        atoms = _cover_atoms([set(ls) for _, ls in rest], cover)
        tree_acc(r0 + j, atoms, keep, term["dom"],
                 cover_leaf_orders(cover, rest), _b(keep, term["dom"]),
                 "r", emit_order=keep_term)
        if rep_pout:
            ov, po = rep_pout[t]
            rank = rank_of.get(t, term["rank"])
            for (ov2, p_add, rank_add, _na, _pc, _rc, _h) in \
                    ctx["comb_detail"].get(g, []):
                if ov2 == ov:
                    acc(r0 + j, p_add * 8.0, rank_add, tag="r_Sarg")
            if fam_sig.get(g) is None:
                meta = rep_meta.get(t)
                if meta:
                    for _lt, pi in meta["members"][1:]:
                        if all(p == q for p, q in enumerate(pi)):
                            continue
                        atoms_p = [list(ls) for _, ls in
                                   term["factors"]]
                        tree_acc(r0 + j, atoms_p,
                                 list(range(term["rank"])), term["dom"],
                                 None, po * 8.0, "h_plain")
                        acc(r0 + j, po * 8.0, rank, tag="h_plain_arg")
    # h vars: per owning output — S-sum output write + combine einsum +
    # final-lincomb args + (consistent) orbit permute ops
    for gi, g in enumerate(ctx["hvars"]):
        gsig = g[0]
        _body, cfree, cdom = canon_record(gsig)
        for (ov, p_add, rank_add, n_add, pcomb, rank_comb, has_cr) \
                in ctx["comb_detail"][g]:
            po = p_out_of.get(ov, 0)
            rank = rank_of.get(
                next((tt for tt, _, _, _ in fam_ctx[g]
                      if rep_pout.get(tt, (None, None))[0] == ov), None),
                rank_comb)
            acc(h0 + gi, p_add * 8.0, rank_add, tag="h_S")  # S write
            bcof = _b(sorted(cfree), cdom)
            acc(h0 + gi, bcof + p_add * 8.0 + po * 8.0, rank_comb,
                tag="h_comb")
            live[h0 + gi] += p_add * 8.0 + po * 8.0
            fsig = fam_sig.get(g)
            na = 1 + len(fsig) if fsig is not None else 1
            acc(h0 + gi, po * 8.0 * na, rank, tag="h_args")
            if fsig is not None:
                acc(h0 + gi, po * 16.0 * len(fsig), rank,
                    lv=po * 8.0 * len(fsig), tag="h_perm")
    # w vars (clusters): pre-sum op + cluster permutes + final-arg and
    # per-item-permute deltas (see NOTES.md C-020 derivation)
    for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
            enumerate(ctx["clusters"]):
        k = len(ks)
        m = len(sig)
        tr = po * 8.0 * ((k + 1) - (k - 1) * (1 + m) - 2 * (k - 1) * m)
        acc(w0 + ci, tr, rank, tag="w")
        live[w0 + ci] += po * 8.0 * ((1 + m) - k * m)

    ctx["cb"] = cb
    ctx["ct"] = ct
    ctx["cbi"] = cbi
    ctx["live_vec"] = live
    ctx["live_const"] = live_const
    ctx["traffic_const"] = traffic_const
    ctx["resident_bytes"] = resident
    ctx["cb_debug"] = dict(_dbg)
    ctx["flop_const"] = float(sum(p_out_of.values()))

def finish_solve(ctx, xs, fun, status, mip_gap, t_build, extra_stats=None):
    """Shared post-solve packing for the global arm: stats + chosen +
    sol dict (identical structure for every objective)."""
    cand, yvars, zvars = ctx["cand"], ctx["yvars"], ctx["zvars"]
    hvars, rvars, clusters = ctx["hvars"], ctx["rvars"], ctx["clusters"]
    c, cf = ctx["c"], ctx["cf"]
    nx, ny, nh, ns, nr, nw = (ctx["nx"], ctx["ny"], ctx["nh"], ctx["ns"],
                              ctx["nr"], ctx["nw"])
    h0, r0, w0 = ctx["h0"], ctx["r0"], ctx["w0"]
    U, fam_ctx, fam_sig = ctx["U"], ctx["fam_ctx"], ctx["fam_sig"]
    r_cov = ctx["r_cov"]
    stats = {"U": len(U), "candidates": len(cand), "vars": ctx["n"],
             "constraints": len(ctx["rows"]), "build_s": t_build,
             "families": nh, "sigmas": ns, "status": status,
             "mip_gap": mip_gap, "flop_cap": None}
    if extra_stats:
        stats.update(extra_stats)
    stats["flops_at_solution"] = float(cf @ xs)
    # truthmill's (m-1) convention for the final lincomb: cf charges po
    # per arg; emitted flops are (n_args - 1)*po — the difference is the
    # constant sum of output sizes. flops_emitted_exact must equal the
    # emitted candidate's priced flops EXACTLY (B-010 closed the ccsd
    # 8448 residual — it was the partial-coverage family overcount).
    stats["flops_emitted_exact"] = float(cf @ xs) - ctx["flop_const"]
    stats["objective_wall_s"] = float(fun)
    # C-020 third-currency diagnostics (self-checked against the emitted
    # program in run_battery)
    stats["traffic_model_bytes"] = float(ctx["cb"] @ xs) \
        + ctx["traffic_const"]
    stats["traffic_in_l3_bytes"] = float(ctx["cbi"] @ xs)
    stats["live_ub_model_bytes"] = float(ctx["live_vec"] @ xs) \
        + ctx["live_const"]
    stats["resident_bytes"] = ctx["resident_bytes"]
    # diagnostic payload for the wall self-check (diag_wall.py): chosen
    # vars with their (wall, flop) costs
    stats["chosen"] = {
        "x": [(s, 0.0, 0.0) for i, s in enumerate(cand) if xs[i] > 0.5],
        "y": [(str(ys), yvars[j][2], yvars[j][3])
              for j, (ys, _, _, _) in enumerate(yvars) if xs[nx + j] > 0.5],
        "z": [(zt, zvars[j][2], zvars[j][3],
               c[nx + ny + j] - zvars[j][2], cf[nx + ny + j] - zvars[j][3])
              for j, (zt, _, _, _) in enumerate(zvars)
              if xs[nx + ny + j] > 0.5],
        "h": [(str(g), c[h0 + j], cf[h0 + j])
              for j, g in enumerate(hvars) if xs[h0 + j] > 0.5],
        "r": [(str(rvars[j]), c[r0 + j], cf[r0 + j])
              for j in range(nr) if xs[r0 + j] > 0.5],
        "w": [(ci, c[w0 + ci], cf[w0 + ci])
              for ci in range(nw) if xs[w0 + ci] > 0.5],
    }
    sol = {
        "fam_ctx": fam_ctx,
        "fam_sig": fam_sig,
        "x": {s for i, s in enumerate(cand) if xs[i] > 0.5},
        "y": {ys: cover for j, (ys, cover, _, _) in enumerate(yvars)
              if xs[nx + j] > 0.5},
        "z": {t: cover for j, (t, cover, _, _) in enumerate(zvars)
              if xs[nx + ny + j] > 0.5},
        "h": {hvars[j] for j in range(nh) if xs[h0 + j] > 0.5},
        "r": {rvars[j]: r_cov[(rvars[j][0], rvars[j][1])][rvars[j][2]][0]
              for j in range(nr) if xs[r0 + j] > 0.5},
    }
    if ctx.get("additive") == "biclique":
        descs, bc_all = bc_descriptors(ctx, xs)
        sol["bc"] = descs
        sol["bc_all"] = bc_all
        stats["bicliques_active"] = len(descs)
    return (fun, sol, U, stats), stats


def solve_global(terms, ext, time_limit=300, sums=True,
                 partial_keep=True, rep_meta=None, rep_pout=None,
                 rep_orbit=None, byte_weight=0.0, live_cap=None,
                 additive="family"):
    """Exact multi-level sharing ILP, serial-sum wall objective
    (optionally + byte_weight x R2 traffic time, C-020), optional R3(a)
    bytes-live cap row. additive selects the additive layer: "family"
    (C-004 lineage) or "biclique" (C-023 mask hierarchy).
    Returns ((obj, sol, U, stats), stats)."""
    if additive == "biclique":
        ctx = build_global_biclique(terms, ext, rep_meta, rep_pout,
                                    rep_orbit)
    else:
        ctx = build_global(terms, ext, sums, partial_keep, rep_meta,
                           rep_pout, rep_orbit)
    from scipy.sparse import vstack
    rows = list(ctx["rows"])
    lb = list(ctx["lb"])
    ub = list(ctx["ub"])
    if live_cap is not None:
        row = lil_matrix((1, ctx["n"]))
        for j in range(ctx["n"]):
            if ctx["live_vec"][j]:
                row[0, j] = ctx["live_vec"][j]
        rows.append(row)
        lb.append(-np.inf)
        ub.append(live_cap - ctx["live_const"])
    A = vstack(rows).tocsr()
    t_build = time_mod.time() - ctx["t0"]
    cobj = ctx["c"] + byte_weight * ctx["ct"]
    res = milp(c=cobj, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(ctx["n"]),
               bounds=Bounds(np.zeros(ctx["n"]), np.ones(ctx["n"])),
               options={"time_limit": time_limit})
    if res.x is None:
        stats = {"status": res.status, "build_s": t_build,
                 "vars": ctx["n"], "constraints": A.shape[0]}
        return None, stats
    return finish_solve(ctx, res.x, res.fun, res.status,
                        getattr(res, "mip_gap", None), t_build)


# NOTE (task decision, recorded in NOTES.md): an Axis-1 FLOP cap row
# (F-018 architecture) was implemented, then REMOVED by user decision
# after capped ccd-nosym proved infeasible (a cf accounting gap on the
# nosym path made the cap unsatisfiable despite a known 1.016x feasible
# point). The cap is RESTORED as an option for the Stage-C BSP encoding
# (user decision (a), 2026-11-10): makespan objective + cap <= 1.05x
# baseline, verified feasible against the known sym solution before it
# is trusted.


# ------------------------------------------------- Stage C: BSP encoding

BSP_QUOTAS = (1, 2, 4, 8, 12, 16)
BSP_P = 16


def bsp_throughput(s, q, curve):
    """Stage A time_i(k) curves as throughput multipliers."""
    if curve == "ramp":
        return 1.0 + (s - 1.0) * (q - 1) / (BSP_P - 1)
    return min(q, max(1.0, s))  # frontier


# _cover_atoms is module-level (shared with byte_accounting).


def solve_global_bsp(terms, ext, time_limit=300, sums=True,
                     partial_keep=True, rep_meta=None, rep_pout=None,
                     rep_orbit=None, curve="ramp", cap=None, cuts=None,
                     hooker_cuts=None, floor=False, relax=False):
    """Stage-C joint structure x scheduling encoding: the same cover/
    family/rest decision variables as solve_global, but the objective is
    the level-synchronized (BSP) makespan C_max = sum_level D_l.

    Encoding (design: CLASSES.md C-019 Stage C):
    - every op-generating choice var gets quota copies (BSP_QUOTAS);
      duration(op, q) is a build-time constant from the Stage A curve
      over per-op t1/t16 prices (wallmodel, Rates(1)/Rates(16)).
    - static level assignment: item-DAG longest-chain depth (references
      always point at strict sub-blocks, so depth is choice-independent
      and sound); precedence is level separation, no big-M needed.
    - D_l >= duration(op,q) for each present op in level l;
      D_l >= (1/P) * sum thread-work of present ops in level l
      (per-level thread knapsack).
    - orbit permutes of unclustered items get presence indicators
      p >= chosen - sum_cluster w (lower bound, so they are counted
      exactly when the item is chosen but not clustered).
    - final lincomb per output: duration = sum of present-contrib add
      units (quota fixed at the lincomb class k*, its speedup is
      uniform so the quota does not affect selection).
    - optional Axis-1 FLOP cap row cf <= cap (user decision (a)).
    Returns ((obj, sol, U, stats), stats) with obj = BSP makespan.
    """
    ctx = build_global(terms, ext, sums, partial_keep, rep_meta,
                       rep_pout, rep_orbit)
    t0 = ctx["t0"]
    r1 = wallmodel.Rates(threads=1)
    r16 = wallmodel.Rates(threads=16)
    terms_l = ctx["terms"]
    U, candset, cand = ctx["U"], ctx["candset"], ctx["cand"]
    nx, ny, nz, nh, ns, nr, nw = (ctx["nx"], ctx["ny"], ctx["nz"],
                                  ctx["nh"], ctx["ns"], ctx["nr"],
                                  ctx["nw"])
    n0 = ctx["n"]
    h0, s0, r0, w0 = ctx["h0"], ctx["s0"], ctx["r0"], ctx["w0"]
    rep_meta = rep_meta or {}
    fam_ctx, fam_sig = ctx["fam_ctx"], ctx["fam_sig"]

    def dp2r(atoms, out, dom, rates):
        return wallmodel.dp_tree_wall(atoms, out, dom, ext, rates,
                                      step_cost)[0]

    def cover_tree_ops(atoms, out_labels, dom):
        """Faithful per-step expansion of a cover choice: emission
        realizes multi-atom covers as the dp2-optimal BINARY TREE of
        dependent 2-input steps (shared tree), so the BSP model must
        see one op per tree step, not one op of total-tree duration
        (root cause of the ccd encoding pessimism — measured 46% gap
        before the fix). Returns (max_stage, [(stage, t1, t16)]) with
        stage = intra-tree depth from leaves (root = max_stage)."""
        w, _f, tree, rl = wallmodel.dp_tree_wall(
            atoms, out_labels, dom, ext, r1, step_cost)

        def stage(node):
            if isinstance(node, int):
                return -1
            return 1 + max(stage(node[0]), stage(node[1]))

        def mask(node):
            if isinstance(node, int):
                return 1 << node
            return mask(node[0]) | mask(node[1])

        priced = []

        def walk(node):
            lt, rt = node
            la = atoms[lt] if isinstance(lt, int) else walk(lt)
            lb = atoms[rt] if isinstance(rt, int) else walk(rt)
            out_l = list(rl(mask(node)))
            st = stage(node)
            t1 = wallmodel.einsum_wall([list(la), list(lb)], out_l,
                                       dom, ext, r1,
                                       layout="clean_assumed")
            t16 = wallmodel.einsum_wall([list(la), list(lb)], out_l,
                                        dom, ext, r16,
                                        layout="clean_assumed")
            priced.append((st, t1, t16))
            return out_l

        if isinstance(tree, int):
            return 0, []   # single atom: no contraction step
        walk(tree)
        return max(s for s, _t1, _t16 in priced), priced

    # ---- static levels over the candidate-sig DAG. Levels are
    # PER-COVER-CHOICE (each choice references exactly the blocks in its
    # own cover): sound and choice-independent, and much tighter than
    # per-item upper bounds (max-over-possible-blocks inflated ccd's
    # objective by 25% vs its own emitted DAG — measured).
    depth = {}
    for s in sorted(cand, key=lambda s: len(U[s]["cfactors"])):
        blocks = [ss for _i, ss, _f, _r, _s2 in ctx["sub_of"][s]
                  if ss in candset]
        depth[s] = 1 + max((depth[b] for b in blocks), default=-1)
    def cover_lvl(cover):
        return 1 + max((depth[b[1]] for b in cover), default=-1)

    # ---- op inventory: (level, t1, t16, presence var index); levels
    # are assigned in the loops below (tree-stage aware).
    ops = []
    op_kind = []
    Lcomb = {}
    y_root_lvl = {}
    for j, (ys, cover, w, _f) in enumerate(ctx["yvars"]):
        rec = U[ys]
        atoms = _cover_atoms([set(ls) for _, ls in rec["cfactors"]],
                             cover)
        max_st, steps_p = cover_tree_ops(atoms, list(rec["cfree"]),
                                         rec["cdom"])
        base = cover_lvl(cover)
        for st, t1s, t16s in steps_p:
            ops.append((base + st, t1s, t16s, nx + j))
            op_kind.append(f"y:{str(ys)[:24]}")
        y_root_lvl[ys] = max(y_root_lvl.get(ys, -1), base + max_st)
    z_lvl = []
    for j, (zt, cover, w, _f) in enumerate(ctx["zvars"]):
        term = terms_l[zt]
        atoms = _cover_atoms([set(ls) for _, ls in term["factors"]],
                             cover)
        max_st, steps_p = cover_tree_ops(atoms,
                                         list(range(term["rank"])),
                                         term["dom"])
        base = cover_lvl(cover)
        for st, t1s, t16s in steps_p:
            ops.append((base + st, t1s, t16s, nx + ny + j))
            op_kind.append(f"z:{zt}")
        z_lvl.append(base + max_st)
    z_lvl_max = {}
    for j, (zt, _c, _w, _f) in enumerate(ctx["zvars"]):
        z_lvl_max[zt] = max(z_lvl_max.get(zt, -1), z_lvl[j])
    # rest factor sets: shared with byte_accounting via ctx
    rest_of = ctx["rest_info"]
    r_lvl = []
    r_lvl_max = {}
    for j, (g, t, ci) in enumerate(ctx["rvars"]):
        cover, w, _f = ctx["r_cov"][(g, t)][ci]
        rest, keep, _keep_term = rest_of[(g, t)]
        term = terms_l[t]
        atoms = _cover_atoms([set(ls) for _, ls in rest], cover)
        max_st, steps_p = cover_tree_ops(atoms, keep, term["dom"])
        base = cover_lvl(cover)
        for st, t1s, t16s in steps_p:
            ops.append((base + st, t1s, t16s, r0 + j))
            op_kind.append(f"r:{str(g)[:14]},{t}")
        r_lvl.append(base + max_st)
        r_lvl_max[(g, t)] = max(r_lvl_max.get((g, t), -1),
                                base + max_st)
    for gi, g in enumerate(ctx["hvars"]):
        v = h0 + gi
        gsig = g[0]
        for (ov, p_add, rank_add, n_add, pcomb, rank_comb, has_cfrest) \
                in ctx["comb_detail"][g]:
            ls = 1 + max((r_lvl_max[(g, tt)] for tt, _, _, _ in
                          fam_ctx[g] if ctx["rep_pout"][tt][0] == ov),
                         default=-1)
            t1a = wallmodel.wall_add_unit(p_add, rank_add, r1) \
                * max(1, n_add)
            t16a = wallmodel.wall_add_unit(p_add, rank_add, r16) \
                * max(1, n_add)
            ops.append((ls, t1a, t16a, v))
            op_kind.append(f"S:{str(g)[:20]}")
            dc = y_root_lvl.get(gsig, -1)
            lc = 1 + max(ls, dc)
            if has_cfrest:
                t1c, t16c = 2.0 * pcomb / r1.r_gemm, \
                    2.0 * pcomb / r16.r_gemm
            else:
                t1c, t16c = 3.0 * pcomb * 8.0 / r1.bw_mul, \
                    3.0 * pcomb * 8.0 / r16.bw_mul
            ops.append((lc, t1c, t16c, v))
            op_kind.append(f"comb:{str(g)[:20]}")
            Lcomb[(g, ov)] = lc
        # non-identity members of non-consistent families: standalone
        # plain evals (presence h, base level 0 — raw tensors only)
        if fam_sig.get(g) is None:
            for tt, _, _, _ in fam_ctx[g]:
                meta = rep_meta.get(tt)
                if not meta:
                    continue
                for _lt, pi in meta["members"][1:]:
                    if all(p == q for p, q in enumerate(pi)):
                        continue
                    term = terms_l[tt]
                    atoms = [list(ls) for _, ls in term["factors"]]
                    max_st, steps_p = cover_tree_ops(
                        atoms, list(range(term["rank"])), term["dom"])
                    for st, t1s, t16s in steps_p:
                        ops.append((st, t1s, t16s, v))
                        op_kind.append("plain_member")
    # cluster pre-sum ops + cluster orbit permutes
    item_level = {}   # ("w", ci, ov) -> level
    for ci, (ks, saving, saving_wall, ov, sig, po, rank) in \
            enumerate(ctx["clusters"]):
        v = w0 + ci
        levs = []
        for kind, idx in ks:
            levs.append(z_lvl_max[idx] if kind == "z"
                        else Lcomb.get((idx, ov), 0))
        lw = 1 + max(levs, default=-1)
        t1s = wallmodel.wall_add_unit(po, rank, r1) * len(ks)
        t16s = wallmodel.wall_add_unit(po, rank, r16) * len(ks)
        ops.append((lw, t1s, t16s, v))
        op_kind.append(f"wsum:{ci}")
        item_level[("w", ci, ov)] = lw
        for pi2, rho in sig:
            t1p = wallmodel.permute_wall(po, rank, r1)
            t16p = wallmodel.permute_wall(po, rank, r16)
            ops.append((lw + 1, t1p, t16p, v))
            op_kind.append(f"wperm:{ci}")

    # ---- permute-presence indicators for unclustered items, and the
    #      final-lincomb level per output
    new_rows = []   # (kind, coeffs, lb, ub); kind in {"eq", "ineq"}
    n_var = n0
    # z items per output: (term idx, ov, sig, n_nonid, po, rank)
    z_items = []
    if rep_pout:
        for t in range(len(terms_l)):
            ov, po = rep_pout[t]
            sig = (rep_orbit or {}).get(t, (None, None))[1]
            rank = rep_meta.get(t, {}).get("rank", 0)
            n_nonid = 0
            meta = rep_meta.get(t)
            if meta:
                n_nonid = sum(1 for _lt, pi in meta["members"][1:]
                              if not all(p == q for p, q in
                                         enumerate(pi)))
            z_items.append((t, ov, sig, n_nonid, po, rank))
    # cluster membership per item key
    cluster_of = {}
    for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
            enumerate(ctx["clusters"]):
        for kind, idx in ks:
            cluster_of.setdefault((kind, idx), []).append(ci)

    perm_inds = []   # (new_var, level, n_perms, po, rank)
    for (t, ov, sig, n_nonid, po, rank) in z_items:
        nperms = len(sig) if sig else n_nonid
        if nperms == 0:
            continue
        pv = n_var
        n_var += 1
        lvl = z_lvl_max[t] + 1
        perm_inds.append((pv, lvl, nperms, po, rank))
        # p <= 1 - w_c per containing cluster:  p + w_c <= 1
        for ci in cluster_of.get(("z", t), []):
            new_rows.append(("ineq", {pv: 1.0, w0 + ci: 1.0}, None, 1.0))
        # p >= zsum_t - sum w_c  <=>  zsum - p - sumw <= 0
        coeffs = {pv: -1.0}
        for j, (zt, _c, _w, _f) in enumerate(ctx["zvars"]):
            if zt == t:
                coeffs[nx + ny + j] = coeffs.get(nx + ny + j, 0.0) + 1.0
        for ci in cluster_of.get(("z", t), []):
            coeffs[w0 + ci] = coeffs.get(w0 + ci, 0.0) - 1.0
        new_rows.append(("ineq", coeffs, None, 0.0))
    # consistent-family orbit permutes (unclustered)
    for gi, g in enumerate(ctx["hvars"]):
        fsig = fam_sig.get(g)
        if fsig is None:
            continue
        ovs = []
        for tt, _, _, _ in fam_ctx[g]:
            ov = ctx["rep_pout"][tt][0]
            if ov not in ovs:
                ovs.append(ov)
        for ov in ovs:
            po, rank = None, 0
            for tt, _, _, _ in fam_ctx[g]:
                if ctx["rep_pout"][tt][0] == ov:
                    po = ctx["rep_pout"][tt][1]
                    rank = rep_meta.get(tt, {}).get("rank", 0)
                    break
            pv = n_var
            n_var += 1
            lvl = Lcomb.get((g, ov), 0) + 1
            perm_inds.append((pv, lvl, len(fsig), po, rank))
            for ci in cluster_of.get(("h", g), []):
                new_rows.append(("ineq", {pv: 1.0, w0 + ci: 1.0},
                                 None, 1.0))
            coeffs = {pv: -1.0, h0 + gi: 1.0}
            for ci in cluster_of.get(("h", g), []):
                coeffs[w0 + ci] = coeffs.get(w0 + ci, 0.0) - 1.0
            new_rows.append(("ineq", coeffs, None, 0.0))
    # permute ops for indicators (one op per perm)
    for (pv, lvl, nperms, po, rank) in perm_inds:
        for _ in range(nperms):
            t1p = wallmodel.permute_wall(po, rank, r1)
            t16p = wallmodel.permute_wall(po, rank, r16)
            ops.append((lvl, t1p, t16p, pv))
            op_kind.append(f"perm:{pv}")

    # ---- final lincomb per output (duration = present-contrib units
    #      at quota k* = 16, lincomb class; linear, see docstring)
    Lmax = 0
    final_lvl = {}
    if rep_pout:
        outs = sorted({ov for ov, _ in rep_pout.values()})
    else:
        outs = [None]
    for ov in outs:
        levs = []
        for t, ov2, _sig, _n, _po, _r in z_items:
            if ov2 == ov:
                levs.append(z_lvl_max[t])
        for (g, ov2), lc in Lcomb.items():
            if ov2 == ov:
                levs.append(lc)
        for ci, (ks, _sv, _sw, ov2, _sig, _po, _r) in \
                enumerate(ctx["clusters"]):
            if ov2 == ov:
                levs.append(item_level[("w", ci, ov2)] + 1)
        lf = 1 + max(levs, default=-1)
        final_lvl[ov] = lf
        Lmax = max(Lmax, lf)
    Lmax = max(Lmax, max((l for l, _t1, _t16, _v in ops), default=0))
    nlev = Lmax + 1

    # ---- assemble vars: qsel copies per op, D per level
    op_qsel = []   # (list of (var, q, dur), level, presence var)
    for (lvl, t1, t16, v) in ops:
        s = t1 / t16 if t16 > 0 else 1.0
        qs = [q for q in BSP_QUOTAS if q <= BSP_P] if s > 1.0 else [1]
        qsel = []
        for q in qs:
            qsel.append((n_var, q, t1 / bsp_throughput(s, q, curve)))
            n_var += 1
        op_qsel.append((qsel, lvl, v))
    D0 = n_var
    n_var += nlev

    # rows: qsel exactness + duration + level work
    for (qsel, lvl, v) in op_qsel:
        coeffs = {qv: 1.0 for qv, _q, _d in qsel}
        coeffs[v] = -1.0
        new_rows.append(("eq", coeffs, 0.0, 0.0))
        # D_l >= sum d*qsel
        coeffs = {D0 + lvl: 1.0}
        for qv, _q, d in qsel:
            coeffs[qv] = -d
        new_rows.append(("ineq", coeffs, 0.0, None))
    for lvl in range(nlev):
        coeffs = {D0 + lvl: 1.0}
        demand = {}
        any_op = False
        for (qsel, lvl2, _v) in op_qsel:
            if lvl2 != lvl:
                continue
            any_op = True
            for qv, q, d in qsel:
                coeffs[qv] = coeffs.get(qv, 0.0) - q * d / BSP_P
                demand[qv] = demand.get(qv, 0.0) + q
        if any_op:
            new_rows.append(("ineq", coeffs, 0.0, None))
            # concurrent-demand knapsack: the ops of a level must fit
            # the thread budget AT ONCE (concurrent-start); without
            # this row the linear work/P bound is an UNSOUND relaxation
            # (it admitted 19-thread mixes at cap 16 — verified on mp3)
            new_rows.append(("ineq", demand, None, BSP_P))
    # final lincomb rows: D_lf >= sum present * units (t16 at k*=16)
    for ov, lf in final_lvl.items():
        coeffs = {D0 + lf: 1.0}
        for (t, ov2, sig, n_nonid, po, rank) in z_items:
            if ov2 != ov:
                continue
            u16 = wallmodel.wall_add_unit(po, rank, r16)
            cnt = (len(sig) if sig else n_nonid) + 1
            for j, (zt, _c, _w, _f) in enumerate(ctx["zvars"]):
                if zt == t:
                    coeffs[nx + ny + j] = \
                        coeffs.get(nx + ny + j, 0.0) - cnt * u16
        for gi, g in enumerate(ctx["hvars"]):
            fsig = fam_sig.get(g)
            for tt, _, _, _ in fam_ctx[g]:
                if ctx["rep_pout"][tt][0] != ov:
                    continue
                po = ctx["rep_pout"][tt][1]
                rank = rep_meta.get(tt, {}).get("rank", 0)
                u16 = wallmodel.wall_add_unit(po, rank, r16)
                if fsig is not None:
                    cnt = 1 + len(fsig)
                else:
                    cnt = 1
                    meta = rep_meta.get(tt)
                    if meta:
                        cnt += sum(1 for _lt, pi in meta["members"][1:]
                                   if not all(p == q for p, q in
                                              enumerate(pi)))
                coeffs[h0 + gi] = coeffs.get(h0 + gi, 0.0) - cnt * u16
                break   # once per family per output
        for ci, (ks, _sv, _sw, ov2, sig, po, rank) in \
                enumerate(ctx["clusters"]):
            if ov2 != ov:
                continue
            u16 = wallmodel.wall_add_unit(po, rank, r16)
            cnt = (len(ks) - 1) * (len(sig) + 1)
            coeffs[w0 + ci] = coeffs.get(w0 + ci, 0.0) + cnt * u16
        new_rows.append(("ineq", coeffs, 0.0, None))
    # Axis-1 cap row
    if cap is not None:
        coeffs = {j: ctx["cf"][j] for j in range(n0)}
        new_rows.append(("ineq", coeffs, None, cap))
    # Benders no-good cuts (Stage C scaling path): forbid exact
    # previously-evaluated choice assignments
    for S in (cuts or []):
        coeffs = {i: 1.0 for i in S}
        new_rows.append(("ineq", coeffs, None, len(S) - 1))

    # ---- eta (makespan objective var) + Hooker inference-dual cuts
    # eta definition rows:
    #   surrogate mode: eta = sum_l D_l (BSP surrogate; sound UPPER
    #     bound on true makespan for the same structure — measured)
    #   floor mode:     eta >= W1(x)/P, W1 = serial wall of the chosen
    #     structure (valid global LOWER bound on makespan: thread-work
    #     per op >= t1 for our curves, s<=P)
    # Hooker value cuts (priority 1, literature pass): for visited
    # structure S with true makespan M and valid LB,
    #   eta >= M - (M - LB) * b_S(x),
    #   b_S(x) = |S| - sum_{i in S} x_i + sum_{i not in S} x_i
    # exact at x == S, defaults to LB elsewhere. Magnitude-carrying at
    # the visited point — the cut family Stage C's no-good failure
    # demanded.
    ETA = n_var
    n_var += 1
    if floor:
        coeffs = {ETA: 1.0}
        for j in range(n0):
            if ctx["c"][j] != 0:
                coeffs[j] = -ctx["c"][j] / BSP_P
        new_rows.append(("ineq", coeffs, 0.0, None))
    else:
        coeffs = {ETA: 1.0}
        for l in range(nlev):
            coeffs[D0 + l] = -1.0
        new_rows.append(("eq", coeffs, 0.0, 0.0))
    for (S, M, LB) in (hooker_cuts or []):
        coeffs = {ETA: 1.0}
        inS = set(S)
        for i in range(n0):
            if i in inS:
                coeffs[i] = -(M - LB)
            else:
                coeffs[i] = (M - LB)
        new_rows.append(("ineq", coeffs, M - (M - LB) * len(S), None))

    # ---- build the final matrices
    from scipy.sparse import dok_matrix, vstack, csr_matrix, hstack
    all_lb = list(ctx["lb"])
    all_ub = list(ctx["ub"])
    new_sparse = []
    for _kind, coeffs, lo, hi in new_rows:
        row = dok_matrix((1, n_var))
        for j, vcoef in coeffs.items():
            row[0, j] = vcoef
        new_sparse.append(row.tocsr())
        all_lb.append(-np.inf if lo is None else lo)
        all_ub.append(np.inf if hi is None else hi)
    A_base = vstack(list(ctx["rows"])).tocsr()
    pad = csr_matrix((A_base.shape[0], n_var - A_base.shape[1]))
    A_base = hstack([A_base, pad]).tocsr()
    A = vstack([A_base, *new_sparse]).tocsr()
    lbv = np.array(all_lb)
    ubv = np.array(all_ub)
    cobj = np.zeros(n_var)
    cobj[ETA] = 1.0
    integrality = np.ones(n_var)
    integrality[D0:] = 0.0
    bounds = Bounds(
        np.zeros(n_var),
        np.concatenate([np.ones(n_var - nlev - 1),
                        np.full(nlev + 1, np.inf)]))
    t_build = time_mod.time() - t0

    if relax:
        # LP relaxation of the whole joint model (SDC/TU skeleton
        # question: is the relaxation near-integral?)
        integrality = np.zeros(n_var)
        bounds = Bounds(
            np.zeros(n_var),
            np.concatenate([np.ones(n_var - nlev - 1),
                            np.full(nlev + 1, np.inf)]))
        res = milp(c=cobj, constraints=LinearConstraint(A, lbv, ubv),
                   integrality=integrality, bounds=bounds,
                   options={"time_limit": time_limit})
        return ((float(res.fun) if res.fun is not None else None),
                {"status": res.status, "relaxed": True})
    res = milp(c=cobj, constraints=LinearConstraint(A, lbv, ubv),
               integrality=integrality, bounds=bounds,
               options={"time_limit": time_limit})
    if res.x is None:
        stats = {"status": res.status, "build_s": t_build,
                 "vars": n_var, "constraints": A.shape[0],
                 "bsp": True, "curve": curve, "flop_cap": cap}
        return None, stats
    xs = res.x[:n0]
    bsp_ops = []
    for oi, (qsel, lvl, v) in enumerate(op_qsel):
        q_chosen = [q for qv, q, d in qsel if res.x[qv] > 0.5]
        bsp_ops.append({"level": lvl, "pres": round(float(res.x[v]), 3),
                        "quota": q_chosen,
                        "dur": {q: d for _qv, q, d in qsel},
                        "kind": op_kind[oi]})
    return finish_solve(ctx, xs, res.fun, res.status,
                        getattr(res, "mip_gap", None), t_build,
                        extra_stats={"bsp": True, "curve": curve,
                                     "flop_cap": cap,
                                     "levels": nlev,
                                     "bsp_vars": n_var,
                                     "bsp_ops": bsp_ops,
                                     "chosen_idx": [i for i in range(n0)
                                                    if res.x[i] > 0.5],
                                     "floor": floor,
                                     "eta": float(res.x[ETA]),
                                     "D": list(res.x[D0:D0 + nlev])})


# ------------------------------------------------------------------ the ILP

def keep_out_full(term):
    return tuple(range(term["rank"]))


def solve_definition(terms, ext, cap=None):
    """One definition (one output). Returns None or
    (obj, chosen, siginfo, groups, perms); chosen[rep_t] =
    (subset, grouped_sig_or_None), keyed by representative term index."""
    groups, perms, _ = term_groups(terms)
    rep_ids = [m[0] for _, m in groups]
    rep_terms = [terms[t] for t in rep_ids]
    entries, siginfo = shared_candidates(rep_terms)
    sigs = sorted(siginfo)
    x_idx = {s: i for i, s in enumerate(sigs)}

    icost = {}
    for s in sigs:
        info = siginfo[s]
        cfacs = [list(ls) for _, ls in info["cfactors"]]
        cst, _, _ = dp_tree(cfacs, info["cfree"], info["cdom"], ext)
        icost[s] = cst

    def out_size(term):
        p = 1
        for l in range(term["rank"]):
            p *= ext[term["dom"][l]]
        return p

    # per-term choices: (t, subset, grouped_sig_or_None, cost)
    zvars = []
    for t, term in enumerate(rep_terms):
        osize = out_size(term)
        for subset in disjoint_subsets(entries[t]):
            used = frozenset().union(*(e[0] for e in subset)) if subset \
                else frozenset()
            singles = [list(ls) for i, (_, ls) in enumerate(term["factors"])
                       if i not in used]
            # ungrouped: all extracted sigs are atoms
            atoms = [sorted(e[2]) for e in subset] + singles
            cst, _, _ = dp_tree(atoms, list(range(term["rank"])),
                                term["dom"], ext)
            zvars.append((t, subset, None, cst))
            # grouped variants: one ENTRY of the subset factors out; the rest
            # (including other entries, even of the same sig) sums first.
            for ei, e in enumerate(subset):
                g = e[1]
                rest = [sorted(x[2]) for j, x in enumerate(subset)
                        if j != ei] + singles
                if not rest:
                    continue
                rest_labels = set().union(*(set(a) for a in rest))
                # v1: group only full-keep rests (carry free(g) union out),
                # so the sum space is uniform and permutes stay pure.
                if not (set(e[2]) | set(range(term["rank"]))) <= rest_labels:
                    continue
                keep = sorted(e[2]) + list(range(term["rank"]))
                cst, _, _ = dp_tree(rest, keep, term["dom"], ext)
                add = 1
                for l in keep:
                    add *= ext[term["dom"][l]]
                ckeep = tuple(sorted(e[3][l] for l in e[2]))
                zvars.append((t, subset, (g, ckeep, keep_out_full(term), ei),
                              cst + add - osize))

    nz = len(zvars)
    xsigs = sigs
    nx = len(xsigs)
    # group vars keyed by (sig, canonical keep ids, keep-out, ) -- the
    # entry index within the subset is per-term and not part of the key
    gkeys = sorted({z[2][:3] for z in zvars if z[2] is not None})
    w_idx = {k: i for i, k in enumerate(gkeys)}
    wbase = nz + nx
    nw = len(gkeys)
    n = nz + nx + nw

    c = np.zeros(n)
    for j, (_, _, _, cst) in enumerate(zvars):
        c[j] = zvars[j][3]
    for i, s in enumerate(xsigs):
        c[nz + i] = icost[s]
    r0 = terms[0]["rank"]
    osize = 1
    for l in range(r0):
        osize *= ext[terms[0]["dom"][l]]
    for k, (s, ckeep, keep_out) in enumerate(gkeys):
        info = siginfo[s]
        p = 1
        for l in info["cfree"]:
            p *= ext[info["cdom"][l]]
        for l in keep_out:
            p *= ext[terms[0]["dom"][l]]
        # group cost: one combine g x S + one lincomb arg; the intermediate
        # itself is charged via x_s (constraint w <= x below)
        c[wbase + k] = 2 * p + osize
    integrality = np.ones(n)
    bounds = Bounds(np.zeros(n), np.ones(n))

    rows, lb, ub = [], [], []
    for t in range(len(rep_terms)):
        row = lil_matrix((1, n))
        for j, (zt, _, _, _) in enumerate(zvars):
            if zt == t:
                row[0, j] = 1.0
        rows.append(row)
        lb.append(1.0)
        ub.append(1.0)
    for j, (t, subset, grouped, _) in enumerate(zvars):
        for ei, e in enumerate(subset):
            row = lil_matrix((1, n))
            row[0, j] = 1.0
            if grouped is not None and ei == grouped[3]:
                row[0, wbase + w_idx[grouped[:3]]] = -1.0  # needs w_group
            else:
                row[0, nz + x_idx[e[1]]] = -1.0            # needs x_g
            rows.append(row)
            lb.append(-np.inf)
            ub.append(0.0)
    # group requires its intermediate materialized: w_gk <= x_sig
    for k, (s, _, _) in enumerate(gkeys):
        row = lil_matrix((1, n))
        row[0, wbase + k] = 1.0
        row[0, nz + x_idx[s]] = -1.0
        rows.append(row)
        lb.append(-np.inf)
        ub.append(0.0)
    if cap is not None:
        row = lil_matrix((1, n))
        for j in range(n):
            row[0, j] = c[j]
        rows.append(row)
        lb.append(0.0)
        ub.append(cap)

    from scipy.sparse import vstack
    A = vstack(rows).tocsr()
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub),
               integrality=integrality, bounds=bounds,
               options={"time_limit": 300})
    if res.x is None:
        return None
    xs = res.x
    chosen = {}
    for j, (t, subset, grouped, _) in enumerate(zvars):
        if xs[j] > 0.5:
            chosen[rep_ids[t]] = (subset, grouped)
    return res.fun, chosen, siginfo, groups, perms


# ---------------------------------------------------------------- emission

def emit_binary_tree(values, leaf_info, out_order, dom, ext, sign=1):
    """Emit a binary contraction tree over `leaf_info` = [(argref_dict,
    labels tuple in that arg's own axis order)]. The root's declared output
    order is `out_order`; internal nodes keep labels needed later, sorted.
    `sign` folds a +/-1 into the root step's coeff (B-006 formation signs).
    Returns (argref of result, output labels tuple)."""
    if len(leaf_info) == 1 and sign == 1:
        ref, ls = leaf_info[0]
        if tuple(ls) == tuple(out_order):
            return ref, tuple(out_order)
        vid = len(values)
        labs = sorted(set(ls) | set(out_order))
        values.append({"Einsum": {
            "coeff": [1, 1],
            "code": {"inputs": [list(ls)], "output": list(out_order),
                     "domains": {str(l): dom[l] for l in labs}},
            "args": [ref]}})
        return {"Value": vid}, tuple(out_order)

    if len(leaf_info) == 1:
        # sign == -1 with a single leaf: emit a scaling step
        ref, ls = leaf_info[0]
        vid = len(values)
        labs = sorted(set(ls) | set(out_order))
        values.append({"Einsum": {
            "coeff": [sign, 1],
            "code": {"inputs": [list(ls)], "output": list(out_order),
                     "domains": {str(l): dom[l] for l in labs}},
            "args": [ref]}})
        return {"Value": vid}, tuple(out_order)

    # The tree priced in the ILP is the wall-optimal one (objective swap);
    # emission must build exactly that tree for the self-check to hold.
    _, _, tree, _ = wallmodel.dp_tree_wall([list(ls) for _, ls in leaf_info],
                                           list(out_order), dom, ext,
                                           wall_rates(), step_cost)

    def emit(node, is_root):
        if isinstance(node, int):
            ref, ls = leaf_info[node]
            return ref, tuple(ls), {node}
        refa, la, seta = emit(node[0], False)
        refb, lb, setb = emit(node[1], False)
        inside = set(la) | set(lb)
        outside = set(out_order)
        for i, (_, ls) in enumerate(leaf_info):
            if i not in (seta | setb):
                outside |= set(ls)
        keep = sorted(inside & outside)
        out = list(out_order) if is_root else keep
        vid = len(values)
        labs = sorted(set(la) | set(lb) | set(out))
        values.append({"Einsum": {
            "coeff": [sign if is_root else 1, 1],
            "code": {"inputs": [list(la), list(lb)], "output": out,
                     "domains": {str(l): dom[l] for l in labs}},
            "args": [refa, refb]}})
        return {"Value": vid}, tuple(out), seta | setb

    ref, out, _ = emit(tree, True)
    return ref, out


S_BASE = 100000  # namespace for group-sum intermediate labels


def emit_program(problem, ext):
    """Full pipeline: per output definition, ILP+DP, emit one Program."""
    values = []
    outputs = []
    report = []
    for ov in problem["reference"]["outputs"]:
        terms, r = parse_terms(problem, ov)
        res = solve_definition(terms, ext)
        if res is None:
            raise RuntimeError(f"ILP failed on output {ov}")
        obj, chosen, siginfo, groups, perms = res
        members_of = {m[0]: m for _, m in groups}

        indiv, grouped = set(), defaultdict(list)
        for rep_t, (subset, g) in chosen.items():
            for ei, e in enumerate(subset):
                if g is not None and ei == g[3]:
                    grouped[g[:3]].append(rep_t)
                else:
                    indiv.add(e[1])

        sig_value = {}
        for s in sorted(indiv | {g for (g, _, _) in grouped}):
            info = siginfo[s]
            leaf_info = [({"Tensor": tid}, ls) for tid, ls in
                         info["cfactors"]]
            ref, out = emit_binary_tree(values, leaf_info,
                                        list(info["cfree"]), info["cdom"],
                                        ext)
            sig_value[s] = (ref, out)

        def emit_rest(rep_t, keep_term_labels, skip_sig, skip_ei=-1):
            term = terms[rep_t]
            subset, _ = chosen[rep_t]
            usedf = frozenset().union(*(e[0] for e in subset)) if subset \
                else frozenset()
            leaf_info = []
            for ei, e in enumerate(subset):
                if ei == skip_ei:
                    continue
                _, sig, free, ren = e
                ref, order = sig_value[sig]
                ren_inv = {v: k for k, v in ren.items()}
                leaf_info.append((ref, tuple(ren_inv[c] for c in order)))
            for i, (tid, ls) in enumerate(term["factors"]):
                if i not in usedf:
                    leaf_info.append(({"Tensor": tid}, tuple(ls)))
            return emit_binary_tree(values, leaf_info, keep_term_labels,
                                    term["dom"], ext)

        contribs = []   # (argref, coeff) for the final lincomb

        for (g, ckeep, keep_out), reps in grouped.items():
            info = siginfo[g]
            cfree = list(info["cfree"])
            s_order = [S_BASE + c for c in ckeep] + list(keep_out)
            s_dom = {str(S_BASE + c): info["cdom"][c] for c in ckeep}
            for l in keep_out:
                s_dom[str(l)] = terms[0]["dom"][l]
            sum_args, sum_coeffs, sum_inputs = [], [], []
            for rep_t in reps:
                ge = chosen[rep_t][0][chosen[rep_t][1][3]]
                ren_inv = {v: k for k, v in ge[3].items()}
                keep_term = [ren_inv[c] for c in ckeep] + list(keep_out)
                ref, _ = emit_rest(rep_t, keep_term, g, chosen[rep_t][1][3])
                for t in members_of[rep_t]:
                    pi = perms[t]
                    if all(p == q for p, q in enumerate(pi)):
                        sum_args.append(ref)
                    else:
                        out_tuple = ([S_BASE + c for c in ckeep]
                                     + [pi[q] for q in keep_out])
                        used = set(s_order) | set(out_tuple)
                        vid = len(values)
                        values.append({"Einsum": {
                            "coeff": [1, 1],
                            "code": {
                                "inputs": [s_order],
                                "output": out_tuple,
                                "domains": {str(l): s_dom[str(l)]
                                            if str(l) in s_dom else
                                            terms[0]["dom"][l]
                                            for l in sorted(used)}},
                            "args": [ref]}})
                        sum_args.append({"Value": vid})
                    sum_coeffs.append(terms[t]["coeff"])
            vid = len(values)
            values.append({"LinComb": {
                "coeff": [[c.numerator, c.denominator] for c in sum_coeffs],
                "code": {"inputs": sum_inputs,
                         "output": s_order, "domains": dict(s_dom)},
                "args": sum_args}})
            # combine g x S -> out (rep space)
            rep0 = reps[0]
            ge0 = chosen[rep0][0][chosen[rep0][1][3]]
            ren_inv0 = {v: k for k, v in ge0[3].items()}
            gref, gorder = sig_value[g]
            gin = [S_BASE + cid if cid in ckeep else ren_inv0[cid]
                   for cid in gorder]
            step_dom = dict(s_dom)
            for l in gin + s_order:
                if l < S_BASE and str(l) not in step_dom:
                    step_dom[str(l)] = terms[0]["dom"][l]
            vid2 = len(values)
            values.append({"Einsum": {
                "coeff": [1, 1],
                "code": {"inputs": [gin, s_order],
                         "output": list(range(r)),
                         "domains": step_dom},
                "args": [gref, {"Value": vid}]}})
            contribs.append(({"Value": vid2}, Fraction(1)))

        # ungrouped reps: evaluate once, permute per member
        for rep_t, (subset, g) in chosen.items():
            if g is not None:
                continue
            ref, _ = emit_rest(rep_t, list(range(r)), None)
            for t in members_of[rep_t]:
                pi = perms[t]
                if all(p == q for p, q in enumerate(pi)):
                    contribs.append((ref, terms[t]["coeff"]))
                else:
                    vid = len(values)
                    outdom = {str(l): terms[t]["dom"][l] for l in range(r)}
                    values.append({"Einsum": {
                        "coeff": [1, 1],
                        "code": {"inputs": [list(range(r))],
                                 "output": [pi_inv[p] for p in range(r)],
                                 "domains": outdom},
                        "args": [ref]}})
                    contribs.append(({"Value": vid}, terms[t]["coeff"]))

        outdom = {str(l): terms[0]["dom"][l] for l in range(r)}
        vid = len(values)
        values.append({"LinComb": {
            "coeff": [[cf.numerator, cf.denominator] for _, cf in contribs],
            "code": {"inputs": [list(range(r))] * len(contribs),
                     "output": list(range(r)),
                     "domains": outdom},
            "args": [ref for ref, _ in contribs]}})
        outputs.append(vid)
        report.append((ov, len(terms), len(groups), int(obj)))
    return {"values": values, "outputs": outputs}, report


# ------------------------------------------------- global-arm emission

def member_instance_signs(mterm, n_cofactor, gsig, r):
    """(s_g, s_rest): orbit signs of the member's cofactor instance and its
    rest vs the shared canonical forms. +1/+1 when no symmetries."""
    if not SYMS:
        return 1, 1
    for cidx in combinations(range(len(mterm["factors"])), n_cofactor):
        facs = [mterm["factors"][i] for i in cidx]
        labs = {l for _, ls in facs for l in ls}
        outside = set(range(r))
        for j, (_, ls) in enumerate(mterm["factors"]):
            if j not in cidx:
                outside |= set(ls)
        free = labs & outside
        msig, mren, msgn = canon_full(facs, mterm["dom"], free)
        if msig == gsig:
            rest = [mterm["factors"][i]
                    for i in range(len(mterm["factors"])) if i not in cidx]
            rest_labs = {l for _, ls in rest for l in ls}
            s_rest = canon_full(rest, mterm["dom"], rest_labs)[2]
            return msgn, s_rest
    raise RuntimeError("member instance not found")


def emit_global(solpack, ext, unit_log=None):
    """Emit one Program from a joint global-ILP solution.

    Sign conventions (verified by the oracle): every emitted intermediate is
    its canonical form; a written instance equals (orbit sign) x canonical,
    so true contributions pick up coeff x (product of instance signs).
    Permutes use output=[pi_inv(q)] (settled by numpy microtest).

    unit_log (C-022): if a list is passed, it is extended with one unit
    tag per emitted value (parallel to the returned values array), so a
    caller can reorder the program by units and renumber.
    Tags: ("y", sig) formation trees, ("z", tg) rep evals, ("r", gamma,
    tg, ci) rest trees, ("S", gamma, ov) family S-sums, ("comb", gamma,
    ov) combines, ("plain", tg, t) standalone member evals, ("wsum", ov,
    sig) cluster pre-sums, ("wperm", ov, sig) cluster permutes,
    ("iperm", key, ov) item orbit permutes, ("final", ov) final lincombs."""
    U = solpack["U"]
    sol = solpack["sol"]
    per_out = solpack["per_out"]
    all_terms = solpack["all_terms"]
    fam_ctx = sol["fam_ctx"]
    values = []

    # --- materialized intermediates, smallest first (blocks are strict
    #     subsets: factor count is a valid topological order)
    sig_ref = {}
    for s in sorted(sol["x"], key=lambda s: len(U[s]["cfactors"])):
        _n0 = len(values)
        rec = U[s]
        cover = sol["y"][s]
        used = frozenset().union(*(b[0] for b in cover)) if cover \
            else frozenset()
        leaf_info = []
        fsign = 1   # product of block orbit signs (B-006): the block
        # instance inside this canonical form is fsign x canonical
        for (idxs, subsig, _free, ren, bsgn) in cover:
            fsign *= bsgn
            bref, border = sig_ref[subsig]
            ren_inv = {v: k for k, v in ren.items()}
            leaf_info.append((bref, tuple(ren_inv[c] for c in border)))
        for i, (tid, ls) in enumerate(rec["cfactors"]):
            if i not in used:
                leaf_info.append(({"Tensor": tid}, tuple(ls)))
        ref, out = emit_binary_tree(values, leaf_info, list(rec["cfree"]),
                                    rec["cdom"], ext, sign=fsign)
        sig_ref[s] = (ref, out)
        if unit_log is not None:
            unit_log.extend([("y", s)] * (len(values) - _n0))

    def _tag(mark, n0_):
        if unit_log is not None:
            unit_log.extend([mark] * (len(values) - n0_))

    def cofactor_ref(gsig):
        if gsig in sig_ref:
            return sig_ref[gsig]
        body, cfree, cdom = canon_record(gsig)
        assert len(body) == 1
        tid, ls = body[0]
        return {"Tensor": tid}, tuple(ls)

    grouped_reps = {t for (_, t, _) in sol["r"]}

    outputs = []
    for pod in per_out:
        terms = pod["terms"]
        r = pod["rank"]
        perms = pod["perms"]
        tsigns = pod["tsigns"]
        groups = pod["groups"]
        members_of = {m[0]: m for _, m in groups}
        reps = sorted(m[0] for _, m in groups)
        base = pod["rep_base"]

        contribs = []
        fam_items = []   # (gamma, ref): orbit-consistent family results
        bc_items = []    # (tag, ref, sigK): active biclique results
        fam_sig = sol.get("fam_sig", {})

        for gamma in sorted(sol["h"]):
            members = [(t, ci) for (g2, t, ci) in sol["r"]
                       if g2 == gamma and base <= t < base + len(reps)]
            if not members:
                continue
            gsig, cf_rest, out_g = gamma[:3]
            _, g_cfree, g_cdom = canon_record(gsig)
            keep_out = [p for p in range(r) if p not in out_g]
            s_order = [S_BASE + c for c in cf_rest] + keep_out
            s_dom = {str(S_BASE + c): g_cdom[c] for c in cf_rest}
            for l in keep_out:
                s_dom[str(l)] = terms[0]["dom"][l]
            sum_args, sum_coeffs, sum_inputs = [], [], []
            first_ren_inv = None
            for (tg, ci) in members:
                local_rep = reps[tg - base]
                term = terms[local_rep]
                rentry = [e for e in fam_ctx[gamma] if e[0] == tg][0]
                ren = rentry[2]
                s_g = rentry[3]
                ren_inv = {v: k for k, v in ren.items()}
                if first_ren_inv is None:
                    first_ren_inv = ren_inv
                keep_term = [ren_inv[c] for c in cf_rest] + keep_out
                cover = sol["r"][(gamma, tg, ci)]
                # rep's rest multiplier = block signs; member multiplier
                # additionally needs canon-sign ratio of written rests
                rest = [term["factors"][i]
                        for i in range(len(term["factors"]))
                        if i not in rentry[1]]
                s_rest = 1
                for b in cover:
                    if len(b) > 4:
                        s_rest *= b[4]
                s_rest_rep_written = canon_full(rest, term["dom"],
                                                set(keep_term))[2] \
                    if SYMS else 1
                leaf_info = []
                covered_rest = set()
                for b in cover:
                    bref, border = sig_ref[b[1]]
                    bren_inv = {v: k for k, v in b[3].items()}
                    leaf_info.append((bref, tuple(bren_inv[c]
                                                  for c in border)))
                    covered_rest |= set(b[0])
                for i, (tid, ls) in enumerate(rest):
                    if i not in covered_rest:
                        leaf_info.append(({"Tensor": tid}, tuple(ls)))
                _n0 = len(values)
                ref, _ = emit_binary_tree(values, leaf_info, keep_term,
                                          term["dom"], ext)
                _tag(("r", gamma, tg, ci), _n0)
                # members: identity ride directly; non-identity members
                # are emitted separately as plain full evaluations (the
                # post-family section) and charged in the ILP — they must
                # NOT join the S-sum (B-006: the pi-mapped own-rest member
                # cancels the rep's rest under antisymmetry).
                for t in members_of[local_rep]:
                    pi = perms[t]
                    is_id = all(p == q for p, q in enumerate(pi))
                    if not is_id:
                        continue
                    sum_args.append(ref)
                    sum_inputs.append(list(s_order))
                    if t == local_rep:
                        sum_coeffs.append(terms[t]["coeff"]
                                          * s_g * s_rest)
                    else:
                        # B-011: identity-perm members ride the rep's
                        # rest value; the whole-term orbit sign ratio
                        # (tsigns[t]*tsigns[rep]) is the ENTIRE correct
                        # folding — the per-instance sign factors
                        # (s_g_m, s_rest_m, s_rest_rep_written)
                        # double-count and misflip. Measured: h1 wants
                        # s_orbit alone (s_rest_rep_written=+1 there,
                        # -1 in h2), h2's t4 has s_rest_m=-1 with truth
                        # +1/4; only the pure s_orbit formula matches
                        # both fixtures and the serial path's verified
                        # c_eff computation.
                        s_orbit = tsigns[t] * tsigns[local_rep]
                        if os.environ.get("JS_DEBUG_SIGNS"):
                            print(f"[signs] fam member t={t} "
                                  f"rep={local_rep}: coeff={terms[t]['coeff']} "
                                  f"s_orbit={s_orbit} s_rest={s_rest}",
                                  file=sys.stderr)
                        sum_coeffs.append(terms[t]["coeff"]
                                          * s_orbit
                                          * s_rest)
            _n0 = len(values)
            vid = len(values)
            values.append({"LinComb": {
                "coeff": [[c.numerator, c.denominator] for c in sum_coeffs],
                "code": {"inputs": sum_inputs,
                         "output": s_order, "domains": dict(s_dom)},
                "args": sum_args}})
            _tag(("S", gamma, pod["ov"]), _n0)
            gref, gorder = cofactor_ref(gsig)
            gin = [S_BASE + cid if cid in cf_rest else first_ren_inv[cid]
                   for cid in gorder]
            step_dom = dict(s_dom)
            for l in gin:
                if l < S_BASE and str(l) not in step_dom:
                    step_dom[str(l)] = terms[0]["dom"][l]
            _n0 = len(values)
            vid2 = len(values)
            values.append({"Einsum": {
                "coeff": [1, 1],
                "code": {"inputs": [gin, s_order], "output": list(range(r)),
                         "domains": step_dom},
                "args": [gref, {"Value": vid}]}})
            _tag(("comb", gamma, pod["ov"]), _n0)
            if fam_sig.get(gamma):
                # C-016: orbit-consistent — the whole perm orbit rides
                # the family result; members are NOT emitted standalone
                fam_items.append((gamma, {"Value": vid2}))
            else:
                contribs.append(({"Value": vid2}, Fraction(1)))

        # C-023: biclique-covered reps (mask hierarchy) — emitted
        # INLINE, per pod (NOT spliced after the fact — the splice's
        # renumbering was the C-021 phase-2 bug). Descriptor schema
        # (v3, role frames):
        #   {"ov", "rank", "left"/"right": [(sig, coeff, axis_fp)]
        #      with axis_fp[j] = frame position of the node value's
        #      axis j (native body order for singletons, sorted-cfree
        #      for formed values),
        #    "frameL"/"frameR": sorted role tuples (("out", p) |
        #      ("ctr", dom)), "pairing": ((fiL, fiR) contracted frame
        #      position pairs), "orbit_sig": [(perm, ratio)] ride
        #      (lattice path) or absent + "nonid_plain" (mono path)}
        # The combine namespace comes from the roles alone: output
        # positions by role, contracted axes paired by synthetic ids —
        # no rens (measured: mixed-term frames need role-pinned keys).
        for bc in sol.get("bc", []):
            if bc["ov"] != pod["ov"]:
                continue
            r_ = pod["rank"]
            tdom = {}
            for _tm in pod["terms"]:
                tdom.update(_tm["dom"])
            frameL, frameR, pairing = bc["frameL"], bc["frameR"], \
                bc["pairing"]
            side_ref = {}
            side_frame = {}
            side_fold = {"L": Fraction(1), "R": Fraction(1)}
            for side, nodes in (("L", bc["left"]), ("R", bc["right"])):
                frame = frameL if side == "L" else frameR
                flab = list(range(len(frame)))
                fdom = {str(i): (tdom[role[1]] if role[0] == "out"
                                 else role[1])
                        for i, role in enumerate(frame)}
                if len(nodes) == 1:
                    # skip-fold: no side-sum op; the combine reads the
                    # node value directly, coeff folded into the
                    # combine's einsum coeff; the node's NATIVE axis
                    # order maps to the frame via axis_fp
                    sig, coef, axis_fp = nodes[0]
                    body2, _cf2, _cd2 = canon_record(sig)
                    if sig in sig_ref:
                        side_ref[side] = sig_ref[sig][0]
                    else:
                        assert len(body2) == 1
                        side_ref[side] = {"Tensor": body2[0][0]}
                    side_fold[side] = coef
                    # skip-folded: store axis_fp (native axis j ->
                    # frame position) for the combine's input labels
                    side_frame[side] = list(axis_fp)
                    continue
                args, coeffs, inps = [], [], []
                for sig, coef, axis_fp in nodes:
                    body2, _cf2, _cd2 = canon_record(sig)
                    if sig in sig_ref:
                        args.append(sig_ref[sig][0])
                    else:
                        assert len(body2) == 1
                        args.append({"Tensor": body2[0][0]})
                    inps.append(list(axis_fp))
                    coeffs.append(coef)
                _n0 = len(values)
                vid = len(values)
                values.append({"LinComb": {
                    "coeff": [[c.numerator, c.denominator]
                              for c in coeffs],
                    "code": {"inputs": inps,
                             "output": flab,
                             "domains": fdom},
                    "args": args}})
                _tag((f"b{side}sum", id(bc)), _n0)
                side_ref[side] = {"Value": vid}
                side_frame[side] = flab   # sum output: frame order
            # one synthetic label per pairing leg; the SAME label at
            # both endpoints (separate per-side maps — a frame
            # position can appear as fiL in one pair and fiR in
            # another when the pairing is crossed; a shared dict
            # clobbers and degenerates the combine — measured on
            # ccsd_lambda bic with pairing ((0,1),(1,0)))
            synL = {}
            synR = {}
            for k, (fiL, fiR) in enumerate(pairing):
                synL[fiL] = S_BASE + 3000 + k
                synR[fiR] = S_BASE + 3000 + k

            def _gin_lab(i, frame, syn):
                role = frame[i]
                if role[0] == "out":
                    return role[1], tdom[role[1]]
                return syn[i], role[1]

            def _gin(side, frame, syn):
                """(labels, label->dom) for the side's combine input:
                summed side: value axes in frame order; skip-folded:
                axis_fp (native axis j -> frame position)."""
                sf = side_frame[side]
                pairs = []
                if sorted(sf) == list(range(len(frame))) and \
                        sf != list(range(len(frame))):
                    # skip-folded axis map (native -> frame)
                    pairs = [_gin_lab(sf[j], frame, syn)
                             for j in range(len(frame))]
                else:
                    pairs = [_gin_lab(i, frame, syn)
                             for i in range(len(frame))]
                return pairs
            ginL_pairs = _gin("L", frameL, synL)
            ginR_pairs = _gin("R", frameR, synR)
            ginL = [p[0] for p in ginL_pairs]
            ginR = [p[0] for p in ginR_pairs]
            comb_dom = {}
            for l, d in ginL_pairs + ginR_pairs:
                comb_dom[str(l)] = d
            for p in range(r_):
                comb_dom[str(p)] = tdom[p]
            _n0 = len(values)
            vidc = len(values)
            fold = side_fold["L"] * side_fold["R"]
            values.append({"Einsum": {
                "coeff": [fold.numerator, fold.denominator],
                "code": {"inputs": [ginL, ginR],
                         "output": list(range(r_)),
                         "domains": comb_dom},
                "args": [side_ref["L"], side_ref["R"]]}})
            _tag(("bcomb", id(bc)), _n0)
            if "orbit_sig" in bc:
                # C-023 lattice path: the combine result is a
                # final-lincomb item carrying the used class's orbit
                # signature (rides and clusters handled below)
                bc_items.append((bc["tag"], {"Value": vidc},
                                 bc["orbit_sig"]))
                continue
            contribs.append(({"Value": vidc}, Fraction(1)))
            for lt in bc.get("nonid_plain", []):
                mterm = pod["terms"][lt]
                leaf_info = [({"Tensor": tid}, tuple(ls))
                             for tid, ls in mterm["factors"]]
                _n0 = len(values)
                ref, _ = emit_binary_tree(values, leaf_info,
                                          list(range(r_)),
                                          mterm["dom"], ext)
                _tag(("bplain", id(bc), lt), _n0)
                contribs.append((ref, mterm["coeff"]))

        # non-identity members of grouped reps: own plain evaluations
        # (skipped for orbit-consistent families, whose orbit rides free)
        for (g2, tg, ci) in sorted(sol["r"]):
            if fam_sig.get(g2):
                continue
            if not (base <= tg < base + len(reps)):
                continue
            local_rep = reps[tg - base]
            for t in members_of[local_rep][1:]:
                pi = perms[t]
                if all(p == q for p, q in enumerate(pi)):
                    continue
                mterm = terms[t]
                leaf_info = [({"Tensor": tid}, tuple(ls))
                             for tid, ls in mterm["factors"]]
                _n0 = len(values)
                ref, _ = emit_binary_tree(values, leaf_info,
                                          list(range(r)),
                                          mterm["dom"], ext)
                _tag(("plain", tg, t), _n0)
                contribs.append((ref, mterm["coeff"]))  # plain eval: exact

        # ungrouped reps: evaluate once; perm members ride via permutes.
        # Identity-perm members fold into the rep's coeff (no extra arg).
        # C-012 sum-orbits: clusters of reps with identical member
        # (perm, ratio) signatures share one pre-sum; the orbit rides it.
        rep_ref = {}
        for k, local_rep in enumerate(reps):
            tg = base + k
            if tg in grouped_reps:
                continue
            if tg not in sol["z"]:
                continue   # covered by a biclique (Phase-2 mask
                # hierarchy); the caller splices those contributions
            term = terms[local_rep]
            cover = sol["z"][tg]
            used = frozenset().union(*(b[0] for b in cover)) if cover \
                else frozenset()
            leaf_info = []
            for b in cover:
                bref, border = sig_ref[b[1]]
                bren_inv = {v: k for k, v in b[3].items()}
                leaf_info.append((bref, tuple(bren_inv[c] for c in border)))
            for i, (tid, ls) in enumerate(term["factors"]):
                if i not in used:
                    leaf_info.append(({"Tensor": tid}, tuple(ls)))
            _n0 = len(values)
            ref, _ = emit_binary_tree(values, leaf_info, list(range(r)),
                                      term["dom"], ext)
            _tag(("z", tg), _n0)
            block_sign = 1
            for b in cover:
                if len(b) > 4:
                    block_sign *= b[4]
            rep_ref[local_rep] = (ref, block_sign)

        def rep_parts(local_rep):
            """(ref, folded identity coeff, [(perm, member coeff)])."""
            ref, bs = rep_ref[local_rep]
            c_eff = Fraction(0)
            nonid = []
            for t in members_of[local_rep]:
                pi = perms[t]
                sgn = tsigns[t] * tsigns[local_rep] if t != local_rep else 1
                if all(p == q for p, q in enumerate(pi)):
                    c_eff += terms[t]["coeff"] * sgn
                else:
                    nonid.append((pi, terms[t]["coeff"] * sgn * bs))
            return ref, c_eff * bs, nonid

        # C-012/C-016: final-lincomb items = ungrouped rep evals +
        # orbit-consistent family results, clustered by orbit signature.
        # A fully-present cluster emits one pre-sum that the orbit rides.
        gpos = {r0: base + k for k, r0 in enumerate(reps)}
        items = []       # (key, ref, base_coeff, sig)
        for local_rep in sorted(rep_ref):
            ref, c_eff, _nonid = rep_parts(local_rep)
            _, sig = orbit_signature(terms, members_of[local_rep], perms,
                                     tsigns)
            items.append((("z", gpos[local_rep]), ref, c_eff, sig))
        for gamma, fref in fam_items:
            items.append((("h", gamma), fref, Fraction(1),
                          fam_sig[gamma]))
        for bctag, fref, bsig in bc_items:
            items.append((("b", bctag), fref, Fraction(1), bsig))
        # candidate-item universe for this output (pricing parity): all
        # reps with a signature + all consistent families touching it
        cand_items = []
        for local_rep in reps:
            _, sig = orbit_signature(terms, members_of[local_rep], perms,
                                     tsigns)
            cand_items.append((("z", gpos[local_rep]), sig))
        for gamma, ctx in fam_ctx.items():
            if fam_sig.get(gamma) and any(
                    base <= e[0] < base + len(reps) for e in ctx):
                cand_items.append((("h", gamma), fam_sig[gamma]))
        for bcd in sol.get("bc_all", []):
            if bcd["ov"] == pod["ov"]:
                cand_items.append((("b", bcd["tag"]), bcd["sigK"]))
        present = {k for k, _, _, _ in items}
        item_by_key = {k: (ref, bc, sig) for k, ref, bc, sig in items}
        clustered = set()
        for ks, sig in orbit_clusters(cand_items):
            if not all(k in present for k in ks):
                continue   # partly unchosen: no merge (pricing agrees)
            vid = len(values)
            values.append({"LinComb": {
                "coeff": [[item_by_key[k][1].numerator,
                           item_by_key[k][1].denominator] for k in ks],
                "code": {"inputs": [list(range(r))] * len(ks),
                         "output": list(range(r)),
                         "domains": {str(l): terms[0]["dom"][l]
                                     for l in range(r)}},
                "args": [item_by_key[k][0] for k in ks]}})
            _tag(("wsum", pod["ov"], sig), _n0)
            contribs.append(({"Value": vid}, Fraction(1)))
            _n0 = len(values)
            for pi, rho in sig:
                pi_inv = [pi.index(q) for q in range(r)]
                outdom = {str(l): terms[0]["dom"][l] for l in range(r)}
                vid2 = len(values)
                values.append({"Einsum": {
                    "coeff": [1, 1],
                    "code": {"inputs": [list(range(r))],
                             "output": [pi_inv[p] for p in range(r)],
                             "domains": outdom},
                    "args": [{"Value": vid}]}})
                contribs.append(({"Value": vid2}, rho))
            _tag(("wperm", pod["ov"], sig), _n0)
            clustered.update(ks)

        for key, ref, base_cf, sig in items:
            if key in clustered:
                continue
            _n0 = len(values)
            if base_cf:
                contribs.append((ref, base_cf))
            if sig is None and key[0] == "z":
                # degenerate orbit signature: emit members directly
                _ref, _ce, nonid = rep_parts(
                    [r0 for r0 in rep_ref if gpos[r0] == key[1]][0])
                for pi, cf in nonid:
                    pi_inv = [pi.index(q) for q in range(r)]
                    outdom = {str(l): terms[0]["dom"][l] for l in range(r)}
                    vid = len(values)
                    values.append({"Einsum": {
                        "coeff": [1, 1],
                        "code": {"inputs": [list(range(r))],
                                 "output": [pi_inv[p] for p in range(r)],
                                 "domains": outdom},
                        "args": [ref]}})
                    contribs.append(({"Value": vid}, cf))
                _tag(("iperm", key, pod["ov"]), _n0)
                continue
            for pi, rho in (sig or ()):
                pi_inv = [pi.index(q) for q in range(r)]
                outdom = {str(l): terms[0]["dom"][l] for l in range(r)}
                vid = len(values)
                values.append({"Einsum": {
                    "coeff": [1, 1],
                    "code": {"inputs": [list(range(r))],
                             "output": [pi_inv[p] for p in range(r)],
                             "domains": outdom},
                    "args": [ref]}})
                contribs.append(({"Value": vid}, rho * base_cf))
            _tag(("iperm", key, pod["ov"]), _n0)

        outdom = {str(l): terms[0]["dom"][l] for l in range(r)}
        _n0 = len(values)
        vid = len(values)
        values.append({"LinComb": {
            "coeff": [[cf.numerator, cf.denominator] for _, cf in contribs],
            "code": {"inputs": [list(range(r))] * len(contribs),
                     "output": list(range(r)),
                     "domains": outdom},
            "args": [ref for ref, _ in contribs]}})
        _tag(("final", pod["ov"]), _n0)
        outputs.append(vid)
    return {"values": values, "outputs": outputs}


# --------------------------------------------------------------- candidate

def traffic_candidate(cand, ext):
    """C-020 R1/R2 bytes-moved accounting of an emitted candidate,
    computed from the JSON alone: per step, sum of input bytes +
    output bytes (each arg counted once; tensor args included).
    Returns (total_bytes, in_l3_bytes, out_l3_bytes) where the regime
    split classifies each step's working set against the L3 knee
    (wallmodel.Rates.l3_bytes; R2 re-classifies per solve, i.e. per
    ext)."""
    rates = wall_rates()
    tot = 0
    tin = 0
    for v in cand["values"]:
        key = "Einsum" if "Einsum" in v else "LinComb"
        code = v[key]["code"]
        dom = code["domains"]
        def _b(labels):
            p = 1
            for l in labels:
                p *= ext[dom[str(l)]]
            return 8 * p
        in_b = sum(_b(ls) for ls in code["inputs"])
        out_b = _b(code["output"])
        tot += in_b + out_b
        if in_b + out_b <= rates.l3_bytes:
            tin += in_b + out_b
    return tot, tin, tot - tin


def live_ub_candidate(cand, ext):
    """C-020 R3(a) order-free bytes-live upper bound of an emitted
    candidate, from the JSON alone: sum of all emitted step output
    bytes (resident input tensors are NOT in the JSON; add them
    separately via the problem's reference if wanted)."""
    tot = 0
    for v in cand["values"]:
        key = "Einsum" if "Einsum" in v else "LinComb"
        code = v[key]["code"]
        p = 1
        for l in code["output"]:
            p *= ext[code["domains"][str(l)]]
        tot += 8 * p
    return tot


def price_candidate(cand, ext):
    """truthmill log_flops convention, exact integer total."""
    tot = 0
    for v in cand["values"]:
        if "Einsum" in v:
            op = v["Einsum"]
            code = op["code"]
            has_contr = len(code["output"]) < len(code["domains"])
            ops = len(op["args"]) - 1 + (1 if has_contr else 0)
            if ops:
                p = 1
                for d in code["domains"].values():
                    p *= ext[d]
                tot += ops * p
        else:
            op = v["LinComb"]
            ops = len(op["args"]) - 1
            if ops:
                p = 1
                for i in op["code"]["output"]:
                    p *= ext[op["code"]["domains"][str(i)]]
                tot += ops * p
    return tot


def naive_cost(terms, ext, out_size=0):
    """Reference-style cost: each term as one n-ary einsum step under the
    truthmill convention: (k - 1 + has_contraction) * prod(all extents)."""
    tot = 0
    for t in terms:
        labs = {l for _, ls in t["factors"] for l in ls}
        p = 1
        for l in labs:
            p *= ext[t["dom"][l]]
        has_contr = len(labs - set(range(t["rank"]))) > 0
        tot += (len(t["factors"]) - 1 + (1 if has_contr else 0)) * p
    return tot + max(0, len(terms) - 1) * out_size


# ------------------------------------------------------------------- driver

def cmd_analyze(prob_path, sizes):
    problem = json.load(open(prob_path))
    ref = problem["reference"]
    for ov in ref["outputs"]:
        terms, r = parse_terms(problem, ov)
        print(f"output {ov}: {len(terms)} terms, rank {r}")
        kc = defaultdict(int)
        for t in terms:
            kc[len(t["factors"])] += 1
        print("  factors/term:", dict(sorted(kc.items())))
        pools = subterm_pools(terms)
        sig_count = defaultdict(set)
        for t, pool in enumerate(pools):
            for _, sig, _ in pool:
                sig_count[sig].add(t)
        shared = {s: ts for s, ts in sig_count.items() if len(ts) >= 2}
        print(f"  subterms: {sum(len(p) for p in pools)}, "
              f"distinct sigs: {len(sig_count)}, shared across terms: "
              f"{len(shared)}")
        if shared:
            use = sorted((len(ts) for ts in shared.values()), reverse=True)
            print(f"  sharing fan-out (top): {use[:8]}")


def main():
    global SYMS
    cmd = sys.argv[1]
    if cmd == "analyze":
        cmd_analyze(sys.argv[2], parse_sizes(sys.argv[3]))
    elif cmd == "price":
        cand = json.load(open(sys.argv[2]))
        ext = parse_sizes(sys.argv[3])
        print(f"{sys.argv[2]}: {price_candidate(cand, ext)} FLOPs")
    elif cmd == "solve":
        prob_path, sizes, out_path = sys.argv[2], parse_sizes(sys.argv[3]), \
            sys.argv[4]
        problem = json.load(open(prob_path))
        prog, report = emit_program(problem, sizes)
        priced = price_candidate(prog, sizes)
        for ov, n, ng, obj in report:
            print(f"output {ov}: {n} terms ({ng} permutation groups) | "
                  f"ilp objective {obj}")
        json.dump(prog, open(out_path, "w"))
        print(f"emitted {len(prog['values'])} steps -> {out_path}")
        print(f"emitted program priced: {priced} FLOPs "
              f"(log10 = {np.log10(priced):.6f})")
    elif cmd == "solveg":
        prob_path, sizes = sys.argv[2], parse_sizes(sys.argv[3])
        problem = json.load(open(prob_path))
        if len(sys.argv) > 4 and sys.argv[4] == "sym":
            SYMS = problem["symmetries"]
        t_start = time_mod.time()
        out = solve_problem(problem, sizes)
        print(f"{prob_path}: joint global-ILP {int(out['obj'])} "
              f"(log10 {np.log10(out['obj']):.6f}) | "
              f"vars={out['stats']['vars']} cons={out['stats']['constraints']} "
              f"build={out['stats']['build_s']:.1f}s "
              f"status={out['stats']['status']} | "
              f"total wall {time_mod.time()-t_start:.1f}s")
    elif cmd == "solvegemit":
        prob_path, sizes, out_path = sys.argv[2], parse_sizes(sys.argv[3]), \
            sys.argv[4]
        problem = json.load(open(prob_path))
        if len(sys.argv) > 5 and sys.argv[5] == "sym":
            SYMS = problem["symmetries"]
        # Axis-1 cap from the same-equation baseline, when present
        import os
        stem = os.path.basename(prob_path).replace(".json", "")
        base_path = os.path.join(os.path.dirname(prob_path), "..",
                                 "candidates", f"{stem}_gristmill.json")
        if os.path.exists(base_path):
            base_flops = price_candidate(json.load(open(base_path)), sizes)
            print(f"baseline {base_flops} FLOPs (no cap row; task decision)")
        flags = set(sys.argv[5:])
        pack = solve_problem(problem, sizes, partial_keep=True,
                             sums="nosums" not in flags,
                             group="nogroup" not in flags)
        prog = emit_global(pack, sizes)
        priced = price_candidate(prog, sizes)
        priced_wall = wallmodel.price_candidate_wall(prog, sizes,
                                                     wall_rates())
        json.dump(prog, open(out_path, "w"))
        print(f"emitted {len(prog['values'])} steps -> {out_path}")
        print(f"ILP objective {pack['obj']:.6g} s | emitted wall "
              f"{priced_wall:.6g} s | emitted {priced} FLOPs "
              f"| ILP-side flops "
              f"{int(pack['stats']['flops_at_solution'])}")


    else:
        print(__doc__)
        sys.exit(1)


def parse_sizes(s):
    return {int(k): int(v) for k, v in
            (kv.split("=") for kv in s.split(","))}


if __name__ == "__main__":
    main()


# ------------------------------------------------ C-023 biclique layer

def build_global_biclique(terms, ext, rep_meta=None, rep_pout=None,
                          rep_orbit=None):
    """C-023 unified biclique additive layer — REPLACES the sum-family
    machinery (sum_group_candidates + h/r/s/w + comb_cost) with the
    biclique mask encoding over GraphKey-grouped term-bipartition
    graphs (biclique_gen; BK within groups, never raw-graph, F-005).

    Per biclique b (per output pod): activation bit va_b; per-side
    mask bits ml/mr (rank-one hereditary — soundness free); edge vars
    e = va AND ml AND mr (FORCED both ways: the combine physically
    computes the whole selected rectangle, so coverage is exactly the
    active edges — no contamination); per-orbit-class use bits
    u_{b,K} with sum_K u <= 1 (the C-016 ride is sound within one
    class). Coverage row per rep: sum z + sum e == 1 (r machinery
    GONE). Side sigs not already candidates join the universe as
    formable items (x/y) — rest sharing is then global (subsumes the
    C-005/C-006 cross-family sharing through the plain product
    lattice).

    Pricing mirrors the family accounting exactly for stars
    (|left|=1): right-node add-units == per-member S-adds, combine ==
    (1+has_contr)*pc*po == (2 if cf_rest else 1)*pcomb, first-arg-free
    adjustments on va, final-lincomb args 1+|sigK| with the ride
    permutes on u_{b,K}, clusters (C-012/C-016) over ("b", bi) items.
    """
    import biclique_gen
    t0 = time_mod.time()
    U, term_blocks, term_entries = build_universe(terms)

    nctx = defaultdict(int)
    for t, blocks in enumerate(term_blocks):
        for sig in {s for _, s in blocks}:
            nctx[sig] += 1
    sub_of = {}
    for sig, rec in U.items():
        subs = []
        for idxs, subsig, subfree, subren, subsgn in subset_sigs(
                rec["cfactors"], rec["cdom"], rec["cfree"]):
            subs.append((idxs, subsig, subfree, subren, subsgn))
        sub_of[sig] = subs
        for _, ss, _, _, _ in subs:
            nctx[ss] += 1

    cand = [s for s in U if nctx[s] >= 2]
    candset = set(cand)

    # ---- biclique universe (per output pod)
    pods = defaultdict(list)
    for t in range(len(terms)):
        pods[rep_pout[t][0]].append(t)
    bics = []          # instance dicts
    extra_sigs = set()
    for ov, tlist in sorted(pods.items()):
        tlist = sorted(tlist)
        local_terms = [terms[t] for t in tlist]
        c_eff = [rep_orbit[t][0] for t in tlist]
        graphs, blist, _kids = \
            biclique_gen.build_layer1(local_terms, ext, c_eff=c_eff)
        for b in blist:
            g = b["graph"]
            # node keys are (sig, canonical-order role vector)
            sigsL = {li: k[0] for k, li in g["left"].items()}
            rolesL = {li: k[1] for k, li in g["left"].items()}
            sigsR = {ri: k[0] for k, ri in g["right"].items()}
            rolesR = {ri: k[1] for k, ri in g["right"].items()}
            # class split by orbit signature of the covered rep
            by_class = defaultdict(list)
            for (li, ri, tl, w) in b["edges"]:
                tg = tlist[tl]
                by_class[rep_orbit[tg][1]].append((li, ri, tl, w))
            classes = {}
            for sigK, edges in by_class.items():
                if sigK is None:
                    continue   # degenerate rep (c_eff == 0): z-only
                classes[sigK] = edges
            if not classes:
                continue
            for sig in list(sigsL.values()) + list(sigsR.values()):
                if sig not in candset:
                    body, cf, _cd = canon_record(sig)
                    if len(body) >= 2 or len(cf) < len(sig[0]):
                        extra_sigs.add(sig)
            bics.append({"ov": ov, "key": b["key"],
                         "left": b["left"], "right": b["right"],
                         "sigsL": sigsL, "sigsR": sigsR,
                         "rolesL": rolesL, "rolesR": rolesR,
                         "alpha": b["alpha"], "beta": b["beta"],
                         "classes": classes,
                         "rank": local_terms[0]["rank"],
                         "tlist": tlist})

    # ---- extend the candidate universe with the side sigs (rest
    # formations become first-class shared items; 1-factor sigs with a
    # side-internal label included — their formation is the reduce)
    for s in sorted(extra_sigs, key=str):
        if s not in candset:
            cand.append(s)
            candset.add(s)
    for s in extra_sigs:
        if s not in U:
            body, cfree_s, cdom_s = canon_record(s)
            U[s] = {"cfactors": body, "cfree": cfree_s, "cdom": cdom_s}
            sub_of[s] = []

    # formations per candidate sig (including the added side sigs)
    forms = {}
    for s in cand:
        rec = U[s]
        blocks = [(idxs, ss, free_in_m, ren_in_m, sgn_in_m) for
                  idxs, ss, free_in_m, ren_in_m, sgn_in_m in sub_of[s]
                  if ss in candset]
        atom_sets = [set(ls) for _, ls in rec["cfactors"]]
        forms[s] = cover_choices(atom_sets, blocks, rec["cfree"],
                                 rec["cdom"], ext)

    tchoices = []
    for t, term in enumerate(terms):
        blocks = [(idxs, sig, free, ren, sgn) for
                  idxs, sig, free, ren, sgn in term_entries[t]
                  if sig in candset]
        atom_sets = [set(ls) for _, ls in term["factors"]]
        tchoices.append(cover_choices(atom_sets, blocks,
                                      list(range(term["rank"])),
                                      term["dom"], ext))

    # ---- ILP vars: x | y | z | va | u | ml | mr | e | w
    x_idx = {s: i for i, s in enumerate(cand)}
    yvars = []
    for s in cand:
        for cover, w, f in forms[s]:
            yvars.append((s, cover, w, f))
    zvars = []
    for t in range(len(terms)):
        for cover, w, f in tchoices[t]:
            zvars.append((t, cover, w, f))

    avars = []    # biclique activation
    uvars = []    # (bi, class sigK)
    mlvars = []   # (bi, li)
    mrvars = []   # (bi, ri)
    qvars = []    # (bi, "L"/"R"): side sum emitted iff >= 2 masked
    evars = []    # (bi, li, ri, t_global, w)
    for bi, b in enumerate(bics):
        b["ai"] = len(avars)
        avars.append(bi)
        b["qL"] = len(qvars)
        qvars.append((bi, "L"))
        b["qR"] = len(qvars)
        qvars.append((bi, "R"))
        for sigK, edges in b["classes"].items():
            b.setdefault("ui", {})[sigK] = len(uvars)
            uvars.append((bi, sigK))
        b["mli"] = {}
        for li in b["left"]:
            b["mli"][li] = len(mlvars)
            mlvars.append((bi, li))
        b["mri"] = {}
        for ri in b["right"]:
            b["mri"][ri] = len(mrvars)
            mrvars.append((bi, ri))
        b["ei"] = {}
        for sigK, edges in b["classes"].items():
            for (li, ri, tl, w) in edges:
                b["ei"][(li, ri, tl)] = len(evars)
                evars.append((bi, li, ri, b["tlist"][tl], w))

    nx, ny, nz = len(cand), len(yvars), len(zvars)
    na_, nu, nml, nmr, ne = len(avars), len(uvars), len(mlvars), \
        len(mrvars), len(evars)
    nq = len(qvars)

    # C-012/C-016 sum-orbit clusters over final-lincomb items:
    # ("z", rep) and ("b", bi) items by identical orbit signature
    clusters = []
    if rep_orbit and rep_pout:
        p_out_of = {ov: po for tt, (ov, po) in rep_pout.items()}
        items_by_out = defaultdict(list)
        for t in range(len(terms)):
            sig = rep_orbit.get(t, (None, None))[1]
            if sig:
                items_by_out[rep_pout[t][0]].append(("z", t, sig))
        for bi, b in enumerate(bics):
            for sigK in b["classes"]:
                if sigK:
                    items_by_out[b["ov"]].append(("b", (bi, sigK),
                                                  sigK))
        for ov, items in items_by_out.items():
            rank_ov = next((rep_meta[tt]["rank"]
                            for tt, (o2, _po) in rep_pout.items()
                            if o2 == ov and tt in rep_meta), 0)
            for ks, sig in orbit_clusters(
                    [((it[0], it[1]), it[2]) for it in items]):
                saving = (len(ks) - 1) * len(sig) * p_out_of[ov]
                saving_wall = (len(ks) - 1) * len(sig) * \
                    wallmodel.wall_add_unit(p_out_of[ov], rank_ov,
                                            wall_rates())
                clusters.append((ks, saving, saving_wall, ov, sig,
                                 p_out_of[ov], rank_ov))

    nw = len(clusters)
    n = nx + ny + nz + na_ + nu + nml + nmr + ne + nq + nw
    a0 = nx + ny + nz
    u0 = a0 + na_
    m0 = u0 + nu
    q0 = m0 + nml + nmr
    e0 = q0 + nq
    w0 = e0 + ne

    # ---- pricing (mirrors the family accounting; see docstring)
    c = np.zeros(n)
    cf = np.zeros(n)
    for j, (_, _, w, f) in enumerate(yvars):
        c[nx + j] = w
        cf[nx + j] = f
    for j, (zt, _, w, f) in enumerate(zvars):
        n_nonid = 0
        meta = (rep_meta or {}).get(zt)
        if meta:
            n_nonid = sum(1 for _lt, pi in meta["members"][1:]
                          if not all(p == q for p, q in enumerate(pi)))
        if rep_pout:
            po = rep_pout[zt][1]
            rank = rep_meta[zt]["rank"] if meta else 0
            pw = wallmodel.permute_wall(po, rank, wall_rates())
            c[nx + ny + j] = w + (wallmodel.wall_add_unit(po, rank,
                                                          wall_rates())
                                  * (1 + n_nonid)) + pw * n_nonid
            cf[nx + ny + j] = f + po * (1 + n_nonid)
        else:
            c[nx + ny + j] = w
            cf[nx + ny + j] = f
    # per-biclique constants
    rates = wall_rates()
    for bi, b in enumerate(bics):
        r_ = b["rank"]
        po = rep_pout[b["tlist"][0]][1]
        _bodyL, cfreeL, cdomL = canon_record(b["sigsL"][b["left"][0]])
        _bodyR, cfreeR, cdomR = canon_record(b["sigsR"][b["right"][0]])
        pL = 1
        for cid in cfreeL:
            pL *= ext[cdomL[cid]]
        pR = 1
        for cid in cfreeR:
            pR *= ext[cdomR[cid]]
        # contracted extents: the refined key pins roles+pairing;
        # contracted positions are the ("ctr", dom) entries of lroles
        pc = 1
        for role in b["key"][0]:
            if role[0] == "ctr":
                pc *= ext[role[1]]
        has_contr = 1 if any(role[0] == "ctr" for role in b["key"][0]) \
            else 0
        comb_flop = (1 + has_contr) * pc * po
        pcomb = pc * po
        if has_contr:
            comb_wall = 2.0 * pcomb / rates.r_gemm
        else:
            comb_wall = 3.0 * pcomb * 8.0 / rates.bw_mul
        rank_out = r_
        uL = wallmodel.wall_add_unit(pL, len(cfreeL), rates)
        uR = wallmodel.wall_add_unit(pR, len(cfreeR), rates)
        # va: combine + final-lincomb base arg + first-arg-free
        # adjustments for the two side sums
        c[a0 + b["ai"]] = comb_wall + \
            wallmodel.wall_add_unit(po, rank_out, rates)
        cf[a0 + b["ai"]] = comb_flop + po - pL - pR
        b["_pL"], b["_pR"], b["_po"] = pL, pR, po
        b["_comb_flop"] = comb_flop
        for sigK, ui in b["ui"].items():
            m = len(sigK)
            pw = wallmodel.permute_wall(po, rank_out, rates)
            c[u0 + ui] = m * (wallmodel.wall_add_unit(po, rank_out,
                                                      rates) + pw)
            cf[u0 + ui] = m * po
        for li in b["left"]:
            c[m0 + b["mli"][li]] = uL
            cf[m0 + b["mli"][li]] = pL
        for ri in b["right"]:
            c[m0 + nml + b["mri"][ri]] = uR
            cf[m0 + nml + b["mri"][ri]] = pR
        # side-sum wall: u * (m - 1 + q) per side (1-node sides are
        # skip-folded into the combine — no op); flops (m-1)*p stay on
        # the masks + va adjustment (exact in both cases)
        c[q0 + b["qL"]] = uL
        c[q0 + b["qR"]] = uR
        c[a0 + b["ai"]] -= uL + uR
    for ci, (_items, saving, saving_wall, *_meta) in \
            enumerate(clusters):
        c[w0 + ci] = -saving_wall
        cf[w0 + ci] = -saving

    # ---- rows
    rows, lb, ub = [], [], []

    def row_():
        return lil_matrix((1, n))

    # exactly one formation per materialized sig
    for i, s in enumerate(cand):
        row = row_()
        row[0, i] = 1.0
        for j, (ys, _, _, _) in enumerate(yvars):
            if ys == s:
                row[0, nx + j] = -1.0
        rows.append(row); lb.append(0.0); ub.append(0.0)
    for j, (ys, cover, _, _) in enumerate(yvars):
        for b_ in cover:
            row = row_()
            row[0, nx + j] = 1.0
            row[0, x_idx[b_[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
    # term coverage: plain cover OR one biclique edge
    for t in range(len(terms)):
        row = row_()
        for j, (zt, _, _, _) in enumerate(zvars):
            if zt == t:
                row[0, nx + ny + j] = 1.0
        for j, (bi, li, ri, tg, w) in enumerate(evars):
            if tg == t:
                row[0, e0 + j] = 1.0
        rows.append(row); lb.append(1.0); ub.append(1.0)
    for j, (zt, cover, _, _) in enumerate(zvars):
        for b_ in cover:
            row = row_()
            row[0, nx + ny + j] = 1.0
            row[0, x_idx[b_[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
    # biclique rows
    for bi, b in enumerate(bics):
        ai = a0 + b["ai"]
        eis = [e0 + b["ei"][k] for k in b["ei"]]
        # activation threshold: sum e >= 2 va  (B-010's h <= sum r
        # analog: no member-less activations)
        row = row_()
        row[0, ai] = 2.0
        for ei in eis:
            row[0, ei] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        # va <= sum ml, va <= sum mr (nonempty sides)
        row = row_()
        row[0, ai] = 1.0
        for li in b["left"]:
            row[0, m0 + b["mli"][li]] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        row = row_()
        row[0, ai] = 1.0
        for ri in b["right"]:
            row[0, m0 + nml + b["mri"][ri]] = -1.0
        rows.append(row); lb.append(-np.inf); ub.append(0.0)
        # masks <= va
        for li in b["left"]:
            row = row_()
            row[0, m0 + b["mli"][li]] = 1.0
            row[0, ai] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
        for ri in b["right"]:
            row = row_()
            row[0, m0 + nml + b["mri"][ri]] = 1.0
            row[0, ai] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
        # e = va /\ ml /\ mr (both directions)
        for sigK, edges in b["classes"].items():
            ui = u0 + b["ui"][sigK]
            for (li, ri, tl, w) in edges:
                ei = e0 + b["ei"][(li, ri, tl)]
                for other in (ai, m0 + b["mli"][li],
                              m0 + nml + b["mri"][ri], ui):
                    row = row_()
                    row[0, ei] = 1.0
                    row[0, other] = -1.0
                    rows.append(row); lb.append(-np.inf); ub.append(0.0)
                row = row_()
                row[0, ei] = 1.0
                row[0, ai] = -1.0
                row[0, m0 + b["mli"][li]] = -1.0
                row[0, m0 + nml + b["mri"][ri]] = -1.0
                rows.append(row); lb.append(-2.0); ub.append(np.inf)
        # q_side = [sum masks >= 2] per side
        for side, qv, mvars in (("L", b["qL"],
                                 [m0 + b["mli"][li] for li in b["left"]]),
                                ("R", b["qR"],
                                 [m0 + nml + b["mri"][ri]
                                  for ri in b["right"]])):
            Nside = len(mvars)
            row = row_()
            row[0, q0 + qv] = 2.0
            for mv in mvars:
                row[0, mv] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
            # sum_m <= 1 + (N-1)*q  <=>  sum_m - (N-1)q <= 1
            row = row_()
            row[0, q0 + qv] = -float(Nside - 1)
            for mv in mvars:
                row[0, mv] = 1.0
            rows.append(row); lb.append(-np.inf); ub.append(1.0)
        # u <= va; sum_K u <= 1
        for sigK, ui0 in b["ui"].items():
            row = row_()
            row[0, u0 + ui0] = 1.0
            row[0, ai] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)
        row = row_()
        for sigK, ui0 in b["ui"].items():
            row[0, u0 + ui0] = 1.0
        rows.append(row); lb.append(-np.inf); ub.append(1.0)
        # formation linkage: masked side sigs must be formed
        for li in b["left"]:
            sig = b["sigsL"][li]
            if sig in candset:
                row = row_()
                row[0, m0 + b["mli"][li]] = 1.0
                row[0, x_idx[sig]] = -1.0
                rows.append(row); lb.append(-np.inf); ub.append(0.0)
        for ri in b["right"]:
            sig = b["sigsR"][ri]
            if sig in candset:
                row = row_()
                row[0, m0 + nml + b["mri"][ri]] = 1.0
                row[0, x_idx[sig]] = -1.0
                rows.append(row); lb.append(-np.inf); ub.append(0.0)
        # activation => the class's ride exists only if the class is
        # used; also va <= sum u (the ride class must be chosen when
        # anything is covered... actually the combine needs no class;
        # the class selects the orbit ride. Coverage of a rep with
        # non-empty sig REQUIRES its class: e <= u handles it; a rep
        # with sigK == () can ride free.)
    # w_C <= item chosen
    for ci, (cl_items, _saving, _sw, *_meta) in enumerate(clusters):
        for kind, idx in cl_items:
            row = row_()
            row[0, w0 + ci] = 1.0
            if kind == "z":
                for j, (zt, _, _, _) in enumerate(zvars):
                    if zt == idx:
                        row[0, nx + ny + j] = -1.0
            else:
                row[0, u0 + bics[idx[0]]["ui"][idx[1]]] = -1.0
            rows.append(row); lb.append(-np.inf); ub.append(0.0)

    ctx = dict(c=c, cf=cf, rows=rows, lb=lb, ub=ub, n=n, nx=nx, ny=ny,
               nz=nz, nh=0, ns=0, nr=0, nw=nw, h0=a0, s0=a0, r0=a0,
               w0=w0, a0=a0, u0=u0, m0=m0, q0=q0, e0=e0, nml=nml,
               nmr=nmr, nq=nq,
               na_=na_, nu=nu, ne=ne,
               h_idx={}, s_idx={}, r_idx={}, r_cov={},
               cand=cand, yvars=yvars, zvars=zvars, hvars=[],
               svars=[], rvars=[], clusters=clusters,
               fam_ctx={}, fam_sig={}, U=U, forms=forms,
               tchoices=tchoices, rchoices={}, sub_of=sub_of,
               candset=candset, fams={}, fam_sigma={},
               comb_cost={}, comb_detail={}, terms=terms,
               rest_info={},
               ext=ext, rep_meta=rep_meta, rep_pout=rep_pout,
               rep_orbit=rep_orbit, x_idx=x_idx, t0=t0,
               additive="biclique", bics=bics)
    byte_accounting_biclique(ctx)
    return ctx


def byte_accounting_biclique(ctx):
    """C-023 byte accounting for the biclique layer (same hard
    self-check): per-decision-var bytes-moved/live mirrors emission
    exactly (two side-sum lincombs + one combine + final args +
    orbit-ride permutes per active biclique)."""
    terms = ctx["terms"]
    ext = ctx["ext"]
    rep_meta = ctx["rep_meta"] or {}
    rep_pout = ctx["rep_pout"] or {}
    nx, ny = ctx["nx"], ctx["ny"]
    a0, u0, m0, e0, w0 = ctx["a0"], ctx["u0"], ctx["m0"], ctx["e0"], \
        ctx["w0"]
    nml = ctx["nml"]
    n = ctx["n"]
    rates = wall_rates()

    def _b(labels, dom):
        p = 1
        for l in labels:
            p *= ext[dom[l]]
        return 8.0 * p

    def _t(bytes_, rank):
        if rank >= 5:
            bw = rates.bw_hi_in if bytes_ <= rates.l3_bytes \
                else rates.bw_hi_out
        else:
            bw = rates.bw_lo_in if bytes_ <= rates.l3_bytes \
                else rates.bw_lo_out
        return bytes_ / bw

    cb = np.zeros(n)
    ct = np.zeros(n)
    cbi = np.zeros(n)
    live = np.zeros(n)

    def acc(idx, b, rank, lv=0.0):
        cb[idx] += b
        ct[idx] += _t(b, rank)
        if b <= rates.l3_bytes:
            cbi[idx] += b
        live[idx] += lv

    # resident inputs (const) + final output writes
    tb = {}
    for term in terms:
        for tid, ls in term["factors"]:
            tb[tid] = max(tb.get(tid, 0.0), _b(ls, term["dom"]))
    resident = sum(tb.values())
    p_out_of = {}
    for t, (ov, po) in rep_pout.items():
        p_out_of[ov] = po
    rank_of = {t: rep_meta.get(t, {}).get("rank", 0)
               for t in rep_pout}
    traffic_const = sum(8.0 * po for po in p_out_of.values())
    live_const = resident + traffic_const

    def n_nonid(t):
        meta = rep_meta.get(t)
        if not meta:
            return 0
        return sum(1 for _lt, pi in meta["members"][1:]
                   if not all(p == q for p, q in enumerate(pi)))

    def tree_acc(idx, atoms, out_labels, dom, orders, root_bytes,
                 emit_order=None):
        b, t, bi, il = dp_tree_traffic(atoms, out_labels, dom, ext,
                                       orders, emit_order)
        cb[idx] += b
        ct[idx] += t
        cbi[idx] += bi
        emitted = b > 0.0
        live[idx] += il + (root_bytes if emitted else 0.0)
        return b

    for j, (ys, cover, _w, _f) in enumerate(ctx["yvars"]):
        rec = ctx["U"][ys]
        atoms = _cover_atoms([set(ls) for _, ls in rec["cfactors"]],
                             cover)
        rb = _b(sorted(rec["cfree"]), rec["cdom"])
        tree_acc(nx + j, atoms, list(rec["cfree"]), rec["cdom"],
                 cover_leaf_orders(cover, rec["cfactors"]), rb)
    for j, (zt, cover, _w, _f) in enumerate(ctx["zvars"]):
        term = terms[zt]
        atoms = _cover_atoms([set(ls) for _, ls in term["factors"]],
                             cover)
        rb = 0.0
        if rep_pout:
            ov, po = rep_pout[zt]
            rb = po * 8.0
        tree_acc(nx + ny + j, atoms, list(range(term["rank"])),
                 term["dom"], cover_leaf_orders(cover, term["factors"]),
                 rb)
        if rep_pout:
            ov, po = rep_pout[zt]
            rank = rank_of[zt]
            nn = n_nonid(zt)
            acc(nx + ny + j, po * 8.0 * (1 + nn), rank)
            acc(nx + ny + j, po * 16.0 * nn, rank, lv=po * 8.0 * nn)
    # biclique instances
    for bi, b in enumerate(ctx["bics"]):
        r_ = b["rank"]
        po = b["_po"]
        pL, pR = b["_pL"], b["_pR"]
        _bodyL, cfreeL, cdomL = canon_record(b["sigsL"][b["left"][0]])
        _bodyR, cfreeR, cdomR = canon_record(b["sigsR"][b["right"][0]])
        rankL, rankR = len(cfreeL), len(cfreeR)
        ai = a0 + b["ai"]
        # va: side-sum output writes + combine traffic + final base arg
        q0_ = ctx["q0"]
        # side-sum writes happen iff >= 2 masked nodes (else the
        # single node is folded into the combine — no sum op); the
        # exact per-side traffic is p*8*(sum_m - 1 + q): masks carry
        # p*8 (sum reads), va carries -p*8 per side, q carries
        # 2*p*8 (write + the 1-node correction)
        acc(q0_ + b["qL"], 2 * pL * 8.0, rankL, lv=pL * 8.0)
        acc(q0_ + b["qR"], 2 * pR * 8.0, rankR, lv=pR * 8.0)
        acc(ai, -pL * 8.0 - pR * 8.0, r_)   # 1-node side correction
        comb_b = pL * 8.0 + pR * 8.0 + po * 8.0
        acc(ai, comb_b, r_, lv=po * 8.0)     # combine reads + write
        acc(ai, po * 8.0, r_)                # final-lincomb base arg
        for sigK, ui in b["ui"].items():
            m = len(sigK)
            # ride: per perm one permute op (read+write = 2*po*8)
            # plus one final-lincomb arg read per ride (po*8)
            acc(u0 + ui, 2 * po * 8.0 * m, r_, lv=po * 8.0 * m)
            acc(u0 + ui, po * 8.0 * m, r_)   # final args for rides
        for li in b["left"]:
            acc(m0 + b["mli"][li], pL * 8.0, rankL)
        for ri in b["right"]:
            acc(m0 + nml + b["mri"][ri], pR * 8.0, rankR)
    # w vars (clusters): same item-generic accounting as the family path
    for ci, (ks, _sv, _sw, ov, sig, po, rank) in \
            enumerate(ctx["clusters"]):
        k = len(ks)
        m = len(sig)
        tr = po * 8.0 * ((k + 1) - (k - 1) * (1 + m) - 2 * (k - 1) * m)
        acc(w0 + ci, tr, rank)
        live[w0 + ci] += po * 8.0 * ((1 + m) - k * m)

    ctx["cb"] = cb
    ctx["ct"] = ct
    ctx["cbi"] = cbi
    ctx["live_vec"] = live
    ctx["live_const"] = live_const
    ctx["traffic_const"] = traffic_const
    ctx["resident_bytes"] = resident
    ctx["flop_const"] = float(sum(p_out_of.values()))


def bc_descriptors(ctx, xs):
    """sol["bc"] for a biclique-layer solution: per ACTIVE biclique,
    the masked sides with coeffs and per-node axis->frame-position
    maps; the role frames + pairing (the combine namespace is built
    from roles, no rens); and the orbit-ride signature of the used
    class. Also sol["bc_all"]: the cluster-candidate item list."""
    a0, u0, m0 = ctx["a0"], ctx["u0"], ctx["m0"]
    nml = ctx["nml"]

    descs = []
    bc_all = []
    for bi, b in enumerate(ctx["bics"]):
        if xs[a0 + b["ai"]] < 0.5:
            for sigK in b["classes"]:
                if sigK:
                    bc_all.append({"ov": b["ov"], "tag": (bi, sigK),
                                   "sigK": sigK})
            continue
        frameL, frameR, pairing = b["key"]
        left = [(b["sigsL"][li], b["alpha"][li],
                 bc_node_axis_fp(b["sigsL"][li], b["rolesL"][li], frameL,
                                 formed=b["sigsL"][li] in ctx["candset"]))
                for li in b["left"]
                if xs[m0 + b["mli"][li]] > 0.5]
        right = [(b["sigsR"][ri], b["beta"][ri],
                  bc_node_axis_fp(b["sigsR"][ri], b["rolesR"][ri], frameR,
                                  formed=b["sigsR"][ri] in ctx["candset"]))
                 for ri in b["right"]
                 if xs[m0 + nml + b["mri"][ri]] > 0.5]
        sigK_used = next((sigK for sigK, ui in b["ui"].items()
                          if xs[u0 + ui] > 0.5), None)
        descs.append({"ov": b["ov"], "rank": b["rank"],
                      "left": left, "right": right,
                      "frameL": frameL, "frameR": frameR,
                      "pairing": pairing,
                      "orbit_sig": list(sigK_used or ()),
                      "tag": (bi, sigK_used),
                      "nonid_plain": []})
        for sigK in b["classes"]:
            if sigK:
                bc_all.append({"ov": b["ov"], "tag": (bi, sigK),
                               "sigK": sigK})
    return descs, bc_all


def bc_node_axis_fp(sig, roles_c, frame, formed=None):
    """C-023: frame position per axis of a biclique node's VALUE.
    roles_c = the node's canonical-order role vector (per canonical
    free position); frame = the graph's sorted role tuple. Formed
    values (sig formed via x/y) are emitted in sorted-cfree order;
    raw-tensor singletons keep their native body order. Occurrence
    ranks disambiguate repeated roles."""
    body, cfree, _cd = canon_record(sig)
    if formed is None:
        formed = len(body) > 1
    fp = []
    occ = {}

    def fi_of(pos):
        role = roles_c[pos]
        k = occ.get(role, 0)
        occ[role] = k + 1
        return [i for i, r2 in enumerate(frame) if r2 == role][k]

    if formed:
        for j in range(len(cfree)):
            fp.append(fi_of(j))
    else:
        for c in body[0][1]:
            fp.append(fi_of(list(cfree).index(c)))
    return fp
