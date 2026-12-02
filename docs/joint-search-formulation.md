# The lattice formulation: a scientific description of the joint-search selector

Self-contained to branch `joint-search-proto`. This note formalizes the
working picture ("each possible intermediate is a node; nodes connect into
paths from inputs to outputs; the ILP chooses the best set of paths") into
precise definitions, lemmas, and the algorithm as implemented in
`tools/joint_search/proto.py`. Companion docs: `docs/joint-search-design.md`
(engineering plan), `tools/joint_search/CLASSES.md` (measured class values),
`tools/joint_search/NOTES.md` (history).

## 1. Problem setting

An instance is a multi-output sum-of-products expression (a truthmill
problem). Each output is a definition

    D_o = Σ_t c_t · Π_{i=1}^{k_t} F_{t,i},      c_t ∈ ℚ,

where each factor F_{t,i} is a tensor reference carrying an ordered tuple of
index labels. Labels are typed by domains (spaces) with extents
ext : domain → ℕ (e.g. occupied O, virtual V); a label is free in a term if
it appears in the term's output, summed otherwise. Each tensor may declare
signed permutation symmetries (e.g. antisymmetry v_{ijab} = −v_{jiab}) as a
group of generators (permutation, sign). Sizes enter only through ext; the
formulation is symbolic in the extents and concretizes on evaluation.

A program is a DAG of steps (Einsum contractions and LinComb linear
combinations) from input tensors to the required outputs, in the truthmill
Program format. Two programs are equivalent iff they compute the same
outputs; soundness is established *independently of the optimizer* by
truthmill::verify (expand-and-canonicalize equality) plus a numerical
oracle at small extents (§7).

## 2. Canonical form: what a node IS

Two factor-subsets represent the same intermediate iff they are equal up to
(a) a bijection of index labels and (b) each factor's declared signed
permutation orbit. Define canon_full(factors, dom, free) → (sig, ren, sgn):
the lexicographic minimum over label bijections × per-factor signed orbits
of the sorted (tensor-id, renamed-labels) body, with ren the renaming and
sgn the accumulated orbit sign (instance = sgn · canonical). The min is
exact because the body is a sorted multiset and order statistics are
monotone per element, so the per-factor orbit-min in canonical space is the
exact joint orbit-min (class C-015: mining must occur in canonical space;
it does not commute with relabeling). Tie cases with opposite signs imply a
signed automorphism, i.e. a zero network; either choice is then sound.

sig is the node's identity. This quotient is what allows sharing to be
*detected*: two subterms in different terms share iff their sigs are equal.

## 3. The lattice (universe of nodes)

For a term t with factors F_1..F_k, every factor subset S ⊆ {1..k},
|S| ≥ 2, defines a candidate intermediate whose free labels are determined
by its use context: labels of S appearing outside S or in the term output.
Define the universe U as the closure of all term-level subsets under this
context rule (proper sub-blocks of a candidate, with the candidate's free
set as context, are again candidates).

**Universe lemma.** Every intermediate in any valid program is (up to
wiring isomorphism) a factor subset of some term, with a free-label set
determined by a use context. Hence U contains a canonical representative
of every intermediate of every valid program.

**Structure of U.** Each term contributes the Boolean subset lattice
2^{F_t}; identifying nodes by sig glues these lattices together. Formally
U is the quotient of ⊔_t 2^{F_t} by the canonical-isomorphism equivalence,
ordered by containment; it is a poset/DAG, not necessarily a lattice in
the order-theoretic sense. We keep "lattice" as the working name for this
quotient poset of sharable intermediates. Root nodes are terms; leaf atoms
are input factors; edges are use-relations.

## 4. Decisions (the ILP over the lattice)

A program is a choice of which nodes exist and how each existing node is
formed from smaller existing nodes:

- x_s ∈ {0,1}: materialize sig s (the node exists as a stored value).
- y_{s,C} ∈ {0,1}: formation cover — sig s is formed as a contraction over
  the disjoint cover C of its factors by materialized blocks plus singleton
  atoms. Each cover is priced by an exact subset-DP over binary
  parenthesizations (dp2), so y's cost is a build-time constant.
- z_{t,C}: the same, for each term (the root-level cover).
- Family (cofactor-sum) layer: a family γ = (gsig, σ) groups terms sharing
  a canonical cofactor and a compatible rest split; h_γ selects the family,
  r_{γ,t,C} selects a member's rest cover, s_σ materializes the shared
  pre-sum S_σ. Orbit-consistent families (class C-016: all covered
  representatives share one orbit signature) emit one result whose
  permutation orbit rides it via free permutes.
- Orbit clusters w_C (classes C-012/C-016): items with identical orbit
  signatures share one pre-sum; priced exactly by cluster variables with
  w_C ≤ item-chosen.
- Term orbits: terms equal up to output-axis permutation are collapsed to
  a representative; members ride as free output permutes with per-instance
  signs (classes C-007; conventions pinned by microtests, B-001/B-005).
  Representatives whose identity-folded net coefficient is exactly zero
  (C-018) are dropped as exact cancellations before the ILP.

Constraint rows enforce exactly-one formation per materialized sig,
cover→materialization implications, term coverage (plain cover XOR one
family membership), family/linkage implications, and cluster implications.
All rows are linear in these booleans.

## 5. Separability: why the ILP is exact for additive currencies

**Cost lemma.** For any node, its free-label set determines a cost
monomial: FLOPs (truthmill convention: (n_args − 1 + has_contraction) ·
Π extents over the labels the step mentions) and bytes (Π extents of the
free labels) are constants at build time. A formation cover's cost is the
DP-optimal parenthesization of fixed atoms — again a constant.

Consequently the objective is a sum of per-choice constants — linear and
separable — and the ILP optimum over U is exact over the full
product-sharing DAG space for any additive currency. This is the precise
content of "ILP encodes the choices and solves for the best" on the
lattice: the lattice contributes the feasible region, separability makes
the objective linear.

**Three currencies.** FLOPs (Axis-1, the verified scoreboard) and wall
time via a calibrated rate table (Axis-2, the current objective) are
additive and therefore native. Bytes-moved (traffic) is additive by the
same lemma (R1 in C-020: bytes_s·(x_s + Σ uses)); bytes-live (peak memory)
is NOT additive — it is a global liveness property of an execution order
(R3 in C-020). Time under concurrency is not additive either: an op's
contribution to makespan depends on co-running ops (C-019, measured).

**Completeness corollary.** Because the universe lemma places every valid
program in the feasible region, the ILP optimum is ≤ the cost of any
reference implementation expressible in the format. Applied to gristmill's
same-equation baseline: if the best verified candidate sits exactly AT the
baseline (ADC2, class C-014: identical cost histograms), the space is
tight at that point — the tie is a completeness witness, not a search
failure.

## 6. Emission and exact accounting

The solution maps back to a program: materialized sigs emit their DP
tree; terms emit their covers; families emit S-sum, combine, and rest
steps; orbit members emit free permutes with per-instance signs (rep
coefficient = product of its cover's block signs; each member's own
instance sign is applied to it). Emission and pricing share the DP tree,
so the priced-vs-emitted self-check (gate b: ILP objective == emitted
price within exact lincomb accounting) catches any divergence as a bug
(class B-002's lesson; generalized to byte accounting in C-020).

## 7. Soundness by independent verification

The optimizer never certifies itself. A candidate counts only after
truthmill::validate + truthmill::verify (expand-then-canonicalize
structural equality with the reference) and a numerical oracle evaluation
at small extents (3,5) agree. Cost-space results obtained under
symmetry-relaxed assumptions are labeled relaxations and never mixed into
the verified scoreboard (the F-004 honesty rule).

## 8. Measured boundary of the formulation

What the lattice cannot express natively is concurrency. Scheduling makes
a node's cost an interaction between co-existing nodes (makespan with a
resource constraint), destroying separability. The measured record
(C-019): the event/level (BSP) encoding in the ILP is exact at mp3 scale,
sound-but-lossy at ccd (20–31%), and non-uniform at ccsd (40–167%,
misranks structures); pointwise-cut Benders is plateau-bound (≥7
symmetric structures at identical makespan on mp3); the SDC/TU skeleton
is near-integral on timing but the joint relaxation collapses on the
structure variables (mp3 gap 615–790%). Conclusion: additive currencies
(FLOPs, bytes) belong in the lattice ILP; time is priced by an exact
post-pass scheduler (CP-SAT) over the emitted DAG. This is a measured
boundary of the formulation, with mechanisms recorded — not a limitation
of effort.

## 9. Summary (one paragraph)

A problem is a sum-of-products expression over typed, symmetry-declared
tensor factors. Its lattice is the quotient poset of all factor-subsets by
canonical isomorphism (label bijections × signed per-factor orbits); by the
universe lemma every valid program's intermediates live there. A program is
a Boolean choice of nodes and formation covers, plus linear family/orbit
linkage; because a node's label set fixes its cost monomial, every additive
currency is a per-choice constant and the ILP is exact over the
product-sharing space. Symmetry enters through the canonical quotient and
exact sign bookkeeping; soundness is by independent verification; the
formulation's measured boundary is concurrency, which is priced exactly
post-pass. Current directions: C-020 adds the byte currencies to the
objective; C-014 records a tight point of the space (ADC2 tie).
