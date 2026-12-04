# CLASSES — expressiveness classes (challenger arm)

One entry per structural class: what it is, measured value, status.
Value = FLOP change on the CCSD doubles definition (63 terms) at (16,64)
unless noted. Trajectory is cumulative; each line assumes all previous
landed classes.

## Landed

- **C-001 product subterm sharing (single level)**
  value: baseline. CCSD 35.47G (level-1 ILP).
- **C-002 multi-level (global) product sharing**
  value: 35.47 → 35.11G. Also exonerated depth-greediness (global ≈
  level-greedy on this corpus) — a finding, not just a cost change.
- **C-003 symmetry quotienting (antisymmetry orbits)**
  value: 35.11 → 25.20G (cost-space). Largest single class.
  Status: sign-correct emission landed for ccd (verified 1.017x);
  ccsd blocked by B-006.
- **C-004 cofactor-family sums (partial keep)**
  value: 25.20 → 23.02G.
- **C-005 cross-cofactor shared sums**
  value: 23.02 → 22.49G. (Motivated by measuring gristmill's candidate:
  7 sum intermediates with 2–4 distinct parents.)
- **C-006 intermediates inside rests**
  value: 22.49 → 21.20G — crossed gristmill (21.42G) on doubles.
- **C-007 term-permutation orbits + cross-output sharing**
  value: ccsd total 21.45 → 16.40G (sym-relaxed); legal no-sym
  22.69G. ADC2: 681.8 → 514M; ccd: 16.74 → 14.60G (sym-relaxed).
  Perm direction bug (B-001) found and fixed here.
  CORRECTION (20261104): the adc2 514M figure was UNDERPRICED — v5-era
  accounting charged nothing for non-identity perm members of
  family-covered reps. The honest adc2 optimum is 687.0M == gristmill.
- **C-012 sum-orbits (pre-sum shared across a perm orbit)**
  value: adc2 689.09 → 686.99M (== gristmill, exact tie); ccd 2.1M;
  ccsd ~19M. Mechanism: items with identical orbit signatures (groups,
  then also family results after C-016) emit one pre-sum; each orbit
  element rides it via a free permute. Priced exactly in the ILP via
  cluster variables w_C <= item-chosen. Includes identity-member coeff
  folding. Verified: full battery green.
- **C-015 canonical-space orbit mining** — canon_full now takes the
  exact joint orbit min (label bijections × per-factor signed orbits);
  the old original-space mining was not canonical (mining does not
  commute with relabeling) and hid sharing (ccd formed duplicate
  intermediates). Made fast via order-statistic monotonicity (separable
  per-factor orbit-min per renaming) plus removal of the dead
  factor-permutation loop. ccd 1.0161 → 0.99994; mp3_sym solve
  17.1s → 0.59s.
- **C-016 orbit-consistent families** — a family whose covered reps all
  share one orbit signature emits one result; the whole perm orbit rides
  it via free permutes (gristmill's ccsd V67 pattern: 20 terms from one
  T3-combine + 3 permutes). Family candidates are split into signature
  classes (one inconsistent rep no longer poisons a family). ccsd
  1.0887 → 0.9348; ccd → 0.9919. Subsumes/retires C-010 (perm members
  never enter the S-sum at all) and closes C-013.

## Open

- **C-022 position-encoded peak memory in the lattice ILP [seeded
  2026-12-02, user design]** — SOLVER: HiGHS ILP ONLY (no CP-SAT;
  CP-SAT remains in the branch only as the C-021 reference/monolith
  and the sched_cpsat arrangement pricer used in C-019 validation).
  Encode serial peak memory as a NATIVE currency via position
  binaries s_{i,l} (op i executes at position l), recovering a
  topological order of the emitted DAG. Encoding rules
  (verified in design discussion; NO harmful big-M):
  (a) assignment rows (each op exactly one position; each position
      <=1 op) — assignment polytope, TU;
  (b) precedence p_j >= p_i + 1 with p_i = sum_l l·s_{i,l}; for
      CONDITIONAL ops deactivate with big-M = L (tight, ~115 —
      harmless kind, NOT the 1e6 disjunction pathology);
  (c) liveness is partial sums: p_c > t iff sum_{l>t} s_{c,l} = 1;
      alive_{k,t} = AND(producer done by t, some consumer not done) —
      AND/OR linearized EXACTLY (3-inequality trick), no big-M; even
      choice-dependent consumers (joint version) linearize exactly
      (binary×binary AND);
  (d) peak rows: for each position t, sum_k bytes_k·alive_{k,t} +
      resident <= cap (sound constraint) or peak variable >= each row
      (min-peak objective; reported peak is a safe UPPER bound —
      conservative direction is correct for memory).
  USER DECISION (context): DAG-parallel (concurrent ops) is dropped
  for now — execution is serial at the step level with each op at full
  threads (tenferro), so serial time is a posted-price currency and
  this peak encoding completes the three-currency lattice (FLOPs,
  bytes, serial time all native). The small-op tail lever is FUSION
  (mainline-owned), not overlap.
  GATES: reproduce diag_parallel peak numbers on the emitted
  candidates; compare exact peak vs the R3(a) conservative bound
  (C-020) and vs post-pass liveness; then joint (structure+position)
  version at mp3/ccd first, ccsd last; self-check hard gate
  (model == emitted accounting) throughout.

- **C-023 unified biclique additive layer [seeded 2026-12-02, user
  design; SUPERSEDES the family machinery]** — SOLVER: HiGHS ILP ONLY
  (same note as C-022; generation is plain Python pre-computation).
  Replace the current sum-family machinery (sum_group_candidates + h/r/s/w + comb_cost,
  the branch's buggiest layer: B-002/004/006/009/011) with the
  biclique mask encoding. Claim verified in design discussion: ALL
  sharing bicliques (|left|>=2 OR |right|>=2) subsume the old cofactor
  families — star (|left|=1) = C-004; rectangle (both>=2) = the new
  class (measured ccsd-only, 5-6). One uniform object: activation bit
  + per-side mask bits (rank-one hereditary — soundness free),
  support-containment between layers, activation threshold >=2,
  per-term factor-disjointness, prices linear in mask bits, emission =
  two side-sum ops + one combine.
  Generation (per MECHANISM block in C-021): unconditional — GraphKey
  hash-grouped bipartitions (reference: gristmill-rewrites
  src/biclique/, graph.rs/search.rs/mod.rs), BK search only WITHIN
  groups, NEVER raw-graph (F-005); layer-2 over the FULL induced
  rest-graph (rests + untouched terms, else C-005/C-006 cross-family
  sharing is lost).
  KNOWN BUG TO FIX FIRST: the C-021 phase-2 splice bug — emit_global's
  C-016 orbit-permute args double-remapped at the inserted-block
  boundary. Fix per the session's own recommendation: INLINE per-pod
  emission (emit biclique ops at build time inside emit_global's pod
  loop), NOT splice-after. Deterministic repro: workers=1 + seed.
  GATES: pricing parity is THE gate — battery must reproduce the
  current scoreboard with the hard self-check (model == emitted
  price/bytes/peak) all-green; then the validation metric: do ccsd's
  rectangles ACTIVATE in the optimum, and what do they buy?
  Term-orbit preprocessing (C-007/C-018) and the sharing lattice (G1)
  stay unchanged; term-orbit signs fold into biclique edge weights.

- **C-021 monolithic CP-SAT joint model: tractability test
  [PHASE 1 COMPLETE — gates passed; PHASE 2 in progress with a
  residual splice bug]** — seeded 2026-12-02. The full joint problem
  (structure × scheduling × memory) as one CP-SAT model is built and
  the falsification gates PASS: G1 mp3 reproduces the known
  joint-optimal makespan exactly (frontier OPTIMAL 0.024946 == ref;
  ramp incumbent == ref, proof open), G2 ccd matches the post-pass
  reference EXACTLY on both curves (OPTIMAL 0.060960/0.046835, ratio
  1.0000). adc2 both curves OPTIMAL ratio 1.0000. ccsd: strong
  incumbents in 600s (exactness unproven at scale). The monolithic
  route is TRACTABLE and EXACT at mp3/ccd/adc2 scale with the
  structure-booleans-first decision strategy + serial-solution hint;
  ccsd-scale optimality certification is the open question. Six
  encoding defects found by the falsifiability cycle and fixed
  (measured; NOTES.md). **B-011** — a real production-emitter bug
  found by the monolith exploring off-objective structures (family
  S-sum member coeffs dropped the whole-term orbit sign ratio) —
  FIXED, battery green. Phase 2 (biclique mask hierarchy): universe
  built and validated — rectangular bicliques exist ONLY on ccsd
  (5-6), zero on mp3/ccd/adc2. Integration wired; emission works for
  many structures (deterministic solve verified at 4.6e-16) but has a
  residual splice-renumbering bug on some multi-biclique structures
  (forward refs in orbit-permute args) — next-session fix: inline
  per-pod emission instead of splice-after-the-fact (design notes in
  NOTES.md).

  ORIGINAL SEED TEXT (2026-12-02, for the record): build the FULL
  joint problem (structure × scheduling × memory) as ONE CP-SAT
  model and measure tractability. Motivation: it is the only route
  exact-by-construction (no surrogate); the C-019 record says the ILP
  surrogate is lossy at ccsd scale and LBBD is plateau-bound, but the
  monolith itself is UNTESTED. User's steering insight (recorded): use
  CP-SAT's per-constraint routing — LP worker on the linear fragment,
  propagators on cumulative — and guide with (a) DECISION STRATEGY:
  branch on structure booleans FIRST (commits structure early,
  activates the scheduling propagators — the visibility-coupling fix),
  (b) HINT: seed with the serial-objective solution (from the existing
  ILP) — improves fast, though proving optimality still needs the dual
  bound.
  IMPLEMENTATION NOTE: Python first (branch venv has ortools pinned;
  sched_cpsat.py is the scheduling-layer reference) — the Rust bridge
  is productization, NOT a prerequisite.
  MODEL (four layers):
  (1) Sharing lattice — existing structure encoding from proto.py
      solve_global (x/y/z + closure rows) transcribed as CP-SAT
      booleans + linear rows; reuse the CURRENT family machinery
      (h/r/s/w) for the additive layer in phase 1 (the biclique mask
      hierarchy is phase 2, below).
  (2) Scheduling — optional intervals per chosen op (presence =
      choice boolean), moldable quota alternatives with durations from
      the Stage A curves (diag_parallel), precedence end<=start,
      Cumulative threads (cap 16), makespan objective.
  (3) Memory — traffic as a linear price vector (R1 of C-020);
      live-bytes Cumulative (value held [producer-end,
      last-consumer-end], exact peak row); resident inputs included.
  (4) Constraints — FLOP cap row (Axis-1 <=1.05x baseline, linear).
  FALSIFICATION GATES (in order):
  G1 mp3: must reproduce the known joint-optimal makespan EXACTLY
     (reference: sched_cpsat post-pass of the serial structure +
      Stage C BSP-ILP surrogate, which was exact at mp3).
  G2 ccd: must match or beat the CP-SAT post-pass makespan of the
     serial structure; stall (>10 min without competitive incumbent)
     = measured negative, monolith route dead, asymmetric
     generator-judge architecture stands.
  MECHANISM (exact semantics — the user corrected two misreadings;
  do not re-misread):
  (a) GENERATION IS UNCONDITIONAL — NO MASKS IN GENERATION. B1 = a
      maximal biclique of the terms. B2 = a maximal biclique of B1's
      induced rest-graph (rests + UNTOUCHED terms — the graph must be
      the full induced one, else cross-family sharing, C-005/C-006,
      is lost). B3 of B2, etc. Generation of B2 depends only on B1
      (the object), never on which subset of B1 will later be chosen.
      Do NOT make generation conditional on layer-1 masks — that was
      the first misreading; it is a different (lazy) scheme, not this
      one.
  (b) MASKS EXIST ONLY AT SELECTION. Choosing entries from B2
      requires m1 (which terms of B1 are taken): entries of B2 whose
      ancestor layer-1 terms are NOT in m1 are masked OUT; then m2
      selects among what remains. Constraints = support-containment
      between adjacent layers (a B2 entry requires all its ancestor
      B1 terms selected) + activation thresholds (|m| >= 2) + per-term
      factor-disjointness across chosen bicliques.
  (c) COMPLETENESS: any biclique B' among m1-rests is also a biclique
      in B1's FULL rest-graph (m1 subset of B1's terms only grows the
      graph), hence B' is contained in some maximal B2 of that graph
      — generation needs B1, never m1. Multiple independent
      first-level families serialize along a path: apply B1 first;
      B1' is still a biclique of the rewritten graph, contained in
      some maximal biclique there. So (maximal-object DAG, masks at
      selection, support-containment) covers the whole factorization
      space.
  PHASE 2 (after gates): replace the additive layer with the BICLIQUE
  MASK HIERARCHY (user's design, 2026-12-02 discussion): maximal
  rank-one bicliques from term bipartitions (kernel's GraphKey
  hash-grouped generation — NOT raw BK enumeration, F-005), activation
  bits + per-side mask bits (rank-one soundness is hereditary under
  masks — free), support-containment rows between layers, per-term
  factor-disjointness, prices linear in mask bits. This subsumes
  C-004/005/006/012/016 uniformly AND adds general rectangular
  (|left|>=2) factorizations the current family layer lacks.
  REFERENCE IMPLEMENTATION (read first): the gristmill-rewrites
  Rust kernel — https://github.com/Br0kenSmi1e/gristmill-rewrites —
  src/biclique/: graph.rs (term bipartitions interned by GraphKey
  (left_exts, right_exts, contracted) — hash-grouped graph
  construction), search.rs (maximal weighted rank-one biclique
  enumeration, BK-style backtracking expand WITHIN each grouped
  graph), mod.rs (BicliqueSpace: snapshot() candidates +
  select(candidate, left_mask, right_mask) — the exact mask-selection
  interface this design adopts). The harness links this crate as
  gristmill_rewrites; its candidates are the layer-1 objects of the
  hierarchy.
  BK CLARIFICATION (do not misread "NOT raw BK"): the kernel's
  design is BOTH — hash-grouped graph construction AND BK-style
  search inside each group; they are complementary, not alternatives.
  The prohibition is only on enumerating maximal bicliques over the
  RAW ungrouped graph (F-005: exponential count, CCSD 63 terms,
  >400 s). Two roles where each engine wins: complete-universe
  generation forbids saving-based pruning (a locally unprofitable
  biclique can be globally optimal in combination — that is the
  entire premise of joint selection); BK with branch-and-bound is
  the right engine for greedy best-first search AND for lazy
  layer-2 expansion under activated masks.
  ADDITIVE LAYER IS MANDATORY: phase 1 keeps the current family
  machinery (h/r/s/w) — do NOT build a sharing-only monolith; the
  additive (cofactor) layer is where most real wins come from
  (C-004/005/006/012/016 lineage). Phase 2 replaces it with the
  mask hierarchy, not removes it.
  STANDING RULES as usual (battery, oracle-verify any emitted
  candidate, load guard, no mainline edits); record trial lines per
  gate outcome.

- **C-019 joint structure×scheduling [ACTIVE DIRECTION — seeded
  2026-11-10, design discussion with the user]** — the serial-sum
  objective models a one-op-at-a-time machine; real execution has 16
  threads, and the DAG has width (diag_parallel.py, Brent ceilings at
  (16,64): mp3 1.31×, ccd 1.92×, ccsd 2.32×, adc2 4.96×). Overlap headroom
  concentrates exactly where the t16 wall losses are (adc2, ccd). Peak
  memory is NOT binding at (16,64) (parallel list schedule raises peak
  only 3–10% vs serial; inputs dominate); it becomes the binding
  constraint at realistic sizes. Ultimate goal (user-stated): joint
  optimization of sharing space AND scheduling, scheduling choices as
  integer variables in the ILP.

  Prescribed order (each stage gates the next):
  - **Stage A — size the prize [DONE 2026-12-01]**:
    diag_parallel.py now prices every op at t1/t16 calibration rates
    (per-op speedups: GEMM 5.7-8.5x, lincomb/permute/mul 0.5-2.7x,
    reductions ~1.0x) and computes realistic makespan bounds under two
    time_i(k) curves (ramp/frontier) x two allocation policies
    (equal/cpfill). LB ceilings vs greedy-realized overlap wins
    (serial-16/makespan): mp3 1.32-1.39 LB / 0.61-1.39 realized;
    ccd 1.60-1.73 / 0.60-1.09; ccsd 1.86-2.03 / 0.68-1.47;
    adc2 1.59-1.76 / 1.04-1.50 (full table in NOTES.md). Findings:
    (i) idle-thread tail confirmed BIG at t16 — weak-scaling ops are
    39.9% (ccd), 56.9% (ccsd), 88.9% (adc2) of serial-16 wall;
    (ii) trap (2) numerically confirmed — naive equal-split loses
    (0.60-0.70) on mp3/ccd/ccsd, CP-protective cpfill >=~1.0;
    (iii) outcomes are CURVE-DOMINATED (adc2 cpfill: 1.04 ramp vs 1.50
    frontier) — Stage B needs calibration records at intermediate
    thread counts (4, 8) before its numbers are trustworthy;
    (iv) greedy realizes only part of LB (gristmill ccsd LB 3.07 vs
    1.14) — the gap is what Stage B's CP-SAT settles.
    FREE SIDEBAR (C-014): NEGATIVE — our adc2 vs gristmill DAGs are
    width-identical (W/CP 4.96); makespan comparisons are mixed within
    ~9% across policies. Makespan does NOT break the adc2 tie.
  - **Stage B — post-pass scheduling [DONE 2026-12-01: GO]** (days):
    sched_cpsat.py (CP-SAT, ortools==9.15.6755 pinned in branch venv):
    moldable optional-interval quotas from Stage A curves, Cumulative
    threads (16) + live bytes, sanity checks S1/S3 serialization and
    S2 (LB<=M<=greedy) all pass. Predicted overlap wins vs serial-16
    (ramp/frontier): mp3 1.04/1.32, ccd 1.22/1.60, ccsd 1.48/1.86,
    adc2 1.28/1.57 — >=30% on 3 of 4 even under the pessimistic curve
    => GO, Stage C justified; the objective amendment (makespan-at-16
    + FLOP cap row) is ACTIVATED. COMPARATIVE: gristmill's ccd/ccsd
    DAGs schedule BETTER than ours in absolute makespan (trap 1
    materialized — our sharing narrows width); mp3 ours, adc2 tie.
    Trap-3 tail decomposition: adc2 85% fusible (lincomb+permute),
    ccd 39%, ccsd ours 55%, mp3 ~0 — FUSION is the stronger adc2
    lever, overlap needed for the rest. Measured-vs-predicted: the
    clean_assumed model under-prices absolutes 1.4-4.7x (layout +
    dispatch + load); verdicts are model-internal. Memory not binding
    at (16,64) (+0-30% peak); capped solve solver-expensive at ccsd
    scale (recorded limitation). Full table in NOTES.md.
  - **Stage C — joint encoding [DONE 2026-12-01: PARTIAL — encoding
    built, correctness test mp3 EXACT, ccd lossy, ccsd fails as
    predictor; remedy = value-cut Benders]** (the research): the BSP
    level-synchronized encoding is implemented in proto.py
    (solve_problem_bsp): same decision vars, per-choice quota copies
    with build-time durations, per-cover static levels, dp2 binary-tree
    step expansion for multi-atom covers, concurrent-demand knapsack
    (soundness), permute-presence indicators, optional Axis-1 FLOP cap
    row (re-verified feasible at 1.05x on all four, status 0 — the
    user-decision caveat satisfied on sym paths). Objective = sum D_l
    (makespan surrogate). Surrogate vs true makespan of its own
    emitted DAG (all oracle-verified): mp3 EXACT (0.03156 vs 0.03157
    ramp, 0.02494 vs 0.02496 frontier — the encoding-correctness test
    passes at mp3 scale); adc2 3-18%; ccd 20-31% sound pessimism;
    ccsd 40-167% (fails as predictor, as the design expected). Root
    causes measured: concurrent-demand row forbids cumulative
    sequential reuse (dominant), upper-bound indicator levels,
    multi-atom tree modeling (fixed mid-stage). Structure decisions:
    mp3/ccd/adc2 pick the serial-objective structure family (true
    makespans equal, oracle-verified, flop-capped); ccsd MISRANKS
    (picks worse true makespan than serial structure — the lossy
    surrogate is not structure-uniform at scale). Benders demo
    (bsp_benders.py): no-good cuts are insufficient (symmetric
    alternatives, measured); proper logic-based Benders needs VALUE
    cuts from the CP-SAT bound. Full verdict table in NOTES.md.
    ANTI-ENCODING avoided: no full disjunctive MIP was built.
  - **Stage D — executor** (mainline, OUT OF SCOPE here): concurrent
    step execution with per-op thread quotas needs harness/tenferro
    changes — a mainline-owner decision, deferred until Stage B/C
    predicted wins justify it.

  AUTONOMY (2026-11-10, after session 01a23097 stopped post-Stage-A):
  the stages are GO/NO-GO DECISION POINTS, not stop points. Work
  continuously through Stage A → B → C; a passed gate means CONTINUE,
  a failed gate means pivot (to the fusion hypothesis) and continue
  there. Stop ONLY for: (a) a no-go verdict — report it with the
  numbers; (b) a hard blocker requiring the user (Stage D mainline
  edits; anything touching protected sets); (c) resource limits.
  The Stage-B-conditional objective amendment is ALREADY pre-authorized
  (below) — it is not a reason to stop. When everything reachable is
  exhausted, write the final report: per-stage verdicts with numbers,
  what was tried, what remains and why.

  USER DECISIONS (2026-11-10, recorded by request):
  (a) Terminal criterion: UNCHANGED for now — verified FLOP ratio stays
  the goal (C-014 stands). Pre-authorized amendment: IF Stage B clears
  its go/no-go gate, the objective becomes makespan-at-16 with the
  Axis-1 FLOP cap (≤1.05× baseline) restored as a constraint row —
  NOTE the cap row was removed after a cf-accounting infeasibility
  (NOTES.md); re-verify cap accounting against a known feasible point
  before trusting it. Until that gate, scheduling work reports
  makespans alongside, never instead of, the FLOP scoreboard.
  (b) OR-Tools CP-SAT: APPROVED for Stage B onward, branch venv only
  (tools/joint_search/.venv), version-pinned; the scheduler is a pure
  consumer of emitted candidate JSONs — no harness/mainline changes.

  LITERATURE PASS + DIRECTION (2026-12-01, web search, user decision:
  STICK TO THE ILP ARCHITECTURE). The joint structure×scheduling problem
  is heavily precedented IN PIECES; the synthesis appears unclaimed.
  **EXECUTED 2026-12-02, verdicts measured:**
  (1) LBBD with Hooker value cuts — NO-GO as realizable with HiGHS +
  OR-Tools: CP-SAT exposes no inference dual (pointwise cuts only),
  and the structure space is symmetry-plateaued (mp3: >=7 serial-
  optimal structures at identical true makespan 0.03157, 6-round
  crawls in both master modes; ccd same). Best structure found = the
  serial-objective structure. (2) SDC/TU skeleton — the timing+quota
  layer is LP-near-integral (0-13.5% gaps, fixed DAGs) but the demand
  row is infeasible at ccsd density, and the JOINT LP relaxation
  collapses on structure vars (mp3 gap 615-790%) — hardness is the
  structure layer, not timing; do not climb more encoding-refinement
  ladders here. Details in NOTES.md 2026-12-02.
  The lattice ILP stays the home of structure decisions (HiGHS); the
  monolithic CP-SAT route (Option 1) is DEMOTED to a falsification
  reference only — not the main line of work. Priorities, in order:
  (1) LOGIC-BASED BENDERS DECOMPOSITION — the named method for exactly
  this split: MILP master + CP scheduling subproblem, linked by cuts
  from the INFERENCE DUAL ("strongest bound inferable from the
  constraint set") — this is the literature name for the "value cuts"
  Stage C demanded after no-goods failed. Hooker, "Planning and
  Scheduling by Logic-Based Benders Decomposition" (Operations
  Research 2007); Coban & Hooker (2011); and a 2013 note reporting
  LBBD 2-3 ORDERS OF MAGNITUDE faster than commercial MIP on
  planning+scheduling. This path keeps the ILP architecture AND is
  exact in the limit — it is the primary next work item.
  (2) SDC/TU SKELETON — Cong & Zhang, "An Efficient and Versatile
  Scheduling Algorithm Based On SDC Formulation" (DAC 2006; FPGA Hall
  of Fame): timing constraints as difference constraints
  x_i - x_j <= c; totally-unimodular matrix => the LP relaxation is
  INTEGRAL for the timing skeleton. The strongest known counterexample
  to "scheduling can't be linearized well." Renewable-resource rows
  (threads/memory) go on top iteratively. Investigate before climbing
  more of the level-refinement ladder: can our time variables get an
  SDC skeleton (start times + precedence + level-free resource rows)?
  (3) ENCODING NAME + CEILING — the Stage C BSP encoding is the
  "event-based MILP" family: Koné, Artigues, Lopez, Computers & OR
  2011 (~218 cites): Start/End and On/Off event formulations, var
  count independent of time horizon. Our measured lossiness is the
  documented ceiling of this family, not an implementation bug; cite
  it as such. Refinement ladder (finer quotas, per-op levels,
  energetic-reasoning rows, macro-clustering) remains open but is
  SECONDARY to (1) and (2).
  Novelty boundary amendment: joint "what × when" ILP is SOLVED in
  high-level synthesis — OSCAR (Landwehr, Marwedel, Domer 1994) and
  Wilson et al. 1995 solve scheduling+allocation+binding (sharing ×
  scheduling × registers) simultaneously at tens-of-ops scale; also
  Sittel et al. 2018 modulo-scheduling ILP. What appears unclaimed:
  the combination with tensor-CSE sharing at our scale + liveness
  peak memory + measured per-op time_i(k) curves. Record before any
  I-entry.
  Domain precedents for the pieces: Allam, Ramanujam, Baumgartner,
  Sadayappan, "Memory Minimization for Tensor Contractions using ILP"
  (IPDPS 2006, TCE/coupled-cluster lineage) — the memory dimension in
  our exact domain (serial loops). "Multiprocessor Scheduling with
  Memory Constraints" (arXiv 2507.17411, 2025) — DAG × processors ×
  memory, complexity + exact solutions. time_i(k) curve precedent:
  Wu & Loiseau (EJOR 2023) speedup = linear to a threshold then
  sublinear (our ramp/frontier bracket, with approximation theory);
  Perotin, Sun, Raghavan (2021) moldable precedence-constrained list
  scheduling bounds.

  Pre-recorded traps (do not rediscover): (1) sharing ANTAGONIZES
  width — every shared intermediate serializes its consumers; the
  sum-objective is blind to this, and under a makespan objective
  duplication can beat sharing; (2) Brent bounds are ceilings, not
  predictions — ops already thread internally, overlapping two
  saturating GEMMs gains nothing; (3) rival hypothesis FUSION (fold
  permutes/lincombs into contractions' epilogues/layouts) attacks the
  same idle-thread tail with no executor cost — Stage B must decompose
  the small-op tail into fusible-vs-overlappable before any executor
  commitment; (4) terminal-criterion amendment (makespan-at-P objective,
  FLOP ratio demoted to an Axis-1-style constraint row) is a USER
  decision — flag it, don't assume it.
- **C-008 sums of sums** (sum nodes whose summands include sum nodes).
  Suspected small; unmeasured.
- **C-009 unsummed-precursor sharing** (form A·B once, use both
  c-summed and c-kept). Measured on adc2's chosen solution: ZERO
  instances (no chosen block recurs with a different keep set).
- **C-014 adc2 tie-break [BLOCKER]** — adc2's ILP-exact optimum is
  686,989,824 == gristmill to the FLOP (identical cost histograms; the
  space contains gristmill's program and nothing cheaper). adc2 has no
  declared symmetries, so no sym lever. Measured anti/zero-value classes
  on adc2: multi-operand fused steps (uniformly worse: 13.4G vs 648M),
  value-level coincidences (none), C-009 (none). The goal's strict-beat
  clause needs a class with positive value on adc2; none named yet.
  Next hypotheses: sums-of-sums inside rests (C-008 proper), or accept
  the tie and report to the mainline tournament.
- **C-017 multi-operand steps [ANTI-CLASS]** — measured: fused n-ary
  pricing (k-1+contr)·p is uniformly worse than binary DP on this
  corpus. Do not pursue.

## Anti-classes (looked, don't pay)

- MCTS/RL over the move graph: unjustified while the ILP is exact and
  fast at corpus scale. Revisit only if the universe blows up at
  CCSD(T) scale (F-017-blocked anyway).
- E-graph arm: AC+distributivity explosion; demoted (see design doc).

## Landed (cont'd)

- **C-020 three-currency lattice: bytes moved + bytes live in the ILP
  [LANDED 2026-12-02]** — the
  ultimate objective: the lattice sees all three currencies — FLOPs
  (arithmetic), bytes (data: moved + live), time (C-019 scheduling
  axis). Since kernels are backend-owned, everything at our level is
  the DAG's memory signature; this entry is the structure-level half
  (no backend, no mainline edits).
  TASK: develop and implement a SET OF ENCODING RULES bringing the
  memory axis into the lattice ILP (proto.py), with the same exactness
  standard as FLOP accounting.
  Encoding-rule sketches (starting hypotheses; verify and refine):
  - R1 TRAFFIC COST (linear): bytes(sig) = Π extents of its free
    labels — a build-time constant per sig, exactly like its FLOP
    count. Write-once + read-per-use: cost_s = bytes_s·(x_s +
    Σ{choices referencing s}). The use count IS linear in the
    decision variables (y/z/r/h referencing the sig). Enters the
    objective as traffic/bandwidth time, or reported alongside FLOPs
    as a third currency.
  - R2 CACHE-REGIME RATE SELECTION (linear, build-time): classify each
    choice's working set (input+output bytes) against the knee-map
    (profiles/calibrate-v2.json; mainline knee-mapping for kheavy/
    singlek at L3=20MB on i5-13400F); pick the rate from the regime.
    Constant per choice — rate classes change with sizes, so
    re-classify per solve, not per process.
  - R3 PEAK CONSTRAINT (the research question): liveness is
    order-dependent, so peak is NOT a build-time constant. Options,
    in increasing fidelity: (a) order-free upper bound — Σ bytes of
    all materialized intermediates + resident inputs ≤ cap (sound,
    conservative); (b) post-pass check under the emitted serial order
    (status quo, exact for the emitted order); (c) interval/liveness
    encoding — a value is live [birth, death]; needs ordering
    variables (the C-019 level encoding already carries live-bytes
    rows — reuse it if/when schedule vars enter). Measure the (a)↔(b)
    gap on the battery FIRST; if (a) is within ~2× of (b) on the
    train set, (a) suffices for a constraint row.
  GATE (the B-002 lesson, generalized): the emission self-check must
  be extended — the emitted program's ACTUAL traffic and peak (from
  the candidate JSON, diag_parallel-style accounting) must agree
  with the ILP's byte accounting exactly; a mismatch is a pricing
  bug, stop and fix before proceeding. Battery + oracle + scoreboard
  gates unchanged; all battery numbers remain FLOP-verified.
  FALSIFIABLE PREDICTION: with the traffic term active, ccsd-class
  structures change first (largest intermediates); mp3/ccd barely
  move. If nothing changes at (16,64), that is itself a result
  (traffic invisible at bench sizes — then report the sizes at which
  it starts to bite, per curve from R2).
  Relation: C-019 is the time axis (concluded: ILP-first paths
  measured no-go for TRUE joint; serial structure + CP-SAT post-pass
  stands). C-020's byte rows are designed to compose with C-019's
  level encoding later, but C-020 is deployable standalone as a
  structure-objective upgrade.
  OUTCOME (2026-12-02): R3 gap measured first — (a) is 1.05-1.63x of
  (b) on our structures (within the ~2x rule => (a) suffices as a
  constraint row; gristmill DAGs reach 2.48x — the UB can't certify
  structures it doesn't govern). R1/R2/R3(a) implemented in
  byte_accounting (proto.py) with the extended self-check as HARD GATE
  (traffic and live-UB exact to the byte on the whole battery +
  flops_emitted_exact == priced exactly). The gate caught B-010
  (family costs priced over candidate members, not chosen — the old
  ccsd 8448-FLOP residual was exactly this; closed it) plus the
  member-less-family exploit (h <= sum r row). Falsifiable prediction
  CONFIRMED: ccsd moves first at lambda=1 (traffic -0.6% at equal
  flops), adc2 also moves early (-7% traffic at equal flops — free
  byte-axis win on the C-014 problem), mp3/ccd barely move (degenerate
  same-traffic restructures only). R3(a) cap row is sound but blunt
  (ccd: infeasible at 0.99x current UB; ccsd: ~5% tighten then
  infeasible) — peak fidelity needs the (c) interval/liveness encoding
  (composes with C-019 level machinery later). Full record in NOTES.md.

- **C-018 exact term-group cancellation** — a term group whose
  identity-folded net coeff is zero (with no non-identity members) is an
  exact ±-duplicate sum and is dropped before the ILP. Measured: zero
  effect on train; on held-out ccsd_lambda 60 of 114 terms cancel
  (Lambda-equation P-antisymmetrizer quartets) — FLOP ratio 1.297 →
  0.9288 (verified). Mechanism verified numerically (group sums == 0
  exactly at (3,5)).
