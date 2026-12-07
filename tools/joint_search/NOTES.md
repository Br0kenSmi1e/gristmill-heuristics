# Stage 1 results (joint-search prototype)

Branch: joint-search-proto. All numbers are model-side FLOP counts under the
truthmill convention (validated exactly against the exam's recorded
log10_flops for adc2_gristmill: 8.83695030414342). NO emitted candidate has
passed the numerical oracle yet — Stage 2 gate pending (needs worktree cargo
build). All conclusions provisional until then.

## Validations

- Parser reproduces known structure: ADC2 singles residual = 11 terms
  (matches F-007); nested LinComb-in-product distribution works
  (V11 = T3·(V0+V1+V2) etc.).
- Canonicalization (factor perms × domain/free-respecting label bijections)
  detects real sharing: ADC2 singles 4 shared subterms (fan-out ≤3), doubles
  4; CCSD 63-term def: 326 subterms, 142 sigs, 69 shared (fan-out ≤ 30).
- Term-level permutation-orbit grouping: ADC2 doubles 8 terms → 4 groups
  (matches the pair structure gristmill exploits).

## Cost comparisons (16,64), FLOPs, truthmill convention

| problem | gristmill | proto v1 (no sym) | proto v1.1 (+sym quotient) |
|---|---|---|---|
| ADC2 total | 686,989,824 | 689,154,048 (+0.3%) | — |
| CCSD total | 21,421,967,361 | 35,467,117,570 (+66%) | 25,488,222,272 (+19%) |

## Runtime

- ADC2: <0.1 s. CCSD 63-term definition: 0.44 s total (analyze + ILP) —
  compare F-005's kernel enumeration >400 s without completing.

## Diagnosed gaps (mechanisms)

1. **Sum-orbits (ADC2, −0.3%):** gristmill shares *sums* across permutation
   orbits (its V13 = A+B reused as V29, V30 = perm(V13)). Our term groups
   share evaluations but not partial sums. Exposing example:
   benches/candidates/adc2_gristmill.json values 9–13, 29–32.
2. **Nesting (CCSD, residual +19% after sym):** gristmill builds
   intermediates from intermediates; our sharing layer is one level.
   Fix: fixpoint — feed chosen intermediates' definitions back as
   factorizable structure.
3. **Sign tracking for symmetric factors:** canon_sig with SYMS ignores
   generator signs for matching; emission must fold orbit signs into
   contribution coeffs. Not yet implemented — emitted candidates so far use
   the non-symmetry solve (sign-safe by construction).

## Current gates

- [x] a (round-trip/parse): parser validated against known term counts.
- [~] b (ADC2 ≥ gristmill FLOPs): −0.3% behind — fails narrowly, mechanism
  understood (sum-orbits).
- [x] c (CCSD query < 10 s): 0.44 s.
- [ ] d (oracle): NOT RUN. Required before any further claim.

## Next

- Stage 2: worktree cargo build (quiet machine only), `harness check` on
  emitted candidates, v2 wall-model pricing of finalists.
- v1.1: fixpoint/nested sharing; sum-orbit detection; sign-correct
  symmetry emission.

## Global multi-level ILP + sum intermediates (cost-space results)

Commands: `proto.py solveg <problem> 0=16,1=64 [sym]`. Cost-space only
(no emission yet for the global arm; sym-quotiented numbers are a
relaxation until sign-correct emission lands).

Complexity at 63-term scale: |U|=146, ~100 shared candidates, <1000 vars,
<910 constraints, build 0.3 s, solve instant. NO BLOWUP.

FLOP trajectory for CCSD doubles (63 terms), vs gristmill 21.42G:
- level-1 ILP, no sym: 35.47G (emitted, oracle-pass)
- global product-only, no sym: 35.11G  <- depth-greediness exonerated
- global product, sym: 25.20G
- global product + cofactor-family sums, sym: 23.02G  <- 7.5% above gristmill

Totals (all outputs, sym+sums): mp3 11.29G vs 17.18G (0.66x, win);
ccd 16.75G vs 16.63G (1.007x, par); ccsd 23.31G vs 21.42G (1.088x);
adc2 681.8M vs 687.0M (0.9925x).

Residual CCSD gap candidates: cross-cofactor sharing of one sum (gristmill
V10 pattern: same sum feeding multiple distinct cofactors), rests containing
intermediates (v2 restricts rests to plain DP), sums-of-sums.

Mechanism notes: group candidates = cofactor families keyed by (cofactor sig,
canonical rest-carried set); partial keep supported (cofactor may carry out
labels); singleton cofactors allowed (formation-free).

## Cross-cofactor sum sharing (global arm v3)

Motivated by direct measurement of gristmill's CCSD candidate: 7 sum
intermediates with 2-4 distinct einsum parents (cross-cofactor reuse).
Added s_sigma (shared sum, linkage-only) / h_gamma (per-family combine) /
r_{gamma,t} (per-member rest+add) variables — all linear.

CCSD doubles (63 terms): 22.49G vs gristmill 21.42G => 5.0% residual.
Trajectory: 35.47 (L1) -> 35.11 (global) -> 25.20 (+sym) -> 23.02 (+families)
-> 22.49 (+cross-cofactor). Totals: mp3 11.28G (0.657x win), ccd 16.74G
(1.007x par), ccsd 22.74G (1.061x), adc2 681.8M (0.993x).

Complexity: 1373 vars / 1362 cons / 0.4 s build at 63 terms — no blowup.

Residual gap candidates (unmeasured): rests containing intermediates (rests
are plain-DP only), sums of sums, term-permutation orbits not yet merged
into the global arm.

## Global arm v4: rests may contain intermediates => gap closed

Rest covers get their own block choices (sub-ILP structure, still linear).
CCSD doubles trajectory: 35.47 -> 35.11 (global products) -> 25.20 (+sym)
-> 23.02 (+families) -> 22.49 (+cross-cofactor sums) -> 21.20G
(+intermediates in rests) => 0.990x gristmill (21.42G).

Totals (sym+sums, cost-space): mp3 11.28G (0.657x), ccd 16.74G (1.007x),
ccsd 21.45G (1.001x), adc2 681.7M (0.992x). At or below gristmill everywhere.

Sanity control: no-sym (fully legal) CCSD doubles = 27.16G — gristmill
(21.42G) beats even our sym-relaxed space without it, so the remaining
structure was genuine, not a sign artifact. Sign-correct sym emission still
owed.

Complexity: max 1872 vars / 2375 cons / 0.5 s build at 63 terms.

## Global arm v5: joint cross-output solve + term permutation orbits

The user's argument verified empirically: a global optimizer over a complete
space must not sit above a greedy loop; each residual gap was a missing node
class. Final two classes added: term-permutation orbits (evaluate one member,
permute free — gristmill's adc2/ccd pair structure) and cross-output sharing
(one ILP over all definitions; gristmill shares ~80M between CCSD outputs).

Joint optima (cost-space, ILP-exact, status=0) vs gristmill:
- sym ON (relaxation — sign-legal emission owed):
  mp3 11.28G (0.657x), ccd 14.60G (0.878x), ccsd 16.40G (0.766x),
  adc2 514.0M (0.748x)
- sym OFF (fully legal space):
  mp3 11.28G (0.657x), ccd 20.81G (1.252x), ccsd 22.69G (1.059x),
  adc2 514.0M (0.748x)
  (mp3/adc2 have no declared symmetries — identical numbers validate the
  symmetry layer's consistency.)

Remaining legal-space gap (ccd 1.25x, ccsd 1.06x) = legal antisymmetry
exploitation, i.e. sign-tracking canonicalization + emission. Gristmill does
this; we don't yet.

Complexity ceiling so far: 1872 vars / 2375 cons / <1 s. No blowup anywhere.

Open classes (small, named): sums-of-sums; unsummed-precursor sharing;
lincomb micro-accounting (~1M on mp3-scale numbers).

## Global-arm emitter + full verification battery (stage: verify)

Global-arm emitter implemented: recursive formation emission (sigs by
increasing factor count — blocks are strict subsets, so acyclic), term
covers, family groups, perm-members, final lincombs. Battery:
`solvegemit <problem> 0=16,1=64 <out.json>` (partial_keep=False for
emission) + `harness check` at (3,5).

VERIFIED (emitted + truthmill validate + numerical oracle, worst rel
<= 5.2e-16, ILP objective == emitted price within lincomb accounting):
- mp3 11.283G (0.657x gristmill) — global-arm win, verified
- adc2 689.2M (1.003x) — par
- ccd 23.71G (1.426x) — behind
- ccsd 35.35G (1.65x) — behind

Cost-space-only (NOT yet realizable; ILP optima over the relaxed space):
- with sym quotient + partial-keep families + cross-cofactor sums:
  mp3 0.657x, adc2 0.748x, ccd 0.878x, ccsd 0.766x.
- legal (no-sym) cost-space: ccd 1.25x, ccsd 1.06x.

The realization gap decomposes into: (a) sign-correct symmetry emission
(sym numbers are a relaxation until then); (b) partial-keep family
emission (perm-members under partial keep need position-set-aware S
spaces; currently restricted to full-keep, which is sound and verified);
(c) both are engineering, not theory.

Bugs caught by the battery: entry-instance vs sig confusion in group
rests; MissingIndexDomain/UnusedIndexDomain in group steps; mispriced
partial-keep combine steps (137G step vs 22.7G objective — caught by the
priced-vs-objective self-check).

## Verification round 2: partial-keep families, perm direction fix

- numpy microtest settled the permute direction: einsum output=[sigma(p)]
  computes M[o] = R[o_{sigma(.)}], and the canon relation requires
  sigma = pi_t^{-1}. ALL corpus perms so far are self-inverse swaps, so
  earlier oracle passes could not distinguish pi from pi^{-1}; fixed in both
  permute sites. Latent bug class recorded (needs a cyclic-perm fixture).
- Families (partial keep) carry identity-perm members only; non-identity
  members of grouped reps get own plain covers, charged exactly in the ILP.
- Verified scoreboard (emitted + oracle @ (3,5)): mp3 0.657x win,
  adc2 1.003x par, ccd 1.39x, ccsd 1.51x.
- ILP objective vs emitted price agree within lincomb accounting on all four.

Remaining verified-gap lever: sign-aware symmetry exploitation
(canon_full now returns orbit signs; emission folding not yet wired).

## Sign-aware symmetry exploitation (closing the verified gap)

Sign conventions verified by numpy microtests: factor(instance) =
orbit-sign x factor(canonical); permutes use output=[pi_inv(p)]. Signs fold
into LinComb coefficients: whole-term signs for ungrouped terms, per-instance
signs (cofactor + rest) for family members.

Verified scoreboard, sym ON (oracle @ (3,5), truthmill::verify):
- mp3: 11.28G, 0.657x gristmill — PASS
- ccd: 16.90G, 1.017x gristmill — PASS (was 1.43x without sym)
- adc2: 689.1M, 1.003x — PASS
- ccsd: FAILS truthmill::verify on the doubles definition.

Minimal failing fixture for the open bug: terms {32,33,37,42} of the CCSD
doubles definition (extracted via parse_terms; subsets of terms as standalone
problems reproduce it). Pairs and the 3-term subsets pass; the 4-set fails.
Mechanism zone: nested shared intermediates under antisymmetry. All
bisection artifacts in /tmp/sub.json are reproducible via
tools/joint_search/proto.py.

Synthetic regression fixtures (pass): /tmp/antisym_test.json (perm pair +
antisymmetry), /tmp/antisym_test2.json (pair + shared subterm),
/tmp/ccsd_energy.json (3-term scalar).

## B-006 closed: two sign/frame errors (milestone)

Verified numerically with a harness-faithful numpy model
(tools/joint_search/diag_contrib.py — per-(tensor, domain-pattern) blocks,
stabilizer projection, generator-orbit propagation, mirroring
crates/harness/src/dense.rs):

1. **Formation orbit-sign drop**: `subset_sigs` discarded the orbit sign of
   a block instance inside a parent's canonical form. Mining happens in the
   original term label space and does not commute with canonical relabeling,
   so canonical parents can contain block instances with sign -1. Every
   materialization of the parent was then globally off by -1. Fixed by
   threading the sign through forms and folding the product into the
   formation tree's root einsum coeff.
2. **Perm-member double-emit/cancel**: family S-sums emitted a non-identity
   perm member's own rest with a pi-swapped placement AND the post-family
   section emitted the same member standalone (the ILP only charges the
   standalone). The pi-swapped member rest is exactly the negative of the
   rep's rest under antisymmetry, so the rep's term silently canceled.
   Fixed: S-sums skip non-identity members entirely.

Battery (trials/20261104-190100.jsonl), verified at oracle (3,5), FLOPs at
(16,64): mp3 0.6566x PASS | ccd 1.0163x | ccsd 1.1039x | adc2 1.0031x —
all four verify with sym on. New regression fixture
ccsd_doubles_36_37_50_51.json; the old B-006 fixture now guards (1).

Tooling added: tools/joint_search/term_bisect.py (ddmin over term subsets;
the file must not be named bisect.py — stdlib collision),
tools/joint_search/diag_contrib.py (per-contribution numeric bisector).

Remaining realization gaps vs the sym-relaxed ILP optima (0.766 ccsd /
0.878 ccd / 0.748 adc2): the emitted solves lock perm-membered reps out of
partial-keep families (C-010) and adc2's emitted price is ~7.3M above its
ILP objective (B-007 lincomb accounting — decisive for adc2's 1.0031x).

## B-007 + C-012: exact lincomb accounting, sum-orbits (milestone)

B-007 mechanism: the ILP never priced final lincombs (adc2: exactly
7,348,224 = 7,340,032 doubles + 8,192 singles), cross-output families were
charged once but emitted per output, S-adds counted standalone-bound perm
members. Fixed; obj - priced == const exactly on mp3/ccd/adc2 (ccsd
residual 8,448 FLOPs, accepted micro).

C-012 sum-orbits landed (emission + exact w_C cluster pricing): reps with
identical member (perm, coeff-ratio) signatures share one pre-sum; the
orbit rides it via free permutes. adc2: 689.09 -> 686.99M.

KEY RETRACTION: the v5-era adc2 514M (0.748x) "legal-space win" was
underpriced — v5 charged nothing for non-identity perm members of
family-covered reps (~173M on adc2). The honest adc2 optimum is
686,989,824 FLOPs == gristmill, an exact tie. The old sym-relaxed numbers
(ccd 0.878x, ccsd 0.766x) are likewise retracted: with honest pricing the
ILP optima sit ABOVE gristmill (ccd +1.6%, ccsd +10.3%). By the
space-completeness clause these residuals are missing structural classes
(C-013); adc2 needs a tie-break class (C-014).

Verified scoreboard (trials/20261104-192133.jsonl): mp3 0.6566 PASS |
ccd 1.0161 | ccsd 1.1031 | adc2 1.0000 (tie).

## C-015: canonicalization must mine orbits in canonical space (milestone)

The ccd +1.6% residual was NOT a missing node class — it was a
canonicalization defect: canon_full mined each factor's symmetry orbit in
ORIGINAL label space (lex order on arbitrary label ids), so equivalent
subterms with different label ids got different sigs and sharing was
missed (ccd formed the same T2.T1 rank-2 intermediate twice; one 134M
step had no gristmill counterpart). Fix: exact joint orbit min, made
fast by two observations: (1) the factor-permutation loop in
_canon_sig_core was dead work (the body is a sorted multiset); (2) order
statistics are per-element monotone, so for a fixed label renaming the
per-factor orbit-min in canonical space IS the exact joint orbit-min.
25-30x faster than the naive joint enumeration (mp3_sym 17.1s -> 0.59s;
budget gate restored).

Verified scoreboard (trials/20261104-194244.jsonl): mp3 0.6564 PASS |
ccd 0.99994 PASS (strict) | adc2 1.000000 (tie, C-014) | ccsd 1.0887
(C-013 residual 1.87G, under analysis).

## C-016 orbit-consistent families: ccsd beats gristmill (milestone)

The ccsd residual was NOT a missing node class either — it was a
restriction on family usage: families whose reps have non-identity perm
members were charged full standalone evals per member (post-B-006), so
the ILP rejected the big T3-cofactor families. Mechanism (verified by
lstsq term decomposition of gristmill's candidate): gristmill's
ccsd doubles covers 20 terms with ONE combine (T3 x (V58+V59)) plus three
free permutes — i.e. the whole orbit rides the family result. This is
sound whenever every covered rep shares one orbit signature
{C-016 consistency condition}. Implementation: (1) orbit_signature()
per group (identity members fold into c_eff; non-id members give
(perm, ratio) pairs); (2) family candidates are SPLIT into
signature classes so one inconsistent rep no longer poisons a family;
(3) consistent families emit one result + free permutes, and join the
C-012 cluster pre-sums; (4) priced exactly (no standalone `extra`,
lincomb units = 1 + |orbit|, cluster vars w_C <= h_gamma).

Verified scoreboard (trials/20261104-201217.jsonl), all oracle-green:
mp3 0.6564 PASS | ccd 0.9919 PASS | ccsd 0.9348 PASS | adc2 1.0000 tie.
C-013 closed (its "missing class" was C-016). Remaining goal item:
adc2's exact tie (C-014) — the space optimum == gristmill there, so a
class gristmill lacks is required.

## C-014 adc2 tie analysis (negative results, milestone critic pass)

adc2 is provably at its space optimum == gristmill (ILP exact, gap 0,
identical cost histograms). adc2 has NO declared symmetries. Measured
candidate classes for a strict beat, all zero/negative value on adc2:
- multi-operand fused steps (C-017): uniformly worse (13.4G vs 648M) —
  anti-class.
- value-level coincidences between emitted intermediates: none.
- C-009 unsummed-precursor: no chosen block recurs with a different keep
  set; the T1.T4 3-axis contractions (singles reps 9/10) would need a
  shared 2-axis precursor of size v^3o^3 (2.1G) >> 2x134M — dead.
- gristmill's adc2 uses only landed classes (families with sum operands,
  sum-orbits L13/L18 pair pattern, free permutes).

Critic-pass note: ccsd priced is 8.2K BELOW the ILP objective (the
accounting now slightly overcounts — likely cluster-presence edge);
cosmetic, flagged for the next B-007 follow-up. adc2 remains the only
goal blocker: mp3 0.6564 | ccd 0.9919 | ccsd 0.9348 | adc2 1.000000.

## 2026-11-05 — wall-time objective swap (v3 pricer) + first wall benchmarks

Rebased onto mainline HEAD (473e094, model v3) cleanly. Part 1: the ILP
objective is now v3 wall time via tools/joint_search/wallmodel.py — a
faithful Python port of mainline costmodel.rs (det_greedy_pairs, regime
classification, cache cliffs), with rates read from profiles/calibrate-v2.json
(never hardcoded; thresholds/floors ported with provenance comments).
Pricer validated vs harness --layout model pricing on adc2/ccsd_gristmill:
as-written totals 1.39x/1.04x; clean-assumed (the layout-model reality the
emitter targets) 0.78x/0.83x — recorded; ILP uses clean_assumed.

The Axis-1 FLOP cap row (F-018 architecture) was implemented and then
REMOVED by task decision: capped ccd-nosym was infeasible despite a known
1.016x feasible point (a cf accounting gap on the nosym path; cap row
construction verified OK, cover costs flop-identical across pricings).
Consequence measured: uncapped wall objective drifts flop-heavy on nosym
(ccd 1.381x, ccsd 1.323x baseline FLOPs); sym variants keep flop wins
(mp3 0.656, ccd 0.992, ccsd 0.935, adc2 1.000 — all verified, battery
all-pass at (3,5), budget fine). The cap infeasibility is a known open
gap if the cap is ever wanted back.

Self-check residuals (ILP obj vs emitted wall): mp3 0.008%, ccd 0.6%,
ccsd 8.6%, adc2 12% — smooth lincomb/cluster-unit conversion residuals,
no op-class cliffs (the two structural bugs found en route are fixed:
permute ops are FLOP-free but NOT wall-free (13 ms of uncharged permutes
on ccd); the family combine's flop-2x is the FMA convention, not two ops).
diag_wall.py is the committed diagnostic; JS_DEBUG=1 prints comb accounting.

Part 2: benchmarks on the five verification-passing instances (eom_ccsd
regenerated one-shot under the current solver and re-verified, 6.8e-16).
Headline: real t1 wins on mp3/ccd/ccsd/adc2 (0.62-0.88x); t16 mixed
(ccd/adc2 ~parity); held-out eom_ccsd loses (1.14x/1.30x). See SCOREBOARD
wall section for the numbers and load caveats.

## Held-out evaluation + C-018 exact cancellation (milestone)

Held-out sweep (eval_heldout.py, now folded into run_battery per the
B-008 lesson — measurement only, never tuned): all three verify.

C-018 (exact term-group cancellation): term groups whose identity-folded
net coeff is zero and have no perm members contribute exactly nothing —
dropped before the ILP. Verified numerically: ccsd_lambda has five
canceling quartets (60 of 114 terms), group sums == 0 exactly. Zero
effect on train (no dropping fires there).

Held-out scoreboard (flop ratio / wall-ratio model):
- ccsd_lambda: 0.9288 / 0.6622 (was 1.2970 pre-C-018) — now BEATS
- eom_ccsd:    0.9424 / 1.0632 — flops beat, wall slightly behind
- ccsd_t:      0.4100 / 0.0084 — large win both axes (solve 10.3s at
  54 scalar-output terms with rank-6 tensors — over the 10s train budget
  but out of battery scope; watch if it enters a battery)

B-009 (latent duplicate family-ctx entries) fixed alongside.

## C-020 three-currency lattice: bytes moved + bytes live (2026-12-02)

R3 GAP MEASUREMENT FIRST (r3_gap.py, (a) order-free UB vs (b) emitted
serial peak, (16,64)): our candidates 1.05-1.63x (mp3 1.05, ccd
1.07-1.11, ccsd 1.38-1.63, adc2 1.37) — within the ~2x rule => (a)
suffices for a constraint row over OUR reachable structures.
Gristmill's own DAGs exceed it (ccsd 2.48x) — the UB cannot certify
structures the ILP doesn't produce; (b) remains the post-pass check.

R1+R2 IMPLEMENTATION (proto.py byte_accounting, called from
build_global): per-decision-var bytes-moved (cb), R2 regime-split
traffic time (ct; rank-classed rates vs the L3 knee, re-classified per
solve via ext), in-L3 bytes (cbi), and the R3(a) bytes-live UB
(live_vec + live_const). Traffic of cover choices walks the dp2-optimal
binary tree that emission realizes (emit_binary_tree shares the tree);
the single-atom no-op-vs-permute decision is order-sensitive and needs
the leaf's emitted order (cover_leaf_orders) and, for rests, the
S-frame order keep_term (rest_info) — both pinned by self-check
failures during development.

EXTENDED SELF-CHECK (hard gate, run_battery): traffic_model ==
traffic_candidate(emitted) to the BYTE, live_model == live UB of the
emitted program + resident to the BYTE, and flops_emitted_exact ==
priced exactly (truthmill first-arg convention const = sum of output
sizes subtracted). ALL ZERO on the full battery: 8 train combos,
5 fixtures, 3 held-out (trials/20261202-170445.jsonl).

The gate immediately caught a REAL bug — B-010 (closed, BUGS.md):
family S-adds + standalone plain evals were priced over CANDIDATE
members, not chosen ones (partial family coverage overcounted — this
was also the whole known ccsd 8448-FLOP flop residual), and a
member-less family could harvest the -p_add flop adjustment (row
h <= sum(r) added). Fix shifted adc2's wall-optimum slightly; the
emitted adc2 still ties gristmill exactly (1.0000).

Third-currency numbers on the scoreboard solutions (16,64; bytes moved
/ in-L3 share / live UB): mp3 241.5MB/40%/160.5MB, ccd
586.7MB/66%/265.1MB, ccsd 1313.1MB/69%/462.4MB, adc2
348.5MB/75%/124.2MB.

FALSIFIABLE PREDICTION (c020_traffic.py, lambda sweep {0,1,10,100} x
sizes {(16,64),(32,128),(64,256)}, every candidate oracle-green):
CONFIRMED with nuance. ccsd moves first at lambda=1 at every size
(traffic -0.6%/-1.5%/-0.6% at equal flops; lambda=10: live UB -3%,
flops worse 0.98); adc2 also moves early (-7% traffic at EQUAL flops
at lambda=1, all sizes — a free byte-axis win on the C-014 problem);
mp3/ccd barely move (only same-traffic degenerate restructures until
lambda=10-100). Traffic is NOT invisible at bench sizes — the (16,64)
ccsd/adc2 structures genuinely change, so no "bites at size X" curve
was needed; the regime split (in-L3 share 40-75%) is recorded per run
in the battery.

R3(a) CAP ROW (live_cap param): sound and emission-exact, but BLUNT —
on ccd even 0.99x of the current UB is infeasible (every rep's eval
value counts co-live; the UB is nearly structure-invariant there), on
ccsd it tightens ~5% (462.4 -> 438.9MB feasible, oracle-green) before
infeasibility at 0.90x. Verdict: usable as a coarse safety row; the
fidelity path for peak memory is (c) liveness/interval encoding, which
composes with C-019's level machinery later.

## C-021 monolithic CP-SAT joint model — Phase 1 COMPLETE (2026-12-03/04)

Built the FULL joint problem (structure x scheduling x memory) as ONE
CP-SAT model (mono_cpsat.py): lattice ILP structure rows transcribed
1:1 (identical structure space to the serial ILP), moldable quota
optional intervals with presence = structure booleans, conditional
precedence via OnlyEnforceIf, Cumulative threads (16) + live-bytes
Cumulative with conditional deaths, Axis-1 FLOP cap row (<=1.05x
baseline). Steering per CLASSES.md: decision strategy = structure
booleans first, hint = serial-objective ILP solution + post-pass
makespan.

Defects found by the falsifiability cycle (all measured, all fixed):
single-atom covers need relay ops (precedence chain broke), forward
references need deferred block-dep resolution (yvars not
dependency-sorted), S-sum/final lincombs are CHOICE-LINEAR sizes not
fixed (per-quota size vars), S-sum member count must include identity
riders (B-006), combine must be priced by exact einsum class (not the
GEMM-rate formula — reduce-class combines), final lincomb's cluster
permutes must gate it (wperm deps), negative w-cluster coefficients
must not be clamped by max(1,...), lincomb output-write share is
inside per-arg cost (no size_const). Consistency verdicts after fixes:
monolith makespan == post-pass CP-SAT of its own emitted DAG within
0.05% on mp3/ccd/adc2 (ratio 0.9995-1.0000).

**B-011 found and fixed** (a REAL production-emitter bug, latent
because the serial objective never picks the structure class):
family S-sum member coefficients omitted the whole-term orbit sign
ratio (tsigns[t]*tsigns[rep]). Measured: mp3's group [1,2,3,4]
identity members emitted -1/4 where canonical truth is +1/4
(canonical-frame rest comparison, diff ~1e-16). The fix
(coeff_t * s_orbit * s_rest) keeps the whole battery green AND makes
the pinned structures verify (trials/20261203-180747.jsonl,
trials/20261203-173923.jsonl).

GATES (all with oracle-verified structures and flop cap respected):
- G1 mp3: ramp FEASIBLE 0.031560 == known joint-optimal 0.031572
  (ratio 0.9996, bound 0.024 after 900s — proof open); frontier
  OPTIMAL 0.024946 == reference 0.02496 exactly.
- G2 ccd: ramp OPTIMAL 0.060960 == post-pass reference 0.060959
  (ratio 1.0000); frontier OPTIMAL 0.046835 == reference 0.046834.
- adc2: ramp OPTIMAL 0.013039, frontier OPTIMAL 0.010650 (ratio
  1.0000 both, after the lincomb/cluster fixes).
- ccsd: FEASIBLE 0.058-0.064 ramp / 0.055 frontier in 600s (flops
  0.97-1.01 within cap); exactness unproven at that scale (bounds
  0.04-0.05) — strong incumbents, the tractability question open.

## C-021 Phase 2: biclique mask hierarchy (2026-12-04)

Universe built + validated (biclique_gen.py — faithful port of the
reference kernel's structure: GraphKey-grouped term-bipartition graphs
(nodes = canonical subterm sigs, edges carry source terms), maximal
biclique enumeration BK-within-groups (never raw-graph), rank-one
signed-coefficient filtering (alpha_L x beta_R decomposition with
whole-term orbit signs folded in). MEASURED: rectangular bicliques
(|left|>=2 AND |right|>=2) exist ONLY on ccsd (5-6 across the outputs)
— ZERO on mp3/ccd/adc2. The 1xk family shapes are everywhere; the
rectangular class is ccsd-specific on this corpus.

Integration into the monolith: activation bits + per-side mask bits,
support-containment (activation => all ancestor masks, |m| >= 2
sharing threshold), per-term factor-disjointness via the coverage row
(sum z + sum r + sum biclique-edges == 1 per term), formation linkage
(masked side sigs must be formed), side-sum lincomb ops (per-biclique
synthetic S-frame namespaces), combines, final-lincomb args, and a
splice-based emission that inserts biclique ops at each pod's final
lincomb with index renumbering.

STATUS: emission works for MANY structures — a deterministic
workers=1 ccsd solve verifies oracle TRUE at 4.6e-16. But SOME
multi-biclique structures (multiple active bicliques per pod, or
specific multi-pod configurations) produce forward references in
orbit-permute args — a residual renumbering bug in the splice
(mechanism narrowed to the double-remap of emit_global's C-016 orbit
permutes: arg values coinciding with shifted old indices get remapped
twice; the done_refs once-per-arg tracking was added and helps but
does not cover the inserted-block boundary cases). Non-deterministic
CP-SAT structure selection made isolated reproduction expensive; the
failures are structure-class-specific, not random. Next-session fix:
replace splice-after-the-fact with inline per-pod emission (emit the
biclique ops at build time inside emit_global's pod loop) — the
splice approach was the wrong call and its renumbering is the bug's
whole source.

## C-019 direction execution: LBBD (Hooker value cuts) + SDC/TU skeleton (2026-12-02)

Priority (1) LOGIC-BASED BENDERS with magnitude-carrying cuts —
hooker_benders.py; master = lattice ILP (HiGHS) with an eta var in two
modes (surrogate: eta = sum D_l, upper-bound ordering; floor: eta >=
W1(x)/16, valid global lower bound since thread-work >= t1 per op for
our curves), subproblem = CP-SAT true makespan of the emitted DAG
each round (oracle-checked), cuts eta >= M_k - (M_k - LB)*b_k(x),
b_k = Hamming distance over base vars, LB = W*/16.

MEASURED VERDICT: NO-GO for pointwise-value-cut LBBD as realizable with
HiGHS + OR-Tools. Mechanism, quantified: (i) OR-Tools CP-SAT exposes
NO inference dual via the Python API, so only pointwise cuts exist —
the literal Hooker "strongest bound inferable from the constraint set"
is not accessible; (ii) the structure space is SYMMETRY-PLATEAUED:
mp3 has >= 7 serial-optimal structures ALL evaluating to true makespan
0.03157 (floor master, 6 rounds, all eta = W*/16 = 0.01116, cut-proof
movement confirmed by a flops change at round 4); surrogate master:
6 rounds at eta 0.03156 / true 0.03157; ccd: 6 rounds at eta 0.07980 /
true 0.06096 (round 3 flops differ). Pointwise cuts cannot break
plateaus regardless of LB strength. Best structure found anywhere:
the serial-objective structure (no improvement in 12 master rounds).
Open refinement recorded (not built): a sig-set-level decomposition
(master fixes formed-sig SETS, subproblem re-optimizes covers+schedule
per sig-set) would give class-covering cuts; plateau evidence (mp3
round 4: different flops, same makespan) suggests plateaus extend
beyond sig-sets — expected value low.

Priority (2) SDC/TU skeleton (sdc_test.py) — measured answers:
- S0 pure timing (fixed quotas, precedence): TU, LP = longest path,
  trivially exact (sanity: matches CP bounds).
- S1 skeleton + moldable quota selectors + level work/demand rows,
  fixed DAG: LP relaxation NEAR-INTEGRAL — gaps mp3 7.3%/0.0%, ccd
  0.1%/13.5%, adc2 12.9%/6.8% (ramp/frontier). The timing+quota layer
  is LP-quality where feasible.
- BUT the concurrent-demand row is INFEASIBLE at ccsd density (a level
  with >16 co-present ops cannot co-fit at quota >= 1; cumulative
  sequential reuse is irreplaceable there). Recorded: the sound
  demand-knapsack is not viable at scale, period.
- JOINT model LP relaxation (relax=True in solve_global_bsp): gaps mp3
  615%/790%, ccd 17%/29%, adc2 14%/2.4% — the LP collapses on
  STRUCTURE vars (fractional sharing shares everything), not on
  timing. Clean separation: the non-TU hardness is the structure
  layer, not the timing skeleton.
Conclusion: the SDC skeleton exists but is marginal for the JOINT
problem — precedence timing was never the hard part; resources need
cumulative machinery (anti-TU), and structure binaries dominate the
relaxation. Do not climb further encoding-refinement ladders on this
axis; the gating deficits are plateau search (LBBD) and surrogate
fidelity (Stage C), not timing linearization.

## C-019 Stage C: BSP joint encoding in the ILP (2026-12-01)

Implementation (proto.py): solve_global refactored into build_global +
finish_solve (shared by the serial and BSP solves — battery confirms
identical serial numbers, trials/20261201-174820.jsonl); new
solve_global_bsp / solve_problem_bsp. Same decision variables as the
serial ILP; per-choice quota copies ({1,2,4,8,12,16}) with
duration(op,q) build-time constants from the Stage A curves. Static
levels: per-cover-choice level = 1 + max depth over the cover's own
blocks (sound, choice-independent). Multi-atom covers are expanded
into their dp2-optimal BINARY-TREE steps with intra-tree stage levels
— emission realizes binary trees, and modeling a cover as one op of
total-tree duration was the first falsifiability failure (measured 46%
gap on ccd before the fix). Rows: D_l >= duration per op; D_l >=
thread-work/P per level; concurrent-demand knapsack (sum quota <= 16
per level — the soundness row; without it the linear work bound
admitted 19-thread mixes at cap 16, verified on mp3);
permute-presence indicators (p >= chosen - sum cluster w); final
lincomb duration = sum of present-contrib add-units at the lincomb
class k*; optional Axis-1 FLOP cap row cf <= cap (user decision (a)).
Objective = sum_l D_l. Post-pass reference: sched_cpsat.solve_bsp
(exact BSP-optimal on a fixed DAG) and the unrestricted CP-SAT.

VERDICTS (surrogate = ILP objective vs true makespan of its own
emitted DAG, CP-SAT post-pass; every emitted structure oracle-verified
truthmill+oracle@(3,5); cap 1.05x feasible (status 0) on all four —
the known-feasible-point check the user decision demanded):

| problem/curve | surrogate | true (CP-SAT / BSP) | gap |
|---|---|---|---|
| mp3 ramp     | 0.03156 | 0.03157 / 0.03157 | EXACT (0.03%) |
| mp3 frontier | 0.02494 | 0.02496 / 0.02496 | EXACT (0.03%) |
| adc2 ramp    | 0.01547 | 0.01314 / 0.01373 | 13-18% |
| adc2 frontier| 0.01124 | 0.01065 / 0.01095 | 3-6% |
| ccd ramp     | 0.07980 | 0.06096 / 0.06402 | 24-31% |
| ccd frontier | 0.06590 | 0.04683 / 0.05498 | 20-29% |
| ccsd ramp    | 0.25589 | 0.09595 / 0.10998 | 133-167% |
| ccsd frontier| 0.18718 | 0.09200 / 0.12684 | 48-103% |

Encoding-correctness test (design falsifiability): PASS at mp3 scale
(exact); adc2 close; ccd sound-but-lossy (20-31%); ccsd fails as a
predictor (40-167%), exactly the regime the design predicted ("exact
solvability expected only at mp3/ccd scale"). Root causes, all
measured: (1) the discrete-quota concurrent-demand knapsack forbids
the sequential thread reuse that cumulative packing allows (dominant
at dense levels — a big GEMM capped at q8 by co-resident q1 ops where
CP-SAT interleaves); (2) upper-bound levels for indicator/S/combine/
final ops; (3) the tree-step expansion above (fixed mid-stage).

STRUCTURE DECISIONS: on mp3/ccd/adc2 the joint objective produces the
same structure family as the serial objective (true makespans equal
the serial-objective DAGs': e.g. ccd true 0.0610/0.0468 ramp/frontier,
mmp3 0.0316/0.0250), oracle-verified, flops within cap (mp3 0.657,
ccd 0.992, adc2 1.000). ccsd MISRANKS: the joint objective's flops
0.9973/1.0044 (within cap but above the serial 0.9348) and its true
makespan 0.0960/0.0920 is WORSE than the serial structure's
0.0855/0.0680 — the lossy surrogate is not structure-uniform at ccsd
scale, so it can pick worse structures under the true metric. This is
the motivation for the scaling path.

BENDERS DEMO (bsp_benders.py — master = BSP-ILP, subproblem = CP-SAT
true makespan, no-good cuts): no-good cuts are INSUFFICIENT — the
master returns equivalent-cost symmetric alternatives (ccd rounds 1-3
return identical surrogate+true; mp3 round 1 found a different
structure with same true makespan). Proper logic-based Benders needs
VALUE cuts from the subproblem bound, not no-goods. Measured, recorded
as the remedy requirement.

## C-019 Stage B: CP-SAT RCPSP over fixed emitted DAGs (2026-12-01)

Tool: sched_cpsat.py (OR-Tools CP-SAT, pinned ortools==9.15.6755, branch
venv only). Model: moldable per-op quotas via optional fixed-size
intervals sharing one start var (duration(i,q) a build-time constant
from the Stage A curves); AddCumulative for threads (cap 16) and live
bytes (value held [producer-end, last-consumer-end]); precedence via
end<=start; objective min makespan. Sanity checks S1 (forced q=16, cap
16 => serial-16 exactly) and S3 (forced q=1, cap 1 => serial-1) pass on
all 16 combos; S2 (LB <= M <= Stage-A greedy) holds except where the
solver is time-limited (then reported as FEASIBLE with bound).

Results (memcap=serial; ccsd rows are memcap=none because the capped
solve produced no incumbent in 60 s — recorded limitation; peaks
post-checked). Overlap win = serial-16 / CP-SAT makespan:

| cand/curve      | M (s)  | bound | win  | status    |
|---|---|---|---|---|
| mp3 ours   ramp/frontier | 0.0316/0.0250 | =M | 1.040/1.315 | OPTIMAL |
| mp3 grist  ramp/frontier | 0.0359/0.0291 | =M | 1.098/1.356 | OPTIMAL |
| ccd ours   ramp/frontier | 0.0615/0.0468 | =M | 1.218/1.598 | OPTIMAL |
| ccd grist  ramp/frontier | 0.0620/0.0437 | =M | 1.319/1.871 | OPTIMAL |
| ccsd ours  ramp/frontier | 0.0855/0.0680 | .0824/=M | 1.480/1.860 | FEAS/OPT |
| ccsd grist ramp/frontier | 0.0773/0.0573 | .0507/.0484 | 1.773/2.391 | FEAS/FEAS |
| adc2 ours  ramp/frontier | 0.0131/0.0106 | =M | 1.275/1.572 | OPTIMAL |
| adc2 grist ramp/frontier | 0.0130/0.0107 | =M | 1.285/1.573 | OPTIMAL |

GATE VERDICT: GO. Even under the pessimistic ramp curve, predicted
overlap wins are ccd 21.8%, ccsd 48.0%, adc2 27.5% — at/above the ~30%
"Stage C justified" threshold on 3 of 4 problems (mp3: 4-32%, its DAG
is 100% contraction-class, narrow). The Stage-B-conditional objective
amendment (makespan-at-16 objective + Axis-1 FLOP cap <=1.05x row) is
therefore ACTIVATED per user decision (a).

COMPARATIVE FINDING (trap 1 materialized): under scheduled makespan,
gristmill's ccd and ccsd DAGs BEAT ours (ccd 0.0437 vs 0.0468 frontier;
ccsd 0.0573 vs 0.0680; ramp likewise) despite our lower serial wall —
our extra sharing narrows the DAG (sharing serializes consumers). mp3
stays ours; adc2 ties. So a joint structure x scheduling objective
would sometimes choose LESS sharing than the serial-sum objective picks
— exactly the Stage C research question.

Measured-vs-predicted (honesty check): predicted serial-16 vs measured
t16 medians (trials/20261105-131316-wallbench, load 3.8->7.0 caveat):
mp3 32.8/46.25ms, ccd 74.9/153.6, ccsd 126.5/300.9, adc2 16.7/79.2 —
the clean_assumed model under-prices absolutes by 1.4-4.7x (layout +
dispatch + load); verdicts above are model-internal (same pricer both
sides). Model ours/grist serial-16 ratios 0.83/0.92/0.92/1.00 vs
measured 0.82/1.06/0.85/1.02 — same regime, mixed order.

Trap-3 decomposition (fusible vs overlappable, shares of serial-16
wall): mp3 ~100% contraction (nothing fusible); ccd ours 61%
contraction + 31% lincomb-final + 8% permute; ccsd ours 45%
contraction + 43% lincomb + 11% permute; adc2 85% fusible (37% final
+ 37% intermediate lincomb + 10% permute), 15% contraction. FUSION
rival readout: on adc2 (the t16-losing problem) 85% of the idle-thread
wall is fusible into epilogues/layouts with NO executor cost — fusion
is the stronger adc2 lever; on ccd/ccsd ~40-55% fusible, the rest
needs overlap. Stage C joint encoding must cover both.

Memory: uncapped optimal schedules peak at 16-208 MB intermediates
(vs serial 8-200 MB, +0-30%), resident inputs dominate (48-136 MB);
not binding at (16,64). The capped solve is solver-expensive at ccsd
scale (no incumbent in 60 s at 115 ops with variable-size memory
intervals) — recorded as a scaling limitation; the rows stay in the
model for realistic-size use.

Stage A correction note: the frontier curve was redefined t1/min(k,s)
(was ceil(s)) so both curves anchor exactly at t1/t16; Stage A headline
numbers are unchanged to reported precision.

## C-019 Stage A: per-op time_i(k) curves + realistic makespan bounds (2026-12-01)

diag_parallel.py extended: each op priced with wallmodel at t=1 and t=16
rates (clean_assumed), giving per-op 16-thread speedups s_i (GEMM-class
5.7-8.5x; slow-GEMM 8.5x; lincomb/permute/mul 0.5-2.7x; reductions ~1.0x
thread-flat). Two time_i(k) curves bracket the unknown intermediate
scaling (calibration has only t1/t16 records): ramp (linear throughput
to s at k=16) and frontier (perfect scaling to ceil(s), flat after). A
greedy moldable list scheduler (two allocation policies: equal-split
water-filling vs CP-protective cpfill) gives achievable makespans; LB(16)
= max(CP_best, W1/16) per curve. Headline metric: overlap win =
serial-16 wall / makespan (serial-16 = today's status quo, ops run
serially with internal 16 threads).

Overlap-win numbers at (16,64) [LB ramp/frontier ceiling; greedy bracket
over 4 curve/policy combos; weak = share of serial-16 wall in ops with
s<=3 (lincomb/permute/mul tail)]:

| candidate | LB ceiling | greedy realized | weak share |
|---|---|---|---|
| mp3 ours      | 1.32/1.39 | 0.61-1.39 | 6.3%  |
| mp3 gristmill | 1.36/1.50 | 0.67-1.50 | 11.9% |
| ccd ours      | 1.60/1.73 | 0.60-1.09 | 39.9% |
| ccd gristmill | 1.87/2.02 | 0.67-0.99 | 44.6% |
| ccsd ours     | 1.86/2.03 | 0.68-1.47 | 56.9% |
| ccsd gristmill| 2.83/3.07 | 0.86-1.14 | 57.4% |
| adc2 ours     | 1.59/1.76 | 1.04-1.50 | 88.9% |
| adc2 gristmill| 1.59/1.76 | 0.99-1.64 | 88.7% |

Findings:
1. The idle-thread tail is real and BIG at t16: weak-scaling ops are a
   minority of t1 wall (ccd 22.6%, ccsd ~36%, adc2 69.8%) but their
   share grows at 16 threads (39.9/56.9/88.9%) — they are what the
   machine spends t16 time on. adc2's t16 wall loss is lincomb-
   dominated (lincomb = 70% of adc2's t1 wall). Mechanism of the seed
   confirmed.
2. Trap (2) confirmed numerically: naive equal-split overlap LOSES vs
   serial-16 (ramp/equal 0.60-0.70 on mp3/ccd/ccsd) — diluting a
   saturating GEMM's quota lengthens the critical path. CP-protective
   cpfill is >=~1.0 everywhere (mp3 ramp/cpfill 0.98 is the only
   exception).
3. Outcomes are CURVE-DOMINATED: cpfill overlap wins are adc2 1.04
   (ramp) vs 1.50 (frontier); ccd 1.02 vs 1.09; mp3 0.98 vs 1.03. With
   only t1/t16 calibration records the time_i(k) shape is unresolved —
   Stage B needs calibration at intermediate thread counts (4, 8) before
   its measured-vs-predicted numbers can be trusted (a mainline-owned
   timing action; flagged).
4. Greedy realizes only part of the LB ceiling (ccsd gristmill: LB
   3.07, greedy best 1.14) — the gap is the proper-scheduler question
   Stage B's CP-SAT answers.
5. adc2 SIDEBAR (C-014): ours vs gristmill DAGs are width-identical
   (W/CP 4.96 both, near-identical class decomposition); makespan
   comparisons are mixed within ~9% (equal policies favor gristmill
   1.64/1.20 vs 1.49/1.18; cpfill favors ours 1.50/1.04 vs 1.40/0.99).
   NEGATIVE: the makespan metric does NOT break the adc2 FLOP tie.
6. Peak memory under the parallel schedule stays non-binding at (16,64)
   (+0-18% vs serial peak; worst: gristmill ccsd 266->312 MB).

Stage A complete. Stage B (CP-SAT RCPSP over fixed emitted DAGs) is
unblocked by the user decision in CLASSES.md (OR-Tools approved, pinned
venv), but its go/no-go readout requires the intermediate-thread
calibration flagged in finding 3.

## MPn ring-diagram scaling sweep (2026-11-09)

New generator: gen_mpn.py — order-n ring diagrams (n antisymmetric rank-4
tensors in a cycle; 3 outputs: V^n, T.V^{n-1}, T2.V^{n-2}), the MPn ring
family. Systematic growth axes: factors/term = n (subset axis 2^n),
intermediate rank ~ 2(m+1) per m-chain (canon renaming groups (m+1)!^2).

Result (60 s/instance budget, guarded): n=2..5 solve to ILP optimality
(status 0) in 0.01/0.03/0.14/1.47 s with tiny ILPs (<=448 vars).
n=6 TIMES OUT — a cliff, not a slope.

Mechanism (pinned): canon_full on the full ring term costs (n!)^2 renaming
combos: measured 0.10 s/call at n=5, 4.3 s/call at n=6, and build_universe
makes O(2^n) such calls. SECOND failure mode (found the hard way, OOM on a
14 GB box): canon_full materializes per_group = list(permutations(...)) —
an n! tuple list is ~GB-transient at n>=8. The sweep now runs each instance
under RLIMIT_AS=3 GB and records OOM/TIMEOUT gracefully.

Conclusion: the factorial canon is THE scaling wall on the MPn axis —
before the ILP (tiny), before the DP. Next lever: lazy+pruned canon
(color refinement / lexicographic branch-and-bound; never materialize
permutation lists).

## CCSDT derived via drudge + solved + verified (2026-11-09)

gen_cc.py derives CC residual equations with drudge (dummy_spark shim, no
JVM): BCH of the normal-ordered particle-hole Hamiltonian with T=T1..Tm,
residual = coefficient of the excitation sector (k x (CR over V) + k x
(AN over O) — the electron-level char convention; the qp-flip reading of
the op parser was a red herring that cost a debugging round).

Validation (the decisive step): m=2 reproduces the corpus ccsd.json
EXACTLY — singles 14/14 sigs, doubles identical 31-sig set (corpus keeps
permutation partners unmerged: 63 terms = multiplicities 1/2/4 over the
same 31 sigs), energy = corpus 3 + HF reference (convention extra).

CCSDT (m=3): 108 terms (energy 5, singles 15, doubles 37, triples 47 —
textbook content: u.t3, u.t2.t3, f.t3, u.t2.t2, ...). Derivation ~3.5 min
serial. ILP: U=206, 2704 vars, build 5.8s, status 0 — UNDER the 10s
budget, no canon wall (canon groups stay small; why ccsd_t takes 13s with
fewer terms is now an open anomaly — its intermediates must have bigger
free-label groups). Verified: oracle (3,5) worst rel 6.5e-16.

vs gristmill (same-equation baseline, 2.9s optimize): leading FLOPs
gristmill 14*O^5 V^3 + 8*O^4 V^4 + 2*O^3 V^5 vs ILP
12*O^5 V^3 + 8*O^4 V^4 + 2*O^3 V^5 — strict win on the leading
coefficient; ratio 0.9805 at (O=1000, V=5000). Gristmill candidate also
verified.

Fixture: fixtures/ccsdt_derived.json. Baseline tooling note: the
gristmill exporter needed Pow-expansion (drudge canon collapses repeated
factors to powers) — patched in /tmp/gristmill_baseline_timed5.py (TMP,
recreate on machine change).

## CCSDTQ (2026-11-09)

gen_cc.py m=4: 190 terms (energy 5, singles 15, doubles 38, triples 53,
quadruples 74 — textbook content incl. u.t3.t3). Derivation ~18 min
serial (BCH orders 117/295/284/100 terms).

ILP: EXACT optimum (status 0), U=356, 5513 vars — but 403 s build
(7523 canon_full calls; the rank-8 canon wall is now the whole cost;
ILP solve itself is instant). Verified at oracle (3,5) — which itself
takes ~17 min per candidate (dense rank-8 evaluation; gristmill's
candidate same). Ratio 0.9825 at (1000,5000): gristmill
16*O^6V^4+10*O^5V^5+2*O^4V^6 vs ILP 14*O^6V^4+... — same pattern as
CCSDT: exactly 2 units off the leading O^{k+2}V^k coefficient.

State of the ladder: CCSDT 6s (fine), CCSDTQ 403s (canon-bound). The
canon rewrite (lazy/pruned enumeration) is the gate to CCSDTQ being
practical and to MPn n>=6 at all.

## Real MP4 via perturbative CC expansion (2026-11-10)

gen_mp.py: real MPn energies by order-expanding the CC residual equations
(gen_cc.py drudge pipeline, m=4) — t_s^(k) = d_s . (order-k residual terms),
pure-Python recursion on a neutral IR; denominators d_s declared as tensors
(corpus mp3 convention: v=0 antisym, d2=1 within-half-symmetric).
Validation: derived MP3 == corpus mp3 numerically to 1e-15 (on tensors
with the physical half-exchange symmetry; a per-amplitude normalization
(1/(k!)^2 vs none) and orientation conventions were isolated and fixed —
splice must substitute last-factor-first).

MP4 energy: 21 terms, maxfac 7. Result: gristmill 11*O^4V^3 + 9*O^3V^4
(233.6 s optimize) vs ILP 7*O^4V^3 + 5*O^3V^4 (293 s) — ratio 0.5714 at
(1000,5000), the largest derived-problem margin. CAVEAT: the ILP number
is a HiGHS INCUMBENT (125,795 vars; status 1, mip_gap 0.49; bad_alloc
past 3 GB at longer limits) — verified-valid, optimality unproven.

MP5 paused by task decision: 162 terms / maxfac 9 — the ILP BUILD did not
finish in >60 min (cover enumeration is the bomb there, not canon).

Verification-cost finding (matters for all large generated problems):
truthmill::verify = expand-then-canonicalize; canon enumerates the
PRODUCT of per-factor symmetry-group orbits per term, so declared group
sizes multiply (v with half-exchange added = order 8; d3 S3xS3 = 36) —
MP4 verify hung until symmetries were reduced (v: antisym pair; d*:
swap-only). Under-declaring is sound (verification unaffected) but costs
sharing. The oracle separately brute-force-evaluates each reference term
over all its labels — slow for 7-factor chains (4 min at (2,3)).

## C-019 seeded: joint structure×scheduling (2026-11-10, user discussion)

Direction seeded by user discussion; full entry in CLASSES.md (Open).
New tool: diag_parallel.py — pure-JSON DAG analysis (guard-safe, no
timing): serial work W, critical path CP, Brent(P) bound, width profile,
peak memory serial vs parallel list schedule. First numbers at (16,64):
Brent(16) ceilings mp3 1.31×, ccd 1.92×, ccsd 2.32×, adc2 4.96×; parallel
peak memory only 3–10% above serial (inputs dominate; memory binds at
realistic sizes, not on the bench corpus). Overlap headroom concentrates
where the t16 wall losses are (adc2, ccd) — consistent with the idle-
threads-in-small-ops mechanism. Key structural insight for the joint
encoding: schedule the ILP CHOICE variables (y/z/r/h × level × quota) —
a choice fixes its label set, so duration(choice, quota) is a build-time
constant and the objective stays linear (C_max = Σ D_level). Next session
starts at Stage A (per-op time_i(k) from calibration rates).

## C-022 position-encoded peak memory (2026-12-04)

PHASE 1 (peakpos.py — fixed emitted DAG, order free; HiGHS):
position binaries s_{i,l} with topological windows [lo,hi] (longest
pred/succ chains), assignment rows, precedence p_j >= p_i+1, exact
3-inequality liveness over partial sums (born/nd expressions, no aux
vars, no big-M), per-position peak rows, min-peak objective or cap
probes. GATES: pinned to the emitted order the ILP reproduces
diag_parallel's serial peak BYTE-EXACT on all 12 battery+baseline
DAGs (trial 20261204-144210). Min-peak over orders: OPTIMAL at
n<=29 — emitted orders are within 0.3% of optimal everywhere solved
(mp3/ccd/adc2, ours and gristmill); ccd-gristmill certified
min > 0.99 x emit via a fast INFEASIBLE cap probe (0.5s). HiGHS
free-order cliff: no incumbent in 120s at n>=31 (root LP degenerate,
3M nonzeros). Readout: at bench scale ORDER is not the peak lever;
the R3(a) overestimate (1.04-1.96x) is order-free-UB slack, NOT
recoverable by reordering.

PHASE 2 (jointpos.py — JOINT structure x position in the lattice
ILP): item-level positions (per-VALUE-BIRTH items, not per cover
choice — the per-choice encoding exploded quadratically: mp3 OOM).
Cover trees atomic within their item's position; choice-dependent
internal transient EXACT via tw = s_{i,t} * sum_u q_u tr_u
linearization (3 rows, exact since coverage gives sum q_u <= 1).
No-op single-atom cover ALIASING exact (consumers routed to the leaf
value with the choice var ANDed into conditions). Sound windows
(item-DAG min-depth lo, potential-successor revmin hi) + L cap = 2x
the reference structure's present-item count (documented scoping
restriction; the serial-optimal structure always feasible).
Defects found by the falsifiability cycle (all fixed, all measured):
bytes-times-8-per-label (2^64 coefficients -> false infeasible),
cond-target K misderivation for mutually-exclusive positive terms,
precedence rhs off-by-L (over-deactivation -> forward refs in the
reordered program, caught by harness InvalidValueReference),
presence==cond double-deactivation, byte scaling to MB for HiGHS
numerics, unit-direct transient double count.
GATES (hard self-check: emit in position order via emit_global
unit_log + renumber; harness verify; flops/traffic/live deltas == 0;
peak_eval == unit-granular direct peak of the emitted program):
  mp3 sym: OPTIMAL 35s (L=10), wall == W_ref exactly, peak
    eval==direct==model = 159,383,568 B (152.0MB), oracle 0.0.
  ccd sym: OPTIMAL 82s (L=44), wall == W_ref exactly, peak
    268,468,224 B (256.03MB) — equals the emitted-order peak (no
    free win at equal wall; consistent with phase 1).
  ccsd sym: build 11.3s (232k vars / 528k rows) but the SOLVE
    exceeds the 14GB box (twice, measured) — resource boundary
    recorded; remedies noted (row-lean variants, window tightening,
    decomposition) not pursued.
FINDING (the currency verdict at (16,64)): peak is resident-dominated
(mp3 136/152MB, ccd 142/256MB) and the serial-optimal structure's
peak is already at/near the joint optimum — the position layer buys
nothing on the bench corpus, but peak is now a NATIVE currency
(exact, position-encoded, emission-realizable, self-checked) for
realistic sizes where intermediates dominate.

## C-023 unified biclique additive layer — LANDED, default (2026-12-04)

The family machinery (sum_group_candidates + h/r/s/w) is REPLACED by
the biclique mask encoding as the lattice ILP's additive layer
(JS_ADDITIVE=family keeps the old path for regression comparison;
solve_problem default flipped after the all-green parity battery).

GENERATION (biclique_gen.py, per output pod, unconditional):
GraphKey-grouped term-bipartition graphs; maximal bicliques by
closure enumeration over the SMALLER side (the old left-closure DFS
hung on ccsd_lambda's 40-node-left graph — measured). Rank-one filter
over sign-exact per-edge weights w(li,ri,t) = c_eff(t)·s_L·s_R (the
old coeff·st[t] folding was wrong in general). GraphKey v3 = (sorted
role multiset per side, role-level contracted pairing) — MEASURED
necessity: v0 (domain patterns) mixed incompatible frames (axes
misassigned across terms, ccd); v1 (ordered role tuples) split
family-compatible rests apart (ccd family over reps {2,6} lost,
+0.8% ccd regression); v3 recovers all family structures (per-pod
coverage of every battery-optimal family verified) AND adds the
rectangular/left-sum class. Nodes split by (sig, canonical-order role
vector); a sig with two role assignments becomes two nodes.

SELECTION (lattice ILP): activation bit va + per-side masks ml/mr +
edge vars e = va∧ml∧mr (FORCED both ways — the combine physically
computes the whole selected rectangle; coverage rows count e) +
per-orbit-class use bits u (Σ_K u ≤ 1 per biclique — the C-016 ride
is sound within one class; class-splitting subsumes the family's
signature split) + q-side indicators ([Σm ≥ 2] per side) for exact
skip-fold pricing. Side sigs not already candidates join the
formation universe (1-factor sigs with side-internal labels become
reduce formations). Term-orbit signs fold into edge weights (c_eff);
identity members ride free; non-identity members ride the combine
output via the class's orbit signature (always consistent within a
class — the B-006 standalone plain evals are GONE from this path).

EMISSION: inline per pod in emit_global (sol["bc"] descriptors) — NO
splice. Per-arg input labels absorb per-node axis orders (truthmill
args are positional — read in expand.rs). 1-node sides skip-fold into
the combine's coeff. Defects caught by the falsifiability cycle (all
measured, all fixed): mask-index dict-comprehension aliasing (ml/mri
all mapped to one var), q-row sign error, syn-label clobber on crossed
pairings (ccsd_lambda combine degenerated to ~0), comb_dom built
frame-position-wise while gin is axis_fp-permuted (ValueInterface-
Mismatch), edge_rens keyed per-graph-id colliding across graphs.

PRICING PARITY GATE (the entry's hard gate): full battery, all
self-checks EXACT (flops/traffic/live deltas 0.0 everywhere, train +
fixtures + held-out), oracle green: trials/20261204-191450 (env
JS_ADDITIVE=biclique) and trials/20261204-200235 (default flip).
mp3 0.6564 | ccd 0.9919 | ccsd 0.9348 | adc2 1.000000 — train
scoreboard REPRODUCED EXACTLY. Nosym: ccsd 1.3191 (family: 1.3226,
better). Held-out: lambda 0.9288 (parity), eom 0.9418 (family 0.9440,
better), ccsd_t 0.4100 (parity). Wall (model): ccsd 0.9198 (family
0.9332 — the biclique structure is wall-BETTER at equal flops), eom
1.0345 (1.0554, better).

VALIDATION METRIC (the entry's question): rectangles DO activate —
the ccsd wall optimum uses 4 multi-left/masked-rectangular bicliques
(2x1 left-sums — the family-impossible shape). In pure cost space
(flop objective, oracle-verified emission): ccsd 0.93199 with 6
multi-left activations vs 0.9348 — the rectangular/left-sum class
buys ~0.3% on ccsd; zero on mp3/ccd/adc2 (no rectangles exist there —
universe measurement stands).

C-021 PHASE 2 (mono) FIXED alongside: the splice bug is gone by
construction (inline emission), and the real mono-side defect was
found by the deterministic repro (workers=1, seed 0,
MONO_MIN_BICLIQUES=2): biclique edge term indices were pod-LOCAL but
the coverage rows are GLOBAL — reps double-covered (oracle False,
flops ratio 103 pre-fix because the cap row missed the biclique
flops... post-fix: oracle True, flops within cap). ccsd mono ramp
with 3 active bicliques verifies.

## C-024 unified e-graph proof-of-concept — GATES PASSED (2026-12-07)

egraph.py (new parallel module; proto.py untouched — C-023 session).
The unified design from the 2026-12-04 discussion implemented
end-to-end: ONE recursive build (bipartition -> intern by canonical-sig
fingerprint -> GraphKey-grouped BK bicliques -> realize as side-sum
e-classes + combine -> recurse into side-sum expressions, per parent
side, depth cap 2) + ILP extraction (HiGHS; x per class, y per binary
e-node, biclique mask machinery on both layers; C1-C4) + direct
emission (the extracted subgraph IS the program — no cover/DP layer,
no splice).

Design notes that mattered:
- Extraction over binary e-nodes REPLACES proto's cover+dp2 pricing:
  every internal tree node is an interned e-class, so internal-node
  sharing across terms is in the space (a strict superset of the
  cover space); per-step wall prices carry the dispatch floor, so the
  model is slightly CLOSER to the emitted truth than proto's
  dp_tree_wall sums (G1 mapped-wall sits 2.9e-5 above proto's
  objective on ccsd — the floors).
- Layer-2 recursion is PER PARENT SIDE (a combine mixing two parents'
  nodes is unattributable under joint selection; the kernel's global
  B2 is sound only because rewriting is sequential). Routed nodes
  relax formation linkage (x >= m - e2) — a routed node's VALUE is
  never formed (the B2 reads its halves).
- Sign discipline: class values are canonical forms; every binary
  e-node folds its children's instance signs (s_A*s_B) into its step
  coeff; term values come out TRUE (no block-sign folding at the
  final lincomb — unlike proto's emitter). Oracle green everywhere on
  first landing after the pricing fixes.

Gates (details in CLASSES.md C-024):
- G1: proto's solutions map into the e-graph var space on all four
  train problems; all rows satisfied; mapped flops == proto's exactly;
  mapped structures re-emit oracle-clean.
- G2 (trials/20261207-161619): battery all-green, self-check deltas
  == 0 everywhere (flops/traffic/live). Train sym: mp3 0.6564 |
  ccd 0.9919 | ccsd 0.9308 (beats C-023's 0.9348) | adc2 1.000009
  (bit-identical to C-023's adc2 solution: same wall, same flops,
  same clusters). Held-out: lambda 0.9641 (C-023 0.9288 — regression,
  noted), eom 0.9362 (better), ccsd_t 0.4100 (parity; 10.1s total —
  budget watch item for that problem stands).
- G3 (ccsd flop objective): 0.92697 with 1 true 3x2 rectangle + 6
  multi-left + 3 layer-2 combines active. Ablations: depth-1 0.93201
  (== C-023 0.93199 parity) => the LAYER-2 RECURSION buys 107M flops
  (first measured evidence the recursion pays); stars-only 1.0128 =>
  the left-sum/rectangle class is worth 1.84G on ccsd (load-bearing).

Regression proof: microtests pass; the standard battery
(trials/20261207-161818) is all-green and bit-identical to the
pre-C-024 numbers (egraph.py is additive-only).

VERDICT (recorded per the entry): the unified e-graph is proven
implementable and equals-or-beats the piecewise lattice ILP on every
train problem with exact self-checks; REPLACEMENT of proto.py's
build_universe + additive layer by egraph.py is the recorded
follow-up, deferred until the C-023 session releases proto.py (the
held-out lambda regression, -3.5pt vs C-023, should be understood
before the flip — likely a space-shape difference worth one bisect).

## C-024 follow-up: the alias class (G1-on-heldout catches a space gap)

Running the G1 containment check on held-out ccsd_lambda (measurement,
not tuning) FAILED: proto's lambda optimum covers reps 47/49 with a
single full-term shared block — the whole term body interned as one
class, formed for another consumer — and the e-graph had no e-node for
"term value = class value read through a renaming". Added per-rep
ALIAS recipes (unary e-nodes onto the full-term canonical class;
no-op when orders match). Post-fix: lambda mapped == proto == emitted
EXACTLY (18,416,025,600 flops), and the e-graph's own optimum beats
proto's slightly (18,415,534,336, oracle-green, deltas 0). One real
emission bug on the same path: a no-op alias with orbit sign -1
dropped the scaling step — truthmill::verify caught it; fixed
(sign != 1 forces the step, priced). Re-battery
(trials/20261207-162854): all green, train ratios unchanged, held-out
lambda 0.9288 (parity with C-023 — the earlier 0.9641 regression WAS
the missing class), eom 0.9362, ccsd_t 0.4100.
LESSON for the loop (recorded): completeness checks (G1-style
structure mapping) should run on held-out problems as measurement —
the alias class is invisible on the train set.

## C-024 depth-3 recursion (2026-12-07, same session)

The recursion generalizes cleanly: B3s = bicliques of layer-2 side
sums (items = half-node classes, roles ("f", L2-frame position) /
("c", dom), one more domain-resolution indirection — the first
implementation indexed the L1 frame directly, IndexError; fixed by
resolving roles through the frame chain). Candidates exist after the
rank-one filter (mp3 96, ccsd 29, ccd/adc2 0) but ZERO activate under
either objective on any train problem — the recursion's measured
value saturates at depth 2 on this corpus. Battery at depth-3 default
(trials/20261207-164243): all green, ratios bit-identical to depth 2.
G3 final (ccsd): flop-objective 0.92697 (1 true 2x3 rectangle + 4
multi-left + 4 layer-2 combines); wall-objective 0.93083 flops /
0.9109 wall-ratio. Ablations: depth-1 0.93201 (== C-023 layer-1
parity), stars-only 1.0128.

## C-025 peak integration: propose→probe→cut loop — GATES PASSED (2026-12-07)

peakloop.py (new parallel module; egraph.py gained only the additive
unit_log). The decomposition architecture works: extraction proposes,
peakpos probes (L derived per DAG: mp3 8 / ccd 23 / ccsd 71 / adc2 23),
targeted co-live witness cuts, re-emit in probe order (JSON reorder +
ref remap, byte-exact self-check model == direct).

Gate (a): pinned probe == direct serial peak byte-exact on all 8
battery DAGs; reorder round-trips oracle-green, flops exactly
preserved. Cap=emit feasibility probes: 0.0-3.1s (ccsd-nosym n=77
times out at 120s — recorded).

Gate (b) — the untested ccsd cell, measured: cap probes at n=71 are
FAST in the modes the loop uses (3.3s feasible at cap=emit; 1.1-1.4s
infeasible within ±20 of the emitted order — the emitted order is
locally optimal; >300s inconclusive full-window just below the
boundary). Loop at cap 0.90×: 3 cut iterations, then plateau
(equal-peak equal-wall family — the C-019 plateau lesson in peak
space). Mechanism diagnosed (the loop's stated purpose): ccsd peak is
FINAL-LINCOMB FAN-IN BOUND — 344.0MB = resident 136 + 208MB of co-live
contributions (13 orbit permutes + 9 combines + 3 rep evals × 8MB).
That names C-008 (sums of sums) as the peak lever, with a measured
value: staged finals + JIT postorder order → 186.1MB (1.85×),
flop-neutral (delta == 0), oracle green, probe-certified fit at the
0.90× cap (96.6s probe at n=95).

Small-scale loop: mp3 0.95× fits via probe order alone (160.5→152.0MB);
adc2 0.90-0.98× → cut exhaustion in 2-4 iterations (space floor = the
wall-optimal structure's peak); ccd 0.95× → 11 iterations to
exhaustion. Cut defects found by the falsifiability cycle (fixed,
measured): presence aggregation must sum with multiplicity; trec
presence must span the rep's whole recipe set (recipe-switch evasion).

R3(a) pre-filter measured and parked: min-over-structures UB on ccsd
is 410MB > best actual peak 344MB — too conservative at tight caps
(entry predicted: pre-filter only).

Gate (c): both batteries all-green (trials/20261207-180301,
trials/20261207-180343).

### C-025 postscript: remedy integrated into the loop

The staged-finals remedy is now part of the loop itself (plateau →
witness composition check → stage finals + JIT order + certify probe
→ fit): ccsd at cap 0.90× completes end-to-end in 4 iterations, final
candidate oracle-green at 186.1MB with flop ratio 0.9308 unchanged
(trials/20261207-180737). Cap scan on the smaller problems: mp3 fits
at 0.95/0.97× via probe ORDER alone (5.3% — the e-graph mp3 DAG's
emitted order is not locally optimal); adc2/ccd exhaust the space at
every sub-emitted cap tried (0.90-0.99×) in 2-11 iterations. No
cut-then-fit case exists at (16,64): below-emitted caps are either
order-fixable or space-exhausted/plateaued — the wall-optimal
structure is at the space's peak floor everywhere except ccsd's
fan-in (C-008). Architectural conclusion recorded: C-008's value is
invisible to the extraction's linear currencies (flop-neutral, wall
slightly worse, R3(a) UB worse) — it belongs probe-side, and the loop
is what deploys it.

## C-026 SAT vertex-separation probe engine — GATES PASSED (2026-12-07)

The C-025 loop's probe engine is now SAT (vertex separation, the
pathwidth layout literature: ordering vars + transitivity + weighted
PB separation rows via rustsat's DynamicPolyWatchdog; CaDiCaL solves;
satprobe-rs Rust binary + satprobe.py seat). peakpos.py demoted to
cross-validation oracle as specified.

Measured vs the position-ILP (C-025 cells): ccsd cap=emit 3.3s ->
0.1s; ccsd-nosym cap=emit 120s-timeout -> 0.1s; below-boundary
>300s-inconclusive -> INSTANT UNSAT with certificates; certified
min-width at ccsd scale (never before possible): ccsd-sym emitted
order PROVEN optimal (344.05MB, unsat at -1 byte), ccsd-nosym
296.05MB proven optimal, staged DAG 178.55MB certified (the JIT
heuristic order is 4.1% above min — the loop now certifies that gap
instead of assuming it). Cross-validation: byte-exact vs the ILP
model on all six n<=25 battery DAGs (sat == direct == pinned-ILP;
ILP free-solve lands 8B/2048B above the certified min — HiGHS
tolerance, recorded). Loop end-to-end reproduces C-025 gate (b) with
the certify probe 0.2s (was 68-107s). Witness cuts stay targeted
(|S| ~ 25-28 vs ~2300-var no-goods).

Toolchain: rustsat PyPI 0.7.5 bindings are write-only (no solver/CNF
export) -> the engine is a real Rust binary (rustsat +
rustsat-cadical crates; build recipe in satprobe-rs/README.md —
bindgen env vars needed on this machine). This is the recorded
Rust-native path for the migration.
