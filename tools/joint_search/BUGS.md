# BUGS — the bug registry (challenger arm)

One entry per bug: symptom, mechanism (verified BEFORE fix), exposing
fixture, fix, regression pointer. CLOSED entries kept for audit.

## B-011 family-covered emission gap exposed by the monolith [OPEN]
- symptom: an ILP-feasible structure (all structure rows satisfied —
  verified row-by-row) emits a program failing truthmill::verify on
  mp3. Exposed by the C-021 monolith exploring structures the serial
  objective never picks (mp3's serial optimum uses no families).
- structure class: family covers reps 0,1 (r vars for members 0,1),
  term-2 rep z-covered with a two-block cover whose blocks share one
  sig. Emitted program: fixtures/mp3_mono_bad_program.json (chosen
  vars: fixtures/mp3_mono_bad_chosen.json). S-sum op has 5 args with
  mixed-sign coeffs [1/8, 1/4, -1/4, -1/4, 1/4] over terms {0..4} —
  count is consistent (rep0 rest + rep1 rest + 3 identity members).
- mechanism: VERIFIED numerically (canonical-frame rest comparison):
  the four identity-perm members of mp3's group [1,2,3,4] have rests
  EQUAL to the rep's canonical rest (diff ~1e-16, no sign flips), so
  the correct S-sum member coeffs are all +1/4; the emitted program
  wrote [1/4, -1/4, -1/4, 1/4] — terms 2,3 flipped wrongly. The bug is
  in the family member-sign folding: member_instance_signs (s_g_m,
  s_rest_m) x rep's rest block signs disagrees with the verified
  ungrouped folding (tsigns[t]*tsigns[rep] — which computes +1/4 and
  passes the oracle on the serial path). Zone: member_instance_signs'
- reproduction: mono_cpsat.py mp3 ramp (non-deterministic incumbent —
  trial loop catches it within ~3 short solves); program + chosen vars
  in the fixtures above.
- impact: the serial battery is green (the serial objective never
  picks this class on mp3) — latent. Blocks trusting the monolith's
  off-objective structures until fixed.

## B-010 family costs priced over candidate members, not chosen [CLOSED]
- symptom: found by the C-020 byte-traffic self-check (hard gate):
  ILP byte accounting vs emitted candidate traffic mismatched on ccsd
  (+10.5 MB model-side), and a degenerate family with ZERO covered
  members was chosen on the ccsd_energy fixture (it harvested the
  first-arg-free -p_add flop adjustment).
- mechanism (verified by per-section diffing vs the emitted program):
  (i) comb_cost priced family S-adds and non-consistent members'
  standalone plain evals over ALL CANDIDATE members; emission covers
  only CHOSEN members (r vars) — partial family coverage overcounted.
  This was also the whole known ccsd 8448-FLOP flop residual
  (= 4096+4096+256, the partially-covered singles families).
  (ii) single-atom rest covers: the no-op-vs-permute decision is
  order-sensitive; emission compares the leaf's written order against
  keep_term (S-frame-renamed), not sorted(keep) (r:11 of ccsd pinned).
- fix: S-arg reads and plain member evals charged per chosen member on
  the r vars; h keeps combine + S write + family-result args + the
  -p_add first-arg-free flop adjustment; row h <= sum(r) forbids
  member-less families; live-UB root values charged only when an op is
  actually emitted; keep_term stored in rest_info.
- regression: the extended battery self-check — traffic delta == 0 B,
  live-UB delta == 0 B, flops_emitted_exact == priced exactly on all
  train problems (both sym modes), fixtures, and held-out
  (trials/20261202-170229.jsonl, trials/20261202-170445.jsonl).
- side effects: adc2's wall-optimum structure shifted slightly under
  the more faithful S-add wall accounting (emitted flops unchanged:
  the 1.0000 tie stands); eom_ccsd flops 0.9424 -> 0.9440.

## B-001 permute direction (pi vs pi^{-1}) [CLOSED]
- symptom: wrong values whenever a non-self-inverse output permutation
  rides a shared evaluation.
- mechanism: VERIFIED by numpy microtest — einsum output=[sigma(p)]
  computes M[o] = R[o_{sigma(.)}], and the canonicalization relation
  requires sigma = pi^{-1}. Corpus perms are all self-inverse swaps, so
  the oracle could never catch this on the train problems.
- fix: both permute sites use pi_inv.
- regression: microtests.py::test_permute_direction; NOTE the corpus
  lacks a cyclic-perm fixture — fixture gap recorded (make one).

## B-002 partial-keep combine mispricing [CLOSED]
- symptom: emitted CCSD program contained a 137G-FLOP step against a
  22.7G ILP objective.
- mechanism: VERIFIED by the priced-vs-objective self-check — partial-keep
  family combine steps priced with a wrong label set.
- fix: partial-keep families carry identity-perm members only;
  non-identity members get own covers, charged in the ILP.
- regression: the self-check itself (gate b in LOOP.md).

## B-003 domain maps of group steps [CLOSED]
- symptom: MissingIndexDomain / UnusedIndexDomain validation errors.
- mechanism: S-sum and combine steps' `domains` covered the wrong label
  sets (too wide / too narrow).
- fix: domains = exactly the labels used in the step.
- regression: full battery.

## B-004 entry-instance vs sig confusion in group rests [CLOSED]
- symptom: when two entries of one term shared a canonical sig, the rest
  dropped both — phantom output labels.
- mechanism: grouped variants identified the factored entry by sig, not
  by instance index.
- fix: variants carry the entry's position in the subset.
- regression: full battery; mp3 (6 terms with repeated sigs) covers it.

## B-005 sign over-folding [CLOSED]
- symptom: ccd/ccsd failed truthmill::verify with sym on while passing
  with sym off.
- mechanism (three separate frame errors, all verified): (i) whole-term
  signs (tsigns) applied to reps that emit written singletons — singleton
  orientations must NOT be folded; (ii) rep's sign applied to group
  members — each member needs its own instance sign; (iii) plain-emitted
  members double-folded. All pinned by bisection + the antisymmetry
  fixtures.
- fix: per-entry orbit signs; rep coeff = product of its cover's block
  signs; member coeffs = tsigns[m]*tsigns[rep]*block_sign (ungrouped) or
  per-member (s_g, s_rest) (families).
- regression: fixtures/antisym_test.json, fixtures/antisym_test2.json,
  fixtures/ccsd_energy.json.

## B-006 CCSD doubles verify failure under sym [CLOSED]
- symptom: ccsd doubles failed truthmill::verify with sym on; passed with
  sym off. ccd/mp3/adc2 passed with sym on.
- mechanism: TWO frame errors, both verified numerically
  (tools/joint_search/diag_contrib.py, harness-faithful per-(tensor,
  domain-pattern) block model):
  (i) **formation orbit-sign drop**: `subset_sigs` used `canon_sig`,
  discarding the orbit sign of a sub-block instance inside a parent's
  canonical form. Orbit-mining does not commute with canonical
  relabeling, so a block can sit inside a canonical parent with sign -1
  (exposed: T1[1,0,4,5] inside the T1+3xT2 intermediate, mined to
  (0,1,4,5) with sign -1). Every materialization of such a sig was off
  by -1 everywhere it was used. Fix: `subset_sigs` yields the sign via
  `canon_full`; the formation folds the product of block signs into the
  root einsum coeff of the emitted tree (`emit_binary_tree(sign=...)`).
  Fixture: fixtures/ccsd_doubles_38_39_40_42_43.json (terms
  {38,39,40,42,43}).
  (ii) **non-identity perm member double-emit + cancellation**: the
  family S-sum loop emitted a perm member's own rest with a pi-swapped
  input placement, while the post-family section ALSO emitted the same
  member as a standalone plain evaluation (the ILP charges only the
  standalone). Under antisymmetry the pi-swapped member rest is the
  exact negative of the rep's rest, so the rep's term canceled out of
  the S-sum. Fix: family S-sums skip non-identity members; they are
  covered solely by the standalone path (which the ILP prices).
  Fixture: fixtures/ccsd_doubles_36_37_50_51.json (terms {36,37,50,51}).
- exposing fixtures: the two above (regenerate via make_fixtures.py;
  bisect via tools/joint_search/term_bisect.py).
- regression: full battery all-pass (trials/20261104-190100.jsonl);
  ccsd_global_sym verified 1.1039x.
- history: terms {32,33,37,42} failed before B-005; {38,39,40,42,43}
  isolated (i); after (i), {36,37,50,51} isolated (ii) via term_bisect
  ddmin over the 63-term doubles definition.

## B-007 lincomb micro-accounting [CLOSED]
- symptom: ILP objective vs emitted price differed by tiny amounts
  (mp3: 2 FLOPs; adc2: ~7M of 689M).
- mechanism: VERIFIED — the ILP never charged the final lincombs
  (adc2: 7,340,032 doubles + 8,192 singles = the exact delta), family
  S-sum/combine costs were charged once even for cross-output families
  (emitted per owning output), S-adds counted standalone-bound perm
  members, and r-covers carried an obsolete extra_rest multiplier.
- fix: exact accounting — final-lincomb units per contribution (z reps:
  1 + #non-identity members; families: 1 + #non-id per owning output),
  per-output S/combine pricing, identity members folded into rep coeffs
  (C-012 emission), extra_rest dropped. Post-fix: obj - priced = const
  exactly on mp3/ccd/adc2; ccsd residual 8,448 FLOPs (3.6e-5 relative;
  accepted as micro-residual, cause unknown).
- became goal-decisive: adc2's objective already beat gristmill; the
  honest accounting + C-012 closed the emitted gap to exactly 1.000000.

## B-008 ccsd_lambda verify failure (held-out) [CLOSED — with a regression history]
- RESOLUTION (verified by per-commit re-runs, trials/20261105-*): the failure
  was the family/S-sum emission bookkeeping for permutation-group members
  (B-006 class). Fixed at 60194af (formation orbit signs + perm-member
  S-sum double-emit/cancel). REGRESSED at 458ccc8 (C-015 canonical-space
  orbit mining) and stayed broken through milestone 2aa06db — INVISIBLE
  because the battery's TRAIN list excludes held-out problems. Re-fixed at
  701c6b3 (the wall-time session's self-check/emission repairs: permute
  charging, family combine priced by its real regime).
- LESSON (protocol-level): a bug closed on train coverage can silently
  regress on held-out problems. When a fix lands, re-run the held-out
  problems once; at each milestone, the battery should include one
  held-out sweep (measurement, not tuning).
- CURRENT STATE (701c6b3): verifies; FLOPs 25.72G vs gristmill 19.83G =
  1.30x — lambda is BEHIND baseline on FLOPs; whether that is a missing
  structural class on lambda-style equations is an open C-entry question.

## B-008-original (superseded text kept for audit):
- symptom: held-out ccsd_lambda candidate fails with EinsumOutputNotInput
  (ValueId 50, IndexId 156); ILP objective (22.15G) != emitted price
  (24.22G) — emission does not realize the ILP solution.
- mechanism: NOT verified. Found by the held-out evaluation
  (trials/20261104-*.jsonl, kind=heldout-eval). Zone: family/S-sum emission
  on lambda-equation structure (not covered by the train corpus).
- exposing fixture: benches/chemistry/ccsd_lambda.json (held-out problem;
  fix work happens there but the train-corpus gates remain primary).
- next: term_bisect.py on ccsd_lambda output 45/78; the per-contribution
  bisector (diag_contrib.py) localizes.

## B-009 duplicate ctx entries in family candidates [CLOSED, latent]
- symptom: sum_group_candidates appended one entry per matching cofactor
  SUBSET, so a rep with two matching subsets entered a family's ctx twice
  (S-sum double-count if ever chosen; n_memb overcount in pricing;
  rchoices last-wins vs emission rentry first-wins desync).
- mechanism: verified by inspection of ccsd_lambda fam_ctx (members
  [35,38,59,59,66,66]). No CHOSEN family anywhere on train had duplicates
  (checked all four) — latent only.
- fix: one entry per rep per key (first match kept).
- side effect: ccsd no-sym improved 1.5047 → 1.3227 (deduped pricing).
- regression: full battery + held-out sweep.

## B-012 mono phase-2 double coverage (pod-local vs global term ids) [CLOSED]
- symptom: mono_cpsat with active bicliques (MONO_MIN_BICLIQUES=2,
  workers=1, seed 0, deterministic) emits a program failing
  truthmill::verify on ccsd; flops ratio 103 (the cap row missed the
  biclique flops because the coverage rows missed them too).
- mechanism (VERIFIED by residual decomposition + coverage dump): the
  biclique edge term indices were pod-LOCAL (biclique_gen indexes per
  pod) but the extended coverage row compared them against GLOBAL rep
  indices — so biclique-covered reps were also z/r-covered (doubled in
  the output), and the terms the coverage row THOUGHT were
  biclique-covered got nothing. Measured: reps {41,42,43,44} both
  r-covered and biclique-covered; residual = exactly the doubled/missed
  terms.
- fix: edges carry global rep indices at _build_bicliques; descriptors
  convert back for group lookups.
- regression: deterministic repro above (mono_dbg) now oracle-green
  with 3 active bicliques.

## B-013 C-023 emission defects (found and fixed during bring-up) [CLOSED]
All caught by the hard self-check / oracle during C-023 development;
fixed before landing; recorded for the audit:
- frame-unsound GraphKeys: v0 (domain patterns) mixed incompatible
  frames (ccd verify fail); v1 (ordered roles) over-split (ccd {2,6}
  family lost). v3 = sorted role multisets + role pairing — verified
  to cover every battery-optimal family per pod.
- edge_rens keyed by per-graph node ids collided across graphs
  (EinsumOutputNotInput); superseded by the role-frame design (no rens).
- mask-index dict comprehension evaluated len() once (all mask bits of
  a biclique aliased one var — 65536-flop self-check residual on ccd).
- q-indicator row sign error (q stayed 0 with 2 masked nodes — traffic
  delta 8MB on ccd).
- syn-label clobber on crossed pairings ((0,1),(1,0)): a shared
  position->label dict overwrote; ccsd_lambda combine degenerated to
  ~0. Fixed with per-side maps.
- singleton side reads need per-arg input labels (native axis order !=
  frame order); comb_dom must be built from the gin labels' actual
  roles (not frame positions) when a side is skip-folded.
