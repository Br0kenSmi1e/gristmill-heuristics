# LOOP — how the challenger arm works

> **Fresh session?** Read `LOOP.md` (this file), then `BUGS.md` (open work),
> then `CLASSES.md` (what's been tried, with measured values), then
> `NOTES.md` (history). Run the battery to see the current state:
> `tools/joint_search/.venv/bin/python tools/joint_search/run_battery.py "<note"`
> from the worktree root. The active directions are **C-022
> position-encoded peak memory** and **C-023 unified biclique additive
> layer** (CLASSES.md, top of Open section, seeded 2026-12-02; user
> designs; DAG-parallel deprioritized per user decision — serial time
> is the time currency, fusion is the small-op lever). C-021 phase 1
> COMPLETE (monolith exact on mp3/ccd/adc2; ccsd bound-stall); C-020
> LANDED 2026-12-02. Otherwise open work: CLASSES.md Open section
> (C-008 sums-of-sums, C-014 adc2 blocker), BUGS.md.
> The repo this branch lives in is shared with another agent — never edit
> mainline files; never run timing commands except at milestones.

## The goal (terminal criterion)

For every train problem {mp3, ccd, ccsd, adc2}, produce an emitted
candidate that:

1. **verifies** — truthmill::validate + truthmill::verify + the numerical
   oracle at (3,5), all pass; and
2. **strictly beats the same-equation gristmill baseline's FLOP count**
   at (16,64).

The arm is DONE when both hold on all four. The second clause is the
space-completeness test: gristmill's schedule is a feasible point of the
space, so a global optimizer over a complete space cannot sit above it —
if after the gates the best verified candidate is still above baseline,
the space is missing a structural class; the loop's job is then to NAME
it (a new C-entry with a mechanism and a measured value), not to grind
the solver.

Current state vs the goal (from trials/20261104-181011.jsonl):
mp3 0.657 PASS | adc2 1.003 (needs the sum-orbit class emitted) |
ccd 1.016 (needs more sym depth) | ccsd B-006 (verify fails).

After the goal is met: hand the challenger to the mainline tournament
(I-entry with adoption rule), which owns wall-time (Axis-2) evaluation.
Stop rule: two consecutive milestones with zero new B/C entries => the
structure tail is exhausted; declare done or report the blocker.

This directory is a self-contained research loop developing the joint
ILP+DP selector (a challenger for the mainline's contested factorization
slot). It follows the mainline's PROTOCOL.md in miniature, adapted to
what this arm actually measures: **verified FLOP ratios vs the
same-equation gristmill baseline**.

Theoretical background: the structure-tensor note
(`~/Documents/tensor-factorization-encoding.pdf`) and
`docs/joint-search-design.md` (literature check + plan). Current state:
`NOTES.md` (running log) and `SCOREBOARD.md` (verified numbers).

## The fast loop (one iteration)

One iteration = ONE entry from BUGS.md or CLASSES.md, carried through its
gates. Never "improve the scoreboard" in the abstract.

1. SELECT — highest-priority open B-entry, or next C-entry by measured
   value.
2. REPRODUCE — pin a minimal fixture FIRST (term-subset bisection via
   `bisect.py`; convention disputes via `microtests.py`). No fixture, no
   fix.
3. DIAGNOSE — verify the mechanism and record it in the entry BEFORE the
   fix. Mechanism chooses the fix type.
4. FIX — one targeted change.
5. GATE, cheapest first, all must pass:
   a. `python3 microtests.py` (conventions; seconds)
   b. emission self-check: ILP objective vs emitted price agree within
      lincomb accounting (structural divergence = stop)
   c. `harness check` (truthmill validate + numerical oracle at (3,5))
      on every touched problem AND the full train battery
   d. budget: ILP build+solve stays < 10 s per problem at 63 terms
   e. benchmark spot-checks ONLY at milestones, ONLY under the load guard
6. LOG — one JSON line in `trials/` via `run_battery.py` (never edited
   by hand).
7. COMPRESS — every ~10 iterations: fold closed entries into NOTES.md
   invariants; refactor if fix patterns reveal structural debt (two
   emission rewrites so far came from patch-on-patch drift — prefer
   rewriting a function over fifth-order patching).

## Standing rules

- **Verified numbers only.** A number counts when the candidate passes
  truthmill::verify + the numerical oracle. Cost-space ILP optima are
  labeled as such and never mixed into the scoreboard.
- **Same-equation baselines only.** Comparisons use
  `benches/candidates/*_gristmill.json` (the mainline's exports).
- **Load guard.** No timing commands in this arm except at milestones;
  the mainline agent shares the machine. `run_battery.py` records load
  at start and refuses above 8.
- **Protected sets** (inherited from mainline): never tune on
  {ccsd_t, eom_ccsd, adc2-heldout, ccsd_lambda}. This arm develops on
  {mp3, ccd, ccsd, adc2-train} only.
- **Symmetry signs.** Any sym-quotiented solve must be emitted with
  sign-correct folding and pass the oracle before its number counts.
  Cost-space sym numbers are relaxations — label them.
- **Conventions are pinned by microtests, not re-derived.** If a
  convention question arises (permute direction, orbit signs, ...),
  settle it with a numpy microtest and add it to `microtests.py`.

## Milestones (event-driven)

Fire when: a C-entry lands on the verified scoreboard; a B-entry class
closes; or 10–15 iterations pass. A milestone = run the full battery +
write SCOREBOARD.md + critic pass (fresh-context review of the entries
and trial lines; file challenges as new B-entries).
