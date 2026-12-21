# review-pr gate modes and suggested patches

Read by `commands/review-pr.md` for `FIX-GATE` (invoked by `/dynamo-tl:fix`,
including its SUGGESTED-FIX mode) and before recommending a concrete patch in a
finding.
A plain review that recommends no patch does not need this file.

## Cost discipline (every gate mode)

A gate exists to catch blocking defects in a candidate, not to prove it
perfect. Unbounded rounds are the most expensive failure: each fresh full
review can find one more rare edge case.

- Evidence is a short report, not infrastructure. Do not build evidence seals,
  manifests, hash records, publication receipts, release audits, validators for
  your own artifacts or per-row JSON ledgers, and do not enumerate or count
  covered hunks, bodies or rubric decisions. A failed bookkeeping step is never
  a reason to rerun tests or delay a review.
- Name each reviewer's task and the reviewed revision in the report; that is
  the independence record.

## FIX-GATE

This is the SAME review core as standalone `/dynamo-tl:review-pr`, not shorthand
for spawning `dynamo-review` directly. Run steps 1-6 and 8: resolve stack and
prior-review context, refresh and drift-check the KB, use a fresh
`dynamo-review`, verify executable findings, and run the completeness critic
(plus the general lens when a standalone review would need it). Differences:

- Review exactly `git diff --cached`, with the file list from
  `git diff --cached --name-status`; never absorb unstaged work or lower ghstack
  commits.
- Step 7 becomes manager adjudication: no user posture round and no GitHub
  prose. Feed retained blocking findings back to the implementation round.
- Skip steps 9 and 10. Return the step-8 report; only `VERDICT: Approve` closes
  the gate.

ROUNDS. After staging each reviewed candidate, record `git write-tree` in the
report.
- Round 1 is the full gate.
- Every later round is a DELTA GATE. A fresh reviewer gets the previous report,
  the concern list and `git diff <previous tree> <current tree>`. It reviews
  that delta, the code the delta touches, and whether each OPEN concern is
  closed. It does not redo the whole-candidate inventory, completeness critic,
  general lens or VT/source sweep; run those only for a mechanism the delta
  newly introduces (a new file, or a new guard/source/dispatch/fallback
  decision), and only on that mechanism.

GATE BLOCKING. A round returns Request Changes only for (a) an OPEN blocking
concern the delta did not close, or (b) a defect the candidate introduces
relative to its base that is blocking under the `dynamo-review` SEVERITY RUBRIC
(worse than the base, with a realistic default-settings trigger). NONBLOCKING
CAP cases, pre-existing behavior and test-coverage asks become
RETAINED_NONBLOCKING: list them in the report and approve. They are not fed to
the next implementation round.

## Concern list (every FIX-GATE)

Keep one short list across rounds: ID, one-line claim, origin round,
disposition (OPEN, FIXED, REFUTED, RETAINED_NONBLOCKING, DISPUTED) and the
one-line evidence that settled it. Closing a blocking concern needs evidence on
the current candidate for that same path: a probe result or a source argument.
The headline repro or tests of another consumer do not close it. If the manager
disputes a reviewer's concern, send the counterevidence back to that reviewer
once; if it is still disputed, mark it DISPUTED with both arguments and surface
it to the user rather than spawning more adjudicators. A downgrade keeps the
concern as nonblocking; it is not a fix.

## Suggested patches

A recommendation is a second candidate diff; the finding's repro proves the
diagnosis, not the patch. Apply `Expensive suggested repairs` first. Materialize
a suggestion only in a disposable checkout at the reviewed head (never the
user's tree) and record one of:
- `FIX-VERIFIED`: the original repro now has the expected result, the PR's
  nearest tests pass, and targeted counterexamples pass;
- `FIX-REFUTED`: a check fails; withdraw it;
- `FIX-UNVERIFIED`: it could not be executed; give established constraints only.
Build counterexamples from each NEW decision the patch introduces (predicate
outcome, lookup owner/precedence, fallback, state transition, source/guard
boundary). Name the plausible wrong patch each case rules out; no Cartesian
matrix.

ROUTING. A MINOR patch (defined under `Expensive suggested repairs` in
`commands/review-pr.md`), a test snippet, or containment that only adds a graph
break, for a blocking or nonblocking finding: the manager drafts and checks it
as above, then the MINOR-PATCH GATE reviews it. Batch every such patch of one
review into one gate: a fresh `dynamo-review` that drafted none of them reviews
them as a DELTA GATE, with the review's findings as the previous report, the
findings being fixed as the concern list and `git diff <PR head> <candidate>`
as the delta, under the SUGGESTED-FIX BASELINE, and gives a verdict per patch.
A rejected patch gets one revision and one more fresh delta review; if that
also rejects it, drop the patch and keep the finding with its established
constraints. A patch for a BLOCKING finding that is not minor (it outgrows a few
local lines, or needs a new API, state field or cross-file design choice) is
not drafted by the reviewer or the manager: run `/dynamo-tl:fix` in
SUGGESTED-FIX mode (`commands/fix.md`), which supplies the design checkpoint,
an implementation worker that runs its own checks, and bounded `FIX-GATE`
rounds. Batch every such finding of one review into one fix run; each keeps its
own disposition. A refutation on an older head or a broader target does not show
that no fix exists; try the narrowed target before reporting constraints only.

SUGGESTED-FIX BASELINE. The candidate is the PR head plus the patch. Under GATE
BLOCKING, a round blocks only on (a) the finding's repro still failing, or (b) a
defect that is absent on BOTH the PR head and the merge-base and blocking under
the SEVERITY RUBRIC. A defect main already has stays RETAINED_NONBLOCKING even
when the PR head hid it behind a fallback the patch removes: the eventual PR is
judged against main, not against its own head. Defects the PR introduces outside
the patch are the review's other findings, not the patch's. For containment,
check strict-fullgraph loss and faithful default behavior by measuring graph
execution, not by crediting eager fallback.

TEST-ARTIFACT BOUNDARY. When the finding's runnable repro fails on the reviewed
head and passes with the exact suggestion, that repro is the suggestion's test;
the disposable candidate lacking an in-tree copy is not a finding. Still request
changes when the repro does not exercise the behavior the suggestion claims to
fix. This boundary applies only in SUGGESTED-FIX mode, never to an actual
submitted PR or a normal `/dynamo-tl:fix` implementation.

Only `VERDICT: Approve` makes a gated suggestion `FIX-VERIFIED`. Engineering
approval never grants GitHub posting authorization.

## Final bodies

Before exact-content approval, the manager runs the completeness gate in
`workflows/review-posting.md`; a gated patch must appear in its body exactly as
approved, and a prose body must not smuggle in an ungated concrete repair. The
user's exact-content approval is the final body review; do not spawn a separate
body-review agent.
