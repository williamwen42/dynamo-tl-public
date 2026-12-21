# review-pr step 7: default keep/cut dispositions and posture

Read by `commands/review-pr.md` (to derive its step-7 recommendations) and by
`commands/review-pr-oneshot.md` (which applies them without asking). Severity
and blocking status come first from the `agents/dynamo-review.md` SEVERITY
RUBRIC and EXISTING-WORK / SEVERITY GATE; these rules then decide what reaches
the author. They encode default review decisions, so an interactive user answer
always overrides them.

Apply the first matching rule to each adjudicated finding:

| Finding | Disposition |
|---|---|
| PR description or Test Plan no longer matches the diff | not a finding: one nonblocking line in the judgment list below, never an inline comment |
| Parity: the PR routes a class or entry point onto another existing API's implementation and inherits a divergence rooted in that implementation (a control through that API shows it on PRE and POST alike) | one nonblocking FYI line for all such symptoms, naming the control and any tracking issue; no repro or fix |
| Blocking under the rubric | keep, blocking |
| Regression reachable only through deprecated or legacy entry points (`explain()`, legacy `torch._dynamo.export`, TorchScript), with the supported API shown unaffected | cut |
| The PR body or thread explicitly defers this issue to a linked follow-up PR or issue | cut |
| Pre-existing and tracked (`EXISTING` / `PARTIALLY_TRACKED`) | one-line FYI inline comment linking the issue; no repro or fix |
| Pre-existing, untracked, and the PR only slightly widens it with no realistic trigger found | cut |
| Wording, comment, message or style nit whose suggested fix is only partial or unverified | cut |
| The PR's own test passes for the wrong reason or never reaches the path it claims to fix, and a replacement test was run (fails PRE, passes POST) | keep as a nonblocking nit |
| Any other coverage finding (more cases, end-to-end or negative tests, untested sibling paths), even with a run test | cut |
| Nonblocking nit with a verified patch | keep as a nonblocking nit, even when a bot already raised it (credit the bot instead of restating it as new) |
| Anything else nonblocking | keep, nonblocking |

DOWNGRADE IS NOT CUT: lowering severity keeps the finding as a nonblocking
comment unless a row above says cut. Record every cut with its row so the
report and ledger can show it. "Covered by another finding's suggested fix" is
not a row: the author may not take that fix.

Rows that are easy to misapply:
- A linked PR that later touches or deletes the same code does not defer the
  issue.
- Judge pre-existing on the PR's own entry point: compare PRE and POST through the
  class or API the PR changes, not a sibling already wrong on main, and split a
  PR-introduced regression out of a broader pre-existing limitation before the
  pre-existing rows apply. (E.g. wrong kwargs through the routed class raising
  `TypeError` PRE but `InternalTorchDynamoError` POST is PR-introduced, even if the
  native API already diverges on main.) The opposite miss escalates parity: symptoms equally
  wrong through the native API on both revisions are one FYI line under the parity
  row, not blocking findings.
- A demonstrated behavior change (wrong result, error, extra recompiles) is not a
  nit: with no verified fix it stays, stating its constraints.
- A cut resting on a negative claim ("no route reaches X", "no credible test", "no
  realistic trigger") names the probes or searches behind it. A negative claim with
  nothing tried behind it is not a cut reason: keep the finding and say what is
  unknown. (E.g. "no route reaches SourcelessBuilder without a sourced wrap first"
  is false: `typing.Annotated[Sub, "m"].__origin__.__bases__[0]` does.)

Questions that need the user's judgment rather than evidence - overlap with
another in-flight PR, who to coordinate with, whether a design direction is
wanted, a stale PR description - are not findings. List them for the user; never
post them as review comments on the user's behalf.

**Posture.** Recompute after every disposition:
- A blocking finding survives -> Comment, not Request Changes.
- A human reviewer's earlier request on this PR is still unaddressed or has
  regressed -> Comment that restates it, not Approve.
- Nothing blocking survives -> Approve, with the kept nits as inline comments.
  Note any CI that has not run or is pending as a caveat to the user, not a
  reason to withhold approval.
- The PR's own changes fail CI -> hold the review.
- The linked issue's original repro already passes on main -> recommend closing
  as already fixed.
- Rereview with earlier comments addressed, green CI, nothing worse than main
  -> merge, with one follow-ups comment.
