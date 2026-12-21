---
description: For automated review agents, not interactive use (people should run /dynamo-tl:review-pr). One-shot Dynamo TL PR review - runs review-pr end to end with no stops (no walkthrough or posture questions), applies default dispositions, and ends with one report, a validated unposted review payload, and a final Posture line.
argument-hint: <PR number/URL>
---

Run `/dynamo-tl:review-pr` on this PR without stopping for the user, then hand
back one report they can act on in a single reply.

This variant exists for automated review agents that cannot answer questions.
A person gets a better review from `/dynamo-tl:review-pr`, which walks through
each finding and asks before applying default keep/cut and posture decisions. If
a person invoked this command directly, say so in one line at the top of the
report, then proceed.

Target: $ARGUMENTS   (a PR number/URL; this variant does not review the working diff.)

Read `~/.claude/dynamo-tl/commands/review-pr.md` and follow it with the
overrides below. Everything not overridden - independent review contexts,
pacing, depth, source-first and verification rules, the SEVERITY RUBRIC, the
suggested-patch gates, the final-body completeness gate - applies unchanged.
Nothing here weakens a correctness or policy gate; it only replaces "ask the
user" with a recorded default.

## Completion

The run is not finished until the final report's last line states a posture.
Until then, end a turn only while background work you launched (an agent, a
background command) is still running; its completion re-invokes you. A turn
that ends with nothing running stalls the run until the user returns, whatever
it says, so never end one on a question, a progress or pacing update, or a
request for permission or more time. Wherever review-pr, `fix.md`, an agent, a
preference or a CLAUDE.md would ask, wait for, or report back to the user, take
the default below (else the most conservative option), list it under Caveats,
and continue:

- Torch missing or not editable: config.env `PYTORCH_PYTHON`/`PYTORCH_REPO` if
  they give an editable torch, else no execution; executable findings stay
  unverified.
- A missing tool with no `.venv` to activate: skip the evidence it would give.
- The 15-minute pacing report: keep it for Caveats, stop optional work, and
  finish the required checks.

An incomplete gate, a failed build or a missing environment is a caveat on the
posture, never a reason to end without one. The No-GitHub exit is the only
other ending.

## Overrides

- **No GitHub, no review.** Check `gh auth status` and `gh pr view <N>` first.
  If either fails, stop with one short report naming the failure; do not
  continue on a partial diff.
- **Preferences.** Apply `preferences.local.md` except the review-pr
  walkthrough and ask-posture items (one finding at a time, wait for manual
  review, posture only afterwards). The inline-format preferences still apply.
- **Builds (step 5).** A rebuild is pre-authorized, but only in a fresh scratch
  worktree under `$PYTORCH_REPO/agent_space/pr<N>/` or `/tmp` with its own
  install target. Never check out, build into, or reinstall from the user's
  tree, so REBUILD-GATE never needs the user. Missing build memory is not a
  reason to skip a needed native build: use the memory's build env if any, else
  a CPU-only `USE_CUDA=0 pip install -e . -v --no-build-isolation` when the
  finding reproduces on CPU, and pass that env to verify. Make that install
  target a plain `python -m venv` with a `.pth` line naming the base env's
  site-packages, not `--system-site-packages`, which also loads the base env's
  editable-torch finder and resolves `torch` and `torchgen` to the user's tree;
  check that `torch.__file__` is in the worktree before any POST run. If no
  faithful PRE/POST is reachable that way, keep the finding unverified and say why.
- **Repairs.** Route suggested patches as review-pr says, but never ask to
  extend: SUGGESTED-FIX mode gets at most 2 rounds. When they are exhausted or
  the repair is expensive under `Expensive suggested repairs`, keep the finding
  with its established constraints and move on.
- **Step 7.** No `AskUserQuestion`. Apply `workflows/review-dispositions.md` to
  every adjudicated finding and take its posture. Use the quote-block AI marking
  on every inline body (`> AI-drafted, reviewed by me:` lead-in left for the
  user to confirm); keep `summary.md` a stub per `workflows/review-posting.md`.
- **Step 9.** Build the review directory and run
  `bin/make-review-payload.py <dir> --pr <N> --check`, read its echoed source
  spans, and pass the final-body completeness gate. Never post or stage
  anything; the user does that after reading the report.
- **Cleanup.** Remove every worktree and scratch venv this run created
  (`git worktree remove`), keeping the review directory and local report. Do not
  schedule `ScheduleWakeup` heartbeats (finished background work re-invokes you);
  cancel any you did schedule (`stop: true`) before the final report.
- **Step 10.** Write the ledger as usual; cut rows carry their disposition row.

## Final report (the only message to the user)

1. One line: PR, reviewed head, review depth, and elapsed time; then step 8's
   `Prior reviews read:` line.
2. A table of EVERY adjudicated finding, cut ones included: title, `path:line`,
   evidence (DEMONSTRATED / static / unverified), severity, disposition and the
   dispositions row or one-line reason. A cut finding keeps its repro in the
   local report so the user can overrule the cut.
3. Items needing human judgment (cross-PR overlap, coordination, design
   direction, stale PR description), listed, not asked.
4. Caveats: CI not run or pending, unverified evidence, execution limits.
5. The exact postable text: `summary.md` and each `bodies/NN-<slug>.md` with its
   anchor, plus the payload directory path.
6. How to proceed: reply `stage` to create the PENDING review exactly as shown
   (then follow `workflows/review-posting.md` from the re-check of the stack and
   head), or name findings to flip between keep and cut.
7. Last line, always: `Posture: Approve|Comment|Hold|Close|Merge` (the
   `workflows/review-dispositions.md` posture: Hold for the PR's own CI failure,
   Close for already fixed, Merge for a clean rereview) and a <=15-word reason.
   It replaces step 8's VERDICT line.
