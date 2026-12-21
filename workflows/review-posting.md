# review-pr step 9: building and posting the GitHub payload

Read by `commands/review-pr.md` once the user wants a review posted. Never used
by `FIX-GATE`.

**Build the payload as FILES, never as hand-edited JSON.** Most findings anchor
to one added line, so they belong as inline review comments rather than one
wall-of-text top-level comment. Lay the review out under
`$PYTORCH_REPO/agent_space/pr<N>/review/`: `summary.md`, `bodies/NN-<slug>.md`
(one per inline comment), and `anchors.json`
(`[{"file","path","start_line","line"}]`). Then
`~/.claude/dynamo-tl/bin/make-review-payload.py <dir> --pr <N> --check` renders
`review.json` and validates it.

**INLINE FORMAT.** Apply the user's `review-pr` presentation preferences. Use
the full step-8 report as local evidence. For a concise format, each inline body
contains only:
- One short, standalone runnable repro with expected and actual results when
  executable (output comments in the snippet are sufficient). Otherwise,
  briefly state why no runnable repro exists.
- A brief explanation of the incorrect behavior and its cause.
- `Suggested fix:` with the recommended change and a code diff when it is
  `FIX-VERIFIED` (and gate-approved when `workflows/review-gates.md` requires a
  gate); `Suggested fix (unverified):` for unverified code; otherwise the
  established constraints. Include any limitation needed to judge the fix.
Keep run commands, environment setup, base hashes, profiling, full tracebacks
and search history in the local report. Re-run a minimized or rewritten repro
before calling it demonstrated. For correctness findings, the repro can be the
only test snippet; a separate `Suggested test:` is required for actual
test-coverage findings. Presentation preferences do not weaken the evidence,
AI disclosure or exact-content approval gates.

**FINAL-BODY COMPLETENESS GATE (do not infer this from the chat or report).**
Before asking for exact-content approval or posting, open the exact postable
Markdown files and audit every retained finding: each has a `Suggested fix:`
section with the agreed change (patch-shaped code when step 8 calls for it);
each test-coverage finding has `Suggested test:` with a complete fenced test for
the named test file; a gated patch matches its approved candidate. A prose
request to "add coverage", or a fix shown only in chat or the local report, does
not pass. Re-run this audit after any merge, renumbering, shortening or
reformatting. In `anchors.json`, every entry sets `"fix_code"` (true when the
body contains recommended code, including a `Suggested test:`), a nonempty
`"fix_code_reason"` when false, and `"fix_verification"`: `"verified"` or
`"unverified"`, and `"repair_status"`: the finding's REPAIR STATUS from the
local report (`commands/review-pr.md`). The renderer rejects unverified code not
labeled `Suggested fix (unverified):`, a status that disagrees with `fix_code`
(`FIX-VERIFIED` without verified code, a no-code status with code), a blocking
`NOT-MINOR` finding, and fix code that does not follow the `Suggested fix`
label. Repro fences and an enclosing AI prose block are not recommended
code. Put section headings inside the AI container; label prose blocks
`markdown` and repro/patch fences with their language. Human commentary may
precede or follow the AI container.

Three properties the file layout buys:
(a) **the user edits Markdown, not JSON** - a hand edit to a generated
`review.json` will eventually drop a comma and produce a file that cannot be
posted at all; (b) `--check` re-derives every anchor from `gh pr diff` and FAILS
if a line is not on the `+` side or if `commit_id` is no longer the PR head,
which is the failure a force-push silently causes; (c) regenerating never
clobbers the user's prose, because the prose lives in the `.md` files.

**`--check` PASSING IS NOT "the anchors are right".** It proves each line is on
the `+` side, and inside a wholly-added block EVERY stale number still is. So a
force-push that shifts the block leaves all anchors green while every one of
them points at the wrong line. `--check` echoes the post-image source of each
span - READ IT, and put an `"expect": "<substring>"` on any anchor whose
placement matters so the check can fail on its own.

**THE SUMMARY IS THE HUMAN'S VOICE - KEEP IT A STUB.** Do NOT restate the
findings there, and do NOT put the coverage sweep, the invariants-checked list,
the base SHAs / methodology, or an AI-disclosure line in it: that material is
your report to the USER (step 8), not to the PR author, and the author is about
to read the same findings as inline comments anyway. Write `summary.md` as one
or two placeholder sentences and say plainly that you expect them to replace it.
Corollary: if a finding is not worth an inline comment, DROP it - do not launder
it into the summary, which is the part most likely to be thrown away.

POST IT AS A **PENDING** REVIEW - omit `event` from the payload, so
`gh api --method POST /repos/pytorch/pytorch/pulls/<N>/reviews --input
review.json` stages comments that only the author can see and they submit from
the UI. That is what makes posting reversible; never send `event` yourself.
AI_POLICY.md gates the post, not the draft: you may never post to GitHub
autonomously, only on an explicit instruction to post content the user has
actually read.

**DO NOT RELY ON THE API-STAGED REVIEW BODY SURVIVING UI SUBMISSION.** GitHub's
"Review changes" dialog may not hydrate the body stored on a pending review;
submitting that dialog with an empty summary can replace the stored body with
`""` while preserving the inline comments. At handoff, tell the user to paste
the final `summary.md` into the dialog, select the agreed posture, and submit.
Immediately afterward, verify both the review state AND body via
`GET /repos/{o}/{r}/pulls/{n}/reviews/{RID}`. Never promise that a stored pending
body will appear automatically. A submitted review body cannot be repaired in
place; if it is empty, show the exact remedy and get separate approval before
posting the human-authored summary as a standalone PR comment or new review.

**RE-CHECK THE STACK AND THE HEAD IMMEDIATELY BEFORE POSTING, not just at step
2.** A review takes long enough that the author can re-push and ADD PRs above
the one under review, and a new sibling may already fix what you are about to
report. Re-read the stack list out of the PR body and diff any PR that is new
since step 2 against your finding list.

**A POSTED PENDING REVIEW IS STILL EDITABLE IN PLACE - do not delete and
re-post.** Pending comments 404 on `GET`/`PATCH /repos/{o}/{r}/pulls/comments/{id}`
(that endpoint only serves SUBMITTED comments), which reads like "immutable" and
is not. Get node ids from the review sub-resource, then use GraphQL:
```
gh api /repos/pytorch/pytorch/pulls/<N>/reviews/<RID>/comments --jq '.[]|"\(.id) \(.node_id)"'
gh api graphql -f query='mutation($id:ID!,$body:String!){updatePullRequestReviewComment(
  input:{pullRequestReviewCommentId:$id,body:$body}){pullRequestReviewComment{id body}}}' \
  -f id="$NODE" -F body=@bodies/NN-slug.md
```
`updatePullRequestReview` (review body) and `deletePullRequestReviewComment`
(drop one finding) work the same way and all keep `state: PENDING`. Delete +
re-post discards any edits the user already made in the UI, so it is the wrong
default. Re-read the review and its comments after every mutation; a successful
mutation response is not a substitute for verifying the stored body, anchors,
and `PENDING` state.
