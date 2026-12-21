#!/usr/bin/env python3
# Render a PENDING GitHub review payload from a directory of Markdown bodies, so
# the human edits Markdown and never hand-edits JSON (a dropped comma in a
# generated review.json makes it unpostable). See workflows/review-posting.md.
#
# Layout of <dir>:
#   summary.md            the top-level review body
#   bodies/NN-<slug>.md   one file per inline comment
#   anchors.json          [{"file": "01-foo.md", "path": ..., "start_line": N, "line": M,
#                            "expect": "tp_members = {", "fix_code": true,
#                            "fix_verification": "verified",
#                            "repair_status": "FIX-VERIFIED"}]
#                         start_line is optional for a single-line comment;
#                         expect is an optional substring that must appear inside
#                         the anchored span. fix_code is true when the body
#                         recommends code; false requires a nonempty
#                         fix_code_reason. fix_verification is "verified" or
#                         "unverified"; unverified code must be labeled
#                         "Suggested fix (unverified):". repair_status is the
#                         finding's repair outcome from the local report:
#                         FIX-VERIFIED (code, verified), FIX-UNVERIFIED (code
#                         that could not be executed), or, with fix_code false
#                         and a reason, FIX-REFUTED, DEFERRED-EXPENSIVE or
#                         NOT-MINOR. A blocking finding (optional boolean
#                         "blocking") cannot be NOT-MINOR. Recommended code
#                         must sit after the Suggested fix label; a repro
#                         fence above it does not count.
#
# Usage: make-review-payload.py <dir> --pr <N> [--repo pytorch/pytorch] [--check]
#
# --check re-derives every anchor from `gh pr diff` and fails if a line is not on
# the +-side of the diff, or if the pinned commit_id is no longer the PR head.
# It also ECHOES the post-image source of every anchored span, because "on the
# +-side" is NOT "on the right line": when a force-push shifts a wholly-added
# block, every stale line number is still inside it and still passes. Read the
# echo, or pin an "expect" substring so the check can fail on its own.
# Deliberately never writes "event": omitting it is what makes the review PENDING.

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


CODE_STATUSES = {"FIX-VERIFIED", "FIX-UNVERIFIED"}
NO_CODE_STATUSES = {"FIX-REFUTED", "DEFERRED-EXPENSIVE", "NOT-MINOR"}
FIX_LABEL = re.compile(r"Suggested[\s*_`]+fix[\s*_`]*(?:\([^)]*\)[\s*_`]*)?:", re.IGNORECASE)


def gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], capture_output=True, text=True, check=True
    ).stdout


def added_lines(repo: str, pr: int) -> dict[str, dict[int, str]]:
    """Post-image line number -> source text, per path, for every +-side line."""
    out: dict[str, dict[int, str]] = {}
    path, new = None, 0
    for line in gh("pr", "diff", str(pr), "--repo", repo).splitlines():
        if line.startswith("+++ b/"):
            path, new = line[6:], 0
        elif m := re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line):
            new = int(m.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            out.setdefault(path, {})[new] = line[1:]
            new += 1
        elif line.startswith(" "):
            new += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--repo", default="pytorch/pytorch")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    head = json.loads(gh("pr", "view", str(a.pr), "--repo", a.repo,
                         "--json", "headRefOid"))["headRefOid"]
    anchors = json.loads((a.dir / "anchors.json").read_text())

    comments = []
    for e in anchors:
        c = {"path": e["path"], "line": e["line"], "side": "RIGHT",
             "body": (a.dir / "bodies" / e["file"]).read_text()}
        if e.get("start_line") and e["start_line"] != e["line"]:
            c["start_line"], c["start_side"] = e["start_line"], "RIGHT"
        comments.append(c)

    bad = 0
    plus = added_lines(a.repo, a.pr) if a.check else {}
    for c, e in zip(comments, anchors):
        span = range(c.get("start_line", c["line"]), c["line"] + 1)
        problems = []
        text = []
        if a.check:
            src = plus.get(c["path"], {})
            missing = [n for n in span if n not in src]
            text = [src.get(n, "") for n in span]
            if missing:
                problems.append(f"not on the +-side: {missing}")
            if (want := e.get("expect")) and not any(want in t for t in text):
                problems.append(f"expect {want!r} not found in span")
        labelled_body = re.sub(r"[*_`]", "", c["body"])
        if not re.search(r"\bSuggested\s+fix\s*(\(unverified\)\s*)?:", labelled_body, re.IGNORECASE):
            problems.append("missing Suggested fix section")
        fix_code = e.get("fix_code")
        fix_verification = e.get("fix_verification")
        if not isinstance(fix_code, bool):
            problems.append("fix_code must be explicitly true or false")
        elif fix_code:
            label = FIX_LABEL.search(c["body"])
            after = c["body"][label.end():] if label else ""
            if "```" not in after and "~~~" not in after:
                problems.append("fix_code is true but no code fence follows the Suggested fix label")
        else:
            if not e.get("fix_code_reason"):
                problems.append("fix_code is false but fix_code_reason is empty")
        if fix_verification not in {"verified", "unverified"}:
            problems.append("fix_verification must be explicitly verified or unverified")
        elif (fix_code and fix_verification == "unverified" and not re.search(
                r"\bSuggested\s+fix\s*\(unverified\)\s*:", labelled_body, re.IGNORECASE)):
            problems.append("unverified code must be labeled 'Suggested fix (unverified):'")
        status = e.get("repair_status")
        if status not in CODE_STATUSES | NO_CODE_STATUSES:
            problems.append("repair_status must be one of "
                            + ", ".join(sorted(CODE_STATUSES | NO_CODE_STATUSES)))
        elif status in CODE_STATUSES and fix_code is not True:
            problems.append(f"repair_status {status} requires fix_code true")
        elif status == "FIX-VERIFIED" and fix_verification != "verified":
            problems.append("repair_status FIX-VERIFIED requires fix_verification verified")
        elif status in NO_CODE_STATUSES and fix_code is not False:
            problems.append(f"repair_status {status} requires fix_code false with a reason")
        if status == "NOT-MINOR" and e.get("blocking") is True:
            problems.append("a blocking finding cannot be NOT-MINOR; attempt the repair "
                            "or mark it DEFERRED-EXPENSIVE")
        mark = "ok " if not problems else "FAIL"
        bad += bool(problems)
        print(f"  {mark} {c['path']}:{span.start}-{c['line']}"
              + ("  " + "; ".join(problems) if problems else ""))
        # Echo the span: "+-side" does not mean "the line you meant".
        for n, t in zip(span, text):
            print(f"       {n}: {t}")
    if a.check:
        latest = json.loads(gh("pr", "view", str(a.pr), "--repo", a.repo,
                               "--json", "headRefOid"))["headRefOid"]
        if latest != head:
            bad += 1
            print("  FAIL PR head changed during payload validation")
    if bad:
        print("\nReview payload validation failed; review.json was not updated.",
              file=sys.stderr)
        return 1

    payload = {"commit_id": head,
               "body": (a.dir / "summary.md").read_text(),
               "comments": comments}
    (a.dir / "review.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {a.dir / 'review.json'}  (PENDING: no 'event' key)")
    print(f"commit_id {head}  ({len(comments)} inline comments)")
    print(
        "handoff: paste summary.md into GitHub's Review changes dialog; "
        "an API-staged pending body may be cleared by an empty UI submission"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
