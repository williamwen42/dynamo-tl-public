#!/usr/bin/env bash
# GitHub signal for the Dynamo TL commands.
# Usage: gh-dynamo.sh tp-wip [file...]
#   tp-wip   [file...]     open PRs by the tp_ slot-migration owners
#                          (DYNAMO_TL_TP_OWNERS, required) with their
#                          torch/_dynamo files; given files, only PRs touching one
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/config.env" ] && . "$ROOT/config.env"
GH_REPO="pytorch/pytorch"
cmd="${1:-}"; shift || true
case "$cmd" in
  tp-wip)
    [ -n "${DYNAMO_TL_TP_OWNERS:-}" ] || { echo "set DYNAMO_TL_TP_OWNERS to the GitHub logins of the tp_ slot-migration PR authors" >&2; exit 2; }
    for o in $DYNAMO_TL_TP_OWNERS; do
      gh pr list --repo "$GH_REPO" --author "$o" --state open --limit 60 \
        --json number,title,isDraft,files \
        --jq '.[] | "#\(.number)|draft=\(.isDraft)|\(.title)|" + ([.files[].path | select(startswith("torch/_dynamo"))] | join(","))'
    done | if [ $# -gt 0 ]; then grep -F -f <(printf '%s\n' "$@") || true; else cat; fi ;;
  *)
    echo "unknown command: $cmd" >&2; exit 2 ;;
esac
