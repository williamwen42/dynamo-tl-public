#!/usr/bin/env bash
# Seed machine-local config (gitignored) if missing. Runs from the plugin's
# SessionStart hook. Idempotent.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$REPO/config.env" ] || cp "$REPO/config.template.env" "$REPO/config.env"
