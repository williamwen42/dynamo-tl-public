# Dynamo TL Agent

A file-backed "tech lead" for TorchDynamo: a Markdown knowledge base (KB) about
Dynamo's architecture, invariants and conventions, plus subagents and commands
that ground their answers, fixes and reviews in it with `path:line` citations.

This whole directory is a self-contained git repo *and* a Claude Code plugin
(its own single-plugin marketplace). Clone it to `~/.claude/dynamo-tl` and
register it in your settings (see Install) - no install script, no symlinks.

## Commands

Three slash commands, namespaced `/dynamo-tl:<name>`:

- **`/dynamo-tl:ask <question>`** - ask how a Dynamo subsystem works, what an
  invariant means, how to approach a change, etc. Answers from the KB with
  `path:line` citations, distinguishing verified facts from inferred, and says so
  when the KB has a gap or a drift-flagged doc. Read-only.
- **`/dynamo-tl:review-pr <PR # / URL | omit = working diff>`** - review a PyTorch
  change with the general `pr-review` rubric PLUS the KB's Dynamo invariants, a
  per-hunk coverage sweep, and an in-flight-interference check. Delegates the deep
  review to the `dynamo-review` agent and (for behavioral findings on a prebuilt
  checkout) verifies them with `dynamo-verify`. Localized low-risk changes use a
  bounded review with one fresh reviewer and focused checks; semantic or shared
  contract changes use the full review. Ends with a single `VERDICT:` line.
- **`/dynamo-tl:fix <task>`** - drive a well-scoped Dynamo change end-to-end:
  reproduce -> root-cause -> fix (spawns the `dynamo-impl` agent) -> verify against a
  concrete metric -> review (`dynamo-review`), iterating impl<->review until a review
  is clean. Leaves the change **STAGED** - never auto-commits or pushes.

To address findings on your own PR, use `/dynamo-tl:fix` with the findings.
It tests the changes and runs a fresh independent review after each round.
If you edit the code yourself, run `/dynamo-tl:review-pr` on the revised PR
or working diff.

For automated review agents only, `/dynamo-tl:review-pr-oneshot <PR # / URL>`
runs the same review end to end with no stops: it applies the default dispositions
without asking and ends with one report plus a validated, unposted review payload.
It is not recommended for interactive use; people should run `/dynamo-tl:review-pr`.
Launchers using `claude -p` should set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0`:
by default it stops background subagents 10 minutes after the last turn, which can
end a review with no report.

These commands use four internal subagents - `dynamo-tl` (orchestrator),
`dynamo-impl` (implementer), `dynamo-review` (reviewer), `dynamo-verify` (runs a
repro to confirm/refute a behavioral finding) - all KB-preloaded.

## Layout

```
~/.claude/dynamo-tl/            <- git repo root = plugin root (source "./")
  .claude-plugin/
    marketplace.json     <- one-plugin marketplace manifest
    plugin.json          <- declares agents, commands, and the SessionStart hook
  README.md              <- this file (the contract)
  config.env             <- machine-local config (gitignored): PYTORCH_REPO,
                            optional PYTORCH_SYNC_REPO, optional PYTORCH_PYTHON,
                            DYNAMO_TL_TP_OWNERS (needed by gh-dynamo.sh tp-wip)
  config.template.env    <- config template seeded by bin/seed.sh
  preferences.local.md   <- optional personal workflow/presentation preferences (gitignored)
  agents/                <- subagent definitions (loaded by the plugin)
    dynamo-tl.md           orchestrator (spawns children; used by ask)
    dynamo-impl.md         implementer, preloads the KB
    dynamo-review.md       reviewer, preloads the KB
    dynamo-verify.md       runs a repro on a PREBUILT checkout to confirm/refute a behavioral finding
  commands/              <- slash commands (loaded by the plugin; namespaced /dynamo-tl:*)
    ask.md                 /dynamo-tl:ask - front door to the agent
    fix.md                 /dynamo-tl:fix - manager loop for real code changes (repro->fix->verify->review); spawns dynamo-impl
    review-pr.md           /dynamo-tl:review-pr - pr-review rubric + KB Dynamo invariants
    review-pr-oneshot.md   /dynamo-tl:review-pr-oneshot - review-pr with no stops, for automated review agents only
  workflows/             <- review-pr sub-steps loaded only when needed
    fix-shape.md           is a change too complicated or too specific? (review and fix)
    review-gates.md        FIX-GATE rounds, delta gates, suggested-patch routing
    review-posting.md      step 9: render and post a PENDING GitHub review payload
    review-dispositions.md step 7: default keep/cut per finding class, and posture
    probe-evidence.md      what closes a behavioral coverage row; the VT/source gate
    guard-source-sweep.md  consumers to probe when a change adds a guard or source
  kb/                    <- the knowledge base (the agent's long-term memory)
    INDEX.md               read first; keeps re-reads cheap
    00-overview.md         architecture + entry points
    10-invariants.md       invariants / footguns that must stay true
    15-conventions.md      how NEW code must be written (impl follows, review checks)
    20-subsystems/         one file per subsystem (guards, symbolic_convert, ...)
    30-references.md       curated public docs
    90-state-of-dynamo.md  current WIP (ships empty)
  verified.json          <- per-doc pytorch SHA baselines for drift detection
  bin/                   <- gh-dynamo.sh (`tp-wip`: tp_ overlap query), check-drift.sh,
                            seed.sh, make-review-payload.py
```

## Prerequisites

- **Claude Code** (this is a Claude Code plugin), then register it (see Install).
- On `PATH`: **`git`**, **`gh`** (GitHub CLI, authenticated - `gh auth login`),
  **`jq`**, **`python3`**. `gh` fetches PRs and review threads and powers the
  live tp_ overlap query; `jq` is used by `review-pr`.
- A **pytorch checkout**:
  - *fix / verify* need an **editable/develop** install (`pip install -e .`) whose
    interpreter's `import torch` resolves to that checkout, so Python-only
    `torch/_dynamo` edits take effect with no rebuild. They DERIVE that checkout
    from the session interpreter; `PYTORCH_REPO` is only a fallback.
  - *drift check* (optional): an ISOLATED read-only clone at `PYTORCH_SYNC_REPO`
    (`git clone https://github.com/pytorch/pytorch <path>`) that you keep near
    origin/main; falls back to `PYTORCH_REPO`.

## Install

Clone to the expected path (the agents/commands reference the KB by absolute path
under `~/.claude/dynamo-tl`), then register the plugin in `~/.claude/settings.json`:

```
git clone <this-repo> ~/.claude/dynamo-tl
```
```jsonc
// ~/.claude/settings.json (merge with existing)
{
  "extraKnownMarketplaces": {
    "dynamo-tl": { "source": { "source": "directory", "path": "/home/<you>/.claude/dynamo-tl" } }
  },
  "enabledPlugins": { "dynamo-tl@dynamo-tl": true }
}
```

Then reload (open `/plugin`, or restart Claude Code). The plugin loads the
`dynamo-tl`/`dynamo-impl`/`dynamo-review`/`dynamo-verify` agents and the
`/dynamo-tl:ask|fix|review-pr` commands, and its `SessionStart` hook runs
`bin/seed.sh` to create `config.env` on first run.
Configure `config.env`: `PYTORCH_REPO` is a FALLBACK checkout (fix/verify normally
DERIVE the edit/run checkout from the session interpreter's `torch.__file__`, so
they follow whatever env you invoke them in); optionally set `PYTORCH_SYNC_REPO`
to an ISOLATED read-only pytorch mirror that `bin/check-drift.sh` reads, so drift
is measured against upstream without touching your working tree (keep it current
yourself; nothing updates it). The KB and bin are used in place.


## Personal preferences

Each command reads the optional, gitignored file
`~/.claude/dynamo-tl/preferences.local.md` before starting. It is plain Markdown
with up to four sections: `All commands` (shared) and `ask`, `fix`, `review-pr`
(command-specific). Use it to customize workflow and presentation; current user
instructions and required policy, verification, and mode gates still take
precedence. Applicable preferences are passed to delegated agents. Without the
file, or with an empty section, the command defaults apply.

For example, a `review-pr` preference can request a manual walkthrough of one
finding at a time, showing the repro, observed output, and suggested fix before
choosing Request Changes, Comment, or Approve. Inline comment length and format
can be customized in the same section; detailed verification records stay in the
local engineering report.

## Updating

The KB and prompts are a static snapshot. Nothing updates on its own: the
commands never pull, sync, rewrite the KB, or commit. When you want a newer
release, `git pull` in `~/.claude/dynamo-tl`.

Releases are published periodically. Pull requests are not accepted.

## KB accuracy (drift caveat)

The deep-dive docs cite `path:line`, which goes stale as the code changes.
`verified.json` records the pytorch commit each doc was last verified against
(per-doc, so one doc's baseline doesn't hide drift in others).
`bin/check-drift.sh` diffs each doc's cited files since its baseline and prints a
ranked list of likely-stale docs. Cheap (git+grep, no code reading). The commands
consult it and, when a doc they rely on is drift-flagged, say the KB may
be slightly stale there; a missing doc is reported as a gap. Treat drift-flagged
citations as pointers to check, not as fact.

Every claim about code should cite `path:line`. The pytorch checkout
(`$PYTORCH_REPO`) stays untouched unless `fix` is driving a change.

## License

See `LICENSE`.
