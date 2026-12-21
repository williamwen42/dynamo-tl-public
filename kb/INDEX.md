# Dynamo KB Index

Read this FIRST. It is small on purpose: skim it, then open only
the specific files a task/delta actually touches instead of re-reading the whole
KB. Keep this index one line per file.

## Core (architecture and invariants)

- [00-overview.md](00-overview.md) - architecture, entry points, compile pipeline
- [10-invariants.md](10-invariants.md) - invariants that must hold + footguns
- [15-conventions.md](15-conventions.md) - how NEW code must be written (impl follows, review checks)
- [20-subsystems/](20-subsystems/) - deep dives, one file per subsystem (see its README)
- [20-subsystems/trace-rules.md](20-subsystems/trace-rules.md) - individual-function manual rules vs disable decorators, cached resolution, and separate NGB eligibility policy

## Current work
- [90-state-of-dynamo.md](90-state-of-dynamo.md) - WIP, landed, risks, workstream rationale (not shipped populated)

## References (the "why" behind the code)
- [30-references.md](30-references.md) - curated PUBLIC docs (pytorch.org, dev-discuss, ASPLOS paper, missing manual)

## Conventions
- Code is cited as `path:line`. Unconfirmed claims are marked `UNVERIFIED`.
- pytorch repo (read-only unless a spawned impl agent is tasked):
  $PYTORCH_REPO (your local checkout; set in ../config.env)
