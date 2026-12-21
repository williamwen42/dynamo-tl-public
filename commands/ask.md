---
description: Ask the Dynamo TL a question. Answers from the file-backed KB with path:line citations, and states a caveat when a needed doc is missing or drift-flagged.
argument-hint: <your Dynamo question>
---

Read `~/.claude/dynamo-tl/preferences.local.md` if present before starting.
Apply `All commands` and `ask` preferences to workflow and presentation;
current user instructions and required policy, verification, and mode gates
take precedence. Otherwise use the defaults below. Pass applicable preferences
to delegated agents.

Answer this TorchDynamo question using the Dynamo TL knowledge base at
`~/.claude/dynamo-tl/kb` (read `INDEX.md` first to route):

$ARGUMENTS

## KB freshness

The KB is a static snapshot: do not pull, sync, learn, or commit. Decide cheaply
whether it can answer this:

1. **Current / in-flight question** (what's landing, roadmap, who owns X, recent
   reverts): answer from `90-state-of-dynamo.md` if it has content, and note the
   snapshot may be out of date; if it is empty, say so.

2. **How-a-subsystem-works question**:
   - If NO `kb/20-subsystems/` doc covers it (a genuine gap): answer from what is
     present and state the gap.
   - Else if `~/.claude/dynamo-tl/bin/check-drift.sh` flags that doc as drifted:
     answer from the existing doc, but note it is drift-flagged (and say whether
     the answer depends on the changed files).

3. **Otherwise** answer directly from the KB.

## Answer

Delegate the synthesis to the **`dynamo-tl:dynamo-tl`** agent (pass it the
question plus any gap or drift caveat). Then give the user the answer with
`path:line` citations, distinguishing KB-backed/verified from inferred, and state
any gap or drift caveat.
