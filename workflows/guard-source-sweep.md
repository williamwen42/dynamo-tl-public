# Guard and source sweep (required checks)

Read through the CONSUMERS step of the VT/source gate
(`workflows/probe-evidence.md`) when a change adds or hand-installs a guard,
guards a new kind of source, adds a source category, or returns a tracker or
source outside the builder. These are required checks, not optional
investigation, so the pacing stop does not skip them. Probe each row that
applies; a row the PR cannot reach gets a one-line reason.

- Precompile: the guard's entry in the guard-type sets (`_guard_facts.py`;
  `precompile_package.py` on older bases). Save, load in a fresh process, and
  check that the guard still fires and that every global its source names exists
  after the load. Saving can itself change the state a guard describes, such as
  creating an instance dict. Look for inputs main saved that the PR now refuses
  with a `PackageError`.
- `nested_compile_region`: `find_reuse_match` (`variables/invoke_subgraph.py`)
  reusing a subgraph specialized on the guarded property when it differs between
  calls. A source returned on a fast path and never recorded as traced is
  invisible to that check.
- Constant sources: `assume_constant_result` return values, classes included,
  that reach the new guard.
- Containers: a reordered dict, a nested mutable child, and a cyclic value reach
  the guard and give a cache miss or a clean graph break.
- Aliasing: one object passed as two arguments still gets `DUPLICATE_INPUT`.
- Install path: a `recompile_hint` like sibling guards; lambda guards deduplicated
  through `already_added_code_parts`; non-str keys (bytes under `python -bb`) in
  source-name caches and the C++ accessor `repr`.
