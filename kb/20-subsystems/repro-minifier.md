# Repro / Minifier

The tooling that turns a `torch.compile` failure (crash or wrong numerics) into a
small standalone `repro.py` and, optionally, delta-debugs it down to a minimal
failing FX graph via `functorch.compile.minifier`. Three insertion points, keyed
by *what layer* you want to blame: after Dynamo (Dynamo/AOTAutograd bugs), after
AOTAutograd (Inductor bugs), and AOTI (AOTInductor packaging bugs). Lines drift;
re-verify.

_Verified 2026-09-17 against pytorch `e52fd8ff975`. `backend_aot_accuracy_fails`
(after_aot.py:1151) is a `functools.partial`, not a `def`, so a `def` grep for it
returns nothing - see Open questions._

## Purpose

- Capture the exact FX GraphModule + example inputs at the moment of failure and
  serialize them to a runnable script (`generate_*_repro_string`).
- Optionally minimize via `functorch.compile.minifier` (delta debugging over graph
  nodes), guided by a `module_fails` predicate that must reproduce the *same*
  failure.
- Two failure modes: an *error* (exception/segfault during compile or run) and an
  *accuracy* divergence (compiled numerics differ from eager, judged against an
  fp64 reference). See backends.md for the `*_error_TESTING_ONLY` backends that
  inject bugs to exercise this path.

## Insertion points (where the wrapper is installed)

Both wrappers are decorators over the real compiler_fn; they run the compile,
catch failures, and dump/minify per `repro_level`.

- **after_dynamo**: `WrapBackendDebug` (after_dynamo.py:85), built by
  `wrap_backend_debug` (after_dynamo.py:168). Installed in
  `eval_frame.get_compiler_fn` (eval_frame.py:1625; `lookup_backend` :1643, wrap
  :1645) - i.e. it wraps the resolved backend before it becomes
  `OutputGraph.compiler_fn`. Sees the raw Dynamo FX GraphModule with fake example
  inputs; backend-agnostic, so it catches AOTAutograd-tracing bugs too
  (after_dynamo.py:171-178). Active only when `config.repro_after == "dynamo"`
  (after_dynamo.py:110); otherwise passthrough (after_dynamo.py:162-163).
- **after_aot**: `wrap_compiler_debug` -> `debug_wrapper` (after_aot.py:287,300).
  Installed inside Inductor at `torch/_inductor/compile_fx.py:1082` (imported at
  :41) wrapping `_compile_fx_inner` with `compiler_name="inductor"`. Runs *after*
  AOTAutograd has functionalized + partitioned, so params are lifted to graph
  inputs and the graph serializes cleanly (docstring after_aot.py:287-298). Active
  only when `config.repro_after == "aot"`.
- **aoti**: `aot_inductor_minifier_wrapper` (torch/_inductor/debug.py:1533) wraps
  the AOTI compile+package call; gated by `config.aot_inductor.dump_aoti_minifier`
  (torch/_inductor/config.py:2590) and `config.aot_inductor.repro_level`
  (torch/_inductor/config.py:2597). Dumps via `repro/aoti.py:dump_to_minify`
  (imported torch/_inductor/debug.py:1541; called :1556 and :1594). Operates on an
  `ExportedProgram`, not a bare gm.

## REPRO_AFTER / REPRO_LEVEL semantics

- `config.repro_after` = env `TORCHDYNAMO_REPRO_AFTER`, default `None`
  (config.py:332). Legal values `{"dynamo","aot",None}` - both wrappers assert
  this (after_dynamo.py:105-108, after_aot.py:321-324). `None` = minifier off.
- `config.repro_level` = env `TORCHDYNAMO_REPRO_LEVEL`, default `2`
  (config.py:340). Semantics (comments config.py:334-339), applied identically in
  both wrappers:
  - **1** = dump the original graph to `repro.py` only, no minifier
    (after_dynamo.py:147-153 `dump_backend_state`; after_aot.py:334-339,441-446
    `dump_compiler_graph_state`, defined :936).
  - **2** = dump a `minifier_launcher.py` on failure (after_dynamo.py:154-159
    `dump_to_minify_after_dynamo`; after_aot.py:341-346,448-453 `dump_to_minify`,
    defined :977). Default.
  - **3** = *always* dump a minifier_launcher up front, before running. Meant for
    segfaults where you can't catch the failure (after_dynamo.py:120-121;
    after_aot.py:384-389 "Always dump the original module in case we have
    segfaults").
  - **4** = accuracy mode: run the compiled graph, compare vs eager/fp64, dump +
    minify only if accuracy fails and raise `AccuracyError`
    (after_dynamo.py:124-138; after_aot.py:393-420).
- AOTI has its own parallel `config.aot_inductor.repro_level` with the same 1/2/3/4
  meaning (torch/_inductor/debug.py:1554,1561,1606) and env `AOTINDUCTOR_REPRO_LEVEL`
  (torch/_inductor/config.py:2597).
- Level-4 after_aot only supports Inductor: raises `NotImplementedError` for any
  other backend (after_aot.py:393-397).

## Error vs accuracy minification (+ fp64 reference)

Two distinct `module_fails` predicates decide "does this reduced graph still
fail?" during delta debugging.

- **Error path**: run eager gm (sanity), compile, run compiled; a raised exception
  == failure.
  - after_dynamo: `dynamo_minifier_backend` (after_dynamo.py:326) drives
    `functorch minifier` with `backend_fails` (after_dynamo.py:405). To avoid the
    minifier chasing a *different* error, `backend_fails` compares the new
    exception string to the original via `difflib.SequenceMatcher(...).ratio() >
    0.5` (import :422, test :431).
  - after_aot: `inductor_fails` (after_aot.py:1078); optional `check_str` requires
    the error repr to contain a given substring (after_aot.py:1117).
    `isolate_fails` (after_aot.py:1001) re-runs each candidate in a *subprocess*
    (`--isolate`, default on) so segfaults/state leaks don't kill the driver;
    inverts exit code via the `minifier-query` subcommand
    (`repro_minifier_query` after_aot.py:1351).
- **Accuracy path**: compiled output is compared to eager, refereed by an fp64
  reference.
  - after_dynamo: `dynamo_accuracy_minifier_backend` (after_dynamo.py:371), sets
    `gm.eval()` to remove randomness (after_dynamo.py:379), predicate is
    `_accuracy_fails` -> `backend_accuracy_fails` (after_dynamo.py:71-82).
  - after_aot: `inductor_accuracy_fails` (after_aot.py:1124). The `ACCURACY_FAILS`
    table (after_aot.py:1338-1348) maps subcommand accuracy modes to predicates:
    `""` -> `inductor_fails` (error mode), `"accuracy"` ->
    `inductor_accuracy_fails(require_fp64=True, ignore_non_fp=True)` (conservative:
    only minify on meaningful fp divergence), `"strict_accuracy"` -> plain
    `inductor_accuracy_fails` (minify on ANY divergence incl. int/bool). The
    inline comment (after_aot.py:1340-1345) and the `run_repro` help text
    (after_aot.py:1690-1700) explain why strict is a footgun: the minifier can
    fixate on a transient int/bool divergence (e.g. ReLU boundary) that isn't the
    real cause.

- **fp64 reference methodology** (`same_two_models`, debug_utils.py:631):
  1. Run eager gm -> `ref` (debug_utils.py:650).
  2. If `config.same_two_models_use_fp64` (default True, config.py:370), deepcopy
     gm, `cast_to_fp64` (debug_utils.py:747 -> `cast_to`) casts model + fp
     inputs to float64 AND rewrites in-graph dtype args to fp64
     (`cast_dtype_args_to_fp64` :689), run -> `fp64_ref` (debug_utils.py:652-664).
     `require_fp64=True` turns a failure to produce fp64 into a hard error
     (debug_utils.py:660-663).
  3. Run compiled -> `res`; an exception here returns "same" (True) because it's an
     unrelated failure, not an accuracy bug (debug_utils.py:666-676).
  4. `same(ref, res, fp64_ref, tol=repro_tolerance, ...)`
     (torch/_dynamo/utils.py:3676) does the RMSE test:
     `ref_error = rmse(fp64_ref, ref)` (:3878), `res_error = rmse(fp64_ref, res)`
     (:3885), passes iff `res_error <= multiplier*ref_error + tol/10` (:3924);
     `rmse` is defined at :3660. Rationale: compiling often *improves* accuracy vs
     eager, so an absolute allclose vs eager gives false positives; the test only
     fails when the compiled result is meaningfully *further* from the fp64
     "truth" than eager is.
- `repro_tolerance` = 1e-3 (config.py:356). `repro_forward_only`
  (TORCHDYNAMO_REPRO_FORWARD_ONLY, config.py:351) skips backward;
  `repro_ignore_non_fp` (config.py:363) drops non-fp outputs to avoid quantizing fp
  error into int/bool error.

## Key helpers (debug_utils.py unless noted)

- `minifier_dir()` :157 - `<debug_dir>/minifier`; all checkpoints + the launcher
  live under it. `get_minifier_repro_path()` :563 = `.../minifier_launcher.py`.
- `helper_for_dump_minify(contents)` :567 - writes the launcher (and a buck target
  under fbcode).
- `NNModuleToString.convert(gm)` :173 - serializes the GraphModule to a `Repro`
  nn.Module source string; `can_convert_to_string` gates the string-vs-tarfile
  path (after_dynamo.py:290). `allow_unsafe_repr=True` used by after_aot/aoti
  (after_aot.py:756, aoti.py:132).
- `InputWriter` :982 / `InputReader` :848 / `NopInputReader` :813 - serialize
  example inputs. Writer emits `load_args(reader)` lines (`.tensor`/`.symint`/
  `.const`/`.opaque`/`.generator`/`.unsupported`); NopInputReader is a first pass
  to size the tqdm bar, then InputReader materializes with a `save_dir`
  (after_aot.py:1277 and the `save_dir=save_dir` sites :896, :1024). Tensors
  optionally stored on disk under `save_dir`.
- `run_fwd_maybe_bwd(gm, args, only_fwd, disable_clone)` :599 - the canonical
  "exercise the graph" fn; honors the `_boxed_call` calling convention.
- `same_two_models` :631, `backend_accuracy_fails` :753, `cast_to_fp64` :747,
  `cast_dtype_args_to_fp64` :689 - accuracy machinery (above).
- `clone_inputs_retaining_gradness` :586 - clones inputs but force-sets
  requires_grad (minifier tensors are all leaves).
- Repro string builders: `generate_dynamo_fx_repro_string` (after_dynamo.py:187),
  `generate_compiler_repro_string` (after_aot.py:541),
  `generate_compiler_repro_exported_program` (aoti.py:240). Shared config/env
  emission via `generate_config_string`/`generate_env_vars_string`
  (debug_utils.py:529,497).
- Repro entry points inside the generated script: `run_repro` - after_dynamo.py:554
  (subcommands run/minify, dispatched by `repro_run` :503 / `repro_minify` :469),
  after_aot.py:1608 (run/minify/analyze/get_args/minifier-query), aoti.py:485
  (run/minify/get_args).
- `repro_analyze` (after_aot.py:1409) - accuracy *localizer*: saves inductor +
  fp64 intermediates via `intermediate_hook`, then interps the eager graph and
  reports the first node where `same(...)` diverges ("DIVERGED at ...").

## Data flow (connections)

- **backends** (backends.md): after_dynamo wraps the *resolved* backend from
  `lookup_backend` (eval_frame.py:1643) before it becomes
  `OutputGraph.compiler_fn`. The minifier backends `dynamo_minifier_backend` /
  `dynamo_accuracy_minifier_backend` are registered via `register_debug_backend`
  (after_dynamo.py:326,371) and resolved by name in the generated script's
  `repro_minify` (after_dynamo.py:469). The `*_error_TESTING_ONLY` bug-inject
  backends (backends.md, torch/_dynamo/backends/debugging.py:553,563,575,588)
  exist specifically to test this subsystem. after_aot lives *inside* Inductor's
  compile_fx, downstream of the AOTAutograd wrapper (common.py).
- **recompilation** (recompilation.md): the wrapper sits on the compile path
  (`_call_user_compiler` -> backend), so it only fires during an actual
  (re)compile, once per compiled graph. `deferred_for_real_inputs`
  (after_aot.py:353) defers real-input execution + accuracy check to first *call*
  because AOTAutograd hands the backend fake tensors; it also sets
  `config.patch(repro_after=None)` before recursing so a compile triggered *inside*
  the accuracy check doesn't recursively minify (after_aot.py:365, mirrored in
  `repro_minify` after_aot.py:1390).
- The generated `minifier_launcher.py` re-enters this module: after_dynamo
  `run_repro` re-runs under `torch._dynamo.optimize(minifier_backend)`; after_aot
  `run_repro` re-traces the `Repro` module via `make_fx` (`repro_common`
  after_aot.py:1248, `make_fx` call :1292) and calls `compile_fx_inner` directly.

## Invariants / footguns

- `repro_after` must be one of `{"dynamo","aot",None}` - asserted in both wrappers
  (after_dynamo.py:105-108, after_aot.py:321-324). Set via env, not usually in
  code.
- The minifier can wander toward a *different* bug. Guardrails: error-string
  similarity >0.5 (after_dynamo.py:431) and `--check-str` substring match
  (after_aot.py:1117, aoti.py:460). Always pass `check_str` for a specific crash.
- Accuracy predicates *swallow* unrelated exceptions and treat the graph as
  passing/non-failing (`same_two_models` returns True on compiled-run exception,
  debug_utils.py:666-676; `backend_accuracy_fails` logs and returns False,
  debug_utils.py:774-782) - so a crash mid-accuracy-minify silently prunes that
  branch rather than aborting.
- fp64 reference costs ~2x memory; disable with
  `config.same_two_models_use_fp64=False` (config.py:370) if OOMing, at the
  cost of a weaker (eager-only) accuracy test.
- Accuracy runs force `.eval()` to remove dropout/BN randomness
  (after_dynamo.py:379; `repro_run` does `mod.eval()` AND `opt_mod.eval()`
  after_dynamo.py:507-508); a repro that only fails in train mode won't reproduce.
- Level 3 dumps *before* running (segfault insurance); levels 1/2/4 dump only on
  the actual failure. A segfault at level 1/2 leaves nothing.
- after_aot repro graphs must have NO parameters (all lifted to inputs by
  AOTAutograd) - `repro_common` raises `AssertionError("Repro graph should not
  have any parameters")` (after_aot.py:1248-1252). Buffers >
  `MAX_CONSTANT_NUMEL_INLINE` (=4, debug_utils.py:166) are NOT serialized; random
  data is substituted (after_aot.py:1255-1260, which points the reader at
  pytorch/pytorch#100468) - can hide data-dependent bugs.
- after_dynamo minifier passes SymInt *hints* (concrete ints) as real inputs while
  the graph still has SymInt placeholders - a known inconsistency, still flagged
  in-tree as a `TODO` (after_dynamo.py:333-338).
- `--isolate` (after_aot, default on, flag declared :1758) runs each candidate in a
  subprocess; failure == nonzero exit (`return p.returncode != 0`,
  after_aot.py:1070). `--no-isolate` is faster but shared state / a segfault can
  corrupt the whole run.
- AOTI minifier skips graphs that fail *export* (not AOTI) by returning None from
  `export_for_aoti_minifier` so the minifier keeps searching (aoti.py:356-393);
  `minifier_export_mode` picks strict(dynamo)/non-strict(python) export
  (aoti.py:412-416).
- `BackwardState` in graph inputs disables repro generation entirely
  (after_aot.py:876-882).

## Open questions

- How `repro_analyze`'s intermediate-hook divergence localizer interacts with
  dynamic shapes / symbolic tracing (`_get_compile_args` symbolic vs real path,
  after_aot.py:1300) - only skimmed.
- `_build_symbolic_wrapper` (after_aot.py:1159) reconstructs free/derived symint
  relationships but is currently unused by `repro_common`. The in-tree note at
  after_aot.py:1289-1291 says it is deliberately skipped - *"free and derived
  symints, but the arg reordering is fragile across different graph structures so
  we skip it for now"*. So it is parked scaffolding with a stated reason, not dead
  code nobody noticed. Still open: whether anything else calls it.
- Exact `minifier` (functorch.compile) delta-debugging algorithm (granularity,
  offload-to-disk, sanity check) is external to _dynamo; not covered here.
- Whether after_dynamo level-4 accuracy correctly handles backward-only accuracy
  bugs given `repro_forward_only` defaults off but many predicates pass
  `only_fwd=True`. `backend_aot_accuracy_fails` is not a function but
  `functools.partial(backend_accuracy_fails, only_fwd=True)`
  (after_aot.py:1151), called unconditionally by `inductor_accuracy_fails`
  (after_aot.py:1142). **So the after_aot accuracy predicate is hard-wired
  forward-only regardless of `repro_forward_only`**.
