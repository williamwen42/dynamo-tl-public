# Frame entry + caching / recompilation

> The outermost layer of the compile pipeline: how a Python frame reaches
> Dynamo, how the per-code-object cache is keyed/checked, and how guard failure
> or cache-limit policy drives recompile vs eager fallback.
> Files: `torch/_dynamo/eval_frame.py` (runtime PEP 523 hook install + contexts),
> `torch/_dynamo/convert_frame.py` (the compile orchestration + error handling),
> `torch/_dynamo/cache_size.py` (recompile-limit policy),
> `torch/_dynamo/pgo.py` (profile-guided automatic-dynamic decisions),
> C runtime `torch/csrc/dynamo/eval_frame_cpp.cpp` + `cache_entry.*` +
> `extra_state.*` (the actual cache + guard eval, mostly out of scope here).
>
> Last verified against pytorch `e04a100be42` (2026-10-22); later dated notes carry their own pins.
> Line numbers drift; re-verify before quoting.

## Purpose

Every Python frame runs through a custom CPython eval-frame function
(PEP 523). For a frame Dynamo cares about, the C hook walks that code object's
cache line of `CacheEntry`s (each = one guard tree + one compiled code object),
runs the guards, and on a hit executes the cached code. On a miss it calls back
into Python (`convert_frame`) to trace + compile, producing a new `CacheEntry`.
Guard failure across all existing entries is exactly what triggers a recompile;
`cache_size.py` bounds how many recompiles are allowed before falling back to
eager. `pgo.py` remembers, across compiles/runs, which sizes varied so the next
compile can start dynamic instead of re-specializing.

## The frame-eval entry (eval_frame.py)

This file owns both wrapper construction when `torch.compile` / a decorator is
applied and activation of the eval-frame hook when that wrapper is called;
per-frame tracing and compile-time logic live in convert_frame.py
(`eval_frame.py:15-17`).

- The hook is a C function installed via `set_eval_frame` /
  `_maybe_set_eval_frame` (imported from `torch._C._dynamo.eval_frame`,
  `eval_frame.py:63`; wrapper gated by a justknob `eval_frame.py:173-185`).
  Callback semantics (see C side): `None` = Dynamo disabled, `Py_False` =
  run-only (check cache, never compile), a callable = full Dynamo.
- `_TorchDynamoContext` (`eval_frame.py:961`) is the base of all torch.compile
  contexts. `.callback` is the actual callback (a `CatchErrorsWrapper`).
  `__enter__` (`eval_frame.py:1044`) saves the prior callback and installs
  `_maybe_set_eval_frame(_callback_from_stance(self.callback))`, and also swaps
  in the stance's `skip_guard_eval_unsafe` (`:1053-1054`); `__exit__`
  (`eval_frame.py:1058`) restores both (`:1067`).
- For an ordinary callable, `__call__` (`eval_frame.py:1075`) constructs and
  returns `compile_wrapper` (`eval_frame.py:1249`); that construction does not
  trace a frame. When invoked, the wrapper installs the callback (`:1348`),
  calls `fn(*args, **kwargs)` (`:1363`), and restores the prior callback in its
  outer `finally` (`:1426`). The C hook then triggers per-frame compilation on
  an eligible cache miss. `torch.compile()` does perform eager setup before
  returning the wrapper - backend resolution and Inductor cache-key prefetch at
  `torch/__init__.py:3338-3349` - before applying `optimize(...)(model)` at
  `:3351-3360`; "lazy" here means Dynamo frame tracing and backend graph
  compilation, not literally zero work at `torch.compile()` time.
- A class object takes a distinct early branch before caching-precompile tries
  to inspect a function code object: Dynamo replaces `cls.__call__` with its
  wrapper (using `wrap_inline` when the callable has no `__code__`), and for an
  `nn.Module` class also wraps `_call_impl` because module tracing inlines it
  directly (`eval_frame.py:1079-1092`). This is class mutation, unlike the
  instance-level `OptimizedModule` path below.
- For an `nn.Module` instance, the same `__call__` returns a new
  `OptimizedModule` (`eval_frame.py:1158-1186`; class at `:562`). Its
  `_initialize` binds the wrapper's `forward` to a compile wrapper around the
  original module's `__call__`, or around `wrap_inline(original_module)` for a
  skipped/top-wrapped entry (`eval_frame.py:631-643`). It does **not** rewrite
  every method: `OptimizedModule.__getattr__` delegates other attributes back
  to the original module (`eval_frame.py:747-750`), so a standalone
  `optimized.inverse(...)` remains an eager call unless explicitly compiled.
  Conversely, "only forward is compiled" is too narrow: the public contract is
  to attempt eligible frames executed in the compiled region
  (`torch/__init__.py:3134-3143`), and Dynamo traces the target function plus
  nested calls into graphs / residual bytecode
  (`docs/source/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.md:22-26`).
  A helper reached from the module call may therefore be inlined/traced; it is
  not replaced as a separately compiled method for later standalone calls.
- `nn.Module.compile()` is a different in-place entry point: it assigns
  `self._compiled_call_impl = torch.compile(self._call_impl, ...)`
  (`torch/nn/modules/module.py:3057-3066`), and `_wrapped_call_impl` selects that
  callable on subsequent module calls (`torch/nn/modules/module.py:1783-1787`).
  The programming model recommends this form for a top-level module and notes
  that nested module calls are already traced
  (`docs/source/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.md:53-77`).
- Top-level builtins/polyfills are wrapped via `external_utils.wrap_inline`
  (`eval_frame.py:1213`, `:1236`; also `:640` for `OptimizedModule.forward`).
  `compile_wrapper` manages isolate-recompiles and skip-guard-eval thread-locals
  around the call (`eval_frame.py:1324-1336`, restored at `:1410-1415`).
- Subclasses: `OptimizeContext` (`eval_frame.py:1495`), `RunOnlyContext`
  (callback=`False`, `eval_frame.py:1576`), `DisableContext`
  (callback=`None`, `eval_frame.py:1588`).
- `_callback_from_stance` (`eval_frame.py:410`) rewrites the callback per the
  global `DynamoStance`: `force_backend` wraps a new compiler
  (`eval_frame.py:419-421`), `eager_on_recompile` -> `False` (run-only,
  `:435`), `fail_on_recompile` returns `_FailOnRecompileCallback(callback)`
  (class `eval_frame.py:302`, returned at `:441`; #198557), which raises with recompile reasons. An installed
  precompile artifact binds its subclass `_RefuseRecompileCallback` (`:377`) once, and
  `_callback_from_stance` keeps it under every compiling stance: `force_eager` -> `None`,
  `eager_on_recompile` -> `False`, else the bound callback (`:411-417`).
  [10-22] `_FailOnRecompileCallback.__call__` (`:317-369`) now does three things before raising:
  - It calls the `_serve_miss` hook first (`:322-323`). `_RefuseRecompileCallback._serve_miss` (`:400-407`) runs a
    frame in its `eager_codes` eagerly (`apply_to_code=False`) instead of raising: one that Dynamo gave up on during
    capture (#201314).
  - It skips frames that `trace_rules.check` rejects or that have no tensor (`:324-327`).
  - It skips a frame whose caller is a `disable(recursive=False)` wrapper via
    `convert_frame.nonrecursive_disable_skip` (`:332-335`; #198787), so that miss does not count as a recompile.
  **Two further stances** are handled in the same dispatch: `eager_then_compile` and
  `aot_eager_then_compile` route through `_create_delayed_compile_callback`
  (`eval_frame.py:424-430`).
- `optimize` (`eval_frame.py:1890`) -> `_optimize` (`1906`) ->
  `_optimize_catch_errors` (`1686`) wraps the compiler as
  `catch_errors_wrapper(convert_frame(compiler_fn, hooks))` and returns an
  `OptimizeContext`. `optimize_assert` / `_optimize_assert` (`2903`/`2916`) is
  the fullgraph/export path (`convert_frame_assert`, one_graph=True).
- `_create_wrapped_callback` (`eval_frame.py:446`): the standard callback is
  `CatchErrorsWrapper(ConvertFrame(compiler_fn, Hooks()))`
  (`convert_frame.catch_errors_wrapper(...)` at `:450`).
- `skip_code` (`eval_frame.py:3080`) sets a `FrameExecStrategy(SKIP, DEFAULT)`
  on a code object; `always_optimize_code_objects` (`eval_frame.py:156`) forces
  compile even without a tensor in-frame.
- `isolate_recompiles`: `_isolate_recompiles_id` (`eval_frame.py:1004-1005`) is a
  fresh int per ctx off the `_next_isolate_recompiles_id` counter
  (`eval_frame.py:153`), else `-1`; pushed via
  `set_eval_frame_isolate_recompiles_id` (imported `:64`) around the call. It
  partitions the cache into per-region buckets (see C `extra->cache_entry_map`),
  and the docstring at `eval_frame.py:539` names `opt._isolate_recompiles_id` as
  the way to get a region's bucket.
  **STRUCTURAL CHANGE 2026-10-01 (re-verified 2026-10-02):** #196637 (landed `fd23299d969`) made the C-side
  region id THREAD-LOCAL, along with `skip_guard_eval_unsafe` and the fullgraph count/error flags: they are
  `Py_tss_t` slots at `torch/csrc/dynamo/eval_frame.c:30-33`, and `eval_frame_cpp.cpp` reads them via accessors
  (`eval_frame_cpp.cpp:434`, `:442`, `:544`, `:554`, `:598`).
  Before this change, interleaved save/restore pairs from two threads could file one region's entries in another
  region's bucket, or turn guard eval off for other threads, even under the GIL. A new thread starts at the
  inactive defaults. See 10-invariants.
- Hooks into guard eval: `guard_error_hook` installed at `guards.py:7146`
  (`set_guard_error_hook`, imported from `eval_frame` at `guards.py:141`);
  `guard_complete_hook` (used by guard collectives / skip-guard-eval) set via
  decorators.

## The compile pipeline (convert_frame / _compile)

The callback the C hook actually calls is layered outside-in:

1. `CatchErrorsWrapper.__call__` (class `convert_frame.py:2646`, `__call__`
   `:2665`) - top gate. Skips if the frame already started executing
   (`has_started_execution`, `:2677-2679`, outcome at `:2703`), is a skipfile
   (`trace_rules.check`, `:2675`), `config.disable` (`:2696`, `:2707`), or a
   torch_dispatch mode is active (`:2681-2690`, and note the newer
   `config.inline_torch_dispatch_torch_compile` branch at `:2685` which walks
   the stack via `any_torch_dispatch_mode_on_stack` instead of the older
   non-infra test). Optionally hijacks the callback for DDPOptimizer (which
   takes `compile_lock` itself at `:2753`). Otherwise takes the global
   `compile_lock` + `_disable_current_modes()` and calls the inner backend
   (`convert_frame.py:2776-2781`).
2. `ConvertFrame.__call__` (class `convert_frame.py:2401`, `__call__` `:2428`) -
   error handling / eager fallback. Calls the inner `convert_frame_assert`; on
   exception decides suppress vs raise: `error_on_graph_break` set -> re-raise,
   `UncapturedHigherOrderOpError` -> raise, soft failures are
   `Unsupported`/`UserError`; if `not config.suppress_errors and not soft_fail`
   -> raise, else suppress and return a skip `ConvertFrameReturn`
   (`skip_reason="an error was suppressed during compilation"`,
   `convert_frame.py:2570-2572`). A `TorchDynamoException` carrying an explicit
   `frame_exec_strategy` **or** `apply_to_code=False` overrides the default
   fallback; without an explicit strategy the latter gets
   `FrameExecStrategy(SKIP, DEFAULT)`, and the exception's `apply_to_code` scope
   is preserved (`convert_frame.py:2559-2568`).
   [10-22] Two precompile arms were added here:
   - A `PrecompileError` (raised directly, or as a backend's `inner_exception`) is re-raised even under
     `suppress_errors` (`:2465-2468`), because `no_compilation()` violations must surface. `_compile` itself
     starts with `check_compilation_allowed("Dynamo graph compilation")` (`:1742`; #198942).
   - With a package attached, a soft `Unsupported`/`UserError` that skips the whole code object calls
     `package.record_eager_fallback(code)` (`:2533-2544`; #201314), so a load runs that frame eagerly too. A
     recompile-limit hit is NOT recorded: it sets RUN_ONLY and stays a coverage gap.
3. `ConvertFrameAssert.__call__` (class `convert_frame.py:624`, `__call__`
   `:654`) - per-frame setup. `increment_frame`; fetch region cache entries +
   total count (`_get_cache_entries_for_region` `:667`/`:672`,
   `_get_total_cache_entry_count` `:677`); `compute_cache_size` (`:678`); a long
   list of fast skips, each now returning a NAMED `skip_reason` string - already
   Dynamo-generated code (`:680-682`), TORCHDYNAMO_DEBUG_FUNCTION filter
   (`:689`), transformers/diffusers genexprs (`:700`), `__setattr__` (`:703`),
   `torch.optim.__init__` (`:708`), `exec()` frames (`:715`), namedtuple
   constructors (`:724`), `has_tensor_in_frame` (`:738-740`, helper at `:424`),
   non-recursive disable (`:749-750`, via `nonrecursive_disable_skip` `:406`, which skips only that frame,
   `apply_to_code=False`, and is shared with the `fail_on_recompile` callback since #198787); computes `compile_id`; then calls
   `_compile` under `compile_context` (+ optional `recompile_limit` config patch,
   `:781-812`).
   **Note the `skip_reason` strings are a newer, greppable surface** - they are
   the cheapest way to find out why a frame was never compiled.
4. `_compile` (`convert_frame.py:1711`) - the orchestrator (see below).

`get_compile_id` (`convert_frame.py:600`) builds `CompileId(frame_id,
frame_compile_id)`: `frame_id` from a global `FRAME_COUNTER` keyed off
`frame_state["_id"]` (`:603-606`), `frame_compile_id` from
`FRAME_COMPILE_COUNTER[frame_id]++` (`:611-612`). This is the `[frame_id/N]`
seen in logs; `frame_compile_id` counts recompiles of that frame.

`_compile` responsibilities:
- For the Inductor wrapper, starts one-time cache-key source hashing before the
  nested compile helpers so it overlaps Dynamo/AOTAutograd tracing
  (`convert_frame.py:1744-1749`).
- Enters metrics/chromium/`dynamo_timed(phase_name="entire_frame_compile")`
  contexts (`convert_frame.py:2043-2056`).
- Recompile-reason logging: if `is_recompilation(cache_size)` call
  `get_and_maybe_log_recompilation_reasons` over the region's entries
  (`convert_frame.py:2064-2077`); stashed into metrics.
- Cache-limit check: `exceeds_recompile_limit(cache_size, compile_id)`
  (`convert_frame.py:2089`). On exceed it warns, raises the "recompile limit
  exceeded" graph break via `raise_unimplemented_cache_limit_exceeded()`
  (`:2126-2127`), and: hard-fail (`FailOnRecompileLimitHit`) if
  `fail_on_recompile_limit_hit` (`:2129-2132`) or `one_graph` (`:2133-2136`),
  else set frame strategy to `RUN_ONLY` and re-raise
  (`convert_frame.py:2137-2142`) ->
  the frame falls back to reusing existing cache in run-only mode.
- `compile_inner` (called `convert_frame.py:2205`) does the real work; on
  success `put_code_state()` writes PGO (`:2216`).
- A large `finally` always logs `dynamo_compile` metrics (guard/graph counts,
  fail reason, restart reasons, timings, incl.
  `dynamo_compile_time_before_restart_us` `:2354`), then clears `dynamo_guards`
  and weakrefs (`:2379-2387`), and LAST runs a timed `gc.collect(1)` after nulling its own
  `tracer_output`/`output`/`output_graph`/`tracer` locals (`:2394-2398`). [10-22, #200970: it used to collect
  BEFORE the clear, while the OutputGraph/SideEffects cycle was still referenced, so the cycle survived into
  the oldest generation that `gc.collect(1)` never rescans and pinned the frame's real inputs.] Unknown
  exceptions are rewrapped as `InternalTorchDynamoError` (`:2281-2284`); a known allowlist
  (`Unsupported`, `BackendCompilerFailed`, `ConstraintViolationError`, ...) is
  re-raised as-is.

`compile_inner` / `_compile_inner` (`convert_frame.py:1757`/`1790`):
- Calls `compile_frame`, logs ORIGINAL/MODIFIED bytecode, runs bytecode hooks,
  and does code-object sanity checks (arg/freevar/cellvar match between old and
  new code); registers the result in `output_codes` (`:1916`). A `SkipFrame`
  raised here is converted to a named skip
  (`skip_reason=f"Dynamo decided to skip the frame while tracing: {e}"`,
  `:1852-1864`), and an export run producing an empty graph gets its own
  (`:1981`).
- Builds guards under a `dynamo_timed("build_guards")` context:
  `dynamo_output.build_guards(...)` -> `CheckFunctionManager`
  (`convert_frame.py:1994-2005`), then constructs `GuardedCode(...)`
  (`convert_frame.py:2020`) and returns `wrap_guarded_code(guarded_code)`
  (`:2035`), a `ConvertFrameReturn` with `FrameExecStrategy(DEFAULT, DEFAULT)`
  (`types.py:95-99`).

`compile_frame` (`convert_frame.py:1601`) - the restart loop:
- `for attempt in itertools.count()`: `transform_code_object(code, transform)`
  -> `trace_frame` -> `InstructionTranslator`.
- Catches `RestartAnalysis` (`convert_frame.py:1677`, with
  `TensorifyScalarRestartAnalysis` treated specially `:1678`): records the
  restart reason and retries (graph breaks + dynamic-shape promotions re-run
  tracing); excessive attempts -> give up with a graph break
  (`gb_type="Excessive RestartAnalysis() calls"`, `:1694`). `SkipFrame` is
  re-raised (`:1701`).

`trace_frame` (`convert_frame.py:902`, decorated `@preserve_global_state`)
creates and runs the `InstructionTranslator`, then harvests
`output.output_instructions`; its own handler distinguishes
`UnspecializeRestartAnalysis` (`:976`) from
`SpeculationRestartAnalysis`/`TensorifyScalarRestartAnalysis`/`SkipFrame`
(`:980-982`). `preserve_global_state` (`convert_frame.py:325`)
snapshots/restores grad mode, RNG, dtype, dispatch keys, etc., and asserts
global state is unchanged after tracing.

## The code cache + guard-check + recompile loop

The cache itself lives in C (`extra_state.*`, `cache_entry.*`), attached per
code object via `_PyCode_SetExtra`. Design note in `cache_size.py:13-68`: the
cache is a linked list of `(guard_manager, out_code, next)`; on each frame we
walk it and run each `guard_manager`; if none returns True we recompile and push
a new entry.

Python never holds a borrowed entry (#200780, LANDED 10-20): the getters `_debug_get_cache_entry_list`,
`_get_cache_entries_for_region` (called on every recompile) and `_debug_get_precompile_entries`
(`extra_state.cpp:488`, `:509`, `:574`) return owning copies, and `_CacheEntry.__eq__`/`__hash__`
(`init.cpp:479-480`) compare the source entry plus `compile_id`. Compare entries with `==`, not `is`
(10-invariants Recompilation). [11-18: since #201685, copies are taken under `CodeLock` and compare/hash by
`serial` (`init.cpp:498-499`, `cache_entry.cpp:56`).]

Runtime flow (`eval_frame_cpp.cpp:dynamo__custom_eval_frame`, `342`). [REWRITTEN 10-22: #200284 keyed the
`ExtraState` API on the CODE OBJECT, so the hook no longer holds an `ExtraState*` across calls, and #200447 made a
lookup return an owning `CacheLookupResult` (`extra_state.h:141-144`: `py::object code` plus a `std::string`
annotation), so a concurrent `torch._dynamo.reset()` cannot free the code being run.]
- Strategy: `get_frame_exec_strategy(code, isolate_recompiles_id, create=!run_only, &strategy)`
  (`eval_frame_cpp.cpp:510-518`; `extra_state.cpp:261-273`). Under run-only (callback `False`), a code object with
  no state returns false and runs eager WITHOUT creating an `ExtraState`. Otherwise it returns the region's strategy:
  a global SKIP overrides it, and other global actions are not inherited.
- `try_lookup_without_guard_eval` / `lookup` (`eval_frame_cpp.cpp:540-556`) fill `cache_hit`:
  - The fast path (`extra_state.cpp:279-332`) runs with no locals. It serves the FIRST precompile entry only if
    that entry has no guards.
  - `lookup` (`extra_state.cpp:334-393`) runs the precompile entries first, in order (`:350-355`). It then runs the
    region's own bucket, then the default `-1` bucket (`:361`).
  - A null `code` means a guard raised -> `fail()` (`eval_frame_cpp.cpp:567`). `None` is a miss; anything else is
    a hit -> `eval_custom()`.
  - **[11-18, #201685 `7c526b51214`, verified at `a0d6ded4d61`; the line cites above predate it]** Both lookups now run
    inside the non-inlined `lookup_cache` (`eval_frame_cpp.cpp:348`, called at `:566`). The snapshot's references and C stack
    are therefore dropped before the frame runs. Each lookup works on a snapshot: `snapshot_cache` (`extra_state.cpp:385`) copies
    the precompile entries and the region and default buckets under `CodeLock` (`:42`; a per-code critical section, a no-op
    with the GIL). Each candidate carries a reference to its guard manager and `diff_guard_root_mgr`, which `CacheEntry` now
    owns. Guards run with the lock released (`lookup`, `:466`; the walk is at `:480`), because `RootGuardManager::check_nopybind`
    detaches around its own mutex. A passing candidate goes through `commit_hit` (`:219`): it re-enters the lock, re-finds
    the live entry by `serial` (`find_entry`, `:104`), skips it if it was reset or invalidated, takes its code and does the
    LRU `move_to_front`. Order and first-match semantics are unchanged, but a hit can now lose to a concurrent
    invalidation and fall through to the next candidate. Convention: 15-conventions "Runtime cache state".
- run-only (callback `False` or strategy `RUN_ONLY`): cache is checked but a miss
  just runs eager, never compiles (`eval_frame_cpp.cpp`, run-only arms around `:561` and `:610`).
- Cache miss -> `get_compile_inputs(code, id)` (`eval_frame_cpp.cpp:617`; `extra_state.cpp:409-426`) returns the
  front entry of the region's bucket, else of the default bucket, as a BORROWED `CacheEntry*` that is valid only
  until the code's cache is reset. It also returns the `frame_state`. Both go to
  `dynamo_call_callback(callback, frame, locals, cache_entry, frame_state)` (`eval_frame_cpp.cpp:631`). This
  `cache_entry` is the argument threaded all the way to `ConvertFrameAssert.__call__`.
- After the callback: `record_compile_result(code, id, apply_to_code, new_strategy, guarded_code, backend)`
  (`eval_frame_cpp.cpp:674-680`; `extra_state.cpp:428-468`). It applies the strategy when `apply_to_code` is set,
  and creates the entry for a non-None `guarded_code` on WHATEVER state the code has now, because the callback ran
  Python that may have reset it. The returned owned code is then run.
- Entry order: with `use_lru`, a hit is moved to the front of its bucket (`extra_state.cpp:385-387`) and a new
  entry is inserted at the front (`:448`). Without it, the new entry goes to the back (`:451`) and lookup is
  oldest-first. `use_lru` is false under `Py_GIL_DISABLED` (`:20-26`, #199210), and `_set_lru_cache` (`:568`)
  toggles it. A practical consequence: when two cached graphs both admit an input, LRU order decides which one runs.
  So a checkpoint RECOMPUTE can run a different graph from its forward (the checkpoint error
  text points at #166926, `torch/utils/checkpoint.py:1115`).
  Disabling LRU or keeping the graphs disjoint avoids that.

So "guard failure -> recompile" is implicit: the C hook already ran and failed
every existing entry's guards before it decided to call Python. Python then
computes the human-readable failure reasons for logging via
`get_and_maybe_log_recompilation_reasons` (`guards.py:7034`), which runs each
existing entry's `guard_manager` in verbose mode
(`get_guard_fail_reason`, `guards.py:7004`; helper `get_guard_fail_reason_helper`
`guards.py:6892`). Called from `_compile` (`convert_frame.py:2067`) and from the
`fail_on_recompile` stance callback (`_FailOnRecompileCallback.__call__`, `eval_frame.py:317-369`; reasons call `:352-357`, on `_debug_get_cache_entry_list` `:350`).

## Cache size limits + recompile reasons

Two limits (rationale in `cache_size.py:13-68`):
- `config.recompile_limit` - per ID_MATCH'd-object (for code with ID_MATCH
  guards, e.g. nn modules after a graph break) or per code object otherwise.
- `config.accumulated_recompile_limit` - global safety cap on total entries for
  a code object, regardless of ID_MATCH.

The two-limit design exists because Dynamo puts `ID_MATCH` guards on nn modules
after a graph break, so N module instances x M shape variants produce N*M cache
entries for the same code object; a single small limit would either evict too
early or too late (`cache_size.py:33-67`).

- `CacheSizeRelevantForFrame` (`cache_size.py:71`): `num_cache_entries`,
  `num_cache_entries_with_same_id_matched_objs`, `total_cache_entries_all_regions`.
  `will_compilation_exceed(limit)` = accumulated-limit hit OR specific-limit hit
  (`cache_size.py:92-106`).
- `compute_cache_size` (`cache_size.py:142`) walks the region's entries;
  `_has_same_id_matched_objs` (`cache_size.py:121`) compares live weakrefs on
  `cache_entry.guard_manager.id_matched_objs` against the frame's locals.
- `is_recompilation` (`cache_size.py:165`) = `will_compilation_exceed(1)`:
  more than one entry sharing the same ID_MATCH'd objects. (You can have many
  entries and still not be "recompiling" - e.g. 64 module instances each with a
  single entry.)
- `exceeds_recompile_limit` (`cache_size.py:178`): checks accumulated first,
  then `config.recompile_limit`; also treats `compile_id.frame_compile_id >=
  accumulated_recompile_limit` as exceeded (safety valve when guard managers get
  invalidated and the cache never grows, `cache_size.py:188-196`). Returns the
  `limit_type` string used in the warning/graph-break message.

Recompile-reason surfacing (`guards.py:7034-7098`):
- `TORCH_LOGS=recompiles` -> `recompiles_log`; `recompiles_verbose` ->
  per-guard breakdown, gated on `is_recompiles_verbose_enabled()`
  (`guards.py:6631-6632`, used at `:6979`, `:6990`; artifact loggers declared
  `guards.py:254-256`).
- `config.error_on_recompile` -> raises `RecompileError` (`guards.py:7043`
  documents this in the docstring).
- Always emits a structured `recompile_reasons` artifact for tlparse, and stores
  `recompile_reason` in `dynamo_compile` metrics.

### Consequences of limit exhaustion for tooling that reads compiled regions

- **A frame that exhausts `recompile_limit` produces no new compiled regions from then on** (it is pinned to
  RUN_ONLY, `convert_frame.py:2137-2142`), so any measurement derived from "the set of compiled regions" is
  silently truncated: later variants are absent rather than reported as missing. Tooling that enumerates regions
  needs the limits raised for the capture, kept finite so a genuinely unbounded guard set still fails. The RUN_ONLY
  downgrade is recursive; see "Invariants / footguns" below.

## PGO / dynamic decisions

`pgo.py` persists automatic-dynamic decisions so a frame that recompiled due to
a size change can start dynamic next time (module docstring `pgo.py:1-10`).

- Global in-memory `_CODE_STATE` (`pgo.py:199`), declared
  `defaultdict[CodeId, CodeState] | None = None` - it is LAZILY initialized by
  `get_code_state()`, so a bare read can be `None`; once built it is never GC'd,
  and is reset only by `torch._dynamo.reset`
  (`pgo.py:64-70`, `reset_code_state` `1089`).
- `CodeId` (`pgo.py:142`) identifies a code object by
  `file_hash + firstlineno + name + closure_hash` and deliberately excludes the
  raw filename so job restarts that relocate the file still match
  (`pgo.py:157-188`).
- `CodeState.automatic_dynamic` maps a source name -> `FrameStateSizeEntry`
  (`pgo.py:192-195`). `FrameStateSizeEntry` (`pgo.py:252`) is a lattice over
  `scalar`/`size`/`stride` with bottom `auto_unset` (`228`) and top
  `auto_dynamic` (`240`). `__ior__` merges observations: differing concrete
  values collapse to `auto_dynamic` (`pgo.py:394-423`), i.e. that dim/scalar
  becomes dynamic; it also records `excluded_sizes`/`excluded_scalar` for the
  just-static value that is transitioning (used to build an exclusion guard so
  older, more specialized entries still get hit).
- `update_automatic_dynamic` (`pgo.py:426`) merges a freshly observed entry into
  `_CODE_STATE[code_id]` when `config.automatic_dynamic_shapes` is on, else
  overwrites (`pgo.py:528-537`). This is the mechanism that turns a repeatedly
  changing size into a dynamic dim on the next compile.
- `process_automatic_dynamic` (`pgo.py:542`) adds distributed handling:
  preflight pretends static for speed (`556-571`), then applies merged states
  across ranks after compiler collectives (`573-588`).
- Persistence: `get_code_state` (`pgo.py:939`) lazily loads local
  (`get_local_code_state` `814`) then remote (`get_remote_code_state` `884`)
  PGO caches keyed by `job_id`/MAST name (`get_cache_key` `602`);
  `put_code_state` (`pgo.py:974`) writes back, called from `_compile` on success
  (`convert_frame.py:2216`).

0/1 specialization (distinct from PGO, lives in ShapeEnv): in
`ShapeEnv.create_symbol` a dim value of `0` or `1` with `specialize_zero_one`
(default True) becomes the sympy constant `S.Zero`/`S.One` rather than a fresh
symbol (`torch/fx/experimental/symbolic_shapes.py:5947-5951`);
`do_not_specialize_zero_one` clears it at `:5913-5916`; the setting is declared at `:3925`,
defaults True at `:4051`, and is read back via the `specialize_zero_one`
property at `:4361-4362`). So a tensor whose dim was size-1 and later becomes size-N will
recompile even under `dynamic=True`; `do_not_specialize_zero_one` is only set
for `backed_size_oblivious` (`symbolic_shapes.py:4941`) or unbacked
(`mark_unbacked`, `:5797`) sizes. This is a top real-world recompile cause.

## Data flow (connections)

- guards: `_compile` builds the `CheckFunctionManager`
  (`convert_frame.py:2000`) whose `guard_manager` goes into `GuardedCode`
  (`:2020`) and, via C `create_cache_entry`, into the `CacheEntry`. Guard failure
  is the recompile trigger; reasons via `get_and_maybe_log_recompilation_reasons`
  (`guards.py:7034`). See `guards.md` (esp. its "Recompilation reasons" and
  "recompilation" connections sections).
- symbolic-convert: `trace_frame` creates and runs the `InstructionTranslator`
  (`convert_frame.py:902`); the `compile_frame` restart loop
  (`convert_frame.py:1601-1707`) is what responds to `RestartAnalysis` /
  `SkipFrame` raised during symbolic execution. See `symbolic-convert.md`,
  `graph-breaks.md`.
- output-graph: the tracer's `output_graph` carries the guard set, shape env,
  and `output_instructions`; `_compile` reads guard/graph/shape counts off it
  for metrics (in `_compile`'s `finally`). See `output-graph.md`.
- pgo <-> symbolic-convert: `process_automatic_dynamic` (`pgo.py:542`) is called
  during tracing (from `variables/builder` via the `tx`) to decide dynamic dims;
  the resulting `_CODE_STATE` is persisted after a successful compile.

## Invariants / footguns

- Callback tri-state: `None` = Dynamo off, `Py_False` = run-only (cache lookup,
  never compile), callable = compile. RunOnly/Disable contexts are just
  `_TorchDynamoContext` with `callback=False`/`None` (`eval_frame.py:1576`,
  `1588`).
- Global state must be identical before/after tracing a frame:
  `preserve_global_state` asserts it (`preserve_global_state`, `convert_frame.py:325`) and the torch
  function mode stack length must return to 0 (checked in `_compile_inner`, `convert_frame.py:1790`).
- Compilation is single-threaded: `CatchErrorsWrapper` holds a process-wide
  `compile_lock` (declared `convert_frame.py:210`) for the whole compile
  (`convert_frame.py:2776`).
- Dynamo never recompiles its own output: generated code objects are tracked in
  `output_codes` and skipped (`convert_frame.py:680`, tracker declared `:275`, added at `:1916`), and
  FX-generated `forward` code is `skip_code`'d
  (`fx_forward_from_src_skip_result`, `convert_frame.py:281`).
- `suppress_errors` defaults **False** (`config.py:275`). Setting it True silently
  converts a hard compile failure into eager fallback; soft `Unsupported` /
  `UserError` failures take the fallback independently
  (`convert_frame.py:2484-2531`, final fallback `:2570-2572`). A compile that
  "did nothing" may be a soft failure or a suppressed internal error, not a
  successful capture; check `TORCH_LOGS` / metrics.
- Recompile-limit exceeded is NOT a hard error by default: it downgrades the
  frame to `RUN_ONLY` (reuse existing cache, else eager)
  (`convert_frame.py:2137-2142`); it only raises under
  `fail_on_recompile_limit_hit` or fullgraph/`one_graph`.
  **THE DOWNGRADE IS RECURSIVE, AND THAT IS WHERE THE BLAST RADIUS COMES FROM.** The exception carries
  `FrameExecStrategy(FrameAction.RUN_ONLY, FrameAction.RUN_ONLY)` (`convert_frame.py:2138-2141`) whose
  SECOND field is the action for RECURSIVELY-CALLED frames - so overflowing the limit in one dispatcher
  stops compilation for everything it calls transitively, not just for itself. Two precise qualifications,
  because this is easy to get wrong in the harsher direction:
  (a) it is RUN_ONLY, not SKIP - callees still get a cache LOOKUP, so a callee with an existing entry can
  still hit; only compiling is off. (b) **`config.skip_code_recursive_on_recompile_limit_hit` is a
  DEPRECATED NO-OP in current main** (`config.py:126-129`, `deprecation_message="does not do anything"`,
  deprecated by #169837), as is its `skip_code_recursive_on_cache_limit_hit` alias (:142-147). An
  account attributing the recursive skip to that flag being `True` is describing an older torch; the
  behavior persists but the flag no longer drives it, so do not tell anyone to flip it.
  A second consequence, from the precompile side (#192379, draft): a frame pinned to RUN_ONLY silently stops
  producing variants for `CompilePackage` to capture, and because RUN_ONLY is recursive the frames beneath it
  never re-enter Dynamo to report that they stopped either - so a precompile artifact's coverage gap is a
  LOWER BOUND that cannot be enumerated, only flagged.
  **"Soft" is misleading:** a Python string dict key threaded into a traced function (`d[key]`) is guarded by
  value once realized (CONSTANT_MATCH; `LazyConstantVariable` contract, `variables/lazy.py:384-387` at
  `e04a100be42`), so it specializes one graph PER key value. With more distinct values than `recompile_limit`
  (**default 8**, `config.py:121`; `accumulated_recompile_limit` defaults to 256, `config.py:124`) the frame
  silently drops to RUN_ONLY. So **treat a string/enum-keyed dispatch inside a compiled region as a recompilation
  bug at design time** - the cache-size machinery will not protect you, it will just stop compiling.
  **Remedy: split and resolve.** Split the function in two: (1) an outer `@torch._dynamo.disable(recursive=False)`
  Python resolver that does the string-keyed lookups, and (2) an inner `@torch.compile` function taking only the
  resolved tensors and `nn.Module` refs, which never sees the string and never guards on it. `recursive=False` is
  the load-bearing detail: it skips only the resolver's own frame and still processes the frames it calls
  (`decorators.py:94-98` at `e04a100be42`), whereas `recursive=True` would make the inner work opaque too.
  Screening question: **is the string reaching the compiled callee at all, or only its resolved values?**
- **Reading mutable module-level state inside a traced region turns the state's rate of change into the
  recompile rate.** A sourced Python scalar (e.g. a module-level counter) is guarded by value once realized
  (CONSTANT_MATCH, installed at `variables/lazy.py:467` at `e04a100be42`). Metrics, call counters, caches and
  "have I warned about this yet" flags all have this shape.
- **A LIST/SEQUENCE argument whose ELEMENT VALUES vary gets one graph per distinct value-tuple, so passing a
  freshly-shuffled permutation into a compiled function is a guaranteed cache burst - and the fix is to keep the
  varying value OUTSIDE the compiled region rather than to raise the limit.** E.g. kornia's `ColorJiggle` redraws
  `order = randperm(4)` on **every** call to pick which of four augmentation stages runs when. Compiling the
  whole four-stage chain with `order` as an argument makes Dynamo guard on the element values, so each of the 24
  permutations gets its own graph: one `torch._dynamo hit config.recompile_limit (8)` warning at the 9th distinct
  permutation, then Dynamo marks the frame RUN_ONLY and **the other 16 permutations run eager for the rest of the
  process**. Correctness is never affected, which is why this survives as a pure perf defect. **The fix
  generalizes: compile the four stages INDIVIDUALLY and leave the `order` loop in plain Python, so the varying
  value is never inside a guarded region** - 4 graphs, compiled once, cached for good, for any permutation. It
  costs 4 read/write passes instead of 1, i.e. **most of the fusion win and none of the cliff** - the right trade
  whenever the alternative is a cache cliff. Raising `recompile_limit` also works but is unportable, since every
  caller must know the permutation count.
  **Reusable testing technique, worth adopting for any recompile-regression test: pin it with
  `backend="eager"`.** Dynamo traces, caches, and enforces `recompile_limit` *before the backend is ever
  invoked*, so the whole regression is visible in about a second with no GPU and no Inductor compiles, instead
  of 24 real compiles. This is the cheapest known way to make "did this change the number of graphs?" a fast
  unit test.
- `dynamic=None`, the default (automatic-dynamic: compile static, recompile dynamic once a size changes), is
  **not** the same as `dynamic=False` (never dynamic, always specialize) (`torch/__init__.py:3152-3158` at
  `e04a100be42`).
- Set `recompile_limit` too low with many ID_MATCH'd nn-module instances and you
  will burst the cache prematurely; that is exactly why the accumulated limit is
  separate (`cache_size.py:33-67`).
- `is_recompilation` (>1 entry with same ID_MATCH objs, `cache_size.py:165`) is
  the gate for logging recompile reasons - N distinct module instances each with
  one entry is NOT a recompilation and won't log reasons.
- 0/1 specialization is on by default (`specialize_zero_one`,
  `symbolic_shapes.py:5947-5951`): a size-0/1 dim is baked to a constant and will
  recompile when it changes, even with `dynamic=True`. Use `mark_unbacked` to
  avoid.
- `isolate_recompiles` partitions the cache by region id; recompile-reason
  lookup deliberately also consults the default `-1` bucket so isolated regions
  don't drop guard-failure reasons (`convert_frame.py:667-672`,
  `eval_frame_cpp.cpp:577-578` -> `has_relevant_cache_entries`, `extra_state.cpp:395-407`); the C lookup
  searches the same two buckets, own first (`extra_state.cpp:361`).
- Nested compiles: `initial_global_state` is saved/restored so an inner
  compile (e.g. compiled autograd during graph execution) doesn't clobber the
  outer state (`convert_frame.py:752-757`, restored `:814-815`; global declared `:277`).
- `frame_id`/`frame_compile_id` come from process-global counters
  (`convert_frame.py:600-617`); `frame_compile_id` is the recompile
  count for that frame and is compared against `accumulated_recompile_limit` as
  a safety valve (`cache_size.py:193-196`).

### Consumer-side mechanisms

How a CALLER can accidentally defeat or mis-measure the cache, which is a different failure surface from the
guard-level ones above.

- **`OptimizedModule` inserts an `_orig_mod` level into the module tree** (`self._orig_mod = mod` registers the
  original module as a submodule, `eval_frame.py:613` at `e04a100be42`), so dotted `get_submodule(...)` paths and
  `named_modules()` names on the wrapper gain an `_orig_mod.` prefix. Anything that addresses submodules by path
  has to account for it.
- **Graph-break resume functions are code objects named `torch_dynamo_resume_in_<fn>_at_<line>`**
  (`resume_execution.py:61`, name built at `:391`, at `e04a100be42`), so a resumed region shows up under that name in
  Python stack traces, and `TORCH_LOGS=graph_breaks` attributes each break to its cause. See also
  20-subsystems/graph-breaks.md.
- **A non-zero `unique_graphs` delta over a warmed call means it is still compiling.** Requesting a compile mode
  does not mean compiled code executed: on recompile-limit exhaustion Dynamo falls back to eager for that frame
  (RUN_ONLY, above) while the caller still reports the mode it asked for. A warmed call should add ZERO unique graphs
  (`counters["stats"]["unique_graphs"]`, incremented at `output_graph.py:3134` at `e04a100be42`). The counters are
  CUMULATIVE per process, so capture them as per-call deltas.
- **A size threshold in code Dynamo traces is a recompile cliff.** Any Python `if size >= K` on a BACKED dynamic size
  installs a guard on one side of the threshold, so inputs whose sizes land on the other side recompile the frame.
  `guard_or_true` (`symbolic_shapes.py:1592`) does not help, because it only avoids guards on UNBACKED sizes.
  Inductor's own int32/int64 indexing choice has the same problem, which `avoid_32bit_indexing_guards`
  (`torch/_inductor/config.py:1884`, default False) addresses.

## Open questions

- RESOLVED 10-22 (ordering): see "Entry order" under Runtime flow. Hits move to the front only under `use_lru`,
  and there is no fail-count bookkeeping in `lookup` (`extra_state.cpp:334-393`). Still open: how
  `diff_guard_root` vs `root` is chosen per entry. UNVERIFIED (also flagged in guards.md open questions)
- `guard_complete_hook` / guard-collective semantics
  (`eval_frame_cpp.cpp:542-548` at `27d725bfca8`) read only at call-site level. UNVERIFIED
- PARTLY RESOLVED 11-15 (`skip_guard_eval_unsafe` miss path, read at `27d725bfca8`): in the C++ frame hook the
  callback is cleared to `None` before lookup (`eval_frame_cpp.cpp:497`), `has_relevant_entries` is computed
  (`:540-541`) but used only for the guard-complete hook, and ANY miss under the stance raises (`:561-568`)
  BEFORE the `run_only` check (`:571`) and the Python callback, i.e. before trace_rules / tensor-less skipping.
  `fail()` (`:452`) does not restore the callback. Consequence: a frame Dynamo has never seen (GC weakref
  callback) inside an armed call raises unraisably and the enclosing call continues eager. This is an open risk.
- Precompile / caching_precompile path (`output.package.add_guarded_code`,
  `convert_frame.py:2014`; `config.caching_precompile` +
  `DynamoCache.record_package`, `convert_frame.py:817-821`) skimmed only.
  UNVERIFIED. See `package-precompile.md`.
- PGO exclusion-guard construction (`excluded_sizes`/`excluded_scalar`,
  `pgo.py:394-423`) - how the emitted guard actually routes inputs to older
  specialized entries not traced into guards.py here. UNVERIFIED
