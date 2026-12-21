# Dynamo Architecture Overview

> Architecture map. Verified against $PYTORCH_REPO/torch/_dynamo
> (your checkout; see ../config.env); last verified against pytorch HEAD `02e6de11a4f`
> (2026-11-10). Claims carry path:line. Per-subsystem deep dives live in 20-subsystems/;
> this file is the map. Line numbers drift - re-verify before quoting as fact.

## What Dynamo does

Dynamo is the frontend of `torch.compile`. It hooks CPython frame evaluation,
symbolically executes Python bytecode, builds an FX graph of tensor ops,
collects guards that validate the assumptions it made, and hands the graph to a
backend (default: Inductor). When guards fail on a future call it recompiles.
When it hits something it cannot trace it takes a *graph break*: it compiles the
FX subgraph traced so far, runs the single unsupported instruction in eager,
then generates a resume/continuation function that re-enters Dynamo to trace the
remainder.

Whole-frame eager fallback still happens on three paths - **empty graph, graph
break under a loop backedge, and un-resumable graph break** - but these use
**TWO different mechanisms**, and only the first raises `exc.SkipFrame`:

- **`exc.SkipFrame`** - raised at exactly ONE site, the empty-graph case
  (torch/_dynamo/symbolic_convert.py:6057), gated on `not config.allow_empty_graphs`, `count_calls() == 0`,
  `not inconsistent_side_effects`, `not symbolic_locals_contain_module_class()`, `not export`, `not one_graph`,
  `not error_on_graph_break` and `not is_tracing_resume_prologue` (:6047-6056). Caught in
  torch/_dynamo/convert_frame.py:1701 and :1846.
- **`Unsupported` carrying a `skip_frame=True` flag** (class torch/_dynamo/exc.py:317, stored :335; set via
  `unimplemented(..., skip_frame=True)`, param :782) - used by the other
  two. The loop-backedge case goes through `raise_loop_graph_break`
  (def torch/_dynamo/symbolic_convert.py:5585, called at :853 and :1227 after
  `maybe_has_backedge()`, def :1604 - an intentionally heuristic, false-positive-
  prone check); the un-resumable case sets `e.skip_frame = True` and re-raises when
  `current_speculation is None` (test at :1969; `e.skip_frame = True` at :1985, plus the
  `skip_frame=True` `unimplemented` at :1971-1984). torch/_dynamo/exc.py:312-316 states the contract: `skip_frame` exists to bubble an
  `Unsupported` up to convert_frame, and once it is there the frame is always
  skipped - so suppression logic must NOT swallow it.
- **Inlining clears the flag unless told not to** (#185829): when an inlined call raises
  `Unsupported`/`UserError`, `InliningInstructionTranslator` resets `skip_frame = False` and
  `apply_to_code = True` unless `preserve_skip_frame_after_inline` is set
  (torch/_dynamo/symbolic_convert.py:6440-6445). The reason is that the flag describes the callee frame, not the parent. The generic-context-manager
  rollback (:1199-1217) re-raises with the flag preserved only in that case. `apply_to_code=False` (base default True,
  torch/_dynamo/exc.py:162, documented :151-155) makes convert_frame return a NON-cached SKIP/DEFAULT strategy for this
  invocation only (torch/_dynamo/convert_frame.py:2554-2562); e.g. `nonrecursive_disable_skip` (:406-418). A precompile package
  records an eager fallback only for a code-applied skip (:2527-2538). Detail: 20-subsystems/graph-breaks.md.
- Note the flag is also checked *early* to force a skip rather than a partial
  compile: torch/_dynamo/symbolic_convert.py:1219-1220 and :1954 re-raise immediately when it is set.
- **Reading trap:** the comment "compile a partial subgraph prefix then skip the
  rest of user code" at torch/_dynamo/symbolic_convert.py:851 sits ABOVE the backedge check
  (`if self.maybe_has_backedge():` :852, raising at :853) but describes the code
  BELOW it. The backedge branch raises first, so a loop graph break does not take
  that partial-prefix path.

## Entry points (torch/_dynamo/)

- `eval_frame.py` - installs the PEP 523 frame-eval hook (C function
  `set_eval_frame` from `torch._C._dynamo.eval_frame`, imported torch/_dynamo/eval_frame.py:59-71,
  the name itself at :63); `_TorchDynamoContext` (:961), `OptimizeContext` (:1495),
  `RunOnlyContext`/`run` (callback=False, :1576, `super().__init__` at :1582),
  `DisableContext`/`disable` (callback=None, :1588, `super().__init__` at :1590).
  Sibling C entry `set_eval_frame_isolate_recompiles_id` (:64) - see
  20-subsystems/recompilation.md on `isolate_recompiles`.
- `convert_frame.py` - per-frame callback chain: `CatchErrorsWrapper` (:2638) ->
  `ConvertFrame` (:2395) -> `ConvertFrameAssert` (:624) -> `_compile` (:1711) ->
  `compile_inner`/`compile_frame` (:1750/:1601) -> `trace_frame` (:902). Error
  handling, cache-size + skip checks, compile_id, recompile bookkeeping.
- `symbolic_convert.py` - the bytecode interpreter. `InstructionTranslatorBase`
  (:1541) is the shared engine; `InstructionTranslator` (:5533) is the root-frame
  translator owning the `OutputGraph`; `InliningInstructionTranslator` (:5954)
  traces inlined calls into the same OutputGraph. Opcode dispatch is a
  metaclass-built `dispatch_table` indexed by opcode: the `BytecodeDispatchTableMeta`
  metaclass (:1322) installs one on EVERY subclass, mapping each name in `dis.opmap`
  to the `cls.OPCODE` method or a `_missing` handler that graph-breaks with
  `gb_type="Missing bytecode handler"` (:1330), built at :1340 and flattened to a
  256-wide list at :1344 (`range(2**8)`); declared on the base at :1571, dispatched at :1923. See
  20-subsystems/symbolic-convert.md.
- `output_graph.py` - `OutputGraph`: accumulates the FX graph (via SubgraphTracer),
  tracks inputs (GraphArg)/outputs/attrs, calls the backend. It *collects* guards
  (does not compile them). See 20-subsystems/output-graph.md.
- `guards.py` + `source.py` + `torch/_guards.py` - `GuardBuilder` (torch/_dynamo/guards.py:1581,
  subclasses `GuardBuilderBase`) turns guards built from `Source`s into a C++
  GuardManager tree via `CheckFunctionManager`. See 20-subsystems/guards.md.
- `variables/` - `VariableTracker` hierarchy (torch/_dynamo/variables/base.py:1799; metaclass :1762), the symbolic values;
  built by `VariableBuilder`/`SourcelessBuilder`. See 20-subsystems/variables.md.
- `bytecode_transformation.py` / `bytecode_analysis.py` / `codegen.py` /
  `resume_execution.py` - read/analyze/regenerate bytecode + build resume fns.
  See 20-subsystems/bytecode.md.
- `side_effects.py` (+ `mutation_guard.py`) - record mutations during tracing,
  replay them as bytecode after the graph runs. See 20-subsystems/side-effects.md.
- `cache_size.py` + `pgo.py` - recompile-limit policy + PGO dynamic decisions.
  See 20-subsystems/recompilation.md.
- `trace_rules.py` - per-callable policy returning a VariableTracker *class* (not
  a bool): in-graph (`TorchInGraphFunctionVariable`), inline
  (`UserFunctionVariable`), or skip (`SkipFunctionVariable`). FQN
  `torch_name_rule_map` + id()-based allow/disallow_in_graph, plus coarse
  file/module policy (`check_file` over MOD_INLINELIST/SKIPLIST). See
  20-subsystems/trace-rules.md.
- `polyfills/` - traceable Python reimplementations of C builtins/stdlib fns
  Dynamo cannot symbolically execute; `@substitute_in_graph` (decorators.py:835)
  registers them, `polyfills/loader.py` wires them into trace_rules. See
  20-subsystems/polyfills.md.
- `decorators.py` - user-facing tracing directives (`torch._dynamo` public API):
  allow/disallow/substitute/nonstrict/leaf/forbid_in_graph (mutate trace_rules
  id()-sets), disable/run/set_stance (eval_frame callback + stance),
  assume_constant_result/mark_static_address (marker attrs), and traceable
  ctx-managers (patch_dynamo_config/error_on_graph_break). See
  20-subsystems/decorators.md.
- Higher-order ops (cond/while_loop/scan/map/invoke_subgraph, autograd.Function) -
  captured by tracing the body into a nested `SubgraphTracer` and installing it as
  a submodule (`TorchHigherOrderOperatorVariable.make`,
  torch/_dynamo/variables/higher_order_ops.py:2348, class :2325; `speculate_subgraph`, :2055; and the separate
  `speculate_subgraph_with_auto_output_flattening`, :1680; verified at `02e6de11a4f`). See
  20-subsystems/higher-order-ops.md.
- `graph_region_tracker.py` / `graph_deduplication.py` - OFF-by-default
  (`config.use_graph_deduplication`) post-tracing pass: fingerprint identical fx
  regions and extract each into a shared `invoke_subgraph`. See
  20-subsystems/graph-dedup.md.
- `pgo.py` - profile-guided automatic-dynamic: persists per-code-object frame
  state so dims that changed size before are made dynamic up front. See
  20-subsystems/pgo.md.
- `package.py` / `precompile_context.py` - serialize compiled bytecode + guards +
  backend ids to disk (`caching_precompile`) and reinstall as ExtraState
  precompile entries on load. See 20-subsystems/package-precompile.md.
- `debug_utils.py` / `repro/` - the failure minifier (repro after dynamo/aot).
  See 20-subsystems/repro-minifier.md.
- `functional_export.py` - the torch.export strict/Dynamo capture path: drives the
  same InstructionTranslator/OutputGraph in `export=True`/`one_graph=True` mode to
  produce ONE whole-program FX graph + pytree in/out specs + dynamic-shape
  constraints (no cache entry, no eager residual). See 20-subsystems/export.md.
- `config.py` - all the knobs.

## The compile pipeline (one frame)

1. CPython calls the frame-eval hook; `CatchErrorsWrapper` gates and takes the
   process-wide `compile_lock` (class torch/_dynamo/convert_frame.py:2638; lock defined :210,
   acquired :2745 and :2768).
2. `_compile` (:1711) snapshots global state (`preserve_global_state`, :325) and runs
   the restart loop (`compile_inner`, :1750) - an `itertools.count()` loop
   (:1657) that gives up once `attempt > 100` (:1692) by raising
   `unimplemented(gb_type="Excessive RestartAnalysis() calls")` (:1693).
3. `InstructionTranslator` symbolically executes bytecode: opcode handlers hold
   `VariableTracker`s on the stack/symbolic_locals and append FX nodes to the
   `OutputGraph`; `VariableBuilder.install_guards` records guards as inputs are
   wrapped (`install_guards` def torch/_dynamo/variables/builder.py:1243).
4. On RETURN or a graph break the translator calls
   `output.compile_subgraph` (torch/_dynamo/symbolic_convert.py:6068 for the return path, :863 for
   the `generic_jump` graph break; also :1266 and :2075), which codegens the graph
   and calls the backend via `call_user_compiler` (torch/_dynamo/output_graph.py:3493, delegating
   to `_call_user_compiler` :3506).
5. Guards are compiled separately after tracing: `CheckFunctionManager`
   (constructed torch/_dynamo/convert_frame.py:1077, and a second site :1268) builds a C++
   GuardManager tree.
6. Guards + generated bytecode are packaged as `GuardedCode` (torch/_dynamo/convert_frame.py:2014)
   and stored by the C hook in the code object's `ExtraState` as a `CacheEntry`,
   bucketed by `isolate_recompiles_id` (eval_frame_cpp.cpp). On every future call
   the cache's linked list of (guard_manager, out_code) is walked; first passing
   guard wins, else recompile (module docstring torch/_dynamo/cache_size.py:13-68).

## Adjacent systems (not in _dynamo but essential context)

- AOTAutograd (`torch/_functorch/aot_autograd.py`) - functionalizes + traces
  fwd/bwd, sits between Dynamo and Inductor. Double-backward support depends on
  whether a first derivative was captured into the forward; see
  20-subsystems/autograd-support-boundaries.md.
- Inductor (`torch/_inductor/`) - the default backend / codegen.
- Backends (`torch/_dynamo/backends/`) - registry mapping a name -> compiler fn
  (`registry.py`; default "inductor"), the `aot_autograd` wrapper
  (`torch/_dynamo/backends/common.py:170`), built-ins (eager/aot_eager/inductor/cudagraphs), and
  DDPOptimizer graph-splitting (**`torch/_dynamo/backends/distributed.py:388`**, plus
  `DDPOptimizerContext` :183). `call_user_compiler` dispatches here. See
  20-subsystems/backends.md. **Do not confuse `backends/distributed.py` with
  `torch/_dynamo/distributed.py`** - the latter is a small (166-line at `02e6de11a4f`) module holding only
  process-group helpers for compile-time coordination: `get_compile_pg` (:32), `get_guard_pg` (:53) and
  `get_compile_sync_pg` (:95, added by #193043 for `sync_cache_decision_cross_ranks`; like `get_guard_pg`
  it is called only when the caller explicitly asks for compile-time synchronization), plus #202253's private
  `_default_device_backends` (:66), `_compile_sync_backend` (:71) and `_compile_sync_pg_available` (:85), which build the
  sync group on the fake backend over a fake world.
  A second `DeviceInterface` registry, separate from this backend registry, governs
  per-device capability (`device_interfaces` registry torch/_dynamo/device_interface.py:896, `register_interface_for_device` :900) - see 20-subsystems/backends.md.
- Compiled autograd (`torch/_dynamo/compiled_autograd.py` + C++
  `python_compiled_autograd.cpp`) - a SEPARATE capture path that hooks the C++
  autograd Engine to trace the whole backward graph into one FX graph, then
  re-invokes Dynamo forward on it. Distinct from AOTAutograd's per-region backward.
  See 20-subsystems/compiled-autograd.md.
- ShapeEnv (`torch/fx/experimental/symbolic_shapes.py`) - symbolic shapes; created
  and owned by OutputGraph (constructed with tracing args at torch/_dynamo/output_graph.py:825;
  the private fallback `self._shape_env = shape_env or ShapeEnv()` at :690), shared
  into the tracing FakeTensorMode. Dynamo picks per-dim DimDynamic in
  `_automatic_dynamic` (torch/_dynamo/variables/builder.py:5119); shape guards return via the always-on
  SHAPE_ENV guard. Owns 0/1 specialization. See 20-subsystems/dynamic-shapes.md.
- Dynamo tests: `test/dynamo/`, plus CPython test migration under
  `test/dynamo/cpython/` (active area per git log).
