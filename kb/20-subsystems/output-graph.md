# OutputGraph

Owns the FX graph built during tracing, tracks graph inputs (GraphArg) / outputs
/ attrs, hands the finished GraphModule to the backend compiler, and accumulates
the guard set. 1:1 with a frame being processed; inlined callees write into the
same OutputGraph (class docstring, torch/_dynamo/output_graph.py:716-719). File is
torch/_dynamo/output_graph.py (4983 lines).

> Verified 2026-10-12 against `0398ae1ef13`. **[NEW 09-06]** / **[NEW 10-12]** mark
> behaviour new as of the 09-06 / 10-12 checks, with its PR.

## Key classes / functions

- `OutputGraph(OutputGraphCommon)` - main class at
  torch/_dynamo/output_graph.py:711; ctor at :724. Holds tracers, side_effects,
  shape_env, tracing_context, guards, compiler_fn, root_tx.
- `OutputGraphCommon(OutputGraphGuardsState)` - minimal capture interface; target
  for precompile / strict export (torch/_dynamo/output_graph.py:616-692).
- `OutputGraphGuardsState` - dataclass of *serializable* guard-reconstruction
  state (local/global scope, tf mode stack, guard_on_key_order, sizes/strides,
  `_guards`, `_aotautograd_guards`, `skip_guards_check`, ...)
  (torch/_dynamo/output_graph.py:449-522). `dump_guards_state()` produces a bare
  serializable copy (:499-522). **[NEW 10-12]** two more fields (:478-485):
  `compile_on_one_rank` (#196150/#196151; recorded at trace time so a
  deserialized guard rebuilds the device-index guard KIND that was saved, not the
  one the loading process is configured for) and `fx_annotation` (#198959; the
  `torch.fx.traceback` annotation active when the frame started tracing). The
  `OutputGraph` ctor fills both from live state (:749-756).
- `SubgraphTracer(fx.Tracer)` - actually builds the fx.Graph; OutputGraph owns >=1
  (nested for HOPs). "SubgraphTracer is responsible for building the graph while
  OutputGraph is responsible for compiling and executing the graph"
  (torch/_dynamo/output_graph.py:3918-3923). ctor :3925. **[NEW 10-12]**
  `coor_current_device_index_var` (:3945-3949) caches ONE
  `coor::current_device_index` observation per tracer, not per graph, because a
  HOP subgraph's tracer cannot lift a sibling's proxy (#196150).
- `GraphArg` - one graph input; `source`, `_example` (weakref'd tensor),
  `fake_tensor`, `pass_arg_as_tensor`, `is_tensor`
  (torch/_dynamo/variables/builder.py:678-764). `BackwardStateGraphArg` subclass
  :765.
- `FakeRootModule(torch.nn.Module)` - fake root passed to GraphModule ctor; holds
  nn_modules + installed subgraphs (torch/_dynamo/output_graph.py:363-376).
- `WrapperBackend` - wraps compiler when `config.verify_correctness`
  (torch/_dynamo/output_graph.py:379-416).
- `GraphCompileReason` - why the graph compiled; graph_break flag
  (torch/_dynamo/output_graph.py:334-345).
- `compile_subgraph` :2041 - top-level finalize+codegen entry (see below).
- `compile_and_call_fx_graph` :2850 - build GraphModule, call backend, codegen the
  call.
- `call_user_compiler` :3236 / `_call_user_compiler` :3249 - backend handoff.
- `register_attr_or_module` :1651 - install tensors/modules/symints as graph
  attrs or params.
- `create_graph_input` :4336 (on SubgraphTracer) - add a placeholder.
- `install_guard` calls via `init_ambient_guards` :1217.
- `install_global*` :3617-3651, `install_subgraph` :3365.
- `graphargs` property :3233 (reads `node.meta["grapharg"]`), `placeholders`
  :3229, `example_inputs` :3374.
- **[NEW 09-06]** `check_input_mutation_on_current_stream` :1342-1374 and
  `_input_mutation_streams` (:905) - cross-stream input-mutation detection, see
  "Input version tracking" below.

## Graph construction (inputs / outputs / attrs)

- Tracers list initialized with one root SubgraphTracer
  (torch/_dynamo/output_graph.py:758). `root_tracer` / `current_tracer` /
  `is_root_tracer` at :1331-1340 (they are just `tracers[0]` / `tracers[-1]` /
  `len(tracers) == 1`). Nested tracers via `subtracer` :1448.
- Inputs: `SubgraphTracer.create_graph_input` :4336 creates a `placeholder`
  proxy, sets `example_value` on the node, records it in `input_name_to_proxy`,
  and auto-lifts free/basic symbols (`_lift_basic_symbols` :4685, called at
  :4444/:4458) so symbolic shapes become their own placeholders. Root-tracer
  inputs REQUIRE a `source` (:4354-4358, `AssertionError` "you are required to
  provide a source ... on the root tracer"); export is stricter (:4370-4378). The
  GraphArg lives in `node.meta["grapharg"]`; `graphargs` reads them back :3233.
  `input_source_to_var` de-dups inputs by Source (:761).
- Attrs / modules: `register_attr_or_module` :1651 dispatches by target type:
  tensors -> `get_attr` node + TENSOR_MATCH/ID_MATCH guard + wrap_fx_proxy +
  `side_effects.track_object_existing` (:1715); nn.Module -> NN_MODULE guard
  (:1733) + NNModuleVariable; SymInt/SymFloat and custom classes piggyback on
  `self.nn_modules` storage (flagged HACKY); dynamic nn modules bail to
  `VariableTracker.build`. Params/buffers of a registered module get chained
  sources via `register_leaf_name` (:1807-1825). `nn_modules` is overloaded to
  store non-modules too (:1644 TODO). Static attrs:
  `register_static_attr_and_return_proxy` :1632.
- Outputs: created only at compile time - `compile_and_call_fx_graph` builds the
  single `output` node from the return VariableTrackers' proxies
  (torch/_dynamo/output_graph.py:2895-2900). `has_outputs` :1580,
  `count_calls`/`is_empty_graph` :1574-1579.
- Guards accumulate during tracing into `self.guards` (a `GuardsSet`);
  `init_ambient_guards` :1217 seeds, **in this order**: SHAPE_ENV (:1220),
  DETERMINISTIC_ALGORITHMS (:1222-1224), GRAD_MODE (:1226), DEFAULT_DEVICE (:1228),
  **FX_ANNOTATION (:1230) [NEW 10-12, #198959]**, GLOBAL_STATE (:1232),
  TORCH_FUNCTION_STATE (:1233-1235), then two CONDITIONAL ones -
  FUNCTORCH_STACK_MATCH only if `peek_interpreter_stack()` is not None (:1237-1241)
  and AUTOGRAD_SAVED_TENSORS_HOOKS only outside a compiled-autograd region
  (:1242-1247). Seven unconditional, two conditional. Shape guards live in the
  shared ShapeEnv (ctor ~:810, shares `tracked_fakes` list by reference).

## Input version tracking [NEW 09-06]

`create_graph_input` records `example_value._version` for every tensor
placeholder into `SubgraphTracer._input_versions_at_beginning` (:4027 init,
:4344-4345 append). `OutputGraph.check_input_mutation_on_current_stream` (:1342)
returns early outside a stream context (:1347-1350), snapshots the versions once
into `_last_checked_input_versions` (:1353-1356), and compares each
placeholder's current `_version` against it. When it sees a mutation it records
the offending stream index plus a stack into `_input_mutation_streams` (:905,
:1369-1370), so a later `event.record()` can be diagnosed with a fix suggestion
(`_EVENT_INPUT_MUTATION_FIX` :1376). It is called from
`torch/_dynamo/variables/tensor.py:477`, so it is driven from VT tracing, not from
the compile path. **This is the OutputGraph half of the cross-stream-safety work
(#195524 and the MTIA parity stack): OutputGraph carries per-input mutation
provenance.**

**Event-record escape analysis (#195573, landed 11-06, verified at `9a53e4be528`).** Recording an event on a
stream that already saw an input mutation is only a hazard if something OUTSIDE the region can sync on it
(in-graph waits read the functionalized dataflow). So `check_event_record_after_input_mutation`
(`output_graph.py:1420`) still raises at once for a SOURCED (pre-existing) event, but for an event created
during tracing it appends `([event, stream], msg)` to `_pending_event_record_violations` (`:938`, `:1471`).
Streams/events that later wait on or record after the pending one join its handle list
(`_add_event_record_violation_handle` `:1477`). It raises right away once a sourced handle is involved.
`raise_pending_event_record_violations_if_escaping` (`:1524`) runs from both `compile_subgraph` exits
(`:2373`, `:2770`) after `prune_dead_object_new`. It scans the reconstructed stack values, live
`store_attr_mutations`, modified vars, backward state and tensor hooks, and raises if any handle is
reachable. It uses `type.__instancecheck__` so the scan realizes no lazy VT (no guards installed inside
`compile_subgraph`). Footgun: this is a reachability scan over VTs, so any NEW channel that carries objects
across the subgraph boundary must be added to its roots, or an escaping event is silently accepted.

## compile_subgraph + backend handoff

`compile_subgraph(tx, reason, stack_pops)` :2041 - called by symbolic_convert on
RETURN or graph break. Sequence:
0. **[NEW 09-06]** if `config._dynamic_shapes_spec is not None`, run
   `_finalize_spec_wiring(self.shape_env)` (:2068-2071), which ERRORS if any spec
   assumption/derived check still has unbound `IntVar` dependencies. A
   shapes-spec program is therefore validated at graph-finalize time, not at
   spec-declaration time (laithsakka's ShapesSpec surface).
1. `should_exit=True` (:2084), after stopping the bytecode-tracing timer (:2081).
   `cleanup_graph` asserts `should_exit` first (:2602-2603).
2. Walk tx chain root..current, gather stack values to restore via
   `_get_stack_values_to_restore` :1924 (called :2120), and exit all block_stack
   context managers to restore global state.
3. `side_effects.prune_dead_object_new` (:2133), emit prefix/pregraph/alias
   instructions, `handle_aliases_for_stolen_lists` :1829 (called :2147),
   `cleanup_graph` :2594 (called :2152; strips redundant `_set_grad_enabled` pairs).
4. Build `FakeRootModule` from `nn_module_proxy`-wrapped modules (:2160-2163)
   (proxies avoid a strong ref cycle with cache invalidation).
   **[NEW 10-12, #196921]** random calls: entries of `self.random_calls` can now be
   a `RandomCallOnSource`. Their sources are codegen'd and passed to the
   generated `_gen_rand_values(*replay_objs)` (:348-358, call site :2179-2192), so a
   sourced `random.Random` draw replays ON THE LIVE OBJECT at runtime instead of
   a trace-time-baked bound method.
5. Codegen path: a fast path for the common "single frame, all outputs are
   distinct tensors, no side effects" case (`can_use_fast_path`, :2220-2242) calls
   `compile_and_call_fx_graph` + UNPACK_SEQUENCE (:2250-2268); otherwise a two-pass
   PyCodegen (`codegen_suffix` :2554) is used - pass1 counts uses, pass2 caches
   multi-user VTs into tempvars. **Live `local_generators` do NOT simply turn off
   the fast path.** When the fast path is otherwise eligible and the
   frame has local generators, `close_local_generators(tx)` runs first. Closing
   traces each generator's `finally` blocks, which CPython would run via
   `tp_finalize` on GC. The fast path survives iff `side_effects.is_empty()` still
   holds afterwards (:2244-2248). On the slow path the close happens AFTER pass1
   (:2286), because PyCodegen may reconstruct a generator, which sets its
   `remaining_items`. Only calls the backend if the graph has calls or outputs,
   else still runs the compiler collective.
6. Remaining code packs frame stack/locals into lists per the documented stack
   convention, consumed by resume-function codegen in symbolic_convert.

`compile_and_call_fx_graph(tx, rv, root)` :2850:
- runs under `TracingContext.clear_frame()` (:2867); early-returns if no calls and
  no return values.
- **[NEW 09-06]** `_validate_outputs_safe_for_autograd_nodes(rv, tx)` :2742
  (called :2893) runs BEFORE the output node is created: if `torch.autograd.grad`
  was traced and outputs require grad, it triggers `AutogradGradRestartAnalysis`
  **only if the output is actually connected to the autograd.grad computation**
  (see Note [Tracing autograd.grad in dynamo]). A restart-analysis trigger sitting
  in the graph-finalize path is worth knowing about: `compile_and_call_fx_graph`
  is not purely a codegen step.
- creates the `output` node (:2895), runs `dedup_pass` :3359 (graph
  deduplication, config-gated) and folds the resulting sub-GMs into `root`
  (:2901-2902), inserts deferred runtime asserts (:2905-2928),
  `remove_unused_get_attr_nodes` :3379 / `remove_unused_graphargs` :3384 (called
  :2931) / `remove_tensorify_specialized_graphargs` :3539 (called :2935) (DCE of
  inputs/attrs; note the order - asserts before pruning).
- optionally `_canonicalize_graph` :585 (module-level function, not a method;
  called :2952) for deterministic node order.
- `_make_graph_module(root, self.graph)` (:2954) - **note this is IMPORTED from
  `torch.fx._lazy_graph_module` (:76), it is not an OutputGraph method**; stamps
  `gm.meta` (dynamo_compile_id, backend_id, flat_name->fqn, cudagraph_annotation);
  logs the `dynamo_output_graph` structured trace.
- Rebuilds a fresh backend `FakeTensorMode` sharing the SAME ShapeEnv, because
  Dynamo may have mutated fake tensor metadata during tracing (:3020-3036,
  detailed comment; assigned onto `tracing_context.fake_mode` at :3036).
  `example_inputs()` = `[arg.example for arg in graphargs]` (:3375).
- `gm.graph.lint()` (:3050) then `call_user_compiler(gm, example_inputs)` under
  `restore_global_state()` (:3060-3061).
- Post: force-recompile _LazyGraphModule; non-export compiles call
  `fake_tensor_converter.clear_non_cpu_constants()` on the tracing fake mode. Then
  `self.package.add_backend_id(name, compiled_fn)` (:3093-3094) and the two
  torch-function wrappers:
  **MODE arm (#196056, LANDED 10-06):** if the COMPILE-TIME
  `self.torch_function_mode_stack` is non-empty, the compiled fn is wrapped in
  `_clear_modes_wrapper` (`output_graph.py:3099-3106`). The wrapper runs it under
  `temporarily_clear_torch_function_mode_stack()` (`utils.py:5890`), which saves the
  LIVE stack, clears it, and restores it in `finally`, deliberately without asserting
  that the live stack equals the compile-time one, because guard filtering may let
  them differ. Mode dispatch stays ENABLED, so a backend can push its own modes while
  the graph runs. **SUBCLASS arm:** `_tf_subclass_disabled_wrapper`
  (`:3108-3117`) holds `DisableTorchFunctionSubclass` **if
  `self.torch_function_subclass_inlined`**, because subclass inputs would
  otherwise re-trigger the override the graph already handles. `disable()` is
  applied last (`:3119-3121`), so Dynamo won't re-trace the compiled fn. Net effect:
  a graph traced under modes has their effects baked in and runs with NO user modes
  active, including the AOTAutograd `CompiledFunction.apply`. **The #196056 commit
  message/PR body describe a different mechanism** (a `torch_function_mode_inlined`
  flag wrapping in `DisableTorchFunction`); the code has no such flag. Ordering
  hazard, UNVERIFIED: `add_backend_id` records the backend BEFORE both wrappers,
  and the package/precompile code does not re-apply them.
- Then handle ShapeEnv `specializations` by building a `specialized_dispatch`
  runtime chooser (:3125-3183, the inner fn at :3160, itself
  `@torch._dynamo.disable`d); install the compiled fn as a global (:3183/:3186);
  codegen the call via `cg.make_call_generated_code(name)` (:3224). Returns
  instructions + pycode.

`call_user_compiler` :3236 wraps `_call_user_compiler` in `dynamo_timed`
("backend_compile"). `_call_user_compiler` :3249:
- stamps `_dynamo_source` on placeholders and `_param_name_to_source` /
  `_source_to_user_stacks` on gm.
- resolves per-compile backend override (debug/bisect) else `self.compiler_fn`;
  optional invoke_subgraph inlining.
- calls `compiler_fn(gm, example_inputs)`; wraps exceptions: allowed-fallback
  exceptions -> graph break (`unimplemented_with_warning`) unless
  allow_in_graph present, `SkipFrame`/`TensorifyScalarRestartAnalysis` re-raised,
  everything else -> `BackendCompilerFailed`. `compiler_fn` is set at ctor from
  convert_frame.

## Data flow

- symbolic-convert: `InstructionTranslator` holds `self.output` (this
  OutputGraph); appends nodes while tracing; calls `output.compile_subgraph(...)`
  at **four** sites - `torch/_dynamo/symbolic_convert.py:843` (generic_jump graph
  break; `generic_jump` is :747), `torch/_dynamo/symbolic_convert.py:1205`,
  `torch/_dynamo/symbolic_convert.py:2021`, and
  `torch/_dynamo/symbolic_convert.py:6075` (RETURN). Re-resolve with
  `grep -n 'compile_subgraph(' symbolic_convert.py` rather than trusting a number
  here.
  `output.add_output_instructions` (output_graph.py:3573) accumulates the final
  bytecode into `output_instructions`, which convert_frame copies into the
  rewritten frame (`instructions[:] = output.output_instructions`,
  convert_frame.py:993).
- variables: outputs/inputs/attrs are VariableTrackers; `register_attr_or_module`
  and `wrap_fx_proxy` bridge VT <-> fx proxy; `input_source_to_var`,
  `variable_tracker_cache`, `unspec_variable_map` cache VTs.
  **[NEW 10-12, #197585]** `mro_source_cache` (:884) is keyed by
  `(id(owning class), name)`, not by `id(descriptor)`. One descriptor object can
  sit in several unrelated classes, and a source through one of them would not
  notice the attribute being reassigned on another.
- guards: OutputGraph only *collects* a `GuardsSet` (`self.guards`,
  init_ambient_guards + `install_guard` from builders) and shape guards in
  ShapeEnv. Guard *compilation* is external. **There are TWO entry points**:
  `DynamoOutput.build_guards` (convert_frame.py:1020, class at :1005) and
  `GraphCaptureOutput.build_guards` (convert_frame.py:1252, class at :1237). Both
  construct a `CheckFunctionManager(code, output_graph, cache_entries,
  guard_fail_fn, guard_filter_fn, save_guards=..., strict_error=...)` over the same
  OutputGraph, and they differ in where `output_graph` comes from - `DynamoOutput`'s
  is passed in, `GraphCaptureOutput` holds `self.output_graph`. **A statement of
  the form "guards are built at convert_frame.py:NNNN" is ambiguous; name the
  class.** See guards.md.
- bytecode: `PyCodegen` (codegen.py) emits the call; `codegen_suffix` :2554 and
  `codegen_cells` :2523 drive side-effect + stack/locals codegen; resume
  functions built in symbolic_convert from the returned StackLocalsMetadata
  (:523).
- side-effects: `self.side_effects = SideEffects(self)` (:862);
  `prune_dead_object_new` in compile_subgraph (:2133); replayed via
  `codegen_save_tempvars` (:2564, must run first) / `codegen_hooks` (:2577) /
  `codegen_update_mutated` in codegen_suffix. Replayed-outside-graph sources
  tracked by `get_replayed_side_effect_source_refs` :1047.
- precompile: a guard-serialization failure now bypasses only the CURRENT COMPILE
  (`self.package.bypass_current_compile()`, #196505), not the whole cache entry.
- HOPs: **[NEW 10-12, #199688]** `SubgraphTracer.has_aliasing(*,
  allow_input_input_aliasing=False)` and the new `has_aliased_input_mutation()`
  (:4877-4900) let `scan` accept input-input aliasing as long as no aliased
  input is written, because functionalization treats each subgraph input as an
  independent tensor. See higher-order-ops.md.

## Invariants / footguns

- OutputGraph is 1:1 with a frame; inlined callees do NOT get their own
  OutputGraph, they write into the caller's
  (torch/_dynamo/output_graph.py:716-719).
- OutputGraph does NOT finalize/compile guards - it accumulates a GuardsSet;
  `CheckFunctionManager` (guards.py) builds the runtime check fn later, from one
  of the TWO `build_guards` sites above.
- Root-tracer graph inputs must carry a `source` (:4354-4358). For export the
  rule splits in two: a `None` source on an export root tracer is its own
  `AssertionError` (:4370-4374), while an input that is merely **not reachable
  from explicitly-passed locals** is NOT raised at creation - it is recorded into
  `source_to_user_stacks` (:4375-4378) and surfaced as an error later. See
  20-subsystems/export.md.
- The backend receives a NEW FakeTensorMode that reuses the tracing ShapeEnv, not
  the tracing fake mode - because tracing may have mutated fake metadata
  (:3020-3036). Don't assume input fakes are pristine.
- `example`/`_example` on GraphArg are weakrefs to real tensors; keep
  `example_strong_ref` if the tensor is freshly allocated
  (variables/builder.py:711, `example` property at :721, both cleared at :751-752).
- `nn_modules` is overloaded: also stores SymInt/SymFloat/custom-class/subgraph
  attrs, not just modules (:1644 TODO, and the HACKY regions in
  `register_attr_or_module`).
- Grapharg/attr pruning order matters: deferred runtime asserts run BEFORE
  `remove_unused_graphargs` because they can keep graphargs live (comment at
  :2929-2930).
- **Global naming:** `install_global_by_id` (:3630) mangles by
  `(prefix, id(value), compile_id)` and is idempotent for the same value.
  `install_global` (:3645) does NOT mangle by id: since #196822 (09-13) it picks
  `unique_id_unbound_in(prefix, self.global_scope)`
  (`bytecode_transformation.py:1993`), a fresh counter-suffixed name that is not
  already bound in the frame's globals. Before #196822 it was a bare `unique_id`,
  which could shadow a user global of the same name. `install_global_unsafe`
  (:3617) raises on a name already installed by THIS OutputGraph and registers a
  `CleanupHook`. Prefer the two safe forms.
- **[NEW 10-12]** A FAILED tracing attempt runs `output_graph.cleanups` in reverse
  inside `DynamoTracerOutput` (class :3738) to remove the globals it installed,
  because those hooks never reach `CleanupManager` when tracing fails.
- Compiled fn is `disable()`d before install so Dynamo won't re-trace it
  (:3119-3121).
- `save_global_state` (definition :1510, called at ctor :970) is restored on graph
  break to undo global state (e.g. no_grad) changed by inlined code that then
  broke. It is called a second time with `out=` at :2692.
- Reference cycle between tracer and OutputGraph -> explicit `cleanup()` :3655
  nulls root_tx and clears caches (`local_generators` :3659, `mro_source_cache`
  :3674, `input_source_to_var` :3680, ...).
- **[NEW 09-06]** `compile_and_call_fx_graph` can trigger a RESTART, not just
  compile: `_validate_outputs_safe_for_autograd_nodes` (:2893) may raise
  `AutogradGradRestartAnalysis`. Do not treat entry into this function as "tracing
  is over".
- Live `local_generators` are CLOSED before the fast-path
  decision (:2244-2248); the fast path is lost only if closing them produced side
  effects. A frame holding a non-escaping generator must run its `finally` blocks
  at exit either way.
- **[NEW 10-12]** Every compiled frame carries the `FX_ANNOTATION` ambient guard
  (:1230), so a frame traced under one `fx.traceback.annotate` context is not
  reused under another (#198959; guards.md).

## Open questions

- Exact contract/flow of nested-graph-break compile_subgraph (multi-frame
  `all_stack_locals_metas`, :2111-2124) vs `config.nested_graph_breaks` gate
  (:2073-2078) - needs a symbolic_convert cross-read. Still open.
- How `specialized_dispatch` (:3160) interacts with the guard/cache layer at
  runtime (does each specialization get its own CacheEntry, or all under one?).
- What distinguishes `DynamoOutput` from `GraphCaptureOutput` as guard entry
  points - which one the precompile/capture path uses, and whether their
  `output_graph` can ever differ for the same frame.
- Precise division of labor between OutputGraphCommon (precompile/export) and
  OutputGraph for the guard-serialization path (dump_guards_state consumers).
- graph_deduplication (`dedup_pass` :3359) mechanics - see graph-dedup.md.
- `check_input_mutation_on_current_stream` walks placeholders and breaks at the
  first non-placeholder node (:1359-1362) while indexing `input_idx` only over
  TENSOR example values. UNVERIFIED whether a non-tensor placeholder (a lifted
  SymInt) can desynchronize `input_idx` from `_input_versions_at_beginning`,
  which is appended to only for tensors (:4344-4345). Both skip non-tensors, so
  they probably agree; worth one read before relying on the mapping.

