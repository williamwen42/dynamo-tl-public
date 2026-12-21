# Dynamo export

> The `torch.export` / graph-capture-for-export path: drive the SAME
> InstructionTranslator/OutputGraph engine as `torch.compile`, but in a mode
> that produces ONE whole-program FX GraphModule (no graph breaks, no eager
> residual bytecode kept) plus pytree in/out specs and dynamic-shape
> constraints, instead of a guarded cache entry that falls back to eager.
> Files: `torch/_dynamo/functional_export.py` (the modern capture entry),
> `torch/_dynamo/convert_frame.py` (`fullgraph_capture` shared machinery),
> `torch/_dynamo/symbolic_convert.py` + `output_graph.py` (`export=True`
> behavior). Consumed by `torch/export/_trace.py`.
> Verified 2026-10-04 at 9a3eac3b8ff.

## Purpose (export vs compile)

- `torch.compile`: partial capture. Graph breaks are allowed; on an unsupported
  op Dynamo compiles the traced prefix, runs the op eager, emits a resume fn,
  and produces `GuardedCode` stored in the code object's cache. Output is
  rewritten bytecode + guards; the compiled fn is `disable()`d and reused on
  guard hit.
- export: whole-program capture. Requires a single FX graph with NO graph
  breaks and NO eager residual; returns a `torch.fx.GraphModule` carrying
  pytree in/out specs, dynamic-shape constraints, and fake-tensor metadata,
  suitable for serialization. Export does NOT install a cache entry / does not
  run via the PEP 523 fast path.
- Enforced structurally: `export=True` implies `one_graph=True`; the translator
  asserts "Export without one graph - something has gone wrong."
  (symbolic_convert.py:5839-5845). `one_graph` turns every graph break into a
  hard error (see Fullgraph enforcement).

## Entry + capture flow (file:line)

Two public capture builders in `functional_export.py`, both returning an
`inner(*args, **kwargs) -> GraphModule`:

- `dynamo_graph_capture_for_export(fn, constraints=None)`
  (functional_export.py:859) - newer/simpler path. Patches
  `replay_side_effects=False, side_effect_replay_policy="warn"`
  (functional_export.py:890-892), calls `fullgraph_capture(fn, args, kwargs, ...)`
  (functional_export.py:896), then `create_fx_graph_from_captured_output`
  (functional_export.py:902) which wires a bytecode-replay codegen
  (`_DynamoBytecodeCodeGen`) onto the graph. OpOverload inputs get wrapped in a
  generated `op_overload_wrapper` first (functional_export.py:863-883).
- `_dynamo_graph_capture_for_export(mod, *, constraints, dynamic_shapes)`
  (functional_export.py:908) - richer path (fake-tensor metadata, dynamic dims,
  pytree `_PyTreeCodeGen`). Wraps the callable in `ModuleToTrace`
  (functional_export.py:235) whose `forward(*flat_args)` unflattens with the
  captured `in_spec`, calls the user fn, and returns a namedtuple
  `ExportTracerOutput(out_flat, out_spec)` (functional_export.py:241-248). This
  is how in/out pytree flattening becomes visible to the tracer.

Shared machinery (`convert_frame.py`):
- `fullgraph_capture(mod, args, kwargs, *, constraints, _is_export_deprecated_do_not_use)`
  (convert_frame.py:1447) - the common AOT graph-capture used by BOTH export and
  AOT-precompile. Builds a `FrameInfo` via `get_traced_fn`/`_get_frame`
  (convert_frame.py:1351,1404), then `_fullgraph_capture_frame`
  (convert_frame.py:1497).
- `_fullgraph_capture_frame` installs a `fullgraph_compiler` backend that just
  captures the GraphModule + example_inputs + fake_mode into a `BackendInput`
  and returns the gm unchanged (convert_frame.py:1505-1523), then calls
  `compile_frame(..., export=_is_export_deprecated_do_not_use, one_graph=True)`
  (convert_frame.py:1527-1538). Returns a `CaptureOutput`
  (convert_frame.py:1316/1552) = `(GraphCaptureOutput, BackendInput|None)`.
- `compile_frame` (convert_frame.py:1580) is the same restart loop
  torch.compile uses (`transform_code_object` -> `trace_frame`, capped ~100
  restarts, convert_frame.py:1636-1679); export just passes `export=True`,
  `one_graph=True`, and `export_constraints`.
- `get_traced_fn` (convert_frame.py:1351) resolves nn.Module -> `mod.forward`
  (only when no hooks and default `__call__`, convert_frame.py:1370-1386), else
  `__call__`/`_call_impl`; returns `(func, bound_self)`.

Downstream: `torch/export/_trace.py:1061-1074` selects, under
`use_new_tracer_experimental`, `_dynamo_graph_capture_for_export` (when
`use_legacy_dynamo_graph_capture()`, defined at _trace.py:1040) else
`dynamo_graph_capture_for_export`; calls it to get `gm_torch_level`, then deletes
`gm.meta["fake_mode"]` before lowering to aten IR (_trace.py:1085).

## Fullgraph enforcement (no breaks / no residual)

- Every InstructionTranslator carries `export` and `one_graph`
  (symbolic_convert.py:5704,5711). `export=True` requires `one_graph=True`
  (symbolic_convert.py:5839-5845). Inlined tracers inherit both from the parent
  (symbolic_convert.py:6549 `export=parent.export`, :6562 `one_graph`).
- On any graph break, `break_graph_if_unsupported` (symbolic_convert.py:1102
  def) re-raises the original `Unsupported`/`UserError` instead of resuming via
  `if not self.should_compile_partial_graph(): raise` (:1158-1159);
  `should_compile_partial_graph` is False whenever `self.one_graph` (:4181) or
  the leaf `error_on_graph_break` (:4183). (The explicit `self.one_graph or
  self.error_on_graph_break` check at :1127 applies ONLY under active generic
  context managers.) The generic `step` handler ALSO re-raises immediately on
  `one_graph`/`error_on_graph_break` (:1880-1906) - there is no single
  enforcement site. So a break becomes a
  hard `Unsupported` error, surfaced by `_fullgraph_capture_frame`'s
  `except (Unsupported, UncapturedHigherOrderOpError, UserError)` handler
  (convert_frame.py:1540-1550).
- Empty-graph SkipFrame is disabled for export: the "No ops traced" SkipFrame at
  RETURN is gated by `not self.export and not self.one_graph`
  (symbolic_convert.py:6054-6067, export condition at :6059); export instead builds
  an empty graph (`_dynamo_graph_capture_for_export` handles
  `backend_input is None` by making a trivial `output(None)` gm,
  functional_export.py:1023-1027).
- No eager residual: because there are no breaks, `compile_subgraph` runs once
  at RETURN (symbolic_convert.py:6075) and produces a single graph; the whole
  frame is captured. The returned bytecode is used only for pytree
  flatten/unflatten replay (see below), not as an eager fallback.
- Compiled autograd + `backward_state` are unsupported in export
  (output_graph.py:1192-1198 `get_backward_state_proxy` raises "backward_state
  does not support export" for compiled autograd;
  output_graph.py:2557-2559 asserts no `backward_state` in export mode).

## pytree in/out flattening

- Input flattening happens BEFORE tracing:
  `_dynamo_graph_capture_for_export.inner` flattens `(args, kwargs)` via
  `pytree.tree_flatten` (or `_bind_spec_to_args` when a ShapesSpec/ParamsSpec is
  given) into `flat_inputs, in_spec` (functional_export.py:949-961), validates
  them with `check_user_input_output` (functional_export.py:962), and traces
  `ModuleToTrace.forward(*flat_inputs)` which re-`tree_unflatten`s inside the
  graph (functional_export.py:242). So Dynamo sees a flat calling convention;
  the structure lives in `in_spec`.
- Output flattening is captured by tracing `ExportTracerOutput` as the return
  value. When `config.log_graph_in_out_metadata` is on (patched on for export),
  `compile_subgraph` recognizes a single returned `NamedTupleVariable` whose
  `tuple_cls is ExportTracerOutput` and records, per flat output, an
  `OutputReturnInfo(kind, value)` classifying it as `"graph_out"` /
  `"input"` (passthrough) / `"constant"`, plus `out_spec`
  (output_graph.py:2310 out_spec, :2327-2350 per-output `OutputReturnInfo`;
  `ExportMetaData` dataclass at output_graph.py:541-560;
  `OutputReturnInfo` NamedTuple at output_graph.py:239).
- Graph-input provenance: at codegen, each grapharg's `Source` is recorded into
  `export_metadata.graph_input_idx_to_local_source`
  (output_graph.py:3205). Export uses this to map internal graph-input
  order back to user-input order.
- Rebuild in `_dynamo_graph_capture_for_export`: `DynamoGraphTransformer`
  (functional_export.py:252) is an `fx.Transformer` that creates fresh
  `arg_{i}` placeholders for every flat input, remaps old placeholders via
  `graph_input_order` (user idx -> graph placeholder idx, built from
  `GetItemSource.index` - int indices only since #196370,
  functional_export.py:1067-1074), turns
  closure-captured non-GetItem inputs into `get_attr`/buffer nodes
  (functional_export.py:362-382), and rewrites the output node per
  `graph_output_map` (functional_export.py:384-404). Then a `_PyTreeCodeGen`
  with `_PyTreeInfo(orig_arg_names, in_spec, out_spec)` is attached
  (functional_export.py:1088-1094) so the final GraphModule accepts/returns the
  ORIGINAL nested structure.
- In the simpler `dynamo_graph_capture_for_export` path, flatten/unflatten is
  done by executing the captured Dynamo bytecode: `DynamoBytecodeFlatten`
  (functional_export.py:576) runs the frame with a `backend_dummy` that raises
  `Yield` to steal the graph inputs, and `DynamoBytecodeUnflatten`
  (functional_export.py:606) runs it with a backend returning the flat outs;
  these are wired into `_DynamoBytecodeCodeGen.gen_var_bindings` /
  `generate_output` (functional_export.py:829-856) as `_dynamo_bytecode_flatten`
  / `_dynamo_bytecode_unflatten` calls in the generated `forward`.

## Dynamic shapes / constraints in export

- Export patches a strict shape config: `specialize_int/float=True`,
  `assume_static_by_default=True`, `automatic_dynamic_shapes=False`,
  `capture_dynamic_output_shape_ops=True`, `capture_scalar_outputs=True`,
  `constant_fold_autograd_profiler_enabled=True`,
  `log_graph_in_out_metadata=True`,
  `install_free_tensors=install_free_tensors_for_export` (True)
  (functional_export.py:972-987). i.e. everything is static unless the user
  explicitly marks a dim dynamic via `constraints` / `dynamic_shapes`.
- `constraints` (a `list[Constraint]`) flow through
  `fullgraph_capture(..., constraints=...)` ->
  `compile_frame(export_constraints=...)` and end up as OutputGraph's
  `export_constraints` (output_graph.py:761); they seed ShapeEnv per-dim
  DimDynamic during input wrapping (see dynamic-shapes.md).
- After tracing, `_suggest_or_raise_constraint_violation`
  (functional_export.py:447; skipped when a ShapesSpec/ParamsSpec is in use,
  :1031) rebuilds guards to detect violations:
  `graph_capture_output.build_guards(fn.__code__)`
  (functional_export.py:459-460) can raise `ConstraintViolationError`; then
  `shape_env.dim_constraints.solve()` + `.prettify_results(...)` produces the
  human-readable dynamic-shapes suggestion, and any constraint on a statically
  evaluated dim (`sympy.Integer` in `var_to_range`) is turned into a hard error
  (functional_export.py:472-512). `post_process_error_msg`
  (functional_export.py:56) rewrites the messed-up sources (we traced
  `ModuleToTrace`, not the user fn) back to user-facing input paths.
- Per-input dynamic dims for the rebuilt graph are computed from `constraints`
  (`c.t_id == id(x)`, non-relaxed, non-degenerate range) as
  `flat_args_dynamic_dims` and fed to `DynamoGraphTransformer`, which stamps
  each placeholder's `meta["val"]` fake tensor with a
  `StatelessSymbolicContext(dynamic_sizes=[DYNAMIC|STATIC ...])`
  (functional_export.py:1049-1061, :309-325).
- `build_guards` runs under `_compiling_state_context()` (sets the exporting
  flag) so the CheckFunctionManager same-frame sanity check is relaxed for
  export / unbacked sizes (functional_export.py:939; see guards.md same-frame
  note). Guards are NOT installed as a runtime cache entry - they exist only to
  extract shape constraints. (The `TODO: Need to attach guards`,
  functional_export.py:932, confirms guards are not yet a first-class export
  output.)

## Data flow (connections)

- output-graph: export drives `OutputGraph(export=True, export_constraints=...)`
  (export_constraints at output_graph.py:761). New serialization state `ExportMetaData`
  (output_graph.py:541, instance assigned :671/:1022) holds
  `graph_input_idx_to_local_source`, `output_return_type`, `out_spec`,
  `module_call_spec`, all populated during `compile_subgraph` codegen
  (output_graph.py:2327-2350, :3205) and `get_replayed_side_effect_source_refs`
  (:1041, submodule specs via `_ExportModuleSpecTrackerDict`; only called with
  `populate_export_metadata=True` when `side_effect_replay_policy` is
  warn/error, :2497-2500). Export skips the
  backend FakeTensorMode rebuild (`if not self.export`,
  output_graph.py:3006) and skips graph canonicalization - gated on
  `config.canonicalize_output_graph_node_order` AND `not self.export` AND
  `not torch.compiler.is_exporting()` AND not in a compiled-autograd region
  (output_graph.py:2938-2944); export canonicalizes later in
  `torch.export._trace._produce_aten_artifact` (_trace.py:844-845). Root-tracer input rule: see
  output-graph.md - `create_graph_input` records
  `source_to_user_stacks` for any export root input NOT
  `is_from_local_source(only_allow_input=True)` (output_graph.py:4357-4358,
  "Note [Export inputs must be explicitly passed in]").
- guards: export calls `CheckFunctionManager` via
  `GraphCaptureOutput.build_guards` (convert_frame.py:1239-1255) only to surface
  ConstraintViolationError; `strict_error` / `save` params exist for
  precompile-style serialization. Guard set is the same `OutputGraph.guards`
  GuardsSet; the SHAPE_ENV guard's `produce_guards` is where dim constraints
  come from (see guards.md, dynamic-shapes.md).
- dynamic-shapes: constraints -> ShapeEnv DimDynamic -> `dim_constraints.solve()`
  drives the export dynamic-shapes report. `automatic_dynamic_shapes=False`
  means export never auto-promotes dims; PGO is effectively bypassed (each
  export call `reset()`s Dynamo, functional_export.py:968-970).
  **Side effect on metrics (verified 2026-10-05 at `0d1d6015afd`):** that `reset()` goes through
  `torch/_dynamo/__init__.py:163` `reset_frame_count()` -> `utils.py:271-275`, which CLEARS the process-global
  `cumulative_time_spent_ns` and `compilation_time_metrics` and zeroes `curr_frame`. Any before/after delta of the
  `dynamo_timed` counters taken across an export is therefore wrong: a later export wipes an earlier lowering's totals,
  and the delta goes negative or drops phases. The call is a relative
  `from . import reset`, so a search for `_dynamo.reset(` misses it.
- side-effects: export patches `replay_side_effects=False`
  (functional_export.py:890-892, _trace.py:1073; also the torch.export
  `ExportDynamoConfig` default, _trace.py:168-169) so `codegen_update_mutated`
  only updates in-region `TempLocalSource` vars and drops eager-visible
  mutations on pre-existing objects (side-effects.md; side_effects.py:1530-1533).
  The drop is not fully silent: export also sets `side_effect_replay_policy="warn"`,
  so `compile_subgraph` warns listing candidate sources (output_graph.py:2497-2506).
  `codegen_hooks` (tensor hooks) is skipped when `replay_side_effects=False`
  (output_graph.py:2568). `restore_stack(..., value_from_source=not tx.export)`
  reconstructs stack values differently in export (output_graph.py:2583).

## Invariants / footguns

- `export=True` <=> `one_graph=True`; violation is an internal assert
  (symbolic_convert.py:5839-5845). Any graph break is a hard error, not a
  resume.
- Export traces a SYNTHETIC callable (`ModuleToTrace` or `op_overload_wrapper`),
  not the user fn directly, so all `Source`s / error messages refer to
  `ModuleToTrace.forward(*flat_args)`; they must be rewritten back
  (`post_process_error_msg` functional_export.py:56, `clean_export_root*`
  functional_export.py:84-232 strip `_export_root` from nn_module_stack, get_attr,
  call_module targets).
- Export inputs must be reachable from explicitly-passed locals: inputs not
  `is_from_local_source(only_allow_input=True)` are flagged via
  `source_to_user_stacks` (output_graph.py:4357-4358). Closure-captured tensors
  are recovered as `get_attr`/buffer nodes, not placeholders
  (functional_export.py:362-382), and `process_inputs` re-enables
  `allow_non_fake_inputs` so AOT can fakeify them (functional_export.py:767-782).
- `replay_side_effects=False` (export only) means mutations on pre-existing
  objects may NOT be replayed - export deliberately excludes eager-visible side
  effects from the graph contract (side_effects.py:1530-1533, config.py:100).
- `install_free_tensors_for_export=True` (config.py:600) keeps params/buffers as
  graph attributes so the exported graph is pytree-able;
  `install_free_tensors` must be False when entering
  `dynamo_graph_capture_for_export` (functional_export.py:886-887).
- Runtime guard checking DOES exist on the mainline export artifact, but only
  for SHAPE guards, not the full Dynamo guard set. `ExportedProgram.module()`
  with `check_guards=True` (default) generates a `_guards_fn` submodule and
  inserts a `call_module("_guards_fn", ...)` right after the placeholders, so
  guards run on every invocation (export/_unlift.py:854-893;
  `ExportedProgram.module` exported_program.py:1479 forwards `check_guards` to
  `_unlift_exported_program_lifted_states` at :1492; landed in PR #161178
  "shape guards" + #162684).
  `check_guards=False` instead installs a lighter forward pre-hook doing a
  subset - input count, tensor-ness, rank, symint range constraints + symbol
  equality, specialized scalars (_unlift.py:244-260; _export/utils.py:456
  `_check_input_constraints_for_graph`).
  Scope caveat: `_guards_code` is built by `_convert_guards_to_code`
  (exported_program.py:1797) purely from `shape_env.guards` - symbolic-shape
  relationships only; it strips `L['self']` guards and notes "_guards_code is
  mostly empty today." So dtype/device/id/type guards that torch.compile
  installs are NOT checked here.
  NOT a strict-vs-non-strict differentiator: `_guards_code` derives from the
  ExportedProgram's shape_env, which both strict and non-strict populate, so
  both `.module()` outputs get the same shape-guard/range checks. The genuine
  strict-only property is CAPTURE-TIME soundness (Dynamo bytecode analysis +
  graph-break-as-error), not runtime validation.
  The separate `functional_export.py:932` TODO ("Need to attach guards") is in
  the NEW Dynamo functional-export tracer and means THAT in-progress path has
  not wired guards through yet - it is NOT evidence the mainline artifact lacks
  runtime guard checks.
- `gm.meta["fake_mode"]` is set by capture but export's `_trace.py` deletes it
  before aten lowering (_trace.py:1085) - it is transient, not a stable output.
- Backend is a no-op capture (`fullgraph_compiler`); export never calls Inductor
  in this path - lowering to aten IR / decomps happens later in `torch/export`.

## Open questions

- Relationship/lifespan of the two capture builders
  (`dynamo_graph_capture_for_export` bytecode-replay vs
  `_dynamo_graph_capture_for_export` transformer) - which becomes canonical and
  when `use_new_tracer_experimental` / `use_legacy_dynamo_graph_capture` flip.
  UNVERIFIED
- SHAPE guards are already a runtime output via `_guards_fn` (see above); the
  open part is whether the FULL guard set (dtype/device/id/type) will become a
  first-class export output, and how the new functional-export tracer
  (functional_export.py:932 TODO "Need to attach guards") interacts with the
  precompile guard-serialization path (`save_guards`, `strict_error`). UNVERIFIED
- Exact `module_call_spec` / `preserve_module_call_signature` capture via
  `_ExportModuleSpecTrackerDict` side-effect tracking
  (output_graph.py:1041-1096) - only skimmed. UNVERIFIED
- Non-strict export path (`torch.compiler.is_exporting()` without Dynamo, e.g.
  make_fx) is out of scope here; only the strict/Dynamo path was studied.
  UNVERIFIED
- Legacy `torch._dynamo.export` (eval_frame.py) vs this functional_export path:
  not compared here. UNVERIFIED
