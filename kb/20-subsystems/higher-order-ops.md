# Higher-Order Operators (HOPs)

> How Dynamo captures control-flow / subgraph ops (cond, while_loop, scan,
> associative_scan, map, invoke_subgraph) and `torch.autograd.Function` by
> tracing a *nested* subgraph into its own FX graph rather than a flat opcode
> sequence. Files: `torch/_dynamo/variables/higher_order_ops.py` (6670 lines),
> `torch/_dynamo/variables/invoke_subgraph.py` (1508 lines), plus the
> `SubgraphTracer` machinery in `torch/_dynamo/output_graph.py` (5295 lines). See
> output-graph.md (SubgraphTracer basics), side-effects.md (scope safety),
> graph-breaks.md (fallback), symbolic-convert.md (inlining).
>
> Last verified against pytorch `4eccf1082c5` (2026-11-11); treat long interior ranges as
> +-2 lines. Places explicitly marked "not re-read" were not verified.
> - Bare `:NNNN` refers to the file named most recently in the same paragraph, EXCEPT
>   where explicitly qualified.

## Purpose

A HOP takes one or more *callables* as arguments (a "body function"). Dynamo
introspects the body by making a fresh nested `SubgraphTracer`, running the body
so its ops go into a *separate* fx.Graph, installing that graph as a submodule
attr on the OutputGraph, and rewriting the HOP call to reference the submodule.
The design NOTE is `output_graph.py:5264` ([HigherOrderOperator tracing
design], runs to EOF at :5295; the three in-code pointers to it are :1671, :4231
and :4374).
Two output disciplines exist:
- Control-flow HOPs (cond/switch/while_loop/scan/map): the HOP is NOT desugared;
  it stays a real op that dispatches to subgraph(s) at runtime. Uses
  `speculate_subgraph` (higher_order_ops.py:2055).
- "Auto output flattening" HOPs (invoke_subgraph, checkpoint/AC, autograd.Function,
  nested_compile_region, BaseHOP): desugared/inlined later (AOTDispatcher), so
  VTs "run ahead" and only tensor/symint VTs become graph outputs. Uses
  `speculate_subgraph_with_auto_output_flattening` (higher_order_ops.py:1680).
  Rationale/example in its docstring (:1770-1833).

## The HOP VariableTracker family (file:line)

Dispatch: `VariableBuilder` wraps any `HigherOrderOperator` value via
`TorchHigherOrderOperatorVariable.make` (builder.py:1894, imported :279), which looks up
`_hop_name_to_variable_class` (higher_order_ops.py:6638-6670, i.e. the last block in
the file) keyed by `value.__name__` (:2351); `BaseHOP` instances -> `BaseHOPVariable`
(:2357-2360; since #200474 constructed via the factory `VariableBuilder.create_internal_base_hop`,
builder.py:1034, rather than a direct constructor call); unknown -> graph break
`gb_type="unsupported HigherOrderOperator"` (:2361-2368). `autograd.Function.apply` is a separate path:
`AutogradFunctionApplyVariable` built in misc.py:966 (imported :959).
**Forward-AD custom `jvp` (11-12, #193277, `1e3e90ec552`):** in `AutogradFunctionVariable.call_apply` the "Unsupported custom jvp"
break (`variables/misc.py:953`) now fires whenever a dual level is live (`forward_ad._current_level >= 0`), hoisted above the
`requires_grad` gate, because forward-mode duals have `requires_grad=False` and the old check never ran (#192985: silent wrong tangent,
even under `fullgraph`). When the break is declined, a `DUAL_LEVEL` guard (`guards.py:3031`) makes entering a dual level later recompile.
Forward grad mode is deliberately unguarded (it over-breaks into a safe eager fallback). Capturing the `jvp` instead would mean routing
`apply()` through the `custom_function_call` HOP.

| VT class | HOP(s) | file:line | notes |
|---|---|---|---|
| `TorchHigherOrderOperatorVariable` | base | 2325 | `_ALLOW_FALLBACK_TO_EAGER: bool = True` default (:2330); `supports_input_mutation`/`supports_aliasing = False` defaults (:2333-2334); `__init_subclass__` (:2336) |
| `CustomFunctionHigherOrderOperatorVariable` | custom_function_call | 2419 | |
| `CondHigherOrderVariable` | cond | 2449 | 2-branch; `_ALLOW_FALLBACK_TO_EAGER=False` (:2451); `_merge_graph_inputs` |
| `SwitchHigherOrderVariable` | switch | 2678 | N-branch; `_ALLOW_FALLBACK_TO_EAGER=False` (:2680), no mutation/alias |
| `CallTorchbindHigherOrderVariable` | call_torchbind | 2905 | |
| `WhileLoopHigherOrderVariable` | while_loop | 2976 | `_ALLOW_FALLBACK_TO_EAGER=False` (:2978); `_call_while_loop` :759 |
| `WhileLoopStackOutputHigherOrderVariable` | while_loop_stack_output | 2996 | `_ALLOW_FALLBACK_TO_EAGER=False` (:2998) |
| `AssociativeScanHigherOrderVariable` | associative_scan | 3015 | `_ALLOW_FALLBACK_TO_EAGER=False` (:3017) |
| `ScanHigherOrderVariable` | scan | 3247 | `_ALLOW_FALLBACK_TO_EAGER=False` (:3249); opts into `supports_input_input_aliasing=True` for `combine_fn` (:3396, #199688) |
| `MapHigherOrderVariable` | map_impl | 3545 | `_ALLOW_FALLBACK_TO_EAGER=False` (:3547) |
| `PrintHigherOrderVariable` | print | 3729 | since #201483 lazy str args become `OpaqueStr` graph inputs via `_lazy_str_proxy` (:3733); see "print HOP format strings" under Data flow |
| `ExecutorchCallDelegateHigherOrderVariable` | executorch_call_delegate | 3798 | |
| `FunctorchHigherOrderVariable(UserFunctionVariable)` | functorch (vmap etc.) | 3870 | `should_allow_nested_graph_breaks` (:3879) |
| `FunctionalCallVariable` / `ReparametrizeModuleCallVariable` | functorch subclasses | 3883 / 3893 | |
| `WrapHigherOrderVariable` | (shared base, no HOP of its own) | 3908 | canonical auto-flatten base: `create_wrapped_node` (:3928), `install_subgraph_in_output_graph` (:3914). Since #185738 its `_HOP_NAME` is the placeholder `"wrapped higher order operator"` and it does NOT opt into mutation/aliasing |
| `WrapOperatorHigherOrderVariable(WrapHigherOrderVariable)` | wrap | 4054 | NEW in #185738: the `"wrap"` entry of `_hop_name_to_variable_class` now maps here (:6646); opts in to mutation+aliasing (:4056-4057) |
| `WrapWithSetGradEnabledHOV` / `WrapWithAutocastHOV` | wrap_with_set_grad_enabled / _autocast | 4060 / 4155 | |
| `FlexGemmHigherOrderVariable` | flex_gemm | 4270 | `_ALLOW_FALLBACK_TO_EAGER=False` (:4272); realizes option dicts via `_guard_flex_gemm_constant` (:4258, called :4312-4313): guards nested option-dict keys (#196320) and, since #201127, specializes symbolic numeric option values with `specialize_symnode` (:4267; renamed from `_guard_dict_keys`) |
| `HintsWrapperHigherOrderVariable` | hints_wrapper | 4358 | `_ALLOW_FALLBACK_TO_EAGER=False` (:4360) |
| `OutDtypeHigherOrderVariable` / `StrictModeHigherOrderVariable` | out_dtype / strict_mode | 4449 / 4493 | strict_mode `_ALLOW_FALLBACK_TO_EAGER=False` (:4495) |
| `CheckpointHigherOrderVariable(WrapHigherOrderVariable)` | (tag_)activation_checkpoint | 4583 | AC |
| `DynamoBypassingWrapperHigherOrderVariable` | dynamo_bypassing_wrapper | 4672 | |
| `ExportTracepointHigherOrderVariable` | _export_tracepoint | 4733 | |
| `RunWithRNGStateHigherOrderVariable` | run_with_rng_state | 4758 | |
| `InlineAsmElementwiseHigherOrderVariable` | inline_asm_elementwise | 4783 | |
| `AutoFunctionalizeHigherOrderVariable` | auto_functionalized(_v2) | 4808 | |
| `FlexAttentionBackwardHighOrderVariable` / `FlexAttentionHigherOrderVariable` | flex_attention(_backward) | 4833 / 5137 | custom `create_wrapped_node` |
| `TraceWrappedHigherOrderOperatorVariable` | trace_wrapped | 5116 | |
| `AutogradFunctionApplyVariable(VariableTracker)` | autograd.Function.apply | 5301 | traces fwd+bwd subgraphs, emits `autograd_function_apply` HOP |
| `BaseHOPVariable(WrapHigherOrderVariable)` | any `BaseHOP` | 6283 | |
| `LocalMapWrappedHigherOrderVariable(WrapHigherOrderVariable)` | local_map_hop | 6328 | |
| `InvokeSubgraphHigherOrderVariable(WrapHigherOrderVariable)` | invoke_subgraph | invoke_subgraph.py:1242 | reuse cache; flags at :1243-1248 |

Error handling: `add_hop_context` class decorator (:2269-2323, applied via
`__init_subclass__` :2336) wraps `call_function` so any `Unsupported` (or
`ObservedException`) bubbling out of a HOP is tagged with `_hop_name` (:2292-2294,
:2300-2307; only the deepest HOP tags); if `_ALLOW_FALLBACK_TO_EAGER=False`
(cond/switch/while_loop/while_loop_stack_output/associative_scan/scan/map/flex_gemm/
hints_wrapper/strict_mode/invoke_subgraph) it is re-raised as
`UncapturedHigherOrderOpError` ("doesn't work unless captured completely",
constructed :2311-2317) - i.e. a hard error, not a silent eager fallback.
**The flag is NOT mandatory.** The class-creation check
(:2281-2284) only raises if the flag is explicitly `None`; the base class defaults it
to `True` (:2330), so a subclass that omits it silently inherits FALLBACK-ELIGIBLE
behavior (which is exactly how `CheckpointHigherOrderVariable` gets it, see below).

## speculate_subgraph tracing mechanism

`speculate_subgraph(tx, f, sub_args, sub_kwargs, description, ...)`
(higher_order_ops.py:2055; the design NOTE pointer is at :2054). Steps:
1. `LazyVariableTracker.realize_all((f, sub_args, sub_kwargs))` so guards on args
   land in the *parent* graph (:2116).
2. `with tx.output.subtracer(source_target, tracer, description) as subtracer`
   (:2120) - pushes a nested `SubgraphTracer` and increments the scope id (see
   input lifting below).
3. `get_hop_args` (:1642) -> `validate_args_and_maybe_create_graph_inputs`
   (:1147) creates the subgraph's *explicit* placeholders per
   `set_subgraph_inputs` mode.
4. `trace_hop_function` (:1539) actually runs `f.call_function(tx, args,
   sub_kwargs)` (:1595) - this INLINES the body into the same `tx`
   (InliningInstructionTranslator) but ops flow into `subtracer.graph` because
   `subtracer` is now `current_tracer`. Wrapped in optional grad-mode ctx
   (`dynamo_enable_grad` :210) and side-effect save/restore (see Constraints).
5. Optional output flattening (`should_flatten_outputs`): tree_flatten the output
   VT, and if `remove_consts_from_outputs`, split constants out into `OutputSpec`
   (:104) so the fx graph carries only proxies (:2138-2168).
6. Create the subgraph's `output` node from the output proxies, after lifting any
   output proxy that was an un-lifted freevar via
   `subtracer.maybe_lift_tracked_freevar_to_input` (:2196-2208).
7. `move_lifted_freevars_phs_to_end` (:1428) reorders placeholders so explicit
   inputs precede lifted freevars; `check_aliasing_and_input_mutation` (:1482)
   enforces the strictness flags.
8. Returns `((output_vt, OutputSpec), graph, lifted_freevars)`. On any
   `Unsupported` the whole thing logs and re-raises (:2243-2256) - subgraph tracing
   is all-or-nothing.

`speculate_subgraph_with_auto_output_flattening` (:1680) is the same skeleton but
returns `(output, graph, lifted_freevars, graph_output_vts, SubgraphTracingInfo)`
(the dataclass is at :136). Key difference: it walks the output VT
(`VariableTracker.visit`, :1923) collecting ONLY tensor/SymNode/CustomClass VTs
as `graph_output_vts` (the actual fx outputs), leaving `output` free to be an
arbitrary Python object Dynamo keeps tracing with (NOTE [Separation of graph outputs
and output VTs] **:1890**). When `allow_side_effects`, subgraph intermediates that
escape via outer-scope mutation are appended as extra outputs
(`collect_intermediate_outputs` :686, NOTE [Return subgraph intermediates as subgraph
outputs] **:1925**).

`set_subgraph_inputs` modes (`SetSubgraphInputs = Literal[...]` at **:98** with the
"single source of truth for the runtime asserts" comment at :95-97; the explanatory
NOTE [argument `set_subgraph_inputs`] is inline in `speculate_subgraph`'s signature at
**:2067-2075**; validated by `get_args(SetSubgraphInputs)` runtime asserts at :1837
and :2097):
- `"automatic"` (default/recommended, :2076): explicit args are appended untouched
  (:1200-1202); everything actually used gets lifted lazily as a freevar during
  body tracing. Only mode that supports `sub_kwargs` (:2103-2112).
- `"flatten_manual"`: pytree-flatten args, then recurse as `"manual"`
  (:1166-1187). For tensor/symnode-only HOPs.
- `"manual"`: caller controls placeholder creation; consts get a `const_unused`
  placeholder (:1237-1250); `AutogradFunctionContextVariable` special-cased
  (:1253-1261); tensors -> `create_graph_input` + `wrap_fx_proxy_cls`
  (:1263-1279); anything else -> graph break "HOP body taking non-Tensor as
  input" (:1281-1291).
- `"automatic_with_forced_inputs"`: eagerly inserts a placeholder per user arg in
  order (used by autograd.Function bwd so fwd/bwd input counts line up,
  :1203-1235). NEW (#200311): an optional `overridden_bwd_args_dtypes` (param :1154,
  applied :1213-1219, threaded through `get_hop_args` and
  `speculate_subgraph_with_auto_output_flattening`) retypes forced tensor inputs to the
  dtypes declared by `ctx.set_output_grad_dtype`.

After tracing, the body graph is wrapped as a `GraphModule` and installed:
`OutputGraph.install_subgraph(name, gm)` (**output_graph.py:3628**) uniquifies the
name via `get_unique_name_wrt(..., requires_suffix=True)` (:3629) and registers it via
`register_attr_or_module(sub_gm, next_name, source=None)` (:3634).
`make_attr` is NOT in `output_graph.py` - it lives at **`higher_order_ops.py:2259`**. It emits the `get_attr` node the HOP call references and is
called from (among ~20 sites) `higher_order_ops.py:1003-1004,2657-2658,2886,3231,3525` and
`invoke_subgraph.py:1141` (imported there at :1065). The HOP call node itself is built
by `add_call_function` (higher_order_ops.py:281) /
`_call_function_and_unflatten_output` (:414, control-flow) /
`_call_function_with_auto_output_flattening` (:374, desugared HOPs). Both
reproxify the original output VTs onto the HOP call outputs
(`overwrite_tensor_vt_proxy` :336) so the outer graph references the HOP results.

cond specifics: trace both branches (`speculate_branch` **:2561**, and a second
`speculate_branch` for switch at :2790) with checkpoint-and-rollback semantics
(comment **:2548-2559** - asserts equal graph states, unions guards, disallows side
effects "because of the path explosion problem"), require identical output treespecs,
then `_merge_graph_inputs` (**:1320**) unifies both branches' lifted-freevar
signatures into `shared + unique_true + unique_false` blocks so the single `cond` op
passes one operand list. Const predicate -> specialize into one branch with a
`UserWarning`.

## SubgraphTracer / input lifting

`SubgraphTracer(fx.Tracer)` (**output_graph.py:4197**). Its docstring states the split:
"SubgraphTracer is responsible for building the graph while OutputGraph is
responsible for compiling and executing the graph" (:4198-4203). OutputGraph owns a
list of tracers with one root (output-graph.md); `root_tracer` :1369,
`current_tracer` :1373, `is_root_tracer` :1376; graph-mutating ops proxy through
`current_tracer` (`OutputGraph.create_proxy` :1673, `create_node` :1676, with the
design-NOTE pointer at :1671).

`OutputGraph.subtracer(source_target, prior_tracer, description)` (**:1683**) is the
contextmanager that creates a child
`SubgraphTracer(self, parent=self.current_tracer, ...)` (:1701-1707) unless a
`prior_tracer` is passed (whose `.parent` must be the current tracer, :1691-1696),
appends it to `self.tracers` (:1709), and wraps the body in `enter_new_scope()` (:1689)
which bumps the thread-local scope id (`current_scope_id.py`: `current_scope_id` :28,
`enter_new_scope` :36). Nesting is
arbitrary (HOP inside HOP).

Per-tracer state relevant to HOPs (`__init__` from :4205):
- `lifted_freevars: dict[fx.Proxy, fx.Proxy]` (**:4248**) - outer-graph proxy -> this
  subgraph's placeholder. Ordered; drives the HOP call's operand list.
- `parent` (:4232), `source_target` (:4233), `bound_symbols` (**:4256**),
  `traced_with_externally_visible_side_effects` (:4268),
  `allow_side_effects_in_hop` (:4272), `side_effect_stack` (:4276),
  `traced_sources: OrderedSet[Source]` (**:4280**, invoke_subgraph reuse),
  `source_fn_stack` (:4295-4302, inherited-and-extended from the parent),
  `_input_versions_at_beginning` (**:4308**, for mutation detection),
  `coor_current_device_index_var` (:4229, NEW - see the sibling-subgraph footgun).

Input lifting - the core nested mechanism (NOTE [Nested SubgraphTracer and
free_variable handling] **output_graph.py:4372**, with "Read NOTE [HigherOrderOperator
tracing design] first" at :4374):
- `create_graph_input(name, type_expr, example_value, before, source)` (**:4648**)
  adds a `placeholder`, sets its example_value, records it in
  `input_name_to_proxy`, and auto-lifts free basic symbols in tensor
  sizes/strides (`_lift_basic_symbols` **:4997**, called from :4756 and :4770).
  Non-root tracers may omit `source`; the root RAISES if `source is None`
  (:4666-4669). **Export is stricter still**: for the export root tracer a `None`
  source raises (:4681-4685) and the source must additionally satisfy
  `is_from_local_source(source, only_allow_input=True)` (:4686).
- `_create_proxy` (**:4362**, and `create_node` :4599): whenever
  `self.parent is not None` (:4405), every arg is run through
  `maybe_lift_tracked_freevar_to_input` (**def :4837**, call site :4409) BEFORE the
  proxy is made. So any outer value used inside a subgraph is automatically pulled in
  as a placeholder. Explanatory comment at :4383-4385. (`SubgraphTracer.create_proxy`
  :4342 is the thin timing wrapper that forwards to `_create_proxy`.)
- `lift_tracked_freevar_to_input(proxy)` (**:4780**, pointer comment :4779): recursion
  up the parent chain (:4814-4815) so an outer value becomes an input at every
  intervening subgraph level; dedups via `bound_symbols` (:4799-4803) and existing
  `lifted_freevars` (:4808-4809), and records the new mapping at :4834. **Never valid
  on the root tracer** - `if self.parent is None: raise AssertionError` (:4786-4789).
  (#193254 proposed downgrading that to a graph break; only its explanatory comment
  landed, :4783-4785 - the branch is still a hard `AssertionError`. See the sibling-
  subgraph footgun below.)
- Untracked freevars never reach here: the InstructionTranslator's LOAD_DEREF/
  LOAD_GLOBAL builds a Variable, which lifts to the *root* tracer's input, then
  the code above lifts it inward (NOTE :4372+, case 2 at :4387-4394).

Mutation/alias detection (post-trace, per subtracer):
- `has_input_mutation()` (**:5155**) compares tensor placeholder `_version` at
  creation vs end (against `_input_versions_at_beginning` :4308); returns mutated
  placeholder indices.
- `has_aliasing(*, allow_input_input_aliasing=False)` (**:5215**) checks input-input
  (skipped when the flag is set, :5228), output-output, and input-output storage
  overlap via `get_tensor_storages` (higher_order_ops.py:496).
  It does NOT use
  `StorageAliasingTracker` (higher_order_ops.py:591); that tracker's only user is
  `collect_intermediate_outputs` (:698), for filtering aliased escaping intermediates.
- `has_aliased_input_mutation()` (**output_graph.py:5189**, #199688) - mutation of an input
  that shares storage with another input; only consulted when `supports_input_input_aliasing`
  (higher_order_ops.py:1506-1507), see the capability paragraph below.

## Constraints (no side effects / no graph breaks in subgraphs)

No graph breaks: a graph break inside a body raises `Unsupported`, which
propagates out of `speculate_subgraph`'s try/except (re-raised :2243-2256)
because the inlined body is not independently resumable - there is no partial
subgraph + resume-function story for a HOP body. For fallback-eligible HOPs the
exception becomes a graph break at the HOP call site in the parent; for
`_ALLOW_FALLBACK_TO_EAGER=False` HOPs it becomes a hard `UncapturedHigherOrderOpError`
(:2311-2317). Inlining functorch HOPs opt into nested breaks via
`should_allow_nested_graph_breaks` (`FunctorchHigherOrderVariable` :3870, method :3879).
The parent-side graph-break machinery is `break_graph_if_unsupported`, at
`symbolic_convert.py:1150` (with `step_graph_break` :2047 and the `SpeculationLog`
checkpoint/rollback class at :349, its `SpeculationLogDivergence` at :542).

**Activation checkpointing is the canonical FALLBACK-ELIGIBLE HOP, and its
graph-break posture is "region falls back to eager AC", not "partial capture"**
(2026-08-27; verified at 4eccf1082c5).
`torch.utils.checkpoint.checkpoint` is
intercepted by IDENTITY at `torch/_dynamo/variables/builder.py:1674`
(`is_utils_checkpoint`, `torch/_dynamo/utils.py:5171`) and replaced with
`tag_activation_checkpoint`, or `wrap_activation_checkpoint` when
`torch._functorch.config.functionalize_rng_ops`
(`build_checkpoint_variable` `utils.py:5193`, the branch at :5203-5204) - so the
user's `use_reentrant` never selects the traced
implementation: the HOP's own impl hardcodes `kwargs["use_reentrant"] = False`
(`torch/_higher_order_ops/wrap.py:488`) and vanilla AC is routed through the SAC
TorchDispatchMode path with an always-recompute policy
(`torch/_higher_order_ops/wrap.py:472-476`).
`CheckpointHigherOrderVariable` (:4583) sets NO `_ALLOW_FALLBACK_TO_EAGER`, so it
inherits `True` (:2330): a break in the body raises `Unsupported`, gets tagged
`_hop_name` (:2303-2308, rendered as "Higher Order Operator: ..." by
`augment_exc_message_with_hop_name`, `exc.py:835-841`), and becomes an ordinary graph
break AT THE CHECKPOINT CALL SITE -
the whole checkpointed region then runs under EAGER `torch.utils.checkpoint` and is
never compiled. Ground truth: `test/dynamo/test_activation_checkpointing.py:812`
`test_fallback` asserts exactly 2 frames (the `sin` before, the `cos` after) for a
`gn` containing two `graph_break()`s. Under `fullgraph=True` it is a hard
`Unsupported` (`test_error_msg`, :1730). NGB does NOT help: the
HOP-nesting conjunct `self.output.current_tracer.parent is None` in
`should_compile_partial_graph` (**symbolic_convert.py:4062**, comment :4061 "Do not
allow nested graph breaks in HOPs") is unconditional. One tunable cause of AC breaks:
`allow_side_effects` on this VT is `torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint`
(:4589-4591, default False at `config.py:802`), so an outer-scope mutation inside the
region breaks unless the user opts into the documented eager/compile divergence.
NEW (#193593, the `UserMethodVariable` split): a `context_fn` that is a bound method is
resolved via `guard_as_python_constant()`; if its receiver was built inside the region
that fails and Dynamo graph-breaks with
`gb_type="checkpoint context_fn bound to a non-constant receiver"`
(higher_order_ops.py:4612-4630) instead of the generic error.

No cross-scope side effects: `is_side_effect_safe(m)` (**base.py:307-316**) returns
True in the top-level scope or when the mutated VT's `.scope` equals the current
scope id. The top-level test is a named helper `_is_top_level_scope` (def **:303**,
called at :313), which today is literally `scope_id == 1` (:304) - go through the
helper rather than hardcoding the constant. Since `subtracer` bumped the scope
id, mutating any outer-scope object inside a HOP body fails the check -> graph break
`gb_type="HOP: Unsafe side effect"` (`SideEffects.check_allowed_side_effect`,
**side_effects.py:497**, raise at :528-530; see side-effects.md). VTs stamp
`.scope = current_scope_id()` at construction
(**base.py:165-167**: `self.scope = 0` for the sentinel case at :165, else
`current_scope_id()` at :167).

**`check_allowed_side_effect` has named
escape hatches that are consulted BEFORE any scope reasoning** (side_effects.py:497+),
which materially weakens the flat statement "no side effects in subgraphs":
1. `AutogradFunctionContextVariable` is unconditionally allowed (:502-503), with the
   comment "People do things like `self.dim = dim` inside autograd.Function. These are
   benign." (:500-501)
2. `should_allow_externally_visible_side_effects_in_subtracer()` (:504) - allow and
   `_maybe_record_side_effect(item)`.
3. `should_allow_side_effects_in_hop()` (:507) - same, and this is the flag
   `SubgraphTracer.allow_side_effects_in_hop` (output_graph.py:4272) that
   invoke_subgraph/AC set.
4. `is_reconstructing_generator()` (:510) -> `unimplemented`, with an admitted gap in
   its own comment (tensor mutation, `test_generator.py::test_reconstruct_generator_tensor_mutation`).
So the accurate rule is: **cross-scope mutation is rejected by DEFAULT, and the
allow-list is three explicitly-named predicates plus autograd ctx** - each of which
also RECORDS the side effect rather than ignoring it, which is what lets the escaping
intermediates become extra graph outputs.

Side-effect restoration: `trace_hop_function` (**:1539**) snapshots
`side_effects.clone()` before tracing and restores it after (:1581-1606), while
`track_runahead_tensor_and_symvar_side_effects` keeps tensor-tracking so later
tracing reuses proxies for already-seen tensors (:1603-1605). Flip-flop
outer-scope attr writes (e.g. a context manager toggling a flag) are deferred and
validated as nullified via `defer_side_effect_checks()` (:1588-1592). HOPs that
genuinely allow side effects (invoke_subgraph, AC) instead enter
`dynamo_allow_side_effects_in_hop` (**:224**) and return the escaping intermediates
as extra graph outputs.
What this snapshot does NOT cover: generators. `LocalGeneratorObjectVariable`s are
registered frame-wide on the OutputGraph (`track_generator`, output_graph.py:1069,
called from `variables/functions.py:1352`; list declared at output_graph.py:883 with a
comment saying it lives there precisely because SideEffects "is cloned/swapped during
HOP speculation") and are closed only in `compile_subgraph` (`close_local_generators`
:1072, called at :2492-2493 on the fast path and :2532 otherwise). Nothing in
`higher_order_ops.py` touches `local_generators`, so a generator created inside a HOP
body is closed later, at frame exit, while the ROOT tracer is current.
**TENTATIVE (open PR #199929 for issue #199919, reported as a 2.14 regression after
#157149 landed 2026-07-14):** that cleanup emits the generator's close/finally ops into
the OUTER graph while they reference the body subgraph's proxies, failing graph lint
with "does not belong to this Graph". The PR proposes a `scoped_local_generators`
context that closes body-created generators inside the body subgraph when speculation
succeeds and drops them when it fails. Not landed at 4eccf1082c5 (no
`scoped_local_generators` in tree); the failure mode is UNVERIFIED by repro here -
only the code shape above was checked.

Input mutation / aliasing: gated by per-HOP `supports_input_mutation` /
`supports_aliasing` flags passed (keyword-only) to `check_aliasing_and_input_mutation`
(**:1482**, params :1486-1488); violation -> graph break with the offending graph
(`gb_type`s "Encountered input mutation/aliasing during higher order op tracing", plus
"Encountered mutation of an aliased input ..." at :1511 when `supports_input_input_aliasing`,
:1492-1536). invoke_subgraph allows input mutation but forbids aliasing because
it is not desugared: `supports_input_mutation = True` at **invoke_subgraph.py:1245**;
since #185738 it no longer sets `supports_aliasing` itself and inherits `False` from
`TorchHigherOrderOperatorVariable` (higher_order_ops.py:2334) - the explanatory
comment remains at invoke_subgraph.py:1247-1249 (now attached to
`filter_aliased_intermediates = True`, :1250).

**THE POLICY IS STRICT-BY-DEFAULT AS OF #185738 (jansel, `0b024469902`, landed
2026-09-23); it was PERMISSIVE-by-default before.** Both
`speculate_subgraph_with_auto_output_flattening` (**:1746-1747**) and
`speculate_subgraph` (**:2082-2083**) default `supports_input_mutation` and
`supports_aliasing` to
`False`, and `TorchHigherOrderOperatorVariable` declares the same as class
attributes (**:2333-2334**, comment at :2331-2332: "Speculated HOP subgraphs are
strict unless a concrete HOP explicitly opts into mutation or aliasing
semantics"). Previously BOTH defaulted to `True`, so every caller and every
wrapping-HOP subclass inherited permissive semantics unless it opted out - a HOP
implementing neither could silently capture an invalid body graph. Concrete
transparent wrappers that genuinely preserve body semantics now opt in by name:
`wrap` (via the NEW `WrapOperatorHigherOrderVariable` :4054-4057 - the shared
`WrapHigherOrderVariable` base :3908 no longer opts in, so `hints_wrapper`,
`BaseHOPVariable`, `local_map_hop` and invoke_subgraph's aliasing all inherit strict;
`create_wrapped_node` forwards `self.supports_*` at :3969-3970), `flex_gemm` (:4273-4274),
checkpoint (:4585-4586), `dynamo_bypassing_wrapper` (:4674-4675), the set-grad /
autocast wrappers (:4067-4068 / :4162-4163), and `autograd.Function` (per-call
kwargs at :5627-5628, :5759-5760, :5817-5818). Note that the grad-conditional
`self.supports_* = not torch.is_grad_enabled()` assignments (cond **:2463-2464**,
the switch family **:2694**) sit on top of class defaults that are now `False`.

**A THIRD, NARROWER CAPABILITY EXISTS BECAUSE A BOOLEAN COULD NOT EXPRESS FLEX
ATTENTION'S RULE.** `supports_input_input_aliasing` (**:1488**, defaults `False`
at **:1751** and **:2087**) is threaded to
`SubgraphTracer.has_aliasing(allow_input_input_aliasing=...)`
(**:1521-1523** -> **output_graph.py:5215**, branch at **:5228**). It permits
read-only lifted captures that are views sharing storage while still forbidding
outputs that alias inputs or each other. It is enabled at three sites: two spelled
`supports_input_input_aliasing=(fn_name == "mask_fn")`
(**:4914** and **:5206**, i.e. flex-attention forward and direct-backward
tracing; score-mod graphs keep the broader output-alias support instead), and
[**#199688 (landed 10-08), the THIRD site:
`ScanHigherOrderVariable`** (class **:3247**) passes `supports_input_input_aliasing=True`
(**:3396**), so `combine_fn` may take several views of one storage (e.g. K/V split from a
fused QKV). Because scan, unlike flex, permits input MUTATION under inference, the flag
now also triggers a new check: `SubgraphTracer.has_aliased_input_mutation`
(**output_graph.py:5189**), called at **higher_order_ops.py:1506-1507** (gb_type at :1511),
rejects a write to any input that shares storage with another input (**GB8504**). Functionalization treats
subgraph inputs as independent, so such a write would not be seen through the other view.
`_check_alias_and_mutation` (`_higher_order_ops/utils.py:630`, keyword `allow_input_input_aliasing` :631) takes the same flag so
functionalization agrees with Dynamo. Input-output and output-output aliasing stay
rejected. A future HOP that opts in inherits the mutation check automatically.]
#185738's body records the rejected alternatives: broadly enabling aliasing for
`mask_fn` would admit unsupported output aliases, and cloning the captured views
would change semantics and cost.

**THE NON-`fullgraph` ARM OF THESE REFUSALS IS A PERFORMANCE CLIFF, NOT AN
ERROR.** Under `fullgraph=True` an alias/mutation violation raises; under
ordinary compilation Dynamo records a graph break and flex attention falls back
to **eager dense attention, which can materialize the full scores matrix**. So
tightening a HOP capability shows up downstream as an OOM or a throughput
regression rather than as a failure - budget for that when flipping one.

**`register_post_accumulate_grad_hook` on the sourceless path now GRAPH-BREAKS**
rather than lowering through the ordinary hook HOP, because Dynamo cannot
preserve post-accumulate semantics for an intermediate tensor without compiled
autograd (`gb_type="register_post_accumulate_grad_hook on an intermediate
tensor"`, **variables/tensor.py:2381-2391**, inside the `if not self.source:` branch
:2341 after the compiled-autograd case :2345). `Tensor.register_hook` keeps
`supports_aliasing=True` - returning the incoming gradient unchanged is legal -
but now sets `supports_input_mutation=False`, since modifying it in place is not
(**variables/tensor.py:2422-2425**). The capability arguments are keyword-only
(`*` at higher_order_ops.py:1485) so two adjacent booleans cannot be silently
transposed.

## Data flow (connections)

- symbolic-convert: HOP `call_function` runs during opcode tracing;
  `trace_hop_function` calls `f.call_function` which spins up an
  InliningInstructionTranslator that writes into the current subtracer. Graph
  break -> `Unsupported` unwinds to the parent translator's
  `break_graph_if_unsupported` (**symbolic_convert.py:1150**).
- output-graph: subgraphs are submodules installed via `install_subgraph`
  (**output_graph.py:3628**) into `OutputGraph.nn_modules`; body proxies/nodes are
  built through the same `create_proxy`/`create_graph_input` path as the root
  graph; all guards/GraphArgs/shape symbols discovered while tracing a body
  accrue to the single OutputGraph (NOTE :5264+).
- side-effects: scope-id safety (base.py:307), snapshot/restore in
  `trace_hop_function`, and extra-output escape for allow-side-effects HOPs (see
  side-effects.md "Cross-scope mutation inside a HOP").
- invoke_subgraph reuse: `InvokeSubgraphHigherOrderVariable.install_subgraph_in_output_graph`
  (**invoke_subgraph.py:1253**) dedups identical body GraphModules via
  `are_same_graph_modules` (higher_order_ops.py:1032) keyed by fn `__code__`
  against a per-TracingContext `InvokeSubgraphCache`; `_call_function` (**:1334**)
  additionally supports guard-based or `reuse_hash_fn`-based subgraph reuse that
  "stamps out" a previously traced subgraph without re-tracing (the reuse plumbing
  reads `tracing_info.traced_sources` at :1447 and :1475 and passes it on at
  :1453/:1477/:1482). `traced_sources` (SubgraphTracer, output_graph.py:4280)
  feeds the reuse-eligibility/guard collection; see the completeness footgun below,
  which is where reuse SOUNDNESS actually lives. Legal region inputs (as of #192003,
  landed 2026-08-06) are leaf tensors, symints, constants, and **sourceful**
  `UserDefinedObjectVariable`s. That change tightened an existing hole: SOURCELESS
  nn.Modules had been accepted as region inputs with NO CHECKING AT ALL (the old
  `InputTag.MODULE` matched on class alone), and are now correctly rejected so the
  region just retraces.
  REUSE LOOKUP RUNS ON EVERY CALL, not just the first: `build_input_fingerprint`
  (**invoke_subgraph.py:224**) flattens (args, kwargs) into `InputFingerprint`
  (NamedTuple :181) leaves tagged by `classify_vt` (**:206**) as
  `InputTag.TENSOR/SYMNODE/CONSTANT/OBJECT` (enum **:174**, returns at
  :209/:211/:213/:220). Fast path `build_fingerprint_fast` (**:251**) is an untraced
  Python loop, taken only when kwargs is empty AND every arg is already a leaf VT;
  anything nested falls to `build_fingerprint_with_pytree` (**:268**), which
  historically `_make_inlined(tx, pytree.tree_flatten)`-traced pytree's own recursive
  Python implementation on EVERY invocation and now recurses natively instead (see
  footguns). `is_reusable` (**:661**) is a three-phase check, documented in
  its own docstring at :670-676: (1) treespec + per-input tag/metadata match against
  `condition.input_checks`, (2) mutation check on remapped `traced_sources`
  (:798-802), (3) re-evaluate snapshotted guards under a `build_source_replacement`
  (**:635**) old->new source map.
  NEW (#192608, landed 2026-09-16): phase-1 equality is now VALUE-IDENTITY, not `==`.
  The treespec check (:680-687) goes through `_treespecs_identical` (**:647**), and the
  CONSTANT value compare (:762) and `are_same_graph_modules`' catch-all arg compare
  (higher_order_ops.py:1055) through `constants_identical` (**torch/_dynamo/utils.py:1250**),
  which compares float/complex by IEEE-754 bit pattern, recursively through
  list/tuple/`torch.Size`/set. So a region specialized on `0.0` no longer stamps out for
  `-0.0`, and `nan` constants now match each other.
  **Per-tag comparison semantics differ deliberately, and the differences ARE the
  soundness argument** (recorded by `build_reuse_condition` **:523**, the tag/metadata
  contract stated in its docstring at :533; compared in `is_reusable` at :713+):
  - `TENSOR` records `extract_tensor_metadata(example)` (**:563**) - shape/stride/
    dtype/device/requires_grad - recorded here rather than left to guards because
    TENSOR_MATCH guards for subgraph inputs may already exist before tracing and so
    never appear in the guard delta. Compared at :713-731.
  - `SYMNODE` records `sym_num_key(vt.sym_num)` (**:569**), i.e. the sympy EXPRESSION,
    not object identity - see the `expr`/`_expr` footgun below. Compared at :732-744
    (the `sym_num_key` compare itself is :737).
  - `CONSTANT` records `(type(vt.value), vt.value)` - **the TYPE is part of the key**
    (**:578**). `Mode.ADD == 1` and `True == 1` compare equal, but an
    `isinstance()` inside the region traces differently for each, and a *value* guard
    cannot catch a type change that alters the trace, so the type mismatch returns
    False directly rather than deferring to the source check (:751-761). Enum members reach
    this path via `is_constant_like` (**:192**): they are `UserDefinedObjectVariable`,
    not `ConstantVariable`, but are immutable singletons, so value comparison is
    exactly as sound as it is for a real constant.
  - `OBJECT` records **no metadata at all** (`(InputTag.OBJECT, None)`, **:580**).
    Reuse safety comes entirely from re-evaluating the guards already installed on that
    object's source and on sources derived from it (`all_sources = set(traced_sources)`
    :589, threaded into the condition at :631). This is why sourcefulness is the
    eligibility condition rather than a nicety: **a sourceless object has no guards to
    re-evaluate, so there is nothing that could make reuse safe.**
- autograd.Function: `AutogradFunctionApplyVariable` (**higher_order_ops.py:5301**,
  runs to ~:6246)
  builds a ctx VT, speculates fwd and bwd subgraphs on a shared `fwd_tracer`, rewires
  bwd outputs to fwd inputs and wires saved_tensors, installs `fwd_body`/`bwd_body`
  submodules, and emits the `autograd_function_apply` HOP; AOTDispatcher desugars it.
  The opt-in captured-first-gradient vs AOT double-backward boundary is verified
  separately in autograd-support-boundaries.md.
  Output requires_grad is force-restored (`overwrite_tensor_vt_requires_grad`
  **:318**) because fwd traces under no-grad. *(Interior line numbers for the steps
  inside this class (:5301-~6246) have not been individually re-read; treat any interior
  citation as needing a targeted re-verify.)*
  NEW (#200311, landed 2026-10-14): `ctx.set_output_grad_dtype` is supported. Invalid
  declarations (wrong count, or a dtype for a non-tensor output) graph-break with
  `gb_type="autograd.Function.apply: invalid set_output_grad_dtype"` (:5714) BEFORE the bwd
  trace; valid ones retype the bwd's grad placeholders (`overridden_bwd_args_dtypes`, :5727,
  see `"automatic_with_forced_inputs"` above) and are remapped onto the traced fwd graph
  outputs by VT identity (`remap_output_grad_dtypes` :5535) to become the HOP's
  `output_grad_dtypes` kwarg (:5503), passed only when declared.
- **print HOP format strings become graph inputs (#201483, `6219df20c2f`, landed 2026-11-11).**
  `PrintHigherOrderVariable._call_function` (higher_order_ops.py:3773) no longer
  `realize_all`s its args. Each arg goes through `_lazy_str_proxy` (:3733): for an UNREALIZED
  `LazyConstantVariable` / `ComputedLazyConstantVariable` whose value is a `str` it hoists an
  `OpaqueStr` (`torch/_library/opaque_object.py:489`, a `str` registered as a symbolic opaque
  custom class) through `OutputGraph.synthetic_graph_input` and passes that proxy, guarding
  only on type (:3767-3768) - so changing the format string no longer recompiles. It returns
  None (old realize-and-specialize path) under export or inside ANY subtracer
  (`current_tracer.parent is not None`, :3748-3749), because subgraph HOPs (cond,
  invoke_subgraph, ...) specialize on captured strings and Inductor can't lower opaque print
  args inside them. Sourced lazy strings dedup against an existing root input by comparing
  `synthetic_source_ctor_info` entries (:3757-3766); computed strings are not deduped and
  f-strings still specialize (PR caveats).
  Plumbing change with wider reach: `synthetic_graph_input`'s `ctor_arg_sources` may now hold
  a VariableTracker that is reconstructed in the pre-graph bytecode
  (output_graph.py:1316-1320), and such an input is NOT recorded in
  `synthetic_source_ctor_info` (:1347-1351) because invoke_subgraph reuse re-creates
  synthetic inputs from SOURCES (`LiftedSyntheticObject`, invoke_subgraph.py:1230-1236) and
  cannot from a VT; a `SyntheticLocalSource` with no ctor info falls through to
  `LiftedCapturedSource` (:1238). (Only root-level print args take the VT form today, given the
  subtracer bail-out.) Companion codegen fix: a REALIZED symbolic `ComputedLazyConstantVariable`
  is recomputed from its operands when there is no graph output var (`codegen.py:327-338`),
  breaking a cycle where it is both a graph output and an indirect graph input.

## Invariants / footguns

- Subgraph tracing is all-or-nothing: any `Unsupported` inside a body aborts the
  whole HOP capture (higher_order_ops.py:2243). There is no partial subgraph +
  resume.
- Body-input ordering is by placeholder-creation order: explicit args (from
  `validate_args_and_maybe_create_graph_inputs` :1147) first, then lifted freevars in
  lift order; `move_lifted_freevars_phs_to_end` (**:1428**) enforces this layout.
- Every subgraph placeholder created via a non-root `create_graph_input` may omit
  a source, but root inputs must have one (**output_graph.py:4666-4669**); export is
  stricter, additionally requiring `is_from_local_source(..., only_allow_input=True)`
  (**:4681-4686**).
- `subtracer` bumps the scope id; forgetting this (or mutating an outer object)
  trips `is_side_effect_safe` and graph-breaks (**base.py:307**,
  **side_effects.py:528**) - **unless one of the three named allow-predicates fires**
  (see the Constraints section).
- **A proxy that is cached FRAME-WIDE by source must be created on the ROOT tracer,
  because sibling subgraphs are not ancestors of one another** (#193254, landed
  2026-08-22, a214405cf26; fixes #193194). `VariableBuilder.wrap_symfloat`
  (**torch/_dynamo/variables/builder.py:3966**) tensorifies an unspecialized Python
  float as a root graph input and then emits a `.item()` call to get the SymFloat back
  - but that `.item()` proxy was built via `output.create_proxy`, i.e. on whatever
  tracer happened to be *current*. VTs are cached per-source in
  `OutputGraph.variable_tracker_cache` (**output_graph.py:886**, `dict[Source,
  VariableTracker]`, cleared at :3939) for the whole frame - the in-code comment names
  that cache; the commit message says `unspec_variable_map`, trust the code. So if
  the float was first seen
  inside a HOP body (e.g. an AC region), the cached proxy belongs to that body's
  subgraph. A LATER SIBLING HOP call reusing the same source then walks
  `lift_tracked_freevar_to_input` up its own parent chain, never finds the sibling
  tracer (a sibling is not an ancestor), reaches the true root and trips
  `AssertionError: lift_tracked_freevar_to_input should not be called on root
  SubgraphTracer` - a hard crash, not a graph break. Fix is one call:
  `self.tx.output.root_tracer.create_proxy(...)` (**builder.py:4117**, rationale comment
  :4107-4114). GENERALIZE: any Dynamo cache keyed by source outlives the tracer that
  was current when the entry was made, so anything stored in one must be root-tracer-
  owned or the cache silently encodes tracer identity. The other correct remedy is to
  key the cache by TRACER: #196151 (landed 2026-09-24) caches the
  `coor.current_device_index` observation on `SubgraphTracer.coor_current_device_index_var`
  (output_graph.py:4229; read/written at `variables/tensor.py:274/286`, docstring
  "Cached on the tracer, not the graph" :268-269) precisely because a sibling's proxy
  cannot be lifted. Regression test:
  `test/dynamo/test_activation_checkpointing.py:2960`
  `ActivationCheckpointingSharedModuleTests` (dynamic shapes + one module
  checkpointed at two call sites). The same PR's message claims it downgraded the root
  assertion to a graph break and disabled the autocast weight-cast cache in
  `tag_activation_checkpoint_impl`; **NEITHER landed** - `output_graph.py` got only the
  3-line pointer comment (output_graph.py:4783-4785) and `_higher_order_ops/wrap.py` is
  byte-identical to the pre-PR baseline (its only change since is
  #202898's try/finally grad-mode restore in `WrapWithSetGradEnabled`, wrap.py:249-252, unrelated). So the second bug in that issue (SAC forward/recompute cast-count
  mismatch under a process-wide autocast cache) is still live in `main`. UNVERIFIED
  whether it has its own tracking issue.
- cond requires: pred is bool/bool-tensor/SymBool; operands are a flat list/tuple
  of tensor/const/symnode; branches return matching pytree specs of tensors/int
  consts. Const pred specializes + warns. *(These checks live in
  `CondHigherOrderVariable._call_function`, higher_order_ops.py:2455-~2677; individual
  lines not re-read.)*
- `_ALLOW_FALLBACK_TO_EAGER=False` (cond :2451, switch :2680, while_loop :2978,
  while_loop_stack_output :2998, associative_scan :3017, scan :3249, map_impl :3547,
  flex_gemm :4272, hints_wrapper :4360, strict_mode :4495, invoke_subgraph
  invoke_subgraph.py:1244) means a graph break in the body is a HARD user-facing error
  (`UncapturedHigherOrderOpError`), never a silent eager fallback (:2311-2317). The
  flag is NOT mandatory despite the class-creation check (:2281-2284): that check only
  fires on an explicit `None`, and the base default is `True` (:2330), so FORGETTING it
  silently makes a new HOP fallback-eligible.
- Auto-flatten HOPs separate `output` (VT Dynamo keeps tracing, may be arbitrary
  Python object) from `graph_output_vts` (only tensor/symint/customclass VTs that
  are real fx outputs). Downstream tensor VTs are reproxified onto the HOP call
  (`overwrite_tensor_vt_proxy` **:336**); do not assume the fx graph outputs match the
  Python return structure (NOTE **:1890**).
- invoke_subgraph body dedup keys off fn `__code__` identity + fake-input match
  (`are_same_graph_modules` **higher_order_ops.py:1032**); a closure/global change that
  alters the body but not its code object could collide - reuse eligibility is gated by
  `is_reuse_eligible` (**invoke_subgraph.py:451**) / guard conditions.
- **A symbolic region input must be matched by EXPRESSION, never by SymInt object identity**
  (#191806, LANDED 2026-08-05, e3b3670d208). `is_reusable`'s SYMNODE branch used to compare
  `cur_vt.sym_num is not cached_val`; each tensor owns its OWN SymInt objects, so a symbol threaded
  from one region's output into the next arrives as a different object wrapping the same symbol and
  reuse was rejected with `cached 's11' vs current 's11'` - i.e. every region retraced under
  `dynamic=True`. Now keyed through `sym_num_key` (**invoke_subgraph.py:350-363**;
  it `return sym_num.node.expr` at **:363**), recorded at :569 and compared at **:737**.
  Measured on FairChem UMA (a region per message-passing
  layer): traced once + stamped 3x instead of traced 4x, `invoke_subgraph_trace` 2.74s -> 1.09s,
  `entire_frame_compile` 39.65s -> 37.42s (45.88s with no NCR at all - so NCR's own win over
  no-region is ~8.5s, and this bug had been eating most of it).
  **`expr` vs `_expr` is a real distinction with OPPOSITE correct answers on the two paths, and both
  are now load-bearing**:
  - Reuse matching (`sym_num_key`) uses **`expr`** - WITH the ShapeEnv's replacements applied -
    deliberately, so a symbol that got specialized keys on the value it was specialized TO. The
    docstring says so at **:359-361** ("``expr`` rather than ``_expr`` on purpose: it has the
    ShapeEnv's replacements applied, so a symbol that was specialized keys on the value it was
    specialized to"). Two regions that both specialized a dim to 8 should match.
  - The freevar -> `bound_symbols` lookup in `build_subgraph_input_mapping` uses **`_expr`** -
    WITHOUT replacements - because `bound_symbols` is keyed by the raw symbol bound at LIFT time; a
    symbol the region lifted before it was specialized comes back from `expr` as a plain constant,
    which `bound_symbols` has no entry for (`KeyError: 8`). The explanatory comment is at
    **:1218-1221** and the call is `LiftedBoundSymbol(example.node._expr)` at **:1222**. That
    one-token change (`expr` -> `_expr`) IS the landed fix for the specialized-symint half of #191785.
    Note the CONTRAST that makes this easy to get wrong: the *other* `bound_symbols` access, at
    **:1089/:1092**, uses plain `subgraph_input.expr` - so both spellings appear within ~130 lines of
    each other, on the same dict, correctly.
  So: replacement-applied for VALUE identity across call sites, raw for SYMBOL identity within a
  tracer. The still-open tidier fix is for the HOP tracer not to lift symbols that end up
  specialized at all (they are dead subgraph inputs); stated as a follow-up in #191785.
  The CONSTANT-with-no-source fallthrough was the other silently-returning branch; both now log,
  so `TORCH_LOGS=+hierarchical_compile` finally states a reason for every miss (the artifact logger
  is `hc_log`, **higher_order_ops.py:93**).
- **A region freevar's FX node must be created on the CURRENT tracer, not the tracer that owns its
  base proxy** (#191785, LANDED 2026-08-05, 5d43b4367cb). `Tensor.T` fell through generic
  getset-descriptor handling, which builds the node as `getattr(base_proxy, name)`; FX creates that
  node on the tracer owning the BASE proxy, and for a captured buffer that is the ROOT graph - so the
  node was emitted in the outer graph and then lifted back into the region as a freevar. Reuse
  requires every freevar to be either a user arg or a placeholder with a source, and a
  `call_function` node is neither, so `x @ self.w.T` inside a region died on the `Freevar has no
  source` assertion (**invoke_subgraph.py:1225-1226**). Fix: `T`/`mT`/`H`/`mH` get
  `method_attr_*` handlers (**torch/_dynamo/variables/tensor.py:725/728/731/734**) that trace the
  aten op the C++ getter dispatches to - the mapping is the module-level dict
  `_VIEW_ATTR_TO_ATEN_OP` (**torch/_dynamo/variables/tensor.py:175**) with
  `"T": torch.ops.aten.numpy_T` (**:176**) and `"H": torch.ops.aten.matrix_H` (**:178**),
  dispatched by `_view_attr` (**:713**, call at :721) -
  putting the node on the current tracer and therefore INSIDE the
  region; the generic path (still used by `real`/`imag`) was fixed the same way - "the same bug in
  miniature". Second durable half: these attrs also **stopped carrying an `AttrSource`**, because a
  source makes Dynamo drop the value from graph outputs and rebuild it in bytecode from the base -
  inconsistent with `transpose`/`t`/`permute` and it hides the op from the compiler for no benefit.
  Generalize: for a view-producing tensor attribute, an `AttrSource` is not free - it moves the op
  out of the graph.
- **`traced_sources` COMPLETENESS is the soundness boundary for invoke_subgraph reuse - and it is a
  cross-cutting obligation on every sourced-read path, not a property of one function.** The reuse
  mutation check is one set intersection:
  `tx.output.side_effects.mutated_sources & traced_sources`
  (**invoke_subgraph.py:441**; the explanatory docstring is at **:437-438** and the
  `traced_sources` parameter at :433; the set itself is `SubgraphTracer.traced_sources`,
  **output_graph.py:4280**; the caller-side gate is
  `if traced_sources and has_mutated_vars(tx, traced_sources)` at **:490**).
  `mutated_sources` records the exact `AttrSource` for every `store_attr`
  (**side_effects.py:578/582**, declared **:302**, plus a second add at **:1150**), so the check is
  only as good as the READ side. A read the region performs
  that never lands in `traced_sources` makes the intersection empty, and an empty intersection reads as
  "no mutation, safe to stamp out the cached subgraph" - i.e. a MISSING RECORD IS A SILENT WRONG ANSWER,
  not a missed reuse. The same set also feeds guard collection (**invoke_subgraph.py:589**, `all_sources`), so a hole
  weakens guards too.
  Four independent holes were found in Aug 2026 while chasing ONE reported wrong answer (#191821), which
  is the number to remember about this design:
  1. **FIXED in tree (#192006, landed 2026-08-06).** `load_global` / `store_global` were never recorded at
     all - a region reading a module-level global the caller rebinds between calls stamped out the stale
     value (#191821's wrong answer). `load_global` (**side_effects.py:678**) now adds `GlobalSource(name)`
     to the current tracer's `traced_sources` (:689-691), with the failure it prevents spelled out in its
     own comment at **:683-686** ("intersect with mutated_sources and is wrongly considered reusable");
     `store_global` (**:694**) adds the same source to `mutated_sources` (comment **:705-708**).
     **The write side needed an explicit override, and that is the generalizable rule.** `store_global`
     delegates to `store_attr`, whose default is `AttrSource(item_source, name)` (**:582**) - but `gvar` is
     a per-global SENTINEL HOLDER whose own source already names the global, so the default would have
     recorded a nonexistent `G.G` and the intersection would still have been empty. `store_attr`
     (**def :542**) therefore gained a `mutated_source: Source | None` parameter (:548), honored at
     **:577-578**, and `store_global` passes `GlobalSource(name)` explicitly (**:709**). **RULE: a read-set/write-set
     recorder must key on the source the READER will present, not on the source of whatever holder the
     write path happens to use.**
     An intersection-based check is only correct if both sides agree on the source SPELLING, which makes
     source canonicalization a soundness concern, not a cosmetic one.
  2. `side_effects.load_attr` (**:612**) serves reads of an attribute mutated in place BEFORE the region
     ran and bypasses `VariableBuilder` entirely, so nothing was recorded (fix #192009, STILL OPEN, hooks
     `load_attr` itself rather than the ~20 call sites that consult `has_pending_mutation_of_attr` first).
  3. `load_cell` (**:652**) needs its own recording call because an unmutated cell returns
     `pre_existing_contents` without reaching `load_attr`. This hook is in tree (the recording comment is
     at **:657-659**, the add at :664) and is the pattern #192006's `load_global` hook was written to match - the comment there
     says so explicitly.
  4. **`LazyVariableTracker.create` returns a VT cached BY SOURCE, so any source already materialized
     before the region ran contributes nothing to that region's `traced_sources` however it is read**
     (fix #192009, STILL OPEN). This is the subtlest one: it makes recording depend on VT-cache
     history rather than on the region's actual reads.
  **STATUS at 4eccf1082c5 (2026-11-11): hole 1 is FIXED (#191821 CLOSED); holes 2 and 4 remain
  OPEN - #192009 has NOT landed.** The ONLY three writers to `traced_sources` in `torch/_dynamo/` are `builder.py:1132` (`VariableBuilder._call_impl`),
  `side_effects.py:664` (`load_cell`) and `side_effects.py:689` (`load_global`) - `load_attr` (:612) still
  records nothing. So the read-set
  recorder is KNOWN INCOMPLETE in
  `main` on the mutated-attribute and materialized-LazyVT paths. Two durable design points survive
  regardless: reuse soundness is a whole-program obligation on Dynamo's read paths, and there is no
  single funnel enforcing it - each read path must remember to record, which is a fragile place to put a
  correctness guarantee.
  Historical note worth keeping because it inverted within one day: the same author landed the two
  reuse-MISS fixes (#191785/#191806) on 08-05 while the soundness triple sat open, which made a rising
  reuse hit rate take the unsound path MORE often; #192006 landed 08-06 and closed that gap.
- **Failure posture of `build_subgraph_input_mapping` (**invoke_subgraph.py:1172**) is
  proposed to change from RAISE to DECLINE (TENTATIVE - #192009 still not landed at 4eccf1082c5).** It
  currently raises `AssertionError: Freevar has no source:
  node.op=... this likely means a function argument was not included in the proxy matching`
  (**:1225-1229**) when a region's freevar cannot be tied
  to a source - which surfaced as a hard compile abort for a region that read a value mutated into an
  intermediate before it ran. #192009 makes it log and return None, on the argument that a captured graph
  intermediate genuinely cannot be re-derived at another call site, so "not reusable" is the correct answer
  and raising was wrong even when reached. Trade-off to hold: after this, a NEW recording hole costs reuse
  silently instead of failing loudly, so the loud signal that found holes 2-4 goes away.
- **Fingerprinting is on the per-call hot path**: because `build_input_fingerprint` (**:224**)
  runs on every invocation, a `nested_compile_region` whose args need pytree
  flattening (e.g. a `@dataclass` registered as a pytree node) USED TO pay a full inline-trace
  of `pytree.tree_flatten` per lookup - measured ~17ms/lookup vs ~0.04ms for flat
  tensor args (issue #191809), and on a 36-layer repro ~28,600 `symbolic_convert.step()` calls plus ~900
  fresh inline-tracer setups came from this one path. Reuse bookkeeping cost is a COMPILE-TIME tax
  proportional to region count, not a one-time cost.
  **FIXED by #191817 (landed 2026-08-05), and the way it argues its own safety is the durable part.**
  `build_fingerprint_with_pytree` (**invoke_subgraph.py:268**) now recurses over the pytree NATIVELY and
  UNTRACED via a local `flatten` (**:307**) that mirrors `pytree.tree_flatten`'s own recursion
  (`is_namedtuple_class` normalization to `collections.namedtuple`, then a `pytree.SUPPORTED_NODES`
  lookup, :322), inline-tracing only each container node's own `flatten_fn`.
  **PATTERN: "Dynamo re-implements a library's dispatch untraced" is a legitimate compile-time optimization
  only under an explicit four-part argument, and #191817 states all four:** (1) the classification being
  duplicated depends only on `type()`, never on tensor values; (2) the registry cannot change mid-trace
  (`register_pytree_node` is not traceable); (3) the structure is rebuilt from the LIVE registry on every
  lookup, so it cannot go stale; (4) the consumer is separately gated on treespec/tag equality, so a
  registry change can only make a cached subgraph INELIGIBLE, never silently wrong. Drop any one of those
  and the shortcut becomes a soundness hole. **Stated price: the untraced dispatch no longer installs guards
  on the pytree registry - measured 143 -> 16 guards in one case.** That is a deliberate trade of guard
  coverage for compile time, defensible only because of point (4); it is the kind of trade to re-examine if
  the reuse gating ever weakens.
  Known residual: a `flatten_fn` that is not a plain `types.FunctionType` (a `functools.partial`, a bound
  method, a callable object) still falls back to tracing the full recursive `tree_flatten` for that subtree,
  because `_make_inlined` always wraps its argument in a `UserFunctionVariable`. So the slow path still
  exists for custom pytree nodes registered with a non-function flatten_fn.
- `install_subgraph` registers the body GraphModule with `source=None`
  (**output_graph.py:3634**, with the explanatory comment at :3632-3633) and
  `torchdynamo_force_dynamic=False` (**:3631**); it lives only in graph space, not user space.
- **Body subgraphs and the FX graph cache.** Inductor's FX graph cache walks every submodule and
  BYPASSES ("Can't cache HigherOrderOperator: <name>") on any node whose target is a
  `HigherOrderOperator` with `cacheable()` False (`torch/_inductor/codecache.py:1131-1151`;
  the `with_effects` exception below is :1137-1150).
  `HigherOrderOperator.cacheable()` (`torch/_ops.py:373-384`, `@final`) is the constructor's
  `cacheable=` flag (default `False`, :296/:310), OR the op's qualname is in
  `torch._inductor.config.unsafe_marked_cacheable_functions`, OR it is `AutogradFunctionApply` under
  `autograd_cache_allow_custom_autograd_functions`. Only a handful of HOPs pass `cacheable=True`
  (invoke_subgraph, tag_activation_checkpoint, flex_attention(_backward), auto_functionalized(_v2),
  register_hook, the triton kernel wrappers - grep `cacheable=True` in `torch/_higher_order_ops/`).
  `with_effects` is NOT among them (`WithEffects.__init__`, `torch/_higher_order_ops/effects.py:88`); it
  wraps the registered effectful ops - `aten::_print`, `call_torchbind`, the `print` HOP,
  `invoke_leaf_function`, ... (`effects.py:63-70`). **LANDED (#200187, `7b95b29df23`,
  2026-10-08):** the cache check now looks THROUGH a
  `with_effects` node at its wrapped op `node.args[1]` (codecache.py:1139-1143) and only bypasses if
  that op is neither an `OpOverload` nor a HOP whose own `cacheable()` is True (:1144-1151). So a graph
  whose `with_effects` wraps `aten::_print` or an effectful custom op is now cacheable, while one
  wrapping the `print` HOP, `call_torchbind` or `invoke_leaf_function` (non-cacheable HOPs) still
  bypasses. `WithEffects` itself still does not pass `cacheable=True` - the PR rejected that because it
  would admit those non-cacheable wrapped HOPs.

## Open questions

- Exact checkpoint/rollback mechanism that restores OutputGraph state when a HOP
  body fails mid-trace (NOTE output_graph.py:5264+ says "roll back current OutputGraph
  state"); the per-branch cond rollback (`speculate_branch` :2561) and the
  `side_effects.clone()` restore were read, but the graph-node/GraphArg rollback on
  the outer CALL handler (`break_graph_if_unsupported` symbolic_convert.py:1150 +
  the `SpeculationLog` at symbolic_convert.py:349) was not traced end-to-end here.
  UNVERIFIED
- `_merge_graph_inputs` (**:1320**) get_attr canonicalization across branches -
  correctness when the same nn-module attr is captured in only some branches not fully
  traced.
- Precise interaction of invoke_subgraph reuse guard conditions
  (`build_reuse_condition` **:523**, `build_source_replacement` **:635**) with the main
  guard tree - not studied.
- while_loop/scan/associative_scan carry/combine-fn signature handling
  (`_call_while_loop` **:759**, `ScanHigherOrderVariable` **:3247**) only skimmed; their
  extra meta-consistency checks (`check_meta_consistency_vt` **:172**) not detailed.
- Second bug in #193194 (SAC forward/recompute cast-count mismatch caused by the
  process-wide autocast weight-cast cache being shared between a checkpointed region's
  forward and its independently re-entered recompute) has NO fix in `main` - #193254's
  `wrap.py` half did not land. Whether it is separately tracked, and whether it is
  reachable without the sibling-module pattern, is UNVERIFIED.
