# Decorators / tracing directives (public torch._dynamo API)

> Architecture deep dive. Last verified against `1f91f6870d4` (2026-11-09); `decorators.py` is
> **2010 lines** there. Line numbers drift; re-verify before quoting. Sibling docs:
> trace-rules.md (the policy layer these mutate), dynamic-shapes.md (the `mark_*`
> dim-marking APIs, covered there - only summarized here), symbolic-convert.md,
> guards.md, recompilation.md.

## Purpose

`decorators.py` is the user-facing surface for *influencing* how Dynamo traces,
without touching Dynamo internals. Each directive is a thin function/class that
does one of four things: (a) mutate a `trace_rules` id()-set so a callable is
classified differently (allow/disallow/substitute/nonstrict/leaf_function),
(b) stamp a marker attribute on a function/tensor/type that a consumer reads
later (assume_constant_result, forbid_in_graph, mark_static_address, disable
non-recursive, mark_*), (c) install an eval_frame context that changes the
frame-eval callback (disable recursive, run, set_stance), or (d) build a
Dynamo-traceable context manager whose effect is applied *during* tracing
(patch_dynamo_config, error_on_graph_break, override_cudagraphs). The dim-marking
`mark_*` family (shape policy) lives here physically but is documented in
dynamic-shapes.md.

Everything meant to be public is re-exported from `torch/_dynamo/__init__.py`
(`from .decorators import ...`, __init__.py:26-51) and listed in `__all__`
(:83-123). Many are also surfaced under `torch.compiler.*`. **Only TWO
of the three defer** - `allow_in_graph` ("See :func:`torch.compiler.allow_in_graph`'s
docstring for the full documentation", decorators.py:204) and `nonstrict_trace`
("See :func:`torch.compiler.nonstrict_trace` for the full documentation", :245).
`substitute_in_graph` carries its own full docstring and merely USES the
`torch.compiler` alias in a doctest example (:881).

## The directives (name -> effect -> mechanism)

| Directive | Effect | Mechanism (file:line) |
|---|---|---|
| `disable(fn, recursive=True, *, reason, wrapping=True)` | Turn Dynamo OFF for fn. recursive: skip fn + all callees; non-recursive: skip fn's frames only, still trace callees | recursive -> `DisableContext(msg,wrapping)(fn)` (decorators.py:107-108) i.e. an eval_frame ctx with `callback=None` (eval_frame.py:1588-1590); its `_fn` wrapper (eval_frame.py:1627) sets `set_eval_frame(None)` around the call (:1629) and stamps `_torchdynamo_disable`/`_msg`/`_orig_callable`/`_wrapper_id`/`_torchdynamo_disable_recursive=True` (:1670-1678). non-recursive -> `get_nonrecursive_disable_wrapper(fn)` (external_utils.py:193) stamped `_torchdynamo_disable=True`,`_disable_recursive=False`, and the wrapper code object itself is `skip_code`'d (decorators.py:131-132). Consumed by SkipFunctionVariable guard/call paths (`functions.py:2886-2904,3003-3017`) and disabled-module handling (`builder.py:3040-3053`). Handles nn.Module (wrap as OptimizedModule) and class (disable __init__/__call__/_call_impl) too, in `DisableContext.__call__` (eval_frame.py:1601-1620) |
| `skip(fn)` | Skip fn's frames, still trace callees (like disable recursive=False but no wrapper) | `skip_code(fn.__code__)` + `fn._torchdynamo_disable=True` (decorators.py:135-147). Not in `__all__` |
| `run(fn=None)` | Run-only: use existing cached compilations, never compile new | `RunOnlyContext()(fn)` (decorators.py:80-87); ctx has `callback=False` (eval_frame.py:1576-1582) = the Py_False run-only callback tri-state (recompilation.md) |
| `allow_in_graph(fn)` | Do NOT trace into fn; emit it as a single opaque node in the FX graph | if not already TorchInGraph: move `id(fn)` from `_disallowed_callable_ids` to `_allowed_callable_ids` (decorators.py:212-215); `weakref.finalize(fn, deregister)` guards against id reuse (:218-221). List/tuple -> map (:208-209). Read by `trace_rules.is_callable_allowed` (trace_rules.py:3373-3395) at `builder.py:1859-1865` -> `TorchInGraphFunctionVariable` |
| `disallow_in_graph(fn)` | Force a graph break on an otherwise-allowed callable | `_disallow_in_graph_helper(throw_if_not_allowed=True)` (decorators.py:774-796): remove `id(fn)` from `_allowed_callable_ids` + `_nonstrict_trace_callable_ids`, add to `_disallowed_callable_ids` (:766-768). Raises if fn wasn't allowed (:756-765). Read by `is_callable_disallowed` |
| `graph_break(msg="")` | Force an unconditional graph break at the call site | It is itself decorated `@_disallow_in_graph_helper(throw_if_not_allowed=False)` (decorators.py:799-801) so `id(graph_break)` is in `_disallowed_callable_ids` -> `SkipFunctionVariable` -> break |
| `skip_frame(msg="")` | Force a whole-frame skip (internal debug) | same disallow-in-graph mechanism (decorators.py:805-807) |
| `step_unsupported(msg="")` | Compile graph-so-far then skip rest of frame (internal debug) | same mechanism (decorators.py:810-815) |
| `forbid_in_graph(fn)` | Assert fn is NEVER seen during tracing (hard error, not a break) | sets `fn._dynamo_forbidden=True` (decorators.py:818-832). Read via `trace_rules.is_forbidden` = `getattr_static(obj,"_dynamo_forbidden",False)` (trace_rules.py:3373-3395), checked in `symbolic_convert.py:1806-1813`. List/tuple -> map |
| `substitute_in_graph(orig, *, can_constant_fold_through, skip_signature_check, is_embedded_type)` | Register a Python "polyfill" body used when Dynamo inlines a (usually C) function | returns a decorator; validates signature match (decorators.py:914-962); adds `id(orig)`+`id(wrapped)` to `_polyfilled_function_ids` (:1005-1006) and to `VariableBuilder._id_dispatch` map with `dispatch_fn = VariableBuilder.wrap_polyfilled_function` (:1003-1004; the builder method, `variables/builder.py:959-973`, returns `PolyfilledFunctionVariable`); registers in `get_torch_obj_rule_map()` and `PolyfilledFunctionVariable._get_polyfill_handlers()` (:1007-1008); stamps `__torch_dynamo_original__/__torch_dynamo_polyfill__/__torch_dynamo_can_constant_fold_through__` (:1010-1012). Rejects duplicates at every layer (:973-995) |
| `nonstrict_trace(fn)` | Trace fn in "non-strict" mode: put it in graph but still trace its tensor ops via make_fx-style (looser than allow_in_graph) | wraps fn (functools.wraps), adds `id(wrapped)` to BOTH `_allowed_callable_ids` (reuse allow_in_graph path) AND `_nonstrict_trace_callable_ids` (diverge) (decorators.py:252-269); mutually exclusive w/ leaf_function (:250). Handler branch at `functions.py:996-1048`; dynamically decorated methods preserve their receiver at :1013-1030 |
| `leaf_function(fn=None, *, mutates_args)` | Opaque op in graph; neither Dynamo nor AOTAutograd trace into it; real eager code runs at runtime. Requires `@fn.register_fake` | mirrors nonstrict_trace registration: `id(inner)` added to `_allowed_callable_ids` + `_leaf_function_ids` (decorators.py:724-732); stamps `_torchdynamo_leaf_real_fn/_fake_fn/_mutates_args/_hook_fn` and attaches `register_fake`/`register_multi_grad_hook` setters (:715-745); at runtime routes through `invoke_leaf_function` HOP (:696-713, helper `_invoke_leaf_function_python` :274-343). Not in `__all__` (import from `torch._dynamo.decorators`) |
| `assume_constant_result(fn)` | Treat fn's return as a compile-time constant (invoked once, baked in) | sets `fn._dynamo_marked_constant=True` (decorators.py:194-196). Read at `functions.py:648-652`; invoked and stored at :1050-1053 and :2213-2258 |
| `set_stance(stance="default", *, skip_guard_eval_unsafe, force_backend)` | Change global compiler stance (default / force_eager / eager_then_compile / eager_on_recompile / fail_on_recompile / ...) | subclass of `_DecoratorContextManager` (decorators.py:150); `__init__`/`__enter__`/`__exit__` call `eval_frame._set_stance(DynamoStance(...))` which swaps global `_stance` (eval_frame.py:227-238); guarded: cannot set inside a compile region (eval_frame.py:235). `_dynamo_forbidden=True` on class + wrapper (decorators.py:157,176). Stance consumed in `_callback_from_stance` (eval_frame.py:410; since #198557 it first keeps an installed artifact's `_RefuseRecompileCallback`, see Changes). force_backend disallowed w/ non-default stance (decorators.py:166-167) |
| `patch_dynamo_config(arg1, arg2, **kwargs)` | Traceable ctx-mgr/decorator that changes a whitelisted Dynamo config DURING tracing | wraps `torch._dynamo.config.patch(...)` in a `DynamoConfigPatchProxy` (decorators.py:1615-1636,1685-1710) so Dynamo can distinguish it from a raw config.patch; validates each key against `_allowed_config_patches` (:1649-1679). Traced via `functions.py:942-958` -> `DynamoConfigPatchVariable`; ctx-mgr VT at `variables/ctx_manager.py:1752`. `__call__` = `wrap_dunder_call_ctx_manager` (external_utils, so it is traceable) |
| `dont_skip_tracing(fn=None)` | Trace INTO functions/modules Dynamo would normally skip (recursive) | thin wrapper = `patch_dynamo_config(dont_skip_tracing=True)` (decorators.py:1721-1731). `trace_rules.lookup_inner` overrides Skip for most code except `torch/_dynamo`; already-non-Skip functions and the Dynamo test file are exempt (trace_rules.py:4185-4209) |
| `disable_nested_graph_breaks(fn=None)` | Disable nested graph breaks for this fn subtree | = `patch_dynamo_config(nested_graph_breaks=False)` (decorators.py:1742-1751) |
| `error_on_graph_break(bool)` | Toggle torch.compile's error_on_graph_break at compile time (per-region) | `ErrorOnGraphBreakDecoratorContextManager` (decorators.py:1754-1797) push/pop via `_get/_set_error_on_graph_break` (utils.py). Traced at `functions.py:959-975`; ctx-mgr VT at `variables/ctx_manager.py:1792`. Distinct from fullgraph (fullgraph wins, decorators.py:1786-1787) |
| `override_cudagraphs(fwd=None, bwd=None)` | Override cudagraph recording for compiled graphs in the block | `CudagraphOverrideContextManager` (decorators.py:1800-1847) push/pop via `_get/_set_cudagraph_override`; runtime-applied so it follows the dynamic call stack (comment :1811-1816). Traced at `functions.py:976-991`; ctx-mgr VT at `variables/ctx_manager.py:1821` |
| `mark_static_address(t, guard=False)` | Tell cudagraphs input tensor's data_ptr is stable (NOT a shape policy) | `@forbid_in_graph`; sets `t._dynamo_static_input_type` = `"guarded"`/`"unguarded"` (decorators.py:1480-1495). guard=True -> data_ptr guarded -> full recompile on change; else cudagraphs re-records |
| `override_optimization_hint(x, val)` | Set a non-guarding size hint for an existing unbacked SymInt | a plain `int` is a no-op; otherwise validates a single unbacked `torch.SymInt` and calls `shape_env._set_unbacked_var_to_hint_override(x,val)` (decorators.py:1850-1921); side-effect only, no FX node; part of FxGraphCache key |
| `allow_c_slot(tp, *, tp_hash, tp_richcompare)` | Mark a C-extension type's `__hash__`/comparison C slots as safe to call at trace time (avoid graph break) | adds the slot fns to `variables.user_defined._safe_c_slots()` (decorators.py:1938-2000; set at user_defined.py:164-190, consumed at :4621-4629 and :4697-4706) |
| `mark_dynamic / maybe_mark_dynamic / mark_static / mark_unbacked` | Per-dim shape policy | dim-marking; stamp `_dynamo_*_indices` etc. on the real tensor, read in builder `_automatic_dynamic`. See dynamic-shapes.md (do not duplicate) |
| `is_dynamo_disable_recursive(method)` | Introspection helper: True/False/None for a disable-wrapped fn | reads `_torchdynamo_disable_recursive` attr (decorators.py:1924-1931) |
| `torch._dynamo.bytecode_debugger.breakpoint()` | Programmatic breakpoint in code compiled by Dynamo: tracing inserts a `BREAKPOINT_MARKER` into the compiled bytecode; execution pauses there when the bytecode debugger is active | NOT in decorators.py - a call, not a decorator: `bytecode_debugger.py:1145`. Handled in the same `call_function` dispatcher as the traceable ctx-managers (`functions.py:992-994`), which sets `tx.output._emit_debugger_breakpoint = True`; consumed by OutputGraph at output_graph.py:2377-2381 (flag declared :815, cleared after emitting). Added pre-2026-07 (#175200-era); listed here because it is a tracing directive with the same "call gets special-cased at trace time" shape |

## How they hook trace-rules / eval_frame / guards

Three distinct hook surfaces:

1. **trace_rules id()-sets** (the classification layer). allow_in_graph,
   disallow_in_graph, graph_break, skip_frame, step_unsupported, nonstrict_trace,
   leaf_function, substitute_in_graph all mutate module-global `FunctionIdSet`s in
   `trace_rules.py` keyed by `id(obj)`: `_allowed_callable_ids`,
   `_disallowed_callable_ids`, `_nonstrict_trace_callable_ids`,
   `_leaf_function_ids`, `_polyfilled_function_ids` (see trace-rules.md
   :80-91). `VariableBuilder`/`SourcelessBuilder` consult these
   (`is_callable_allowed`, builder.py:1859-1865 / SourcelessBuilder :5842-5846) when wrapping a callable and pick
   the VT class accordingly. Because they key on identity, a `weakref.finalize`
   deregisters the id on GC for allow/nonstrict/leaf to avoid id-reuse bugs
   (decorators.py:217-221,264-269,728-732). Disallow has no finalizer, and
   substitute uses explicit private test cleanup (`_unregister_substitute_in_graph`,
   decorators.py:1019-1038).

2. **eval_frame callback / global state**. disable(recursive) and run install a
   `_TorchDynamoContext` subclass whose `callback` is the tri-state that the C
   frame-eval hook reads: `None`=off (DisableContext, eval_frame.py:1590),
   `False`=run-only (RunOnlyContext, :1582), callable=compile
   (recompilation.md). set_stance mutates the process-global `_stance`
   (eval_frame.py:227-238) which `_callback_from_stance` maps to a callback
   (:410; since #198557 it special-cases `_RefuseRecompileCallback`). These are the only directives that change control flow at the
   PEP-523 boundary rather than at VT-build time.

3. **marker attributes read by consumers**. forbid_in_graph
   (`_dynamo_forbidden` -> trace_rules.is_forbidden, checked
   symbolic_convert.py:1806-1813), assume_constant_result (`_dynamo_marked_constant` ->
   functions.py:648-652), disable non-recursive/skip (`_torchdynamo_disable*` ->
   functions.py:2886-2904,3003-3017 / builder.py:3040-3053), mark_static_address
   (`_dynamo_static_input_type`), allow_c_slot (`_safe_c_slots` set). No trace_rule
   set is touched; the flag is read at the relevant point during tracing.

4. **traceable context managers**. patch_dynamo_config / dont_skip_tracing /
   disable_nested_graph_breaks / error_on_graph_break / override_cudagraphs are
   NOT resolved at decoration time - they build objects (`DynamoConfigPatchProxy`,
   `ErrorOnGraphBreakDecoratorContextManager`, `CudagraphOverrideContextManager`)
   whose `__call__ = wrap_dunder_call_ctx_manager` (external_utils; bound at
   decorators.py:1625, :1759, :1808) so the
   `with`/decorator form is itself symbolically executed. Dynamo has dedicated
   `call_function` branches (`functions.py:942-991`) that turn them into
   `DynamoConfigPatchVariable` / `ErrorOnGraphBreakVariable` /
   `CudagraphOverrideVariable`; the config/flag change then applies to the traced
   region, not the whole process.

Guards: these directives mostly do NOT create guards directly. Exceptions:
substitute_in_graph's `dispatch_fn` (= `VariableBuilder.wrap_polyfilled_function` since #200474) installs an ID_MATCH / CLASS_MATCH /
MODULE_MATCH guard when building the `PolyfilledFunctionVariable`
  (`variables/builder.py:964-973`; previously a closure in decorators.py); mark_static_address(guard=True) leads to a data_ptr
guard downstream; mark_* dims flow into the SHAPE_ENV guard (dynamic-shapes.md).

## Data flow (connections)

- **-> trace-rules** (trace-rules.md): the id()-set mutations here are the
  *write* side of that doc's "id()-based sets (user/decorator-mutable)"
  (trace-rules.md :80-91). `_check_mutually_exclusive_decorators`
  (decorators.py:226-238) enforces leaf_function XOR nonstrict_trace via
  `trace_rules.is_leaf_function`/`is_nonstrict_trace_callable`. NOTE: unlike
  MOD_*LIST mutations, id()-set mutations do NOT require `clear_lru_cache()` -
  the sets are consulted live, not `@functools.cache`d.
- **-> symbolic-convert** (symbolic-convert.md): forbid_in_graph is enforced in
  the inlining/call path (symbolic_convert.py:1806-1813); disable/skip flags are
  consumed by SkipFunctionVariable (`functions.py:2886-2904,3003-3017`). The traceable
  ctx-managers are consumed by `call_function` in variables/functions.py and
  variables/ctx_manager.py, changing tracing behavior for the enclosed block.
- **-> dynamic-shapes** (dynamic-shapes.md): mark_dynamic/maybe_mark_dynamic/
  mark_static/mark_unbacked live in this file (`mark_unbacked` decorators.py:1132,
  `mark_dynamic` :1237, `maybe_mark_dynamic` :1347, `mark_static` :1411-1477) but their semantics
  (DimDynamic, automatic dynamic, 0/1 spec) are that doc's subject.
  override_optimization_hint and mark_unbacked's hint_override both write
  `shape_env.var_to_hint_override` (FxGraphCache key).
- **-> eval_frame / recompilation** (recompilation.md): disable/run/set_stance
  drive the callback tri-state and stance -> callback mapping.

## Invariants / footguns

- id()-set directives (allow/disallow/substitute/nonstrict/leaf) match ONLY the
  exact decorated object; a re-created/re-imported/wrapped copy has a different
  id() and won't match (`FunctionIdSet`, trace_rules.py:3199-3249). This is why
  nonstrict_trace/leaf_function wrap fn and register the *wrapper's* id. Only
  allow/nonstrict/leaf install GC finalizers; disallow and substitute do not.
- disallow_in_graph raises if used on a not-already-allowed callable
  (throw_if_not_allowed, decorators.py:756-765); graph_break/skip_frame/
  step_unsupported reuse the same helper with throw_if_not_allowed=False so they
  can self-register at import.
- disable(recursive=False) / skip skip only the decorated frame; callees are still
  traced (mirror of trace-rules non-recursive skip). recursive=True fully turns
  Dynamo off for the subtree via `set_eval_frame(None)`.
- **C++ counterpart (since #205160, 2026-11-17, verified at `b30d843b006`):**
  `torch::dynamo::DisableDynamoGuard` (`torch/csrc/dynamo/disable.h:11`, impl
  `eval_frame_cpp.cpp:25-50`) is an RAII guard that sets the thread's eval-frame
  callback to `None` and restores the PRIOR callback on destruction, including
  `False` (run-only). It reads the TSS callback without the GIL and acquires the GIL
  only when Dynamo is active (callback != None). It calls the now-exported
  `dynamo_set_eval_frame` (`eval_frame.c`, formerly `static set_eval_frame`)
  directly, so it does NOT go through `_callback_from_stance` or the
  `enable_compiler_set_eval_frame` killswitch; that is the difference from the Python
  `disable` wrapper above. First user: native FakeTensor fallback
  (`torch/csrc/FakeFallbackKernel.cpp:940`). Native dispatch enters Python helpers
  without `TorchDispatchMode`'s recursive Dynamo disable, so C++ code that calls back
  into Python helpers from a dispatch path needs this guard.
- **`disable(recursive=True)` still honors the STANCE** (verified 2026-07-31, after
  #190392 trimmed this hot path): `DisableContext._fn` calls
  `_callback_from_stance(self.callback)` (eval_frame.py:1635) and installs it via
  `_maybe_set_eval_frame` ONLY when the result is non-None (:1636-1637) - so the
  common case (stance maps `None` -> `None`, "off") skips the justknob-guarded
  install entirely, while `set_stance("eager_on_recompile")` still maps `None` ->
  `False` (run-only) and does install. Restore on exit likewise goes through
  `_maybe_set_eval_frame` and is skipped when `prior is None` (:1659-1660), so the
  killswitch (`enable_compiler_set_eval_frame`) is respected on re-install. #190392
  did NOT drop `_callback_from_stance` (so a recursive disable does not run fully eager
  under `eager_on_recompile`); the call is present and dates back to #137504.
- Under `torch.compiler.is_exporting()` only, the disable wrapper wraps the call in
  `fx_traceback.annotate({_torchdynamo_disable, _torchdynamo_disable_recursive,
  _torchdynamo_disable_method})` (eval_frame.py:1640-1652, `annotate` at :1644; since #202198 `is_exporting()` reads a per-thread TLS flag, `torch/compiler/__init__.py:773`), skipping
  `__torch_dispatch__`. This annotation work is deliberately export-only to keep the
  eager hot path minimal (#190392).
- **`_TorchDynamoContext.__call__` handles DESCRIPTOR objects by unwrap -> apply ->
  re-wrap, and the order of those cases is load-bearing** (verified 2026-08-03, #190673):
  a `staticmethod` is unwrapped to `__func__`, the context applied recursively, and the
  result re-wrapped (`staticmethod(self(fn.__func__))`, eval_frame.py:1076-1077) - the same
  shape as the existing nn.Module/class cases **in the same function**, `_TorchDynamoContext.__call__`
  (nn.Module :1159-1186; the class branch was HOISTED by #191977 to :1079-1092, directly under the staticmethod case and above the `caching_precompile` block at :1101;
  `DisableContext.__call__` has its own separate copy of those branches, a different function). Without it, `@torch.compile`
  stacked ON TOP of `@staticmethod` handed the raw `staticmethod` object to the context and
  Dynamo could not trace `staticmethod.__call__`: it silently graph-broke to eager, or under
  `fullgraph=True` raised "call to a callable object with no traceable `__call__`" - i.e.
  decorator ORDER changed behavior (issue #190659). The check must run FIRST in `__call__`,
  before the `caching_precompile` block, because that block reads `fn.__code__` and would
  crash at DECORATION time on a raw descriptor. `classmethod` is deliberately left alone:
  it is not callable, so it fails earlier with a clear `AssertionError`. Generalizable rule:
  any new callable-wrapper type accepted here needs the unwrap/re-wrap case placed above
  every branch that touches `__code__`/`__name__`.
  **[HISTORICAL - all line numbers in the rest of this bullet are pre-#191977; the bug is FIXED, see Changes 07-31..08-31] THE RULE ABOVE IS NOT HYPOTHETICAL - it recurred within one day, on a branch that predates
  #190673 (verified 2026-08-04, issue #192071 / PR #191977).** The `caching_precompile`
  block was at eval_frame.py:989; the pre-existing `inspect.isclass(fn)` branch was at :1076,
  i.e. BELOW it. So with `config.caching_precompile=True`,
  `@torch.compile` on a class raises `AttributeError: type object 'Foo' has no attribute
  '__code__'` at DECORATION time - path is `eval_frame.py:992` (`DynamoCache.load(fn_key)`,
  inside the :989 block) -> `package.py:1497` (`CompilePackage.source_id_from_fn`) ->
  `package.py:1504` (`innermost_fn_.__code__.co_firstlineno`). Not a corner case: third-party libraries decorate
  `torch.autograd.Function` subclasses at import time (`flash-linear-attention`), so every rank
  dies at model build. #191977 hoists the class branch; the recursive `self(cls_obj.__call__)`
  reaches the caching block on the real code-bearing method, so caching coverage is preserved -
  which is the pattern for any future hoist.
- **`allow_in_graph` blinds ONLY the Dynamo frontend - the BACKEND still traces inside the
  body.** The table in `torch/compiler/__init__.py:125-129` states it explicitly: plain function
  = "trace inside" / "trace inside"; `allow_in_graph` = "opaque callable" (frontend) but
  "trace inside" (backend); custom op = "opaque callable" to BOTH. The row above in this doc
  describes `allow_in_graph` from Dynamo's side only ("emit it as a single opaque node"), which
  is true of the Dynamo graph and misleading about the whole pipeline: AOTAutograd/Inductor still
  trace the body, so anything the backend cannot handle (e.g. a C++ op with no registered fake
  kernel) still fails. The escalation ladder is therefore allow_in_graph -> `nonstrict_trace`
  (`torch/compiler/__init__.py:149` says it has "slightly fewer restrictions on the inputs"; what
  those are is enumerated at :188-191 - pytree-registered user classes, `nn.Module` arguments,
  global/captured tensors as constants) -> a real `torch.library.custom_op` with
  `register_fake` when opacity must hold through the backend.
- **`@torch.fx.wrap` is INERT under Dynamo** (verified 2026-08-04): `torch/_dynamo` has no
  `fx.wrap` handling whatsoever - the only mention is a comment at output_graph.py:1293-1295 about
  user-SUPPLIED GraphModules containing fx.wrap. `fx.wrap` is a symbolic-tracer mechanism;
  Dynamo traces straight into the decorated function, and the FUNCTION-CALL BOUNDARY (or a
  `disable`d callee behind it) is what produces a graph break, not the decorator.
  Consumer remedies that do work: inline the body into the compiled region, or make it a real custom op
  (see the ladder above).
- forbid_in_graph is a HARD ERROR when the fn is encountered during tracing, not a
  graph break; use disallow_in_graph if you want a break instead (docstring
  decorators.py:822). All `mark_*` except mark_static are `@forbid_in_graph`.
- **BUT `@forbid_in_graph` only binds DYNAMO. An FX symbolic tracer ignores it entirely and calls the
  decorated function with a `torch.fx.Proxy` in place of the tensor** (#194625, `ed7b3507a99`,
  2026-08-27). Because
  `Proxy.__getattr__` answers every name with an `Attribute` object, any marking API that READS an
  attribute off its argument to decide something takes the wrong branch, and an `in` test falls through to
  iterating the Proxy: `TraceError: Proxy object cannot be iterated`. That is why #194091 was reverted.
  Both `mark_dynamic` (`torch/_dynamo/decorators.py:1289-1294`) and `maybe_mark_dynamic`
  (`decorators.py:1376-1378`) now return early on `isinstance(t, torch.fx.Proxy)` - correct rather than a
  workaround, since a Proxy has no dims to annotate and is discarded when tracing ends. **Any new
  dim-marking/annotation API needs the same guard**.
  Also in 10-invariants.md (dynamic shapes).
- set_stance cannot be called inside a torch.compile region (raises,
  eval_frame.py:235); it and its wrapper are `_dynamo_forbidden` (`_set_stance._dynamo_forbidden`
  at eval_frame.py:242).
  force_backend requires stance=="default" (decorators.py:166-167).
- patch_dynamo_config only accepts keys in `_allowed_config_patches` (verbose,
  verify_correctness, rewrite_assert_with_torch_assert, capture_scalar_outputs,
  allow_unspec_int_on_nn_module, skip_torchrec, dont_skip_tracing,
  nested_graph_breaks) and safe-constant values (decorators.py:1649-1679); the
  tuple is asserted to reference real config names at import (:1663-1666).
  Docstring warns changing dynamo config mid-trace can produce unpredictable
  behavior (:1680).
- `DynamoConfigPatchVariable` stores changes as tuple-of-tuples
  (`variables/ctx_manager.py:1757-1766`); generic context reconstruction rebuilds
  the proxy through `patch_dynamo_config` (:116-127), whose tuple input is
  rehydrated at decorators.py:1682-1706. `BlockStackEntry` carries the context
  target values into resume state (symbolic_convert.py:516-539); the Python proxy
  is reconstructed rather than literally preserved.
- dont_skip_tracing does not override Skip for most torch/_dynamo files; an
  already-non-Skip function stays traceable and the Dynamo test file is exempt
  (trace_rules.py:4185-4209).
- assume_constant_result bakes the fn result in at compile time - if the "constant"
  actually varies at runtime, the compiled graph silently uses the stale value
  (analogous to leaf_function's primitive-output footgun, decorators.py:426-432).
- override_cudagraphs applies at RUNTIME as the resumed bytecode re-enters the
  ctx, NOT at trace time (comment decorators.py:1811-1816); OutputGraph seeds its
  annotation from `_get_cudagraph_override`.
- substitute_in_graph rejects duplicate registration at four layers (id_dispatch
  map, `_polyfilled_function_ids`, rule map, polyfill handlers;
  decorators.py:973-995) and enforces signature match unless skip_signature_check.
- Public export surface is `torch/_dynamo/__init__.py` `__all__` (:83-123);
  `skip`, `leaf_function`, `disable_nested_graph_breaks` (in __all__ but note),
  `allow_c_slot` etc. Some directives (leaf_function, skip) are importable from
  `torch._dynamo.decorators` but NOT in `__all__` - treat as less-stable.

## Changes 2026-09-30 -> 2026-11-09 (verified at `1f91f6870d4`)

Behavior changes in this doc's scope:

- **#200474 (VT construction through builders):** `substitute_in_graph` no longer defines a `dispatch_fn` closure.
  It registers `VariableBuilder.wrap_polyfilled_function` (decorators.py:1003-1004; `variables/builder.py:959-973`).
  The guard choice is unchanged (CLASS_MATCH for a class, MODULE_MATCH for a module, else ID_MATCH, `builder.py:964-970`),
  and the method now also asserts the value is callable (:962-963). `GuardBuilder` is no longer imported in decorators.py.
- **#198787 (`fail_on_recompile` vs `disable(recursive=False)`):** a non-recursively disabled frame never gets a cache
  entry (convert_frame skips it only when asked to compile), so every call is a cache miss. The refusing callback
  (`_FailOnRecompileCallback.__call__`, eval_frame.py:302, check at :333) now returns
  `convert_frame.nonrecursive_disable_skip(sys._getframe(1))` (`convert_frame.py:406-420`) when the caller frame is
  `decorators._nonrecursive_disable_wrapper_code` (decorators.py:131). User-visible: `set_stance("fail_on_recompile")`
  and installed precompile artifacts no longer raise spuriously on such frames; callees are still checked.
  INVARIANT: anything that refuses or counts recompiles must treat a `disable(recursive=False)` miss as a skip, not a recompile.
- **#198557 (installed precompile artifact without the global stance):** the artifact binds a
  `_RefuseRecompileCallback` (eval_frame.py:377) into its own `OptimizeContext` at load instead of wrapping each call in
  the process-global `set_stance("fail_on_recompile")`. `_callback_from_stance` (eval_frame.py:410-417) checks for it
  FIRST and keeps it under every stance except `force_eager` (-> `None`) and `eager_on_recompile` (-> `False`), reading
  `_stance.stance` once to avoid a race with a concurrent `set_stance`. Refusal raises `_RecompileRefusedError` (:279).
  So `set_stance` is still process-global, but the precompile serve path no longer depends on it.
- **#202198:** `torch.compiler.is_exporting()` (`torch/compiler/__init__.py:773`) reads a per-thread TLS session flag.
  The export-only `fx_traceback.annotate` branch of the recursive-disable wrapper (eval_frame.py:1640) therefore follows
  the calling thread's export session.
- `mark_dynamic`'s docstring dropped the obsolete `dynamic_shapes` config item (#198707); the min/max precedence rule is
  now item 6 (decorators.py:1283-1287). No semantic change.

## Changes 2026-08-31 -> 2026-09-30

- `nonstrict_trace` accepts `None` leaves (`torch/compiler/__init__.py:210-217`;
  `torch/_higher_order_ops/flat_apply.py:20-36`), and dynamically applying it to
  a bound method preserves the receiver (`variables/functions.py:1013-1030`).
- Tensor results from `assume_constant_result` are installed under unique globals
  so reconstruction across graph breaks works (`variables/functions.py:2245-2258`),
  with failed-attempt cleanup at `output_graph.py:4022-4029`.
- Private unregister helpers were added for test-state cleanup only
  (`decorators.py:1019-1038,2003-2010`).

## Changes 2026-07-31 -> 2026-08-31

- **#194625 / `ed7b3507a99` (laithsakka, the reland of #194091) added `min`/`max` to
  `maybe_mark_dynamic`, and it brought a new private range layer into `decorators.py`.**
  A `_DimRange(dim, min, max)` dataclass (:1084-1094) plus `_set_dim_range` (:1097-1117),
  `_get_dim_range` (:1120-1128) and `_dim_range_to_value_ranges` (:1131-1146), which stash the
  declared range on the real tensor as `_dynamo_dynamic_range`. **The conversion helper is the
  part worth knowing here** (the semantics belong to dynamic-shapes.md): a missing `min` becomes
  **`lower=0`, not `2`** and a missing `max` becomes `int_oo` (:1143-1145), with the comment
  stating why - a half-open `max=8` must not reject a size-1 input. Two precedence rules are
  documented in `mark_dynamic`'s own docstring (:1306-1310) and are easy to get wrong from the
  outside: **a later `min`/`max` call REPLACES an earlier range rather than intersecting it, a
  call giving neither declares no range at all, and `mark_dynamic` OVERRIDES `maybe_mark_dynamic`
  on the same dim in both directions** (marking a dim `maybe_mark_dynamic` already marked takes
  over, and a later `maybe_mark_dynamic` on that dim is ignored) - so the dim is always enforced
  with the stronger `mark_dynamic` semantics.
- **#191977 (hoist the `inspect.isclass` branch above the `caching_precompile` block) LANDED 2026-10-02
  (`74981bcc708`, cjolivier01)**, fixing the `AttributeError: type object 'Foo' has no attribute '__code__'` at
  DECORATION time under `config.caching_precompile=True` (#192071). The class branch now sits at
  `eval_frame.py:981`, directly under the `staticmethod` unwrap (`:978`) and ABOVE the `caching_precompile` block
  (`:1003`). One new detail: under `caching_precompile`, a class
  whose `__call__` has no `__code__` (C-level `__call__`, e.g. via an `autograd.Function` metaclass) is wrapped by
  `external_utils.wrap_inline` before recursing (`:988`), so the recursive `self(call)` reaches the cache block on a
  code-bearing function. `DisableContext.__call__` still has its own class branch (unchanged).

## Open questions

- leaf_function is a newer/large addition (invoke_leaf_function HOP, ~decorators.py
  :274-747); its inductor + torch.export support is explicitly incomplete
  (docstring :511). Interaction with AOTAutograd partitioning not traced here.
  Its leaf id-set has the same GC/id-reuse protection as allow_in_graph via
  `weakref.finalize` (:728-732).
- nonstrict_trace vs allow_in_graph exact divergence at trace time (both add to
  `_allowed_callable_ids`; nonstrict additionally in `_nonstrict_trace_callable_ids`)
  read only at registration plus the `functions.py:996-1048,1999-2016` paths; the make_fx-style
  body handling in higher_order_ops / the actual graph node shape not traced end
  to end here. UNVERIFIED
- override_optimization_hint's downstream use in inductor autotuning / size hinting
  (`_optimization_hint_base`, torch/fx/experimental/_size_hinting.py) out of scope.
  UNVERIFIED
