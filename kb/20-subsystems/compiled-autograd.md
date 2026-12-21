# Subsystem: Compiled Autograd

> Captures and compiles the autograd BACKWARD graph as seen by the C++ autograd
> engine, then hands it to a compiler (usually `torch.compile`). Orthogonal to
> Dynamo's normal FORWARD tracing (bytecode -> FX). Files:
> `torch/_dynamo/compiled_autograd.py` (Python capture),
> `torch/csrc/dynamo/python_compiled_autograd.{cpp,h}` (engine hook + node cache).
> Citations `path:line`; line numbers drift, re-verify.

## Purpose (and how it differs from forward tracing)

- Forward Dynamo: hooks CPython frame eval, symbolically executes Python
  bytecode, builds an FX graph of the FORWARD. Backward is left to
  AOTAutograd, which traces/partitions an AOT backward graph *local to one
  compiled region* using the `torch.autograd.grad` API and WITHOUT knowledge of
  autograd-engine coordination (hooks, gradient accumulation) - see config note
  (config.py:758-767).
- Compiled autograd: does not touch bytecode. It installs a hook in the C++
  autograd Engine; when `.backward()`/`.grad()` runs, the engine walks the real
  autograd node graph and, instead of executing nodes eagerly, calls back into
  Python to PROXY each node into one big FX graph spanning the WHOLE backward
  (across autograd.Function boundaries, AccumulateGrad, and all hooks). That FX
  graph is then compiled once and cached (compiled_autograd.py:1-15,
  config.py:758-767).
- Net effect: removes Python/engine overhead from backward and lets a backend
  (Inductor) optimize the entire backward, including cross-node fusion and hook
  handling that AOTAutograd cannot see.

## Key classes / functions

- `AutogradCompilerInstance` - the Python-side tracer/driver; one instance per
  capture. Ctor builds a private `ShapeEnv`, `FakeTensorMode`
  (allow_non_fake_inputs, allow_fallback_kernels), `PythonKeyTracer`, and a
  `ProxyTorchDispatchMode("symbolic")` (compiled_autograd.py:333-346). It is
  constructed via `functools.partial(AutogradCompilerInstance, compiler_fn)`
  registered as the C++ compiler (compiled_autograd.py:1690).
- `begin_capture(inputs, sizes, scalars, origins, accumulate_grad, check_nans)`
  :357 - starts a graph; called from C++ per cache-miss.
- `end_capture(outputs)` :1166 - finalizes graph, runs reorder/DCE passes,
  builds GraphModule, invokes `self.compiler_fn(graph)`; returns
  `(runtime_wrapper, compiled_fn)`.
- Per-node proxy methods (each appends FX nodes): `proxy_call_backward` :722
  (custom autograd.Function bwd), `proxy_call_aot_backward` :495 (AOTAutograd
  backward - copy-pastes the AOT bwd FX subgraph inline, :575-684),
  `apply_functional`/`proxy_call` :835/:846 (built-in node functional backward),
  `validate_outputs` :858, `accumulate` :874, `accumulate_grad` :884, and the
  hook proxies `proxy_call_hook` :917 / `unpack_hook`/`tensor_pre_hook`/
  `pre_hook`/`post_hook`/`post_acc_grad_hook` :930-1021 (+ `cpp_tensor_pre_hook`
  :960).
- `OpNamespace`/`Op`/`ops` :252-305 - lazily bound "functional backward"
  variants for built-in C++ autograd nodes (e.g. `ops.MulBackward0`), bound the
  first time via `bind_function` :825 (called from C++ :191). Traceable ops are
  `allow_in_graph`'d; non-traceable C++ functions are wrapped in
  `torch._dynamo.disable` to fall back to eager (:269-282).
- `NaNChecker` :154 - anomaly-mode NaN checking done at end of the backward
  call, not per-node (semantics differ from eager on purpose; NOTE :143-153).
- `_enable`/`_disable`/`reset` :1634/:1716/:1738 - context managers + process
  reset. Global state flags :1621-1631.
- C++ `compiled_autograd()` (python_compiled_autograd.cpp:1190) - the engine
  hook; `set_autograd_compiler` :1242 installs/removes it via
  `Engine::set_compiled_autograd` :1256/:1260. `_compiled_autograd_impl` :878 -
  walks node graph, maintains `CacheNode` cache, calls Python.

## Capture flow (engine hook -> FX backward graph -> compile)

1. `_enable` calls `set_autograd_compiler(partial(AutogradCompilerInstance,
   compiler_fn), dynamic)` which sets the global `the_autograd_compiler` and does
   `Engine::set_compiled_autograd(&compiled_autograd)`
   (compiled_autograd.py:1689, python_compiled_autograd.cpp:1259-1260).
2. On `.backward()`/`.grad()`, the engine calls `compiled_autograd(graph_root,
   graph_task, accumulate_grad, output_edges)` (cpp:1190) under a global mutex
   (nested compiled-autograd calls unsupported, cpp:1170-1188).
3. `_compiled_autograd_impl` (cpp:878) topologically walks the autograd node
   worklist, gathering a structural `CacheKey` per node into a `CacheNode` trie
   (cpp:911-963). If the key path already exists AND `check_dynamic_sizes`
   passes -> cache HIT, reuse the cached `runtime_wrapper`/`compiled_fn` (cpp:966).
4. On cache MISS: `the_autograd_compiler()` is instantiated and
   `call_begin_capture` (cpp:974 -> Python `begin_capture` :357) runs. It:
   - creates 5 placeholders `["inputs","sizes","scalars","hooks","packed_data"]`
     (compiled_autograd.py:308, :383-392);
   - fakifies tensor inputs via `wrap_fake` with `GetItemSource(LocalSource,
     idx)` sources (:401-410);
   - turns `sizes` into DYNAMIC symints (wrapped/unwrapped via
     `unwrap_maybe_dynamic_int` since a bare int can't be marked dynamic,
     :412-435) and `scalars` into dynamic symint/symfloat nodes (:437-459);
   - enters python dispatcher, fake mode, proxy mode, autocast-cache disable,
     and `_suppress_guards` on the ShapeEnv (:394-471).
5. C++ then iterates `ordered_calls` and, per node, calls `set_node_origin`
   (cpp:990-997, Python :1595) then the appropriate proxy method (hooks,
   `validate_outputs`, `apply_functional`, `proxy_call_backward`, ...), each of
   which appends FX nodes and binds dummy fake tensors to proxies via
   `bind_objects_to_proxies` :1559 / `to_proxy` :1540. Outputs are dummy tensors
   (`allocate_dummy` :816, weird shape `[0,123456789]` for grep) - real shapes
   are unknown at trace time.
6. `call_end_capture` (cpp:846/:1135 -> Python `end_capture` :1166): appends the
   `_exec_final_callbacks_stub` + `output` node, closes the ExitStack, optionally
   moves cpu-scalar nodes to cuda (`move_graph_nodes_to_cuda` :1028, gated on
   cudagraphs :1181), strips dummy metadata (:1187-1190), runs the reorder passes
   and `dce` :1090, drops unused sizes (`remove_unused_sizes` :1116), builds the
   `GraphModule` (`CompiledAutograd{id}`), and calls `self.compiler_fn(graph)`.
   Returns `(runtime_wrapper, compiled_fn)`, stored on the `CacheNode`.
7. At runtime the C++ side calls `cache->runtime_wrapper(compiled_fn, inputs,
   sizes, scalars, hooks, packed_inputs)` (cpp:1228-1236). `runtime_wrapper`
   :1244 sets `in_compiled_autograd_region=True`, filters/marks-dynamic the
   size args, moves runtime inputs to cuda, then runs `compiled_fn` under
   `_disable()` + `make_compile_context` (:1272-1278).

## Reordering / accumulate-grad handling

AOTAutograd usage pushes accumulate_grad and all hook nodes to the END of the
captured graph; these passes reorder to mimic eager scheduling (docstrings say
so). Order in `end_capture` (:1204-1210): `delay_unpack_hook_nodes` :1338,
`reorder_tensor_pre_hook_nodes` :1351, `reorder_pre_hook_nodes_to_schedule_asap`
:1371, `reorder_accumulate_grad_nodes` :1308, `reorder_pre_hook_nodes_to_mimic_
eager` :1407, `reorder_post_acc_grad_hook_nodes` :1445, `reorder_post_hook_nodes`
:1482. The two-phase pre-hook reorder exists because acc-grad reordering needs
pre-hooks scheduled first, then they are moved again to eager position
(:1371-1406). `accumulate_grad` :884 emits `call_accumulate_grad` (an impure
target, never DCE'd, :309-316) and writes `variable.grad = result`.

## enable/disable + config

- `torch._dynamo.config.compiled_autograd = False` by default (config.py:767).
  When True, `OptimizeContext.__init__` appends a `call_compiled_autograd`
  enter_exit_hook that wraps the compiled forward call in
  `compiled_autograd._enable(compiler_fn, dynamic=..., ignore_active_disable_ctx=
  False)` (eval_frame.py:1418-1433; the `_enable` call itself :1424-1429). So
  enabling forward `torch.compile` also enables backward capture for that region.
- `compiled_autograd_kwargs_override` (config.py:801) overrides torch.compile
  kwargs for the CA compile (e.g. `{"fullgraph": True}`).
- `_enable(compiler_fn, dynamic=True, ignore_active_disable_ctx=True)` :1634:
  the entrypoint. If Dynamo stance is `force_eager`, sets
  `compiled_autograd_enabled_force_eager` and yields WITHOUT installing the hook
  (:1671-1679). Otherwise installs the compiler, sets
  `compiled_autograd_enabled=True`, disables multithreaded autograd
  (`set_multithreading_enabled(False)`, :1700), tracks reentrant `depth`
  (:1696-1712). `dynamic` controls whether CA treats autograd-graph tensors as
  dynamic; independent of the forward compile's dynamic setting (:1657-1658).
- `_disable()` :1716 - sets the C++ compiler to None + `active_disable_ctx`,
  used to bracket regions that must run eager (also used around `compiled_fn`
  execution in `runtime_wrapper` so the compiled graph is not re-captured).
- `reset()` :1738 - clears enabled flag, C++ compiler, verbose logger, node
  cache, resets `COMPILE_COUNTER`; asserts not `in_compiled_autograd_region`.
- Global flags :1621-1631: `compiled_autograd_enabled`,
  `compiled_autograd_enabled_force_eager`, `in_compiled_autograd_region`,
  `active_disable_ctx`, `depth`. Kept in sync by the context managers.
- Logging: artifact loggers `compiled_autograd` / `compiled_autograd_verbose`
  (:80-81); structured artifacts `compiled_autograd_graph`,
  `compiled_autograd_graph_pre_reordering`, `compiled_autograd_compile_reasons`
  (:1192-1242, :480-493). Chromium event `"compiled_autograd"` spans capture
  (:373, :1282).

## Interaction with Dynamo forward + dynamic shapes

- Separate from forward compile: CA has its OWN `ShapeEnv` and `FakeTensorMode`
  (:338-343), a `PythonKeyTracer`/proxy-mode make_fx-style trace, NOT the
  OutputGraph/InstructionTranslator pipeline. The CA graph is then handed to
  `compiler_fn` (typically `torch.compile`), so Dynamo DOES run a SECOND time on
  the CA `GraphModule` (forward tracing of the backward graph). `_disable()` +
  `make_compile_context` guard that inner run (:1272).
- `in_compiled_autograd_region` gates forward-Dynamo behavior when it is
  compiling a CA graph: the `AUTOGRAD_SAVED_TENSORS_HOOKS` ambient guard is
  skipped (output_graph.py:1262-1268), saved-tensor-hooks subgraphs are not
  installed (`maybe_install_saved_tensors_hooks_subgraphs` returns None,
  output_graph.py:1270), and canonicalization/other paths branch on
  it (output_graph.py:2949, utils.py:5433).
- Compile IDs: CA uses a distinct `CompileId(compiled_autograd_id=..., frame_id=
  None)` (`make_compile_context` :321-330); the id counter is `COMPILE_COUNTER`
  :318, reset by `reset()`.
- Dynamic shapes: `begin_capture` marks ALL sizes and int/float scalars as
  `DimDynamic.DYNAMIC` (:412-459) and `_suppress_guards` on its ShapeEnv
  (:469-471) so nothing accidentally specializes. At runtime the wrapper wraps
  each used size into a fresh tensor and `maybe_mark_dynamic`s it (:1259-1267).
  Dynamic-shape recompiles of the CA graph are decided in C++ by
  `CacheNode::check_dynamic_sizes` (cpp:966), separate from the structural
  `CacheKey` trie (cpp:927-939).
- AOTAutograd interop: `proxy_call_aot_backward` :495 allow_in_graph's the AOT
  bwd prologue, copy-pastes the AOT bwd FX graph into the CA graph, and traces
  the epilogue (:505-720). `view.default` in the pasted AOT bwd is rewritten to
  `reshape.default` to re-apply the view->reshape post-grad pass (:646-651).
  AOTAutogradCache-saved backwards are unsupported (needs
  `TORCHINDUCTOR_AUTOGRAD_CACHE=0`, :1606-1610).

## Invariants / footguns

- The captured graph is a make_fx-style trace over DUMMY fake tensors; real
  output shapes are unknown, so nodes get placeholder dummy tensors and all
  `["tensor_meta","example_value","val"]` node meta is deleted before compile
  (:1184-1190). Do not rely on CA-graph node meta shapes.
- Fixed placeholder order `["inputs","sizes","scalars","hooks","packed_data"]`
  (:308); many passes hard-assert on this (e.g. `move_graph_nodes_to_cuda`
  requires `nodes[0].target=="inputs"` :1032, `remove_unused_sizes` requires
  `sizes` at nodes[1] :1124, `dce` counts placeholders :1099).
- Impure targets (`call_hook`, `call_backward`, `_exec_final_callbacks_stub`,
  `call_accumulate_grad`) are never DCE'd (:309-316, `dce` :1104-1109); placeholder
  users are also force-kept so Dynamo can create aliasing guards (:1094-1098).
- Nested compiled-autograd is NOT supported: C++ mutex errors out
  (cpp:1170-1188), and `depth` accounting asserts nested contexts unwind in order
  (:1709-1712).
- Multithreaded autograd is force-disabled while CA is enabled (:1700); the C++
  path assumes single-threaded engine (cpp:1173-1175).
- `force_eager` Dynamo stance makes CA fall back to eager (no hook installed,
  :1671-1679).
- cpu 0-dim scalar inputs are moved to cuda ONLY when the graph already has cuda
  inputs and the scalar's users are all prims/aten or non-custom `Op`s
  (:1028-1080); needed so cudagraphs is not skipped (NOTE :1023-1027).
- Anomaly/NaN semantics differ from eager: checked once at end of backward, not
  per node (NOTE :143-153, `NaNChecker.check` :214).
- CA graph cache is a C++ structural trie keyed by autograd node args, distinct
  from Dynamo's guard/CacheEntry system; a structural change OR a dynamic-size
  mismatch triggers recapture (cpp:927-966).

## Open questions

- Exact contract of `packed_data`/`packed_inputs` and `hooks` list indexing
  (`opaque_object_indices`, `maybe_backward_state_idx`) between C++ and Python -
  only partially traced (compiled_autograd.py:495-524, cpp:1163-1165). UNVERIFIED
- How CA's separate ShapeEnv symbols relate to (or are re-derived by) the inner
  forward-Dynamo compile of the CA graph - i.e. whether dynamic dims survive the
  second trace or are re-inferred from `maybe_mark_dynamic` at runtime
  (:1259-1267). UNVERIFIED
- Interaction with AOTAutogradCache / caching-precompile beyond the hard error
  at :1606-1610. UNVERIFIED
- "Richard's Python compiled autograd effort" mentioned as the planned
  replacement that avoids make_fx and the trailing sym_size DCE hack
  (:1211-1220) - status not tracked here.
