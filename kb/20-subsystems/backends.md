# Backends

How a `backend=` argument to `torch.compile` (a string name or a callable)
becomes the `compiler_fn` that OutputGraph invokes on the finished FX graph, the
built-in backends, and the graph-splitting DDPOptimizer. All paths are in
`torch/_dynamo/backends/`. This doc covers name->fn resolution + each backend;
the actual handoff (`call_user_compiler`) lives in output-graph.md - not
duplicated here.

> Last verified against pytorch `534e665c772` (2026-10-10); line numbers drift, re-verify before quoting.

## Purpose

A "backend" is a `CompilerFn`: `Callable[[fx.GraphModule, list[Tensor]],
CompiledFn]` (registry.py:79; `CompiledFn` Protocol :75). Dynamo captures an FX
GraphModule + fake example inputs and calls the backend to turn it into a
runnable (usually optimized) callable. The default is Inductor. Backends compose
(a backend can wrap another) and are pluggable via a name registry + setuptools
entry points.

## The registry + name resolution

Three module-global dicts in registry.py:
- `_BACKENDS: dict[str, EntryPoint | None]` :81 - every known name; value is a
  lazy `EntryPoint` (external) or `None` (already-loaded builtin).
- `_COMPILER_FNS: dict[str, CompilerFn]` :82 - names -> loaded compiler fns.
- `_BACKEND_TAGS: dict[str, tuple[str, ...]]` :83 - name -> tags. Since #189251,
  tags live in THIS dict keyed by name; they are NO LONGER stamped onto
  `compiler_fn._tags` (that attribute + its two `type: ignore` are gone).
- `_default_backend` :84 = `"inductor"`; `set_default_backend`/`get_default_backend`
  :213/:227.

Registration:
- `register_backend(compiler_fn=None, name=None, tags=())` :87 - decorator (or
  callable). `name` defaults to `compiler_fn.__name__` :108; duplicate name is a
  hard error :109; stores fn in `_COMPILER_FNS`, marks `_BACKENDS[name]=None`,
  records `_BACKEND_TAGS[name]=tuple(tags)` :113-114. Supports
  `@register_backend(name=...)` partial form :103-105.
- `register_debug_backend` = tags `("debug",)` :118; `register_experimental_backend`
  = tags `("experimental",)` :119.

Resolution (`lookup_backend(compiler_fn)`) :124:
- If not a str, returned as-is (user callable passes straight through).
- If a str not in `_BACKENDS`, trigger `_lazy_import()` :128, then if still
  unknown raise `InvalidBackend` with `difflib` close-match suggestions :129-135.
- If name known but fn not yet loaded, load its EntryPoint and register it
  :137-140. Returns `_COMPILER_FNS[name]` :141.

Discovery:
- `_lazy_import()` :164 (`@functools.cache`, decorator :163) imports every submodule of
  `torch._dynamo.backends` via `import_submodule` :165-168 (this is what runs the
  `@register_backend` decorators in inductor.py/debugging.py/etc.), loads the
  dynamo minifier backend :170-173, then `_discover_entrypoint_backends()`.
- `_discover_entrypoint_backends()` :179 (`@functools.cache`) reads setuptools entry
  points in group `"torch_dynamo_backends"` :183-188 and adds them (lazy) to `_BACKENDS`.
- `list_backends(exclude_tags=("debug","experimental"))` :146 - sorted public
  names, filtering via `_BACKEND_TAGS.get(name, ())` :153-159.
- `_is_registered_backend` :191 - detects builtin vs custom callable. Since #190426
  (landed ~07-19/20) it uses `isinstance` checks: membership in `_COMPILER_FNS.values()`,
  else `isinstance(fn, torch._TorchCompileInductorWrapper)` :202, else
  `isinstance(fn, torch._TorchCompileWrapper)` whose `.compiler_fn` must be in
  `_COMPILER_FNS.values()` :206-208; otherwise False :210.

Entry flow into resolution (outside backends/):
- `torch.compile(backend=None)` -> `get_default_backend()` (torch/__init__.py:3248-3250).
- `eval_frame.get_compiler_fn` :1665 computes a `compiler_str` (from
  `.compiler_name` if wrapped, else the str) :1670-1682, calls `lookup_backend`
  :1647, fires the backend-init hook :1648 (see below), then `wrap_backend_debug`
  (minifier/repro wrapping) :1649. The resolved fn
  is eventually installed as `OutputGraph.compiler_fn` (output_graph.py:912) and called by
  `_call_user_compiler` (def output_graph.py:3249, the actual backend call at
  :3309 - see output-graph.md).
- `backends/__init__.py` is empty (1 line); `register_backend`/`lookup_backend`/
  `list_backends` are re-exported from `torch/_dynamo/__init__.py:22`.

**NEW 2026-08-28 - the `_dynamo_backend_init` one-shot hook (#192345, yeyehaha, landed 08-2x).**
A backend may expose a no-arg callable attribute `_dynamo_backend_init`; `_maybe_fire_backend_init(backend)`
(eval_frame.py:1655-1662) reads it with `getattr` and calls it, from `get_compiler_fn` at :1684 - i.e.
**AFTER the backend name resolves and BEFORE any invocation.** Contract details that are easy to get wrong:
- **It fires on EVERY resolution, not once.** The comment at :1660-1661 is explicit that deduplication is
  the BACKEND's job ("backends that need one-time setup deduplicate themselves (e.g. `functools.cache`)").
  A hook with side effects and no self-dedup will run per `torch.compile()` call.
- **The attribute is FORWARDED through wrappers by `@property`, not copied**: `_TorchCompileWrapper` (and
  `AotAutograd`) define `_dynamo_backend_init` as a property returning
  `getattr(self.compiler_fn, "_dynamo_backend_init", None)` (torch/__init__.py:3055-3060). So under
  `aot_autograd(...)` the hook must be set on the INNER `fw_compiler`, not on the wrapper.
- This is a duck-typed marker attribute, the design tension raised by #189311 ("reduce hackery for Dynamo
  appeasement"); it resolved by **#189311 being closed**, not by this changing.
- Public documentation of the hook lives in the `torch.compile` docstring (eval_frame.py:1870).

## The OTHER extension surface: the `DeviceInterface` registry

(#190324. Distinct from the backend registry above and easy to conflate: the backend
registry answers "who compiles the graph", the DeviceInterface registry answers "what can this device do".
Out-of-tree PrivateUse1 backends need BOTH.)

- The registry is a plain module-global dict `device_interfaces: dict[str, type[DeviceInterface]]`
  (`torch/_dynamo/device_interface.py:753`), written by the public
  `register_interface_for_device(device, iface)` (:757-777) and read by
  `get_interface_for_device(device)` (:780) / `get_registered_device_interfaces()` (:790). Both readers
  lazily call `init_device_reg()` (:796) on first use, guarded by a `_device_initialized` flag (:754).
  Both `register_` and `get_interface_for_device` normalize a `torch.device` to its `.type`; a STRING is
  looked up verbatim.
- **UPDATED 2026-10-10 (#190326, `63e82d8bfa1`, landed 09-08 after reverts on 08-26 and 09-04): registration
  ORDER is now a documented contract, and it is a second once-per-process snapshot.** The
  `register_interface_for_device` docstring (:760-771) says registration must happen BEFORE
  `torch._inductor.utils` is imported, because Inductor's `GPU_TYPES` is now derived from the registry exactly
  once at that import (`torch/_inductor/utils.py:116` `_gpu_types()`, `:252`). In-tree backends satisfy it by
  construction. Out-of-tree backends must register at package import (`TORCH_DEVICE_BACKEND_AUTOLOAD` or an explicit
  `import torch_npu`). Late registration "is not supported and will not be reflected". New base-class contract bits:
  `is_gpu()` (:197, default `False`; `True` on Cuda :295, Mtia :403, Xpu :514, Mps :667) and `exposes_streams()`
  (:206-218, `True` iff the subclass overrides the base `Stream` sentinel). Inductor's `device_need_guard()` is now
  `is_gpu(device) and get_interface_for_device(device).exposes_streams()`, which is how MPS (a GPU without streams)
  stays unguarded without a name check. #193908 adds `get_cache_system_info()` (:158, default `None` = opt out):
  per-interface metadata for the code-cache key, sampled through the cached `CacheBase.get_system()`, so it has the
  same register-early requirement.
- **NEW 2026-08-28 (#194343, Beaver2323): registering a device interface now INVALIDATES a trace-rules
  cache.** `register_interface_for_device` ends with
  `UserDefinedClassVariable._in_graph_classes.cache_clear()` (device_interface.py:775-777). `_in_graph_classes()`
  is a cached set of Stream/Event classes Dynamo will put in the graph, and it is now DERIVED from the
  registered `DeviceInterface`s rather than hardcoded - so a backend imported after the first trace would
  otherwise be invisible forever. **Two consequences worth holding.** (a) The two extension surfaces this
  section says are "distinct and easy to conflate" are now COUPLED in one direction: the DeviceInterface
  registry feeds trace-rule classification. (b) **This makes registration order matter less for
  `_in_graph_classes` and NOT AT ALL less for `has_triton()`**, which is `@functools.cache`d with no
  corresponding invalidation - so the ordering footgun below is now the *asymmetric* one, which is easier
  to misdiagnose than a uniform one. #194343 is explicitly a NARROWED replacement for #192196 (Stream/Event
  only, dropping the tensor-type and autocast parts), which is why it landed where #192196 did not.
- **UPDATED 2026-10-10: `init_device_reg()` (:796-805) registers ONLY the six bare types** `cuda`, `xpu`, `mtia`,
  `cpu`, `mps`, `tpu`. **The per-index aliases (`cuda:0..N`, `xpu:i`, `mtia:i`) were DELETED by
  #190326**, and the PR body does not say so (it still mentions "skipping indexed aliases such as `cuda:0`" and
  "`device_count()` probes at import", both of which describe code that no longer exists). Consequences:
  `get_interface_for_device("cuda:0")` passed as a STRING now raises `NotImplementedError` (:780-787), while
  `torch.device("cuda:0")` still resolves through `.type`. The `":" in name` skips in `has_triton()`
  (`torch/utils/_triton.py:297`) and `_gpu_types()` are now dead code, unless an out-of-tree backend registers an
  indexed name itself. A plausible but UNSTATED motive is the new `MtiaInterface.device_count` comment: calling
  `torch.mtia.device_count()` latches a process-lifetime hooks static and would shadow a later-registered MTIA hooks
  impl. Whether any in-tree caller still passes an indexed string is UNVERIFIED (32 call sites, none of them
  f-string-indexed by grep).
- **Triton capability is a two-method contract, and the two halves mean different things.**
  `is_triton_capable(device)` = "could this device run Triton at all" (base returns `False`,
  :189-194); `raise_if_triton_unavailable(device)` = "is the Triton BACKEND actually built for it", raising
  `TritonUnavailableError` (`torch/_dynamo/exc.py:548`, a `RuntimeError` subclass added by
  #190324). The base
  docstring (:239-250) now states the ordering contract explicitly: an implementation may raise a
  DIFFERENT, more specific error when the device is not Triton-capable at all (CUDA raises
  `GPUTooOldForTriton`, an `_inductor.exc` type), **so a caller that only wants an availability answer must
  check `is_triton_capable()` FIRST**, and must ensure the `triton` package is present before calling.
  Per-device implementations: Cuda :362 / :373 (checks `triton.backends.backends` for `amd`/`nvidia`),
  Mtia :488 / :492, Xpu :586 / :590, Cpu :652 / :656. `CpuInterface.is_triton_capable` returns `True`
  (:652), so CPU is Triton-CAPABLE whenever a `cpu` Triton backend is built - **but UPDATED 2026-10-10 (#195544):
  `has_triton()` skips `cpu` unless called as `has_triton(include_cpu=True)`**, see below. `mps` (:665) and `tpu`
  (:711) are registered but do NOT override `is_triton_capable`, so they never qualify.
- **NEW 2026-08-28: a second base-class contract out-of-tree backends must satisfy -
  `DeviceInterface.get_multi_processor_count(device)`** (:221-235; Mtia/Xpu override at :475/:572). It defaults to reading the standard
  `multi_processor_count` field off `get_device_properties(device)` and **raises `AttributeError` naming the
  class if that field is absent** - i.e. it is a MUST-OVERRIDE for any backend whose device properties use a
  different representation. It feeds occupancy / reduction / max-autotune heuristics. Worth listing next to
  the Triton pair because it is the same shape (a base method that silently works for CUDA-like devices and
  hard-fails for anything else) and it is not mentioned in the out-of-tree RFC threads.
- `has_triton()` (`torch/utils/_triton.py:273`) is the main consumer and as of #190324 derives its answer
  purely from this registry, replacing a hardcoded `{cuda,xpu,cpu,mtia}` dict. The
  implementation is a direct loop over `get_registered_device_interfaces()` (:296-308).
  It short-circuits on `has_triton_package()` (:279) and on
  `_inductor.config.triton_disable_device_detection` (:282-285) first, then per device requires
  `is_available() and is_triton_capable()` (:299-302) and only then calls `raise_if_triton_unavailable()`,
  catching **`TritonUnavailableError` specifically rather than `RuntimeError`** (:303-306) so an unexpected
  error is not silently swallowed. **UPDATED 2026-10-10 (#195544, `c35458d31eb`, landed 09-02): the signature is
  now `has_triton(*, include_cpu=False)` and the loop skips `cpu` unless `include_cpu=True` (:297)**, so a bare
  `has_triton()` on a CPU-only box with a CPU Triton backend returns `False`. Callers that want CPU Triton must ask for
  it. Because the function is cached per argument, the two forms are two separate cached answers. **It is
  `@functools.cache`d (:272), so the registry is effectively read once per process** - see the ordering footgun in 10-invariants.md (Backends), which is now the primary way
  this extension point misbehaves, and note it has NO `cache_clear` on registration, unlike
  `_in_graph_classes` above.
- `DeviceInterface.Worker` is a nested class on each interface providing fork-safe accessors
  (`Worker.get_device_properties`, `Worker.current_device`) that read the process-global
  `caching_worker_device_properties` / `caching_worker_current_devices` dicts (:36-37) populated before a
  compile worker forks. Capability code reachable from a worker must use these rather than
  `torch.<device>.get_device_properties` (see the #190324 latent bug in 10-invariants.md).

## The wrapper chain: `_torchdynamo_orig_backend` + `innermost_backend`

Between the user's backend and the frame-eval callback sit several wrapper layers, each of which stores the
thing it wraps in `_torchdynamo_orig_backend`. Per the module docstring NOTE (convert_frame.py:19-21), the
chain exists so that **the original unwrapped backend can be recovered, "which is checked for during the
Dynamo cache lookup"** - i.e. backend identity is part of cache identity, and the wrappers must not obscure
it. Layers that set the attribute:
- `CatchErrorsWrapper.__init__` -> the inner callback (convert_frame.py:2605).
- `ConvertFrame.__init__` -> the user `compiler_fn` (convert_frame.py:2387).
- `ConvertFrameAssert.__init__` -> the user `compiler_fn` (convert_frame.py:619).
- the `_fn` produced inside `convert_frame_assert` -> the fn it wraps (convert_frame.py:402).
- the `eager_then_compile`/`aot_eager_then_compile` stance callback (eval_frame.py:436), whose comment states
  the second purpose: **"to prevent cache miss due to different backend"** - the stance wrapper must present
  the same backend identity or every stance switch would look like a new backend. That path also does an
  explicit DOUBLE hop, `callback._torchdynamo_orig_backend._torchdynamo_orig_backend` (:432), to reach the
  real compiler fn - so the chain depth is not uniform and code should walk it, not index it.
- The `fail_on_recompile` stance callback
  sets `_torchdynamo_orig_backend = callback` for the same "prevent cache miss due to different backend"
  reason. It also walks the chain itself (`innermost_backend(callback)`) to print guard-failure reasons when it
  refuses a recompile. **UPDATED 2026-10-11 (#198557):** the per-call closure is now a class,
  `_FailOnRecompileCallback` (eval_frame.py:283; the attribute is set in `__init__` at :296; the chain walk is at :324),
  and `_callback_from_stance` returns `_FailOnRecompileCallback(callback)` (:384). Its subclass
  `_RefuseRecompileCallback` (:341) raises `_RecompileRefusedError` (:279) instead of a bare `RuntimeError`. It is bound
  ONCE into an installed precompile artifact's `OptimizeContext.callback` (`_precompile_driver.py:809`), and
  `_callback_from_stance` short-circuits it (:354-360): it is kept under every stance except `force_eager` (-> `None`)
  and `eager_on_recompile` (-> `False`), and `force_backend` does NOT replace it. **So this is now a chain layer that
  a CONTEXT can carry permanently, not just one the global stance adds per entry.** `innermost_backend` still
  reaches the real backend through it.

`innermost_backend(fn)` (eval_frame.py:791) is the walker: it loops while `hasattr(fn,
"_torchdynamo_orig_backend")`, asserting each link is callable. Consumers: `clear_compile_context_weakrefs`
(convert_frame.py:238, see footguns - the ONE place `_is_registered_backend` is consumed, as of
2026-10-10), recompile-reason reporting (convert_frame.py:2052), the `fail_on_recompile` stance
(eval_frame.py:324), and three more eval_frame call sites (:621, :948, :1085). **NEW consumer 2026-10-10
(#198747):** `_compile` starts Inductor's background `prefetch_cache_keys()` only when
`innermost_backend(compiler_fn)` is a `torch._TorchCompileInductorWrapper` (convert_frame.py:1733-1738). This is
backend identity used as a feature gate: a custom backend that wraps Inductor does not get the prefetch.
Note this is a DIFFERENT chain from `_torchdynamo_orig_callable`, which `innermost_fn` walks (def :726, loop
:735-747, using `_static_getattr`) for the user FUNCTION rather than the backend.

## Per-graph backend + config overrides (debugging/bisecting)

**The backend that actually runs can be REPLACED per compile id from config**, which matters when reading a
repro: `_call_user_compiler` starts by consulting `get_backend_override_for_compile_id(self.dynamo_compile_id,
config.debug_backend_override)` and falls back to `self.compiler_fn` only if that returns nothing
(output_graph.py:3273-3279). `debug_backend_override` (config.py:52, env
`TORCH_COMPILE_OVERRIDE_BACKENDS`) takes `"filter:backend;filter:backend"` where a filter is a frame-id
number, range (`"10-20"`), or comparison (`">10"`) - e.g. `"<=5:aot_eager;>5:inductor"` compiles the first
six graphs with aot_eager and the rest with Inductor. Siblings using the same filter syntax:
`debug_inductor_config_override` (config.py:61, env `TORCH_COMPILE_OVERRIDE_INDUCTOR_CONFIGS`), applied by
wrapping the backend in `_wrap_with_inductor_config` (call site output_graph.py:3286, def :252), and a
dynamo-config equivalent. Filter parsing lives in `graph_id_filter.py` (:422
`get_backend_override_for_compile_id`, :439 `get_inductor_config_override_for_compile_id`).

Two other things happen to the graph/backend at this boundary, both easy to miss when a backend sees something
unexpected: `config.verify_correctness` swaps in `WrapperBackend` (output_graph.py:3308, class def :379), and
`config.inline_invoke_subgraph` / `inline_single_use_invoke_subgraph` (the latter **defaults True**,
config.py:942) REWRITE the GraphModule before the backend is called (:3295-3303) - so the gm a backend
receives may have had invoke_subgraph regions inlined away.

## Built-in backends

| name | what it does | file:line |
|------|--------------|-----------|
| `inductor` | default. Lazily imports `compile_fx`, warms AsyncCompile subproc pool, returns `compile_fx(gm, inputs)` | inductor.py:19 |
| `eager` | pass-through: returns `gm.forward` (or serializable wrapper if `force_autograd_cache`) | debugging.py:54 |
| `eager_noexcept` | eager, wrapping run errors in `TorchDynamoException` | debugging.py:96 |
| `pre_dispatch_eager` | re-traces gm via `make_fx(pre_dispatch=True)`, prints it | debugging.py:116 |
| `eager_debug` | runs gm under `SchemaCheckMode` to catch custom-op schema bugs | debugging.py:134 |
| `ts` (`torchscript`) | `torch.jit.script` the unwrapped gm | debugging.py:153 (reg :152) |
| `aot_eager` | AOTAutograd + `boxed_nop` fw/bw, min-cut partition, keep input mutations | debugging.py:420 (reg :435) |
| `aot_eager_default_partitioner` | AOTAutograd + `boxed_nop`, default partitioner | debugging.py:437 (reg :440) |
| `aot_eager_decomp_partition` | AOTAutograd w/ Inductor decomps + min-cut partition but nop codegen - isolates AOT vs Inductor bugs | debugging.py:449 (reg :480) |
| `aot_eager_decomp_partition_with_mode` | same, running fw/bw under a given TorchDispatchMode | debugging.py:487 (reg :507) |
| `aot_eager_decomp_partition_crossref` | same + `fake_tensor_crossref` fake/real metadata checking | debugging.py:513 (reg :528) |
| `aot_ts` | AOTAutograd + `ts_compile` (torchscript), default partitioner | debugging.py:537 (reg :538) |
| `invoke_subgraph` | AOTAutograd partitions, wraps fw/bw in invoke_subgraph HOP (recursive fx trace); needs `force_compile_during_fx_trace` | debugging.py:246 |
| `cudagraphs` | AOTAutograd + per-fw/bw `cudagraphify_impl`; skip checks for mutation/multi-device/incompatible ops | cudagraphs.py:159 (class :248, reg :268) |
| `openxla` | XLA lowering | torchxla.py:55 |
| `openxla_eval` | experimental XLA eval | torchxla.py:17 |
| `tvm` | Apache TVM backend; since #190766 (07-22) the Relay path is REMOVED - delegates to `relax_dynamo(pipeline=options["pipeline"])`, relax is the only frontend | tvm.py:30 (reg :28) |
| `relu_{compile,runtime,accuracy}_error_TESTING_ONLY` | inject bugs to test minifier | debugging.py:552-597 |
| `non_leaf_compile_error_TESTING_ONLY` | error if any non-leaf input | debugging.py:588 |

Notes: `onnxrt.py` and `tensorrt.py` are fully commented out (no registration).
`cudagraphs_inner` (cudagraphs.py:271) is NOT registered - a benchmark helper.

`boxed_nop` (debugging.py:323) is the workhorse "compiler that does nothing":
sets `_BoxedCodeGen` (boxed calling convention -> frees inputs eagerly),
recompiles, returns a `_boxed_call`-tagged runner (or `AOTEagerOutputCode` :273
when autograd caching is on, for serialization). `get_nop_func` :402 picks a
crossref variant based on `functorch_config.fake_tensor_crossref`.

`ExplainOutput` (debugging.py:605) + `ExplainWithBackend` (:691) back
`torch._dynamo.explain()`: a composable backend that accumulates graphs / op
counts / break reasons (via `_explain_graph_detail` :651 reading
`gm.compile_subgraph_reason`) then delegates to a wrapped backend.

## AOTAutograd wrapper (common.py)

`aot_autograd(**kwargs)` :170 -> `AotAutograd(**kwargs)` :74, an instance whose
`__call__(gm, example_inputs)` :85 forwards to
`torch._functorch.aot_autograd.aot_module_simplified` :156. This is the glue
almost every non-eager backend uses: it functionalizes + traces fwd/bwd and
partitions, then hands each of fw/bw to the caller's `fw_compiler`/`bw_compiler`
(e.g. Inductor's `compile_fx` inner fn, or `boxed_nop`). It sits between Dynamo
and the actual codegen backend.

Key behaviors in `__call__`:
- If any example input is a container, `flatten_graph_inputs` and recurse :91-96.
- `decompositions` may be a zero-arg thunk (circular-import workaround); resolved
  to the concrete table before forwarding :99-101.
- `wrap_bw_compiler` :106 double-`disable`s the bw compiler so Dynamo neither
  traces the bw compiler fn nor the backward pass it produces (`disable(disable(...))`
  :113-114). The wrapper stamps
  `_wrapped_bw_compiler._is_wrapped_bw_compiler = True` :120; the caller only
  wraps if that marker is absent - for a `SerializableAOTDispatchCompiler` it wraps
  `.compiler_fn` in place :128, else it wraps the callable itself :130.
  This idempotency matters on backend RE-ENTRY (one aot_autograd backend compiling
  a second graph arrives with `bw_compiler` already wrapped); #189325 fixed a bug
  here where the already-wrapped branch grafted a self-referential
  `bw_compiler.compiler_fn = bw_compiler` - it now leaves it untouched.
  `bw_compiler` defaults to `fw_compiler` :125; `inference_compiler` defaults to
  `fw_compiler` :134-135.
- Bumps `counters["aot_autograd"]["total"/"ok"/"not_ok"]` :104,161,166 (DDPOptimizer
  keys off `total` to detect whether AOT ran, cudagraphs.py flow).
- Result is `disable()`d so Dynamo won't re-trace the AOT-compiled graph :162.
- `TensorifyScalarRestartAnalysis` re-raised (restart signal), not swallowed :163.

Helpers: `fake_tensor_unsupported` :195 (swap fakes for real zeros via `defake`),
`device_from_inputs`/`dtype_from_inputs` :210/:217, `mem_efficient_fusion_kwargs`
:174.

## DDPOptimizer

`DDPOptimizer` (distributed.py:389) is NOT a registered backend. It is a
graph-splitting *meta-backend* injected only when `config.optimize_ddp` is truthy
and the frame's module is under `DistributedDataParallel`. Wiring:
convert_frame.py:2706 checks `get_optimize_ddp_mode()=="ddp_optimizer"`
(utils.py:6057), gets the active DDP module, imports `DDPOptimizer` from
`backends/distributed.py` and constructs `DDPOptimizer(
bucket_bytes_cap=ddp.bucket_bytes_cap, backend_compile_fn=<the user backend>)`
:2712-2714 (the user backend is reached by the explicit double hop
`self._torchdynamo_orig_backend._torchdynamo_orig_backend`), and `_clone_with_backend`-hijacks the callback so
`ddp_optimizer.compile_fn` becomes the backend :2723-2724. Requires the callback support cloning (hasattr
`_clone_with_backend`) :2716-2717.

Why (Note [DDPOptimizer] :390): Dynamo+AOTAutograd fuse fwd/bwd into one atomic
graph, so all grads become ready at once and DDP's allreduce hooks fire only
after the whole backward -> no compute/comm overlap. DDPOptimizer breaks the
graph at DDP gradient-bucket boundaries so allreduces can overlap.

`compile_fn(gm, example_inputs)` :506 algorithm:
1. Walk nodes in reverse, accumulating parameter storage bytes into `Bucket`s
   (:58); start a new bucket once `bucket_bytes_cap` (or `first_bucket_cap` for
   the first) is hit :525-540. Extend a bucket past capacity if it has no
   external output (fx split needs an output node) :530-539,
   `bucket_has_external_output` :72. Buffers + `_ddp_ignored` params excluded
   from the size count :472,489.
2. If only one bucket, bypass and just call the backend :590-592.
3. `fx.passes.split_module.split_module` per bucket partition map :600-604;
   `propagate_dynamo_source`/`propagate_metadata` copy placeholder sources +
   `gm.meta`/`_param_name_to_source` onto the partition submodules :607-608.
4. `SubmodCompiler` (Interpreter, :186) runs the split graph; for each
   `call_module` node it fakifies the submod, calls `compile_submod` :203 (wraps
   output in a tuple for AOTAutograd, stamps a `GraphCompileReason` intentional
   graph break :241), swaps the compiled submod back into the outer graph
   :347-349, and executes it under fake mode to produce fake inputs (with correct
   strides) for the next bucket :354-383.
5. `FakeifyFirstAOTInvocationGuard` :321 sets `TracingContext.fakify_first_call`
   so the first Inductor call in AOTAutograd returns fake tensors with runtime
   strides (needed to stitch cross-partition strides) :308-319.
6. `DDPOptimizerContext` :179 stores per-bucket `fw_metadata` because one Dynamo
   tracing context maps to N AOT graphs :362-370.

If a single subgraph fails to compile it runs eagerly; the rest stay compiled
(Note :422).

## Data flow

- output-graph: `OutputGraph.compiler_fn` (set from convert_frame, output_graph.py:912) is the
  resolved backend; `_call_user_compiler` (def output_graph.py:3249, wrapper `call_user_compiler` :3236)
  calls it at :3309 on the finished GraphModule + `example_inputs()`. See output-graph.md for the fake
  mode rebuild, exception mapping (`BackendCompilerFailed`,
  `unimplemented_with_warning`), and post-compile `disable()`. Backends here are
  the *callees* of that handoff. Note `TensorifyScalarRestartAnalysis`,
  `ShortenTraceback` and `IndexError` are re-raised unwrapped from around the backend call
  (:3313) - `IndexError` explicitly so a dim-out-of-range error reaches the user as `IndexError`
  rather than `BackendCompilerFailed`.
- compiled-autograd: not a Dynamo backend. The bw compiler produced by
  AOTAutograd is `disable()`-wrapped (common.py:106-134) so Dynamo does not trace
  the generated backward. `eager`/`boxed_nop` special-case
  `functorch_config.force_autograd_cache`/`bundled_autograd_cache` to return
  serializable `AOTEagerOutputCode` (debugging.py:273,333) so non-inductor
  backends can participate in the autograd cache / aot_compile serialization.
- convert_frame: DDPOptimizer injection point (convert_frame.py:2706); the
  `_torchdynamo_orig_backend` chain is how the user backend is threaded through.

## Invariants / footguns

- `register_backend` on a duplicate name raises (registry.py:109). Builtins are
  registered lazily on first `_lazy_import()` (import side effects), NOT at
  module import; a name is unknown until then. Tags are stored in the
  `_BACKEND_TAGS` name-keyed dict (registry.py:83,114), not on the fn (since #189251).
- A user-supplied callable backend passes through `lookup_backend` unchanged
  (registry.py:126) - it is never added to the registry and `_is_registered_backend`
  returns False for it (:191).
- **AND THAT `False` HAS A REAL BEHAVIORAL CONSEQUENCE: a CUSTOM backend does not get the post-compile
  weakref clearing that makes `torch.utils.swap_tensors` work after compile.** This is the only consumer of
  `_is_registered_backend`. `clear_compile_context_weakrefs`
  (convert_frame.py:231, called at :2210 and :2376) clears the `WeakIdRef` entries in
  `TracingContext.tensor_to_context` and the fake-mode describers that otherwise block `swap_tensors` - the
  #190951 fix for #186796. Its gate is
  `config.invalidate_compile_context_weakrefs`, a TRI-STATE (config.py:950): `True` = always clear,
  `False` = never, and **`None` (the DEFAULT) = clear only for REGISTERED backends**, decided by
  `_is_registered_backend(innermost_backend(compiler_fn))` (:238). The stated reason for excluding custom
  backends is to support `standalone_compile`, which needs those weakrefs to survive. Consequence to hold:
  **a `swap_tensors`-after-compile bug reproducing only under a custom backend is expected behavior of this
  default, not a new bug** - set `invalidate_compile_context_weakrefs=True` to compare. Note the gate walks
  the wrapper chain first, so a registered backend still counts as registered underneath
  `wrap_backend_debug`/`ConvertFrame`/etc.
- Backend contract: `(gm, example_inputs) -> callable`. `example_inputs` are
  FAKE tensors (except for `fake_tensor_unsupported`-decorated backends which
  defake them). Do not assume real data.
- **The backend that runs is not necessarily the backend the user asked for, and the gm is not necessarily
  the gm Dynamo captured.** `config.debug_backend_override` can substitute a different backend per compile
  id, `config.verify_correctness` interposes `WrapperBackend`, and
  `config.inline_single_use_invoke_subgraph` (**default True**) rewrites the graph before the call - all in
  `_call_user_compiler` (output_graph.py:3273-3309). Check these before concluding a backend "received the
  wrong graph".
- **A backend that silently falls back to eager on an input it cannot handle can nullify compilation with no
  signal, and "which backend was selected" is NOT evidence that it ran.** In-tree analogue:
  `suppress_errors` (default False, `TORCHDYNAMO_SUPPRESS_ERRORS`; config.py:275) converting a hard backend
  failure into eager fallback when enabled (see recompilation.md).
- AOTAutograd's bw compiler is double-`disable`d and the compiled graph is
  `disable`d - required so Dynamo doesn't recursively trace generated code
  (common.py:113-114,162).
- bw-compiler wrapping is idempotent via the `_is_wrapped_bw_compiler` marker
  (common.py:120-131): on backend re-entry an already-wrapped `bw_compiler` (or its
  `.compiler_fn` for a `SerializableAOTDispatchCompiler`) is left untouched, not
  re-wrapped or self-referentially grafted (#189325).
- `bw_compiler`/`inference_compiler` silently default to `fw_compiler` when unset
  (common.py:125,134-135).
- DDPOptimizer requires the compile callback to implement `_clone_with_backend`
  or it asserts (convert_frame.py:2716-2717). It is invisible to
  `list_backends` (not registered).
- **NEW 2026-08-28: registering a `DeviceInterface` at runtime invalidates ONE cache, not all of them.**
  `register_interface_for_device` clears `UserDefinedClassVariable._in_graph_classes`
  (device_interface.py:775-777, #194343) but nothing clears `has_triton()`'s `@functools.cache`
  (`torch/utils/_triton.py:272`). **UPDATED 2026-10-10: and a THIRD snapshot now exists**: Inductor's `GPU_TYPES` is
  computed once at `torch._inductor.utils` import (#190326), and late registration is documented as unsupported. So
  a late-registered backend can be Stream/Event-classified while being neither Triton-available nor GPU-classified. So for an out-of-tree backend registered late, Stream/Event graph
  classification self-heals while Triton availability does not. **A partial-invalidation bug is harder to
  diagnose than a total one** - the backend appears to be "seen" by Dynamo in one respect and not another.
- DDPOptimizer buckets count only trainable, non-ignored params; buffers always
  excluded (distributed.py:428-430). Misaligned splits (partial graph capture)
  degrade toward baseline, not correctness bugs (Note :419).
- `boxed_nop` mutates the gm in place (`set_codegen(_BoxedCodeGen)` + `recompile`)
  - the returned runner uses boxed (list) calling convention and frees inputs;
    callers must respect `_boxed_call` (debugging.py:323-350).
- `TensorifyScalarRestartAnalysis` must propagate out of a backend (it is a
  restart signal); AOTAutograd re-raises it (common.py:158) and
  `_call_user_compiler` also special-cases it (output-graph.md).
- Entry-point discovery uses group `"torch_dynamo_backends"` and is cached; a
  backend installed after first discovery won't appear (registry.py:178-188).

## Open questions

- `_clone_with_backend` (chain shape: see "The wrapper chain" above) exists on `ConvertFrameAssert` (convert_frame.py:628) and `ConvertFrame` (:2398) but
  the exact set of callbacks that implement it - and whether anything besides DDPOptimizer uses it - was not
  enumerated.
- Interaction of DDPOptimizer's N-AOT-graph metadata (`ddp_optimizer_ctx`) with
  the single guard/cache entry - does each bucket recompile independently?
- **NEW 2026-08-28: is `_maybe_fire_backend_init` re-entrancy-safe?** It fires on every `get_compiler_fn`
  resolution and dedup is delegated to the backend. The PR body claims concurrent resolutions serialize on
  an in-flight init and that a raising init propagates and is retried, but **no such serialization is
  visible in `eval_frame.py:1655-1662`** - it is a bare `getattr` + call. Either the guarantee lives
  elsewhere (the resolution path holds `compile_lock`?) or the body over-claims. Worth 20 minutes before
  anyone relies on the once-per-process wording. UNVERIFIED
  **PARTIAL ANSWER 2026-10-10:** `get_compiler_fn` has four callers, all in eval_frame.py: `_optimize` (:1929, at
  `torch.compile()` time), :2873, and two STANCE paths. None of them takes `compile_lock` (there is no `compile_lock` in
  eval_frame.py at all), so no serialization is visible on the resolution path. The stance paths are the sharper finding.
  `_callback_from_stance` calls `get_compiler_fn(_stance.backend)` under `set_stance(..., force_backend=...)` (:364),
  and `_callback_from_stance` itself runs on every context entry (:994, :1009, :1286, :1571). The
  `aot_eager_then_compile` stance resolves `"aot_eager"` per first-example frame (:427). **So under `force_backend` the
  hook fires on every compiled-region ENTRY, not just every `torch.compile()` call.** The self-dedup requirement is
  therefore load-bearing for per-call overhead, not just for side effects.
- `torch.compiler.cudagraph_mark_warmup_incomplete()` (torch/compiler/__init__.py:532) lets an autotuner request another CUDA Graph Trees warmup iteration so the function runs
  eagerly again instead of being recorded. Documented as a no-op outside warmup. Its interaction with the
  `cudagraphs` backend's own skip checks (cudagraphs.py:159) was not traced. UNVERIFIED
- Precise semantics of `AOTEagerOutputCode` serialization round-trip
  (prepare_for_serialization/post_compile, debugging.py:289-302) in the
  bundled-autograd-cache path.
