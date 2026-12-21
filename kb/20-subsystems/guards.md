# Guards

<!-- cite-default: torch/_dynamo/guards.py -->

> How Dynamo records and checks the assumptions that make a compiled artifact
> valid for reuse. A guard is `(Source, create_fn)`; at compile finalize a tree
> of C++ `GuardManager` nodes is built mirroring value access paths, and it is
> stored in the cache entry and re-run on every subsequent frame.
> Files: `torch/_guards.py` (defs), `torch/_dynamo/source.py` (Source classes),
> `torch/_dynamo/guards.py` (GuardBuilder / CheckFunctionManager),
> `torch/csrc/dynamo/guards.cpp` (C++ eval tree).
>
> Last verified against pytorch `08d35fd2ce5` (2026-11-19); line numbers drift, re-verify before quoting.
> TENSOR_MATCH's fake pytype reads through `maybe_get_fake_pytype` (#204302), with no behavior change.
> Bare `:NNN` citations below resolve against `torch/_dynamo/guards.py`
> per the `cite-default` marker; every other file is cited with a full path.
>
> **SCOPE WARNING (2026-09-20).** This doc describes the guard BUILD and CHECK
> path. The **serialization** half of `guards.py` has grown past it: the
> `GuardsStatePickler` now shares a reducer layer with `package.py` and
> `aot_compile.py` (see "Serialization"), and the *policy* over guard types now
> lives in a third module, `torch/_dynamo/precompile_package.py`. Do not read
> this doc's silence about serialization as evidence about it; see
> `package-precompile.md` and 10-invariants.md (Package / precompile).

## Purpose

During symbolic execution Dynamo makes assumptions about the input frame (a
local is a tensor of this dtype/shape, a global is this exact function, a dict
has these keys, grad mode is on, etc.). Each assumption becomes a `Guard`.
At compile end all guards are compiled into a C++ `RootGuardManager` tree that
the PEP 523 hook runs before reusing a `CacheEntry`. If any guard fails, that
cache line is skipped; if none of the cache lines match, Dynamo recompiles.
Guards are what make caching sound: a compiled artifact is only reused on inputs
it was actually specialized for.

## Key classes / functions

Definitions layer (`torch/_guards.py`, no Dynamo/install notions by design,
`torch/_guards.py:49-54`):
- `GuardSource` enum (`torch/_guards.py:147`) - LOCAL/GLOBAL/CONSTANT/SHAPE_ENV/
  nn-module variants/etc; `is_fsdp_module`/`is_specialized_nn_module`/
  `is_unspecialized_nn_module`/`is_unspecialized_builtin_nn_module`/`is_local`
  helpers (`torch/_guards.py:166-207`).
- `Guard` dataclass (`torch/_guards.py:254`) - fields `originating_source` +
  `create_fn`; `.name` = `originating_source.name` (`torch/_guards.py:320-322`),
  `.source` = `originating_source.guard_source` (`torch/_guards.py:324-326`).
  `create(builder)` calls `create_fn(builder, self)` (`torch/_guards.py:375`).
  `sort_key`/`__lt__` order guards deterministically, dup-input guards last
  (`torch/_guards.py:294-311`). Export-only fields (`code_list`, `obj_weakref`,
  `guard_types`) filled by `set_export_info` (`torch/_guards.py:400`).
- `Source` base (`torch/_guards.py:1424`) + `ChainedSource`
  (`torch/_guards.py:1506`). `Source._name_template`
  (`torch/_guards.py:1447`) is the template both `name`
  (`torch/_guards.py:1461-1462`) and `get_value` are derived from; chained
  sources format `{0}` with the base name (`torch/_guards.py:1526-1528`).
  `get_value` evals the name template against globals/locals to fetch the live
  value (`torch/_guards.py:1464-1482`, chained `ChainedSource.get_value` `:1530-1558`); both take a keyword-only `on_error(source, base_value, error)` callback (#184793), invoked only for the failing source's OWN operation (the base is resolved outside the `try`). `make_guard(fn)`
  builds a Guard, raises for CONSTANT sources (`torch/_guards.py:1484-1487`).
- `GuardsSet` (`torch/_guards.py:660`) - ordered set of guards + `source_to_guards`
  index; `add` also captures debug/user stacks (`torch/_guards.py:694-705`).
- `GuardsContext` (`torch/_guards.py:738`) - lives on `TracingContext.guards_context`
  (`torch/_guards.py:1153`); holds `dynamo_guards: GuardsSet`
  (`torch/_guards.py:740`) and `aotautograd_guards` (`torch/_guards.py:741`;
  DuplicateInputs / StorageOverlap). `skip_guard_install()` context suppresses
  installs (`torch/_guards.py:745`, flag `skip_install` at `:742`).
- `DuplicateInputs`/`StorageOverlap` (`torch/_guards.py:463`,`:490`) - relational
  aot-autograd guards installed separately.
  **11-12 (#185891, `d880a0f53a4`):** `StorageOverlapPartition` (`torch/_guards.py:508`) is a pairwise guard over mutated inputs
  that did NOT share storage on the first call, so a later overlapping-views call recompiles instead of skipping synthetic-base
  handling. `StorageOverlap` is installed for same-storage groups regardless of symbolic shapes. Both are installed before
  `merge_view_inputs` decides on synthetic bases (C++ in `torch/csrc/dynamo/guards.cpp`; dispatch at `guards.py:6872`).
  **11-18 (#205231, `f7ed062b26d`):** the partition admits every sourced tensor input, and a `ConstantSource` root has no binding in
  the frame, so the guard build `eval` raised `NameError`. `add_input_mutation_storage_overlap_partition_guard` now rewrites each
  `ConstantSource` root to a `GlobalSource` of the same name with `Source.clone(_constant_to_global)`
  (`_functorch/_aot_autograd/input_output_analysis.py:437-440`). That is correct for `assume_constant_result`, which installs its tensor as
  a frame global under exactly that name. The constant stays IN the partition, so passing it back as the mutated input recompiles (the
  rejected "skip constants" version silently reused pre-mutation values). Rule: a source handed to guard construction must resolve in
  the frame's `L`/`G`. A backend that registers constants before AOTAutograd must install them as frame globals with a `GlobalSource`;
  otherwise the build now fails with `KeyError: '<name>'` (verified at `08d35fd2ce5`).

Source subclasses (`torch/_dynamo/source.py`) - each carries a `guard_source`,
a `_name_template` (used to build the guard's `name` and to `eval` the value),
and a `reconstruct(codegen)` (used to rebuild the value in output bytecode):
- Roots: `LocalSource` (`torch/_dynamo/source.py:147`, name `L['x']`; **closure
  freevars/cellvars of the traced frame are also `LocalSource`**, so their guard
  name is `L['x']` too and is indistinguishable from a real argument by name
  alone - discriminate with the `is_input` / `is_derefed_cell_contents` fields,
  `torch/_dynamo/source.py:151`,`:160`; measured: freevar ->
  `is_input=False, is_derefed_cell_contents=True`, real arg -> the inverse),
  `GlobalSource` (`torch/_dynamo/source.py:248`, `G['x']`), `ConstantSource`
  (`torch/_dynamo/source.py:1273`, no guards), `ShapeEnvSource`
  (`torch/_dynamo/source.py:1375`), `GlobalStateSource`
  (`torch/_dynamo/source.py:1210`), `TempLocalSource`/`SyntheticLocalSource`
  (cannot be guarded on, `torch/_dynamo/source.py:195`,`:214`).
  `Source.subguards_allowed()` (`torch/_guards.py:1492-1494`) is False only for `SYNTHETIC_LOCAL`. **[11-19] Producers must ask it
  before guarding through a source:** #205173 (`d23ec8b5d10`) added the check at five sites a frame-created `nn.Parameter` reaches
  (`call_type`, the `__class__` getset, tensor `hasattr`, tensor/TF-subclass `call_method`) and builds sourceless when it is False.
  #202891's method-descriptor `BUILTIN_MATCH` had crashed there.
  **[11-19] Global-membership guards (#197056, `ce2db2d3adb`):** `DELETE_GLOBAL` goes through `_delete_global`
  (`symbolic_convert.py:2646`), which installs `DICT_CONTAINS` or `DICT_NOT_CONTAINS` on the globals-dict source according to whether the
  name is in `f_globals` at trace time (`:2649-2656`), so an artifact is not reused after the
  name appears or disappears (side-effects.md replay table).
- Chained: `AttrSource` (`torch/_dynamo/source.py:304`), `GetItemSource`/
  `ListGetItemSource`/`DictGetItemSource`/`DictSubclassGetItemSource`
  (`torch/_dynamo/source.py:780`,`:1040`,`:900`,`:971`), `TypeSource`
  (`torch/_dynamo/source.py:1146`), `TensorPropertySource`
  (SIZE/STRIDE/STORAGE_OFFSET, `torch/_dynamo/source.py:555`), `NNModuleSource` +
  Unspecialized/Builtin/FSDP variants (`torch/_dynamo/source.py:1172-1207`),
  `GradSource` (`torch/_dynamo/source.py:474`), `ConstDictKeySource`
  (`torch/_dynamo/source.py:829`), and many `lambda`-backed accessors.
  `SkipGuardSource` (`torch/_dynamo/source.py:529`) marks a chain whose guards
  are dropped at install time.
- Walk helpers: `is_from_local_source`/`is_from_source`/`get_base` etc.
  (`torch/_dynamo/source.py:1422-1573`, `torch/_guards.py:1520-1524`).

Build/install layer (`torch/_dynamo/guards.py`):
- `install_guard(*guards, skip)` (`:7450`) - the single install entry point; adds
  to `TracingContext.get().guards_context.dynamo_guards`, honoring `skip_install`
  (`:7461`) and dropping `SkipGuardSource` chains (`:7471-7473`).
- `GuardBuilder(GuardBuilderBase)` (`:1581`) - per-compile object that turns
  `Guard`s into C++ guard-manager nodes + leaf guards. Holds
  `scope={"L":locals,"G":globals}` (`:1601`), `_cached_guard_managers` (`:1664`),
  `id_matched_objs`, `no_tensor_aliasing_*` (`:1632-1634`). One
  `GuardBuilder.<TYPE>` method per guard kind (see below).
- `GuardManagerWrapper` (`:436`) - wraps the C++ `RootGuardManager` (`.root`),
  plus `diff_guard_root`, `closure_vars`, `verbose_code_parts`, `id_matched_objs`.
  Stored in the Dynamo cache entry so C++ can call `check_nopybind` directly.
  **Its `check`/`check_verbose` (`:914`, `:882`) are the ONE Python chokepoint
  into the tree** - which is why #197049 put the TorchFunction-TLS restore there.
  **Since #198264 (10-10) they are one-line delegations again**; the restore lives in
  C++ (see the Guard construction section).
  **`populate_code_parts_for_debugging` used to under-report (#186222,
  `25ff0fe541f`, jansel, agent-authored, `Fixes #137388`)**: it walked leaf
  guards under the root and child managers, but **shape guards are installed as
  root EPILOGUE lambda guards and stored separately**, so the printed guard tree
  could show a `LAMBDA_GUARD` that `guard_manager.code_parts` omitted. Now
  collected through a shared helper that also visits root epilogue lambdas.
  Debug-surface only; guard execution is unchanged, and the body says the
  alternative (moving epilogue guard storage) was rejected because it would
  affect guard ORDERING. **Carry the shape, not the fix: two collections walking
  the same conceptual set by different traversals will disagree, and a
  debug-only disagreement is how you find out the traversals were never one
  function.**
  `finalize()` (`:534-539`) builds the diff guard manager unconditionally
  (`prepare_diff_guard_manager` `:541-543` = `collect_diff_guard_sources` +
  `populate_diff_guard_manager`) but runs tag-safe-root analysis **only when
  `config.use_recursive_dict_tags_for_guards` AND the
  `pytorch/compiler:use_recursive_dict_tags_for_guards` justknob are both on**
  (`:535-538`) - so recursive dict-tag matching is a killswitched optimization,
  not a property of every built guard tree.
- `CheckFunctionManager` (`:6076`) - orchestrates the whole build: `build_guards`
  (`:6485`) creates a `GuardBuilder` (`:6516`), iterates sorted guards calling
  `guard.create(builder)` (`:6565`); `compile_check_fn` (`:6568`) installs
  relational/shape/aliasing guards, sets closure vars, and calls
  `guard_manager.finalize()` (`:6767`). Result exposed as `self.guard_manager`
  (a `GuardManagerWrapper`).
- `GuardCheckSpec` (`:1369`) + `GUARD_VALUE_DISPATCH` (`:7479`) - a *parallel*,
  Python-side, mid-trace guard evaluator used only for invoke_subgraph reuse
  (not the runtime path). Every `GuardBuilder.<TYPE>` method must carry a
  `guard_check_spec` (via `@register_guard_check_spec` / `@skip_guard_check_spec`
  / `@unsupported_guard_check_spec`) or **module import raises** - the
  `MISSING_GUARD_SPECS` scan at `:7489-7504` identifies guard methods by
  "uppercase name, callable, second parameter named `guard`" and raises
  `RuntimeError` naming every offender.

## How a guard is created (source -> GuardBuilder -> check fn)

1. During tracing, `VariableBuilder` wraps a sourced value and installs guards
   via `install_guards(GuardBuilder.TYPE_MATCH, ...)`
   (`torch/_dynamo/variables/builder.py:1310-1317`), which is `source.make_guard(fn)`
   for each fn then `install_guard(*tmp, skip=1)`. **Note the decline path:
   `install_guards` catches `NotImplementedError` and returns `None`
   (`torch/_dynamo/variables/builder.py:1314-1315`)** - that is how an unguardable
   source (CONSTANT, Ephemeral, TempLocal) silently produces no guard instead of
   crashing the compile, and it is why "this value has no guard" is not by itself
   evidence of a bug. So a guard is born as `Guard(source, GuardBuilder.<TYPE>)`
   and dropped into the tracing context's `GuardsSet`. `OutputGraph.guards` is
   just that set (`torch/_dynamo/output_graph.py:1763-1764`); ambient guards are
   seeded by `init_ambient_guards` (`torch/_dynamo/output_graph.py:1278-1308`) -
   **SEVEN unconditional (`SHAPE_ENV` :1281, `DETERMINISTIC_ALGORITHMS` :1283-1285,
   `GRAD_MODE` :1287, `DEFAULT_DEVICE` :1289, `FX_ANNOTATION` :1291, `GLOBAL_STATE` :1293,
   `TORCH_FUNCTION_STATE` :1294-1296) and TWO CONDITIONAL** (verified 11-19 at `08d35fd2ce5`; `DUAL_LEVEL` is NOT
   ambient, see below):
   `FUNCTORCH_STACK_MATCH` only when `peek_interpreter_stack()` is non-None
   (`:1298-1302`) and `AUTOGRAD_SAVED_TENSORS_HOOKS` only outside a
   compiled-autograd region (`:1303-1308`). [10-09, #198959: `FX_ANNOTATION` (`guards.py:3974`) is a
   root LAMBDA guard `torch.fx.traceback._get_current_annotation() == <annotation at frame entry>`
   (`OutputGraph.fx_annotation`, `output_graph.py:499`, captured at `:767`). If `==` raises (e.g. tensor-valued
   annotation values), the lambda guard counts it as a FAILURE, so the frame recompiles instead of erroring. It is
   the last `OutputGraphGuardsState` field (`output_graph.py:499`). For precompile policy it is in
   `_UNMODELLED_GUARD_TYPES` (`precompile_package.py:1418`, entry `:1475`): never dropped, never compared.
   Frames entered with no annotation guard on `None` and keep reusing their graphs.]
   **`AUTOGRAD_SAVED_TENSORS_HOOKS` (`guards.py:3064`) has TWO arms, and they are different kinds of leaf.**
   The LIVE arm is a C++ `LeafGuard` (#198673, relanded as `92ac63cc9c3` after the 10-08 revert `3ef21136da7`;
   class `torch/csrc/dynamo/guards.cpp:2940`, installed via `root.add_autograd_saved_tensors_hooks_guard` at
   `guards.py:3098`). At construction it snapshots the raw `PyObject*` pair of the top pack/unpack hooks
   (`SavedTensorDefaultHooks::get_hooks(true)`, the same `ignore_is_tracing=True` read as
   `top_saved_tensors_hooks`), or an empty pair unless BOTH are `torch.fx.GraphModule` subclasses
   (`get_guard_hooks_ids`, `guards.cpp:2965`), and compares pointers on every check. It holds NO reference, so it
   has the same ABA exposure as the old Python `tuple(map(id, hooks))` lambda: a freed hook whose address is reused
   by a new GraphModule passes. [FIXED 2026-10-27 by #202143 (`a9261ad3095`): the Python side now registers both hooks
   via `self.id_ref(...)` (`:3086-3087`), the same weakref invalidation `ID_MATCH` uses, so freeing either hook
   invalidates the cache entry. The C++ leaf still compares raw pointers; invalidation, not the leaf, closes the ABA.] The Python side still renders `... ids == (id, id)` as the code part. The
   DESERIALIZED arm is a Python lambda comparing a content fingerprint (#198786; see Serialization).
   `precompile_package._value_fingerprint` special-cases that id-bearing code part (`precompile_package.py:1532`). Do not describe the ambient set as
   uniformly always-on.
2. At compile end, `convert_frame` constructs a `CheckFunctionManager`
   (`torch/_dynamo/convert_frame.py:1079`,`:1273`) passing `output_graph`.
3. `CheckFunctionManager.__init__` sorts guards by `Guard.sort_key` (`:6155`),
   optionally filters them (`guard_filter_fn`). Under `caching_precompile` the filter is
   wrapped (`:6121-6153`) to drop ID_MATCH/WEAKREF_ALIVE/DICT_VERSION and anything
   deriving ID_MATCH or DICT_VERSION, **except direct TYPE_MATCH/BUILTIN_MATCH** (`:6132-6135`, #199881)
   **[11-13] and except `CLOSURE_MATCH`, kept whenever the caller's filter kept it (`:6129-6131`, #204502).** The
   wrapper runs before the LIVE guard manager is built, so dropping `CLOSURE_MATCH` was a live in-process stale-graph
   bug (#204158: rebinding a module-global function reused the old graph), not only a serialization gap.
   Then `build_guards` runs each `guard.create(builder)` under `DisableTorchFunction()` (`:6161`).
   **Step 3 runs MORE THAN ONCE per compile, over the SAME `Guard` objects.**
   Known extra builds: `CheckFunctionManager` performs a throwaway
   `save_guards=False` build purely to feed `guard_filter_fn`, and the
   AOT/precompile flow builds runtime guards before the save build. **Since #198810 there is a
   third, and the save build no longer reuses all the same objects.** When `save_guards` and any
   guard's type is in `_PORTABLE_FUNCTION_GUARD_TYPES = ("CLOSURE_MATCH", "ID_MATCH")` (`:5921`; `ID_MATCH`
   added by #198781, so nearly every save build now takes this path), the list is passed through
   `to_portable_function_guard` (`:6187-6204`). If no filter build ran, that first does a zero-guard `build_guards([])` only to
   get a builder that can read the scope. Each rewritten guard is a NEW `Guard`, made by
   `dataclasses.replace`, which clears `guard_types`/`code_list`/`obj_weakref`/
   `guarded_class_weakref`/`_hash` (`:5943-5960`). **So per-build fields are now reset in TWO
   places**, this `replace` and the loop below. Because
   `Guard.guard_types` / `code_list` are per-BUILD export info stored on the
   shared object, they accumulated across builds until #191428 made
   `build_guards` reset both at the top of every guard's turn in the loop
   (`:6543-6552`, comment at `:6544-6550`). Consequences: (a) a builder may see a
   `Guard` that a previous build already annotated; (b) `serialize_guards`
   (`:6333`) reads exactly those fields to detect unserializable guards, so stale
   entries from a non-save build made it reject serializable guard sets; (c) any
   NEW per-build field added to `Guard` must be added to that reset, **and to
   `to_portable_function_guard`'s `replace` (`:5951-5959`)**, or it becomes a cross-build leak.
   **`save_guards` is also the only signal distinguishing save from load.**
   Loading an artifact rebuilds guards with `save_guards=False`, i.e. it is
   indistinguishable from an ordinary fresh build - so a builder that takes a
   different path when saving must PERSIST that choice on the `Guard`. The
   worked example is `SUPPORTED_NODES` (the pytree registry dict): it normally
   guards via `DICT_VERSION` (PEP 509 dict version tag, O(1)), which cannot be
   serialized, so the save build falls back to `SEQUENCE_LENGTH` + keys-match
   and sets `guard._force_dict_keys_match = True` (`torch/_guards.py:287`, set
   and consulted inside `DICT_KEYS_MATCH` at `:3893-3894`); without that flag the
   load-side rebuild would re-promote to `DICT_VERSION` and diverge from the
   saved artifact. Before #191428 this made `aot_compile` raise for every
   `torch.func` (`vmap`/`grad`/`jvp`) user, since those touch the pytree registry.
   The #198810 rewrite follows the same rule. The by-value form is stored in the rewritten
   guard's `create_fn` as `functools.partial(FUNCTION_CODE_MATCH | NATIVE_METHOD_MATCH, expected=...)`
   (`:5953`). It is not re-derived at load (see Serialization). A third instance, applied in
   `serialize_guards` rather than to the build list: `portable_create_fn` (`:6429-6438`) rewrites each
   `AUTOGRAD_SAVED_TENSORS_HOOKS` into `functools.partial(..., hooks_fingerprint=<builder.saved_tensors_hooks_fingerprint>)`,
   asserting the save build actually computed one (`_LIVE_SAVED_TENSORS_HOOKS` sentinel, `:1077`, default at `:1643`).
4. Each `guard.create` dispatches to the `GuardBuilder.<TYPE>` method named by
   `create_fn`. The method: (a) fetches the live value via `self.get(guard)`
   (`:2521`; `get` -> `source.get_value`), (b) resolves the C++ node for the
   source via `get_guard_manager(guard)` (`:2479-2480`) ->
   `get_guard_manager_from_source` (`:1964`), (c) calls `add_<X>_guard(...)` on
   that node with a captured constant (id, type-id, size/stride, etc.) and
   verbose code parts. Example: `TYPE_MATCH` (`:2676`) reads `type(value)`,
   `id_ref`s it, and calls `add_type_match_guard(obj_id, ...)` (`:2691`).
   `ID_MATCH` (`:2948`), `EQUALS_MATCH` (`:3245`), `TENSOR_MATCH` (`:4285`),
   `SHAPE_ENV` (`:4013`) follow the same shape.
5. `get_guard_manager_from_source` (`:1964`) is the source->accessor translator:
   a big `istype(source, ...)` dispatch that, for a `ChainedSource`, first
   recurses on `source.base` to get the parent node then attaches the right
   accessor: `LocalSource`->`framelocals_manager` (`:2008-2015`),
   `GlobalSource`->global dict `dict_getitem_manager` (`:2016-2025`),
   `AttrSource`->`getattr_manager` (`:2137`) or the `getattr_on_nn_module` fast
   path via `__dict__`/`_parameters`/`_buffers`/`_modules` (`:2124-2135`, method
   at `:1762`), `DictGetItemSource`/`DictSubclassGetItemSource`->
   `dict_getitem_manager`/DictGuardManager (`:2143-2175`),
   `TensorPropertySource`->`tensor_property_*_manager` (`:2176-2185`), etc. Nodes
   are memoized in `_cached_guard_managers` keyed by `source.name`
   (`:1970-1971`, stored `:2476`). Unknown source -> `raise AssertionError(f"missing
   guard manager builder {source} - {source.name}")` (`:2471-2474`).
   **[10-26, #196902]** `MappingProxyMappingSource` (the mapping behind a `types.MappingProxyType`, or the owner dict
   of a `dict_keys`; class at `torch/_dynamo/source.py:401`) maps to a PYTHON `lambda_manager` running
   `_mapping_proxy_mapping` = `gc.get_referents(value)[0]` (`torch/_dynamo/guards.py:361-363`, branch
   `torch/_dynamo/guards.py:2319-2328`; in-tree TODO: a C++ accessor). So every guard under a sourced class
   `__dict__` proxy or a `dict_keys` input pays one Python call per evaluation.
6. `compile_check_fn` (`:6568`) then adds cross-cutting guards not tied to one
   source: no-tensor-aliasing (`:6652`), object aliasing / `DuplicateInputs` /
   `StorageOverlap` from `aotautograd_guards` (`:6687`,`:6698`), and appends
   shape-env code (`:6741-6745`). It wires `closure_vars` (`___check_global_state`,
   `___check_tensors`, SYMPY interp, `:6758-6779`) and calls
   `self.guard_manager.finalize()` (`:6767`).

## Guard evaluation + the C++ manager

- The compiled artifact is `GuardedCode(out_code, check_fn.guard_manager, ...)`
  (`torch/_dynamo/convert_frame.py:2019`); the `GuardManagerWrapper` is stored on
  the `CacheEntry`, which caches raw C++ pointers `root_mgr` /
  `diff_guard_root_mgr` via `convert_to_root_guard_manager`
  (`torch/csrc/dynamo/cache_entry.cpp:19-23`, a member-initializer list; since #201685 the entry also carries a never-reused `serial`, `:25`, that lookups use to re-find it; `torch/csrc/dynamo/guards.cpp:8111`).
- **A cache hit OWNS what it returns** (#200447, alexmalyshev, landed 10-13, C++ only). Lookups and
  `record_compile_result` fill a `CacheLookupResult` (`torch/csrc/dynamo/extra_state.h:177`). It holds a
  strong reference to the code object and a copy of the trace annotation; it is used in
  `eval_frame_cpp.cpp:434`. Before this, the eval frame got a borrowed code pointer and a `const char*`
  into the entry. Any Python that ran before `eval_custom` (e.g. `guard_complete_hook`), or another
  thread, could `reset()` the cache and free both. The cost is about +170-300 instructions per hit on GIL
  builds, mostly the annotation string allocation. `CacheEntry_get_code`/`_get_trace_annotation` are
  gone. Follow-ups: #200780 LANDED 10-20 (the Python-facing entry getters return owning copies,
  `torch/csrc/dynamo/extra_state.cpp:584`/`:608`/`:681`; identity `__eq__`/`__hash__` in `torch/csrc/dynamo/init.cpp:498-499`) and a TENTATIVE
  "guards run on a snapshot of the entry list" change.
- **The ExtraState API is keyed on the code object** (#200284, 10-09, groundwork for the above). Guard eval
  runs inside `lookup(code, f_locals, backend, ...)` (`torch/csrc/dynamo/extra_state.h:223`), and the
  skip-guard-eval fast path is `try_lookup_without_guard_eval` (`:213`). Both now take the `PyCodeObject*`
  and look up the state themselves, so a code object with no state is a miss. `record_compile_result`
  (`:238`) re-reads the slot after the Dynamo callback, which may have reset the cache.
- C++ tree (`torch/csrc/dynamo/guards.cpp`): `GuardManager`
  (`torch/csrc/dynamo/guards.cpp:3880`) = one tree node = a set of `LeafGuard`s +
  child `GuardAccessor`s (`torch/csrc/dynamo/guards.cpp:3759`).
  `RootGuardManager` (`torch/csrc/dynamo/guards.cpp:4841`) is the entry;
  `DictGuardManager` (`torch/csrc/dynamo/guards.cpp:5212`) additionally guards
  key order/count. `run_root_guard_manager(root, f_locals)`
  (`torch/csrc/dynamo/guards.cpp:8120`) is what the PEP 523 hook calls per frame.
  Every leaf implements `check_nopybind(PyObject*)` (fast, no pybind11) and
  `check_verbose_nopybind` (for failure messages)
  (`torch/csrc/dynamo/guards.cpp:1979-2019`; note `check_nopybind` has a second
  `FrameLocalsMapping*` overload at `:2019`).
- `LeafGuard` subclasses do the actual comparisons in C++: TYPE_MATCH
  (Py_TYPE ptr id), ID_MATCH, EQUALS_MATCH, TENSOR_MATCH (dtype/device/
  shape/stride/dispatch keys), DICT_VERSION, GLOBAL_STATE (grad/autocast/...),
  AUTOGRAD_SAVED_TENSORS_HOOKS (live arm only, raw hook-pointer pair; see step 1),
  installed by the `add_*_guard` calls in the GuardBuilder methods above.
  **[10-23] GLOBAL_STATE's autocast arm is a TLS-mask compare (#200299, landed 10-22; standing as of 10-26).**
  `GlobalStateGuard::check` (`torch/csrc/dynamo/guards.cpp:791`) calls `AutocastState::matches_current()` (`:691`)
  instead of building a fresh `AutocastState` and comparing. The live state stores
  `disabled_keys = tls excluded & autocast_dispatch_keyset` (`:685`). The check compares that mask once, then reads
  dtypes only for enabled devices. The JSON-load path rebuilds `disabled_keys` from the per-device `enabled` flags
  (`:739`). That is equivalent ONLY while `_AUTOCAST_SUPPORTED_DEVICES` (`aten/src/ATen/autocast_mode.h:129`, 10
  devices) maps one-to-one onto `autocast_dispatch_keyset` (`c10/core/DispatchKeySet.h:659`, 10 keys); verified
  10-23. If an autocast key is added with no device entry, the live guard silently gets stricter, and a
  DESERIALIZED guard never matches, because its rebuilt mask lacks the key that the default TLS excludes.
  **[11-13] `DUAL_LEVEL` (`:3026`, C++ `add_dual_level_match_guard`) checks `forward_ad._current_level == <traced level>`.** Its producers are
  the `dual_level` context manager (`variables/ctx_manager.py:484`), and since #193277 the custom-`jvp` path (`variables/misc.py:968`). Under a
  live dual level, a custom `autograd.Function` `jvp` graph-breaks; when that break is declined, the level is guarded so a later call at a
  different level recompiles. Forward grad mode itself is deliberately unguarded.
  **[11-13] `ORDERED_DICT_ORDER_MATCH` (`:3864`, C++ leaf `guards.cpp:2150`; #203342) snapshots `_ordered_dict_order(value)`
  (`:1571`): the storage positions of an `OrderedDict`'s entries in LINKED order (`enumerate_items_with_dict_position`).** It has a
  `register_guard_check_spec` and is in precompile's guard-type list (`precompile_package.py:1404`). Tag safety: a node carrying it is
  dict-tag safe only for an exact `collections.OrderedDict` (`:620-627`), because subclass changes do not bump dict version tags. The pickler
  keeps native storage order for native-constructor subclasses (`:5372`), because ordinary pickling normalizes storage to linked order and
  would invalidate the guard on load. **[11-16] Producers (both LANDED):** `OrderedDictVariable.install_dict_order_guard` (`variables/dicts.py:1032`, #200601, 11-14) when an
  order-observing op runs on a sourced, non-constant OrderedDict; and the builder (`variables/builder.py:1007`, #204052, 11-16) at wrap time
  for an exact/subclass OrderedDict input whose keys are not "safe" (`_safe_ordered_dict_key`, `:958`: builtin scalars/str/bytes/types/dtype/
  device, tensors, tuples/frozensets of those, or classes with `object.__hash__`/`__eq__`). A REORDERED input with unsafe keys is not guarded;
  it skips the frame before any key is hashed (`:999`), because rebuilding storage order would re-run user hash/eq callbacks.
  Not every guard type is a C++ leaf: `FUNCTION_CODE_MATCH`, `NATIVE_METHOD_MATCH`, `ORDERED_DICT_KEYS_MATCH`,
  `FX_ANNOTATION` and the deserialized `AUTOGRAD_SAVED_TENSORS_HOOKS` are Python lambdas called from the tree.
  **`ORDERED_DICT_KEYS_MATCH` (`:3837`, #178500)** is installed only by the `torch.autograd.grad` handler on a
  SOURCED `OrderedDictVariable` `inputs` (`torch/_dynamo/variables/torch.py:3724-3729`). It is a root Python
  lambda leaf (`add_python_lambda_leaf_guard_to_root`) checking `OrderedDict.__len__` and that the key objects,
  in `OrderedDict.keys` order, have the recorded `id()`s; it has a `register_guard_check_spec`. Key IDENTITY,
  not equality: an equal but distinct key string fails it. `id_ref` cannot weakref a `str`, so string keys get
  no invalidation finalizer and are not held, so a freed key's id can be reused (ABA). It is listed as
  shape-bearing in precompile (`precompile_package.py:1403`). UNVERIFIED: after deserialization the ids come
  from the unpickled dict's keys, which are new objects, so it is unclear a loaded one can ever pass on
  non-interned keys; not traced.
  **TENSOR_MATCH masks the `Fake` dispatch key** (#197175, CPP FakeTensor): `TensorCheck` builds and checks
  `dispatch_key_` through `LocalState::apply_for_tensor` (`torch/csrc/dynamo/guards.cpp:225`,`:249`,`:301`,
  `:337`). That function subtracts `Fake` when no override is set and Python keys are masked
  (`torch/csrc/dynamo/guards.h:58-64`), so a guard built from a C++ fake matches the real tensor. [10-28, #200127: the
  recorded real-tensor keys on a Python fake are now read via `maybe_get_fake_dispatch_keys` (`torch/_subclasses/fake_tensor.py:545`)
  at `TENSOR_MATCH` (`guards.py:4299`) and in the guards-state pickler (`guards.py:5440`); behavior unchanged, a seam for C++ fakes.
  11-09, #203091 (`a7ecd64df0a`): the seam is filled - a C++ fake records the real keys on its ExtraMeta and the helper returns
  `torch._C._get_fake_dispatch_keys(x)` (`torch/_subclasses/fake_tensor.py:549-550`, in `maybe_get_fake_dispatch_keys` `:545`). Shallow copies (detach) keep them; views (incl. alias) and
  `fake.data = other` do not, so a guard built from a C++-fake VIEW falls back to the fake's own (Fake-masked) keys.]
  **`FAKE_TENSOR_MATCH` (#200144, re-verified 11-04 at `97c8ba8075e`):** because `TENSOR_MATCH` masks `Fake`, it cannot tell a C++ fake
  from a real tensor. So the `torch._C._is_fake_tensor` handler (`torch/_dynamo/variables/torch.py:1924-1941`) folds the call on a SOURCED
  tensor and installs `FAKE_TENSOR_MATCH(expected=...)` (`guards.py:2904`; C++ leaf `torch/csrc/dynamo/guards.cpp:2350`, binding `:8745`).
  `expected` is bound at build time, not read from the value, so a guard rebuilt from saved state keeps it. A sourceless tensor folds to
  False. It is in `_SHAPE_BEARING_GUARD_TYPES` (`precompile_package.py:1393`). The guards-state pickler records a fake PARAMETER's type as
  `torch.nn.Parameter`: a Python fake without `pytype` (#202287), or a C++ fake whose own type is plain `Tensor` (#200129) (`guards.py:5448-5458`).
  Live-fake guards (`TENSOR_MATCH`, `TYPE_MATCH`) must not use that fallback.
  **[11-19] #205344 (`b9f88a0470e`) + #205368 (`d88a060a814`):** a recorded pytype now WINS over that fallback for both kinds. The
  reducer ends with `pytype = maybe_get_fake_pytype(obj) or pytype` (`:5458`), so a native fake's subclass/Parameter type serializes, and
  `_fake_pytype` joins `_FAKE_TENSOR_OWNED_ATTRIBUTES` (`:4751`). On load, `_unpickle_tensor` (`:4933`) builds a throwaway Python
  `FakeTensorMode()` regardless of which mode traced the graph, because only the Python converter's `from_meta_and_device` carries a pytype.
  It converts through that mode's own `fake_tensor_converter` (`:4942`); the pickler no longer keeps a private mode/converter pair. It then
  re-attaches the fake constant with `object.__setattr__(ret, "constant", maybe_get_fake_constant(ret))` (`:4950`), because guard replay
  reads it after the user's attribute is dropped. Rule: 15-conventions "Fake tensors".
  Explicit `DispatchKeySet` values still use plain `apply()`. On the Python side (#200136), `_try_is_cow_tensor`
  returns "unsupported" for fakes as well as Python-key tensors (`:293-299`), so `COW_TENSOR_MATCH`
  (`:2879`) never asks a fake for COW status.
  **NEW (#192604, `a61d5e97fad`, ezyang):
  `EQUALS_MATCH` on a float or complex now compares BIT PATTERNS after the type
  check, not `PyObject_RichCompareBool`** - `-0.0 == 0.0` is True in Python, so a
  frame specialized on `0.0` passed its guard when called with `-0.0` and reused
  a graph with `0.0` baked in (wrong `copysign`/`atan2`/`1/x`/`torch.full`). Plain
  NaN floats take `FLOAT_IS_NAN` and never reach `EQUALS_MATCH`. `COMPLEX_IS_NAN`
  likewise now stores the guarded value and requires each component to be NaN in
  both or bitwise-equal, instead of asking only "is any component NaN". See
  10-invariants.md (Guards).
- Same-frame sanity: right after building, `CheckFunctionManager` runs
  `self.guard_manager.check(output_graph.local_scope)` and raises if it returns
  False - a guard failing on the frame that created it is a Dynamo bug
  (`:6246-6256`). It also measures guard eval latency (`profile_guard_manager`,
  `:6269`). Skipped for export / non-strict tracing (unbacked sizes can't be
  evaluated eagerly).
- Optimizations (see also `torch/_dynamo/CLAUDE.md` C++ section): recursive
  dict-tag matching via tag-safe roots (`find_tag_safe_roots`, `:545`),
  `diff_guard_manager` (a reduced tree of only the guards likely to change -
  TENSOR_MATCH sources + previously-failed nodes, `collect_diff_guard_sources`,
  `:482`) used to quickly discriminate cache lines.
- Recompilation reasons: on cache miss `get_and_maybe_log_recompilation_reasons`
  (`:7276`) runs each existing cache entry's `guard_manager.check_verbose`
  (`:7157`) to produce the human-readable "guard failed" strings surfaced by
  `TORCH_LOGS=recompiles`. [10-30] Guard builders attach a plain-language reason through
  `get_verbose_code_parts(..., recompile_hint=...)` (`:1115`; 8 call sites at HEAD, recent ones
  `TUPLE_ITERATOR_LEN` `:3648` #201573 and `TENSOR_SUBCLASS_METADATA_MATCH` `:3141` #201776). New guards should
  pass one. Called from `torch/_dynamo/convert_frame.py:2066` and
  `torch/_dynamo/eval_frame.py:341-357`. That second site is now `_FailOnRecompileCallback.__call__`
  (class `eval_frame.py:302`). It is shared with `_RefuseRecompileCallback` (`:377`, #198557), which an
  installed precompile artifact uses to raise `_RecompileRefusedError` instead of compiling under any
  compiling stance (`_callback_from_stance`, `:410-417`).
  **A `disable(recursive=False)` frame's miss is not a recompile** (#198787): such a frame is skipped, never
  compiled, so it misses on every call. `_FailOnRecompileCallback.__call__` now returns
  `convert_frame.nonrecursive_disable_skip(sys._getframe(1))` (`eval_frame.py:333`; helper
  `torch/_dynamo/convert_frame.py:408`, `apply_to_code=False`, shared with `ConvertFrameAssert`'s own skip at
  `:751`) before computing reasons. It inspects exactly the one caller frame (the wrapper's code object), so
  callees still go through the callback and a real recompile in them is still refused, under both
  `fail_on_recompile` and an installed precompile artifact.

## Data flow (connections)

- variables/: `VariableBuilder.install_guards`
  (`torch/_dynamo/variables/builder.py:1310`) is the main producer of guards; each
  `VariableTracker` carries a `.source` whose `make_guard` yields the Guard.
  Sourceless VTs (created during tracing) get no guards. `LazyVariableTracker`
  defers building (and thus guard installation) until first use.
- source.py <-> guards.py: `Source._name_template`/`get_value` is how
  GuardBuilder reads the live value; `Source.reconstruct` is the *codegen* twin
  used by `PyCodegen` to rebuild graph inputs (same source object, two uses).
  `get_guard_manager_from_source` is the source->C++-accessor map.
- output-graph: owns the guard set (`torch/_dynamo/output_graph.py:1763`), seeds
  ambient guards (`torch/_dynamo/output_graph.py:1278-1308`), tracks
  `guard_on_key_order` sources (`torch/_dynamo/output_graph.py:476`) that force
  `DictGuardManager`s, exposes `input_source_to_sizes_strides`
  (`torch/_dynamo/output_graph.py:478`) consumed by `TENSOR_MATCH` (`:4389`) and
  `tracked_fakes` consumed by `SHAPE_ENV` (`:4039`). `dump_guards_state`
  (`torch/_dynamo/output_graph.py:515`) / `OutputGraphGuardsState`
  (`torch/_dynamo/output_graph.py:463`) support serialization/precompile - note
  `OutputGraphGuardsState` has its OWN `guards` property
  (`torch/_dynamo/output_graph.py:508`) distinct from `OutputGraph.guards`, so
  check the enclosing class when citing `def guards`.
- recompilation: guard failure is the trigger. `CacheEntry` LRU list per code
  object; each holds one guard manager. `id_matched_objs` +
  `weakref.finalize` -> `CheckFunctionManager.invalidate` (`:6790`, `id_ref`
  `:6802`) tears down a cache line when an ID_MATCH'd object dies.
  That finalizer can fire DURING guard eval of the same entry (lambda guards run
  Python); since #199820 `lookup_in_list` keeps the guard manager alive and rescans
  if the entry was invalidated mid-check. **[11-19] Since #201685 (`7c526b51214`) `lookup_in_list` is gone:** `snapshot_cache`
  (`torch/csrc/dynamo/extra_state.cpp:385`) copies candidates under `CodeLock`, each holding its guard manager. `lookup` runs guards
  with the lock released (`:466-498`) and `commit_hit` (`:219`) re-takes the lock and re-finds the entry by `serial`, returning false
  if it was invalidated meanwhile (rule in 10-invariants Recompilation; recompilation.md "Runtime flow").
  cache_size / recompile-limit policy lives in `cache_size.py` (out of scope).
- aot_autograd: contributes `DuplicateInputs`/`StorageOverlap` relational
  guards via `aotautograd_guards`, installed in `compile_check_fn` (`:6687`).

## Invariants / footguns

- **[11-13] A `HASATTR` producer must not build the guard when only a user `__getattr__` resolved the name.** The guard check
  calls real `hasattr()`, so it would re-run that `__getattr__` (which may mutate the object: "Guard failed on the same frame it
  was created"). `generic_hasattr_str` (`variables/object_protocol.py`, #197322 reland) skips it and relies on the traced
  `__getattr__`'s own guards. Rule and history: 10-invariants Guards, same-frame fingerprint.

- **NaN dict keys need `ID_MATCH`, not `CONSTANT_MATCH`** (#200557, `1f03f925095`, 2026-10-28). `CONSTANT_MATCH` compares by
  `==`-ish value and accepts a DIFFERENT NaN object, but dict lookup on a NaN key succeeds only by identity (`nan != nan`),
  nested tuple/frozenset keys included. `_guard_nan_key` (`torch/_dynamo/variables/dicts.py:124`, helper `_contains_nan` `:118`) installs
  `ID_MATCH` on a sourced key that holds a NaN, called from `_lookup_key` (`torch/_dynamo/variables/dicts.py:577`). General rule: when the traced
  operation's semantics depend on identity, an equality guard is unsound for values whose equality is not reflexive.
- **REVERTED, not in main: 0/1-refined unbacked size wildcards** (#202008, landed `6e804dfe632` 2026-10-28 and reverted
  `25298e67e35` the same day). While it was in, `convert_sizes_to_concrete_values` emitted `None` (a wildcard) for a
  tensor-size dim whose placeholder is a lone unbacked symbol refined to 0 or 1, at both live `TENSOR_MATCH` construction
  and serialized guards, and `ShapeGuard` lost `size_oblivious`. Neither exists at HEAD. Any such change
  must keep live and serialized guards on the same converter, so live and reloaded acceptance match.
- **[10-30, #202374] A sourced dict guards its keys when it is materialized as a constant.**
  `ConstDictVariable.as_python_constant()` calls `install_dict_keys_match_guard()` (`DICT_KEYS_MATCH` when sourced,
  `torch/_dynamo/variables/dicts.py:261-267`, helper `:512-514`). The keys guard used to come only from the
  consumer: `generic_jump` special-cased a sourced `ConstDictVariable` with `SEQUENCE_LENGTH`, and `not d`/`bool(d)`
  folded with no guard (#200924). The special case is deleted, so any fold that bakes a dict's keys in is guarded
  at the fold.
- Every tracing assumption on a sourced value must have a guard, else the cache
  is unsound. Enforced at production: guards are created only via
  `Source.make_guard` and reach the runtime tree only through `install_guard`
  (`:7450`) -> `GuardsContext.dynamo_guards` (`torch/_guards.py:740`) ->
  `CheckFunctionManager.build_guards` calling `guard.create` (`:6565`).
  `VariableBuilder.install_guards`
  (`torch/_dynamo/variables/builder.py:1310`) is the main install site during
  tracing - **and it swallows `NotImplementedError` and returns `None`
  (`torch/_dynamo/variables/builder.py:1314-1315`)**, so an unguardable source
  produces no guard and no diagnostic. That is deliberate (see the CONSTANT /
  Ephemeral bullet), but it means a bug that makes a source look unguardable
  degrades to silent unsoundness rather than a crash.
- Same-frame check MUST pass: `guard_manager.check(output_graph.local_scope)` is
  checked immediately after build; failure raises "Guard failed on the same frame
  it was created" with the guard-fail reason appended (`:6246-6256`). This is the
  concrete internal enforcement that the just-built guards actually accept the
  inputs they were derived from.
- **A value Python resolves through a FALLBACK is valid only while the higher-priority lookup still
  misses** (#199212, aperson30, landed 10-12). `module.name` reads the instance `__dict__` before
  `nn.Module.__getattr__` (which reads `_parameters`/`_buffers`/`_modules`). Dynamo guarded the
  registry entry but not that `name` stays absent from `__dict__`, so an `object.__setattr__` write left
  the graph stale with no recompile. The fix is `install_not_in_instance_dict_guard(source, name)`
  (`guards.py:7436`, a `NOT_PRESENT_IN_GENERIC_DICT` guard). It is installed at three sites:
  - `NNModuleVariable` when a successful `__getattr__` fallback answers (`variables/nn_module.py:523`);
  - `NNModuleVariable` when the name is found in a registry and not in `base_dict` (`:534`);
  - `UserDefinedObjectVariable` step 6, the `__getattr__` fallback, for unspecialized modules only and
    only if the LIVE `__dict__` lacks the name (`variables/user_defined.py:4134`). A pending traced
    `del` can reach that point with the name still live, and the guard would then fail on the same frame.

  It is a per-name absence guard, not a guard on the key set, so unrelated attribute writes do not
  recompile. Stated gaps, unchanged: a class attribute shadowed by an instance write; specialized-module
  `children()`/`modules()` iteration; non-`nn.Module` classes with a Python `__getattr__`.
- CONSTANT / TempLocal / Synthetic / Ephemeral sources cannot be guarded on:
  `make_guard` raises for CONSTANT (`torch/_guards.py:1485`) and Ephemeral
  (`torch/_dynamo/source.py:521`); `TempLocalSource._name_template` raises
  (`torch/_dynamo/source.py:207`).
- Guards are built under `DisableTorchFunction()` so mutable torch-function
  modes are not triggered during construction (`:6161`); the context is
  exited before the GlobalStateGuard sanity check.
- **NEW 2026-09-20 (#197049, `d99620074e8`, landed 09-16): the CHECK path
  disables TorchFunction too, and until this PR a C++ THROW out of the tree
  left the calling thread `ALL_DISABLED` for good.**
  [This paragraph describes the code BEFORE #198264; see the UPDATE below.]
  `RootGuardManager::check_nopybind_template` (`torch/csrc/dynamo/guards.cpp:4883-4936`)
  calls `set_disabled_state(ALL_DISABLED)` for the duration of the accessors and
  restores it **on every exit that RETURNS** - leaf failure, accessor failure,
  epilogue, success - but the restore is **not RAII**, so a throw returns through
  none of them. `check_verbose_nopybind` (`guards.cpp:4947-5010`) has the same
  shape. A `TENSOR_MATCH` on a strided nested tensor is a real tree that throws:
  reading its strides fires a `TORCH_CHECK`, pybind turns it into a
  `RuntimeError`, and afterwards **a `__torch_function__` subclass on that thread
  silently stops dispatching** - reachable from public callers
  (`AOTCompiledModel.__call__`, `torch.compiler.load_compiled_function`).
  Repaired at the one Python chokepoint: `GuardManagerWrapper.check` /
  `check_verbose` (then `:786`/`:795`; since #198264 they are one-line delegations at `:914`/`:917`, class
  at `:436`) read
  `torch._C._get_torch_function_state()` and restore it in an
  `except BaseException` that re-raises. Cost is one TLS read per evaluation
  (~0.18us). **Three things to carry.** (a) This is the TLS sibling of the
  `relational residue` finding already in 10-invariants.md (Guards): *a guard
  tree is stateful across evaluations once something has thrown through it* - the
  residue is sometimes inside the tree (a `NO_TENSOR_ALIASING` set) and sometimes
  outside it (this). (b) **The underlying `guards.cpp` non-RAII exit is STILL
  THERE**; the Python handler is a deliberate stopgap, written so that a future
  `torch/csrc` scope guard makes it dead code **without requiring it to be
  undone** - a fix-the-symptom-at-the-chokepoint choice made explicitly rather
  than by default. (c) A "restore on every return path" idiom in C++ is a latent
  version of this bug wherever the body can throw; the existence of four correct
  returning exits is what made it look safe.
  **UPDATE 2026-10-10 (#198264, `41b61b9c669`, bobrenjc93): (b) is DONE.** Both root
  check paths declare `auto restore_torch_function = c10::make_scope_exit([old_state]
  {...})` immediately after `set_disabled_state(ALL_DISABLED)`
  (`torch/csrc/dynamo/guards.cpp:4917`, `:4982`); the explicit restores on the returning
  exits are gone and the Python wrapper is back to `return self.root.check(x)`. The
  stopgap was NOT free after all: `_get_torch_function_state()` returns a pybind
  `py::enum_`, so each eval allocated a Python enum instance (~2,700 instructions,
  +4.8% `nn_module_guard_eval`; the "~0.18us TLS read" estimate measured the TLS, not
  the binding). **Lesson: a "cheap" Python-side TLS read through pybind costs whatever
  the RETURN TYPE's conversion costs.** The scope-exit destructor is one store to a C++
  `thread_local`, needs no GIL and cannot throw. The mutex `lock_guard` is declared
  earlier, so it still releases last. The sibling non-RAII
  `_reset_relational_guard_state()` exits are #198269 (open). `release/2.15` still has
  the Python wrapper.
- **NEW 2026-09-24 (#196150, aorenste): a `TENSOR_MATCH`'s device index can be
  guarded RELATIVELY ("the current accelerator") rather than exactly, and the
  design rule behind it is the reusable part - split a portability decision into
  a DERIVED half and a RECORDED half by asking which half a reload could
  re-derive without reading the saving rank.** Under `compile_on_one_rank` every
  accelerator tensor is on the current device, so an exact index pins the
  artifact to one rank and turns cross-rank reuse into a recompile.
  `_guard_device_index_is_current` (`:1182`, called from `TENSOR_MATCH` at `:4394`) returns true only when
  `compile_on_one_rank` AND the tensor is on an accelerator; CPU is left alone
  (already portable, and its index is not a rank identity).
  - **Which tensors qualify is DERIVED** - it turns only on the device *type*,
    the same answer on every rank, so a guard rebuilt from state loaded elsewhere
    reaches it without consulting the saving rank, whose device is precisely what
    a reload must not read.
  - **Whether the relaxation applies at all is RECORDED**, as
    `output_graph.compile_on_one_rank` on the saved graph state, because that half
    is *not* portable: loading rebuilds the guard through the same builder, so a
    relaxed guard reloaded with the setting OFF comes back pinned and rejects the
    device it was saved to accept, and a pinned one reloaded with it ON comes back
    relaxed and accepts a device it was saved to reject. **Both directions are
    wrong**, which is why the flag travels with the state.
  - **The derived half only holds because the differing case is REFUSED**: an
    input on a non-current accelerator is now rejected during tracing, in
    `wrap_to_fake_tensor_and_record`. The make_fx backends already refused such a
    graph, but **Dynamo builds tensor guards before any backend runs**, so an
    eager-backend compile reached the guard with a device only the tracing rank
    had. *Generalizable: "a later layer already checks this" is not a defence for
    a guard-build-time assumption.*
  - **The recursive-dict-tag fast path had to be taught the same form**
    (`guard_manager.root.set_compile_on_one_rank(...)`, `:6500`, in `compile_check_fn`). It snapshots
    tensor metadata of its own accord and an unchanged tag lets it answer WITHOUT
    running the `TENSOR_MATCH` leaf, so a pinned snapshot there accepts a
    parameter the leaf would reject. This is the second recorded instance of the
    same hazard shape: **a fast path that caches a guard's answer is a second
    implementation of that guard and must be changed in lockstep** (cf. the
    tag-safe-root disarm/second-`check` rule already in this doc). It is visible
    only with `use_recursive_dict_tags_for_guards` on and only while the tag
    holds; busting the tag makes the leaf run and reject correctly - i.e. **the
    bug self-heals under exactly the conditions a debugger would create.**
  - Representation detail worth copying: `TensorCheck` holds the choice in ONE
    optional field (unset = "the current one") rather than an index plus a flag,
    so the two cannot disagree; unset still means *compare*, never "any device".
    The relaxed form renders as the string `"current"` in `get_tensor_guard_code_part`'s `device_index` (`:1237-1238`)
    so diagnostics describe the runtime check rather than the compiling rank.
- Ordering matters: guards are sorted by `Guard.sort_key`
  (`torch/_guards.py:294`); duplicate-input guards sorted last; TENSOR_MATCH must
  precede SHAPE_ENV (shape guards assume the value is a tensor) -
  `shape_env_code` is collected by the builder (`:1624-1628`) and appended after
  tensor guards in `compile_check_fn` (`:6741-6745`).
- `get_guard_manager_from_source` uses `istype` (exact type), not `isinstance`
  (`:2008` and every `elif` after it); a new Source subclass MUST be added to the
  dispatch or guard construction raises `AssertionError("missing guard manager
  builder ...")` (`:2471-2474`). Nodes are cached by `source.name` (`:1970`,
  `:2476`), so two distinct objects with equal source-name strings would collide
  (names are designed to be unique per access path).
- ID_MATCH pins object identity: it registers a weakref+finalizer
  (`id_ref`/`invalidate`, `:6802`,`:6650`) so the cache line is dropped when the
  object dies. `caching_precompile` drops ID_MATCH/WEAKREF/DICT_VERSION
  guards (wrapper `:6121-6153`; it keeps TYPE_MATCH/BUILTIN_MATCH since #199881 and CLOSURE_MATCH since #204502 [11-13], and it does NOT consult
  the portable-identity test below).
  `UNSUPPORTED_SERIALIZATION_GUARD_TYPES` is at `:6322`. **But since #198779 "identity" no longer
  means "unserializable"**: `serialize_guards` accepts an ID/CLASS/FUNCTION/MODULE_MATCH whose object
  unpickles BY REFERENCE (`is_portable_identity_guard`, `:5896`). The loading process then rebuilds the
  identity check against ITS OWN object, which is the only meaning an id can have across processes.
  See Serialization.
- nn.Module guards are gated by `config.guard_nn_modules` + justknob (builder
  copy at `:1667-1669`, build-time copy at `:6539-6541`); when off,
  specialized-nn-module guards are skipped **except** those whose name contains
  `__defaults__` / `__kwdefaults__`, and `hooks` unless
  `config.skip_nnmodule_hook_guards` (`:6554-6563`). `getattr_on_nn_module`
  (`:1762`) bypasses custom `__getattr__` by reading
  `__dict__`/`_parameters`/... - correctness relies on attribute-precedence
  rules.
- Dict key-order guarding is opt-in via `output_graph.guard_on_key_order`
  (read into the builder at `:1654-1656`); a dict is only a `DictGuardManager` if
  its id is in that set (`get_guard_manager_type`, `:1928`). Forgetting to mark a
  dict leads to the "Expecting clean index here. Likely Dynamo forgot to mark a
  dict as guard_on_key_order" error (`:2167-2168`).
- No-tensor-aliasing guard only installed when >1 tensor (`:6652`);
  `skip_no_tensor_aliasing_guards_on_parameters` trades soundness for
  guard-overhead on parameters (`:4364-4386`).
- **`TracingContext`/`CompileContext` TLS lookup is on the per-CALL hot path, so
  `_TLS` defaults its attributes instead of relying on `getattr`'s miss path** (verified
  2026-08-03, #190571 landed; re-verified 2026-09-05): `_TLS` is not a bare
  `threading.local` but a subclass `_TLSStorage` whose per-thread `__init__` sets
  `tracing_context = None` and `compile_context = None`
  (`torch/_guards.py:1023-1032`, instantiated at `torch/_guards.py:1035`).
  `compile_wrapper` calls
  `TracingContext.try_get()` on EVERY compiled call, which is
  `getattr(_TLS, "tracing_context", None)`; a thread that only *executes* code compiled on
  another thread (inference-server worker pool, DataLoader workers) never had the attribute
  set, so each call paid an AttributeError raise+catch inside `getattr` (~610ns miss vs
  ~160ns hit). Semantics are unchanged - absent and `None` both mean "no context". Two
  things to carry: (a) any new hot-path TLS attribute on `_TLS` should be defaulted here
  too, and (b) the one visible behavior delta is that `CompileContext.get()` called
  off-context on a never-compiled thread now raises `AssertionError("compile_context is not
  set")` rather than `AttributeError`. Single-threaded workloads (including every pr_time
  `runtime_overhead_*` bench) show NO delta because their first compile leaves the attribute
  present - this is why the win is invisible to the standard benchmarks.
- `GUARD_VALUE_DISPATCH` is a *separate* maintenance surface used only for
  invoke_subgraph reuse (mid-trace, Python) - every guard method needs a spec or
  **import raises `RuntimeError` listing the offenders** (`:7489-7504`). Do not
  confuse it with the runtime C++ path.

## Open questions

- Exact interaction of the diff guard manager with cache-line selection in
  `eval_frame_cpp.cpp` (which tree - root vs diff_guard_root - runs first, and
  how LRU reordering uses fail counts) not traced end to end here. UNVERIFIED
- Full tag-safe-root / recursive-dict-tag runtime behavior only read at the
  Python `find_tag_safe_roots` level (`:545`); the C++ tag-check
  fast path not verified. UNVERIFIED
- `SHAPE_ENV` guard production (`produce_guards_verbose`, cpp symbolic shape
  guards vs python fallback, `:4086`) delegates into ShapeEnv; the
  symbolic-shapes side is out of scope here. UNVERIFIED
- The C++ side of the serialization path (what the rebuilt `GuardManager` tree
  does with a `_Missing` sentinel at CHECK time, as opposed to at load) is still
  UNVERIFIED here. The Python-side consequence is known and is an invariant: a
  guarded value pruned to a sentinel makes the rebuilt leaf compare against the
  sentinel's type **forever**, i.e. an entry that silently never hits. See
  10-invariants.md (Package / precompile).
- Still OPEN against this path: **#195540** (cyyever) restores unserializable
  weakrefs as a `_Missing` sentinel that is neither `None` nor falsy, defeating
  the universal `obj = ref(); if obj is None:` idiom. **Re-checked 2026-09-20:
  still OPEN, still not landed.** TENTATIVE; see 10-invariants.md.

## Serialization

**What is deliberately NOT here: the guard-type POLICY (which types a precompile capture
may drop) lives in `torch/_dynamo/precompile_package.py`, not in `guards.py` -
see the SCOPE WARNING at the top.**

- **`GuardsStatePickler` is no longer a direct `pickle.Pickler` subclass**
  (`:4841`). #196471 extracted `FunctionPicklerBase` (`torch/_dynamo/package.py:139`)
  as the shared reducer layer, and `GuardsStatePickler` and
  `AOTCompilePickler` (`torch/_dynamo/aot_compile.py:293`) are both its
  subclasses; the base's docstring states the split - the subclasses "decide WHAT
  a rebuilt function carries; this class fixes HOW it is rebuilt". **The reader
  side is `torch._dynamo.package.load_guards_state` (`package.py:520`), NOT a
  bare `pickle.loads`**, and `_Missing`, the sentinel a pruned value loads back
  as, was moved to `package.py:113` by #197751 because `guards.py`
  imports `package.py` and the reader is about to grow a `persistent_load` hook.
  Details of the reducer layer are in `package-precompile.md`.
- **`guard._unserializable` (`torch/_guards.py:286`) is set in exactly two
  places, both type-match builders, and both for the SAME reason: a local-scope
  type.** `TYPE_MATCH` (`:2684`) and the `FAKE_SCRIPT_TYPE_MATCH` builder
  (`:2720`) each test `t.__qualname__ != t.__name__` - the cheap test for "this
  class is defined inside a function" - and stash the offending TYPE on the
  guard. It is consumed at `:6346-6347`, which calls `raise_local_type_error`
  (`:1260`). **Two things worth holding.** (a) The flag stores the *type*, not a
  boolean, on the stated ground that the error message must name the type rather
  than re-read the value: `repr(obj)` is user code that can raise, and one caller
  runs outside the mapped dump. (b) The failure is a `PackageError` - **a bypass,
  or a hard error under `strict_precompile`, never an internal compiler error** -
  which is the same "refuse loudly rather than serve a mismatch" choice the
  pruning gate makes at `:5611`.
- **THE STRUCTURAL POINT, and it reverses a natural reading: the
  `("TYPE_MATCH", "BUILTIN_MATCH")` arm in `serialize_guards` is an EXEMPTION,
  not an extra check.** `serialize_guards` (`:6333`) walks the sorted guards
  through an `if / elif / elif / elif` chain (`:6345`, `:6221`, `:6227`, `:6233`;
  three arms until #198779).
  The first arm catches those two types and consults `_unserializable` only. The second (NEW,
  #198779) is a SECOND exemption: an ID/CLASS/FUNCTION/MODULE_MATCH that
  `is_portable_identity_guard` accepts `continue`s. The third is the
  `UNSUPPORTED_SERIALIZATION_GUARD_TYPES` membership test (`:6322`), and the fourth is the
  derived-type test. **So a `TYPE_MATCH` or `BUILTIN_MATCH` NEVER
  REACHES the unsupported-type or derived-type checks at all** - which is
  load-bearing, because a `BUILTIN_MATCH` derives `ID_MATCH` and a derived-type
  check would drop a guard the serializer accepts. Note the duplication hazard that follows from it: **the accepted-by-type pair is a
  literal in FIVE places**. They are this pre-check;
  `precompile_package.default_guard_filter_fn` (`precompile_package.py:405`);
  `keep_builtin_guards` (`test/dynamo/test_aot_compile.py:1166`); `_pre_check_accepts`
  (`test/dynamo/test_precompile_package.py:157`); and, since #199881, the `caching_precompile`
  wrapper (`:6132-6135`). **No test can detect a divergence**, because every control is written
  against `_pre_check_accepts`, which drops such a guard exactly as the filter does. That helper
  also leaves out the portable-identity branch on purpose (`precompile_package.py:400-404`). The
  portable test, by contrast, is a shared FUNCTION (`is_portable_identity_guard`), imported by both
  the pre-check and the default filter (`precompile_package.py:408`), so that half cannot diverge.
  Unowned; the hoist would be a `guards.py` change.
- **Guard-state PRUNING is gated on the guard tree, and the gate is newer than
  the pruning.** `GuardsStatePickler` records `id(value)` in `missing_values` for
  anything the guard tree does not reach and answers `reducer_override` with
  `_Missing`; `builder.guard_tree_values` (`:1638`, populated at `:1975`/`:1990`)
  is the id-set that says what the tree DOES reach. Two 2026-09-20 corrections
  to that scheme, both in 10-invariants.md: the `_get_unsupported_types` branch
  (`:4767`, consumed `:5611`) pruned *unconditionally* until #197750 gated it on
  `id(obj) not in self.guard_tree_values`; and `id()` is the wrong key for an
  interned value, so `_is_shared_constant` (`:4806`) now exempts exact-type
  literals, `()`, and name-resolvable classes at both registration sites
  (`:5802`, `:5864`).
- **NEW 2026-09-24: module pruning is now conditional on the module using
  `nn.Module.__setstate__`, and the inline loop became a named method.** The
  `elif isinstance(obj, torch.nn.Module)` arm of `reducer_override` (`:5491`)
  used to prune every reachable module's `__dict__` inline. #197752 extracted
  that to `GuardsStatePickler._prune_unguarded_attributes` (`:5775`; since #198780 a 3-line
  wrapper that puts `_unguarded_attributes(obj)` (`:5779-5809`) into `missing_values`) and gates
  the call (`:5500`) on `is_ddp or type(obj).__setstate__ is
  torch.nn.Module.__setstate__`. **The rule, and it generalizes past modules: a
  pruner may only prune state whose RELOADER it controls.** A class with its own
  `__setstate__` may read anything, so pruning it plants a `_Missing` where that
  method will dereference a real value - `RNNBase.__setstate__` indexes
  `_all_weights` and is the named case. DDP is the deliberate exception: it is
  rebuilt through `nn.Module.__setstate__` by `_unpickle_ddp_module`, so it stays
  pruned even though its own `__setstate__` differs. [10-21, #201319: the DDP arm takes
  `DDP._picklable_state()` (`:5516`; `torch/nn/parallel/distributed.py:1502`), not `__getstate__`, whose
  default-process-group check only protects `__setstate__`, so a DDP on a sub-group (HSDP, 2D) serializes. Before
  that, it refuses at save with a `PackageError` if any guard-tree value is one of `DDP._unpicklable_attrs`
  (`process_group`/`reducer`/`logger`, `torch/nn/parallel/distributed.py:1500`; check at `:5510-5515`), since the loaded module
  lacks them. With NGB, a frame that resumes inside `DDP.forward` guards `self.logger` and is refused.] Second exemption, also new:
  the four containers a loaded module reads back for itself,
  `_NN_MODULE_STATE_ATTRS = {"_parameters", "_buffers", "_modules",
  "_non_persistent_buffers_set"}` (`:4836`), are skipped BY NAME (`:5796`) rather
  than by id - a name-keyed exemption sitting beside two id-keyed ones.
- **NEW 2026-09-24: the `persistent_id`/`persistent_load` pair has landed, and it
  exists because `reducer_override` cannot reach inside a container.** The reader
  half is `persistent_load` (#197817, `package.py:514`, mapping `_PRUNED_VALUE_PID`
  back to `_Missing`), and the writer half is `GuardsStatePickler.persistent_id` (`:5333`, #197833). **The
  mechanism is the durable part**: pickle asks `reducer_override` only about an
  object it is already about to save, so a pruned `self.its = [generator]` was
  still walked and still failed; `persistent_id` is asked about EVERY object
  first, so it is the only hook that can substitute one. It is restricted to the
  MUTABLE exact containers `_PRUNED_CONTAINER_TYPES = {list, dict, set,
  bytearray}` (`:5331`) on an identity argument worth holding: **the compiler
  folds a constant tuple or frozenset into one shared object**, so an unguarded
  `self.dims = (0, 1)` can BE the object in another function's `co_consts` or in a
  guarded `__defaults__`, and substituting it by id would plant the sentinel
  there. Precedence is preserved deliberately - the hook declines anything in
  `empty_values`, because `reducer_override` checks `empty_values` first so a
  bound method's receiver is rebuilt empty rather than as the sentinel.
- **NEW 2026-10-14 (#198779, bobrenjc93): an identity guard is serializable when its object
  unpickles BY REFERENCE.** The types are `_PORTABLE_IDENTITY_GUARD_TYPES = {ID_MATCH, CLASS_MATCH,
  FUNCTION_MATCH, MODULE_MATCH}` (`:5812`). `is_portable_identity_guard(type, derived, value)`
  (`:5896-5910`) requires three things: the type is in that set; every derived type is either in
  the set or not in `UNSUPPORTED_SERIALIZATION_GUARD_TYPES`; and `_resolves_by_reference(value)`
  (`:5830-5854`) holds. That last test is decided per kind:
  - a module only if `sys.modules[name] is value`;
  - an enum member only if its class resolves and `getattr(owner, name) is value`. It deliberately
    does not use `owner.__dict__`, where members named `name`/`value` sit behind descriptors, and a
    nameless composite `Flag` is refused;
  - a NamedTuple class nested in a class is refused, because the pickler rebuilds it as a fresh class;
  - a class whose METACLASS is nested or local is refused;
  - any other class, function or builtin goes to `FunctionPicklerBase._fqn_resolves`
    (`package.py:316-331`). That needs `__module__` already in `sys.modules` (it is never imported on
    demand), no `<locals>`, and a `__qualname__` walk that lands back on the object, which rejects
    `functools.wraps` wrappers. [10-21: the walk is now the shared `FunctionPicklerBase._lookup`
    (`package.py:334-345`), which also tolerates a non-`str` or unhashable `__module__`.]
  - [10-21, #199152] a `CustomOpDef` only if it is the registered one, `OPDEFS.get(value._qualname) is value`
    (`_is_registered_custom_op_def`, `:5826-5827`). `reducer_override` pickles it BY NAME (`:5600-5602`), because
    its `Library` holds an unpicklable `_DispatchModule`, and `_unpickle_custom_op_def` (`:5075-5083`) raises
    "import the module that defines it before loading" when the name is unregistered at load.
  - [10-21, #201315] anything else only if `_pickles_as_its_own_global(value)` (`:5857-5893`): pickle stores it
    as a reference to the module global that IS the value (`typing.List` reduces to `"List"`). Tensors and modules
    are refused outright, and so is an instance of a nested or local class. Otherwise the type must have a
    `copyreg.dispatch_table` entry or its own `__reduce__`/`__reduce_ex__`, and the value must be, BY IDENTITY,
    one of `vars(sys.modules[value.__module__])` (a `list()` snapshot, safe against concurrent growth). This is
    checked BEFORE the reduction runs, because the reduction is user code that may cost O(size) and this runs once
    per `ID_MATCH`. Only then is it reduced at `_GUARDS_PROTOCOL` (`= pickle.DEFAULT_PROTOCOL`, `:5994`, now
    passed explicitly by `pickle_guards_state`), and the resulting name has to `_lookup` back to the value. Any
    exception means "not by reference". `typing.List[int]` and class-attribute singletons stay dropped.

  The value comes from `_guard_value` (`:5913-5918`); if `builder.get` raises, the value is `None`,
  which is never portable. **Consumers: `serialize_guards` (`:6348-6353`) and
  `default_guard_filter_fn` (`precompile_package.py:406-409`). The `caching_precompile` wrapper is
  NOT one.** Pickler half: an enum member that resolves by reference reduces to
  `getattr(type(obj), obj.name)` (`:5657-5660`). That is because `Enum.__reduce_ex__` passes `_value_`
  to the class, which may not round-trip. The arm sits BEFORE the local-type refusal, so a
  class-nested enum is no longer refused. The default filter's docstring also says an object in
  `__main__` is kept, and that a serving script lacking it fails the load with `AttributeError`.
  UNVERIFIED: that is docstring only, and the load path was not traced.
- **NEW 2026-10-14 (#198810): `FUNCTION_CODE_MATCH` (`:3526-3561`) and a save-time rewrite of
  `CLOSURE_MATCH`.** `CLOSURE_MATCH` (`:3514-3524`) on a plain function guards `__code__` via
  `CONSTANT_MATCH`, which for a code object is `ID_MATCH` (`:3402-3403`). That id means nothing in
  another process. With `save_guards`, `to_portable_function_guard` (`:5943-5960`) rewrites such a guard
  when `_function_code_metadata` (`:312-318`) succeeds. That needs an exact `types.FunctionType`, a
  `__globals__` that IS a `sys.modules` module's namespace (`_globals_module`, `package.py:675-682`),
  and `__builtins__ is builtins.__dict__`. The result carries `FunctionCodeMetadata(code,
  module_name)` (`:295-302`). `_function_code_matches` (`:321-330`) checks four things: the exact
  type, `__code__ == expected.code` **by VALUE** (code equality includes the line table, so an edit
  that only shifts lines fails it), builtins identity, and the globals module NAME. It is a Python
  lambda guard (`:3559-3561`), not C++, **in the capturing process too**, because the rewrite runs
  before the final build (`:6187-6213`). After one match it caches `(code, globals)` and
  short-circuits on identity (`:3536-3552`). It holds them, and `expected.code`, strongly instead of
  using `id_ref`'s weakref and invalidation. Policy: `is_portable_function_guard` (`:5936-5940`) lets
  the default filter keep the `CLOSURE_MATCH` (`precompile_package.py:410`); since #198781 it also covers
  the `NATIVE_METHOD_MATCH` rewrite below (both go through `_portable_function_metadata`, `:5924-5933`). The
  filter runs BEFORE the rewrite, so it only ever sees `CLOSURE_MATCH`/`ID_MATCH`. `FUNCTION_CODE_MATCH` is classed shape-bearing
  (`precompile_package.py:1394`). **The design choice to carry: by VALUE, not by reference**, even
  for a module-level function that `is_portable_identity_guard` would accept. An identity guard rebuilt
  at load pins whatever the name resolves to there, so a changed helper passes silently. The by-value
  check fails it, and with recompiles refused the load fails loudly.
- **NEW 2026-10-14 (#198780): plain guarded USER objects are pruned like modules.** It is the
  last arm of `reducer_override` (`:5685-5712`), so specific reducers get first refusal. It applies
  only when all of these hold:
  - the object is in `guard_tree_values` and has a `__dict__`;
  - it is not a class, module, routine, `nn.Module` or `Tensor`;
  - its type's top-level package is not `torch`;
  - `_pickles_from_dict(type)` (`:4790-4803`): not in `copyreg.dispatch_table`, the default
    `__reduce_ex__`/`__reduce__`/`__getstate__`, and no `__setstate__`/`__getnewargs[_ex]__`. **This is
    the "a pruner may only prune state whose reloader it controls" rule** from the module bullet,
    generalized;
  - no `__slots__`, and not in `_whole_compared_values`.

  **Unlike the module path, the sentinel goes into THIS object's reduce state only, not into
  `missing_values`**, because another object pickled whole may share the attribute. The rest of
  `obj.__reduce_ex__(2)` is kept, so a dict or list subclass keeps its items. New exclusions in
  `_unguarded_attributes` (`:5804-5807`) also apply to modules: `_verbatim_elements` and
  `_whole_compared_values`. The latter (`:4876-4924`) is the transitive closure of every value a
  guard compares WHOLE: constant-class and opaque-constant values in the guard tree, plus each
  traceable wrapper subclass's `__tensor_flatten__` ctx, recursing into inner subclasses. One more
  change: verbatim containers now walk dict KEYS as well as values (`:4874-4875`). The old comment,
  "no pruned type is hashable", stopped being true once plain user objects, which are hashable by
  default, became prunable.
- **NEW 2026-10-13 (#200821): the `dict_keys` TYPE object pickles** as `type({}.keys())`
  (`:5352-5353`). Pickle cannot find it on `builtins`. The check runs right after `empty_values` and
  before the code and `missing_values` arms. Instances were already handled (`:5585-5586`). The PR body
  says `dict_values`/`dict_items` have the same problem and are left out.
- **NEW 2026-10-12 (#199881): C method descriptors serialize only if their owner is IMMUTABLE.** A
  `MethodDescriptorType`/`ClassMethodDescriptorType` raises `PackageError` unless `__objclass__` has
  `Py_TPFLAGS_IMMUTABLETYPE`. Otherwise it is found by identity in the owner's static type dict and
  rebuilt as `get_type_dict_no_user_code(owner)[name]` (`:5564-5578`, `:4925-4926`,
  `torch/_dynamo/utils.py:5680`). Neither step invokes metaclass hooks. Why it matters: sourced
  non-torch method and classmethod descriptors now get a `BUILTIN_MATCH`
  (`torch/_dynamo/variables/builder.py:2295`, `:2377`). Their source is normalized to
  `TypeDictSource(cls)[name]` by `normalize_descriptor_source` (`builder.py:698`), and a custom
  metaclass `__getattribute__`/`__dict__` graph-breaks instead. `BUILTIN_MATCH` derives `ID_MATCH` but
  is accepted by type, and the loaded check compares against the loading process's descriptor. A
  mutable owner could be patched between capture and load, so it is refused rather than letting the
  load re-bake the expected identity. **RESOLVED (read, not executed): such a descriptor `BUILTIN_MATCH`
  over-records a builtins key.** `BUILTIN_MATCH`'s own save-time recording (`:3596-3600`) tests only
  "`DictGetItemSource` with a `str` index", not that the base is the builtins dict, so
  `DictGetItemSource(TypeDictSource(cls), "format")` adds `"format"` to `used_builtin_vars`. Benign: the
  saved builtins dict is filtered to keys that exist in it (`:6444-6451`), so the cost is carrying one extra
  builtin (by reference) when a method name collides with a builtin name. It never drops a needed key. The
  #198783 source walk below is exact (it requires the `DictGetItemSource`'s base to be the `GlobalSource`).
- **NEW (#198781): `NATIVE_METHOD_MATCH`, a save-time rewrite of identity guards on class-bound builtins.**
  `Function.apply` (and any builtin bound to a class) is a NEW bound object on every attribute read, so an
  `ID_MATCH`/`CLOSURE_MATCH` on it can never be rebuilt across processes. `_native_method_metadata`
  (`:339-349`) accepts an exact `types.BuiltinMethodType` whose `__self__` is a class that
  `_resolves_by_reference`, and where `getattr(cls, name) == value`. It yields `NativeMethodMetadata(receiver,
  name)` (`:333-336`, the class pickles by reference). `_native_method_matches` (`:352-358`) checks the
  exact type, then `__self__ is receiver`, and only then `==` against `getattr(receiver, name)`, so a foreign
  object's `__eq__` is never run. The builder (`:3563-3589`) is a Python lambda on the source's manager with a
  `register_guard_check_spec`. It has an identity fast path: it holds the last matched object STRONGLY
  (`last_match`) and passes a repeat by `is`, which also stops that id being reused. It is installed in the
  capturing process too, because the rewrite precedes the final build. Policy: `is_portable_function_guard`
  covers it (the default filter keeps the `ID_MATCH`), and `NATIVE_METHOD_MATCH` is in
  `_SHAPE_BEARING_GUARD_TYPES` (`precompile_package.py:1398`). Bound methods of plain classes are not covered.
- **NEW (#198782): the tensor reducer carries the tensor's `__dict__`.** A tensor in guard state is
  rebuilt from metadata as a FakeTensor, so before this a guard whose source goes through a tensor attribute
  (`x.scale`) failed to install at load with `AttributeError`. The tensor `reducer_override` arm now returns
  a 6-tuple whose STATE slot is `_carried_tensor_attributes(obj, is_fake)` (`:5741-5773`), restored by
  `_restore_tensor_attributes` (`:5718-5722`, `object.__setattr__`) as the `state_setter` (`:5469-5489`).
  Using the state slot rather than a constructor argument means pickle memoizes the tensor first, so a
  self-referencing attribute round-trips. Per entry:
  - a guard-tree value or a literal is carried as is; anything else becomes `_Missing` via `_prune`. The
    NAME survives, so a `HASATTR` guard still sees presence;
  - an unregistered `_dynamo_*` value is dropped entirely, because rebuilding `TENSOR_MATCH` reads markings
    off the loaded tensor and cannot take a sentinel (#198785 below registers the ones it reads);
  - names in `_FAKE_TENSOR_OWNED_ATTRIBUTES` (`:4747-4763`) are never carried. That set is
    `fake_tensor._FAKE_TENSOR_CONSTRUCTOR_IGNORED_STATE_ATTRS`, plus a fixed list (`fake_mode`, `constant`,
    `real_tensor`, ...), plus every data descriptor `FakeTensor` defines that `torch.Tensor` lacks, so a
    new memo slot or setter is covered automatically. Off a REAL tensor, such a name that `_keep` matches
    raises `PackageError` if the value is non-literal, because restoring it would overwrite the rebuilt
    fake's own state. A literal is dropped with a warning and a `guard_state_dropped_tensor_attribute`
    trace artifact (`_warn_dropped_tensor_attribute`, `:5725`), since `_keep` matches by id and an
    interned literal may belong to an unrelated guard. If a guard really reads it, the loaded guard never
    passes.

  `_is_param` is carried. Scope: plain-tensor-subclass `__slots__`/properties are not restored, and traceable
  wrapper subclasses take a separate path and are not covered.
- **NEW (#198785): `TENSOR_MATCH` registers the dim markings it reads.** `read_marking` (`:4484-4488`) wraps
  every `_dynamo_*` marking read in `TENSOR_MATCH` (the marking sets, and the gated
  `_dynamo_dynamic_range`/`_dynamo_shape_ids`/`_dynamo_unbacked_bounds`). Under `save_guards` it puts the
  non-`None` value into `guard_tree_values`, so #198782 carries it instead of dropping it. Before this, a
  loaded `TENSOR_MATCH` believed the capture input was unmarked and rejected every `mark_dynamic` input with
  "`_dynamo_dynamic_indices` should be absent but is present". The gates need nothing extra:
  `_dynamo_unbacked_indices` is itself a marking set and `_has_dynamo_dim_marking` is the literal `True`.
- **NEW (#198783): builtins-dict keys are recorded from EVERY guard source rooted at the builtins dict.**
  `serialize_guards` carries the builtins dict only for the keys in `used_builtin_vars` (`:6444-6451`), and
  before this only `BUILTIN_MATCH` recorded any. So a kept `CLASS_MATCH` on
  `G['__builtins_dict__']['enumerate']` (portable since #198779) or a guard on `len.__name__` failed to install
  at load with `KeyError`. `prune_variable` now walks each such source's `ChainedSource` chain and records the
  `str` index of every `DictGetItemSource` whose base is a `GlobalSource` (`:6385-6393`). It runs over every
  sorted guard's source, the `shape_env_sources`, and `guard_on_key_order`, and is merged with
  `BUILTIN_MATCH`'s own build-time set (which is now redundant for builtins-rooted sources).
- **NEW (#198786): a DESERIALIZED `AUTOGRAD_SAVED_TENSORS_HOOKS` compares a content fingerprint, not ids.**
  The hook objects are fresh in each process, and the hooks active at load need not be those active at serve
  time, so a re-pinned id tuple missed on every call. `_saved_tensors_hooks_fingerprint` (`:1080-1112`)
  returns `None` for non-inlineable hooks; otherwise one part per GraphModule, the sha256 of `gm.code` plus
  any node `user_cache_hash`. A part is `None` if `check_node_safe` (the AOTAutograd cache's rule) rejects
  or cannot inspect a `call_function` node, because `gm.code` names such a target only by name. The save
  build stores it on the builder (`:3089-3092`); `serialize_guards` bakes it into `create_fn` (step 3). At
  load, `hooks_fingerprint` is not the `_LIVE_SAVED_TENSORS_HOOKS` sentinel, so the builder takes
  `_portable_saved_tensors_hooks_guard` (`:3102-3135`), a root Python lambda:
  - non-inlineable live hooks pass iff the saved fingerprint is `None`;
  - otherwise they pass iff the live fingerprint has no `None` part and equals the saved one. A hook graph
    the cache would bypass therefore NEVER matches after load;
  - a single-entry fast path caches `(weakrefs to the hooks, result)`. It holds no strong reference, and a
    dead weakref fails the `is` test, so unlike the live C++ arm it has no ABA exposure.

  `precompile_package._saved_hooks_fingerprint` (`precompile_package.py:1472`) now reuses this function, so
  two hook sets merge in the report exactly when the loaded guard treats them alike. The guard stays in
  `_UNMODELLED_GUARD_TYPES` (`precompile_package.py:1420`).

## Guard kinds added 2026-10-02 (cites verified at `6bffbf41f5e`)

Cite `torch/_dynamo/guards.py` unless noted.

1. **`CURRENT_STREAM_MATCH`** (`:3251`, #196940 CooR) guards that a stream's device type is the same AND that
   "is this the current stream" (`_stream_is_current`, `:1150`) has the same truth value. It does NOT check stream
   identity, which is what makes it rank-portable under `compile_on_one_rank`. `_stream_is_current` calls
   `torch.Stream.__eq__` explicitly because `torch.cuda.Stream.__eq__` also compares types (the type is guarded
   separately). It is a lambda guard with a `register_guard_check_spec`, so it participates in guard-value dispatch.
   Contrast (#197384, landed 11-01): OUTSIDE CooR an index-less `torch.<dev>.synchronize()` resolves
   `torch.accelerator.current_device_index()` at trace time and guards it with `ID_MATCH` on `torch` plus `EQUALS_MATCH`
   on a `CallFunctionNoArgsSource` (`torch/_dynamo/variables/torch.py:3170-3189`). Deferring to run time is wrong because
   Inductor wraps the call in `_DeviceGuard(<graph device>)`; the cost is one frame per ambient device (8 GPUs exactly
   consume the default `recompile_limit`). Under CooR the index stays `None` and resolves per rank at run time.
2. **`LIST_REVERSEITERATOR_LEN`** (`:3604`, #197454) plus a new accessor for
   `ListReverseIteratorBackingListSource` (`torch/_dynamo/source.py:1089`), built as a `lambda_manager` over
   `list_reverseiterator_backing_list` (`torch/_dynamo/utils.py:3317`). Both helpers are exposed in
   `_get_closure_vars`.
3. **`bytearray` joined `ok_mutable_types`** (`:3148`, #192205) in the `EQUALS_MATCH` type allowlist. This is the
   guard half of `ByteArrayVariable`: sourced bytearrays get `TYPE_MATCH + EQUALS_MATCH`, which is what made
   #199252's trace-time `hex()`/`decode()` evaluation safe.
4. **No-tensor-aliasing recompile reasons tolerate stale sources** (#184793):
   `GuardManagerWrapper.no_tensor_aliasing_sources` now holds `Source` objects (`:412`), not name strings, and
   `recompilation_reason_for_no_tensor_aliasing_guard` (`:6689`) resolves each with
   `Source.get_value(..., on_error=_raise_if_unavailable_guard_source)` (`:6635`). A source that no longer exists
   (missing global/local key, statically missing attr, builtin `__getitem__` lookup failure) raises
   `_GuardSourceLookupError` (`:6597`) and is reported as unavailable instead of crashing the reason formatter.
   The "statically missing" test refuses to decide when the type has a `__getattr__` or a custom
   `__getattribute__`, and a `dict` subclass with `__missing__` is not treated as having a builtin `__getitem__`,
   so user code is never re-run to explain a failure.
5. **C++ side, perf only (#197451, #198019):** the Inductor-utilized helpers in `guards.cpp`
   (`assert_size_stride` `:1136`, `assert_alignment`, `_empty_strided*`, ...) moved to `METH_FASTCALL`
   (`:7763-7779`), at ~50% per call. `cache_entry.cpp`'s `get_backend` uses a cached interned Python string (`:60-71`,
   ~3us warm-cache). Guard semantics are unchanged.
