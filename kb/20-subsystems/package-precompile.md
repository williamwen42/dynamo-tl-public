# Package / Precompile

> How Dynamo serializes a whole `torch.compile`d function's compiled artifacts
> (per-code-object bytecode + guards + backend outputs) so they can be reloaded
> in a different process/run without re-tracing. This is the "caching precompile"
> path, gated by `config.caching_precompile`. Distinct from the in-process
> `CacheEntry`/guard-tree cache (see recompilation.md, guards.md) - it *produces*
> those cache entries on load instead of tracing.
> Files: `torch/_dynamo/package.py` (CompilePackage, _DynamoCacheEntry, stores,
> **and since 2026-08 the shared `FunctionPicklerBase`**),
> `torch/_dynamo/precompile_context.py` (PrecompileContext, backend artifacts),
> `torch/_dynamo/guards.py` (guard serialization),
> `torch/_dynamo/precompile_package.py` (**NEW 2026-09-19; 1581 lines as of 09-27, 2110 at 10-18** after a 17-PR revert/reland cycle - the multi-graph capture's
> guard filter + module-ownership lint; **since 2026-10-10 the public `torch/_precompile.py` front-end
> drives it**, see "Public front-end" below),
> `torch/_dynamo/aot_compile.py` (the OTHER consumer of this machinery - see the
> cross-reference note below; it is 2554 lines and is NOT covered by this doc),
> `torch/csrc/dynamo/extra_state.cpp` (C-side precompile_entries install/lookup),
> `torch/compiler/_no_compile.py` (`no_compilation()` policy) and **since 2026-10-15 `torch/compiler/_runtime_cache.py`**
> (the frozen-kernel transport a capture writes and `load()` installs) plus `torch/compiler/_triton_runtime_cache.py`
> (the Triton JIT cache bundle, on the capture/load path since 10-16/17).

<!-- cite-default: torch/_dynamo/package.py -->

## Purpose

A `CompilePackage` accumulates, for one top-level compiled fn, every code object
Dynamo touched (the entry fn, inlined user fns that couldn't be inlined, resume
functions) and each code object's compiled results (Dynamo output bytecode +
serialized guards + backend ids). `save()` pickles this into a
`PrecompileCacheEntry` on disk keyed by a stable `source_id`; a later process
`load()`s it, rebuilds the C++ guard managers, and installs them directly into
each code object's `ExtraState.precompile_entries` - so the very first call hits
cache without ever calling the Python compile callback
(`torch/_dynamo/package.py:1151`, `:1535`).

> Last verified against pytorch `5e46c2b9073` (2026-11-03); line numbers drift, re-verify before quoting.
> A bare `:N` refers to the file prefix given at its block's first citation, else the cite-default file.

> **SCOPE WARNING.** This doc covers the `config.caching_precompile` /
> `CompilePackage` path. Since ~2026-09 the *majority* of landings in this subsystem are in
> `torch/_dynamo/aot_compile.py` (`AOTCompiledModel`/`AOTCompiledFunction`, the serve path) and, as of
> 2026-09-19, `torch/_dynamo/precompile_package.py` (the multi-graph capture). **Neither is described
> here**, and they are not merely adjacent: `AOTCompilePickler` is a sibling subclass of this doc's
> `FunctionPicklerBase`, `AOTCompiledFunction._seed_guard_scope` is why `_install_global` gained
> `record_only_if_new`, and 2 of the tree-wide `CleanupHook.disown` sites are in `aot_compile.py`.
> **Treat "package/precompile" as THREE modules, not one**, and do not read this doc's silence about
> the serve path as evidence about it. See 10-invariants.md (Package/precompile) for the aot_compile
> facts recorded from PR bodies.

## What gets serialized (bytecode / guards / backend)

Three layers, nested:

- Per compiled result (one per recompile of a code object): `_GuardedCodeCacheEntry`
  = `guards_state: bytes` (pickled guards) + `dynamo_code: SerializedCode` (the
  Dynamo *output* bytecode) (`:492`, fields `:500-501`).
- Per code object: `_DynamoCodeCacheEntry` (`:605`, fields `:656-666`): the ORIGINAL
  `python_code: SerializedCode` (eager entry point), `python_module`,
  `function_names`, `guarded_codes: list[_GuardedCodeCacheEntry]`,
  `import_sources`, `backend_ids: list[_BackendId]`, `code_source` (FQN handle to
  find the original code), `install_to_global`, `has_compile_id`, `bypassed`, and since #200836 `skip_recursive`
  (`:666`, docstring item 11).
  **`bypassed` NOW HAS A DOCUMENTED, WIDER MEANING** (`:623-633`): "the entry currently has
  nothing installable" - EITHER every compile of it was bypassed because its guards could not be
  serialized, OR **a backend artifact was missing when the package was SAVED**. It is cleared once a
  compile records a guarded code. Read the save-time half carefully, because it is a coarse-granularity
  loss: `PrecompileCacheEntry.from_cache_entry` flags the WHOLE entry when **any one** of its backend
  artifacts is missing, and `CompilePackage.initialize` then loads it **without its guarded codes and
  backend ids at all - every variant of that code object**, since `install()` would have used none.
  The code carries an explicit `TODO(#196773)`: prune only the guarded codes whose bytecode names the
  missing backend, so the other variants stay installable. **This is #196505's "one unserializable
  variant poisoned the whole entry" one level up, still unfixed on the save path.**
- Per top-level fn: `_DynamoCacheEntry` (`:980`, fields `:981-986`): `codes` list,
  `source_info`, `device_type`, `system_info`, `fn_name`, `fn_first_lineno`.
  `backend_ids` property unions all codes' ids (`:988-990`).

Code objects: `SerializedCode` (`:70`) is a frozen dataclass
mirror of `types.CodeType`; `from_code_object` (`:92`) / `to_code_object` (`:102`) recurse into
`co_consts` for nested code, memoized via a
weakref `_CODE_CACHE` (`:53`). Guards themselves are NOT stored in
this cache - they are re-derived from `guards_state` at load (see Load path).

**SINCE 2026-08, THE LARGEST SINGLE ADDITION TO `package.py`: `FunctionPicklerBase(pickle.Pickler)`
(`:139`, ~350 lines), the shared reducer layer for "objects pickle cannot rebuild by reference" - code
objects, closure cells, modules, bound methods, and functions rebuilt from their code object.** Its two
subclasses are `GuardsStatePickler` (`torch/_dynamo/guards.py:4739`) and `AOTCompilePickler`
(`torch/_dynamo/aot_compile.py:294`); its own docstring states the split - "each keep their own dispatch
and decide WHAT a rebuilt function carries; this class fixes HOW it is rebuilt, so a fix here cannot be
missed in one pickler." Four durable facts from it, none of which are precompile-specific:
- **The reducers are `classmethod`s ON PURPOSE, and this is a wire-format decision.** "pickle reduces a
  bound classmethod to `getattr(owner, name)`, so an artifact names the SUBCLASS and resolves the reducer
  through its MRO. **A `staticmethod` would pickle by `__qualname__` and change the artifact.**"
- **What travels as pickle STATE vs. as reduce ARGUMENTS is chosen to terminate cycles.** Defaults,
  kwdefaults, `__doc__`, `__dict__`, `__annotations__` and `__type_params__` are STATE, applied after
  memoization, so a `wrapper.me = wrapper` cycle ends. A closure cell and the globals snapshot are reduce
  ARGUMENTS, so a function closing over itself (or stored in its own module snapshot) is reduced twice
  and `save_reduce`'s recursive-object fallback drops the outer copy.
- **A cell's contents travel wrapped in a 1-tuple** (`_set_cell_contents`, `package.py:177`) because **pickle skips
  the state step entirely when the state object is `None`, and `None` is an ordinary cell value** that
  must not come back as an empty cell. A textbook "the sentinel is a legal value" bug, pre-empted.
- **`_build_function` (`:184`) restores `__module__` UNCONDITIONALLY**, because `types.FunctionType`
  derives it from `f_globals["__name__"]`, which is not what the live function had once `functools.wraps`
  copied it, a decorator set it, or it was `None`. Same root cause as #196474 - see 10-invariants.md.

**THE PRUNED-VALUE SENTINEL MOVED HERE AND GREW A PERSISTENT-ID CHANNEL.** Three additions, all from
the 09-20/09-21 pruning stack:

- **`_Missing` (`:113`) moved out of `guards.py` into `package.py`** (#197751), so the writer
  (`GuardsStatePickler`) and the reader (`load_guards_state`) name the same class from the module
  they both already import. It carries only a `reason` string, and it defines **`__call__`
  returning another `_Missing`** - explicitly "sometimes `_Missing` is used as the callable with
  `functools.partial`, so we add a dummy `__call__` to bypass `TypeError` from `partial()`". A
  sentinel that must survive being *called* is a good marker of how deep into live structures the
  pruning reaches.
- **`_PRUNED_VALUE_PID = "pruned"` (`:136`) - a pickle PERSISTENT ID, and the reason it exists is
  the durable fact.** `reducer_override` is the pruning mechanism everywhere else in this
  subsystem, but **the C pickler saves an EXACT builtin container by type without ever consulting
  `reducer_override`** - so a pruned `list`/`dict`/`set` slipped through the reducer channel
  entirely. The persistent-id channel is the escape hatch that catches exactly those. The comment
  states the invariant: this is *the one* persistent id a guards state may carry, and **any other
  persistent id in a guards state is a bug.** It also states why no versioning was needed: an
  artifact is only ever read by the torch that wrote it, because `SystemInfo.check_compatibility`
  runs before `load_guards_state`.
- **`_GuardsStateUnpickler` (`:504`) and `load_guards_state` no longer using bare `pickle.loads`**
  (`:520`, now `_GuardsStateUnpickler(io.BytesIO(guards_state)).load()`, #197817). Its
  `persistent_load` **raises `UnpicklingError` on any unrecognised pid** rather than returning
  something - the enumeration above is enforced, not just documented. And it allocates **one
  sentinel per LOAD, shared by every pruned container in that artifact**, deliberately: distinct
  pruned containers collapse to one `_Missing` because a `_Missing` carries nothing but its reason,
  and it is per-load rather than per-process because loaded values are keyed by `id()` elsewhere
  and "one artifact's sentinel has no business in another". **That last clause is the same
  `id()`-keying hazard as `_is_shared_constant` above, resolved in the opposite direction - share
  within a load, never across one.**

**GENERAL RULE from this trio, now in 10-invariants (Package / precompile): `reducer_override` is
not a complete interception point for pickle. Exact builtin container types bypass it, so any
"replace this value on the way out" scheme built solely on `reducer_override` has a silent hole
whose shape is "the most common types".**

Backend outputs are NOT in `_DynamoCacheEntry`; they live separately as
`BackendCacheArtifact`s keyed by `_BackendId` (the `__compiled_fn_N` name).
`_backend_ids_from_code` scans a code object's `co_names`/`co_consts` for
compiled-fn names (`:554`). They are stitched back in only at
`PrecompileCacheEntry` build (see PrecompileContext).

Source-drift protection: `SourceInfo.add_code` (`:581`) records each inlined user source
region as `InlinedSource(module, firstlineno, lastlineno, checksum, content)` (`:564`)
with `checksum = _hash_source(source)`. **NEW: `add_code` itself raises `AssertionError("Source mismatch
for ...")` (`:589-592`) when the code object's own `inspect.getsourcelines` disagrees with the module's
lines over the same range** - a *record-time* consistency check distinct from the load-time checksum -
and the full module text now rides along in `content` via the `functools.cache`d `_get_module_content`
(`:572`). On load the checksum is recomputed and a mismatch raises "Source code changes detected".
`SystemInfo` (`:885`) records python/torch/toolkit/triton versions + GPU name; `check_versions` (`:992`)
raises on any mismatch.
**Changed 11-12 (#204527, `f0129b28468`):** `SystemInfo` (now `package.py:890`) records `gpu_arch` (compute capability
`major*10+minor` on CUDA, the gfx arch on ROCm) and `gpu_sm_count` (`:907-908`), and `check_compatibility` (`:949`) compares those,
not the GPU name. The SM count is a correctness key, not a speed key: a cooperative reduction sizes `RSPLIT` from it and needs every
block resident (an H100 package cannot launch on an H20, though both are sm_90). Python is compared by major.minor for final releases.
The name is still compared on XPU and for packages that predate the fields (both default `None`, so old pickles load).

## CompilePackage + DynamoCache

`CompilePackage` (`:1151`) - the per-fn accumulator; not user-facing.
Keyed internally by live `types.CodeType` -> `_DynamoCodeCacheEntry` in
`self._codes`. Two modes (`__init__` `:1166` / `initialize` `:1200`):
`dynamo=None` starts fresh (`_add_function` `:1262` on the
innermost fn's code); `dynamo=<_DynamoCacheEntry>` is the load
path - `check_versions()` + inlined-source checksum verify, then rebuild
`self._codes` mapping the main entry to the live `__code__` and each other entry
to a reconstructed code object.

Accumulation API (all called from convert_frame during compile):
- `code_context(code, global_scope)` (`:1355`) - sets `_current_entry` for the
  code being compiled; `_add_user_function` (`:1310`) lazily if not seen;
  marks `has_compile_id=True` on exit.
  A code object is recorded by LOCATION (module + qualname path), which the loading process replays with
  `getattr`. `_get_code_source` (`package.py:747`) walks `co_qualname`. Since #198777 (landed 10-13), the walk
  stops at a `property`/`functools.cached_property` (`:775-783`). `_descriptor_functions` (`:717`) then descends
  through `fget`/`fset`/`fdel`/`func`, emitting e.g. `.fget` so plain `getattr` round-trips. `_find_code_source`'s
  class search also looks inside descriptors (`:806`, `:861`); since #199417 dropped py3.10 (10-27) that search runs only when
  `inspect.getmodule(code)` is None (`search_module_tree`, `:767`), and the qualname walk reads `co_qualname` unconditionally (`:769`). **#198778 (landed 10-14):** `code_context(code, global_scope)` (`package.py:1355`) now takes the
  frame's globals from `convert_frame` (`convert_frame.py:2031-2032`). When `inspect.getmodule(code)` is None (an
  `exec()`-generated method such as a dataclass `__init__`, file `"<string>"`), `_globals_module` (`package.py:670`)
  maps the globals back to their module, but only when `vars(module) is namespace`. That module is the search hint
  for `_get_code_source` (`:1315-1321`). Before this, packaging such a frame raised `Cannot find module for code`.
  For such a globals-resolved frame, `_add_user_function` then REPLAYS the recorded path with `_lookup_code` and
  raises `PackageError` (dropping the entry) unless it returns the same code object (`:1328-1347`), so an
  unreplayable path fails at save time rather than at load.
  Before #198777, a frame defined under `@property` (or nested in one) failed packaging with
  `PackageError: Cannot resolve a fully qualified name ... Lookup scope: <property object>`. Plain
  `torch.compile` never hits this because it keys on the live code object.
- `add_guarded_code(guards_state, dynamo_code)` (`:1378`) - appends
  a `_GuardedCodeCacheEntry` and registers backend ids found in the output code.
- `add_resume_function` (`:1453`, `install_to_global=True`),
  `add_import_source` (`:1467`), `add_inlined_source`
  (`:1401`), `update_device_type` (`:1409`), `add_backend_id` (`:1483`).
- `cache_entry()` (`:1714`) - snapshot `self._codes` into a
  `_DynamoCacheEntry`.

**RENAMED AND NARROWED: `bypass_current_entry` -> `bypass_current_compile` (`:1433`), and
the change is semantic, not cosmetic.** The old name said what it did: poison the entry. The new one
drops only the backend ids **the current compile** registered, and its docstring states the soundness
argument: the current compile's guarded code is never recorded at all (convert_frame consults
`output.package`, which `bypass_package` clears, *before* `add_guarded_code`), so **guarded codes an
earlier compile of the same code object recorded stay installable** and a reload "only re-traces the
inputs that would have matched the dropped one". It sets `self._current_entry.bypassed = not
self._current_entry.guarded_codes` - i.e. **`bypassed` becomes the flag for "nothing installable", which
is what install() needs to distinguish a genuinely trivial frame from a poisoned one** (see Load path
step 5). This is the in-tree instance of the finer-granularity argument #196505 made for cache entries.
Note `bypass_package` itself is defined **TWICE** - `OutputGraphCommon.bypass_package`
(`torch/_dynamo/output_graph.py:696`) and `OutputGraph.bypass_package` (`:2642`) - so
**cite it by enclosing CLASS**.

`source_id` (`:1305`, static `source_id_from_fn` `:1727`) = `sha256(innermost_fn.__qualname__
+ str(co_firstlineno))` - the on-disk cache key; deliberately excludes filename
so it survives relocation. NOTE: no source *content* hash in the key itself;
content drift is caught by the separate `InlinedSource` checksums at load, not by
the key.

Stores (`DynamoStore` ABC, `:1741`): `record_package` (`:1748`) ->
`PrecompileContext.record_dynamo_cache_entry`;
`save_cache_entry` (`:1790`) pulls each backend's artifact from
`PrecompileContext.serialize_artifact_by_key` and bundles a `PrecompileCacheEntry`;
`load_cache_entry` (`:1837`) re-registers backends into the
PrecompileContext. Concrete: `InMemoryDynamoStore`
(`:1864`), `DiskDynamoStore` (`:1895`; pickles the whole
`PrecompileCacheEntry` - `write` `:1919` via `_write_to_local_cache` `:1936`/`write_atomic`,
`read` `:1946`), `DiskDynamoCache` (`:1960`) which keys
save/load by `source_id` and bumps `counters["dynamo_cache"]` hit/miss/error.
Module singleton `DynamoCache = DiskDynamoCache(cache_dir()/dynamo)`
(`:2018`, the file's last line). **`load_and_install_package` is no longer a module-level function** -
it is now a METHOD on `DiskDynamoCache` (`:1996`), so a caller reaches it as
`DynamoCache.load_and_install_package(fn)`.
**Where `caching_precompile` actually loads:** lazily in `_TorchDynamoContext.__call__` (`torch/_dynamo/eval_frame.py:1101-1119`):
`DynamoCache.load(fn)`, then `initialize(fn, result.dynamo)` + `install(result.backends)`; on `RuntimeError` it logs
"Failed to load entry from dynamo cache" and re-`initialize`s fresh. Since #191977 (10-02) a compiled CLASS is
dispatched to its `__call__` BEFORE this block (`eval_frame.py:1079-1092`); the block used to read `fn.__code__` on the
class and raise `AttributeError` at decoration time. **Footgun, read from code (not run): the fallback only works for a
`RuntimeError` raised inside `initialize`** (source drift, `package.py:1222-1225`). One raised by `install()` (the
missing-backend error, `:1607-1610`) arrives after `initialize` set `_initialized` (`:1260`), so the second
`initialize` raises `AssertionError("CompilePackage is already initialized")` (`:1208-1209`). UNVERIFIED by a run.

`PrecompileCacheEntry` (`:1027`) = `dynamo: _DynamoCacheEntry` +
`backends: dict[_BackendId, Any]`. `from_cache_entry` (`:1039`) matches every code's
`backend_ids` against available backends; a missing backend marks that code
`bypassed=True` and emits a `dynamo_cache_bypass` structured-trace artifact
rather than failing the whole package.

## PrecompileContext

`PrecompileContext` (`precompile_context.py:73`) is a process-global collector
(class-level dicts, guarded by the `compile_lock`): `_dynamo_cache_entries: {key
-> _DynamoCacheEntry}` and `_backend_artifacts_by_key: {_BackendId ->
BackendCacheArtifact}` (`precompile_context.py:92-96`). Backends register via
`record_artifact`, which `deepcopy`s under `no_dispatch()` so fake tensors /
device meshes don't blow up (`precompile_context.py:103-119`). `create_cache_entries`
stitches each dynamo entry with its backend artifacts into `PrecompileCacheEntry`s
(`precompile_context.py:181-241`); `save_to_dynamo_cache` writes them all to
`DynamoCache` (`precompile_context.py:174-179`). **NEW (#198137):** `take_artifact` (`precompile_context.py:144-151`)
POPS an artifact out of the process-global dict, so ownership moves to the caller and `serialize_artifact_by_key`
no longer finds it; its only caller is the multi-graph capture (`torch/_dynamo/precompile_package.py:2091`).

`BackendCacheArtifact[T]` (`precompile_context.py:27-61`): `key` + `content` +
abstract `after_deserialization() -> T` (the hook that turns raw stored bytes
back into a runnable backend, called at install time). The general precompile
backend artifact is `BundledAOTAutogradCacheArtifact` (docstring
`precompile_context.py:84-87`); `EagerCacheArtifact` (`:64-66`) is the
identity/testing variant.

## Load path (reinstalling a CacheEntry)

`CompilePackage.install(backends)` (`:1535`) is the reload. Per code
entry (after `self.uninstall()` at `:1548` clears prior state; each entry's body runs under
`_compile_frame_context(code)` when `entry.has_compile_id`, else a null context, `:1550-1555`):
1. Install `import_sources` (`:1564-1570`) and, for `install_to_global` entries
   (resume / compiled fns, `:1572`), build a `types.FunctionType` into the module
   globals - resume fns with freevars get a closure-taking factory
   matching output_graph's `install_resume_function_global`. All such writes go
   through `_install_global` (`:1502`), which `CleanupHook.disown`s the name first
   (see the token invariant below).
   **NEW AND NON-OBVIOUS: import aliases are installed with `record_only_if_new=True`** (`:1569`), a
   keyword of `_install_global` (`:1508`, honoured at `:1514`; a name taken over from a live
   compile's `CleanupHook` is recorded anyway, `record = owned or not (...)`, so only a binding nobody owns is left). The reason is in
   the comment at `:1557-1563`: **an `__import_*` alias someone else bound first may be held BY REFERENCE
   by a loaded artifact's guards** - `AOTCompiledFunction._seed_guard_scope` seeds those aliases into a
   live module scope and nothing re-seeds them - **so `uninstall()` must leave a binding this package did
   not create alone.** The comment states these aliases and (since #200823) the `___unnamed_scope_*` keys
   (`:1694-1699`, also `record_only_if_new=True`) are the ONLY names `install()` records that are ever seeded that way. This is a cross-module coupling to `aot_compile.py`.
2. Resolve the live `target_code` for the original user code via `_lookup_code` (`:680`)
   (walks `python_module` + `function_names[0]` + `code_source` path, incl.
   `[index]` handling), at `:1597-1598`.
3. If `bypassed`, `continue` - skip backends AND guards (`:1600-1603`). Per the `_DynamoCodeCacheEntry`
   docstring this now also covers the save-time missing-backend case, so **`bypassed` means "re-trace
   this frame", not "this frame was unserializable".**
4. Register `target_code` in the `input_codes` Tracker (`:1605`; the Tracker is
   `torch/_dynamo/convert_frame.py:274`), so a precompile-installed code object is accounted for the
   same way a freshly-compiled frame is (`torch/_dynamo/convert_frame.py:679` does this on the compile
   path). Then for each `backend_id`: **`if backend_id not in backends: raise RuntimeError(f"Backend
   {backend_id} is not found in the given backends")`** (`package.py:1607-1610`). Note the *save* path
   tolerates a missing backend by flagging the entry `bypassed`, but `install()` given a
   backends dict that is missing an id an un-bypassed entry still names is a HARD ERROR. Then
   `backends[id].after_deserialization()` under `dynamo_timed("after_deserialization",
   phase_name="backend_compile")` (`:1619-1625`), installed into globals wrapped in
   `torch._dynamo.disable(...)` (`:1629`).
5. If the entry is `skip_recursive` or has zero `guarded_codes`, take a REFCOUNTED skip hold,
   `_update_skip_hold(target_code, entry.skip_recursive, hold=True)`, recorded in `self._skipped_codes` and released
   by `uninstall()` (#200836; it replaced a permanent `skip_code`). The comment still reads "Dynamo
   generates empty graph for trivial functions" (`:1632-1636`). **Correct only because step 3 already
   `continue`d on `bypassed`**: before `bypass_current_compile` existed, a poisoned entry and a trivial
   one were indistinguishable here and a poisoned frame would have been skipped.
6. For each `guarded_code`: `load_guards_state` (`:520`) unpickles the `GuardsState` (with the fake mode unset,
   `:532`, #202699: tensor-guard meta templates must be plain meta, since `from_meta_and_device` rejects fakes) under
   `dynamo_timed("precompile_load_guards")` (`:1639-1640`); populate the builtins dict into runtime
   globals if referenced (`:1641-1663`, incl. the `CleanupHook.disown` at `:1652`) - **this branch now
   raises `AssertionError("Builtins dict mismatch for key ...")` if the name is already bound to a
   different dict object** (`:1626-1633`), where older code silently tolerated it; then (#200823) bind each
   `___unnamed_scope_*` key from the recorded `unnamed_scope_sources` via `Source.get_value` and
   `_install_global(..., record_only_if_new=True)` (`:1636-1671`); `load_guard_manager`
   (`:527`) rebuilds a `GuardManagerWrapper` by re-running `CheckFunctionManager` over a rehydrated
   `OutputGraphCommon(guards_state.output_graph)` with saved `shape_code_parts` /
   `local_state`, under `dynamo_timed("precompile_build_guards")` (`:1704-1707`); then
   `_load_precompile_entry(target_code, guard_manager,
   SerializedCode.to_code_object(guarded_code.dynamo_code))` (`:1708-1712`).

C side: `_load_precompile_entry` (`torch/csrc/dynamo/extra_state.cpp:568`) pushes a
`PrecompileEntry(guard_manager, dynamo_code)` onto the code object's
`ExtraState::precompile_entries` (a `std::list`, `torch/csrc/dynamo/extra_state.h:69`); the
`PrecompileEntry` ctor eagerly builds `root_mgr` via
`convert_to_root_guard_manager` (`torch/csrc/dynamo/extra_state.cpp:552-558`).
`_reset_precompile_entries` clears them (`torch/csrc/dynamo/extra_state.cpp:560`), called from
`uninstall` (`package.py:1533`). Since #200284 the ExtraState API is keyed on the CODE OBJECT (`lookup(PyCodeObject* code,
...)`, `extra_state.cpp:345`; both precompile entry points go through `code_from_handle`, `:481`), with no change to
precompile semantics.

Runtime lookup (`torch/csrc/dynamo/extra_state.cpp:345`): `precompile_entries` are
checked FIRST, before ANY `cache_entry_map` bucket - the first entry
whose `run_root_guard_manager` passes wins (`:361-366`). So a loaded precompile
entry behaves like an MRU cache line but sits ahead of freshly-compiled ones.
`try_lookup_without_guard_eval` (`torch/csrc/dynamo/extra_state.cpp:290`) only fast-paths the
*first* precompile entry and only if it is guardless (via
`root_guard_manager_has_no_guards` on `precompile_entries.front()`, `:302-312`, not via
`try_lookup_without_guard_eval_in_list`, which serves only the normal buckets). A guarded first entry returns `false`,
forcing the full `lookup()` without consulting the normal buckets. LRU reordering of the normal buckets is now OFF
by default on free-threaded builds (#199210, `use_lru`, `:20-29`).
`lookup()` takes an `isolate_recompiles_id` parameter and searches **two** `cache_entry_map` buckets - the isolated one, then the default `-1` - "so isolated
compiles reuse compilations from non-isolated `torch.compile()` calls (BC friendly), while new entries
are still written to the isolated bucket" (`:368-373`).
**[11-03] #199820** (landed 11-01) made the normal-bucket walk `lookup_in_list` hold the guard manager during
guard eval and rescan when a `weakref.finalize` invalidates the entry mid-check (`extra_state.cpp:143-175`). The precompile loop
(`:361-366`) has no equivalent: it iterates `precompile_entries` by reference while guards run Python. Whether anything can
reset precompile entries from inside guard eval is UNVERIFIED (open question).
The precompile loop runs before any bucket is selected, so precompile entries really are
bucket-independent and win over *every* bucket, isolated or not.

Wiring into the compiler (`torch/_dynamo/convert_frame.py`): the `package` is threaded through
the compile stack (`convert_frame.py:631`, `:830`, `:919`, `:1615`, `:1731`, `:2399`, `:2571` - seven parameter
declarations; re-derive this list with a grep rather than trusting it);
guards are built with `save=output.package is not None` (`:1996`), then, unless `bypass_package` nulled
`output.package` (`if output.package is not None`, `:2004`),
`output.package.add_guarded_code(check_fn.guards_state, out_code)` (`:2007`) +
`add_inlined_source` (`:2008`) + `update_device_type` (`:2009`);
`code_context(code, globals)` wraps the compile (`:2031-2035`); on success
under `config.caching_precompile`, `DynamoCache.record_package(self._package)` records
the updated entry (`:817-821`).

## Serializability constraints (cross-ref guards.md)

Guard serialization lives in guards.py, surfaced as
`CheckFunctionManager.guards_state: bytes | None` (`torch/_dynamo/guards.py:6096`), set only when
`save_guards` via `serialize_guards` (`torch/_dynamo/guards.py:6105`). `GuardsState`
(`torch/_dynamo/guards.py:4624`) = pruned `OutputGraphGuardsState` + `shape_code_parts` +
`local_state`. (guards.py citations in this section verified 2026-10-16 at `d5c99e96d35`.)

- Non-serializable guard kinds raise `PackageError` in `serialize_guards`
  (`torch/_dynamo/guards.py:6152-6183`). `UNSUPPORTED_SERIALIZATION_GUARD_TYPES`
  (`torch/_dynamo/guards.py:6134-6143`) = DICT_VERSION, NN_MODULE, ID_MATCH, FUNCTION_MATCH,
  CLASS_MATCH, MODULE_MATCH, CLOSURE_MATCH, WEAKREF_ALIVE. **Since 10-14** a portable `ID_MATCH`/`CLASS_MATCH`/`FUNCTION_MATCH`/`MODULE_MATCH` is now
  accepted by an arm BEFORE the tuple check (see the NEW 2026-10-14 bullet below).
  **TYPE_MATCH/BUILTIN_MATCH do NOT "additionally" check `guard._unserializable`.** The code is an
  `if / elif / elif` chain (at 10-16 a four-arm chain `:6157`/`:6160`/`:6166`/`:6172`): a guard whose `create_fn_name()` is
  `TYPE_MATCH` or `BUILTIN_MATCH` takes the FIRST branch and **never reaches the
  unsupported-type check or the derived-type check at all**. So it is an **EXEMPTION, not an extra
  check**. The exemption is load-bearing and the code says why:
  "BUILTIN_MATCH calls TYPE_MATCH sometimes", and a `BUILTIN_MATCH` is an `id_match_unchecked` that
  DERIVES `ID_MATCH`, so a derived-type check would drop a guard the serializer accepts. The only way
  those two types are refused is `guard._unserializable is not None` -> `raise_local_type_error`
  (`:6158-6159`). **This is exactly the rule #197261's new `default_guard_filter_fn` had to reproduce
  by hand** (see below).
  **A guard is also rejected for its DERIVED guard types** - `guard.guard_types` is scanned against the
  same tuple and the first match raises (`:6172-6183`). So a guard that merely *implies* e.g. ID_MATCH
  is unpackageable too, *unless* it took the TYPE_MATCH/BUILTIN_MATCH branch.
- **NEW 2026-10-14 (landed #198779, #198810, #198780, #200821): the eight-type tuple is no longer "always
  refused".** The tuple is unchanged (`guards.py:6134`), but `serialize_guards` (`:6145`) now has a branch BEFORE the
  unsupported-type check (`:6160`). An `ID_MATCH`/`CLASS_MATCH`/`FUNCTION_MATCH`/`MODULE_MATCH`
  (`_PORTABLE_IDENTITY_GUARD_TYPES`, `:5626`) is kept when `is_portable_identity_guard` (`:5710`) holds:
  - the guarded value resolves back to itself by reference (`_resolves_by_reference`, `:5644`: `__module__` +
    `__qualname__`, `sys.modules`, an enum member of its class, since #199152 a registered `CustomOpDef`, or since
    #201315 an object pickle stores as a reference to itself (`:5668`; `_pickles_as_its_own_global`, `:5671`);
  - every derived type is portable or serializable.
  The load rebuilds the identity check against the loading process's object.
  - Still refused: `<locals>` classes, unregistered modules, `functools.wraps` wrappers, NamedTuples nested in a
    class, and a class whose metaclass is nested or local (`:5660-5665`).
  - **[UPDATED 2026-10-24 @ `39d5b15fac6`: both proposals below LANDED 10-19.]** Until #201315, any other
    object that pickle itself stores by reference, such as `typing.List` (whose `__reduce__` returns the bare name
    `"List"`), had its identity guard dropped as a RISKY drop, and `require_no_risky_drops` refused the artifact. #201315
    (`905a53d7698`) accepts an object that is, by identity, a global of its `__module__` and that pickle's default
    reduction (`copyreg.dispatch_table`, then `__reduce_ex__`) saves as a reference to that global
    (`_pickles_as_its_own_global`, `guards.py:5671`). Similarly, `reducer_override` used to pickle a DDP module
    through `obj.__getstate__()`, which raises for any DDP on a non-default process group (HSDP, sub-groups). Since
    #201319 (`a9003555d27`) it pickles `obj._picklable_state()` (`guards.py:5330`; helper at
    `torch/nn/parallel/distributed.py:1502`), which skips that check. It raises `PackageError`, bypassing the frame,
    only when a guard reads one of `DDP._unpicklable_attrs` (`process_group`, `reducer`, `logger`; `guards.py:5324-5329`),
    because such a guard could not be rebuilt at load.
  - `CLOSURE_MATCH` on a plain function is REWRITTEN at save time into the new `FUNCTION_CODE_MATCH` (`:3447`). That is
    the code object plus the owning module name, compared BY VALUE (`to_portable_function_guard` `:5757`, applied at
    `:5999-6016`).
  - The rewrite happens before the runtime guard manager is rebuilt (`:6019-6026`), so in the CAPTURING process the
    guard is also a Python check, not the C++ closure match. After the first match it compares code and globals by
    identity.
  - By-value is deliberate: a helper edited between capture and serve fails the guard instead of passing a
    by-name identity rebuild. The line table counts too, so a line-shift-only edit also fails.
  - `default_guard_filter_fn` keeps both kinds (`precompile_package.py:406-410`). `FUNCTION_CODE_MATCH` is in
    `_SHAPE_BEARING_GUARD_TYPES` (`precompile_package.py:1379`).
  - The `caching_precompile` filter (`guards.py:6122-6140` at `0a133b718ed`) has no portable arm and still drops every direct
    `ID_MATCH`/`WEAKREF_ALIVE` (it gained the TYPE_MATCH/BUILTIN_MATCH exemption, #199881 below). **[11-13] It now KEEPS
    `CLOSURE_MATCH`** whenever the caller's filter kept it (#204502, `d6c834c16bf`; fixes #204158). Dropping it had removed the guard
    from the LIVE manager too, so rebinding a module-global function reused a stale graph in-process. Saving then rewrites it to
    `FUNCTION_CODE_MATCH`/`NATIVE_METHOD_MATCH` or bypasses packaging. Lesson: a save-time filter that runs before live
    guard construction is a live-soundness filter, not just a serialization one. **The two filters still diverge** on ID_MATCH.
  - #198780: `GuardsStatePickler` prunes the unguarded `__dict__` entries of plain guarded user objects
    (`_prune_unguarded_attributes`, `:5589`, previously `nn.Module`-only). Excluded: types with their own
    `__reduce__`/`__getstate__`/... or a `copyreg` entry, `register_constant`/opaque values, and tensor-subclass
    flatten contexts (those are compared whole).
  - #200821: the `dict_keys` TYPE object is reduced as `type({}.keys())`. `dict_values`/`dict_items` are still
    unpicklable.
- **NEW 2026-10-15 (landed #198781-#198786): the rest of the replay fleet's guard-state fixes.** Each was the first
  blocker at its step of a 16-rank FSDP2 replay; verified at `d5c99e96d35`.
  - **#198781:** an `ID_MATCH`/`CLOSURE_MATCH` on a builtin bound to a class (`Function.apply`, a new object on every
    read) is rewritten at save time into `NATIVE_METHOD_MATCH(cls, name)` (`guards.py:3484`). It checks the type,
    then `__self__ is cls`, then `== getattr(cls, name)`, so a user `__eq__` is never consulted, with an identity fast
    path. `cls` must unpickle by reference. It is covered by `is_portable_function_guard` (`:5750`) and is
    shape-bearing (`precompile_package.py:1397`). Bound methods of plain classes are unchanged (guarded through
    `__func__`).
  - **#198782:** the pickler carries a guarded tensor's `__dict__` (tensors are otherwise rebuilt from metadata as
    FakeTensors). Guard-reached values and literals travel; any other value becomes `_Missing`, so a `HASATTR` still
    sees the name. FakeTensor's own state attributes and data descriptors are never restored. A guarded non-literal on
    such a name raises `PackageError`; a literal is dropped with a `guard_state_dropped_tensor_attribute` artifact.
    Plain tensor-subclass `__slots__`/properties are NOT restored.
  - **#198783:** the loaded builtins dict is rebuilt from `used_builtin_vars` (`guards.py:5923`), which now records the key of
    EVERY guard source rooted at `G['__builtins_dict__']` (`prune_variable`, `:6197-6204`), not only `BUILTIN_MATCH` (`:3515`). Before,
    a kept `CLASS_MATCH` on `enumerate` failed install with `KeyError`.
  - **#198784 (FSDP2):** the FSDP wrapper type survives loading guard state.
  - **#198785:** `TENSOR_MATCH` registers the `_dynamo_*` marking values it reads (`read_marking`, `guards.py:4383`), so they
    ride #198782's `__dict__` path. Before, every `mark_dynamic`'d input was refused after load.
  - **#198786:** a DESERIALIZED `AUTOGRAD_SAVED_TENSORS_HOOKS` compares a sha256 fingerprint of the hooks' generated
    code plus `user_cache_hash` (`_saved_tensors_hooks_fingerprint`, `:1029`; portable arm `_portable_saved_tensors_hooks_guard`, `:3017`), not `id()`s.
    Hooks with a node that `check_node_safe` rejects never match, mirroring the AOTAutograd cache. The LIVE guard is
    benjaminglass1's C++ leaf (#198673, relanded), so the two arms differ by design.
- **NEW 2026-10-16 (landed #199152, 10-15): a `CustomOpDef` handle is pickled BY QUALIFIED NAME.** A call through the
  handle `@torch.library.custom_op` returns gets an `ID_MATCH` on a `CustomOpDef`, whose `Library` holds an
  unpicklable `_DispatchModule`. `GuardsStatePickler.reducer_override` now emits `_unpickle_custom_op_def(qualname)`
  (`guards.py:5414-5416`), which loads `torch._library.custom_ops.OPDEFS[qualname]` and raises "import the module that
  defines it before loading" if absent (`:4936-4943`). The gate is `_is_registered_custom_op_def` (`:5640-5641`):
  **only the handle OPDEFS currently holds for that name** qualifies, so a stale handle whose name was redefined still
  fails to pickle. The same predicate makes its identity guard portable (`_resolves_by_reference`, `:5668`).
- **#199881 (landed 10-12): bound builtin descriptors.** `GuardsStatePickler` reduces a `MethodDescriptorType` /
  `ClassMethodDescriptorType` as `(owner, attribute name)` looked up through `get_type_dict_no_user_code`, and only
  when the owner has `Py_TPFLAGS_IMMUTABLETYPE`; a mutable owner raises `PackageError` (`guards.py:5378-5392`). The
  same PR changed the `caching_precompile` filter (next bullet).
- Separately, when `config.caching_precompile` is on, `CheckFunctionManager`
  installs a `guard_filter_fn` that *drops* ID_MATCH/CLOSURE_MATCH/WEAKREF_ALIVE/DICT_VERSION
  guards up front so they never reach serialization (`torch/_dynamo/guards.py:5935-5965`;
  guards.md "Invariants"). serialize_guards is the backstop for anything that
  slips through. It composes with any user-supplied `guard_filter_fn` (theirs runs first;
  a False from either drops the guard, `:5936-5942`), and each drop emits a
  `log.warning` naming the guard type and `orig_guard.name` (`:5957-5961`) - that warning
  is the user-visible signal that precompile silently weakened the guard set.
  This filter also drops on derived types - `"ID_MATCH" in
  g.derived_guard_types or "DICT_VERSION" in g.derived_guard_types` (`:5954-5955`).
  **#199881 (landed 10-12): a direct `TYPE_MATCH` or `BUILTIN_MATCH` is now EXEMPT from this
  drop** (`g.guard_type not in ("TYPE_MATCH", "BUILTIN_MATCH") and (...)`, `:5943-5946`), so a `BUILTIN_MATCH`
  deriving `ID_MATCH` is kept here too, the same exemption `serialize_guards` and `default_guard_filter_fn` make. That
  is one more copy of the literal pair (see 10-invariants.md, Guards).
- **NEW 2026-09-19 AND THE THING TO WATCH: THERE ARE NOW TWO PRECOMPILE GUARD FILTERS AND THEY DROP
  DIFFERENT SETS.** The in-tree `caching_precompile` filter above drops **four** types
  (ID_MATCH, CLOSURE_MATCH, WEAKREF_ALIVE, DICT_VERSION) plus ID_MATCH/DICT_VERSION derived (since #199881 with the
  TYPE_MATCH/BUILTIN_MATCH exemption, but still with no portable arm).
  `default_guard_filter_fn` (`torch/_dynamo/precompile_package.py:320`, landed #197261 for the
  multi-graph capture) drops the **full eight-type** `UNSUPPORTED_SERIALIZATION_GUARD_TYPES` plus any
  derived member, **with** the TYPE_MATCH/BUILTIN_MATCH exemption reproduced explicitly, **and** one
  deliberate departure: a `DICT_VERSION` *derived by* a `DICT_KEYS_MATCH` is ignored, because the
  pre-filter `CheckFunctionManager` build (`save_guards=False`) promotes the `DICT_KEYS_MATCH` on
  `torch.utils._pytree.SUPPORTED_NODES` to `DICT_VERSION` while the save build keeps the
  `DICT_KEYS_MATCH` the serializer accepts. **So (a) a guard's `guard_type` is a property of the BUILD,
  not of the guard, and (b) two capture paths will retain different guard sets until these converge.**
  The PR calls the promotion "a `CheckFunctionManager` artifact whose proper fix is a separate guards.py
  PR" - which does not exist. See 10-invariants.md (Guards) for the four-place literal duplication of
  the `("TYPE_MATCH", "BUILTIN_MATCH")` pair that no test can detect.
- What makes the rest serializable: guards are rewritten to drop live handles -
  `obj_weakref=None`, `guarded_class_weakref=None`, `create_fn` partials have
  their weakref args dereferenced (`normalize_create_fn`, `torch/_dynamo/guards.py:6227`, reached through
  `portable_create_fn`, `:6241-6249`, which first binds a live `AUTOGRAD_SAVED_TENSORS_HOOKS` to its fingerprint), and only the
  global/local scope vars actually referenced by guards are kept (`prune_variable`,
  `torch/_dynamo/guards.py:6189-6209`, which deliberately excludes the builtins-dict key because the
  guarded code rarely uses the whole builtins dict). `GuardsStatePickler`
  (`torch/_dynamo/guards.py:4739`) is **now a subclass of `FunctionPicklerBase`**; it converts
  live tensors to fake/meta tensors (`_unpickle_tensor`, `:4833`) and
  `nn.Module`s to state dicts (`_unpickle_module`, `:4827`), and outright
  bans `torch._C.Stream` and `weakref.ReferenceType`
  (`_get_unsupported_types`, `torch/_dynamo/guards.py:4665-4685`). **`ProcessGroup` is
  appended inside a `try/except AttributeError`** (`:4671-4684`), so on a build without
  `torch._C._distributed_c10d` it is simply absent from the ban list.
  **UPDATED 2026-09-27: the ban list is now `ProcessGroup` AND
  `torch._C._distributed_c10d.Backend`, and the reason is a subclassing fact worth generalizing.**
  The in-code comment states it: *"A concrete backend -- ProcessGroupNCCL, FakeProcessGroup -- is
  bound as a subclass of `Backend`, NOT of `ProcessGroup`, so listing `ProcessGroup` alone let an
  unguarded one fail the whole frame with 'cannot pickle'."* And `Backend` is deliberately the right
  granularity rather than an over-reach, because **the C++ `Backend` is also the PYTHON backend
  extension point** (a Python class subclasses it through its pybind trampoline), so a user subclass
  carrying instance state is covered too - it cannot be pickled either and nothing rebuilds it at
  load. **RULE: a type-based ban list written against the ABSTRACT type misses every concrete
  binding that subclasses the IMPLEMENTATION type instead; check what the bindings actually derive
  from, not what the API documents.** Note the failure mode this was fixing is the same
  coarse-granularity one recorded twice elsewhere in this doc: one unguarded object failing to
  pickle takes down the whole frame.
  Two more additions in this region: **`_live_builtins = _LiveBuiltins()`**
  (`:4640`), one process-wide instance so a scope binding the builtins dict twice (`__builtins__`
  and Dynamo's `__builtins_dict___N` alias) carries the reduce once and a memo hit for the rest; and
  **`_is_shared_constant`** (`:4704`), which answers "would pruning this value by `id()` poison
  unrelated references to it". The latter's docstring is the durable content and it is the same
  hazard as assigning a source onto an interned VT, in a different subsystem: **pruning is keyed by
  `id()`, and a literal such as `torch.float32` or `Ellipsis` is ONE object process-wide, so
  registering an unguarded reference as missing would turn EVERY other reference into the
  sentinel** - the dtype inside every tensor's reducer payload, a code object's constant. It reuses
  `FunctionPicklerBase._is_literal` (matching by EXACT type, so an `IntEnum` member or a `str`
  subclass is still pruned), adds the empty tuple (the one container CPython shares the same way -
  an empty `frozenset` is not), and adds classes, because `torch.Tensor` is the pytype of every
  tensor payload.
- On PackageError the current entry is bypassed rather than crashing, UNLESS
  `config.strict_precompile` **or the per-call `strict_error` parameter** is set - the condition is
  `torch._dynamo.config.strict_precompile or strict_error` (`torch/_dynamo/guards.py:6108-6114`),
  falling through to `self.output_graph.bypass_package(...)`. **The consumer of `strict_error` is
  `aot_compile`, not export and not a test harness** -
  `torch/_dynamo/aot_compile.py:1428` passes `fn.__code__, hooks=hooks, save=True, strict_error=True`,
  and it is threaded through `torch/_dynamo/convert_frame.py:1034`, `:1075`, `:1266`. **The aot_compile serve path demands a hard failure because it has no eager fallback to bypass
  to**, where the `caching_precompile` path does.

## Public front-end: `torch.compiler.precompile.capture()` / `load()` (LANDED 2026-10-10)

bobrenjc93's six-PR stack (#198138, #198227, #198217, #198423, #198529, #198530) landed 10-10 04:54Z, entirely in
`torch/_precompile.py` (re-exported by `torch/compiler/precompile.py`).
- **API shape.** `capture(fn, /, *, artifact_path, cache_path, tracer=DynamoTracer(), backend="inductor")`
  (`torch/_precompile.py:3956`) returns a `Capture` context manager. Inside the `with` block the caller calls it on as
  many example inputs as they like. On a clean exit it writes the `(python_code, cache)` pair, and `load(artifact_path,
  cache_path)` (`:4197`) serves it **in a fresh process**. This replaced the callable
  `torch.compiler.precompile(fn, *example_inputs)` (#197993/#198135/#198213).
- **Two tracers.** `DynamoTracer` (`torch/_precompile.py:420`, frozen dataclass, **the default since #198217**) drives a `PrecompileSession`
  through `precompile_capture` (`:4179` -> `precompile_package.py:2383`; `PrecompileSession` at `precompile_package.py:1910`). Every graph break
  and guarded recompile the calls exercise becomes another frame/variant in one artifact, and keyword arguments are
  supported. `MakeFxTracer` (`_precompile.py:388`) is the old single non-strict make_fx trace (exactly one positional call), now an
  explicit opt-in.
- **`DynamoTracer` knobs:** `guard_filter_fn`. It does NOT filter only the serialized guards (the old docstring
  said so; #199065 fixed it). In code, `CheckFunctionManager` filters `sorted_guards` (`guards.py:5986-5998`) BEFORE it builds the runtime guard manager
  (`guards.py:6019`). A dropped guard is therefore also absent DURING CAPTURE: it never triggers a capture-time recompile, just
  as it cannot select a variant at serve time. The docstring is at `precompile_package.py:2396-2399`. Consequence:
  `summary()`'s varied-value rule only compares variants that some KEPT guard split apart. A dropped slot that is the
  ONLY difference between two calls is never reported. Other knobs:
  `recompile_limit=256`, `dynamic`, `require_complete=True`, `require_no_risky_drops=True`. The `require_*` gates refuse at
  WRITE time: a coverage gap (bypassed/uncovered frame, a call that raised), or dropped guards that told captured variants
  apart or hang off a configuration-chosen slot. Other dropped guards (identity guards every model drops) are reported in
  `PrecompileSummary.dropped_guards`.
- **`_DynamoCapture` (`torch/_precompile.py:717`) mechanics.** It runs the block under `CacheArtifactManager.with_fresh_cache()`
  (`:776`) AND, since #198953, the process-wide runtime `capture_scope()` (`:775`), both on one `ExitStack`. It
  serializes calls, `save()` and `summary()` under one `threading.RLock` (`:512`). It refuses recursive re-entry (`fn`
  calling the capture, `:785-790`). `save()` checkpoints mid-block to the same two files; a gate refusal or `OSError` leaves the
  previous pair intact. Exit writes only if there are calls the last save did not cover (`_saved_calls`, which starts at
  `-1` so an empty block still raises "nothing captured"; `:752`, `:866`). `summary()` (`:887`) is readable inside the block
  and after it.
- **Standalone-artifact contract (footguns).**
  - The artifact rebuilds the entry from its code object, so `fn` must be a **module-level function of an importable
    module**. A lambda, a closure or a `__main__` function needs `tracer=MakeFxTracer()`. The default flip is therefore
    NOT a pure widening.
  - A graph-broken artifact **cannot be loaded in the process that captured it**: continuation names collide, and `load`
    raises a `PrecompileError` that says to use a fresh process.
  - The artifact is locked to the producing Python version and torch build.
  - A call no captured variant covers **raises** ("no captured variant") instead of silently serving or recompiling,
    because there is no compiler behind a source artifact.
  - **A call past `recompile_limit` runs eager and is absent from the artifact, and NO gate refuses it** (docstring at
    `torch/_precompile.py:433-436`). `require_complete` does not cover this. Check `summary()`.
- **Grad mode.** A Dynamo capture runs each call in the caller's grad mode and lowers a backward whenever grad is enabled.
  So a training step that calls `.backward()` is captured like any other call, and the served artifact accumulates `.grad`
  like eager.
- **Installed serving mode (LANDED 2026-10-11: #198523, #198556, #198557, #198908).** Before this, a capture whose graph
  break sat inside a function the entry CALLS (for example a child module's `forward`) was refused at write time ("cannot
  reach from the entry"). The standalone dispatcher binds only the resume names the entry's bytecode loads, and a callee
  that graph-breaks is its own frame, reached by an ordinary call. Now:
  - **Mode choice at render:** `unreachable = _unreachable_frames(frames)`; `mode = "installed" if unreachable else
    "standalone"` (`torch/_precompile.py:3051-3052`, helper `:2757`). An installed artifact writes
    `SERVING_MODE = "installed"`, `UNREACHABLE_WITHOUT_INSTALL` (`:2955`) and one opaque `_PACKAGE` blob (base64 pickle
    of the Dynamo cache entry plus backend artifacts) instead of `_FRAMES`/`_BACKENDS`/`_ENTRY_BINDING`. Older artifacts
    default to `"standalone"` (`:1942`).
  - **Serve path** `_build_installed_forward` (`torch/_precompile_driver.py:876`): import `fn` by module name, then
    `CompilePackage(fn, dynamo)` (`:957`, which checksums inlined sources and refuses changed ones), then
    `torch._dynamo.optimize(BACKEND, package=package)` under `caching_precompile=False` (`:984-987`), then by default bind
    `context.callback = _RefuseRecompileCallback(context.callback, eager)` BEFORE `context(fn)` captures it (`:1000`), then
    `package.install(...)`. This is the same install a warm `torch.compile` package load does.
  - **Eager-fallback frames (#201314, LANDED 10-19).** When Dynamo gives up on a frame
    during a capture, `convert_frame` calls `package.record_eager_fallback(code)` (`convert_frame.py:1848`, `:2537`).
    That sets `_DynamoCodeCacheEntry.eager_fallback` (`package.py:667`, `:1394-1399`), and the artifact lists the frame in
    `PrecompileSummary.eager_fallbacks`, marked `# eager fallback`. At serve time the installed driver passes the
    flagged, non-bypassed frames as `eager` (`_precompile_driver.py:998-1000`). `_RefuseRecompileCallback._serve_miss`
    then runs a miss of one of those frames eagerly, with a warning (`_warn_eager_fallback_miss`), instead of raising
    (`torch/_dynamo/eval_frame.py:377-407`). The standalone driver does the same (`_precompile_driver.py:794-795`).
    The capture ran those calls eagerly, so serving them eagerly reproduces the captured behaviour. A frame that
    overflowed `recompile_limit` is NOT treated this way: it stays a coverage gap.
  - **Refusal without global state (#198557):** this replaced a per-call `set_stance("fail_on_recompile")`, which
    mutated the process-global `_stance`. That made every other thread's `torch.compile` raise while a served call was
    in progress, and overlapping calls could restore the stance out of order. The refusal is now the context's own
    callback (`torch/_dynamo/eval_frame.py:377`, `_RefuseRecompileCallback`), and `_callback_from_stance` keeps it under every
    compiling stance (`eval_frame.py:410-417`). Load also REFUSES `compiled_autograd` (backward would compile through a fresh,
    non-refusing callback; `_precompile_driver.py:958-965`) and Dynamo-disabled processes (`:988-993`).
  - **One error contract (#198556):** failures to rebuild or install the package, including source drift, become
    `PrecompileError` (`:1003-1010`). By default (not under `allow_serve_time_compiles=True`) an uncovered call raises `_RecompileRefusedError`, which `forward` rethrows as the
    same "no captured variant" `PrecompileError` the standalone mode raises (`:1012-1023`). It is caught BY TYPE, no longer
    by matching message text.
  - **#198908 (standalone side):** a trivial non-entry record is rebuilt as plain Python only when a resume name reaches
    it (`_precompile_driver.py:686`, `:840`). Previously a callback the entry calls after `.backward()` that was defined
    in `__main__` made `load()` fail with an error blaming the entry.
  - **Same-process load is REFUSED (#198558, landed 10-12 in `torch/_precompile_driver.py`).** Dynamo's lookup checks
    precompile entries FIRST but falls back to ordinary cache entries on the same code object. So in a process that
    already compiled one of the target frames (the capturing process, or one that ran `torch.compile` first), a call the
    artifact does not cover would be served by the LIVE compile instead of raising, which gives false confidence.
    Before installing, `_build_installed_forward` lists the code objects `install()` targets and refuses with
    `PrecompileError` ("load this artifact in a fresh process") if any of them has `_debug_get_cache_entry_list` entries
    (`:966-976`). The check runs only at load, so compiling those frames AFTER load brings the fallback back. Still
    UNVERIFIED: whether a LATER unrelated `torch.compile` of the same
    function hits the installed entries.
  - **Opt-in serve-time compiles (#200835, LANDED 10-17, `torch/_precompile*.py`).** `load(...,
    allow_serve_time_compiles=True)` rewrites the emitted `_ALLOW_SERVE_TIME_COMPILES = False` line (`torch/_precompile.py:2896`)
    before exec (`torch/_precompile.py:3454-3462`; the driver declares the flag at `_precompile_driver.py:53`). When the flag is set, `_build_installed_forward` builds `optimize(BACKEND, package=None)` under
    `caching_precompile=False` and does not bind `_RefuseRecompileCallback` (`:984-1000`). Captured variants still serve
    first, and a miss compiles as ordinary `torch.compile` would. The result is recorded in no package, and the
    process-wide stance still applies. The default stays strict refusal.
- **Install-time skips are refcounted holds, not permanent `skip_code` (#200836, LANDED 10-17).** Previously
  `install()` called `eval_frame.skip_code(target_code)` for an entry with no guarded codes, and nothing undid it.
  Now `_update_skip_hold` (`package.py:1132`) keeps per-code holds in the process-global `_SKIP_HOLDS`
  (`:1129`). A code keeps the widest skip still held (SKIP callees if any holder is recursive) and returns to DEFAULT
  only when the last holder's `uninstall()` releases it (`:1529`). Holds are taken at `:1634-1636` for
  `entry.skip_recursive` (new field `:666`) or an empty-guard entry. A strategy set before install (e.g.
  `torch._dynamo.skip`) is NOT restored, because there is no getter. Capture side: `_CapturePackage`
  (`precompile_package.py:1679`) records `computing_frames` whenever a compile registers a backend id or a resume
  function, or reaches `output_graph`'s static-address-parameter bypass (`output_graph.py:2993`). A non-entry
  frame that never computed is rendered with no variants and `skip_recursive`, so it serves as plain Python. That
  covers `WeakKeyDictionary.__contains__` reached from a `disable(recursive=False)` helper, whose weakref guards
  cannot survive capture.
- **`___unnamed_scope_*` keys are re-bound at install (#200823, LANDED 10-17).** When Dynamo inlines a function whose
  `__globals__` belong to no module (a namedtuple `__new__`, or an `exec`-generated helper), it mints
  `___unnamed_scope_<id>_c<n>` into the frame module. The id is process-specific, so a fresh serving process
  missed every call. Now `InliningInstructionTranslator` records
  `AttrSource(funcvar.source, "__globals__")` in `unnamed_scope_sources`, but only when that source is
  global-rooted (`symbolic_convert.py:6417`). The map is carried on `OutputGraphGuardsState` (`output_graph.py:493`).
  `install()` evaluates the source with `Source.get_value` and binds the key with `record_only_if_new=True`
  (`package.py:1678-1699`). A source that does not resolve (local-rooted, or raising) stays unbound and still misses.
- **`bundled_autotune_remote_cache` is forced off around capture and install (#200832, LANDED 10-17).**
  `AutotuneCacheBundler` keeps one bundle per compile context and holds it open until the module's first call.
  Eager backward lowering (capture forces it) or post-compiling two or more backends in one context therefore hit
  `begin_compile called while a bundler is already active`. `_capture_config` patches the flag off
  (`CAPTURE_INDUCTOR_PATCH`, `precompile_package.py:131`, applied at `:236-243` with a TODO at `:233`; since #201940 a session whose Inductor
  options override it is refused), and `install()` does the same around each
  `after_deserialization()` (`package.py:1623`). Side effect: installed kernels' first-call autotune results are
  not uploaded as a bundle; per-kernel autotune caches still apply.
- **`precompile.no_compilation()` (LANDED 2026-10-15, #198942).** A process-wide, depth-counted policy
  (`torch/compiler/_no_compile.py:26`; the public wrapper is `torch/_precompile.py:3811`). The outermost enter exports
  `TORCH_PRECOMPILE_NO_COMPILATION=1` to child processes; the variable alone also enables it.
  `check_compilation_allowed` (`_no_compile.py:56`) raises `PrecompileError` at:
  - Dynamo graph compile (`convert_frame.py:1742`) and Inductor `compile_fx`;
  - an `AsyncCompile.triton` cache miss and Triton compile/autotune.
  It is never swallowed by `suppress_errors`, even wrapped in `BackendCompilerFailed`. Kernels already in the
  in-process kernel cache still launch. Loading via `triton.compile` counts as compilation even from Triton's disk
  cache, so a cold fresh-process replay needs the frozen static kernels a `DynamoTracer` capture now writes into
  `cache_path` (#198952-#198955, LANDED 10-15; see the runtime-dependency bullet below).
  Why: without it, a "zero serve-time compiles" replay re-benchmarked 2207 autotune candidates per rank.
- **A `disable(recursive=False)` frame no longer counts as a refused recompile (LANDED 2026-10-15, #198787).** It
  never gets a cache entry, so every call reached the refuse callback as a miss. Now `nonrecursive_disable_skip`
  (`convert_frame.py:406`) is shared between `convert_frame`'s own skip and `_RefuseRecompileCallback`, via its base
  `_FailOnRecompileCallback.__call__` (`eval_frame.py:332-335`, which checks exactly `sys._getframe(1)`). Its callees are still refused. This also fixes
  `set_stance("fail_on_recompile")`.
- **Strict `load` under `no_compilation()` (LANDED 2026-10-15, #198788).** `_runnable_from_pair` reads
  `strict = is_compilation_forbidden()` (`torch/_precompile.py:3896-3898`) and passes it to `_verified_cache_envelope`
  (`:3739`). Outside strict mode an unreadable envelope or a format/version mismatch still degrades to JIT from
  `python_code` with a warning; strict, each raises `PrecompileError` (`:3755-3762`, `:3796-3800`). A
  backend/tracer/code_hash mismatch raises in both modes (`:3773-3792`). Strict also refuses an Inductor pair with no
  cache artifact (`:3910-3913`), a `load_cache_artifacts` failure, and an empty hydration result (`:3924-3942`).
  Inductor side (`torch/_inductor/triton_bundler.py`):
  - a statically launchable autotuner whose cubin will not reload raises `PrecompileError` instead of warning
    (`load_autotuners`, `triton_bundler.py:247-256`);
  - `_check_existing_kernel` (`triton_bundler.py:367`, called from `read_and_emit` at `:448`/`:492`) demands that a kernel directory
    already on disk match the bundle BYTE FOR BYTE (`.json` payloads after the `[REPLACE]` path substitution).
    `read_and_emit` keeps existing files, and Triton would recompile over a partial or mismatched directory.
- **A `DynamoTracer` capture freezes its compiled kernels into `cache_path`; `load()` installs them (LANDED 10-15,
  #198952 Inductor groundwork, #198953 scope, #198954 Triton, #198955 C++).** There is no extra call on either side.
  - Scope: `capture_scope()` (`torch/compiler/_runtime_cache.py:609-634`) is a process-wide, pid-stamped scope (a
    forked child ignores the parent's, `:521-524`). Overlapping captures share it and are unsupported. While it is open,
    `AsyncCompile.triton` records every Triton kernel it hands out (`record_triton_kernel`, `:306`) and
    `CppCodeCache.load_async` records each C++ kernel's binary path and load thunk (`record_cpp_kernel`, `:256`).
    Since #198789/#201003 opening the scope also OWNS Triton's JIT cache (`_own_triton_cache`, `_runtime_cache.py:527`,
    called at `:508-511`): a fresh private `knobs.cache.dir` with `knobs.autotuning.cache` on (`:569-572`), and the
    in-memory `device_caches` of every live `JITFunction` and `cache` of every live autotuner are cleared, so kernels
    warmed up before the block compile and tune again into the capture's directory. All of it is restored when the last
    capture exits, with saved entries put back by `setdefault`. A user `TRITON_CACHE_DIR` is therefore not used inside the
    block. On a host with no active Triton driver it returns `None` and touches nothing.
  - Freeze: `_DynamoCapture._write` (`torch/_precompile.py:800-843`) hands `freeze_runtime_cache` (`_runtime_cache.py:670`)
    two closures. Under the scope's `freeze_lock` it forces every recorded C++ load, renders the snapshot, refuses a
    snapshot that already holds frozen artifacts (`:701-711`), and adds one `inductor_triton` and one `inductor_cpp`
    artifact, each keyed by the sha256 of its payload (`:722-731`), plus a `triton_runtime` artifact (the exported Triton
    JIT cache) when the scope owns one (`:717-721`). It raises if Triton's cache directory changed during the capture
    (`:687-688`). Then `write` goes through the existing atomic
    `_write_artifact` pair write. An Inductor capture with no cache artifact is refused (`_precompile.py:813-817`). Any freeze failure is
    `PrecompileError("could not freeze the runtime dependencies ...")`; only an `OSError` from the rewrite itself reads
    "could not write the artifact" (`_precompile.py:827-842`). It does not wait for compiles still running on other threads.
  - Triton: `_freeze_triton_kernel` (`_runtime_cache.py:447`) keeps the first instance with exactly one launcher whose compile result is a
    `StaticTritonCompileResult` and whose combo/coordinate-descent tuning finished (`_triton_export_rejection`, `:369-387`).
    It pickles a detached copy WITH its cubin bytes (`_retain_cubin`, `:437`).
  - C++ (#198955): binaries are frozen under a RELOCATABLE key (#202254, re-verified 11-03): source plus the build command with the torch
    trees rewritten by `codecache._relocatable_command_line` (`torch/_inductor/codecache.py:4312`; `relocatable_key` `:4180-4187`), so a replay
    finds the kernel on a host that installs torch elsewhere. The binary itself stays under CppCodeCache's host-path key
    (`_runtime_cache.py:53-55`). A recorded kernel with no binary on disk raises (`:295-303`). The frozen-kernel locks are `RLock`s
    (`:51`, `:57`; #202834) because `clear_caches()` can run from a `fresh_cache()` finalizer on a thread that already holds one.
  - Install: `load()` -> `torch.compiler.load_cache_artifacts` -> `populate_cache`. Each artifact re-checks its sha256 key
    and fills a PROCESS-WIDE frozen table (`:211-248`), registered through `torch/compiler/_cache.py:352-354`.
    `AsyncCompile.triton` consults it BEFORE the in-process kernel cache and before the no_compilation cache-miss check
    (`torch/_inductor/async_compile.py:569`, `:590`). `CppCodeCache` materializes a frozen binary at this host's cache
    path instead of building it: on replay it skips the build when `has_frozen_cpp_kernel(relocatable_key())` (`torch/_inductor/codecache.py:4209`) and
    restores under that key (`:4276`).
  - Contract: run every kernel the serving process needs INSIDE the block (`capture` docstring,
    `torch/_precompile.py:3995-3999`). On the serving side the frozen table only answers lookups made after `load`
    filled it, so whatever the process compiled (or had refused under `no_compilation()`) before `load` already went
    through the normal path: call `load` first (that ordering rule is PR prose, not a docstring). A frozen kernel
    serves every later compile of the same source until `fresh_cache()`/`clear_caches()` (`_runtime_cache.py:44-50`).
- **Per-kernel Triton export diagnostics (LANDED 10-15, #201000).** A source with no exportable instance raises
  `_UnresolvedTritonExport` (`_runtime_cache.py:358-366`), whose JSON report lists, per source, every rejected
  instance's reason (`launcher_count_not_one`, `non_static_compile_result`, `combo_autotuning_incomplete`,
  `coordinate_descent_tuning_incomplete`, `cubin_unavailable`) plus kernel name, compile id, direction, heuristic and
  launcher/compile-result types (`_triton_export_diagnostic`, `:390-417`). `_freeze_triton_kernels` gathers EVERY
  unresolved source before raising and emits them as the `precompile_triton_export_failures` structured-trace artifact
  (`:637-659`).
- **Triton on-disk JIT cache bundle (export LANDED 10-15 #199153; import #199154 and capture/load wiring #198789,
  #201003 LANDED 10-16/17).**
  `torch/compiler/_triton_runtime_cache.py:141` `export_runtime_cache` snapshots the committed entries of a capture-private,
  explicitly absolute `TRITON_CACHE_DIR` (`runtime_cache_root`, `:59`). It refuses a symlinked root and a custom cache
  manager, and takes kernel groups, native launcher modules and `.autotune.json` results. Each file carries a sha256;
  the header records the Triton build and Python ABI but deliberately NOT the GPU target (module docstring), and the
  source dir is marked with `.runtime_cache_bundle` (`:42`). **Now on the `capture`/`load` path:** `freeze_runtime_cache`
  exports it (`_runtime_cache.py:718`). `load` imports it through `TritonRuntimeCacheArtifact` (`_runtime_cache.py:161`,
  type `"triton_runtime"`), which sets `populate_first` because graph artifacts can launch Triton kernels as they load.
  It imports once per (artifact, cache root) per process. `import_runtime_cache` (`_triton_runtime_cache.py:396`)
  verifies the whole bundle (format, Triton build, Python ABI, platform, caller context, and every member's extent and
  SHA-256) before it writes anything. It stages entries, renames each cache-key directory into place, and commits a
  marker with a hard link (exclusive, so ranks importing different bundles fail after the first). A directory that
  holds anything else raises. The contract: run every Triton JIT kernel and autotuner the server needs inside the
  `capture()` block, and call `load()` before anything else compiles on each serving rank. A user's `@triton.jit` /
  `@triton.autotune` kernels (fbgemm, custom ops) then neither compile nor benchmark under `no_compilation()`.
  Non-strict fallback (#201001) and excluding Inductor's own kernels (#201002) are still open.
- **Inlined artifacts are exec'd from a cache FILE (LANDED 10-21, #200501 `d10d6194a2e`).** `_make_inlined_forward`
  (`torch/_precompile.py:3432`) runs the artifact's Python through `codecache.exec_from_cache_file`
  (`torch/_inductor/codecache.py:5111`; call at `_precompile.py:3464-3466`), which writes the code to an Inductor cache
  file keyed on the EXACT text (`get_hash(code, "exec_from_cache_file")`, `codecache.py:5117`) and compiles against that path with
  `__file__` set. Reason: `triton.jit` reads a module-level kernel's source back through `inspect`, which fails for
  code compiled from a `"<precompile>"` string, and a stripped key could point `inspect` at a stale file. The artifact
  headers now say `ns = runpy.run_path("this_file.py")` (`_precompile.py:1714`, `:2508`, `:2613`). The old
  `exec(open(...).read(), ns)` recipe still runs string-kernel artifacts but fails for module-level GPU kernels once
  the default flips. [10-22: the flip is now in main. #200502 (`3d3485473de`) relanded 10-21 with #200517/#200518,
  so the default python wrapper defines module-level kernels, and the `runpy.run_path` recipe is the only one that
  works for a GPU artifact. The C++/FX wrappers and the compile-time autotune block still use string kernels.
  10-23: all three were reverted again 10-22. #200502 ALONE relanded 10-23 (`8bf2072b6d5`), so the
  module-level default and the `runpy.run_path` rule still hold. 10-24: #200502 has survived more than 24h, and
  #200517/#200518 (preamble trimming: emit only the imports and bindings the finished module uses) relanded 10-24 03:05Z
  (`aea0979e046`, `e5bda6c0bd9`); whether they stuck is unchecked.]
- **Next (drafts, TENTATIVE):** the rest of the "[module-level kernels]" Inductor stack (#200519-#200522). Also the rest of the front-end ghstack
  (#200526; #198558, #198920, #199065 LANDED 10-12/13). #200551 (AOTAutograd: deserialized entries keep inlined
  saved-tensors hooks disabled) LANDED 10-16 (`ffa5d7a27f5`). Newer drafts (10-24): #201939/#201940 pin the capture's
  `triton.cudagraphs`/`cudagraph_trees` into the artifact (`CUDAGRAPH_CONFIG`) and add `capture(mode=, options=)`.

### Custom-op modules in artifacts (LANDED 2026-10-29/30, #202257 make_fx, #202258 Dynamo)

A fresh serving process used to fail with `AttributeError` on `torch.ops.<ns>.<op>` unless something else imported
the registering module. The artifact now records `CUSTOM_OP_MODULES` / `CUSTOM_OPS` / `CUSTOM_OP_KERNELS` and, at
load, imports those modules (best effort) and then CHECKS the ops and kernels, raising `PrecompileError` for anything
missing. For Dynamo captures the op set covers each served backend graph (`OutputGraph` calls
`package.add_backend_graph`, `output_graph.py:3001`), Inductor's generated forward/backward code, and every graph
break: `_record_graph_break_ops` (`symbolic_convert.py:1106`) walks the stack of the breaking instruction, reads lazy
items without realizing them (`peek_value`), and passes `OpOverload`/`OpOverloadPacket` leaves with their device
types to `package.add_graph_break_op` (no-op hooks on `CompilePackage`, `package.py:1418-1431`, gated by
`records_graph_break_ops`). Contract change: an op registered only AFTER `load` now fails the load. Graph-break ops
are kept only for compiles that recorded guarded code or fell back to eager, so a bypassed compile adds nothing.
**[10-31] #202259 (landed 10-30):** per-op classification moved into `_op_registration` (`torch/_precompile.py:2179`),
which returns `lazy` (torch ops defined only after a setup call, `_TORCH_LAZY_OPS` :2097, and `triton::` ops), `module`
(prims are found by identity among `_TORCH_PRIM_MODULES` :2089; ops made through torch's `Library` helpers map to the
module whose body called `torch.library.define`), `torch` (C++-registered, not recorded), or `unrecorded`. Lazy and
unrecorded ops log a capture-time warning. Kernel ownership is the module that CALLED the registration helper, not
the kernel function's `__module__`.

### Capture Inductor config (LANDED 2026-10-30, #202255, #201940, #202814)

- **`capture(..., mode=, options=)`** (`torch/_precompile.py:3956`) takes `torch.compile`'s meaning, parsed by
  `_TorchCompileInductorWrapper`. The options reach every graph the capture compiles, both steps of `compile_to_python`
  (step 1 now also runs under `STANDALONE_PYTHON_PINS`, so `fx_wrapper` is pinned off; aorenste found it silently wrong on
  aliased inputs), and serve-time misses through the recorded `INDUCTOR_OPTIONS`. `backend="eager"` with either is a
  `ValueError`; `mode="reduce-overhead"` stays refused until #201939.
- **Refused up front, not mid-capture:** `_check_capture_options` (`torch/_dynamo/precompile_package.py:138`) rejects
  `UNCACHED_INDUCTOR_OPTIONS` (`freezing`, `force_disable_caches`, `fx_wrapper`; :135): those compiles save no cache
  entry, and the artifact is built from cache entries. It also rejects anything that conflicts with `CAPTURE_INDUCTOR_PATCH` (:131).
- **Compile-time autotuning (#202255):** an `"inductor"` capture forces `triton.autotune_at_compile_time=True` and
  `triton.multi_kernel=0` via `_frozen_kernel_config()` (:98, applied in `_capture_config` :162). Reason: a capture lowers
  backwards no captured call runs, those kernels never tune to one launcher, and freezing refuses `launcher_count_not_one`.
  Trade-off: tuning uses synthetic size-hint inputs. It also fixed two Inductor wrapper `NameError`s under
  `autotune_at_compile_time` (multi-kernel defs, `raw_stream` in user-stream regions).
- **Serialized `TENSOR_MATCH` on fake Parameters (#202287, liangel-02):** `GuardsStatePickler.reducer_override`
  (`guards.py:5204`) records `nn.Parameter` for a fake carrying `_is_param` with no `pytype`, so a function cross-precompiled
  with a fake Parameter accepts the real one. Live `TENSOR_MATCH`/`TYPE_MATCH` are unchanged: they guard the live fake.

## Data flow (connections)

- guards: `serialize_guards` consumes `OutputGraph.dump_guards_state()` ->
  `OutputGraphGuardsState`; load reconstructs via `OutputGraphCommon`
  (`torch/_dynamo/output_graph.py:625`) fed to `CheckFunctionManager` - and note
  `CheckFunctionManager` now ASSERTS `isinstance(self.output_graph, OutputGraphCommon)` before
  serializing (`torch/_dynamo/guards.py:6100-6103`). The
  loaded `GuardManagerWrapper.root` is the same C++ `RootGuardManager` the normal
  path builds - install just wires it into `precompile_entries` instead of a
  `CacheEntry`. `local_state` is captured as `self.guard_manager.root.get_local_state()`
  (`torch/_dynamo/guards.py:6292`) and replayed as the `guard_build_local_state=` ctor argument
  (`torch/_dynamo/guards.py:5903`, stored `:5927`, consumed `:6307`), fed from the load side at
  `package.py:546`. See guards.md.
- recompilation: the loaded precompile entry is checked ahead of **every** in-process
  `CacheEntry` bucket (`torch/csrc/dynamo/extra_state.cpp:361-366`); it obeys the same
  guard-pass-or-miss contract. On guard miss Dynamo recompiles normally and (if
  caching_precompile) `record_package` folds the new result back into the same
  `source_id` bucket.
- backends / AOTAutograd: backend outputs ride separately as
  `BackendCacheArtifact`s through `PrecompileContext`, re-materialized by
  `after_deserialization()` at install; missing backend => code entry bypassed.

## Invariants / footguns

- `source_id` = sha256(qualname + firstlineno) only (`:1727`); two
  distinct fns sharing qualname+lineno collide. Content changes are NOT in the
  key - they are caught only by `InlinedSource` checksums at load
  (the "Source code changes detected" raise in `initialize`, `:1222-1225`), and only
  for inlined user sources actually recorded.
- Version/system pinning is strict: differing python/torch/toolkit/triton/GPU
  raises at `initialize` (`:1217`) -> `check_versions` (`:992`).
- First `self._codes` entry MUST be the innermost fn's `__code__` (asserted in
  `validate`, `:1497`); load rebuilds it from `dynamo.codes[0]`.
- ID_MATCH and other identity/version guards are unpackageable
  (`torch/_dynamo/guards.py:6134-6143`) **UNLESS portable** (since 10-14 an identity guard on an object
  that unpickles by reference is kept, `:6160-6165`, and a CLOSURE_MATCH/ID_MATCH on a module function or class-bound
  builtin is rewritten by value) - see Serializability constraints. A function relying on a non-portable one (e.g.
  specialized nn modules after a graph break) will PackageError or be bypassed. **But TYPE_MATCH and BUILTIN_MATCH are
  EXEMPT from both the type and the derived-type check** even though BUILTIN_MATCH derives ID_MATCH -
  see Serializability constraints.
- Precompile entries are checked BEFORE normal cache entries - and, since `lookup()` gained
  `isolate_recompiles_id`, before **any** bucket, isolated or default - and are NOT
  LRU-reordered among the normal buckets; only the first is eligible for the
  guardless fast path (`torch/csrc/dynamo/extra_state.cpp:361-366`, `:302-312`). Order of
  installation therefore matters.
- `install()` mutates module globals (compiled/resume fns, imports, backends) and
  must be paired with `uninstall()` (which also `_reset_precompile_entries`);
  double-install without uninstall would leak globals - `install` calls
  `uninstall` first (`package.py:1548`). `uninstall`'s global removal is
  `module.__dict__.pop(name, None)` (`:1526`) - the default is load-bearing (a name a
  `CleanupHook` already removed must not `KeyError`), added by #191128. **And since the
  `record_only_if_new` change, `uninstall` removes only names `install` RECORDED, which deliberately
  excludes an import alias or (#200823) `___unnamed_scope_*` key that was already bound** - because a loaded
  aot_compile artifact's guards may hold that binding by reference.
- Backends installed wrapped in `torch._dynamo.disable` (`:1629`) so the
  restored compiled fn is never itself re-traced. **A backend id an un-bypassed entry names that is
  absent from the `backends` dict passed to `install()` is now a `RuntimeError` (`:1607-1610`)** -
  this narrows the "a missing backend never fails the load" footgun below to the SAVE path only.
- **`CleanupHook` global ownership is TOKEN-based, not value-based** (since #191128,
  landed 07-31). `output_graph` installs generated globals via `CleanupHook.create`
  (`utils.py:2618`), keyed in `CleanupManager` on the transformed code object, so the
  global drops when that code object is collected. But `CompilePackage` serializes
  names DETERMINISTICALLY, so a package installed after `torch._dynamo.reset()` binds
  exactly the names an earlier compile in the same process used; when the stale
  pre-reset code object is finally GC'd its hook would delete a binding `install()`
  now owns -> `NameError: __compiled_fn_N_<uuid> is not defined`. Fix: `create` stamps
  a fresh `token` into a `_cleanup_owners[(id(scope), name)]` map (`utils.py:2589` decl,
  stamped at `:2624`) and
  `__call__` (`:2600`) pops+compares it, returning early if it no longer owns the name
  (`:2610-2611`); `CompilePackage` calls `CleanupHook.disown` (`utils.py:2628-2633`) at every
  point it takes over a name - in package.py there are TWO such sites: `_install_global`
  (`package.py:1513`, covering compiled/resume fns and imports) and the builtins-dict branch inside
  `install` (`package.py:1652`); tree-wide count below. The second one
  is the subtle one and exists precisely because the value is often left UNWRITTEN.
  A VALUE comparison is NOT sufficient - the builtins-dict global
  (`install_builtins_dict_in_fglobals`) is deliberately left unwritten when the
  existing value already matches, so a stale hook's value check would still succeed
  and delete it. Timing-dependent, so it surfaces as a FLAKE, and is likelier on
  free-threaded builds where deferred refcounting delays collection. Also closed a
  latent `KeyError` in `uninstall()` (`module.__dict__.pop` now takes a default). The
  token design also drops the hook's former strong reference to the installed value.
  **Tree-wide there are FIVE `disown` sites (counted 2026-10-16):** the two in `package.py`,
  `torch/_dynamo/aot_compile.py:946` (per guard-scope name) and `:954` (the builtins key), i.e. the
  serve path takes over the same names by the same mechanism, and the standalone serve path's `_seed`
  (`torch/_precompile_driver.py:650`), which disowns each name it binds into a frame's module scope. Cited line numbers: `CleanupHook` class
  `torch/_dynamo/utils.py:2593`, `_cleanup_owners` `:2589`, `__call__` `:2600` (token compare `:2610`),
  `create` `:2618` (stamp `:2624`), `disown` `:2628`.
- A missing backend at SAVE time does not fail the load - `PrecompileCacheEntry.from_cache_entry`
  (`package.py:1039`) marks the code entry `bypassed`, so a "loaded" package can still fall back to eager for
  some frames. Check `dynamo_cache_bypass` / `dynamo_cache_exception` structured
  artifacts. **Two refinements:** the bypass is entry-wide, not
  per-variant - `initialize` then drops that entry's guarded codes and backend ids entirely, "every
  variant of that code object included" (`_DynamoCodeCacheEntry` docstring, `:623-633`,
  `TODO(#196773)`); and at INSTALL time the same situation is instead a `RuntimeError` (`:1607-1610`).

## Open questions

- Exact `PrecompileEntry` MRU/eviction interaction with the normal
  `cache_entry_map` when both exist for one code object (does a normal recompile
  ever supersede a stale precompile entry?) - only lookup-order read here.
  UNVERIFIED
- `BundledAOTAutogradCacheArtifact.after_deserialization` internals (how Inductor
  output is rehydrated) are in the AOTAutograd/inductor cache, not read here.
  UNVERIFIED
- **What state `local_state` carries (resolved 2026-10-16).** It is captured via
  `guard_manager.root.get_local_state()` (`torch/_dynamo/guards.py:6292`, C++ `RootGuardManager::get_local_state`,
  `torch/csrc/dynamo/guards.cpp:4491`) and replayed as `guard_build_local_state` (`package.py:546` ->
  `torch/_dynamo/guards.py:5903`). It is a C++ `LocalState` (`torch/csrc/dynamo/guards.h:29`): the TLS
  `dispatch_modifier` (included/excluded local dispatch-key sets), `override_dispatch_key_set`, `grad_mode_enabled` and
  `should_mask_python_keys`. It pickles as a 5-tuple of those raw values (`torch/csrc/dynamo/guards.cpp:7902-7915`), and
  tensor checks compare against it (`TensorCheck::check(const LocalState&, ...)`, `guards.cpp:271`). So it carries the
  dispatch-key and grad-mode context the TENSOR_MATCH guards were built under.
- Why does `install` need `input_codes.add(target_code)` (`package.py:1605`)? Read as
  "account for the code object like a compiled frame", but the exact consumer of the
  `input_codes` Tracker on the precompile path is untraced. Partial lead:
  `torch/_dynamo/__init__.py:213` sums `input_codes.seen + output_codes.seen`, and
  `torch/_dynamo/__init__.py:155` clears it on reset, so at least one consumer is the reset/accounting
  path. UNVERIFIED
- **NEW 2026-09-19: do the two precompile guard filters need to agree, and which one is authoritative?**
  `default_guard_filter_fn` (`torch/_dynamo/precompile_package.py:320`) and the in-tree
  `caching_precompile` filter (`torch/_dynamo/guards.py:5935`) drop different sets (since #199881 they at least share
  the TYPE_MATCH/BUILTIN_MATCH exemption), and the
  `DICT_KEYS_MATCH`->`DICT_VERSION` promotion they disagree about is an acknowledged
  `CheckFunctionManager` artifact with no fix PR. UNVERIFIED which set is correct.
- **NEW 2026-09-19: does `bypass_current_compile`'s "an earlier compile's guarded codes stay
  installable" hold once an entry has been round-tripped?** The save-time missing-backend path drops
  ALL of an entry's guarded codes (`TODO(#196773)`), so the granularity the in-memory path preserves is
  discarded at write time for a different reason. Whether any test covers the combination is untraced.
  UNVERIFIED
