# PGO (profile-guided optimization)

> How Dynamo persists per-code-object "frame state" (observed tensor sizes /
> scalar values) across compiles AND across process runs, so a dim that changed
> size before is made DYNAMIC up front on the next compile -- skipping the
> static-first / recompile-on-change cycle. This is the *policy memory* behind
> automatic-dynamic; the per-dim DimDynamic decision it feeds is documented in
> `dynamic-shapes.md` (not repeated), and the recompile-loop framing is in
> `recompilation.md` (this doc goes DEEPER on the pgo.py data model + caches).
> File: `torch/_dynamo/pgo.py`. Consumer boundary:
> `torch/_dynamo/variables/builder.py`. Callers: `torch/_dynamo/convert_frame.py`.

## Purpose

By default a dim is STATIC on first compile (`assume_static_by_default`); a later
call with a different size fails the size guard and recompiles. Automatic-dynamic
promotes such a dim to DYNAMIC so one artifact covers many sizes -- but that
promotion only helps if it *survives*. PGO is the persistence layer: it records,
per code object, per input source, the sizes/scalars seen, merges observations
into a semilattice, and reloads them at process start from a local or remote
cache. So a warm restart of a training job starts dynamic on the dims that
wobbled last time instead of paying the recompile again (module docstring
`pgo.py:1-10`; design note `pgo.py:64-70`).

Enabled by `config.automatic_dynamic_shapes` (default on,
`torch/_dynamo/config.py:187`). Local cache gated by
`automatic_dynamic_local_pgo` (default True, `config.py:860`); remote by
`automatic_dynamic_remote_pgo` (tristate env, `config.py:867`).

_Last verified against `f7129586a84` (2026-10-03); line numbers drift, re-verify before quoting._

## Changes as of 2026-10-03

- The `specialize_int` comment now states that `specialize_int=True` means ints are NEVER made
  dynamic by automatic dynamic (`config.py:152-157`).
- **`torch.compiler.config.static_sources` / `TORCH_COMPILE_STATIC_SOURCES`** (#193626,
  `torch/compiler/config.py:195-216`; helpers `get_static_sources` / `is_static_source`
  `builder.py:4672-4709`) - the inverse of dynamic-sources, built for "PGO / automatic dynamic
  made this dynamic and it hurts". Same exact/regex/`:N` syntax. Beats PGO, dynamic-values,
  `dynamic=True`, dynamic- and unbacked-sources; loses to explicit `mark_dynamic`/`mark_unbacked`.
- The source/value overrides became a single precedence chain (static > dynamic > unbacked >
  dynamic-values) for tensors (`builder.py:4966-4993`) and ints (`builder.py:2880-2902`); a dim in
  both dynamic- and unbacked-sources is now DYNAMIC, not UNBACKED. Details in the consumer
  section below.
- Adjacent (#194091 relanded as ed7b3507a99): `maybe_mark_dynamic` can carry a min/max range;
  such a weakly-marked dim gets `StrictMinMaxConstraint(warn_only=True)` instead of taking the
  automatic-dynamic branch (`builder.py:5063-5082`), and weakly-marked dims no longer record the
  `dynamo.automatic_dynamic_shapes` feature-use flag (`builder.py:5086-5091`) - so that
  telemetry now under-counts "dynamic because of a hint", by design.

## The frame-state data model (file:line)

Global in-memory store, one per process, never GC'd (leak-on-purpose, comment
`pgo.py:64-70`):
- `_CODE_STATE: defaultdict[CodeId, CodeState] | None` (`pgo.py:199`) -- the live
  state. `_INIT_CODE_STATE` (`pgo.py:198`) is a deep copy snapshot taken at load
  (`hit`, `pgo.py:810`) used to skip no-op writes in `put_code_state`.
- Reset only by `reset_code_state` (`pgo.py:1089`, sets both to None), called from
  `torch._dynamo.reset` (`torch/_dynamo/__init__.py:156`, :211). Does NOT delete on-disk state (comment `pgo.py:1088`).

`CodeId` (`pgo.py:142`, frozen dataclass) identifies a code object by
`(filename, firstlineno, name, file_hash, closure_hash)` -- but `__eq__`/`__hash__`
(`pgo.py:157-169`) deliberately EXCLUDE `filename`, using `file_hash` instead, so
a job restart that copies the code to a new path still matches (comment
`pgo.py:147-154`). `file_hash` = crc32 of file contents, memoized
(`_hash_containing_file`, `pgo.py:115-125`; falls back to the path string if the
file is missing). `closure_hash` hashes each cell's `__code__` if callable, else
None (`_get_cell_hash_content` / `_get_closure_content`, `pgo.py:128-139`).
`CodeId.make(code, closure)` (`pgo.py:174-188`).

`CodeState` (`pgo.py:191`): a single field
`automatic_dynamic: defaultdict[str, FrameStateSizeEntry]` (`pgo.py:193-195`)
mapping an input *source name* (e.g. `L['x']`) -> its merged observation.

`FrameStateSizeEntry` (`pgo.py:252`) -- the observation for one source. Fields:
- `scalar: int | AutoDynamic | AutoUnset` (`pgo.py:254`) -- for int-scalar inputs.
- `size: AutoDynamic | AutoUnset | tuple[int | AutoDynamic, ...]` (`pgo.py:257`) --
  per-dim; a dim is `auto_dynamic` once it has wobbled.
- `stride: ... | tuple[int | AutoDynamic | InferStride, ...]` (`pgo.py:260`).
- `excluded_sizes: tuple[int | None, ...] | None` (`pgo.py:263`, `compare=False`)
  and `excluded_scalar: int | None` (`pgo.py:266`, `compare=False`) -- the
  just-static value at the moment of a dim/scalar transition, used to build an
  exclusion guard (see below). `compare=False` so they don't affect
  `_CODE_STATE == _INIT_CODE_STATE` equality.

This is a bounded **semilattice** over each atom:
- `AutoUnset` (`pgo.py:228`, singleton `auto_unset` :237) = bottom / "don't know".
- `AutoDynamic` (`pgo.py:240`, singleton `auto_dynamic` :249) = top / "dynamic".
- `_merge_atom` (`pgo.py:368-376`): unset merges to the other; if either is
  `auto_dynamic` OR the two concrete values differ -> `auto_dynamic`; equal ->
  keep the value. `_merge_atom_tup` (`pgo.py:378-392`): tuple-wise merge; length
  mismatch (dimensionality change) -> `auto_dynamic` for the whole thing.
- `__ior__` (`pgo.py:394-423`) is the merge/join: merges size, scalar, stride.
  When a `size` tuple actually changes it stashes the old concrete dims into
  `excluded_sizes` (`pgo.py:402-406`); when no transition, clears stale
  `excluded_sizes` (:407-408). Same for `excluded_scalar` on scalar transition
  (:413-420).
- `InferStride(dim)` (`pgo.py:204`) represents `stride[dim]*size[dim]` so the
  contiguity relationship survives the join instead of degrading two related
  strides into unrelated symbols (docstring :206-220).

Constructors: `make_scalar` (size/stride forced `auto_dynamic`, `pgo.py:346-348`),
`make_tensor` (`pgo.py:350-358`), `make_size` (`pgo.py:360-366`). `_munge_symint`
(`pgo.py:342-344`) maps any `SymInt` -> `auto_dynamic` (a pre-symbolic input dim
is treated as already dynamic). `__post_init__` asserts no raw `SymInt` leaks into
scalar/size/stride (`pgo.py:297-307`).

Readers used by the consumer: `is_size_dynamic(dim)` (`pgo.py:309-314`: True if
size is `auto_dynamic` or that dim is `auto_dynamic`; `auto_unset` -> False) and
`is_stride_dynamic(dim)` (`pgo.py:316-340`: only ever True when *all* sizes are
static ints -- deliberately conservative, comment :318-331). `render()`
(`pgo.py:268-295`) prints e.g. `tensor size=[2, ?] stride=[?, 1]` (`?` =
auto_dynamic) for logs/tlparse.

## get/put code state + local vs remote cache (file:line)

Merge into the live store during tracing:
- `update_automatic_dynamic` (`pgo.py:426`) is the core: `code_id =
  CodeId.make(tx.f_code, tx.closure)` (:433), `frame_state = get_code_state()[code_id]`
  (:434). When `automatic_dynamic_shapes` on: `mut_entry = frame_state.automatic_dynamic[name]; mut_entry |= entry`
  (:437-439) -- the `|=` is the promotion. Rest of the branch is logging
  (`symbolic_shape_log` "marking %s as dynamic (from automatic dynamic/PGO)" +
  `CompileEventLogger.instant("automatic_dynamic", ...)`, :443-527). When OFF: it
  OVERWRITES rather than merges (`pgo.py:528-537`), so no cross-call dynamism.
- `process_automatic_dynamic` (`pgo.py:542`) wraps it with distributed handling:
  no `tx.distributed_state` -> just `update_automatic_dynamic` (:549-555);
  preflight (`all_states is None`) -> pretend static, store local only, for speed
  (:556-571); post compiler-collective -> replay every rank's entry for `name` via
  `update_automatic_dynamic` (:572-588). This is called from the builder (below).

Cache key (`pgo.py:602`, `get_cache_key`): requires a `job_id`.
`torch.compiler.config.job_id` (user, but `mast:` prefix is reserved ->
`ReservedWorkflowIdUserError`, :612-619) else auto MAST name:version
(`get_mast_job_name_version`, :621-623), else None (=> no persistence). Wrapped by
`format_cache_key` (`pgo.py:591-599`) as `f"{key}:{rank}:{tag}"` -- ALWAYS
per-rank (`dist.get_rank()`), so ranks do NOT share cache files (design rationale
:82-112: use compiler collectives to share across ranks, use PGO cache to persist
per-rank across attempts). `force_disable_caches` -> None (:604-608).

Read path -- `get_code_state()` (`pgo.py:939`): returns `_CODE_STATE` if already
loaded; else inits `defaultdict(CodeState)` (:945), gets cache_key (None ->
return empty, :947-949), then tries local, then remote, then optional extra:
- Local: `get_local_code_state(cache_key)` (`pgo.py:814`). Path from
  `code_state_path` (`pgo.py:639`): gated on `automatic_dynamic_local_pgo`
  (:640-642), file `cache_dir()/dynamo/code_state_<sanitized key>.pkl` (:644-647).
  `pickle.loads` the file, no read lock (writes are atomic, comment :822-823), and
  calls `hit()` (:837). Records a `PGOCacheArtifact` for mega-cache (:834).
- Remote: `get_remote_code_state(cache_key)` (`pgo.py:884`), only if local missed
  (:955-956). `get_remote_cache()` (:673) -> `create_cache("dynamo-pgo", ...)`,
  gated by `should_use_remote_dynamo_pgo_cache()` (:650-670: config tristate,
  fbcode-only, justknob `REMOTE_CACHE_VERSION`). Payload is base64+pickle inside a
  JSON blob (`lookup_remote_cache_entry`, :841-881). On hit sets `_CODE_STATE` and
  calls `hit()` (:895-897).
- Extra sticky read: if still empty and `pgo_extra_read_key` set
  (`compiler/config.py:78`), `get_extra_remote_code_state` merges an additional
  profile (`pgo.py:901-936,959-965`).
- `hit(key, ty)` (`pgo.py:797`) logs, emits a `get_{ty}_code_state` structured
  artifact (rendered via `render_code_state`), `set_feature_use("pgo", True)`, and
  snapshots `_INIT_CODE_STATE = deepcopy(_CODE_STATE)` (:810).

Write path -- `put_code_state()` (`pgo.py:974`), called from `_compile` only on
compile SUCCESS (incl. graph-break partial graphs) (`convert_frame.py:2187`,
rationale comment :2178-2186). Skips if never initialized (:975-977), if
`_CODE_STATE == _INIT_CODE_STATE` (no change, :979-981; why `excluded_*` are
`compare=False`), or if no cache_key (:983-986). Else
`put_local_code_state` + `put_remote_code_state` (+ optional
`pgo_extra_write_key`, :990-993).
- `put_local_code_state` (`pgo.py:1021`): `pickle.dumps(_CODE_STATE)` ->
  `write_local_impl` (:996) atomic write (tmp file + `FileLock` +
  `os.replace`, :1005-1018).
- `put_remote_code_state` (`pgo.py:1048`): base64(pickle) into JSON, `remote_cache.put`.
Both emit `put_*_code_state` structured artifacts.

Mega-cache bridge: `PGOCacheArtifact` (`pgo.py:765`, registered) lets a bundled
cache repopulate local PGO; `_rewrite_cache_key_for_mega_cache` (:782-794)
retargets a `mast:` key to the current job so a bundle from job A seeds job B.

## How it drives automatic-dynamic (cross-ref dynamic-shapes)

The consumer is `builder._automatic_dynamic` (`builder.py:4749`); full DimDynamic
logic is in `dynamic-shapes.md`. PGO's touch points:

- Tensors: `record_automatic_dynamic(tx, name, e)` (`builder.py:4594`) computes an
  InferStride-normalized `FrameStateSizeEntry.make_tensor(size, stride)` (mirrors
  ShapeEnv stride inference) and calls `process_automatic_dynamic`
  (`builder.py:4617`). Called at `builder.py:4869`, AFTER the forced-static
  fast path (`builder.py:4853-4866`, gated on `config._dynamic_shapes_spec is None and
  static_shapes and not is_dynamic_source(name)`) so forced-static tensors (params,
  nn.module props) don't pollute frame_state (comment :4846-4852, which now names the
  consumer that depends on it: `test_pgo_dynamic_params` relies on the progressive
  warm-up this preserves).
- Per dim: `automatic_dynamic_size = config.automatic_dynamic_shapes and
  frame_state_entry.is_size_dynamic(i)` (`builder.py:4956-4958`); analogous stride
  (:4962-4964). If True and not `marked_static`, the dim gets
  `RelaxedUnspecConstraint(warn_only=True)` (:5085-5095) and resolves to
  `get_automatic_dynamic_shapes_mark_as()` (DYNAMIC or UNBACKED per
  `automatic_dynamic_shapes_mark_as`, `config.py:192`) at :5121 (helper defined at
  `builder.py:4503`). That is the exact bit that flips a dim from STATIC to DYNAMIC on
  the recompile.
- A `mark_dynamic` / dynamic-source dim also writes its dynamism back into
  frame_state via `frame_state_entry |= make_size(...)` (`builder.py:4941-4953`),
  so a user marking is persisted into PGO too.
- Scalars: `wrap_symint` calls `process_automatic_dynamic(... make_scalar(value))`
  (`builder.py:3495-3500`); `frame_state_entry.scalar is auto_dynamic` +
  `automatic_dynamic_shapes` -> dynamic scalar (:3508-3515), else CONSTANT_MATCH'd
  constant (:3526-3532). A second call site is `wrap_symfloat` (`builder.py:3606-3612`) -
  FLOAT scalars, not a size-like path; it
  specializes unless `frame_state_entry.scalar is auto_dynamic` under
  `assume_static_by_default` (:3628-3631). A THIRD lives on the int-specialization path
  (`is_int_specialization_case`, `builder.py:2925-2930`) - that one records the observation and then still installs
  `EQUALS_MATCH`, i.e. it feeds PGO for a future run while specializing this one.
  All three now pass `is_unspecialized_nn_module=self.source.guard_source.
  is_unspecialized_nn_module()`; the kwarg exists on both `process_automatic_dynamic`
  (`pgo.py:542-548`) and `update_automatic_dynamic` (`pgo.py:426-432`).
- **NEW 2026-08-04 - the source-list overrides are now PER-DIM, and there
  are three of them, not one.** `is_dynamic_source(source_name, dim=None)`
  (`builder.py:4571`) takes an optional dim: entries in the dynamic-sources list may
  carry a `:dim` qualifier (rendered `f"{pattern}:{pat_dim}"`), and the function matches
  when `dim is None or pat_dim is None or pat_dim == dim` - so `dim=None` means "dynamic
  at all?" (used by the forced-static early return and by non-tensor int sources, which
  have no dim) while `dim=i` means "dynamic at THIS dim". List parsed by
  `get_dynamic_sources` (`builder.py:4536`) into `list[tuple[str, int | None]]`.
  Siblings, consulted right after the PGO-derived value and able to force
  `automatic_dynamic_size = True` regardless of what PGO learned (`builder.py:4966-4993`):
  - `is_dynamic_value(value)` (`builder.py:4735`, list via `get_dynamic_values` :4717) -
    keyed on the SIZE VALUE, not the source name, so "any dim that is currently 128 is
    dynamic". Also applied to int scalars at :2896-2902.
  - `is_unbacked_source(source_name, dim=None)` (`builder.py:4652`, list via
    `get_unbacked_sources` :4632) - same per-dim shape, routes to UNBACKED instead of
    DYNAMIC via `unbacked_via_source` (:4984, consumed :5109; scalar path :2891-2895).
  - **Changed 2026-10-03 (#193626):** these are now ONE `if/elif` chain, not independent
    `if`s, with a FOURTH list on top: precedence is static-sources > dynamic-sources >
    unbacked-sources > dynamic-values (comment + chain `builder.py:4966-4993`; same order
    for ints `builder.py:2880-2902`). So a dim listed in BOTH dynamic- and unbacked-sources
    is now DYNAMIC (was UNBACKED before #193626, when `is_unbacked_source` was re-checked at
    the final DimDynamic pick), and for ints unbacked-sources now beats dynamic-values.
    Matching for all three source lists is shared in `_match_source_list` (:4556-4568,
    exact name OR `re.match` regex, plus the `:N` dim filter).
  Consequence worth holding: PGO is no longer the only input to the per-dim decision;
  four user-supplied lists sit ABOVE it, one keys on values rather than sources, and one
  (static-sources) pushes the OTHER way. When "PGO says static but the dim came out
  dynamic" (or vice versa), check these first.
- Exclusion guard (config `automatic_dynamic_exclusion_guard`, default False,
  `config.py:212`): `frame_state_entry.excluded_sizes` is threaded into the
  `StatefulSymbolicContext` (`builder.py:5155`) and `excluded_scalar` into
  `create_unspecified_symint_and_symbol(excluded_value=...)`
  (`builder.py:3534-3545`). Intent: when a dim goes dynamic, reject the prior
  static value so those inputs still hit the older, more specialized static cache
  entry instead of the new dynamic one (comment `pgo.py:394-400`,
  `config.py:194-211`). The config comment states a REAL LIMIT: the
  graph-selection invariant holds only while recompiles are caused by the same
  variable being seen with different static values (progressive dynamism); a
  recompile for an unrelated reason (a non-shape guard failure) **clears the exclusion
  state for that entry**, and the mechanism explicitly does NOT cover data-dependent
  branching (`if x.size(0) > k`) or graph breaks. Downstream guard emission still not
  traced here -- UNVERIFIED (also open in `dynamic-shapes.md` / `recompilation.md`).
- Also new on the consumer side (adjacent, not PGO): `config._dynamic_shapes_spec`
  (ShapesSpec) splits by input kind. The spec path does NOT bypass `_automatic_dynamic`
  entirely: the `wrap_tensor` comment (`builder.py:3016-3020`) says that when a spec is set,
  `wrap_tensor` SKIPS its
  constant-freezing fast paths precisely so the tensor DOES reach `_automatic_dynamic`,
  where the spec is applied. Actual behavior:
  - INTS: `wrap_literal`'s spec branch (`builder.py:2852-2878`) returns a constant or an
    UNBACKED symint (`IntVar`) before any `process_automatic_dynamic` call - no PGO feed,
    no PGO consult.
  - TENSORS: `_automatic_dynamic` skips the forced-static fast path (gated on
    `_dynamic_shapes_spec is None`, :4854), runs `record_automatic_dynamic` (:4869, so
    PGO still RECORDS the observation), then returns `_symbolic_context_from_shapes_spec`
    (:4907-4914) BEFORE the per-dim loop - PGO learns but does not influence the dims.

Dynamic whitelist telemetry: `log_frame_dynamic_whitelist(code)`
(`pgo.py:715`, called `convert_frame.py:2193`) collects sources that are
`auto_dynamic` (`_collect_dynamic_sources`, :687-697) and reports them plus a
`missing_whitelist` (sources dynamic in PGO but not in the
`torch.compiler.config.dynamic_sources` list, via `is_dynamic_source`,
`builder.py:4571`). `render_code_state` (`pgo.py:745`) additionally prints a
`TORCH_COMPILE_DYNAMIC_SOURCES="..."` hint so users can pin dims dynamic from
the start. `_log_size_mismatch_recompile` (`pgo.py:731`) adds a one-shot mlhub
insight when a recompile reason contains "size mismatch at index"
(`convert_frame.py:2194-2195`).

## Data flow (connections)

- **dynamic-shapes** (`dynamic-shapes.md`): PGO supplies `is_size_dynamic` /
  `is_stride_dynamic` and `excluded_sizes` to `_automatic_dynamic`; that file owns
  the STATIC/DUCK/DYNAMIC/UNBACKED decision and the ShapeEnv boundary. PGO does
  NOT allocate symbols or emit shape guards -- it only changes which DimDynamic is
  chosen.
- **recompilation** (`recompilation.md`): PGO is loaded lazily via
  `get_code_state()` during tracing and written by `put_code_state()` from
  `_compile` on success (`convert_frame.py:2187`). The size-guard failure that
  triggers a recompile is what causes the differing observation whose `|=` merge
  turns the dim dynamic next time. 0/1 specialization is separate (ShapeEnv, not
  PGO).
- **symbolic-convert**: `process_automatic_dynamic` runs during tracing via the
  `tx` (needs `tx.f_code`, `tx.closure`, `tx.distributed_state`).
- **caching/mega-cache**: `PGOCacheArtifact` (`pgo.py:765`) participates in the
  bundled cache; structured artifacts (`get_/put_*_code_state`) surface state in
  tlparse.

## Invariants / footguns

- Persistence REQUIRES a `job_id` (or auto MAST name:version). No job_id =>
  `get_cache_key()` None => in-memory only for the process, nothing survives a
  restart (`pgo.py:602-625`, `get_code_state` :947-949). This is the #1 reason
  "PGO didn't help across runs."
- The inverse footgun (code-read, 2026-10-25): the auto key is per MAST
  job NAME:VERSION (`pgo.py:621-623`), not per process or per run. So N independent runs launched inside ONE
  MAST job share one profile. Run 1's automatic-dynamic decisions, which are monotone
  toward dynamic (see below), seed every later run. Because the merge is monotone, this cannot self-heal.
  Fix: give each run its own
  `torch.compiler.config.job_id` (`TORCH_COMPILE_JOB_ID`); a `mast:` prefix is rejected (`:612-618`). Keep
  restart attempts on the same key so they inherit their own profile.
- `CodeId` intentionally ignores the filename (matches on content hash) so
  relocated code across job attempts still matches (`pgo.py:157-169`); but a
  content change to the file flips `file_hash` and orphans the old profile.
- Cache is ALWAYS per-rank (`format_cache_key` bakes in `dist.get_rank()`,
  `pgo.py:591-599`); ranks share dynamism via compiler collectives at trace time
  (`process_automatic_dynamic` :572-588), NOT via the cache.
- `_CODE_STATE` is never GC'd and only `torch._dynamo.reset` clears it in memory
  (`pgo.py:1089`); it does not delete the on-disk pkl (comment :1088).
- Merge is monotone toward dynamic: once a dim/scalar is `auto_dynamic` it never
  goes back to a concrete value (`_merge_atom`, `pgo.py:368-376`). Dimensionality
  change (length mismatch) collapses the whole size/stride to `auto_dynamic`
  (`_merge_atom_tup` :390-391).
- `put_code_state` only writes on compile SUCCESS (incl. graph-break partial
  compiles) and skips when unchanged; a hard compile failure does NOT persist
  (`convert_frame.py:2178-2187`).
- With `automatic_dynamic_shapes=False`, `update_automatic_dynamic` OVERWRITES
  instead of merging (`pgo.py:528-537`), so PGO stops promoting dims -- each new
  size just recompiles.
- Forced-static tensors (params, nn.module props) short-circuit BEFORE
  `record_automatic_dynamic` so they never enter frame_state (`builder.py:4853-4866`,
  comment :4846-4852); marking such a param dynamic won't be "learned" by PGO.
- `excluded_sizes`/`excluded_scalar` are `compare=False` (`pgo.py:263-266`) so the
  `_CODE_STATE == _INIT_CODE_STATE` no-op-write check ignores them; they only
  matter when `automatic_dynamic_exclusion_guard` is on (default False). And when it IS
  on, the guarantee is narrower than "inputs keep hitting the specialized entry": a
  recompile triggered by anything OTHER than the same variable taking a new static value
  clears that entry's exclusion state, and the mechanism does not cover data-dependent
  branching or graph breaks (`config.py:194-211`).
- **PGO is not the top of the per-dim decision.** Four user-supplied lists override it
  after the fact, as one precedence chain static-sources > dynamic-sources >
  unbacked-sources > dynamic-values (`builder.py:4966-4993`): static-sources
  (`is_static_source`, :4692, NEW 2026-10-03 - forces the dim static: sets
  `marked_static`, clears `automatic_dynamic_size/stride` and weak/propagated dynamism,
  :4969-4978), dynamic-sources (`is_dynamic_source`, per-dim via a `:dim` qualifier),
  unbacked-sources (`is_unbacked_source`, per-dim, routes to UNBACKED), and dynamic-VALUES
  (`is_dynamic_value` - keyed on the size value, not the source). The last three can force
  a dim dynamic when PGO says static; static-sources can force it static when PGO says
  dynamic. A hard `mark_dynamic` / `mark_unbacked` still beats static-sources
  (`torch/compiler/config.py:212-215`; `marked_dynamic` keeps a constraint at
  `builder.py:5048` and wins the DimDynamic pick at :5109-5123). Verified 2026-08-04;
  precedence chain + static-sources re-verified 2026-10-03.
- **static-sources overrides PGO at CONSUMPTION, not at recording** (code reading,
  2026-10-03, not exercised): for tensors `record_automatic_dynamic` (:4869) runs before the
  static-sources check, so frame_state still merges the dim to `auto_dynamic`, and the
  `log_frame_dynamic_whitelist` / `render_code_state` telemetry (`pgo.py:687-762`, which
  only consults `is_dynamic_source`) can still advertise that source in its
  `TORCH_COMPILE_DYNAMIC_SOURCES=` hint. For ints the static-sources check
  (`builder.py:2882-2885`) returns a constant BEFORE any `process_automatic_dynamic` call,
  so static-sourced ints are not recorded at all.
- ShapesSpec (`config._dynamic_shapes_spec`): ints bypass PGO entirely
  (`builder.py:2852-2878`); tensors still FEED PGO via `record_automatic_dynamic` (:4869)
  but the spec, not PGO, decides the dims (:4907-4914).
- Stride dynamism is deliberately gated on all-static sizes and is described as
  "a bit buggy" (`is_stride_dynamic`, `pgo.py:316-331`).

## Open questions

- Exclusion-guard runtime routing: how `excluded_sizes`/`excluded_scalar` actually
  emit a guard that steers an input to the older specialized cache entry (the
  `create_unspecified_symint_and_symbol(excluded_value=...)` /
  `StatefulSymbolicContext(excluded_sizes=...)` downstream) is not traced past the
  builder here. UNVERIFIED (also open in `dynamic-shapes.md`,`recompilation.md`).
- Compiler-collective shape of `distributed_state.all_states` and exactly when the
  post-collective replay path (`process_automatic_dynamic` :572-588) fires vs the
  preflight path only skimmed. UNVERIFIED.
- Remote cache backend internals (`create_cache`/`RemoteDynamoPGOCache`,
  versioning via justknob `dynamo_pgo_version`) and mega-cache
  `_rewrite_cache_key_for_mega_cache` retargeting not exercised end-to-end.
  UNVERIFIED.
- `pgo_extra_read_key`/`pgo_extra_write_key` sticky-profile use cases (sharing a
  base profile across jobs) read only at the plumbing level. UNVERIFIED.
