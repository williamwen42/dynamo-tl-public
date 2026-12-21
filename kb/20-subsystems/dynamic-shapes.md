# Dynamic shapes (Dynamo side)

> How a tensor dimension (or int scalar) is chosen static / dynamic / unbacked,
> how that policy is carried across the Dynamo/ShapeEnv boundary, and how shape
> guards come back out. This doc is the *policy* side; the ShapeEnv internals
> (`torch/fx/experimental/symbolic_shapes.py`) are cited at the boundary, not
> deep-documented. 0/1 specialization and the ShapeEnv-in-backend handoff are
> covered in `recompilation.md` / `guards.md`; referenced here, not repeated.
> Files: `torch/_dynamo/decorators.py` (mark_* APIs),
> `torch/_dynamo/variables/builder.py` (`_automatic_dynamic`, `wrap_symint`,
> `wrap_to_fake_tensor_and_record`), `torch/_dynamo/output_graph.py` (ShapeEnv
> ownership), `torch/_dynamo/utils.py` (`tensor_always_has_static_shape`),
> boundary into `symbolic_shapes.py` (`DimDynamic`, `create_symbol`,
> `produce_guards`).
>
> Last verified against pytorch HEAD `daaf728abc3` (2026-11-16); line numbers drift, re-verify before
> quoting. Since #200127 (for C++ fakes), `_wrap_to_fake_tensor_and_record_impl` reads `item_memo` through
> `maybe_get_item_memo`.

## Purpose

By default Dynamo specializes on concrete input shapes: every size becomes a
constant baked into the graph + guarded, so a shape change recompiles. Dynamic
shapes let a dim be represented by a symbolic `SymInt` so one compiled artifact
covers many sizes. The Dynamo side decides, *per dim*, one of
`DimDynamic.{STATIC, DUCK, DYNAMIC, UNBACKED}` (`symbolic_shapes.py:2003`)
from: user `mark_*` markings, config defaults, per-dim constraints, and
automatic-dynamic history (PGO). It packs those decisions into a
`SymbolicContext`, hands it to `FakeTensorMode.from_tensor` (which drives
`ShapeEnv.create_symbol`), records a `TrackedFake`, and at compile end the
always-on `SHAPE_ENV` guard turns the accumulated ShapeEnv into runtime guards.

Relevant config defaults (`config.py`): `assume_static_by_default=True` (:178),
`automatic_dynamic_shapes=True` (:187), `automatic_dynamic_shapes_mark_as="dynamic"` (:192),
`specialize_int=False` (:157), `force_parameter_static_shapes=True` (:224),
`force_nn_module_property_static_shapes=True` (:229), `allow_ignore_mark_dynamic=False` (:236).
`dynamic_shapes=True` (:168) is a **legacy no-op** (its own comment at :167 says "does nothing now").
**UPDATED 2026-10-11 (#198707):** the docs and comments that still said it gated `mark_dynamic`,
`capture_scalar_outputs`, and so on were removed. `torch.compiler.config.dynamic_shapes` now calls itself
legacy, and the `specialize_int` comment now says that `True` means ints are never made dynamic, either by
automatic dynamic or by `assume_static_by_default=False` (config.py:152-156).

## The mark_* decorators

Each writes plain attributes onto the *real* tensor (or nn.Module class) before
`torch.compile`; `builder._automatic_dynamic` reads them back per dim. All except
`mark_static` are `@forbid_in_graph` (calling them mid-trace is an error).
`_has_dynamo_dim_marking=True` is set by every dim-marking API as a fast "has any
marking" flag.

| API | file:line | Sets on tensor | Read at |
|---|---|---|---|
| `mark_dynamic(t, i, *, min, max, hint_override, specialize_on)` | `decorators.py:1237` (deco :1236) | `_dynamo_dynamic_indices` (set), `_dynamo_dynamic_range` (set of `_DimRange(dim,min,max)`, class :1067, written by `_set_dim_range` :1079), `_dynamo_hint_overrides`, `_specialize_on`, `_has_dynamo_dim_marking` (:1304-1334); also drops the dim from `_dynamo_weak_dynamic_indices` by REBINDING the set, not mutating it, because guards hold a reference to it (:1318-1325) | `builder.py:5345` |
| `maybe_mark_dynamic(t, i, *, min, max)` | `decorators.py:1347` (deco :1346) | `_dynamo_weak_dynamic_indices`, `_has_dynamo_dim_marking` (:1394-1400), `_dynamo_dynamic_range` via `_set_dim_range` (:1399); **returns early recording NOTHING if the dim is already in `_dynamo_dynamic_indices` (:1387-1393)** | `builder.py:5348-5350` (`_dynamo_propagated_dynamic_indices` also counts as weak) |
| `mark_static(t, i=None)` | `decorators.py:1411` | tensor: `_dynamo_static_indices`, `_has_dynamo_dim_marking` (:1463-1467); nn.Module *class*: `_dynamo_marked_static=True` (:1453); if `is_compiling()`: routes to `comptime.force_static` instead (:1439-1445) | `builder.py:5351`; class flag `builder.py:3234` |
| `mark_unbacked(t, i, *, strict, specialize_on, shape_id, min, max, hint_override)` | `decorators.py:1132` (deco :1131) | `_dynamo_unbacked_indices`, `_specialize_on`, `_dynamo_hint_overrides`, `_dynamo_unbacked_bounds` (dim->(min,max)), `_dynamo_shape_ids` (dim->id), `_has_dynamo_dim_marking`; `strict=True` -> `_dynamo_strict_unbacked_indices` (:1183-1226) | `builder.py:5344` (strict :5343) |
| `mark_static_address(t, guard=False)` | `decorators.py:1481` (deco :1480) | `_dynamo_static_input_type` = `"guarded"`/`"unguarded"` (:1493-1495) | (cudagraphs input-address policy, NOT a shape policy) |

Notes: `mark_static` has *lower precedence* than `mark_dynamic` (mark_static
docstring `decorators.py:1420`; enforced by ordering in `_automatic_dynamic`, per-dim reads at
`builder.py:5343-5351`). For traceable wrapper subclasses,
`mark_dynamic`/`maybe_mark_dynamic`/`mark_static` mirror onto inner tensors of the
same dim via `_apply_func_to_inner_tensors_of_same_dim` (`decorators.py:1044`).
`mark_static_address` is unrelated to symbolic sizes; it tells cudagraphs the
data_ptr is stable and (if `guard=True`) guards on it.

**Markings are themselves guarded (subset semantics; code at `guards.py:4430-4520`, verified 2026-11-16).**
`TENSOR_MATCH` checks the five index attributes (`_dynamo_{dynamic,weak_dynamic,unbacked,strict_unbacked,static}_indices`). A runtime marking
must be a SUBSET of the compiled one, an unmarked runtime tensor passes, and a NEW marking on a tensor compiled unmarked recompiles. The
dependent values `_dynamo_shape_ids` / `_dynamo_unbacked_bounds` (gated on `_dynamo_unbacked_indices`) and `_dynamo_dynamic_range`
(gated on `_has_dynamo_dim_marking`) are compared by VALUE, so a different declared range recompiles. `_dynamo_propagated_dynamic_indices`
(AOTAutograd's cross-graph-break dynamism stamp) is deliberately NOT guarded. Precompile carries the markings through guard state
(#198785; guards.md).

## How a dim becomes symbolic (automatic dynamic + DimDynamic)

Driven by `wrap_to_fake_tensor_and_record` / `_wrap_to_fake_tensor_and_record_impl`
(`builder.py:5579`,`5236`), called from `wrap_tensor` (:3426):

1. `static_shapes, reason = tensor_always_has_static_shape(e, is_tensor, source)`
   (`builder.py:5654`, def `utils.py:4830`). Forces static for: specialized /
   unspecialized-builtin nn.Module property when
   `force_nn_module_property_static_shapes` (`utils.py:4848-4852`); `nn.Parameter` /
   unspecialized-param-buffer source when `force_parameter_static_shapes`
   (`utils.py:4854-4858`); anything that isn't a real `TensorVariable` (`is_tensor=False`, :4859-4860).
   This is why parameter shapes are static by default.
2. `symbolic_context = _automatic_dynamic(e, tx, source, static_shapes)`
   (`builder.py:5661`, def :5168) builds a `StatefulSymbolicContext` with
   `dynamic_sizes: list[DimDynamic]`, `dynamic_strides`, `constraint_sizes`,
   `constraint_strides`, `specialize_on`, plus `shape_ids`/`unbacked_bounds`/
   `excluded_sizes` (:5562-5575).
3. `fake_mode.from_tensor(e, source=source, symbolic_context=symbolic_context)`
   (`builder.py:5696`) creates the FakeTensor; internally meta_utils calls
   `ShapeEnv._create_symbolic_sizes_strides_storage_offset`
   (`symbolic_shapes.py:5309`) -> `create_symbol` (:5836) per dim, using the
   `DimDynamic` chosen above.
4. A `TrackedFake(fake_e, source, symbolic_context)` is appended to
   `output.tracked_fakes` (`builder.py:5757-5758`, unless static specialized-nn-module
   or constant source, :5752-5756), and `input_source_to_sizes_strides[source]` is recorded
   (:5738/:5747). `tracked_fakes` is what `produce_guards` later replays.

Per-dim decision inside `_automatic_dynamic` (per-dim loop `builder.py:5341-5560`), precedence
top-down (mark_dynamic beats mark_static, reads at :5342-5351):

- Early exits before the loop: preserve existing SymInt sizes (make_fx symbolic
  inputs) by classifying each -> STATIC/UNBACKED(no guarding hint)/DYNAMIC
  (:5246-5263); fully-static fast path when `config._dynamic_shapes_spec is None and
  static_shapes and not is_dynamic_source(name)` returns all-STATIC (:5272-5285) -- deliberately runs
  *before* `record_automatic_dynamic` so forced-static tensors don't pollute PGO
  frame_state (comment :5265-5271).
- `frame_state_entry = record_automatic_dynamic(tx, name, e)` (:5288, ->
  `process_automatic_dynamic`, pgo). `automatic_dynamic_size =
  config.automatic_dynamic_shapes and frame_state_entry.is_size_dynamic(i)`
  (:5375-5377); analogous stride flag (:5381-5383). [verified 2026-10-11] The user lists are ONE `if/elif` chain (:5385-5412), with precedence static-sources >
  dynamic-sources > unbacked-sources > dynamic-values. A static-sources hit forces `marked_static`, clears
  both automatic flags AND `marked_weak_dynamic`, so it beats `maybe_mark_dynamic` but not `mark_dynamic`
  (:5388-5397). An unbacked-sources hit sets `unbacked_via_source` (:5401-5404).
- [verified 2026-10-11] When `config._dynamic_shapes_spec` is set (by
  `torch.compile(dynamic_shapes=...)`, config.py:180-182), the per-dim policy is bypassed. After PGO
  recording and export constraints, `_automatic_dynamic` returns
  `_symbolic_context_from_shapes_spec(...)` from symbolic_shapes (`builder.py:5326-5333`), and OutputGraph
  wires the spec's assumptions into the ShapeEnv (`output_graph.py:862-865`). Not traced further. UNVERIFIED
- Constraint selection (:5463-5524; the in-code table at :5416-5458 separates the two orthogonal axes, KIND
  (None / RelaxedUnspec / StrictMinMax) and `warn_only`): `mark_dynamic` -> `_DimRange`->
  `StrictMinMaxConstraint(vr=[min,max])` if bounds else
  `RelaxedUnspecConstraint(warn_only=False)` (:5467-5481; the `allow_ignore_mark_dynamic`
  gate is at :5467). [verified 2026-10-11] `maybe_mark_dynamic`
  WITH a declared range -> `StrictMinMaxConstraint(vr, warn_only=True)`, a tight requirement that is only
  advisory (:5482-5501). A weak dim without a range falls through to the automatic-dynamic branch.
  `strict` unbacked -> RelaxedUnspec (:5502-5503); automatic-dynamic
  (not marked_static) -> RelaxedUnspec `warn_only=True` (:5504-5514); export
  constraints take precedence (:5462, :5520-5524).
- Final `dynamic_size` (:5528-5552):
  - `marked_unbacked or unbacked_via_source` -> `UNBACKED` (:5528-5529)
  - `constraint_size is not None or marked_dynamic or marked_weak_dynamic or
    nested_int` -> `DYNAMIC`, or `get_automatic_dynamic_shapes_mark_as()` if the
    dynamism came from automatic-dynamic (:5530-5542). `get_automatic_dynamic_shapes_mark_as`
    (:4922) returns DYNAMIC or UNBACKED per `automatic_dynamic_shapes_mark_as`.
  - `static_shapes or assume_static_by_default or marked_static` -> `STATIC`
    (:5543-5544)
  - else -> `DUCK` (:5552; only reachable when `assume_static_by_default=False`)
- stride: `INFER_STRIDE` unless a stride constraint forced `DYNAMIC` (:5554-5557).

Int scalars (not tensor dims) follow a parallel path in `wrap_symint`
(`builder.py:3879`): `specialize_int=False` default means a bare int can become a
`SymInt` (`specialize_int=True` short-circuits to a constant, :3905-3911); `process_automatic_dynamic` (:3915) + `assume_static_by_default`
decide DYNAMIC vs a `CONSTANT_MATCH`-guarded constant (:3928-3952);
`create_unspecified_symint_and_symbol` allocates the symbol (:3960). Under
`force_unspec_int_unbacked_size_like` it goes straight to
`create_unbacked_symint` (:3893-3894).

`DimDynamic` semantics (`symbolic_shapes.py:2003`, used in `create_symbol` :5836):
STATIC -> `sympy.Integer(val)` constant (:5962-5968); DUCK -> reuse the symbol already
assigned to that hint value (`val_to_var` duck sizing) (:5970-5973, :5986, :6022); DYNAMIC ->
fresh `SymT.SIZE` symbol, no duck reuse (:5974-5975, :5986-5994); UNBACKED ->
`create_unbacked_symint` (branch :5892-5945, which returns BEFORE the 0/1 check; def :5693). Size-0/1 dims specialize to `S.Zero`/`S.One`
unless `do_not_specialize_zero_one` (:5947-5950, :5981-5985).

## Backed vs unbacked SymInts

- **Backed**: has a concrete hint. `create_symbol` (DYNAMIC/DUCK) makes a
  `SymT.SIZE` symbol (`symbolic_shapes.py:5992-5994`), records `source_to_var` and
  `backed_var_to_val[expr] = Integer(val)` (:6000-6003). The hint lets ShapeEnv
  evaluate branches at trace time (`x.shape[0] > 4` resolves using the example
  value) and lets it emit specialization guards. Backed = "dynamic but we know an
  example value."
- **Unbacked**: no hint. `create_unbacked_symint` (:5693) mints a
  `SymT.UNBACKED_INT` symbol, appends to `pending_fresh_unbacked_symbols` (:5700-5701)
  and (via create_symbol) `unbacked_inputs` (:5939); wrapped by `create_symintnode`
  (:5508). Semantics of `mark_unbacked` (`decorators.py:1143-1147`): dim reported
  as `!= 0` and `!= 1` (bypasses 0/1 specialization), branches on it become
  *runtime asserts* instead of trace-time guards, reading its real value raises.
  `_dynamo_unbacked_bounds` -> `torch._check(min<=s<=max)` (:5908-5930);
  `_dynamo_shape_ids` [verified 2026-10-11; the `mark_unbacked` docstring still says
  "share the same unbacked symbol"]: each tensor still gets a FRESH symbol, and the shared id
  becomes a runtime `torch._check(new == existing)` equality (:5893-5906, :5932-5937; helper
  `_add_shape_id_eq_check` :5759-5775).
- Use unbacked when even a *single* recompile per size is unacceptable, or to
  dodge 0/1 specialization (see below). Backed (`mark_dynamic`) still specializes
  0/1 and can still guard/recompile on discovered relationships.
- 0/1 specialization lives in ShapeEnv, not Dynamo: `create_symbol` with
  `specialize_zero_one` (default True) returns `S.Zero`/`S.One` for a size-0/1 dim
  (`symbolic_shapes.py:5981`). [verified 2026-10-11]
  `mark_unbacked` does NOT go through `do_not_specialize_zero_one`. An UNBACKED dim takes the early
  `dynamic_dim is DimDynamic.UNBACKED` branch of `create_symbol`, which returns at :5945 before the
  0/1 check is reached. The flag is passed by `create_unspecified_symbol` for int scalars (:5831) and as
  `config.backed_size_oblivious` for tensor sizes (:4973); the parameter is declared at :5843. Details +
  footgun in `recompilation.md`.

## Shape guards + ShapeEnv boundary

- The `SHAPE_ENV` guard is always seeded: `init_ambient_guards` adds
  `ShapeEnvSource().make_guard(GuardBuilder.SHAPE_ENV)` (`output_graph.py:1252`,
  def :1249, called :858). One SHAPE_ENV guard covers *all* symbolic dims.
- At compile end `GuardBuilder.SHAPE_ENV` (`guards.py:4013`) resolves symbols to
  sources from `shape_env.tracked_fakes` (:4039), builds `input_contexts` from
  each fake's `symbolic_context` (:4040), and calls
  `shape_env.produce_guards_verbose([a.fake for a in fs], [a.source ...],
  input_contexts=..., ...)` (`guards.py:4086`, def `symbolic_shapes.py:6209`;
  `produce_guards` thin wrapper :6202). This yields python (and optionally cpp)
  guard exprs (e.g. `L['x'].size()[0] == L['y'].size()[0]`, range checks,
  `== 4` specializations). They are appended *after* TENSOR_MATCH guards, since
  shape guards assume the input is already known to be a tensor (see
  `guards.md`).
- **UPDATED 2026-10-11 (#184628): ShapeEnv now statically decides SingletonInt-only relations before
  they become guards.** `_maybe_evaluate_static` first tries `_maybe_evaluate_singleton_int`
  (`symbolic_shapes.py:7540`, def :7444-7478). It evaluates a `Relational` only when each side is an
  integer constant or a positive-integer multiple of a symbol whose `backed_var_to_val` is a
  `SingletonInt` (the nested-int ragged dim of a jagged NJT), and at least one side is a SingletonInt.
  Anything mixed or unsupported stays unknown (`None`). Per the PR, this keeps NestedTensor `keepdim`
  reductions from emitting unguardable ephemeral guards.
- **ShapeEnv memo invalidation (NEW 2026-11-13, updated 11-16; landed #202505 `8cf5c79f94f` 10-30, #203251 `e14ed0218a4`, #203252 `e84a3653eeb`, #203253 `db2cd613fff` 11-15; open #203254/#203255).**
  ShapeEnv's `_lru_cache` methods are dropped only when `_version_counter` changes, which happens only when `_get_key()` changes.
  #203251 keys `replace`, `_find` and `SymNode.expr` on `_replacements_version_counter` AND `_var_to_range_version_counter`, not the global
  counter. Ranges are in the key because `_find` may return a partially resolved replacement until operand ranges narrow. #203252 stops
  memoizing symbolic `%` (`Mod` vs `PythonMod` depends on ranges) and keys the `binary_magic_impl` op memo (from #193219) on RESOLVED
  operands. It also fixes a real wrong-simplification: after `s0 -> s1`, `s0 + s1` kept a stale `_optimized_summation` flag, so adding `s2`
  gave `s1 + s2 + 2` instead of `2*s1 + s2`. #202505 (earlier) made every real range change bump the version counter (through
  `_var_to_range_version_counter`, `symbolic_shapes.py:4903`), replacing a one-off cache clear in `_refine_ranges`. **#203253 adds
  `len(self.axioms)` to `_get_key()` (`:4902`)** and bumps the version when floor-division axioms are re-simplified, so static-eval /
  `simplify` / `_simplify_floor_div` results computed before a guard added an axiom are dropped. jansel's #204675 (the same bug, keyed on
  `len(self.guards)`) was closed 11-13 in its favor. Per jansel's closing comment, one case remains uncovered: `statically_known_true(a != b)`
  after an `a != b` guard (an `Ne` guard), UNVERIFIED here. Rule for any new ShapeEnv cache: name every piece of state the result reads (replacements,
  ranges, axioms, guards) in its invalidation key.
- ShapeEnv ownership: `OutputGraph` was refactored into a base class
  `OutputGraphCommon(OutputGraphGuardsState)` (`output_graph.py:630`) holding
  `self._shape_env = shape_env or ShapeEnv()` (:690; a default for inheritance,
  exposed via the `shape_env` property :698) and `OutputGraph(OutputGraphCommon)`
  (:726). The real tracing path in `OutputGraph.__init__` builds the `ShapeEnv`
  (`output_graph.py:825`), sharing its own `tracked_fakes` list *by reference*
  (list at :823, passed :833, so metadata mutated during tracing is visible at
  produce_guards time), and wraps it in the tracing `FakeTensorMode` (:847-848).
  Accessors on the concrete OutputGraph: `.shape_env` (:1726) and `.fake_mode`
  (:1720) read through `tracing_context.fake_mode`. Backend handoff: when calling
  the backend a fresh `FakeTensorMode` is built but the *same* `shape_env` is
  preserved (`output_graph.py:3290-3291`, `shape_env=old_fake_mode.shape_env`; see
  `recompilation.md`/`guards.md` for the handoff invariant).

## Automatic-dynamic on recompile

The default "start static, go dynamic after a size changes" behavior is PGO, not
a ShapeEnv feature (full detail in `recompilation.md` PGO section):

- First compile: dim is STATIC (assume_static_by_default) unless marked. The
  observed size is recorded via `record_automatic_dynamic` ->
  `process_automatic_dynamic` into `_CODE_STATE[code_id].automatic_dynamic`
  (`pgo.py`).
- A later call with a different size fails the size guard -> recompile. During
  that recompile PGO merges the differing observation: the `FrameStateSizeEntry`
  for that dim collapses to `auto_dynamic` (`pgo.py` `__ior__`).
- Now `frame_state_entry.is_size_dynamic(i)` is True, so
  `automatic_dynamic_size` is True (`builder.py:5375`), the dim gets a
  RelaxedUnspec constraint (:5512) and resolves to `DYNAMIC` (via
  `get_automatic_dynamic_shapes_mark_as()`, :5540). The dim is symbolic from this
  compile on, and PGO persists the decision so a warm restart starts dynamic.
- `config.automatic_dynamic_shapes=False` disables this entirely: dims stay
  static and each new size recompiles.

## Data flow (connections)

- **variables** (`variables.md`): `wrap_tensor` (`builder.py:3426`) -> `_automatic_dynamic`
  + `wrap_to_fake_tensor_and_record` produce the FakeTensor whose SymInt sizes
  back the `TensorVariable`; `wrap_symint` (:3879) produces `SymNodeVariable`s for
  symbolic int scalars. The `mark_*` attributes are read only here.
- **guards** (`guards.md`): symbolic dims surface as the single always-on
  `SHAPE_ENV` guard (`guards.py:4013`), consuming `tracked_fakes` +
  `tracked_fakes_id_to_source`; TENSOR_MATCH (also from these tensors) must
  precede it.
- **recompilation** (`recompilation.md`): automatic-dynamic promotion is PGO
  (`pgo.py`, `_CODE_STATE`); 0/1 specialization is a top recompile cause;
  size-guard failure is the trigger that drives a dim dynamic on the next compile.
- **output-graph** (`output-graph.md`): owns the `ShapeEnv` + `FakeTensorMode`
  and the `tracked_fakes` list; preserves `shape_env` across the backend
  FakeTensorMode swap.
- **boundary -> symbolic_shapes.py**: `DimDynamic` (:2003) is the wire format;
  `create_symbol` (:5836) / `create_unbacked_symint` (:5693) allocate symbols;
  `produce_guards_verbose` (:6209) emits the guards. Everything past
  `create_symbol` (ranges, deferred runtime asserts, simplification) is ShapeEnv
  internal and out of scope here.

## Invariants / footguns

- **`guard_size_oblivious` is BACK: #202008's removal (`6e804dfe632`, 2026-10-28) was REVERTED the same day (`25298e67e35`).**
  So main again has the Python and C++
  APIs, Dynamo's `handle_guard_size_oblivious` (`variables/torch.py:2668-2677`) and its trace rule (`trace_rules.py:408`).
  It is still deprecated: write new code with `guard_or_false`/`guard_or_true`, and keep `backed_size_oblivious` (cited below)
  separate, since the removal kept it.

- **FIXED 2026-08-12 by #193059 - keep reading this entry for the two invariants it establishes, not as a live
  bug.** (piyengar, 997c90e6aea, approved by jansel; `symbolic_shapes.py` +9/-2 plus a `test_nestedtensor.py`
  regression test.) Current code: the single-free-symbol site reads
  `sources = symbol_to_source.get(symbol) or self.var_to_sources.get(symbol)` and **returns early if neither map
  has a source** (`symbolic_shapes.py:6857-6862`), mirroring what `_ShapeGuardPrinter._print_Symbol` already does
  (`symbolic_shapes.py:2947-2951`); the `is_dim` membership test reads `.get(s, ())`
  (`symbolic_shapes.py:6838`). A comment at
  `symbolic_shapes.py:6855-6856` NAMES the population gap the fix works around: *"Subclasses
  opting out of outer size/stride tracking leave their outer dims out of `symbol_to_source`; fall back as
  `_print_Symbol` does."* **So what leaves a symbolic dim out of `symbol_to_source` is traceable wrapper
  subclasses that opt out of outer size/stride tracking** - the jagged-NestedTensor population described below.
  Two durable invariants:
  **(1) A MEMBERSHIP/READ TEST ON A `defaultdict` MUTATES IT, so one missing key can produce two
  unrelated-looking failures in two different places.** `symbol_to_source` is a `defaultdict(list)`. Reading
  `symbol_to_source[s]` in the `is_dim` check INSERTED an empty list for every free symbol of every guard, and the
  later value-range loop then walked those entries and raised **`AssertionError: sources must not be empty for
  symbol sNN`** - a completely different traceback from the same root cause as the `IndexError` below. The
  lesson generalizes to any `defaultdict` read on a diagnostic path.
  **(2) A sourceless symbol can never carry a constraint to report** - `symbol_to_constraints` has exactly ONE
  mutation site, four lines after the corresponding `symbol_to_source[s].append` inside `track_symint`. That is
  what makes the early return lossless rather than a papered-over skip. The fix's own body flags the cost of
  relying on it: **the early return becomes wrong if code is ever appended after that block** (the alternative
  was wrapping the loop in `if sources:` and reindenting).
- **HISTORICAL (pre-#193059), retained because the failure SHAPE recurs: GUARD PRODUCTION CAN HARD-CRASH, NOT
  GRAPH-BREAK, IF A SYMBOL HAS NO BACKING SOURCE.** `produce_guards`' inner
  `issue_guard` (`symbolic_shapes.py:6824`) did an unguarded
  `source = symbol_to_source[symbol][0]` when a non-trivial
  constraint has exactly one free symbol; the surrounding code populates that map at
  :6459/:6493/:6580/:6596, and the same `[0]` pattern still recurs at :3185, :3492, :3517-3518
  and :6800/:6804 (2026-09-26: ten unguarded `symbol_to_source[...][0]` sites remain; #193059 guarded
  only the one it fixed) -
  **those sites were NOT changed by #193059, so the shape is only fixed at the one site that
  was reachable.** If anything leaves a symbolic dim out of `symbol_to_source`, indexing raises
  **`IndexError: list index out of range`** from inside guard creation. That is NOT a soft
  failure: it escapes as an error while creating a guard (`_guards.py:379` logs it) rather than
  degrading to eager.
  **Reachable in practice** through public
  **#184053** ("Optimize jagged NestedTensor compile guards", landed 2026-05-26), which skips
  outer size/stride SOURCE TRACKING for jagged NestedTensors and thereby leaves a symbolic dim
  with no entry to index (regression test added by #193059).
  **Per #193059's own analysis (2026-08-12): #184053 did NOT introduce the fragility - BOTH failure sites
  predate it. It created the CONDITION that makes them reachable.** #184053 set `track_outer_size_stride=False`
  for `NestedTensor` and replaced full outer size/stride tracking with a helper that records a source only when
  the symbol's value is a `SingletonInt`; that covers the RAGGED dimension, but a jagged NJT's outer BATCH
  dimension is an ordinary backed `SymInt` and gets no entry. The distinction matters for triage: the bug was a
  latent unguarded-index in guard production, and the optimization merely stopped satisfying its precondition.
  Two generalizations worth holding: (a) **an optimization that removes source tracking to make
  guards cheaper can convert a recompile into a crash**, because guard production assumes every
  symbol it must talk about is nameable; (b) when triaging "torch.compile crashed", check
  whether the traceback is inside guard PRODUCTION rather than tracing - it is a different and
  much less forgiving code path.
  A test harness that sets `torch._dynamo.config.suppress_errors = True` hides this kind of crash: `ConvertFrame`
  re-raises only when `suppress_errors` is off (`torch/_dynamo/convert_frame.py:2267-2268` @ `66e1182da36`) and
  otherwise runs the frame eager; cf. the `suppress_errors` footgun in recompilation.md.
- `mark_*` must be called on the real tensor *before* `torch.compile`; they are
  `@forbid_in_graph` and calling them during tracing errors (except `mark_static`,
  which reroutes to `comptime.force_static` under `is_compiling()`,
  `decorators.py:1439-1445`).
- `mark_dynamic` beats `mark_static` on the same dim (`builder.py:5345` read before `marked_static` :5351).
  `mark_dynamic` on a dim that gets fully constrained to one value raises;
  `maybe_mark_dynamic` is the "don't error if it specializes" variant
  (`decorators.py:1355-1356`).
- **NEW 2026-09-26: `maybe_mark_dynamic` NOW TAKES `min`/`max`, AND THE PRECEDENCE
  RULE HAD TO BECOME AN EXPLICIT EARLY RETURN BECAUSE THE WEAK AND STRONG APIs SHARE ONE BOUNDS
  STORE.** Signature is `maybe_mark_dynamic(t, index, *, min=None, max=None)`
  (`decorators.py:1347-1353`) and bounds are written through the same `_set_dim_range` helper
  (`:1399`) into the same `_dynamo_dynamic_range` attribute `mark_dynamic` uses. **Because the store
  is shared, a `maybe_mark_dynamic(min=..., max=...)` on a dim already marked by `mark_dynamic`
  would have its bounds ENFORCED by the strong path** - i.e. the lax API would silently acquire
  strict-constraint semantics. The fix is a guard at `:1387-1393` that returns without recording
  anything when the dim is already in `_dynamo_dynamic_indices`, with the reason stated in the code:
  *"a weak marking cannot weaken it, and bounds passed here would otherwise end up enforced by the
  mark_dynamic path, which is not what this API promises."* **GENERAL RULE: when a strict and a lax
  API write to the SAME attribute, precedence cannot be left to write order - the lax one must
  explicitly decline.** Two corollaries in the same function: bounds now mirror onto subclass inner
  tensors (`_apply_func_to_inner_tensors_of_same_dim(..., min=min, max=max)`, `:1383-1385`), and the
  docstring pins the replace-not-merge semantics - *"A later call that specifies min or max replaces
  the range declared by an earlier one, and a call that specifies neither declares no range for that
  dim"* (`:1371-1374`). The `torch.fx.Proxy` guard (FX tracers ignore `@forbid_in_graph` and pass a Proxy) is
  still present, now at `:1376-1378`. `config.allow_ignore_mark_dynamic` (default False)
  gates whether mark_dynamic's constraint can be ignored (`builder.py:5467`).
- Parameters and nn.Module properties are static by default
  (`force_parameter_static_shapes` / `force_nn_module_property_static_shapes`,
  `utils.py:4848-4858`); `mark_dynamic` on a parameter is only honored if you also
  turn those off. The all-static fast path (`builder.py:5272-5285`) skips PGO recording
  for forced-static tensors on purpose.
- `mark_dynamic` (backed) still specializes size-0/1 dims and can still recompile
  on discovered guards; only `mark_unbacked` avoids 0/1 specialization
  (the UNBACKED branch `symbolic_shapes.py:5892-5945` returns before the 0/1 check at :5981; any other
  route to `DimDynamic.UNBACKED` behaves the same way, e.g. unbacked-sources or
  `automatic_dynamic_shapes_mark_as="unbacked"`, and so does `config.backed_size_oblivious` (:4973)).
  If a dim is sometimes 1 and sometimes N and
  you need one artifact, use `mark_unbacked`.
- `assume_static_by_default=True` means `DUCK` is normally unreachable in the eager
  path; a dim is only symbolic via marking, a constraint, or automatic-dynamic.
  With `assume_static_by_default=False`, unmarked dims default to `DUCK`
  (`builder.py:5552`) i.e. duck-sized symbols shared across equal hints.
- `hint_override` changes the size hint fed to inductor and is part of the
  FxGraphCache key (`ShapeEnv.var_to_hint_override`) -- different overrides =
  cache misses (`decorators.py:1154-1158`,:1263-1266).
- One `SHAPE_ENV` guard covers every symbolic dim; it is produced by replaying
  `tracked_fakes`, so a tensor missing from `tracked_fakes` (e.g. pruned or a
  constant source, `builder.py:5752-5759`) contributes no shape guard.
- `shape_env` is created by OutputGraph but must survive into the backend: the
  backend FakeTensorMode is rebuilt while the ShapeEnv is reused
  (`output_graph.py:3290-3291`); don't assume the fake_mode identity is stable
  across the handoff.

## Open questions

- `create_unspecified_symint_and_symbol` (int-scalar path, `builder.py:3960`) and
  `excluded_value`/`excluded_scalar` exclusion-guard construction only skimmed;
  how the emitted exclusion guard routes older specialized entries not traced
  end-to-end here (also flagged in `recompilation.md`). UNVERIFIED
- `specialize_on` / per-dim specialization dispatch (multiple backend compiles
  from one Dynamo trace, `decorators.py:1268-1281`, ctx field in
  `StatefulSymbolicContext` at `builder.py:5562-5575, field :5568`) read only at the marking
  level; the runtime dispatch to specialized regions not traced. UNVERIFIED
- `shape_id` shared-symbol machinery (`_add_shape_id_eq_check`,
  `symbolic_shapes.py:5759, called :5937`) and `_dynamo_unbacked_bounds` runtime-check wiring
  read only at create_symbol; downstream runtime-assert emission out of
  scope. UNVERIFIED
- cpp vs python shape-guard code parts + `python_fallback`
  (`guards.py:4013-4112`) delegate into ShapeEnv; the cpp symbolic-guard path not
  verified (also open in `guards.md`). UNVERIFIED
