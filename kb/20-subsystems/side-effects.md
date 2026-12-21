# Side Effects

> Tracking mutations observed during tracing and replaying them as bytecode
> after the compiled graph runs, so eager-visible state stays correct.
> Files: `torch/_dynamo/side_effects.py`, `torch/_dynamo/mutation_guard.py`,
> mutation markers in `torch/_dynamo/variables/base.py`.
>
> Last verified against pytorch `b2a46eff233` (2026-11-08); line numbers drift, re-verify before quoting.

## Purpose

During symbolic execution Dynamo does NOT actually mutate the user's real
objects; it records intended mutations against `VariableTracker`s. After the FX
graph is compiled, `SideEffects` emits bytecode ("replay") that applies those
mutations to the real objects so post-compile Python sees the same state as
eager would. Newly-created objects that never escape need no replay; pre-existing
objects always do. It also enforces HOP/subtracer scope rules (you may not mutate
an outer-scope object from inside a higher-order op) and handles tensor hooks and
autograd `save_for_backward`.

## Key classes / functions

- `SideEffects` (side_effects.py:222) - per-`OutputGraph` container. Holds a
  **weakref** back to the output graph, `self.output_graph_weakref =
  weakref.ref(output_graph)` (side_effects.py:276). One instance lives at
  `OutputGraph.side_effects` (output_graph.py:877).
  - **Every consumer must resolve through that weakref, not cache the table.**
    The class does this itself in **eight** places (side_effects.py:358, 437, 462,
    469, 476, 488, 659, 686). Each one raises or degrades if the referent is dead
    (`"output_graph weakref is dead"`, :360; `"...during clone"`, :439). This is
    not just lifetime hygiene - see the `#195954` invariant in 10-invariants.md:
    a HOP body REPLACES the table (`speculate_subgraph` restores a pre-speculation
    `clone()` and discards the traced one), so an object that captured the table
    at construction time reads a table nobody will consult again, and the symptom
    is a silently dropped mutation, not an error.
- State fields (side_effects.py:242-306):
  - `id_to_variable: dict[int, VariableTracker]` (:242) - id(real obj) -> VT.
  - `store_attr_mutations: dict[VT, dict[str, VT]]` (:243) - pending attr/cell/
    global writes (insertion-ordered; `DeletedVariable` value = deletion).
  - `attr_mutation_kinds: dict[VT, dict[str, AttrMutationKind]]` (:244) - per-attr
    kind, `GENERIC_SETATTR` vs `INSTANCE_DICT` (base.py:180-186; the enum's own
    comments are the contract: `GENERIC_SETATTR` replays through
    `STORE_ATTR`/`DELETE_ATTR` **preserving descriptor semantics**, `INSTANCE_DICT`
    replays a direct `__dict__` mutation **bypassing descriptors**).
  - `keepalive: list[object]` (:245) - holds real objects alive so `id()`s are
    not recycled.
  - `mutation_user_stacks` (:247) - user stacks captured lazily at record time
    (`_capture_user_stack`, :389).
  - `save_for_backward` (:282), `tensor_hooks` (:264) - autograd ctx saves and
    tensor hooks.
  - `mutated_sources: OrderedSet[Source]` (:301) - sources touched during tracing
    (used by subgraph reuse: `load_cell` and `load_global` add the matching source
    to the current tracer's `traced_sources`, :659-664 and :686-690, so that reuse
    can intersect the two sets).
  - `ignore_mutation_on_these_variables: set` (:298) - mutate-but-don't-replay set
    (e.g. `torch.func.functional_call` temp param swaps); managed by
    `ignore_mutations_on` / `stop_ignoring_mutations_on` (:308/:313).
  - `deferred_attr_mutations` (:306) - flip-flop constant attr writes deferred for
    the nullification check.
  - `_has_existing_dict_mutation` (:286). **[2026-10-26] It has NO reader in `torch/_dynamo` since #196902**, which deleted `MappingProxyVariable._check_mutation_guard` (its only consumer); the flag is still set in `mutation` (:1151).
- Tracking entry points (called by `VariableBuilder`/tracing, NOT directly):
  - `_track_obj` (side_effects.py:756), aliased `track_mutable` (:777) ->
    `ValueMutationExisting` for lists/dicts/sets/etc.
  - `track_object_existing(item, variable, mutation_type_cls=AttributeMutationExisting)`
    (:779-791). **The caller now chooses the marker.** Since #193679, `builder.py`
    passes `ValueAndAttributeMutationExisting` at five wrap sites: the user-defined
    dict/defaultdict/OrderedDict, list, deque and set/frozenset subclass sites
    (`torch/_dynamo/variables/builder.py:2589`, `:2632`, `:2659`, `:2683`), and
    **also plain `collections.defaultdict`** (`:1535-1546`), because its
    `default_factory` is a settable member next to its contents. A defaultdict SUBCLASS also passes
    `cls_supports_mutation_side_effects` (side_effects.py:711-713) now that `collections.defaultdict.__getattribute__`
    is in `_MUTABLE_GETATTRIBUTES` (:211, #199358).
    A user-defined tuple subclass still gets plain `AttributeMutationExisting`
    (`builder.py:2611`).
  - `track_attribute_mutation_new` (:793). Registers a SOURCELESS VT (e.g. a
    synthetic exception) as an `AttributeMutationNew` object so its attribute
    mutations are codegen'd. It is keyed by `id(variable)` - **the VT's own id, not
    a backing Python object's** - because there is no real object, and it returns
    early rather than raising if already present. Callers: `store_attr_mutation`
    (base.py:544), exception.py:289, user_defined.py:5505.
  - `track_object_new` (:803) / `track_new_user_defined_object` (:942) ->
    `AttributeMutationNew` (:813/:971). The VT class comes from `get_variable_cls`
    (:820). It maps `defaultdict` subclasses ->
    `UserDefinedDefaultDictVariable`, `OrderedDict` subclasses ->
    `UserDefinedOrderedDictVariable`, and `frozenset` subclasses ->
    `UserDefinedFrozensetVariable` (:838-848). The example object is built by
    `get_example_value` (:879), which resolves `base_cls` from the base-class VT
    (:890-899) and calls `base_cls.__new__` (:915/:922/:927). Its fallbacks: a
    structseq is built as `user_cls([None] * n_fields)` because structseq `tp_new`
    rejects `tuple.__new__` (:908). Constant-base types retry `__new__` without
    args on any exception (:918-924). A `TypeError` from plain `__new__` is a
    typed graph break (:928-936).
  - `track_cell_new` (:978) / `track_cell_existing` (:989),
    `track_global_existing` (:1003).
  - **NEW (#198514):** `handle_traced_output`
    registers sourceless Tensor children of a tuple/list call result (e.g.
    `torch.split(...)`) through
    `side_effects._track_obj(proxy_i, item, mutation_type_cls=AttributeMutationNew)`
    (`torch/_dynamo/variables/builder.py:4601-4603`). As a result, `setattr` on
    them replays instead of graph-breaking. The gate is object identity: a child is
    tracked only if it is unique among the output's Tensor leaves AND is not any
    input node's example Tensor (`builder.py:4534-4544`, `:4594-4600`). Repeated
    objects and returned inputs stay untracked and still break. (Whether this
    includes `.grad` is UNVERIFIED against code.) The single-tensor path
    does the same with the dummy `proxy` as key (`builder.py:4495-4509`). The real
    object is a proxy, so `keepalive` is satisfied through `_track_obj`.
  - **`_track_obj` raises if an object id is already tracked** (:763-770) - the
    message names both the new and previously-tracked sources, which is the
    fastest way to diagnose a VT built outside `VariableBuilder`.
- Recording mutations:
  - `mutation(var)` (side_effects.py:1138) - value mutation (list/dict/set
    append, set*). Sets `ValueMutationExisting.is_modified` (:1147), adds
    `var.source` to `mutated_sources` (:1148-1149), and flips
    `_has_existing_dict_mutation` for sourced dicts (:1150-1151; read via
    `has_existing_dict_mutation`, :1153).
  - `store_attr` (side_effects.py:541) - attribute/cell/global write; writes both
    `store_attr_mutations` and `attr_mutation_kinds`, adds an `AttrSource` (or an
    explicit `mutated_source`) to `mutated_sources` (:576-581).
    `store_instance_dict_attr` (:583), `store_cell` (:633, which writes the
    attribute literally named `cell_contents`, :649) and `store_global` (:693,
    passing `mutated_source=GlobalSource(name)`, :708) wrap it.
  - `check_allowed_side_effect` (side_effects.py:496) - gate enforcing scope
    safety via `is_side_effect_safe` (base.py:307); graph-breaks on unsafe HOP
    mutation. Three tracer-state escapes read through the weakref:
    `should_allow_externally_visible_side_effects_in_subtracer` (:461),
    `should_allow_side_effects_in_hop` (:468), `is_reconstructing_generator`
    (:475); the public context managers are at :2204, :2221, :2234.
  - **NEW (#196865):** `UserDefinedObjectVariable` setattr on a VT that is NOT an
    attribute-mutation object now **graph-breaks instead of raising
    `AssertionError`** (`torch/_dynamo/variables/user_defined.py:3590-3610`). A
    sourced object whose class supports mutation tracking gets the DYNAMO_BUG
    `gb_type` "Attribute mutation on a sourced but untracked user-defined object"
    (:3591-3601, `log_warning=True`). Everything else gets "Attribute mutation on
    an untracked user-defined object" (:3602-3610). The closed-path helper
    `store_attr_mutation` (base.py:523-546) still RAISES for a sourced untracked
    owner (:536-543). It now `realize()`s the item first (:531) and otherwise
    falls back to `track_attribute_mutation_new` (:544).
- Query helpers: `is_modified` (`torch/_dynamo/side_effects.py:741-754`, rewritten
  by #193420/#193679), `is_attribute_mutation` (:715),
  `has_pending_mutation` / `has_pending_mutation_of_attr` (:718/:723),
  `load_attr` (:611, with a `deleted_ok` flag at :615 - it otherwise graph-breaks
  on a `DeletedVariable`, :624-630), `load_cell` (:651), `load_global` (:677),
  `get_attr_mutation_kind` (:602).
- Pruning: `prune_dead_object_new` (side_effects.py:1032) - liveness GC of
  `AttributeMutationNew` VTs.
- Codegen: `codegen_save_tempvars` (:1159), `codegen_hooks` (:1370),
  `codegen_update_mutated` (:1514). Driven by `OutputGraph.codegen_suffix`
  (output_graph.py:2805).
- Structural bookkeeping: `__eq__` (:399), `diff` (:411, returns the FIRST field
  that differs by name - `"save_for_backward"` at :429 etc., which is what makes a
  graph-break replay-equivalence failure diagnosable), `clone` (:435),
  `is_empty` (:1562), `clear` (:1570), `log_side_effects_summary` (:1553).
- MutationType markers (variables/base.py): `MutationType` (:132),
  `ValueMutationNew` (:189), `ValueMutationExisting` (:211, has `is_modified`),
  `AttributeMutation` (:233), `AttributeMutationExisting` (:240),
  `AttributeMutationNew` (:256, takes `cls_source`). `mutation_type=None` =
  immutable (`is_immutable`, base.py:2929-2931). `is_side_effect_safe` at :307.
- **COMPOSITE markers (#193420 `046aa7885cd`, reshaped by #193679 `95dddcf5d63`).**
  A subclass of a builtin container (`list`/`tuple`/`set`/`frozenset`/`dict`/`deque`)
  has TWO independently mutable compartments - the builtin layout storage (VALUE
  axis) and the instance `__dict__` (ATTRIBUTE axis) - which a single-axis marker
  cannot express.
  `ValueAndAttributeMutationExisting(ValueMutationExisting, AttributeMutationExisting)`
  at `torch/_dynamo/variables/base.py:273` and
  `ValueAndAttributeMutationNew(ValueMutationNew, AttributeMutationNew)` at
  `torch/_dynamo/variables/base.py:291` inherit BOTH branches so isinstance-based
  dispatch engages the value machinery (`is_modified`) and the attribute machinery
  (`store_attr_mutations`) for one object. Facts:
  - **Neither can use cooperative `__init__`** - the merged MRO's parents conflict,
    so both call `MutationType.__init__` directly and hand-set `is_modified` /
    `cls_source` (`torch/_dynamo/variables/base.py:286-288`, `:297-300`). A new field
    on either parent is silently uninitialized here.
  - **One VT per container-subclass object (#193679).** `_base_vt` and
    `SideEffects._maybe_composite_mutation` are GONE: `grep -rn
    "_base_vt\|_maybe_composite_mutation" torch/` returns nothing. The UD container
    VTs are multiple-inheritance classes with the UDOV half first, e.g.
    `UserDefinedListVariable(UserDefinedObjectVariable, ListVariable)`
    (`torch/_dynamo/variables/user_defined.py:5796`; dict :5293, OrderedDict :5391,
    defaultdict :5694, set :5718, frozenset :5745, deque :5842, tuple :5882).
  - **`ValueAndAttributeMutationNew` is defined but has NO users** (only its
    definition matches in `torch/`). New objects get plain `AttributeMutationNew`
    (side_effects.py:971), and `_codegen_attribute_mutation` treats that as
    `contents_modified = True` (`torch/_dynamo/side_effects.py:1998-1999`).
  - `UserDefinedObjectVariable.is_base_vt_modified` is **deleted** -
    `grep -rn is_base_vt_modified torch/` returns nothing.
  - **Replay-matcher consequence of the MI switch:** because a user
    list/deque/dict/set subclass VT now `isinstance`-matches the builtin VT, the
    builtin replay handlers EXCLUDE them explicitly: `list_mutation` and
    `deque_mutation` add `and not isinstance(ctx.var, UserDefinedObjectVariable)`
    (side_effects.py:1578, :1627); `const_dict_or_set_mutation` excludes
    `UserDefinedDictVariable`, `UserDefinedSetVariable` and `DefaultDictVariable`
    (:1662-1670). Those objects replay through `attribute_mutation` (priority 40),
    which dispatches to `_codegen_user_defined_{dict,set,list,deque}_mutation`
    (`torch/_dynamo/side_effects.py:1990-2007`; the set handler is NEW at `:1872`,
    with `_manual_set_update` at :189). **A new builtin-container replay handler
    must add the same exclusion, or it will steal subclass instances at higher
    priority and drop their `__dict__` mutations.**
- mutation_guard.py:
  - `GenerationTracker` - **now a module-level singleton INSTANCE** of the
    `@dataclass(slots=True) class _GenerationTracker` (mutation_guard.py:78-107).
    The classmethods became instance methods. That is source-compatible for
    `GenerationTracker.tag(...)` / `.generation` callers, but `GenerationTracker` is
    no longer a type. Fields: a global `generation` counter (:81), bumped DIRECTLY by the `on_enter` of
    `OptimizeContext` (`eval_frame.py:1515-1516`) and of `RunOnlyContext` (`eval_frame.py:1579-1580`; cudagraph trees
    rely on it). **The `Module.__init__` patch is installed at `OptimizeContext.__init__`** (`eval_frame.py:1513`), i.e.
    at `torch.compile(...)` / decorator time, not on first entry, and `install_generation_tagging_init` no longer
    touches the counter (#199201, relanded 10-15 `348dd23bd1f` after its 10-08 revert). So a module built after
    `torch.compile(...)` but before the first call is tagged with the pre-entry generation and is NOT "created in the
    current generation" at that first call. `tag()` (:84) stamps every nn.Module at construction via
    the monkey-patched `Module.__init__`/`__setstate__` (`install_generation_tagging_init`,
    :135). The patch sentinel is now `Module.___has_generation_tag_patch`, probed
    with try/except (:143-145, set at :162). `check(obj)` (:95) is True if the module was created
    in the current generation -> treated dynamic.
  - `is_dynamic_nn_module(obj, is_export)` (mutation_guard.py:110) - decides
    whether an nn.Module is traced unspecialized/dynamic. Called from
    `variables/builder.py:3115` and `output_graph.py:1886`.
    **VERIFIED 2026-09-04 (re-checked 10-05, unchanged), and it substantiates issue
    #195897:** for a plain `torch.nn.Module` the `not is_export or
    config.install_free_tensors` arm at :122-125 returns True unconditionally
    outside export, so the ONLY way to get `False` off this function in a normal
    compile is the escape hatch `torchdynamo_force_dynamic = False`, which
    `inspect.getattr_static` reads and RETURNS directly at :118-121. Since
    `NNModuleVariable` is constructed only on that `False` (`register_attr_or_module`, `output_graph.py:1886`;
    the sourced branch calls `VariableBuilder.create_internal_nn_module`, `output_graph.py:1965` ->
    `variables/builder.py:991`, the class's only constructor call since the 10-30 builder migration), the class is
    reachable today essentially only through that attribute. #195903 proposed deleting it and was closed unmerged.
  - `unpatched_nn_module_init` (:29) - the module's most-used export today
    (imported at `variables/user_defined.py:3453,4013,4231`, `variables/misc.py:56`).
  - `MutationTracker` / `watch` / `ensure_patched` (mutation_guard.py:32/52/62) -
    setattr-hook invalidation mechanism. **Re-confirmed 2026-10-05: still ZERO
    callers anywhere in `torch/`** (the only cross-file imports of this module are
    `GenerationTracker`, `is_dynamic_nn_module`, `install_generation_tagging_init`
    and `unpatched_nn_module_init`, plus builder's `mutation_guard.is_dynamic_nn_module`).
    Legacy/unused for guard invalidation.

## What gets tracked (table)

Line numbers below are the REGISTERED HANDLER that emits the replay (see the next
section); all in `side_effects.py` unless noted.

| Kind | Recorded by | mutation_type | Stored in | Replayed by (handler, priority) |
|------|-------------|---------------|-----------|-------------------------------|
| attr set on existing obj | `store_attr` (541) | `AttributeMutationExisting` | `store_attr_mutations` | `attribute_mutation` (1981, p40): `object_setattr_ignore_descriptor` for `INSTANCE_DICT` (2086-2088), `object.__setattr__` when `needs_slow_setattr()` (2103), else `STORE_ATTR` (2118) |
| attr del | `store_attr` (val=`DeletedVariable`) | AttributeMutation* | same | same handler: `object_delattr_ignore_descriptor` (2060) or `DELETE_ATTR` (2080) |
| new object attrs | `track_object_new` (803) | `AttributeMutationNew` | same | constructed in `codegen_save_tempvars` (1159) via `base_cls.__new__`; frozen-dataclass attrs set there with `object.__setattr__` (1311-1323) |
| list mutation | `mutation` (1138) | `ValueMutation*` | `is_modified` flag | `list_mutation` (1581, p90): `old[:]=new` `STORE_SUBSCR` (1596) |
| bytearray mutation (**NEW**, #192205) | `mutation` | `ValueMutation*` | flag | `bytearray_mutation` (1605, p85): same `old[:]=new` pattern (1620) |
| dict / set / OrderedSet mutation | `mutation` | `ValueMutation*` | flag (+`has_new_items`) | `const_dict_or_set_mutation` (1674, p70): `update` [+`clear`]; `OrderedSetVariable` added (#196167, 1656); UD dict/set and `DefaultDictVariable` excluded (1662-1670) |
| defaultdict (plain or UD) | `mutation` / `store_attr` | `ValueAndAttributeMutationExisting` | flag + `store_attr_mutations` | `attribute_mutation`: contents via `_codegen_const_dict_or_set_mutation` (plain, 1994-1995) or the UD dict path (1990-1991), then `default_factory` as an attr |
| UD list/deque/dict/set subclass | `mutation` / `store_attr` | `ValueAndAttributeMutationExisting` (existing) / `AttributeMutationNew` (new) | flag + `store_attr_mutations` | `attribute_mutation` -> `_codegen_user_defined_{dict,set,list,deque}_mutation` (1781/1872/1834/1910) |
| deque mutation | `mutation` | `ValueMutation*` | flag | `deque_mutation` (1625/1630, p80): **UPDATED 2026-10-11 (#200528):** one `deque.__init__(contents, maxlen)` call on the source (identity preserved); the finite-`maxlen` graph break is gone |
| cell / closure write | `store_cell`->`store_attr` (633/649, name `cell_contents`) | AttributeMutation* | `store_attr_mutations` | `cell_mutation` (1752, p50): `cg.create_store_deref` (1777) |
| cell delete | same, val=`DeletedVariable` | AttributeMutation* | same | `cell_mutation`: **LOAD_CONST None -> STORE_DEREF -> DELETE_DEREF** (1770-1772), because `DELETE_DEREF` on an already-empty cell raises `NameError` and the real cell may be empty at replay time; the inlined-cell case instead calls `clear_cell` from the attribute handler (2042) |
| global write | `store_global`->`store_attr` (693) | `AttributeMutationExisting` (`NewGlobalVariable`) | same | `attribute_mutation`: `STORE_GLOBAL` (2033), asserting the source is a `GlobalSource` (2028) |
| global delete (#197056, 11-18, verified `a0d6ded4d61`) | `DELETE_GLOBAL` (`symbolic_convert.py:2640`, inlined `:6719`) stores a `DeletedVariable` on the per-name global VT | `AttributeMutationExisting` | same | `DELETE_GLOBAL` suffix (`side_effects.py:2056-2066`), emitted ONLY if the name is still in `global_scope` at codegen; a store-then-delete nets out to nothing. Membership is guarded with `DICT_CONTAINS`/`DICT_NOT_CONTAINS` on the module `__dict__`. Deleted names are tracked in `OutputGraph.deleted_globals_by_dict` (`output_graph.py:795`), which is NOT part of `SideEffects.clone()`. Graph-breaks: GB4909 (globals of no registered module), GB2259 (module/`__dict__` access racing the replayed delete), GB8630 (module `__getattr__`). Open limitations: #205463 |
| torch function mode stack | `mutation` | - | flag | `torch_function_mode_stack_mutation` (1728, p60): `set_torch_function_mode_stack` (1736) |
| list/tuple/list-reverse iterator advance | `mutation` | `ValueMutation*` | flag | `list_iterator_mutation` (2138, p30); `ListReverseIteratorVariable` added (#197454, 2133) |
| count iterator advance | `mutation` | `ValueMutation*` | flag | `count_iterator_mutation` (2163, p20): replay `iter_next` `advance_count` times |
| RNG state | `mutation` (only on the snapshot path - see "RNG" below) | `ValueMutationExisting` (`track_mutable`, builder.py:2247) | flag | `random_mutation` (2181, p10): `<obj>.setstate(<trace-time state>)` (2187-2192) |
| tensor hook | `register_hook` (1337) | - | `tensor_hooks` | `codegen_hooks` (1370), a separate phase - NOT a registry handler |
| autograd save_for_backward | `track_save_for_backward` (1009) | - | `save_for_backward` | `codegen_save_tempvars` (1325-1327), a separate phase |

UserDefined dict/list/set/deque subclasses replay their base container via
`_manual_dict_setitem` / `_manual_list_update` / `_manual_set_update` /
`_manual_deque_update` (side_effects.py:171/184/189/195) to avoid triggering
user-overridden methods; they are reached from inside the `attribute_mutation`
handler (`_codegen_user_defined_{dict,list,set,deque}_mutation`,
:1781/:1834/:1872/:1910). These now reconstruct `var` itself
(`cg(var, allow_cache=False)`, e.g. :1852) rather than `var._base_vt`.

### RNG (random.Random) - #196921 (verified 2026-10-05)

- A draw (`random`/`randint`/`randrange`/`uniform`) on a SOURCED `RandomVariable`
  that is not yet `is_modified` calls `side_effects.check_allowed_side_effect` but
  NOT `mutation()` (`torch/_dynamo/variables/misc.py:2832-2841`), so it schedules no
  `setstate` write-back. The draw is recorded as `RandomCallOnSource(source, name)`
  in `output.random_calls` (`variables/user_defined.py:2271`), and the live object
  is loaded from its source and passed into `__gen_rand_values` at runtime
  (`output_graph.py:359-369`, `:2423-2433`).
- Write-back (`random_mutation`) happens only when something already marked the
  VT modified: `seed`, constant `setstate`, **and also `shuffle` and `sample`**
  (`misc.py:2757`, `:2778`, `:2792`, `:2820`). Once the VT is modified, later draws
  take the snapshot path (`misc.py:2842-2857`).
- **`getstate`/`shuffle`/`sample` on an unmodified sourced RNG do NOT
  graph-break.** `getstate` returns the trace-time shadow state
  (`misc.py:2770`), and `shuffle`/`sample` mark the RNG modified and trace against
  the shadow (`misc.py:2792`, `:2820`). The PR description claims graph breaks, but
  the landed code has none, and its own test records the stale-state behavior as
  `expectedFailure` (`test/dynamo/test_unspec.py:585-592`). Treat this as a known
  correctness gap: a live draw followed by `shuffle`/`sample` writes back a stale
  trace-time state on cache hits. Whether a runtime (non-constant) `setstate`
  graph-breaks or errors (`unwrap_state` -> `as_python_constant`, `misc.py:2747`)
  is UNVERIFIED.

## Replay codegen + ordering

`OutputGraph.codegen_suffix` (output_graph.py:2805) fixes the order:

1. `codegen_save_tempvars` (side_effects.py:1159) - MUST run first (the NOTE is
   at output_graph.py:2812, call at :2815). For every modified
   `AttributeMutationNew` VT, emit construction (`__new__`, `make_cell` at
   :1214-1218, `ExceptionVariable.reconstruct` at :1252-1259, or subclass rebuild)
   and assign a `TempLocalSource` (:1220/:1244/:1259/:1303) so later steps can
   reference the object by source. Also emits `save_for_backward` (:1325).
   Frozen dataclass attrs are set here, right after `__new__`, via
   `object.__setattr__` (:1311-1323) so `__repr__` sees them.
2. `codegen_hooks` (side_effects.py:1370) - only if `config.replay_side_effects`
   (output_graph.py:2827). Emits `register_hook` on sourced tensors.
3. `codegen_cells` then `restore_stack` (output_graph.py:2840/:2842).
4. `codegen_update_mutated` (side_effects.py:1514, called at output_graph.py:2843)
   - emits the actual mutations.

**Replay registry (verified 2026-10-05).** `codegen_update_mutated`
is not an inline if/elif over VT types. It builds one `SideEffectReplayContext`
per modified var (:1533) and asks `_side_effect_replay_registry.lookup_handler(ctx)`
(:1540) which module-level `_codegen_*` handler to run. **Three properties of that
registry are invariants, and the last two are the reason it is safer than the
if/elif it replaced:**

- **Handlers are selected by MATCHER, then ranked by PRIORITY** (:121-137).
  Matchers deliberately OVERLAP - `attribute_mutation`'s matcher is just
  `is_attribute_mutation(var)` (p40, :1978), which is true for many vars a
  higher-priority handler also claims. **So the shipped priorities are load-bearing
  order, not decoration**: list 90, **bytearray 85 (NEW)**, deque 80,
  const_dict_or_set 70, torch_function_mode_stack 60, cell 50, attribute 40,
  list_iterator 30, count_iterator 20, random 10. **Registering a new handler above
  40 silently takes work away from attribute replay**; register below the handler
  you must not shadow.
- **A priority TIE is a hard error**, not a coin flip: two matching handlers at
  the same priority raise
  `RuntimeError("Ambiguous side effect replay handler for <VT>: [names]")`
  (:129-136).
- **No match is also a hard error**: `raise AssertionError(type(var))` (:1542).
  Fail-closed in both directions, which is the design property worth copying (cf.
  the guard-provenance totality argument in 10-invariants.md Package / precompile).
- Out-of-tree registration is supported: `register_side_effect_replay_handler`
  (:149) is a decorator returning a `RegistrationHandle` whose `deregister()`
  removes the handler (:113-119).

**Ordering is still the reverse-of-reverse dance.** The attribute handler iterates
`reversed(store_attr_mutations[var].items())` (:2023); `codegen_update_mutated`
then applies `for suffix in reversed(suffixes)` (:1546). The double reverse
preserves original program mutation order given Python's stack discipline (push
all reconstructed values first, then `STORE_*` in order).

**`_codegen_attribute_mutation` content dispatch (rewritten by #193679,
side_effects.py:1988-2007).** First it checks `_skip_attribute_mutation_replay`
(:1985). Then dict-like contents decide by `has_new_items()` alone, ignoring the
marker: UD dict (:1990), UD set (:1992), and `DefaultDictVariable` (:1994, which
reuses `_codegen_const_dict_or_set_mutation`). For UD list/deque the decision
comes from the marker: `AttributeMutationNew` -> always rebuild contents;
`ValueMutationExisting` (which includes the composite marker) -> `mt.is_modified`;
anything else -> no contents (:1997-2007). Attribute stores follow.

**`_skip_attribute_mutation_replay` (:1948), consulted first by the attribute
handler (:1985).** Two classes of `AttributeMutationNew` are deliberately NOT
replayed: `FrozenDataClassVariable` (its attrs were already emitted in
`codegen_save_tempvars`, so replaying would double-emit) and **sourceless enum
members** (`enum.Enum`, `torch.DispatchKey`, `torch._C._functorch.TransformType`,
and pybind11 enum members) - because caching mutations like `_inverted_` already
happened on the REAL object during tracing. So "the object is new, therefore its
attrs need replay" is not universally true; check this predicate before adding a
case.

`_get_modified_vars` (side_effects.py:1156) = `id_to_variable.values()` filtered
by `is_modified`. When `config.replay_side_effects=False` (only export), only
`TempLocalSource` (in-region) vars are updated (side_effects.py:1527-1531).

Logging: with `config.side_effect_replay_policy != "silent"`, replayed side
effects are logged (`_maybe_log_side_effect`, :1520-1523) and batched into the
`trace_structured` artifact via `_emit_side_effect_messages` (:1496, called
:1551); `_format_side_effect_message` at :1437.

## Pruning of dead side effects

`prune_dead_object_new` (side_effects.py:1032), called from `compile_subgraph`
(output_graph.py:2368) before codegen. Marks reachable `AttributeMutationNew` VTs
starting from live roots: every tx's `stack` + `symbolic_locals` up the parent
chain, plus non-root cells/freevars, pre-existing VTs, `backward_state`, and
`tensor_hooks` (:1067-1112). Any `AttributeMutationNew` not reached is dropped from
`id_to_variable`; its `store_attr_mutations`/`attr_mutation_kinds` entries are
also dropped **unless it is reachable from a tracked local generator's
stack/locals** (`gen_reachable_new`, :1083-1101, :1127-1136). Pre-existing mutations are always kept. Rationale:
objects created in-region that never escape need no replay.

## Data flow (connections)

- variables/ (base.py): each VT carries `mutation_type` (marker) and `source`.
  `is_side_effect_safe` (base.py:307) enforces HOP scope. VT methods
  (`variables/dicts.py`, `lists.py`, `iter.py`, `misc.py`, `optimizer.py`,
  `torch_function.py`) call `tx.output.side_effects.mutation(self)` or
  `.store_attr(...)` when they model a mutating op.
- output-graph: owns the single `SideEffects` (output_graph.py:877); constructs
  VTs and calls `track_object_existing` on `example_value`s
  (output_graph.py:1944); calls `prune_dead_object_new` (:2368) and
  `codegen_suffix` (:2805) during `compile_subgraph`. `side_effects.is_empty()`
  gates the graph-break fast path that skips `codegen_save_tempvars` (the "no side
  effects, so no new cells created" skip, output_graph.py:2477 and :2488, skip
  body :2490-2496). `is_empty_graph` (output_graph.py:1806) is consulted by
  convert_frame for export/guard-export, not by this fast path.
  `clone()`/`__eq__`/`diff` (side_effects.py:435/399/411) support speculation
  restart + graph-break replay equivalence checks.
- bytecode/codegen (codegen.py `PyCodegen`): all replay is emitted through the
  `cg` on the `SideEffectReplayContext`; reconstruction uses `cg(var)`/`cg(source)`
  and `create_call_function`/`create_call_method`/`create_instruction`. Newly
  created VTs get a `TempLocalSource` during `codegen_save_tempvars` so downstream
  codegen and aliasing resolve to the one instance.
- mutation_guard: orthogonal to `SideEffects`. It governs recompilation/dynamism
  of nn.Modules (via `GenerationTracker` generation stamping and
  `is_dynamic_nn_module`), NOT replay.

## Invariants / footguns

- **`is_modified` is ADDITIVE across two axes** (`torch/_dynamo/side_effects.py:741-754`).
  It returns False for immutable VTs (:742-743) and True for any `*MutationNew`
  (:744-745). Otherwise it ORs a value-axis check (`isinstance(mutation_type,
  ValueMutationExisting) and .is_modified`, :750-751) with an attribute-axis check
  (`item in self.store_attr_mutations`, :752-753), because a builtin-container
  subclass carrying the composite marker can be modified on either axis. Do not
  read it as first-match: a value mutation and an attribute store both count, and
  for a container subclass both arrive on the ONE VT's ONE composite
  `mutation_type` (there is no separate `_base_vt` any more).
  The removal of the `mutation_type is None -> AssertionError` arm did not change
  behavior: `is_immutable()` is exactly `mutation_type is None` (base.py:2929-2931,
  the only definition in `variables/`), and it already returned False at the top.
  The deleted assert was dead code.
- **NEVER capture the `SideEffects` table; resolve it through the `OutputGraph`
  weakref on each access** (side_effects.py:276 and its eight consumers). A HOP
  body REPLACES the table rather than mutating it, so a captured reference reads
  a discarded table and DROPS the mutation silently. See 10-invariants.md
  (Side effects) and #195954.
- **The replay registry's priorities are load-bearing.** Matchers overlap; a new
  handler above priority 40 shadows `attribute_mutation`. A tie raises
  `RuntimeError`, no match raises `AssertionError` (side_effects.py:121-137,
  :1542) - both fail-closed, so a mistake here is loud, but a WRONG priority is
  not. **Since #193679, any builtin-container handler must also exclude the
  UD MI subclasses** (see the composite-marker section).
- **"New object, therefore replay its attrs" is false** for frozen dataclasses
  and sourceless enum members - `_skip_attribute_mutation_replay`
  (side_effects.py:1948).
- Each real object id is tracked at most once; re-tracking raises with both
  sources named (side_effects.py:763-770). `track_attribute_mutation_new` (:793)
  is the exception: it is keyed by the VT's own id and returns early instead.
- `keepalive` must hold every tracked object; otherwise `id()` could be recycled
  and collide in `id_to_variable` (declared side_effects.py:245; appended at
  :774, :801, :817, :975, :986, :1000, :1006 - seven sites, one per tracking entry
  point, so a NEW tracking entry point must add its own append).
- `codegen_save_tempvars` MUST precede `codegen_update_mutated`: new objects have
  no source until save_tempvars assigns a `TempLocalSource`
  (output_graph.py:2812 NOTE).
- Mutation ordering is preserved only via the reverse-of-reverse dance
  (side_effects.py:2023 inner, :1546 outer); anything appending to `suffixes` out
  of order misorders replay.
- Cross-scope mutation inside a HOP is disallowed: `check_allowed_side_effect`
  graph-breaks unless the value was created in the current scope or an allow-flag
  is set (side_effects.py:496, base.py:307). Constant flip-flop attr mutations on
  outer objects are deferred and validated as nullified
  (`defer_side_effect_checks` / `validate_deferred_attr_mutations`,
  side_effects.py:319/:372, snapshot at :339).
- ~~Deque with a finite `maxlen` cannot be a mutated existing object -> graph break~~ **RETIRED 2026-10-11
  (#200528):** `_codegen_deque_mutation` (side_effects.py:1630) now replays the final contents AND `maxlen` through
  `deque.__init__` instead of `clear()`+`extend()`, so bounded deques and a `__init__` that changes `maxlen` replay
  correctly. (`clear()`+`extend()` would have kept the OLD limit and truncated.) Before this fix the graph break never
  fired for INPUT deques anyway, because the builder dropped `maxlen` (variables.md). Exact `deque` only; subclasses
  still take `_codegen_user_defined_deque_mutation` (:1910), which avoids overridden methods.
- Cells without a source cannot be mutated (need source for codegen;
  `track_cell_existing` gives them `mutation_type=None`, :995);
  `store_cell` graph-breaks on immutable cells (side_effects.py:634-640).
- **`DELETE_DEREF` on an already-empty cell raises `NameError`**, so cell-delete
  replay stores a dummy `None` first to make the delete unconditional
  (side_effects.py:1763-1774). A replay that "just emits the opcode the tracer
  saw" is wrong here.
- `config.replay_side_effects=False` (export only, config.py:100) skips replay
  for non-in-region objects and can silently drop eager-visible mutations.
- `config.side_effect_replay_policy` (config.py:113) **defaults to `"info"`, not
  `"silent"`**, and is a behavior switch rather than a verbosity knob: under
  `"warn"`/`"error"` `OutputGraph` warns or RAISES on replayed side effects
  (output_graph.py:2745-2759), and export forces `replay_side_effects=False,
  side_effect_replay_policy="warn"` (functional_export.py:891). It must not be
  changed mid-compile.
- `store_instance_dict_attr` must drop-then-reinsert a re-added deleted key to
  keep `__dict__` ordering observable-correct (side_effects.py:583-599).
- `AttrMutationKind` is a semantic choice, not an implementation detail:
  `GENERIC_SETATTR` preserves descriptor semantics, `INSTANCE_DICT` deliberately
  bypasses them (base.py:180-186), and the replay handler branches on it
  (side_effects.py:2051, :2084).
- `is_dynamic_nn_module` relies on the monkey-patched `torch.nn.Module.__init__`
  (`install_generation_tagging_init`, mutation_guard.py:135); any module built
  during the current generation is treated dynamic.
- **Sourced `random.Random`: a draw is live, but a state op is a snapshot.** Mixing
  them on one unmodified sourced RNG can write back stale state on cache hits (see
  "RNG" above; `expectedFailure` at test_unspec.py:585-592).
- **A reorderable logging call inside a successfully INLINED helper is silently
  dropped** (2026-10-19). `DebuggingVariable.call_function` appends to the
  CURRENT translator's `tx.debug_locals` (`variables/misc.py:2254`), and every
  translator, inlining ones included, starts with its own empty list
  (`symbolic_convert.py:5501`, in `InstructionTranslatorBase.__init__`). Nothing
  copies an inlining translator's list to its parent. The replay at
  `output_graph.py:2832` walks only the `tx` handed to `compile_subgraph`, the
  root. Repro: with
  `log` registered, `f` calling `log("outer")` and then a helper calling
  `log("inner")` under `fullgraph=True` logs only `['outer']`, with no warning.
  The helper's call runs only if the helper graph-breaks and runs eagerly. Separately,
  `output_graph.py:2830` has a TODO: debug_locals do not work across nested graph
  breaks.

## Open questions

- ~~Can any VT reach `is_modified` with `mutation_type is None`?~~ **ANSWERED
  10-05:** yes, and it returns False through `is_immutable()` at
  side_effects.py:742-743, as it always did. The removed assertion was unreachable.
- `MutationTracker`/`watch`/`ensure_patched` (mutation_guard.py:32/52/62) still
  have **zero callers anywhere in `torch/`** (re-checked 2026-10-05, tree-wide).
  Either genuinely dead or reached through an external registration path nobody
  in-tree exercises. Deleting it is a cheap, testable cleanup that nobody owns.
- Exact interaction of `mutated_sources`/`traced_sources` with subgraph
  reuse/`graph_deduplication` not fully traced here (only the `load_cell` /
  `load_global` / `store_global` source-recording at side_effects.py:651-706 was
  read). UNVERIFIED
- `track_runahead_tensor_and_symvar_side_effects` (side_effects.py:1018) role in
  HOP subgraph input-lifting only skimmed. UNVERIFIED
- The replay registry supports out-of-tree handlers via a public-looking
  `register_side_effect_replay_handler` (:149) with a deregister handle. Whether
  anything outside PyTorch uses it, and therefore whether the priority numbers are
  a de-facto public contract (cf. `tp_*_impl` names being de-facto public API, 15-conventions), is
  UNVERIFIED and worth settling before the numbers are renumbered. (#192205 already
  slotted bytearray in at 85 without renumbering.)
- `ValueAndAttributeMutationNew` (base.py:291) has no users. Delete it, or route
  new container subclasses through it? Today `contents_modified = True` for every
  `AttributeMutationNew` UD list/deque, which always rebuilds contents for escaping
  new objects.
