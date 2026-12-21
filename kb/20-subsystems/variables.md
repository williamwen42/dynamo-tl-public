# Subsystem: VariableTracker hierarchy

> Architecture deep dive. The symbolic values Dynamo manipulates while symbolically
> executing bytecode. Everything on the symbolic stack / in symbolic_locals is a
> VariableTracker (VT). Citations are `path:line` under
> `torch/_dynamo/variables/` unless noted (`../foo.py` = `torch/_dynamo/foo.py`).
> Last verified against pytorch `27d725bfca8` (2026-11-15); line numbers drift, re-verify before quoting.
>
> **STRUCTURAL CHANGE 2026-10-03:** three introspection rules landed from ezyang's
> agent stack, plus one from the CPython wave. (1) `TorchInGraphFunctionVariable.tp_getattro_impl` constant-folds
> `__name__`/`__qualname__`/`__module__`/`__doc__` when the value is a literal (`_CONSTANT_FN_METADATA_ATTRS`,
> `torch.py:1013`; check at `:3925`). It installs no guard; the comment's immutability argument holds for builtins
> and descriptors, not for in-graph Python functions (#196049). (2) `CustomClassObjectVariable.tp_getattro_impl`
> raises an observed `AttributeError` for ANY name the real opaque object lacks (`script_object.py:406`), so the
> rule is now "absent -> AttributeError, present-but-unregistered -> graph break". The decision is a trace-time
> `hasattr` under a type-level guard (#196050). (3) `SuperVariable.call_method` models `super().__init__(*args)`
> hitting a C `BaseException.__init__` slot wrapper as `objvar.args = list(args)` (`misc.py:274-285`). It applies
> only to `UserDefinedExceptionObjectVariable`, without kwargs, and when the defining C type has
> `BaseException`'s `__basicsize__` (#196051). (4) `ConstantLikeVariable.call_method` turns a `TypeError`/`ValueError`
> from the constant call into an observed exception (`misc.py:2429`), and `call_bytes` constant-folds
> (`builtin.py:2194`) (#197499). This continues the 10-02 #198590 pattern: every constant-fold site must re-raise
> through `raise_observed_exception` with the ORIGINAL args.
>
> **STRUCTURAL CHANGE 2026-10-02:** #197781 (`9ce9cbd1525`, KarhouTam) gives
> `ClassMethodVariable` / `StaticMethodVariable` (`descriptors.py:900` / `:819`, moved by #202268) TWO construction paths. (1)
> **Constructor path:** `classmethod(f)` / `staticmethod(f)` in user code reaches
> `BuiltinVariable.call_classmethod` / `call_staticmethod` (`builtin.py:3046` / `:3051`), which wraps the
> function VT. These types are routed to `BuiltinVariable` because `trace_rules.lookup_callable` only asks
> "callable and in `builtins`", even though they are types. (2) **Descriptor path:** a class-`__dict__` read in
> `object_protocol._resolve_descriptor_get` now uses `from_descriptor` (`descriptors.py:926` / `:845`), and a classmethod found
> on a class is the new subclass **`ClassAttrClassMethodVariable`** (`descriptors.py:1017`), which knows its attribute name, so
> the bound method gets a source. `generic_getattr` also runs `tp_descr_get_impl` when it reads back a PENDING
> store of a static/classmethod onto a class (`C.h = staticmethod(f); type(C.h)` -> `function`). The constructor
> needs no new guards: the VT wraps an already-tracked function.
>
> **STRUCTURAL CHANGE 2026-09-30: the `_base_vt` composition model is GONE** (#193679, `95dddcf5d63`, landed
> 09-29 on its third attempt). `grep -rn _base_vt torch/_dynamo` = 0 at `0506d907c96`.
> - **Builtin-container subclasses are now MULTIPLE INHERITANCE, UDOV first:** `UserDefinedDictVariable(UserDefinedObjectVariable,
>   ConstDictVariable)` (`user_defined.py:5293`), `UserDefinedOrderedDictVariable(UserDefinedDictVariable, OrderedDictVariable)`
>   (`:5391`), `UserDefinedDefaultDictVariable(UserDefinedDictVariable, DefaultDictVariable)` (`:5691`),
>   `UserDefinedSetVariable(..., SetVariable)` (`:5715`), **NEW `UserDefinedFrozensetVariable(..., FrozensetVariable)`**
>   (`:5742`), `UserDefinedListVariable(..., ListVariable)` (`:5793`), `UserDefinedDequeVariable(..., DequeVariable)`
>   (`:5839`), `UserDefinedTupleVariable(..., TupleVariable)` (`:5879`), plus `UserDefinedExceptionObjectVariable(UDOV,
>   ExceptionVariable)` (`:5045`) and `UserDefinedConstantVariable(UDOV, ConstantVariable)` (`:5210`). C3 puts the UDOV
>   half ahead of the builtin half, so user overrides win and unoverridden methods fall through to the builtin VT's
>   storage on the SAME object. (The PR body says `UserDefinedList`; the class is `UserDefinedListVariable`.)
> - **FOOTGUN (promoted to 10-invariants):** every `isinstance(vt, ListVariable/ConstDictVariable/SetVariable/
>   TupleVariable/DequeVariable)` now ALSO matches user subclasses (~100 such sites in `torch/_dynamo`). The PR had to
>   add explicit `and not isinstance(ctx.var, UserDefinedObjectVariable)` exclusions to the `list_mutation` and
>   `deque_mutation` replay matchers, and a `UserDefinedDictVariable/UserDefinedSetVariable/DefaultDictVariable`
>   exclusion to `const_dict_or_set_mutation` (`../side_effects.py`), so subclasses route to the composite handlers.
> - **Composite mutation type is now CHOSEN BY THE BUILDER, not derived:** `SideEffects._maybe_composite_mutation` is
>   deleted; `track_object_existing` takes `mutation_type_cls` and `builder.py` passes `ValueAndAttributeMutationExisting`
>   at its container-subclass wrap sites (`builder.py:1545`, `:2589`, `:2632`, `:2659`, `:2683`; verified at `9a53e4be528`).
>   `ValueAndAttributeMutationNew` (`base.py:291`) is now DEFINED BUT UNUSED.
> - New replay handler `_codegen_user_defined_set_mutation` + `_manual_set_update` (`../side_effects.py:1872`, `:189`);
>   `track_object_new` now routes `OrderedDict` subclasses to `UserDefinedOrderedDictVariable` and splits
>   `frozenset` from `set`.
> - **The exception VT family MOVED `misc.py` -> `exception.py`** in the same commit: `FrameSummaryVariable` (`exception.py:42`),
>   `TracebackVariable` (`:64`), `ExceptionVariable` (`:188`), `StopIterationVariable` (`:504`), `_KwargAttrExceptionVariable`
>   (`:546`), `AttributeErrorVariable` (`:576`), `NameErrorVariable` (`:585`). The misc.py tp_ table metric
>   RE-PARTITIONED: 15 -> **6 in misc.py + 9 in exception.py** (conserved), `def tp_getattro_impl` 7 in misc.py + 1
>   in exception.py. Sum both files.

## Purpose

A VariableTracker is Dynamo's symbolic proxy for a Python value seen during
tracing. It answers "what is this value, where did it come from (source, for
guards), what can I do with it (call/getattr/iterate/arith), how do I rebuild it
in output bytecode (reconstruct), and may I mutate it (mutation_type)". Real
Python objects become VTs via the builders; VTs then drive `symbolic_convert`
opcode handlers and accumulate FX nodes + guards + side effects.

## Key classes / functions

- `VariableTracker` base class - base.py:1793. Metaclass `VariableTrackerMeta`
  base.py:1756 registers every subclass in `all_subclasses` and swaps in
  `ImplicitRealizingVariableTrackerMeta` (base.py:1785) so `isinstance` transparently
  realizes lazy VTs.
- `VariableTracker.build(tx, value, source=None, realize=False)` - base.py:2904.
  The canonical factory. `source is None` -> `SourcelessBuilder.create`;
  `realize=True` -> eager `VariableBuilder`; a sourceful primitive goes through
  `LazyConstantVariable.create` (which remains eager for a constant-only Source);
  other sourceful values -> `LazyVariableTracker` unless a source-cache hit already
  supplies a concrete VT.
- `VariableBuilder` - builder.py:955. Wraps a *sourced* real Python object into a
  VT and installs guards. Entry `__call__`/`_call_impl` builder.py:1112,1096;
  type dispatch table `_type_dispatch_impl` builder.py:1248 (called by `_type_dispatch`
  at :1243); fallback isinstance chain in `_wrap` builder.py:1388.
- `SourcelessBuilder` - builder.py:5694; `SourcelessBuilder.create` - builder.py:5787.
  Stateless type->VT for values born during tracing; produced VTs are UNGUARDED by
  construction - stated in the class docstring (builder.py:5701, "Objects produced
  here are born UNGUARDED due to the nature of sources!").
- **VT construction is a soundness boundary, not only constructor deduplication.**
  Prefer `VariableTracker.build` for Python values: a sourceful value reaches
  `VariableBuilder` when realized, which owns any guards required by the selected VT
  (`base.py:2904-2932`, `builder.py:955-1167`, guard installation at `builder.py:1233-1240`).
  The source must reconstruct the exact value using the same lookup semantics; an
  approximate `AttrSource` can invoke a descriptor or metaclass hook and guard a
  different value. Sourceless construction adds no guards (`builder.py:5694-5704`).
  Keep direct concrete construction inside builder/factory paths when possible;
  exceptions need a local rationale identifying the builder invariant they cannot
  satisfy. Compiler-owned values may need to bypass user-configurable callable
  classification. **[LANDED 10-30 as #199827-#200474, verified at `f54ebe9c578`]** That bypass
  goes through narrow `create_internal_*` entry points: `VariableBuilder` has ten (`builder.py:959-1085`,
  e.g. `create_internal_user_function` :959, `create_internal_skip_function` :984), and `SourcelessBuilder`
  (`builder.py:5694`; UNGUARDED docstring :5701) has eight (`:5711-5751`, e.g. `create_internal_builtin` :5722,
  which returns an exact `BuiltinVariable`, exception types included). `VariableTracker.build`'s docstring is
  now the written contract (`base.py:2904-2921`). A caller-selected VT type uses an exact owner-local
  `create` factory, which neither reclassifies nor adds guards. Sourced polyfills are validated and guarded in
  `VariableBuilder.wrap_polyfilled_function` (`builder.py:967`). Raw `VT(...)` outside `builder.py` is
  lint-banned (`RAW_VT_CONSTRUCTION`; exemptions `# noqa: RVT001`; rules in 15-conventions). Interned
  constants are copy-on-write for source locations (`ConstantVariable.with_source_location` returns a fresh VT for the
  four singletons, `constant.py:619-627`; the base assigns and returns `self`, `base.py:2857`; #199827). The tradeoff is deliberate: builder guards can add compilation/recompilation cost, but omitting a
  required guard can reuse an invalid graph. Deferred guard gaps the stack names but leaves open: user-defined methods,
  autograd forward, super methods, `HOP.__call__`, and the property-getter raw path (#200472).
- `LazyVariableTracker` / `LazyCache` - lazy.py:136 / lazy.py:23. (lazy.py:68 is
  `ComputedLazyCache`, added by the lazy-constant-ops work #189642.) Defers VT
  construction (and thus guard installation) until first real use.
- `LazyConstantVariable` - lazy.py:375. Lazy wrapper for int/float/bool/str that
  installs only TYPE_MATCH on type queries and upgrades to CONSTANT_MATCH on full
  realization (contract documented lazy.py:375-389; TYPE_MATCH install :428-440,
  CONSTANT_MATCH subsumption :457-468 - note it KEEPS TYPE_MATCH for SymNodeVariable).
  [11-01: lazy.py changed after 10-23 (#198988, #198992, and the VT-builder stack). The computed-op
  whitelist `_COMPUTED_LAZY_CONSTANT_OPS_BY_ARITY` (builtin.py:293) now includes `str`, `~`, `//` and `%`; division
  folds lazily only with a REALIZED divisor and no int->float overflow risk (lazy.py:611-620), since an unguarded
  divisor could become zero on a later call.]
- `install_guard(*guards, skip=0)` - ../guards.py:7461; `Source.make_guard(fn)`
  ../source.py:521. The guard-attach primitive used throughout the builders and
  VT methods.
- `MutationType` + subclasses - base.py:126-310 (`SourceType` begins at :107).
  `print_cpython_to_vt_mapping` base.py:3639 dumps the CPython-type -> VT map
  from `_cpython_type`. [11-07, #203425] `_cpython_type` is a class-level mapping tag, read per
  class from `vt_cls.__dict__` (base.py:3667). It is not a substitute for `python_type()`:
  `ConstDictVariable.python_type` now returns `dict` (dicts.py:271), and `OrderedDictVariable`
  (dicts.py:1020) and `DefaultDictVariable` override it explicitly.

## The VariableTracker base contract

Construction / identity:
- `__init__(*, source, mutation_type, source_location, dict_vt)` - base.py:3459.
  Validates a supplied source/mutation_type pairing (base.py:3479-3504): `*MutationNew` must
  have `source is None`; `*MutationExisting` must have a source.
- VTs are conceptually immutable after publication/caching; derive changed values with
  `clone(**kwargs)` (base.py:1885). Controlled construction/tracking may still fill
  `source` or `mutation_type` before the VT is published. Fields in `_nonvar_fields`
  (base.py:1871) are treated as opaque/non-VT payload and are skipped by `visit`
  (base.py:1892) and `LazyVariableTracker.realize_all`
  (lazy.py:272). Every subclass extends `_nonvar_fields` with its own scalar fields.
- `source: Source | None` - provenance; drives `make_guard` (base.py:2186) and
  reconstruction. `SourceType` invariant (base.py:107-122): Existing VTs must have a
  source; New VTs usually have `source is None`.

Value/constant queries (override points):
- `as_python_constant()` base.py:2028 (raises `AsPythonConstantNotImplementedError`);
  `is_python_constant()` base.py:2044; `guard_as_python_constant()` base.py:2032
  (forces constant-ness or graph breaks); **[11-01, #202378] the base `is_python_constant` PROBES by calling
  `as_python_constant()` (base.py:2044-2049), so a VT whose `as_python_constant` guards (`SliceVariable`, via
  `guard_if_dyn`) specialized on a mere constant-ness query. `SliceVariable`, `BaseListVariable` (with a
  `_checking_python_constant` re-entrancy flag for self-referential lists) and `DequeVariable` now override it
  side-effect-free (lists.py:198-206, :1727, :3217); see 10-invariants "a constant-ness PROBE must not specialize".** `python_type()` base.py:1968
  (+ `python_type_name()` :1999); `const_getattr()` base.py:2191.
- `as_proxy()` base.py:2344 -> the FX proxy / literal used when this VT becomes a
  graph input/arg; `is_proxy()` base.py:2337, `maybe_fx_node()` base.py:2347.

Behavior (the "call into it" surface, mostly modeling CPython type slots):
- `call_function` base.py:2491, `call_method` base.py:2621 (huge dunder dispatcher
  routing `__getitem__/__setitem__/__len__/__iter__/__hash__/__eq__` and the full
  `nb_*`/`sq_*`/`mp_*` number/sequence/mapping slot families to per-VT `*_impl`
  hooks that default to graph break or `ConstantVariable(NotImplemented)`).
- **Handler names below are the POST-#191011 ones** (see the NAMING block under
  `_SLOTDEFS`): `tp_getattro_impl` base.py:2284 (PyObject_GenericGetAttr emulation,
  falls back to `const_getattr`), `call_obj_hasattr` base.py:2396,
  `tp_iter_impl`/`tp_iternext_impl` base.py:2405,2903, `nb_bool_impl` base.py:2051,
  `tp_hash_impl` base.py:2074 (renamed from `hash_impl` by #202613 on 11-05, no alias; returns
  `(int, bool)`, routed through `_wrap_hashfunc` base.py:642), `tp_richcompare_impl` base.py:2109, `tp_repr_impl` base.py:2981,
  `tp_str_impl` base.py:2999.
- Base defaults call `unimplemented(...)` (graph break) so unhandled ops surface
  loudly; this is the primary "VT doesn't support X" -> graph-break path.
- **[10-23] EXCEPTION: `tp_repr_impl`/`tp_str_impl` no longer graph-break by default (#200001 + #200003, relanded
  10-22 after the 10-19 autorevert).** The base slots (`base.py:2981`, `:2999`) are now ports of
  CPython's `object_repr`/`object_str`. The address prints as the fixed `REPR_ADDRESS_PLACEHOLDER = "0x..."`
  (`base.py:50`), so a repr never bakes one instance's id into a reused graph and needs no ID_MATCH guard. Before
  this, a graph break in the base slot was caught by `BuiltinVariable`, which constant-folded `repr(value)`. That
  hid the missing per-type slots and froze a plain object's address into the graph. Every VT with its own CPython
  tp_repr now needs its own slot. Most use `python_constant_repr_impl` (`object_protocol.py:1896`), which calls the
  real repr on the constant or graph-breaks when unknown. Cycle detection moved out of `generic_repr`
  (`object_protocol.py:511`, now a plain `PyObject_Repr` port) into the container reprs, through
  `repr_guard` (`:492`, Py_ReprEnter/Leave). `repr_recursive_sentinel` is gone. Container subclasses now print
  CPython's nested placeholder (`[[...]]`, `{'k': {...}}`). The first landing was autoreverted because
  `str(op_overload)` returned the `__repr__` text under Dynamo.
- **[CHANGED 2026-08-27] `nb_bool_impl`'s base default flipped from a
  `None` SENTINEL to a hard `unimplemented`, and slot ABSENCE became DATA instead.** It used to be
  `def nb_bool_impl(...) -> VariableTracker | None: return None`, with the docstring "Returns None when the
  type has no nb_bool, causing generic_is_true to fall through to length check, then truthy default" - i.e.
  the caller distinguished "no `__bool__`" from "a `__bool__` that answered" by testing the RETURN VALUE.
  Now the return type is non-Optional and the base body raises
  `unimplemented(gb_type="Missing nb_bool_impl override", hints=[*DYNAMO_BUG])` (`base.py:2051-2059`).
  **The fall-through did not disappear; it moved to a slot-presence check on the type object.**
  `generic_is_true` (`object_protocol.py:450`, mirroring `PyObject_IsTrue`, resolution order
  constants -> nb_bool -> mp_length/sq_length -> truthy) now guards the call with
  `if obj.tp_as_number.nb_bool:` (`object_protocol.py:467-468`) and only then calls `nb_bool_impl`.
  `tp_as_number` is the computed `PyNumberMethods` on the VT's type object (`base.py:1122`, filled from the
  slot masks at `base.py:1179`), and `__bool__`/`nb_bool_impl` is registered as an `NBSLOT` in `_SLOTDEFS`
  (`base.py:1451-1456`). **Why this is the better design and worth generalizing: a `None` return conflates
  "the slot is absent" with "the slot ran and produced nothing", and every caller has to remember the
  convention. Moving absence into the slot table makes it queryable, makes the handler total, and turns a
  missing override into a loud DYNAMO_BUG instead of a silent truthy default.** Consequence for readers of
  older notes: reaching the base `nb_bool_impl` is now a Dynamo bug by definition, not a supported path.

Reconstruction:
- `reconstruct(codegen)` base.py:2374 (+ `reconstruct_pycode` :2377) emits bytecode to rebuild the value in the
  output frame (used for outputs / side-effect replay). Default raises.

Mutation:
- `mutation_type: MutationType | None` - set in `__init__` base.py:3475.
  `is_mutable`/`is_immutable` base.py:2895,2788: `mutation_type is None` == immutable. See MutationType section.
- `get_value_for_setattr()` base.py:2216 (returns None by default) - opt-in hook
  that extends attribute mutation BEYOND `UserDefinedObjectVariable` (#187531,
  landed 2026-07-30). A VT overrides it to return its wrapped Python object;
  `_call_setattr` (builtin.py:3885) then lazily registers that object for mutation
  tracking (`track_object_existing` + `store_attr`), after which later setattrs take
  the ordinary `is_attribute_mutation` path. Current opt-ins (re-checked 08-09, still
  exactly four):
  `UserDefinedClassVariable` (user_defined.py:452, guarded against `ban_mutation` +
  torch-internal classes), `UserFunctionVariable` (functions.py:642),
  `SkipFunctionVariable` (functions.py:2838), `PolyfilledFunctionVariable`
  (functions.py:4128). `PythonModuleVariable` needs no hook (the builder pre-tracks
  it). Companion: `_hasattr_check_side_effects` (base.py:2385) so `hasattr` observes PENDING mutations.
  [CHANGED 2026-11-15, #197322] The base `call_obj_hasattr` (base.py:2396) no longer calls it; it now
  raises `NotImplementedError`. The remaining overrides call it themselves (functions.py:615, :3444;
  user_defined.py:2221, which refines it at :2187). The generic path is `generic_hasattr_str` -> `generic_getattr`, and
  the side-effects check lives in that wrapper (object_protocol.py:2582), not in `object_generic_getattr` (:2485).

Laziness:
- `realize()` base.py:2861 (identity on base; overridden by Lazy), `unwrap()`
  base.py:2865, `is_realized()` base.py:2869.

Self-reference guard:
- `__init_subclass__` base.py:3542 wraps each subclass's `as_python_constant` and
  `reconstruct` with a per-call-chain re-entrancy guard (`_add_call_once_guard`
  base.py:3579, `_vt_active_calls` ContextVar base.py:102) so a self-referential
  container (`l=[]; l.append(l)`) is treated as non-constant / graph-breaks on
  reconstruct rather than infinite-looping.

### Slot dispatch: _SLOTDEFS + the three tp_ tables (base.py)

This is what grew `base.py` by ~1700 lines between 2026-07-16 and 08-01 (the slot /
tp_methods / tp_getset migration, themes #1-#2). Tables mirroring CPython's
`Objects/typeobject.c`.

The rules for writing NEW slot-format code are in `kb/15-conventions.md`; this section is the why.

**`tp_new` / `tp_init` (landed 11-02, #202836-#202838, `09489ff8497`).** `TPSLOT("__new__", "tp_new_impl", TP_NEW, _wrap_new)` now
exists (`variables/base.py:1326`). It is the ONE slot whose `self` is not an instance: `self` is the type `__new__` was found on (e.g.
`BuiltinVariable(set)`), and `args[0]` is the `cls` being built, possibly a subclass via `super().__new__(cls, ...)`. Callers must not
forward `args[0]` to `args[0].call_method`. The base `tp_new_impl` (`:2447`) ports `object_new`: it graph-breaks ("missing tp_new") for any
type other than `object`, raises CPython's two `TypeError`s on excess args, and otherwise calls `track_new_user_defined_object` without
recording the ignored args. Overrides live on the constructible-type VTs (`builtin.py:2000`, `:3604`, `:4177`; `sets.py:608`). The base
`tp_init_impl` (`base.py:2420`) is now `object_init` instead of a graph break, and `type_init` is a shared helper (`object_protocol.py:1920`). So
`object.__init__(obj, 1)` and `super().__init__(a)` now RAISE as in CPython, where before they were silently accepted as no-ops. Where
modelling `__init__` would be wrong (re-initializing a `bytearray`, a custom metaclass `__init__` on an existing class) the code
graph-breaks explicitly. Descriptor VTs return themselves for `obj=None` (#202836), as `wrapperdescr_get`/`member_get`/`getset_get` do.

**NAMING CORRECTION (08-09): there is no `tp_slots` attribute.** `grep -rn tp_slots
torch/_dynamo/` returns ZERO hits on `2942118cd98`. "tp_slots"
is workstream shorthand taken from PR titles; the actual dunder-slot mechanism is
`_SLOTDEFS`/`SlotDef`/`Py{Number,Sequence,Mapping}Methods` in `base.py`. Read
"tp_slots" as the *direction*, and cite `_SLOTDEFS` for the *thing*.

- **`_SLOTDEFS`** (base.py:1252, header comment :613-625) - Dynamo's analog of CPython's
  static `slotdefs[]`. ONE GLOBAL table shared by every type, mapping a dunder name to
  the VT method implementing it (`impl`, the slotdefs "function" column) plus a `wrapper`
  adapting a generic call into that impl's arity/operand order (the "wrapper" column).
  Entries are `SlotDef` (base.py:1199) built by `TPSLOT`/`NBSLOT`/etc. carrying a
  `SlotGroup` (base.py:1026) and a bit in that group's sub-struct, mirroring
  `Py{Number,Sequence,Mapping}Methods`; reflected ops share the forward slot's
  group/slot. Wrappers are the `_wrap_*` family (`_wrap_unaryfunc` base.py:628,
  `_wrap_binaryfunc`, `_wrap_getattro`, ...). Unlike CPython there is NO slot offset -
  dispatch only needs which impl to call, and MRO lookup already answers whether a name
  resolves. **Per-VT variation is only WHICH `*_impl` is overridden; the table itself
  never varies.** It lives in `base.py` deliberately, next to the `*_impl` methods it
  names, so both consumers (`call_method` here and `getattro` in `object_protocol.py`)
  read it without an import cycle. `_BIT_FIELD` (base.py:1131) is checked against the
  slot fns at import (:1158) so the table and the sub-struct layouts cannot silently
  diverge.
  **NAMING (#191011 "Standardize slot handler naming to `<family>_<slot_name>_impl`",
  landed 2026-08-10 20:00Z; RE-VERIFIED 2026-08-11 on `2e79099e660`): the impl name is
  the C SLOT name, not the dunder** - `getattro_impl`->`tp_getattro_impl`, `str_impl`->
  `tp_str_impl`, `repr_impl`->`tp_repr_impl`, `richcompare_impl`->`tp_richcompare_impl`,
  `bool_impl`->`nb_bool_impl`, `setattro_impl`->`tp_setattro_impl`, and
  `sq_length`/`sq_contains`/`mp_length` each gaining an `_impl` suffix
  (base.py:1244 `TPSLOT`, table :1252; `_SLOT_FN` updated in the same commit).
  Counts at HEAD, useful as the "did a rename land" check: `tp_getattro_impl` 34 defs,
  `tp_richcompare_impl` 51, `tp_repr_impl` 29, `sq_contains_impl` 12, `sq_length_impl` 11,
  `mp_length_impl` 7, `nb_bool_impl` 6, `tp_str_impl` 6 - and **`tp_setattro_impl` ZERO**,
  i.e. the rename covered a name that nothing currently overrides (setattr is routed
  through `call_method("__setattr__")` instead, see the deque note below).
  [10-23 recount, `grep -rhE "def <name>\("` over torch/_dynamo at `4f3ee7aa370`; the numbers above are the 08-11
  snapshot: `tp_getattro_impl` 29, `tp_richcompare_impl` 60, `tp_repr_impl` **54** (32 at 10-19,
  +22 from #200001), `sq_contains_impl` 15, `sq_length_impl` 12, `mp_length_impl` 8, `nb_bool_impl` 12, `tp_str_impl`
  **8** (5 at 10-19), `tp_setattro_impl` still 0.]
  Corollary that bites
  anyone adding an entry: **when several dunders share one slot, they share ONE impl and
  are differentiated by the WRAPPER, not by a second impl** - six richcompare dunders all
  name `tp_richcompare_impl` with six `richcmp_*` wrappers (defined :874-879, referenced
  in the table :1296-1326), `__set__`/`__delete__` both name `tp_descr_set_impl` with
  `_wrap_descr_set`/`_wrap_descr_delete` (:1342,:1348; wrappers defined :995,:1010), and
  `__getattribute__`/`__getattr__` both name `tp_getattro_impl`
  (:1267,:1273). So there is NO precedent for one slot with two semantically different
  handlers; a change that genuinely needs two (e.g. splitting the getattr dunders, since a
  wrapper cannot choose which method to call) has to name them off the DUNDER
  (`tp_getattribute_impl` / `tp_getattr_impl`) and should say so in-comment, because
  `tp_getattr_impl` otherwise reads as CPython's deprecated `tp_getattr` slot.
  Grep gotcha, re-confirmed 08-11: #191011 deliberately left OLD names in two places, and
  **they are NOT stragglers** - the PR states both as scope decisions. (a) `gb_type`
  strings keep the BARE slot name (matching the pre-existing `mp_subscript` precedent),
  only `context` strings took the suffix, so `graph_break_registry.json` legitimately
  still contains `getattro_impl` / `richcompare_impl` / `repr_impl` / `str_impl` rows
  (12/6/3/2 whole-word hits at HEAD). (b) C struct field names
  (`PySequenceMethods.sq_length`, `PyMappingMethods.mp_length`) are unchanged because they
  mirror CPython's layout rather than naming a handler. Plus one genuine leftover comment
  at `variables/builtin.py:448`. **So `grep -w getattro_impl` on main is NOT zero and
  cannot be used as a "fully renamed" check; grep for `def getattro_impl` instead.**
- **`tp_methods`** (declared on the VT base at base.py:1816, looked up via
  `lookup_tp_method` base.py:1856; the sibling attribute tables are `tp_getset`
  base.py:1819 and `tp_members` base.py:1831, both resolved by `_lookup_tp_table`
  base.py:1833 / `lookup_tp_getset_member` base.py:1853 (re-verified at `9a53e4be528`); `_lookup_tp_table` accepts a
  `property` table whose getter gets the instance, #202839) - the separate, PER-CLASS, flat table for NAMED
  methods (not dunders), introduced by #189428. A `Method` (base.py:402) carries
  `MethodFlags` (base.py:332) mirroring `PyMethodDef.ml_flags` for arity; a handler
  returning `None` DECLINES and falls through to `super().call_method`. Flat and
  per-class by design so migrated and unmigrated VTs coexist during the incremental
  migration. See `OrderedDictVariable` in the table below for the reference pattern.
  **[CHANGED 2026-08-27] The base `tp_getset` is NO LONGER EMPTY.** It used to be
  `tp_getset: dict[str, GetSet] = {}`; it now ships one inherited entry, `__class__`
  (`base.py:1819-1830`), whose getter is
  `VariableTracker.build(tx, self.python_type(), AttrSource(self.source, "__class__") if self.source else None)`.
  So **every** VariableTracker now answers `__class__` declaratively off `python_type()`, instead of each VT
  hand-rolling it - the first genuinely universal row in any of the tp_ tables, and the template for hoisting
  further object-protocol attributes to the base. It landed as #191540 (leobas, `0f6199ea2c7`). A
  regression it caused, #195838 (`dataclasses.replace` on a sourceless instance of a sourced class), was
  closed 09-08 by #195856, which exposes getset `__class__` in `UserDefinedObjectVariable`'s tp_getset.
  **Placement rule (stated by #189435, landed 08-06): a method that is NOT a C-level slot goes in
  `tp_methods`, not `_SLOTDEFS`.** `__length_hint__` is the worked example - it looks like a dunder, but
  CPython exposes it as a `PyMethodDef` entry, not a slot, so it becomes a `METH_NOARGS` `tp_methods` handler
  (iter.py:470 for `RepeatIteratorVariable`, :1002 for `DictViewIterator`) and the surrounding `call_method`
  is deleted outright. Two properties of the table that make per-family migration cheap, both exercised by
  #189430 (landed 08-06, SetVariable's 17 named methods): **the table is INHERITED and SPREADABLE** -
  a subclass can spread a parent's table and override only the entries it must, and `DictViewIterator`'s five
  subclasses inherit unchanged; and
  **`return None` to decline is what lets cross-cutting preconditions survive the deletion of a
  `call_method` wrapper** - `set.update`'s `self.is_mutable()` check became an early `return None` in the
  handler, which falls through to object-protocol dispatch exactly as the old `super().call_method` did.

  **[CHANGED 2026-08-27] The set family is NO LONGER the example of "spread + override", and the
  way it stopped being one is the more valuable lesson.** `FrozensetVariable` used to subclass
  `SetVariable`, spread its table, override the four methods that must return a frozenset, and
  keep a `call_method` holding "the historical-`RuntimeError` guard for the mutation method names a real
  frozenset does not expose". **All four clauses are now false.** The hierarchy was SPLIT (yashb98's
  **#193580**, part of the CPython VariableTracker-split wave answering leobas's issue #192874):
  - `BaseSetVariable(VariableTracker)` **sets.py:83** DEFINES the 8 methods common to both (sets.py:355-440:
    `isdisjoint`, `intersection`, `union`, `difference`, `symmetric_difference`, `issubset`, `issuperset`,
    `copy`). **Its own `tp_methods` table, sets.py:580-582,
    registers only `isdisjoint`.** The other seven are registered in `SetVariable`'s table, and the MRO walk merges
    a subclass table with its parent's (base.py:1833-1850).
  - `SetVariable(BaseSetVariable)` **sets.py:585** adds the 9 MUTATING methods (`add`,
    `pop`, `intersection_update`, `difference_update`, `symmetric_difference_update`, `update`, `remove`,
    `discard`, `clear`); its table, **sets.py:833-850**, has 16 entries, because it also registers the 7 inherited
    non-mutators. `SetVariable` has NO `call_method`; the only `def call_method` in `sets.py` is
    `OrderedSetClassVariable`'s (class sets.py:853, method **sets.py:860**). `OrderedSetVariable` has its own
    17-entry table (sets.py:1156).
  - `FrozensetVariable(BaseSetVariable)` **sets.py:1177** overrides the 4 that must return a frozenset
    (`copy`, `difference`, `intersection`, `symmetric_difference`); its table, **sets.py:1279-1287**, has 7 entries
    (those 4 plus `union`/`issubset`/`issuperset`). **It has no
    `call_method` and no `RuntimeError` guard at all** - verified, the only `RuntimeError` left in sets.py
    is the unrelated `"Illegal to getitem on a set"` at **sets.py:451**.
  **Generalizable rule, and the reason this matters beyond the set family: when a spread-and-
  override subclass needs a GUARD to reject entries it inherited but must not expose, the inheritance edge
  is wrong. Extract a common base instead of guarding.** The guard was pure cost - it existed only because
  frozenset was modelled as a kind of set, which CPython does not do either. Same shape one file over:
  `BaseListIteratorVariable` **lists.py:3318**, whose comment states the principle outright ("In CPython
  list_iterator, tuple_iterator, and _deque_iterator are siblings, not subclasses of one another, so the
  concrete VTs share this base rather than each other"), with `ListIteratorVariable` **:3414**,
  `TupleIteratorVariable` **:3419** and `DequeIteratorVariable` **:3496** as leaves.
  **SECOND PLACEMENT RULE, and it is a SHADOWING HAZARD, not a style preference (established by #189429, landed
  2026-08-11): `call_method` sits ABOVE the base `tp_methods` dispatcher in the MRO, so a non-slot method left in
  a BASE class's `call_method` SHADOWS a SUBCLASS's `tp_methods` override of that same name.** Worked example with
  a real casualty: `__reversed__` is not a C-level slot, and while it stayed in `BaseListVariable.call_method` it
  shadowed `RangeVariable`'s `range_reversed` (which must reverse the arithmetic sequence, not the materialized
  items) - **the resulting wrong reversal broke `itertools` permutations/combinations.** Moving `__reversed__`
  into `tp_methods` is what lets Range's spread
  `{**BaseListVariable.tp_methods, "__reversed__": range_reversed}` win. Combined placement test: **not a C-level
  slot AND any subclass needs a different implementation -> it MUST be a `tp_methods` entry.**
  Three more mechanisms from #189429/#189431 (list and dict families, landed 2026-08-11), all reusable for the
  remaining families:
  - **Reuse is a DICT SPREAD, not a metaclass merge** (`{**Base.tp_methods, ...}`), which means the migration can
    DELETE inheritance that existed only for sharing. `CommonListMethodsVariable` was removed entirely - it
    existed only to share the mutation methods with `ListVariable`/`DequeVariable` by inheritance, and the table
    expresses the same sharing by function reference; both reparent onto `BaseListVariable`, which stays the
    MACHINERY base (it owns `items`, `__init__`, and the C-level
    `sq_contains`/`sq_item_impl`/`sq_length`/`sq_repeat_impl`/`mp_subscript_impl` plus `__add__`/`__iadd__`).
  - **Handler METHOD names take a family prefix (`list_*`, `dict_*`) while the table KEYS stay the bare Python
    names.** This is load-bearing for `dicts.py`, not cosmetic: a bare `items` handler would shadow the
    `self.items` STORAGE attribute that every `self.items[...]` site depends on (type-checkers resolve the name to
    the method).
  - **A handler that reaches another Python-visible method by NAME inherits that method's arity
    contract.** NEW 2026-09-29, off #198716 (regressed in #189429). `BaseListVariable.list_remove` found the
    index and then called `self.call_method(tx, "pop", [idx])`. Every `tp_methods` dispatch goes through
    `Method.__call__`, which checks arity from the CPython `ml_flags` (`_flags_from_ml_flags`,
    `base.py:371`), and `deque.pop` is `METH_NOARGS`, so `deque.remove(x)` always raised `TypeError`:
    `Unsupported` under `fullgraph`, a graph break per call otherwise, and a **silent wrong result inside
    `try/except Exception`**. CPython's own `list_remove`/`deque_remove` never call the Python-visible
    `pop`. Share a private helper instead (`_index_or_raise`, `lists.py:480`, now used by both `index` and
    `remove`, each with its own not-found text), never a re-dispatch by name.
  - **The `MethodFlags` choice decides WHO owns the arity check.** Read-only methods
    (items/keys/values/copy/clear) become `METH_NOARGS` so the DISPATCHER checks arity;
    get/pop/popitem/update/setdefault keep `METH_VARARGS|METH_KEYWORDS` for two distinct reasons - their arity
    ("1 or 2 args", "at most 1") is not flag-expressible, AND their `is_mutable()` guard must run BEFORE any
    arity check, which is exactly the ordering the old `elif` chain had.
  Migration state after that stack (at `58886e9b679`): `tp_methods` tables 27, `tp_members` 21, `tp_getset` 18,
  hand-written `def tp_getattro_impl` 29, **`def call_method` 38 (from 49)**. `call_method` count is the honest
  progress metric - table count can grow without any hand-written dispatch being deleted. Known-remaining named
  methods deliberately deferred to a later SLOT pass: `DictKeysVariable`/`DictItemsVariable`'s
  `__and__`/`__iand__`/`__xor__`/`__ixor__` (they are `nb_and`/`nb_xor` NUMBER slots) and `MappingProxyVariable`.
- **`tp_getset` / `tp_members`** - the attribute-side analog, mirroring CPython's typeobject getset/member
  tables instead of hand-written `tp_getattro_impl` branches. A `GetSet` (base.py:438) holds a getter and a
  setter; a `Member` (base.py:450) is the member-table form. **The setter is not OPTIONAL on either
  (2026-09-22):** #193983 made `setter` a REQUIRED field of both dataclasses - read-only is
  spelled explicitly as `readonly_setter` (base.py:460, `NoReturn`), and an attribute CPython lets you
  write but Dynamo does not model uses `unmodeled_setter`. See item 3's `[GONE 2026-09-22]` block for what
  that required-field change collected. `getset_build`
  (base.py:510) is the common getter shape - build a VT from the raw value an accessor returns.
  Landed instances: `NumpyNdarrayVariable`'s `ndim/T/real/imag/flat` (#189910, 07-30),
  `BaseBuiltinVariable`/`BuiltinVariable`'s TYPE attributes `__bases__`/`__base__`/`__flags__`/`__name__`
  (#189909, 08-06 - builtin.py:484-488 and :764), and the #189434 pair below.

#### What #189434 added (landed 2026-08-09, `2942118cd98`) - three durable mechanisms

> **[PARTLY REVERTED BY #191011, 2026-08-10 20:00Z]** #191011 (a nine-handler RENAME whose final rebase went
> stale) deleted the `misc.py` half of this PR: `TracebackVariable` (tp_getset + tp_members),
> `ExceptionVariable` (tp_methods + tp_getset + tp_members), `StopIterationVariable` (tp_members) and
> `ContextVarVariable` (tp_members) are back to hand-written `tp_getattro_impl` dispatch in current `main`,
> and `unsupported_attr` has **zero users**. `git log -S` on each deleted entry returns exactly two commits:
> added by #189434, removed by #191011. **Mechanism 3 below is therefore NOT live in `main`; mechanisms 1 and
> 2 are** (`memory.py:99` and `optimizer.py:175` survived, as did `FrameSummaryVariable.tp_members`
> at `exception.py:52-61`). The pattern is still the migration's intended end state; it just has to be
> re-landed. Nothing user-visible regressed: the restored imperative code
> computes the same answers, which is exactly why no test caught it.

The PR is titled "Migrate misc/distributed/user_defined VariableTrackers to tp_methods", and four VTs do move
named methods into `tp_methods` (`BackwardHookVariable` setup_input_hook/setup_output_hook;
`ExceptionVariable` with_traceback; `RemovableHandleVariable` remove; `RandomVariable`
seed/getstate/setstate/shuffle/sample). Three of those four delete their hand-written `call_method` entirely.
The durable content is the rest of the diff:

1. **The migration's STOPPING RULE, and it generalizes.** `RandomVariable` KEEPS a slim `call_method` for the
   names in `_supported_fn_names` (random/randint/randrange/uniform), because those are DYNAMICALLY
   dispatched onto one shared side-effecting body rather than being fixed entries; everything else declines
   to `super()`. **A flat per-class table replaces named, statically-known methods. A family of names sharing
   one body, keyed at runtime, is precisely what the table cannot express** - so a residual `call_method`
   there is the correct end state, not unfinished migration. When auditing "is this VT migrated?", ask what
   the remaining `call_method` holds, not whether one exists.
2. **Hand-written getattro is migrating onto the attribute tables too, so this is not a methods-only workstream. [SURVIVED #191011 - both instances below are still live in `main`.]**
   `CUDAMemPoolVariable` replaced a hand-written getattro (special-case `id`, graph-break on
   everything else) with a one-entry `tp_members` (`memory.py:99-101`, handler `_id` at :94 which still
   installs `ID_MATCH` on `self.source`). `OptimizerVariable` replaced its getattro with `tp_getset`
   (`optimizer.py:175-177`), and its `param_groups` entry is worth noting as a pattern: `_get_param_groups`
   (`optimizer.py:165-173`) runs only SETUP SIDE EFFECTS - `mark_static_address(p, guard=True)` over every
   param, then `_set_capturable(tx)` - and then **`return None` to DECLINE**, falling through to the generic
   protocol. **A `tp_getset` entry can be a pure side-effect hook on attribute access**; the decline
   convention (shared with `tp_methods`) is what makes that expressible without also owning the read.
3. **"This attribute is unsupported" became a declarative table row. [REVERTED BY #191011, then the
   helper itself was DELETED - see the `[GONE 2026-09-22]` block below. Kept for the mechanism, which is
   still the migration's intent, not as a description of `main`.]** `unsupported_attr(name)`
   **no longer exists**; while it did, it was a factory returning a handler that raised the graph break
   (`gb_type="Unsupported attribute"`, `DYNAMO_BUG` hints). Its sole user was `misc.py`'s `tb_lasti` on the
   traceback VT; #191011 deleted that table, and `tb_lasti` is back to an **inline `unimplemented()`**, now in
   a NAMED handler `TracebackVariable._get_tb_lasti` (`exception.py:200-206`, gb_type
   `"traceback.tb_lasti not supported"`) rather than an inline branch of a hand-written `tp_getattro_impl`.
   Before #189434, "unsupported" was the fall-through `else` of a hand-written getattro - i.e. it
   vanished along with the method when a VT migrated. Making it a row is what lets a VT migrate FULLY
   (delete the hand-written getattro) while keeping a per-attribute negative answer.
   **The `misc.py` batch WAS re-landed (#193587, 08-18), but #193587 deliberately did NOT restore the
   `unsupported_attr` use**: it emitted `gb_type="Unsupported attribute"` with `DYNAMO_BUG` hints, i.e. it told
   users to file a bug for a known-unsupportable attribute. `tb_lasti` got an explicit `unimplemented` with
   SUPPORTABLE hints instead. Measure that batch by the `misc.py` + `exception.py` tp_ table line count (see the
   misc.py inventory below; #193679 split the count 6 + 9 on 09-30).
   **[GONE 2026-09-22 - the symbol itself is deleted, and HOW it died is the durable part.]**
   `grep -rn unsupported_attr torch/_dynamo/` returns **ZERO**. It was removed by **#193983** ("Model readonly members
   by making `setter` a required arg in `Member`"), not by anyone acting on the zero-user grep: the factory
   produced a getter-ONLY `Member`, which is unspellable once `setter` is a required field, so **making a
   field REQUIRED acted as a dead-code collector - it converted "nobody calls this" (a fact a human must
   notice and act on) into "this does not type-check" (a fact the checker notices).** Worth copying as a
   deletion technique. Current shape: `Member` (`base.py:450`) and `GetSet` (`base.py:438`) both declare
   `getter`/`setter` with NO default, and read-only is spelled `readonly_setter` (`base.py:460`, returns
   `NoReturn`). This also closes, for members and getsets, the 08-26 gap recorded off the CLOSED-unmerged
   #193629 ("writes to declared-but-setterless attributes fall through to the instance dict") - there is no
   setterless declaration left to fall through.

#### What #191405 added (landed 2026-08-09, `e1d0f36762a`) - the tables are a REFLECTION source, not just dispatch

`DequeVariable` had no `__setattr__` handling at all, so `d.maxlen = 10` fell out to a graph break. The fix
is three lines of migration and one genuinely new idea:

- The migration part (**SURVIVED #191011** - re-verified at `lists.py:1760` on 08-11): `maxlen` moves off a
  hand-written getattro onto a one-entry `tp_getset`
  (`lists.py:1760-1762`), and `DequeVariable` is added to the VT allowlist in `SetAttrBuiltinVariable`
  that routes `setattr` into `call_method("__setattr__")` (`builtin.py:3892-3910`).
- **The new idea: the `__setattr__` handler QUERIES the table it just populated to choose CPython's error
  text.** `self.lookup_tp_getset_member(attr_name)` returning non-None means the name is a
  read-only getset descriptor (the helper is at base.py:1853; the call site `lists.py:1959`)
  -> `"attribute 'maxlen' of 'collections.deque' objects is not writable"`;
  returning None means the name simply is not there -> `"'collections.deque' object has no attribute 'X'
  and no __dict__ for setting new attributes"` (`lists.py:1959-1969`). **CPython derives those two messages
  from exactly the same reflection over its own getset table, so once an attribute is a declarative row,
  message fidelity is free.** Generalize it: the tp_ tables are a machine-readable model of the type, and
  anything CPython computes FROM its type tables (error text, `dir()`, `__dict__` views, descriptor
  writability) can be computed from Dynamo's once the migration reaches that VT. This is the first landed
  use of the tables for something other than dispatch.

Two footguns visible in the same diff, both worth carrying:

- **`setattr` routing is an OPT-IN ALLOWLIST** (`builtin.py:3892-3910`, currently `DefaultDictVariable`,
  `UserDefinedObjectVariable`, `NestedUserFunctionVariable`, `ExceptionVariable`, `TracebackVariable`,
  `DequeVariable`). A VT missing from it does not raise a Dynamo error - it silently GRAPH-BREAKS with
  "setattr() is not supported on type X". That is why `deque` went unnoticed. When adding a VT that models
  a type with any attribute semantics at all, check this list.
- **A VT and its SUBCLASSES can be modelled by different VT classes, and the semantics differ.** A plain
  `collections.deque` has no `__dict__`, so every write must fail; a deque SUBCLASS is a
  `UserDefinedObjectVariable` with a real `__dict__` and keeps accepting attributes. The fix is correct
  only because the two are already routed to different VTs - the same
  `__new__`/subclass-changes-VT-classification family as #191512 and #191523.

**A THIRD footgun in the same VT, and it is about INHERITANCE of slot impls rather than about tables (NEW
2026-08-28, #195010, gabrielfruet, `3d0205bccb3`).** An `sq_*`/`mp_*` slot impl INHERITED from a base VT
silently drops the subclass's own invariants, and no test that exercises only the base type can see it.
Three divergences landed together, all found by the ported CPython `test/cpython/v3_13/test_deque.py`:

- **`maxlen` is dropped by the INHERITED `sq_repeat_impl`.** Forward `d * n` neither applied nor preserved
  `maxlen`, so `deque('abc', maxlen=5) * 2` returned SIX items. The in-place counterpart
  `sq_inplace_repeat_impl` had been overridden and was correct - **so the bug is precisely the asymmetry:
  someone overrode one half of a slot pair.** When a VT carries state the base does not know about, audit
  the whole inherited slot surface, not the method you are adding.
- **Negative indices were adjusted TWICE.** Callers already wrap negatives before dispatch, then
  `sq_ass_item_impl` wrapped again, so `d.__delitem__(-501)` on a length-500 deque **silently deleted index
  499 instead of raising `IndexError`** - a wrong answer in a container primitive, not an error. The
  convention (matching CPython's `deque_ass_item`) is that the CALLER wraps; a slot impl must not.
- **`popleft()` on an empty deque escaped as an internal error**, `ValueError: not enough values to unpack`
  -> `InternalTorchDynamoError`, where `pop()` was already guarded via `list_pop` and raised the observed
  `IndexError`. Same asymmetric-pair shape as the first item.
- **NEW 2026-10-10, FIXED in main 2026-10-11 by #200528 (`cbbca0f9fb7`; NOT in `release/2.15`): an exact-`deque` INPUT lost
  `maxlen` at the builder.** `collections.deque` sits in the `wrap_listlike` row of the builder's type
  table (`variables/builder.py:1261`), and `wrap_listlike` ends in
  `BaseListVariable.cls_for_instance(value)(output, source=self.source)` (`:2929`), which passes no
  `maxlen`. The traced VT is unbounded and no guard covers the limit. Only the SUBCLASS path
  (`:2627-2645`, `UserDefinedDequeVariable`) bakes in and guards `maxlen`. This is the same lesson one
  layer earlier: **state the base list modeling does not know about is dropped wherever a deque is routed
  through list-shaped code**, here in the builder rather than in an inherited slot.
  **Fix as landed:** `wrap_listlike` now special-cases `collections.deque` (`builder.py:2918-2926`). It installs an
  `EQUALS_MATCH` guard on `AttrSource(source, "maxlen")` and builds `DequeVariable(..., maxlen=...)`, the same guard
  the subclass path uses (`:2634`). The side-effect replay was changed in the same PR (side-effects.md).

**Generalization worth keeping beyond deque: the ported-CPython-test corpus earns its cost specifically on
INHERITED behaviour**, because that is where Dynamo's VT hierarchy and CPython's type hierarchy disagree
without anyone writing a line of wrong code. Cf. the `call_method`-shadows-`tp_methods` MRO rule from
#189429 - both are "the bug is in what a subclass did NOT override".

**FOURTH instance, landed 2026-08-31 (#195030, gabrielfruet, `2de37d617cc`, approved by guilhermeleobas),
and it completes the #195010 set: an inherited implementation can be CORRECT for the base type and still
wrong for the subclass, because CPython gives them different ERROR TEXT.** `DequeVariable.pop()` delegated
to `BaseListVariable.list_pop`, which raises `IndexError("pop from empty list")`; CPython's `deque_pop`
raises `IndexError("pop from an empty deque")`. So the compiled message was a list message on a deque.
`pop()` now checks emptiness itself and raises the deque message before delegating
(`torch/_dynamo/variables/lists.py`, +4). **Two things make this worth recording rather than filing as
cosmetic.** (a) It is the SAME slot-pair asymmetry as before, one level down: `popleft()`'s empty case was
already fixed by #195010 while `pop()`'s message was not, so **fixing one side of a left/right pair
demonstrably does not prompt anyone to check the other side, even in the same class.**
(b) Since #191405 the `tp_` tables are the source of truth for CPython's exact *error messages*, not only for
lookup - so **"which exception text does CPython produce here" is now part of a VT's contract**, and an
inherited raise site is a place that contract silently breaks.

**Migration scale, measured on `2e79099e660` (2026-08-11)** - measure the slope, do not re-derive.
Method:
`git grep -c "<table> = {" <sha> -- torch/_dynamo/variables/` summed, and likewise `def call_method` /
`def tp_getattro_impl` (**the handler grep changed name in #191011** - `def getattro_impl` now returns 0
and would read as "migration complete").

| | `2942118cd98` (08-09) | `b436d55518f` (08-10) | `2e79099e660` (08-11) | `58886e9b679` (08-12) |
|---|---|---|---|---|
| `tp_methods` tables | 19 | 19 | **18** | **27** |
| `tp_getset` tables | 18 | **19** | **17** | 18 |
| `tp_members` tables | 23 | 23 | **19** | 21 |
| remaining `call_method` defs | 49 | 49 | 49 | **38** |
| remaining hand-written getattro defs | 31 | **30** | **34** | **29** |

**THE 08-11 ROW IS A NET REGRESSION, NOT A MEASUREMENT ERROR - and it is the first time this table
moved backwards.** All of it is #191011: 9 tables deleted from `misc.py` and 4 hand-written
`tp_getattro_impl` handlers added back (Traceback, Exception, StopIteration, ContextVar). `call_method`
holding steady at 49 while the getattro count RISES is the signature to watch for - a migration in progress
moves those two in the same direction, so a rising getattro count with flat `call_method` means tables were
deleted rather than methods migrated.

**THE 08-12 ROW IS THE LARGEST SINGLE ADVANCE, AND IT MUST NOT BE READ AS REPAIRING 08-11.** #189429 (list) +
#189431 (dict) migrated NEW families; the 9 `misc.py` tables #191011 deleted were, as of 08-12, **still
deleted** (#193587 restored them on 08-18; the `misc.py` + `exception.py` tp_ table count is 15, 6 + 9 since
#193679, at 10-19). `misc.py` was at 4 `tp_` tables on 08-12. **This is why `def call_method` (49 -> 38) is now the headline metric rather than table count:
tables can grow while hand-written dispatch stays, but a deleted `call_method` chain is unfakeable progress.**
Interpretation guide for future rows: table count UP + `call_method` DOWN = real migration; table count UP +
`call_method` FLAT = new tables on already-migrated or new VTs; getattro count UP + `call_method` FLAT = tables
were deleted (the 08-11 signature).

**Auditing a migration for a silent REVERT (added 2026-08-10; FIRST REAL HIT 2026-08-11).** The table-COUNT
metric above cannot
see a revert, because a revert deletes the table's ENTRIES and its `= {` line together only if the
whole table goes; a rebase that resolves a conflict in the pre-migration side's favour drops both and
the count just looks like "that VT was never migrated". Use the ENTRY count as the detector:
`git grep -cE '\b(GetSet|Member|Method)\(' <sha> -- torch/_dynamo/variables/<file>.py`, compared
against `origin/main` and against the commit's own PARENT. The SECOND detector is
`lintrunner --take PYREFLY <consumer>`: a revert that drops a VT attribute another module still writes
shows up as `missing-attribute` errors. Rule: **a VT losing an attribute that another module still writes
is a rebase-artifact signature.**

**The 08-10 warning above landed in `main` the very next day, and neither detector fired - so here is the
one that DID work, plus why the other two did not.** #191011 deleted 9 `misc.py` tables, and:
- The **table-count** detector DID move (23->19 etc.), but only because a whole window's worth of counting
  discipline existed to compare against. On its own, "19 tp_getset" reads as a plausible number.
- The **pyrefly** detector could not fire, because #191011 replaced each table with an *equivalent*
  hand-written handler - nothing else in the tree lost an attribute it was still writing. **A
  behavior-preserving revert leaves no type-level trace.** That is the important limit of that detector.
- **What works, and is now the recommended check: `git log -S'<a distinctive table entry>' -- <file>` on
  each entry, and read the commit count.** For every one of the nine deleted entries this returns exactly
  TWO commits - the one that added it (#189434) and the one that removed it (#191011) - which is
  unambiguous, cheap, and needs no baseline. Worked example:
  `git log --oneline -S'"tb_lasti": Member(unsupported_attr("tb_lasti"))' -- torch/_dynamo/variables/misc.py`.
- **Standing check for THIS migration:**
  `grep -c '^\s*tp_\(methods\|getset\|members\)\s*=' torch/_dynamo/variables/{misc,exception}.py`, summed
  (6 + 9 = 15 at 10-19; misc.py alone reads 6 since #193679 moved the exception VTs). Do not use
  `grep -rn unsupported_attr`: #193983 deleted the symbol, so it returns ZERO whatever the migration state.
- **`GetAttrVariable` has IMPLICIT creation sites that a grep for the symbol cannot find.** Besides explicit sites
  such as #185316's in `AutogradFunctionVariable.tp_getattro_impl` (`misc.py:1189`) and #194556's
  `inspect.ismethoddescriptor` rung (`user_defined.py:4409`), that same `AutogradFunctionVariable` method ends
  `return super().tp_getattro_impl(tx, name)` (`misc.py:1221`), which lands in `generic_getattr`'s
  `except NotImplementedError -> GetAttrVariable` (`object_protocol.py:2638-2643`). Generalize to any "delete the
  fallback" PR: enumerate the CONSUMERS of the fallback, not the references to the symbol.
- **Process detector, for review rather than audit:** #191011 sat open 17 days across four rebases, and the
  AI review that declared it clean ran on day 0. **For any PR whose rebase history is long, review the
  post-rebase diff against its NEW base, not the intended change** - `git show <landed-sha> -- <dir>` and
  grep the `-` side for structure (`^-.*tp_(members|getset|methods) = \{`) rather than for the rename.

The 08-09..08-10 window's whole structural delta was deque: one hand-written getattro deleted, one
`tp_getset` gained, `call_method` retained (it holds `__init__`, `__setattr__` and `__reversed__` - i.e.
exactly the "what the table cannot express" residue described in the stopping rule above).
**`misc.py` table inventory - the 08-11 count of FOUR tp_ tables is STALE and the direction has
reversed.** `misc.py` carried **fifteen** tp_ table declarations (**[CHANGED 2026-10-19] now
6 in `misc.py` (1034, 1352, 1423, 2583, 2589, 2865) + 9 in `exception.py` (52, 161, 169, 420, 441, 450, 511, 567,
576), after #193679 moved the frame/traceback/exception VTs; same total**), because
leobas's **#193587** (20fbb682d60, 08-18) restored the nine tables #191011 had silently deleted. The
`FrameSummaryVariable` table survives at `exception.py:55` (`tp_members`: `lineno`/`filename`/`name`/`line`,
each a `Member(getset_build(...))` reading off `self.frame_summary`); the other `tp_members` sites are
`exception.py:220`, `:501`, `:571`, `:627` (and NameError `:636`).
What DID survive the repair, deliberately, is `tb_lasti` - see item 3 above; `TracebackVariable` still reads
`lineno` THROUGH the frame summary, now via the named `_get_tb_lineno` (`exception.py:197-198`,
`self.frame_summary.tp_getattro_impl(tx, "lineno")`) rather than an inline getattro branch.
**Metric note: the live counter for this migration is the `misc.py` (+ `exception.py` since 09-30) tp_ table
line count (4 -> 15, still 15 summed at 10-19) and hand-written `def tp_getattro_impl` in `misc.py` (11 -> 7),
NOT `grep unsupported_attr`, which returns ZERO because the symbol was deleted by #193983.**

**RE-MEASURED 2026-09-22 against `5d8cd496f84` (previous measurement 08-31, at `cdd22ade294`). PIN THE
GREP, NOT THE NUMBER - the greps held and every number moved:**

| metric (anchored grep) | 08-31 | 09-22 |
|---|---:|---:|
| `grep -rn '^\s*tp_methods\s*=' torch/_dynamo/` | 30 | **42** |
| `grep -rn '^\s*tp_getset\s*=' torch/_dynamo/` | 20 | **22** |
| `grep -rn '^\s*tp_members\s*=' torch/_dynamo/` | 25 | **22** |
| `grep -rn 'def call_method' torch/_dynamo/variables/` | 38 | **32** |
| `grep -rn 'def var_getattr' torch/_dynamo/variables/` | 0 | **0** |
| `grep -rn 'def tp_getattro_impl' torch/_dynamo/variables/` | 26 | **26** |
| `grep -c '^\s*tp_\(methods\|getset\|members\)\s*=' .../{misc,exception}.py` (summed) | 15 | **15** (6 + 9 at 10-19) |

_2026-09-30: the misc.py row RE-PARTITIONED to **6** when #193679 moved the exception VT family to `exception.py` (**9** there); the migration did not regress. Sum `misc.py` + `exception.py` going forward._

Read it as: **+12 `tp_methods` and -6 `def call_method` is the #195165 contributor wave converting
hand-written dispatch into tables, which is the migration working**; the `tp_members` DECREASE (-3) is the
other direction and is best explained by #193983 making `setter` required on `Member` (a table that could
not spell its read-only entries had to change shape or go). **`def tp_getattro_impl` flat at 26 across
three weeks is the number that matters most and the least encouraging one**: that is the named follow-on
after `var_getattr` hit zero, and nothing in the wave has touched it. Anyone looking for the highest-value
unclaimed item in this theme should start there, not at another `tp_methods` row.

### MutationType (base.py:126)

Two orthogonal axes: *what* may be mutated (value vs attributes) and *when the
value was born* (Existing vs New).
- `ValueMutationNew` base.py:183 / `ValueMutationExisting` base.py:205 - mutate the
  value itself (e.g. list contents). Existing carries `is_modified` (base.py:222)
  so `SideEffects` can cheaply filter what needs replay.
- `AttributeMutationNew` base.py:250 (carries `cls_source`) /
  `AttributeMutationExisting` base.py:234 - mutate attributes; both derive from a
  shared `AttributeMutation` base (base.py:227).
- `scope` field, set in `MutationType.__init__` base.py:134: 0=existing,
  1=top-level-new, >=2 created inside N nested HigherOrderOps. `is_side_effect_safe`
  base.py:301 uses it to forbid mutating outer-scope values from inside a HOP.
- New == changes need not be replayed unless the object escapes; Existing ==
  changes must be buffered and re-applied after the graph runs.
- **NEW (landed 09-04 as #193420): the two axes are
  no longer exclusive.** `ValueAndAttributeMutationExisting` (base.py:267) and
  `ValueAndAttributeMutationNew` (base.py:285) compose both, so a **builtin-container SUBCLASS** can carry
  its container storage *and* its instance `__dict__` under one `mutation_type` - the enabling machinery
  for guilhermeleobas's multiple-inheritance stack (#193672-#193679). Two things to hold. (1) This is why
  the "two orthogonal axes" framing above is now a simplification: there are six mutation types, not four,
  and a reader matching on `isinstance(mt, ValueMutationNew)` will now also match the composite.
  (2) **`ValueAndAttributeMutationExisting` is itself a multiple-inheritance class that has to bypass
  cooperative `__init__` because the merged MRO conflicts** - i.e. the stack shipped its own main footgun
  alongside the technique (also recorded in 10-invariants.md).
- **NEW (#196865, aperson30, `070deee8c8b`, 09-18): `method_setattr_standard` used to raise
  a hard `AssertionError` on a `STORE_ATTR` to a user-defined object with no `AttributeMutation`
  mutation_type - under BOTH `fullgraph=True` and `fullgraph=False`, so there was not even an eager
  fallback. It now graph-breaks.** The reachable path is worth knowing because it is a general shape:
  `SourcelessBuilder.create` builds a fresh, SOURCELESS `UserDefinedObjectVariable` for a bound method's
  `__self__` (here a `_DecoratorContextManager`, from #195413) intending it to be read symbolically and
  never inlined - but `UserMethodVariable` exposes `__self__` as a readable member, so user code can pull
  the receiver back out of the bound method and mutate it. **A sourceless VT built for one internal
  purpose is reachable by user code through any member that hands it back.**

## Notable subclasses

| VT | file:line | Represents / notes |
|----|-----------|--------------------|
| `TensorVariable` | tensor.py:368 | Tensor graph input/intermediate; wraps an FX `proxy`; caches dtype/device/ndim/size/stride as `_nonvar_fields`. `as_proxy` -> proxy. **The cached props are RE-DERIVED FROM THE FAKE TENSOR on every inplace-op version bump, and the fake does not carry everything the VT knows** - see the `TensorWithTFOverrideVariable` row. |
| `TensorWithTFOverrideVariable` | (torch_function.py) | A tensor subclass WITHOUT `__torch_dispatch__`: the VT holds the Python type in `class_type` while **the fake tensor behind the proxy stays a plain `FakeTensor`**. **NEW 2026-08-28 (#193969, robertomeroni, `4687d3465af`, fixes #193933) - two structural facts.** (1) **`synchronize_attributes` re-derives the specialized props from that fake on every fake-version bump, and `get_specialized_props` therefore resolves `class_type` back to `torch.Tensor`** (`torch/_dynamo/variables/builder.py:4815-4816`); codegen then emits a load of `__subclass_Tensor_<id>_c0`, a global `install_global` never installed -> `NameError`. `class_type` is now EXCLUDED from the resync, on the reasoning that a version-bump resync cannot change the Python type of the object being modelled. **Generalize: a resync driven by the fake tensor may only refresh properties the fake actually carries; anything the VT knows and the fake does not must be excluded explicitly.** (2) The bug was latent until **#187890 removed the `has_tensor_arg` gate**, after which the resync fires for EVERY inplace op - a second, unpriced cost from a PR already known for a self-reported +4.7% median compile-time regression. (3) A related, inplace-free path in the same fix: a subclass setting `__torch_function__ = _disabled_torch_function_impl` (**every `nn.Parameter` subclass does**) does not intercept `__gt__`, so the comparison lands in `TensorVariable.tp_richcompare_impl`, which wrapped the result with `type(self)` and rebuilt the same broken VT. It now wraps with `TensorVariable`, matching eager, which returns a plain tensor there. |
| `SymNodeVariable` | tensor.py:3035 | Symbolic int/float/bool (sizes, `.item()`, unspec scalars); wraps `proxy`+`sym_num`. `create` folds concrete ints back to constants (tensor.py:3052). |
| `NumpyNdarrayVariable` | tensor.py:3539 | `np.ndarray` modeled as a tensor (subclass of TensorVariable). |
| `UnspecializedPythonVariable` / `FakeItemVariable` | tensor.py:3755 / 3793 | tensorified python scalars / `.item()` results. |
| `ConstantVariable` | constant.py:119 | Python literals (int/float/str/bytes/bool/None/complex/...). `create` factory routes set/frozenset/slice/list/tuple to their VTs (constant.py:152+ overloads). `as_proxy` returns the raw value. **`create` IS A CACHE, NOT A CONSTRUCTOR, for kwarg-free `None`/bool: it returns the process-wide `CONSTANT_VARIABLE_NONE`/`TRUE`/`FALSE` sentinels** (`constant.py:172-181`; the original source-contamination bug was #194749). Consequence: **never write `vt.source = ...` on one of these kwarg-free results - a `source` is frame-local and the write contaminates every later compile in the process**, surfacing as a `create_load` "<name> missing" in unrelated code. Clone first, but scope the clone to the interned arm only: a blanket clone breaks freshly-created trackers such as `.data`'s, since `VariableTracker.__init__` rejects a source under `ValueMutationNew`/`AttributeMutationNew`. Full invariant in 10-invariants.md (VariableTrackers). |
| `LazyVariableTracker` / `LazyConstantVariable` | lazy.py:136 / 375 | deferred construction / deferred guarding (see base contract). |
| `UserFunctionVariable` | functions.py:642 | plain Python `FunctionType`; inlined by symbolic_convert. `create_with_source` installs CLOSURE_MATCH (functions.py:664; the guard itself at builder.py:1373). Family: `UserMethodVariable` (**functions.py:1876**), `NestedUserFunctionVariable` (2293), `SkipFunctionVariable` (2838, non-inlinable -> called eager/graph-break), `FunctoolsPartialVariable` (4010), `PolyfilledFunctionVariable` (4128). [11-01: descriptor VTs moved to `variables/descriptors.py` by #202268 (`539aeb5270f`).] There, `WrapperDescriptorVariable` (:152), `MethodDescriptorVariable` (:358), `ClassMethodDescriptorVariable` (:692), `MemberDescriptorVariable` (:1049) and `GetSetDescriptorVariable` (:1169) derive from `DescriptorVariable` (:118, #194107); `MethodWrapperVariable`, `BoundBuiltinMethodVariable`, `StaticMethodVariable`, `ClassMethodVariable` and `PropertyVariable` are plain `VariableTracker`s. **NEW 2026-09-29 (#196239): `WrapperUserMethodVariable` (3581) is a SIBLING of `WrapperUserFunctionVariable` (3390), both deriving directly from `BaseUserFunctionVariable`** (`types.MethodType` is not a `FunctionType`). **The PR body describes a `BaseWrapperUserFunctionVariable` intermediate base; it does not exist in the tree.** **`UserMethodVariable` is no longer a subclass of `UserFunctionVariable`** - #193593 (Yash Gurjar, 09-16) SPLIT it off to derive directly from `BaseUserFunctionVariable` (functions.py:497), to match CPython, where a function and a bound method are different types rather than one refining the other. So a change to `UserFunctionVariable` no longer reaches bound methods; check both. **NEW 2026-11-06 (#202286, verified `9a53e4be528`): `WrapperUserFunctionVariable` (functions.py:3390) now has one subclass per real wrapper type, `FunctionWrapperVariable` (:3557) and `LruCacheWrapperVariable` (:3574). It reports the wrapper's real type and resolves attributes through it. The builder registers the `lru_cache` and `__script_if_tracing_wrapper` wrappers with `side_effects.track_object_existing` (builder.py:2165-2171) instead of passing `mutation_type=AttributeMutationExisting()`. #202285: `a.m` reuses the tracked `A.m` function VT, so `A.m.__defaults__` writes are seen through `a.m`. #199532 moved the function `tp_getset` slots off `BaseUserFunctionVariable`.** |
| `BaseBuiltinVariable` / `BuiltinVariable` | builtin.py:431 / 738 | builtin funcs/operators (`len`, `isinstance`, `+`, ...); large per-arg handler dispatch + constant folding (`_constant_fold_functions`). `create_with_source` installs BUILTIN_MATCH (builtin.py:769; guard at builder.py:1653). Type attrs live in `tp_getset`/`tp_members` (builtin.py:484-488, :764). |
| `BaseListVariable` -> `ListVariable`/`TupleVariable`/`SizeVariable`/`DequeVariable`/`RangeVariable` | lists.py:134 / 1176 / 2032 / 2908 / 1455 / 782 | sequences; hold `items: list[VT]` (lists.py:178). `cls_for_instance`/`cls_for` map python type->VT (lists.py:143,146). Iterators are a SIBLING family under `BaseListIteratorVariable` (lists.py:3318), not a chain: `ListIteratorVariable` :3414, `TupleIteratorVariable` :3419, `DequeIteratorVariable` :3496. **NEW 2026-09-29 (#197454): `ListReverseIteratorVariable` (:3574) derives from `IteratorVariable` DIRECTLY, not from `BaseListIteratorVariable`**; it keeps a `source_seq` + index and has its own guard `GuardBuilder.LIST_REVERSEITERATOR_LEN` (built in `VariableBuilder.wrap_list_reverseiterator`, builder.py:2947). **`list.remove` no longer calls `pop` (#198716):** `list_remove` (lists.py:675) deletes in place through `_index_or_raise` (lists.py:480). It used to dispatch `self.call_method(tx, "pop", [idx])`, and `Method.__call__` enforces CPython `ml_flags` arity (`_flags_from_ml_flags`, base.py:371), so `deque.remove` hit METH_NOARGS `deque.pop` and always raised - see the MethodFlags footgun. |
| `ByteArrayVariable` | lists.py:2141 | **NEW 2026-09-29 (#192205).** `bytearray` (`ByteArrayBuiltinVariable` in builtin.py). In-place `+=`/`*=`/`%=` (`sq_inplace_concat_impl`/`sq_inplace_repeat_impl`/`nb_inplace_remainder_impl`) record the mutation. [CHANGED 2026-10-19] `tp_methods` (lists.py:2866) now covers `index`/`count`/`hex`/`decode` (#199252)/`append`/`extend` (#199675, mutating, replayed via `bytearray_mutation`), plus `rindex` [10-23: #201363, `lists.py:2868`]; [11-01: also `split`/`rsplit` (#200612), `insert`/`pop` (#199810), `upper`/`lower`/`title` (#200309); 11-06: also `find`/`rfind` (#199685), `replace`/`translate` (#201966), `splitlines`/`partition`/`rpartition` (#201350); 21 entries at `lists.py:2866`]; [11-15: `join` (#201965) makes 22; item/slice assignment and deletion (#201964) is a slot, `mp_ass_subscript_impl` (lists.py:2209), not a table entry]; other mutators remain open under #192126. [10-23] It also gained its own `tp_str_impl` (`lists.py:2361`, #200001), a port of `bytearray_str` that warns under `-b`. A plain `VariableTracker` subclass, **not** `BaseListVariable` as the PR body claims. |
| `ConstDictVariable` | dicts.py:149 | dict; keys wrapped in `HashableTracker` (dicts.py:184, class at hashable.py:96); tracks `should_reconstruct_all`, `original_items`. Views: `DictKeys/Values/ItemsVariable` (dicts.py:1451+). `MappingProxyVariable` 1169, `DunderDictVariable` 1870. **[CHANGED 2026-10-26, #196902]** `MappingProxyVariable` now wraps the VT of the REAL mapping (any VT, no longer a `ConstDictVariable` snapshot): `wrap_mapping_proxy` (builder.py:1335) reaches it with `gc.get_referents(proxy)[0]` under the new `MappingProxyMappingSource` (source.py:401), so a dict tracked elsewhere is the SAME VT (alias path pins both sources with `ID_MATCH`). The old "mapping proxy affected by dictionary mutation" graph break is gone; the only remaining staleness is class-attribute writes, which `_check_class_attr_mutation` (dicts.py:1248, GB8395) catches for `repr`/`str` only. Guards on that source run a Python `lambda_manager` accessor (guards.py:2319, TODO: C++). A sourced `dict_keys` input is now a `DictKeysVariable` over its owner dict (builder.py:2686-2698, `DICT_KEYS_MATCH` + key order), no longer an order-blind `DictKeySetVariable` with `EQUALS_MATCH`. |
| `BaseSetVariable` -> `SetVariable` / `FrozensetVariable` / `OrderedSetVariable` / `DictKeySetVariable` | sets.py:83 / 585 / 1177 / 913 / 1318 | sets; created by ConstantVariable.create routing. Fully on `tp_methods`: the base table (:580) registers only `isdisjoint`; `SetVariable`'s (:833) has 16 entries (9 mutators + 7 inherited non-mutators); `FrozensetVariable`'s (:1279) has 7. **[CHANGED 2026-09-22] The #193580 sibling split GENERALIZED to the whole family: it is no longer "frozenset is the sibling and the rest subclass `SetVariable`" - `OrderedSetVariable`, `FrozensetVariable` AND `DictKeySetVariable` now ALL derive directly from `BaseSetVariable`, so `SetVariable` has no subclasses at all.** The practical consequence is the one #193580 was about in the first place: a mutator defined on `SetVariable` is NOT inherited by the immutable/derived members of the family, which is what makes the MRO rule from #189429 safe here. Also note `OrderedSetClassVariable` (:853) is a plain `VariableTracker`, not part of the set VT family. |
| `NNModuleVariable` | nn_module.py:271 | *specialized* nn.Module: identified by `module_key` into `tx.output.nn_modules`, params/structure baked into the graph as constants. `python_type` -> module_type. |
| `UnspecializedNNModuleVariable` | nn_module.py:1288 | nn.Module treated like a UDOV (subclass of `UserDefinedObjectVariable`); module is a graph input, structure guarded not inlined. Subclasses `UnspecializedBuiltinNNModuleVariable` (1712), `FSDPManagedNNModuleVariable` (1722). |
| `UserDefinedClassVariable` / `UserDefinedObjectVariable` (UDOV) | user_defined.py:420 / 2330 | catch-all for arbitrary classes/instances (only the type is known). UDOV holds `value`, `value_type`, `cls_source`; caches `getattr_static` lookups; ~~`_base_vt` delegates to a builtin-container VT~~ **(2026-09-30: `_base_vt` REMOVED by #193679; class now at user_defined.py:2330).** Container-subclass VTs now MULTIPLY-INHERIT from UDOV and the builtin VT (UserDefinedDict/OrderedDict/DefaultDict/Set/Frozenset/List/Deque/Tuple; see the STRUCTURAL CHANGE block at the top). NamedTuple/StructSequence derive from UserDefinedTupleVariable; FrozenDataClass, Random, SimpleNamespace, MutableMapping derive from UDOV alone. |
| `OrderedDictVariable` | dicts.py:1003 | **MOVED 2026-07-30 (#191365)**: no longer a `UserDefinedDictVariable` delegating to a `_base_vt` - it is now a direct `ConstDictVariable` subclass (`_cpython_type = collections.OrderedDict`) that owns `self.items`. **Reference pattern for adding a container method:** odict-exclusive C methods are declared in a per-class `tp_methods` table (dicts.py:1066, `{"move_to_end": Method(move_to_end), "popitem": Method(popitem)}`) that the generic `VariableTracker.call_method` consults via `lookup_tp_method` BEFORE slot dispatch (base.py:2631; `OrderedDictVariable` has no `call_method` of its own) - order matters, else ConstDict's bare-dict `popitem` shadows the `last=`-honoring odict one. Each handler (a) `self.install_dict_keys_match_guard()`, (b) `tx.output.side_effects.mutation(self)`, (c) `raise_observed_exception(KeyError, tx)` on missing key / empty dict, (d) mutates `self.items` in place, (e) returns a VT (`ConstantVariable(None)` / `TupleVariable`); `popitem` also sets `should_reconstruct_all = True`. Slot dunders (`nb_or`/`nb_inplace_or`) remain separate `*_impl` overrides. **[11-16, #204052]** `self.items` keeps BOTH orders: storage order for `dict.items(self.items)` / `dict.__repr__`, and linked order through `move_to_end` on the backing `OrderedDict`. `ConstDictVariable.__init__` rebuilds both when given an `OrderedDict`. `move_to_end` on a SOURCED instance now graph-breaks ("Input OrderedDict linked-order mutation", dicts.py:1050), because linked-order replay for inputs is not modelled (#200603 is open). Only locally constructed OrderedDicts take the side-effect path above. |
| `UserDefinedDictVariable` / `DefaultDictVariable` | user_defined.py:5311 / 5427 | dict SUBCLASS objects. **2026-09-30: #193679 LANDED (third attempt, `95dddcf5d63`) and stands; the `_base_vt` delegation model is gone.** `UserDefinedDictVariable(UserDefinedObjectVariable, ConstDictVariable)` owns `self.items` directly; `UserDefinedOrderedDictVariable` (:5409) and `UserDefinedDefaultDictVariable` (:5712) layer on it. `DefaultDictVariable` itself is a plain `ConstDictVariable` subclass (:5427) for real `collections.defaultdict` instances. Mutation replay: `_codegen_user_defined_dict_mutation` now codegens `var` itself (`should_reconstruct_all = True`), not `var._base_vt`. |
| `CUDAMemPoolVariable` | memory.py | fully table-driven since #189434: one `tp_members` entry for `id` (memory.py:99-101), no hand-written getattro (re-verified 08-11: `memory.py:99` intact). The smallest complete worked example of a VT migrated off hand-written attribute dispatch. |
| `OptimizerVariable` | optimizer.py:88 | `_init_group` is a `tp_methods` entry (`{"_init_group": Method(_init_group)}`, :161), NOT a `tp_getset` returning `GetAttrVariable`; the in-tree comment says a GetSet "would hide the method from the type dict". `param_groups` is the `tp_getset` (:175-177, side-effect-only, declines). **#184704 (09-28) made capturable restoration exact:** eager `_init_group` flips `group["capturable"]` only inside a `try/finally` (:124-138, gated on `_safe_to_set_capturable` :198), and `_set_capturable` (:211) no longer mutates the live dict - it rewrites the traced param-group VT with `OptimizerCapturableVariable` (:444). |

## Data flow (connections to neighbors)

- symbolic-convert: `InstructionTranslator` keeps `stack: list[VT]` and
  `symbolic_locals: dict[str, VT]`. Opcode handlers call `VT.call_function` /
  `call_method` / `tp_getattro_impl` / binary-op slot hooks; results are pushed back
  as VTs. `VariableTracker.build` is the standard way handlers wrap new values.
  Unhandled ops -> `unimplemented()` -> graph break.
- guards: sourced VTs carry a `Source`; builders and VT methods call
  `install_guard(source.make_guard(GuardBuilder.XXX))`. Examples: literals ->
  CONSTANT_MATCH (builder.py:3300), tensors -> TENSOR_MATCH (builder.py:2883),
  dict -> TYPE_MATCH + key-order set (builder.py:1495,1494) and DICT_KEYS_MATCH on the
  internal dict source for dict subclasses (:1598). **[NEW 2026-10-30, #202374]** materializing a sourced
  `ConstDictVariable` via `as_python_constant()` installs `DICT_KEYS_MATCH` (`dicts.py:247-253`), so a fold
  that bakes the key set or emptiness in is guarded at the fold, not by each consumer. functions -> CLOSURE_MATCH
  (builder.py:1373), builtins -> BUILTIN_MATCH (:1653), nn.Module -> `wrap_module`
  (builder.py:3020; the `OptimizedModule` unwrap path :3033).
  LazyConstantVariable defers TYPE_MATCH/CONSTANT_MATCH to avoid over-guarding
  pass-through constants (lazy.py:428-440,470-476).
- output-graph: `OutputGraph` owns `variable_tracker_cache` (source-keyed VT
  cache; read builder.py:1126, written :1166), `side_effects`, `nn_modules`,
  `guard_on_key_order` (`../output_graph.py:473`; populated at builder.py:1519,1576,2523). Tensor/Sym VTs wrap FX proxies (`as_proxy`); at
  return/graph-break, output VTs are realized (`LazyVariableTracker.realize_all`)
  and reconstructed into output bytecode via `reconstruct`.
  `register_attr_or_module` (../output_graph.py:1886) lifts specialized modules/params.
- side-effects: `mutation_type` classifies allowed mutation; `SideEffects`
  buffers mutations on Existing VTs and replays them as bytecode after the graph.
  Builders route pre-existing mutable objects through
  `side_effects.track_object_existing` / `track_mutable` (builder.py:1158 and ~20
  further call sites) and dedupe aliases via `make_dupe_guard`, now reached through the extracted `_reuse_tracked_variable` (builder.py:1169, called at :1123 and :3119; the `make_dupe_guard` call itself at :1178).
  `visit(..., side_effects)` base.py:1892 also walks `store_attr_mutations`.

## Invariants / footguns

- source vs mutation_type pairing is asserted in `__init__` (base.py:3481-3504): New
  mutation => source None; Existing mutation => source set. Getting this wrong
  raises AssertionError at construction.
- Existing VT => source must be non-None (SourceType invariant base.py:107-122). New
  VT usually source-None except side-effect codegen of `AttributeMutationNew`
  temporarily gets a `LocalSource('tmp...')`.
- SourcelessBuilder output is unguarded by construction (docstring builder.py:5701) -
  never rely on guards for a sourceless VT.
- **[11-05] `SourcelessBuilder.create` returns the side-effects-tracked VT for an object** (#202276, `ac4387941af`):
  `lookup_tracked_variable` (`variables/builder.py:915`), checked at `:5832`, so a sourceless path sees pending writes
  (e.g. a staticmethod read off an instance built in the trace). It is checked AFTER the earlier branches
  (literals, typing, numpy, opaque objects), so those still build fresh VTs. `VariableBuilder._wrap` uses the same helper and adds a dupe guard.
- Sourceful is not synonymous with identity-stable. Equal `Source` values key
  `OutputGraph.variable_tracker_cache`, but independent evaluations of a pure
  attribute can return equal, distinct objects. Apply the source-equality/occurrence
  invariant in `10-invariants.md` before caching, constant-folding, or reconstructing
  such a result.
- **A tp_ table handler that `return None` DECLINES; that is load-bearing, not a
  formality.** It is how a cross-cutting precondition survives deleting a
  `call_method` wrapper (`set.update`'s `is_mutable()` check, #189430), and how a
  `tp_getset` entry can run pure setup side effects and still let the generic
  protocol produce the value (`OptimizerVariable.param_groups`, optimizer.py:165-173,
  #189434). A handler that returns a VT OWNS the answer; one that returns `None`
  only observes. Returning a wrong-but-non-None VT from a hook meant to observe is
  a silent capability change, not a crash.
- **A `NotImplementedError` raised out of a `tp_getset`/`tp_members` GETTER is an
  `InternalTorchDynamoError`, not a graph break - unlike the same exception raised from
  `tp_getattro_impl`.** The getset/member consult in `generic_getattr` sits ABOVE the
  `try: obj.tp_getattro_impl(...) except NotImplementedError: return GetAttrVariable(obj, name)`
  (the fallback is a deferred `GetAttrVariable`; `unimplemented("Unresolved attribute access")` no longer
  exists in `torch/_dynamo`; `AsPythonConstantNotImplementedError` is re-raised first) (`variables/object_protocol.py:2628-2634` for the consult, the try/except at :2638-2643),
  and `LOAD_ATTR`'s `break_graph_if_unsupported` catches only `(Unsupported, UserError)`
  (`symbolic_convert.py:1180`). So the "raise rather than guess" advice for `python_type()` changes
  FAILURE MODE depending on which layer you are in: a getter that calls `self.obj.python_type()` hard-
  errors the compile instead of degrading. Verified 2026-08-12: a getter that raises surfaces as
  `InternalTorchDynamoError: NotImplementedError: BoundBuiltinMethodVariable(...) has no type`; there is no
  natural repro, because every route into that VT needs a working `python_type()`. If you add a
  getter that can raise, wrap it and call `unimplemented(...)` yourself.
- **A VT's TRACED value and its RECONSTRUCTED value can legitimately differ; if they do, the VT must NOT
  implement `as_python_constant()`.** NEW 2026-09-29, off #184704. `OptimizerCapturableVariable`
  (`optimizer.py:444`) holds `value=True` (what tracing must see: `adam()`/`radam()` take the tensor path
  instead of `.item()`) and `orig_value` (the user's setting), answers truthiness through `nb_bool_impl`
  (`:467`), and `reconstruct` emits `orig_value` (`:470-471`). The class docstring gives the reason:
  if it implemented `as_python_constant()` as `True`, dict reconstruction would write `True` back into the
  live param group, which is exactly the leak issue #182706 reported. So a container VT reconstructing
  its items takes the constant fast path whenever an item offers one, and **the only way to make an item
  reconstruct as something other than its traced value is to deny that fast path**. The pre-fix code
  mutated the live `param_groups` dict at trace time, which leaked into eager. The fix splits that into
  a `try/finally`-scoped flip for the one eager call that needs it (`:124-138`) and a VT-only rewrite
  for the trace. **The PR body describes "cleanup hooks" (`add_cleanup_hook`); the landed code uses
  neither**, so trust the code.
- **A sourceless VT does not reconstruct to the ORIGINAL object - it reconstructs to a FRESH one, so any
  identity captured against it (weakref, `id`, container membership) is silently wrong.** Landed instance
  (#191388, 08-02): `UnspecializedNNModuleVariable.var_getattr` returned `hooks_vt_cls({})` for an EMPTY
  nn.Module hook dict with NO source, because the `AttrSource(self.source, name)` was computed inside an
  `if self.source:` branch that existed only to install the `EMPTY_NN_MODULE_HOOKS_DICT` guard. A
  `RemovableHandle` created inside the compiled region then weakref'd that throwaway `{}` rather than the
  module's real `_forward_hooks`, so `handle.remove()` NO-OPPED with no error. Fix hoists the source out of
  the guard branch and passes it to the VT (`nn_module.py:1617-1641`). GENERALIZED SMELL: a source computed
  for guard installation but not passed to the VT constructor - the value is guarded correctly and
  reconstructed incorrectly, which is why it presents as silent wrong behavior rather than a crash or a
  recompile. Failure surfaces under nested graph breaks because that is when a mid-frame object gets
  reconstructed at a resume boundary at all.
  **SECOND INDEPENDENT MECHANISM IN THE SAME FAMILY, and it does not need a graph break at all: with no
  source there is nothing to KEY THE VT CACHE on, so every read builds a fresh VT and mutations through one
  are invisible to the next read.** Instance (#151251, fix #192272 **still OPEN and NOT in main - re-checked
  2026-08-09**): under `enable_trace_load_build_class=True`, a class DEFINED INSIDE the compiled region comes
  from `__build_class__` during tracing and has no source, so `UserDefinedClassVariable.resolve_cls_plain_attr`
  (user_defined.py:1060) falls through to a sourceless `VariableTracker.build` on every read - `class Holder:
  items = []` followed by `Holder.items.append(1)` then `len(Holder.items)` gives **1 in eager, 0 compiled**,
  silently. CPython returns the same object every time; Dynamo returns a different VT with its own copy of the
  contents. Classes defined OUTSIDE the region are unaffected because they have a source (or a `cls_source`
  when reached through an instance) to key on. Three details of the PROPOSED fix worth carrying: it memoizes
  by `id()` of the underlying object in a `SideEffects`-owned map so the memo participates in clone/restore on
  speculation restarts (and pins the object via `keepalive`); it must be applied at BOTH read paths -
  `resolve_cls_plain_attr` (`user_defined.py:1060`) for `Holder.items` and `UserDefinedObjectVariable.resolve_type_attr`
  (:4266) for `instance.items`, the second of which the first attempt missed; and it is restricted to
  `list`/`dict`/`set`, because only mutable containers can observe the lost mutation and keying immutable
  values by `id()` would be wrong for interned objects such as small ints.
  **STANDING RULE for the whole family: whenever Dynamo builds a VT for an object it cannot source, ask what
  identity the user program can observe through that object.** Mutation visibility, weakref liveness, and
  `is` comparisons all break the same way, all silently, and the trigger differs per instance (a resume
  boundary for #191388, a repeated attribute read for #192272) - so "does this need a graph break to
  manifest?" is the wrong screening question.
- **An unbound C descriptor's OWNER is its `__objclass__`, not the class it was looked up through.**
  `WrapperDescriptorVariable` and `MethodDescriptorVariable` were constructed with `owner=self` - the
  `UserDefinedClassVariable` the attribute was resolved on - which is wrong the moment a C descriptor is
  ALIASED into another class's dict. `#190797` (landed 2026-08-06) added
  `UserDefinedClassVariable._descriptor_defining_class_vt` (user_defined.py:866), which returns `self` when
  `descriptor.__objclass__ is self.value` and otherwise builds a VT for `__objclass__`; it is used at both
  construction sites. The worked repro is
  deliberately adversarial and worth remembering because it shows the failure is not academic: `class Base
  (metaclass=Meta)` where `Meta.__neg__` exists, and `Base.sneaky = int.__neg__`. Then `Base.sneaky` has
  `__objclass__ is int` and `__name__ == '__neg__'`, but was owned by `Base`, whose METACLASS separately
  defines `__neg__` - so `Base.sneaky(n)` could dispatch to `Meta.__neg__` (returning 999) instead of
  `int.__neg__(n)` (returning `-n`). The benign-looking case matters too: `Foo(int).__neg__ is int.__neg__`
  and its `__objclass__` is `int`, so inheritance ALWAYS presents descriptors whose owner differs from the
  lookup class. **Rule: for any unbound C descriptor VT, the defining class comes from the descriptor, never
  from the access path.** Related open work: #191635 (Juanpacol) on calling builtin method/wrapper descriptors
  unbound via the class.
- **The descriptor OWNER rule does not perform the descriptor RECEIVER check.** An unbound call must also
  reject a first argument whose type is not a subtype of `descriptor.__objclass__`, as
  `_check_descriptor_obj_type` does (`variables/descriptors.py:83-103`; [11-01: moved out of `functions.py` with every descriptor VT by
  #202268]) before the wrapper- and method-descriptor call paths dispatch (`descriptors.py:201-223`, `:406-431`). [CHANGED 2026-10-19] after the receiver check,
  `MethodDescriptorVariable` now tries `obj.call_base_method`, then `obj.lookup_tp_method(name)`, and falls back to
  the owner only if both fail (descriptors.py:420-431, #199881); the wrapper-descriptor path still goes to the owner. This is lost when
  a class attribute is represented as `GetAttrVariable` and its call is lowered to
  `receiver.call_method(name, ...)`: current `main` at `488a6ebcbf0` still has that shape for builtin types
  ([CHANGED 2026-10-19] only partly now: since #199881 the specialized `BaseBuiltinVariable` subclasses - list, dict,
  bytearray, iter, getattr/hasattr/setattr - return `MethodDescriptorVariable(owner=__objclass__)` for C method
  descriptors such as `list.count` (builtin.py:546-557), so the receiver IS checked; `BuiltinVariable` types such as
  tuple/int/str and every slot wrapper such as `__len__` keep the old shape, builtin.py:2055-2073; since #202837 the delegation excludes `__new__`)
  (`variables/builtin.py:519-557`, `:3128-3147`; forwarding at `variables/misc.py:1652-1658`) and silently
  computes `tuple.__len__([1]) == 1` instead of raising `TypeError`. The defect independently recurred in
  #193679 and #195727. **Preserve the raw descriptor and use its VT; regression tests need a wrong receiver
  that happens to implement the same name, plus a valid subclass whose override an explicit base call must
  bypass.** See the paired invariant in `10-invariants.md`.
- **NEW 2026-08-27 (#194556, `f105ddc6ee7`, warrendeng, approved by anijain2305): `var_getattr`'s C-descriptor
  ladder branches on the IDENTITY OF THE BINDING LIBRARY, and that is a coupling to the ecosystem, not just to
  CPython.** The ladder in `UserDefinedObjectVariable.var_getattr` is, in order: Python-level `__get__`
  (`inspect.getattr_static(type(type_attr), "__get__")` is a `types.FunctionType` -> `invoke_descriptor_get`);
  then pybind11 instancemethods **or** Cython functions (`torch._C._dynamo.utils.is_instancemethod(type_attr)
  or is_cython_function(type_attr)` -> `GetAttrVariable(self, name, type(type_attr), source=source)`,
  `user_defined.py:4404-4407`); then **NEW: any remaining C method descriptor**
  (`inspect.ismethoddescriptor(type_attr)` -> `GetAttrVariable(self, name, source=source)`,
  `user_defined.py:4409-4410`); then the plain-class-variable fallback. **Two things to take from the new
  rung.** (a) It emits a real runtime `getattr(obj, name)` and lets CPython's own descriptor protocol bind
  the receiver, rather than adding a fourth named-library branch - prefer the PROTOCOL to the library.
  (b) It **deliberately does not pass a `py_type`**, unlike the two branches above it, because the class
  descriptor's type is not the type instance access returns; recording it would let Dynamo specialize
  `type()`/`isinstance()` on the wrong answer. **The bug it fixed is the one to remember**: without this
  rung, such a descriptor fell through to the plain-class-variable path, and **across a graph break Dynamo
  reconstructed the UNBOUND descriptor**, so the call ran with no receiver ("missing `self`"). Triggered in
  the wild by Triton's pybind11 -> nanobind migration (triton-lang/triton#10283), which makes
  `type(x).__dict__["m"]` an unbound `nb_method` while `x.m` is a bound `nb_bound_method`; found only via
  the Triton pin bump #190440, with no CI covering the seam. `is_instancemethod` and `is_cython_function`
  remain library-identity branches - an open question, not a resolved one. See the paired entry in
  10-invariants.md.
- **Late VT realization at a partial-subgraph boundary can hand a downstream path a VT class it never
  expected.** Landed instance (#191264, 08-02): under `nested_graph_breaks`, `compile_subgraph`'s
  `_get_stack_values_to_restore` realizes every lazy VT on the value stack; a module whose parameter is a
  tensor SUBCLASS then reaches `VariableBuilder.mark_static_input` (builder.py:2999), where
  `side_effects[value]` (:3010) is a `UserDefinedObjectVariable` (the subclass param is tracked as a UDOV) and
  `var.proxy` does not exist -> `AttributeError` wrapped as `InternalTorchDynamoError`. The stamp is now
  guarded with `isinstance(var, TensorVariable)` (`builder.py:3015`). Rule: any code reaching into
  `side_effects[value]` for `.proxy`/graph metadata must type-check the VT first - only tensor VTs carry a
  proxy node, and a tensor-subclass VALUE does not imply a tensor VT.
- **THE SAME OBJECT MUST WRAP TO THE SAME VT CLASS AT BOTH WRAP SITES, or it changes CAPABILITY across a
  graph break.** There are two independent paths that decide a user object's VT class, and they are
  separate code: `SideEffects.get_variable_cls` (../side_effects.py:829) for an object CONSTRUCTED in-trace,
  and `VariableBuilder.wrap_user_defined` (builder.py:2747) for the same object RECONSTRUCTED from a
  `Source` at a resume. Landed instance (#191523, 08-04): a context manager built in-trace became a
  `GenericContextWrappingVariable` (GCWV), but reconstructed from its source it came back a bare
  `UserDefinedObjectVariable`, which cannot be entered - so `with` raised gb0142 "Unsupported context
  manager" with `skip_frame=True` and threw away the WHOLE frame to eager rather than compiling the
  resumable remainder. A graph break inside the ctx manager's `__init__` (before `__enter__`) was enough to
  trigger it. Fix consolidates both sites onto ONE predicate, `is_generic_ctx_manager_cls`
  (user_defined.py:338), which requires `__enter__`/`__exit__` to be plain Python functions via
  `inspect.getattr_static` + `inspect.isfunction` - `getattr_static` inspects the RAW descriptor, so
  staticmethod/classmethod descriptors and C-level slots (`threading.Lock`, file objects) are rejected and
  fall back to UDOV, cleanly graph-breaking on `with` instead of raising `InternalTorchDynamoError` inside
  `GCWV.enter` (which takes `.__func__`, something only a regular bound method has). **The predicate now
  carries a comment naming both wrap sites** (user_defined.py:339-347) - re-verified 08-09, that comment is
  the durable artifact of this fix and the thing to preserve if the predicate is ever moved.
  De-duplicating the predicate ALSO fixed a pre-existing crash on an in-trace-constructed staticmethod ctx
  manager - i.e. the duplication was hiding two bugs, one per site. GENERALIZED RULE: when adding a VT class
  whose capability (enterable, callable, iterable) differs from UDOV, grep for BOTH wrap sites and share the
  predicate; a divergence is invisible until an object crosses a resume boundary, which is exactly what NGB
  makes common. Same family as the sourceless-VT and `__new__`-classification entries here: VT
  CLASSIFICATION IS A CORRECTNESS SURFACE, not an implementation detail.
- `isinstance(vt, SomeVT)` can force realization of a LazyVT via the metaclass
  (base.py:1786). Use `peek_type()`/`peek_value()`/`is_realized()` (lazy.py:217,224,205)
  when you must avoid realizing (and thus over-guarding).
- Mutate a VT only through `clone()`; direct field mutation breaks the
  immutability assumption relied on by the source-keyed VT cache.
- `_nonvar_fields` (base.py:1871) must list every non-VT scalar field on a subclass; omitting a
  field makes `visit`/`realize_all` recurse into it as if it were a nested VT.
- `as_python_constant` / `reconstruct` are re-entrancy-guarded per subclass
  (base.py:3542): self-referential objects become non-constant and graph-break on
  reconstruct unless the VT caches itself first (see ListVariable).
- Cross-scope mutation inside HigherOrderOps is rejected via `mutation_type.scope`
  + `is_side_effect_safe` (base.py:301). A mutation legal at top level may be
  illegal inside `cond`/`wrap`.
- Specialized vs unspecialized nn.Module is a *builder* decision (`wrap_module`
  builder.py:3020, reached from the `isinstance(value, torch.nn.Module)` arm of
  `_wrap` at :1566): dynamic/inbuilt/FSDP/DDP -> Unspecialized (UDOV-like, guarded
  input); otherwise `register_attr_or_module` -> specialized `NNModuleVariable`
  (structure baked as constants). This choice drives whether module structure
  becomes recompile-sensitive guards vs baked constants.
- `VariableTracker.build` returns a Lazy VT by default; many code paths get a
  LazyVariableTracker, not the concrete subclass. Call `.realize()` (or rely on
  `__getattr__` forwarding, lazy.py:254) when you need the real VT.
- **A tuple-subclass VT's `value` can be an EMPTY stand-in object**: for a
  namedtuple constructed during tracing, `UserDefinedTupleVariable`/
  `NamedTupleVariable` keep the real data in `self.items` ([CHANGED 2026-10-19] no inner `TupleVariable` since
  #193679: `UserDefinedTupleVariable` subclasses both UDOV and `TupleVariable`, user_defined.py:5900-5932) and hold
  `value` only as an identity/type anchor for `id()`/`type()` - it is never meant to
  be read. So ANY path that falls back to CPython on `vt.value` can blow up on a
  half-built object (observed: `IndexError: tuple index out of range` reading a field).
  This is why `resolve_data_descriptor` is defined on the BASE
  `UserDefinedTupleVariable` (class user_defined.py:5900, override :5947), not only on
  `NamedTupleVariable` (class :6090, override :6097) / `StructSequenceVariable`
  (class :6138, override :6144) - the base override keeps attribute reads
  inside symbolic execution instead of deferring to
  `UserDefinedObjectVariable.resolve_data_descriptor` (`user_defined.py:4180`), which reads `value`.
- **Overriding `__new__` on a tuple/list subclass changes which VT you get.**
  `is_namedtuple_cls` (../utils.py:2898) requires `_fields`/`_make` AND that the bases
  are effectively `(tuple,)`, so `class MyPair(SomeNamedTuple): def __new__(...)`
  classifies as a plain tuple subclass -> `UserDefinedTupleVariable`, not
  `NamedTupleVariable`. Any behavior implemented only on the NamedTuple VT silently
  stops applying. Same class of bug drives the open #191512 (list subclasses that
  override `__new__`). When adding tuple/namedtuple behavior, ask which side of
  `is_namedtuple_cls` it must live on - usually the shared base.
- **`TensorVariable`'s cached metadata is a CACHE, and it was being refreshed on the wrong signal.**
  `TensorVariable` caches `_size`/`stride`/`is_contiguous` (and friends) alongside the fake tensor.
  Until #187890 (landed 08-10) `_sync_if_inplace_mutation` refreshed them after fake execution only when
  the inplace method had a TENSOR argument, so a metadata-only mutation whose args are ints/lists -
  `as_strided_` is the reported case - updated the fake tensor while later `x.size()`/`x.stride()` reads
  served the stale cache. Two durable rules:
  - **The fake-tensor VERSION BUMP is the ground truth that a mutation happened.** The argument shape was
    a proxy for it, and a proxy that under-approximates a correctness signal is a silent-wrong-answer
    machine. `_sync_if_inplace_mutation` (tensor.py:491) lost its `has_tensor_arg` parameter outright;
    the two call sites are tensor.py:1312 (`call_method`) and :2189 (`method_setattr`-side).
  - **Repopulating a cache from a dict that may OMIT keys leaves stale values behind.**
    `get_specialized_props` conditionally omits `_size`/`stride`/`is_contiguous` when fake execution made
    them symbolic and non-specializable, and the old code only `setattr`'d the keys PRESENT - so a static
    size survived and masked symbolic fake metadata. The fix explicitly nulls the omitted keys first
    (tensor.py:459-461). Any "refresh from a props dict" site in Dynamo has this shape; check whether the
    producer can omit.
- **`TensorVariable.class_type` is NOT `torch.Tensor` for a traceable wrapper subclass, contrary to the
  in-code comment that a landed guard rests on** (measured 2026-08-12 on 3.14t).
  `TensorVariable.call_method`'s "Unhandled tensor method" guard (#177737) computes
  `check_type = type(example_value) if example_value is not None else self.class_type` with the comment
  "for traceable wrapper subclasses (DTensor, NestedTensor), class_type is torch.Tensor". The override
  to `torch.Tensor` lives in `get_specialized_props` (variables/builder.py:4796-4816) and is gated on
  `is_fake_tensor(example_value)` - which is `isinstance(x, FakeTensor) or torch._C._is_fake_tensor(x)`
  (`torch/_subclasses/fake_tensor.py:324`) and is **FALSE for a wrapper subclass wrapping fakes**; the
  recursive predicate is the differently-named `is_fake` (:331). So `class_type` keeps
  `type(value)` and equals `type(example_value)`. Confirmed with a real DTensor under a fake process
  group (`class_type=DTensor example_type=DTensor`) and with a `TwoTensor` subclass input. Two
  consequences: the guard's two forms agree on every path reached in testing (the residual difference,
  `FakeTensor` vs `torch.Tensor`, is unreachable because `dynamic_getattr` resolves the name against
  the REAL object first), and `is_fake_tensor` vs `is_fake` is a name pair worth checking at any call
  site that means "is this (possibly wrapped) thing fake". Second-order: `class_type` differs by HOW
  the wrapper subclass arrived - a subclass whose `__tensor_unflatten__` hard-codes the base class
  (`TwoTensor`'s returns `TwoTensor`) loses the subclass in the fake, so `class_type` becomes the base
  and its own methods graph-break; preserving `cls` in `__tensor_unflatten__` is what keeps them.
- **`__setattr__` on a VT is reached only through the `SetAttrBuiltinVariable` allowlist**
  (builtin.py:3892-3903) - see the #191405 section above. Missing from the list = silent graph break.
- **Unbound builtin dunders are a separate dispatch path from bound ones, and it is incomplete by
  construction.** `BuiltinVariable.call_method` handles unbound calls like `complex.__eq__(a, b)` with
  hand-written branches: unary numeric dunders, ad-hoc `str`/`float` branches, and (since #191406,
  builtin.py:2075-2091) the six rich-comparison dunders. The comparison branch fires only when both args
  are Python constants AND `isinstance(lval, self.fn)`, and then invokes ONLY the left type's slot -
  deliberately mirroring CPython's unbound richcompare, which returns `NotImplemented` for incompatible
  operands rather than running the reflected-operand protocol. **The `isinstance` precondition is
  load-bearing**: `int.__eq__(1, None)` must fall through to real CPython and get `NotImplemented`, not be
  modelled. Expect more gaps of this shape - the path is a list of branches, not a table, and is the one
  part of dunder handling the tp_ migration has not absorbed.
- **Explicit dunder ACCESS (`f.__eq__`) usually needs no per-VT carve-out: the generic protocol
  already hands back a `CallMethodVariable` for any method-type attr on a VT that has a custom
  `call_method` or a `tp_methods` entry** (`object_generic_getattr`, object_protocol.py:2531-2543 on
  `origin/main`; there is no base-VT `resolve_type_attr` in `base.py` on main
  (only `UserDefinedObjectVariable.resolve_type_attr`, `user_defined.py:4386` at `93a9c06b318`), so do not cite
  one - verified 2026-08-10 on `edce7a3ae3a`). `_METHOD_TYPES` (object_protocol.py:2465) includes
  `types.WrapperDescriptorType`, so slot wrappers count. Consequence for the migration: the surviving
  `if name in cmp_name_to_op_mapping` carve-outs (user_defined.py:993; the `SliceVariable` one is GONE)
  exist only where that shortcut does NOT fire, and a new one should be justified by a failing test.
  **[2026-08-27] `SliceVariable` is now the cleanest worked example of a hand-written
  `tp_getattro_impl` being deleted OUTRIGHT by the declarative tables, so it is worth reading as the
  migration's end state rather than as a carve-out.** It used to have a
  `tp_getattro_impl` that (a) special-cased `cmp_name_to_op_mapping | {"__hash__", "indices"}` into a
  `GetAttrVariable` with `py_type=type(getattr(slice, name))`, (b) hand-indexed `start`/`stop`/`step` out of
  `self.items`, and (c) `unimplemented`'d everything else. All three are gone. Today
  `SliceVariable` declares `tp_members = {"start"/"stop"/"step": Member(getset_read(lambda s: s.items[i]))}`
  (`lists.py:3282-3286`, with the source comment pinning it to CPython's `slice_members`, which are
  `Py_READONLY _Py_T_OBJECT`) and `tp_methods = {"indices": Method(indices)}` (`lists.py:3311`, handler at
  `:3288`), plus `tp_richcompare_impl` (`lists.py:3258`) and `hash_impl` (now `tp_hash_impl`, #202613). **The comparison dunders and
  `__hash__` needed no carve-out once real slot handlers existed** - which is exactly the argument for
  requiring a failing test before adding a new carve-out.
  Concretely, in main's `variables/functions.py` only `BaseUserFunctionVariable`
  (class `functions.py:497`, `call_method` at :508) and `PolyfilledFunctionVariable` (`functions.py:4251`) define
  `call_method` at all - **re-checked 2026-09-22 and still exactly two** - yet the comparison dunders resolve
  correctly on `SkipFunctionVariable` and `FunctoolsPartialVariable` too - those fall through to
  `_resolve_descriptor_get`, which produces a `MethodWrapperVariable` bound to the VT and so never
  forces the receiver to a python constant (verified against a `functools.partial` holding a tensor).
- **When adding an attribute to a VT modelling a C type, check whether CPython exposes it via
  `getsets` or `members` - it decides `tp_getset` vs `tp_members`, and the two differ per type for the
  SAME name.** `builtin_function_or_method` (`Objects/methodobject.c` `meth_getsets`) exposes
  `__name__`/`__qualname__`/`__self__`/`__doc__`/`__text_signature__` as GETSETS and only
  `__module__` as a member; `method-wrapper` exposes `__self__` as a MEMBER
  (main's `MethodWrapperVariable`, descriptors.py:279-291, models it that way). Verified empirically
  with `type([].append).__dict__['__name__']` -> `getset_descriptor` vs `['__module__']` ->
  `member_descriptor`. Corollary that bit a real stack: modelling ONE row of a multi-row C table is
  usually not enough - adding `BoundBuiltinMethodVariable.__name__` alone left `__qualname__` and
  `__self__` unresolvable, and once a generic deferred-getattr fallback is removed, "unmodelled" stops
  meaning "resolved late" and starts meaning "graph break / hard error under fullgraph".
  **The three rows that were NOT copy-paste are the durable content.**
  `BoundBuiltinMethodVariable.tp_getset` landed on main via **#199880** (10-12) with five getsets (`__doc__`,
  `__name__`, `__qualname__`, `__self__`, `__text_signature__`; no `__module__` row), descriptors.py:500-549. Its
  `_qualname` tests `issubclass(obj.python_type(), types.ModuleType)`, then type, then `type(obj)` through a sourced
  `generic_getattr`, so it works for NON-constant receivers too (not the constant-branch-only design below). Row set re-measured on CPython 3.14.6t
  (`type([].append).__dict__`): 5 getsets `__doc__ __name__ __qualname__ __self__ __text_signature__`
  + `__module__` as a member, unchanged from 3.13. `__name__`/`__doc__`/`__text_signature__` are
  identical on the descriptor and on the bound method for all three descriptor kinds this VT holds
  (method_descriptor, classmethod_descriptor, and a builtin_function_or_method living in a type dict),
  so they read `self.descriptor`. The other three do not:
  (a) **`__qualname__` must come from the RECEIVER, not the descriptor, and it has THREE ORDERED
  branches - modelling only two is a silent wrong answer.**
  `meth_get__qualname__`: `m_self` NULL or a MODULE -> the bare `ml_name`; `m_self` a TYPE ->
  `m_self.__qualname__ + "." + name`; otherwise `type(m_self).__qualname__ + "." + name`. So
  `list.append.__qualname__` is `'list.append'` but `L([]).append.__qualname__` is `'L.append'`
  (reading it off the descriptor is wrong for every subclass receiver), AND a module receiver must NOT
  get `'module.<name>'` - without that branch
  `types.ModuleType.__dir__.__get__(math).__qualname__` comes out `'module.__dir__'` vs eager
  `'__dir__'`. The module test must be `isinstance(as_python_constant(), types.ModuleType)` on the
  INSTANCE and must precede the type test (CPython's order: a type that subclasses `ModuleType` still
  takes the type branch). It can live in the constant branch only, because `PythonModuleVariable`
  (variables/misc.py:1742, `as_python_constant` at :1760) defines `as_python_constant`, so every module receiver - including a
  `ModuleType` SUBCLASS instance - is a python constant and the non-constant path is unreachable for
  modules. General lesson: when a C accessor is a branch chain, count the branches in the CPython
  source and cover each with a test; the natural-looking two-branch version passed every test written
  for it.
  (b) **`__self__` returns the receiver VT ITSELF, and that is what fixes a PRE-EXISTING identity
  lie**: on the parent commit `x.append.__self__ is x` was False compiled / True eager, because the
  deferred-getattr fallback reconstructed a fresh object. Same shape as
  `MethodWrapperVariable.tp_members {"__self__": Member(lambda s, tx: s.obj)}`.
  (c) **`__module__` is NOT always None.** `m_module` is NULL (-> None) for a method/classmethod
  descriptor bind, but a builtin function taken straight out of a type dict keeps its own:
  `torch.Tensor.__torch_dispatch__.__module__` is `'torch._C'`. Hard-coding None passes every
  currently reachable test - `bound_builtin_method_descriptor` (variables/builder.py:666-692) gates out
  `is_torch_class(owner)`, module-level C functions and `random.Random`, leaving `tuple.__new__` as the
  only reachable BuiltinFunctionType case - and lies the moment that gate moves.
  Non-obvious enabler for (a) and (b): **`ClassMethodDescriptorVariable.tp_descr_get_impl` passes
  `owner`, not `obj`, into `BoundBuiltinMethodVariable`** (class descriptors.py:483), so for a classmethod
  bind `self.obj` is the CLASS VT - which is exactly what CPython's `classmethod_get` does, and makes
  both `__self__ is D` and `'D.fromkeys'` fall out for free despite the field being named `obj`.
- **[CHANGED 2026-11-15] The `LocalGeneratorObjectVariable.call_obj_hasattr` override is GONE** (#197322,
  relanded 11-12 as `b896199bee9`). It tested `name in self.python_type().__dict__`, so it missed every INHERITED name
  (`hasattr(gen, "__class__")` was False compiled / True eager). `functions.py` went from
  five overrides at `9a53e4be528` to three: `BaseUserFunctionVariable` (functions.py:612), `WrapperUserFunctionVariable`
  (:3441) and `FunctoolsPartialVariable` (:4069). `hasattr` now goes through `generic_hasattr_str`
  (object_protocol.py:2663). It calls `call_obj_hasattr` only when the VT type overrides it (the base raises
  `NotImplementedError`, base.py:2396), and otherwise runs `generic_getattr`, so `hasattr` follows `getattr` by
  construction. `gi_frame` resolves through the generator's `tp_getset` (functions.py:1734, #199787), which is why the
  old "deleting the override graph-breaks `gen.gi_frame`" caveat no longer applies. Code read only:
  `hasattr(gen, "__class__")` compiled was not re-run, so the fixed behavior is UNVERIFIED.
- **`GetSetDescriptorVariable.tp_descr_get_impl` is the SINGLE CHOKE POINT for every getset read**, so any
  per-attribute policy about C getters belongs there and nowhere else: plain `obj.attr`, `getattr(obj, "x")`
  and an explicit `type(obj).__dict__["x"].__get__(obj)` all land in it (verified 2026-09-02 for
  all three forms, inside a `try` block, and in an inlined callee).
- **`_raw_saved_<name>` presence on an autograd node TYPE is the exact runtime discriminator for "this
  `_saved_*` getter unpacks a `SavedVariable`", i.e. for "this getter has side effects".** (NEW 2026-09-02.) The autograd codegen sets
  `should_append_raw_getsetdef` (`tools/autograd/gen_autograd_functions.py:650` init, set True only at
  `:676`, `:719`, `:742` - the `SavedVariable` / `std::vector<SavedVariable>` /
  `torch::List<std::optional<Tensor>>` branches) and it gates ONLY `PY_RAW_GETSETDEF_STRUCT` (`:885-888`,
  name template `_raw_saved_${name}` at `:267-270`). Those are the same three branches that emit the
  `GETTER_BODY_SAVEDVAR` / `GETTER_BODY_VEC_SAVEDVAR` bodies containing `.unpack(`. **Verified exhaustively
  over the generated C++: 538 node types, 1834 `_saved_*` getsets, 0 mismatches in either direction**, and
  no hand-written (non-codegen) `_saved_*` getset exists in `torch/csrc`. The distinction matters because
  the scalar / `IntArrayRef` / `SymInt` `_saved_*` getters (`SumBackward1._saved_dim`, `_saved_keepdim`,
  `_saved_self_sym_sizes`) are plain C-struct reads that constant-fold; breaking on them costs a
  whole-frame skip when the read is in a loop. Note a single node can carry both kinds -
  `IndexBackward0` has `_raw_saved_indices` but no `_raw_saved_self_sym_sizes` - so the test must be
  per-attribute, not per-type.
- **A VT with no REAL BACKING OBJECT cannot use the descriptor path, so every C getset/member it does not
  model in `tp_getset`/`tp_members` becomes a hard failure the moment a deferred-getattr fallback is
  removed.** `GetSetDescriptorVariable.tp_descr_get_impl` (class at descriptors.py:1169) and its
  `MemberDescriptorVariable` sibling (class at :1049) both call `obj.get_real_python_backed_value()`
  **[2026-09-22: both now derive from a NEW common base `DescriptorVariable`
  (descriptors.py:118), added by #194107 to mirror CPython's `PyDescrObject`. They are literal siblings
  now, not two unrelated VTs that happened to behave alike, and `tp_descr_get_impl` / `tp_descr_set_impl`
  (#194108) / the `tp_descr_get_impl` fallback (#194410) are the protocol that base defines. Note
  `PropertyVariable` (descriptors.py:1328) is NOT under it - #194642 modelled `property` inside
  `PropertyVariable` while leaving it a plain `VariableTracker`, so the descriptor base is not yet the
  single home for everything descriptor-shaped.]**
  (base.py:2953, which only tries `as_python_constant()`) and raise `_UnhandledDescriptorError` - a
  `NotImplementedError` - when it returns `NO_SUCH_SUBOBJ`. `UserFunctionVariable` always has a real `fn`, so
  it resolves whatever CPython exposes and its table gaps are invisible; `NestedUserFunctionVariable` only
  has one when `get_function()` can materialize its closure, so a nested function CLOSING OVER A TENSOR
  resolves only what the tables model. Worked instance (3.14):
  3.14 added the `__annotate__` getset to `types.FunctionType` **and** to `functools.WRAPPER_ASSIGNMENTS`, so
  `functools.wraps(<in-region closure>)` - i.e. any `@contextlib.contextmanager` defined inside the compiled
  region - hard-fails under fullgraph if the deferred-getattr fallback becomes a graph break. Fix is a
  version-gated `tp_getset` row on BOTH `BaseUserFunctionVariable` (from a tracked `annotate` slot, since
  `SET_FUNCTION_ATTRIBUTE` flags&0x10 evaluates the annotate function away into `annotations`) and
  `UserFunctionVariable` (reflection) - the derived row is required, else the base row wins by MRO and
  reports `None` for a genuinely annotated real function. **Screening rule: removing a universal attribute
  fallback is a CPython-VERSION-SENSITIVE change; the set of attributes reaching that fallback grows every
  release, so review it on the newest supported interpreter, not on 3.13.** Function-slot audit (measured on
  3.13 and 3.14t): getsets `__annotate__ __annotations__ __code__ __defaults__ __dict__ __kwdefaults__
  __name__ __qualname__ __type_params__`, members `__builtins__ __closure__ __doc__ __globals__ __module__`;
  `__annotate__` is the only 3.14-new one, and `__globals__`/`__builtins__` remain unmodelled on ALL versions
  (open, deliberately: the only value available is a sourceless module-globals dict, the #192272 footgun).
- **[11-06, #202282, `fcae12d49fa`] An unmodeled member-descriptor write replays through `store_attr_mutation`** (`descriptors.py:1165`), not `side_effects.store_attr` directly. A `del` of a member of a C (non-heap) type now graph-breaks ("Delete of an unmodeled C member", `_is_c_struct_member` `descriptors.py:75`), because CPython either sets it to `None` (T_OBJECT) or raises (numeric field). A `__slots__` member is always T_OBJECT_EX and keeps the replay path.
- **`bin`/`oct`/`hex` resolve through `__index__`, never `__int__`** (`pynumber_tobase`,
  object_protocol.py:1033-1038, added by #191408, mirroring CPython's `PyNumber_ToBase`). Missing or
  non-int `__index__` raises an observed `TypeError`; a non-constant index result graph-breaks. Same
  `pynumber_*` shared-helper architecture as the rest of the object protocol - add new builtins there,
  not as per-type modelling.

## Open questions

- Full inventory of `nb_*`/`sq_*`/`mp_*` slot overrides per subclass (base defines
  ~40 slot hooks; which VTs implement which is not surveyed here).
- `object_protocol.py` is the shared engine for getattr/getitem/richcompare/
  hash dispatch invoked from base `call_method`; still not deep-dived. It is the
  other consumer of `_SLOTDEFS`, and **#191541 (open, approved by rtimpe as of 08-09)
  targets exactly its type-keyed caches** - they are memoized with `@functools.cache`,
  which holds a STRONG reference to its key, so a per-type dispatch cache pins every
  VT type it has seen. Read that PR before deep-diving this file.
- `memory.py` and the `streams.py` rewrite arrived after 08-01. `memory.py`
  now has partial coverage here (`CUDAMemPoolVariable`, the #189434 `tp_members`
  migration); `streams.py` (~360 lines changed) still has NONE. UNVERIFIED.
- Which VTs have migrated onto the tp_ tables vs still use hand-written dispatch.
  As of 08-09: migrated set includes `OrderedDictVariable` (#191365), Stream/Event
  (#189432), NumpyNdarray attrs via tp_getset (#189910), generator + Triton-kernel
  methods (#189433), Set/Frozenset (#189430), BuiltinVariable type attrs (#189909),
  iterator `__length_hint__` (#189435), and the misc/distributed/user_defined batch
  incl. `CUDAMemPoolVariable` + `OptimizerVariable` (#189434, landed 08-09).
  **Still OPEN: #189429 (list family) and #189431 (dict family)** - both non-draft
  and approved by hameerabbasi + rtimpe as of 08-09, so expect them next.
  Counts: see the scale table above.
  Re-check before relying on any single VT's dispatch path.
- Exact realization ordering / cache-invalidation interplay between
  `variable_tracker_cache`, `side_effects` dedupe, and `realize_all` at
  compile_subgraph time.
- **VT construction (#199827-#200474, landed 10-30; the construction paragraph above is verified at
  `f54ebe9c578`).** Do not describe the stack as a total constructor ban: its stated scope retains raw
  constructors inside builder/factory entry points.
- **TENTATIVE - tp_ table / slot dispatch.** The independent #197542 (pending) touches `BuiltinVariable`'s seven
  migrated dunders; remeasure the tp-table and `def call_method` counts after it lands. `tp_slots` remains workstream
  shorthand, not a product attribute.
- **Builtin descriptors:** #199880/#199881/#199950 landed 10-12 (`e57e6b23677`, `71991eaef3d`, `8caf0da8a50`).
  BoundBuiltinMethodVariable and MethodDescriptorVariable are described above; `ClassMethodDescriptorVariable.tp_descr_get_impl` takes the owner from
  `get_real_python_backed_value()` rather than `as_python_constant()`, graph-breaks if it is not a type, and passes it
  into `BoundBuiltinMethodVariable` (descriptors.py:752-785).
- `HashableTracker` (hashable.py:96) semantics for non-constant dict keys
  (guarding, identity) - referenced by ConstDictVariable but not read.
