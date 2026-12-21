# Polyfills (traceable reimplementations of builtins/C functions)

> Architecture deep dive. Covers `torch/_dynamo/polyfills/` + decorators.py +
> variables/functions.py + trace_rules.py + variables/builder.py. Last verified against
> `718872b8c82` (2026-10-07). Line numbers drift; re-verify before quoting.
> Sibling docs: trace-rules.md, variables.md.

## Purpose

A polyfill is a pure-Python reimplementation of a function Dynamo cannot trace
through directly -- almost always a C builtin / C-extension function (no Python
bytecode to symbolically execute) or an embedded C type. When Dynamo hits the
original callable during tracing it does NOT run it; it inlines the polyfill's
bytecode instead, so the semantics land in the FX graph / guards like any user
function. In eager (uncompiled) execution the original fast C function still
runs -- the polyfill only fires while inlining (decorators.py:847-851).

Two distinct populations live under `polyfills/`:
1. `@substitute_in_graph`-registered handlers in the submodules (builtins.py,
   heapq.py, io.py, itertools.py, functools.py, operator.py, os.py, sys.py, struct.py,
   copy.py, fx.py, tensor.py, torch_c_nn.py, traceback.py, _collections.py,
   pytree.py). These are keyed to a specific original callable and swapped in
   automatically. (io.py added by #189984, 07-19: `_io.text_encoding` polyfill.)
   **heapq.py is ACTIVE since #192834 (landed 08-14)**: that PR appended `"heapq"` to
   `POLYFILLED_MODULE_NAMES` (loader.py:22) and the `__init__.py` TYPE_CHECKING block
   (__init__.py:40). Before that it was present but UNWIRED (the historical example of
   the registration footgun below). The one-line loader change swapped Dynamo's handling of ALL of heapq at once: eleven
   handlers, `__all__` at heapq.py:21-33 - `_heapify_max` (:36), `_heappop_max` (:41),
   `_heapreplace_max` (:46), `heapify` (:51), `heappop` (:56), `heappush` (:61),
   `heappushpop` (:66), `heapreplace` (:71), `merge` (:76), `nlargest` (:81),
   `nsmallest` (:86). Each body just delegates to `py_heapq`, the PURE-PYTHON heapq
   re-imported with `_heapq` blocked (heapq.py:18). The `import_fresh_module` helper
   that does this moved from heapq.py into `polyfills/__init__.py` (:693) in #192942
   and is now shared with operator.py (operator.py:17, `py_operator`).
2. Untethered helper polyfills defined directly in `polyfills/__init__.py`
   (e.g. `list_cmp` :340, `dict___eq__` :364, `impl_MATCH_CLASS` :211,
   `construct_dict` :524, `accumulate_grad` :292, `radians` :106). These are NOT
   registered against any original fn; VT/opcode code calls them explicitly by
   inlining them (via `_make_inlined`/`call_polyfill` helpers elsewhere). Adding
   one here is just "write a traceable helper"; it is not auto-substituted.
   Newer helpers (all untethered, each inlined by one VT call site):
   `sumprod`/`sumprod_generic` (:132, :150; #198685, `math.sumprod` with non-constant
   args, picked at variables/torch.py:1299-1301), `infer_size` (:161; #185471,
   `torch._C._infer_size`, variables/torch.py:2308), `property_isabstractmethod`
   (:708; #198726, variables/functions.py:5636-5640), and `dict_fromkeys` (:535;
   #199358, see below). Also changed: `dict___eq__` now reads both operands only
   through unbound `dict.__len__`/`dict.keys`/`dict.items`/`dict.__getitem__` so a
   dict subclass's overrides are not consulted, matching C `dict_equal` (:364-383,
   #193679); `instantiate_user_defined_class_object` (:465) now raises
   `TypeError("__init__() should return None, not '<type>'")` when the traced
   `__init__` returns non-None (:476-480, #198604; same message eager CPython raises).
   - **`dict_fromkeys` (#199358, landed 10-06)** (__init__.py:535-540) ports the
     subclass path of CPython `_PyDict_FromKeys`: `result = cls()` then
     `result[key] = value` per key, so the subclass's `__init__`/`__setitem__` run as
     in CPython. `DictBuiltinVariable.call_custom_dict_fromkeys` (variables/builtin.py:3580-3591)
     now takes the class as a VariableTracker and ALWAYS inlines this polyfill. Two
     callers: `DictBuiltinVariable.fromkeys` passes itself (variables/builtin.py:3526),
     and `UserDefinedClassVariable.call_method`'s `fromkeys` branch passes the class VT
     for any dict subclass incl. OrderedDict/defaultdict (variables/user_defined.py:1154-1160;
     keywords are rejected except for OrderedDict, whose `fromkeys` accepts `value=`).
     The one exception: `DictBuiltinVariable.fromkeys` keeps (variables/builtin.py:3519-3525)
     the stored-hash FAST PATH for an EXACT dict or set argument
     (`pydict_checkexact`/`pyanyset_checkexact`), building the `ConstDictVariable`
     directly, as CPython does - the polyfill would re-hash the keys
     (`test_do_not_rehash_dict_keys` relies on the fast path).

## The substitution mechanism (loader + registration)

Import-time wiring, `polyfills/loader.py` (imported when `torch._dynamo` loads):
- `POLYFILLED_MODULE_NAMES` (loader.py:17-33) -- hand-maintained tuple of submodule
  names. `pytree` is appended only if `python_pytree._cxx_pytree_dynamo_traceable`
  (loader.py:34-35), so cxx-pytree polyfills are conditional on optree support.
- `POLYFILLED_MODULES` (loader.py:37-40) -- `importlib.import_module` each
  submodule. **Importing the module is what runs the `@substitute_in_graph`
  decorators**; there is no separate registry call. Every submodule must be
  listed here or its decorators never execute. The `TYPE_CHECKING` import in
  __init__.py:29-51 is SUPPOSED to mirror it (`heapq` and `io` present) but is for type
  checkers only and does not affect loading: `copy`, `fx` and `tensor` are loaded by the
  tuple yet absent from the TYPE_CHECKING block, and they work fine.
- Post-import fixup (loader.py:46-50): for each name in each module's `__all__`,
  read `handler.__torch_dynamo_original__` and
  `trace_rules._builtin_function_ids.remove(id(original_fn))`. This *unregisters*
  the builtin from the builtin-id set so it is dispatched as a
  PolyfilledFunctionVariable rather than being shadowed by BuiltinVariable
  (comment loader.py:43-45). => every submodule polyfill's public name is expected in
  `__all__` (the comment's claim that a missing name stays shadowed by BuiltinVariable
  is NOT true today - see the footgun bullet below), and its handler must carry
  `__torch_dynamo_original__` (loader.py:49 reads it
  unguarded, so a hand-written non-`substitute_in_graph` symbol in `__all__` would
  `AttributeError` at import).
  The original does NOT have to have been in `_builtin_function_ids`.
  `FunctionIdSet.remove` is MISS-TOLERANT - it is `if idx in function_ids:
  function_ids.remove(idx)` (trace_rules.py:3253-3256), not a bare `set.remove` - so
  unregistering a non-builtin original is a silent no-op, which is exactly why
  submodules like `fx`/`tensor`/`torch_c_nn` (whose originals were never builtins) can
  sit in the same loop. The load-bearing half of the contract is `__all__` membership
  plus the `__torch_dynamo_original__` attribute, not prior builtin-set membership.

Registration, `decorators.substitute_in_graph` (decorators.py:835) -- this is the
public `torch.compiler.substitute_in_graph`. Signature/params (:835-842):
`can_constant_fold_through`, `skip_signature_check`, `is_embedded_type`
(internal). Flow inside `wrapper(traceable_fn)`:
- Validate original is a function, or (if `is_embedded_type`) a class
  (:891-901). For embedded types that are itertools classes, add id to
  `ITERTOOLS_POLYFILLED_TYPE_IDS` (:903-906) -- see embedded-type note below.
- Optional signature identity check between original and polyfill
  (:914-963), skippable via `skip_signature_check`.
- Duplicate guards: raise if `id(original)` already in VariableBuilder's
  `_id_dispatch` map (:973-978), in `_polyfilled_function_ids` (:980-981), in the
  trace_rules obj rule map (:983-988), or in the polyfill-handlers dict
  (:990-996). GOTCHA: the docstring's own example registers
  `operator.indexOf` (:881-886), which #192942 now polyfills in-tree
  (operator.py:222), so copying that example verbatim raises "Duplicate dispatch
  rule" (it is marked xdoctest SKIP, :872).
- Build `wrapped` = `@functools.wraps(traceable_fn)` closure that calls the
  ORIGINAL fn (:1000-1002). Needed because you cannot set attributes on a C fn, so
  `wrapped` is the attribute-carrying stand-in.
- `dispatch_fn` (:1004-1020): a VariableBuilder id-dispatch entry that installs a
  guard (CLASS_MATCH for a class / MODULE_MATCH for a module / else ID_MATCH,
  :1007-1013) and returns `PolyfilledFunctionVariable(value, source=..., **guards)`.
- Wire everything to point original AND wrapped at the polyfill (:1022-1026):
  - `VariableBuilder._id_dispatch()[id(original)] = [id(wrapped)] = dispatch_fn`
  - `trace_rules._polyfilled_function_ids.add(id(original)); .add(id(wrapped))`
  - `get_torch_obj_rule_map()[original] = [wrapped] = PolyfilledFunctionVariable`
  - `PolyfilledFunctionVariable._get_polyfill_handlers()[original] = [wrapped] = wrapped`
- Stamp attrs on `wrapped` (:1028-1030): `__torch_dynamo_original__`,
  `__torch_dynamo_polyfill__` (the traceable_fn), `__torch_dynamo_can_constant_fold_through__`.
- Return `wrapped` (:1032) -- so the submodule's public symbol IS `wrapped`
  (an eager-equivalent of the original), not the raw polyfill.
- (New, test-only) `_unregister_substitute_in_graph` (decorators.py:1037-1056, #191931)
  undoes all four registrations for the original and its `wrapped` and discards the
  `ITERTOOLS_POLYFILLED_TYPE_IDS` entry; used by test_decorators.py to stop
  registration leaking between tests. Not public API.

Runtime dispatch (during tracing):
- Sourced value -> `VariableBuilder._call_impl` id-dispatch (builder.py:1178)
  fires the registered `dispatch_fn` -> PolyfilledFunctionVariable with a guard.
- Sourceless / trace_rules path -> `lookup_callable` (trace_rules.py:4153) returns
  `PolyfilledFunctionVariable` when `is_polyfilled_callable(obj)` (:4161-4162),
  which is `id(obj) in _polyfilled_function_ids` (:3417-3419).
- `PolyfilledFunctionVariable` (variables/functions.py:3708). `__init__`
  (:3732) looks the fn up in the cached `_get_polyfill_handlers()` map (:3716-3719,
  lookup at :3737) then resolves the traceable body from `__torch_dynamo_polyfill__`
  or (third-party) `__python_implementation__` (:3741-3752; RuntimeError if neither,
  :3754). Two AssertionError guards flank that resolution - handler must be callable
  (:3739-3740) and the resolved candidate must be callable (:3747-3750).
  `call_function` (:3774):
  1. if `can_constant_fold_through()` (:3766) AND all args const -> call the
     ORIGINAL fast fn and wrap the result (:3780-3790). **CHANGED by #192942 (08-13):**
     the call is now wrapped in `try/except Exception` and any exception from the
     original is re-raised via `raise_observed_exception(type(e), tx, args=...)`
     (:3785-3789) - i.e. it becomes a TRACED exception the user's `try/except` can
     catch, instead of escaping as a Dynamo-internal error (landed in the same PR that
     made const-foldable arithmetic such as `operator.truediv` polyfills);
  2. special-case `builtins.sum` over a list/tuple of ints/SymInts -> `sym_sum`
     graph node (:3792-3822);
  3. otherwise build a VT for `traceable_fn` and
     `tx.inline_user_function_return(...)` (:3824-3829) -- i.e. inline the
     polyfill's bytecode into the current trace.
  `call_method` routes `__call__` to `call_function` and other attrs to a nested
  PolyfilledFunctionVariable carrying an `AttrSource` when sourced (:3831-3848;
  an unresolvable name goes through `raise_type_error`, :3843, i.e. it becomes a
  TRACED TypeError, not a Dynamo-internal crash); `as_python_constant` returns the
  original fn (:3864-3865). **NEW (#192942):** `tp_richcompare_impl` compares as a
  python constant (:3850-3855) and `hash_impl` (now `tp_hash_impl`, #202613) returns `hash(self.fn)` per CPython
  `wrapper_hash` (:3857-3862), so polyfilled callables can be compared / used as
  dict keys or set members during tracing.
- **NEW (#187531, landed 07-30): `get_value_for_setattr()`
  returns `self.fn` (:3729-3730)**. It is the opt-in base-VT hook #187531 added so
  generic attribute MUTATION
  works beyond `UserDefinedObjectVariable` (base declaration + docstring
  "Return the wrapped Python object for generic STORE_ATTR mutation, or None to
  decline", variables/base.py:2131-2135; see side-effects.md / variables.md). The
  consumer is the generic STORE_ATTR path in `BuiltinVariable`
  (variables/builtin.py:3816-3826), which requires ALL of: not already
  attribute-mutation-tracked, `obj.source is not None`, the hook returning non-None,
  **`hasattr(underlying, "__dict__")`**, and a constant attribute name - then
  `side_effects.track_object_existing(underlying, obj)` + `store_attr`. The
  `__dict__` gate is what makes this safe here: a genuine C original
  (`builtin_function_or_method`) has no `__dict__`, so the branch declines and Dynamo
  falls through rather than trying to mutate an object that cannot hold attributes.
  NOTE the asymmetry worth remembering: `self.fn` is not always the C original -
  `wrapped` is registered under the same ids (decorators.py:1022-1026), and `wrapped`
  IS a Python function with a `__dict__`, so a `setattr` reached through the wrapped
  stand-in is tracked while the same `setattr` on the raw C original is declined.

Embedded-type (C type) polyfilling, `is_embedded_type=True`: used to polyfill a
callable *type* like `enumerate`, `itertools.accumulate`. builder.py precomputes
`ITERTOOLS_TYPE_IDS` = ids of all itertools classes (builder.py:787) and an
initially empty `ITERTOOLS_POLYFILLED_TYPE_IDS` (:793). `substitute_in_graph`
populates the latter (decorators.py:906). In `_wrap`, an itertools class is
routed to the legacy `ItertoolsVariable` ONLY if it is NOT yet polyfilled
(builder.py:1696-1699, `CLASS_MATCH` guard installed on that branch at :1700);
once polyfilled it falls through to the id-dispatch /
PolyfilledFunctionVariable path. This is the migration lever from bespoke
`ItertoolsVariable` handling to plain polyfills.

## What gets polyfilled (representative)

| module | examples | how | file:line |
|--------|----------|-----|-----------|
| builtins.py | all, any, sum, cast (typing.cast) | const-foldable fns | builtins.py:34,42,62,179 |
| builtins.py | enumerate | embedded type | builtins.py:50 |
| itertools.py | accumulate, combinations, islice, tee, batched(3.12+) | embedded types (tee is fn) | itertools.py:48,77,216,295,348 |
| functools.py | cmp_to_key, reduce | fn (cmp_to_key skips sig check) | functools.py:44,50 |
| operator.py | attrgetter, itemgetter, methodcaller, concat, countOf, iconcat | mix embedded-type + const-fold | operator.py:84,143,163,112,118,124 |
| operator.py (#192942) | add, sub, mul, floordiv, truediv, truth, inv, lshift, rshift, mod, neg, pos, pow, or_, and_, not_, index (const-fold); contains, getitem, indexOf, setitem, delitem, call(3.11+) (no fold) | delegate to pure-Python `py_operator` (`index` is hand-written) | operator.py:174-288 (add :174, getitem :217, index :287) |
| heapq.py (active since #192834) | heapify, heappop, heappush, heappushpop, heapreplace, merge, nlargest, nsmallest, _heapify_max/_heappop_max/_heapreplace_max | delegate to pure-Python `py_heapq`; no const-fold | heapq.py:36-86 |
| copy.py | `object.__reduce_ex__` -> `reduce_ex_user_defined_object` | fn, skip sig check | copy.py:19-20 |
| os.py | os.fspath | const-fold | os.py:18 |
| sys.py | intern, getrecursionlimit, get/set_int_max_str_digits(3.11+) | const-fold | sys.py:19,24,31,35 |
| pytree.py | tree_is_leaf, tree_iter, tree_leaves, tree_flatten/flatten_with_path/unflatten, is_namedtuple*, is_structseq*, `optree._C.is_dict_insertion_ordered` | optree.* replacements; conditional on cxx pytree | pytree.py:69,101,117,147,613,695,761,82-98 (decorator lines) |
| __init__.py (untethered) | list_cmp, dict___eq__, impl_MATCH_CLASS/KEYS/SEQUENCE, construct_dict, dict_fromkeys, accumulate_grad, foreach_* | called directly by VT code, NOT registered | __init__.py:340,364,211,262,198,524,535,292,543 |

Note: **CHANGED by #192942 (landed 08-13).** The module comment "Most unary and binary
operators are handled by BuiltinVariable" still sits at operator.py:26, but it is now
only true for OPCODES: `BINARY_OP` etc. go through `stack_op`, which builds
`BuiltinVariable(fn)` directly (symbolic_convert.py:546-554) and never consults
polyfills. A *callable value* such as `operator.add` passed to `functools.reduce`/`map`
or called by name now resolves to a PolyfilledFunctionVariable (id-dispatch /
`lookup_callable`). With all-constant args it folds through the C original; otherwise it
inlines `py_operator.add(a, b)`, the pure-Python `operator` module re-imported with
`_operator` blocked (operator.py:17), whose body is just `a + b` and so lands back on
BuiltinVariable via the opcode. Live example of the `__all__`-omission bullet below:
`iconcat` is still registered (operator.py:124) but #192942 dropped it from
`__all__` (operator.py:27-55), so its builtin id is never removed from
`_builtin_function_ids`; it still dispatches to the polyfill because of the
`lookup_callable` ordering. `call` is appended to `__all__` on 3.11+ (operator.py:210).
copy.py: **#194615 RELANDED 10-12 (`44a2fc7a82c`)** after its 10-07 revert (`db4d02c4177`,
test-only: the revert says an imported module caused a problem, and the first test imported
`test.support.import_helper`; the relanded `test_copy_reduce_override` does not). `reduce_ex_user_defined_object` again
mirrors `object.__reduce_ex__`: when `getattr(cls, "__reduce__", None) is not
object.__reduce__` it returns `obj.__reduce__()` (copy.py:38-41) instead of building the
`copyreg.__newobj__` reduction. Not in `release/2.15`, which still ignores a user `__reduce__`.
pytree.py:82-98 registers eight optree helpers (`is_namedtuple*`, `is_structseq*`,
`namedtuple_fields`, `structseq_fields`) by pointing the polyfill at each fn's
`__python_implementation__` in a loop that writes straight into `globals()`
(pytree.py:93-96) -- so those names exist only at import time, which is why they are
listed in `__all__` explicitly (:43-50) rather than being defined with `def`.

**#190649 (landed 07-22) made pytree.py the clearest example of a polyfill that must
NOT const-fold** (re-verified 2026-08-03): the module defines its own Python
`PyTreeSpec` class (pytree.py:181) with explicit `__eq__` (:266) and `__hash__` (:283)
mirroring optree's `EqualTo`/`HashValueImpl`, and `tree_flatten`'s registration
therefore passes `can_constant_fold_through=False` with the reason in-line: "we want the
function to reference the PyTreeSpec class defined above, not the one in the C++ module"
(pytree.py:613-618). Generalize this: `can_constant_fold_through=True` is only correct
when the ORIGINAL's return value is interchangeable with the polyfill's. It is not just
about purity/determinism (the footgun already listed below) - if the polyfilled world
has its own Python stand-in for a C type, folding hands the trace a C++ object that the
rest of the polyfills will not recognize.

[10-22, #200529 `ef1b1c993d0`] `PyTreeSpec.__repr__` now renders every subtree to a `_ReprNoQuotes`
`str` subclass, so nested custom and builtin nodes print as optree does. TEST RULE from its test: compute
the reference (native optree) OUTSIDE `torch.compile`. Inside the trace the polyfill substitutes for
the original, so the "reference" would be the implementation under test.

## Relationship to trace-rules + decorators

- `substitute_in_graph` is the sole public entry (decorators.py:835,
  re-exported as `torch.compiler.substitute_in_graph`). It is the polyfill sibling
  of `allow_in_graph`/`disallow_in_graph`: all three mutate trace_rules
  `FunctionIdSet`s. This one mutates `_polyfilled_function_ids` (see trace-rules.md
  "id()-based sets", trace_rules.py:3306,3417-3419).
- Classification: `is_polyfilled_callable` -> `PolyfilledFunctionVariable`, which
  is one of the non-skip VT classes trace_rules is allowed to return
  (trace_rules.py:74 import, :4064 in the non-skip set asserted by check_verbose,
  :4162 in lookup_callable). So from trace_rules' POV a polyfilled fn is an
  "inline" outcome -- Dynamo keeps tracing (into the polyfill body), it does not
  graph break.
- Unlike coarse file/module trace-rules policy, polyfills are strictly
  per-object (keyed by `id()` and by object in the rule map). Exact priority in
  `lookup_callable` (trace_rules.py:4153-4167, re-verified 2026-10-07): unhashable ->
  None, then `is_callable_disallowed` -> SkipFunctionVariable, `is_callable_allowed` ->
  TorchInGraphFunctionVariable, **`is_polyfilled_callable` -> PolyfilledFunctionVariable**,
  then `BUILTIN_CALLABLES` dict, then `is_builtin_callable` -> BuiltinVariable, else
  None. So an explicit `disallow_in_graph`/`allow_in_graph` on a polyfilled callable
  WINS over its polyfill, and the polyfill wins over both builtin fallbacks.

## Data flow (connections)

- variables (variables.md): the wrap-time output is a
  `PolyfilledFunctionVariable` (functions.py:3708), built either by the
  id-dispatch `dispatch_fn` (sourced, guarded via ID/CLASS/MODULE_MATCH,
  decorators.py:1004-1020) or by `trace_rules.lookup_callable` (builder.py routes
  callables through lookup, see variables.md "Data flow"). Inlining the polyfill
  body reuses the normal UserFunction inlining machinery
  (`tx.inline_user_function_return`, functions.py:3824-3829).
- side-effects (side-effects.md): via `get_value_for_setattr` (functions.py:3729) a sourced
  polyfilled callable can now be an attribute-mutation target through the generic
  STORE_ATTR path (builtin.py:3816-3826), gated on the underlying object having a
  `__dict__`.
- trace-rules (trace-rules.md): `_polyfilled_function_ids` FunctionIdSet +
  `PolyfilledFunctionVariable` classification; the loader also edits
  `_builtin_function_ids` so builtins are not shadowed by BuiltinVariable
  (loader.py:46-50).
- guards: polyfill dispatch installs a guard on the callable identity
  (ID_MATCH / CLASS_MATCH / MODULE_MATCH, decorators.py:1007-1013;
  `create_with_source` installs CLOSURE_MATCH, functions.py:3722-3727) so a user
  reassigning the name recompiles.

## Invariants / footguns

- The polyfill must be *behaviorally identical* to the original (decorators.py:853-855),
  including error messages/exceptions raised while tracing (see the itertools
  polyfills raising the exact CPython TypeError/ValueError text). A divergence is
  a silent correctness bug only visible under compile.
- Adding a submodule needs THREE edits: append to `POLYFILLED_MODULE_NAMES`
  (loader.py:17-33), mirror it in the `TYPE_CHECKING` import block (__init__.py:29-51,
  comment __init__.py:5-7), and list every handler in the submodule's `__all__`. Only
  the loader-tuple edit is load-bearing (the TYPE_CHECKING mirror is typing-only - see
  the loader section), but missing THAT one silently no-ops: the decorators never run.
  HISTORICAL EXAMPLE: `heapq.py` sat in the tree with eleven handlers and a populated
  `__all__` but absent from both lists until
  #192834 (08-14) added it - the one-line fix activated all eleven at once.
- Every registered handler's public name must be in the submodule's `__all__` --
  the loader iterates `module.__all__` to unregister builtins (loader.py:47) and reads
  `__torch_dynamo_original__` off each named object UNGUARDED (:49), so a plain
  (non-polyfill) symbol listed in `__all__` breaks `import torch._dynamo` outright.
  The reverse omission is quieter than the loader's comment implies - see the next
  bullet.
- **The loader's builtin-unregistration step has NO effect on dispatch today**
  (verified 2026-08-03 and 2026-10-07; the loader's own comment says otherwise and is
  misleading). loader.py:43-45 explains the `.remove()` as necessary "to let them be
  dispatched with the appropriate VariableTracker type. Otherwise, they will be
  dispatched with BuiltinVariable if present in `_builtin_function_ids`." But
  `is_builtin_callable` has exactly ONE dispatch consumer, `lookup_callable`
  (trace_rules.py:4165), and the polyfill check sits ABOVE it (:4161-4162) - so a
  polyfilled callable already wins regardless of whether its id was removed. The only
  other reader tree-wide is `const_repr` (utils.py:3593), which renders a builtin as a
  bare `x.__name__` in GUARD CODE; that is the removal's real remaining effect, plus a
  test that touches the set directly (test/dynamo/test_misc.py:10887,
  `test_patched_builtin_functions`; it only calls
  `_builtin_function_ids()` to prime the cached id set before monkey-patching
  `builtins.isinstance` - it does not assert the set's contents). Since #192942
  there is a LIVE instance of the omission: `operator.iconcat` is registered but not in
  `__all__` (see the operator note above). Practical
  consequence: a handler omitted from `__all__` still dispatches to its polyfill, so
  this omission is NOT the dispatch bug the comment predicts - but do not "clean up" the
  removal loop on that basis, because it is the ordering in `lookup_callable` that makes
  it redundant, and that ordering is not documented as a guarantee anywhere.
- Do NOT import submodules from `polyfills/__init__.py` -- circular import
  (__init__.py:5). Submodules import `substitute_in_graph` from `..decorators`.
- `substitute_in_graph` is called at import (module load) and is heavily
  dup-checked: registering the same original twice raises (decorators.py:980-996).
  It mutates `VariableBuilder._id_dispatch()` which is `@functools.cache`d
  (builder.py:1089-1090) -- mutating the cached dict in place is why it works;
  the cache is populated once then edited.
- `can_constant_fold_through=True` makes const-arg calls run the ORIGINAL C fn at
  trace time (functions.py:3780-3790) -- only correct when the original is pure,
  deterministic AND its return value is type-interchangeable with the polyfill's
  (see the pytree `PyTreeSpec` case above, which is exactly why `tree_flatten` sets it
  to False).
- id()-keyed: `_polyfilled_function_ids` / id_dispatch match the exact original
  object. `wrapped` is registered too (decorators.py:1022,1024-1026) so calling the
  decorator's return value also dispatches; but a re-created copy of the C fn
  would not match (same footgun as allow_in_graph).
- Two traceable-body sources: `__torch_dynamo_polyfill__` (ours) and
  `__python_implementation__` (third-party self-polyfilling), resolved in that
  order (functions.py:3741-3752). Missing both -> RuntimeError (:3754); a
  non-callable handler or candidate -> AssertionError (:3739-3740, :3747-3750).

## Open questions

- The untethered `__init__.py` helpers -- exact call sites / `_make_inlined` /
  `call_polyfill` plumbing that invokes them was not traced (they are
  referenced from VT code across variables/ and symbolic_convert). UNVERIFIED
  how each is dispatched.
- `is_embedded_type` beyond itertools: builder only special-cases
  ITERTOOLS_TYPE_IDS; how a non-itertools embedded type (e.g. `enumerate`) reaches
  the polyfill path (plain id_dispatch, since it is not in ITERTOOLS_TYPE_IDS) is
  inferred, not traced end-to-end. UNVERIFIED.
- Interaction of the `builtins.sum` special-case (functions.py:3792-3822) with the
  const-fold path when args are mixed const/SymInt -- ordering RESOLVED as correct by
  reading, not by running (2026-08-03): the const-fold gate is
  `check_unspec_or_constant_args` (utils.py:3180-3190), which accepts only
  python-constant or `UnspecializedPythonVariable` args. `sum`'s single arg is a
  List/TupleVariable, which `is_python_constant()` only when EVERY item is constant - so
  an all-int list const-folds through the real `builtins.sum` and never reaches the
  sym_sum branch, while a list containing any `SymNodeVariable` fails the gate and falls
  through to it. Still UNVERIFIED by execution, and the mixed const/SymInt case is the
  one to test if this is ever touched.
- **NEW 2026-08-03:** is the loader's `_builtin_function_ids.remove()` loop
  (loader.py:46-50) still load-bearing, or is it vestigial? Verified above that the only
  dispatch reader (`lookup_callable`) checks polyfills first, so the removal changes no
  dispatch outcome; its observable effects are guard-code rendering via `const_repr`
  (utils.py:3593) and a test that primes the cached set. Question for the TL: was the removal written
  against an EARLIER `lookup_callable` ordering (builtin-before-polyfill), and is the
  current ordering an intentional guarantee or an accident that the loop is quietly
  insuring against? Answering it decides whether the loop can be deleted or should be
  kept + documented. UNVERIFIED which way the intent runs.
