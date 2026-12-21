# Dynamo Invariants & Footguns

> Things that must stay true, and traps that repeatedly bite. Each
> entry: the invariant + where it is enforced (path:line). Last verified against
> pytorch HEAD `e63b330cbcb` (2026-11-14); line numbers drift, re-verify before quoting.

## Guards
- **EVERY SOURCE HANDED TO GUARD CONSTRUCTION MUST RESOLVE IN THE FRAME'S `L`/`G`.** NEW 2026-11-19, off #205231 (zlin888,
  `f7ed062b26d`). #185891's storage-overlap partition guard took every sourced tensor input, including a `ConstantSource`
  (`assume_constant_result`, or constants a backend lifted before AOTAutograd), and the guard-build `eval` raised `NameError`.
  The fix rewrites a `ConstantSource` root to the `GlobalSource` under which Dynamo installed the value.
  Dropping such inputs from the guard was rejected because the caller can still pass the tensor back aliased, which gives a silent stale
  result. Corollary for any NEW relational/aot guard: collect sources through a resolver that maps non-frame roots to frame-resolvable
  ones, or refuse them explicitly. Never let `eval` discover the gap at runtime. In `20-subsystems/guards.md` (StorageOverlap).
- **A VALUE OBTAINED FROM A FALLBACK LOOKUP NEEDS AN ABSENCE GUARD ON EVERY HIGHER-PRIORITY LOOKUP.** NEW 2026-10-13,
  off #199212 (aperson30, landed `68dd6c5ebbc`, fixes #197859). Python resolves `obj.name` from the instance
  `__dict__` before falling back to `__getattr__`, which for `nn.Module` reads the registries. Guarding only the
  registry entry left a silent stale graph after an `object.__setattr__` shadow write. The fix is a per-name
  `NOT_PRESENT_IN_GENERIC_DICT` guard via `install_not_in_instance_dict_guard` (`guards.py:7447`). Two rules
  generalize:
  - Guard the precise condition that changes the lookup result: per-name absence, not the whole key set, which
    would recompile on unrelated writes.
  - Install an absence guard only if the LIVE object really lacks the name. A pending traced `del` can make the
    fallback reachable while the name is still live, and the guard would then fail the same-frame check
    (`variables/user_defined.py:4129-4134`).

  Still uncovered: non-`nn.Module` classes with a Python `__getattr__`, and class attributes shadowed by an
  instance write. In `20-subsystems/guards.md`.
  **Sibling, FIXED 10-30 (#200924 by hameerabbasi #202374, `bc7e151b196`):** a guard installed only on the BRANCH path.
  `not d` / `bool(d)` on a plain dict used to fold `len(a.items) == 0` with no keys guard, while `if not d:` got one from a
  special case in `generic_jump`. The fix moves the guard from the CONSUMER to the MATERIALIZER:
  `ConstDictVariable.as_python_constant()` now calls `install_dict_keys_match_guard()` (`variables/dicts.py:247-255`), the
  `generic_jump` special case is deleted, and `call_not_` mirrors `PyObject_Not` via `generic_is_true`
  (`variables/builtin.py:3549-3554`). Rule: a container's materialization point is where its guard belongs. Every
  `as_python_constant()` on a sourced dict now pins `DICT_KEYS_MATCH`, wider than before. That is correct, but check it
  first when a new dict-keyed recompile appears.
  **Sibling, FIXED 11-10 (#201369 by Sukhshum2628 #201414, `0729d86c88f`): every MISS path guards, not only the polite
  ones.** `dict.get`/`pop`/`__contains__` installed `install_dict_contains_guard` on a miss, but `d[k]`'s raising miss
  (`getitem_const_raise_exception_if_absent`, `variables/dicts.py`) raised the observed `KeyError` with only `TYPE_MATCH`
  on `d`, so a cached `except KeyError` branch was served after the key appeared. Rule: when adding or reviewing a lookup
  that can fail, check that the raising arm installs the same presence/absence guard as the returning arm.
  **Third member, LANDED 11-11 (#202154, williamwen42, `871e33d04e5`): a Python `__getattr__` fallback IS a miss.** Inlining
  `obj.__getattr__(name)` was only valid while `name` stayed absent from the instance dict and every class on the MRO, but no
  absence guard was installed, so a later instance/class/base insertion silently reused the fallback graph. Now
  `guard_mro_absent` (`variables/object_protocol.py:2274`) installs both before inlining. The memo key is written only after
  real installation, because a suppressed attempt (GuardsContext / `SkipGuardSource`) must not hide a later required guard.
- **A SOURCE IS NOT A NAME, IT IS A RE-EXECUTABLE EXPRESSION - SO ATTACHING AN `AttrSource` TO A VALUE
  THAT WAS PRODUCED BY RUNNING USER PYTHON IS A SILENT-WRONG-ANSWER BUG, NOT A BOOKKEEPING SLIP.** NEW
  2026-09-26, off #198410 (hknsahin97-coder, LANDED `e7a2017fe02`, part of #195901). Accessing
  `Cls.attr` where `attr` is a user-defined descriptor with a **Python `__get__` stored in
  `Cls.__dict__`** produced wrong results with no error. `resolve_cls_descriptor` built a VT for the
  RAW descriptor object while labelling it `AttrSource(Cls, "attr")`, whose runtime value is
  `descriptor.__get__(None, Cls)`. **Guard building, guard evaluation and output reconstruction each
  re-evaluate the source**, so a stateful `__get__` ran many times at compile/guard time and the
  value the user got came from *reconstruction*: with a counting descriptor, `return G.d, G.d` gave
  `(90, 90)` where eager gives `(10, 20)`. CPython's `type_getattro` calls `__get__(None, type)`
  **exactly once per access**. Fix routes own-`__dict__` descriptors through
  `invoke_cls_descriptor_get` (the path INHERITED descriptors already used, which *traces* `__get__`)
  and sources the descriptor object via `get_source_by_walking_mro` - a lookup in the defining class's
  `__dict__`, as the property/member/staticmethod branches already did - so neither guards nor
  reconstruction invoke the descriptor protocol. **GENERAL RULE: count how many times a source will be
  evaluated (>=3: build, check, reconstruct) before attaching it. If evaluating it runs user code, the
  source must name the object the code STARTS from, never the object it RETURNS.**
  **THE REVIEW-FOUND SECOND HALF IS THE MORE REUSABLE HAZARD: a generic fallback that "constant-folds
  because a class is a python constant" re-introduces the same bug one layer down.** When the traced
  `__get__` hit something unsupported, `_load_attr`'s fallback caught the `Unsupported` and called
  `getattr(cls, name)` at trace time - running `__get__` during compilation and installing an
  `EQUALS_MATCH` guard on `C.a`, whose evaluation ran `__get__` AGAIN and failed with *"Guard failed
  on the same frame it was created"*. **That error string is the fingerprint of a guard whose own
  evaluation mutates the state it guards.** The fix re-raises (i.e. graph-breaks) when the object is a
  class and the attribute resolves through its MRO to a descriptor with a Python `__get__`, and is
  deliberately narrowed to that case so the fallback keeps serving other python constants.
  **Two more instances, 11-11:** (1) #197322 (centralized `hasattr`) was autoreverted because, on `hasattr`'s True path, BUILDING
  the `HASATTR` guard evaluated the real attribute. `tempfile._TemporaryFileWrapper.__getattr__` caches with `setattr` on the
  guarded object, so an earlier guard on that object failed at once. (2) #202149 keeps base `weakref.finalize` code eager because
  guard construction itself registers finalizers in the process registry, so a traced snapshot of it is stale before the first check
  (`is_weakref_finalize_registry_code`, `trace_rules.py:3992`). Generalization: guard BUILD and guard CHECK must not run user Python
  or touch process registries; decide membership from the static MRO and `__dict__`, never by calling `getattr`/`hasattr` on the object.
  **[11-13] How the #197322 reland (`b896199bee9`, standing at `0a133b718ed`) met it:** the traced decision still runs
  `generic_getattr`, but `generic_hasattr_str` (`variables/object_protocol.py`) SKIPS installing `HASATTR` when the name was found only
  by a user `__getattr__` (Python `__getattr__` present and `inspect.getattr_static` misses), relying on the guards the traced
  `__getattr__` already installed. The `HASATTR` guard check itself still calls real `hasattr()`. So the rule holds by NOT building that
  guard, not by a static guard. A new HASATTR producer must make the same exemption.
  **PRICE, stated in the body and worth copying as a disclosure standard:** 140 CPython `test_enum`
  tests go ERROR -> ok and lose their markers, and **three go ok -> graph-break and GAIN markers**
  (`OldTestFlag`, `OldTestIntFlag`, `TestSpecial::test_multiple_mixin`) - their `classproperty` getter
  does `cls.ALL = ...`, an untraceable `setattr` on `EnumType`, and **they only ever passed because
  the buggy fallback ran that class mutation once at compile time.** A test passing *because* of the
  bug is the expected shape when a correctness fix removes an accidental eager escape hatch.
- **SOURCE EQUALITY DOES NOT IMPLY RESULT IDENTITY OR ONE EVALUATION.** NEW 2026-10-06.
  A `Source` specifies how to re-execute an expression; `AttrSource.reconstruct`
  emits a real attribute read (`source.py:318-327`). But `VariableBuilder` returns a cached VT by
  `Source` before wrapping the newly read value (`variables/builder.py:1126-1134`, cache write at
  `:1152-1158`). `LazyVariableTracker.create` does the same for non-lazy-constant values when it has
  `tx`, a source, and no extra options (`variables/lazy.py:162-173`). Reuse is sound only when
  collapsing evaluation occurrences preserves every supported Python observation, not merely `==`.
  A pure descriptor can allocate a fresh equal result per access: on CPython 3.13.2,
  `max.__doc__ == max.__doc__` is true while `max.__doc__ is max.__doc__` is false. Reusing one VT
  makes identity true immediately (`variables/object_protocol.py:78-88`). A sourceful constant is not
  sufficient containment either: normal codegen replays its source, but `PyCodegen` reuses an equal `Source` from the
  top of stack or a temp local (`codegen.py:239-265`), and its two-pass selection caches any multi-use
  source (`output_graph.py:2534-2542`). In special contexts that disable normal source replay
  (`value_from_source=False`, including export restore at `output_graph.py:2848`, or
  `allow_cache=False`), a safe sourceful constant can instead become `LOAD_CONST`
  (`codegen.py:297-337`).
  **Before source-keyed caching, constant-folding, or reconstruction, prove the occurrence contract:**
  value/type/exception; identity/alias/allocation lifetime; mutation or descriptor-effect count;
  escape/reconstruction/resume; and guard/rebinding. At minimum compare two independent evaluations
  with one local alias, return both values, then retain results from two eager calls and two compiled
  calls and compare their external `is` relationships. If an access is per-occurrence, preserve both
  distinct VT occurrences and occurrence-preserving reconstruction that cannot CSE their equal sources,
  or conservatively decline support.
  This is the sourceful dual of the sourceless-identity rule under VariableTrackers.
- **WHEN A GUARD CAN BE SPELLED TWO WAYS, THE CHOICE IS A SERIALIZATION DECISION, NOT A CORRECTNESS ONE:
  PREFER `BUILTIN_MATCH` OVER `ID_MATCH` FOR A DESCRIPTOR.** NEW 2026-09-21, off #197845 (AnkitNakhawa,
  OPEN - TENTATIVE, `Fixes #197811`). Both check identity and both fix the closure-descriptor collision;
  `ID_MATCH` is in `CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES` and **a precompiled
  artifact therefore drops it**, while `BUILTIN_MATCH` is one of the two types the serializer's pre-check
  accepts whatever it derives (it is an `id_match_unchecked` that DERIVES `ID_MATCH`, and the loaded
  artifact re-checks the builtin against the loading process's builtins). **So a guard that is perfectly
  correct in-process can be silently absent from the serialized copy, and picking between two identity
  guards is now a precompile decision that every guard-installing site has to make.** General form:
  before adding an identity guard, check it against the serializer's accepted set - see
  "a guard the cache prunes is not a guard" (Recompilation/caching), of which this is the guard-installation-side twin.
- **KNOWN GAP, NOT A LANDED INVARIANT (NEW 2026-09-21, issue #197859, UNOWNED): DYNAMO GUARDS
  `model._modules["sub"]` BUT NOT THE ABSENCE OF `"sub"` FROM `model.__dict__`, SO INSTANCE-DICT
  SHADOWING OF A SUBMODULE SERVES A STALE GRAPH.** `object.__setattr__(model, "sub", replacement)`
  installs an instance-`__dict__` entry; Python attribute lookup finds it BEFORE falling back to
  `nn.Module.__getattr__` and `_modules`, so eager changes and the compiled callable does not. Every
  guard still passes - no warning, no graph break, no exception. Plain `model.sub = replacement` is
  handled correctly. **The remedy already exists in the codebase and is the point: Dynamo uses an absence
  guard for instance-level `forward` monkeypatching, and the same shape applies here.** Generalize:
  **whenever a guard pins the RESULT of a multi-step attribute resolution, it must also pin that no
  earlier step in the resolution order has become non-empty** - guarding the value you found does not
  guard that you would look there again.
- **KNOWN GAP, NOT A LANDED INVARIANT (NEW 2026-09-21, issue #197860, UNOWNED): the code object of an
  inlined bound method is not guarded.** Same family as #197811 and #197859 (the missing-guard
  gaps).
- **KNOWN GAP, NOT A LANDED INVARIANT (NEW 2026-09-20, issue #197811, UNOWNED): a closure cell holding a
  C `method_descriptor` is NOT guarded, so two closures from one factory collapse onto one graph.**
  `make(torch.Tensor.__add__)` and `make(torch.Tensor.__mul__)` share a code object; the second compile
  is treated as a cache hit and returns the first's result. **Silent** - no warning, no graph break, no
  exception, and `TORCH_LOGS=guards` shows tensor guards only. Two controls in the report narrow it:
  capturing `torch.add`/`torch.mul` instead DOES recompile, and `torch._dynamo.reset()` between the two
  calls gives the right answer - so the gap is specific to the raw descriptor, not to closure guarding in
  general. **Authority: an untriaged user issue, reproduced 3/3 by the reporter on nightly, NOT verified
  here against `path:line`.** Recorded in Guards rather than only in 90 because the shape generalizes:
  **a cell whose value Dynamo treats as a constant still needs a guard if two frames can share the code
  object that reads it.**
- **NEW 2026-09-19 (from #196826 / #197391 / #197050, bobrenjc93, all LANDED): a guard tree's answer is
  THREE-VALUED - match, non-match, or RAISE - and a raise is not just a missing answer, it CORRUPTS the
  tree.** Three separable facts.
  1. **A guard leaf can leave a Python exception set and still return a normal boolean.** The C++
     `DICT_NOT_CONTAINS` leaf runs `PyDict_Contains`; a colliding key whose `__eq__` raises leaves the
     error set, and **`guards.cpp:2785` collapses the leaf's result through C `&&`, so the `-1` the
     following check looks for is never produced**. CPython surfaces the still-set exception as
     `SystemError` at the pybind boundary. `SET_CONTAINS` is identical at `guards.cpp:2815-2816`, and
     `LAMBDA_GUARD` **clears** whatever its lambda raised. Neither CONTAINS type is in
     `UNSUPPORTED_SERIALIZATION_GUARD_TYPES`, so a *serialized, loaded* artifact can raise this way. All
     three C++ gaps are declared in #196826's class docstring and left UNFIXED (the stack is Python-only).
  2. **The correct ordering is: a raise is WEAKER than a match and STRONGER than a plain non-match** -
     because a non-match lets an opted-out result answer, and a raise must not. Corollary for any
     interrupt-bearing path: **re-raise a `KeyboardInterrupt`/`SystemExit` found on an unbroken chain of
     `SystemError` `__cause__`s** rather than reading it as an answer.
  3. **A C++ throw leaves RELATIONAL RESIDUE that outlives the call** - a `NO_TENSOR_ALIASING` set, or a
     `SYMBOLIC_SHAPE_GUARD` count under `enable_cpp_symbolic_shape_guards` - which **can bend the tree's
     NEXT check, with no raise on record to veto it**. This is why #197391 chose warn-and-serve over
     refuse: refusing does not undo the residue. **So a guard tree is STATEFUL ACROSS EVALUATIONS once
     something has thrown through it**, which contradicts how every other layer here treats guards.
     Practical consequence (#197050): a rejection from a tree that raised on the previous pass may be about
     stale relational state rather than about this call, so it cannot be trusted as evidence about the call.
- **NEW 2026-09-19 (from #197261, bobrenjc93, LANDED): a guard's `guard_type` is a property of the
  `CheckFunctionManager` BUILD, not of the guard.** The pre-filter build (`CheckFunctionManager.__init__`
  with `save_guards=False`) promotes the `DICT_KEYS_MATCH` on `torch.utils._pytree.SUPPORTED_NODES` to
  `DICT_VERSION`; the save build keeps the `DICT_KEYS_MATCH` that `serialize_guards` accepts. So a filter
  written against "the type of this guard" is ill-defined, and `default_guard_filter_fn`
  (`torch/_dynamo/precompile_package.py:320`) has to special-case it. Two more rules from the same filter:
  **`TYPE_MATCH` and `BUILTIN_MATCH` are accepted BY TYPE whatever they derive** (a `BUILTIN_MATCH` is an
  `id_match_unchecked` deriving `ID_MATCH`, which a plain derived-type check would drop although the
  serializer accepts it and the loaded artifact re-checks the builtin against the loading process's
  builtins); and **passing the filter does not mean the artifact serializes** - the pre-check separately
  refuses a kept `TYPE_MATCH` on a local-scope type, and the filter keeps it deliberately so the refusal is
  loud. KNOWN LIVE DUPLICATION: that accepted-by-type pair is a literal in four places and **no test can
  detect a divergence**, because every control is written against `_pre_check_accepts`.
- **NEW 2026-09-17 (from #192608, ezyang): Python float `==` is NOT value identity, and three
  constant-reuse paths depended on it being so.** `nan != nan` and `-0.0 == 0.0`, so the
  `EQUALS_MATCH`/`CONSTANT_MATCH`/`CONSTANT_SUBCLASS_MATCH` `GuardCheckSpec` eval_fns (used to
  re-evaluate snapshotted guards for `invoke_subgraph` reuse) REJECTED any entry whose guarded value is
  NaN and ACCEPTED `-0.0` against `0.0`; the `invoke_subgraph` constant-input check had the same bug;
  and `are_same_graph_modules` (subgraph dedup) deduplicated two subgraphs differing only by `0.0` vs
  `-0.0` into one - **wrong numerics, because `reciprocal` flips the inf sign.** Fix:
  `constants_identical()` in `torch/_dynamo/utils.py`, IEEE-754 bit-pattern comparison for
  float/complex and `==` otherwise, used at all three sites. **General rule: any cache/dedup/reuse key
  over Python floats must compare BIT PATTERNS, not values.** Testing rule worth copying: a LITERAL
  constant has no source (reuse bails at the constant-input check, dedup decides), while a constant
  passed as an ARGUMENT carries a source (reuse goes through the guards.py eval_fn) - so the two forms
  reach DIFFERENT sites and each test must fail with only its own hunk reverted. UNVERIFIED `path:line`.
- **NEW 2026-09-17 (from #186222, jansel): shape guards installed as root EPILOGUE lambda guards are
  stored separately from leaf guards**, so `GuardManagerWrapper.populate_code_parts_for_debugging()`
  could omit an expression that the guard TREE displays as a `LAMBDA_GUARD` - i.e.
  `guard_manager.code_parts` was not a complete rendering of what runs. The debug traversal now visits
  them through a shared helper. **Note what was deliberately NOT done: epilogue guard STORAGE was left
  alone, because changing it would affect guard ORDERING and therefore runtime behaviour** - a debug
  view was fixed by extending the view, not by moving the data. `Fixes #137388`. UNVERIFIED `path:line`.
- Every assumption on a *sourced* value must have a guard. Guards are created
  only via `Source.make_guard` (torch/_guards.py:1484) and reach the runtime tree
  only through `install_guard` (torch/_dynamo/guards.py:7461) ->
  `GuardsContext.dynamo_guards` (torch/_guards.py:740) ->
  `CheckFunctionManager.build_guards` (torch/_dynamo/guards.py:6485). Main
  tracing-time site: `VariableBuilder.install_guards` (variables/builder.py:1233).
- Same-frame enforcement: after building, `guard_manager.check(local_scope)` is
  asserted True; a guard failing on the frame that created it raises "Guard
  failed on the same frame it was created ... bug"
  (torch/_dynamo/guards.py:6254). Skipped only for export/non-strict.
- CONSTANT/Ephemeral/TempLocal/Synthetic sources cannot be guarded
  (`make_guard` tests `GuardSource.CONSTANT` at torch/_guards.py:152 and raises
  `NotImplementedError` at :1463; torch/_dynamo/source.py:521-522 EphemeralSource,
  :207-209 TempLocalSource - the latter raises from `_name_template`, i.e. LATER, during the
  `install_guard` set-insert hash, not during `make_guard`). Sourceless VTs are unguarded by
  construction - never depend on guards for a `SourcelessBuilder` product
  (`class SourcelessBuilder` variables/builder.py:5694).
- Source->C++ accessor dispatch uses exact-type `istype`
  (torch/_dynamo/guards.py:2008, in `get_guard_manager_from_source` :1964, whose
  "Use istype instead of isinstance to check for exact type of source" comment is
  at :1946); a `Source` subclass missing from that istype chain falls through its
  terminal branches and asserts at build.
- ID_MATCH pins identity via a weakref (torch/_dynamo/guards.py:4568 for the type
  ref, :4500 for the object ref, gated on `__weakrefoffset__` and excluding
  Enum/tuple/proxy at :4493-4499) whose `invalidate` drops the cache line when the
  object dies (`def invalidate` torch/_dynamo/guards.py:6794); such guards
  are marked `_unserializable` (torch/_dynamo/guards.py:2684, :2720 - both on the
  "qualname != name" local-type test), rejected at build under precompile UNLESS portable
  (`is_portable_identity_guard` guards.py:5896 skips them first, :6348-6353; otherwise "guard cannot be serialized", :6354-6359 with the
  derived-type variant :6193-6204, allowlist `UNSUPPORTED_SERIALIZATION_GUARD_TYPES`
  torch/_dynamo/guards.py:6322) and dropped with `caching_precompile=True`
  (torch/_dynamo/guards.py:6121-6151).
  _(UPDATED 2026-09-21: **`_unserializable` is no longer a boolean.** It is
  `type | None` (`torch/_guards.py:286`) and both sites assign the offending TYPE
  (`guard._unserializable = t`), which `serialize_guards` passes straight to
  `raise_local_type_error` (call `torch/_dynamo/guards.py:6346-6347`, helper at
  `torch/_dynamo/guards.py:1260`). The in-code comment states the reason and it is the
  durable bit: the error **names the type captured at guard-BUILD time rather than
  re-reading the value at serialize time**, so the diagnostic cannot drift from the
  thing that actually failed the check. Generalize: when a validity flag is set in one
  phase and reported in another, carry the EVIDENCE, not a boolean.)_
- **GUARDS ARE BUILT MORE THAN ONCE PER COMPILE, ON SHARED `Guard` OBJECTS - so
  anything a builder writes onto a `Guard` is cross-build state unless explicitly
  reset.** At least two extra builds exist beyond the one that produces the
  runtime `guard_manager`: `CheckFunctionManager` does a throwaway
  `save_guards=False` build to feed `guard_filter_fn`, and the AOT/precompile flow
  builds runtime guards BEFORE the save build. `Guard.guard_types` / `code_list`
  are documented as per-BUILD export info but live on the shared object, so they
  accumulated; `build_guards` now clears both (to `None`) at the top of its
  per-guard loop, with the reasoning in-comment
  (torch/_dynamo/guards.py:6544-6552). Established by #191428, which fixed exactly this: a
  throwaway build derived `DICT_VERSION`, wrote it into `guard_types`, and
  `serialize_guards` - which reads those fields to detect unserializable guards -
  then raised even though the save build had emitted a serializable keys-match.
  Corollary: **serializability is a property of the BUILD that produced a guard,
  not of the guard object**, so never cache or infer it across builds.
- **A decision the SAVE side makes must travel IN the artifact; the LOAD side
  cannot re-derive it, because load rebuilds with `save_guards=False` and so looks
  exactly like a fresh non-save build.** `SUPPORTED_NODES` (the pytree registry)
  normally takes a `DICT_VERSION` (PEP 509) O(1) fast path that cannot be
  serialized; when saving, the builder falls back to keys-match AND stamps
  `guard._force_dict_keys_match = True` (torch/_guards.py:287, set + read at
  torch/_dynamo/guards.py:3886-3896) so the rebuild on load keeps keys-match instead of
  re-promoting to `DICT_VERSION`. Generalize to any save/load-symmetric builder
  with a fast path the artifact format cannot express.
- **The guard CHECK path is hot enough to bend normal typing hygiene: do not add
  `typing.cast` to code reachable from a `LAMBDA_GUARD`.** `typing.cast` is a real
  Python call, and the C++ `LAMBDA_GUARD` invokes these closures on EVERY guard
  evaluation. #192142 split the narrowing mechanism by reachability - `cast` only
  where the code runs at trace time or via `eval_fn`, a `pyrefly: ignore` comment
  in the two `metadata_checker` arms and `check_dtensor_spec`, which are on the
  check path. Relatedly, a value arriving at a lambda guard should be typed
  `object`, not `Any`: the C++ guard manager hands the closure whatever currently
  lives at the guarded source (which is why these closures start with `type(x)`),
  and `Any` disables checking in the body instead of forcing it to narrow.
- **Each of these guards has TWO evaluation arms and they can disagree.** The C++
  lambda is one; the `@register_guard_check_spec` `extract_*`/`check_*` pair used
  by serialized guards and by `invoke_subgraph` reuse-snapshot re-evaluation is the
  other. Fixing or breaking one arm says nothing about the other - #192142 had to
  type both to avoid an inconsistency, and the open #192608 is a correctness bug
  in the second arm alone. Always ask which arm a guard change covers.
- **"This attribute is ABSENT" is an assumption on a sourced value, and NOTHING GUARDS IT in `main`.**
  (NEW 2026-08-28; live on `origin/main` as of `76588348eb3` -
  `grep -c HASATTR` in both `variables/object_protocol.py` and `variables/functions.py` returns 0.) Dynamo
  resolves an attribute MISS at TRACE time and bakes the "missing" branch into the compiled code with no
  runtime check, so defining the attribute later silently reuses the stale branch and never recompiles:
  eager says `PRESENT`, compiled says `missing`, forever. Verified stale for a plain user function, an
  unbound method, a user-defined instance and a user-defined class. The PRESENT path was always guarded
  (it builds through `AttrSource`/`LazyVariableTracker`); only ABSENCE leaked.
  **There are TWO funnels and fixing one does not fix the other.** (a) `ObservedAttributeError` escaping
  `obj.tp_getattro_impl(tx, name)` inside `generic_getattr` (`variables/object_protocol.py:2582-2588` on
  main) is the shared choke point for the whole getattr protocol - one guard site covers functions,
  instances and classes. (b) `BaseUserFunctionVariable.call_obj_hasattr` (`variables/functions.py:612` on
  main) reflects on the REAL function object and SHORT-CIRCUITS past (a), so `hasattr(fn, x)` and
  `getattr(fn, x, default)` stay stale if you only fix (a). This is a hole left by the hasattr/getattr
  unification (#187226 "hasattr unified with generic_getattr"): the base VT rejoined the funnel, the
  function family's hand-written override never did. **General shape: after unifying a protocol onto one
  funnel, the remaining hand-written overrides are exactly where the next bug lives.**
  **SECOND LIVE INSTANCE, on the DELEGATION axis rather than the override axis (NEW 2026-09-03, reproduced).**
  `generic_getattr` asks the RECEIVER for
  `hasattr`, never the delegate (`obj.call_obj_hasattr(tx, name)`, `variables/object_protocol.py:2575` at the time),
  so **a VT that forwards `tp_getattro_impl` to another VT and stops there leaves `hasattr` /
  `getattr(x, n, default)` on the old path** - the two are one API with two entry points and must be
  delegated together. Worked case: `NumpyVariable` forwarded only `tp_getattro_impl` to
  `UserDefinedClassVariable`, so `hasattr` kept the base `VariableTracker.call_obj_hasattr`
  (`variables/base.py:2416-2421` at the time) instead of UDCV's short-circuit (`variables/user_defined.py:2218-2230`),
  which for `np._CopyMode.value` (an `enum.property` on the class) installed `NOT_PRESENT_IN_GENERIC_DICT`
  on `AttrSource(cls_source, "value")` (historical; nearest current NOT_PRESENT_IN_GENERIC_DICT site `variables/user_defined.py:3985-3997`, UNVERIFIED-now); guard BUILD then re-ran
  `enum.property.__get__(None, cls)` (`guards.py:2649` -> `:2532`) and the compile died with
  `InternalTorchDynamoError` where eager returns `(False, 'D')`. **Note the failure surfaced in the GUARD
  arm, not the trace arm** - a third instance of the "a guard on `AttrSource(x, name)` re-runs
  `type(x).name.__get__`" screening rule below, this time for a guard Dynamo installs on behalf of a
  hasattr MISS rather than one a builder installs deliberately.
  **[re-verified 11-14 at `e63b330cbcb`] The delegation hazard NARROWED with the #197322 reland.** `hasattr` is now
  `generic_hasattr_str` (`variables/object_protocol.py:2663`): it calls the receiver's `call_obj_hasattr` ONLY when the
  receiver's class overrides it (`:2674-2678`; the base default now raises `NotImplementedError`, `variables/base.py:2396-2403`),
  otherwise it runs `generic_getattr` on the receiver (`:2688`), which follows a forwarding `tp_getattro_impl`. So a VT that
  forwards only `tp_getattro_impl` now carries `hasattr` with it; the live form of the rule is **a VT that forwards
  `tp_getattro_impl` but keeps (or inherits) a `call_obj_hasattr` override still answers `hasattr` on the old path.**
  Defaulted `getattr` uses the same function (`:2625`).
  **Guarding the funnel centrally should be cheap**: the absent-attribute path is cold in real models
  (on nn.Transformer, `AdamW.step`, LSTM and resnet18 the central guard added no guards), so check the "HASATTR on a hot path" fear against guard counts (`options={"guard_filter_fn": ...}`)
  before letting it block a central guard.
- **`GuardBuilder.HASATTR` records REALITY at build time, not the VT's belief** - `val =
  hasattr(self.get(guard), attr)` (`torch/_dynamo/guards.py:2581` def, `:2589`). Three consequences that
  make a CENTRAL guard site safe: a VT whose trace-time answer is WRONG still produces a guard that passes
  on its creating frame (no same-frame assert, no recompile loop) - the worked case is
  `FunctoolsPartialVariable.call_obj_hasattr` (`variables/functions.py:4069` on main), whose comment
  "functools.partial uses slots, so attributes are constant" is **factually false** (partial has a
  `__dict__`, no `__slots__`, and accepts `p.x = 1`) and which answers from a synthetic
  `functools.partial(identity)` instead of the real object; the guard DEDUPES on
  `already_added_code_parts` (`guards.py:2596`); and a TRUE answer installs only a getattr manager (`guards.py:2603-2606`),
  i.e. guarding the present case is free. Corollary for reviewers: "the VT's answer might be wrong" is not
  an argument against installing HASATTR.
- **`install_guard` inside an `except` handler is a crash waiting to happen: `make_guard` RAISES on
  unguardable sources, and a sibling `except NotImplementedError:` arm does NOT catch it.** (NEW
  2026-08-28, reproduced.) `ConstantSource.make_guard`
  (`torch/_dynamo/source.py:1287-1288`) and `EphemeralSource.make_guard` (`:521-522`) raise
  `NotImplementedError`; `TempLocalSource` raises later, from `_name_template` (`:207-209`), when
  `install_guard` hashes the `Guard` (`Guard.__hash__` reads `self.name`, `torch/_guards.py:289-291`) -
  so the `try` must wrap `install_guard` too, not just `make_guard`. E.g. a bare
  `if obj.source is not None: install_guard(obj.source.make_guard(...))` in `generic_getattr`'s
  `except ObservedAttributeError` arm turns a legal `try: c.late_attr / except AttributeError` on an
  `@torch._dynamo.assume_constant_result` value into `InternalTorchDynamoError: NotImplementedError`.
  The in-tree idiom to copy is `VariableBuilder.install_guards` (`variables/builder.py:1233-1240`), which
  wraps the `make_guard` list comprehension in `try/except NotImplementedError: return None`. **Note the
  bare `if self.source: install_guard(...)` sites (**9** across `torch/_dynamo/variables/` on
  2026-08-30 by `grep -A2 'if self.source:' | grep install_guard`; examples: `variables/user_defined.py:2224`,
  `:2475`, `:4514`) carry the same latent exposure and survive only because their VT families never see a
  CONSTANT/EPHEMERAL source - do not read them as a licence to skip the try at a CENTRAL site.**
  **This is NOT hypothetical elsewhere either: `UserFunctionVariable.create_with_source` does a bare
  `install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))` (`variables/functions.py:665` on main,
  with two more copies at `:2918` and `:4124`), and `@torch._dynamo.assume_constant_result` returning a
  plain function reaches it TODAY and dies with `InternalTorchDynamoError: NotImplementedError` on
  unmodified `main`** (verified). So `assume_constant_result` + almost any attribute or closure
  guard is a live bug class, independent of the getattr work above.
  `SyntheticLocalSource` is a third, WORSE case: `make_guard` succeeds and the guard only dies at
  guard-BUILD eval, which is why `OutputGraph.synthetic_graph_input` DELETES the guards it just created
  (`output_graph.py:1353-1357`); a `try/except NotImplementedError` does not cover it. UNVERIFIED whether
  it is reachable from the getattr funnel - no repro was constructible.
- **A HASATTR guard on an object with a side-effecting `__getattr__` is inherently unsound, and the
  symptom is the same-frame assert, not a wrong answer.** The C++ `NO_HASATTR::check` re-runs
  `PyObject_HasAttr` on every evaluation, so a `__getattr__` that mutates state Dynamo ALSO guards
  invalidates its sibling guards and trips "Guard failed on the same frame it was created"
  (`torch/_dynamo/guards.py:6254`). Verified both directions: this already fires today on `main` for an
  explicit `hasattr(obj, x)`, and a central absent-attribute guard widens the TRIGGER to any
  plain `try: obj.x / except AttributeError`. **Accept it rather than mitigate it**, because
  the alternative (skip the guard when a user `__getattr__` ran) restores the silent stale answer for
  exactly the objects most likely to gain attributes - lazy loaders and config proxies. Loud beats silent.
- **The DELETE direction is still unguarded and fails HARDER than the add direction.** An attribute
  PRESENT at trace time and `del`eted later does not recompile cleanly: the compiled artifact raises a raw
  `AttributeError` that escapes PAST the user's own in-region `try/except AttributeError` (verified on both
  a function and a user-defined instance; an absent-attribute guard does not cover it). With the
  absent-attribute guard (#197322, `variables/object_protocol.py:3022-3032` at `93a9c06b318`), `hasattr`/`getattr`-with-default
  on a function are correct in both directions, but the plain value-read path is not. UNVERIFIED mechanism; suspected the
  `GetAttrGuardAccessor` propagating `getattr`'s exception instead of reporting a guard miss. Open work.
- **A CONSTANT GUARD OVER A FLOAT MUST COMPARE *BITWISE*, NOT WITH PYTHON `==`: `-0.0 == 0.0` IS TRUE AND
  THE GRAPH HAS THE SIGN BAKED IN.** (NEW 2026-09-03, off #192604, ezyang, `a61d5e97fad`,
  `torch/csrc/dynamo/guards.cpp` + `torch/_dynamo/guards.py` + the `.pyi`.) `EQUALS_MATCH` fell through to
  `PyObject_RichCompareBool`, so a frame specialized on the float input `0.0` (a `CONSTANT_MATCH` installed
  by `wrap_symfloat`) **passed its guard when later called with `-0.0` and reused the graph with `0.0`
  baked in** - wrong results for `copysign`, `atan2`, `1/x`, `torch.full`. `EQUALS_MATCH` now compares
  float/complex bit patterns after the existing type check. Two things make this durable beyond the one
  fix: **(a) Dynamo already knew.** `get_const_index` in `torch/_dynamo/bytecode_transformation.py` uses
  `is` rather than `==` for exactly this reason, with a `copysign` comment - **the same hazard was handled
  correctly in the bytecode layer and missed in the guard layer, so "we handle this elsewhere" is not
  evidence a value-identity hazard is handled here**; anijain2305's #195622 (OPEN) independently re-states
  the principle in a third place - bytecode constants are now indexed BY IDENTITY because "equal constants
  can have different semantics". **(b) A partial NaN check is a wrong NaN check.** `COMPLEX_IS_NAN` only
  asked "is any component NaN", so a guard built for `complex(5.0, nan)` passed for `complex(7.0, nan)` and
  reused a graph specialized on real part `5.0`; it now stores the guarded value and requires each
  component to be NaN in both or bitwise-equal. **Rule: a guard predicate that collapses a multi-component
  value to one boolean has silently stopped guarding the components it collapsed.** Plain NaN floats never
  reach `EQUALS_MATCH` (they take `FLOAT_IS_NAN`), which is why the float half needed no NaN arm.
- **A FAST PATH THAT CACHES A GUARD'S ANSWER IS A SECOND IMPLEMENTATION OF THAT GUARD AND MUST BE
  CHANGED IN LOCKSTEP; AND WHEN RELAXING A GUARD FOR PORTABILITY, SPLIT THE DECISION INTO A DERIVED
  HALF AND A RECORDED HALF BY ASKING WHICH HALF A RELOAD COULD RE-DERIVE WITHOUT READING THE SAVING
  RANK.** NEW 2026-09-24, off #196150 (aorenste, `6a7a303f7b7`, approved by bobrenjc93). Under
  `compile_on_one_rank` a `TENSOR_MATCH`'s device index carries no
  information, so it is guarded RELATIVELY ("the current accelerator") rather than exactly
  (`torch/_dynamo/guards.py:1182`, called at `:4394`). **Three parts, all reusable.**
  (a) **Derived vs recorded.** *Which* tensors qualify turns only on the device TYPE - the same answer
  on every rank - so it is re-derived at load without consulting the saving rank, whose device is
  exactly what a reload must not read. *Whether* the relaxation applies is RECORDED with the graph
  state, because it is not portable and **both directions are wrong**: a relaxed guard reloaded with
  the setting off rebuilds pinned and rejects the device it was saved to accept; a pinned one reloaded
  with it on rebuilds relaxed and accepts one it was saved to reject.
  (b) **The derived half only holds because the differing case is REFUSED** - an input on a
  non-current accelerator is now rejected in `wrap_to_fake_tensor_and_record`. The make_fx backends
  already refused such a graph, but **Dynamo builds tensor guards before any backend runs**, so an
  eager-backend compile reached the guard with a device only the tracing rank had. *"A later layer
  already checks this" is not a defence for a guard-BUILD-time assumption.*
  (c) **The recursive-dict-tag fast path had to be taught the same form**
  (`torch/csrc/dynamo/guards.cpp:3698-3730`: `make_tensor_check` + `coor_device_index_is_current`, mirroring
  `_guard_device_index_is_current` at `guards.py:1182`). It snapshots tensor metadata itself, and an unchanged
  tag answers WITHOUT
  running the `TENSOR_MATCH` leaf, so a pinned snapshot accepts a parameter the leaf would reject.
  This is the second instance of the shape (cf. the tag-safe-root disarm / second-`check` rule):
  **any cache of a guard's verdict is that guard, twice.** Its diagnosis hazard is that it appears
  only with `use_recursive_dict_tags_for_guards` on and only while the tag holds - **busting the tag
  makes the leaf run and reject correctly, so the bug self-heals under exactly the conditions a
  debugger creates.** Representation detail worth copying: the choice is ONE optional field (unset =
  "the current one"), not an index plus a flag, so the two cannot disagree. In `20-subsystems/guards.md`.

## VariableTrackers
- **A BUILTIN-CONTAINER VT CLASS IS NO LONGER A "PLAIN BUILTIN" TEST: `isinstance(vt, ListVariable)` NOW
  MATCHES USER SUBCLASSES TOO.** NEW 2026-09-30, off #193679 LANDING (`95dddcf5d63`, 09-29 23:53Z; stands at
  `0506d907c96`). Container subclasses are now multiple-inheritance VTs with the UDOV half first -
  `UserDefinedListVariable(UserDefinedObjectVariable, ListVariable)` and likewise for dict/OrderedDict/
  defaultdict/set/frozenset/deque/tuple (`torch/_dynamo/variables/user_defined.py:5269-5857`). So each of the
  ~100 `isinstance(x, {List,ConstDict,Set,Tuple,Deque}Variable)` sites in `torch/_dynamo` silently widened from
  "a builtin container" to "a builtin container OR any user subclass of it". The PR itself had to add
  `and not isinstance(ctx.var, UserDefinedObjectVariable)` to the `list_mutation`/`deque_mutation` replay
  matchers and a subclass exclusion to `const_dict_or_set_mutation` (`torch/_dynamo/side_effects.py`), or the
  higher-priority builtin handler would replay the contents and drop the instance `__dict__`. **Rules.** (a) When
  writing a fast path keyed on a builtin-container VT class, decide explicitly whether subclasses belong (a user
  `__eq__`/`__iter__`/`__getitem__` override lives on the UDOV half and must not be bypassed); exclude with
  `isinstance(vt, UserDefinedObjectVariable)`, or test `type(vt) is ListVariable` when only the exact builtin is
  meant. (b) Every NEW side-effect replay handler for a builtin container needs the same exclusion. (c) When
  reviewing any PR written against a pre-09-29 base that adds such a check, re-ask the question - its author could
  not have known. Companion to the "VT inheritance is a claim about CPython's type hierarchy" rule: the VT graph now mirrors
  CPython's `type.__mro__` for these subclasses, which is the point, and this is its price.
- **A PR THAT DELETES AN ATTRIBUTE IS RACING EVERY PR THAT ADDS A NEW READER OF IT, AND ITS OWN GREEN
  CI CANNOT SEE THE RACE.** NEW 2026-09-29, off #193679's SECOND revert. The reland (`d0e8a89086b`,
  09-29 01:35Z) was reverted `226f7c33604` 03:23Z by a human sheriff (`-c landrace`), not for its own
  code: #197454 (`list_reverseiterator`, landed `8a5b4a01df7` 09-28 13:47Z - **four minutes after
  #193679's first landing and 15 minutes before its first revert**) had added a brand-new
  `_base_vt` reader, `VariableBuilder.wrap_list_reverseiterator`
  (`torch/_dynamo/variables/builder.py:2634-2652` at `1c604453488`: `backing_vt._base_vt if
  isinstance(backing_vt, UserDefinedListVariable) else backing_vt`). The reland's CI ran on a base
  without that reader, so it was green; `main` got
  `test_list_reverseiterator_subclass` `AttributeError` plus pyrefly `missing-attribute`. **The fix
  was one line of deletion** (the new model makes `UserDefinedListVariable` a `ListVariable`, so it
  is its own `source_seq`) and the author folded it into #193679 itself; georgehong's separate
  forward-fix #198977 is now redundant. **Rules.** (a) A removal PR's surface GROWS while it is in
  flight - its unit of work is "every reader at merge time", not "every reader at approval time"; for
  a long-lived removal, re-grep the removed name against `origin/main` immediately before each merge
  attempt (`git grep -n '\._base_vt' origin/main -- torch/_dynamo`). (b) A new feature PR that reads
  an attribute under announced demolition (#193679 was open, approved, and had landed once the same
  hour) should route through a method the demolition will keep, not the attribute. (c) This is the
  **third** reverted attempt at `_base_vt` removal and the second revert in ~13 hours; its two reverts had
  **different** causes (09-28 a copy-paste storage bug caught by pyrefly; 09-29 a land race), so
  "reverted twice" is not evidence the design is wrong. Companion to the `TEST THAT PINS AN UNSUPPORTED
  CASE` landrace rule under Cross-cutting design patterns.
  **RESOLUTION 2026-09-30:** the third merge attempt (fix folded in) LANDED `95dddcf5d63` 09-29 23:53Z and was
  NOT reverted through `0506d907c96` (~16h). `_base_vt` has 0 occurrences in `torch/_dynamo`. Rule (a)'s re-grep
  is what the successful attempt effectively did.
  **SECOND INSTANCE 2026-10-01 (the race in the OTHER direction, via an IMPORT):** #197546 (saved_tensors ->
  `tp_getset`, landed `a521b8d2e8a` 09-30 18:29Z) was autoreverted `c24a7971e49` 19 min later by
  `lintrunner-pyrefly-all`: `unknown-name GetSet` in `misc.py`. #193679's landing had deleted `GetSet` from
  `misc.py`'s import list because the exception VTs, its only users, moved to `exception.py`. #197546 added a
  new user and relied on the import its (older) base still had. (d) **A PR that MOVES code out of a module also
  removes that module's now-unused imports, so it races every pending PR that newly uses one of those names.**
  Neither PR's CI can see this, and only `main`'s pyrefly/lint catches it. Before merging any PR whose base predates a
  code-move in a file it edits, rebase and run pyrefly (`lintrunner -m origin/main`); grepping for the moved
  classes will not reveal a dropped import.
- **A `tp_*_impl` BODY COPIED BETWEEN VT FAMILIES SILENTLY INHERITS THE SOURCE FAMILY'S STORAGE
  ATTRIBUTE, AND THE ONLY TREE-WIDE CHECKER OF THAT IS `pyrefly`, WHICH IS NOT A MERGE GATE.** NEW
  2026-09-28, off #193679 (guilhermeleobas, LANDED `a0f520c9921` 13:43Z, **AUTOREVERTED**
  `c7821fde030` 14:02Z). The reverting signal was `lintrunner-pyrefly-all / lint`, reporting
  `missing-attribute` on `UserDefinedDefaultDictVariable.tp_repr_impl`: the body was copy-pasted from
  the set/frozenset repr - it still cited CPython's `setobject.c#L517-L568` - and iterated
  `self.set_items`, which a **dict** VT does not have (`self.items` is a
  `dict[HashableTracker, VariableTracker]`). **This is a runtime bug, not a lint nit**: `repr()` of a
  non-empty `defaultdict` subclass inside a compiled region raises `AttributeError` while tracing, and
  even with the attribute the output would be set-style `{k1, k2}` rather than CPython's
  `defaultdict(factory, {k: v})`. **The structural reason it is not a one-off: the `tp_` migration's
  unit of work is a per-class, hand-copied slot body**, so every override is an independent
  opportunity to keep the source class's storage name. The SAME PR also shipped two opposite-polarity
  gate idioms for the same slot - Counter used `if self.inherits_base_slot("__repr__"): return
  super().tp_repr_impl(tx)`, defaultdict used `if self._maybe_get_baseclass_method("__repr__") not in
  self._base_methods: ...`. **RULES.** (1) When adding a `tp_*_impl`, name the class's own storage
  attribute explicitly and copy the *gate* from a sibling in the SAME family, not from the class whose
  formatting you are imitating. (2) A pyrefly `missing-attribute` on a VT is an `AttributeError`
  report - triage it as a bug. (3) `pyrefly` is not in the default `spin lint` set and delivers its
  verdict POST-MERGE, which makes it an **autorevert source rather than a merge gate**: run
  `lintrunner -m origin/main` locally before merging a wide VT-family PR. Related:
  inherited slot impls that drop a subclass's invariants, and "a shared `tp_methods` handler that re-enters `call_method`" below.
- **WHEN YOU FORWARD A REAL PYTHON EXCEPTION'S `.args` INTO VT-LAND, WRAP EVERY ELEMENT, NOT THE ONES
  YOU EXPECT.** NEW 2026-09-28, #198153 (shoaib2000857, LANDED `11dfdff450d`).
  `raise_observed_exception()` may be handed `args` taken straight off a real `Exception`, and it
  converted only **string** arguments through `SourcelessBuilder`. `UnicodeEncodeError.args` carries
  integer start/end offsets, so raw `int`s reached `ExceptionVariable` and Dynamo died formatting the
  observed exception with `AttributeError: 'int' object has no attribute 'debug_repr'`. Fix routes
  **all** args through `SourcelessBuilder.create`, which is already idempotent on existing
  `VariableTracker`s. General form: a container boundary between real Python objects and VTs must
  convert uniformly; a type-conditional conversion leaks whatever type the author did not enumerate
  (an enumerated gate decays by omission).
- **AN EXPLICIT "UNSUPPORTED" ENTRY CAN BE MASKING A BUG RATHER THAN AVOIDING ONE - DELETING THE ENTRY
  IS THE DIAGNOSTIC.** NEW 2026-09-28, #197830 (tsho, LANDED `346528339b7`). `contextlib.closing` sat
  on Dynamo's explicit unsupported-contextlib list in `variables/user_defined.py`. Removing it did not
  "just work": it exposed an unrelated, live closure-tracking defect - a locally defined class whose
  method mutates a captured list did not have that mutation reflected in the enclosing function,
  because the `allow_sourced_cells` path materialized constant-convertible closure contents without
  registering the generated cells against their existing contents VTs (`variables/functions.py`).
  Fixing the cell registration cleared three CPython 3.13 `ClosingTestCase` expected-failures. **Read
  a rejection list as a list of UNDIAGNOSED bugs, not a list of decisions**: each entry may be
  suppressing a defect in a shared path that other, non-rejected callers already reach.
- **A SHARED `tp_methods` HANDLER THAT RE-ENTERS `call_method` BINDS THE TWO TYPES' CPYTHON ARITIES
  TOGETHER, AND THE AUTO-DERIVED-ARITY FEATURE IS WHAT TURNS THAT COUPLING INTO A HARD ERROR.** NEW
  2026-09-26, off issue #198682 (jayzuccarelli) and jansel's fix #198716 (OPEN - TENTATIVE). Both
  `ListVariable` (`torch/_dynamo/variables/lists.py:1176`) and `DequeVariable` (`:1455`) map
  `"remove"` to the same handler, `Method(BaseListVariable.list_remove)` (`:674`). That handler finds
  the index and then dispatches `self.call_method(tx, "pop", [idx], {})`. Every `tp_methods` dispatch
  goes through `Method.__call__`, which derives arity flags from the CPython type's `PyMethodDef
  ml_flags` (`variables/base.py:371` `_flags_from_ml_flags`, `:380`
  `torch._C._dynamo.eval_frame.get_method_ml_flags`, `:404` `_derive_method_flags`) and **checks them
  before the handler runs**. `deque.pop` is `METH_NOARGS`, so `deque.remove(x)` raised `TypeError:
  deque.pop() takes no arguments (1 given)` on EVERY call, present element or not, and
  `DequeVariable.pop` never executed. **The coupling itself was the bug: CPython's own `list_remove`
  and `deque_remove` never call the Python-visible `pop`** (they use `list_ass_slice` and
  `deque_del_item`), so a shared handler that routes through the PUBLIC dispatch is unfaithful even
  when its algorithm is right. **THE IRONY IS THE DURABLE PART: "auto-derived arity from `ml_flags`"
  is one of the stated BENEFITS of the tp_ migration (#195165's rationale) - it is precisely that
  fidelity that makes cross-type handler reuse unsound, because the table now knows each type's real
  C-level signature and refuses the borrowed one.** RULE: a `tp_methods` handler shared by two
  `_cpython_type`s may not re-enter `call_method`; it must do the work directly, as CPython does.
  **SECOND LEAK FROM THE SAME SHARING, and it is the cheap detector**: `list.remove` also reused
  `index`'s not-found text, so `[1].remove(9)` raised `"9 is not in list"` where CPython raises
  `"list.remove(x): x not in list"` - **a borrowed error message is evidence that a handler is
  borrowed, and it is visible without running anything.**
  **SEVERITY GRADIENT, worth quoting whenever a tracing-time `TypeError` is dismissed as "just a graph
  break":** `fullgraph=True` and strict export get a hard `Unsupported: Observed exception`; default
  mode graph-breaks on every call; and **inside `try/except Exception`, `fullgraph=True` TAKES THE
  EXCEPT BRANCH AND RETURNS A WRONG RESULT WITH NO ERROR.** A tracing-time exception that Dynamo
  models as an *observed* exception becomes user-visible control flow, so the same defect is a crash,
  a slowdown, or a silent wrong answer depending only on whether the caller wrapped it.
  **PROVENANCE:** this
  regressed in **#189429** (the list-family `tp_methods` migration, landed 08-11), survived ~6 weeks,
  and was found by a contributor working the #195901 parity rows - not by CI, which has no
  `deque.remove` test. Triage-to-PR was ~15h (issue 09-25 21:12Z, #198716 09-26 12:00Z).
- **`SetVariable` HAS NO SUBCLASSES ANY MORE: THE #193580 "FROZENSET IS A SIBLING, NOT A SUBCLASS" SPLIT
  GENERALIZED TO THE WHOLE SET FAMILY.** NEW 2026-09-22, verified at
  `5d8cd496f84`. `OrderedSetVariable` (`torch/_dynamo/variables/sets.py:913`), `FrozensetVariable`
  (`sets.py:1177`) and `DictKeySetVariable` (`sets.py:1318`) ALL now derive from `BaseSetVariable`
  (`sets.py:83`); only `SetVariable` (`sets.py:585`) does, and nothing derives from it. **Consequence, and
  it is the reason the split exists: the 9 MUTATOR methods `SetVariable` declares in `tp_methods` are NOT
  inherited by the immutable and derived members of the family**, so under the #189429 MRO rule (a
  `call_method` above the base `tp_methods` dispatcher shadows a subclass's table) there is no longer a
  path by which a mutator leaks onto a frozenset. `OrderedSetClassVariable`
  (`sets.py:853`) is a plain `VariableTracker` and not part of the family at all.
- **THE C-DESCRIPTOR VTs NOW SHARE A REAL BASE, `DescriptorVariable`, AND `PropertyVariable`
  DELIBERATELY DOES NOT.** NEW 2026-09-22. `DescriptorVariable`
  (`torch/_dynamo/variables/descriptors.py:118` [11-01: moved from `functions.py` by #202268], #194107, mirroring CPython's `PyDescrObject`) is the base
  for `MemberDescriptorVariable` (`:1037`) and `GetSetDescriptorVariable` (`:1157`), and it is where the
  `tp_descr_get_impl` / `tp_descr_set_impl` protocol (#194108, #194410) lives. `PropertyVariable`
  (`:1316`) is still a plain `VariableTracker` even though #194642 modelled `property` inside it - **so
  "is it descriptor-shaped?" and "is it a `DescriptorVariable`?" are still different questions**, and a
  change made to the descriptor base does not reach `property`.
- **DYNAMO RAISES `ObservedTypeError` FOR `TypeError` ITSELF BUT NOT FOR ITS SUBCLASSES, SO EVERY POLYFILL
  OF A C FUNCTION THAT USES `PyErr_ExceptionMatches` IS INFIDEL AT THE SUBCLASS.** NEW 2026-09-19, off
  #196901 (`8c12b70490a`, KarhouTam, approved by guilhermeleobas; `Fixes parts of #195901`). Stated in the
  PR, recorded in a code comment, and **deliberately left unfixed** ("it can be revisited if it shows up in
  practice"). Concretely: `PyObject_LengthHint` falls back to `default` when `__len__` or `__length_hint__`
  raises a `TypeError` *or any subclass*; Dynamo's rewritten `call_length_hint` propagates the subclass
  instead. **Audit rule: any Dynamo reimplementation of a CPython C function whose control flow reads
  `PyErr_ExceptionMatches(X)` diverges on subclasses of X.** Three more rules from the same PR, each a
  general shape:
  - **CPython validates arguments it may never use.** `length_hint(obj, default)` `__index__`-converts and
    `ssize_t`-range-checks `default` **at entry**, even when the hint succeeds and `default` is discarded;
    Dynamo omitted the check because it looks dead, and accepted `length_hint(obj, "abc")`.
  - **An iterator VT's `items` is a SNAPSHOT taken while tracing** when the iterator was built in
    uncompiled code, so `BaseListIteratorVariable.__length_hint__` (`max(len(items) - index, 0)`, 0 once
    exhausted) does not see later mutation of the source. Accepted deliberately - `length_hint` is
    documented as an estimate - but the snapshot property is general to iterator VTs.
  - **A C builtin's pure-Python fallback reaches a DIFFERENT Dynamo surface than the builtin.**
    `Lib/operator.py::length_hint` resolves `type(obj).__length_hint__` and calls it **unbound**, which
    Dynamo could not trace for builtin iterator types until `UserDefinedClassVariable.call_method` learned
    that descriptor. Covering `operator.foo` does not cover `Lib/operator.py`'s `foo`.
- **NEW 2026-09-19 (from #197189, `24dfd93a30d`, KarhouTam): `CellVariable.tp_richcompare_impl` compares
  cells BY CONTENTS, and an EMPTY cell orders before anything else.** Ported exactly from CPython's
  `cell_richcompare`: a non-cell operand yields `NotImplemented`; when either `ob_ref` is NULL the result
  is `Py_RETURN_RICHCOMPARE(b == NULL, a == NULL, op)`. Small, but it is the pattern the `tp_` wave should
  follow - the PR body is the CPython C source and nothing else.
- **WHEN A VT MODELS A MUTABLE OBJECT BY CLONING IT, THE CLONE IS AUTHORITATIVE ONLY FOR THE PATHS THAT
  WERE TAUGHT ABOUT IT - EVERY OTHER PATH READS THE LIVE OBJECT AND DISAGREES SILENTLY.** NEW 2026-09-18,
  off #197221 (aperson30, `c8e4ab54e06`, approved by williamwen42; `Fixes #197101`). UNVERIFIED against
  `path:line` - read off the PR body. Module-level `random.seed()`/`shuffle()`/`sample()` are traced by
  wrapping the live module-global `random.Random` singleton in a `RandomVariable` that mutates its **own
  private clone** (`self.random`). Module-level scalar draws (`random.random`, `randint`, `randrange`,
  `uniform`) go through an entirely separate path - `call_random_fn` in
  `torch/_dynamo/variables/user_defined.py` - which reads the live singleton **directly via `fn.__self__`**
  and never consults the tracked clone. So `random.seed(0)` followed by `random.random()` in one traced
  function drew from whatever state the live object happened to be in when tracing began. Fix: before
  falling back to the live object, `call_random_fn` asks `tx.output.side_effects` whether a
  `RandomVariable` was already built for this exact object in this trace, and if so routes through its
  `call_method`. **THE DIAGNOSTIC HALF IS THE DURABLE PART: only the FIRST (compiling) call was wrong.**
  Every later call is correct, because by then the `seed()` mutation's side-effect replay bytecode has
  already run - so **a divergence that exists only on the compiling call is invisible to any test that
  warms the compile up first**, and the regression test deliberately does not warm up. Same shape as
  #196897's two-dicts-about-one-global (Package/precompile) landing in the same window, in a subsystem
  with no serialization in it. STILL OPEN on the same seam: #197085 (`random.shuffle`/`random.sample`
  return the same permutation every call because the compiled region never advances the RNG).
  **UPDATE 2026-10-02 - LANDED #196921 (`fab114fd9b8`) fixes the SOURCED-object half of this by removing
  the clone from the draw path.** A sourced `random.Random` that is not yet modified in this trace no
  longer draws from a trace-time snapshot. `RandomVariable._call_random` (`torch/_dynamo/variables/misc.py:2888`)
  records a `RandomCallOnSource(source, method_name)` (`variables/user_defined.py:2282`), and
  `__gen_rand_values` receives the live objects as positional args, codegen'd from their sources
  (`output_graph.py:360-369`, `:2429-2439`). The draw therefore happens on the runtime object, and there is no write-back
  unless side effects already mark it modified. **Verified 2026-10-05 @ `0d1d6015afd`:** the
  state-reading ops do NOT graph-break, although the PR body says they do. `getstate` returns the trace-time shadow
  state (`misc.py:2822-2828`). `shuffle` and `sample` permute and select with the trace-time clone and call
  `side_effects.mutation(self)` (`misc.py:2840-2886`), which schedules a write-back of trace-time state. The draw
  path's comment admits this: "unseeded state operations retain their existing limitations" (`misc.py:2891-2894`).
  `test_unspec.py:585-592` marks those live-state cases `expectedFailure`. So a draw followed by `shuffle`/`sample` can
  REWIND the runtime RNG on cache hits. **The landed code violates the RULE below for these three ops.**
  **RULE (generalizes):** a sourced mutable object guarded only by `TYPE_MATCH` must not be modeled by a
  trace-time snapshot of its state. Either guard the state, replay the operation on the live object at
  runtime, or graph-break. A snapshot under a type-only guard is a stale value on every cache hit (#196437).
  The seeded/locally-constructed path keeps the snapshot because its state IS known at trace time.
- **A RE-RAISED EXCEPTION HELD BY A LOCAL/CELL OF THE RAISING FRAME FORMS A CYCLE THAT PINS THE WHOLE
  LIVE STACK UNTIL GC.** NEW 2026-10-02, LANDED #197567 (`bc31d275c09`, aorenste). `exception_handler`
  (`torch/_dynamo/symbolic_convert.py:3080`) re-raised its `raised_exception` arg while a nested closure
  held it in a cell: exception -> `__traceback__` -> frame -> cell -> exception. The traceback spans every
  frame below Dynamo, user frames included, so their locals were pinned until the next cyclic GC (visible as a
  refcount-only-cleanup test failing with gc disabled, #190499). Fix: try/finally + `del raised_exception`
  (`:3149`), pass the exception to the helper as a PARAMETER (a cell would survive the `del`), and raise helper
  exceptions inline rather than binding them to locals first. **Rejected alternatives worth remembering:**
  clearing the traceback where the graph break is swallowed in convert_frame discards frames that are wanted for
  graph-break reporting, and moving the body into a helper just moves the cycle onto the helper's frame. **Review
  rule:** in tracer code that re-raises, never keep the exception in a closure cell or a named local that
  outlives the raise. CPython's implicit `del` of `except ... as e` exists for exactly this reason.
- **A SOURCELESS VT BUILT "BECAUSE ONLY WE WILL READ IT" IS USER-REACHABLE THROUGH ANY MEMBER THE
  WRAPPING VT EXPOSES; `__self__` IS THE STANDING EXAMPLE.** NEW 2026-09-18, off #196865 (aperson30,
  `070deee8c8b`, approved by jansel; `Fixes #196864`). UNVERIFIED against `path:line`.
  `method_setattr_standard` raised a hard `AssertionError` on a `STORE_ATTR` to a user-defined object
  carrying no `AttributeMutation` mutation_type - **under `fullgraph=True` AND `fullgraph=False`, so
  there was no eager fallback either.** It is reachable because #195413's sourceless
  `_DecoratorContextManager` receiver has `SourcelessBuilder.create` build a fresh sourceless
  `UserDefinedObjectVariable` for a bound `clone` method's `__self__`, intended to be read symbolically
  and never inlined - but `UserMethodVariable` exposes `__self__` as a readable member, so user code
  pulls the receiver back out and mutates it (`bound = torch.no_grad().clone; bound.__self__.foo = 1`).
  Converted to a graph break with `graph_break_hints.SUPPORTABLE`. **RULE: audit what a wrapper hands
  BACK, not only what you intended to construct - and an internal-only invariant enforced by `assert`
  rather than by `unimplemented()` turns a reachable case into a crash with no eager fallback.**
- **A SUBCLASS RELATION DYNAMO INVENTS WHERE CPYTHON HAS A SIBLING RELATION TURNS EVERY `isinstance`
  CHECK IN THE TREE INTO A LATENT BUG.** NEW 2026-09-17, off #193593 (Yash Gurjar, `0899f1f4192`).
  **CORROBORATED AND EXTENDED 2026-09-18 by two more members of the same #192874 umbrella, landing one
  hour apart with opposite outcomes, which together pin what the rule COSTS to apply.** #196167
  (yashb98, `075742a095e`) split `OrderedSetVariable` off `SetVariable` - `torch.utils._ordered_set.OrderedSet`
  is a pure-Python `collections.abc.MutableSet` and `issubclass(OrderedSet, set)` is **False**. The
  inherited behaviour lost the type's DEFINING property: reconstruction and `repr` iterated the unordered
  key set instead of the ordered backing dict, so an `OrderedSet` lost insertion order crossing the
  compile boundary, and passing one in failed outright (`AssertionError: Expected dict, got OrderedSet`
  while building guards). The author **enumerated and renamed every `isinstance` consumer of the old
  base** (the set-mutation replay handler in `side_effects.py`, `_unpack_fast_types` in `utils.py`, three
  checks in `builtin.py`, two in `higher_order_ops.py`, the `list.extend` fast path in `lists.py`,
  `vt_identity_compare` in `object_protocol.py`) and it landed. #196239 (DebojitNath, `9303c4ac3a7`) made
  the same correct split for `WrapperUserMethodVariable`/`WrapperUserFunctionVariable`, **skipped the
  equivalent sweep for two of three constructor call sites**, and was autoreverted 22 minutes later by
  `pytorch-auto-revert` on a post-merge `pyrefly-all` failure - one of the missed sites was in
  `variables/nn_module.py`, **a file not in the PR's changed-file list at all**, so only a whole-tree
  post-merge pass could see it. **So the sweep is not a tidiness step, it IS the change; and the
  PR-scoped type-check structurally cannot verify it, because the callers you broke are in files you did
  not touch.** BC note to propagate for #196167: `isinstance(x, SetVariable)` no longer matches an
  OrderedSet tracker - `BaseSetVariable` is the check that matches all four set-family trackers.
  In CPython `method` is NOT a subclass of `function`: `PyMethodObject` COMPOSES the callable it binds
  (`im_func` + `im_self`) rather than extending it. Dynamo modelled `UserMethodVariable` as a SUBCLASS
  of `UserFunctionVariable`, so **every `isinstance(vt, UserFunctionVariable)` check silently matched
  bound methods, and such code then reads `vt.fn`, which on a method VT is the UNBOUND function.**
  `torch._dynamo.nonstrict_trace` on a bound method took exactly that path and dropped the `self`
  binding, so the compiled call bound the first real argument to `self` - `TypeError: Counter.m()
  missing 1 required positional argument: 'x'` under the default `fullgraph=False`, and
  `Unsupported: Unsupported output type for nonstrict_trace-ed function` under `fullgraph=True` (the
  graph break becomes a hard error before the mis-bound call runs, so the SAME root cause presents as
  two unrelated-looking failures). `UserMethodVariable` now inherits `BaseUserFunctionVariable`
  directly, delegates `get_function`/`get_code`/`get_globals`/`has_self`/`bind_args` to `im_func`,
  forwards attribute lookups the way `method_getattro` forwards to `__func__`, and calls `im_func` with
  `im_self` prepended, mirroring `method_call`. **Review rule: when adding or reshaping a VT, check the
  CPython type graph, not the convenient Python one - and when auditing an existing VT, grep for
  `isinstance(..., <its base>)` to find who has been silently matching it.** Same family as leobas's
  #192874 (Set-family inheritance diverging from CPython) and the #189429 `call_method`-shadows-
  `tp_methods` MRO rule. UNVERIFIED `path:line`.
- **THE #195165 DEFERRAL LIST IS PER-METHOD, NOT PER-CLASS.** NEW 2026-09-17, off #195189
  (PrabinDevkota, `be6ba58d96c`). leobas's graded issue lists `SymNodeVariable` under "Do not work on
  those", on the stated ground that a `tp_methods` entry is a CLASS-level declaration and so cannot
  express a method set that depends on the tracker's RUNTIME VALUE TYPE. The migration landed anyway,
  by splitting the difference: the six value-type-INDEPENDENT names (`as_integer_ratio`, `bit_length`,
  `conjugate`, `has_hint`, `hex`, `is_integer`) become `Method` handlers sharing one FX proxy, `__int__`
  routes through the existing `nb_int_impl` (**named `int_` so it does not shadow Python's `__int__`**),
  arithmetic dunders stay on number slots, and `call_method` KEEPS a generic FX-proxy fallback so
  unlisted names still dispatch. It does not close the umbrella. **So the boundary rule from 08-30
  stands but its unit was wrong: a class is deferred only for the methods whose set depends on the
  value type, and the rest can migrate under it.** Consequence for reviewing the wave: a PR touching a
  "deferred" class is not automatically out of scope - check whether the specific NAMES it moves are
  value-type-dependent.
- **`hash_impl` IS THE ONE SLOT HANDLER THAT DOES NOT RETURN A `VariableTracker`, AND THE SLOTDEF HANDLER-NAME
  COLUMN IS NOT UNIFORMLY `tp_*_impl`.** NEW 2026-09-05, off #195762 (guilhermeleobas, `c5109675cd1`).
  `__hash__` could not be a plain `TPSLOT` because `hash_impl` (renamed `tp_hash_impl` by #202613, 11-04) returns `tuple[int, bool]`
  (`torch/_dynamo/variables/base.py:2074`), the bool meaning "this is not a real hash value". It therefore
  gets its own wrapper `_wrap_hashfunc` (`base.py:642-659`), which arity-checks by hand (no args, no kwargs)
  and then routes: a real hash to `ConstantVariable.create(h)`, a fake one to
  **`FakeIdVariable(h, kind=FakeValueKind.HASH)`**. Two things to carry: (a) **when adding a slot whose impl
  does not return a VT, add a wrapper - do not force the value through `_wrap_unaryfunc`**; and (b) the
  `_SLOTDEFS` entry spelled the handler `"hash_impl"`, not `tp_hash_impl`. **[11-05] Superseded for hash:**
  #202613 (`609ff974545`) renamed it to `tp_hash_impl` with no alias (`variables/base.py:1258-1264`, `:2074`), so an
  out-of-tree VT that overrides `hash_impl` is no longer called. `__call__` still maps to `call_function`
  (`base.py:1265`), so the handler column is still not uniformly `tp_*_impl`: read `_SLOT_NAME_MAP`. Topically adjacent: #195901 lists `hash()` on a custom object asserting "Cannot
  construct ConstantVariable" among Dynamo's own internal crashes, and the `FakeIdVariable` arm is the shape
  that avoids it - UNVERIFIED whether this closes that item (the PR predates the issue and does not cite it).
- **`ConstDictVariable.as_python_constant()` REBUILDS THE CONTAINER, SO IT IS NOT A WAY BACK TO THE REAL
  OBJECT.** (NEW 2026-09-04, TENTATIVE.) Any consumer that calls it to
  recover a "real" dict gets a freshly materialized copy - same items, and an EMPTY instance `__dict__`.
  For a dict SUBCLASS carrying instance attributes (the common case: `nn.Module.state_dict()` returns an
  `OrderedDict` with `_metadata`) the attributes are silently gone, and a `hasattr(state_dict,
  "_metadata")` in traced code answers `False` where eager answers `True`. To read instance attributes,
  read them off the LIVE object (`lookup_instance_dict`), gate on a guard actually being installable, and
  DECLINE otherwise. Corollary: reading `__dict__` off a dict subclass must graph-break
  rather than constant-fold - the folded answer was `0` where eager gives the real length, i.e. correct
  only on empty instance dicts. **Under `export(strict=True)` there is no graph-break fallback, so
  "decline" becomes a hard error there** - price that before choosing decline in export-reachable code.
- **A VT THAT MODELS AN ALIAS NEEDS A DUPE GUARD, AND `_reuse_tracked_variable` WILL SILENTLY GIVE YOU
  NEITHER.** (NEW 2026-09-04, TENTATIVE.) `VariableBuilder._reuse_tracked_variable`
  reuses an already-tracked tracker **with no guard at all** whenever `make_dupe_guard` declines - and it
  declines whenever the two sources disagree on locality (`torch/_dynamo/guards.py`, the standing
  `TODO(voz)`). So a VT written as a VIEW onto another object's storage encodes an aliasing assumption
  that nothing re-checks at runtime, and replays its stores onto the wrong object. **A build-time gate
  cannot fix this: the aliasing wrap can happen AFTER the view is constructed.** The general remedy is: do
  not model the view; decline. **The reusable argument for declining: measure it - if always-decline scores
  identically to the full view machinery on the correctness tests, the mechanism carries no weight.** A graph break is not a wrong
  answer; an unguarded alias is.
- **A DEFERRED ATTRIBUTE ACCESS IS MATERIALIZED WHERE THE VALUE IS RECONSTRUCTED, WHICH AFTER A GRAPH BREAK
  IS NO LONGER INSIDE THE `try` THAT GUARDED IT.** (NEW 2026-09-01,
  TENTATIVE.) `SkipFunctionVariable` inherits the default `python_type` (which raises), so attribute
  access on it never reached `object_generic_getattr` - where the other function VTs resolve the attribute
  and raise a **catchable** `AttributeError` - and fell through to a deferred `GetAttrVariable` instead. The
  user-visible failure is an `AttributeError` escaping a `try/except AttributeError` the user wrote: eager
  returns the handler's value, compiled raises. The shape is not exotic - it comes straight from
  `inspect._signature_from_callable`, which probes `obj.__signature__` inside exactly that handler, and 66 of
  the 77 `@compatibility`-marked objects in `test_fx.py -k test_function_back_compat` hit it. **Three rules:**
  1. **Deferring an attribute lookup silently relocates its exceptions**, so a VT may only defer when the
     access cannot raise, or the graph cannot break between the access and its handler. Neither holds in
     general.
  2. **Probe with `inspect.getattr_static`, not `hasattr`.** A raw `hasattr` EXECUTES a wrapped object's
     `__getattr__` during tracing, and a `__getattr__` raising anything other than `AttributeError` then
     becomes an `InternalTorchDynamoError` instead of the exception eager raises.
  3. **ABSENCE is a compile-time answer baked into the trace and therefore needs a `HASATTR` guard.** Without
     one, adding the attribute later reuses the "missing" branch and the compiled result silently diverges.
     Note the same gap **still exists on the `UserFunctionVariable` path** and is knowingly unfixed.
  4. **A DISCARDED value is never reconstructed, so the access does not merely MOVE - it VANISHES.** (NEW
     2026-09-02.) Rule 1 understates the damage: if
     the deferred `GetAttrVariable` is popped (`obj.attr` as a bare statement -> `POP_TOP`) or assigned to a
     local that `livevars_analysis` prunes, nothing reconstructs it and the attribute is **never read at
     all**. For a pure getter that is a legal optimization; for a getter with OBSERVABLE SIDE EFFECTS it is
     a silent behavior change with no error and no graph break. Worked case: `Node._saved_*` getsets, whose
     `__get__` triggers non-reentrant-checkpoint recomputation hooks -
     `test/test_autograd.py::TestAutograd::test_access_saved_tensor_twice_without_recomputation_works`
     counted **1 recomputation instead of 2** under `PYTORCH_TEST_WITH_DYNAMO=1`. So the screening question
     for any deferral is not only "can this raise" but **"does this getter do anything"**.
  NOT nested-graph-break-specific: the repro fails with `nested_graph_breaks=False`. NGB only widens symbolic
  coverage enough to reach it - the general shape of NGB fallout, cf. #191664.
- **`_UnhandledDescriptorError` means "caller, FALL BACK", never "graph break" - and the difference is
  invisible at the raise site.** (NEW 2026-09-02, from the fix to the bullet above.) Its own definition says
  so (`variables/object_protocol.py:2462-2463`, and the step-7 raise at `:2526-2528` is commented "Attribute
  not found -- signal to caller to fall back"). The actual chain is: raise -> `VariableTracker
  .tp_getattro_impl` catches it (`variables/base.py:2314`), falls through to `const_getattr`, and raises
  plain `NotImplementedError` (`:1996`) -> `generic_getattr` converts THAT into a deferred `GetAttrVariable`
  (`variables/object_protocol.py:2641-2643`). So raising it to mean "this must not execute at trace time"
  gets you deferral, i.e. exactly the elision in rule 4 above. **For "must not run at trace time" the only
  correct signal is `unimplemented(...)`** - `exc.Unsupported` is not a `NotImplementedError`, so it escapes
  `generic_getattr` untouched and reaches whichever `break_graph_if_unsupported`-wrapped opcode is running.
  Two extra traps found with it: on the DIRECT-descriptor-call path
  (`type(o).__dict__["x"].__get__(o)`) nothing catches `_UnhandledDescriptorError` at all and it surfaces as
  `InternalTorchDynamoError`; and the bug is INVISIBLE once the `GetAttrVariable` fallback is removed, because
  the `NotImplementedError` then becomes a real graph break - so a mid-stack commit can carry this defect
  while its own descendants look green.
- **A SOURCE-BACKED GUARD ON AN ATTRIBUTE RE-RUNS ITS GETTER ON EVERY GUARD EVALUATION, so guarding an
  attribute whose getter has side effects multiplies the side effect by the guard-check count.** (NEW
  2026-09-02; the instance is PRE-EXISTING on `main`.) `VariableBuilder`'s `FunctionCtx` branch reads `actual_saved_tensors = value.saved_tensors`
  (`variables/builder.py:1764`) and then installs `SEQUENCE_LENGTH` on `AttrSource(source,
  "saved_tensors")` (`:1764-1767`). `THPFunction.saved_tensors`/`saved_variables`
  (`torch/csrc/autograd/python_function.cpp:2262-2271`) both call `unpack_saved_variables`, i.e. they fire
  non-reentrant-checkpoint unpack hooks - so a checkpointed region recomputes once per guard check, **far
  more often than eager's 2**. This is the same underlying rule as the two bullets above ("a getter that DOES something
  must not be run by the compiler") but at the GUARD arm rather than the trace arm, and it is strictly
  worse: trace-time execution costs one extra call, a guard costs one per check, forever.
  **Screening rule: before installing any guard on `AttrSource(x, name)`, ask what `type(x).name.__get__`
  does.** Note the two arms need separate fixes - graph-breaking the trace-time read of
  `Node._saved_*` does nothing for a guard installed at a different site on a different attribute name
  (`saved_tensors`, which never reaches `GetSetDescriptorVariable` at all). Open defect, no owner.
- Every value on the symbolic stack/locals is a `VariableTracker`; `push`
  enforces it (symbolic_convert.py:2344; `push_many` :2375).
- VTs are immutable-by-convention: produce changed copies via `clone(**kwargs)`,
  never in-place field writes (the source-keyed `variable_tracker_cache` relies
  on this) (`clone` base.py:1885). **NOTE the cache does NOT live on the VT base** - it is
  `OutputGraph.variable_tracker_cache` (`output_graph.py:886`, cleared at :3939), read/written by the builder
  at `variables/builder.py:1126,1158` and consulted by `lazy.py:167`. `mutation_type is None` == mutation
  forbidden (`is_immutable` base.py:2899-2901, `is_mutable` :2895).
- source/mutation pairing is construction-checked, and it raises `AssertionError` rather than asserting:
  `*MutationNew` requires `source is None` (base.py:3486-3489); `*MutationExisting` requires a non-None
  source (base.py:3501-3504), with a type check on the mutation_type itself in between (:3491-3497).
- **NEVER assign `source` onto a VT you did not just construct - some VTs are INTERNED, and a `source` is
  frame-local, so the write poisons every later compile IN THE PROCESS.** (NEW 2026-08-28, off #194749,
  bobrenjc93, `5fe0e06c463`, approved by aorenste.) `ConstantVariable.create(None)` with no kwargs is a
  CACHE, not a constructor: it returns `CONSTANT_VARIABLE_NONE`, one object allocated at import and handed
  to every caller in the process. A `source` says how to rebuild the value in bytecode **from the frame
  currently being compiled** (`LOAD_FAST x; LOAD_ATTR grad`) and is meaningful only inside that frame.
  `TensorVariable.getattro_impl` labelled the results of `.grad` / `requires_grad` with an `AttrSource` by
  ASSIGNMENT; on the singleton that stamps this frame's name onto an object every later compile also
  receives, and the next unrelated function to touch a `None` gets a tracker claiming it can be rebuilt as
  `x.grad`, tries it, and dies in `create_load` with "<name> missing" **in code with no connection to the
  culprit**. This is the general rule at the top of this section ("produce changed copies via `clone`")
  with a sharper reason and a live failure: the danger is not just cache staleness, it is CROSS-FRAME,
  CROSS-COMPILE contamination, and the symptom appears arbitrarily far from the cause.
  **The fix's shape is the second half of the invariant: you cannot blanket-clone either.** Cloning
  unconditionally breaks `.data`, whose tracker IS freshly created, because `VariableTracker.__init__`
  rejects a source on a `ValueMutationNew`/`AttributeMutationNew` tracker (the construction check three
  bullets up). So the clone must be scoped to exactly the interned arm - here the constants branch already
  restricted to `grad`/`requires_grad`. **Test-writing consequence:** this class of bug cannot be caught by
  a single-compile test; the regression test compiles one function that poisons the singleton and then an
  UNRELATED second function, which is the only shape that reproduces it. Detected because a precompile
  training capture pins `trace_autograd_ops` and seeds a zero `.grad` before re-capturing (32 tests in
  `test/test_precompile.py` fail without the fix) - i.e. **precompile is now an effective detector for
  latent core-Dynamo defects.**
  **[10-31] Same bug class, second field (source LOCATION, not `source`):** #199827 (williamwen42, `e2e4cd0d1ca`)
  found source-location attribution mutating the interned `None`/bool VTs in place, so the first compile's
  filename/line leaked into later ones. Now `ConstantVariable.with_source_location` returns a fresh VT for the four
  singletons (`None`/`True`/`False`/`NotImplemented`, `variables/constant.py:619-627`); the base version still
  assigns in place and returns `self` (`variables/base.py:2857-2859`), so callers must always rebind the result. Generalized:
  ANY per-frame attribute (source, location, mutation metadata) written to a VT must go through a copy-returning
  API, never through assignment.
- `VariableTracker.build` returns a lazy VT by default; callers must `.realize()`
  for the concrete subclass (`build` base.py:2904, `realize` :2861; lazy.py `realize` :180).
  `isinstance(vt, X)` may realize a lazy VT (metaclass `__instancecheck__`, base.py:1786) - use
  `is_realized()`/`peek_type()`/`peek_value()` to inspect without over-guarding
  (base.py `is_realized` :2899; lazy.py:205,208,215; `realize_all` lazy.py:272).
- Every VT subclass must list its non-VT scalar fields in `_nonvar_fields`, or
  `visit`/`realize_all` will recurse into them (`_nonvar_fields` base.py:1871, read in the walk at :1871;
  `visit` base.py:1892, `cache` param :1896). **`visit` is an explicit WORKLIST, not recursion** (so deeply
  chained structures such as the buffer `itertools.tee` builds over a long iterable cannot overflow the Python
  stack), and children are pushed in REVERSE so they pop in original order - the pre-order DFS the recursive
  version produced, which callers depend on for graph-output ordering (base.py:1906-1912,1962).
- **An unbound C descriptor's owner is its `__objclass__`, never the class it was looked up through.**
  `WrapperDescriptorVariable`/`MethodDescriptorVariable` resolve the owner via
  `UserDefinedClassVariable._descriptor_defining_class_vt` (variables/user_defined.py:866, used at both
  descriptor construction sites). Inheritance alone makes owner != lookup-class (`Foo(int).__neg__.__objclass__ is int`); the
  failure becomes user-visible when a C descriptor is ALIASED into another class whose metaclass defines the
  same dunder, which then wins dispatch. (#190797, landed 2026-08-06.)
- **Owner selection and receiver validation are SEPARATE invariants for an unbound C descriptor; never
  replace `Base.method(obj, ...)` with `obj.method(...)`.** CPython's `descr_check` requires `type(obj)` to
  be a subtype of `descriptor.__objclass__`; Dynamo models that in `_check_descriptor_obj_type`
  (`torch/_dynamo/variables/descriptors.py:83-103`, moved by #202268), and both descriptor VTs run it before dispatching
  through the defining owner (`descriptors.py:201-224`, `:406-431`). A generic name-only forwarding path
  bypasses that check: on `main` at `488a6ebcbf0`, both builtin type getattro implementations return a
  `GetAttrVariable` (`variables/builtin.py:482-505`, `:3018-3037` at that SHA; on `c3e43ddc99e` the first path now returns
  `MethodDescriptorVariable` for builtin-type method descriptors, `builtin.py:538-546` from #199881, while the second path
  `:3121-3140` still falls back), whose call forwards only the receiver and
  name (`variables/misc.py:2072-2078`). Reproduced silent wrong answers include
  `set.copy(frozenset({1})) -> frozenset({1})`, `tuple.__len__([1]) -> 1`, and
  `tuple.__add__([1], [2]) -> [1, 2]`; eager raises `TypeError` for all three. This same failure shape was
  caught independently in #193679 and #195727. **Rule: keep the raw descriptor identity through the call
  and use its descriptor VT; if a direct fast path is unavoidable, validate the first argument against
  `__objclass__` before any receiver dispatch. Test both a wrong receiver that has the SAME method name and
  an explicit base call on a valid subclass that overrides that name.**
- **A sourceless VT breaks every identity the user program can observe through the object** - not only
  reconstruction across a resume boundary (a fresh object, so weakrefs/`id`/membership go wrong) but also
  repeated READS, because with no source there is nothing to key the VT cache on, so each read yields a
  distinct VT with its own copy of the contents and mutations through one are invisible to the next.
  Instances: #191388 (`RemovableHandle` on an empty hook dict, `remove()` silently no-ops) and #151251 /
  #192272 (a class built by `__build_class__` in-region loses `Holder.items.append(1)`; eager 1, compiled 0).
  Screening question is "what identity is observable through this object", NOT "does this need a graph break".
- **A method that is not a C-level slot belongs in the per-class `tp_methods` table, not `_SLOTDEFS`**
  (`__length_hint__` is the worked case, #189435). A `tp_methods` handler returning `None` DECLINES and falls
  through to `super().call_method`, which is how a cross-cutting precondition survives deleting its
  `call_method` wrapper; the table is inherited and spreadable across a VT family.
- **NAMING (verified 2026-08-09 on `2942118cd98`): there is NO `tp_slots` attribute in `torch/_dynamo`.**
  `grep -rn tp_slots torch/_dynamo/` returns zero hits in product code; the dunder-slot mechanism is
  `_SLOTDEFS`/`SlotDef`/`Py{Number,Sequence,Mapping}Methods` in `variables/base.py:1252,1205,1060/1098/1109`
  (verified 2026-08-12 on `58886e9b679`). "tp_slots"
  throughout this KB and in PR titles is WORKSTREAM SHORTHAND, not an identifier - do not go looking for the
  attribute, and do not write it as a `path:line` claim.
- **The tp_ tables replace NAMED, STATICALLY-KNOWN dispatch only; a residual `call_method` is not necessarily
  unfinished migration.** A family of names sharing ONE body keyed at runtime is what the table cannot
  express: `RandomVariable` keeps a slim `call_method` for `_supported_fn_names`
  (random/randint/randrange/uniform) after #189434 migrated everything else. When auditing "is this VT
  migrated", ask what the remaining `call_method` HOLDS, not whether one exists.
- **`return None` to decline is load-bearing on the attribute tables too, and lets a `tp_getset` entry be a
  pure side-effect hook.** `OptimizerVariable._get_param_groups` (variables/optimizer.py:165-173, #189434)
  runs `mark_static_address` over every param plus `_set_capturable(tx)`, then returns `None` so the generic
  protocol still produces the value. A handler returning a VT OWNS the answer; one returning `None` only
  observes - returning a wrong-but-non-None VT from a hook meant to observe is a silent capability change,
  not a crash.
- **"This attribute is unsupported" IS a declarative table row in `main` - but NOT via the `unsupported_attr`
  factory, and the difference is the whole point.** The pattern is real and live: `TracebackVariable` declares
  `tp_members = {"tb_lasti": Member(_get_tb_lasti, readonly_setter)}`
  (`variables/exception.py:221`), where `_get_tb_lasti` (`variables/exception.py:200-206`) raises `unimplemented` with
  `gb_type="traceback.tb_lasti not supported"` and `graph_break_hints.SUPPORTABLE`. So the VT keeps a
  per-attribute NEGATIVE answer as a table row and needs no `tp_getattro_impl` for it. **What is NOT used is
  the generic `unsupported_attr(name)` factory** (was `variables/base.py:430`, added by #189434): it had
  exactly zero users, and that was DELIBERATE, not a regression. #193587 restored #189434's `misc.py`
  batch but pointedly declined to route `tb_lasti` back through it, because `unsupported_attr` emits
  `gb_type="Unsupported attribute"` with **`DYNAMO_BUG`** hints - i.e. it tells the user to file a bug for an
  attribute Dynamo knows it cannot support - and it also orphaned graph-break registry entry GB9625.
  **Durable rule: a declarative "unsupported" row must carry the hint class that matches WHY it is
  unsupported. `SUPPORTABLE` ("this could be implemented") and `DYNAMO_BUG` ("this should not have
  happened") are not interchangeable, and a generic factory cannot choose between them - which is why the
  named-handler form won.**
  **UPDATED 2026-09-21: `unsupported_attr` NO LONGER EXISTS AT ALL.**
  `grep -rn unsupported_attr torch/_dynamo/` returns **ZERO** lines (it returned exactly one from
  2026-08-11 to 2026-09-04), so the factory described above is history. **It was deleted by #193983 (`3d229e7b78f`, "Model
  readonly members by making `setter` a required arg in `Member`"), and the mechanism is the durable
  part: the dead factory produced a getter-ONLY `Member`, which becomes unspellable the moment `setter`
  is a required field.** So a month-old zero-user grep that nobody acted on was collected as a
  side-effect of a type change that made the dead shape illegal. **Rule: making a field REQUIRED is a
  dead-code collector - it converts "nobody calls this" (a fact you must notice) into "this does not
  compile" (a fact the checker notices).** Same design move as #193983's headline effect, applied
  inward. Current shape: `Member` (`variables/base.py:451`) and `GetSet` (`:439`) both declare
  `getter: Getter` / `setter: Setter` with no default, and read-only is spelled explicitly with
  `readonly_setter` (`:466`, returns `NoReturn`). **This also closes, for members and getsets, the gap
  reported by the CLOSED-unmerged #193629** ("writes to declared-but-setterless
  attributes still fall through to the instance dict"): there is no setterless declaration any more.
- **A per-TYPE dispatch cache is a type leak unless built not to be one.** The tp_ tables are keyed by VT
  type and memoized with `@functools.cache`, which holds a STRONG reference to its key - so the faster the
  dispatch tables get, the more types they pin alive. **Status 2026-08-26: #191541 landed, was
  autoreverted on a +17.0%/+18.6% compile-time regression, and was CLOSED 2026-08-16 with no reland - so the
  leak is an ABANDONED known defect in `main`, not work in progress.** Verified at 610343e5aca: there are
  **three** unbounded type-keyed memos: `_flags_from_ml_flags` (`variables/base.py:370`), `_tp_type`
  (`variables/base.py:1173`) and **`_compute_slotdefs` (`variables/base.py:1745`)**, plus the
  bounded `_get_cached_slots` (`variables/object_protocol.py:176`, `@lru_cache(maxsize=256)`). All are keyed
  on a `type` object, so every locally-defined class traced in the process is retained for its lifetime.
  **The leak cannot be fixed by deleting the memo - that IS the +17% regression** - so any fix must re-key,
  and the suggested (never landed) route is to key on the derived slot MASKS rather than the type. Note the
  general shape when adding any type-keyed memo, and note that this one grew by a third entry while nobody
  owned it.
- **A deferred/proxy VT's `python_type()` is LOAD-BEARING, and guessing is worse than raising
  `NotImplementedError`.** A wrong answer silently corrupts `isinstance`, the `is` fast path (the
  `left.python_type() is not right.python_type()` check in `vt_identity_compare`) and every MRO-based
  attribute lookup, because `lookup_type_attr` walks `python_type()`. A raise only graph-breaks.
  `CallMethodVariable` (`torch/_dynamo/variables/misc.py:1673`) guesses `types.MethodType` whenever the
  receiver is not a python constant, so `isinstance(x.add, types.MethodType)` is True compiled / False eager
  - a bound tensor method is `builtin_function_or_method`. **[Verified 2026-09-02 by reading the function
  body: at `torch/_dynamo/variables/misc.py:1698-1702`, `python_type()` tries
  `type(self.as_python_constant())` and, on `AsPythonConstantNotImplementedError`/`AttributeError`,
  RETURNS `types.MethodType`. It does NOT raise, and there is no `py_type=` parameter on this VT. So only
  the constant-foldable arm was fixed; the guess survives on exactly the path the bullet describes, and the
  divergence should be assumed LIVE. UNVERIFIED by execution - the code
  fact is verified, the user-visible consequence is inferred from it.]** `GetAttrVariable` carried
  an explicit `py_type=` argument for exactly this reason and every conversion site dropped it. Fix shape:
  restore `py_type=` wherever the constructing site knows the type, and let
  `python_type()` raise otherwise. Two corollaries for any proxy VT: read `__name__` off
  `as_python_constant()` rather than synthesizing it from the attribute name (`len.__class__.__name__` is
  `'builtin_function_or_method'`, not `'__class__'`), and a `repr` that embeds an address
  (`<built-in method add of Tensor object at 0x...>`) must GRAPH-BREAK - an address-free approximation is a
  wrong answer that no user can detect.
  **[2026-10-25] LANDED CODE NOW DELIBERATELY BREAKS THIS RULE for the default repr.** Since #200001
  (relanded 10-22, `8b2c8d711a9`, standing), the base `VariableTracker.tp_repr_impl` ports `object_repr` but
  prints the fixed `REPR_ADDRESS_PLACEHOLDER = "0x..."` (`variables/base.py:50`, `:2991`). `tp_str_impl` delegates
  to it (`:3029`), and so does `UserDefinedObjectVariable` when the class defines no `__repr__`
  (`variables/user_defined.py:2554`). So compiled `repr(obj)` of a plain object yields `<mod.Cls object at 0x...>`,
  where eager prints the real address, with no graph break. The stated reason is that the address is runtime-only
  for traced-in objects, and baking a sourced object's address would need an ID_MATCH guard per instance. Treat
  this as a known, accepted divergence, not a bug to "fix" silently. Two open questions: whether it should
  graph-break when the string escapes (returned, logged, used as a dict key), and whether any VT still relies on the
  old fold-the-real-repr path.
  **Model the FULL `meth_getsets`/`meth_members` set on `BoundBuiltinMethodVariable` (5 getsets + the
  `__module__` member), not just `__name__` (main has the five getsets via #199880 but no `__module__` row,
  variables.md). Two rows are
  load-bearing beyond "more coverage": `__qualname__` must be derived from the RECEIVER
  (`L([]).append.__qualname__` is `'L.append'`, not the descriptor's `'list.append'`), and `__self__`
  returns the receiver VT ITSELF, which fixes a pre-existing identity lie (`x.append.__self__ is x` was
  False compiled / True eager).** Note the receiver-derived row calls `self.obj.python_type()` when the
  receiver is not a python constant, i.e. this invariant's own footgun is now on that path. See
  20-subsystems/variables.md.
  **2026-08-28 delta (verified): the FIRST thing that
  breaks when a VT stops answering `python_type()` is not `isinstance` - it is `is` against a SENTINEL, and
  polyfills are full of those.** `main`'s `operator.index` polyfill (#192942) is
  `nb_index = getattr(a, "__index__", _not_present)` then `if nb_index is _not_present:`
  (`torch/_dynamo/polyfills/operator.py:284-286`). If a generic dispatch site hands back a deferred
  bound-method VT with no `py_type` and that VT's `python_type()` raises, `vt_identity_compare`'s hoisted
  `left.python_type() is not right.python_type()` check (`variables/object_protocol.py:172`) cannot fire
  and the comparison falls to the known-vs-unknown arm. (On main the `_is_method_type` arm,
  `object_protocol.py:2844-2847` at `93a9c06b318`, returns `CallMethodVariable`, whose `python_type()`
  falls back to `types.MethodType`, so this does not fire today.) That arm answering "undetermined"
  (rather than the older, unsound "definitely False") is correct in general, so the sentinel test becomes
  a hard `Failed to trace builtin operator
  is_` under `fullgraph=True`, surfacing three frames deep inside the polyfill with no mention of the VT
  that caused it (`test/dynamo/test_repros.py::test_issue114171`; passes on unpatched `main`).
  **The fix is to remove the unknown, not to re-tighten the identity arm**: derive the BOUND type from the
  descriptor kind at the dispatch site - `FunctionType`->`MethodType`,
  `MethodDescriptorType`->`BuiltinMethodType`, `WrapperDescriptorType`->`MethodWrapperType`, and `None`
  (still unknown) for a pybind11 instancemethod. Durable rule: **a `py_type=` omission at a GENERIC
  dispatch site is a different risk class from one at a hand-written site** - the hand-written site
  affects one attribute, the generic one silently un-types every deferred method in the process, and the
  symptom is a sentinel comparison rather than a type query. Audit `is`-against-sentinel before
  `isinstance` whenever `python_type()` starts raising.
- nn.Module specialization is a builder-time decision: dynamic/FSDP/DDP ->
  `UnspecializedNNModuleVariable` (guarded graph input); otherwise
  `register_attr_or_module` -> `NNModuleVariable` (structure baked as constants)
  (variables/builder.py:3020 `wrap_module`, reached from the `isinstance(value, torch.nn.Module)` arm of
  `_wrap` at :1380; `register_attr_or_module` def on OutputGraph output_graph.py:1886;
  nn_module.py:271,1301). Module dynamism is
  governed by `GenerationTracker`/`is_dynamic_nn_module` (mutation_guard.py:110).
- **The declarative `tp_methods` table is a CLASS-LEVEL declaration, so it cannot express a method
  whose EXISTENCE depends on the tracker's runtime VALUE.** Lookup is
  `VariableTracker._lookup_tp_table`, which walks `type(self).__mro__` and reads each class's
  `__dict__` (`torch/_dynamo/variables/base.py:1833-1851`; wrapper `lookup_tp_method` :1856-1857;
  table declared :1816-1822), consulted by the base `VariableTracker.call_method` (:2651-2658) - the
  VALUE is never an input to resolution. Consequence: declaring `join`/`format` on `ConstantVariable`
  advertises them for a `ConstantVariable(list)` too, which is why `ConstantVariable`,
  `UserDefinedObjectVariable`, `UserDefinedClassVariable`, `SymNodeVariable` and `TensorVariable` are
  explicitly DEFERRED from the migration (#195165). **This is the general form of the #189434 stopping
  rule** (`RandomVariable` kept a slim `call_method` for `_supported_fn_names`): the table replaces
  *named, statically known* methods, and what it cannot express is a method set that is
  VALUE-DEPENDENT, not merely a shared body keyed by name. _(The rule is a property of the LANDED
  lookup code cited above; it was written down by the mechanism's author reviewing the open #195184,
  which is where the phrasing comes from.)_
- **A subclass must NOT re-dispatch `lookup_tp_method` from its own `call_method` - the base
  `VariableTracker.call_method` already does it** (`base.py:2621-2628`). Doing both is double
  dispatch, and it was the recurring newcomer error in the #195165 migration wave. This is the MIRROR
  IMAGE of the #189429 MRO rule recorded above: there a base `call_method` SHADOWS a subclass table,
  here a subclass DUPLICATES what the base already provides. Both follow from the same fact -
  `call_method` sits above the table dispatcher, so exactly one level should consult it.
- **`PyObject_GenericGetAttr` must not contain the `__getattr__` step - `__getattr__` belongs to the
  LAYER ABOVE it (`_Py_slot_tp_getattr_hook`), and a `skip_getattr_fallback`-style boolean parameter on
  GenericGetAttr is the visible signature of that misplacement.** (NEW 2026-08-31; the fix is not in `main`.)
  CPython's layering is: `tp_getattro` = `_Py_slot_tp_getattr_hook`, which calls `__getattribute__`
  (custom or `PyObject_GenericGetAttr`) and, ONLY on `AttributeError`, calls `__getattr__` once.
  **The misplacement is not stylistic - it makes one bug unavoidable.** With the fallback inside
  GenericGetAttr, the hook layer can only reach `__getattr__` by RE-RUNNING GenericGetAttr after a custom
  `__getattribute__` raises, and that second walk resurrects exactly the attributes the user's
  `__getattribute__` raised in order to hide: for a class with `y = "class-attr-value"`, a
  `__getattribute__` that raises on `y`, and a `__getattr__` returning `"getattr-value"`, eager gives
  `getattr-value` and Dynamo gave `class-attr-value`. The correct shape has no re-walk and no flag -
  `object_generic_getattr` ends at step 7, and `UserDefinedObjectVariable.tp_getattro_impl` is the hook:
  no `__getattr__` on the type -> a single `tp_getattribute_impl` call whose exception propagates
  untouched; otherwise `tp_getattribute_impl`, then on `ObservedAttributeError` exactly one
  `call_getattr_fallback`, then `AttributeError` carrying `kwargs={"name": ..., "obj": self}`.
  **Two consequences worth carrying.** (1) `call_getattr_fallback` then becomes reachable only from
  `VariableTracker.tp_getattr_impl`, i.e. an EXPLICIT `obj.__getattr__(...)` - so any VT that overrode it
  to customise the step-7 message (e.g. `BaseUserFunctionVariable`, `variables/functions.py`) silently
  stops affecting ordinary `obj.attr`, and the message becomes GenericGetAttr's own. Check for such
  overrides before moving a step out of a shared protocol function. (2) Generalizing past getattr:
  **a boolean parameter that switches a protocol function between "the real protocol" and "the real
  protocol minus one step" is almost always a layering error, and the step it removes names the layer
  that should have owned it.**
- **`name in self.tp_methods` is NOT the same test as `self.lookup_tp_method(name) is not None`, and only
  the second one is MRO-composed.** `_lookup_tp_table` walks `type(self).__mro__` and reads each class's
  own `__dict__`, so a subclass table *adds* to what it inherits
  (`torch/_dynamo/variables/base.py:1833-1851`, contract stated at :1810-1816). A plain attribute read
  `self.tp_methods` resolves to the FIRST class in the MRO that defines it, i.e. **only the most-derived
  declaration** - the inherited entries are invisible to it. A partially-migrated VT that keeps its own
  `call_method` must gate the delegation to the base, and the gate is written with the non-composed form
  at all three sites in the tree today: `torch/_dynamo/variables/misc.py:1232`
  (`AutogradFunctionVariable`, added by #195180), `torch/_dynamo/variables/streams.py:882`
  (`EventVariable`), and `torch/_dynamo/variables/nn_module.py:1273` (`NNModuleVariable`, spelled `not
  in`). **All three are correct only by accident**: each of those classes derives directly from
  `VariableTracker`, whose `tp_methods` is the empty base declaration at `base.py:1816`, so the composed table and
  the derived table happen to be equal. The moment this idiom is copied to a VT with a populated base
  table - which is exactly where the #195165 wave is heading (the list/dict/set families) - inherited
  entries silently miss the gate and fall through to the subclass's fallback, which for
  `AutogradFunctionVariable` ends at `self._unsupported_method(name)`. **Rule: gate on
  `lookup_tp_method`, never on `in self.tp_methods`.**
- **A partially-migrated VT that keeps `call_method` MUST delegate to the base explicitly, as its FIRST
  branch - this is the required shape, not an anti-pattern.** It looks like the double dispatch
  guilhermeleobas rejected on #195193 ("the `VariableTracker` base class is the one responsible for
  calling a tp method"), and it is the opposite: the rejected form calls `lookup_tp_method` from the
  subclass, this one calls `super().call_method(...)` and lets the base dispatch. It is *forced* by the
  MRO-shadowing rule from #189429 - the subclass's `call_method` sits above the base's declarative
  dispatcher (`torch/_dynamo/variables/base.py:2602-2619`), so without an explicit hand-off the new
  `tp_methods` table is dead code. #195180 landed the canonical instance with the reason in a comment
  (`torch/_dynamo/variables/misc.py:1230-1233`): `apply` is a C method and `backward` is a
  `@staticmethod`, so the fallback's `inspect.getattr_static` arm would otherwise have resolved
  `backward` as an ordinary staticmethod and bypassed `call_backward` entirely. So the delegation is a
  CORRECTNESS requirement, not a tidiness one. Approved by guilhermeleobas, so treat it as sanctioned.
- **A `tp_methods` migration is not graph-break-registry-neutral.** Moving a graph break out of a shared
  `call_method` if-chain into a per-method `Method` handler changes the interpolated `context` string from
  `f"call_method {self} {name}"` to `f"call_method {self} <literal>"`, which is a NEW entry under the same
  `GB` id in `torch/_dynamo/graph_break_registry.json`. #195179 landed exactly this (+18 registry lines for
  `mark_dirty` under GB2019 and `save_for_backward` under GB0138), and hameerabbasi's independently written
  #195712 produced a **byte-identical** registry delta before withdrawing - two implementations converging
  is good evidence the transformation is mechanical. **Review rule for the rest of the wave: a migration PR
  touching a VT that graph-breaks inside `call_method` and NOT touching `graph_break_registry.json` has
  either lost a graph break or left the registry stale.**
- **`METH_FASTCALL` splits the arity contract in two, so exactly ONE of a migrated method's two hand-rolled
  checks may be deleted.** `_flags_from_ml_flags` maps `_METH_FASTCALL` onto `MethodFlags.VARARGS`
  (`torch/_dynamo/variables/base.py:386-387`), and `_check_method_arity` rejects kwargs for anything without
  `KEYWORDS` but imposes **no positional cap** for `VARARGS` (:343-362). So for a FASTCALL method with a real
  positional cap, the kwargs check is correctly deleted and the extra-positional check must be kept.
  #195167 does exactly that for `ContextVar.get` (`torch/_dynamo/variables/misc.py:2583-2589`).
  **The two CPython messages also differ in shape, so the retained check cannot reuse `qualname`** -
  verified against CPython 3.12: `cv.get(a=1)` -> `"ContextVar.get() takes no keyword arguments"`
  (class-qualified, and `_check_method_arity`'s `f"{qualname}() takes no keyword arguments"` reproduces it
  byte-for-byte), but `cv.get(1,2)` -> `"get expected at most 1 argument, got 2"` (**no class prefix, and a
  different template**), and `cv.set()` -> `"ContextVar.set() takes exactly one argument (0 given)"` (which
  the `METH_O` arm reproduces byte-for-byte). This is the migration's real payoff and its real trap in one
  place: the ml_flags-derivable messages become exact for free, and the one case the table cannot express is
  where a divergence can hide.
- **Dynamo's VT inheritance is a claim about CPython's TYPE hierarchy, and where CPython has no is-a
  relationship, neither may Dynamo - de-inheriting then forces the shared state to be DUPLICATED, not
  dropped.** `_deque_reverse_iterator` is not a subclass of `_deque_iterator`
  (`issubclass(type(reversed(deque())), type(iter(deque())))` is `False`) even though `dir()` on both is
  identical, yet Dynamo had `DequeReverseIteratorVariable(DequeIteratorVariable)`, so **every
  `isinstance(x, DequeIteratorVariable)` check in the tree also matched reverse iterators.** #194348
  reparents it onto the existing `BaseListIteratorVariable` so the two are siblings, with no new base class
  - the same shape as #193261 (deque forward) and #193717 (tuple). **The instructive half is what the split
  costs:** the deque mutation snapshot (`source_deque` / `saved_state`) cannot be inherited any more, or the
  reverse iterator would still type-check as a deque iterator, so it is COPIED onto
  `DequeReverseIteratorVariable` to keep `RuntimeError: deque mutated during iteration` working
  (`torch/_dynamo/variables/lists.py`). Splitting also has a fan-out of explicit-listing sites that a
  subclass relationship had been silently covering: `GET_YIELD_FROM_ITER`
  (`torch/_dynamo/symbolic_convert.py`) and `_unpack_fast_types` (`torch/_dynamo/utils.py`) each had to name
  the new class. **Rule: before reparenting a VT, grep for `isinstance` on the OLD base - each hit is a
  behaviour you are about to change - and for every piece of state the base carried, decide copy-or-drop
  explicitly.** Third deque-family divergence from this same corpus after #195010 (half-overridden slot
  pair) and #195029 (left/right asymmetry).
- **AN ENTRY IN A *BASE* VT's DECLARATIVE `tp_` TABLE IS A WHOLE-SUBTREE COMMITMENT, IN BOTH DIRECTIONS:
  NO SUBCLASS CAN DROP IT, AND IT OUTRANKS ANY NON-TABLE SPECIALIZATION A SUBCLASS ALREADY HAD FOR THAT
  NAME.** (NEW 2026-09-03. Two independent bugs, from OPPOSITE directions, surfaced in the same window.)
  `_lookup_tp_table` walks `type(self).__mro__` and merges each class's own `__dict__` entry
  (`torch/_dynamo/variables/base.py:1833-1851`), so the merge is **additive only** - #193649's body states
  it outright: *"`tp_methods` merges additively along the MRO (a subclass table can add entries but never
  drop one)."*
  - **Direction 1, the base table is TOO BROAD -> a subclass gains methods the real Python type does not
    have.** `DictKeySetVariable(SetVariable)` inherited all 16 of `set`'s named methods, so under
    `fullgraph=True` `k.union({3})` RETURNED `{1,2,3}` where eager raises
    `AttributeError: 'dict_keys' object has no attribute 'union'` (same for `intersection`, `difference`,
    `symmetric_difference`, `copy`, `discard`); eight more leaked `AssertionError: mutation_type is None
    ... in check_allowed_side_effect` or `InternalTorchDynamoError` instead of `AttributeError`.
    **The remedy is the reusable part, and CPython does the same thing:** shrink the base to the true
    shared surface (`BaseSetVariable.tp_methods` 8 entries -> 1, `isdisjoint`, matching
    `collections.abc.Set`, `torch/_dynamo/variables/sets.py:580-582`) and RE-REGISTER the rest on each
    leaf that really has them as `Method(BaseSetVariable.union)` etc. (`sets.py:83-90`, `:1067-1073`) -
    implementation stays shared, *registration* is per-class, exactly as CPython keeps `set_methods` and
    `frozenset_methods` as separate tables over one C body. #193649 (jayzuccarelli, `bdcd7676f59`), part
    of #192874.
  - **Direction 2, the base entry is TOO GENERIC -> a subclass silently LOSES a specialization it had in
    a non-table code path.** #191540 moved `__class__` onto the base `tp_getset`
    (`torch/_dynamo/variables/base.py:1822-1829`), whose getter is
    `AttrSource(self.source, "__class__") if self.source else None`. That table entry now wins over the
    `if name == "__class__"` branch in `UserDefinedObjectVariable.generic_getattr`
    (`torch/_dynamo/variables/user_defined.py:4052`), which had a `self.cls_source` FALLBACK for a
    sourceless instance. So a dataclass built during tracing lost its class provenance and
    `dataclasses.replace(f, ...)` - which is literally `obj.__class__(**changes)` - became
    "Dynamo does not know how to trace the function `<class 'Foo'>`" under `fullgraph=True`
    (#195838, kshitij12345, bisected to the 2026-08-19/08-20 nightly boundary; fix in flight as leobas's
    #195856, OPEN/TENTATIVE, which restores the fallback by overriding the getset on
    `UserDefinedObjectVariable`).
  - **Review rule:** a PR that adds or widens a `tp_` entry on a BASE VT must enumerate the subclasses and
    answer two questions for each - does the real Python type expose this name, and did that subclass
    already handle this name somewhere other than a table? Same family as #189429's MRO shadowing
    (`call_method` above the base dispatcher) and the `in self.tp_methods` non-composed-gate rule from
    #195180, all three being "the bug is in what the MRO does that the diff does not show".
- **`Method`'s AUTOMATIC ARITY DERIVATION NEEDS A REAL CPython C METHOD; A PYTHON ABC HAS NO `ml_flags`, SO
  ITS HAND-ROLLED ARITY CHECKS MUST BE KEPT.** (NEW 2026-09-03, off #195171, PrabinDevkota, `e62d18e6052`,
  approved by guilhermeleobas.) `FuncTorchInterpreter` is a Python ABC, so `Method` cannot derive
  `METH_NOARGS` for `lower()` and its existing no-arg checks stay. Read together with
  "`METH_FASTCALL` splits the arity contract" (#195167) this gives the full decision table for a migration:
  **C method + flags that fully describe the signature -> delete the hand-rolled check (and get CPython's
  message byte-for-byte free); C method + `METH_FASTCALL` -> delete only the kwargs check, keep the
  positional cap; Python-level type -> keep everything.** A wave PR that deletes an arity check without
  saying which of the three cases it is in has not been reviewed.
- **THE `tp_methods` TABLE *COUNT* IS BLIND TO A RE-PARTITION OF ENTRIES ACROSS THE MRO - WHICH IS THE ONLY
  DIMENSION THAT MATTERS FOR CORRECTNESS.** (NEW 2026-09-03.)
  #193649 moved seven entries off `BaseSetVariable` onto `SetVariable` and `FrozensetVariable`, changed the
  inheritance of `DictKeySetVariable`, and fixed a `fullgraph` wrong-answer - and the table count did not
  move at all (37 -> 37, verified at `bdcd7676f59`), because no table was created or deleted. The counts
  measure MIGRATION PROGRESS and nothing else; do not read a flat count as "nothing happened in the `tp_`
  layer".
- **A `tp_getset` getter for a WRITABLE attribute must read the live object's value, never re-derive it from an
  immutable proxy** (NEW 2026-10-16; #201123, FIXED 10-28 by #201518 `3ce5d608fbe`). On a function, `__name__`,
  `__qualname__`,
  `__doc__` and `__module__` are writable and `functools.wraps` rewrites them. But the `__name__` getset builds from
  `get_name()` = `code.co_name` (via `getset_load_or_build`, variables/base.py:555, which
  only consults pending in-trace mutations). So a pre-existing rename was invisible, and compiled code silently read
  the wrong string. [11-07] Now `UserFunctionVariable.tp_getset["__name__"]` reads the live `vt.fn.__name__`
  (`torch/_dynamo/variables/functions.py:920-922`; own slots since #202277). `NestedUserFunctionVariable` (`:2468`) and
  `FunctionWrapperVariable` (`:3544`) still derive from `get_name()`. It regressed in #193983 when the getattr fallbacks were replaced by `tp_getset` entries. **Review
  rule for `tp_` migrations:** for each attribute, ask "can user code have written this before the trace?". If yes,
  the getter must read the real object (sourced) or the attribute dict, not a derived value.
- **A VT that gains a `tp_repr_impl` must also cover `tp_str` whenever its Python type's `__str__` differs from its
  `__repr__`** (NEW 2026-10-20; #200001, landed 10-19 and autoreverted the same day; relanded 10-22 as
  `8b2c8d711a9` with `TorchInGraphFunctionVariable.tp_str_impl` added, `variables/torch.py:709`; standing). #200001 made the base
  `tp_str_impl` mirror CPython's `object_str`, i.e. return `tp_repr_impl`. Before it, the base graph-broke and
  `BuiltinVariable` constant-folded the real `str(value)`, which was correct by accident. `TorchInGraphFunctionVariable`
  gained a `tp_repr_impl` but no `tp_str_impl`, so `str(torch.ops.aten.add.Tensor)` silently returned the repr
  (`<OpOverload(op='aten.add', overload='Tensor')>`, not `aten.add.Tensor`). It surfaced only through
  `NodeSource(target=str(node.target))` in `test_fx_traceback.py` under `dynamo_wrapped`. The failure is a silent
  wrong value, not a graph break. Review rule: a base default that delegates to another slot is a policy for
  every subclass (same family as "a capability DEFAULT is a policy for every subclass you have not met"). When a
  PR replaces a graph-breaking default with a delegating one, list every VT whose wrapped type overrides the
  target slot (`OpOverload`, `OpOverloadPacket` `torch/_ops.py`) and check each one against eager.

## Graph breaks
- **A JUMP DECISION MUST COME FROM A PYTHON BOOL (CONSTANT OR AN EVALUATED/GUARDED SymBool), NEVER FROM A VT's OWN
  TRUTHINESS.** NEW 2026-10-28; FIXED 10-30 by hameerabbasi #202375 (`6cb80293dea`). `generic_is_true` RETURNS A
  VariableTracker (`variables/object_protocol.py:450`). `generic_jump`'s non-tensor fallback passed it straight to
  `truth_fn`. A VT object is always truthy, so the branch was fixed whatever the runtime value: a `range` with symbolic
  bounds, `mappingproxy`, `dict.keys()`, also via `operator.truth`. The fallback now unwraps it the same way as the UDO
  arm: `SymNodeVariable.evaluate_expr()` (installs the guard) or `as_python_constant()` (`symbolic_convert.py:1032-1041`).
  The same unwrap fixed `not` on a UDO with a symbolic `__len__` (#202376, test-only on top of #202374's `call_not_`
  rewrite). The bug predated the #190790 rename. RULE: any helper named
  like a CPython predicate but returning a VT must be unwrapped. A bare `if vt:` / `truth_fn(vt)` is a silent-wrong-branch
  bug; grep for it whenever an object-protocol helper's return type changes.
- **A GRAPH BREAK CAUSED BY STATE THAT THE EAGER FALLBACK THEN CHANGES IS NEVER RETRIED: THE BROKEN COMPILE HAS NO GUARD ON
  THAT STATE.** NEW 2026-10-30; fix proposed in #203876 (OPEN). The first read of a
  `functools.cached_property` inside an activation-checkpointed region writes `obj.__dict__`. The HOP rejects that write
  and the frame graph-breaks. On a graph break Dynamo discards what it speculated inside the checkpoint, so the broken
  compile carries no guard on the cache entry, and warming the cache does not trigger a recompile. RULE: a break whose
  cause is one-shot state, such as a lazy cache fill or a first-call init, needs either a "retry once the state changes"
  guard or trace-time evaluation.
- **A `skip_frame` GRAPH BREAK NOW CARRIES TWO MORE BITS - `preserve_skip_frame_after_inline` AND
  `apply_to_code` - AND THEY MUST BE SET AS A TRIPLE.** NEW 2026-09-28 (#185829).
  Historically `InliningInstructionTranslator.inline_call_`
  unconditionally cleared `e.skip_frame = False` on any `Unsupported`/`UserError` leaving an inlined
  frame, because the skip referred to the inlined frame rather than the parent
  (`torch/_dynamo/symbolic_convert.py:6336-6342`). That clear - **and a reset of
  `e.apply_to_code = True`** - is now conditional on `not e.preserve_skip_frame_after_inline`. The
  flag is an `unimplemented()` keyword (`torch/_dynamo/exc.py:783`, stored `:336`, default `False`
  `:408`); `apply_to_code` (`torch/_dynamo/exc.py:784`) decides whether the resulting frame-execution
  strategy is **cached on the code object**. `break_graph_if_unsupported`'s
  `GenericContextWrappingVariable` arm propagates both
  (`torch/_dynamo/symbolic_convert.py:1194-1213`) under the in-tree rule *"only a preserved
  whole-frame skip may remain invocation-scoped; replacement graph breaks are cached."* **THE
  INVARIANT: a skip whose CONDITION is call-site-dependent must set `apply_to_code=False`, or the
  decision gets cached onto a code object that may not deserve it on the next call.** Today's sole
  producer, `torch.autograd.grad` under `config.trace_autograd_ops=False`
  (`torch/_dynamo/variables/torch.py:3657-3659`), sets `skip_frame=skip`,
  `preserve_skip_frame_after_inline=skip`, `apply_to_code=not skip` in one place - copy that shape.
- **A LIVENESS ROOT SET IS AN ENUMERATION, AND THIS ONE'S FALSE NEGATIVE IS WRONG GRADIENTS WITH NO
  ERROR.** NEW 2026-09-28 (#185829). `InstructionTranslatorBase.has_live_graph_intermediate`
  (`torch/_dynamo/symbolic_convert.py:1699`) decides whether a differentiable intermediate must cross
  a graph break; its only caller (`torch/_dynamo/variables/torch.py:3642`) uses it to choose
  `skip_frame` for eager `torch.autograd.grad`, **because AOTAutograd does not preserve edges between
  differentiably related outputs of a compiled prefix**. It walks the whole tx chain collecting
  `stack`, `symbolic_cellvars`, `exn_vt_stack` (+ `_current_exception`),
  `active_generic_context_managers`, `block_stack[*].with_context`, the `livevars_analysis`-live
  subset of `symbolic_locals`, then from `side_effects` every non-`AttributeMutationNew` variable
  that `is_modified`, plus `backward_state` / `tensor_hooks` / `save_for_backward`, and finally
  re-enters each `LocalGeneratorObjectVariable`'s `inline_tracer` (that VT is deliberately excluded
  from generic `VariableTracker.visit`). **The code states the decay itself** (`Note [Liveness scan
  for eager autograd graph breaks]`, `:1699-1707`): *"New persistent VariableTracker storage must
  extend this list."* So adding a persistent VT store anywhere in Dynamo silently widens this
  function's false-negative surface, and the symptom is a numerically wrong gradient, not a crash.
  An enumerated gate decays by omission; here the consequence is worse.
- Restart, not checkpoint: there is no graphstate save/restore. A regular break
  re-traces the whole frame and replays the break point from a position-keyed
  `SpeculationLog` (symbolic_convert.py:357 class + docstring :358-364, entries appended :392-395); cross-run
  nondeterminism raises `SpeculationLogDivergence` (:542, class def :542); never `clear()` the log for a break or
  it infinite-loops (`clear` def :373). Top-level restart loop caps at 100 attempts
  (convert_frame.py:1692).
- `unimplemented(gb_type, ...)` is the sole graph-break entry; it raises
  `Unsupported` (`unimplemented` def exc.py:774, `class Unsupported` exc.py:317).
  `gb_type` must be a static category string.
- fullgraph=True == `one_graph=True` (symbolic_convert.py:5595 NOTE, default assignment :5601,
  ctor param :5561 stored :5614, inherited by child tracers at :6333): then
  `should_compile_partial_graph()` is False, `Unsupported` propagates with no
  partial compile and no resume fn (def :4046). Only the leaf tracer's
  `error_on_graph_break` is authoritative (`is_child_tracer_active or not
  self.error_on_graph_break`, :4056-4057), re-read every `step()` from the global TLS
  (`self.error_on_graph_break = _get_error_on_graph_break()`, :1878).
- `break_graph_if_unsupported` supports only opcodes with 0/1 outputs, and if the
  op triggers a call nothing may consume the result (symbolic_convert.py:1153-1157 NOTE,
  def :1150).
- Inlined-call breaks are all-or-nothing unless `config.nested_graph_breaks`
  (default False, config.py:585): else `create_call_resume_at` errors "Graph
  break in inlined function" (`create_call_resume_at` def symbolic_convert.py:6496, gb_type :6504).
  **No nested graph breaks inside a generator, ever**: `LocalGeneratorObjectVariable.
  should_allow_nested_graph_breaks` hard-returns `False` (variables/functions.py:1564),
  independent of `config.nested_graph_breaks` and of `NGB_SUPPRESS_INLINELIST`.
  **No nested graph break across a HOST-PYTHON algorithm either (#199218, 2026-10-15).** NGB resumes at a
  bytecode frame, so a user call made from Dynamo's own Python, inside a modeled algorithm (iterator protocol,
  unpacking, itertools/map/filter/zip `tp_iternext_impl`), cannot be resumed: the rest of the host algorithm
  is not a frame, and iterator state would be left half-advanced. Contain such sites with
  `config.patch(nested_graph_breaks=False)` (`generic_getiter`, variables/object_protocol.py:1164;
  `unpack_iterable`, utils.py:1406, scoped per item so the patch does not leak across `yield`;
  variables/iter.py:124-917). The same rule routes a ScriptFunction through the no-NGB wrapper (#199603): its
  `_torchdynamo_inline` surrogate is not semantically the ScriptFunction (`torch.jit.is_scripting()` is
  False there). **Review rule: any NEW modeled builtin that calls back into user code needs this patch, or
  NGB fallout appears only once the OSS default flips.**
- `SkipFrame` != graph break: emits no break message and skips the whole frame +
  all future invocations (exc.py:239); `Unsupported(skip_frame=True)` must
  never be suppressed (exc.py:312-316). A graph break inside a for/while loop
  forces a full frame skip to eager (`raise_loop_graph_break`, symbolic_convert.py:5481,
  gb_type "graph break in loop" :5376; raised from :844 and :1218).
- **Resume-fn arguments are plain positionals**, so a resume fn that `del`s one of its
  frame values still keeps that object alive for the duration of the call. The boxed
  frame-values workaround (#185561) was REVERTED by #192868 - do not assume it exists
  (resume_execution.py:381-383, symbolic_convert.py:4053-4065).
- Resume functions require CO_OPTIMIZED and forbid generators/coroutines/
  async-gens (generators/coroutines/async-gens resume_execution.py:347-352;
  CO_OPTIMIZED :353-354); the resume prologue sets
  `__is_tracing_resume_prologue` so breaks are forbidden inside it (:62).
- **A condition eager reports as a user-visible exception must be RAISED as an observed exception, not
  graph-broken** - a graph break can never satisfy code (or a test) that expects to CATCH it. An inlined-call
  signature mismatch now raises `BindArgsTypeError` (variables/functions.py:228) which symbolic_convert
  re-raises via `exc.raise_type_error` (symbolic_convert.py:6211) instead of `unimplemented(...)`; #190797 deleted 89
  `dynamo_expected_failures` sentinels on that change alone. **The dedicated exception SUBCLASS is what makes
  it sound**: catching bare `TypeError` around the bind call also caught TypeErrors raised while wrapping
  arguments, which are not signature mismatches. Contrast #182972: a condition decidable only from RUNTIME
  values (shape-dependent, invisible in bytecode) is unsound to guard and must break+resume eager instead.
  Discriminator: decidable from the traced code -> raise; decidable only at runtime -> break.
- **Dynamo's observed-exception MESSAGES are part of its CPython-fidelity contract, so they are
  PYTHON-VERSION-DEPENDENT.** 3.15 added the fully-qualified type name to the `__repr__`/`__str__`-returned-
  non-str TypeErrors, so `raise_type_error` strings in variables/object_protocol.py branch on
  `sys.version_info >= (3, 15)` and `VariableTracker.python_qualified_name()` (variables/base.py:2014) mirrors
  CPython's `_PyType_GetFullyQualifiedName`. Do not treat a byte-exact expected error string as a constant.

## Side effects
- **`unimplemented()` UNWINDS THE TRACE, NOT THE WRITES ALREADY MADE TO `output.global_scope` OR TO A
  PROCESS-WIDE CACHE. VALIDATE BEFORE THE CALL THAT INSTALLS, NOT AT THE PUSH THAT CONSUMES.** NEW
  2026-09-20, off #197745 (bobrenjc93, `5e6e54ffdae`, greenlight-sole). `IMPORT_NAME`
  (`torch/_dynamo/symbolic_convert.py:2705`) checked `isinstance(value, (types.ModuleType, DummyModule))`
  at PUSH time - **after** `import_source` (`:2600`) had minted `__import_<mangled>` and written the
  value into `self.output.global_scope`, *the root frame's live module `__dict__`, which nothing
  unwinds*, and into `_import_module`'s **process-wide** cache. `sys.modules` accepts any object and
  `__import__` returns it verbatim, so a non-module entry was permanently bound under the alias and only
  then graph-broken on. **The second-order failure is the one that matters**: a LATER trace, after a real
  module replaced the `sys.modules` entry, passed the push-time check on the fresh module while
  `import_source` served the CACHED non-module - the alias held one object, the pushed VT another, and
  the guards built on the alias read `VALUE` off an `object()`, giving an `InternalTorchDynamoError` on a
  frame that should have compiled. **So a graph break is not a rollback: any handler that both installs
  into durable state and may decline must order the decision first.** Corollary from the fix's shape:
  the hoisted test is `ModuleType` ALONE and sits on the import arm only, because a replayed value is a
  `DummyModule` dataclass - **moving an existing condition earlier is not always the same condition**,
  and here the naive hoist would have refused every replay.
- **ADDING A PARAMETER TO A METHOD UNDER A SIGNATURE-KEYED MEMO SILENTLY CHANGES THE CACHE KEY, AND THE
  FAILURE IS LOST MEMOIZATION RATHER THAN A WRONG ANSWER - WHICH IS WHY NOBODY NOTICES.** NEW 2026-09-20,
  off #197746 (bobrenjc93, `f9db06449f0`). `cache_method` keys on the whole argument tuple, so a planned
  `graph_break_ok` flag on `import_source` would have run the body once per distinct flag value.
  Replaced with an explicit `_import_source_memo` dict on the translator
  (`torch/_dynamo/symbolic_convert.py:5559`, read `:2628-2630`, written `:2661`), whose lifetime is the same
  (it dies with the translator, which is what made the cache safe - the alias it hands back names a
  global in the globals of the compile that minted it). **The PR's method is the reusable part: it argues
  one-argument keying is CORRECT, not merely cheaper** (the flag is read only when the slot is taken,
  which a memo hit rules out, so first-caller-wins returns the same source any caller would have got)
  **and then MEASURES neutrality** - the sequence of aliases resolved across a compile is identical
  before and after - rather than asserting it.
- **A BUILTIN-CONTAINER SUBCLASS HAS TWO MUTABLE COMPARTMENTS, AND THEY SHARE ONE `MutationType`
  INSTANCE.** NEW 2026-09-05, off #193420 (guilhermeleobas, `046aa7885cd`, approved by hameerabbasi).
  A subclass of `list`/`tuple`/`set`/`frozenset`/`dict`/`deque` can mutate its builtin layout storage (the
  VALUE axis) and its instance `__dict__` (the ATTRIBUTE axis) independently, and a single-axis
  `mutation_type` cannot express that. `ValueAndAttributeMutationExisting(ValueMutationExisting,
  AttributeMutationExisting)` and `ValueAndAttributeMutationNew(ValueMutationNew, AttributeMutationNew)`
  (`torch/_dynamo/variables/base.py:267-294`) inherit both branches so isinstance-based dispatch engages
  both machineries. _(OBSOLETE since #193679 `95dddcf5d63`, 09-29, re-verified 10-17: the former
  load-bearing detail - `SideEffects._maybe_composite_mutation` assigning ONE `MutationType` object to a
  wrapper VT and its `_base_vt` - was deleted together with `_base_vt`. There is no wrapper/base pair left
  to desynchronize; the tracking entry points are `_track_obj` (`side_effects.py:765`) and
  `track_object_new` (`:803`).)_
- **`SideEffects.is_modified` IS ADDITIVE ACROSS BOTH AXES, AND IT IS NOW FAIL-OPEN.** Same PR,
  `torch/_dynamo/side_effects.py:750-763`. It used to be a first-match if/elif chain (a
  `UserDefinedObjectVariable` arm calling the now-deleted `is_base_vt_modified`, then an attribute-mutation
  arm, then `mutation_type.is_modified`); it now ORs the value axis
  (`isinstance(mutation_type, ValueMutationExisting) and .is_modified`) with the attribute axis
  (`item in self.store_attr_mutations`). **Two consequences.** (a) When auditing "was this modified", check
  BOTH axes - a first-match reading of this function is now wrong. (b) The old
  `if item.mutation_type is None: raise AssertionError(...)` arm was REMOVED, so an untracked VT now
  returns `False` instead of crashing. This is the function that decides whether a side effect is replayed,
  so the removed assertion's failure mode became a silently dropped mutation. UNVERIFIED whether any VT
  can reach it with `mutation_type is None`.
- **A MULTIPLE-INHERITANCE `MutationType` CANNOT USE COOPERATIVE `__init__`, SO NEW BASE FIELDS ARE
  SILENTLY UNINITIALIZED ON IT.** Same PR. The composite classes' own comment states it: "The parents'
  cooperative `__init__`s conflict across the merged MRO, so initialize the base directly" - both call
  `MutationType.__init__(self, SourceType.X)` and then hand-set `is_modified` / `cls_source`
  (`torch/_dynamo/variables/base.py:291-294`, `:280-282`). **So adding a field to `ValueMutationNew` or
  `AttributeMutationNew` does NOT add it to `ValueAndAttributeMutation*`, and no type checker will say so.**
  This matters beyond `MutationType`: it is the same technique the unlanded #193672-#193679 UserDefined-family
  stack is built on, and #193420 is that stack's landed bottom - so the approach now ships with a landed
  instance of its own main footgun. RULE: when a class merges two `__init__`-bearing bases by calling a
  common ancestor directly, every field of every skipped `__init__` becomes a manual-maintenance obligation.
- **NEVER CAPTURE THE `SideEffects` TABLE - RESOLVE IT THROUGH `OutputGraph` ON EACH ACCESS.** NEW
  2026-09-04, off #195954 (drisspg, `6c09db86636`, `Fixes #195866`). Inside a HOP body
  `speculate_subgraph` RESTORES a pre-speculation clone of the table and DISCARDS the one that was traced
  into - the table is REPLACED, not mutated. So any object holding the table it saw at construction time
  is, after a speculation, reading a table nobody will consult again. `SideEffectsProxyDict`
  (`torch/_dynamo/variables/dicts.py`) did exactly that, with TWO independent consequences:
  (a) **a silent DROPPED SIDE EFFECT** - a `__dict__` read inside a HOP body followed by an attribute
  mutation OUTSIDE it (`inner.tag = 42`) landed in the discarded table and vanished, no error;
  and (b) **a reference cycle that pins the frame's inputs** - the table transitively owns the proxy
  (`store_attr_mutations -> VT.dict_vt -> DunderDictVariable.items -> proxy`), `OutputGraph.cleanup()`
  never clears it, and its `keepalive` list held the input tensors until a full `gc.collect()`.
  Fixed by holding `weakref.ref(tx.output)` and reaching `side_effects` through the `OutputGraph` per
  access (the same shape as `side_effects.py:279`). **The generalizable half: a snapshot of a
  checkpointed structure is not a performance detail, it is a correctness bug whose symptom is silence.**
  Same family as the ExtraState/cache-reuse findings - the layer that decides what is live could not see
  what the writer bound to.
- Mutations are recorded, not performed, during tracing; replayed as bytecode
  after the graph runs so eager-visible state matches. Pre-existing objects are
  always replayed; new objects that never escape are pruned
  (`prune_dead_object_new`, side_effects.py:1041).
- Each real object id is tracked at most once in `id_to_variable`
  (side_effects.py:244,277; the "tracked twice" guard is :772-779); tracked objects
  are held in `keepalive` (:245,281; appended :774,801,817,975,986) to prevent
  id() reuse collisions.
- Codegen order is fixed: `codegen_save_tempvars` must precede `codegen_hooks`
  and `codegen_update_mutated` (output_graph.py:2818 NOTE, calls :2821/:2828/:2843; the three methods
  live at side_effects.py:1168, :1379, :1523). Since the #188395 REGISTRY refactor,
  `codegen_update_mutated` iterates `_get_modified_vars()` and dispatches to registered
  replay handlers that append to `ctx.suffixes` (list built :1525, passed into the replay ctx :1537);
  original mutation order is preserved by
  emitting `for suffix in reversed(suffixes)` (side_effects.py:1555). Default
  replay behavior unchanged.
  **UPDATED 2026-08-05: `config.side_effect_replay_policy` defaults to `"info"`, NOT `"silent"`**
  (config.py:113). So side-effect replay logging is ON by default at info level. The policy is read in three places with
  different jobs: the per-mutation message gate `config.side_effect_replay_policy != "silent" and
  log_side_effects` (side_effects.py:1521, emitted :1550-1551 via `_emit_side_effect_messages`, def :1496 - the 08-05 layout),
  an early "silent" bail (:391, plus :1439 and :1554), and a `["warn", "error"]` escalation path in
  OutputGraph (output_graph.py:2751-2764,
  which WARNS or RAISES on replayed side effects). Export forces the strict combination
  `replay_side_effects=False, side_effect_replay_policy="warn"` (functional_export.py:896). Practical
  consequence: a compile that replays side effects is now noisy by default, and under `"error"` it fails
  outright - so this config is a behavior switch, not just a logging verbosity knob.
  **[re-verified 11-14 at `e63b330cbcb`; #204148] The "noisy by default" half is STALE.** The per-mutation gate is now
  `log_side_effects and self._capture_user_stacks` (`side_effects.py:1530`), where `_capture_user_stacks` is SNAPSHOTTED per
  compile in `__init__` as `policy != "silent" and (side_effects_log at DEBUG or trace_log has handlers)` (`:287-289`), and
  `log_side_effects_summary` also returns unless DEBUG (`:1562-1569`). Default `"info"` still leaves `config.py:113` unchanged, but
  with no DEBUG logging and no structured-trace handler, NO messages (and no user stacks) are built. The only user-visible default-off
  escalation is `["warn", "error"]` in OutputGraph (`output_graph.py:2751-2765`; export forces `"warn"`, `functional_export.py:896`).
  The early `"silent"` bails at the old :391/:1439/:1554 are gone; `"silent"` is read at `:287` and asserted against at `:1448`.
  Rule for new code: a policy read that decides whether to BUILD diagnostics must be snapshotted per compile (policy may not change
  mid-compilation, `:284-286`).
- Pre-tracing mutable objects must be routed through
  `side_effects.track_object_existing`/`track_mutable` so mutations get replayed
  (`track_object_existing` variables/builder.py:1158 (also :1493,:1551,:1572),
  `track_mutable` :1349 (also :1558)); alias dedupe via `make_dupe_guard`
  (variables/builder.py:1178, imported :124), now inside the extracted
  `VariableBuilder._reuse_tracked_variable` (variables/builder.py:1169).
- **NEW 2026-08-26 (#185300, jansel): `make_dupe_guard` CANNOT relate a local source to a global source, and
  the fallback when it returns `None` is a pair of `ID_MATCH` guards.** When two sources alias the same
  tracked object but `make_dupe_guard` declines
  (`variables/builder.py:1178-1201`), the `_AttrProxy` path installs
  `ID_MATCH` on BOTH sources instead, pinning each to its compile-time object so the reuse is still sound.
  The bug that forced this is worth holding as a general shape: **Dynamo checks side-effect tracking BEFORE
  `VariableBuilder` wraps a value, but a `proxy_tensor._AttrProxy` module is unwrapped INSIDE `wrap_module`,
  i.e. after that check** - so the same proxy-backed module seen once as a local key and once through
  `WeakKeyDictionary` internals looked up by the PROXY's id, missed the already-tracked base module,
  unwrapped to it anyway, and tripped the duplicate mutation-tracking assertion. **Re-check side-effect
  tracking after any unwrap that can change object identity**; the assertion is not the bug, the
  check-before-unwrap ordering is.
- `config.replay_side_effects=False` is export-only; do not disable in normal
  compile (config.py:96-100). Under it, `codegen_update_mutated`'s per-var loop SKIPS every
  VT whose source is not a `TempLocalSource` (side_effects.py:1536-1540, comment "When
  replay_side_effects=False, only update variables with TempLocalSource"), so mutations on
  pre-existing objects are dropped from the exported contract.

## Output graph
- **A STATE-ONLY NODE CONSUMING ITS PARTNER'S TOKEN IS EXACTLY WHAT MAKES IT LOOK PURE TO A REORDERING
  PASS.** (NEW 2026-09-01 off #195518, jansel, fixing aperson30's #195418; **LANDED 2026-09-03 as
  `f62c80cfbd7`, `torch/fx/passes/canonicalize.py` + `torch/fx/node.py`, no `torch/_dynamo` file
  touched.**) Dynamo traces
  `torch.inference_mode()` into `call_function` nodes on `torch.autograd.grad_mode._enter_inference_mode` /
  `_exit_inference_mode`. The graph-canonicalization pass's `_is_safe_to_reorder` treats a non-`OpOverload`
  `call_function` as PURE unless an impurity check catches it, and the EXIT node escaped all three of them:
  it is absent from FX's `_side_effectful_functions` (so `is_impure()` returned False, unlike the autocast
  and `set_grad_enabled` equivalents), its name does not end in `_`, and **because it takes the token
  produced by the enter node as an argument it also escaped the "no FX Node arguments" heuristic that
  catches the enter node.** Classified reorderable, it was hoisted above the compute by Kahn's-algorithm
  tiebreaking - `enter; exit; add` - and the compiled function silently returned results as if the region
  had never been entered: `requires_grad=True`, `is_inference=False`, no error and no graph break. **The
  escape is a CLASS, not one op:** `_sdpa_kernel`, `_maybe_exchange_device`, `push_dynamic_layer_stack`, and
  `_vmap_increment_nesting` (with a SymInt node) all have the same shape. Two rules:
  1. **Token-threading buys ordering only against passes that respect data dependence.** A pass that
     tiebreaks a topological sort is free to place the consumer anywhere consistent with the token edge -
     which for a state pair means anywhere after the enter, including before all the compute. If a pair must
     bracket a region, the region must be a data dependence or both nodes must be barriers; the token alone
     is not enough.
  2. **The general discriminator is the META, not the name.** Dynamo and export attach an
     `example_value`/`val` to every data-producing node and never to a state-only op, so **a non-`OpOverload`
     `call_function` whose meta carries no Tensor/SymInt/SymFloat/SymBool is a barrier** - and
     misclassifying a data node as a barrier is only ever conservative (fewer reorderings, never a wrong
     order). Prefer this to enumerating names.
  Latent second bug the same registration closes: `eliminate_dead_code()` previously deleted BOTH
  inference-mode nodes, because the exit node has no users.
- **DYNAMO LOWERS `with autocast(...)` WITHOUT A `try`/`finally`, so an exception inside the region
  permanently leaks autocast state.** (NEW 2026-09-01, off #195488, bobrenjc93, ISSUE, repro run on clean
  `main`, UNOWNED.) The three graph nodes are straight-line: `_enter_autocast(...)`, the compute,
  `_exit_autocast(token)`. A raising op in the middle skips the exit forever - the nesting counter walks
  0 -> 1 -> 2 -> 3 over three caught exceptions, and `fast_dtype` leaks with it. Only `enabled` recovers, and
  only because `output_graph.py`'s global-state checkpoint restores it separately, which is a good example
  of a partial safety net making a total failure look partial. **Downstream consequence:** a leaked counter
  means a later `autocast.__exit__` never sees it reach 0, so `clear_autocast_cache()` never runs and a
  weight cached in one dtype survives into a region using another - surfacing as
  `mat1 and mat2 must have the same dtype`, a long way from the cause.
- OutputGraph is 1:1 with a frame; inlined callees write into the caller's
  OutputGraph (output_graph.py:731-734). It collects guards but never compiles them.
- The backend is handed a NEW FakeTensorMode reusing the tracing ShapeEnv (not
  the tracing fake mode), since tracing mutates fake tensor metadata
  (`backend_fake_mode`, output_graph.py:3290, installed onto the TracingContext :3296).
- The compiled backend fn is `disable()`d before being installed as a global so
  Dynamo will not re-trace it (`disable(compiled_fn, reason="do not trace Dynamo-compiled graph")`,
  output_graph.py:3371-3373; a second such wrap, on `specialized_dispatch`, at :3423); FX-generated `forward` is
  `skip_code`'d (convert_frame.py:287).
- Global state is snapshotted at OutputGraph ctor (save_global_state,
  output_graph.py:1002, def :1745) and restored on graph break to undo state (e.g. no_grad)
  mutated by inlined code that then broke. `preserve_global_state` also asserts
  grad/RNG/dtype/dispatch-key equality across the whole trace (def `preserve_global_state` convert_frame.py:325,
  GlobalStateGuard :338).

## Bytecode / versions
- **`DELETE_FAST` MUST LEAVE A TOMBSTONE, NOT DROP THE LOCAL: DELETING THE SYMBOLIC LOCAL TURNS A
  LATER `LOAD_FAST_CHECK` INTO A GRAPH BREAK INSTEAD OF AN `UnboundLocalError`.** NEW 2026-09-28,
  #198380 (yueyang-yin, LANDED `879a8a53753`, part of the #195901 CPython corpus). CPython emits an
  implicit `DELETE_FAST` at the end of an `except X as e:` block, and a subsequent read of `e` is
  compiled to `LOAD_FAST_CHECK`, which must raise `UnboundLocalError`. Dynamo's `DELETE_FAST` removed
  the name from symbolic locals outright, so `LOAD_FAST_CHECK` found nothing and **graph-broke**
  rather than raising - a *behavioral* divergence (the user's own `try/except UnboundLocalError` never
  fires) hiding behind what looks like a performance-only symptom. Fix preserves a `NullVariable`
  tombstone and raises the observed exception on the later read; two CPython 3.13 expected-failures
  cleared. **General rule: an opcode that models "this name is now unbound" must record UNBOUND, not
  ABSENT - the two are indistinguishable to a dict lookup and completely different to the user.**
- Dynamo's bytecode handling is CPython-version-specific; new versions routinely
  require opcode work. `Instruction` has identity `__hash__`/`__eq__` via id()
  (bytecode_transformation.py:88); a given object must not appear twice
  (bytecode_analysis.py:49 asserts); deep-copy via `_clone_instructions` when
  reusing (bytecode_transformation.py:1764). Replace in place via `overwrite_instruction` to preserve jump
  targets/exn entries (:1109).
- `co_stacksize` is always recomputed via `stacksize_analysis` (bytecode_analysis.py:230).
- Version splits to watch (3.11 is the floor since #199417; re-verified 11-02): absolute jumps are now an
  error (`devirtualize_jumps` raises "Python 3.11+ should not have absolute jumps",
  bytecode_transformation.py:845), `co_qualname`/`co_exceptiontable` are unconditional code-option keys
  (:1593-1597), and `instruction_size` always counts inline caches (:1348-1351). NULL placement still splits
  3.12 vs 3.13+ (add_push_null :247, branches :283/:292). Python 3.15 is supported and in both Dynamo test matrices as of 2026-09-22
  (#178393 moved the `torch.compile` rejection threshold to 3.16; #198018 the version-sensitive error
  text). Next interpreter enablement is 3.16.
  **Python 3.10 support is REMOVED (#199417, relanded 2026-10-27, `4ac31c1d166`; `requires-python >=3.11`).** No
  `IS_PYTHON_3_11_PLUS` gates remain in `torch/_dynamo`, so the `<3.11` arms of the splits above are gone (lnotab writer,
  `remove_pointless_jumps`, block-stack exception handling, pre-3.11 opcode handlers). Exception that SURVIVED on purpose:
  `get_framelocals_idx` keeps last-match lookup, because Dynamo's resume functions still produce duplicate localsplus
  names on 3.11 (`test_no_recompile_inner_function`). csrc `torch/csrc/dynamo` headers now assume `_PyInterpreterFrame`,
  so any build against 3.10 headers fails at compile time (Windows CI on 10-22).

## 0/1 specialization & dynamic shapes
- A tensor dim of size 0 or 1 is specialized to a sympy constant (S.Zero/S.One)
  rather than a symbol whenever `specialize_zero_one` is True (default), *even
  under dynamic=True*; it changes when the dim becomes size N. Enforced in
  `ShapeEnv.create_symbol` (torch/fx/experimental/symbolic_shapes.py:5835 def,
  0/1 specialization :5953-5957; default `specialize_zero_one=True` :4052).
  `do_not_specialize_zero_one` is set only for `backed_size_oblivious`
  (:4945) or `create_unspecified_symbol` (int scalars, :5778). UNBACKED dims (`mark_unbacked`) avoid 0/1 for a
  different reason: `create_symbol`'s UNBACKED branch returns (:5808-5861) before the 0/1 check (:5953)
  [verified 2026-10-11]. Top real-world recompile cause.
- `mark_*` dim-marking APIs must be called on the real tensor before
  torch.compile; all except `mark_static` are `@forbid_in_graph` and error
  mid-trace (the four `@forbid_in_graph` sites decorators.py:1131,1236,1346,1480); `mark_static`
  reroutes to `comptime.force_static` under `is_compiling()` (:1439-1445).
- **`@forbid_in_graph` protects you from DYNAMO, not from FX. An FX symbolic tracer ignores it and hands
  the API a `torch.fx.Proxy`.** This is a live footgun for anything that READS AN ATTRIBUTE OFF ITS TENSOR
  ARGUMENT to make a decision, because `Proxy.__getattr__` answers EVERY name with an `Attribute` object:
  a truthiness/`in`/`is None` test on the result silently takes the wrong branch, and an `in` test in
  particular falls through to ITERATING the Proxy and raises `TraceError: Proxy object cannot be iterated`.
  This is not hypothetical - it is what reverted #194091 (an early return reading
  `_dynamo_dynamic_indices`), and the pre-#194091 code escaped it only by never reading an attribute to
  decide anything. Now guarded by explicit `isinstance(t, torch.fx.Proxy)` early returns in `mark_dynamic`
  (`torch/_dynamo/decorators.py:1289-1294`) and `maybe_mark_dynamic` (`decorators.py:1347-1349`); a Proxy
  has no dims to annotate and is discarded when tracing ends, so returning early is correct, not a
  workaround. **Any NEW dim-marking / annotation API must add the same guard.** Landed as #194625
  (`ed7b3507a99`, 2026-08-26).
- `maybe_mark_dynamic` accepts `min`/`max` (#194625): the range is a STARTING POINT, not a constraint -
  guards may narrow it and the dim may still specialize (unlike `mark_dynamic`), but a hint OUTSIDE the
  declared range is still a `ConstraintViolationError`; the range is never widened to fit the input. A
  missing bound converts to `0` / `int_oo` because `ValueRanges` rejects `None`
  (`torch/_dynamo/decorators.py:1113-1128`); ShapeEnv may later narrow the lower
  bound. Changing min/max between calls recompiles. `mark_dynamic` wins over
  `maybe_mark_dynamic` on the same dim; a later maybe mark is ignored
  (`decorators.py:1283-1287,1318-1325,1387-1393`).
- Per-dim precedence: mark_unbacked > constraint/mark_dynamic/maybe_mark_dynamic >
  (static_shapes/assume_static_by_default/mark_static) > DUCK
  (`_automatic_dynamic` variables/builder.py:5095, per-dim loop from :5268);
  mark_dynamic beats mark_static (`marked_dynamic` :5280 read before `marked_static` :5286, and
  `marked_dynamic and not config.allow_ignore_mark_dynamic` :5402; verified 2026-10-11 at be4d66020a1).
- Parameters + nn.Module properties are forced static by default
  (`tensor_always_has_static_shape`, utils.py:4830; force_parameter_static_shapes /
  force_nn_module_property_static_shapes default True, config.py:224,229);
  mark_dynamic on them is a no-op unless those configs are disabled.
- Backed dims (mark_dynamic) still specialize size 0/1 and can still recompile;
  only mark_unbacked (any UNBACKED dim) avoids 0/1: `create_symbol` returns early for UNBACKED
  (symbolic_shapes.py:5891-5944) before the 0/1 check (:5980) [verified 2026-10-11; it does not go through
  `do_not_specialize_zero_one`].
- Symbolic dims produce exactly one always-on SHAPE_ENV guard, built by replaying
  `output.tracked_fakes` through `produce_guards_verbose`
  (`GuardBuilder.SHAPE_ENV` torch/_dynamo/guards.py:4013, `fs = shape_env.tracked_fakes`
  :3957, the `produce_guards_verbose` call :4004);
  a tensor absent from tracked_fakes (pruned / constant source) contributes no
  shape guard (`tracked_fakes.append` sites variables/builder.py:2011,:2084,:3823,:3896, plus :4100,:5642,:5684).
- Automatic-dynamic promotion (static -> dynamic after a size changes) is PGO, not
  a ShapeEnv feature: `record_automatic_dynamic` (variables/builder.py:4940 def, called :5215) feeds
  `_CODE_STATE`; on recompile the merged `frame_state_entry.is_size_dynamic(i)`
  (:5311) drives the dim to DYNAMIC. Disabled by
  config.automatic_dynamic_shapes=False. **PGO is not the last word on the per-dim
  decision**: user-supplied lists are consulted right after it and can force the
  dim (:5320-5347, ONE `if/elif` chain since #193626 (2026-08-18); precedence static-sources > dynamic-sources >
  unbacked-sources > dynamic-values, so a dim on BOTH dynamic- and unbacked-sources is now DYNAMIC, and
  static-sources (`is_static_source` :5046, #193626) forces STATIC but still loses to a hard `mark_dynamic`) -
  dynamic-sources (`is_dynamic_source`, accepting
  a per-dim `:dim` qualifier, :4925), dynamic-VALUES (`is_dynamic_value`, keyed on the
  size value rather than the source, :5089), and unbacked-sources (`is_unbacked_source`,
  :5006, routing to UNBACKED). Verified 2026-10-03; see 20-subsystems/pgo.md.
- **GUARD PRODUCTION IS NOT A SOFT PATH: a symbol with no backing source used to CRASH it.** Fixed 2026-08-12 by #193059, but the shape is the invariant:
  `produce_guards`/`issue_guard` must be able to NAME every symbol it talks about, and an optimization that
  removes source tracking to make guards cheaper can convert a recompile into a hard `IndexError`. Current code
  tolerates it - `sources = symbol_to_source.get(symbol) or self.var_to_sources.get(symbol)`, returning early if
  neither map has one (`torch/fx/experimental/symbolic_shapes.py:6856-6863`). Two things to carry:
  **(a) A MEMBERSHIP OR READ TEST ON A `defaultdict` MUTATES IT, so ONE missing key can surface as two
  unrelated-looking failures in two different places.** `symbol_to_source` is a `defaultdict(list)`. Reading
  `symbol_to_source[s]` in the `is_dim` membership check inserted an EMPTY LIST for every free symbol of every
  guard, and the later value-range loop then walked those entries and raised `AssertionError: sources must not be
  empty for symbol sNN` - a different traceback with the same root cause as the `IndexError`. The fix is
  `.get(s, ())` (`symbolic_shapes.py:6837`). Applies to any defaultdict read on a diagnostic path, in or out of
  Dynamo.
  **(b) A sourceless symbol can never carry a constraint to report**, because `symbol_to_constraints` has exactly
  ONE mutation site, four lines after the corresponding `symbol_to_source[s].append` in `track_symint`. That
  structural pairing is what makes the early return lossless - and also what makes it ORDER-DEPENDENT: it becomes
  wrong if code is ever appended after that block. Note the same unguarded `[0]` subscript pattern still exists at
  `symbolic_shapes.py:3185,3444,3469-3470,6772,6776`, which #193059 did NOT change. See
  20-subsystems/dynamic-shapes.md.
- **A constant-ness PROBE must not specialize.** The base `VariableTracker.is_python_constant()` answers by
  calling `as_python_constant()` and catching `NotImplementedError` (`variables/base.py:2044-2049`). For a VT whose
  `as_python_constant` runs `guard_if_dyn` (`utils.py:3143-3151`, which calls `specialize_symnode`), e.g.
  `SliceVariable` (`variables/lists.py:3214`), the probe itself installs a specializing guard. An `is None` /
  truthiness / identity check on a trace-created `slice(y.shape[0], None)` (or a tuple holding one) therefore
  recompiled once per size under `dynamic=True` (#201263). Fixed by #202378 (`40783e4a68e`): `SliceVariable`,
  `BaseListVariable` (with a re-entrancy flag for self-referential lists) and `DequeVariable` now override
  `is_python_constant` to check the items' constant-ness WITHOUT converting (`variables/lists.py:198-206`, `:1727`,
  `:3157`), and `SliceVariable.get_real_python_backed_value` returns `NO_SUCH_SUBOBJ` for a symbolic slice
  (`:3160`). Rule: any VT whose `as_python_constant` can guard must override `is_python_constant` with a
  side-effect-free check. Review flag: a new `as_python_constant` that calls `guard_if_dyn`/`specialize_symnode`
  without such an override.

## Trace rules

- **NEW 2026-10-10 (mechanism verified by reading; no fix landed): the object-keyed trace-rule map
  is cached ONCE per process, so building it while a rule's target is monkeypatched poisons it.**
  `get_torch_obj_rule_map()` is `@functools.cache` and resolves each rule name to an OBJECT with `load_object`
  (`trace_rules.py:3134-3140` at `66e1182da36`). If the map is first built (or rebuilt after a cache clear) while a
  name resolves to a temporary replacement, it is keyed on the replacement, and the real object misses the map once the
  patch is undone. Rule: **any `functools.cache` over `load_object`-resolved objects bakes in whatever monkeypatching was
  active when it first ran.** Fixes must keep the dict's identity, because `substitute_in_graph` mutates it in place
  (`decorators.py:1007`, `:1036`).
- **A JUSTKNOB GATE IS A COMPILE-TIME CONSTANT, NOT A TRACING BOUNDARY: `justknobs_check` IS
  `_dynamo_marked_constant`, SO DYNAMO FOLDS THE GATE AND TRACES INTO THE GATED BODY.** NEW
  2026-09-28. Mechanism, verified in-tree at `66e1182da36`: `justknobs_check._dynamo_marked_constant = True` at
  `torch/_dynamo/decorators.py:50`, read at `torch/_dynamo/variables/functions.py:660`
  (`is_constant=True` -> `invoke_and_store_as_constant`, `decorators.py:195` is the
  `assume_constant_result` path that sets the same attribute). So `if not justknobs_check(...):
  return` is folded to its **trace-time** value: when the knob is ON, the guarded body is ordinary
  trace-visible code, and the knob does not buy you a graph break. To keep a body out of the trace,
  gate it with an explicit `if torch.compiler.is_compiling(): return`, which leaves eager behavior
  unchanged. **Same hazard class**: `is_compile_supported._dynamo_marked_constant
  = True` (`torch/_dynamo/utils.py:5354`).
- **NEW 2026-09-27 (#198750/#198755, anijain2305, OPEN DRAFT - TENTATIVE): BUILDING THE TRACE-RULE MAP
  IS AN IMPORT-TIME SIDE EFFECT THAT PULLS IN OPTIONAL DEPENDENCIES.** `get_torch_obj_rule_map()`
  resolves EVERY string in `torch_name_rule_map` to its object, importing the defining module if
  necessary - **and the map is first built while Dynamo itself is being imported**, because
  `substitute_in_graph` checks each polyfill against it. So Dynamo's own polyfill-registration
  decorator forces the whole table to resolve at import, dragging in `torch.distributed.tensor` (for
  `DTensor.from_local`, ~80ms plus its op registrations) and `torch.onnx` - ~130ms together - into
  every `import torch._dynamo`, used or not. The proposed fix keeps entries whose module is not yet in
  `sys.modules` **pending per module** and adds them once the module appears; a lookup then costs
  ~0.24us because only ~5 modules are ever pending, and the cached builder returns the pending dict
  alongside the map so `cache_clear()` and the tests that patch in the uncached builder keep working.
  Measured: `import torch._dynamo` **0.70s -> 0.53s**. **The rejected alternative is the instructive
  part: deferring only the polyfill duplicate check does NOT work, because tracing calls the same map
  - DTensor would just be imported during the first compile instead.**
- **NEW 2026-09-27 (same stack): A TYPE CHECK AGAINST A LAZILY-IMPORTABLE CLASS MUST CONSULT
  `sys.modules`, NOT IMPORT.** The stated general principle: *an object cannot be a DTensor, an FSDP
  method or an ONNX function before its module has been imported*, so the check can look the module up
  in `sys.modules` and answer `False` when it is absent. **The counterpart hazard is the one to watch
  for in review**: `isinstance(x, torch.distributed.tensor.DTensor)` spelled inline in `builder.py`,
  `decorators.py` and `symbolic_shapes.py` **"only worked because something else had imported it"** -
  a latent import-ordering dependency that becomes a live bug the moment a lazy-import change removes
  the thing that was importing it. Replaced by a new `torch._utils._is_dtensor`. Likewise the
  `EQUALS_MATCH` guard imported `placement_types` just for its list of allowed types, and the FSDP
  guard unpickler must import `get_cls_to_fsdp_cls` ITSELF because it can run in a fresh process.
  **RULE: when making an import lazy, the audit is not "who imports this" but "who ASSUMED someone
  else imported this".**
- **NEW 2026-08-26 (#185528, jansel): `torch._dynamo` is itself skiplisted, so Dynamo graph-breaks inside
  its OWN public helpers when user code calls them.** Newer torchvision `roi_align` calls
  `torch._dynamo.utils.is_compile_supported(input.device.type)` to choose between the Python path and the
  custom-op path; because `torch._dynamo` is on the skiplist, Dynamo treated that helper as skipped and
  inserted a graph break, which is a large part of the torchvision-pin graph-break regression. Fixed by
  teaching trace rules to represent that ONE helper as a user function with a **constant result** (it
  depends only on a constant device type plus runtime compiler support, so it can be evaluated at trace time
  and the result guarded) - deliberately NOT by broadening `torch._dynamo` inlining. Measured on
  vision_maskrcnn: **31 -> 27 graph breaks, 4 -> 3 unique, 112.5s -> 107.6s compile latency.**
  **Durable: any helper Dynamo exposes for user code to call is unreachable by tracing unless it has an
  explicit trace rule - "it is our own module" makes it MORE likely to graph-break, not less.** When adding
  a public `torch._dynamo.*` helper intended to be called from traced code, add the rule with it.
- trace_rules lookups return a `VariableTracker` subclass, not a bool; only
  `UserFunctionVariable`, `LocalGeneratorFunctionVariable`, `PolyfilledFunctionVariable` and
  `TorchInGraphFunctionVariable` are non-skip, everything else must be `SkipFunctionVariable`
  (asserted `if rule != SkipFunctionVariable: raise AssertionError`, trace_rules.py:4095-4096;
  classification block :4009-4023, `lookup_inner`-returned-None assert :4171-4173).
- Rule-map/module-list getters are `functools.cache`d; after mutating any
  `MOD_*LIST` call `trace_rules.clear_lru_cache()` or the change is invisible
  (`clear_lru_cache` trace_rules.py:4334-4339; the cached getters are
  `get_torch_obj_rule_map` :3095, `get_tensor_method` :3150, `get_legacy_mod_inlinelist` :3725,
  `get_mod_inlinelist` :3737, `get_mod_skiplist` :3749, `get_ngb_suppress_inlinelist` :4099,
  `dynamo_dir` :4114 - note `get_mod_skiplist` is NOT cleared by `clear_lru_cache`).
- MOD_INLINELIST / BUILTIN_INLINE_WHEN_CALLED apply only when
  `is_inlined_call=True`: the same function is skipped as a top-level PEP-523
  frame but inlined when called mid-trace (`check_file` trace_rules.py:3853, `is_inlined_call` gates
  at :3860 and :3862; explanatory NOTE :3937-3939).
- Skips are non-recursive: skipping frame f1 does not skip its callees; each is
  re-checked (trace_rules.py:101-105,3624-3630). This is distinct from `SkipFrame`
  full-eager fallback.
- **NEW 2026-09-23 (#186168, jansel, `33797020d6c`, verified at 97028c93ae8): A PYTHON CONTEXT MANAGER
  MUST NEVER APPEAR IN THE IN-GRAPH FUNCTION ALLOWLIST, AND THE SYMPTOM POINTS AT THE WRONG THING.**
  `torch.random.fork_rng` was classified as an in-graph torch function - not a valid lowering target,
  because it is a context manager. Proxying the call made FX try to convert its PYTHON arguments into
  graph arguments, so a `set` of devices died with `NotImplementedError: argument of type: <class
  'set'>`, surfacing as an `InternalTorchDynamoError` **before Dynamo could trace the context-manager
  body at all** - i.e. before `fork_rng` could even branch on its own `enabled` argument. **The error
  names the ARGUMENT TYPE, so it reads as "FX does not support sets" when the actual defect is the
  misclassification.** Any in-graph-allowlist entry whose failure mode is an FX argument-conversion error
  on an ordinary Python container is a candidate for the same mistake. The fix is a ONE-LINE DELETION
  from the non-C-binding allowlist (`grep -n fork_rng torch/_dynamo/trace_rules.py` now returns nothing),
  routing the call through the normal Python/context-manager path and keeping the `set` in Python. Fixes
  #139603; regression test `test/dynamo/test_repros.py -k test_fork_rng_with_set_devices`, which uses
  `enabled=False` so it exercises CUDA device values without requiring CUDA.
- `config.dont_skip_tracing` does not override Skip for most `torch/_dynamo`
  files; already-non-Skip functions remain traceable and the Dynamo test file is
  exempt (`lookup_inner`, trace_rules.py:4205-4229).
- allow/disallow/substitute/nonstrict decorators key on `id(obj)` identity, so
  only the exact decorated object matches (trace_rules.py:3200-3250,3373-3390).
- Decorator id()-set mutations (allow/disallow/substitute/nonstrict/leaf) are
  consulted live and do NOT need `clear_lru_cache()` (unlike MOD_*LIST). Only
  allow/nonstrict/leaf register `weakref.finalize` to drop the id on GC
  (`decorators.py:217-221,264-269,728-732`); disallow has no finalizer, and
  substitute has explicit private test cleanup (`decorators.py:1019-1038`).
- `forbid_in_graph` is a hard error (not a graph break) if the fn is seen while
  tracing (`_dynamo_forbidden` -> trace_rules.is_forbidden, trace_rules.py:3394-3396;
  enforced symbolic_convert.py:1819-1820); `disallow_in_graph` is the graph-break variant.
- **`torch.compiler.is_dynamo_compiling()` and friends are CONSTANT-FOLDED to `True` at trace
  time, so a "am I tracing?" predicate cannot distinguish tracing from executing.**
  `tracing_state_functions()` (variables/torch.py:350) maps
  `torch.compiler.is_dynamo_compiling`/`is_compiling`, `torch._utils.is_compiling`,
  `torch._dynamo.external_utils.is_compiling` -> `True` (:361-365), and
  `handle_tracing_state_functions` (registered :1128-1129) returns that constant via
  `VariableTracker.build(tx, tracing_state_functions()[self.value])` (:1158).
  `torch.compiler.is_exporting` is the ONE exception - it is re-read dynamically by calling
  `torch.compiler.is_exporting()` at trace time (:1156-1157) because the cached dict always says True.
  [11-07] It used to read `torch.compiler._is_exporting_flag`, which the #202198 reland deleted.
  These six also call `tx.mark_inconsistent_side_effects()` (:1143-1153).
  **The footgun (real casualty, #191507, landed 08-12 f6a3fb82a08, Simon Layton):** a dispatch
  helper whose Python body is `return False` and which branches on
  `is_dynamo_compiling()` bakes the folded `True` into the compiled frame; that frame can still
  be RUN eagerly later, and if the taken branch re-enters the same dispatcher it recurses
  (`RecursionError`). The fix is a thread-local re-entrancy guard, not a smarter predicate -
  trace-time behavior must stay folded. Corollary: `is_compiling()`-gated code is guaranteed
  to be dead in the captured graph, so it can never be used to implement eager-only fallback.
- **`torch/_subclasses` is in `MOD_SKIPLIST` (trace_rules.py:3671, list at :3637), so calling
  `is_fake()` on a traced path COSTS GRAPH BREAKS.** Measured in #191507: keying a dispatch
  branch on fake-ness instead of the re-entrancy guard reintroduced 5 graph breaks that
  #186388 had removed (0 with the guard) on
  `test_device_context_matmul_avoids_native_bmm_router_graph_break`. Reach for a tracing-state
  flag or a thread-local, not `is_fake`, when a hot eager path needs to know.

- **[11-17, #202149] Code that guard construction itself mutates must not be traced.** Base
  `weakref.finalize` code (registry ops, `detach`, `__call__`, property accessors) is an exact-code
  Skip at frame entry and when inlining (`torch/_dynamo/trace_rules.py:4073`): building guards
  registers finalizers in the same process-wide registry, so a traced snapshot fails same-frame guards
  or replays stale registry contents over new finalizers. `fullgraph=True` rejects such calls by design,
  and the graph-break hint deliberately omits `dont_skip_tracing` (`symbolic_convert.py:6148`).

## Higher-order operators
- **NEW 2026-09-23 (#185738, jansel, `0b024469902`, verified at 97028c93ae8): A CAPABILITY DEFAULT IS A
  POLICY DECISION FOR EVERY SUBCLASS YOU HAVE NOT MET. HOP SUBGRAPH ALIAS/MUTATION SUPPORT IS NOW
  OPT-IN.** `speculate_subgraph` (variables/higher_order_ops.py:2055-2056),
  `speculate_subgraph_with_auto_output_flattening` (:1680-1681) and
  `TorchHigherOrderOperatorVariable` (:2325-2326) all default `supports_input_mutation` and
  `supports_aliasing` to **`False`**. Before this they defaulted to `True`, so every caller AND every
  wrapping-HOP subclass inherited permissive semantics unless it explicitly opted out - meaning a HOP
  that implements no mutation or aliasing semantics could **silently capture an invalid body graph**.
  Transparent wrappers opt in by name (`wrap`, `flex_gemm`, checkpoint, `dynamo_bypassing_wrapper`,
  set-grad/autocast wrappers, `autograd.Function`). **THREE GENERALIZABLE PARTS:**
  (a) **A two-valued permission could not express flex attention's rule, so a THIRD capability exists.**
  `supports_input_input_aliasing` (:1488, default `False` at :1751/:2087) allows read-only lifted
  captures that are views sharing storage while still forbidding outputs that alias inputs or each
  other; it reaches `SubgraphTracer.has_aliasing(allow_input_input_aliasing=...)`
  (:1522-1524 -> output_graph.py:5215, branch :5228) and is enabled at three sites: scan's `supports_input_input_aliasing=True` (variables/higher_order_ops.py:3396, #199688) plus two flex-attention sites, both spelled
  `supports_input_input_aliasing=(fn_name == "mask_fn")` (:4871, :5163 - forward and direct-backward
  tracing). **When a capability boolean needs an exception for one callee, the fix is a narrower named
  capability, not widening the existing one.**
  (b) **THE NON-`fullgraph` ARM OF A TIGHTENED REFUSAL IS A PERFORMANCE CLIFF, NOT AN ERROR.** Under
  `fullgraph=True` a violation raises; under ordinary compilation Dynamo graph-breaks and flex attention
  **falls back to eager dense attention, which can materialize the full scores matrix**. So the blast
  radius of tightening a HOP capability is an OOM or a throughput regression reported by a user, not a
  test failure - and `fullgraph=False` users, the majority, are the ones who feel it. Budget a dashboard
  watch, as with any default flip (cf. #185902).
  (c) The capability arguments are **keyword-only**, deliberately, so two adjacent booleans cannot be
  transposed at a call site. Also landed with it: `register_post_accumulate_grad_hook` on the sourceless
  path now graph-breaks rather than lowering through the ordinary hook HOP, because post-accumulate
  semantics cannot be preserved for an intermediate tensor without compiled autograd
  (variables/tensor.py:2394-2404); `Tensor.register_hook` keeps `supports_aliasing=True` (returning the
  incoming gradient unchanged is legal) but sets `supports_input_mutation=False`
  (variables/tensor.py:2435-2438). Fixes #149989. Detail in 20-subsystems/higher-order-ops.md.
- **NEW 2026-08-26 (#193254, aperson30, verified at 610343e5aca): a proxy derived from a root-level graph
  input MUST be created on `root_tracer`, because a SIBLING subgraph is never an ancestor of another.**
  `VariableBuilder.wrap_symfloat` tensorifies an unspecialized Python float as a root-level graph input and
  then calls `.item()` to get a SymFloat proxy back - but it created that proxy via
  `output.create_proxy`, i.e. on **whatever `SubgraphTracer` happened to be active**, rather than on
  `root_tracer` like the input it derives from. Dynamo caches per-source VTs frame-wide in
  `OutputGraph.variable_tracker_cache` (output_graph.py:886, `dict[Source, VariableTracker]`, cleared at
  :3933) **keyed only by source**, so if the float is first seen while
  tracing a HOP body (e.g. a `torch.utils.checkpoint` region), the cached VT's proxy belongs to that
  subgraph forever. When a sibling HOP call later needs the same cached VT - the same `nn.Module`
  checkpointed at a second call site - `SubgraphTracer.lift_tracked_freevar_to_input` walks the parent chain
  looking for the proxy's tracer, **never finds it (siblings are not ancestors)**, reaches the true root and
  calls itself on the root, hitting `AssertionError: lift_tracked_freevar_to_input should not be called on
  root SubgraphTracer`. **Generalizable: a frame-wide VT cache and a per-subgraph proxy owner are
  incompatible unless the proxy is owned by the ROOT.** Any cached-across-the-frame VT must carry
  root-owned proxies. **Verified 2026-08-28: #193254's message claims it also downgraded that assertion
  to a graph break; that did NOT land** - output_graph.py received only a 3-line pointer comment
  (:4777-4779) and the branch is still `raise AssertionError` (:4780-4783), so any other path into this
  invariant violation remains a hard crash. The landed fix is narrow: `wrap_symfloat` now builds the
  `.item()` proxy on `root_tracer` (variables/builder.py:4093, rationale :4083-4090); test
  test/dynamo/test_activation_checkpointing.py:2978.
- **NEW 2026-08-26 (#193254): `torch.autocast`'s weight-cast cache is process-wide and keyed only by
  `(tensor, dtype)`, which makes two sibling compiled checkpoint regions disagree about how many casts
  happened.** The second call's forward can HIT the cache (skipping a dtype cast) while its independently
  re-entered recompute context is COLD and performs it, so `torch.utils.checkpoint`'s SAC
  invocation-count consistency check between forward and recompute fails with
  `RuntimeError: aten._to_copy.default invocation index N encountered during backward but not found in
  storage`. Confirmed NOT reproducible in plain eager `torch.utils.checkpoint` with the same weight-sharing
  pattern - **it is specific to Dynamo-compiled checkpoint HOP regions**. **STILL UNFIXED in main as of
  3b1f7173e56**: #193254's proposed fix - disable the autocast weight-cast cache for
  the duration of a compiled checkpoint region in `tag_activation_checkpoint_impl`, sound because
  `checkpoint()` snapshots `torch.is_autocast_cache_enabled()` at call time and replays it for recompute -
  did NOT land; `torch/_higher_order_ops/wrap.py` is byte-identical to 58886e9b679. The tradeoff that
  presumably sank it: it would apply to ALL compiled checkpoint regions under autocast, not only the
  weight-sharing shape that triggers the bug. General shape: **a process-wide cache keyed on values, consulted from two contexts
  that must agree on op COUNT, is a correctness hazard, not just a perf optimization.**
- HOP body capture is all-or-nothing: any `Unsupported` inside a body re-raises
  out of `speculate_subgraph` (def variables/higher_order_ops.py:2055;
  `except Unsupported as ex` :2243 -> `raise ex` :2256); there is no
  partial-subgraph + resume for HOP bodies (unlike ordinary graph breaks).
- HOPs with `_ALLOW_FALLBACK_TO_EAGER=False` (cond :2451, switch :2680,
  while_loop :2978, while_loop_stack_output :2998, associative_scan :3017, scan :3249,
  map :3547, flex_gemm :4229, hints_wrapper :4317, strict_mode :4452, invoke_subgraph
  invoke_subgraph.py:1244; HOP lines verified at `29e8991c6c1`) turn a body graph break into a hard
  `UncapturedHigherOrderOpError`, never a silent eager fallback. The exception is tagged and
  re-raised in `add_hop_context` (variables/higher_order_ops.py:2269; the flag is tested at
  :2303, and `UncapturedHigherOrderOpError` is constructed at :2316). **Verified 10-06: the
  flag is NOT mandatory.** The class-creation check (:2281-2284, run via `__init_subclass__` at
  :2336-2338) fires only on an EXPLICIT `None`. The base class default is `True` (:2330), so a
  new HOP VT that forgets the flag silently FALLS BACK to eager. Set it deliberately when
  adding a HOP.
- Entering a subgraph bumps the thread-local scope id (`enter_new_scope`,
  output_graph.py:1689; `current_scope_id.py`: `current_scope_id` :28,
  `enter_new_scope` :36); cross-scope mutation of any outer object then fails
  `is_side_effect_safe` and graph-breaks (base.py:301).
  **CAVEAT (re-verified 2026-08-13): `check_allowed_side_effect` (side_effects.py:505)
  consults three named allow-predicates BEFORE any scope reasoning**, so "no side
  effects in a subgraph" is the default, not an absolute:
  `AutogradFunctionContextVariable` is always allowed (:501-502, "people do things
  like `self.dim = dim` inside autograd.Function"),
  `should_allow_externally_visible_side_effects_in_subtracer()` (:503) and
  `should_allow_side_effects_in_hop()` (:468) each allow-and-RECORD (the latter is
  `SubgraphTracer.allow_side_effects_in_hop`, output_graph.py:4272, set by
  invoke_subgraph/AC), and `is_reconstructing_generator()` (side_effects.py:484) hard-`unimplemented`s
  with an admitted tensor-mutation gap in its own comment. The recording is what lets
  escaping intermediates become extra graph outputs rather than being dropped.
- Any outer value used inside a subgraph is auto-lifted to a placeholder
  recursively up the tracer chain (`maybe_lift_tracked_freevar_to_input`,
  output_graph.py:4837 def, :4409 call, recursive self-call :4851, delegating to
  `lift_tracked_freevar_to_input` at :4853); `lift_tracked_freevar_to_input`
  is never valid on the root tracer (def :4774, `if self.parent is None: raise AssertionError`
  :4780-4783). Body-input order = explicit args then lifted freevars
  in lift order (`move_lifted_freevars_phs_to_end`, higher_order_ops.py:1428).
- Auto-flatten HOPs keep the Python output VT separate from `graph_output_vts`
  (only tensor/symint/customclass fx outputs); do not assume fx graph outputs
  mirror the Python return structure (`overwrite_tensor_vt_proxy`
  variables/higher_order_ops.py:336; sibling `overwrite_tensor_vt_requires_grad` :318).
- **invoke_subgraph reuse eligibility requires a SOURCE for anything not compared structurally.** Leaf
  tags are `TENSOR`/`SYMNODE`/`CONSTANT`/`OBJECT` (`classify_vt`,
  variables/invoke_subgraph.py:206; enum :174-178). `OBJECT` records NO metadata
  (`(InputTag.OBJECT, None)`, :580) - safety comes entirely from re-evaluating the guards on that object's
  source, so a SOURCELESS object is ineligible and the region retraces. Sourceless nn.Modules were
  historically accepted with no checking at all; #192003 (landed 2026-08-06) closed that.
- **A reuse/cache key over constants must include the TYPE, not just the value**
  (`(type(vt.value), vt.value)`, variables/invoke_subgraph.py:578). `Mode.ADD == 1` and `True == 1` compare
  equal, but an `isinstance()` inside the region traces differently for each, and a value guard cannot catch
  a type change that alters the trace.
- **An intersection-based read-set/write-set check is only correct if both sides record the SAME source
  spelling.** invoke_subgraph reuse gates on `mutated_sources & traced_sources`; `store_global` must pass an
  explicit `mutated_source=GlobalSource(name)` (side_effects.py:717, param :556) because `store_attr`'s
  default `AttrSource(item_source, name)` would record a nonexistent `G.G` - `gvar` is a per-global sentinel
  holder whose own source already names the global. Read side records the same `GlobalSource(name)` in
  `load_global` (:677-691). Corollary: **a MISSING record is a silent wrong answer, not a missed reuse**,
  because an empty intersection reads as "no mutation, safe to stamp out". Known still-incomplete paths in
  `main` (#192009 open): `side_effects.load_attr` and source-cache HITS in `LazyVariableTracker`.

## Recompilation / caching
- **A PYTHON HANDLE TO A C++ CACHE ENTRY MUST OWN WHAT IT POINTS AT, BECAUSE `reset()` FREES ENTRIES WHILE PYTHON
  STILL HOLDS THEM.** NEW 2026-10-21 (#200780, alexmalyshev, `c2d59a3c159`). The getters
  `_debug_get_cache_entry_list`, `_get_cache_entries_for_region` (called on EVERY recompile) and
  `_debug_get_precompile_entries` (`torch/csrc/dynamo/extra_state.cpp:499`, `:520`, `:585`) handed out pybind
  `reference`-policy wrappers, which dangle after `torch._dynamo.reset()` even on one thread. They now return
  owning copies. A copy has no owner, so its destructor must not touch the guard manager's back-references, and
  identity moved to `_CacheEntry.__eq__`/`__hash__` (`torch/csrc/dynamo/init.cpp:503-504`), which compare the
  source entry plus `compile_id` so a new entry at a freed address is not "equal". RULE: compare cache entries
  with `==`, never `is`. Any new getter over `ExtraState` returns copies. _(UPDATED 11-18: since #201685 (`7c526b51214`) copies
  compare and hash by `CacheEntry::serial`, a per-entry number assigned once from an atomic counter and never reused
  (`torch/csrc/dynamo/cache_entry.cpp:12`, `:25`, `py_equal` `:56`). The getters copy under `CodeLock`.)_
- **WHEN TWO CACHED GRAPHS BOTH ADMIT AN INPUT, CACHE ORDER (NOT SPECIFICITY) PICKS THE ONE THAT RUNS.** NEW
  2026-10-22 (re-verified at `e04a100be42`):
  - The C `lookup` returns the first passing entry: precompile entries first, then the region bucket, then `-1`
    (`torch/csrc/dynamo/extra_state.cpp:361-404`).
  - Under `use_lru` (on for GIL builds, off for free-threaded ones) a hit moves to the front (`:396-398`).
  - So a re-execution of the same frame within one step can match a different graph from the first call, if some
    other call hit that graph in between. Activation-checkpoint recompute is the sharp case: it can surface as a
    `CheckpointError` with different saved tensors (`torch/utils/checkpoint.py:1115` cites #166926). Duck sizing
    makes overlapping admission sets more likely.
  - RULE: correctness must not depend on which admitting entry runs; when a consumer needs it,
    `torch._C._dynamo.eval_frame._set_lru_cache(False)` is the existing knob. recompilation.md "Entry order".
- **NEW 2026-09-23 (#191143, guan404ming, `410f3ce631a`, verified at 97028c93ae8): AN OP THAT REALIZES A
  LAZY CONSTANT INSTALLS A VALUE GUARD, SO THE CONSTANT RECOMPILES EVEN IF THE RESULT IS NEVER USED.**
  Bitwise and comparison ops on lazy constants forced realization and a value guard; `and_`, `or_`,
  `xor` and the six rich comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`) joined `add`/`sub`/`mul` in
  `_COMPUTED_LAZY_CONSTANT_OPS` (now `_COMPUTED_LAZY_CONSTANT_OPS_BY_ARITY`, variables/builtin.py:293-326), so the
  result stays a `ComputedLazyConstantVariable` and is only realized on demand (`_try_computed_lazy_constant`,
  :331-339). _(UPDATED 10-17: no longer binary-only - #191144 `ef5e1055583` keyed the set by arity and added
  unary `neg`/`pos`/`abs`/`not_`/`len`/`bool`, plus `min`/`max` at arity 2; `invert`/`str` stay excluded because
  `SymNodeVariable` lacks the slots.)_ _(UPDATED 10-27: #198988 `fdc500a6456` added unary `invert`/`str` -
  `SymNodeVariable.nb_invert_impl` now exists (`variables/tensor.py:3490`, `-x - 1` for int), and a symbolic `str`
  operand is SPECIALIZED on realization (`evaluate_expr`, `variables/lazy.py:109`) rather than re-dispatched. #198992
  `3f71aaf1446` added `truediv`/`floordiv`/`mod` with a reject check in `ComputedLazyConstantVariable.create`
  (`lazy.py:611-620`): the divisor must NOT be an unrealized lazy (so its value is guarded and cannot become 0 on a
  later call), and int truediv / int-by-float are refused (float conversion can overflow).)_ **The set is
  deliberately NOT "all pure operators": a value-RAISING op may join only with a create-time reject check that
  rules out every raising input on later calls, because runtime recompute escapes the traced handlers**
  (comment at :311), i.e. laziness is only sound for an op whose deferred re-execution cannot raise outside
  Dynamo's observation - #198992 meets that by forcing the divisor to be guarded. Part of #187590. **The
  generalizable form: guard installation is a side effect of REALIZATION, so the cheapest recompilation
  fix is often to defer realization rather than to weaken the guard.**
- **A VALUE THAT SOMETHING DOWNSTREAM RESOLVES AGAINST AMBIENT STATE MUST BE RESOLVED *BEFORE* IT ENTERS
  A CACHE KEY - OTHERWISE THE KEY AND THE CACHED VALUE ANSWER DIFFERENT QUESTIONS.** NEW 2026-09-20, off
  #197583 (aorenste, `fcf83530da9`). An index-less accelerator device (`torch.device("cuda")`) means "the
  current one", so it denotes a different physical device depending on ambient state. The FakeTensor
  dispatch cache **hashed such an argument verbatim** while the stored output went through
  `FakeTensor._normalize_fake_device` (`torch/_subclasses/fake_tensor.py:1859`), which resolves it to the
  current index. **The key therefore said two calls were the same when their outputs differed**, and a
  `zeros(..., device="cuda")` traced while `cuda:0` was current was served to one traced while `cuda:1`
  was - surfacing much later as a spurious `Tensor device mismatch`. Fixed by factoring the resolution
  into `_pin_device_index` (`:136`) shared by `_normalize_fake_device` (`:1306`) and the key build
  (`:2459`), **so the two cannot drift apart again** - one helper, not two call sites that happen to
  agree. Two properties worth generalizing. (a) **No recompile and no Dynamo-level cache hit is
  involved**: two *distinct functions* reproduce it, which is why no recompilation test could see it.
  (b) The new helper **deliberately omits `init_gpu_context`**, which the normalize path runs - "it
  allocates a real tensor and has no business running while a cache key is built": when you factor a
  resolution out for reuse in a key, audit it for side effects the value path tolerated. Same family as
  "a guard the cache prunes is not a guard": the defect is in the key, not in the check.
- **A GUARD IS ONLY LOAD-BEARING IF THE CACHE KEY CAN SEE WHAT IT GUARDS. A guard the cache PRUNES is not a
  guard; it is a comment - and the resulting failure is a SILENT WRONG ANSWER, not a miss.** (NEW
  2026-08-28, off #195040, jansel, `e35ffeb6c3c`, fixing #194976. Landed in
  `torch/fx/passes/_tensorify_python_scalars.py`, i.e. OUTSIDE `torch/_dynamo`.) The concrete instance:
  under `specialize_float=False` a Python float argument becomes a 0-d tensor input plus an `item()` call
  producing a backed SymFloat. When SOME uses of that symbol were tensorified (the backward's
  `gt`/`lt.Scalar`) but another LIVE use was not (`clamp_min`/`clamp_max.default`), the final sweep burned
  the current hint into the joint graph via `guard_scalar` and skipped the `TensorifyState.specialize` +
  restart path, because the symbol was already in `tensorified_symbols`. **`guard_scalar` there installs
  only a ShapeEnv guard over a symbol that is not a placeholder symint, and `AOTAutogradCache`'s
  `get_pruned_guards` drops exactly that** - while the FX graph, which IS the cache key, is byte-identical
  for any float value. The next call with a different float therefore hit the poisoned entry and silently
  computed with the stale constant, in forward AND backward.
  **Two durable generalizations, both bigger than the one pass:**
  1. **A correctness argument that ends at "we installed a guard" is incomplete.** It must also establish
     that the guard SURVIVES to the layer that decides cache reuse. Two independently-correct components -
     a pass that installs a precise guard, and a cache that prunes guards it cannot evaluate - compose into
     a wrong answer, and neither one's tests can see it.
  2. **The rejected fix is the reusable insight:** making AOTAutogradCache KEEP such guards is not viable,
     because the float lives INSIDE a tensor input and is simply unavailable to guard evaluation at cache
     lookup time. When a value is not reachable from the cache key, the only sound options are to make it
     part of the key (specialize + restart, which is what landed, at the cost of more recompiles) or to
     refuse to cache. **Choosing "precise but uncacheable guard" is choosing to be wrong on the second
     call.**
  Cheap detector for this class: a guard whose subject is not a placeholder symint / not reachable from the
  explicit inputs. Note this is the same shape as bobrenjc93's precompile guard-provenance work,
  which distinguishes guards reachable FROM an input from guards over the ambient environment - one layer
  up, and for a different cache.
- Callback tri-state: `None` = Dynamo disabled, `Py_False` = run-only (check
  cache, never compile), a callable = full compile (`RunOnlyContext`
  eval_frame.py:1576, `DisableContext` :1588).
- Compilation is single-threaded: a process-wide `compile_lock` is held for the
  entire compile (convert_frame.py:2768; also acquired for the DDP path :2745).
- Dynamo never recompiles its own output: generated code objects are tracked in
  `output_codes` and skipped (convert_frame.py:275, checked :680, added :1910).
- Recompile-limit exhaustion has **THREE outcomes, not one**, and which one you get is not obvious from the
  call site. Verified at `29e8991c6c1`, `torch/_dynamo/convert_frame.py:2104-2136`: the limit first raises
  `Unsupported` ("Dynamo recompile limit exceeded"), which is then caught and re-dispatched -
  (1) `config.fail_on_recompile_limit_hit` -> `FailOnRecompileLimitHit`;
  (2) **`elif one_graph:` -> `FailOnRecompileLimitHit("Hard failure due to fullgraph=True")`**;
  (3) `else` -> `FrameExecStrategy(FrameAction.RUN_ONLY, FrameAction.RUN_ONLY)` (:2131-2135).
  **So `fullgraph=True` SILENTLY IMPLIES `fail_on_recompile_limit_hit`.** A `fullgraph` compile that outgrows
  the limit dies rather than degrading; the same code without `fullgraph` degrades to RUN_ONLY, i.e.
  the same failure wearing a clean log. Note (3) is **RUN_ONLY, not SKIP**. Two limits exist because ID_MATCH guards on nn
  modules inflate the cache (`recompile_limit` 8, `accumulated_recompile_limit` 256; `cache_size.py:178-197`).
- **`torch._dynamo.config.recompile_limit` has NO environment variable, and the module's env surface is
  arbitrary enough that guessing one is a SILENT no-op.** Verified at `cdd22ade294`: `recompile_limit = 8` is
  a plain module-level int (`torch/_dynamo/config.py:121`) with no `Config()` wrapper. The module has exactly
  **two** declarative `Config(env_name_*)` hooks - `automatic_dynamic_local_pgo`
  (`env_name_force="TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO"`, :862-867) and `run_gc_after_compile`
  (`env_name_default="TORCH_DYNAMO_RUN_GC_AFTER_COMPILE"`, :908-913) - plus **29 raw `os.environ.get(...)`
  reads evaluated at MODULE IMPORT TIME** (`suppress_errors` :275, `disable` :286, `capture_scalar_outputs`
  :373, `caching_precompile` :759, ...), which are frozen once `torch._dynamo.config` is imported and so
  ignore anything set afterwards. **There is no naming convention to infer from.** Setting
  `TORCHDYNAMO_RECOMPILE_LIMIT`, `TORCH_DYNAMO_RECOMPILE_LIMIT` or `TORCHDYNAMO_CACHE_SIZE_LIMIT` leaves
  the limit at 8, and nothing warns. **RULE: before telling anyone to set a Dynamo
  knob by env var, grep `torch/_dynamo/config.py` for that specific name; for anything without a hook, code
  (`torch._dynamo.config.X = ...` before the first compile) is the only mechanism.** Re-derive the counts
  rather than quoting these.
- `suppress_errors` defaults **False** (`config.py:275`). Setting it True silently
  degrades a hard compile error to a skipped/eager frame; `Unsupported` and
  `UserError` are soft failures and take that path regardless
  (`convert_frame.py:2437-2484`, fallback `:2569-2571`) - a footgun for silent
  perf loss.
- `set_stance` cannot be called inside a compile region (`_dynamo_forbidden`,
  eval_frame.py:242; decorators.py:157,176); `force_backend` requires
  stance=="default" (decorators.py:166-167). `patch_dynamo_config` only patches keys
  in `_allowed_config_patches` with safe-constant values (decorators.py:1654-1684).
- **A MISSING Python meta function on an `out=` overload presents as a RECOMPILATION bug, not as a
  meta bug.** When only the functional overload has a meta (e.g. `aten.max.dim` registered but
  `aten.max.dim_max` not), FakeTensor cannot propagate symbolic shapes to the `out` tensors, so the
  outputs specialize to concrete sizes, the frame recompiles on every new input shape, and it then
  exhausts `recompile_limit` and falls back to eager entirely - losing compilation with no error.
  Fixed for max/min/topk by registering the existing metas for the out overloads via `@out_wrapper`
  (`torch/_meta_registrations.py:1144`, `:1161`, `:8217` - each `register_meta` now lists BOTH
  overloads), mirroring the pre-existing `kthvalue` and `bmm.out` registrations. Landed as #187952,
  measured 8 -> 2 recompiles (~0.34s -> ~0.10s). **Diagnostic rule: an unexplained per-shape recompile
  on an `out=` call is a meta-COVERAGE question before it is a dynamic-shapes question.** Still open
  for `linalg.norm` and `cholesky` through a different mechanism (CompositeImplicitAutograd `out=`
  overloads) - #135859.
- **Uneven compilation across RANKS can hang a collective, and it presents as an NCCL timeout.** A rank
  that is compiling does not post its next collective while its peers do. `config.enable_compiler_collectives`
  states the same constraint for its own collectives: all ranks must compile at the same time, or "you will
  likely deadlock NCCL and encounter a NCCL timeout" (`torch/_dynamo/config.py:826-835` at `66e1182da36`).
- **A monotonically-incrementing plain Python int attribute on an `nn.Module` is a guard that can never
  hold twice.** Dynamo specializes int members of an `nn.Module` BY VALUE, so a step counter forces a
  recompile on every call and eventually the eager fallback. `config.allow_unspec_int_on_nn_module=True`
  lets such ints be unspecialized; its comment names the step-count case (`torch/_dynamo/config.py:396-403`
  at `66e1182da36`). **When diagnosing recompiles, first ask whether any guarded value is guaranteed to
  differ every call** - that class is invisible to a hit-rate statistic because the rate is exactly zero
  for a structural reason.
- **A compile-scoped resource adjustment must be re-applied at every phase that builds comparable graph
  volume; `_compile` covers only the forward.** #193289 raises CPython's gen2 GC threshold for the
  duration of a compile, and applies it in TWO places for exactly this reason - Dynamo's `_compile`, and
  **lazily lowering the backward, which runs later and outside that scope and builds as much graph as the
  forward did.** Named as deliberately NOT covered and left for follow-up: `fullgraph_capture` (what
  `torch.export` uses, bypassing `compile_inner`), `compile_fx_aot` for AOTInductor, and compiled
  autograd's capture. Three further durable facts from that PR: **`run_gc_after_compile` does not cover
  this** - it calls `gc.collect(1)`, generations 0 and 1 only, and frees nothing from gen2; **deferring
  beat suspending**, measured - an earlier prototype that suspended gc per compile and forced a collect at
  the end was **4s slower than doing nothing**; and the knob is silently inert on free-threaded builds,
  which never read `threshold2` and whose collector is not generational (default `None` there, the same
  condition `run_gc_after_compile` gates on). Cost is +45MB / +1.3% max RSS for -7.4% compile time
  (43.48s -> 40.25s, no overlap between the two sets); opt out with
  `config.gc_gen2_threshold_during_compile = None`. **And the attribution is worth keeping: this is not
  dynamic-shape overhead.** A `dynamic=False` compile of the same model still spends 2.63s in gc; dynamic
  shapes make it worse on BOTH multipliers rather than causing it - more allocation (520 gen1 collections
  vs 446, so gen2 falls due more often) and a larger live heap per collection (264ms vs 169ms), because
  symbolic shapes add ~1M SymNode and sympy objects a static compile never creates.
- **Guard evaluation can run Python, so the cache entry being checked can be invalidated mid-walk.** NEW 2026-11-02,
  **Tier: LANDED 2026-11-01** (#199820, itamaro; `cc23663e409`, `torch/csrc/dynamo`).
  Lambda guards (`AUTOGRAD_SAVED_TENSORS_HOOKS`, `FX_ANNOTATION`, a user `__eq__` behind `EQUALS_MATCH`) execute Python
  during `lookup()`; cyclic GC or a dropped last reference can then fire an ID_MATCH `weakref.finalize` ->
  `CheckFunctionManager.invalidate` (`guards.py:6794`) on the very entry being evaluated, freeing its `RootGuardManager`
  under the C++ walk ("pure virtual method called"; hit reliably on Python 3.14's GC timing). Two-part rule, both in
  `lookup_in_list` (`torch/csrc/dynamo/extra_state.cpp:128-180`): (a) hold a strong reference to the guard manager for the
  whole evaluation; (b) after evaluation, if `cache_entry.guard_manager` is no longer the held object, the entry was
  invalidated, and invalidation also spliced it to the BACK of the list, so the forward scan would skip every entry it
  had not reached yet and could return the dead entry (code `None`) as a hit -> recompile. So it **rescans from the
  start** (`:169-175`); each entry is invalidated at most once, so this terminates. **Review rule:** any rewrite of the
  lookup walk must preserve both the keepalive and the "skip an entry invalidated during its own check" semantics.
  _(UPDATED 11-18: #201685 (alexmalyshev, `7c526b51214`) LANDED that rewrite and kept both properties in a new form.
  `lookup_in_list` and its rescan are gone. (a) `snapshot_cache` (`extra_state.cpp:385`) copies candidates under `CodeLock`, each
  holding a reference to its guard manager and `diff_guard_root_mgr`, so `invalidate` cannot free a root mid-check. (b) Guards
  run on the snapshot (`lookup`, `:466-498`). On a pass, `commit_hit` (`:219`) re-finds the live entry by `serial` and
  rejects it if it is gone or its code is no longer a code object, so an entry invalidated during its own check is skipped
  and the walk continues with the next candidate. The serial, not the guard manager, identifies the entry, because one
  callback can return the same guard manager for several entries.)_

## Backends
- Backend contract is `(fx.GraphModule, list[Tensor]) -> CompiledFn`;
  `example_inputs` are FAKE tensors unless the backend is
  `@fake_tensor_unsupported` (register_backend backends/registry.py:87,
  AotAutograd.__call__ common.py:85, fake_tensor_unsupported common.py:195).
- A user-supplied callable backend passes through `lookup_backend` unchanged and
  is never registered (registry.py:125); built-ins register lazily via import side
  effects on first `_lazy_import()` (registry.py:165); `register_backend` on a
  duplicate name is a hard error, keyed on `name` in `_COMPILER_FNS`
  (registry.py:110,113), and tags live in a separate `_BACKEND_TAGS` name-keyed
  dict (registry.py:84,114; #189251). Entry-point discovery is cached, so
  late-installed backends won't appear.
- **A device/backend capability probe that is `@functools.cache`d over a MUTABLE
  registry is import-order sensitive, and the memoized answer is permanent.**
  `has_triton(*, include_cpu: bool = False)` (`torch/utils/_triton.py:358`, `@functools.cache` :357 - and
  note the signature: **#195544 made it ACCELERATOR-ONLY by default**, skipping indexed names like
  `cuda:0` (dead code since #190326 deleted the in-tree aliases; see backends.md) and, unless `include_cpu=True`, the `cpu` interface, whose `is_triton_capable` returns True
  as of Triton 3.8's CPU backend, `torch/utils/_triton.py:375`) iterates
  `get_registered_device_interfaces()` (`torch/_dynamo/device_interface.py:933`) over the
  mutable global `device_interfaces` dict (`torch/_dynamo/device_interface.py:896`, written by
  `register_interface_for_device` :900-920 and seeded by `init_device_reg()` :951) as of #190324. A backend
  calling `register_interface_for_device`
  after anything has already called `has_triton()` is never observed. Same
  hazard class as the cached entry-point discovery above. `has_triton.cache_clear()`
  is the only reset (used by the PR's own tests).
  **SHARPENED 2026-08-28 (#194343) - the invalidation is now PARTIAL, which is worse than absent.**
  `register_interface_for_device` gained a `UserDefinedClassVariable._in_graph_classes.cache_clear()`
  (`torch/_dynamo/device_interface.py:918-920`) so that Stream/Event graph classification self-heals for a
  late-registered backend. **Nothing analogous clears `has_triton`.** So a backend registered after first
  use is now partially visible: Dynamo will put its Stream/Event classes in the graph, while
  `has_triton()` permanently answers as though the backend does not exist. **Diagnose "my out-of-tree
  backend is half-recognized" by asking WHICH cache was invalidated, not whether registration happened.**
  _(Citations verified at `534e665c772` on 2026-10-10. Since #190326 (09-08),
  Inductor's `GPU_TYPES` is a FOURTH registry snapshot, taken once at `torch._inductor.utils` import. Late
  registration is documented as unsupported (`register_interface_for_device` docstring).)_
- **A device qualifies for Triton only if `is_available() and is_triton_capable()`
  AND `raise_if_triton_unavailable()` does not raise - and the capability gate MUST
  precede the probe.** `CudaInterface.raise_if_triton_unavailable` raises
  `GPUTooOldForTriton` (an `_inductor.exc` type, NOT a `TritonUnavailableError`)
  for a sub-capable device, so probing before gating lets it escape `has_triton()`
  rather than yielding `False` (the gate-then-probe ordering and its in-code rationale are
  `torch/utils/_triton.py:289-317`, `_interface_has_triton`, split out of `has_triton` by #196260, which loops over it at `:374-378`; the raising site is
  `torch/_dynamo/device_interface.py:481-483`, `CudaInterface.raise_if_triton_unavailable` def :477).
  Base `is_triton_capable` returns `False` (def `torch/_dynamo/device_interface.py:201`, body `:206`) and
  **`MpsInterface` (class `:808`) / `TpuInterface` (class `:854`) do not define the method at all**, so
  registration alone does not qualify a device. Exactly four subclasses override the method - Cuda
  `:449`, Mtia `:619`, Xpu `:725`, Cpu `:795`. **The contract is now
  stated in the base docstring** (`torch/_dynamo/device_interface.py:265-276`): an implementation may raise
  a more specific error for a non-capable device, so a caller wanting only an availability answer must
  check `is_triton_capable()` first, and must ensure the `triton` package is present before calling.
  `has_triton()` also catches `TritonUnavailableError` SPECIFICALLY, not `RuntimeError`
  (`torch/utils/_triton.py:315-316`), so an unexpected error is not silently swallowed into "no Triton".
- **Capability checks that can run inside a compile worker must read device
  properties through `Interface.Worker.get_device_properties`, not
  `torch.<device>.get_device_properties`.** The `Worker` accessor serves out of the
  process-global `caching_worker_device_properties` populated before fork
  (`torch/_dynamo/device_interface.py:36`, filled :411-416 for cuda, :563-568 mtia, :682-687 xpu); the
  direct call touches the driver.
  `CudaInterface.is_triton_capable` used the direct call until #190324
  (def `CudaInterface.is_triton_capable` `torch/_dynamo/device_interface.py:449`, and the "Use the Worker
  API ... stays safe when called from spawn-based compile workers" comment it left behind is `device_interface.py:450-453`) - the bug was latent because the only hot
  caller had its own ad-hoc
  closure that used `Worker`. **Generalized footgun: when you delete an ad-hoc call
  site in favour of a "canonical" API, diff their semantics first - the ad-hoc site
  is frequently where a constraint (fork-safety, caching, ordering) was encoded.**
- The AOTAutograd backward compiler and the compiled graph are `disable()`d so
  Dynamo never re-traces generated code (common.py:106-113,162).
- AOT-generated backwards explicitly reject a second derivative through that
  backward (`torch/_functorch/_aot_autograd/runtime_wrappers.py:3689`). This does
  not prohibit tracing a first gradient into the compiled forward and then taking
  one outer backward; that opt-in pattern is exercised at
  `test/dynamo/test_aot_autograd.py:381`. See
  20-subsystems/autograd-support-boundaries.md for the support boundary.
- `TensorifyScalarRestartAnalysis` is a restart signal and must propagate out of
  any backend (`torch/_dynamo/backends/common.py:163`).
- DDPOptimizer is not a registered backend; it is injected only when
  `config.optimize_ddp` is set under a DDP module and needs the callback to
  support `_clone_with_backend` (convert_frame.py:2742-2766).

## Compiled autograd
- Compiled autograd is a SEPARATE capture (own ShapeEnv + FakeTensorMode,
  make_fx-style PythonKeyTracer, compiled_autograd.py:345-352), then re-invokes
  Dynamo forward on the resulting GraphModule under `_disable()`
  (compiled_autograd.py:1271-1289). It is NOT the OutputGraph/InstructionTranslator
  pipeline.
- While Dynamo compiles a CA graph, `in_compiled_autograd_region` is True and
  forward-Dynamo drops the AUTOGRAD_SAVED_TENSORS_HOOKS ambient guard
  (output_graph.py:1274-1279).
- Nested compiled autograd is unsupported (C++ mutex hard-errors,
  python_compiled_autograd.cpp:1167-1193); multithreaded autograd is force-disabled
  while enabled (compiled_autograd.py:1699).
- CA node shape meta is deleted before compile (compiled_autograd.py:1183-1189) -
  never trust CA node meta shapes. CA caching is a C++ node-arg trie, independent
  of Dynamo's guard/CacheEntry system.

## Polyfills
- A polyfill must be behaviorally identical to the original it replaces, including
  exact exception types/messages during tracing; divergence is a compile-only
  silent correctness bug (decorators.py:853-855).
- Registering a polyfill submodule requires listing it in BOTH
  `POLYFILLED_MODULE_NAMES` (loader.py:17-34) and the TYPE_CHECKING import block, and
  every `@substitute_in_graph` handler must be in its submodule's `__all__` (the
  loader iterates `__all__` to unregister the original) (loader.py:47). A submodule
  written with `@substitute_in_graph` but omitted from both (currently `heapq.py`)
  silently never loads.
- `can_constant_fold_through=True` executes the ORIGINAL C fn at trace time on
  const args; only valid for pure, side-effect-free fns
  (variables/functions.py:4186 `can_constant_fold_through`, consumed :4200).

## Graph deduplication
- OFF by default and fully gated by `config.use_graph_deduplication` (checks at
  output_graph.py:3623 and :4591). Runs post-tracing via `apply_graph_deduplication`
  (`dedup_pass` def :3616, called :3152) before `remove_unused_graphargs` (call :3182, def :3641), so it can
  add/remove graph inputs. [verified 10-09]
- Two nodes are "identical" iff same source `(filename, lineno, ip)` +
  `get_global_state_key()` + flattened arg example-values
  (graph_region_tracker.py:241-247); the fx target/op is NOT hashed directly.
  Un-picklable nodes are dropped (`NodeHashException`, :85).
- Refuses to rewrite regions with input mutation (graph_deduplication.py:144-149)
  or input/output aliasing (:160/:490); ordering preserved via
  `node_to_additional_deps` (:420) then `_stable_topological_sort` (hard-asserts
  on failure, :400). The mutation refusal is stricter than the invoke_subgraph HOP VT,
  which supports input mutation (`variables/invoke_subgraph.py:1245`). The emitted calls are
  NOT desugared by AOTAutograd (comment at `variables/invoke_subgraph.py:1247-1249`), which is
  why the aliasing refusal is load-bearing.
- The dedup pass emits `torch.ops.higher_order.invoke_subgraph` nodes directly via
  `graph.create_node` (graph_deduplication.py:167) - the one path where invoke_subgraph appears without
  HOP-tracer `speculate_subgraph` capture.

## PGO
- Persistence needs a `job_id` (or auto MAST name:version); without one nothing
  survives a process restart (pgo.py:602-625). Cache files are always per-rank
  (`format_cache_key` bakes in `dist.get_rank()`, :591); cross-rank dynamism is
  shared via compiler collectives at trace time (:572-588), not the cache.
- `CodeId` excludes filename and uses a content crc32 `file_hash`, so relocated
  code still matches but editing the file orphans the old profile (pgo.py:157-169).
- Frame-state merge is monotone toward dynamic: once a dim is `auto_dynamic` it
  never returns to concrete; a dimensionality change collapses size/stride to
  dynamic (`_merge_atom`, pgo.py:368-376).
- `put_code_state` writes only on compile success (incl. graph-break partials),
  skips when unchanged (convert_frame.py:2198-2210, pgo.py:974-981). With
  `config.automatic_dynamic_shapes=False` it overwrites instead of merging, so PGO
  stops promoting dims (pgo.py:528-537). Forced-static tensors (Parameters,
  nn.module properties) never enter frame_state - the forced-static early return
  (builder.py:5199-5212) precedes the `record_automatic_dynamic` call (:5215; verified 2026-10-03).
- `_CODE_STATE` is process-global and cleared in memory only by
  `torch._dynamo.reset`, which does NOT delete the on-disk pkl (pgo.py:1088-1093).
- **A value's PHYSICAL SOURCE NAME is a persisted, cross-process PGO KEY, not a debug string.** `torch/_dynamo/pgo.py`
  records and emits the physical source name unchanged, so any change to HOW a local is stored renames it and
  silently invalidates every profile keyed on the old name - the dynamic-shape whitelist stops matching, and the
  names written afterwards are the new physical form. For example, boxing resume-frame values (#185561) turns
  `L['x'][...]` into `L['__resume_frame_values'][N][...]`. Two
  consequences: **(a) a bytecode-layout or calling-convention change is a PGO-COMPATIBILITY change and must be
  priced as one** - a cold-cache CI run does not exercise a warm profile; **(b) fixing it in the CONSUMER is
  insufficient**, because the displayed name and the compiler's matcher would then disagree - the alias has to be
  preserved or canonicalized at the source, so both see the original local name. Any such change wants a CPU PGO
  regression test (for #185561's shape: a graph break followed by a `del`).

## Package / precompile

- **A SERIALIZED GUARD MUST MEAN THE SAME THING IN THE LOADING PROCESS. IDENTITY IS PORTABLE ONLY BY REFERENCE, AND A
  FUNCTION IS PORTABLE ONLY BY VALUE.** NEW 2026-10-14, off landed #198779/#198810/#198780 (bobrenjc93). Verified at
  `6bffbf41f5e`.
  - An `ID_MATCH`/`CLASS_MATCH`/`FUNCTION_MATCH`/`MODULE_MATCH` is serialized only when its object unpickles BY
    REFERENCE to itself (`_resolves_by_reference` `guards.py:5830`, `is_portable_identity_guard` `:5896`). The load
    rebuilds the check against the loading process's object. `<locals>` classes, unregistered modules, `wraps`
    wrappers and nested NamedTuples stay refused.
  - A `CLOSURE_MATCH` on a function is rewritten to `FUNCTION_CODE_MATCH`, which compares the code object plus the
    globals module BY VALUE (`:5778-5794`, applied `:6020-6037`). A helper changed between capture and serve FAILS
    the guard; a by-name identity rebuild would pass it silently.
  - The rewrite happens before the runtime guard manager is rebuilt, so a packaging compile's OWN runtime guard is
    the Python check.
  - A C method descriptor guard serializes only if its owner has `Py_TPFLAGS_IMMUTABLETYPE` (`:5399-5413`, #199881).
  - A new per-build `Guard` field must be reset in BOTH the `build_guards` loop (`:6318-6327`) and
    `to_portable_function_guard`'s `dataclasses.replace` (`:5778-5786`). Otherwise the rewritten guard carries stale
    state.
  - Guard-state pruning (#198780) may drop only attributes of objects whose unpickling reads back nothing but
    `__dict__` (`_pickles_from_dict` `:4709`). It must never touch anything reachable from a value a guard compares
    WHOLE (`_whole_compared_values` `:4797-4845`: `register_constant`/opaque values, tensor-subclass flatten
    contexts). A pruned copy never compares equal after load.
  - The `caching_precompile` filter (`:5956`) still drops every identity guard. **Two precompile paths, two policies;
    check which one a claim is about.**

- **A "NO COMPILATION HAPPENED" CLAIM MUST NAME THE COMPILE SITES IT COVERS.** NEW 2026-09-27, off
  #198788/#198789 (bobrenjc93, DRAFT - TENTATIVE, not landed). A precompile replay at tip **reports
  "0 serve-time compilations" while every one of 16 ranks re-benchmarks 2207 autotuning candidates
  and writes graph-cache entries.** Inductor's graph cache does not cover kernels that were not
  statically launched, nor C++ kernels; those compile again on first use, outside whatever the
  counter counts. **The consequence is CORRECTNESS, not throughput: a serve-time autotune picks
  different kernels than the capture did**, and the measured result was a first step that already
  differed from an uncompiled run of the same build and a loss **24% worse after 100 steps**, outside
  run-to-run noise. The remedy shape is worth copying: `no_compilation()` places one check
  (`torch.compiler._no_compile.check_compilation_allowed`) at EVERY compile site - Dynamo and
  Inductor graph compilation, Triton compile/cache-miss/autotune, multi-kernel autotune, C++ and GPU
  kernel compile and cache miss, CuTe DSL / FlyDSL / Pallas / Halide runtime JIT, and `cpp_extension`
  JIT builds - so the unmeasured work becomes an error rather than a silent omission. **RULE: a
  negative-space metric ("nothing happened") is only as strong as its enumeration of the places
  something could happen; publishing it without that enumeration is how a silent divergence gets
  signed off.** Same family as `a guard the cache PRUNES is not a guard` (Recompilation/caching): a
  safety argument that terminates at the layer that reports it.

- **AN `id()`-VALUED GUARD IS PROCESS-LOCAL BY CONSTRUCTION; SERIALIZING IT TURNS A CHECK INTO A
  GUARANTEED MISS.** NEW 2026-09-27, off #198786 (bobrenjc93, DRAFT - TENTATIVE). The
  `AUTOGRAD_SAVED_TENSORS_HOOKS` global guard compares the `id()`s of the active pack/unpack hooks. A
  deserialized guard **re-pins whatever ids happened to be live at LOAD time**, and a serving process
  installs fresh hook objects, so the hooks active at load need not be the ones active at serve time
  and *every* captured entry missed (observed as `top_saved_tensors_hooks ids == None` refusing the
  artifact's first call). Fix fingerprints inlineable (GraphModule) hooks by
  `sha256(generated code) + user_cache_hash`, saves that with the guard, and compares live hooks'
  fingerprint against it with a weakref fast path; the live, unserialized guard is unchanged. **RULE:
  when auditing guard serialization, enumerate every guard whose predicate is an identity comparison
  - each one is either already broken across processes or needs a content-addressed equivalent. The
  failure is silent in the sense that matters: it does not crash, it just never hits.**

- **"NO CACHE ENTRY" AND "CACHE ENTRY THAT MISSED" ARE DIFFERENT STATES, AND A REFUSE-RECOMPILE
  POLICY MUST DISTINGUISH THEM.** NEW 2026-09-27, off #198787 (bobrenjc93). **LANDED 2026-10-15 (`215b964be70`); re-verified 2026-11-09:
  the check is `eval_frame.py:333` -> `convert_frame.nonrecursive_disable_skip` (`convert_frame.py:406-420`), so the
  spurious-raise bug described below is FIXED in main** (decorators.md, Changes since 09-30). Originally
  **a live user-facing bug outside precompile.** `convert_frame` skips a frame wrapped in
  `torch._dynamo.disable(recursive=False)` **only when asked to compile it**, so that frame never
  gets a cache entry at all and every call reaches the eval-frame callback as a cache miss. The
  refuse-recompile callback - used by BOTH the `fail_on_recompile` stance and an installed precompile
  artifact - read that miss as a recompile and raised **with no guard failure to report** (e.g. "no
  captured variant matches this call"). So today
  **`torch.compiler.set_stance("fail_on_recompile")` raises spuriously on any
  `disable(recursive=False)` frame**, reproducible with no precompile involved. Fix makes the callback
  recognize a frame entered through `_nonrecursive_disable_wrapper_code` and return
  `apply_to_code=False`; the frame's CALLEES still go through the callback, so a real recompile inside
  them is still refused. **RULE: any policy phrased over "cache miss" is really phrased over "the
  eval-frame callback ran", and by-design-never-compiled frames live in that set permanently. A
  refusal with no guard-failure to name is the tell.**

- **PICKLING SCOPE MUST BE THE GUARDED SET, NOT THE REACHABLE SET.** NEW 2026-09-27, off #198780
  (bobrenjc93, DRAFT - TENTATIVE), and the generalization of the 09-24 `_prune_unguarded_attributes`
  entry below. `GuardsStatePickler` pickles every object the guard tree *reaches*. `nn.Module`s
  already had their unguarded `__dict__` entries pruned, but **any other guarded plain user object
  was pickled whole**, so one unpicklable attribute that **nothing guards** made pickling fail and the
  frame was bypassed - on the production model, **all 5 compiled frames were bypassed** by a
  training-pipeline object holding a distributed data loader whose `__getstate__` raises. Fix applies
  `_prune_unguarded_attributes` to any guarded object that has a `__dict__` and is not a class,
  module, `nn.Module`, tensor or `torch.*` type, running LAST so the specific reducers above it take
  precedence. **RULE: reachability is a property of the object graph; guardedness is a property of
  what the compile actually depended on. Serializing the former makes an unrelated attribute's
  picklability a correctness precondition of compilation.**

- **`reducer_override` IS NOT A COMPLETE INTERCEPTION POINT FOR PICKLE: EXACT BUILTIN CONTAINERS
  BYPASS IT.** NEW 2026-09-27 (#197751/#197817, both LANDED). Guard-state pruning replaces unguarded values with
  a `_Missing` sentinel via
  `GuardsStatePickler.reducer_override` - but **the C pickler saves an exact `list`/`dict`/`set` by
  TYPE without ever consulting `reducer_override`**, so those slipped the pruning channel entirely.
  The fix adds a second channel: a pickle PERSISTENT ID, `_PRUNED_VALUE_PID = "pruned"`
  (`torch/_dynamo/package.py:136`), emitted for exactly those values and turned back into `_Missing`
  by `_GuardsStateUnpickler.persistent_load` (`:514`), which **raises `UnpicklingError` on any other
  pid** - the enumeration is enforced, not merely documented. `load_guards_state` (`:520`) no longer
  calls bare `pickle.loads`. **RULE: any "replace this value on the way out" scheme built solely on
  `reducer_override` has a silent hole whose shape is "the most common types".** Two design details
  worth reusing: no format version was needed because `SystemInfo.check_compatibility` runs before
  `load_guards_state`, so an artifact is only ever read by the torch that wrote it; and the sentinel
  is allocated **once per LOAD, shared across every pruned container in that artifact but never
  across artifacts**, because loaded values are keyed by `id()` elsewhere. Compare
  `_is_shared_constant` (`torch/_dynamo/guards.py:4805`), which resolves the same `id()`-keying
  hazard in the OPPOSITE direction - `torch.float32` and `Ellipsis` are one object process-wide, so
  pruning one unguarded reference by `id()` would turn EVERY other reference into the sentinel.
  Same family as the never-assign-a-source-onto-an-interned-VT hazard (VariableTrackers).

- **A TYPE-BASED BAN LIST WRITTEN AGAINST THE ABSTRACT TYPE MISSES EVERY CONCRETE BINDING THAT
  SUBCLASSES THE IMPLEMENTATION TYPE.** NEW 2026-09-27.
  `_get_unsupported_types` (`torch/_dynamo/guards.py:4766-4786`) banned
  `torch._C._distributed_c10d.ProcessGroup` from guard serialization - but **a concrete backend
  (`ProcessGroupNCCL`, `FakeProcessGroup`) is bound as a subclass of `Backend`, NOT of
  `ProcessGroup`**, so an unguarded one failed the WHOLE frame with "cannot pickle". `Backend` is now
  banned too, and that is the right granularity rather than an over-reach precisely because **the C++
  `Backend` is also the Python backend extension point** (a Python class subclasses it through its
  pybind trampoline), so a user subclass carrying instance state is covered deliberately - it cannot
  be pickled either and nothing rebuilds it at load. **RULE: check what the bindings actually derive
  from, not what the API documents.** Same coarse-granularity failure this subsystem shows twice
  elsewhere: one unpicklable object takes down the whole frame (cf. #198780 above).

- **A PRUNER MAY ONLY PRUNE STATE WHOSE RELOADER IT CONTROLS.** NEW 2026-09-24, off #197752
  (`9ed198900aa`). `GuardsStatePickler`'s
  `reducer_override` used to replace every unguarded `__dict__` value of a reachable
  `nn.Module` with the `_Missing` sentinel, inline and unconditionally. That is only safe if the
  thing that reads the state back is `nn.Module.__setstate__`, which tolerates absences; **a class
  with its own `__setstate__` may read anything, so pruning it plants `_Missing` where that method
  will dereference a real value** (`RNNBase.__setstate__` indexes `_all_weights` and is the named
  case). The pruning is now a named method `_prune_unguarded_attributes`
  (`torch/_dynamo/guards.py:5775`) gated at `:5499` on
  `is_ddp or type(obj).__setstate__ is torch.nn.Module.__setstate__`. DDP is the deliberate
  exception: it is rebuilt THROUGH `nn.Module.__setstate__` by `_unpickle_ddp_module`, so it stays
  prunable even though its own `__setstate__` differs - i.e. the predicate is *which reloader will
  run*, not *which class this is*. Second exemption, by NAME rather than by id: the four containers a
  loaded module reads back for itself, `_NN_MODULE_STATE_ATTRS` (`:4755`).
  **Corollary about the hook, and it is the reason the mechanism exists at all: `reducer_override`
  cannot reach inside a container.** Pickle consults it only for an object it is already about to
  save, so a pruned `self.its = [generator]` was still walked and still failed. `persistent_id`
  (`:5214`, #197833) is asked about EVERY object first and is the only hook that can substitute one;
  the reader half is `package.py:514`'s `persistent_load` (#197817). It is deliberately restricted to
  the MUTABLE exact containers `{list, dict, set, bytearray}` because **the compiler folds a constant
  tuple or frozenset into one shared object**, so an unguarded `self.dims = (0, 1)` can BE the object
  in another function's `co_consts` or in a guarded `__defaults__`, and substituting it by id would
  plant the sentinel there. In `20-subsystems/guards.md` (Serialization).
- **WHEN A CAPTURE'S COMPLETENESS DEPENDS ON GRAD STATE, READ THE GRAD STATE THE CALL ACTUALLY RUNS
  UNDER - A CALLER-DECLARED `training=` FLAG IS A SECOND, UNCHECKED SOURCE OF TRUTH, AND ITS FAILURE
  MODE IS A MISSING ARTIFACT RATHER THAN AN ERROR.** NEW 2026-09-22, off the landed #197976 (the
  restored #197274) and its correction in the draft #198137, both bobrenjc93. `_capture_config(training)`
  set `force_non_lazy_backward_lowering` only under `training=True`, reasoning that AOTAutograd defers
  the backward to the first `.backward()` and a training capture that never makes one records no backend.
  The predicate is wrong in the common direction: **a graph compiled with grad enabled whose backward was
  never lowered is never saved**, so an ordinary inference call made *outside* `torch.no_grad()` recorded
  **no backend at all** - the capture reported success and the artifact was silently short a graph.
  #198137 makes the flag unconditional and deletes the `training` parameter, letting the capture run in
  the caller's own grad mode. **UNVERIFIED against `path:line`** (read from PR bodies,
  not the code); the correcting half is IN-FLIGHT, so treat the landed behaviour as
  current and the fix as tentative. Generalization beyond precompile: **a mode the caller ASSERTS and a
  mode the runtime OBSERVES are two variables; any gate that silently drops output should be keyed on
  the observed one.**
- **RAISE YOUR OWN REFUSALS AS YOUR OWN TYPED ERROR: A BROAD `except` WRITTEN FOR FOREIGN CODE WILL
  SILENTLY ADOPT YOUR OWN BUGS.** NEW 2026-09-22, off #197756 (bobrenjc93, landed). `pickle_guards_state`
  catches broadly - `AssertionError` included - deliberately, *because* `GradScaler.__getstate__`, tensor
  subclasses and user code all assert inside pickling hooks, and an unserializable guarded value should
  become a package bypass rather than a compile failure. But the reducer's OWN checks (a `sympy.Function`
  subclass with no `_torch_unpickler`, an FSDP class outside the cls-to-fsdp-cls mapping, a symbolic
  scalar) were also raising `AssertionError`/`RuntimeError`, so serializer invariants reached the bypass
  by riding a catch meant for someone else's asserts, with the exception class name prefixed onto the
  user-visible reason. They now raise `torch._dynamo.exc.PackageError` at the site, which
  `pickle_guards_state` re-raises untouched. **The same PR carries an acceptance change that is the real
  bug: a `SymInt` was refused but a `SymFloat` or `SymBool` was NOT refused at all and pickled
  SUCCESSFULLY, dragging a detached copy of the whole `ShapeEnv` into the artifact and loading back a
  symbol bound to that copy** - the parent accepted a value it could not use. All three are now refused
  alike. UNVERIFIED against `path:line`.
- **`.grad` MUST BE READ THROUGH `torch._subclasses.meta_utils.safe_grad`, AND AN
  `is_leaf or retains_grad` PREDICATE IS NOT A SUBSTITUTE - A FAKE TENSOR MIRRORING A RETAINED-GRAD
  NON-LEAF REPORTS `retains_grad` FALSE WHILE CARRYING A MIRRORED `.grad`.** NEW 2026-09-22, off #197755
  (bobrenjc93, landed). The guard-state reducer read `obj.grad` directly, warning on every capture that
  pickles an intermediate, and `_unpickle_tensor` assigned whatever arrived, so a leaf whose `.grad` the
  guard tree never reached loaded the `_Missing` sentinel and failed with `TypeError: assigned grad
  expected to be a Tensor or None`. The fix reads through `safe_grad` (the helper
  `variables/builder.py` already uses for the same read) and assigns only when the value is a tensor, so
  a pruned gradient loads as `None`. UNVERIFIED against `path:line`.
- **LIBRARY OWNERSHIP IS DECIDED BY WHERE A MODULE RESOLVES, NEVER BY ITS NAME.** NEW 2026-09-22, off
  #197264/#197595 (bobrenjc93, landed). `graphlib`, `queue`, `code` and `distutils` are all stdlib names
  a third party ships; `import distutils` in a default setuptools install resolves to
  `site-packages/setuptools/_distutils` under `SETUPTOOLS_USE_DISTUTILS`. So `_is_library_module` requires
  the top-level name to RESOLVE to interpreter-shipped code (a placed `__file__`, else the inittab or the
  frozen table); an INNER name only has to not be located ELSEWHERE, which is what keeps the waiver for
  `pyexpat.errors` and `torch.ops` (neither carries location evidence of its own). One named escape
  hatch: under a frozen torch, `_torch_roots` has nothing to anchor to and every torch name is waived on
  its name alone. UNVERIFIED against `path:line`.

_(Section verified 2026-08-02 against pytorch `4ee8fea1f8c`. **Bullets marked NEW 2026-09-17 come from
bobrenjc93's 43-commit guard-serialization stack (#196470-#197149) and are UNVERIFIED against
`path:line` - they are read off PR bodies, not off the code. Verify before citing.**)_

- **AN `id()`-KEYED "THIS VALUE IS NOT NEEDED" REGISTRY IS WRONG FOR EVERY INTERNED VALUE, AND THE
  DAMAGE LANDS SOMEWHERE ELSE ENTIRELY.** NEW 2026-09-20, off #197749 (bobrenjc93, `50231cc1f69`,
  greenlight-sole). `GuardsStatePickler` prunes a value the guard tree does not reach by recording
  `id(value)` in `missing_values` and answering `reducer_override` for that id with the `_Missing`
  sentinel (`torch/_dynamo/package.py:113`, moved there from `guards.py` by #197751). **Identity is the
  right key for an object a user built and the wrong key for one CPython or torch interns**: an unguarded
  `self.dt = torch.float32` registered the single process-wide dtype object, and
  `torch._utils._rebuild_meta_tensor_no_storage` then emitted `_Missing` as the `dtype` argument of every
  tensor in the state - the artifact dumped clean and died at load with `empty_strided(): argument
  'dtype' must be torch.dtype, not _Missing`. Same for `Ellipsis` (the code constant of every `x[...]`),
  `()`, and a **class object**: an unguarded `{"cls": torch.Tensor}` local registered `torch.Tensor`,
  which is the `pytype` argument of every tensor payload, so the rebuilt `TENSOR_MATCH` read
  `__qualname__` off the sentinel. Guarded by `_is_shared_constant` (`torch/_dynamo/guards.py:4805`) at
  BOTH registration sites - the `nn.Module` attribute loop (`:5637`) and the `local_scope` leaf loop
  (`:5858`). **Three transferable rules.** (a) **The predicate must be EXACT TYPE, not `isinstance`** -
  an `IntEnum` member is an `int` but not a shared literal, and widening the skip stops pruning it, at
  which point an unregistered local subclass instance hits the local-type refusal and **fails the dump
  instead of pruning**. Widening a skip predicate is not free in either direction. (b) **Intersect "do
  not prune what is shared" with "only if the wire format can name it"** - the class clause is gated on
  `FunctionPicklerBase._fqn_resolves` (`package.py:316`) so a `<locals>` class is still pruned. (c) The
  values in question are **immutable and picklable by reference, i.e. pruning them gains nothing** - when
  a skip list costs nothing, its absence is the bug, not a tradeoff.
- **A "PRUNE IT, LOAD IT AS A SENTINEL" POLICY MUST BE GATED ON THE GUARD TREE NOT READING THE VALUE;
  UNGATED IT DOES NOT LOSE THE ARTIFACT, IT SHIPS ONE THAT NEVER MATCHES.** NEW 2026-09-20, off #197750
  (bobrenjc93, `4b9277ff91b`, greenlight-sole). The `_get_unsupported_types` branch
  (`torch/_dynamo/guards.py:4766`, consumed at `:5611`) pruned unconditionally. But Dynamo DOES guard
  such values - a `TYPE_MATCH` on every sourced `torch.Stream`, a `FAKE_SCRIPT_TYPE_MATCH` on a
  process-group local - just not with the `ID_MATCH` serialization refuses. So a guarded value loaded as
  `_Missing` and **the rebuilt `TYPE_MATCH` compared the runtime value against the sentinel's type
  forever: a precompiled entry that silently never hits.** No load error, no failing test of the dump,
  no wrong answer - just a cache that is permanently cold in a way only a hit-rate metric can see. Now
  gated on `id(obj) not in self.guard_tree_values` (the same test the `Work`, tensor and module branches
  already applied) with a named `PackageError` on the guarded path. **The general form: whenever a
  serializer substitutes a placeholder for something it cannot carry, ask what the LOADED checker does
  with the placeholder. "Refuse loudly" and "serve something that never matches" are the two options and
  only one of them is observable.** The occasioning bug is also worth keeping as a pybind fact: concrete
  c10d backends (`ProcessGroupNCCL`, `ProcessGroupGloo`, `FakeProcessGroup`) subclass `c10d::Backend`,
  **not** `ProcessGroup`, and the C++ `Backend` is also the Python backend extension point.
- **A TEST THAT RECONSTRUCTS THE PRODUCTION READER INSTEAD OF CALLING IT IS GREEN AGAINST A FORMAT THE
  PRODUCT CANNOT READ.** NEW 2026-09-20, off #197748 (bobrenjc93, `31542b9bbb0`, test-only). Forty-two
  tests in `test_guard_serialization.py` decoded `GuardsStatePickler`'s output with a bare
  `pickle.loads`, while `CompilePackage` and the AOT loader decode through
  `torch._dynamo.package.load_guards_state` (`package.py:520`). The wrapper was a thin passthrough, so
  the split cost nothing *at the time* - and hid every reader-side behaviour (the FSDP
  `disable_fsdp_module_new_init` context then; a `persistent_load` hook next) from the tests that
  exercise the writer most directly. **The divergence is invisible until the reader grows a hook the
  writer relies on, at which point the tests have been wrong for however long the hook took to arrive.**
  The defect is in what the test calls, not in what it asserts.
- **THE LOAD SIDE AND THE CAPTURE SIDE DO NOT SEE THE SAME FUNCTION SHAPES, AND EVERY NAME-BASED IDENTITY
  TEST IS DEFEATED BY `functools.wraps`.** NEW 2026-09-19, off #196908 (`59866e950ba`) + #197319
  (`900da2b5092`) (bobrenjc93, greenlight-sole). UNVERIFIED against `path:line` - read off PR bodies.
  `aot_compile._resolve_guard_scope` took `model.forward`'s resolved `__globals__` as the live guard scope
  and refused a scope in a torch module's namespace. The **documented** compile-a-method pattern
  `mod.forward = torch.compile(mod.forward)` binds eval_frame's `functools.wraps`'d `compile_wrapper` - a
  plain function, neither an `OptimizedModule` nor an `nn.Module`, whose own `__globals__` IS
  `torch._dynamo.eval_frame`'s namespace - so **every result fell back to the rebuilt scope and a kept
  guard on a user global failed every call with `KeyError on G['NAME']`**, carrying advice the pattern had
  already followed. Four durable rules:
  - **Resolve THROUGH Dynamo's own wrappers**: `innermost_fn` over the `_torchdynamo_orig_callable` chain
    (what `torch.compile`, both `torch._dynamo.disable` forms, `run`, `optimize`, `optimize_assert` return),
    then one `__wrapped__` hop per function owning `external_utils`' dict (one per stacked compile, which
    is what `config.wrap_top_frame` or a `trace_rules.check` skip installs).
  - **The predicate must be the DICT'S IDENTITY** (`_static_getattr(f, "__globals__") is vars(external_utils)`,
    i.e. through `object.__getattribute__`). NOT `__module__`, which `functools.wraps` copies. NOT "defined
    under `torch._dynamo`", because the decorators' `wraps`'d wrappers ARE the root frame a capture traces,
    so hopping them would disagree with what the capture recorded. A bound method owns no `__globals__`, so
    it is never hopped. Same root cause as #196474's by-name pickle failure.
  - **A load-side resolver cannot be validated by the capture path.** "The capture side cannot produce any
    of these shapes (tracing a `compile_wrapper` dies on `set_eval_frame`)" - so this whole class of
    mismatch is invisible to any test that captures and then loads in one process.
  - **Name a `wraps`'d wrapper by its CODE OBJECT** (`co_qualname`, falling back to `co_name`) in any
    diagnostic: the copied `__qualname__` renders "M.forward resolves to M.forward" or attributes the
    wrapper's namespace to the wrappee. And note `error_on_graph_break`, `patch_dynamo_config`,
    `dont_skip_tracing`, `disable_nested_graph_breaks` and `override_cudagraphs` all bind
    `wrap_dunder_call_ctx_manager`'s inner, which **skips `functools.wraps` on purpose** and so has no
    `__wrapped__` to see through at all.
- **A SERVED ARTIFACT'S GUARDS AND ITS BYTECODE CAN READ TWO DIFFERENT DICTS FOR ONE GLOBAL, AND A
  `TENSOR_MATCH` CERTIFIES METADATA, NOT VALUES - SO THE GUARD PASSES WHILE THE GRAPH COMPUTES WITH A
  STALE OBJECT.** NEW 2026-09-18, off #196897 (`5f723c5e58e`) + #197218 (`dc786da5299`) + #196909
  (`72b41178c84`) (bobrenjc93, all three greenlight-sole-approved). UNVERIFIED against `path:line` - read
  off PR bodies. A loaded aot_compile artifact's kept guards read the guard scope **by reference**, while
  the compiled bytecode reads `fn.__globals__`, into which `__post_init__` merged the guarded names
  **exactly once, at load**. A kept `TENSOR_MATCH` certifies exact Python type, dtype, shape, device and
  `requires_grad` - **not values** - so rebinding a guarded global to a DIFFERENT tensor of identical
  metadata passed the check while the graph went on using the tensor the load happened to see. Wrong
  numerics, nothing raised. Fixed by `AOTCompiledFunction._serve`, which re-takes the certified names out
  of the scope immediately before running the graph and is the only caller of the raw `fn`. **FIVE things
  to carry.** (1) **The guard was not too weak - it was reading a different object than the graph was.**
  No strengthening of the predicate fixes this class; only making the two readers share a source does.
  (2) **Two tests had PINNED the bug as intended behaviour** and the docstrings called it "a known
  limitation rather than a contract to rely on" - **a documented limitation is still a silent wrong
  answer if the documentation is not where the caller is looking.** (3) **The arming GATE was the real
  defect surface**: `_live_global_names` was recorded under `_bytecode_reads_guard_scope and
  _has_global_guards`, a flag only `AOTCompiledModel.deserialize` ever set, so
  `torch.compiler.load_compiled_function(f_globals=...)` had the identical bug and the first fix did not
  reach it (#197218 re-gates on `_has_global_guards` alone; #196909 deletes the flag). (4) **The
  load-time merge is NOT redundant with the per-call re-take**, even though both write the same names
  from the same dict: `forward_callable` runs `_check_external_refs` at load, and a certified global the
  bytecode `LOAD_GLOBAL`s but the graph never lifted (a mutated global container's side-effect replay, or
  the reconstruct of a returned global) is in `external_refs` and in no serialized scope - without the
  merge a `guard_globals`-only load raises `Missing required external references`. **Two mechanisms
  writing identical data can both be load-bearing when they run at different times for different
  consumers.** (5) **Splitting the fix by call site made the parent commit a PARTIAL fix, not a smaller
  one**: three fallback exits of module dispatch were briefly a separate commit (#197302) and with them
  out #196897 "served a stale global on three of its four exits, the bug it exists to fix one pass over".
  Same family as "a guard the cache prunes is not a guard", "never capture the `SideEffects` table" and
  the same-window `RandomVariable` clone bug (VariableTrackers): **the layer deciding what is live could
  not see what the writer bound to.** BC: a graph that itself `STORE_GLOBAL`s a certified global no
  longer accumulates the store across calls; `disable_guard_check()` does NOT disarm the re-read; and the
  docstrings now state a **cross-thread** hazard (load the artifact once per thread).
- **NEW 2026-09-17 (from #196474): a SENTINEL substituted for an unserializable value is safe only if
  every attribute a guard can read off it is ABSENT.** The guard pickler used to replace an
  fqn-mismatched function with a `_Missing("fqn mismatch")` object. A guard rooted at
  `func.__defaults__` then failed LOUDLY at load (`'_Missing' object has no attribute '__defaults__'`),
  which is fine - but **a guard on `func.__module__` SILENTLY REBAKED against `torch._dynamo.guards`,
  because the sentinel happens to have a `__module__`, and never matched again.** An attribute the
  sentinel accidentally satisfies converts a load-time error into a permanently-wrong guard. Prefer a
  sentinel that raises on EVERY attribute access, or store by value.
- **NEW 2026-09-17 (from #196474): pickle saves a function BY NAME** (`__module__` + `__qualname__`,
  walked at load), which is exact only if walking the name lands back on the same function.
  **`functools.wraps` breaks this by construction** - it copies `__module__`/`__qualname__`/`__name__`/
  `__doc__`/`__annotations__`/`__dict__` (and `__type_params__` on 3.12+) onto the wrapper, so the
  original's qualname now resolves to the WRAPPER. Module-level lambdas (`<lambda>`), `exec`-created
  functions and `__module__ is None` have the same property. **Any decorator that READS an attribute
  off the function it wraps produces a guard rooted at an unresolvable name.** Such a function is now
  stored by value (code object, `__module__`/`__qualname__`/`__name__`, closure cells, defaults) and
  rebuilt with `types.FunctionType`; globals come from the imported module's dict, or an EMPTY dict if
  the module cannot be imported, **which is sound only because a guard reads attributes off the
  function and never CALLS it**.
- **NEW 2026-09-17 (from #196470): a failure path's own error formatting must not be able to fail.**
  The local-scope `TYPE_MATCH` rejection message names only the offending TYPE, deliberately, because
  `repr(obj)` is user code that can raise and that check runs OUTSIDE the mapped `dump` - interpolating
  the object would have left a crash path on the very case being closed (and printed multi-KB module
  reprs). Relatedly, `TYPE_MATCH`/`FAKE_SCRIPT_TYPE_MATCH` now record the offending type ON the guard
  (`_unserializable` holds the type instead of a bool) so `serialize_guards` never re-fetches the value.
- **NEW 2026-09-17 (from #196470): exception-class mapping is load-bearing, not cosmetic.**
  `pickle_guards_state` mapped exactly ONE exception type (`AttributeError`) to `PackageError`; every
  other exception a user value can raise while being pickled (`RuntimeError` from `__reduce__`,
  `TypeError` from an unpicklable handle, `AssertionError` from `__getstate__`, `RecursionError` from a
  deep graph) escaped as `InternalTorchDynamoError` - **bypassing BOTH the strict-mode user error and
  the non-strict bypass logging that exist to handle exactly that case.** Both behaviours were
  conditioned on the `PackageError` type. **When a subsystem's policy branches on an exception CLASS,
  an unmapped class is a silent policy hole, not a cosmetic traceback difference.**
- **NEW 2026-09-17 (from #196505): bypass granularity should match guard soundness, not convenience.**
  A `CompilePackage` keeps one `_DynamoCodeCacheEntry` per code object, and every recompile variant
  appends into it; a single unserializable variant used to poison the WHOLE entry, discarding variants
  that had serialized and preventing a later serializable recompile from un-poisoning it. The argument
  for finer granularity is the reusable part: **each variant's guards are sound for its own bytecode,
  so installing the ones that serialized is safe - inputs that would have matched the dropped variant
  miss every installed guard and are traced fresh, which is what the whole frame did before.** The
  enabler is attribution: `code_context` records the backend ids the compile NEWLY added, so a backend
  an installed variant still needs can never be stripped.
- **NEW 2026-09-17 (from #197049): a scope that disables a thread-local must restore it on the
  EXCEPTIONAL exit too - "restores on every exit that RETURNS" is not a restore.**
  `RootGuardManager::check_nopybind_template` disables TorchFunction TLS while running the guard tree
  and restores it non-RAII, so a C++ throw out of the tree leaves the calling thread `ALL_DISABLED` and
  a `__torch_function__` subclass silently stops dispatching. Reachable from public API
  (`AOTCompiledModel.__call__`, `torch.compiler.load_compiled_function`) via `TENSOR_MATCH` on a
  strided nested tensor, whose stride read fires a `TORCH_CHECK`. The Python-side fix wraps
  `GuardManagerWrapper.check`/`check_verbose` in an `except BaseException` that restores and re-raises
  (one TLS read per eval; measured later at ~2,700 instructions because the pybind `py::enum_` return
  allocates). **RESOLVED in main 2026-10-10 by #198264:** a `c10::make_scope_exit` restore in both root
  check paths (`torch/csrc/dynamo/guards.cpp:4917`, `:4982`), and the Python wrapper deleted
  (`guards.py:914`). `release/2.15` still has the Python wrapper: correct, but slower.
- **NEW 2026-09-17 (from #196814): an INTEGER in a device position carries no device type of its own.**
  Dynamo really emits `device=0` and `x.to(0)`; `torch.device` resolves an index through
  `deviceFromLong` -> `at::getAccelerator(true)`, i.e. **the accelerator of the process doing the
  COMPILE**. So in a cross-compile a `device=0` contributes this build's accelerator or nothing at all,
  never the target's. Separately: `_graph_device_type` used to answer from the FIRST meta leaf it saw,
  so a dynamic-shape GPU compile whose first leaf is a SymInt reported `"cpu"`; the replacement
  (`_graph_device_types`) scans the whole graph and returns every device type named, dropping `meta` as
  an abstract device.

- `source_id = sha256(qualname + str(co_firstlineno))` only - no filename, no
  source-content hash (`source_id_from_fn` package.py:1775-1783). Source drift is caught separately by
  `InlinedSource` checksums at load ("Source code changes detected",
  package.py:1266-1273); version/system drift by `SystemInfo.check_compatibility`
  (:924-962), reached via `check_versions` (:992).
- Identity/version guards cannot be packaged, but **the mechanism is NAME-based, not a
  per-guard-method `_unserializable` flag**:
  - The rejection list is the string tuple `UNSUPPORTED_SERIALIZATION_GUARD_TYPES` =
    DICT_VERSION, NN_MODULE, ID_MATCH, FUNCTION_MATCH, CLASS_MATCH, MODULE_MATCH,
    CLOSURE_MATCH, WEAKREF_ALIVE (guards.py:6322-6331). `serialize_guards` matches a guard's
    `create_fn_name()` against it AND, since mid-2026, scans the guard's DERIVED types
    (`guard.guard_types`) against the same tuple, raising `PackageError` on the first match
    (`serialize_guards` def guards.py:6333; portable identity guards are skipped first, :6348-6353; the
    name match :6187-6192, the derived-type scan :6193-6204, allowlist :6155).
  - `guard._unserializable` survives in exactly TWO places and means something NARROWER:
    `TYPE_MATCH` (guards.py:2676) and `FAKE_SCRIPT_TYPE_MATCH` (flag :2708) set it when
    `t.__qualname__ != t.__name__`, i.e. the matched type is not a module-level type and so
    cannot be re-addressed by name after reload. `serialize_guards` special-cases exactly
    TYPE_MATCH/BUILTIN_MATCH to consult the flag and calls `raise_local_type_error`
    (guards.py:6345-6347; `raise_local_type_error` def :1260). So: "unserializable" = a non-global TYPE; "unsupported" = one of
    the eight named identity/version guard kinds.
    **UPDATED 2026-09-21: it is not a flag.** `_unserializable` is typed `type | None`
    (`torch/_guards.py:286`) and both sites assign the offending type itself
    (`guard._unserializable = t`), which is what `raise_local_type_error` is handed. Read
    "marked unserializable" as "records WHICH local type made it unserializable".
  - Under `caching_precompile` a wrapping `guard_filter_fn` instead PRE-DROPS
    ID_MATCH/CLOSURE_MATCH/WEAKREF_ALIVE/DICT_VERSION (and anything with ID_MATCH or
    DICT_VERSION among its derived types, EXCEPT `TYPE_MATCH`/`BUILTIN_MATCH`, which are exempt even when their
    derived types include those - re-verified 10-17) before serialization, composing with any
    user-supplied filter and emitting a `log.warning` per dropped guard
    (guards.py:6121-6151). serialize_guards is the backstop, not the primary gate.
  - Bypass-vs-raise on `PackageError` is `config.strict_precompile or strict_error`, the
    latter a per-call `CheckFunctionManager` parameter (`strict_error` param guards.py:6088,
    condition :6130).
- Guard state is made serializable by stripping live handles (weakrefs, deref'd
  partials via `normalize_create_fn` guards.py:6415) and converting tensors->fake/meta
  (`_unpickle_tensor` guards.py:4934) and nn.Module->state-dict (`_unpickle_module` :4928), banning
  Stream/weakref/ProcessGroup (`_get_unsupported_types` guards.py:4766); scope pruning
  keeps only guard-referenced globals/locals (`additional_used_local_vars`/
  `additional_used_global_vars` guards.py:6110-6111, written from :3759-3762).
- Loaded precompile entries are consulted BEFORE the normal per-code cache and are
  not LRU-mixed (extra_state.cpp:297-302).
  `CompilePackage.install()` mutates
  module globals and must follow `uninstall()` (self-calls it, package.py:1596);
  restored backends are `torch._dynamo.disable`d (:1629). A missing backend does
  not fail load - the entry is `bypassed` and may run eagerly
  (`PrecompileCacheEntry.from_cache_entry` :1039).
- The `__builtins_dict___N` alias has TWO independent owners with DECOUPLED
  lifetimes: the precompile loader writes it into `runtime_global_scope` for loaded
  entries (package.py:1689-1711), while a compile installs the same object via
  `OutputGraph.install_builtins_dict_in_fglobals` -> `install_global` -> `CleanupHook`
  (output_graph.py:1213-1215). The hook fires when that compile's `out_code` is GC'd
  (CleanupManager keyed by out_code, convert_frame.py:1948), which can PRECEDE the
  still-live loaded entries that reference the alias. FOOTGUN class: a
  hook can delete a slot out from under a live entry -> `NameError` on `LOAD_GLOBAL`
  (GlobalSource, source.py:248).
  **RESOLVED 2026-07-31 by #191128, and the landed design is TOKEN-based, not a
  value comparison** (verified 2026-08-02):
  `CleanupHook.create` stamps a unique `token` into `_cleanup_owners[(id(scope), name)]`
  (`_cleanup_owners` decl utils.py:2587, written in `create` :2616-2623) and `__call__`
  pops+compares that token, returning WITHOUT deleting if it no longer owns the name
  (`__call__` :2595, the compare :2605); the delete itself is still
  `self.scope.pop(self.name, None)` (:2610). Whoever takes a name over calls
  `CleanupHook.disown` (:2623-2628) - `CompilePackage` does so at both of its write
  sites, `_install_global` (package.py:1550) and the builtins-dict branch of `install`
  (package.py:1700). A VALUE comparison would NOT have sufficed: the builtins-dict global
  is deliberately left unwritten when the existing value already matches, so a stale
  hook's value check would still have passed. `CleanupHook.create` STILL raises on a name
  collision (`if name in scope: raise AssertionError`, utils.py:2617-2618), so the
  #189441 same-object-reinstall relaxation remains out of tree.
  DURABLE REVIEW LESSON (independent of the fix): do not dismiss such findings by
  assuming co-alive OutputGraph lifetimes - enumerate ALL owners of a global slot, and
  note that an ownership check on VALUE is unsound wherever a writer skips the write on
  an equal value.
- **NEVER CLASSIFY A GUARD BY PARSING ITS RENDERED NAME.** Off bobrenjc93's closed-unmerged
  #195286 (2026-08-29): precompile once decided whether a guard was droppable ENVIRONMENT state by
  parsing the rendered guard string, but rendered names embed input roots inside call expressions
  (`___tuple_iterator_getitem(L['it'], 0)`, `___from_numpy(L['x'])`, `type(L['x'])`), so an INPUT guard
  is misfiled as droppable and the artifact serves a stale specialization with no error. The proposed
  shape - every root `Source` declares a closed provenance enum, delegated through `ChainedSource`,
  and an unclassified root RAISES (a totality test walks every `Source` subclass) - is the fail-closed
  pattern to copy. Same family as "a guard the cache prunes is not a guard".
- **PROCESS-GLOBAL STATE A PACKAGE INSTALLS MUST BE HELD, NOT SET.** NEW 2026-10-17 (#200836, `a36677e3457`).
  `install()` used to call `eval_frame.skip_code(target_code)` for empty-guard entries, a permanent process-wide
  frame exec strategy that `uninstall()` never undid. Now each package records `(code, recursive)` holds in
  `_SKIP_HOLDS` (`package.py:1177`, updated by `_update_skip_hold` `:1180`); a code keeps the WIDEST live hold and
  returns to DEFAULT only when the last holder releases (`uninstall()`, `:1529`). Two caveats are part of the
  contract: a strategy set BEFORE install (e.g. `torch._dynamo.skip`) is not restored (there is no getter), and
  the same pattern already governs import aliases (`record_only_if_new=True`). Rule for review: any new
  `install()` side effect on process-global state (globals, exec strategies, caches) needs a matching release
  path in `uninstall()` and must tolerate a second package holding the same object.
- **`nested_graph_breaks` changes what a precompile capture produces, not just how many graphs it has.** NEW
  2026-10-20. (1) A graph break inside an inlined helper gives the helper its own resume frame
  (`torch_dynamo_resume_in_<helper>_at_N`). The capture then emits a STANDALONE multi-graph artifact
  (`SERVING_MODE = "standalone"`) instead of an installed one, and only installed artifacts carry the
  `_ALLOW_SERVE_TIME_COMPILES` line. This is why #198949 (NGB on in every test) was autoreverted on 10-19: three
  `test_precompile.py` tests from #200835 lacked the `nested_graph_breaks=False` pin that their neighbours carry.
  (2) A frame that resumes inside `DDP.forward` guards `self.logger`, which `DDP._picklable_state()` drops, so
  #201319 (`a9003555d27`, `guards.py:5505-5516`) refuses that frame at save with a `PackageError`, which is a
  bypass. Without NGB, the same frame serializes. Consequence: the OSS default flip (#198950) changes precompile
  coverage and artifact kind for users who never set the flag. Every new precompile test must pin NGB explicitly,
  and a flip PR needs a precompile coverage check, not just a graph-break count.

## Repro / minifier
- `config.repro_after` in {dynamo, aot, None} (asserted after_dynamo.py:105,
  after_aot.py:321); None disables. `repro_level` 1/2/3/4 = dump-repro /
  dump-launcher / always-dump-upfront(segfaults) / accuracy-only (config.py:339);
  levels 1/2/4 dump only on failure, so a segfault below level 3 leaves nothing.
- Accuracy is judged by an fp64 referee, not allclose-vs-eager:
  `rmse(fp64,res) <= multiplier*rmse(fp64,ref)+tol/10` (utils.py:3947 `passes_test`, with
  `rmse` def :3667, the errors computed :3885/:3892 and `get_multiplier` :3894 inside `same`
  :3683; `same_two_models` debug_utils.py:637). An eager-only accuracy test false-positives.
- Accuracy predicates swallow unrelated exceptions and treat the graph as passing
  (debug_utils.py:665,:674) - a mid-minify crash silently prunes that branch. The
  minifier can chase a different bug; always pass `--check-str` / check_str
  (verified 2026-09-21: the parameter is declared on `save_graph_repro` `after_aot.py:859`,
  `isolate_fails` `:1000`, `inductor_fails` `:1080` and `inductor_accuracy_fails` `:1123`; threaded
  from the launcher's `__call__` `after_aot.py:1331` and from `repro_minifier_query` `:1350`; CLI
  defaults `after_aot.py:1793` and `:1830`. `grep -n check_str torch/_dynamo/repro/after_aot.py` is
  the durable form. `check_str` does not appear in `torch/_dynamo/repro/after_dynamo.py` at all.)
- **The minifier's own "could not reproduce" sentinel must never REPLACE the original exception.**
  The Dynamo minifier backend used to catch `MinifierSanityCheckFailed` as if it were a backend
  failure, so whenever the real failure was nondeterministic or stopped matching the configured
  filter, the sanity error is what the user saw instead of the useful one. It is now surfaced through
  one shared guard used by the Dynamo, accuracy, after-AOT and AOTI paths: `_minifier_sanity_guard`
  (`torch/_dynamo/repro/__init__.py:30-42`) logs why minification stopped and stashes the error, and
  `_MinifierSanityResult.raise_if_failed` (:22-27) **re-raises the ORIGINAL failure when one exists,
  outside the sanity handler**, so its `__cause__` and implicit context survive. The asymmetry is
  deliberate: the in-process Dynamo accuracy backend restores `AccuracyError` because it OBSERVED the
  failure before minifying, while standalone launchers keep the typed sanity error because their
  generated repros have no original exception to restore. Landed as #186546 (fixes #97750).
  **General rule: a diagnostic tool's own "I could not reproduce it" must be reported ALONGSIDE, never
  INSTEAD OF, the thing it was asked to reproduce.**
- **A generated repro must be evaluable Python, and the failure mode is two adjacent emitters
  disagreeing about the same value type.** `InputWriter.storage()` routed the storage `nbytes` through
  `SymExprPrinter` (evaluable - `math.ceil(s33 / 32)`) while `InputWriter.tensor()` used plain
  `str()`/`repr()` on `t.shape` / `t.stride()` / `t.storage_offset()`, which for a `SymInt` yields the
  raw sympy repr (`CeilToInt(IntTrueDiv(s33, 32))`, `Max(1, ...)`) - names the generated file never
  imports, so replaying an after-AOT repro of a DYNAMIC-SHAPE graph died with
  `NameError: name 'CeilToInt' is not defined` inside `load_args`, i.e. the minifier's output was
  unrunnable exactly for the graphs that most need minifying. All four values now go through
  `_serialize_sym_expr` (`torch/_dynamo/debug_utils.py:970-977`) and `_serialize_sym_tuple` (:981-982),
  used at :1046, :1067, :1073, :1084. For non-symbolic inputs those helpers are exactly `repr()` /
  Python tuple repr, so concrete-tensor output is byte-identical. Landed as #194827. **General rule:
  when two emitters serialize the same value type into one artifact they WILL diverge, and the
  artifact - not a unit test - is where it shows.**

## Export
- Export implies a single graph: `one_graph` is the export/fullgraph force-error flag
  (symbolic_convert.py:5595 NOTE, :5601 default, ctor param :5675, assigned :5728); under one_graph a graph break re-raises
  `Unsupported` instead of resuming (symbolic_convert.py:1191-1192; the general path is :1222-1223;
  propagation via `should_compile_partial_graph` def :4046). No eager residual,
  no cache entry; the returned bytecode is only for pytree flatten/unflatten
  replay. The "No ops traced" SkipFrame is disabled for export
  (the `raise exc.SkipFrame` at symbolic_convert.py:5953-5956, guarded by `and not self.export`
  at :5834, with `not self.one_graph` / `not self.error_on_graph_break` alongside it :5835-5836).
- **NEW 2026-09-23 (#186306, jansel, `5cbb27039a1`, verified at 97028c93ae8): A TENSOR-VALUED
  `torch._assert` MUST NOT BE LEFT TO THE EAGER IMPLEMENTATION, OR EXPORT TURNS AN ASSERTION INTO A
  DATA-DEPENDENT GUARD.** `torch._assert` had special Dynamo handling only for statically-true Python
  constants and symbolic expressions. A tensor-valued condition fell through to the eager Python body,
  whose `if not condition` forced the proxy tensor through **Python truthiness**, and export therefore
  recorded a data-dependent guard such as `Eq(u0, 1)` **instead of preserving the assertion in the
  exported program**. Tensor-valued `torch._assert(condition, message)` now lowers to
  `torch._assert_async(condition, message)` in BOTH strict and non-strict export, matching the runtime
  assertion already used for compiled Python asserts; statically-true assertions still elide.
  **Generalizable: any host-side `if <tensor>` inside a traced helper is a silent conversion of a runtime
  check into a compile-time specialization** - the assertion disappears from the artifact and a guard
  appears in its place. Fixes #134533. Measured cost, disclosed in the body: strict static export median
  0.030381s -> 0.031370s (~3%).
- Export traces a synthetic callable (`ModuleToTrace.forward(*flat_args)` /
  op-overload wrapper), never the user fn directly (functional_export.py:240,862),
  so Sources/error messages are rewritten back to user input paths
  (`post_process_error_msg`, `clean_export_root*`, functional_export.py:189,84-232).
- Export shape mode is static-by-default: `assume_static_by_default=True`,
  `automatic_dynamic_shapes=False`, `specialize_int/float=True`
  (functional_export.py:977-992); dims go dynamic only via user
  constraints/dynamic_shapes, violations surface via `dim_constraints.solve()`
  (:447-511).
- Export runs with `replay_side_effects=False` (functional_export.py:896), so
  mutations on pre-existing objects may be silently dropped from the exported
  contract (side_effects.py:1536-1540).
- Export DOES attach runtime guard checks to the artifact, but SHAPE guards
  only: `ExportedProgram.module(check_guards=True)` (default) inserts a
  `_guards_fn` submodule call after the placeholders (export/_unlift.py:854-893;
  exported_program.py:1513-1526 (`def module(self, check_guards=True)` :1513, the
  `_unlift_exported_program_lifted_states(..., check_guards=check_guards)` call :1526);
  PR #161178 + #162684). `_guards_code` (declared :1144, populated by
  `_convert_guards_to_code` :1831) is drawn purely from `shape_env.guards`
  (exported_program.py:1849, with the "not a big deal as `_guards_code` is mostly empty
  today" comment at :1853), so dtype/device/id/type guards are NOT checked. Both strict and
  non-strict `.module()` get these checks (derives from shape_env) - the
  differentiator is capture-time soundness, not runtime validation. The
  functional_export.py:937 "Need to attach guards" TODO is the separate new
  functional-export tracer, not the mainline artifact. See export.md.

## Cross-cutting design patterns (recurring, not subsystem-specific)
- **A PROCESS-GLOBAL TRACING FLAG MOVED TO PER-THREAD STATE MUST (a) STILL REACH AUTOGRAD WORKER THREADS AND (b) KEEP ITS
  NO-SESSION READ AT MODULE-GLOBAL COST.** NEW 2026-11-03, off #202198 (KarhouTam, `67b78d633dd`, autoreverted `cfb5f12c55a` the
  same day). Its target, #202042, is real: `is_compiling()`/`is_exporting()`/`is_non_strict_tracing()` are module globals, so every
  thread sees True while any one thread compiles. Two constraints a fix must meet:
  (a) a Python `threading.local` is NOT copied into autograd engine device threads. Those threads get only the C++
  `at::ThreadLocalState`, so CUDA backward tracing in AOTAutograd's joint trace, training-IR export, and non-strict SAC recompute
  would read False. The landed attempt used named keys in C++ TLS (`_C._is_key_in_tls`), the same pattern as
  `cudagraph_trees.py` `_stash_obj_in_tls`.
  (b) The flags are read on EVERY call of the `torch._dynamo.disable` wrapper and in the runtime wrapper's nested-compile-during-export
  check. A pybind TLS probe costs ~90 ns against ~30 ns for the module-global load, and the PR also added a
  `torch.jit.is_scripting()` guard, so `pr_time_benchmarks` caught `disable_overhead` +31% and the autorevert fired.
  RULE: hot-path readers need a cheap negative fast path, e.g. a lock-guarded process-wide session count that lets them return
  False without touching TLS. LANDED 11-04 in the reland (`765b7ef3fd6`): `_SESSIONS_ACTIVE` is raised before stashing and lowered
  after erasing, so it errs only toward probing (`torch/compiler/__init__.py:596-628`); readers are `_SESSIONS_ACTIVE != 0 and
  _IS_KEY_IN_TLS(key)` (`:654`). Side effect: an inherited stale TLS copy is visible only while SOME session runs. The public readers must stay exact: Dynamo folds them by
  function identity, and user code branches on them. Related: the per-call-overhead rule that a benchmark expectation update is a
  landing artifact, and aorenste's #202570, which inlines the same read into the disable wrapper.
- **REMOVING A PUBLIC `torch` SYMBOL CAN BREAK ARCHIVED `torch.package` ARTIFACTS, EVEN A DEPRECATED ONE.**
  `torch.package` implicitly externs `torch` (`_can_implicitly_extern`,
  `torch/package/package_exporter.py:1113-1115` at `66e1182da36`), so an archive's frozen source imports from whatever torch
  loads it, and an archive that imports a removed symbol fails at load with `ImportError`, a failure no in-repo test can see.
  RULE: before deleting a deprecated public symbol, assume old archives import it. Keep a raising or forwarding stub for a
  deprecation cycle measured in archive lifetime, not release cycles.
- **NOTHING MAY START A BACKGROUND THREAD OR PENDING FUTURE FROM `torch.compile()` / FRAME CONVERSION UNLESS IT IS
  FORK-SAFE.** NEW 2026-10-27, off the revert #202167 (`b105ba7fda5`; release/2.15 #202168) of #198747. That PR's
  `prefetch_cache_keys()` ran in `torch.compile(backend="inductor")` and `convert_frame._compile` and started a thread
  hashing the torch/triton sources. Servers (vLLM) build compile wrappers at IMPORT and fork afterwards. Per the
  reporter (UNVERIFIED here), the child inherits the memoized `Future` but not the worker thread, and blocks forever
  in `Future.result()`. It shipped in every 2.15 RC and was caught only by a downstream CI hang. `torch.compile()` is
  cheap and lazy by contract, so callers treat it as safe at import time. RULE: work started there must be lazy
  (done on the first actual compile, in the process that compiles), or must reset its state in an
  `os.register_at_fork(after_in_child=...)` hook. `prefetchable_cache` itself stayed (`torch_key_cache`); only the
  call sites were removed.
- **A BROAD `except ImportError: pass` AROUND AN IMPORT BLOCK TURNS ANY FAILURE INTO A MISLEADING ERROR SOMEWHERE
  ELSE.** NEW 2026-10-21 (from #201168 and the #191314 sub-RFC). `torch/_dynamo/utils.py:135-162`
  defines `NP_SUPPORTED_MODULES` inside one `try: ... except ImportError: pass`, so an unrelated ImportError in that
  block (reported against a new numpy) surfaces later as "cannot import name" from `trace_rules.py`. #191314 (INTENT)
  proposes convention-based lazy registration that would swallow every import failure, which makes a broken
  interface file look the same as one that never opted in. RULE: catch only the optional dependency's own absence
  (`ModuleNotFoundError` with a matching `.name`), keep the guarded block to that one import, and let anything else
  raise.
- **A C++ FAKE TENSOR'S EXACT TYPE IS `torch.Tensor`, SO TYPE-BASED FAKE/REAL CHECKS ARE AMBIGUOUS.** NEW
  2026-10-12 (C++ FakeTensor base landed: #200136, #200130, #191798). `isinstance(x, FakeTensor)`,
  `type(x) is torch.Tensor` ("plain real tensor"), a pickler `dispatch_table` keyed on `FakeTensor`, and
  `FakeTensor.pytype` all give the WRONG answer for a C++ fake (`DispatchKey.Fake`). Use
  `is_fake_tensor(x)` (`torch/_subclasses/fake_tensor.py:324`), which is `isinstance(x, FakeTensor)` or
  `torch._C._is_fake_tensor(x)`, and exclude it explicitly from any path that reads real storage
  (`_try_is_cow_tensor`, `torch/_dynamo/guards.py:289`). For picklers, use `reducer_override`
  (`torch/_dynamo/graph_region_tracker.py:108`) rather than a type-keyed table. The mode is gated by
  `torch/_dynamo/config.py:755` `use_cpp_fake_tensor` (env `CPP_FAKETENSOR`, default off), so a bug here shows only
  when the flag is on. **Review hook:** any NEW `isinstance(..., FakeTensor)` in `torch/_dynamo` is a C++-fake bug
  waiting for the flag flip. **11-07 (#202699, #202701):** `from_meta_and_device` now REJECTS a fake input (BC-breaking; it used to
  re-wrap one made inside an active mode), so `load_guards_state` unpickles under `unset_fake_temporarily()` (`package.py:532`).
  `_get/_unset_dispatch_mode(FAKE)` return an installed C++ mode's wrapper, and `_disable_current_modes` pops and restores it
  (`torch/utils/_python_dispatch.py:456-469`).
- **A VALIDATION PLACED AFTER A SIDE-EFFECTING BINDER IS NOT A VALIDATION.** NEW 2026-09-28
  (#197745). `IMPORT_NAME`'s `isinstance(value, types.ModuleType)` check used to run at the END of
  the handler - after `import_source` had already minted an alias and written it into the traced
  globals (`f_globals[alias] = value`, `torch/_dynamo/symbolic_convert.py:2657`). So a non-module
  `sys.modules` entry was **bound into `f_globals` before** the "Bad import result" graph break
  fired. The check now runs before the `import_source` call (`:2711-2720`) and the push is
  unconditional (`:2742`). GENERAL FORM: when a guard and a binder appear in the same handler, the
  guard's position is part of its meaning; "we graph-break on it eventually" does not undo a write.
  The reland's own comment also records the exemption worth copying - the replay arm needs no check
  because its values are the `DummyModule`s `add_local_mod` admitted.
- **`@cache_method` KEYS ON THE WHOLE ARGUMENT TUPLE, SO ADDING A PARAMETER SILENTLY SPLITS THE MEMO
  INSTEAD OF ERRORING.** NEW 2026-09-28 (#197746). `InstructionTranslatorBase.import_source` dropped
  the decorator for an explicit `self._import_source_memo` dict keyed by `module_name` alone
  (declared `torch/_dynamo/symbolic_convert.py:5559`, read `:2628-2630`, written `:2661` - **only
  past the alias check**, i.e. after `f_globals[alias] = value` at `:2634`). Lifetime is unchanged
  (per-translator). [11-02: #199831 (VT construction stack, landed 10-30) added the parameter after
  all - `import_source(module_name, module=None)`, passed by `IMPORT_NAME` (`:2733-2735`) - and kept the memo
  keyed by `module_name` alone, as this entry argues. A hit now also requires `module is None` or the memo's alias
  to still name that exact module object (`:2605-2607`). A passed module that is not the cached import gets its own
  alias via `install_global_by_id` (`:2622-2625`) and is not memoized (`:2637-2638`).] The reusable point is the failure mode: a memo that silently splits presents as
  a **performance regression, never as a failure**, so nothing in CI can see it - which is why an
  explicit, deliberately-keyed dict beats a decorator on a function whose signature may grow.
- **REPLACING AN ENUMERATION WITH A REGISTRY QUERY CHANGES *WHICH* THINGS MATCH, NOT JUST HOW MANY.**
  NEW 2026-09-28 (#197187), second instance after "a registry transfers the predicate's semantics" (Cross-cutting).
  `_maybe_emit_sync_dealloc` (`torch/_dynamo/symbolic_convert.py:2485-2491`) replaced
  `device.type not in ("cuda", "mtia", "xpu")` with a bail-out unless
  `device.type == torch.accelerator.current_accelerator().type`. That is not a superset: the emit is
  now gated on the process's **current** accelerator, so a CUDA tensor in a process whose current
  accelerator is something else no longer gets the sync. Read every enumeration-to-registry change
  for the cases it DROPS, not only the ones it adds.
- **A SAVE/RESTORE PAIR IS CORRECT ONLY IF THE SETTER WRITES EXACTLY THE STATE THE GETTER READS.
  DYNAMO'S GLOBAL-STATE RESTORE SILENTLY TURNS OFF `torch._inductor.config.deterministic`.** NEW
  2026-09-26, off issue #198563 (Bizuayeu). **FIXED 2026-11-07 by #198572 (AnkitNakhawa, `1a3f3982b1c`):** the restore
  now calls the C++ setter `torch._C._set_deterministic_algorithms(prior_deterministic, warn_only=...)`
  (`convert_frame.py:380-381`), which writes only the global flag. The text below is the pre-fix mechanism; the rule stands.
  `convert_frame.py:351` saves `prior_deterministic = torch.are_deterministic_algorithms_enabled()`
  (one bool) and `:380-381` restores it with `torch.use_deterministic_algorithms(prior_deterministic,
  warn_only=prior_warn_only)`. But that setter **also** assigns `inductor_config.deterministic = mode`
  (`torch/__init__.py:1924`, inside `use_deterministic_algorithms` at `:1764`). The global flag is
  `False` unless the user set it, so **the first compiled frame writes `False` over an Inductor config
  the user set via `TORCHINDUCTOR_DETERMINISTIC=1`** - every kernel generated afterwards carries
  `'deterministic': False` in `inductor_meta` and reductions resume benchmarking their candidate
  configs. **THE RESTORE IS LOSSY IN THE WRITE DIRECTION: it reads one variable and writes two.**
  RULE: for every save/restore around a global, check the SETTER's full write set against the
  GETTER's read set; if the setter writes more, the restore is a clobber, not a restore. This is the
  same family as the 09-25 stance leak (a save/restore pair spanning a call is not protected by the
  GIL) but a distinct failure mode - there the pair was thread-unsafe, here it is *asymmetric*.
  **THE REPORT IS A MODEL OF DETECTION AND WORTH COPYING**: the user wrapped the `ContextVar` behind
  the config entry and counted **fifteen writes of `False`**, all from `convert_frame.py` on the main
  thread during model load. Observed consequence was non-determinism across tensor-parallel ranks (two
  ranks benchmarked a persistent-reduction layer norm to different `XBLOCK`, differing on 2 of 2,048
  rows, changing greedy completions run to run). Workaround in the wild: set
  `torch._inductor.config._config["deterministic"].env_value_force = True`, because `__getattr__`
  returns `env_value_force` ahead of `user_override`.
  **Second instance, FIXED 2026-11-17 by #205211 (aorenste, `710b8be19bb`):** `ConfigPatch.__enter__` read the RESOLVED value
  and `__exit__` wrote it back through `__setattr__`, so the read was "effective value" and the write was "user override". A
  never-set key left the patch overridden with its default. Dynamo guards on override presence (#186965), so earlier graphs
  recompiled (fatal under `recompile_limit=1` + `fail_on_recompile_limit_hit`; field trigger: Inductor's lazy pattern
  registration patching `compile_on_one_rank`), and JustKnob-backed keys stayed pinned. The fix saves the raw `user_override`
  (alias chains resolved to their final target) in both `ConfigPatch` and `DynamoConfigPatchVariable` (15-conventions "Config patching").
- **A DEFERRED BENCHMARK-EXPECTATION UPDATE IS AN ATTRIBUTION SINK: THE LONGER IT WAITS, THE MORE
  UNRELATED DRIFT IT LAUNDERS INTO YOUR COMMIT.** NEW 2026-09-26, from the reland of benjaminglass1's
  warm-cache stack. The expectation update is not per-member (contrary to the 09-23 THIRD INSTANCE note
  under the `merge -i` entry below): the whole update sits in ONE
  commit at the BOTTOM of the stack (`56a92e407e9`, #195951), sized for the stack's AGGREGATE effect.
  What it actually contains is the lesson. `benchmarks/dynamo/pr_time_benchmarks/expected_results.csv`
  went from **36 rows to 50** (+98/-25 lines): **1 row is the stack's own win**
  (`runtime_overhead_eager_cpu` 193900 -> 171200, **-11.7%**, which is what the stack was for); **5
  rows move DOWN** for adjacent reasons (`basic_modules_ListOfLinears_inductor`,
  `..._gpu_force_shape_pad`, `sum_floordiv_regression`, `symint_sum`, `symint_sum_loop`); **13 rows
  move UP**, i.e. record REGRESSIONS this stack did not cause - all eight `dtensor_dispatch_*` rows
  (+4% to +9%), both `nn_module_guard_eval*` (+3.4%), `add_loop_inductor_dynamic_gpu` (+3.9%),
  `aotdispatcher_partitioner_cpu2`, `basic_modules_ListOfLinears_eager` (+4.8%), `basic_NestedModule_
  eager`, `mm_loop_inductor_gpu`; and **14 rows are BRAND NEW** (`diffusion_dit_*` x4,
  `disable_overhead`, `float_args`, `runtime_overhead_inductor*` x8) - benchmarks that had no pinned
  expectation at all. **Consequence: `git blame` on a `dtensor_dispatch_collectives` regression now
  answers "benjaminglass1, [dynamo] Improve speed of checked device index".** RULES: (a) update the
  expectation file in the same PR that moves the number, because a re-baseline done days later is a
  full regeneration and cannot distinguish your delta from everyone else's; (b) when reading that
  file's history for a perf regression, **the commit that re-pinned a row is evidence of WHEN, not of
  WHO**; (c) a row appearing for the first time is not a win or a loss - it is a benchmark that was
  previously unguarded, and `disable_overhead`/`runtime_overhead_inductor*` becoming pinned here is
  the actually-good news buried in the diff.
- **A COMPILE-TIME EXPECTATION IS KEYED ON THE INTERPRETER VERSION AS WELL AS THE CODE.** NEW 2026-10-05, off
  #199535 (reland), which moved the `pr_time_benchmarks` image from Python 3.10 to 3.11 and rewrote
  `expected_results.csv` wholesale (`add_loop_eager` -12.2%, `add_loop_inductor` -15.2%). Every open perf PR whose
  claimed delta was measured against the old table must be re-measured on the new interpreter before its numbers
  mean anything, and a Python-minor CI bump is a re-baseline event for every row, not a no-op.
- **A TEST THAT PINS AN UNSUPPORTED CASE IS A LANDMINE FOR THE PR THAT SUPPORTS IT.** 2026-08-06:
  #191817 added `test_subgraph_reuse_pytree_unsupported_leaf` asserting an opaque leaf retraces every call;
  #192003, whose CI base predated it, made sourceful objects reusable and was autoreverted ~50 min after
  landing, then relanded with a byte-identical product diff and the test split into sourceless/sourceful
  cases. Name negative-capability tests so the split is obvious, and before counting a revert as a defect,
  diff the pre-revert and reland product code - identical means landrace, not breakage.
- **TWO TESTS OF ONE FUNCTION CAN DISAGREE ABOUT ITS CONTRACT, AND NO HOST THAT RUNS ONLY ONE OF THE TWO
  LAYOUTS CAN DETECT IT.** NEW 2026-09-21, off the 21-PR `[precompile]` mass revert (#197262 and twenty
  dependents, reverted `70f4f9b1e72`..`588393c5c84`; failing test
  `test_precompile_package.py::TestPrecompilePackage::test_torch_roots_trust_torch_path_only_when_this_file_is_in_it`).
  `_torch_roots` is DESIGNED to return every spelling of the torch package directory - one test,
  `test_torch_roots_follow_a_symlink_farm_into_the_store`, pins that under a per-file symlink farm the
  farm AND the store are both roots. A sibling test asserted the result is **exactly** the one directory.
  On a host with no symlink farm (all of OSS CI) both assertions hold; on a build link-tree that
  IS a per-file symlink farm, the equality one fails. **The product code was never wrong.** Rules:
  (a) **when a function's contract is "returns every spelling of a path", an equality assertion anywhere
  in its suite is a latent host-layout dependency**; (b) a test suite has to be checked for INTERNAL
  CONSISTENCY about the contract, not only for passing - a green suite proves the tests agree with the
  host, not with each other; (c) any helper reading `sysconfig`, `site`, `sys.prefix`, `__file__` or
  `realpath` is host-layout-sensitive by construction and cannot be validated by OSS CI alone.
- **THE COST OF A DEFECT AT THE BOTTOM OF A GHSTACK IS THE REVERT BLAST RADIUS, NOT THE SIZE OF ITS FIX.**
  NEW 2026-09-21, same event. #197262's approving review named the failing assertion, correctly classified
  it ("only breaks on a host layout upstream CI does not use"), and waived it: *"Both are one-line changes
  and should ride along in the next amend rather than block."* The one-line change cost 21 reverts and
  2h24m of mergebot time. **Review rule: a known defect in the BOTTOM commit of a stack is blocking
  regardless of fix size.** Corollary for agent review: a reviewer that states *"I could not run anything
  here"* can identify a host-layout dependency and can never discharge one, so a request of the form
  "please confirm on runner X before merge" must route to a named human or it does not happen - on this
  PR it named the wrong platform (Windows) and had no owner.
- **A MODULE'S NAME IS NOT ITS IDENTITY: `import distutils` RESOLVES TO SETUPTOOLS' VENDORED COPY UNDER A
  DEFAULT INSTALL, CHOSEN BY AN ENVIRONMENT VARIABLE.** NEW 2026-09-20, off #197264 (bobrenjc93,
  `9789899e773`). `graphlib`, `queue`, `code` and `distutils` are all stdlib names a third party ships,
  and `SETUPTOOLS_USE_DISTUTILS` decides which `distutils` you get - **which is exactly the
  config-chooses-the-implementation shape that any "is this ours?" predicate exists to catch.** So
  ownership must be decided by where the top-level module RESOLVES (a placed `__file__`, else the inittab
  or the frozen table), never by a name prefix - `_is_library_module`, _(re-verified 10-17: re-landed as #197965 `19a1daa3f5d`; `def _is_library_module` is at
  `precompile_package.py:726`.)_ **The asymmetry in the rule is the transferable part: a
  top-level name must be POSITIVELY located, but an inner name only has to not be located ELSEWHERE**,
  because `pyexpat.errors` (registered by pyexpat's C init, no `__file__` and no `__spec__`) and
  `torch.ops` (a `ModuleType` subclass whose `__file__` is a class attribute the module dict never sees)
  are legitimate and would otherwise lose their waiver, while a shadowed `collections.abc` under
  `site-packages` correctly loses it. One documented escape hatch that is itself the failure mode: **a
  frozen torch leaves `_torch_roots` nothing to anchor to, and then every torch name is waived on its
  name alone.** Companion (#197265, `_module_namespaces` at `:916` - **also reverted; re-rolled as #197967**): **a config module
  (`torch.utils._config_module.ConfigModule`) is never trusted, whoever owns it and however it is
  reached** - and the refusal is written as a trust verdict inside the judging phase rather than as a
  filter on what gets collected, so a config module recovered from an `__import_x` alias is refused
  identically to one bound plainly. **When a predicate has a collection phase and a judging phase, put
  the exclusion in the judge; an exclusion in the collector is silently bypassed by every alternate
  route into the set.**
- **A CLASSIFICATION SET OVER AN OPEN ENUM MUST FAIL CLOSED, AND A TOTALITY TEST IS HOW.** NEW 2026-09-20,
  off #197267/#197268 (bobrenjc93, `8dee88ecfbe`/`438d94b5c26`). The precompile policy partitions
  `GuardBuilder`'s guard types into four sets (`_SHAPE_BEARING`, `_UNMODELLED`, `_NOOP`,
  `_INVARIANT_DROPPABLE`, formerly `torch/_dynamo/precompile_package.py:1042/:1074/:1098/:1123`; RE-LANDED via #197968/#197969, now `_SHAPE_BEARING_GUARD_TYPES` :1379, `_UNMODELLED_GUARD_TYPES` :1418, `_NOOP_GUARD_TYPES` :1444, `_INVARIANT_DROPPABLE_GUARD_TYPES` :1469 -);
  `test_guard_policy_classification_is_total` enumerates every uppercase callable on `GuardBuilder`
  through `dir` (so a method added on a base or mixin counts) and asserts the sets cover all of them,
  contain nothing else, and are pairwise disjoint. **The point is the default: a guard type added to
  Dynamo FAILS THIS TEST until someone triages it, and is KEPT unconditionally until then** - the
  opposite of a best-effort list that rots silently. Two supporting calls worth copying: the droppable set
  is **derived from** `CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES` rather than re-listed,
  "so the two cannot disagree" (the correct remedy for the four-places-literal duplication recorded
  2026-09-19, applied here and still not applied to the `("TYPE_MATCH", "BUILTIN_MATCH")` pair itself);
  and **`EMPTY_NN_MODULE_HOOKS_DICT` is CONFIG-DEPENDENT** - a no-op under the default
  `skip_nnmodule_hook_guards`, a real `SEQUENCE_LENGTH` with the skip off - so it is classified
  shape-bearing rather than droppable, and a separate test pins the config-dependent answer. **A
  classification that a config flag can move is not a constant; name the flag in the test.**
- **A TRACER NORMALIZATION THAT PRESERVES A VALUE'S CONTENTS STILL DESTROYS INFORMATION WHEN THE CALLEE
  DISPATCHES ON THE ARGUMENT'S TYPE.** NEW 2026-09-18, off #196717 (karatarassul4-max, `f8b9e42de93`,
  approved by anijain2305). UNVERIFIED against `path:line`. In eager,
  `torch.Tensor(torch.Size([1, 4]))` selects the **size** overload and gives shape `(1, 4)`. During
  Dynamo/FX tracing **`torch.Size` is normalized to a plain tuple before the FX node arguments are
  stored**, so the generated call is `torch.Tensor((1, 4))`, which selects **sequence/data** semantics
  and gives shape `(2,)`. Silent wrong answer, no error, no graph break. Fixed by making the overload
  explicit (`torch.Tensor(size=...)`) for the single-`SizeVariable` case only; plain tuples and lists
  keep data semantics. **RULE: when a normalization erases a subtype, enumerate the overload sets
  reachable from that argument - "same contents" is not "same input" to an overload resolver.** Third
  member of the family with "a float guard must compare bitwise" (#192604) and "float `==` is not value identity"
  (#192608): in each case something one would naturally call "the same value" was not the same input.
- **A CONCURRENCY TEST SUITE SHOULD RUN BOTH WITH AND WITHOUT A SANITIZER, BECAUSE THE SAME TESTS FAIL
  DIFFERENTLY IN EACH.** #201685: its test plan runs the free-threading tests in both modes, and
  against its parent `test_reset_race` hits a heap-use-after-free under ASAN, while `test_lru_reordering` times
  out on the free-threaded build without ASAN and fails differently under it. The rule is not
  Dynamo-specific. **The Dynamo-specific half:** #201685's body states that nothing synchronized
  `ExtraState`, which confirms the "`ExtraState` has no lock" design argument from the DRAFT PR bodies
  #195347/#195355. A second surface is in #196637 (next entry):
  per-region eval-frame flags, including `isolate_recompiles`' id and `skip_guard_eval_unsafe`, leak
  across threads. _(UPDATED 11-18: the lock LANDED as `CodeLock` in #201685 (`7c526b51214`, 11-17),
  a per-code-object critical section around every `ExtraState` touch, so `reset_code` can no longer free state mid-call.
  The no-lock hazard is retired for main. Still open: the stance is process-global (draft #205524 moves it to a
  `ContextVar`), and guard accessors hold borrowed references from containers.)_
- **THE "FREE-THREADING" QUALIFIER ON THE STANCE-LEAK BUG IS WRONG: IT REPRODUCES UNDER THE GIL.**
  NEW 2026-09-25, off **#196637** (alexmalyshev, "Make Dynamo's per-region eval-frame flags
  thread-local", OPEN and APPROVED at the time).
  This is the named fix for the stance-leak surface above. Four flags in `eval_frame.c` describe "the Dynamo
  region the CALLING THREAD is currently inside" but were stored **process-wide**:
  `current_isolate_recompiles_id`,
  `skip_guard_eval_unsafe`, `fullgraph_compiled_frame_count`, `fullgraph_error_on_nested_compile`.
  **The mechanism is the save/restore pair, not the data race.** `compile_wrapper` save/restores each
  flag around *every* call to a compiled function, so with two threads the pairs interleave: thread A
  enters its region, thread B overwrites the global, and A runs the rest of its call under B's value;
  unwinding in the other order leaves B holding A's "prior" value **permanently**. Consequences differ
  per flag and one is a correctness bug, not a perf bug: `current_isolate_recompiles_id` picks the
  bucket in `ExtraState::cache_entry_map`, so a leak files one region's compilations under another's;
  **`is_skip_guard_eval_unsafe` leaking means a thread inside
  `set_stance(skip_guard_eval_unsafe=True)` turns guard evaluation OFF FOR EVERY OTHER THREAD - a
  silent wrong answer.** **Free threading only widens the window enough to hit it reliably.**
  **SAME RULE AT THE PYTHON LAYER, 2026-10-11 (#198557, landed):** the precompile installed driver wrapped each served
  call in `torch.compiler.set_stance("fail_on_recompile")`, a save/restore of the process-global `_stance`. So while one
  thread was inside a served call, every other thread's `torch.compile` raised on its first compile, and overlapping
  calls restored out of order. The fix does not make the stance thread-local. It moves the POLICY onto the callable:
  a `_RefuseRecompileCallback` is bound once into the artifact's `OptimizeContext.callback` before `context(fn)`
  captures it, and `_callback_from_stance` keeps it under every compiling stance (`eval_frame.py:410`, `:411-417`).
  **Corollary: a per-callable policy belongs on that callable's context callback, never on the global stance**, and
  `_callback_from_stance` must special-case any such callback, or `force_backend` / `eager_then_compile` would
  silently replace it.
  Three durable rules. (a) **A save/restore around a process-wide global is a concurrency bug even
  under the GIL** - the GIL serializes instructions, not the span between a save and its restore, so
  any state whose lifetime is "the duration of a call" must be thread-indexed, not saved-and-restored.
  (b) The fix uses **`Py_tss_t` slots holding a tagged scalar, deliberately NOT `__thread` /
  `__declspec(thread)`**, so the extension stays portable across `dlopen` and Windows; the file already
  used `Py_tss_t` for `eval_frame_callback_key`. A fresh thread then starts at the inactive defaults
  instead of inheriting whatever another thread last set. (c) A
  global -> thread-local conversion is not automatically conservative, because code that relied on the
  value being visible cross-thread silently changes behaviour (public instance: #202198 under
  Cross-cutting design patterns, where a per-thread flag must still reach autograd worker threads). **Tier: LANDED 2026-09-30** (`fd23299d969`,
  #196637): the four flags are `Py_tss_t` slots at `torch/csrc/dynamo/eval_frame.c:30-33` (raw get/set helpers
  `:56-94`; `get_current_isolate_recompiles_id` `:128`). `eval_frame_cpp.cpp` now reads them through accessors,
  not `extern`s (`torch/csrc/dynamo/eval_frame_cpp.cpp:397`, `:405`, `:506-517`, `:561`). Rule (c) is now the
  live review question for any regression reported against nightlies from
  10-01 that involves a stance set on one thread being observed on another. **Not fixed by this:** the
  unsynchronized `ExtraState` cache list (LRU `move_to_front` splice race). **Stopgap LANDED 10-01**
  (#199210, `b572c7e7ac3`): `use_lru = false` under `Py_GIL_DISABLED` (`torch/csrc/dynamo/extra_state.cpp:20-26`),
  so steady-state hits no longer splice. The list is still unlocked: `invalidate` -> `move_to_back` still splices,
  and `_set_lru_cache(True)` (now returns the prior value, `:579`) reopens the race. _(UPDATED 11-18: #201685 put every
  splice under `CodeLock`, so this race is closed in main. `use_lru` stays off under `Py_GIL_DISABLED` (`extra_state.cpp:25`).)_ **Test rule:** a test that
  asserts cache-entry ORDER must pin the mode with `torch._dynamo.testing.lru_cache_reordering`
  (`torch/_dynamo/testing.py:591`), or it fails on free-threaded builds.
- **`@torch.fx.wrap` DOES NOT AFFECT DYNAMO.** NEW 2026-09-18. It only affects FX symbolic tracing; under `torch.compile` a
  `torch.fx.wrap`-decorated function is traced normally. The remedy is `@torch._dynamo.disable`, and
  **the decorator ORDER is load-bearing: the
  `_dynamo.disable` must be INNERMOST**, because `torch.fx.wrap` registers the module global by NAME
  (`torch/fx/_symbolic_trace.py:1587-1589` at `66e1182da36`) and
  `_patch_wrapped_functions` (`:1398`) resolves that global at trace time, so `has_side_effect`
  (`torch/fx/node.py:145`) has to be
  registered against the same wrapper object the global is bound to - otherwise the traced node is not
  recognised as side-effectful and `eliminate_dead_code` can DROP it. This is the mirror image of
  "`@forbid_in_graph` does not bind FX" (a Dynamo-only marker an FX tracer ignores); here an FX-only marker
  is mistaken for a Dynamo one. **RULE: the two tracers' decorator vocabularies do not overlap, and
  neither one's marker is a no-op in the other's presence - it is a silent no-op.**
- **NEW 2026-09-06 (#196054, #196135): `Any -> object` IS SAFE EXACTLY WHEN THE VALUE'S ONLY OPERATIONS
  ARE THE ONES `object` SUPPORTS - a call, an index or an attribute read makes it a PROTOCOL question,
  not an annotation question.** bobrenjc93's typing chain reached `torch/_dynamo` in these two PRs and
  states the predicate explicitly: the payloads converted are ones that are only **stored, serialized, or
  rendered** (replay/graph-bytecode/code-context registries, exception args, `StopIteration` values,
  backend identifiers, diagnostic messages), and #196054 **deliberately keeps `PyCodegen = Any` because
  that value is INVOKED**. Two corollaries a reviewer should apply mechanically. (a) Widening a
  **parameter** is only sound for READ-ONLY protocols: `Sequence[object]` / `Mapping[str, object]` accept
  more callers, whereas `list[object]` accepts fewer - `list[T]` is invariant, so it REJECTS
  `list[VariableTracker]`. That is bobrenjc93's own 08-11 argument used in the opposite direction, and the
  two PRs get it right in both. (b) An annotation-only diff still has one runtime risk worth checking:
  an **unquoted** annotation naming a `TYPE_CHECKING`-only import is a runtime `NameError` at class-body
  evaluation. Check exactly this rather than waving a diff through as "types only". (c) Narrowing a READ surface (`dict[str, Any]`
  -> `dict[str, object]`) is a runtime no-op but a TYPE-CHECK break for every caller that assigned the
  value to a precise type, and those callers can live outside pytorch/pytorch where OSS CI and a bot
  approver cannot see them.
- **NEW 2026-08-26 (#193587): an eager-vs-compiled EQUALITY assertion is not a graph-break test.**
  `test_exception_traceback_tb_lasti_graph_break` existed to guard a graph break and asserted only that
  eager and compiled results matched - which passes whether or not the graph break happens, and whether or
  not it carries the right message or hint class. It could not have caught the hint regression it was named
  for. It now also pins the graph-break message and asserts the hint is not the Dynamo-bug one.
  **Rule: if the behavior under test is "Dynamo breaks HERE, with THIS explanation", the test must assert
  the break and its message. Numeric agreement is implied by the fallback and proves nothing about it.**
  Same shape as the standing rule that a behavior-preserving regression is invisible to correctness tests.
- **NEW 2026-08-26 (#185902, jansel): flipping a long-standing opt-in to ON BY DEFAULT does not just expose
  the feature - it exposes every code path that was only ever exercised under the opt-in.** Enabling
  `torch.compile` for RNN/GRU/LSTM by default (removing the `config.allow_rnn` gate) immediately surfaced a
  latent mkldnn one-layer-LSTM decomposition bug: the decomposition was selected whenever merely the INPUT
  did not require grad, which is the ordinary case in module usage while PARAMETERS do, so AOTAutograd chose
  an inference-only mkldnn path and then failed treating mkldnn's undefined workspace output as a tensor.
  The fix had to gate the decomposition on grad mode AND every LSTM tensor input. **Two review consequences:
  price a default flip as "the opt-in path now runs on every input distribution", and expect it to move CI
  baselines legitimately** - this PR intentionally re-recorded graph-break / calls-captured /
  eager-fallback rows for three TorchBench models across three baseline CSVs, so a capture-metric delta in
  that window is expected and is not a regression.
  **UPDATE 2026-08-28 - #185902 was REVERTED by jansel himself (`8129e21da22`) for "perf regressions in
  dashboard", and the revert makes this invariant STRONGER and adds a third consequence.** Everything above
  still holds and is still the right way to review a default flip. What the two-day life of the change adds:
  **(c) the failure that kills a default flip need not be a correctness failure at all.** Nothing broke.
  No test failed, and the accuracy baselines had already been re-recorded in the right direction. The flip
  died on an AGGREGATE PERFORMANCE DASHBOARD - a signal that arrives days after merge, that no CI job
  blocks on, and that no unit test can express. **So the real gate on "turn X on by default" is a benchmark
  suite with a multi-day feedback loop, and a default flip should be planned with that latency in mind
  (land behind the flip, watch the dashboard, then flip) rather than merged as a normal PR.**
  **(d) Do not couple a latent-bug fix to the flip that exposed it.** The revert took the mkldnn
  decomposition fix out with it (`torch/_decomp/decompositions.py`, predicate back to `input.requires_grad`),
  so a real bug that had been fixed is latent again and merely unreachable while the feature is opt-in. That
  fix stood on its own and should have landed separately and first. A reland must re-carry it.
  **(e) The reversion cost is proportional to the baseline churn**: 26 `ci_expected_accuracy` torchbench CSVs
  had to move back. Baseline churn is not just review noise, it is the flip's undo cost.
- **NEW 2026-08-26 (#191281, aperson30): iterating a live `dict.items()` view during tracing can race
  Dynamo's OWN cleanup, because the dict may be the module `globals()` Dynamo writes into.**
  `get_items_from_dict`'s exact-dict branch returned the live view while its other two branches already
  materialized lists; the dict being drained can be the defining module's `globals()`, which is exactly
  where Dynamo installs `__compiled_fn_*` / `__resume_at_*` names and removes them via `CleanupHook` weakref
  callbacks fired at GC time. A callback landing mid-iteration raises
  `RuntimeError: dictionary changed size during iteration`, surfacing as `InternalTorchDynamoError`.
  Returning `list(obj.items())` narrows the window from hundreds of bytecode steps to one C-level loop -
  **the author is explicit that this is not airtight under free-threading**; a provably atomic fix belongs
  in the `CleanupHook`/`CleanupManager` layer. **Durable: Dynamo mutates user-visible global namespaces, so
  any user dict it iterates may be one it is concurrently editing.**

- **Narrowing a bare-exception catch to a dedicated subclass is repeatedly the
  ENABLING move, not a cosmetic cleanup.** Two independent instances in two
  consecutive windows:
  - `BindArgsTypeError` (#190797, `variables/functions.py:228`, caught and re-raised as an observed
    `TypeError` via `exc.raise_type_error` at `symbolic_convert.py:6210-6211`): `InliningInstructionTranslator` caught bare
    `TypeError` from `bind_args_cached` and converted it into a graph break. That
    was over-broad - a `TypeError` thrown while *wrapping* an argument was
    misreported as a bind failure - and a graph break can never satisfy a CPython
    test that asserts a catchable `TypeError`. Narrowing to a subclass is what made
    rerouting to an observed exception safe, and it deleted **89**
    `dynamo_expected_failures` sentinels.
  - `TritonUnavailableError(RuntimeError)` (#190324, `_dynamo/exc.py:548`):
    `has_triton()` needed to swallow "no Triton backend for this device" without
    swallowing unrelated `RuntimeError`s. Subclassing `RuntimeError` keeps existing
    catchers working while letting the one caller that wants the specific signal ask
    for it.
  **Rule: when a broad `except` both loses information and blocks a behaviour
  change, the fix is a new exception subclass at the raise sites, not a wider
  `try` or an error-message match.**
- **The `tp_*_impl` slot-handler METHOD NAMES on VariableTracker are a de-facto PUBLIC API:
  out-of-tree code that looks them up by name breaks on an internal rename, and no PyTorch CI job
  covers that code.** #191011 renamed `getattro_impl` to `tp_getattro_impl`, the **THIRD** rename of
  that one hook, so a probe chain such as
  `getattr(VT, "getattro_impl", None) or getattr(VT, "var_getattr")` finds neither name.
  **Two rules:** (a) when renaming a slot handler, the blast radius includes
  name-based probes you cannot grep for; (b) a name-probe fallback
  chain should raise an explicit "unsupported PyTorch version" error naming the class rather than
  a bare `AttributeError`.
- **The inverse coupling, same family (NEW 2026-08-27, #194556): Dynamo's attribute path branches on the
  IDENTITY OF SPECIFIC C-EXTENSION BINDING LIBRARIES, so when one of them changes its representation,
  `torch.compile` breaks while eager keeps working.** `UserDefinedObjectVariable.var_getattr` has named
  branches for pybind11 instancemethods (`torch._C._dynamo.utils.is_instancemethod`) and Cython functions
  (`is_cython_function`) at `torch/_dynamo/variables/user_defined.py:355-360`. Triton's pybind11 ->
  nanobind migration (triton-lang/triton#10283) made `type(x).__dict__["m"]` an unbound `nb_method` while
  `x.m` is a bound `nb_bound_method`; neither branch matched, the descriptor fell through to the
  plain-class-variable path, and across a graph break Dynamo reconstructed the UNBOUND descriptor - the
  call then ran without its receiver ("missing `self`"). **Two rules.** (a) **Prefer the PROTOCOL to the
  library**: the fix (`user_defined.py:4409-4410`) tests `inspect.ismethoddescriptor(type_attr)` and
  returns `GetAttrVariable(self, name, source=source)`, i.e. it emits a real `getattr` and lets CPython's
  descriptor protocol bind the receiver, rather than adding a fourth named library. (b) **Do not record a
  `py_type` you inferred from the CLASS attribute** - the unbound descriptor's type is not the type
  instance access returns, and recording it lets Dynamo specialize `type()`/`isinstance()` on the wrong
  answer; #194556 deliberately leaves `py_type` unspecified where the two older branches pass
  `type(type_attr)`. **No CI covers this**: it surfaced only when someone bumped the Triton pin (#190440),
  and Triton is a build dependency of Inductor, so its binding choices reach Dynamo's correctness surface
  with no OSS signal.
- **A soundness check that depends on COMPLETE bookkeeping should degrade, not
  hard-fail, when the bookkeeping is incomplete.** #192009's stated reasoning
  (still OPEN - TENTATIVE): after three separate `traced_sources` under-recording
  paths were found while investigating one bug, `build_subgraph_input_mapping` was
  changed from RAISING to logging and returning `None`, because "not reusable" is
  the correct conservative answer and a fourth missed path should cost reuse rather
  than the whole compile. Applies to any optimization gated on an
  exhaustively-recorded read/write set.
- **A per-TYPE memo in the tracer is a lifetime leak AND load-bearing for compile time, so it cannot be fixed by
  deleting it.** `functools.cache`/`lru_cache` keyed on a `type` holds a strong reference to that type, which pins
  locally-defined classes and everything their methods close over. Dynamo's slot/attribute-table lookups are
  memoized exactly this way (`_tp_type` and `_flags_from_ml_flags` in `variables/base.py` with unbounded
  `@functools.cache`; `_get_cached_slots` at `variables/object_protocol.py:176` with `@lru_cache(maxsize=256)`).
  Removing all three (#191541, 2026-08-11) cost **+17.0%/+18.6% compile-time instruction count on
  `basic_modules_ListOfLinears_eager`** and was autoreverted, so **as of current `main` the leak is a KNOWN,
  UNFIXED property**. The general fix shape: **re-key the memo on a VALUE DERIVED from the type (here, the slot
  masks) rather than on the type object** - keeps memoization, drops the reference. Also note the two axes are
  independent and were conflated by that PR: BOUNDEDNESS (`maxsize`) limits how much is retained, while the KEY
  determines whether types are retained at all.
- **A long-lived WIDE-RENAME PR is a revert vector for anything that lands into its conflict surface while it
  waits, and the regression it causes is invisible to CI.** #191011 (2026-08-11) shipped nine mechanical handler
  renames across 26 files after 17 days and four rebase rounds, and its final rebase silently deleted 9
  declarative `tp_` tables that #189434 had added the previous day - leaving `unsupported_attr`
  (then at `variables/base.py:425`; **DELETED 2026-09-04 by #193983, the symbol no longer exists**)
  with zero users. Nothing failed, because **a declarative-table -> hand-written-dispatch
  regression is BEHAVIOR-PRESERVING by construction**: the restored imperative code computes the same answers the
  table did. Three rules: review a rebased wide PR by **diffing it against its new base**, not by re-reading the
  intended change; **treat "N tables exist" as a measurement to re-take, not a fact to carry** (the tp_ table
  counts regressed 19/19/23 -> 18/17/19 in one commit); and **an AI review is pinned to the commit it read** -
  #191011's "no functional issues found" review was performed 17 days and several rebases before the landed
  version, and was true of what it saw.
- **`@pytorchbot merge -i` over `pr_time_benchmarks` does not skip the check, it defers it into an autorevert
  ~1-2 hours later.** Both `_dynamo` autoreverts on 2026-08-11 (#190623, #191541) merged with `-i` while the
  mergebot's ignored-checks list explicitly NAMED the `pr_time_benchmarks` jobs; #191541's benchmark had already
  failed identically on a merge attempt two days earlier. Corollaries: **pin the threshold CI measures, not the
  one your box produced** (#190623 pinned `runtime_overhead_eager_cpu` at 158800 against a CI value of ~193414,
  even though its optimization genuinely moved ~213800 -> ~193400, so a real win was reverted as a regression);
  and **read the autorevert bot's auto-invoked diagnosis before reacting** - it correctly separated these two
  identical-looking reverts into a one-line threshold fix and a redesign.
  **FOURTH INSTANCE, 2026-09-30, a new check class: `dynamo-cpython-test` "Unexpected success".** #199043
  (jayzuccarelli, `is_pybind11_enum_member` crash on an Enum with a member named `name`, for #199019) merged
  `-i` at 18:42Z with the mergebot ignoring `dynamo-cpython-test`, and was autoreverted 00:13Z. The fix was
  CORRECT; it made CPython's `test_enum.py::TestSpecial::test_enum_with_value_name` pass, and its sentinel
  `test/dynamo_expected_failures/CPython313-test_enum-TestSpecial.test_enum_with_value_name` was still present,
  so the harness failed the shard with `RuntimeError: Unexpected success, please remove ...`. **A CPython-parity
  fix is BY CONSTRUCTION a candidate to flip expected-failure sentinels**, so for any `_dynamo` bug fix: run the
  relevant `test/dynamo/cpython/` module and delete the sentinels it turns green in the same PR (the author's
  re-push removed two). A red `dynamo-cpython-test` on a fix PR is more likely "you fixed more than you tested"
  than flakiness. The linked issue #199019 stayed CLOSED/COMPLETED after the revert.
  **THIRD INSTANCE, 2026-09-23, and it widens the rule in two ways** (benjaminglass1's seven-PR
  warm-cache stack, #195951/#197451/#197566/#197733/#198019/#196771). He merged the stack at 15:10Z
  with `-c ignoredsignal` and self-reverted all six at 21:32Z with the message *"Didn't update benchmark
  results, blocking viable/strict"*.
  (a) **The deferred consequence is not always an autorevert. It can be `viable/strict` simply refusing
  to advance** - no bot fires, nothing looks broken in `main`, and the branch downstream consumers pin
  quietly stops moving until a human notices. Latency here was **6h20m**, versus ~1-2h for an autorevert.
  So "no autorevert appeared" is not evidence that ignoring the check was safe.
  (b) **The unit of the revert is the STACK, not the PR.** One un-updated expectation file took down all
  six, including #197566, which is labelled `[cuda]` / `release notes: cuda` and touches no Dynamo path.
  **A per-call-overhead PR by construction MOVES the number the expectation file pins**, so for per-call-overhead work
  the expectation update is a landing-blocking artifact of EVERY member of the stack, not a follow-up -
  and a stack of N such PRs has N chances to forget it and one shared failure. (Its reland put the whole
  update in one bottom commit instead; see the deferred benchmark-expectation entry above.)
- **`torch.compile` degrades to a CORRECT NO-OP, so "the numbers are right" is never evidence that it
  ran.** `torch/_dynamo/eval_frame.py` gates `torch._dynamo.optimize` on
  `justknobs_check("pytorch/compiler:enable_dynamo")` and returns a `_NullDecorator` when it is false
  (`torch/_dynamo/eval_frame.py:2087-2092` at `66e1182da36`).
  JustKnobs is a killswitch, so any stub or environment where `justknobs_check` defaults to `False`
  disables Dynamo **process-wide, silently, with byte-identical output** (upstream
  `torch/_utils_internal.py:267` therefore defines it `default=True`, its docstring stating that OSS "always
  ha[s] everything turned on"). **DISCRIMINATOR:** register a probe backend and assert it is invoked -
  `@register_backend def probe(gm, ex): called.append(gm); return gm.forward`, then
  `torch.compile(f, backend="probe", fullgraph=True)(x)` and check `len(called)`; or cheaper,
  `torch._dynamo.explain(f)(x).graph_count`. **Generalized: for any component whose
  failure mode is "fall back to eager", correctness assertions have zero diagnostic power - you must
  assert on the MECHANISM.**
- **Replacing a hardcoded capability set with a REGISTRY transfers the predicate's semantics to whoever
  registers next - and if the predicate is memoized, it transfers ORDER-DEPENDENCE too.** The out-of-tree /
  PrivateUse1 bloc has now produced three memoized registry-fed surfaces with exactly this shape:
  `has_triton()`'s `@functools.cache` (`torch/utils/_triton.py:279`), never cleared on registration;
  `UserDefinedClassVariable._in_graph_classes`, which #194343 DID learn to clear
  (`torch/_dynamo/device_interface.py:918-920`) leaving the pair **half-invalidating**; and now
  #193908's `DeviceInterface.get_cache_system_info()` feeding `CacheBase.get_system()`, whose PR body
  states the constraint outright - "because `CacheBase.get_system()` is cached, the interface must be
  registered before the hook is first sampled." **Rule: a registry-ization PR must state what the
  predicate will mean when an unforeseen party registers, and whether the memo is invalidated on
  registration.** #193908 is otherwise a good model of the hook contract to copy: `None` opts out while an
  **empty dict still participates** in the key, indexed aliases like `cuda:0` are skipped so each backend
  contributes once (moot in-tree since #190326 removed the aliases, but out-of-tree code may register them), and contributed metadata that is non-dict or non-JSON-serializable is warned about and
  skipped rather than breaking unrelated compilation.
- **NEW 2026-09-23: `torch/csrc/dynamo/` IS DYNAMO'S OTHER HALF - THE GUARD EVALUATOR AND CACHE ENTRY LIVE
  THERE, SO DYNAMO HOT-PATH WORK CAN TOUCH NO FILE UNDER `torch/_dynamo`.** benjaminglass1's 6-PR
  warm-cache-overhead sweep had **three members outside `torch/_dynamo`**: #197451
  (`torch/csrc/dynamo/guards.cpp`, `METH_FASTCALL` + ~50% off the Inductor-utilized guard functions), #198019
  (`torch/csrc/dynamo/cache_entry.cpp`, ~3us = 20% of remaining warm-cache overhead from one cached C-str ->
  Python-`str` conversion), and #197566 (`torch/cuda/__init__.py`). Any work measured in microseconds per call
  is disproportionately likely to land there, because that is where the microseconds are. **A
  `--author X -- torch/_dynamo` commit count understates anyone working on the C++ side.**
- **NEW 2026-09-03: A SPEEDUP UNDER `--backend=eager` IS PROOF THE HARNESS IS NOT MEASURING COMPILATION -
  AND IT SAT IN THE OFFICIAL DYNAMO BENCHMARKS UNDETECTED.** #195703 (azahed98, `540343c509a`, approved by
  anijain2305) found that `benchmarks/dynamo`'s HF LLM path built a compiled model and then **never called
  it** - `generate` used the uncompiled callable, so the reported speedup came entirely from a SECOND bug,
  a Transformers default-compile setting left enabled in the generation config, which compiled the decode
  while prefill stayed fully eager. **The tell is the control arm:** `--backend=eager` also reported a
  speedup (1.770x). Real numbers after the fix: inductor **1.683x -> 3.171x**, eager **1.770x -> 1.108x**,
  traced events 1,293 -> ~3,700. **Rule: every compile benchmark needs an eager control whose expected
  result is ~1.0x, and a mechanism assertion (traced-event or graph count) alongside the timing** - two
  compile-path bugs cancelled into a plausible-looking speedup for an unknown length of time. Member
  of the "assert on the MECHANISM, not the output" family with "`torch.compile` can be a correct no-op"
  and the fact that `pr_time_benchmarks` fails CI on a WIN as well as a regression
  (`benchmarks/dynamo/pr_time_benchmarks/check_results.py:162`). Note the
  direction: here the harness bug INFLATED nothing and DEFLATED the real win, so "the number looks fine" is
  not protective in either direction.
  **EXTENDED 2026-09-05 with a SECOND clause the eager control arm does NOT cover.** #196060 (azahed98,
  `2183f44e7bf`) found a different bug in the same file three days later: `run_performance_test()` sets
  `niters=1` for HF LLMs and the eager arm honoured it, but the **compiled** warmup ignored `niters` and used
  `warmups()`'s default of **5** - and `compilation_time = dynamo_latency - eager_latency`, so the
  subtraction compared five compiled generations against one eager generation. **An eager control arm still
  reads ~1.0x when the COMPILED arm's iteration count is wrong, so it cannot see this class.** Second clause:
  **a latency DIFFERENCE between two arms is meaningful only if both arms ran the same number of iterations -
  check that the iteration count is set globally and not per-path.** Also worth holding for calibration:
  the measured overcount was **0.117s on 44.565s (0.26%)**, reported with the number rather than as a
  headline. So this harness's defects range from 2x to negligible, which is a further argument that
  plausibility is not a check - #195703's was enormous and this one is invisible, and neither was caught by
  looking at the output.

- **A HARNESS-WIDE CONFIG PATCH THAT STAGES A DEFAULT FLIP HIDES THE DEFAULT IT IS STAGING - TEST THE
  POLARITY IN A FRESH PROCESS - AND IT DOES NOT CROSS A THREAD OR PROCESS BOUNDARY ON ITS OWN.** NEW
  2026-09-29, off the nested-graph-breaks stack (#198949 `28882a2fc3c`, #198962 `fe1c6bc51dc`, #198950
  `c2d341b5507`, all landed). The stack enables `nested_graph_breaks` in the common `TestCase` and benchmark runners
  FIRST, then flips `torch/_dynamo/config.py:585` to `not is_fbcode()`. Two general points, both
  verifiable now. (a) Once the harness patches a flag on, every in-harness test of that flag's DEFAULT
  sees the patched value, so the flip PR's own default test must run in a subprocess (#198950 adds a
  fresh-process `test_nested_graph_breaks_default` for both OSS and fbcode selection "so the lower
  test-harness patch cannot mask the polarity"). (b) Dynamo config overrides are stored in a
  `ContextVar` (`_ConfigEntry.user_override`, `torch/utils/_config_module.py:404`), so a patch applied
  around a test body does NOT reach a fresh thread or a spawned process; distributed test workers and
  per-model benchmark subprocesses need their own wrapper (#198949 wraps `common_distributed`; #198962
  patches the shared runner so direct, spawned and per-model subprocess runs are all covered). Any
  "we ran the whole suite with X on" claim must be checked for which of those paths the patch reached.

- **A GRAPH INPUT'S TRACE-TIME EXAMPLE VALUE MUST BE BUILT WITH THE SAME CONVERSION THE RUNTIME CALLING
  CONVENTION USES - A DTYPE MISMATCH IS A SILENT WRONG ANSWER THAT ONLY SOME BACKENDS SURFACE.** NEW 2026-10-03,
  LANDED #199075 (`0055968fd6a`). `wrap_unspecialized_primitive` traced an unspecialized Python float as
  `torch.tensor(v)` (float32), while codegen passes `pass_arg_as_tensor=True` args through
  `torch._as_tensor_fullprec` (float64). The fix uses the runtime conversion at trace time
  (`torch/_dynamo/variables/builder.py:4112`). eager/aot_eager re-dispatch on the real tensor and tolerate the
  mismatch, but Inductor CPU kernels are specialized on the traced dtype and read an f64 buffer as f32 (`~-9e34`).
  CUDA happened to be correct. Rule: for any value Dynamo lifts to a graph input, the fake/example value and the
  runtime argument must come from ONE conversion function. Test it with a backend that bakes dtypes into codegen
  (Inductor), because `backend="eager"` tests are structurally blind to this class. The existing `random` tests all
  used eager, which is why the bug lived from #188235 to #199075.

- **A MODULE-LEVEL CONTAINER THAT ANOTHER MODULE IMPORTS BY NAME MUST BE MUTATED IN PLACE, NEVER REBOUND.** NEW
  2026-10-08 (#199407, fixing #196771). `graph_bytecode_inputs.store_user_object_weakrefs` rebinds
  `index_to_external_object_weakref` with `global ...; x = list(...)` (formerly `graph_bytecode_inputs.py:57-58`; fixed in place by the #199407 reland `a5f4694e135` 2026-10-12, now `x[:] = ...` at `:139-140`).
  `torch/_functorch/_aot_autograd/runtime_wrappers.py:30` does `from torch._dynamo.graph_bytecode_inputs import
  index_to_external_object_weakref`, so it keeps the import-time list, and the backward external-object snapshot
  (`runtime_wrappers.py:120-128`) reads stale state. The fix is `x[:] = ...`. _(STATUS re-verified 10-17: the #199407
  reland `a5f4694e135` put the fix in `main` on 10-12, after a 10-08 land/revert with benjaminglass1's stack. The bug
  shipped in `release/2.15` (#196771 predates the 10-05 cut); whether the fix was picked is UNVERIFIED here.)_ `reset_user_object_tracking` already uses `.clear()`, so only the one rebinding writer is wrong. REVIEW CHECK: in a diff, any `global NAME` followed by `NAME = ...` on a list, dict or set
  needs `grep -rn "import .*NAME"` across `torch/`. A dicts-to-lists conversion (#196771's whole purpose) is exactly the
  kind of change that introduces this, because `d = {}` and `d.clear()` look interchangeable.

## Methodology (how to verify claims about PRs)
- **DIFF `--stat` AGAINST THE TITLE: A FILE OUTSIDE THE TITLE'S SCOPE IS WHERE UNDISCLOSED CHANGES HIDE.** NEW
  2026-10-07, off #199880 (guilhermeleobas, landed; empty body). Titled as a bound-builtin `tp_getset` change, it
  also added GB4013 in `AutogradFunctionVariable.call_apply` (`variables/misc.py`): under an active vmap
  interpreter a custom Function without `generate_vmap_rule=True` (or with a hand-written `vmap`) now
  graph-breaks, where Dynamo used to inline `forward` and silently skip the user's vmap rule. Correct direction,
  untested, and invisible from the title. Sibling: a commit message can describe a mechanism the code lacks
  (#196056).
- **A DOCSTRING IS A CLAIM, NOT CODE: A FACT COPIED FROM A DOCSTRING DIES WHEN THE DOCSTRING IS CORRECTED.**
  NEW 2026-10-13, off #199065 (bobrenjc93, landed `6568e45be42`, docstring-only). The `precompile_capture`
  docstring said `DynamoTracer`'s `guard_filter_fn` "filters only the SERIALIZED guards; runtime capture guards
  stay", and it was backwards: the filter runs on `sorted_guards` before the runtime guard manager is built
  (`guards.py:6184` -> `:6207`). RULE: when paraphrasing an API's behaviour, trace it to the statement that
  implements it. A "docs/typing/cleanup" PR that rewrites a docstring may be correcting a claim others copied.
- **REOPENED-IN-PLACE AND A RE-SUBMITTED RELAND ARE NOT ALTERNATIVES - BOTH CAN BE LIVE AT ONCE, AND THE
  RE-SUBMITTED ONE DOES NOT CARRY THE REVERT REASON.** NEW 2026-09-28, off #198575 (laithsakka, landed
  `ceb4b017975`, reverted `e0fe13c4338`). As of 09-28 the
  original PR is `state=OPEN` again (reopened in place) **and** #198808 "[reland][symbolic shapes] Restore exact
  FloorDiv cancellation (#198575)"
  is open and non-draft. The original was reopened in place, while the reland arrived as a new PR.
  **Two rules.** (a) A "did it reland?" query must
  check the ORIGINAL number *and* search for a `[reland]` PR citing it; a tracker that drops the
  original on reopen loses the reland path, and one that only watches the original misses the
  reland PR. Neither had landed at 09-28 16:20Z (`git log origin/main --grep="pull/198808$"`
  empty). (b) **A reland body does not necessarily carry the revert reason.** #198808's body
  is the ORIGINAL landing's summary and test plan and says nothing about the failures that caused the
  revert - because such a reland **re-submits the reverted commit unchanged; it is not a newly authored fix**. The
  revert reason lives only on the original PR's revert comment. Corollary for reading any
  `[reland]` PR: first establish whether it is an authored fix or an unchanged re-submission; only the former is
  evidence that anything was diagnosed.
- **NEW 2026-09-19: `git log --all --grep` FINDS COMMITS THAT ARE NOT IN HISTORY. CONFIRM EVERY HIT WITH
  `git merge-base --is-ancestor <sha> HEAD`.** aorenste's #196937 shows three commits under `--all`:
  landed `fdd38eabd80`, reverted `0633f70226f`, and `0999ea88306` dated a day later - which reads exactly
  like a same-window reland under the original PR number (as #185471 and #190326 did). It is on
  `origin/gh/aorenste/391/orig`, a ghstack branch: **`--all`
  includes remote ghstack refs, which carry the author's next attempt, not main's history.**
  `merge-base --is-ancestor` returns false and the PR is still OPEN. **Cheapest fix: never run `--grep` with
  `--all` when the question is "did this land"; scope it to `origin/main`.**
  **2026-09-26:** on benjaminglass1's relanded warm-cache stack, `git log --all
  --grep="pull/<N>$"` returns **four** commits per PR, and **only two are in `main`**: #195951 gives
  `56a92e407e9` (reland, in main), `fff30c644f0` (first land, in main), plus `fa117a643ca` and
  `dbfec7951b0` which are NOT - they live on six `origin/gh/benjaminglass1/*/orig` refs and are the
  ghstack rebase copies. **The tell is cheap and reliable: the `/orig` copies have NO `(#N)` suffix in
  the subject line, because the suffix is added by the mergebot at land time** - the PR number is only
  in the body's `Pull Request resolved:` line, which is what `--grep` matches. The `Merged` LABEL is not a
  landing test, and the `--all` grep alone is not one either: **`git log origin/main --grep="pull/<N>$"`,
  or `--all` plus `merge-base --is-ancestor`, is the landing test.** Note the failure direction is the
  opposite of the label's - the label under-reports landings, `--all` over-reports them, and on a
  REVERTED-then-RELANDED stack both errors are live at once.
- **NEW 2026-09-18: THE AUTOREVERT COMMENT NOW CARRIES A BOT DIAGNOSIS - READ IT BEFORE RECONSTRUCTING A
  REVERT REASON BY HAND.** `pytorch-auto-revert`'s comment @-mentions `claude[bot]`, which replies
  (31 seconds, on #196239) with a verdict on whether the revert is legitimate, the failing job's errors,
  and the root cause down to `path:line` plus a suggested fix. An autorevert commit carries the GENERIC
  message, so the reason is in the linked issue-comment, never in the commit; that comment is now
  substantially richer than the CI log it summarizes, and cheap to fetch
  (`gh api repos/pytorch/pytorch/issues/<N>/comments`). **Caveat consistent with this file's treatment of
  `pytorchgreenlight[bot]`: it is an unread analysis of known provenance, so quote its FINDINGS (which
  call site, which file) as leads and verify the ones a claim rests on.** On #196239 its central
  observation was checkable and correct: the missed call site lived in a file the PR never touched, which
  is why only the whole-tree post-merge pass could see it.
- **NEW 2026-09-17: "IT LANDED" AND "IT SURVIVED" ARE DIFFERENT OBSERVATIONS.** #190326 has landed THREE times
  and been reverted TWICE, all under one PR number
  (`132f4aeb055` 08-26 -> autoreverted 94 min later; `f936aaaee23` 09-03 -> reverted 09-04 by
  anijain2305 for `test_no_xpu_device_query_on_inductor_import` and fork poisoning; `63e82d8bfa1` 09-08,
  currently in). Measured cadence of `pytorch-auto-revert` this window: #196236 reverted 87
  minutes after landing, #195626 93 minutes, #190326's first 94 minutes. **So the autoreverter's
  latency is roughly 90 minutes, and a landing observed within that window has not yet passed it.**
  RULES: (a) **before treating a `Merged`-labelled PR as landed for good, check whether it has EVER
  carried `Reverted`; if so, re-confirm later**; (b) an autorevert commit carries the GENERIC message,
  so **the reason is in the linked issue-comment, never in the commit**.
- **NEW 2026-09-06: A GITHUB SEARCH RETURNING NOTHING ABOUT A BOT IS NOT EVIDENCE THE BOT DID NOTHING -
  APP ACCOUNTS ARE NOT SEARCHABLE USERS.** `pytorchgreenlight[bot]` is the sole approver on the last four
  `torch/_dynamo` landings, yet **every** GitHub search query about it fails rather than returning zero:
  `gh api search/issues -f q='repo:pytorch/pytorch is:pr reviewed-by:pytorchgreenlight'` returns **HTTP 422
  "the listed users cannot be searched"**, and `gh api users/pytorchgreenlight` returns **404** (only the
  `[bot]`-suffixed login `pytorchgreenlight[bot]` resolves, `type: Bot`). The two spellings are a known
  hazard in pytorch's own tooling: `.github/scripts/greenlight_identity.py` exists specifically because
  "GraphQL renders a GitHub App's login bare while REST appends `[bot]`", and every comparison must go
  through its `normalize_login` or "the guard switches itself off". **The only reliable enumeration is
  `git log --grep 'Approved by: https://github.com/<login>' ` on a pytorch clone.** GENERAL RULE: before
  recording "X has no activity", confirm the query CAN express X.
- **NEW 2026-09-06: WHO APPROVED A PR IS PART OF WHAT LANDED, AND A MERGE RULE'S `patterns` IS THE REAL
  BLAST RADIUS.** `.github/merge_rules.yaml` mixes narrow module rules with wide ones, and the "Greenlight
  Review Bot" rule at `:697` has `patterns: '*'` - so one bot approval authorizes any path, with only
  `EasyCLA`/`Lint`/`pull` mandatory. Reading a landing's `Approved by:` trailer as "a maintainer of this
  subsystem signed off" is therefore unsound in general; check which RULE the approver satisfied. Related
  and worth knowing when auditing any pytorch approval: **pytorch/pytorch has no GitHub-native required
  reviews, so an approval is never dismissed when the author pushes more commits** (stated in
  `.github/scripts/greenlight_guard.py`'s module docstring, which exists to close exactly that hole for
  this bot by comparing the PR head SHA against the reviewer's recorded ledger SHA).
- **NEW 2026-09-05: A REACHABILITY ANALYSIS CANNOT ESTABLISH DEADNESS WHEN THE LIVE CALLERS COME IN
  THROUGH ANOTHER FRONT END.** Worked case: a reachability analysis for #195193 concluded `NNModuleVariable` is
  effectively dead because it is constructed only when `mutation_guard.is_dynamic_nn_module()` returns
  `False`, which outside export requires the `mod.torchdynamo_force_dynamic = False` escape hatch - and
  dismissed the remaining arm as "a theoretical `is_export`-gated path that didn't trigger in testing".
  guilhermeleobas filed #195897 and a removal draft #195903 on that basis; anijain2305 answered in one
  comment - *"It is unfortunately not dead code for `export`. I tried pretty hard in the past to remove it,
  but there are always 1 or 2 affected customers."* - and the draft was closed within a day. **The code
  reading was correct** (`torch/_dynamo/mutation_guard.py:122-126`: the `not is_export or
  config.install_free_tensors` arm returns True unconditionally for any `torch.nn.Module` outside export;
  `inspect.getattr_static` reads the escape hatch and returns it directly at `:117-120`). **What was wrong
  was scoring an arm "theoretical" because the local test suite did not enter it.** THREE rules: (a) an arm
  gated on a different ENTRY POINT (`torch.export`, AOTI, compiled autograd, precompile) is not covered by
  a test sweep of the default entry point, so "didn't trigger in testing" is evidence about the tests;
  (b) for a public-ish class, the live callers may be OUT-OF-TREE and therefore absent from every static
  analysis - the `tp_*_impl` handler names being de-facto public API is the same shape; (c) **ask the person who
  tried to delete it before**. Institutional memory of a failed removal is a fact no repository search will
  return, and here it cost one migration PR and one removal PR opened within 24h of each other on one class.
- **NEW 2026-09-02: A PER-PR CI BISECT NAMES A COMMIT - SO CHECK OUT *THAT COMMIT*. A MID-STACK REGRESSION
  IS INVISIBLE BOTH AT THE STACK TIP AND ON `main`, WHICH ARE THE TWO PLACES PEOPLE ACTUALLY LOOK.** Worked
  case: a stack whose middle commit is red in CI while its parent, the stack tip and `main` are all green,
  because later commits in the same stack fix each regression the middle commit exposes (e.g. deleting a
  fallback, fixing an output arity, graph-breaking on a custom `__del__`). That is structural, not bad luck,
  and a completely normal way for a stack to evolve. **Corollaries.** (a) "Does not
  reproduce locally" is not evidence of a flake or an environment difference until you have run the named
  commit. (b) A ghstack author who fixes an exposed latent bug in a LATER commit has, by construction, made
  the earlier PR red on its own; the repair is to REORDER the prerequisite below it, not to duplicate its
  code (a pure permutation is verifiable - `git rev-parse HEAD^{tree}` must be unchanged). (c) The per-PR
  failure TABLE is the real diagnostic artifact: read every failing job's `FAILED CONSISTENTLY` lines across
  the whole stack, because the shard NUMBER shifting between PRs means the failing TEST changed, and a
  constant failure count can hide a complete turnover of which tests fail.
- **NEW 2026-09-01: ON A CROWDSOURCED UMBRELLA ISSUE, A SUB-ITEM PR THAT WRITES `Fixes #<umbrella>` CLOSES
  THE WHOLE WAVE'S COORDINATION POINT THE INSTANT IT MERGES.** #195181 merged 2026-08-31 16:51:58Z with
  `Fixes #195165` in its body; `pytorchmergebot` closed **#195165** - the graded good-first-issue that 13
  other contributors were working from - **five seconds later at 16:52:03Z**. guilhermeleobas reopened it at
  17:15:23Z, so the issue's `stateReason` is now `REOPENED` and nothing was lost, but only because the issue
  author happened to be watching. What a close destroys is not the text: it is the discoverability of the
  graded item list, the "no need to ask permission" instruction, and the claim comments that stop
  contributors colliding. **The correct footer for one item of a many-item issue is `Part of #N`** (which the
  same author used on his next two PRs, #195473 and #195477). **Two reading rules:** an umbrella
  issue reporting `state=CLOSED` may have been closed MECHANICALLY by a sub-item, so check
  `stateReason`/timeline before recording a workstream as finished; and conversely `stateReason: REOPENED`
  on a tracked issue is a signal to go look at what auto-closed it.
- **`mergedAt` / `mergeCommit` are ALWAYS null for merged pytorch PRs. Never use
  them to decide whether a PR landed.** The pytorch mergebot rebases the commit onto
  `main` and CLOSES the PR, so GitHub records no merge event. Verified 2026-08-07:
  #190797, #192006, #192003, #191817, #189430 are all provably in `main` and all
  report `state=CLOSED mergedAt=null mergeCommit=null`. Reading `mergedAt=null` as
  "closed unmerged" is a void test whose failure mode is to call a LANDED PR abandoned.
  - **Ground truth:** the commit is in `main` -
    `git log --grep "Pull Request resolved: https://github.com/pytorch/pytorch/pull/<N>$" -E`.
  - **Cheap proxy, NOW KNOWN TO HAVE A FALSE-NEGATIVE MODE (2026-09-25):** the mergebot's
    **`Merged` label**. It was 1:1 with landed across an 11-PR sample, and it is still the
    cheapest check - but it is **not** 1:1. On 09-25, **#198476 and #198435 are both provably in
    `main`** (`056b6cac6a6`, `20b7ff54d11`) and **carry no `Merged` label**. Both carry
    `mergedog` ("mergedog is watching this PR") instead. Uncapped: **125 PRs carry `mergedog`,
    47 of them with NO `Merged` label, and 25 `mergedog` PRs carry `module: dynamo`** - so this
    is a standing blind spot on Dynamo, not a one-off. A 5-of-5 sample of `mergedog`-without-
    `Merged` PRs (#198435, #198016, #198010, #197736, #197560) was in `main` in every case.
    **RULE: label ABSENCE is not evidence of not-landed. Only `git log origin/main --grep` is.**
  - **The search API's `is:merged` qualifier is ALWAYS 0 on this repo - it is not a weak
    signal, it is a constant (2026-09-25).** Control:
    `gh api -X GET search/issues -f q='repo:pytorch/pytorch is:pr is:merged author:guilhermeleobas' --jq .total_count`
    returns **0** for an author with dozens of landings. Same mechanism as `mergedAt`: the
    mergebot closes rather than merges (e.g. `is:merged author:hknsahin97-coder` returned 0 on
    09-25, the day that author's #198482 landed). **Never phrase a landing claim, in either
    direction, on `is:merged`.**
  - Corollary already recorded elsewhere: even for a landed PR, the **commit** is
    ground truth, not the PR body (cf. #191785's `LiftedSpecializedSymInt`, which is
    described in the merged body and absent from the commit).

- **Scope the `def call_method` migration count to `torch/_dynamo/variables/`, not the whole
  package.** The count was `38` at 58886e9b679; a tree-wide `grep -rn "def call_method"
  torch/_dynamo/` returns **39**, because `codegen.py:571` defines an unrelated bytecode-emitter
  `call_method(self, nargs)`. Two counts taken with different greps differ by that constant.
- **A `tp_methods` migration removes a named-method BRANCH from a `call_method` body and only removes the
  `def` when that branch was the last one left.** After #195181's migration the `def call_method` count did
  not move: `DictBuiltinVariable.call_method` survives to carry `dict_methods`-keyed dynamic forwarding, which
  a class-level table cannot express. The table count moved instead (`tp_methods` 30 -> 31).
