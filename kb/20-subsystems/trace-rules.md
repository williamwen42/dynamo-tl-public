<!-- cite-default: torch/_dynamo/trace_rules.py -->
# Trace rules (allow / inline / skip policy)

> Architecture deep dive. Last verified against pytorch `b30d843b006` (2026-11-17); line numbers drift,
> re-verify before quoting. Table changes not described below: #199417 made `math.exp2`/`math.cbrt`
> unconditional in-graph entries (no more `sys.version_info >= (3, 11)` block); #201696 dropped 13
> TorchScript-quantization `_jit_pass_*` names.
> Citations are full `torch/_dynamo/...` paths; a bare `:NNN` means the
> `cite-default` file (`trace_rules.py`) EXCEPT inside a bullet already naming another file.
> Sibling docs: symbolic-convert.md, variables.md, recompilation.md.

## Purpose

`trace_rules.py` is the central policy layer answering, per callable / code
object / module: does Dynamo (a) put the call into the FX graph as an allowed op
(`TorchInGraphFunctionVariable`), (b) inline it and keep tracing its bytecode
(`UserFunctionVariable` and friends), or (c) skip it -- run it eagerly and graph
break if its result is needed opaquely (`SkipFunctionVariable`). The design
comment at `torch/_dynamo/trace_rules.py:97-140` ("A note on skip/inline rules") is the
authoritative spec; the priority order is `*_INLINELIST` > `*_SKIPLIST` > DEFAULT(inline)
(`:127`).

Two orthogonal mechanisms coexist:
- Per-object rule map (`torch_name_rule_map`): explicit rule for a specific torch
  function/method, keyed by fully-qualified name (`torch/_dynamo/trace_rules.py:3083`).
- File/module skip logic (`check_file` + `*_SKIPLIST`/`*_INLINELIST`): coarse
  policy by source filename for everything not in the rule map
  (`torch/_dynamo/trace_rules.py:3853`).

## The classification categories

The lookup returns a `VariableTracker` *subclass* (the wrapping variable), not a
boolean. The three top-level buckets (`torch/_dynamo/trace_rules.py:143-148`):

- `TorchInGraphFunctionVariable` -- goes into the FX graph or is constant-folded
  (e.g. `torch.add` -> node; `torch.is_floating_point` -> const fold).
- `SkipFunctionVariable` -- not traced; call runs eagerly / graph-breaks. Some
  have special `call_function` handling (e.g. `collections.OrderedDict`),
  `torch/_dynamo/trace_rules.py:123-125`.
- `UserFunctionVariable` (and `UserMethodVariable`, `NestedUserFunctionVariable`,
  `LocalGeneratorFunctionVariable`, `PolyfilledFunctionVariable`) -- inline: keep
  symbolically executing the callee's bytecode.

`manual_torch_name_rule_map` may map a name to any of these three (its value type
is exactly that union, `torch/_dynamo/trace_rules.py:163-168`). Beyond the base three, the map
also routes to specialized handlers imported at `:65-81`:
`FunctorchHigherOrderVariable` (`:319-361`), `FunctionalCallVariable` (`:363`),
`ReparametrizeModuleCallVariable` (`:365`), `SparseTensorCreationSkipVariable` (`:424-428`),
`InspectSignatureVariable`, `PyTreeGetNodeTypeFunctionVariable`,
`PyTreeTreeIsLeafFunctionVariable`.

Note skip semantics: a skip is a *frame boundary* decision. Skipping a frame does
NOT recursively skip callees -- they are re-checked and still traced unless also
skipped (`torch/_dynamo/trace_rules.py:101-106`). Contrast with a hard `SkipFrame` (empty-graph /
un-resumable) which is a convert_frame concern, not this file.

## Choosing an individual-function policy

Verified 2026-11-16 @ `06a8b81366fe`.

- For ONE internal PyTorch function's **skip/inline classification**, first consider an entry in
  `manual_torch_name_rule_map` (`torch/_dynamo/trace_rules.py:163`). A `SkipFunctionVariable` entry
  requests eager execution; a `UserFunctionVariable` entry requests inlining. The map selects
  callable representation, not NGB allowance. `check_verbose` accepts UserFunctionVariable
  subclasses (`torch/_dynamo/trace_rules.py:4083`), but that is not a reason to introduce a VT
  subclass merely for an eligibility flag. Do not widen a module skip rule when a per-name rule suffices.
- Names resolve through `load_object` (`torch/_dynamo/trace_rules.py:3129`) into the cached
  `get_torch_obj_rule_map` (`:3096`); `_lookup_inner` then queries the actual object (`:4268`).
  This avoids repeated name resolution during classification. It is NOT a
  live rebinding registry: aliases match resolved objects, and first-build import/monkeypatch
  state is cached. A missing name returns None and is omitted. Check the actual resolved entry
  and cold import when introducing a rule; see the cache/import footguns in `10-invariants.md`.
- Builders must retain the selected class AND source guard. The sourced path calls
  `lookup(value).create_with_source` (`torch/_dynamo/variables/builder.py:2308`), whose user-function
  factory returns `cls` after CLOSURE_MATCH (`torch/_dynamo/variables/functions.py:664`). The
  sourceless path instantiates the returned class in its builder (`torch/_dynamo/variables/builder.py:5921`).
  Compiler-selected `create_internal_user_function` intentionally bypasses classification
  (`torch/_dynamo/variables/builder.py:1034`, `:5784`); do not silently treat it as equivalent coverage.
- Distinguish **skip tracing** from **inline without nested recovery**. The latter uses the
  existing `BaseUserFunctionVariable.should_allow_nested_graph_breaks` hook
  (`torch/_dynamo/variables/functions.py:638`), consulted with the parent-chain eligibility
  predicate (`torch/_dynamo/symbolic_convert.py:6485`). An unconditional Skip rule introduces a
  call-boundary break even on otherwise traceable/no-resize paths and can lose fullgraph support.
  Keep NGB-only extensions in a separate eligibility table/query, following the existing module
  NGB policy (`torch/_dynamo/trace_rules.py:3608`, `:4133`, `:4143`); leave callable classification,
  sources and reconstruction unchanged. At `06a8b81366fe` pytorch had only the module policy;
  a per-function table (`NGB_SUPPRESS_FUNCTION_NAMES`) was added later by #205385 (in main at
  `477c8dd455c`, 2026-12-01). A function-level extension can reuse `load_object` with a separately
  cached table when importing those modules is safe, without reclassifying VTs.
- `load_object` imports the defining module (`torch/_dynamo/trace_rules.py:3121`). Resolving
  `torch.testing._internal.common_utils.TestCase#assertEqual` therefore imports test-only
  dependencies such as `expecttest` (`torch/testing/_internal/common_utils.py:60`); avoid
  doing this from an ordinary compile eligibility query. For an NGB-only name heuristic,
  a static defining-module/qualname table can avoid imports and object retention entirely.
  This matches metadata, NOT object identity: aliases retain the same metadata, while
  changing or copying `__module__`/`__qualname__` can change which functions match. Keep
  that distinction explicit. #205385's `NGB_SUPPRESS_FUNCTION_NAMES` takes this static
  module/qualname form ("avoids importing test-only modules").
- Reclassification has consequences beyond inlining:
  `as_python_constant` and `get_real_python_backed_value` intentionally accept only the exact
  base class (`torch/_dynamo/variables/functions.py:702`, `:717`) because wrapped VTs need different semantics.
  Do not loosen those checks to all subclasses or add conversion overrides just to carry NGB policy.
  If a genuinely different callable representation needs a new VT, verify both builder paths,
  identity, escape and reconstruction independently.
- Cache static policy data rather than arbitrary user function objects, which can retain
  closures and their captured tensors. Filename-only facts and resolved framework-name tables
  avoid that lifetime expansion. Wire new policy caches into `clear_lru_cache`
  (`torch/_dynamo/trace_rules.py:4334`) and test reset behavior; do not cache context-dependent
  transaction eligibility as if it were a static function property.
- If changing the defining function instead, `torch.compiler.disable`
  (`torch/compiler/__init__.py:343`) delegates to `torch._dynamo.disable`
  (`torch/_dynamo/decorators.py:90`). `recursive=False` skips only that frame and leaves callees
  eligible. Internal `torch._disable_dynamo` lazily imports Dynamo to avoid circular imports
  (`torch/_compile.py:28`). These are tracing-disable mechanisms, NOT NGB-only controls;
  do not add a defensive disable decorator to an otherwise traceable shared helper.

## Key functions / tables

Tables (module scope, assembled at import):
- `manual_torch_name_rule_map` (`torch/_dynamo/trace_rules.py:163`) -- hand-written per-name
  overrides. Includes RNG setters/getters -> Skip (`:218-238`), `sym_*` -> InGraph (`:260-268`),
  functorch transforms (`:319-361`), distributed helpers, `.py#funcname` filename-qualified
  entries for inlining user-module methods in distributed tests (`:183`, `:435-440`).
  [11-17] NEW `"torch._C._is_fake_tensor": TorchInGraphFunctionVariable` (`:204`, #200144, C++ FakeTensor
  Parameter marker): the C binding is folded in-graph; `torch/_subclasses` itself stays in `MOD_SKIPLIST`.
  [10-01] NEW `"torch.accelerator.set_device_idx": SkipFunctionVariable` (`:275`, #196938): the deprecated wrapper's
  `warnings.warn` would graph-break and run `set_device_index` eagerly, bypassing the compile-on-one-rank
  check, so the whole wrapper is skipped instead. This is a pattern: **a deprecated wrapper that only warns and
  forwards should be Skip, so the policy decision happens at the wrapper rather than its warning.**
  [10-20] NEW `"torch.overrides.handle_torch_function": TorchInGraphFunctionVariable` (`:172`, #196055, landed
  10-06): inlining its body touched the C mode stack and failed. "InGraph" here does NOT mean an opaque FX call:
  a registered handler (`variables/torch.py:1992`) forwards to `dispatch_torch_function` with the caller's
  `relevant_args`, dispatching symbolic modes first and then subclass overrides. Two divergences from eager are
  documented in the commit, both reachable only by calling it directly without `has_torch_function`: nested lists
  get flattened, and `DisableTorchFunction` is not consulted. An in-graph classification is a ROUTING decision;
  the handler table decides what is actually emitted.
  Generator stateful methods auto-added as Skip by a loop over
  `("torch.default_generator", "torch._C.Generator")` x `_GENERATOR_METHODS_THAT_GRAPH_BREAK`
  (`:452-469`).
- `torch_c_binding_in_graph_functions` (`torch/_dynamo/trace_rules.py:473`) -- big
  `dict.fromkeys([...], TorchInGraphFunctionVariable)` of C-binding names
  (`math.*`, `torch._C.*`).
- `torch_non_c_binding_in_graph_functions` (`torch/_dynamo/trace_rules.py:2450-3080`) -- same for
  Python-level torch funcs safe to put in graph. **Entry criterion, made explicit by a 2026-09-23
  REMOVAL (#186168): the callable must be a valid FX lowering target, which a Python CONTEXT
  MANAGER never is.** `torch.random.fork_rng` sat here until then; proxying it made FX try to
  convert its Python arguments into graph arguments, so a `set` of devices died with
  `NotImplementedError: argument of type: <class 'set'>` *before* the context-manager body was
  reached. `grep -n fork_rng torch/_dynamo/trace_rules.py` now returns nothing.
  **[10-20] Second exclusion, from a 10-15 move (#199599): the callable must not MUTATE a Python container
  argument.** `torch.nn.modules.utils.consume_prefix_in_state_dict_if_present` renames `state_dict` keys in place.
  As an in-graph entry it became an opaque FX call whose dict argument FX froze to `immutable_dict`. It now maps to
  `UserFunctionVariable` in `manual_torch_name_rule_map` (`:243`), so the mutations are traced and replayed. NGB
  exposed it by resuming far enough to reach the helper, where the caller used to fall back to eager as a whole.
  Review rule for a new in-graph entry: a valid FX target that returns
  values, with no observable effect on its Python inputs.
- `torch_name_rule_map` (`torch/_dynamo/trace_rules.py:3083`) -- the list `[manual, c_binding,
  non_c_binding]` merged by `get_torch_obj_rule_map`.

Rule-map build / object resolution:
- `get_torch_obj_rule_map()` (`torch/_dynamo/trace_rules.py:3096`, `@functools.cache`) -- merges
  the three dicts into `{obj: VariableTracker_cls}`. Keys with `.py#` are treated
  as filename#funcname and stored as a resolved path string; other keys are
  `load_object`ed to the actual callable. **Raises on a duplicate obj with a conflicting rule**
  (`:3112-3115`), which is why a same-name policy conflict is impossible and every real conflict
  in this file is between SIBLING names (see the footgun below).
- `load_object(name)` / `_load_obj_from_str` (`torch/_dynamo/trace_rules.py:3129`, `:3119`) --
  resolve "mod.sub.attr" or "mod.sub#attr" to the live object; unwrap wrappers;
  returns None on AttributeError/ImportError (so stale names silently drop).
- `get_tensor_method()` (`torch/_dynamo/trace_rules.py:3151`) + `is_aten_op_or_tensor_method`
  (`torch/_dynamo/trace_rules.py:3193`) -- all `torch.Tensor` method descriptors + OpOverload(Packet)
  are TorchInGraph unconditionally.

`FunctionIdSet` (`torch/_dynamo/trace_rules.py:3200`) -- lazily-built, user/decorator-mutable
id()-keyed sets, checked by identity. Definitions and their predicates:

| set (lazy builder) | predicate |
|---|---|
| `_allowed_callable_ids` `:3254` | `is_callable_allowed` `:3374` (`allow_in_graph`) |
| `_leaf_function_ids` `:3260` | `is_leaf_function` `:3384` |
| `_disallowed_callable_ids` `:3266` | `is_callable_disallowed` `:3389` (`disallow_in_graph`) |
| `_nonstrict_trace_callable_ids` `:3272` | `is_nonstrict_trace_callable` `:3379` |
| `_builtin_function_ids` `:3278` | `is_builtin_callable` `:3399` |
| `_polyfilled_function_ids` `:3297` | `is_polyfilled_callable` `:3408` (`substitute_in_graph`) |
| `_numpy_function_ids` `:3303` | `is_numpy` `:3413`, `is_numpy_dtype` `:3419`, `is_numpy_type_info` `:3425` |
| `_builtin_constant_ids` `:3337` | `is_builtin_constant` `:3404` |

`is_forbidden` (`:3394`) is the odd one out: it does NOT read a set, it reads the
`_dynamo_forbidden` static attribute via `inspect.getattr_static`
(set at `torch/_dynamo/decorators.py:157`, `:176`, `:831`). Both `is_forbidden` and
`_maybe_init_lazy_module` (`:3362`) run a lazy-module init hook registered by
`add_module_init_func` (`:3352`) before answering.

Mutated from **two** places, not one.
(1) `torch/_dynamo/decorators.py` (user-facing, at decoration time):
`allow_in_graph`/`disallow_in_graph` (`:216-221`), `nonstrict_trace` (`:261-269`),
`mark_static_address`/leaf (`:727-732`), `disallow_in_graph` teardown (`:768-770`),
`substitute_in_graph` (`:1025-1026`).
(2) **`torch/_dynamo/polyfills/loader.py:50` (import time, and it REMOVES)** - a loop over every
polyfilled module's `__all__` calls
`trace_rules._builtin_function_ids.remove(id(original_fn))` (`:46-50`, rationale `:44-46`), so
`_builtin_function_ids` is really "builtins MINUS everything polyfilled". That subtraction is what
makes a polyfilled builtin reach `PolyfilledFunctionVariable` rather than being dispatched as a
`BuiltinVariable`.

Skip-file machinery:
- `BUILTIN_SKIPLIST` (tuple of modules, `:3431`), `THIRDPARTY_SKIPLIST` (str names,
  `:3449`) -> both feed `SKIP_DIRS` (`:3767`, extended at `:3774`) matched via
  `SKIP_DIRS_RE` (declared `:3780`, rebuilt by `_recompile_re()` `:3821`).
- `BUILTIN_INLINE_WHEN_CALLED` -- declared EMPTY at `:3445` with the rationale comment at
  `:3441-3444`, populated at `:3776-3778` with `copy` and the `_config_module` file.
- `MOD_INLINELIST` (`:3542` list -> `:3599` set), `LEGACY_MOD_INLINELIST` (`:3502`),
  `MOD_SKIPLIST` (`:3637` list -> `:3727` set) -- torch-namespace module lists. Converted to
  absolute posix dir prefixes by `get_legacy_mod_inlinelist` / `get_mod_inlinelist` /
  `get_mod_skiplist` (`:3731`, `:3743`, `:3755`, all `@functools.cache`d).
- `check_file(filename, is_inlined_call)` -> `SkipResult(skipped, reason)`
  (`torch/_dynamo/trace_rules.py:3853`) -- the file-level decision (see flow below).
- `check` / `check_verbose(obj, is_inlined_call, frame)` (`:4100`, `:4000`)
  -- top-level obj entry; builds `FunctionInfo`, calls `lookup_inner`, maps the
  returned VT class back to a `SkipResult`. `get_skip_reason` (`:4104`) is the verbose variant
  used for diagnostics.
- `lookup(obj)` / `lookup_inner` / `_lookup_inner` (`:4200`, `:4205`, `:4246`)
  -- the object entry returning the VT class.
- `lookup_callable` (`:4177`) -- fast path for callables using only the
  id()-sets + `BUILTIN_CALLABLES` (bytearray/dict/getattr/hasattr/iter/list/setattr ->
  specialized builtin VTs, `:4166-4174`). [10-01] `bytearray: ByteArrayBuiltinVariable` is new (#192205, 09-29).
- `FORCE_SKIP_FILES` (`:3818`, exactly `optim/lr_scheduler.py`), fbcode dir regexes
  (`:3784-3815`), `_force_inline()` ctx (`:3955`, flag at `:3950`) that short-circuits
  `check_verbose`.

## How a call is classified (lookup flow)

`_lookup_inner(obj, name, filename, is_direct_call, reasons)`
(`torch/_dynamo/trace_rules.py:4246`) is the core; steps in order:

1. Hashability guard: unhashable obj -> return None (`:4270-4278`). Note `hashable(obj)` is
   itself wrapped in `try/except Exception`, so an object whose `__hash__` RAISES is treated as
   unhashable rather than propagating.
2. Object rule map (`:4266-4287`):
   - if obj is aten op / tensor method -> `TorchInGraphFunctionVariable` (`:4266-4267`).
   - `get_torch_obj_rule_map().get(obj)` hit -> that rule (`:4268`).
   - if obj is None but name+filename given and NOT a direct call (inlined frame):
     look up `filename + "#" + name` in the rule map (`:4272-4279`). **The resume-function case
     is a REPLACEMENT, not a fold:** if `name.startswith(TORCH_DYNAMO_RESUME_IN_PREFIX)` the key
     used is `filename + "#" + TORCH_DYNAMO_RESUME_IN_PREFIX` with the rest of the name (the
     original function and the resume offset) DISCARDED (`:4274-4276`), so one map entry covers
     every resume frame in that file - which is exactly how the
     `f"...#{TORCH_DYNAMO_RESUME_IN_PREFIX}"` entries at `:436`, `:438`, `:440` are written.
   - `name == "<listcomp>"` -> UserFunctionVariable (`:4284-4287`).
3. Name-based special cases (`:4289-4320`):
   - direct call `patched_init` -> Skip (`:4291-4294`); `__torch_function__` -> UserFunction
     (`:4295-4300`), matched on either the frame name or `obj.__name__`.
   - non-direct `__getattr__` at top level -> Skip (`:4303-4318`, UnspecializedNNModule path;
     the comment explains that Dynamo resolves `__getattr__` at trace time into `LOAD_ATTR`, so
     tracing the top-level `__getattr__` frame would re-enter).
4. File-based fallback (`:4325` onwards): `check_file(filename, is_direct_call)` ->
   `SkipFunctionVariable` if skipped else `UserFunctionVariable`.

`lookup_inner` (`torch/_dynamo/trace_rules.py:4205`) wraps `_lookup_inner` and applies
`config.dont_skip_tracing`: if the result was Skip, override to UserFunction
UNLESS the file is under `torch/_dynamo` (never trace into dynamo itself), `:4223-4244`. The
one carve-out inside that carve-out is `test_dont_skip_tracing_functions.py` (`:4235`), which
exists so the flag's own tests can exercise the path.

`check_file` order (`torch/_dynamo/trace_rules.py:3853`), first match wins:
1. filename None -> Skip ("C extension or builtin", `:3855-3859`).
2. `FORCE_SKIP_FILES` -> Skip (overrides everything, `:3860-3861`).
3. `LEGACY_MOD_INLINELIST` prefix -> inline (`:3863-3865`).
4. if `is_inlined_call` and `is_torch_inline_allowed` (MOD_INLINELIST) -> inline (`:3866-3867`).
5. if `is_inlined_call` and `BUILTIN_INLINE_WHEN_CALLED` (copy, `_config_module`) ->
   inline (`:3868-3873`). NB gated on is_inlined_call: these modules are SKIPPED as
   top-level frames but INLINED when called mid-trace (rationale at `:3441-3444`).
6. fbcode skip-dir / torchrec regexes -> Skip (`:3875-3889`).
7. unittest dir (unless `config.enable_trace_unittest`) -> Skip (`:3891-3897`).
8. `SKIP_DIRS_RE` (BUILTIN_SKIPLIST + THIRDPARTY_SKIPLIST + frozen importlib etc.)
   -> Skip (`:3899-3901`).
9. `MOD_SKIPLIST` prefix -> Skip (`:3903-3905`).
10. default -> inline (`:3906`).

Key asymmetry: MOD_INLINELIST/BUILTIN_INLINE_WHEN_CALLED only take effect when
`is_inlined_call=True` (mid-trace); at the top-level frame boundary they are
skipped. LEGACY_MOD_INLINELIST and MOD_SKIPLIST apply regardless.

`check_verbose` (`torch/_dynamo/trace_rules.py:4000`) preamble adds two overrides before
`lookup_inner`: `_force_inline()` context -> always inline (`:4003-4007`); a non-inlined
`forward` code object of a builtin `torch.nn.*`/`torch.ao.*` module that HAS forward hooks
-> force inline so ops after a hook-induced break are still captured (`:4010-4032`, resolving
the module from `frame.f_locals["self"]`); `typing.cast` code object -> Skip at top level
(`:4067-4071`). **[11-17, #202149]** then an exact-code Skip for the base `weakref.finalize`
Python implementation (`:4073-4074`, reason "weakref.finalize uses the finalizer registry"):
`is_weakref_finalize_registry_code` (`:3992`) compares by code identity against
`_WEAKREF_FINALIZE_REGISTRY_CODES` (`:3989`), collected at import from every function,
property accessor and class/static method in `vars(weakref.finalize)` (`:3975-3986`). Neither
check is gated on `is_inlined_call`, so the rule applies at frame entry and when inlining.
Why: guard construction registers finalizers in the same process-wide registry, so a traced
snapshot of it is stale before the first guard check (found by the NGB test-suite enablement via
`TemporaryDirectory.cleanup` -> `finalize.detach`). Consequence: `fullgraph=True` now rejects
these calls; a subclass override with distinct code is not covered.

## Skip-file / module rules (semantics)

- Skip is per-frame and non-recursive: a skipped f1 calling f2 re-checks f2
  independently (`torch/_dynamo/trace_rules.py:101-106`, `:3624-3636`).
- MOD_SKIPLIST vs the "not in any list" default differ ONLY in how a callee f2 is
  treated when f1 is in MOD_SKIPLIST: f2-in-LEGACY or f2-in-no-list -> inline;
  f2-in-MOD_INLINELIST or f2-in-SKIPLIST -> skip (`:3630-3636`). This
  is the sole behavioral difference between MOD_INLINELIST and LEGACY_MOD_INLINELIST
  (`:3494-3501`).
- torch is in BUILTIN_SKIPLIST conceptually; individual torch modules opt back
  into inlining via MOD_INLINELIST or per-name manual rules (`:119-122`).
- **[11-16, verified `06a8b81366fe`] `torch.distributed`'s membership in BOTH `MOD_INLINELIST`
  and `NGB_SUPPRESS_INLINELIST` is CONDITIONAL on `torch.distributed.is_available()`**
  (`torch/_dynamo/trace_rules.py:3602`, `:3613`). Without distributed the suppression list is
  NOT empty (#204863): `torch.testing._creation` and `torch.testing._internal.common_utils` are unconditional
  entries (`:3608`). The import-time check enforces
  `NGB_SUPPRESS_INLINELIST <= MOD_INLINELIST` (`:3616`), i.e. **you cannot suppress nested
  graph breaks in a module you have not first opted into inlining** - the two lists are coupled
  by construction, not by convention.
- **[11-16, verified `06a8b81366fe`]** `NGB_SUPPRESS_INLINELIST`
  (`torch/_dynamo/trace_rules.py:3608`) is module/file-prefix policy, not individual-function
  policy (`get_ngb_suppress_inlinelist` `:4133`, `is_ngb_suppressed_inline` `:4143`).
  Suppression is a caller-CHAIN property: a
  suppressed frame blocks NGB for itself AND its descendants, so a break lands at the deepest
  frame whose whole ancestor chain is non-suppressed -- see the conjunction in
  graph-breaks.md ("NGB suppression is a caller-CHAIN property").
- `add(import_name)` (`:3828`) dynamically appends a package to SKIP_DIRS and
  recompiles the regex; runs at import for each THIRDPARTY_SKIPLIST entry (`:4122-4123`),
  followed by one final `_recompile_re()` (`:4125`). It accepts a module object as well as a
  str (`:3829-3830`) and **silently returns for a package with no findable spec or no origin**
  (`:3837-3841`) - so a THIRDPARTY_SKIPLIST entry for an uninstalled package is a no-op, by
  design.

## Data flow (connections)

Consumers of this policy layer:

- symbolic-convert (inlining decision):
  `InliningInstructionTranslator.check_inlineable` (`torch/_dynamo/symbolic_convert.py:6098`)
  calls `trace_rules.check_verbose(func, is_inlined_call=True)` (`:6128`). If
  skipped it graph-breaks with `gb_type="Attempted to inline function marked as skipped"`
  (`:6156`) -- unless it's a known-safe dynamo internal
  (`produce_trampoline_autograd_apply`, `:6130-6137`). The hint suggests
  `@torch._dynamo.dont_skip_tracing` and interpolates the function's qualname (`:6150`), except
  for `weakref.finalize` registry code (`:6148`, #202149), where forcing tracing would be unsound;
  "Please file an issue" is still appended for any non-`_dynamo` file (`:6154`).
  `symbolic_convert.py` ALSO imports two predicates directly at `:150`
  (`is_builtin_constant`, `is_forbidden`) - a dependency the module-qualified grep cannot see.
- recompilation / frame entry:
  `ConvertFrameAssert.__call__` uses `trace_rules.check(frame.f_code, frame=frame)`
  for `is_skipfile` (`torch/_dynamo/convert_frame.py:2667`, consumed at `:2687` and `:2697`);
  it also imports `is_numpy` directly at `:157`.
- eval_frame -- **SIX** call sites: `torch/_dynamo/eval_frame.py:324` gates the frame-eval hook (`fail_on_recompile`; [10-20] now
  `_FailOnRecompileCallback.__call__`, where #201314's `_serve_miss` hook runs FIRST, so a miss of a precompile
  `eager_fallback` frame skips this policy check); `:586` checks
  `OptimizedModule.forward`; `:1201` (`lookup(fn)`), `:1205` (`is_polyfilled_callable(fn)`) and
  `:1224` (`check(fn)`) are three consecutive policy queries in one decision; `:2734`
  (`check(call_to_inspect)`). Still six at `20f82b619b5` (10-20).
- variables / VariableBuilder (wrap-time classification):
  - callable objects: `trace_rules.lookup_callable(value)`
    (`torch/_dynamo/variables/builder.py:1940`) -- if allowed, sets
    `output.has_user_defined_allowed_in_graph` (`:1941-1942`) and builds via `create_with_source`
    (`:1944`).
  - functions/wrappers: `trace_rules.lookup(value).create_with_source(...)`
    (`torch/_dynamo/variables/builder.py:2308`) -- the general path turning a
    `types.FunctionType` into User/Skip/TorchInGraph VT.
  - numpy: `is_numpy` / `is_numpy_dtype` / `is_numpy_type_info`
    (`torch/_dynamo/variables/builder.py:1789`, `:1809`, `:1812`).
    **`_numpy_function_ids` is NOT a set of functions - it is a set of CALLABLES, so it also
    contains numpy's CLASSES** (`np._CopyMode`, every scalar type, the exception classes).
    `is_supported` (`torch/_dynamo/trace_rules.py:3313-3326`) only tests `callable(v)` and the
    module of origin, and `is_numpy` (`:3645-3648`) is a plain `id(obj) in` membership test - so
    `np._CopyMode` lands in `NumpyVariable`, not `UserDefinedClassVariable`. The builder knows
    (`builder.py:1800-1801` has an `elif inspect.isclass(value): install_guards(CLASS_MATCH)` arm)
    but still returns `NumpyVariable` (`:1808`), deliberately: `NumpyVariable.as_proxy`
    (`torch/_dynamo/variables/misc.py:2119-2129`, class at `:1948`) special-cases `enum.EnumType` ("mostly for np._CopyMode"; [10-29] `enum.EnumMeta` until #199417 dropped 3.10) and
    dtype classes. **Consequence, found 2026-09-03: `object_generic_getattr` models its receiver as
    an INSTANCE (step 1 walks `python_type().__mro__`), so a class parked in a non-class VT sees
    only its METAclass MRO** - `np.float32.__name__` resolved, `np._CopyMode.IF_NEEDED` did not
    (`'EnumType' object has no attribute 'IF_NEEDED'`). Latent while `GetAttrVariable` deferred the
    miss to runtime; a hard failure once that fallback is removed. Fixed by a `tp_getattro_impl` +
    `call_obj_hasattr` pair on `NumpyVariable` delegating to `UserDefinedClassVariable` when
    `isinstance(self.value, type)`. **General audit question for any VT: can it hold a `type`? If yes
    and it does not override `tp_getattro_impl`, its class-level attributes are invisible.**
  - class objects BackwardHook/Parameter/Buffer routed via `lookup`
    (`torch/_dynamo/variables/builder.py:2427`).
  - `SourcelessBuilder` mirror at `torch/_dynamo/variables/builder.py:5907-5921` -- note it uses
    the **sourceless** constructor form `lookup_callable(value)(value)` (`:5911`) rather than
    `create_with_source`, and has an extra bound-method arm resolving `value.__self__` (`:5917`)
    before a final plain `lookup(value)(value)` (`:5921`).
- `torch/_dynamo/decorators.py`: `allow_in_graph`/`disallow_in_graph`/`substitute_in_graph`/
  `nonstrict_trace`/`mark_static_address` mutate the id()-sets (see the table above); these
  are how users override policy at runtime.
- `torch/_dynamo/variables/misc.py:501` (`get_tensor_method()` membership),
  `:1093` (`is_callable_allowed(self.fn_cls)` on an `autograd.Function`), `:1143`
  (`lookup(func)`); `torch/_dynamo/variables/nn_module.py:1177` (`is_torch_inline_allowed`
  gate on `_check_input_dim`); `torch/_dynamo/variables/torch.py:1043`
  (local import of `is_leaf_function` / `is_nonstrict_trace_callable`, used `:1046`/`:1048`),
  `:3942` (`is_aten_op_or_tensor_method`), `:5012` (local import of `get_tensor_method`, used
  at `:5019`).
- **Consumers reached only by SYMBOL import** (callers import symbols locally to dodge circular imports)
  (`grep -rn 'from ..trace_rules import\|from .trace_rules import'`):
  `torch/_dynamo/variables/functions.py:750`, `:2031` (`is_leaf_function` /
  `is_nonstrict_trace_callable`) and `:2987` (`get_skip_reason`);
  `torch/_dynamo/utils.py:3605` (`is_builtin_callable`) and `:6369` (`_force_inline`, the
  `_make_inlined` site);
  `torch/_dynamo/decorators.py:965` (the `substitute_in_graph` block's import of
  `_polyfilled_function_ids`, added at `:1025-1026`, checked at `:1009`);
  `torch/_dynamo/test_minifier_common.py:33` (`_as_posix_path`).
- **`torch/_dynamo/variables/user_defined.py` consumes this file twice**: `:3188` tests `name in trace_rules._GENERATOR_METHODS_THAT_GRAPH_BREAK` (the
  same constant that drives the generator-method Skip loop at `:452-469`), and `:3242` calls
  `trace_rules.is_polyfilled_callable(method)`.
- **`torch/_dynamo/polyfills/loader.py:50` MUTATES an id()-set at import time, from outside
  `decorators.py`** - `trace_rules._builtin_function_ids.remove(id(original_fn))` in a loop over
  every polyfilled module's `__all__` (`:46-50`), so a polyfilled builtin is UNREGISTERED from
  `_builtin_function_ids` to stop `lookup_callable` dispatching it as a `BuiltinVariable`
  (rationale comment `:44-46`). **Import-time polyfill loading is the second mutator, and it
  removes rather than adds.**
- `torch/_dynamo/decorators.py:1595` is the only caller of `add_module_init_func`, and it
  registers exactly one module: `einops`.

## Invariants / footguns

- Returned value is a VT *class*, never a bool; `check`/`check_verbose` translate
  it to `SkipResult` (`torch/_dynamo/trace_rules.py:4083-4097`). Only User*/LocalGenerator*/
  Polyfilled/TorchInGraph are non-skip; anything else must be `SkipFunctionVariable` or
  `check_verbose` raises (`:4095-4096`).
- **The invariant checks in this file are now `raise AssertionError`, not `assert`**
  (`:3112-3115` duplicate rule, `:3597-3598` and `:3725-3726` sorted-and-dup-free,
  `:3832-3834` `add()` arg type, `:4080-4082` `lookup_inner` returned None, `:4095-4096`
  unexpected rule class). That is a real behavioural change from the plain-`assert` removal
  campaign (#192517): these now fire under `python -O`, where an `assert` would have been
  stripped. Do not describe them as "asserted at import".
- `get_torch_obj_rule_map`, `get_tensor_method`, `get_mod_*list`,
  `get_ngb_suppress_inlinelist`, `dynamo_dir` are `@functools.cache`d; after mutating any
  module list you must call `clear_lru_cache()` (`:4334`) or the change is invisible.
- id()-based sets key on object identity, so they only match the *exact* object
  instance decorated; a re-created/wrapped copy won't match.
- `load_object` swallows AttributeError/ImportError -> a typo'd or removed name in
  the rule map silently produces no rule (returns None). `test/dynamo/test_trace_rules.py`'s
  `test_torch_name_rule_map_updated` guards against drift (comment at `:150-160`).
- The MOD_INLINELIST/BUILTIN_INLINE_WHEN_CALLED gating on `is_inlined_call` means
  the SAME function can be skipped as a top-level frame but inlined when called
  mid-trace -- a common source of "why did it break here but not there".
- MOD_INLINELIST and MOD_SKIPLIST are checked sorted & dup-free at import
  (`:3597-3598`, `:3725-3726`); adding out of order raises immediately.
- `dont_skip_tracing` never overrides skips inside `torch/_dynamo` itself
  (`:4234-4239`) -- tracing into dynamo is considered unsafe. The single exception is
  `test_dont_skip_tracing_functions.py`.
- Skipping is non-recursive: skipping a frame does not prevent its callees from
  being traced; do not assume "skip = eager subtree".
- `_force_inline()` bypasses ALL policy (`:4003-4007`); used by `_make_inlined` in
  `torch/_dynamo/utils.py` to force full tracing of internal helpers.
- **`manual_torch_name_rule_map` entries are per-DEVICE-MODULE string literals, so an
  accelerator that isn't CUDA silently gets the opposite policy.** (Recorded 2026-08-03 off
  #169241; verified 2026-09-03.) The xpu twins of the cuda RNG entries (`torch.xpu.manual_seed`,
  `torch.xpu.random.manual_seed(_all)`, `torch.xpu.get_rng_state`/`set_rng_state`) now exist
  (`:231-232`, `:235-236`, `:430-431`); the gaps were closed one entry at a time as each
  backend's tests were ported.
  **The sharper, still-live instance is a policy INVERSION between sibling names.** The RNG
  block's own rationale (`:218-224`) is that these functions are not aten ops, so the AOT
  dispatcher ignores them and putting them in the graph is *incorrect*. Yet:
  - `torch.cuda.get_rng_state` / `set_rng_state` are Skip (`:226`, `:228`), while
    `torch.cuda.random.get_rng_state_all` / `set_rng_state_all` / `seed` / `seed_all` are
    **`TorchInGraphFunctionVariable`** (`:2789-2793`, inside
    `torch_non_c_binding_in_graph_functions`).
  - `torch.mps.get_rng_state` / `set_rng_state` / `manual_seed` are **in-graph**
    (`:2872-2879`, non-contiguous) where every cuda/xpu equivalent is skipped -- MPS has no Skip entries at all.
  **Why this is hard to see:** `get_torch_obj_rule_map` RAISES on a duplicate object with
  conflicting rules (`:3112-3115`), so a same-name conflict is impossible by construction, and
  every surviving conflict is therefore between *sibling* names ~2,500 lines apart in two
  different dicts. A device-generic rule form would retire the whole class. **OPEN QUESTION
  (not asserted as a bug):** whether the in-graph MPS/`*_all` RNG entries are deliberate or the
  same omission in the other direction.

## Table additions (2026-09 to 2026-10)

- 2026-09-23 window: 23 `cmath`/`math` names added to `torch_c_binding_in_graph_functions` (#195999),
  `torch._C._dynamo.utils.get_current_stream` (`:711` at `97028c93ae8`; #195951, part of the warm-cache
  sweep), `torch.mtia.current_stream`/`stream`/`synchronize` (`:2884-2886`) and `torch.mtia` in
  `MOD_INLINELIST` (`:3702`) (#195649), and scaled-addmm entries (#195410). `torch.random.fork_rng` was removed (#186168, `33797020d6c`;
  see "Key functions / tables" and 10-invariants.md (Trace rules)).
- **[10-27, #192970; loop cite verified at `539aeb5270f` on 10-29]** An in-graph rule is only half the path for a
  device function. The handler table `TorchInGraphFunctionVariable._get_handlers()` (`variables/torch.py`, loop at
  `:3910`) now maps every registered `DeviceInterface.current_stream` to `handle_current_stream`. It is
  `functools.cache`d, so a backend registered after the first compile is missed. `trace_rules.clear_lru_cache()`
  does not reset it; `_get_handlers.cache_clear()` does. An out-of-tree backend still needs its own
  `torch_name_rule_map` entry marking the function `TorchInGraphFunctionVariable`; otherwise it is inlined as a
  `UserFunctionVariable` and the handler is never consulted.

## Open questions

- Whether the in-graph MPS RNG entries (`:2868-2875`) and `torch.cuda.random.*_all` /
  `seed` / `seed_all` (`:2785-2789`) are a deliberate exception to the RNG-skip rationale at
  `:217-223` or an unnoticed inversion. This is the highest-value open item in this doc.
- Exact interaction of `is_direct_call` (`lookup_inner`) vs `is_inlined_call`
  (`check_file`): they are passed as the same bool through `check_verbose` ->
  `lookup_inner` -> `check_file`, but naming differs; confirm no path decouples them.
  Still UNVERIFIED whether any caller passes mismatched values.
- `has_user_defined_allowed_in_graph` (set at `torch/_dynamo/variables/builder.py:1942` and `:5909`; read at
  `torch/_dynamo/output_graph.py:3581`) downstream
  effect on guards / graph correctness -- out of scope here; see output-graph/guards.
- Whether `BUILTIN_INLINE_WHEN_CALLED` is expected to grow beyond `copy`/`_config_module`
  (still populated only at `:3786-3788`, unchanged in 71 days) -- looks like a stalled
  mechanism rather than an evolving one.
