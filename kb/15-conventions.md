# Dynamo Coding Conventions

> How NEW Dynamo code must be written now. Implementation agents follow it; review
> agents check every changed hunk against the entries in scope. CURRENT rules only:
> no history, no in-flight proposals (those live in 90-state). Each entry is LANDED,
> cites its PR(s) and the sha it was verified at, and points to the deep dive for
> the why. An entry is added when a landed workstream sets a convention and dropped
> once superseded.

## VariableTracker dispatch (tp_ slots)

Landed via #189428, #189434, #189435, #191405, #191011; verified at `539aeb5270f`
(2026-10-29). Why and details: `20-subsystems/variables.md` "Slot dispatch".

- C-level slot dunder -> override the VT's `<family>_<slot>_impl` (`tp_richcompare_impl`, `nb_bool_impl`,
  `sq_length_impl`, ...). `_SLOTDEFS` is one global table; never add per-VT entries. Dunders sharing a slot share
  one impl and differ only by wrapper.
- Named method, or a dunder CPython exposes as a `PyMethodDef` (`__length_hint__`) -> a `tp_methods` entry
  (`Method` + `MethodFlags`). Data attributes -> `tp_getset` / `tp_members`. Spread the parent's table, override
  only what differs.
- Return `None` from a handler to decline and fall through; preconditions (`is_mutable()`) become early returns.
- A `tp_methods` handler shared by two `_cpython_type`s must not re-enter `call_method` (`10-invariants.md`).
- Red flags: a new or grown `def call_method`, an `if name == "..."` chain, or an isinstance ladder for behavior
  that has a slot or table home. `def call_method` count (32 under `variables/` at `539aeb5270f`) should not rise.
- `tp_new_impl` (#202837, verified `5e46c2b9073`) inverts the receiver convention: `self` is the type VT that owns `__new__` and
  `args[0]` is `cls`. Override it only on VTs that represent a constructible type; never treat `args[0]` as a receiver. The base
  `tp_init_impl` is `object_init` (#202838) and raises on extra args, so a VT whose type takes `__init__` arguments must override it.
- `tp_richcompare_impl` default is CPython's `object_richcompare` (#199999, verified `806574169bc`, `variables/base.py:2089`). Do NOT add an
  override that only forwards to object semantics (the old `object_protocol.object_richcompare` helper is deleted). A VT that needs object
  semantics as a fallback inside its own override calls `VariableTracker.tp_richcompare_impl(self, ...)`. A VT whose real type defines the
  comparison dunder MUST override: the default graph-breaks "Missing tp_richcompare_impl override" rather than return an identity result.
- A VT that wraps several Python types declares `tp_methods`/`tp_getset`/`tp_members` as a `property` returning the per-type table
  (#202839, `ConstantVariable`; `_lookup_tp_table` calls its getter, `variables/base.py:1815`). Do not union all types' names into one
  class-level dict (it leaks e.g. `bit_length` onto a str constant) and do not split into subclasses (breaks exact `istype` checks).
- The hash slot handler is `tp_hash_impl` (#202613, verified `609ff974545`, `variables/base.py:2069`); `hash_impl` is gone with no alias.
  It returns `(int, bool)`, not a VT (the bool marks a fake hash). New slot handlers follow `tp_<slot>_impl`; `__call__` -> `call_function` is the exception.
- `tp_*_impl` names are de-facto public API: a rename breaks out-of-tree VTs. The base `nb_bool_impl`
  (`variables/base.py:2006`) is `unimplemented` with a DYNAMO_BUG hint, so reaching it means a VT lacks its override.
- The migration is still moving (guilhermeleobas); open tp_ PRs change daily, so check overlap
  live: `bin/gh-dynamo.sh tp-wip <changed files>`.

## User-kernel HOPs (Triton and other kernel DSLs)

Landed via #203473, #202442; verified at `9a53e4be528` (2026-11-06). Details: `torch/_higher_order_ops/user_kernel_hop.py` docstrings.

- To recognize a user-kernel node, ask the registry: `is_user_kernel_mutation_hop` / `is_user_kernel_functional_hop` /
  `get_user_kernel_hop_info` / `user_kernel_hop_infos` (`user_kernel_hop.py:480-503`). Do NOT compare `node.target` with
  `triton_kernel_wrapper_mutation`/`_functional` in a generic pass (FX, Inductor, export, partitioner, CSE). That pattern
  silently skips (or crashes on) every non-Triton DSL. The HOPifier inside a DSL's own module (for example the
  Triton handling in `variables/functions.py`) may still name its own HOPs.
- A new DSL registers one `UserKernelHOPInfo` with `register_user_kernel_hop` (`:418`). Registration validates everything before
  writing anything. It needs a `ReInplaceTrigger` that is `USER_KERNEL_OPS` or the DSL's own `TRIGGER_DSLS` member. Set
  `serializable=False` unless torch.export can write the kernel, so serde raises instead of dropping it.
- `ReInplaceTrigger` now lives in `torch/_higher_order_ops/reinplace_trigger.py`; `torch._dynamo.utils` only re-exports it.
  Import it from the new home so that `triton_kernel_wrap` keeps importing neither `torch._dynamo` nor `torch._inductor`.

## Fake tensors (Python and C++ FakeTensor)

Landed via #200136, #202699, #202701; verified at `b2a46eff233` (2026-11-08). Why: `10-invariants.md` "A C++ fake tensor's exact type".

- Test fakeness with `is_fake_tensor(x)` (`torch/_subclasses/fake_tensor.py:286`), never `isinstance(x, FakeTensor)`, `type(x) is
  torch.Tensor` or a type-keyed pickler table (`torch/_dynamo` has 0 `isinstance(..., FakeTensor)` at `b2a46eff233`; keep it 0).
- `FakeTensorConverter.from_meta_and_device` takes only a plain, non-fake meta tensor (`fake_tensor.py:1046-1050`). Code that rebuilds meta
  templates (unpickling, deserializing) must build them outside the fake mode, under `unset_fake_temporarily()`, as `load_guards_state`
  does (`torch/_dynamo/package.py:532`).
- To find or suspend "the fake mode", go through `_get/_set/_unset_dispatch_mode(FAKE)`, `unset_fake_temporarily`, or `detect_fake_mode`.
  They see an installed C++ mode (#202701). Do not read the Python mode stack directly.
- **[11-19] Write fake-mode code for BOTH implementations. `require_python_fake_mode` is gone.** #205368 (`d88a060a814`) deleted it
  from `torch/_guards.py` with every caller (0 hits in `torch/` at `08d35fd2ce5`). #204979 (`031fe0c5ee8`) routes AOTAutograd, Dynamo and
  export through the shared paths. The lookups (`detect_fake_mode`, `active_fake_mode`, `maybe_get_fake_mode` `fake_tensor.py:370`) return
  `FakeTensorMode | CppFakeTensorMode | None`, and new code must type and handle both:
  - Read per-tensor fake metadata only through the shared accessors in `torch/_subclasses/fake_tensor.py`. These are
    `maybe_get_real_tensor` (`:412`), `maybe_get/set_fake_constant` (`:506`/`:515`), `maybe_get_fake_pytype` (`:554`),
    `maybe_get_fake_device`, `maybe_get_fake_dispatch_keys`, and `maybe_get/set_item_memo`/`_sym_memo`.
  - Never read attributes like `.real_tensor`, `.constant`, `.pytype` or `.fake_device`. A native fake keeps them in C++, so a direct
    read raises `AttributeError`; #204979's export test was the instance.
  - Convert through the selected mode's converter (`mode.fake_tensor_converter`), not a freshly built `FakeTensorConverter()`.
  - Pass `shape_env=`/`static_shapes=` to the constructor; a native mode's `shape_env` is a read-only property.
  - Clone real inputs under `unset_fake_temporarily()`.
  - Exception: guard-snapshot replay (`GuardsStatePickler`, `torch/_dynamo/guards.py`) builds a Python `FakeTensorMode()` on purpose as
    a pytype metadata carrier (#205344, `b9f88a0470e`).
  Supersedes the 11-13 `require_python_fake_mode` rule (#204151/#203665). Still opt-in: `config.use_cpp_fake_tensor` defaults off
  (`torch/_dynamo/config.py:754`). Since #205094 (`25d663af4cd`), CI runs the ordinary suites in both modes; the
  `cpp_faketensor_tests.json` allowlist is deleted.
- **[11-17] Do not assume `FakeTensorMode(...)` returns a `FakeTensorMode`.** Since #205160 (`0d44fe1d02d`), with `use_cpp_fake_tensor` set,
  `FakeTensorMode.__new__` returns a `CppFakeTensorMode` (`fake_tensor.py:2759`), and constructing a `FakeTensorMode` SUBCLASS, `export=True`
  or `allow_fallback_kernels=False` raises `NotImplementedError` (no Python fallback; `_force_python` is gone). Branch on capabilities
  through the shared accessors above, not on `isinstance(mode, FakeTensorMode)`. Verified at `08d35fd2ce5`.
- **[11-17] C++ that re-enters Python helpers from a dispatch path disables Dynamo with `torch::dynamo::DisableDynamoGuard`**
  (`torch/csrc/dynamo/disable.h`, #205160), not by flipping the callback by hand; it restores the prior callback including run-only.
  Details: `20-subsystems/decorators.md`.

## Runtime cache state (`torch/csrc/dynamo` `ExtraState`)

- **[11-18] Touch `ExtraState` only under `CodeLock(code)`, and do only copy/relink work inside it.** #201685 (`7c526b51214`):
  `CodeLock` (`torch/csrc/dynamo/extra_state.cpp:42`) is a `Py_BEGIN_CRITICAL_SECTION` on the owning code object. It compiles away on GIL
  builds, and on free-threaded builds it is released whenever the thread detaches, which includes running any Python. Rules for new code:
  never run guards, read Python attributes, or drop a reference (a decref can run a finalizer) while holding it. Build new entries before
  taking the lock, and hand references back so they are dropped after it is released (`CacheEntry::invalidate`, `_reset_precompile_entries`,
  `update_diff_guard_root_manager`). Lookups snapshot first (`snapshot_cache`, `:385`), evaluate guards unlocked, and re-find the live
  entry by `serial` in `commit_hit` (`:219`). New debug getters copy under the lock, and their copies compare by `serial`. Verified at `a0d6ded4d61`.
  Details: `20-subsystems/recompilation.md` "Runtime flow".

## Config patching

- **[11-18] A save/restore of a `ConfigModule` key saves and restores the RAW `user_override` (including the unset sentinel), not the
  resolved value.** #205211 (`710b8be19bb`) fixed `ConfigPatch` and `DynamoConfigPatchVariable` to do this. Writing the resolved value
  back turns "unset" into an override, and Dynamo guards on whether an override exists (#186965), so every graph compiled earlier
  recompiles. Any new save/restore helper over config (a context manager, a VT that models one, or test scaffolding) follows the same rule.
  Rule source: 10-invariants "a save/restore pair is correct only if the setter writes exactly the state the getter reads".

## VariableTracker construction (builders, not raw `VT(...)`)

Landed via #199827-#199832, #200472, #200473, #200474; verified at `f54ebe9c578` (2026-10-31). Why and
details: `20-subsystems/variables.md` "VT construction".

- Wrap a Python value with `VariableTracker.build(tx, value, source=None)` (`variables/base.py:2793`). With a source,
  `VariableBuilder` classifies on realization and owns the guards; the source must re-produce the exact value. With no
  source the VT is unguarded, so use it only for compiler-created or ephemeral values.
- A compiler-chosen VT that must skip trace-rule classification (so a user `allow_in_graph`/`disallow_in_graph` cannot
  reclassify Dynamo's own ops) goes through a narrow entry point: `SourcelessBuilder.create_internal_builtin` /
  `create_internal_user_function` (`variables/builder.py:5692-5703`), `VariableBuilder.create_internal_user_function` (`:940`).
- A VT whose type the caller already chose keeps that choice through an exact owner-local factory (`<VT>.create(...)`,
  `TorchInGraphFunctionVariable.create_with_source`), which does not reclassify.
- Raw named construction `SomeVariable(...)` outside `variables/builder.py` fails lint (`RAW_VT_CONSTRUCTION`,
  `tools/linter/adapters/raw_vt_construction_linter.py`, `.lintrunner.toml:1997`). An exception needs `# noqa: RVT001`
  on the call or on the class definition (exact class only). Use these sparingly and say why; there are 54 under
  `torch/_dynamo` at `f54ebe9c578`. Do not use a nonnumeric noqa code: pinned Flake8 treats it as a blanket noqa.
- Never mutate an interned VT (cached `ConstantVariable` `None`/bool/`NotImplemented`). `with_source_location` returns a
  fresh VT only for those singletons (`variables/constant.py:517-525`); elsewhere it assigns and returns `self`. Always
  rebind its result (#199827; 10-invariants).
- Bare `object()` values use base `VariableTracker`; `ObjectVariable` is removed (#203386, verified `787f500be8f`,
  `variables/base.py:1991`, `:3482`; `variables/builder.py:2723`). Ordinary callers use `VariableTracker.build`.
  Only bare base instances pass the constructor's `value`; subclasses continue managing their own value fields.
- Red flags in review: a new `# noqa: RVT001` with no stated reason; a sourced value built with a factory that skips
  `VariableBuilder`, which drops its guard (the #200472 `OpOverload` `BUILTIN_MATCH` bug).

## Tests run with nested graph breaks ON

Landed via #198949 (+ fixture pins #202147, #202616, #203205); verified at `7146e3cdc74` (2026-11-12). Why: `20-subsystems/graph-breaks.md` (NGB).

- `run_tests()` runs every PyTorch test under `torch._dynamo.config.patch(nested_graph_breaks=True)`
  (`torch/testing/_internal/common_utils.py:1768`). That is NOT the user default (still `False` in OSS `config.py`). A new Dynamo test
  that asserts frame counts, graph counts, eager fallback or precompile artifact shape must either hold under NGB or pin the flag with a
  narrower `config.patch(nested_graph_breaks=False)` and say why in the test. Do not restore the flag by hand in `setUp`/`tearDown`;
  the common `TestCase` owns it.
- Distributed tests that run bodies in fresh threads or processes do not inherit a context-local patch; use the
  `common_distributed.py` wrappers, not a bare `config.patch` in the parent.
