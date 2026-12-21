# References (public, authoritative)

> Curated pointers to canonical PUBLIC Dynamo documentation - the "why" and the
> user-facing mental model behind the code the 20-subsystems docs describe.

## pytorch.org official docs
- Dynamo Deep-Dive - docs.pytorch.org/docs/stable/torch.compiler_dynamo_deepdive.html
  - The authoritative internals writeup: PEP 523 frame eval, InstructionTranslator
    as "CPython in Python", output-graph gen, guards (soundness) + graph breaks
    (completeness), symbolic shapes. Best single external companion to 00-overview.
- Dynamo Overview - .../torch.compiler_dynamo_overview.html (intro).
- torch.compile Programming Model - .../compile/programming_model.html
  - Structured user guide; subpages: Recompilation, Observability (tlparse /
    TORCH_TRACE), Non-strict Tracing. The user-facing guard/recompile model.
  - **LANDED (confirmed in tree 2026-08-02): two new subpages** (williamwen42 #191074, b30052880ca 07-27;
    follow-up #191387, 990cec53ec0 07-28) - `programming_model.reducing_compile_time` and
    `programming_model.reducing_guard_overhead`, wired into the programming_model toctree after
    "Dealing with Recompilations". Content worth knowing, because it is now the AUTHORITATIVE user-facing
    answer to per-call/guard-overhead questions:
    - Reducing Compile Time: recompilation avoidance, dynamic shapes (`mark_dynamic`), regional compilation,
      hierarchical compilation via `torch.compiler.nested_compile_region`, and how to measure compile time.
    - Reducing Guard Overhead: `install_free_tensors`, the `skip_guard_on_all_nn_modules_unsafe` (and
      sibling) `guard_filter_fn` helpers, `use_recursive_dict_tags_for_guards`, and
      `set_stance(skip_guard_eval_unsafe=True)`, each with the "unsafe" caveats. #191387 adds a
      PROFILER-based way to measure guard overhead (the `TorchDynamo Cache Lookup` event) alongside the
      tlparse/TORCH_LOGS route for seeing WHICH guards run, plus a "Further reading" link to the developer
      blog post "Inside torch.compile Guards".
    - NOTE these are the same knobs zou3519 measured in issue #191753; the docs now sanction them, so a
      consumer asking "how do I cut per-call guard cost" should be pointed here first.
- Dynamic shapes - .../torch.compiler_dynamic_shapes.html
  - static-by-default, mark_dynamic, ShapeEnv, unbacked SymInts, 0/1 always
    specialized, duck-shaping, TORCH_LOGS=dynamic. (see 20-subsystems/dynamic-shapes.md)
  - **NEW, landed 2026-08-18 (#193626, Shuai Yang, approved by laithsakka): `TORCH_COMPILE_STATIC_SOURCES`
    / `torch.compiler.config.static_sources`** - documented both here (new "Static Source List" section)
    and in `programming_model`'s dynamic-shapes core-concepts page. It is the exact mirror image of
    `TORCH_COMPILE_DYNAMIC_SOURCES`: a list of source names to pin STATIC, same exact-name / regex / `:N`
    per-dim syntax, working for integers and tensor sizes alike. **Precedence is the part to remember: it
    overrides automatic dynamic shapes, PGO and `dynamic=True`, but it does NOT override an explicit
    `torch._dynamo.mark_dynamic`.** This is the authoritative answer to "automatic dynamic / PGO made a dim
    dynamic and the kernel got worse" - point consumers here before suggesting `dynamic=False`, which is a
    blunter instrument.
- Guards Overview - .../torch.compiler_guards_overview.html
  - Guard(name/source/create_fn) vs Source objects; CheckFunctionManager ->
    check_fn; cache invalidation. (see 20-subsystems/guards.md)
- Fine-grained tracing APIs - .../torch.compiler_fine_grain_apis.html
  - disable/allow_in_graph/disallow_in_graph/graph_break/is_compiling/is_exporting.
    (see 20-subsystems/decorators.md)
- Troubleshooting - .../torch.compiler_troubleshooting.html - graph break/guard/
  recompile terminology, TORCH_LOGS/tlparse, minifier/bisect. (see repro-minifier.md)
- FAQ - .../torch.compiler_faq.html.

## Design / architecture
- PyTorch 2 (ASPLOS '24): "Faster ML Through Dynamic Python Bytecode
  Transformation and Graph Compilation" - docs.pytorch.org/assets/pytorch2-2.pdf ;
  blog pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/. Canonical academic
  writeup of Dynamo + Inductor + dynamic shapes.

## dev-discuss.pytorch.org threads
- Understanding dynamic shapes and guards, and when they do/don't graph-break -
  /t/.../2429. Why size-conditionals produce separate guarded graphs, not breaks.
- State of symbolic shapes (ezyang, 100+ posts) - /t/state-of-symbolic-shapes-branch/777.
- Supporting Dynamo in Python 3.11/3.12 frame evaluation - /t/.../1425 (and /2320).
- Example inputs to compilers are now fake tensors - /t/.../990.
- TorchInductor: define-by-run IR + symbolic shapes - /t/.../747 (backend context).
- Release 2.16.0 | Key Dates (atalman, 2026-11-03) - /t/3472. Feature submission closed 11-27, branch cut + RC1 week of 11-30,
  final RC week of 12-14, GA 12-22 (~3-week cut-to-GA window kept). Cadence table lives in RELEASE.md.
- PR Count increase as of May 2026 (albanD) - /t/3379, active again 11-02: the PR workflow was constrained via CONTRIBUTING.md
  (linked issue or named maintainer required; not retroactive). Context for the AI-paced CPython-corpus wave (#195901).
- Now Open Source: TorchTPU and the TPU Agent Suite (2026-10-22) - /t/3467. TorchTPU (github.com/google-pytorch/torch_tpu)
  is a native PrivateUse1-style TPU backend that is eager by default, with `torch.compile()` backed by an XLA compilation cache.
  It is co-developed with Meta. It runs PyTorch's Dynamo test suites for coverage (see nvgrw #201783, which makes
  activation-checkpointing tests device-generic). It is a new out-of-tree consumer of device-generic Dynamo tests.
- PyTorch 2.15.0 GA announced - /t/3470.
- PyTorch 2.15 Final RC Available (2026-10-21) - /t/3466. Release day 10-28 (M6); `release/2.15` still has no
  `torch/_dynamo` or `torch/csrc/dynamo` cherry-pick (42 commits since the cut, checked 10-21).
- PyTorch 2.15 RC1 produced for pytorch, torchvision & torchaudio (2026-10-08) - /t/3464. RC1 is built from
  `release/2.15`, which has no Dynamo cherry-pick as of 10-09.
- PyTorch Release 2.15 Branch Cut is Complete (2026-10-05) - /t/3461. `release/2.15` was cut at `2cce586c774`
  (main @ 10-05 15:03Z), so Dynamo landings after that need a cherry-pick to reach 2.15 (90 Roadmap/Risks).

## Practical / talks
- "torch.compile, the missing manual" (ezyang, public Google Doc) -
  docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8 -
  living practical guide (guards, recompiles, debugging workflow).
- "Ways to use torch.compile" (ezyang blog, 2024) -
  blog.ezyang.com/2024/11/ways-to-use-torch-compile/ - regional compilation,
  fullgraph, skip_guard_eval_unsafe, design intent (training-first compiler).
- PyTorch Developer Podcast (ezyang) - pytorch-dev-podcast.simplecast.com -
  short episodes on Dynamo, VariableTracker, guards, dynamic shapes, fake tensors.

## Related APIs
- `torch._dynamo.decorators.leaf_function` keeps an operation
  eager while threading module parameters/buffers through autograd and accepting a
  fake implementation. It remains internal and explicitly does not support the
  Inductor backend (`torch/_dynamo/decorators.py:511` @ `66e1182da36`). `torch.compiler.nonstrict_trace`
  is public but has different semantics: Dynamo treats the call as opaque while
  AOTAutograd still traces through it.

## Facts from these docs worth carrying (cross-checks vs the code KB)
- Conditionals on tensor SIZE do not graph-break by default - each branch is a
  separately-guarded graph; only DATA-dependent control flow (on unbacked SymInts
  from .item()/.nonzero()) forces a break. (dev-discuss 2429; dynamic-shapes.md)
- `disallow_in_graph` is Dynamo-level ONLY - it will not affect ATen ops that
  first become visible to AOTAutograd; footgun. `allow_in_graph` inserts a callable
  as an opaque black box, bypassing tracing. (fine-grained APIs; decorators.md)
- Backends receive FakeTensors, not real tensors, as example inputs. (dev-discuss
  990; output-graph.md, backends.md)
- Design framing to mirror: Dynamo is "sound via Guards, complete via Graph
  Breaks", on PEP 523 + a symbolic Python interpreter. (Deep-Dive; 00-overview.md)
- Authoritative temper on guarantees: torch.compile is training-first; no
  categorical no-recompile guarantee and caches are not guaranteed to hit. (ezyang)

## Public-doc changes and gaps (dated)
- **Docs source layout:** the `programming_model` pages live at
  **`docs/source/user_guide/torch_compiler/compile/programming_model.*.md`**, and the `torch.compiler_*` pages at
  `docs/source/user_guide/torch_compiler/` (no longer `docs/source/compile/`). Paths above are published URLs.
- **2026-08-26:** the only user-facing doc changes touching Dynamo in 08-12..08-26 were #192345 (the
  `_dynamo_backend_init` backend hook) and #193626 (`static_sources`, above).
- **RNN doc gap:** #185902's revert means the authoritative public position on RNN/GRU/LSTM under `torch.compile`
  is again "graph-breaks unless you set `torch._dynamo.config.allow_rnn`", and **issue #149909 is the live public
  record of that**. No pytorch.org page ever said RNNs compile by default (the flip lived two days); if a consumer
  asks, the answer is the opt-in, not the default.
- **External reference (2026-08-27, via #194556): triton-lang/triton#10283**, Triton's pybind11 -> nanobind
  migration. Not a Dynamo doc, but it is the upstream cause of the Triton binding breakage: it changes how Triton's C++ methods are
  represented in Python (unbound `nb_method` on the class vs bound `nb_bound_method` on the instance), which is
  what broke `torch.compile` on `ir.builder.set_loc`. Relevant to anyone touching
  `UserDefinedObjectVariable.var_getattr`'s binding-library branches.
- **2026-09-18: #197218 (`dc786da5299`) rewrites
  `docs/source/user_guide/torch_compiler/torch.compiler_aot_compile.md`**, a behaviour promise rather than prose.
  (a) It **retracts a documented limitation**: the page (and the `load_compiled_function` / `deserialize` /
  `_serve` docstrings) had described a loaded artifact serving the LOAD-TIME value of a guarded global as "a known
  limitation rather than a contract to rely on", and now promises a **per-call re-read** instead - advice given
  off the older page is wrong in the safe direction. (b) It **adds a caller obligation: the per-call re-read
  introduces a cross-thread hazard, so load an aot_compile artifact ONCE PER THREAD.** That is the only place in
  the public docs where this requirement is stated (see 10-invariants.md, Cross-cutting, for Dynamo's
  per-code-object cache not being thread-safe).
- **Undocumented user-visible changes:** #185738's HOP capability change (non-`fullgraph` flex-attention
  alias/mutation violations now graph-break to eager dense attention) had no docs change as of 09-24.
  #198959's `fx.traceback.annotate` graph-break resume shipped with no user-doc change.
- **2026-09-24: `docs/source/torch.compiler_api.md` precompile rewrite** (#197993 `0eb7f2a6155`, #198213
  `9eba61fe121`, #198135 `98950cfd474`).
  - **What went out**: the ~109-line hand-written `.. py:function:: precompile(fn, *example_inputs,
    backend=, tracer=, decompositions=)` block, which existed because the callable was an instance
    Sphinx `autosummary` could not render. **Anything quoted from that block - the `(python_code, cache)`
    return, the `precompile.load(python_code, cache)` reload, the `tracer="dynamo"` `NotImplementedError`
    note - describes an API that no longer exists.**
  - **What came in**: a `py:module::` directive plus a `with torch.compiler.precompile.capture(fn,
    artifact_path=, cache_path=)` example, and **an explicit prototype warning: "`torch.compiler.precompile`
    and everything reached through it is a prototype API. Signatures, error types and the artifact format
    may change between releases without a deprecation cycle."** That is the public statement that the
    callable's removal needed no deprecation cycle, and the first place the docs say the ARTIFACT FORMAT is
    unstable.
- **Pending (TENTATIVE, open PR as of 09-30):** #198950 edits
  `docs/source/user_guide/torch_compiler/compile/programming_model.nested_graph_breaks.md` for the OSS default
  flip (nested-frame resumption, legacy opt-out). Once it lands, that page is the authoritative public
  statement of the NGB default.
- **2026-10-10: #198217** updated `docs/source/torch.compiler_api.md` and
  `docs/source/user_guide/torch_compiler/torch.compiler.md` to name `DynamoTracer` as
  `torch.compiler.precompile.capture()`'s default tracer, with a module-level `step` and two calls as the example
  (#198138 added the API-reference entry). This is the authoritative public description of the
  `capture()`/`load()` prototype API (package-precompile.md, "Public front-end").
- The precompile serializability changes (#198779/#198810, 10-14) shipped with no user-doc change, so the public
  `capture()` docs do not mention which identity guards survive.
- **2026-10-15: #198942** lists `torch.compiler.precompile.no_compilation()` in `docs/source/torch.compiler_api.md`;
  the full contract is in its docstring (`torch/_precompile.py:3036`; package-precompile.md). Open: laithsakka
  #201022 removes the obsolete `TORCHDYNAMO_DYNAMIC_SHAPES` env var from the compiler FAQ (for #180467).
- The `precompile.load(..., allow_serve_time_compiles=True)` keyword (#200835, 10-17) is documented only in its
  docstring (`torch/_precompile.py`, `torch/_precompile_driver.py:743`), not in the user docs.
- 2026-10-18: #201149 replaces a deprecated `torch._check_is_size` example in
  `user_guide/torch_compiler/export/draft_export.md` with an explicit non-negative check.
- **Public design pointer (11-03):** RFC #193056 (zou3519, "Upstream dispatchless custom ops"), the stated basis
  of njriasan's #203109-#203115.
- User-kernel HOP registry contract (11-06): the best public rationale is the #203473/#202442 PR bodies and the
  `torch/_higher_order_ops/user_kernel_hop.py` module docstring.
- **TorchScript deprecation (11-07/11-09):** #203621 removes TorchScript-only docs (autoreverted, relanded as
  `6dca9f63bc4`, deleting TorchScript-only pages). Public rationale: the #203621 body (what is deleted versus
  kept) and draft #203872 (Dynamo-entry `FutureWarning`, removal no earlier than 2.18; umbrella #201298).
- Public rationale in PR bodies: #204142/#204148/#204150 (tracing hot-path costs, with method) and #204236
  (3.13/3.14 exception-table gaps for comprehension filter jumps) (11-10); #204693 (C++ fake common-device
  snapshot vs live Python config), #197039 (min-cut recompute of forward-mutated input reads), #197056
  (`DELETE_GLOBAL` replay design) (11-14); #205231 (why constants stay in the overlap partition), #205606 (NCR
  reuse alias bug), #205425 (fallback-cache split), #203410 (`GraphPartitionPlan`) (11-19).
- **2026-11-18: release process.** dev-discuss /t/3536 (atalman, 11-17): **there will be no PyTorch 2.15.1**.
  2.15.1-milestone items move to 2.16.0, planned for 12-17 (/t/3472 key dates: feature submission closes 11-27,
  branch cut week of 11-30). Docs: #205170 documents that export does not record an outer autocast (not a
  `torch.compiler` page).
- **2026-11-19: #198297 (rtimpe, `701e873629d`) updates `docs/source/torch.compiler_fine_grain_apis.md`.** The API
  table adds `torch.compiler.nonstrict_trace` (fewer guarantees, prefer it to `allow_in_graph`),
  `assume_constant_result` and `substitute_in_graph`. A new `assume_constant_result` section says the function runs
  at trace time, Dynamo guards its arguments for common types and object identity, and a changed result makes the
  compiled program invalid. That last point is the public statement behind #205586's `ID_MATCH` hint and #205521.
