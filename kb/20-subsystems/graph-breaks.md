# Subsystem: graph breaks

> When/why Dynamo stops tracing a region, compiles what it has, runs the
> offending op in eager, and resumes tracing the rest via a continuation
> function. Files: `torch/_dynamo/exc.py`, `torch/_dynamo/graph_break_hints.py`,
> `torch/_dynamo/symbolic_convert.py`, `torch/_dynamo/resume_execution.py`.
> Citations are `path:line`. Deep interpreter/codegen mechanics live in
> `symbolic-convert.md` and `bytecode.md`; this doc REFERENCES those.
> Last verified against pytorch `52daaec20b7` (2026-11-05); line numbers drift, re-verify before quoting.
> Notes not covered below:
> - #186614 (jansel): an unsupported RNN/GRU/LSTM under `allow_rnn=False` wraps as `DelayGraphBreakVariable`
>   (`builder.py:2720`), not an `unimplemented` at attribute load. A LOAD_ATTR/LOAD_METHOD break takes the generic
>   step path, which compiles the prefix but cannot build a continuation, so post-RNN code used to run eagerly.
>   Delaying the break to CALL gets the regular call-site break and resume function. The same pattern is used for
>   disabled `OptimizedModule`s. **Rule:** if a break can be deferred from an attribute load to the CALL, defer it.
> - #185466: graph-break user stacks render through `format_source_range` (carets) whenever position metadata
>   exists, and synthetic `FrameSummary`s keep `end_lineno`. This affects message text only.

## Purpose

A graph break is Dynamo's escape hatch: on hitting bytecode/values it cannot
model, it (a) compiles the FX subgraph traced *so far*, (b) emits bytecode that
calls that compiled fn then runs the single unsupported instruction in eager
Python, and (c) generates a resume/continuation function that re-enters Dynamo
to trace the remainder. This yields "partial graphs" instead of an all-or-nothing
failure. It is NOT a blanket eager fallback for the region - only specific cases
(empty graph, loop backedge, un-resumable states) skip the whole frame.

Design NOTE block: `symbolic_convert.py:641-668` (`# [NOTE] graph break handling in
symbolic_convert`) enumerates the graph-break cases and the logging invariants.
**Its header says "There are 4 possible graph break cases" but the list contains only
1, 2 and 4** (`symbolic_convert.py:643-645`) - so an entry was DROPPED from the list,
not renumbered; the count in the header is the evidence. Do not read the missing "3"
as a removed case. (The separate 1/2/3 enumeration just below it, at :647-661, is the
*handling* sequence, a different list.) Verified 2026-11-05 @ `52daaec20b7`.

## What triggers a break

A break is *requested* by calling `unimplemented(...)` (exc.py:774), which raises
`Unsupported` (exc.py:317). `unimplemented` takes structured args:
`gb_type` (context-free category string), `context` (dynamic dev details),
`explanation` (user-facing), `hints` (from graph_break_hints.py), plus
`from_exc`, `log_warning`, `skip_frame`, and **[09-30] `preserve_skip_frame_after_inline` and `apply_to_code`**
(exc.py:774-819, the three `raise Unsupported` exits at :815/:817/:819, all forwarding one `options` dict).
`apply_to_code=False` makes the resulting frame-execution strategy apply to THIS invocation only, instead of
being cached on the code object (`TorchDynamoException.apply_to_code`, docstring in exc.py above `__init__`;
consumed by convert_frame.py:2554-2562, which returns `ConvertFrameReturn(..., apply_to_code=e.apply_to_code)`).
Both were added by **#185829** ("Fix autograd.grad graph breaks under aot_eager"). `gb_type` maps to a public GBID doc link via
`graph_break_registry.json` (exc.py:730). `unimplemented_with_warning` (exc.py:654) is the variant used when a
torch.compile-stack exception (e.g. fake-tensor DataDependent) should be surfaced
as a warning before falling back. Since **#185155** ("Avoid warning spam for backend
fallback graph breaks") it takes its own `log_warning: bool = True` (exc.py:662,
forwarded at :690), so a caller can keep the structured/debug graph-break logging while
suppressing the user-visible `warnings.warn` - use that instead of switching to plain
`unimplemented` when you only want to quiet the warning.

Common concrete triggers (all raise `Unsupported`):
- Unknown/unhandled opcode -> `_missing` handler graph-breaks
  (symbolic_convert.py:1327).
- Data-dependent branching: `if tensor_cond:` on a tensor/SymBool with no static
  truth value -> `generic_jump` -> `raise_jump_graph_break`
  (`generic_jump` :757, `raise_jump_graph_break` :760). Hint: use `torch.cond`.
- Any op wrapped by `break_graph_if_unsupported` (CALL, STORE_ATTR,
  STORE_SUBSCR, COMPARE_OP, BINARY_OP...) whose handler raises `Unsupported`
  (symbolic_convert.py:1149, and the `speculation.failed(self)` re-run check at :1162).
- **f-string formatting opcodes are now in that set** (new, **#186500**, 2026-08):
  `FORMAT_VALUE` (:4401), `CONVERT_VALUE` (:5037), `FORMAT_SIMPLE` (:5046),
  `FORMAT_WITH_SPEC` (:5053) all carry `@break_graph_if_unsupported(push=True, ...)`.
  Previously an `Unsupported` raised while formatting a value inside an f-string (the
  common case: `logging.debug(f"{x}")` where `x.__format__`/`__str__` is untraceable)
  escaped these handlers unwrapped and killed the frame; now it breaks and resumes.
  Practical consequence: **f-string logging in user code is a resumable break, not a
  frame-skip.** All four are `push=True` single-output opcodes, i.e. they satisfy the
  0-or-1-output constraint on the decorator (see invariants below) - that constraint is
  the thing to check before wrapping any further opcode.
- Data-dependent assert that cannot compile a partial graph
  (symbolic_convert.py:904).
- Graph break under a `GenericContextWrappingVariable` (unsupported ctx mgr):
  re-raised as its own gb_type (symbolic_convert.py:1192-1208).
- **[09-30] `torch.autograd.grad` with `config.trace_autograd_ops=False`** (#185829, `variables/torch.py:3636-3658`):
  if the grad target is a current-graph intermediate, or `tx.has_live_graph_intermediate()`
  (symbolic_convert.py:1690) finds a differentiable intermediate that stays live across the break, the break is
  raised with `skip_frame=True, preserve_skip_frame_after_inline=True, apply_to_code=False`, so ONLY THIS
  INVOCATION of the frame runs eager. Reason: AOTAutograd returns differentiably related prefix outputs as
  siblings, so a gradient through the compiled prefix could silently become `None`. The author measured
  6.81 ms/call when this retraces an always-unsafe call, versus 40.6 us eager. That cost is deliberate, because a
  code-cached skip would have disabled later SAFE invocations too.
- Cross-scope mutation inside a HOP; deque with finite maxlen; immutable cell
  write; etc. (see side-effects.md).
- `torch._dynamo.step_unsupported()` debug break -> `StepUnsupported`
  (`StepUnsupported` at exc.py:416, caught at symbolic_convert.py:1931; under
  fullgraph/error_on_graph_break it becomes gb_type "cannot resume from
  torch._dynamo.step_unsupported()" then re-raises, :1945-1957).

Related exceptions (exc.py): `Unsupported` (the graph break), `UserError`
(valid-in-eager but unsupported; exc.py:385), `SkipFrame` (skip whole frame, NO
graph-break message; exc.py:239), the `RestartAnalysis` family
(exc.py:196 ff: `SpeculationRestartAnalysis`, `UnspecializeRestartAnalysis`,
`TensorifyScalarRestartAnalysis`, `AutogradGradRestartAnalysis`, ...),
`ObservedException` (user exceptions traced *symbolically*, NOT breaks;
exc.py:452 ff, and the module docstring at the top of exc.py).

`graph_break_hints.py` is just canned hint-string lists: `USER_ERROR`,
`DYNAMO_BUG`, `DIFFICULT`, `FUNDAMENTAL`, `SUPPORTABLE`,
`CAUSED_BY_EARLIER_GRAPH_BREAK`, `INFERENCE_MODE`, `SPARSE_TENSOR`
(graph_break_hints.py:1,6,9,12,16,20,23,28 - eight lists, unchanged in count).

### Sparse tensors + `config.capture_sparse_compute`

Sparse tensors normally graph-break ("Attempted to wrap sparse Tensor",
`SPARSE_TENSOR` hint). Three wrap sites share the identical gate
`is_sparse_any(value) and (not tx.export or not config.capture_sparse_compute)`:
`variables/builder.py:3459-3473` (`wrap_tensor`),
`variables/builder.py:4463-4474` (`_wrap_fx_proxy` subclass path, gb_type
"Attempted to wrap sparse Tensor with VariableTracker"),
`variables/tensor.py:900-914` (**`tp_getattro_impl`** - renamed from `getattro_impl` by
**#191011**, "Standardize slot handler naming to `<family>_<slot_name>_impl`"; grep for
the new name, the old one no longer exists). So sparsity is captured into the
graph ONLY when `tx.export` AND `capture_sparse_compute` are both true - the flag
is effectively an **export-path toggle**; plain `torch.compile` (non-export)
ALWAYS breaks on sparse tensors regardless of it. Gate structure verified at all three
sites 2026-09-30.

**UPDATED 2026-07-29: `capture_sparse_compute = True` unconditionally
(config.py:526).** It was `not is_fbcode()` (ON in OSS, OFF in fbcode) until
**#190617** ("Turn capture_sparse_compute on by default internally") landed
2026-07-29; the `is_fbcode()` branch is gone. Original introduction was PR
#131920 (Aart Bik, 2024-08-05) as `False if is_fbcode() else True`, later a
semantics-preserving ruff rewrite (#165031), and now simply `True`.
**What did NOT change, and is the part that matters:** the guards are still
incomplete. `TODO(pearu,sparse-team) - Add the corresponding SPARSE_TENSOR_MATCH
guards` still sits at `variables/builder.py:3459`, and the "hot fix ... we need to
create SPARSE_TENSOR_GUARDS for guards to work properly" comment still sits at
`variables/builder.py:3465-3467`. So a captured sparse graph still has no guard
re-checking the sparse layout. The soundness gap is unchanged; only the set of
builds exposed to it widened. The config comment still says the flag "should become the
default eventually and be removed" - it is now default-everywhere but not yet
removed, so treat `capture_sparse_compute` as a flag whose remaining purpose is
the fall-back-to-graph-breaking escape hatch, not an opt-in.

## The two break mechanisms (restart vs in-place)

There is no graphstate save/restore. Instead Dynamo restarts tracing from the
top of the frame and reuses a position-keyed `SpeculationLog` to reproduce the
exact break point (`SpeculationEntry` :314, `SpeculationLog` :348; see symbolic-convert.md).

1. RESTART-then-resume (regular breaks). `break_graph_if_unsupported` (the
   decorator, symbolic_convert.py:1149) and the step-level catch
   (symbolic_convert.py:1931) catch `Unsupported`/`UserError`, call
   `log_graph_break` (:1219, :1982), set `speculation.reason`, then
   `speculation.fail_and_restart_analysis(error_on_graph_break)`
   (symbolic_convert.py:1234 and :1988; definition at :324) which raises
   `SpeculationRestartAnalysis`. Rationale: processing the unsupported
   instruction may have mutated VariableTrackers, so all VTs must be rewound to
   their pre-instruction state (design NOTE symbolic_convert.py:656-660). On the
   *re-run*, when execution reaches the failed `SpeculationEntry`,
   `speculation.failed(self)` is True (symbolic_convert.py:1162; `failed` defined
   at :336) and the decorator calls `handle_graph_break`
   (symbolic_convert.py:1236) which does the actual compile+resume codegen
   (`compile_subgraph` at :1256, reconstruct block stack, emit the unsupported
   instruction, then `create_call_resume_at`). Note the backedge check runs
   BEFORE `log_graph_break` in this path (:1216-1217) - a loop break never reaches
   the restart machinery, it converts straight to a frame skip.

2. IN-PLACE (no restart) - data-dependent jumps. `generic_jump`'s
   `jump_graph_break` (symbolic_convert.py:821) compiles the partial graph
   immediately (backedge check :842-843, `log_graph_break` :845,
   `compile_subgraph` :853) and emits BOTH
   branches as resume calls without restarting. Allowed because a conditional
   jump cannot arbitrarily mutate Python state the way a CALL can, so no rewind
   is needed (design NOTE symbolic_convert.py:653-655).

3. STEP-level break (empty stack). When the operand stack is empty at the top of
   `step()` (the guard at symbolic_convert.py:1892-1900) and the graph is
   non-empty, `step()` takes a speculation checkpoint; if that entry already
   failed, it calls `step_graph_break` (symbolic_convert.py:2046, which asserts
   the stack IS empty at :2059 and calls `compile_subgraph` at :2065). This
   handles breaks that aren't tied to a `break_graph_if_unsupported`-wrapped
   opcode (case "4" in the NOTE).

The top-level restart loop lives in convert_frame: `for attempt in
itertools.count()` catches `RestartAnalysis` and re-runs `transform`, sharing one
`SpeculationLog` across attempts (loop convert_frame.py:1657, log constructed
:1623); >100 attempts ->
`Unsupported(gb_type="Excessive RestartAnalysis() calls")` (convert_frame.py:1692-1700).
`SkipFrame` escapes the loop (:1701) and falls back to eager.

Divergence guard: if the second run takes a different path,
`SpeculationLog.next` (symbolic_convert.py:376) raises `SpeculationLogDivergence`
(check :395-399, raised :400; class defined :541). Never `clear()` the log for a graph
break or you infinite-loop (the divergence message at :414-415 spells out why).

## Resume / continuation functions

After compile_subgraph, Dynamo builds a resume fn for the remainder of the frame:
- `create_call_resume_at(inst, all_stack_locals_metadata)`
  (symbolic_convert.py:3740) walks the (possibly nested) tx chain, skips frames
  resuming on `RETURN_VALUE`, and for each calls `create_resume`
  (symbolic_convert.py:3492) which prunes dead locals via `livevars_analysis`
  (symbolic_convert.py:3588), replaces inactive context vars by their class, and
  looks up a resume code object from `ContinueExecutionCache.lookup`
  (symbolic_convert.py:3661). `codegen_call_resume` (symbolic_convert.py:3911)
  emits the bytecode that actually calls the chain of resume fns.
- `ContinueExecutionCache` (resume_execution.py:306) memoizes resume code objects
  keyed by (code, lineno, offsets, stack/arg shape, nested codes, ...). `generate`
  (resume_execution.py:322; `lookup` at :311) rewrites the signature to take
  `__nested_resume_fns`, `__nested_frame_values`, then live stack values
  (`___stack{i}`) + live locals as ordinary positional args (:381-383), synthesizes a
  prologue that repopulates stack/locals/NULLs/context managers, then jumps to the
  resume offset; renames to `torch_dynamo_resume_in_<name>_at_<lineno>` (built at :389
  and :401, prefix `TORCH_DYNAMO_RESUME_IN_PREFIX` at :61). See bytecode.md for the codegen
  internals (`generate_based_on_original_code_object`, `ReenterWith`).
- **As of 2026-08-28 there is no `boxed_call` / `__resume_frame_values` path any
  more.** #185561 ("Box resume frame values when `del` can run") added an alternate
  signature where a resume fn that may execute `DELETE_FAST` on one of its frame values
  received them in a single mutable list, so CPython's argument references would not
  keep the deleted object alive. It was **REVERTED by #192868**; the entire mechanism -
  `RESUME_FRAME_VALUES_VARNAME`, `create_load_frame_value`,
  `create_clear_frame_value`, `ResumeFunctionMetadata.boxed_call`,
  `ContinueExecutionCache.uses_boxed_call`, and the branch in
  `codegen_call_resume` - is gone from resume_execution.py and symbolic_convert.py.
  Resume args are unconditionally plain positionals again, and
  `codegen_call_resume` unconditionally does `BUILD_LIST 2` + `LIST_EXTEND`
  (symbolic_convert.py:4029-4040). Treat this as LIKELY TO RETURN: the underlying bug
  (a resume fn that `del`s a local keeps the object alive for the call's duration, so
  refcount-sensitive user code sees a lifetime extension across a graph break) is real
  and unfixed. Do not cite `boxed_call` from an older PR body without re-grepping.
- The resume fn is installed as a global via
  **`output_graph.py:3616`** `install_resume_function_global` - note this lives on
  the OutputGraph, not in symbolic_convert.py; the call site is symbolic_convert.py:3691. It is
  re-entered as a fresh top-level frame at runtime, so Dynamo re-traces it (this is
  why the resume-fn frame shows up in tracebacks; `collapse_resume_frames` hides it,
  exc.py:1072). Its prologue sets `__is_tracing_resume_prologue`
  (`IS_TRACING_RESUME_PROLOGUE_VARNAME`, resume_execution.py:62) so Dynamo won't
  graph-break inside the prologue (checked at symbolic_convert.py:1942 and :4054).
- Resume fns cannot be generated for generators/coroutines/async-gens
  (resume_execution.py:347-352) and require CO_OPTIMIZED (`CO_OPTIMIZED` at
  resume_execution.py:49, enforced :353-354).

## Nested / partial graphs + fullgraph

- Root return with no ops: `_return` raises `SkipFrame` (full eager fallback,
  no break message) unless side effects / a module class local / export /
  one_graph / error_on_graph_break / resume-prologue
  (`_return`, symbolic_convert.py:5813, the negated conjunction at :5825-5838;
  `compile_subgraph` at :5846). Gated by
  `config.allow_empty_graphs` (config.py:624).
- Loops: a break with a detected backedge -> `raise_loop_graph_break`
  (symbolic_convert.py:5368) which raises `Unsupported(gb_type="graph break in loop",
  ..., skip_frame=True)` so the whole frame is skipped (checked via the
  `maybe_has_backedge` heuristic; the heuristic may false-positive/negative but stays
  correct). **This is the single largest amplifier of a graph break's cost** - see
  the dedicated footgun below.
- `should_compile_partial_graph()` (symbolic_convert.py:4042; the HOP conjunct is
  at :4058) is the master gate
  for whether a break may compile a partial graph vs. hard-error. Returns False
  if: current instr is inside a non-top with/try block (exn-tab check,
  :4043-4048; unconditional since #199417 dropped Python 3.10, which removed its version gate), a block cannot be restored, `one_graph`, leaf tracer with
  `error_on_graph_break`, resume-prologue tracing, active generic ctx mgr,
  `skip_one_hop_torch_function_depth`, or the output's current tracer is nested in a
  HOP (the conjunction at symbolic_convert.py:4049-4059). Only the leaf tracer's
  `error_on_graph_break` is authoritative - spelled `self.is_child_tracer_active or
  not self.error_on_graph_break` at :4052-4053, with the comment saying so.
- fullgraph=True maps to `one_graph=True` (threaded through _compile ->
  InstructionTranslator). With `one_graph` or `error_on_graph_break`,
  `should_compile_partial_graph` is False, so the `Unsupported` exception propagates
  out of symbolic_convert (no partial compile, no resume) - see the re-raise at
  symbolic_convert.py:1182-1183 and the step-level escape condition at :1939-1944.
  `error_on_graph_break` is a **PROCESS-GLOBAL** toggle, not TLS: `_get_error_on_graph_break()` returns
  the plain module-level global `_error_on_graph_break` at `torch/_dynamo/utils.py:6206-6207`; the `tls`
  object in symbolic_convert.py carries only `current_tx`. The in-tree comment at
  symbolic_convert.py:5479-5484 says "tls" three times and is misleading. See
  20-subsystems/symbolic-convert.md for the cross-thread open question this raises. It is **re-read at the top of every
  `step()`**
  (`self.error_on_graph_break = _get_error_on_graph_break()`,
  symbolic_convert.py:1877) and can be flipped at runtime via
  `torch._dynamo.error_on_graph_break` (decorators.py:1780); `one_graph` is fixed
  per compile. The value in force at failure time is snapshotted onto the
  `SpeculationEntry` (:321, set :329, restored onto the tx at :342) so the restart
  re-runs under the same setting.
- New 2026-08 wrinkle in the same `one_graph or error_on_graph_break` family: a traced
  `unittest.SkipTest` is now **re-raised as a real Python `SkipTest`** out of
  `exception_handler` instead of going through the observed-exception machinery
  (symbolic_convert.py:3087-3096). This exists so `@torch.compile(fullgraph=True)`-
  wrapped test bodies that call `self.skipTest(...)` still register as skipped rather
  than as a Dynamo error. It is a test-infra affordance, not a general graph-break
  path, but note it is the one case where an exception escapes fullgraph tracing
  UNwrapped and UNattributed to a gb_type.
- Nested (inlined) frames: by default inlining is all-or-nothing -
  `InliningInstructionTranslator.should_compile_partial_graph` returns False
  ("inlining functions is all-or-nothing", symbolic_convert.py:6363) and
  `create_call_resume_at` (:6365) raises `gb_type="Graph break in inlined function"`
  (:6373) unless `config.nested_graph_breaks`. With
  `config.nested_graph_breaks=True` (**still default False in OSS, config.py:585, verified
  2026-09-30**; the OSS flip is now staged as open PRs #198949 (harness) -> #198962 (benchmarks) -> #198950
  (`nested_graph_breaks = not is_fbcode()`), with the older #186100 still open; **since #198949 (11-11, `28882a2fc3c`) the
  whole PyTorch suite runs NGB-on via `run_tests()` (`torch/testing/_internal/common_utils.py:1768`), replacing the old
  `test_case.TestCase.setUp` override, so test behavior is NOT the user default), a break inside
  an inlined call can compile a partial graph and chain resume fns across the
  frame stack (per-frame gate also needs `_allow_nested_graph_breaks`, set at
  :6330 and checked at :6356, and `funcvar.should_allow_nested_graph_breaks()`
  checked at :6358; `step_graph_break` grows a multi-frame resume chain,
  symbolic_convert.py:2046 ff). See `disable_nested_graph_breaks`
  (decorators.py:1742). As a context manager,
  `torch._dynamo.disable_nested_graph_breaks()` temporarily sets
  `config.nested_graph_breaks=False`; prefer it over raw `config.patch` when
  suppressing NGB in fast-path tracing rules (e.g. tree_map fast path,
  called from variables/functions.py:1254-1256, `_maybe_call_tree_map_fastpath` at :1260,
  with the actual `with torch._dynamo.disable_nested_graph_breaks():` at :1296 and the
  reason in-line above it: the fast path never creates an InliningIT for `tree_map`, so
  an NGB resume fn would miss the `tree_map` continuation). The config restores when the `with` block exits,
  so NGB still works on the caller frame if the Unsupported propagates further.
  This preference names intent; it is not required for host-side Dynamo Python.
  The helper builds a traceable proxy around raw `config.patch`
  (decorators.py:1615-1636,1708-1733,1765-1774), but traceability matters only
  when the context manager itself appears in traced bytecode. A raw patch has
  the same state effect inside an interpreter helper.
  Note a near-duplicate of the gate exists for comprehensions:
  `_can_speculate_comprehension_nested` (base :4107, inlining override :6339). The
  override repeats the same four conjuncts as `should_compile_partial_graph` but does
  NOT defer to `super().should_compile_partial_graph()`; its docstring says the intent
  is to skip the exception-table entry check. Side effect of doing it by omission
  rather than by a flag: it also drops `one_graph`, block-restore, and the ctx-mgr
  conjuncts. Whether that divergence is deliberate is UNVERIFIED - but if you change
  one gate, change both.
- NGB suppression is a caller-CHAIN property, not per-frame.
  `InliningInstructionTranslator.should_compile_partial_graph`
  (symbolic_convert.py:6354) is a conjunction: an inlined frame may host a nested
  graph break only if `config.nested_graph_breaks` (:6355), its own
  `_allow_nested_graph_breaks` (:6356), its own
  `funcvar.should_allow_nested_graph_breaks()` (:6358; base returns True,
  functions.py:761), AND `self.parent.should_compile_partial_graph()` (:6360, recursive
  to the root, before finally deferring to `super()` at :6362). There are TWO overrides
  of the funcvar hook, not one: `UserFunctionVariable` (functions.py:872) returns False
  for BOTH a file under `BUILTIN_INLINE_WHEN_CALLED` (:878-880) and a file matched by
  `is_ngb_suppressed_inline` (:881, backed by `NGB_SUPPRESS_INLINELIST`,
  trace_rules.py:3605, matcher at :4109); and `LocalGeneratorObjectVariable`
  (functions.py:1703) hard-returns `Literal[False]` -- **no nested graph breaks inside a
  generator, ever**, independent of the suppress list. **[09-30] A THIRD override:** `UserMethodVariable`
  (functions.py:2058) delegates to `self.im_func.should_allow_nested_graph_breaks()`. It exists because #193593
  split `UserMethodVariable` off `UserFunctionVariable`; without it a bound method defined in a suppressed module
  would inherit the base `True` and escape the suppress list. **Any new callable VT that wraps a function must
  delegate this hook the same way.** Belt-and-braces for generators: `InliningGeneratorInstructionTranslator`
  also overrides `should_compile_partial_graph` to return False unconditionally (symbolic_convert.py:6513,
  "resuming on graph break on inlined generator not supported"). That makes three `should_compile_partial_graph`
  definitions (:4042 base, :6354 inlining, :6513 inlining-generator). So
  NGB is enabled only for the contiguous non-suppressed prefix of the caller chain
  starting at the root. Consequence: a suppressed frame poisons its DESCENDANTS too
  -- the break lands at the deepest frame whose *entire* ancestor chain is
  non-suppressed, NOT merely the deepest frame not in the suppress list. Verified
  2026-07-29 (`fn -> A(ok) -> mid(SUPPRESSED) -> C(ok, graph_break)` breaks at A's
  call into `mid`, not at C, even though C is not suppressed). For the intended use
  (suppressing a whole module subtree such as `torch.distributed`) these coincide,
  since everything below the entry into the module is also suppressed; they diverge
  only when suppressed code calls back into non-suppressed user code.
  **[11-05] Host-side containment sites (landed 10-15/10-16, NGB latent-bug fixes):** code that Dynamo models in HOST
  Python has no resumable frame, so it runs with NGB off, the same pattern as the tree_map fast path above. #199218:
  legacy itertools VTs (`ItertoolsVariable.call_function`, `variables/iter.py:124`, plus six more patched methods in
  that file), `generic_getiter` (`variables/object_protocol.py:1148`) and each `pyiter_next` step of `lazily_unpack`
  (`utils.py:1446-1452`; the item is computed before the `yield` so the patch does not leak to the caller). #199603:
  `WrapperUserFunctionVariable` traces a `torch.jit.ScriptFunction` through `getattr_and_trace_no_nested_graph_breaks`,
  as it already did for an inner `torch.compile` (`variables/functions.py:3683-3690`). **Rule:** a new VT that runs a
  user-visible algorithm in host Python (not through a polyfill) must patch NGB off around it, or a break inside
  becomes a resume point with no frame.

## Data flow (connections)

- symbolic-convert: this IS the interpreter. Breaks are raised/caught in
  `step`, `break_graph_if_unsupported`, `generic_jump`, `step_graph_break`; the
  `SpeculationLog`/restart machinery is in symbolic_convert.py. See
  symbolic-convert.md for the interpreter loop and speculation model.
- output-graph: every break path calls `self.output.compile_subgraph(self,
  reason=GraphCompileReason(...), stack_pops=...)` to finalize+compile the FX
  subgraph and returns `StackLocalsMetadata` used to build resume args
  (called from `handle_graph_break` :1256, `jump_graph_break` :853,
  `step_graph_break` :2065, `_return` :5846; `compile_subgraph` itself is
  output_graph.py:2060). `output.should_exit` after a compile is what stops
  `step`. See output-graph.md.
- bytecode: resume-fn generation and the transformed-frame codegen live in
  resume_execution.py + codegen.py; `ContinueExecutionCache` is the bytecode-level
  continuation builder. Side effects are replayed through the same PyCodegen pass
  before the resume call. See bytecode.md and side-effects.md.
- logging: `log_graph_break` (symbolic_convert.py:5255) emits the
  "Graph break in user code at ..." log (TORCH_LOGS=graph_breaks) and the
  `dynamo_graph_break_reason` structured artifact (:5328) for tlparse.
  `unimplemented` also updates `counters` stats (`add_to_stats`, exc.py:350); on the
  restart it re-categorizes stats from "unimplemented" to "graph_break"
  (`excp.add_to_stats("graph_break")`, symbolic_convert.py:1227).

## Invariants / footguns

- Restart, don't checkpoint: no graphstate copy exists. A regular break rewinds
  by re-tracing the whole frame; the SpeculationLog reproduces the break point.
  Any nondeterminism across runs -> `SpeculationLogDivergence`
  (symbolic_convert.py:395-400). Never `clear()` the log for a break
  (symbolic_convert.py:414-415).
- `break_graph_if_unsupported` only supports opcodes with 0 or 1 outputs, and if
  the op causes a function call, nothing may happen to the call's result
  (symbolic_convert.py:1144-1148).
- `skip_frame=True` on an `Unsupported` must not be suppressed by handlers - it
  bubbles up to convert_frame to force a frame skip (exc.py:312-317; checked at
  symbolic_convert.py:1210 (`if excp.skip_frame: raise`), 1891).
  **[09-30] It does NOT bubble across an inline boundary by default.** `InliningInstructionTranslator.inline_call_` catches `Unsupported`/`UserError` and, unless
  `e.preserve_skip_frame_after_inline`, sets `e.skip_frame = False` and `e.apply_to_code = True` before re-raising
  (symbolic_convert.py:6218-6224: "it refers to the current frame and not the parent"). So a `skip_frame` raised in
  an inlined callee (e.g. `raise_loop_graph_break` on a loop in the callee) becomes an ordinary graph break at the
  parent's call site. Only a break raised with `preserve_skip_frame_after_inline=True` (today, only the
  `autograd.grad` case above) skips the enclosing frame. (The same rule is in `10-invariants.md`, Graph breaks, first
  entry.) The GenericContextWrapping re-raise keeps the flag only when it
  was preserved (symbolic_convert.py:1189-1207).
- With active generic context managers, a break either re-raises (fullgraph) or
  becomes "Graph break under GenericContextWrappingVariable" and rolls back
  (symbolic_convert.py:1173-1208); `should_compile_partial_graph` is False while
  any are active (:4055).
- **`torch.fx.traceback.annotate` is RESUMABLE across a graph break (10-09, #198959).** `FxTracebackAnnotateVariable`
  picks a re-entry function in `__init__` (`variables/ctx_manager.py:1697-1711`): a lone float memory-budget
  annotation re-enters via `_dynamo_region_activation_memory_budget`, and any annotation whose items are all
  `is_safe_constant` re-enters via `torch.fx.traceback._dynamo_annotate(items)` (`torch/fx/traceback.py:378`). The
  generated resume code then wraps both the unsupported instruction and the resume function in the annotation. A
  non-constant value keeps the old break, now GB0279 ("annotate escaped from compiled region"). Stream contexts
  subclass this VT and opt out with `_reenter_after_graph_break = False`, because re-entering only the annotation
  would not restore the stream. The resumed frame's tag comes from the AMBIENT annotation: `OutputGraph.fx_annotation`
  is captured at frame start (`output_graph.py:759`), `run_tracer` turns on `preserve_node_meta` when it is set
  (`convert_frame.py:958-968`), and an `FX_ANNOTATION` global-state guard stops reuse under a different annotation
  (guards.md). Side fix: `annotate` now REBINDS `current_meta["custom"]` to a merged dict instead of updating it in
  place, because the shallow copy kept by `preserve_node_meta` aliased the ambient dict, so a nested annotate leaked
  into it. Before this fix that produced "Guard failed on the same frame it was created".
  **Field cost of that guard (2026-10-20, public torchtitan #5366, fixed by torchtitan #5547/#5442):** one shared
  `torch.compile(flex_attention)` called from every layer, under a per-layer `annotate_fn({"module_fqn": fqn})`,
  compiled once per layer (8 identical graphs for an 8-layer MoE). Past `recompile_limit` (8) it ran unfused eager
  flex, which changed the loss with no error. The graphs live on `flex_attention`'s code object, so they also
  carried across tests. Rule: an annotation that varies per call site turns a shared compiled callee into one
  graph per site, so pass per-site metadata outside the compiled region, or compile with `fullgraph=True` and a
  sized `recompile_limit` so overflow raises. #201468 (`5a0e42a56fe`) separately guards the annotation dict's
  key set: an empty cached annotation accepted later non-empty keys and silently lost metadata.
- `SkipFrame` produces NO graph-break message (exc.py:235-239); a graph break
  that skips the frame (empty graph, loop) is a different path from a graph break
  that resumes.
- **A GRAPH BREAK'S COST IS NOT LOCAL: inside a loop it becomes a WHOLE-FRAME eager
  fallback.** This is the highest-leverage thing to know about graph breaks in
  practice. A break with a
  detected backedge does not split the graph - `raise_loop_graph_break`
  (symbolic_convert.py:5368) issues `gb_type="graph break in loop"` with
  `skip_frame=True` and the explanation "Skipping the frame and falling back to
  eager, as graph breaks in loops are not supported", carrying
  `graph_break_hints.CAUSED_BY_EARLIER_GRAPH_BREAK`. **The frame that gets skipped is
  the one containing the loop, which is typically far OUTSIDE the code that caused
  the break.**
  For example, `torch.is_inference_mode_enabled()` is a FUNDAMENTAL graph break (GB0046,
  `torch/_dynamo/variables/torch.py:1293-1305` @ `66e1182da36`). If a helper that calls it runs inside a Python
  loop in an enclosing `forward`, the local break escalates to GB7000 ("graph break in loop") and the entire
  enclosing frame runs eager. Two takeaways: (a) when triaging a graph break, find the nearest
  ENCLOSING LOOP, not just the break site, because that is what determines the blast
  radius; (b) `CAUSED_BY_EARLIER_GRAPH_BREAK` in the hints means the loop break is a
  SYMPTOM - fix the inner break, not the loop.
  **Remedy for an untraceable runtime probe**: gate it on
  `if not torch.compiler.is_compiling():`, the pattern shown in the `is_compiling` docstring
  (`torch/compiler/__init__.py:633-652` @ `66e1182da36`) and recommended in `torch.compiler_fine_grain_apis.md` for parts of a
  function that cannot be compiled. The untraceable call then never enters the trace, while eager keeps the
  original behavior.
  Note NGB does not help here: `config.nested_graph_breaks` lets a break inside an
  INLINED CALL compile a partial graph, but a loop backedge in the current frame is a
  separate, still-unsupported case.
- Inlined-frame output code takes line/positions from
  `output.root_tx.current_instruction`, not the child instruction, because output
  code belongs to the root (symbolic_convert.py:880-884, 1213-1221).
- fullgraph=True (one_graph) and leaf error_on_graph_break both make partial
  compilation illegal -> the `Unsupported` propagates unwrapped; do not expect a
  resume fn in that case.
- **[10-23] Traced class creation forwards ANY `Exception` (#195626, relanded 10-22 after the 09-08 revert).**
  `BuiltinVariable`'s `__build_class__` handler runs the real `builtins.__build_class__` on constant args and now
  catches `Exception` instead of only `(TypeError, ValueError)`, re-raising via `raise_observed_exception(type(exc),
  tx, args=list(exc.args))` (`variables/builtin.py:2262-2274`). An `AttributeError` from a property-docstring copy or a
  `RuntimeError` from `__init_subclass__` now reaches the traced program's `try/except` instead of escaping the
  compiled region. The first landing was reverted because it also included a `user_defined.py` constant-fold change
  that made `torch.iinfo` errors catchable in `test_out`. Enum lookups like `Color(7)` are still constant-folded,
  so their exceptions are not yet catchable (left to a follow-up).
- **A graph break is the WRONG answer for a condition that eager would report as a user-visible exception -
  and converting one to a raised observed exception can be worth hundreds of CPython-conformance tests.**
  Worked case, `#190797` (landed 2026-08-06, **89 `dynamo_expected_failures` sentinels deleted** off ~56
  lines of product code): an argument/signature mismatch on an INLINED call used to graph-break with
  `gb_type="failed to bind arguments when attempting to inline"`. `bind_args_cached` raised a bare
  `TypeError`, which `InliningInstructionTranslator` caught and funnelled into `unimplemented(...)`. It now
  raises a dedicated **`BindArgsTypeError(TypeError)`** (functions.py:230, raised at :323/:298/:312/:318),
  which symbolic_convert re-raises as an observed user exception via
  `exc.raise_type_error(parent, msg=e.args[0])` (caught symbolic_convert.py:6091, raised :6092).
  `NestedUserFunctionVariable.bind_args`, which binds through `inspect.signature().bind`, translates its
  `TypeError` into the same class (functions.py:2833) so both binding implementations agree.
  **TWO GENERALIZABLE POINTS.** (1) **A graph break can never satisfy a test that asserts an exception is
  RAISED and CATCHABLE** - the CPython arg-parsing suites (`test_operator` 37 sentinels, `test_userlist` 16,
  `test_userdict` 10, `test_functools` 6, `test_collections` 5, `test_ordered_dict` 4, plus a tail) all do
  exactly that, so one reroute cleared families no per-type modeling PR would have touched together.
  (2) **The narrow exception type is what makes the reroute SAFE, and is the reusable technique**: catching
  bare `TypeError` around the bind call was OVER-BROAD - a `TypeError` thrown while *wrapping* an argument,
  rather than by the signature match itself, was misreported as a bind failure and would now be misreported
  as a user-visible `TypeError`. Subclassing narrows the catch to exactly the raises that mean "the user
  called this with the wrong signature". An earlier attempt (#188082) was closed
  because it regressed #173231. Contrast with the OPPOSITE direction, also correct in its own case: #182972's
  data-dependent exceptions, where a runtime-only condition is UNSOUND to guard and so must break+resume
  eager rather than raise during tracing. The discriminator is whether the condition is decidable from the
  code being traced (raise) or only from runtime values (break).

## Open questions

- Exact stack-shuffling contract of the nested-graph-break resume codegen
  (`step_graph_break` :2046 ff, `create_call_resume_at` :3740 /
  `codegen_call_resume` :3911) vs `resume_execution.py` - inline-documented only, not
  independently verified. (Shared with symbolic-convert.md open questions.) The
  post-revert codegen is now single-path (no `boxed_call` branch), so this is a
  simpler target than it was: `codegen_call_resume` always builds
  `[remaining_resumes, frames, *(frame 1 stack + locals)]` and `CALL_FUNCTION_EX`s it
  (symbolic_convert.py:4029-4040).
- `pop_nested_resume_result` / `current_instruction_push`: **wiring RESOLVED
  2026-08-28**, semantics still partly unverified. `current_instruction_push` is a tx
  field (symbolic_convert.py:1561) set to the decorator's `push` for the duration of a
  `break_graph_if_unsupported`-wrapped opcode (:1159-1160, restored :1233, default True
  at :5423). `create_resume` passes `not self.current_instruction_push` as
  `ContinueExecutionCache.generate`'s `pop_nested_resume_result` argument
  (symbolic_convert.py:3677 -> resume_execution.py:343, consumed :559). Meaning: when
  the graph-breaking instruction does NOT push a result, a non-leaf resume fn must POP
  the value returned by the nested resume call it makes. What is still UNVERIFIED is
  the interaction when the chain mixes pushing and non-pushing frames.
- Stability/coverage of `config.nested_graph_breaks` and the per-funcvar
  `should_allow_nested_graph_breaks` gate - still default-off (config.py:585);
  maturity UNVERIFIED.
- Whether the `boxed_call` resume-arg mechanism (#185561, reverted by #192868) returns,
  and in what form. The lifetime bug it addressed is unfixed on main. UNVERIFIED
- _(RESOLVED 2026-08-08, re-confirmed 2026-08-28: the design-NOTE "missing case 3"
  question. The header at
  symbolic_convert.py:642 says "There are 4 possible graph break cases" while the
  list enumerates only 1, 2 and 4 - the count and the list disagree, so an entry was
  dropped from the list rather than the cases being renumbered. A source-comment bug, no
  behavioral implication.)_
