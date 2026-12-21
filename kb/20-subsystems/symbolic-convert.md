# Subsystem: symbolic execution / bytecode interpreter

File: `torch/_dynamo/symbolic_convert.py` (~6850 lines). All citations below are
`torch/_dynamo/symbolic_convert.py:NNN` unless another path is given.

> **STRUCTURAL CHANGE 2026-10-02 (#197567, `bc31d275c09`):** `exception_handler` (`:3052`) is re-indented into a try/finally whose `finally`
> `del`s `raised_exception` (`:3216`). The nested `bubble_exception_to_interpreter` (`:3061`) takes the
> exception as a parameter instead of closing over it. Its FakeTensor arm raises `TorchRuntimeError` without
> binding it to a local. This breaks an exception/traceback/frame/cell cycle that pinned the full live stack
> until GC. Rule in 10-invariants (NEW 10-02).

<!-- cite-default: torch/_dynamo/symbolic_convert.py -->

_Last verified against pytorch `a0d6ded4d61` (2026-11-18); line numbers drift, re-verify before quoting. In this
doc a bare `:N` means the cite-default file unless it directly chains an explicit cite (`file.py:A/:B`, `, :B`).
New behavior is noted inline and dated (e.g. [11-18]). Not noted elsewhere: `DICT_MERGE` realizes the dict and
checks whether the callee observes kwargs order (#200601, `:4652`), and the `_base_vt` removal (#193679,
`95dddcf5d63`) re-landed on 2026-09-29 and was not reverted._

## Purpose

The abstract interpreter at the heart of Dynamo. It walks a frame's CPython
bytecode instruction-by-instruction, maintaining a symbolic operand `stack` and
`symbolic_locals` of `VariableTracker`s, dispatching each opcode to a handler
method. Tensor ops are proxied into the FX graph held by `OutputGraph`; control
flow, function calls (via inlining), mutations, and exceptions are all modeled
symbolically. On `RETURN` or a graph break it drives `OutputGraph.compile_subgraph`
to finalize/compile a subgraph and emit continuation (resume) bytecode.

## Key classes / functions

- `InstructionTranslatorBase` (:1550) - metaclass `BytecodeDispatchTableMeta`.
  Holds all shared interpreter state + opcode handlers. Fields declared
  :1553-1602 (`output`, `symbolic_locals`, `symbolic_globals`, `stack`,
  `instruction_pointer`, `block_stack`, `exn_vt_stack`, `parent`,
  `inconsistent_side_effects` :1578, etc.). `__init__` :5598.
- `InstructionTranslator` (:5751) - the top-level/root frame translator; creates
  the `OutputGraph` and seeds `symbolic_locals` from `f_locals`, cells,
  and freevars (:5858-5958; root inputs wrapped `LazyVariableTracker.create(...)`
  with a `LocalSource` at :5882-5884). Owns real `RETURN` handling.
  `tls.current_tx` tracks the active root tx (property :5754; set/restored
  :5758-5766).
- `InliningInstructionTranslator` (:6172) - traces a called user function by
  inlining its bytecode into the same `OutputGraph` (**passes `output=parent.output`
  straight through to `super().__init__`, :6529**). `inline_call` (:6180) ->
  `build_inline_tracer` (:6271) -> `inline_call_` (:6423). `RETURN_VALUE` stores
  `symbolic_result` instead of compiling (:6614).
  **NEW 2026-10-27 (#200823, `9db8595beda`):** `get_globals_source_and_value` (:6624) guards the globals of an
  inlined function whose `f_globals` belongs to no module through a `GlobalSource` named by
  `install_global_by_id(UNNAMED_SCOPE_PREFIX, ...)` (:6639-6641; prefix `"___unnamed_scope"`, :269). That key embeds
  this process's `id()` of the namespace. So the translator also records
  `AttrSource(funcvar.source, "__globals__")` in `output.unnamed_scope_sources` (:6642-6654;
  `output_graph.py:500`), and a package install re-seeds the key from that source (`package.py:1726`). A source rooted
  at another unnamed-scope key is skipped, since it needs that key bound first. Before this, a loaded artifact
  had no way to rebind the key.
- `InliningGeneratorInstructionTranslator` (:6751) - generator inlining;
  `YIELD_VALUE` (:6779) collects `generated_items` (declared :6752, appended
  :6781), models generator frame_state.
- `BytecodeDispatchTableMeta` (:1331) - metaclass that builds
  `cls.dispatch_table`, a `list` indexed by opcode of bound handler methods;
  missing opcodes map to `_missing` which graph-breaks (:1337, gb_type
  `"Missing bytecode handler"`).
- `SpeculationLog` (:358) / `SpeculationEntry` (:324) - restart-based
  checkpointing. `next()` (:386) looks up/creates a per-instruction entry and
  raises `SpeculationLogDivergence` (:551) if the restarted run diverges
  (:410). `fail_and_restart_analysis` (:334) raises
  `exc.SpeculationRestartAnalysis` and carries the tx's `error_on_graph_break`
  at time of failure (:330-331, :339, :352). `clear()` :382.
- `ExceptionStack` (:1405) / `Segment` (:1389) - models CPython's per-frame
  exception state (`gi_exc_state`) as a linked list; shared across all txes.
- `BlockStackEntry` (:515) - tracks active with/try blocks (context managers),
  `resume_fn()` produces a `ReenterWith` for resume codegen (:525), passing the context's
  `target_values` when they are non-empty (:528-535). **NEW 2026-10-13 (#198959):**
  `torch.fx.traceback.annotate` now survives a graph break through this path.
  `FxTracebackAnnotateVariable` sets `target_values=(items,)` and re-enters as
  `torch.fx.traceback._dynamo_annotate` when every annotation item is a safe constant
  (`torch/_dynamo/variables/ctx_manager.py:1707-1711`). With non-constant values its
  `reconstruct_type` still graph-breaks with the same gb_type ("torch.fx.traceback.annotate
  escaped from compiled region") and a rewritten explanation
  (`torch/_dynamo/variables/ctx_manager.py:1739-1748`).
  `StreamContextVariable` opts out via `_reenter_after_graph_break = False`
  (`torch/_dynamo/variables/streams.py:343`).
- `step` (:1885) - executes exactly one instruction: **re-reads
  `error_on_graph_break` from a process-global (:1887, see the footgun below)**,
  advances `instruction_pointer`, calls `starts_line` only when the line changes (:1895-1896, [11-18] #204150), records `inst.positions` into the
  `TracingContext` (`tc.loc_in_frame_positions`), optionally takes a speculation
  checkpoint when the stack is empty (:1902-1909), runs `update_block_stack` only when the instruction has an exception-table entry or a block is open (:1929-1930, [11-18] #204150, which also makes `popn` slice; `config.verbose` is read once per translator into `_is_verbose`, checked at :1919, #204142),
  dispatches via `self.dispatch_table[inst.opcode](self, inst)` (:1933), and
  translates raised exceptions into graph-break/restart/return control flow
  (:1934-2003). Returns `not self.output.should_exit` (:1934), i.e. a subgraph
  compile is what stops the loop.
- `run` (:2265) - the drive loop: `while self.step(): pass` (:2272-2273) inside
  `run_ctx_mgr` (:2259) / `push_tx`; top-level exception funneling, and in the
  `finally` `output.pop_tx()` plus - **only for the root `InstructionTranslator`** -
  `output.cleanup()` and `output.mark_bytecode_tracing_stop()` (:2329-2342).
- `call_function` (:1796) - central call entry: asserts args are VTs, rejects
  forbidden callables, then `self.push(fn.call_function(self, args, kwargs))`.
- `inline_user_function_return` (:1837) - inline a user fn (generators go to
  `inline_generator_function` :1824).
- `break_graph_if_unsupported` (:1159) - decorator wrapping handlers for opcodes
  that may graph-break (CALL, BINARY_SUBSCR, STORE_ATTR, COMPARE_OP, etc.).
  Takes a speculation checkpoint (:1171), catches `Unsupported`/`UserError`,
  logs, and either restarts (`fail_and_restart_analysis` :1244) on first pass or
  `handle_graph_break` (:1246) on the failed-speculation retry (compiles subgraph
  at :1266 + emits the unsupported instruction + resume calls). Only supports
  opcodes with 0/1 outputs (:1154 NOTE).
  **[10-31] #202258 (`1dbd30475f9`):** when the translator's package records graph-break ops
  (`_records_graph_break_ops`, `torch/_dynamo/utils.py:4260`; only the precompile capture package does),
  the wrapper snapshots `self.stack[:]` before `inner_fn` (:1179-1180). At the top of the
  `except (Unsupported, UserError)` handler, before any early exit, it passes the popped slots
  (`stack[len(self.stack):]`) to `_record_graph_break_ops` (:1116) through the `_record_graph_break_op`
  gate (:1186-1188). Lazy items are read with `peek_value`, never realized, so recording cannot add guards.
- `generic_jump` (:767) - conditional-jump handler factory; on a tensor/SymBool/unknown
  condition it graph-breaks in place (`jump_graph_break` :831) emitting both
  branches as resume calls (data-dependent branching, :823) and compiling at :863.
  Bound to POP_JUMP_IF_* etc. in two places - the unprefixed names at :2909-2912 (3.12+ `POP_JUMP_IF_*`, 3.11's
  `JUMP_IF_*_OR_POP`) and
  the 3.11 FORWARD/BACKWARD names at :4958-4961.
  **[NEW 2026-10-30, #202375/#202374]** the non-tensor, non-constant fallback unwraps `generic_is_true`'s VT
  (`SymNodeVariable.evaluate_expr()`, else `as_python_constant()`, `symbolic_convert.py:1033-1042`); before this it
  branched on the VT object's own truthiness (always True). The `ConstDictVariable` `SEQUENCE_LENGTH` special case in
  the constant arm is gone; the dict's `as_python_constant()` now guards its keys (variables.md).
- `should_compile_partial_graph` (:4171) - gate for whether a graph break may
  compile a partial graph vs. hard error. **SEVEN conditions plus an exn-tab
  pre-check** (:4172-4188): the exn-tab check rejects when the current
  instruction's block is not the top with-block; then all blocks restorable,
  `not one_graph`, `is_child_tracer_active or not error_on_graph_break`,
  `not is_tracing_resume_prologue`, `not active_generic_context_managers`,
  **`not skip_one_hop_torch_function_depth`** (an int depth counter read as a
  bool, initialized :5644), and `output.current_tracer.parent is None` (no nested
  graph breaks in HOPs). Overridden in inlining tx (:6589) - all-or-nothing
  unless `config.nested_graph_breaks`.
- `speculate` (:5412) / `is_non_empty_graph` (:5350) - checkpoint helper and the
  "graph has >1 call" gate for step-level speculation (`count_calls() > 1`, :5351).
- `_return` / `RETURN_VALUE` / `RETURN_CONST` (:6035/:5874/:5877, root) - on
  return, may `SkipFrame` when the graph is empty (:6047-6060, **eight
  conditions** - see the footgun below), else `compile_subgraph` with
  `graph_break=False` (:6068), assert exactly one frame's metadata with no stack
  NULLs, codegen the return (:6086) and raise `ReturnValueOp` (:6092).
- `create_call_resume_at` (:3869) + `create_resume` (:3621) +
  `codegen_call_resume` (:4040) - build+call resume/continuation functions
  across the (possibly nested) frame stack via `ContinueExecutionCache.lookup`
  (:3790, from `resume_execution.py`); resume code objects are installed as
  globals under a `__resume_at_<offset>` prefix (:3706-3709).
  `step_graph_break` (:2056) is the step-level analogue for empty-stack breaks
  and compiles at :2075.
- `log_graph_break` (:5472) - emits the "Graph break in user code" log +
  `trace_structured` artifact `dynamo_graph_break_reason` (:5545).
  **NEW 2026-10-13 (#185466):** user stacks are rendered with `format_user_stack`
  (`torch/_dynamo/exc.py:971`), no longer `traceback.format_list`, in
  `format_frame_summary` (:5357-5364) and in both `log_graph_break` arms (:5509 verbose,
  :5513 user stack). `frame_summary` now also passes `end_lineno` on 3.11+ (:5371), so
  caret ranges in graph-break messages, logs and `Tensor.item()` warnings come from the
  instruction's full `positions`.
- Opcode handler examples: `LOAD_FAST` :2393, `STORE_FAST` :2453,
  `LOAD_DEREF`/`STORE_DEREF` (cells via side_effects) :2441/:2506,
  `LOAD_GLOBAL` :2611, `STORE_GLOBAL` :2627, `DELETE_GLOBAL` :2640 (new 11-18, #197056; inlined arm :6719), `CALL_FUNCTION` :3405, `CALL`
  (3.11+) :4942 via `_call` :4881, `CALL_FUNCTION_EX` :3414, `CALL_KW` :5188,
  `LOAD_ATTR`/`_load_attr` :3541/:3394, `STORE_ATTR` :3554, `LOAD_METHOD` :3495 `[11-12, #202155: below 3.13 it pushes
  NULL + obj BEFORE `_load_attr`, so a nested break inside an inlined getter resumes with the NULL already on the stack;
  3.13+ keeps callable-then-NULL]`,
  `COMPARE_OP` :3383, `FOR_ITER` :2914, `BINARY_OP` :4857, binary/unary
  `stack_op` table :4805-4843 (factory at :566), `RAISE_VARARGS` :3089,
  `exception_handler` :3169, `DELETE_FAST` :2473, `LOAD_FAST_CHECK` :5102,
  `IMPORT_NAME` :2800 (module-type check :2829-2837), `import_source` :2718,
  `_raise_unbound_local_error` :2464.
  **NEW 2026-10-13:** `BUILD_STRING` (:4540) passes the tx as the first argument to
  `StringFormatVariable.create` (:4568-4570). #198590 added that argument so a format
  error during constant folding is re-raised as an observed exception carrying the
  original type and args, not an `InternalTorchDynamoError`. `_call` now reads
  `self.kw_names.as_python_constant()` instead of `.value` (:4899, #193679).
- **`has_live_graph_intermediate` (:1700) - NEW 2026-09-26 (#185829), and the only
  caller is outside this file.** Returns whether a differentiable intermediate must
  cross this graph break, and `torch/_dynamo/variables/torch.py:3642` uses it to decide
  `skip_frame` for `torch.autograd.grad` when `config.trace_autograd_ops` is False
  (AOTAutograd does not preserve edges between differentiably related outputs of a
  compiled prefix, so a false negative here **silently changes gradients**). It walks
  the whole tx chain (`self` then `.parent`) collecting `stack`, `symbolic_cellvars`,
  `exn_vt_stack` (plus `_current_exception`), `active_generic_context_managers`,
  each `block_stack` entry's `with_context`, and the `livevars_analysis`-live subset
  of `symbolic_locals`; then, from `output.side_effects`, every non-`AttributeMutationNew`
  variable that `is_modified`, plus `backward_state`, `tensor_hooks` and
  `save_for_backward`; then it re-enters any `LocalGeneratorObjectVariable`'s
  `inline_tracer`, because that VT is deliberately excluded from generic
  `VariableTracker.visit` traversal. Verdict via
  `variables/tensor.py:_contains_graph_intermediate` (imported :236, called :1794).
  **FOOTGUN, stated by the code itself (`Note [Liveness scan for eager autograd graph
  breaks]`, :1703-1711): the root set is an ENUMERATION, and "new persistent
  VariableTracker storage must extend this list."** A storage class added without
  updating it produces a false negative, and the failure mode is wrong gradients with
  no error - an enumerated gate decays silently by omission. Two
  quieter subtleties worth keeping: it substitutes `instructions[0]` when
  `current_instruction` is not in `instructions` (pre-3.11 local generators still point
  at a synthetic initial NOP, :1732-1735; `[10-31]` the comment survived #199417's 3.10 removal, so the
  fallback may now be dead, UNVERIFIED), and it maps a `.`-prefixed implicit name to
  `implicit<name>` before looking it up in `symbolic_locals` (:1739).

- **[10-31] Compiler-owned VTs and the builder contract (#199827-#200474, verified at `f54ebe9c578`).**
  The interpreter's own operator VTs are made with `SourcelessBuilder.create_internal_builtin`: the
  `compare_op_handlers` table, `handle_contains`, `handle_not` (:270-277), the `stack_op` factory (:568) and
  exception-match types (:3154). User `allow_in_graph`/`disallow_in_graph` overrides therefore cannot
  reclassify Dynamo's internal comparisons. Compiler-generated wrappers use `VariableBuilder.create_internal_*`
  (e.g. the `warnings.warn` wrapper, :3865). `push` attaches source locations by REBINDING
  (`val = val.with_source_location(...)`, :2350; one site since #204142, which computes the location once per instruction in `_source_location_of`, :2353, cached by instruction id) because the cached constant singletons are copy-on-write
  (#199827, 10-invariants). `IMPORT_NAME` pushes `VariableTracker.build` (:2860; see the import notes below).
  #199417 (`4ac31c1d166`) removed the 3.10 opcode handlers (`SETUP_LOOP`, `SETUP_EXCEPT`, `POP_BLOCK`,
  `SETUP_WITH`, `SETUP_FINALLY`, `JUMP_IF_NOT_EXC_MATCH`, `CALL_FUNCTION_KW`, `CALL_METHOD`, `BUILD_*_UNPACK`)
  and the version split of `update_block_stack`.

## Data flow (neighboring subsystems)

- variables (`variables/`): every value on `stack`/`symbolic_locals` is a
  `VariableTracker`; created via `VariableTracker.build(self, value, source)`
  (e.g. :2602 for `LOAD_GLOBAL` with a `GlobalSource`, :2883 for a builtin in
  `load_builtin_from_argval` with a `DictGetItemSource`) which dispatches to `VariableBuilder`/`SourcelessBuilder`.
  Root-frame inputs wrapped as `LazyVariableTracker` with `LocalSource`
  (:5882-5884). Opcode handlers call `vt.call_function/call_method/
  tp_getattro_impl` and push results.
- output-graph (`output_graph.py`): `self.output` is the single `OutputGraph`
  shared across the root tx and all inlining txes (`output=parent.output`,
  :6529). Interpreter appends FX nodes through `self.output.create_proxy(...)`
  (:936, :962, :972) and `wrap_fx_proxy` (:966). Graph finalization/backend
  handoff is `self.output.compile_subgraph(self, reason=..., stack_pops=...)`,
  called from exactly FOUR sites: `generic_jump` (:863), `handle_graph_break`
  (:1266), `step_graph_break` (:2075), `_return` (:6068). `count_calls` gates
  the empty-graph skip (:6049). `output.should_exit` after a subgraph compile is
  what stops `step` (:1934).
- bytecode (`bytecode_transformation.py` / `bytecode_analysis.py` /
  `codegen.py`): inlining txes build their instruction list via
  `cleaned_instructions` + `propagate_line_nums` + `get_indexof`, cached in
  `tracing_context.inlined_code_cache` (:6507-6522). `livevars_analysis`
  (:1689, :3717, :5865) prunes dead locals for resume args. Resume/output
  bytecode is emitted with `PyCodegen` and `create_instruction`/`create_*`
  helpers, then `self.output.add_output_instructions(...)`. `maybe_has_backedge`
  (:1604) scans instructions for loop backedges to force a frame skip on loop
  graph breaks.
- side-effects (`side_effects.py`): cell reads/writes go through
  `output.side_effects.load_cell/store_cell` (:2447, :2537; cell delete emits a
  `DeletedVariable` store at :3577); globals via `track_global_existing`/
  `store_global` (:2623, :2638; `DELETE_GLOBAL` stores a `DeletedVariable` through `store_global` at :2644, see side-effects.md); list/set/dict mutations via
  `side_effects.mutation(...)` (:4339) and `call_method`. Cells created at frame
  entry via `side_effects.track_cell_new/track_cell_existing` (:5930-5933,
  :5951; also :5074 for a cell created mid-trace). `inconsistent_side_effects`
  flag (:1578, set by `mark_inconsistent_side_effects` :1596-1602) marks
  history-divergent state.
- graph-breaks (`exc.py` / `resume_execution.py` / `graph_break_hints.py`):
  graph break = `unimplemented(...)` raising `Unsupported`. Two restart paths:
  (1) `break_graph_if_unsupported`/step catch -> `fail_and_restart_analysis`
  raises `SpeculationRestartAnalysis`; on the re-run, the failed
  `SpeculationEntry` short-circuits and compiles the partial graph at that point
  (see the design NOTE :651-678). (2) `generic_jump` compiles in place without
  restart because a jump can't arbitrarily mutate Python state (stated inside
  that NOTE, :666-668). Resume functions are continuation code objects installed
  as globals (:3706-3709).
  **FOOTGUN IN THE NOTE ITSELF, pre-existing and still there: it opens "There are
  4 possible graph break cases" and then lists cases numbered 1, 2 and 4 - case 3
  is absent (:652-655).** Do not read that enumeration as exhaustive or as
  matching any numbering elsewhere; it is three cases with a stale count and a
  gap in the labels.

## Invariants / footguns

- **NEW 2026-09-28 (#198380): `DELETE_FAST` LEAVES A TOMBSTONE ON 3.12+ AND DELETES
  ON OLDER - AND BOTH ARMS NOW RAISE `UnboundLocalError` INSTEAD OF GRAPH-BREAKING.**
  `DELETE_FAST` (:2473) first raises an *observed* `UnboundLocalError` via
  `_raise_unbound_local_error` (:2464 -> `raise_observed_exception`) when the name is
  absent or already a `NullVariable`; then, **only on `sys.version_info >= (3, 12)`**,
  it stores `NullVariable()` rather than `del`-ing `symbolic_locals[name]`. Below 3.12
  it still deletes. `LOAD_FAST_CHECK` (:5102) correspondingly raises the same observed
  exception where it used to `unimplemented("LOAD_FAST_CHECK on uninitialized
  variable")`. **Why it matters beyond CPython parity:** CPython emits an implicit
  `DELETE_FAST` at the end of an `except X as e:` block, so before this change a later
  read of `e` GRAPH-BROKE instead of raising - the user's own `except UnboundLocalError`
  never fired, which is a behavioral divergence wearing a performance symptom. **Two
  live footguns.** (a) The tombstone is **version-gated**, so the shape of
  `symbolic_locals` after a delete differs between 3.11 and 3.12+; any code that tests
  `name in tx.symbolic_locals` must also test `istype(..., NullVariable)` to be correct
  on both. (b) The message is hardcoded to CPython's 3.11+ wording ("cannot access local
  variable '<n>' where it is not associated with a value"), not derived from the
  interpreter. In 10-invariants (Bytecode / versions).
- **NEW 2026-09-28: `preserve_skip_frame_after_inline` MAKES A WHOLE-FRAME SKIP SURVIVE
  RETURNING FROM AN INLINED FRAME, AND IT TRAVELS WITH `apply_to_code`.** Historically
  `inline_call_` unconditionally cleared `e.skip_frame = False` on any `Unsupported` /
  `UserError` escaping an inlined frame, on the reasoning that the skip referred to the
  *inlined* frame, not the parent (:6440-6446). That is now conditional: the clear (and a
  reset of `e.apply_to_code = True`) happens **only if
  `not e.preserve_skip_frame_after_inline`**. The flag is an `unimplemented` keyword
  defined at `torch/_dynamo/exc.py:799` (stored `torch/_dynamo/exc.py:336`, defaulted
  `False` at `torch/_dynamo/exc.py:408`). `break_graph_if_unsupported`'s
  `GenericContextWrappingVariable` arm forwards it (:1199-1218): it computes
  `excp.skip_frame and excp.preserve_skip_frame_after_inline` and passes that as BOTH
  `skip_frame` and `preserve_skip_frame_after_inline` on the replacement graph break,
  while setting `apply_to_code=(excp.apply_to_code if preserve_skip_frame else True)` -
  the in-tree comment states the rule: **"only a preserved whole-frame skip may remain
  invocation-scoped; replacement graph breaks are cached."** The sole producer today is
  the `torch.autograd.grad` / `trace_autograd_ops=False` path
  (`torch/_dynamo/variables/torch.py:3657-3659`), which sets `skip_frame=skip_frame`,
  `preserve_skip_frame_after_inline=skip_frame` and `apply_to_code=not skip_frame` together.
  **FOOTGUN: `skip_frame` and `apply_to_code` are now COUPLED and must be reasoned about
  as a pair** - `apply_to_code=False` means the skip is per-invocation (not cached on the
  code object), which is exactly what a liveness-dependent decision needs, because the
  same code object may or may not have a live intermediate on the next call. A future
  `skip_frame=True` producer that forgets `apply_to_code=False` would cache a
  call-site-dependent decision onto the code object. Note also that the old defensive
  `getattr(excp, "skip_frame", False)` is now a plain `excp.skip_frame` (:1220), i.e. the
  attribute is guaranteed present on these exception types.
- **NEW 2026-09-28 (#197745): the `IMPORT_NAME` module-type check MOVED EARLIER, and the
  reason is that `import_source` BINDS INTO TRACED GLOBALS.** The
  `isinstance(value, types.ModuleType)` test used to run at the *end* of `IMPORT_NAME`,
  after `import_source` had already minted an alias and written it into `f_globals`
  (`f_globals[alias] = value`, :2752). A non-module `sys.modules` entry therefore got
  bound into the traced globals **before** the "Bad import result" graph break fired. The
  check now runs before the `import_source` call (:2829-2837), and the final push is
  unconditional (:2860). The in-tree comment records the exemption: **the replay arm
  needs no check, because its values are the `DummyModule`s `add_local_mod` admitted.**
  **[10-31] #199831 (`a7ef11085fb`):** that push is now `VariableTracker.build(self, value, source)` for
  both arms (was a raw `PythonModuleVariable`), so a real imported module gets the builder's module guards
  and side-effect registration (attribute mutations replay on cache hits). `DummyModule` keeps its unguarded
  arm inside the builder (`variables/builder.py:2324`). `import_source(module_name, module)` (:2718) now takes the
  actual import result: the memo is reused only if `f_globals[memo.global_name] is module` (:2723-2725); a
  replacement module whose cached helper or alias binding disagrees gets an identity-scoped global via
  `install_global_by_id` (:2739-2743); and the memo is written only when the value is the cached helper result
  (:2755-2756). Before, a traced import that returned a replacement module redirected reconstruction and mutations
  to the OLD module. Not added: a live `sys.modules` guard on otherwise valid cache hits.
  General shape: a validation placed after a side-effecting binder is not a validation.
- **NEW 2026-09-28 (#197746): `import_source` no longer uses `@cache_method`; it uses an
  explicit per-translator dict keyed by `module_name` ALONE.** `self._import_source_memo`
  (declared :5663 in `__init__`) is read at the top of `import_source` (:2723-2725)
  and written **only past the alias check** (:2756, i.e. after `f_globals[alias] = value`
  at :2752). The in-tree comment states the
  motivation precisely and it is a reusable rule: `@cache_method` keys on the **whole
  argument tuple**, so **a later added argument would silently SPLIT the memo** rather
  than error - a caching bug that presents as a perf regression, never as a failure.
  Lifetime is unchanged (per-translator, as the decorator was).
- **NEW 2026-09-28 (#197187): `_maybe_emit_sync_dealloc` now asks the accelerator
  REGISTRY instead of matching a hardcoded device-type list.** The guard was
  `device.type not in ("cuda", "mtia", "xpu")`; it is now
  `acc = torch.accelerator.current_accelerator()` and a bail-out unless
  `device.type == acc.type` (:2486-2492). Behavioral consequence worth stating: the
  emit is now **gated on the process's CURRENT accelerator**, so a CUDA tensor in a
  process whose current accelerator is something else no longer emits the sync, and a
  newly registered accelerator gets the behavior with no edit here. General rule:
  replacing an enumeration with a
  registry query changes *which* things match, not just *how many*.
- **NEW 2026-09-28 (#198410, the second half of the 09-26 descriptor headline): the
  `_load_attr` constant fallback now RE-RAISES for a class attribute with a Python
  `__get__`.** The `except Unsupported` fallback used to constant-fold any
  `obj.is_python_constant()` attribute by calling `getattr(obj.as_python_constant(), attr)`
  at trace time. It now re-raises when `obj` is a `UserDefinedClassVariable` and
  `obj.getattr_needs_tracing(tx, attr)` (`:3532-3534`; `variables/user_defined.py:704`) is true: the MRO attribute's
  `__get__` is a `types.FunctionType`, OR `pending_setattr_owner` finds a setattr still pending in this frame
  `[11-12: the inline `getattr_static` test moved into that helper, and the pending-setattr arm is new]`. The fold itself
  now runs after the `try` (`:3535-3540`), shared with the #203206 up-front path. **Because an eager `getattr` would RUN the
  user-defined `__get__` at trace time and bake its result into the graph** - and the
  `EQUALS_MATCH` guard it then installed re-ran `__get__` on every evaluation. Full
  account (including the 140-tests-fixed / 3-graph-breaks-added price) in 10-invariants
  (Guards).
- **NEW 2026-11-07 (#203206, `9196ce5f943`): the constant fallback can now be chosen UP FRONT.**
  `_load_attr` (`symbolic_convert.py:3524`) and `GetAttrBuiltinVariable.call_function`
  (`variables/builtin.py:3776`, with `check_unspec_or_constant_args`) first ask
  `_is_skipped_constant_property` (`variables/object_protocol.py:2358`). It is true only for an exact
  `ConstantVariable` with no pending attr mutation and no `tp_getset` member, whose MRO attribute is an exact
  `property` with a non-`FunctionType` `fget` that builds to `SkipFunctionVariable`. In that case
  `generic_getattr` is skipped and `getattr(const, attr)` is folded. Before, the opaque C getter
  was tried first and failed (GB0443 warning, #202528), and the `except Unsupported` path folded it anyway.
  Python getters are excluded because they may have specialized handlers.

- Restart-not-checkpoint model: there is no graphstate save/restore; on a
  breakable op Dynamo restarts tracing from the top and uses `SpeculationLog` to
  reproduce the exact break point (:358-373). Because entries are position-keyed,
  any nondeterminism across runs triggers `SpeculationLogDivergence` (:410). If
  you intentionally change the trace path on restart you must `clear()` the log
  (:382), never for graph breaks (infinite loop otherwise).
- One `OutputGraph` per compiled frame, shared by all inlining txes; inlining
  mutates the shared output and relies on RestartAnalysis to roll back on failure
  (`output.cleanup()` runs only for the root, :2336-2337). **`inline_call_`'s
  `finally` and its success path propagate DIFFERENT things, and the asymmetry is
  load-bearing:** the `finally` (:6450-6455) always hands the inlined tx's
  `error_on_graph_break` back to the parent and clears
  `parent.is_child_tracer_active` - *including when inlining FAILED* - while
  same-namespace `symbolic_globals` and `inconsistent_side_effects` are merged
  only on the success path (:6464-6468). So a failed inline still moves the
  parent's `error_on_graph_break`.
- Inlining is all-or-nothing by default: `InliningInstructionTranslator.
  should_compile_partial_graph` returns False unless
  `config.nested_graph_breaks` (:6589-6598); otherwise a graph break inside an
  inlined call raises `SpeculationRestartAnalysis` and the whole call is retried
  and skipped. `create_call_resume_at` in an inlining tx errors without
  nested_graph_breaks (:6600-6612). **`config.nested_graph_breaks` is a plain
  module-level `bool` defaulting to `False`** (`torch/_dynamo/config.py:585`) -
  not a `Config()`, so there is NO env var
  for it and code is the only way to set it.
- **AN INLINE TRANSLATOR MODELS A USER PYTHON BYTECODE FRAME, NOT EVERY HOST-PYTHON
  HELPER FRAME USED BY DYNAMO'S INTERPRETER.** `unpack_iterable` takes a direct
  VariableTracker fast path or runs the host-Python `lazily_unpack` generator;
  the latter directly calls `generic_getiter` and `pyiter_next`
  (`torch/_dynamo/utils.py:1406-1452`). Those protocol helpers directly dispatch
  to `obj.tp_iter_impl(tx)` and `obj.tp_iternext_impl(tx)`
  (`torch/_dynamo/variables/object_protocol.py:1049-1065`,
  `torch/_dynamo/variables/object_protocol.py:1164-1201`), so neither the unpack
  loop nor a modeled builtin iterator's `tp_iternext_impl` has its own tx. User
  code reached from that host path IS still traced: a user-defined `__iter__` or
  `__next__` is looked up and called through a bound function VT
  (`torch/_dynamo/variables/user_defined.py:2695-2727`,
  `torch/_dynamo/variables/user_defined.py:2814-2900`,
  `torch/_dynamo/variables/user_defined.py:4346-4395`; **since #193679, 2026-10-13
  note:** `tp_iternext_impl` / `tp_iter_impl` first check `inherits_base_slot`
  (`torch/_dynamo/variables/user_defined.py:2697`,
  `torch/_dynamo/variables/user_defined.py:2704`). When a subclass of a builtin such as
  `list` inherits the slot unchanged, they delegate to the builtin base VT's modeled impl
  via `super()`, which is host Python with no user bytecode and no tx frame), and
  `BaseUserFunctionVariable.call_function` routes it to
  `inline_user_function_return` (`torch/_dynamo/variables/functions.py:592-610`),
  which builds and runs an `InliningInstructionTranslator` (:1837-1856,
  :6180-6199). The crucial topology is that this child stores the `tx` passed
  through those helpers as its direct `parent` (:6411-6420, :6528-6554); the
  intervening host-Python unpack/iterator frames do not appear in the tx chain.
  `create_call_resume_at` can synthesize continuations only by walking that
  `.parent` chain (:3869-3921). **Derived consequence:** if a modeled builtin
  iterator consumes or mutates state before calling user code, a nested graph
  break in that user code can resume the user frame and surrounding bytecode,
  but cannot resume the remainder of the host-side iterator algorithm. Such a
  fast path must make that state transition resumable explicitly or suppress
  nested graph breaks across the non-resumable region. `MapVariable` illustrates
  the shape: its host `tp_iternext_impl` pulls every child item before invoking
  the callback (`torch/_dynamo/variables/iter.py:821-856`).
  **Placement corollary: suppress at the OUTERMOST host algorithm whose state is
  absent from the tx chain, not automatically at a leaf protocol dispatcher.**
  `unpack_iterable` is a valid atomic boundary for its own eager materialization,
  but protects only operations dynamically inside that call. `pyiter_next` is not
  a complete iterator boundary: explicit `next()` dispatches through
  `arg.next_variable(tx)` (`torch/_dynamo/variables/builtin.py:3077-3099`) and
  `FOR_ITER` does the same (:2914-2924), while `MapVariable` and `FilterVariable`
  invoke their user callback/predicate only AFTER their CHILD `pyiter_next`
  returns (an outer `pyiter_next(map_or_filter)` encloses this, but explicit
  `next(map_or_filter)` does not)
  (`torch/_dynamo/variables/iter.py:821-856`,
  `torch/_dynamo/variables/iter.py:912-927`). Conversely, `groupby` invokes its
  key callback after `unpack_iterable` has returned
  (`torch/_dynamo/variables/iter.py:225-256`). Therefore neither helper is a
  general replacement for an atomic scope around a modeled iterator step or
  constructor.
  **LANDED 2026-10-15 (#199218, `3a8fc417cbd`):** the suppression this corollary
  calls for is now in main, as `@config.patch(nested_graph_breaks=False)` on `ItertoolsVariable.call_function`
  (`torch/_dynamo/variables/iter.py:125`). It also covers `tp_iternext_impl` of `ChainVariable`/`CountIteratorVariable`/
  `ZipVariable`/`ZipLongestVariable`/`MapVariable`/`FilterVariable` (`torch/_dynamo/variables/iter.py:361`, `:531`,
  `:636`, `:730`, `:843`, `:934`), `generic_getiter` (`torch/_dynamo/variables/object_protocol.py:1163`), and each
  `pyiter_next` step inside `lazily_unpack` (`torch/_dynamo/utils.py:1442`; the item is computed inside the patch
  and yielded outside it, so the patch never leaks to the consumer). Directly traced user `__iter__`/`__next__`
  keep NGB. `itertools.groupby` now re-raises `TorchDynamoException` instead of reclassifying graph breaks.
- `break_graph_if_unsupported` only works for opcodes with 0/1 outputs, and if
  the op causes a function call nothing may happen to its result (:1154-1158).
- `dispatch_table` is a per-subclass list built at class-creation time by the
  metaclass (:1334); adding an opcode handler means adding a method named exactly
  after the opname. Unknown opcodes -> `_missing` graph break (:1337).
- **`error_on_graph_break` IS NOT THREAD-LOCAL, AND THE IN-TREE COMMENT SAYING IT
  IS, IS WRONG** (verified 2026-09-18). `step` re-reads it every instruction
  via `_get_error_on_graph_break()` (:1887), which returns the **plain
  module-level global** `_error_on_graph_break` (`torch/_dynamo/utils.py:6249`,
  read by `_get_error_on_graph_break` at `torch/_dynamo/utils.py:6252`, written by
  `_set_error_on_graph_break` at `torch/_dynamo/utils.py:6256`). The `tls`
  object in this file (`threading.local()`, :266) carries **exactly one**
  attribute, `current_tx` (:5754, :5758-5766), and has never carried
  `error_on_graph_break`. The comment at :5699-5704 nonetheless names
  `tls.error_on_graph_break` three times, once as "the global tls.error_on_graph_break".
  A code comment is not a citation. The comment's substantive warning still holds
  and is worth keeping: the tx MIRRORS the global because cleanup may
  legitimately change it, which assumes you cannot both trace a change to the
  flag and graph break on the same instruction. Only the leaf tracer's
  `error_on_graph_break` is authoritative (:4182). Save/restore pairs live in
  `torch/_dynamo/eval_frame.py:1336` / `torch/_dynamo/eval_frame.py:1401`,
  `torch/_dynamo/decorators.py:1769` / `torch/_dynamo/decorators.py:1781` and
  `torch/_dynamo/variables/ctx_manager.py:1810`.
  **OPEN, and newly topical: because the storage is a process global rather than
  a thread-local, two threads entering `fullgraph`/`error_on_graph_break` scopes
  concurrently would clobber each other's save/restore.** That is the same shape
  as the `isolate_recompiles` and `skip_guard_eval_unsafe` cross-thread stance
  leaks measured on 2026-09-17 (see
  10-invariants.md, Cross-cutting). UNVERIFIED as a reachable bug.
- **Empty-graph return raises `SkipFrame` (falls back to eager) under EIGHT
  conditions (:6047-6060)**: `not config.allow_empty_graphs` **AND** `count_calls() == 0` **AND** not
  `inconsistent_side_effects` **AND** not `symbolic_locals_contain_module_class()`
  **AND** not `export` **AND** not `one_graph` **AND** not `error_on_graph_break`
  **AND** not `is_tracing_resume_prologue`. **`config.allow_empty_graphs` is the
  newly important one**: a plain module-level `bool = False`
  (`torch/_dynamo/config.py:624`) whose whole purpose is to turn this skip off,
  and the precompile work depends on it. bobrenjc93's #197275, "compile package frames
  with `allow_empty_graphs`", LANDED as #197977 (`82b29a21c40`). The package converter patches
  `allow_empty_graphs=True` (`torch/_dynamo/precompile_package.py:244`). A frame that would be
  skipped in a normal compile is captured under that flag.
  Graph break in a for/while loop -> frame skip (`raise_loop_graph_break` :5585,
  via `maybe_has_backedge` :1604). `[11-12, #202153: a nested checkpoint fallback whose PARENT has a backedge now raises
  the loop break too (:1988-1990), so the break propagates to a caller outside the loop instead of retaining a resume
  frame per iteration; `raise_loop_graph_break` accepts `StepUnsupported` and chains its message.]`
- Resume-prologue tracing (`is_tracing_resume_prologue`, set from the
  `IS_TRACING_RESUME_PROLOGUE_VARNAME` local in STORE_FAST :2462, initialized
  :5708) forbids graph breaks; any error there becomes
  `ResumePrologueTracingError` (:2276). It is also a term in BOTH
  `should_compile_partial_graph` (:4183) and the `SkipFrame` gate (:6055).
- 3.11+ has no real block stack; `block_stack` is reconstructed from exception
  table entries and only tracks with-blocks not nested in try. **The reconstruction
  was version-gated into two definitions of the same method** until #199417 (`4ac31c1d166`) removed 3.10:
  there is now ONE `update_block_stack` (:2005).
  It interacts subtly with `should_compile_partial_graph`'s exn_tab
  check (:4172-4177). `[11-12, #204236: the "uncovered but still inside the block" opcodes are now the shared
  `UNCOVERED_IN_BLOCK_OPNAMES` (`bytecode_transformation.py:920`, used at :2038), and on 3.13+
  `restore_conditional_jump_exception_entries` (`bytecode_transformation.py:933`) first gives an uncovered
  comprehension-filter `POP_JUMP_IF_*` a one-instruction entry when its covered neighbours agree, so a filter
  inside a `with` no longer reads as leaving the block.]`
- Line-number correctness for output/resume code: for inlined frames, positions
  are copied from `output.root_tx.current_instruction`, not the child inst
  (:893, :1280), because output code always belongs to the root.
- **On 3.14, `SET_FUNCTION_ATTRIBUTE` evaluates a nested function's annotations EAGERLY, defeating PEP 649.**
  (NEW 2026-10-24, code read at `39d5b15fac6`.) For flag `0x10` the handler calls the `__annotate__` VT with
  `Format.VALUE` (`1`) at `def` time and stores the result in `fn.annotations` (`symbolic_convert.py:5221-5224`).
  `[11-12: since #202279 the handler ALSO keeps the `__annotate__` VT in `fn.annotate` (:5221), so the function object can
  hand it back, but the eager evaluation is unchanged.]`
  CPython would not evaluate anything until someone reads `__annotations__`. So whatever the annotation
  expression builds is traced and wrapped while the function is being created. A subscripted generic such as
  `-> LazyAwaitable[Dict[str, Tensor]]` produces a `typing._GenericAlias` that `SourcelessBuilder` cannot wrap
  (GB0116), and the enclosing frame graph-breaks or fails under `fullgraph`. A forward reference to a name that does
  not exist yet should, by the same mechanism, raise where eager does not (UNVERIFIED: not run). The
  code's own comment points at `Format.VALUE_WITH_FAKE_GLOBALS`. The real fix is to store the annotate
  function lazily and evaluate it only on an `__annotations__` read.

## Open questions

- Exact stack-shuffling contract of nested-graph-break resume codegen
  (`create_call_resume_at` / `codegen_call_resume` / `step_graph_break`
  :2056-2258, :3869-4169) - the frame-values-list layout is only documented
  inline; not independently verified against `resume_execution.py`.
- **Whether the process-global storage of `error_on_graph_break`
  (`torch/_dynamo/utils.py:6249`) is reachable as a cross-thread bug**, given the
  save/restore pairs in `eval_frame.py`, `decorators.py` and `ctx_manager.py`.
  See the footgun above.
- `_maybe_emit_sync_dealloc` stream/event bookkeeping (:2486) ties into
  `variables/streams.py`; interaction not studied. **Narrowed 2026-09-28**: the device
  gate is now an accelerator-registry query (see the footgun above), so the open part is
  the `get_current_stream` / `new_event` protocol, not which devices qualify.
- RESOLVED 2026-09-18 (was: "faithful generator behavior vs eager list
  materialization - two divergent code paths in `inline_call_`").
  **`config.enable_faithful_generator_behavior` is a DEPRECATED NO-OP** and has
  been since #189894 (`7ab595b190f`, 2026-07-15). Lazy generator
  tracing is now the only behaviour; the eager-exhaustion path was deleted, and
  with it the `is_generator_from_ctx_manager` flag, which existed only to keep
  `@contextlib.contextmanager` tracing working when faithful behaviour was off.
  The config survives as `Config(default=True, deprecated=True,
  deprecation_message="does not do anything, generators are always traced
  lazily")` at `torch/_dynamo/config.py:569-573` so user code setting it does not
  error. **There are no longer two divergent code paths here.**
