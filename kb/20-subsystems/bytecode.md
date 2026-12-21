# Bytecode subsystem

> Reading, analyzing, generating, and transforming CPython bytecode. This is the
> layer that lets Dynamo (a) parse a frame's `co_code` into an editable IR,
> (b) analyze stack depth / liveness, (c) emit new bytecode that calls the
> compiled graph + replays side effects, and (d) build resume/continuation
> functions after graph breaks. Heavily CPython-version-sensitive (3.9-3.14+).
> All paths below are under `torch/_dynamo/` unless noted.

## Purpose

- Convert `types.CodeType` -> mutable `Instruction` list -> back to `CodeType`,
  round-tripping jumps, exception tables, line tables, and EXTENDED_ARG.
- Provide `PyCodegen`: the single API every VariableTracker/Source/SideEffect
  uses to emit bytecode (`reconstruct`).
- Build the transformed frame that Dynamo installs (calls `__compiled_fn`,
  restores stack/locals, jumps to a resume fn on graph break).
- Hide per-version opcode differences behind helper factories so the rest of
  Dynamo is (mostly) version-agnostic.

## Key classes / functions

### bytecode_transformation.py (IR + read/assemble)
- `Instruction` dataclass (`bytecode_transformation.py:70`) - mutable
  `dis.Instruction`; identity semantics: `__hash__`/`__eq__` use `id()`
  (`:88`). Extra fields `target` (jump target ptr), `exn_tab_entry`, `positions`.
- `InstructionExnTabEntry` (`:42`) - pointer form of one exception-table row
  (start/end/target are `Instruction` refs).
- `convert_instruction` (`:102`,`:116`,`:130`) - `dis.Instruction` ->
  `Instruction`, version-split for line-number field / positions.
- `create_instruction` (`:166`) - factory; at most one of arg/argval/target
  (op-bit insts LOAD_GLOBAL/LOAD_ATTR/LOAD_SUPER_ATTR excepted).
- Version-aware emit helpers: `create_call_function` (`:377`),
  `create_call_function_ex` (`:432`), `create_call_method` (`:466`),
  `create_load_method` (`:477`), `add_push_null` (`:277`),
  `create_rot_n` (`:254`), `create_swap` (`:489`), `create_jump_absolute`
  (`:209`), `create_binary_subscr` (`:652`), `get_call_callable_depth` (`:535`).
- `cleaned_instructions` (`:1905`) + `_cached_cleaned_instructions` (`:1951`,
  lru_cached) - the "read" path: disassemble, virtualize jumps/exn table, strip
  EXTENDED_ARG, apply version-specific normalization passes. `_clone_instructions`
  (`:1913`) deep-copies remapping target/exn refs (cache returns clones).
- `transform_code_object` (`:1830`) - top-level: read -> run caller's
  `transformations(instructions, code_options)` -> `clean_and_assemble_instructions`.
- `clean_and_assemble_instructions` (`:1854`) - the "assemble" path:
  `fix_vars` -> loop(`update_offsets`/`devirtualize_jumps`/`fix_extended_args`)
  to fixed point -> `assemble` -> recompute `co_stacksize`/`co_linetable`/
  `co_exceptiontable` -> `types.CodeType(...)`.
- `assemble` (`:888`) - instructions -> (co_code bytes, linetable bytes);
  version-split linetable writer; emits `(0,0)` padding for 3.11+ inline caches.
- `fix_vars` (`:1623`) - argval -> arg index into co_varnames/co_names/
  co_freevars/co_consts; handles op-bit encodings and 3.13 fused load/store.
- `fix_extended_args` (`:1516`) - insert EXTENDED_ARG prefixes; never shrinks
  (returns count added, drives the dirty-loop).
- `instruction_size` (`:1553`) - 2 bytes pre-3.11; 3.11+ adds inline cache
  entries via `torch._C._dynamo.eval_frame.py_opcode_caches`.
- Jump handling: `virtualize_jumps` (`:938`) / `devirtualize_jumps` (`:982`,
  flips fwd<->back direction, recomputes rel/abs arg), `flip_jump_direction`
  (`:952`).
- **[11-19] Python floor is 3.11 (#199417, relanded 10-27; `requires-python >=3.11` #202271).** `torch/csrc/dynamo` assumes 3.11+ frame
  structs, so an out-of-tree consumer still on a 3.10 interpreter breaks at build time.
- Exception table (3.11+): `parse_exception_table` (`:848`),
  `assemble_exception_table` (`:870`), `virtualize_exception_table` (`:1047`),
  `compute_exception_table` (`:1098`, flattens Dynamo's nested entries into
  non-overlapping rows), varint codecs (`:798`,`:817`).
- `get_code_keys` (`:1794`, lru_cached) - ordered CodeType ctor args, version-gated
  (co_qualname/co_exceptiontable 3.11+).
- `bytecode_from_template` (`:2035`) - compile a Python template fn to
  version-independent instruction list (used by resume_execution + side effects);
  strips prefix/RETURN, remaps varnames.
- Normalization passes (version-gated, run in `_cached_cleaned_instructions`):
  `remove_load_call_method` (<3.11, `:1318`), `explicit_super` (<3.12, `:1475`),
  `remove_jump_if_none` (3.11+, `:1332`), `remove_binary_store_slice` (3.12+,
  `:1363`), `remove_load_attr_method_variant` (3.12+, `:1386`; landed #189598 after a
  revert/reland - rewrites method-variant LOAD_ATTR (arg%2==1) into plain
  LOAD_ATTR + PUSH_NULL (+ SWAP 2 on 3.12) so LOAD_ATTR is always 1-output),
  `remove_fused_load_store` (3.13+, `:1415`).
- `overwrite_instruction` (`:1295`) - replace 1 inst with N in place, preserving
  jump targets / exn entry / positions (keeps `old_inst` object identity).
- `unique_id_unbound_in` (`:1993`, new in #196822) - like `unique_id` but skips
  names already bound in a given scope dict (module globals / guard scope), so a
  load-only process (precompile/aot_compile) re-minting names from counter 0 does
  not collide with installed globals. Used by `output_graph.py:3644` and
  `comprehension_graph_break.py:537`.

### bytecode_analysis.py (analyze)
- `stacksize_analysis` (`:249`) - worklist fixed-point over StackSize(low,high);
  returns high-water mark used for `co_stacksize`. Accounts for exn-table jump
  depth (`:277`). Raises if no fixed point / negative low.
- `livevars_analysis` (`:178`) - must/may reads-writes walk; used to compute
  which locals a resume function must receive. **[11-16, #204639 `c42d80bfbdb`]** It is
  no longer recursive: `walk` is a generator that yields each exception-table / jump
  target, and a driver loop keeps an explicit stack (`:198` at HEAD), visiting in the
  same order. Rule: any per-instruction-link walk over a whole frame must not recurse.
  ~400 sequential `with` blocks exceeded the default recursion limit on 3.12/3.14.
- `remove_dead_code` (`:69`) - reachability DCE, fixes exn-entry start/end to
  live instrs (3.11+).
- `get_indexof` (`:53`) - inst-object -> index; asserts no duplicate object
  (identity invariant enforcement).
- `propagate_line_nums` (`:138`) / `remove_extra_line_nums` (`:153`),
  `TERMINAL_OPCODES`/`JUMP_OPCODES` sets (`:28`,`:45`, version-gated).

### codegen.py (generate)
- `PyCodegen` (`:94`) - stateful bytecode emitter bound to a tx
  (`InstructionTranslatorBase`). Holds `_output` insts, `graph_outputs`,
  `tempvars` (CSE cache), `uses` counter, `top_of_stack`.
- `PyCodegen.__call__(value, allow_cache=True)` (`:194`) - core dispatch: emit
  code so TOS == value. Source values -> `source.reconstruct`; tensors/symnodes
  -> load from graph-output tuple; constants -> LOAD_CONST; else
  `value.reconstruct(self)`. Prefers codegen-from-source for aliasing (`:299`).
  Unrealized `ComputedLazyConstantVariable`s are re-computed from their operands
  at runtime via `reconstruct` instead of burned in as LOAD_CONST (`:329-335`,
  #189642) - so the constant's inputs, not its value, flow into the frame.
- `add_graph_output` (`:456`) / `load_graph_output` (`:464`) - graph results are
  returned as a tuple in `graph_output_var`; loaded by integer index (subscr).
- `make_call_generated_code` (`:717`) - emits the pre-graph bytecode: load
  `__compiled_fn`, reconstruct each grapharg (with CSE via `collect_temp_sources`
  `:733`), CALL, store into graph_output_var. With
  `config.record_runtime_overhead`, the "Pregraph bytecode" profiler marker is
  now runtime-gated on `torch.autograd.profiler._is_profiler_enabled` via
  `bytecode_from_template` (`_pregraph_marker_enter/exit_template` `:73`,`:83`;
  emit `:755-802`, `:824-837`; #190623), so unprofiled calls skip it.
- `add_push_null` (`:163`), `load_function_name` (`:598`), `rot_n` (`:621`),
  `make_function_with_closure` (`:666`), `create_call_function_kw` (`:856`) -
  version-aware emit wrappers.

### resume_execution.py (resume / continuation fns)
- **[11-16, #204639]** The resume path's stored instruction copy (`meta.instructions`, `:394` at HEAD) goes through
  `_deepcopy_instructions` (`:65`), not `copy.deepcopy`. It seeds the memo with a shallow copy of every
  instruction first, so `target` / `exn_tab_entry` links resolve without recursion and the result equals a
  deepcopy (3.14 bytecode with ~200 `if`s in a `with` overflowed the plain deepcopy).
- `ContinueExecutionCache` (`:307`) - memoized generator of resume code objects,
  keyed by (code, lineno, offsets, stack/arg shape, ...). `lookup` (`:312`),
  `generate` (`:323`).
- `generate.update` (`:378`) - builds the resume fn: rewrites signature to take
  `__nested_resume_fns`, `__nested_frame_values`, stack values + live locals
  as positional args (`:383-385`), synthesizes a
  prologue that repopulates stack/locals/NULLs/context managers, then
  `JUMP` to the resume offset. Renames to `torch_dynamo_resume_in_*` (`:61`,`:390`).
- `generate_based_on_original_code_object` (`:627`) - resume-into-resume: always
  regenerates from the ORIGINAL code so converging control-flow paths dedup to
  one resume fn (avoids 2^n blowup); remaps offsets/exn-block targets.
- `ReenterWith` (`:128`) - re-establishes an active context manager (`with`/
  try-finally/tf-mode) in the resume prologue via `bytecode_from_template`.
- `ResumeFunctionMetadata` (`:259`) - per-resume metadata (orig instrs,
  block-target remaps; the `boxed_call` flag was removed by #192868).

## Read -> analyze -> transform -> assemble flow

1. Read (`cleaned_instructions` `:1905`): `dis.get_instructions` ->
   `convert_instruction`; 3.11+ populate KW_NAMES argval + virtualize exn table;
   `virtualize_jumps` (targets become `Instruction` ptrs); `strip_extended_args`;
   version normalization passes. Cached (lru) then cloned per call.
2. Analyze: callers use `stacksize_analysis`/`livevars_analysis`/`remove_dead_code`
   as needed. Stack size is (re)computed at assemble time.
3. Transform: caller mutates the instruction list + `code_options` dict in place
   (the `transformations` callback of `transform_code_object`). Jumps/exn entries
   stay valid because they are object pointers, not offsets.
4. Assemble (`clean_and_assemble_instructions` `:1854`): `fix_vars` fills args
   from argvals; dirty-loop of `update_offsets` -> `devirtualize_jumps` ->
   `fix_extended_args` until offsets stabilize (EXTENDED_ARG insertion can shift
   offsets, which changes rel-jump args, which can change sizes again).
   **[11-19, code-read at `08d35fd2ce5`] The loop actually stops when `fix_extended_args` ADDS nothing, not when offsets are
   stable.** Each pass pops the existing prefixes and recreates them with `create_instruction` (`:1394`-`:1412`; `offset`
   defaults to `None`, `:78`), and cleaning had stripped them all (`:1178`). So the final pass leaves every prefix offset-less.
   `compute_exception_table` reads the FRONT prefix's offset via `_get_instruction_front` (`:1000-1006`), so a try range whose
   first instruction has `arg > 0xFF` asserts "exception table entry start instruction has no offset". That happens on 3.12+
   when a name at `co_names` index >= 128 is loaded first. Jumps are unaffected because they
   were devirtualized before the swap.
   `assemble` produces co_code + linetable; recompute co_stacksize and (3.11+)
   co_exceptiontable; build new `CodeType`. `debug_checks` (`:1591`) round-trips
   with `safe=True` to assert byte-identical output.

## codegen + resume functions

- Frame rewrite entry: `convert_frame._compile` runs
  `transform_code_object(code, transform)` (`convert_frame.py:1641`); `transform`
  runs the InstructionTranslator then `OutputGraph.compile_subgraph`.
- `OutputGraph.compile_subgraph` (`output_graph.py:2034`) compiles the FX
  subgraph and emits the transformed frame via TWO PyCodegen passes:
  `pass1` (`output_graph.py:2268`) tracks `uses`; `pass2`
  (`output_graph.py:2290`) re-emits with `tempvars` for the multi-use values
  (CSE); `codegen_suffix` (`output_graph.py:2547`) restores the interpreter stack.
- Output convention: compiled graph returns a tuple; PyCodegen loads each needed
  output by index from `graph_output_var` (`load_graph_output` `:464`). Tensors,
  SymNodes (float forced to tensor `.item()`), numpy arrays, subclasses each get
  special reconstruct paths (`codegen.py:336-420`).
- **A value can reach generated bytecode by MORE THAN ONE reconstruction path, and the paths must agree on
  unwrapping.** #187057 (landed 08-09, `b9ce26335c4`) is the worked example: a *value-opaque* object is a
  `FakeScriptObject` while tracing; the tensor-subclass metadata reconstruction path already unwrapped it,
  but graph-output replay did not - so an object used BOTH as subclass metadata and as a side-effected
  Python value diverged, the subclass seeing the real object and the side effect seeing a
  `FakeScriptObject` with no value. Graph-output codegen now special-cases
  `CustomClassObjectVariable` whose python constant `is_opaque_constant_type`, emitting a call to
  `torch._library.fake_class_registry.maybe_unwrap_fake_script_object` around the loaded output
  (`codegen.py:402-418`); reference-opaque objects and ordinary TorchScript objects are untouched.
  The general rule for this file: **whenever you add a reconstruct path here, ask which OTHER path can
  produce the same value, because a fake/real mismatch between them is silent** - both sides "work", they
  just disagree about identity.
- Graph break: `InstructionTranslator.create_resume` (`symbolic_convert.py:3621`)
  calls `ContinueExecutionCache.lookup` (`symbolic_convert.py:3790`) to build the
  resume code object; `compile_subgraph` emits bytecode to call `__compiled_fn`,
  then call the resume fn with the saved stack+locals. Nested breaks chain resume
  fns (`__nested_resume_fns`/`__nested_frame_values`, `resume_execution.py:517`).
- Resume prologue sets `__is_tracing_resume_prologue=True`
  (`resume_execution.py:433`) so Dynamo won't graph-break inside the prologue when
  it re-traces the resume fn as a fresh frame.
- Resume frame values are ALWAYS passed as plain positional args. The
  `boxed_call` path (#185561: box frame values in a list when the resume region
  can `DELETE_FAST` one, so CPython's arg refs don't keep them alive) was
  reverted by #192868 - so a `del x` after a graph break does NOT free `x` until
  the resume fn returns. (`PyCodegen.clear_tempvars`, added alongside it, was
  removed too.)

## CPython version handling (the dominant concern)

- Line/exception tables: 3.10 uses `linetable_writer` (`:665`); 3.11+ uses
  `linetable_311_writer` (`:724`) + varint-encoded co_exceptiontable (3.11+ only,
  `get_code_keys` `:1820`).
- Jumps: <3.11 has absolute jumps (arg = target//2); 3.11+ has only relative
  jumps that can point fwd or back, so `devirtualize_jumps` may flip direction
  (`:1000`) and asserts no absolute jumps (`:1029`). `create_jump_absolute` emits
  JUMP_FORWARD (3.11+) vs JUMP_ABSOLUTE (`:209`).
- Calls: 3.9/3.10 CALL_FUNCTION; 3.11 PRECALL+CALL; 3.12+ CALL; 3.13 swaps
  NULL/callable order; 3.14 changes CALL_FUNCTION_EX kwargs NULL. Encoded in
  `create_call_function`/`_ex`/`create_call_method` and
  `get_call_callable_depth` (`:535`).
- NULL/PUSH_NULL: 3.11 pushes NULL before callable; 3.13 pushes it after; op-bit
  insts (LOAD_GLOBAL 3.11+, LOAD_ATTR/LOAD_SUPER_ATTR 3.12+) carry a NULL bit
  (`add_push_null` `:277`, `inst_has_op_bits` `:150`).
- Method calls: <3.11 LOAD_METHOD/CALL_METHOD (`remove_load_call_method`
  rewrites for internal use); 3.12+ LOAD_ATTR low bit = method (`create_load_method`
  `:477`).
- Inline caches (3.11+): instruction size includes cache entries via
  `py_opcode_caches` (`instruction_size` `:1532`); assemble emits 0-padding.
- Fused ops (3.13): LOAD_FAST_LOAD_FAST etc (`FUSED_INSTS` `:1407`,
  `remove_fused_load_store` `:1415`, encode in `fix_vars`).
- Closures: LOAD_CLOSURE vs LOAD_FAST (3.13) in `create_load_closure`
  (`codegen.py:525`); MAKE_FUNCTION + SET_FUNCTION_ATTRIBUTE (3.13) in
  `make_function_with_closure` (`codegen.py:666`).
- Misc version passes: `explicit_super` (<3.12), `remove_jump_if_none` (3.11+),
  `remove_binary_store_slice` (3.12+), RETURN_CONST handling in
  `bytecode_from_template` (3.12+, `:2092`), IMPORT_NAME bit encoding (3.15,
  `fix_vars` `:1752`: name index <<2, bit 0x02 forces eager import).
- LANDED 2026-10-27 (#199417, `4ac31c1d166`, second landing after the 10-22 Windows autorevert): Python 3.10
  support code is removed. The <3.11 branches cited in this doc (`linetable_writer`, the lnotab writer,
  `remove_pointless_jumps`, absolute-jump paths, 3.9/3.10 CALL_FUNCTION, pre-3.11 opcode handlers, the block-stack
  exception handling) no longer exist. Treat their cites as historical.
  `get_framelocals_idx` keeps last-match lookup on purpose (resume functions still emit duplicate localsplus names).

## Data flow (connections)

- symbolic-convert: `PyCodegen` is constructed with `tx` (the
  InstructionTranslator) and reads `tx.output.code_options`, `tx.cell_and_freevars`,
  `tx.output.new_var` (`codegen.py:117-121`). `InstructionTranslator.create_resume`
  drives resume-fn generation (`symbolic_convert.py:3621`). The translator emits
  reconstruct calls through PyCodegen for every value it must materialize.
- output-graph: owns the codegen passes (`output_graph.py:2268`,`:2290`) and the
  graphargs / graph_output_var conventions that `make_call_generated_code`
  (`codegen.py:717`) consumes. `compile_subgraph` (`output_graph.py:2034`) is the
  producer of the transformed frame; `transform_code_object` (`convert_frame.py:1641`)
  wraps read+assemble around it.
- graph-breaks: `ContinueExecutionCache` (`resume_execution.py:307`) is the
  bytecode-level machinery for continuation fns; `ReenterWith` reconstructs live
  context managers; nested/converging breaks handled by
  `generate_based_on_original_code_object` (`:627`). Side effects are replayed by
  side_effects.py through the same PyCodegen instance before the resume call.

## Invariants / footguns

- Instruction identity: `Instruction.__hash__/__eq__` use `id()`
  (`bytecode_transformation.py:88`). Jump targets and exn entries are object
  pointers. NEVER put the same `Instruction` object twice in a list
  (`get_indexof` `bytecode_analysis.py:53` asserts) and always deep-copy via
  `_clone_instructions` (`:1913`) when reusing - shallow copies corrupt targets.
- To replace an instruction while preserving jumps/exn/positions, use
  `overwrite_instruction` (`:1295`), not list surgery.
- `create_instruction`: at most one of arg/argval/target (`:196`); prefer
  argval and let `fix_vars` compute arg. LOAD_CONST for mutable objects needs
  `create_load_const(..., checked=False)` (`:218`).
- consts are matched by identity, not equality, in `get_const_index` (`:1609`)
  (0.0 vs -0.0 differ for copysign). Since #195622 this is an `id(val) -> index`
  dict built once per `fix_vars` call (`:1630-1632`, first occurrence wins)
  instead of a linear scan; it must be kept in sync as consts are appended.
  New consts/names are appended, never reordered.
- `fix_extended_args` must never remove instructions (`:1544` assert); the
  assemble dirty-loop depends on it only ever growing.
- co_stacksize is always recomputed (`stacksize_analysis` `:1881`); don't trust
  the original. co_nlocals is re-derived from co_varnames (`:1861`).
- Exn entries may be built nested/overlapping by Dynamo; only
  `compute_exception_table` (`:1098`) produces the CPython-legal non-overlapping
  form. Pre-3.11 has no exception table (asserts guard usage, e.g. `:1259`).
- Resume fns cannot be generated for generators/coroutines/async-gen
  (`resume_execution.py:348`) and require CO_OPTIMIZED (`:354`).
- Resume-into-resume must regenerate from the original code object
  (`generate_based_on_original_code_object` `:627`) or you get exponential
  duplicate resume fns.
- `add_push_null` requires you pass ALL instructions that build the callable
  (docstring `:284`), else the NULL bit lands on the wrong instruction.
- Adding or removing a normalization pass in `cleaned_instructions` changes the
  instruction count for affected code objects, which breaks the linetable
  round-trip tests `test_linetable_311_writer1/2`
  (`test/dynamo/test_bytecode_utils.py:51,74`). Those tests verify that
  `cleaned_instructions` -> `clean_and_assemble_instructions` produces correct
  `co_positions()`. When a normalization changes the instruction set (e.g.
  splitting 1 instruction into 2), the position count diverges from the original
  code and the test must be updated to compare against the intended positions
  from the assembled instruction list, not the original code (writer2 was
  converted this way by #189598, `test_bytecode_utils.py:108-123`). Review any PR
  that touches the normalization pass list for this coupling.

## Open questions

- `debug_checks` line-table equality is disabled (`:1596` TODO) - how often does
  our linetable diverge from CPython's, and does it matter for tracebacks?
- Exact 3.14/3.15 coverage: several branches (CALL_FUNCTION_EX kwargs NULL
  `:445`, IMPORT_NAME bit `:1752`, BINARY_SLICE->BINARY_OP `:588`) are present but
  test maturity UNVERIFIED.
- `pop_nested_resume_result` / `current_instruction_push` interaction with nested
  breaks - `generate` param (`resume_execution.py:344`, used `:567`), passed as
  `not self.current_instruction_push` (`symbolic_convert.py:3806`); full
  semantics not traced here.
- `generate_pycode` path (human-readable pycode alongside bytecode) - scope of
  fidelity vs the emitted bytecode UNVERIFIED.
