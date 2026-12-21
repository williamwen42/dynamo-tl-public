# Subsystems index

One file per subsystem. Each file is focused: purpose, key classes/functions with
`path:line`, how it connects to neighbors, and current open questions.

- symbolic-convert.md   InstructionTranslator, opcode dispatch, inlining, restart
- variables.md          VariableTracker hierarchy + VariableBuilder
- guards.md             GuardBuilder, sources, C++ guard manager, guard eval
- output-graph.md       OutputGraph, graph construction, backend handoff
- bytecode.md           transformation/analysis/codegen/resume_execution
- side-effects.md       mutation tracking + replay
- graph-breaks.md       causes, restart-vs-inplace, resume functions, NGB
- recompilation.md      eval_frame entry, convert_frame, cache, recompile limits, pgo
- trace-rules.md        allow/inline/skip policy, rule map, check_file, lookup
- higher-order-ops.md   cond/while/scan/invoke_subgraph, autograd Function
- dynamic-shapes.md     mark_* decorators, automatic dynamic, 0/1 spec, unbacked
- decorators.md         disable/allow/disallow/substitute/nonstrict/leaf/forbid, stance, patch_dynamo_config
- backends.md           registry, eager/aot_eager/inductor/cudagraphs, AOTAutograd wrapper, DDPOptimizer
- compiled-autograd.md  engine-hooked backward capture, enable/disable, vs AOTAutograd
- polyfills.md          substitute_in_graph, loader, traceable builtin/stdlib reimplementations
- pgo.md                CodeState/FrameStateSizeEntry, local+remote cache, drives automatic-dynamic
- repro-minifier.md     debug_utils.py + repro/ (after_dynamo/after_aot/aoti), fp64 accuracy referee
- package-precompile.md CompilePackage/DynamoCache, guard serialization, ExtraState precompile entries
- graph-dedup.md        region fingerprinting + invoke_subgraph extraction (off by default)
- export.md             torch.export strict/Dynamo capture: one graph, pytree specs, constraints
- autograd-support-boundaries.md  captured first gradients vs unsupported AOT double backward

These 21 docs cover all of torch/_dynamo's major subsystems, including cross-stack
integration maps.
