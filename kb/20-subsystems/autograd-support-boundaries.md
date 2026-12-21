# Autograd support boundaries

> Source-verified 2026-11-16 against PyTorch `06a8b81366f`.
> Existing tests were read; no reproduction or test execution was performed.

## Purpose

Distinguish mathematical second derivatives from differentiating an AOT-generated
backward twice. This boundary matters when classifying a double-backward report.

## Established behavior

| Execution pattern | Source-backed behavior |
| --- | --- |
| Compile the forward, take a first gradient outside with `create_graph=True`, then differentiate that AOT backward | Unsupported: `CompiledFunction._double_backward` installs a Function whose backward raises (`torch/_functorch/_aot_autograd/runtime_wrappers.py:3671`, error at `:3689`). The error is expected by `test/functorch/test_aotdispatch.py:9009` and `test/dynamo/test_aot_autograd.py:396`. |
| Trace the first `autograd.grad(create_graph=True)` inside the compiled callable, return that gradient, then differentiate it outside | Intended to work for the simple case covered by `test/dynamo/test_aot_autograd.py:381`: the first derivative computation is captured in the compiled forward, and the outside derivative is only first-level AOT backward. The test exercises this at `test/dynamo/test_aot_autograd.py:392`. |
| Use Dynamo's `backend="eager"` | Executes the captured GraphModule via `gm.forward` (`torch/_dynamo/backends/debugging.py:54`, return at `:64`), so the AOTAutograd double-backward prohibition is not its support boundary. |

The traced-first-gradient test enables `trace_autograd_ops=True`
(`test/dynamo/test_aot_autograd.py:357`). That internal config defaults to False
(`torch/_dynamo/config.py:543`). A positive test of this opt-in path does not
establish general public support for double backward or all custom Functions.

## Custom autograd Function tracing

`AutogradFunctionApplyVariable` (`torch/_dynamo/variables/higher_order_ops.py:5301`)
builds forward/backward subgraphs. Its `trace_backward_graph`
(`torch/_dynamo/variables/higher_order_ops.py:5657`) speculates the backward with
`enable_grad=False` (`torch/_dynamo/variables/higher_order_ops.py:5756`, rewritten
fallback at `:5814`). This is relevant to reports of a differentiable custom
backward becoming detached when the first derivative is captured.

The eager HOP implementation calls the captured backward through an Interpreter
inside `ApplyTemplate.backward` (`torch/_functorch/autograd_function.py:872`,
Interpreter call at `:879`). See higher-order-ops.md for the surrounding capture
and saved-value plumbing, and backends.md for AOT backend composition.

## Interpretation and unresolved questions

- In [#204825](https://github.com/pytorch/pytorch/issues/204825), the original
  report enables the internal tracing flag and uses the traced-first-gradient
  structure above. It should not be classified solely from the ordinary AOT
  double-backward prohibition. The reported custom-Function mismatch has not been
  independently reproduced here.
- General AOT double-backward support remains a feature/support request. A silent
  loss of terms in the captured-first-gradient path warrants a narrower Dynamo
  tracing correctness/support-contract assessment. Priority and release urgency
  require that assessment; the reported version alone does not establish support.
- The simple positive test does not prove support for every custom Function.
  Grad-mode reads/writes, `once_differentiable`, and nested Functions need separate
  verification. No proposed grad-mode patch has been validated here.
- Historical rationale: Richard Zou's review of
  [#185976](https://github.com/pytorch/pytorch/pull/185976) identifies captured
  `autograd.grad(create_graph=True)` as the relevant case and cautions against
  omitting no-grad unconditionally. The closed, unmerged PR is design context,
  not proof of a landed fix.
