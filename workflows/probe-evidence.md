# Behavioral evidence and the VT/source gate

Read by `agents/dynamo-review.md` (coverage sweep), `commands/review-pr.md`
steps 5-6, and `commands/fix.md` step 2.5. This is the one definition of what
closes a behavioral coverage row and of the VT/source gate.

## What counts as a witness

- Partition by independently deciding mechanisms, not feature labels:
  producer/builder; lookup owner/precedence or dispatch branch; starting state
  of mutable/guard dependencies; ambient import/cache/registry state. Include
  the axes the hunk branches over: static vs dynamic shapes (including the
  concrete -> symbolic transition), invocation path (call / `.forward` /
  `__call__` / attribute access), sourced vs sourceless.
- For each live partition, record the asserted precondition, the deciding
  predicate or owner reached, the observable consequence, and a plausible local
  wrong implementation this witness fails while neighboring witnesses pass.
  Reaching the changed line is necessary, not sufficient: the consequence must
  survive to something observable.
- On rereview, a repro can pass when the update bypasses the failing path.
  If that path remains reachable, use a witness that still exercises it
  before calling the underlying defect fixed. Examples include resuming after
  a graph break and reusing a cached trace after a guarded dependency changes.
- If a change or proposed fix moves a graph break or changes which inputs
  trigger it, pick a call that switches paths. Check the break site and which
  graphs ran to distinguish capture, resume and whole-frame fallback. Read a
  saved value or a mutated alias across that point when one is live, even if
  a different object triggers the break. Compare results and relevant gradients
  with eager. If later code can undo the triggering change before graph exit,
  also compare that sequence with the base under `fullgraph=True`.
- Use discriminating inputs. A benign user hook (`__get__`/`__set__`,
  `__getattr__`, `__bool__`, `__len__`, `__eq__`/`__hash__`,
  `__iter__`/`__next__`, `__instancecheck__`) returns the same answer whether it
  ran, ran twice or was skipped. For each hook the changed path may run, skip or
  repeat, include one that raises the protocol exception and, where run count
  matters, one with a counted side effect.
- Guarded mutable state: flip each dependency on the SAME compiled callable
  without a reset between steps. Replacing one present value with another does
  not cover absent -> present.
- Import/cache/registry ordering: when both are live, run cold and warm cases
  each in a fresh subprocess that asserts its precondition before the trigger.
- Protocol shortcuts (a fast path beside `tp_getattro_impl` or a slot impl, an
  early-returning descriptor/MRO lookup, a cached answer): list the reference
  algorithm's steps, mark each step skipped or reordered, and give each a
  witness or an argument that it cannot change the answer. One skipped-step bug
  does not close the hunk.
- Restraint: no Cartesian product. One witness may close several rows; combine
  axes only when control/data flow couples them or a wrong implementation
  survives the individual witnesses. A neighboring test closes a row only if it
  reaches the same route and checks the same relationship.

## VT/source gate

TRIGGER: a change constructs or reclassifies a VariableTracker, attaches or
changes a `Source`, changes source-keyed caching, reconstruction or constant
conversion, or makes a Python value traceable. Trace indirect helpers (e.g.
`tp_getset -> getset_build -> VariableTracker.build`); do not decide from symbol
names. Every review records
`VT/source gate: triggered|not triggered -> <changed call path or reason>`, and
the manager adjudicates it independently rather than inheriting it.

When triggered, for every live changed value path:

0. ROUTES: before judging the route the PR is about, list the others the change
   opens or shares. For a new or widened handler, dispatch-table entry, exact-type
   branch or fallback, name every caller that can now reach it, sourced and
   sourceless, and what each did on the base. For a guard, source or tracker built
   by hand, open the builder path that handles the same value and list each
   companion step it takes (key order, absence, identity, source registration,
   mutation tracking, error handling); a missing step is a candidate finding. For
   a rewritten value, compare against the state the runtime actually stores, not
   a public attribute a subclass or instance can override, and read the result
   twice. Probe the routes that reach mutable or user-controlled state first. Record
   `routes: <route -> probe, source argument or exclusion>`; an unlisted route is
   not a cleared one.
1. ROWS: value/type/exception; identity/alias/allocation lifetime; mutation or
   descriptor-effect count; escape/reconstruction/resume;
   guard/rebinding/recompile. Each applicable row needs a value-sensitive test
   or probe, a concrete exclusion, or a pre-existing-gap disposition. `Source`
   equality proves the same re-executable expression, not a stable result: a
   pure descriptor may return a fresh equal object each time. Before equal
   sources share tracker/cache state, prove the same object is returned or that
   collapsing evaluations is unobservable. Distinguish two evaluations, one local
   alias, escaped values, and identity of outputs retained across compiled calls.
2. CONSUMERS: name the consumers of the value and of its source metadata; do not
   collapse them into one `guard/recompile` row. Check consumed-source
   registration on fast returns and cache hits, and how each consumer collects,
   remaps, installs or reloads dependencies. Outer frame guards do not close
   subgraph reuse, deferred side-effect snapshots or cold guard reconstruction.
   An unexamined reachable consumer stays an open check even when the headline
   repro passes. When the change adds or hand-installs a guard, guards a new kind of
   source, or returns a tracker or source outside the builder, also do the
   applicable rows of `workflows/guard-source-sweep.md`.
3. COHERENCE, when a constructor/builder/factory normalizes or replaces a value
   after accepting its `Source`: per route, record the input value, the value
   represented after all transformations, the source's reconstructed expression,
   the guard target, and the object supplying captured reconstruction state
   (closure/default cells, descriptor receiver). They must denote the same value,
   or an explicit VT must preserve the relationship; do not infer it from a
   helper name. Treat construction, builder and protocol-dispatch routes as
   separate when they transform differently. Probe with an input whose pre- and
   post-normalization values differ, preferring a supported public producer.

PROBES: the manager runs a compiled-vs-eager probe on the reviewed revision for
each row without a value-sensitive test, and confirms it reaches the changed
path. If POST diverges, run the same probe on PRE before attributing it: an
unchanged PRE/POST divergence is pre-existing and normally nonblocking; a
worsened or newly reachable one is a finding. A triggered gate with no finding
is not an automatic approval.

REPORT: one line per applicable row or consumer (test node or probe and result,
or a one-line exclusion), naming the deciding mechanism for behavior-sensitive
rows.
