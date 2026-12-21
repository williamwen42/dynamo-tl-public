# Graph Deduplication / Region Tracking

> Post-tracing FX-graph pass that finds repeated *identical* subgraph regions
> and rewrites each occurrence into a call to a single shared
> `torch.ops.higher_order.invoke_subgraph`, shrinking the graph. Two files:
> `torch/_dynamo/graph_region_tracker.py` (507 lines; fingerprint nodes, group
> identical ones, grow maximal identical regions) and
> `torch/_dynamo/graph_deduplication.py` (636 lines; extract a representative
> region into a sub-GraphModule and rewrite all call sites). OFF by default
> (`config.use_graph_deduplication`). See output-graph.md (dedup_pass runs inside
> compile_and_call_fx_graph; install_subgraph mechanism) and higher-order-ops.md
> (invoke_subgraph HOP + its aliasing/mutation constraints, which this pass
> re-implements at the fx level, NOT via the HOP VariableTracker).

## Purpose

During tracing every fx node is fingerprinted and bucketed. At compile time, if
`use_graph_deduplication` is set, buckets with >1 node seed "region groups"
which are expanded backward (through args) into the largest identical multi-node
regions. Each group is replaced by one extracted subgraph invoked N times. This
is a pure graph transform (mutates `output_graph.graph` in place,
graph_deduplication.py:58) run before AOTDispatcher. The emitted
`invoke_subgraph` nodes are NOT desugared by AOTAutograd: they stay HOP calls
(`variables/invoke_subgraph.py:1247-1249`: "invoke_subgraph is NOT desugared in
AOTAutograd, so the HOP input/output shouldn't alias"), which is why the pass
must reject aliasing. How Inductor lowers them is UNVERIFIED here
(higher-order-ops.md).

## Region tracking / fingerprinting (file:line)

`GraphRegionTracker` (graph_region_tracker.py:217), owned per-frame by
OutputGraph (`self.region_tracker = GraphRegionTracker()`, output_graph.py:799).
State (:228): `hash_to_duplicates: dict[str, list[Node]]` (bucket by hash),
`node_to_duplicates: dict[Node, list[Node]]` (node -> its bucket list object),
`node_to_mutated_arg_positions`, `input_pickler`.

- `track_node(tx, node)` (:257) - the per-node entry point. Hashes the node and
  appends it to its hash bucket; refuses to add a node twice (:264-266);
  swallows `NodeHashException` (:274). Called from `SubgraphTracer.create_proxy`
  (output_graph.py:4278-4284) gated on `use_graph_deduplication or
  track_nodes_for_deduplication`, passing `current_tx` and the freshly created
  `rv.node`.
- `_hash_node` (:235) - key = `(get_global_state_key(), filename, lineno,
  instruction_pointer, _normalize_args(node))`, then `sha256_hash` of a pickle
  of that key (:240-247). filename/lineno/ip come from the tracing tx
  (`tx.f_code.co_filename, tx.lineno, tx.instruction_pointer`, :269). So two
  nodes are "identical" iff they were emitted from the *same source location +
  bytecode offset* under the *same global state*, with the same arg
  shapes/values. It does NOT compare fx target directly - source location is the
  proxy for that.
- `get_global_state_key()` (:153) - 10-tuple: grad-enabled, inference-mode,
  num_threads, cublas fp16/bf16 reduced-precision, default dtype,
  deterministic-algorithms, CUDA fp32-matmul precision STRING
  (`torch._C._get_fp32_precision_getter("cuda", "matmul")`, :162),
  deterministic-warn-only, saved-tensors-hooks enabled. [10-09: the precision slot
  was the `_get_cublas_allow_tf32()` bool until #195301 (BF16x9 fp32-matmul mode),
  so regions under different fp32 precision modes, e.g. bf16x9 vs tf32, no longer
  collide.]
- `_normalize_args(node)` (:130) - tree_flatten(node.args) + kwargs sorted by
  key, each arg mapped by `_extract_args` (:121): a `Node` arg -> its
  `meta["example_value"]` (so fingerprint keys on the *fake tensor metadata* of
  inputs, not node identity), `Tensor`/`int` -> itself, else `None`. Returns
  `(sorted_kwarg_keys, tuple(values))`.
- `InputPickler` (:89) - custom pickler; `dispatch_table` reduces
  `SymInt/SymBool/SymFloat` via `str(x)`; `fast=True`. **Fakes go through
  `reducer_override` (:108-111, #200130, 10-12)**, keyed on `is_fake_tensor(obj)`, not
  on a `FakeTensor` dispatch-table entry, because a C++ fake's type is plain
  `torch.Tensor` and would otherwise pickle BY VALUE. They reduce via
  `_extract_tensor_metadata_for_node_hash` (inductor cache-key metadata). `dumps` raises `NodeHashException` on
  `TypeError/AttributeError` (:114-115) so un-hashable nodes are silently skipped
  by track_node.
- `_is_identical(n0, n1)` (:249) - both in `node_to_duplicates`, share the *same
  bucket list object* (`is`), and `n0 is not n1`. This is the identity test used
  during region expansion (cheap - list-object identity, not re-hashing).

Mutation tracking (regions with input mutation are rejected later):
- `track_node_mutations(node, flat_args_kwargs, id_to_initial_version)` (:277) -
  records arg positions whose fake tensor `_version` changed vs a snapshot;
  stores in `node_to_mutated_arg_positions`. Called from `get_fake_value`
  (utils.py:4488-4497, def :4225); the pre-op version snapshot `id_to_initial_version` is
  built at utils.py:4268-4274 (`{id(arg): arg._version ...}` over flat fake
  args), gated on the same config flags.
- `add_node_mutation(node, arg_pos)` (:299) - explicit mutation record; called
  for in-place tensor methods, e.g. `copy_` at variables/tensor.py:2131
  (arg_pos 0 = self).

### Region-identification algorithm

`get_identical_regions(graph)` (:309) returns `list[list[Region]]` (a list of
region *groups*; each group is a list of identical `Region`s; `Region =
list[Node]`):
1. `topological_ranking = {node: i}` over `graph.nodes` (:322);
   `node_to_recursive_ancestors` via `_populate_recursive_ancestor_map` (:325,
   defn :495 - transitive arg-ancestor sets, used for cycle checks).
2. Seed groups from `hash_to_duplicates` buckets with `len > 1` (:333); each
   bucket becomes a group of single-node regions `[[n0],[n1],...]`; drop groups
   that collapse to <2 regions; track each group's `min_rank` (:339-346).
3. Sort groups by `-min_rank` (latest-in-graph first, :348) so the largest
   regions are formed first and won't overlap; a shared `seen_nodes` set
   (:354) claims nodes across groups so regions are disjoint.
4. `fully_expand_region_group(...)` (:356, defn :412) grows every region in a
   group in lockstep.
5. Topologically sort each expanded region against the representative (:365-369,
   `_sort_with_ref_region` :141).
6. Return only groups whose regions ended up with >1 node (:371-373).

`fully_expand_region_group` (:412) - each region gets a `RegionWrapper` (:379)
holding a `BackwardBfsArgIter` (:175, BFS backward through flat args/kwargs) and
its recursive-ancestor set. It walks candidates from the representative
(region[0]) and, for each, asks every other region for its next BFS candidate; a
node is added to *all* regions only if for every region the candidate: is not in
`seen_nodes`, not already queued, is not `placeholder`/`get_attr` (:464-465), is
`_is_identical` to the representative's node (:466), and does not create a cycle
(`will_inclusion_create_cycle` :397, checks external users vs ancestors)
(:461-468). Expansion is all-or-nothing per step (:474-483). Finally each region
is reversed to topo order (:488-489).

## Deduplication rewrite (file:line)

`apply_graph_deduplication(output_graph)` (graph_deduplication.py:36) - entry
point; returns `dict[subgraph_name -> GraphModule]` and mutates the graph in
place:
1. `duplicated_region_groups = region_tracker.get_identical_regions(graph)`
   (:64); grab `node_to_mutated_arg_positions` (:67); build
   `node_to_additional_deps` via `_populate_additional_deps` (:70).
2. For each region group: compute output indices (`_get_all_output_indices`
   :77), take representative `region = region_group[0]` (:78), build the shared
   subgraph with `_create_subgraph` (:79-84).
3. Skip groups with no external inputs (:87 - "could they be evaluated at
   compile time?" TODO).
4. Wrap subgraph as `GraphModule(output_graph.nn_modules, subgraph)` and
   `output_graph.install_subgraph("subgraph", sub_gm)` (:90-91, same install
   path HOPs use, output-graph.md/higher-order-ops.md); insert one `get_attr`
   node for it at graph start (:93-96).
5. For every region in the group, `_replace_region_with_subgraph(...)` (:98).
6. `_stable_topological_sort(graph, node_to_additional_deps)` (:116) to fix
   ordering after rewrites; stash `last_node_to_additional_deps` for tests
   (:113-114).

`_create_subgraph(region, inds_with_external_users)` (:256):
- `_get_external_inputs(region)` (:220) - map each external input Node (arg used
  in region but defined outside, dedup'd by `set(region)`) to the
  `(node_ind, arg_ind)` usage sites (`UsageIndex = (region-node-index,
  flattened-arg-index)`, :29).
- For each external input create a `placeholder` in a fresh `torch.fx.Graph`
  (:290); tuple-valued inputs are flattened into per-element placeholders
  (`_is_tuple_node` :550, `_get_flattened_node_indices` :560) and their
  getitem-producing nodes are recorded so they are NOT copied into the subgraph
  (:272-291).
- Copy region nodes into the subgraph via `node_copy` remapping args to
  placeholders (`copy_to_subgraph` :301); nodes at `inds_with_external_users`
  become subgraph outputs, tuple outputs flattened into a getitem tree
  (`_create_getitem_nodes` :574). `subgraph.output(tuple(output_list))` (:321).
- Returns `(subgraph, external_node_usages, node_usage_to_tuple_elems,
  ind_to_tuple_spec)`.

`_replace_region_with_subgraph(...)` (:123) - per occurrence:
- Build `sub_args` (the external inputs for THIS region) from
  `external_node_usages` (:135-155). If any input is mutated by a region node
  (`node_to_mutated_arg_positions`), bail with "NYI ... due to mutation"
  (:144-149) - the region is left untouched.
- `_has_aliasing(region, sub_args, ...)` (:160, defn :490) - reject
  input-input, output-output, and input-output storage aliasing (via
  `StorageWeakRef` over `meta["example_value"]`); bail if found (mirrors
  invoke_subgraph HOP's no-aliasing rule, higher-order-ops.md). The mutation bail
  is STRICTER than the HOP: `InvokeSubgraphHigherOrderVariable` sets
  `supports_input_mutation = True` (`variables/invoke_subgraph.py:1245`).
- Create the call node: `graph.create_node("call_function",
  torch.ops.higher_order.invoke_subgraph, (get_subgraph_node, subgraph_name,
  *sub_args), {})` (:165-172).
- For each externally-used region node, emit `operator.getitem(invoke_node, ind)`
  and `node.replace_all_uses_with(getitem, propagate_meta=True)` (:176-191);
  tuple outputs re-expanded via `_replace_tuple_outputs` (:605).
- Erase original region nodes in reverse topo order (:194-201), skipping nodes
  kept as flattened getitems/outputs; retarget any `additional_deps` that
  pointed at an erased node onto the new invoke node (:206-212).
- If `config.graph_deduplication_lint`: run `_detect_cycles`, re-sort, and
  `graph.lint()` after each replacement (:214-217).

Ordering deps (`_populate_additional_deps` :420) - the pass must preserve
side-effect ordering across the rewrite:
- `_add_mutation_dependencies` (:465) - for each mutated arg, add extra edges so
  the mutating node stays ordered w.r.t. all other users of that arg
  (before/after by node order, :477-487).
- `_add_global_state_dependencies` (:429) - pins `torch.amp._enter_autocast` /
  `_exit_autocast` nodes in relative place by making later nodes depend on them
  (:437, :459-462). These extra deps flow into `_stable_topological_sort` via
  `_get_flat_args_unique(node, node_to_additional_deps)` (defined at
  `graph_utils.py:24`, used at graph_deduplication.py:371).
- `_stable_topological_sort_impl` (:326) is LINEAR since #195616: each blocked node
  keeps a `reversed(deps)` iterator in `dep_iters` (:347) and resumes the scan where it
  last blocked, instead of rescanning all deps every time it is woken (:366-381).
  Ordering semantics are unchanged; only the complexity changed.

## When it runs (config gate)

- `config.use_graph_deduplication = False` (config.py:607) - master switch.
- `config.track_nodes_for_deduplication = False` (config.py:611) - testing-only;
  enables fingerprint/mutation *tracking* without the rewrite (ignored when
  `use_graph_deduplication` is True). Every tracking call site is gated on
  `use_graph_deduplication or track_nodes_for_deduplication`
  (output_graph.py:4278, utils.py:4488/4266, variables/tensor.py:2130).
- `config.graph_deduplication_lint = False` (config.py:615) - per-replacement
  cycle-detect + lint (debug).
- The rewrite itself runs only under `use_graph_deduplication`: `dedup_pass`
  (output_graph.py:3359) returns `apply_graph_deduplication(self)` iff
  `config.use_graph_deduplication`, else `{}` (:3360-3363). `dedup_pass` is
  called from `compile_and_call_fx_graph` right after the `output` node is
  created and before deferred runtime asserts / grapharg pruning
  (output_graph.py:2901); the returned sub-GMs are added to the root module
  (`root.add_nn_modules(sub_gms)`, :2902).

## Data flow (connections)

- **output-graph**: OutputGraph owns `region_tracker` (output_graph.py:799);
  nodes are fingerprinted as they are created in `SubgraphTracer.create_proxy`
  (:4278-4284); the rewrite runs inside `compile_and_call_fx_graph`
  (`dedup_pass` :2901, gated :3360). Subgraphs are installed via the same
  `OutputGraph.install_subgraph` (:3365) that HOP capture uses (output-graph.md,
  higher-order-ops.md). Because it fires after the `output` node but before
  `remove_unused_graphargs`, dedup can change which graphargs are live.
- **higher-order-ops**: the pass EMITS `torch.ops.higher_order.invoke_subgraph`
  fx nodes directly (graph_deduplication.py:169) - it does NOT go through
  `InvokeSubgraphHigherOrderVariable`/`speculate_subgraph`. It nonetheless
  enforces no aliasing (:160), matching the HOP's no-aliasing design (the
  comment at `variables/invoke_subgraph.py:1247-1249`; since #185738 HOP alias
  support is opt-in and invoke_subgraph does not opt in). It is STRICTER than the
  HOP on mutation: the pass rejects any mutated input (:144-149), while the HOP VT has
  `supports_input_mutation = True` (:1245). AOTAutograd does NOT desugar these calls;
  they reach the backend as invoke_subgraph HOPs, the same as HOP-captured ones.
- **utils/tensor**: fake-value version snapshots (`get_fake_value`,
  utils.py:4268) and in-place tensor methods (tensor.py:2131) feed mutation
  tracking that gates region eligibility.

## Invariants / footguns

- "Identical" == same source `(filename, lineno, instruction_pointer)` + same
  global-state key + same flattened arg example-values (fingerprint
  graph_region_tracker.py:240-247). It does NOT hash the fx target/op; it relies
  on identical bytecode source location implying identical op. Divergent code
  reaching the same op will not collide (different lineno/ip).
- Fingerprint keys on Node args' `meta["example_value"]`
  (graph_region_tracker.py:123) - i.e. FakeTensor metadata; a node with no
  example_value contributes `None`. Nodes that fail to pickle raise
  `NodeHashException` and are silently dropped from tracking (:274).
- Regions are grown backward through args only (`BackwardBfsArgIter` :175) and
  never include `placeholder`/`get_attr` nodes (:464-465); expansion is
  lockstep-and-all-or-nothing across every region in the group (:474).
- Regions across groups are disjoint: `seen_nodes` claims nodes and groups are
  processed latest-first so the largest regions form first (:348-354).
- A region group is skipped (left as-is) if: it has no external inputs (:87),
  any input is mutated (:144-149), or it has input/output aliasing (:160). These
  are silent (debug log) skips, not errors.
- Mutation/global-state ordering is preserved via `node_to_additional_deps`
  (:420) fed into `_stable_topological_sort` (:395); a failed sort raises
  `AssertionError("stable topological sort failed")` (:400).
- Tracking has a runtime cost (per-node pickle+sha256, fake-version snapshots) so
  it is fully gated behind the config flags; nothing runs when both are False.
- `dedup_pass` runs before grapharg pruning (output_graph.py:2901 vs the
  `remove_unused_graphargs()` call at :2931, def :3384), so
  it can create/remove graph inputs; do not assume grapharg set is final at
  dedup time.

## Open questions

- Empty-input region groups are skipped with a TODO about compile-time
  evaluation (graph_deduplication.py:86-88) - never handled. UNVERIFIED whether
  this matters in practice.
- Interaction of dedup-emitted `invoke_subgraph` nodes with the
  `InvokeSubgraphCache`/body-reuse dedup that the HOP path uses
  (higher-order-ops.md; `install_subgraph_in_output_graph`,
  `variables/invoke_subgraph.py:1253`, cache lookup :1295) - do the two dedup mechanisms
  compose or is one redundant when both fire? Not traced. UNVERIFIED.
- Correctness of the source-location fingerprint under heavy inlining where the
  same lineno/ip is reached with genuinely different upstream tensors - relies
  on example-value args disambiguating; edge cases not audited. UNVERIFIED.
- Whether `track_nodes_for_deduplication` (tracking without rewrite) is used by
  anything beyond tests. UNVERIFIED.
