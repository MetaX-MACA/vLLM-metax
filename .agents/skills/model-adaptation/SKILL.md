---
name: model-adaptation
description: Add or upgrade MetaX models from the exact upstream vLLM implementation, adapting target behavior to current MACA capabilities.
---

# Model Adaptation

Apply [common-sense](../common-sense/SKILL.md) for environment preparation, upstream-first
source adaptation, dependency ownership, evidence and recovery. Use a component run for
standalone model work and reuse the coordinator's run during a full upgrade.

## Read and verify the model recipe

Use the model's [spec as its adaptation recipe](references/spec-guide.md). For an existing
model, confirm the previous upstream commit and compare it with the current MetaX
implementation. Read the full diff, including the draft or auxiliary variants, and explain
every behavior difference. Use the recipe and source history to understand the conditions
that led to each difference. Mark unexplained intent as unresolved.

Confirm the exact new upstream commit and checkpoint variants. Review what changed from
the previous upstream baseline, including config loading, dependencies, moved files and
new or retired branches. Reassess each previous constraint against the new target and
the installed MACA components.
For a first port, start with the target commit and record discoveries in a new recipe.

In a full upgrade, analyze each model's required framework interfaces, cache layouts and
quantization contracts in the shared dependency plan before framework edits. Begin model
edits after framework source adaptation is complete. Follow the
[coordinator's phase and validation gates](../vllm-metax-upgrade/SKILL.md).

## Copy the complete target implementation first

Cover every requested registered model, backbone, draft/MTP/DSpark, multimodal branch
and model-private attention, indexer, compressor, cache, projection, router and kernels.
Standalone upstream-owned models can keep using vLLM registrations when their target
configurations work on MACA. Apply the model ownership rules below to plugin-owned entries.

Use the complete target source as the starting contents for each local model-owned file.
Copy the main implementation and its draft, multimodal and private helper paths together
so config and caller changes come from the same revision. Apply the changes required by
the target's behavior and the verified MACA contracts, including newly introduced paths.

For an implementation under `vllm/models/<family>/`, mirror the full model-owned
directory into `vllm_metax/models/<family>/`. Keep the model entry, family-local
`common/`, configurations, processors and other platform-neutral files, including files
that need only import rewrites or have no MACA differences. Exclude non-NVIDIA vendor
implementations such as `amd/`, `xpu/` and `cpu/`. Map `nvidia/` to `metax/` when present,
using the NVIDIA implementation as the baseline for MACA changes. If the target has no
`nvidia/`, adapt the relevant local model-owned modules and record that layout in the spec.
Adapt the mirrored implementation and retire superseded vendor trees or wrappers
after migrating their consumers.

Point registrations at the local model entries. Rewrite intra-family imports, lazy
references, registry strings and dynamic module paths to the local mirror. For legacy
implementations under `vllm/model_executor/models/`, port the complete concrete model
implementation and localize its model-private dependencies. Apply this rule also to
concrete dependencies reached through a local helper, upstream alias, public-facing
factory, inheritance or dynamic dispatch.

### Shared framework dependencies

`vllm.models.<family>.common` belongs to that model family, so its consumers use the
local mirror. Cross-model APIs under `vllm.models.common`, and shared framework APIs
such as `vllm.model_executor.models.utils`, `interfaces` and the model registry, are
imported from upstream when their contracts work on MACA. Leave these shared modules out
of the model mirror. Trace the actual symbols, consumers and side effects to determine
ownership. If a shared API needs MACA adaptation, track the affected shared module or
extension point with its framework owner and recheck its consumers after the repair.

### Reuse an upstream model component

A plugin-owned model may reuse a component from a different upstream model when its
contract, transitive dependencies and actual MACA dispatch can be verified in the consuming
model. Keep model construction and registration local. Review the upstream component and
its side effects at the exact target commit. Scope each declaration to the local entry,
importing file, exact upstream symbol and its intended use. Record the rationale, applicable
configurations and runtime obligations in the consuming [model spec](references/spec-guide.md#upstream-component-reuse).

Review concrete upstream imports from every registered model or variant's local entry and
its reachable helpers, including aliases and dynamic references. The import auditor and
its coordinator integration are described in the [recipe guide](references/spec-guide.md#tool-binding).

## Reconcile the final diff with the recipe

Before model adaptation, create or update the model's own spec in its implementation
directory. Use `SPEC.md` for a dedicated model directory, or `<model>.SPEC.md` beside a
flat model file; give separately maintained models their own spec. The run links the
spec but is not its canonical location. Follow [spec-guide.md](references/spec-guide.md).
Keep it current with the final MACA implementation so the next adaptation can reproduce it.
Keep run-specific audit data, status and validation artifacts outside the checkout.

Compare the complete local result against the exact new upstream source. Account for all
changed, added and omitted files, and connect each behavior difference to a recipe entry.
Record the chosen implementation and rationale for previous differences and new target
behavior. Review the source diff itself before treating the port as complete.

For every model record exact target/prior identities, the CUDA-to-MACA difference
matrix, the complete local mirror contents and vendor mapping, local dependency
ownership and exact shared upstream imports, weight mapping and post-load transforms,
execution paths, capability limits and workarounds.

For models with private attention or indexer caches, explicitly specify both upstream
and MetaX attention **and indexer** cache quantization, physical block byte layout,
strides, scale representation/placement, packing, padding/alignment, block/token index
units and the complete insert/compress/gather/read path. Include prefill/decode split,
mixed batches, compression/SWA, MTP/DSpark and inverse RoPE/grouped projection contracts.

## Establish model contracts

Apply [the shared capability adaptation rules](../common-sense/SKILL.md#adapt-new-upstream-capabilities)
to target-only paths as well as existing MetaX paths. Trace how each new feature reaches
the main model, draft, or other affected variant and use the selected MACA implementation
in that path. Review shared dependencies with their owners.

- Read the actual checkpoint variant's official config. Map backbone and draft/MTP
  layers separately; verify indexed arrays after platform/speculative rewrites.
- Distinguish checkpoint, runtime weight, activation, attention-cache and indexer-cache
  dtypes. Follow fused mappings, scales, sharding, repacking and loading order into the
  tensor consumed by the kernel. A checkpoint label does not establish MACA compute.
- Trace registration and rewritten config to the intended **local** decoder/model,
  actual parameters, shared experts, wrappers, projection and kernels.
- Check TP/PP/SP/EP/DCP collective ownership, residual state and sharding. Review LoRA
  execution rather than equating a rank field or interface with actual adapter support.
- Read [review-cases.md](references/review-cases.md) for relevant loader, private cache,
  model-identity and distributed failure patterns.

If a new framework dependency needs repair, register its own owner/task and invalidate
consumers. Such repairs are permitted during models; they do not permit early model
execution. A blocking patch repair needs the coordinator's recorded exception.

## Model-specific acceptance

During adaptation review the static import graph, aliases, dynamic import sites and
local model dependencies; document unresolved dynamic edges. Use isolated layer/cache
checks under common's rules without constructing/loading a complete model. Record
per-model spec and import-closure review as source acceptance obligations.

In final validation confirm the worker uses the local model and only its declared upstream
component dependencies. For each declared use, exercise the consuming model's actual branch
through its normal entry point. Assert the component origin and actual MACA backend in the
worker report for the relevant support rows. An upstream model pass supplies context for
review, while acceptance evidence comes from running the consuming model. Re-review and
validate the uses when the upstream commit or component contract changes.

Exercise loading in the declared format (real checkpoint loading for real weights), post-load parameter state,
prefill/decode and supported modality, LoRA/MTP, graph and parallel branches. Link the normal-entry e2e and batched inference results to the reviewed specs and
configured matrix in the external run.
Warnings, mocks or a successful local class import cannot satisfy model isolation.

For a bug also present upstream, retain the smallest justified model-local workaround
with concise scope/removal notes. Changes to other components for that shared bug need
separate authorization unless they are required dependency updates within this upgrade.
Keep capability errors intact; a warning cannot enable an unsupported path.

Declare `dummy_smoke` or `accuracy` for each configured model row and apply the
[shared acceptance and sample binding rules](../common-sense/SKILL.md#baseline-model-acceptance).
In a full upgrade, bind every baseline sample with `model-bind`. For standalone work,
validate the declared model and configuration scope.

At completion, write a review report outside the repository. Diff the final tree
against the pre-upgrade MetaX baseline. For every changed file record the reason,
intended behavior, implementation and relevant evidence or coverage limits.
Include additions, deletions, shared dependencies, build, tests and documentation.
