---
name: model-adaptation
description: Upgrade existing MetaX model implementations or bring an upstream vLLM model to MACA for the first time. Resolve architecture and checkpoint variants, choose implementation ownership, and verify the active model paths.
---

# Model adaptation

Use the [shared upgrade rules](../common-sense/SKILL.md) and the selected MACA
environment. Standalone requests use a component run scoped to the requested model
and configurations. Full upgrades use the coordinator's existing run and
[phase order](../vllm-metax-upgrade/SKILL.md).

## Identify the entry and select a workflow

Pin target vLLM, the checkpoint configuration, chip and kernel provider. Resolve
the architecture through config rewrites, registry aliases and the selected
implementation. Include draft/MTP and modality entries when the request uses them.
One family can contain an existing main model and a first-time draft.

- **Existing implementation or support commitment.** Follow
  [upgrade an existing model](references/existing-model.md).
- **First support for this entry or variant on MACA.** Follow
  [first model adaptation](references/first-port.md).

In a full upgrade, review old and target vLLM registrations against the frozen
MetaX baseline before framework edits. Account for added, removed, renamed and
rerouted entries, and changed behavior behind stable names. Include config and
speculative rewrites, shared backbones and dynamic registrations. Record the
[architecture decisions](../common-sense/references/tooling.md#model-architecture-decisions)
in the run. Bind regression samples to the affected configurations. A sample may
exercise multiple entries, and an architecture may have no bundled sample.

## Adapt the behavior at its owner

For each changed capability, record its triggering configuration, upstream
observable behavior, the MACA implementation and a case that distinguishes it
from an incorrect implementation. Apply the [shared capability rules](../common-sense/SKILL.md#adapt-new-upstream-capabilities)
to new target paths and existing differences in both first ports and upgrades.
Define the observable that the baseline would miss before selecting a backend.
Use the [MegaMoE, context parallelism and HiSparse probes](references/review-cases.md#feature-activation-probes)
when those features are in scope. Record the actual feature dispatch or effect
in addition to the resolved model class.

- Keep an upstream entry when the installed plugin supplies the required behavior.
- Assign a shared dispatch, kernel, quantization or framework repair to its owner.
  Track the consumer and rerun its relevant checks after the repair.
- For model-private changes, follow the [local implementation and import rules](references/local-implementation.md).
  Keep the reproducible MACA differences in the [model recipe](references/spec-guide.md).
  Record revision-specific audit results and unresolved evidence in the run.

Trace the actual checkpoint's weight mappings, post-load transforms, parallel
sharding and kernel inputs. Distinguish checkpoint, activation, weight, attention
cache and indexer cache dtypes. For private caches, follow allocation, scales,
packing, index units and data layout through insert, compress, gather and read.
Inspect draft, multimodal, adapter and parallel paths when affected.
[Historical failure cases](references/review-cases.md) give concrete examples.

## Verify the changed path

During planning, inspect configuration resolution and model-to-framework
contracts read-only. As each producer and consumer become ready, run the
smallest isolated component check that exercises their boundary. Examples
include a known tensor through weight sharding, a cache write/read across a
page boundary, and the shape of a residual sent across a pipeline stage.
Declare the task cases with `checks-put`, bind a numerical reference with
`numeric-put` when applicable, and record the targeted check with
`run-check --execution-scope component` during the owning phase.
In a full run, start model edits after framework source readiness. Record any
late dependency repair with its owner and invalidate affected consumers. Complete
model construction, loading and generation run in final validation after patches.

At the normal entry point, verify the actual worker model class, MACA backend
and affected branch. For plugin-owned entries verify the local model and audited
upstream component uses. For upstream-owned entries verify the target upstream
class and the active plugin dispatch. Exercise the declared loading format,
prefill/decode and the requested variants. Record normal-entry e2e and batched
results against the corresponding matrix row. Use the
[shared sample acceptance](../common-sense/SKILL.md#baseline-model-acceptance)
for dummy smoke, real-weight accuracy and hardware-limited coverage.

For a bug also present upstream, scope the workaround to the affected model and
record its removal condition. Keep capability errors intact. Track shared
dependencies within the authorized upgrade scope. In the external review,
compare the final tree with the pre-upgrade MetaX baseline and explain each
changed file, its behavior, its evidence and any remaining limits.
