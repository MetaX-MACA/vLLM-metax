# Port a plugin-owned model family

Cover every requested registered model, backbone, draft/MTP/DSpark, multimodal branch
and model-private attention, indexer, compressor, cache, projection, router and kernels.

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

## Shared framework dependencies

`vllm.models.<family>.common` belongs to that model family, so its consumers use the
local mirror. Cross-model APIs under `vllm.models.common`, and shared framework APIs
such as `vllm.model_executor.models.utils`, `interfaces` and the model registry, are
imported from upstream when their contracts work on MACA. Leave these shared modules out
of the model mirror. Trace the actual symbols, consumers and side effects to determine
ownership. If a shared API needs MACA adaptation, track the affected shared module or
extension point with its framework owner and recheck its consumers after the repair.

## Reuse an upstream model component

A plugin-owned model may reuse a component from a different upstream model when its
contract, transitive dependencies and actual MACA dispatch can be verified in the consuming
model. Keep model construction and registration local. Review the upstream component and
its side effects at the exact target commit. Scope each declaration to the local entry,
importing file, exact upstream symbol and its intended use. Record the rationale, applicable
configurations and runtime obligations in the consuming [model spec](spec-guide.md#upstream-component-reuse).

Review concrete upstream imports from every registered model or variant's local entry and
its reachable helpers, including aliases and dynamic references. The import auditor and
its coordinator integration are described in the [recipe guide](spec-guide.md#tool-binding).

## Reconcile the final diff with the recipe

Before model adaptation, create or update the model's own spec in its implementation
directory. Use `SPEC.md` for a dedicated model directory, or `<model>.SPEC.md` beside a
flat model file; give separately maintained models their own spec. The run links the
spec but is not its canonical location. Follow [spec-guide.md](spec-guide.md).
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
