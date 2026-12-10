# Per-model MACA adaptation recipe

Every plugin-owned model has its own spec in its model implementation directory. Keep
model specs beside code and link them from the upgrade task. A dedicated directory uses
`SPEC.md`; a flat model file uses `<model>.SPEC.md`. Identify each model and draft variant
covered; independently maintained models need their own document.
Start from the [plugin model registry](../../../../vllm_metax/models/__init__.py) to
find active implementations. A recipe can cover multiple registrations and variants
that share a source tree when it names each of them and explains their different paths.

The recipe records the current implementation and the reasoning that led to it. Use
that evidence to decide how to implement the next target. Keep shared adaptation rules
in the skill and model-specific facts in the recipe. For an existing port, check three comparisons in order:

1. Previous upstream implementation to current MetaX implementation, to recover and
   verify the full set of existing differences and their reasons.
2. Previous upstream implementation to the new upstream target, to decide which MACA
   requirements remain and which new target capabilities to adapt.
3. New upstream target to the final MetaX implementation, to ensure every remaining
   difference is understood and recorded for the next port.

For a first local port, compare the target with the new MetaX implementation.
Record the initial ownership decision and its evidence in the run.

State the exact upstream commit and source path, local file and symbol, target behavior,
required MACA behavior and rationale for each difference. Include the variants and
conditions that exercise it, dependencies outside the model, reproduction steps and
the condition that would let a future port drop it. Group mechanical differences such as
import rewrites and vendor paths separately. Record incidental differences with unresolved
intent in the external review. Matching upstream behavior belongs in the recipe when it
is a prerequisite for a local adaptation or a fallback.

When the target adds a capability, follow the
[shared capability adaptation rules](../../common-sense/SKILL.md#adapt-new-upstream-capabilities).
Record the expected behavior, chosen path, applicable variants and any durable capability
limit in the recipe. Capture the options evaluated, configurations checked and current
verification results in the external run. Keep implementation feasibility and runtime
verification distinct.

Write the recipe that an engineer can apply to the next upstream revision.
Name the target upstream files and symbols, then describe the local replacements in
execution order. Include the reason, conditions and removal criteria for local workarounds.

1. **Identity and scope:** registered architectures, checkpoint variant, target/prior
   upstream revision and files, MetaX implementation files, retained features.
2. **Difference matrix:** upstream contract, exact local implementation and MACA reason,
   trigger, dependencies and removal condition for every change needed by the port.
   Record dropped upstream-obsolete workarounds with their reason.
3. **Local model dependencies:** the complete `vllm.models.<model>` directory mirrored
   into `vllm_metax.models.<model>` after excluding non-NVIDIA vendor/platform
   implementations, the local `nvidia/ -> metax/` mapping, rewritten
   imports/lazy references/registry strings, removed vendor directories, public
   framework API boundaries. Record unchanged non-vendor files as part of the local mirror. List the
   shared upstream modules and symbols reused from outside the model directory and why
   their contracts work on MACA. Record the layout explicitly when upstream has no
   `nvidia/` directory.
4. **Weights and compute:** checkpoint/runtime/activation dtypes, quantization groups,
   scale formats and orientation, fused mappings, TP sharding, loading order, post-load
   transforms, MoE experts and actual component/kernel dispatch.
5. **Attention and indexer cache:** separate upstream/MetaX rows for each cache type.
   Give dimensions, logical/physical dtype, byte/block layout, strides, scale location,
   packing, page padding/alignment, block size and index units. Show producer-to-consumer
   mapping: allocate → compress/quantize → insert → gather/index → attention/kernel read.
   State prefill/decode/split/mixed-batch, compressed/SWA and MTP/DSpark differences.
6. **Other execution contracts:** normalization, residuals, projections/inverse RoPE,
   routing/shared experts, TP/PP/SP/EP/DCP collectives, multimodal and adapter branches.
7. **Capability and reproduction:** hardware gates, fallback conditions, affected
   configurations and the steps needed to reproduce the platform behavior. Record unknown
   layout details explicitly and name the source to inspect.

Put approval records, audit hashes and results, task state and validation logs in the
external upgrade run. Record the reviewed MetaX commit or snapshot with the file-by-file
review outside the source tree.

For models with multiple cache modes, specify attention and indexer quantization
independently. Include cache partitioning, compression factors by execution path, page
padding and alignment, scale placement and index conversion where applicable. Record
the physical layout even when paths share a dtype or logical tensor shape. Put lengthy
design explanations in the recipe and use concise MACA difference notes in code.

## Upstream component reuse

When a plugin-owned model reuses a component from another upstream model, add a section
with this exact heading to the consuming model spec. Start the section with a fenced JSON
list. Each declaration names a reviewed local entry, the local file holding a named
`from ... import ...` statement, the fully qualified upstream symbol, the full reviewed
vLLM commit and the use. Paths are relative to the MetaX source root. Add a declaration for
each entry and importing file that reaches the symbol.

For example, this template describes the QSA and ordinary full-attention uses in one local
Qwen4 Exp entry. Replace the commit placeholder after upstream review.

```json
[
  {
    "entry": "vllm_metax/models/qwen4_exp/__init__.py",
    "file": "vllm_metax/models/qwen4_exp/metax/qsa.py",
    "symbol": "vllm.model_executor.models.qwen3_next.Qwen3NextAttention",
    "upstream_revision": "<full reviewed vLLM commit>",
    "use": "Inherit _project_qkv_gate for QSA without fused preparation"
  },
  {
    "entry": "vllm_metax/models/qwen4_exp/__init__.py",
    "file": "vllm_metax/models/qwen4_exp/metax/model.py",
    "symbol": "vllm.model_executor.models.qwen3_next.Qwen3NextAttention",
    "upstream_revision": "<full reviewed vLLM commit>",
    "use": "Construct ordinary full attention when QSA is disabled"
  }
]
```

Below the list, explain why the symbol can be reused, which private dependencies and
side effects were reviewed, and which checkpoint/configuration rows exercise each use.
Keep the entry point, whole-model construction and same-family implementation local.
Declarations apply to named symbol imports. Module imports, wildcard imports and dynamic
lookups follow the standard audit rules.

Declare `e2e` and `batched_test` for the review task. For each use, bind the consuming
configuration to support-matrix rows that assert the component's worker origin, execution
branch and actual MACA backend. For Qwen4 Exp, verify QSA with fused preparation disabled
and ordinary full attention with QSA disabled. Record the configuration evidence in the external run.

## Framework dynamic import review

Trace each dynamic target and caller. Save the reviewed framework sites as a JSON
object under the external upgrade run. Include the local `entry`, the full
`upstream_revision`, the `closure_sha256` and a `sites` list. Each site records
its repository-relative `file`, one-based `line` and review `reason`.

Compute the closure hash from the audit for this exact entry before applying the
review. Hash the UTF-8 bytes of `json.dumps(report["files"], sort_keys=True)`
with SHA-256. Pass the record with the repeatable `--framework-review` flag on
`model-review` or `audit_imports.py`. Changed graphs, missing sites and sites
outside `vllm_metax/patch/` fail the audit. Review the targets again when the
closure or upstream revision changes.

## Tool binding

For coordinated runs, link the recipe and its checks to the source task. Use
`model-review --id TASK --entry vllm_metax/models/.../model.py --spec .../SPEC.md`.
Repeat entries for all registered variants and specs for each model owned by the task.
The tool checks reuse declarations against the selected vLLM checkout and records matched
symbol imports in the audit artifact. When calling `audit_imports.py` directly, supply
`--spec LOCAL_SPEC.md` for each reviewed spec and `--upstream-source VLLM_CHECKOUT` for
the selected commit. Changed specs or imported local helpers invalidate the review.
Bind baseline `tools/models` samples for plugin-owned entries to the corresponding
reviewed spec and test rows; neither a missing spec nor an unbound model is complete.
