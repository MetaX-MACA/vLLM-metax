# Step-3.5 model

## 1. Identity and scope

- Registered architectures: `Step3p5ForCausalLM`, `Step3p5MTP`.
- Target vLLM `v0.34.0`, `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`;
  prior vLLM `v0.33.0`, `4ba787ec9959e566d3b587a796dff07673324da5`.
- The copy sources are `vllm/model_executor/models/step3p5.py` and
  `vllm/model_executor/models/step3p5_mtp.py`. Their local counterparts are
  [step3p5.py](step3p5.py) and [step3p5_mtp.py](step3p5_mtp.py).

## 2. Difference matrix

| Current difference | Target behavior and reason for the local change | Local implementation and condition for removal |
| --- | --- | --- |
| Routed SwiGLU limit | The target selects `SWIGLUSTEP` without forwarding the layer limit to `FusedMoEFactory`. MACA experts read the limit from the MoE config. | `FusedMoEBlock.__init__` forwards `swiglu_limit`. Retire when the target propagates the limit to the selected MACA experts. |
| Elastic EP metadata | The target collects expert runners but updates them as `FusedMoEBlock` objects. The owning block needs the revised physical, local and redundant counts before rebuilding the expert map. | `Step3p5ForCausalLM.update_physical_experts_metadata` visits the local MoE decoder blocks, updates their counts and calls `experts.update_expert_map()`. Retire when upstream updates the owners and maps correctly. |
| MTP decoder ownership | Draft layers require the same SwiGLU and decoder contracts as the main model. | `Step3p5AMultiTokenPredictorLayer` instantiates the local `Step3p5DecoderLayer`. Keep the local binding while the plugin owns the model. |

## 3. Local model dependencies

- Keep the target config resolvers in local `step3p5.py`. The main model and
  MTP both reach them through the local decoder.
- Use shared framework APIs for config loading, attention, MoE and weight loading.
  Preserve the target constructor contract, including default RoPE parameters where
  callers can omit them.

## 4. Weights and compute

- The router uses the shared `GateLinear` with FP32 parameters and output. Keep its
  caller contract, shared-expert routing, layer limits and parallel sharding. Kernel
  selection is owned by the framework.
- BF16 with ordinary MoE is the C500 path. MegaMoE and packed FP8/FP4 paths require
  their corresponding kernel and quantization backends.
- MTP weight loading returns the loaded parameter names. vLLM's shared
  `DefaultModelLoader.track_weights_loading` owns completeness checks and handles
  optional KV scales when tracking is enabled.

## 5. Attention and cache

- The model uses framework attention and KV cache with the model's resolved head
  count and dimension and the runtime block size. Prefill, decode and MTP use
  framework token slot IDs.

## 6. Other execution contracts

- Preserve dense/MoE layer selection, shared-expert accumulation, tensor and
  pipeline sharding, and exactly-once output reductions. Draft layers use absolute
  indices and the target parent hidden-state source.

## 7. MACA porting recipe

Copy the target main and MTP implementations together. The target config path maps
Step3.5 to `Step3p7TextConfig`. Form the attention layer list from `layer_types`
and `mtp_layer_types` and the MoE list from `mlp_layer_types` and
`mtp_mlp_layer_types`. Keep the target handling of sliding and heterogeneous head
counts, per-attention-type RoPE parameters and legacy remote-code configs.

Check the real checkpoint config through vLLM and compare ordinary and sliding
layers, including the first and final draft indices. Confirm head counts, RoPE
parameters and dense/MoE selection. For the MTP loader, cover optional KV scales
with and without checkpoint values and a missing required weight through the shared
loader when completeness tracking is enabled.
