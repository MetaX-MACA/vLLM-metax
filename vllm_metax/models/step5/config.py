# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from .common.config import SPARSE_OVERRIDE_VARIABLES
from .envs import environment_variables, is_set, runtime_variables


def configure_step5(vllm_config) -> None:
    transfer = vllm_config.kv_transfer_config
    if (
        transfer is not None
        and transfer.kv_role == "kv_producer"
        and transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
        and vllm_config.cache_config.enable_prefix_caching
        and vllm_config.cache_config.prefix_cache_retention_interval == 0
    ):
        # Replay needs the SWA checkpoint a full page before the end.
        vllm_config.cache_config.prefix_cache_retention_interval = None

    compilation = getattr(vllm_config, "compilation_config", None)
    op = "vllm::step5_dsa_attention_with_output"
    if compilation is not None and op not in compilation._attention_ops:
        # CompilationConfig shares the default list across engines.
        compilation._attention_ops = [*compilation._attention_ops, op]
    additional = vllm_config.additional_config
    if isinstance(additional, dict):
        # vLLM includes additional_config in the compile and startup-plan hashes.
        factors = {
            name: read()
            if name not in SPARSE_OVERRIDE_VARIABLES or is_set(name)
            else None
            for name, read in environment_variables.items()
            if name not in runtime_variables
            and name != "VLLM_METAX_STEP5_PREP_DEVICE_ASSERT"
        }
        vllm_config.additional_config = {
            **additional,
            "metax_step5_env": factors,
        }


def resolve_sequence_parallel(
    vllm_config, tp_size: int, *, replicate_shared: bool
) -> bool:
    """Resolve Step5 SP without the removed compilation pass flag."""
    additional = vllm_config.additional_config
    override = (
        additional.get("step5_sequence_parallel")
        if isinstance(additional, dict)
        else None
    )
    if override is not None and type(override) is not bool:
        raise ValueError("step5_sequence_parallel must be a JSON boolean")
    parallel = vllm_config.parallel_config
    enabled = (
        parallel.use_sequence_parallel_moe and not replicate_shared
        if override is None
        else override
    )
    if not enabled or tp_size <= 1:
        return False
    if replicate_shared:
        raise ValueError("Step5 sequence parallelism cannot replicate shared experts")
    if not parallel.enable_expert_parallel:
        raise ValueError("Step5 sequence parallelism requires expert parallelism")
    if parallel.all2all_backend not in (
        "allgather_reducescatter",
        "deepep_high_throughput",
        "deepep_low_latency",
    ):
        raise ValueError("Step5 sequence parallelism requires AG/RS or DeepEP")
    return True
