# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for opt-in automatic MACA device ordering CLI and env handling."""

from types import SimpleNamespace

import pytest

from vllm_metax import _maca_device_order as mod
from vllm_metax import envs as mx_envs


@pytest.fixture(autouse=True)
def _reset_device_order_state(monkeypatch):
    monkeypatch.setattr(mod, "_configured", None)
    monkeypatch.setattr(mod, "_attempted_pid", None)


def test_auto_device_order_env_registered_in_envs(monkeypatch):
    assert "VLLM_METAX_AUTO_DEVICE_ORDER" in mx_envs.environment_variables
    resolver = mx_envs.environment_variables["VLLM_METAX_AUTO_DEVICE_ORDER"]

    monkeypatch.delenv("VLLM_METAX_AUTO_DEVICE_ORDER", raising=False)
    assert resolver() is False
    for falsy in ("", "0", "false", "False", "off", "no", "0 "):
        monkeypatch.setenv("VLLM_METAX_AUTO_DEVICE_ORDER", falsy)
        assert resolver() is False
    monkeypatch.setenv("VLLM_METAX_AUTO_DEVICE_ORDER", "1")
    assert resolver() is True


@pytest.mark.parametrize("raw_val", [None, "", "0", "false", "False", "off", "no", "0 "])
def test_maybe_configure_only_enables_on_exact_one(monkeypatch, raw_val):
    if raw_val is None:
        monkeypatch.delenv("VLLM_METAX_AUTO_DEVICE_ORDER", raising=False)
    else:
        monkeypatch.setenv("VLLM_METAX_AUTO_DEVICE_ORDER", raw_val)
    monkeypatch.setattr(mod, "_launch_args", lambda: ["model", "--config", "cfg.yaml"])
    called = []
    monkeypatch.setattr(mod, "_find_tool", lambda: called.append(True) or None)

    mod.maybe_configure_maca_devices()
    assert called == []


def test_maybe_configure_invokes_tool_when_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_AUTO_DEVICE_ORDER", "1")
    monkeypatch.setattr(mod, "_launch_args", lambda: ["model", "-tp", "4"])
    called = []
    monkeypatch.setattr(mod, "_find_tool", lambda: called.append(True) or None)

    mod.maybe_configure_maca_devices()
    assert called == [True]


def test_parse_args_accepts_ep_short_alias_and_negation():
    args = mod._parse_args(["model", "-tp", "4", "-ep"])
    assert args.enable_expert_parallel is True
    req = mod._build_request(args)
    assert req.expert_parallel is True
    assert req.tp == 4

    # Resolved ParallelConfig with enable_expert_parallel=True matches req.
    resolved_cfg = SimpleNamespace(
        tensor_parallel_size=4,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        nnodes=1,
        node_rank=0,
        data_parallel_size_local=None,
        distributed_executor_backend="mp",
        data_parallel_backend="mp",
        data_parallel_external_lb=False,
        data_parallel_hybrid_lb=False,
        data_parallel_multi_port_external_lb=False,
        enable_elastic_ep=False,
        assigned_physical_gpu_ids=None,
    )
    assert mod._build_request(resolved_cfg, resolved=True) == req

    # Negation flags override earlier -ep / --enable-expert-parallel.
    assert mod._parse_args(["model", "-ep", "--disable-expert-parallel"]).enable_expert_parallel is False
    assert mod._parse_args(["model", "-ep", "--no-enable-expert-parallel"]).enable_expert_parallel is False


@pytest.mark.parametrize(
    "extra_flags",
    [
        ["--data-parallel-address", "10.0.0.1"],
        ["--data-parallel-address=10.0.0.1"],
        ["-dpa", "10.0.0.1"],
        ["-dpa=10.0.0.1"],
        ["--data-parallel-rpc-port", "13345"],
        ["-dpp", "13345"],
        ["--data-parallel-coordinator-startup-timeout-seconds", "120"],
        ["--dp-sync-interval", "4"],
        ["--dcp-comm-backend", "nccl"],
        ["--dcp-q-replicate"],
        ["--dcp-kv-cache-interleave-size", "64"],
        ["--cp-kv-cache-interleave-size", "64"],
        ["--config-format", "mistral"],
        ["--pp-microbatch-min-tokens", "32"],
        ["--cpu-offload-gb", "4"],
        ["--cpu-offload-params"],
        ["--cpu-distributed-timeout-seconds", "60"],
        [
            "-dpa",
            "10.0.0.1",
            "-dpp",
            "13345",
            "--dp-sync-interval",
            "4",
            "--data-parallel-coordinator-startup-timeout-seconds",
            "60",
        ],
    ],
)
def test_parse_args_allows_non_topology_vllm_flags(extra_flags):
    argv = [
        "model",
        *extra_flags,
        "-tp",
        "4",
        "-dp",
        "2",
        "--nnodes",
        "2",
        "--node-rank",
        "0",
    ]
    args = mod._parse_args(argv)
    req = mod._build_request(args)
    assert (req.tp, req.dp, req.nnodes, req.node_rank) == (4, 2, 2, 0)
    assert req.local_dimensions == (4, 1, 1, 1, 1)


def test_parse_args_single_dash_handling_and_dpm_rejection():
    # Attached single-char short options (-n2, -r1) remain supported.
    attached = mod._parse_args(["model", "-tp", "4", "-dp", "2", "-n2", "-r1"])
    assert (attached.nnodes, attached.node_rank) == (2, 1)

    # -dc (--diffusion-config), -d, -e, -t must not prefix-match multi-char short flags.
    args = mod._parse_args(["model", "-tp", "4", "-dc", '{"foo": 1}', "-d", "x", "-e", "y", "-t", "z"])
    assert args.tensor_parallel_size == 4
    assert args.decode_context_parallel_size == 1
    assert args.data_parallel_size == 1
    assert args.enable_expert_parallel is False

    # Tokens after -- are positional and must not trigger unknown option errors.
    after_sep = mod._parse_args(["model", "-tp", "4", "--", "-tp", "8"])
    assert after_sep.tensor_parallel_size == 4

    # -dpm maps to data_parallel_multi_port_external_lb (rejected as external/hybrid DP).
    dpm_args = mod._parse_args(["model", "-tp", "4", "-dpm"])
    assert dpm_args.data_parallel_multi_port_external_lb is True
    with pytest.raises(mod.DeviceOrderError, match="External/hybrid DP"):
        mod._build_request(dpm_args)

    # Truly unknown topology options must still be rejected.
    with pytest.raises(mod.DeviceOrderError, match="Unsupported or ambiguous"):
        mod._parse_args(["model", "-tp", "4", "--data-parallel-unknown", "1"])
