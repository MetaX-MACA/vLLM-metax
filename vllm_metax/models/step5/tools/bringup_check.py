# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pre-flight check before serving Step5 on vLLM 0.33.

Run this in the image that will serve Step5, after installing vLLM 0.33 and
this plugin:

    python -m vllm_metax.models.step5.tools.bringup_check
    python -m vllm_metax.models.step5.tools.bringup_check --json /tmp/step5_bringup.json

It reports PASS / FAIL / WARN per check and exits 1 when a critical check
fails. Critical checks are the ones that make ``vllm serve`` fail during
import or model construction; WARN marks capabilities that only matter for a
specific feature (MTP, P/D, prefix caching).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import traceback

RESULTS: list[dict] = []


def _record(name: str, status: str, detail: str, critical: bool) -> None:
    RESULTS.append(
        {"check": name, "status": status, "critical": critical, "detail": detail}
    )
    print(f"[{status:4s}] {'!' if critical else ' '} {name}: {detail}")


def check(name: str, critical: bool = True):
    """Run one check; a raised exception becomes FAIL with its message."""

    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                detail = func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                _record(name, "FAIL", f"{type(exc).__name__}: {exc}", critical)
                return None
            _record(name, "PASS", detail or "ok", critical)
            return detail

        return wrapper

    return decorator


def _load_probe():
    path = pathlib.Path(__file__).with_name("step5_native_probe.py")
    spec = importlib.util.spec_from_file_location("_step5_native_probe", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description="Step5 vLLM 0.33 pre-flight check")
    parser.add_argument("--json", metavar="PATH", help="write the report as JSON")
    args = parser.parse_args()

    @check("environment")
    def _environment():
        import platform

        import torch

        detail = f"python {platform.python_version()}, torch {torch.__version__}"
        try:
            import vllm

            detail += f", vllm {vllm.__version__} ({vllm.__file__})"
        except Exception as exc:  # noqa: BLE001
            detail += f", vllm import failed: {type(exc).__name__}: {exc}"
        return detail

    @check("plugin package import")
    def _plugin_import():
        import vllm_metax

        return vllm_metax.__file__

    @check("plugin _C extension (torch.ops._C)")
    def _plugin_extension():
        probe = _load_probe()
        error = probe._load_plugin_extension()
        if error:
            raise RuntimeError(error)
        return "loaded vllm_metax._custom_ops"

    @check("mcoplib Step5 operators")
    def _mcoplib():
        probe = _load_probe()
        report = probe._probe_mcoplib()
        if report["missing"]:
            raise RuntimeError(f"missing: {', '.join(report['missing'])}")
        return f"{report.get('version', '?')}: 7 torch.ops._C + 2 mcoplib.op"

    @check("deep_gemm Step5 entry points")
    def _deep_gemm():
        probe = _load_probe()
        report = probe._probe_deep_gemm()
        if report["missing"]:
            raise RuntimeError(f"missing: {', '.join(report['missing'])}")
        return f"{report.get('version', '?')}: 4 entry points"

    @check("step5 model package import")
    def _step5_import():
        from vllm_metax.models.step5 import Step5ForCausalLM, Step5MTP

        return f"{Step5ForCausalLM.__module__}, {Step5MTP.__module__}"

    @check("step5 cache layer is an AttentionLayerBase")
    def _cache_layer():
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm_metax.models.step5.sparse_summary_cache import (
            Step5SparseSummaryCacheLayer,
        )

        if not issubclass(Step5SparseSummaryCacheLayer, AttentionLayerBase):
            raise TypeError("Step5SparseSummaryCacheLayer is not an AttentionLayerBase")
        for name in ("get_kv_cache_spec", "bind_kv_cache", "get_attn_backend"):
            if not hasattr(Step5SparseSummaryCacheLayer, name):
                raise AttributeError(f"missing {name}")
        return "get_kv_cache_spec / bind_kv_cache / get_attn_backend"

    @check("summary page geometry (block_size * 32 bytes)")
    def _page_geometry():
        import torch
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        from vllm_metax.models.step5.sparse_summary_cache import (
            step5_sparse_summary_cache_bytes_per_block,
        )

        for block_size in (128, 256):
            payload = step5_sparse_summary_cache_bytes_per_block(
                block_size=block_size,
                region_block_size=8,
                proxy_dim=256,
                num_kv_heads=1,
            )
            spec = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=payload // block_size,
                head_size_v=0,
                dtype=torch.uint8,
                tokens_per_state=1,
            )
            if spec.page_size_bytes != payload:
                raise AssertionError(
                    f"block_size={block_size}: page={spec.page_size_bytes} != payload={payload}"
                )
        return "128/256 -> page == payload"

    @check("model registry contains Step5 models")
    def _registry():
        from vllm.model_executor.models.registry import ModelRegistry

        archs = set(ModelRegistry.get_supported_archs())
        missing = [a for a in ("Step5ForCausalLM", "Step5MTP") if a not in archs]
        if missing:
            raise RuntimeError(
                f"unregistered: {missing} (the vllm.general_plugins entry point "
                "did not run; check entry_points.txt)"
            )
        return "Step5ForCausalLM, Step5MTP registered"

    @check("framework MTP proposer present", critical=False)
    def _mtp_proposer():
        from vllm.v1.spec_decode.step3p5 import Step3p5MTPProposer

        has_packer = hasattr(Step3p5MTPProposer, "_prepare_packed_inputs")
        return (
            "Step3p5MTPProposer present; _prepare_packed_inputs="
            f"{has_packer} (0.33 drops the rejection-repair packer)"
        )

    @check("framework sync-KV-load switch (A2 prerequisite)", critical=False)
    def _sync_kv_loads():
        from vllm.v1.core.sched.output import SchedulerOutput

        if "has_sync_kv_loads" not in SchedulerOutput.__dataclass_fields__:
            raise AttributeError("SchedulerOutput.has_sync_kv_loads missing")
        return "SchedulerOutput.has_sync_kv_loads"

    @check("framework connector forward hooks", critical=False)
    def _connector_hooks():
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

        names = (
            "start_load_kv",
            "finish_forward",
            "handle_preemptions",
            "reset_capture_state",
        )
        missing = [n for n in names if not hasattr(KVConnectorBase_V1, n)]
        if missing:
            raise AttributeError(f"missing {missing}")
        return ", ".join(names)

    @check("kv cache config builder keeps foreign specs", critical=False)
    def _builder():
        from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

        builder = getattr(
            DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", None
        )
        if builder is None:
            raise AttributeError("DefaultKVCacheConfigBuilder API changed")
        return "DefaultKVCacheConfigBuilder.get_kv_cache_config_from_groups"

    for probe in (
        _environment,
        _plugin_import,
        _plugin_extension,
        _mcoplib,
        _deep_gemm,
        _step5_import,
        _cache_layer,
        _page_geometry,
        _registry,
        _mtp_proposer,
        _sync_kv_loads,
        _connector_hooks,
        _builder,
    ):
        probe()

    failures = [r for r in RESULTS if r["status"] == "FAIL" and r["critical"]]
    warnings = [r for r in RESULTS if r["status"] == "FAIL" and not r["critical"]]

    print("\n== summary ==")
    print(
        f"checks: {len(RESULTS)}  critical failures: {len(failures)}  warnings: {len(warnings)}"
    )
    if failures:
        print("\nBlocking failures:")
        for item in failures:
            print(f"  - {item['check']}: {item['detail']}")
        print(
            "\nFix the native packages first (mcoplib / deep_gemm) or the vLLM "
            "version, then rerun. See vllm_metax/models/step5/SPEC.md."
        )
    elif warnings:
        print(
            "\nOnly warnings left; serving should start. Verify each warning's feature:"
        )
        for item in warnings:
            print(f"  - {item['check']}: {item['detail']}")
    else:
        print("\nAll checks passed. Start with a single-GPU dummy serve first.")

    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps({"results": RESULTS}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"report written to {args.json}")

    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # pragma: no cover - top-level safety net
        traceback.print_exc()
        sys.exit(2)
