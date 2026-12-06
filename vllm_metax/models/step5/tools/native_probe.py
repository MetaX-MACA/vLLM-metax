# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Check that the installed native packages provide the Step5 operators.

``torch.ops._C`` belongs to whichever extension named ``_C`` loaded last, and
this plugin loads its own extension lazily from ``vllm_metax._custom_ops``.
Probing with a bare ``import vllm`` therefore reports every Step5 operator as
missing; this script imports the plugin path first. Run it in the environment
that will serve Step5.

Usage:
    python -m vllm_metax.models.step5.tools.native_probe
    python -m vllm_metax.models.step5.tools.native_probe --assert
    python -m vllm_metax.models.step5.tools.native_probe --json /tmp/step5_native.json
"""

from __future__ import annotations

from typing import Any

import argparse
import json
import sys

MCOPLIB_TORCH_OPS = (
    "rms_norm",
    "fused_add_rms_norm",
    "fused_add_rms_norm_out",
    "static_scaled_fp8_quant",
    "step5_fused_qk_norm_rope",
    "prepare_topk_scores",
    "region_topk_ids",
)
MCOPLIB_PY_OPS = ("indexer_norm_rope", "router_bias_topk")
DEEP_GEMM_OPS = (
    "bf16_csa_compress_region",
    "fp8_paged_region_indexer_logits",
    "fp8_region_indexer_logits",
    "fp32_indexer_topk_selector_region_pack",
)
CSA_KWARGS = ("return_summary_fp32", "summary_fp32_offsets", "summary_fp8_offsets")


def _environment() -> dict:
    report: dict = {"python": sys.version.split()[0], "executable": sys.executable}
    for name in ("torch", "vllm", "vllm_metax"):
        try:
            module = __import__(name)
        except Exception as exc:  # pragma: no cover - environment dependent
            report[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
            continue
        report[name] = getattr(module, "__version__", "unknown")
        report[f"{name}_file"] = getattr(module, "__file__", None)
    try:
        from vllm.platforms import current_platform

        report["platform"] = current_platform.device_name
    except Exception as exc:  # pragma: no cover - environment dependent
        report["platform_error"] = f"{type(exc).__name__}: {exc}"
    return report


def _load_plugin_extension() -> str | None:
    try:
        import vllm_metax._custom_ops  # noqa: F401

        return None
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"{type(exc).__name__}: {exc}"


def _probe_mcoplib() -> dict:
    report: dict = {"torch_ops": {}, "python_ops": {}, "missing": []}
    try:
        import mcoplib
        import mcoplib.op as mcoplib_op
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["missing"] = list(MCOPLIB_TORCH_OPS) + [
            f"mcoplib.op.{name}" for name in MCOPLIB_PY_OPS
        ]
        return report

    report["version"] = getattr(mcoplib, "__version__", "unknown")
    report["file"] = getattr(mcoplib, "__file__", None)
    namespace = torch.ops._C
    for name in MCOPLIB_TORCH_OPS:
        present = hasattr(namespace, name)
        report["torch_ops"][name] = present
        if not present:
            report["missing"].append(name)
    for name in MCOPLIB_PY_OPS:
        present = hasattr(mcoplib_op, name)
        report["python_ops"][name] = present
        if not present:
            report["missing"].append(f"mcoplib.op.{name}")
    return report


def _probe_deep_gemm() -> dict:
    report: dict = {"ops": {}, "missing": [], "csa_kwargs_missing": []}
    try:
        import deep_gemm
    except Exception as exc:  # pragma: no cover - environment dependent
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["missing"] = list(DEEP_GEMM_OPS)
        return report

    import inspect

    report["version"] = getattr(deep_gemm, "__version__", "unknown")
    report["file"] = getattr(deep_gemm, "__file__", None)
    for name in DEEP_GEMM_OPS:
        entry = getattr(deep_gemm, name, None)
        report["ops"][name] = entry is not None
        if entry is None:
            report["missing"].append(name)
        elif name == "bf16_csa_compress_region":
            params = set(inspect.signature(entry).parameters)
            report["csa_kwargs_missing"] = [k for k in CSA_KWARGS if k not in params]
            if report["csa_kwargs_missing"]:
                report["missing"].append("bf16_csa_compress_region(kwargs)")
    return report


def _print_section(title: str, report: dict) -> None:
    print(
        f"\n[{title}] version={report.get('version', '?')} file={report.get('file', '?')}"
    )
    if report.get("error"):
        print(f"  import failed: {report['error']}")
    for name, present in report.get("torch_ops", {}).items():
        print(f"  {'OK     ' if present else 'MISSING'} torch.ops._C.{name}")
    for name, present in report.get("python_ops", {}).items():
        print(f"  {'OK     ' if present else 'MISSING'} mcoplib.op.{name}")
    for name, present in report.get("ops", {}).items():
        print(f"  {'OK     ' if present else 'MISSING'} deep_gemm.{name}")
    kwargs_missing = report.get("csa_kwargs_missing")
    if kwargs_missing:
        print(f"  MISSING csa kwargs: {', '.join(kwargs_missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe the native Step5 packages")
    parser.add_argument("--json", metavar="PATH", help="write the full report as JSON")
    parser.add_argument(
        "--assert",
        dest="gate",
        action="store_true",
        help="exit non-zero when a required symbol is missing",
    )
    args = parser.parse_args()

    report: dict[str, Any] = {"environment": _environment()}
    extension_error = _load_plugin_extension()
    report["plugin_extension"] = (
        "loaded" if extension_error is None else extension_error
    )
    report["mcoplib"] = _probe_mcoplib()
    report["deep_gemm"] = _probe_deep_gemm()

    environment = report["environment"]
    print(f"python     : {environment['python']} ({environment['executable']})")
    for name in ("vllm", "vllm_metax", "torch", "platform"):
        value = environment.get(name) or environment.get(f"{name}_error")
        print(f"{name:11s}: {value}")
    print(f"plugin _C  : {report['plugin_extension']}")

    _print_section("mcoplib", report["mcoplib"])
    _print_section("deep_gemm", report["deep_gemm"])

    missing = report["mcoplib"]["missing"] + report["deep_gemm"]["missing"]
    print(f"\nmissing symbols: {len(missing)}")
    for name in missing:
        print(f"  - {name}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"report written to {args.json}")

    if missing and args.gate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
