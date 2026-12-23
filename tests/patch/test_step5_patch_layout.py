# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Step5 patch layer: directory ownership, activation and audit registration.

These checks pin the layout rules from ``vllm_metax/patch/README.md`` so a
future move cannot silently drop a patch's activation or its AUDIT row. They
are static: no vLLM import is needed, so they run before the extension loads.
"""

from __future__ import annotations

import re
from pathlib import Path

PATCH_ROOT = Path(__file__).resolve().parents[2]
METAX = PATCH_ROOT / "vllm_metax"

# module path -> (activation __init__ relative to vllm_metax, audit needle)
EXPECTED = {
    f"patch/models/{module}.py": (
        "patch/models/step5.py",
        f"models/{module}.py",
    )
    for module in (
        "step5_handoff",
        "step5_side_storage_profile",
        "step5_summary_cache",
    )
}

# paths that must no longer exist after the directory moves
RETIRED = ("patch/enhancement/step5_side_storage_profile.py",)


def test_modules_live_in_their_owned_directory() -> None:
    for rel in EXPECTED:
        assert (METAX / rel).is_file(), f"missing {rel}"


def test_retired_paths_are_gone() -> None:
    for rel in RETIRED:
        assert not (METAX / rel).exists(), f"{rel} should have moved"


def test_every_patch_module_is_activated() -> None:
    for rel, (init_rel, _) in EXPECTED.items():
        module = Path(rel).stem
        init_text = (METAX / init_rel).read_text(encoding="utf-8")
        assert re.search(rf"from \. import [^\n]*\b{module}\b", init_text), (
            f"{module} is not imported by {init_rel}"
        )


def test_every_module_is_registered_in_audit() -> None:
    audit = (METAX / "patch/AUDIT.md").read_text(encoding="utf-8")
    for _, needle in EXPECTED.values():
        assert needle in audit, f"AUDIT.md does not mention {needle}"
