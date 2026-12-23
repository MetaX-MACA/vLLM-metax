# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Capabilities a KV transfer connector can declare about itself.

A connector that implements the paged-tail P/D contract (it owns the raw-tail
slot map and the CSA restore boundary) declares that in its own package or
module, so this module carries no per-connector knowledge.
"""

from __future__ import annotations

import importlib

#: Set this to ``True`` in a connector package or module that owns the contract.
OWNS_PAGED_TAIL_CONTRACT = "OWNS_PAGED_TAIL_CONTRACT"

#: Optional: the connector name the package implements.
_CONNECTOR_ATTR = "CONNECTOR"


def _import(module_path: str):
    try:
        return importlib.import_module(module_path)
    except Exception:
        return None


def connector_owns_paged_tail(config) -> bool:
    """Whether the configured connector implements the paged-tail P/D contract."""
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None:
        return False
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if not module_path:
        return False

    module = _import(module_path)
    package = _import(module_path.rsplit(".", 1)[0]) if "." in module_path else None
    owners = [m for m in (module, package) if m is not None]
    if not any(getattr(m, OWNS_PAGED_TAIL_CONTRACT, False) for m in owners):
        return False

    declared = None
    for owner in owners:
        declared = getattr(owner, _CONNECTOR_ATTR, None)
        if declared:
            break
    return declared is None or getattr(transfer, "kv_connector", None) == declared
