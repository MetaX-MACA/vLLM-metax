# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Architecture decisions and their bindings to measured support rows."""

import ast
from pathlib import Path
import zipfile

PLUGIN_REGISTRY = "vllm_metax/models/__init__.py"
UPSTREAM_REGISTRIES = (
    "vllm/model_executor/models/registry.py",
    "vllm/models/registry.py",
)
SUPPORTED = {"plugin", "upstream", "shared"}
DECISIONS = SUPPORTED | {"reject", "retire", "out_of_scope", "unverified"}


def _store():
    if __package__:
        from . import state
    else:
        import state
    return state


def literal_entries(source):
    """Identify literal registry tables and register_model calls without imports."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(
            f"Cannot read model registry with the selected interpreter: {exc}"
        ) from exc
    entries = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "register_model"
        ):
            keywords = {argument.arg: argument.value for argument in node.keywords}
            key = node.args[0] if node.args else keywords.get("model_arch")
            value = node.args[1] if len(node.args) > 1 else keywords.get("model_cls")
            if (
                isinstance(key, ast.Constant)
                and isinstance(key.value, str)
                and value is not None
            ):
                entries.setdefault(key.value, set()).add(
                    ("register_model", ast.dump(value))
                )
        if not isinstance(node, (ast.AnnAssign, ast.Assign)) or not isinstance(
            node.value, ast.Dict
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            table = getattr(target, "id", "")
            if table.endswith("_MODELS"):
                for key, value in zip(node.value.keys, node.value.values):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        entries.setdefault(key.value, set()).add(
                            (table, ast.dump(value))
                        )
    return entries


def upstream_entries(git, revision):
    paths = git("ls-tree", "--name-only", "-r", revision, "--", *UPSTREAM_REGISTRIES)
    entries = {}
    for path in paths.splitlines():
        for name, bindings in literal_entries(
            git("show", f"{revision}:{path}")
        ).items():
            entries.setdefault(name, set()).update(bindings)
    return entries


def plugin_entries(state):
    path = Path(state["inputs"]["metax_source"]) / PLUGIN_REGISTRY
    names = set(literal_entries(path.read_text())) if path.is_file() else set()
    if state.get("source_manifest", {}).get(PLUGIN_REGISTRY):
        with zipfile.ZipFile(
            Path(state["run_dir"]) / "baseline/metax-source.zip"
        ) as archive:
            names.update(literal_entries(archive.read(PLUGIN_REGISTRY)))
    return names


def validate_plan(state, review, git):
    previous = upstream_entries(git, review["base"])
    target = upstream_entries(git, review["target"])
    required = plugin_entries(state) | {
        name
        for name in previous.keys() | target.keys()
        if previous.get(name) != target.get(name)
    }
    for sample in state.get("model_inventory", {}).values():
        required.update(sample.get("architectures", []))
    rows = review.get("model_variants", [])
    if not isinstance(rows, list):
        raise ValueError("model_variants must be a list")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("architecture", "variant", "decision", "reason")
        ):
            raise ValueError(
                "Each model variant needs architecture, variant, decision and reason"
            )
        key = row["architecture"], row["variant"]
        decision = row["decision"]
        if key in seen or decision not in DECISIONS:
            raise ValueError(f"Duplicate variant or unknown decision: {key}")
        seen.add(key)
        bindings = row.get("matrix_rows", {})
        if not isinstance(bindings, dict) or bool(bindings) != (
            decision in SUPPORTED | {"reject"}
        ):
            raise ValueError(
                f"Bind supported and rejected variants to acceptance rows: {key}"
            )
        for row_id, cases in bindings.items():
            if (
                not isinstance(row_id, str)
                or not row_id.strip()
                or not isinstance(cases, list)
                or bool(cases) != (decision in SUPPORTED)
                or not all(isinstance(case, str) and case.strip() for case in cases)
            ):
                raise ValueError(
                    f"Supported variants need named batched cases in each row: {key}"
                )
    missing = required - {architecture for architecture, _ in seen}
    if missing:
        raise ValueError(
            "Missing architecture decisions: " + ", ".join(sorted(missing))
        )


def worker_class(row, architecture):
    dispatch = row.get("dispatch", {})
    classes = dispatch.get("model_classes") if isinstance(dispatch, dict) else None
    return classes.get(architecture) if isinstance(classes, dict) else None


def matrix_issues(state, variant, row_id, cases, evidence):
    architecture, decision = variant["architecture"], variant["decision"]
    row = state["support_matrix"].get(row_id, {})
    expected = "unsupported" if decision == "reject" else "supported"
    label = f"{architecture}/{variant['variant']} ({row_id})"
    if row.get("status") != expected:
        return [f"{label}: missing {expected} support row"]
    if decision == "reject":
        if row["configuration"].get("architecture") != architecture:
            return [f"{label}: bind the rejected architecture in configuration"]
        return []
    implementation = worker_class(row, architecture)
    namespace = "vllm_metax." if decision == "plugin" else "vllm."
    if not isinstance(implementation, str) or not implementation.startswith(namespace):
        return [f"{label}: expected {namespace} model class in worker dispatch"]
    store = _store()
    if row.get("model_sample") and store.model_coverage.valid_skip(
        state, row["model_sample"], row["id"]
    ):
        return []
    measured = set()
    for task_id in row["tasks"]:
        if task_id not in evidence:
            evidence[task_id] = store.acceptance._current_evidence(state, task_id)
        for item in evidence[task_id]:
            if item["kind"] == "batched_test":
                report = item.get("report", item.get("origins", {}))
                measured.update(case["id"] for case in report["batched_test"]["cases"])
    missing = set(cases) - measured
    return (
        [f"{label}: missing measured cases: " + ", ".join(sorted(missing))]
        if missing
        else []
    )


def finish_issues(state):
    review = (state.get("dependency_analysis") or {}).get("upstream_review", {})
    variants = review.get("model_variants", [])
    declared = {variant["architecture"] for variant in variants}
    missing = plugin_entries(state) - declared
    issues = (
        ["Refresh model architecture decisions: " + ", ".join(sorted(missing))]
        if missing
        else []
    )
    evidence = {}
    return issues + [
        issue
        for variant in variants
        for row_id, cases in variant.get("matrix_rows", {}).items()
        for issue in matrix_issues(state, variant, row_id, cases, evidence)
    ]
