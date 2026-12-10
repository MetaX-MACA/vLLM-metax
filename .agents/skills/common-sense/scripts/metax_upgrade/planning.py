# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Recorded dependency analysis and change-specific component obligations."""

from copy import deepcopy
from pathlib import Path
import regex as re
import subprocess

if __package__:
    from . import api_contracts, model_variants
else:
    import api_contracts
    import model_variants

NUMERICAL = {"layout", "quantization", "indexing", "numerics", "communication"}
CHANGES = NUMERICAL | {"api", "dispatch", "lifecycle", "none"}
UPSTREAM_DECISIONS = {
    "upstream",
    "adapt",
    "fallback",
    "reject",
    "unverified",
    "out_of_scope",
}


def _store():
    if __package__:
        from . import state
    else:
        import state
    return state


def _upstream_git(state, *args):
    root = Path(state["inputs"]["vllm_source"])
    if not (root / ".git").exists():
        raise ValueError(
            "Full upgrade analysis needs the selected upstream Git checkout"
        )
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot verify upstream review range: {exc}") from exc


def _activation_issue(state, feature, record, final):
    row_id = record.get("activation_row")
    expected = record.get("dispatch")
    if (
        not isinstance(row_id, str)
        or not row_id.strip()
        or not isinstance(expected, dict)
        or not expected
    ):
        return f"{feature}: declare the activation row and observable feature dispatch"
    if not final:
        return None
    row = state.get("support_matrix", {}).get(row_id, {})
    acceptance = _store().acceptance
    if row.get("status") == "supported" and acceptance._matches(
        expected, row.get("dispatch")
    ):
        for task_id in row["tasks"]:
            for evidence in acceptance._current_evidence(state, task_id):
                report = evidence.get("report", evidence.get("origins"))
                if (
                    evidence["kind"] in acceptance.REPORT_KINDS | {"contract"}
                    and isinstance(report, dict)
                    and acceptance._matches(expected, report.get("dispatch"))
                ):
                    return None
    return f"{feature}: missing current feature dispatch evidence for {row_id}"


def _keep_required(previous, current):
    """A plan replacement must account for previously declared requirements."""
    required = {
        row["feature"]
        for row in previous
        if (row.get("capability") or {}).get("required") is True
    }
    for row in current:
        record = row.get("capability") or {}
        if record.get("required") is True or (
            record.get("required") is False
            and isinstance(record.get("scope_change"), str)
            and record["scope_change"].strip()
        ):
            required.discard(row["feature"])
    if required:
        raise ValueError(
            "Retain required capabilities or record the changed scope: "
            + ", ".join(sorted(required))
        )


def capability_issues(state, rows, *, final=False):
    """Validate feature dispositions without running candidate code."""
    if not isinstance(rows, list):
        return ["Capability decisions must be a list"]
    errors = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in ("feature", "decision", "reason", "validation")
            )
            or row["decision"] not in UPSTREAM_DECISIONS
        ):
            errors.append(
                "Each upstream change needs a feature, MACA decision, reason and validation"
            )
            continue
        feature, decision = row["feature"], row["decision"]
        record = row.get("capability")
        if record is not None and (
            not isinstance(record, dict) or type(record.get("required")) is not bool
        ):
            errors.append(f"{feature}: capability needs a boolean required field")
            continue
        if decision not in {"fallback", "reject", "unverified"}:
            if record and record["required"]:
                if decision == "out_of_scope":
                    errors.append(f"{feature}: required capability marked out of scope")
                else:
                    issue = _activation_issue(state, feature, record, final)
                    if issue:
                        errors.append(issue)
            continue
        if (
            not isinstance(record, dict)
            or type(record.get("required")) is not bool
            or any(
                not isinstance(record.get(field), str) or not record[field].strip()
                for field in ("primitive", "provider", "alternative")
            )
        ):
            errors.append(
                f"{feature}: record required scope, primitive, provider and alternative for {decision}"
            )
            continue
        if final and record["required"]:
            errors.append(f"{feature}: required capability remains {decision}")
        if decision == "unverified":
            continue
        relative = record.get("evidence_file")
        if (
            not isinstance(relative, str)
            or not relative.strip()
            or Path(relative).is_absolute()
        ):
            errors.append(f"{feature}: supply a run-relative capability evidence file")
            continue
        root = Path(state["run_dir"]).resolve()
        try:
            path = (root / relative).resolve()
            matches = (
                path.is_relative_to(root)
                and path.is_file()
                and path.stat().st_size > 0
                and _store().file_hash(path) == record.get("sha256")
            )
        except (OSError, RuntimeError, ValueError):
            matches = False
        if not matches:
            errors.append(
                f"{feature}: missing or changed capability evidence for {decision}"
            )
    return errors


def capability_finish_issues(state):
    if state["inputs"]["mode"] == "full":
        review = (state.get("dependency_analysis") or {}).get("upstream_review", {})
        return capability_issues(state, review.get("changes", []), final=True)
    return [
        f"{task_id}: {issue}"
        for task_id, task in state["tasks"].items()
        for issue in capability_issues(
            state,
            task.get("local_checks", {}).get("capability_decisions", []),
            final=True,
        )
    ]


def _validate_upstream_review(state, review):
    if not isinstance(review, dict):
        raise ValueError("Record upstream_review before starting a full upgrade")
    base, target = review.get("base"), review.get("target")
    if (
        any(
            not isinstance(revision, str)
            or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) is None
            for revision in (base, target)
        )
        or base == target
    ):
        raise ValueError(
            "Upstream review needs distinct full base and target commit IDs"
        )
    if _upstream_git(state, "rev-parse", "--verify", "HEAD^{commit}").strip() != target:
        raise ValueError(
            "Upstream review target must match the selected upstream checkout"
        )
    if (
        _upstream_git(state, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
        != base
    ):
        raise ValueError("Upstream review base must be an upstream commit ID")
    if _upstream_git(state, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Review against a clean upstream checkout")
    # Enumerate both sides of moves, so obsolete and target-only paths are visible.
    changed = set(
        _upstream_git(
            state, "diff", "--name-only", "--no-renames", "-z", base, target, "--"
        ).split("\0")
    ) - {""}
    rows = review.get("changes")
    issues = capability_issues(state, rows)
    if issues:
        raise ValueError("; ".join(issues))
    previous = (state.get("dependency_analysis") or {}).get("upstream_review", {})
    _keep_required(previous.get("changes", []), rows)
    inventory = state["inventory"]
    covered = set()
    for row in rows:
        paths, local = row.get("paths"), row.get("local_files")
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(path, str) and path in changed for path in paths)
            or not isinstance(local, list)
            or not all(
                isinstance(path, str) and inventory.get(path, {}).get("tasks")
                for path in local
            )
            or (not local and row["decision"] not in {"upstream", "out_of_scope"})
        ):
            raise ValueError(
                "Upstream decisions need changed upstream paths and task-owned local files"
            )
        covered.update(paths)
    if missing := changed - covered:
        raise ValueError("Undecided upstream paths: " + ", ".join(sorted(missing)))

    model_variants.validate_plan(
        state, review, lambda *args: _upstream_git(state, *args)
    )


def put_analysis(state, document):
    files = document.get("files")
    inventory = state["inventory"]
    if (
        not isinstance(files, list)
        or not all(isinstance(p, str) for p in files)
        or not set(inventory) <= set(files)
    ):
        raise ValueError("Dependency analysis must cover the entire file inventory")
    if not isinstance(document.get("summary"), str) or not document["summary"].strip():
        raise ValueError("Dependency analysis needs a reviewed contract summary")
    models = document.get("models", [])
    if (
        not isinstance(models, list)
        or not all(isinstance(p, str) for p in models)
        or not set(state.get("model_inventory", {})) <= set(models)
    ):
        raise ValueError("Dependency analysis must include every baseline model sample")
    contracts = document.get("model_contracts", {})
    if not isinstance(contracts, dict) or any(
        not isinstance(contracts.get(model), dict)
        or any(
            not isinstance(contracts[model].get(field), str)
            or not contracts[model][field].strip()
            for field in ("framework_interfaces", "cache_layout", "quantization")
        )
        for model in state.get("model_inventory", {})
    ):
        raise ValueError(
            "Review framework interfaces, cache layout and quantization for every baseline model before framework edits"
        )
    edges = document.get("edges")
    if not isinstance(edges, list):
        raise ValueError(
            "Dependency analysis needs edges (an empty graph needs a justification in summary)"
        )
    for edge in edges:
        if (
            not isinstance(edge, dict)
            or edge.get("producer") not in inventory
            or edge.get("consumer") not in inventory
            or not isinstance(edge.get("contract"), str)
            or not edge["contract"].strip()
        ):
            raise ValueError(
                "Each dependency edge needs inventoried producer/consumer files and a contract"
            )
    cycles = document.get("cycles")
    if not isinstance(cycles, list):
        raise ValueError(
            "Dependency analysis must declare cycles and coordinated handling"
        )
    for cycle in cycles:
        if (
            not isinstance(cycle, dict)
            or not cycle.get("files")
            or not set(cycle["files"]) <= set(inventory)
            or not cycle.get("strategy")
        ):
            raise ValueError(
                "Each dependency cycle needs files and a coordinated strategy"
            )
    graph = {path: set() for path in inventory}
    for edge in edges:
        graph[edge["producer"]].add(edge["consumer"])
    reachable = {}
    for start in graph:
        seen, pending = set(), list(graph[start])
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node] - seen)
        reachable[start] = seen
    for start in graph:
        if start in reachable[start]:
            group = {node for node in reachable[start] if start in reachable[node]}
            if not any(group <= set(cycle["files"]) for cycle in cycles):
                raise ValueError(
                    "Dependency cycle needs a coordinated strategy: "
                    + ", ".join(sorted(group))
                )
    if state["inputs"]["mode"] == "full":
        _validate_upstream_review(state, document.get("upstream_review"))
    # Retain history; expected source port edits do not invalidate the planning record.
    state.setdefault("analysis_history", []).append(state.get("dependency_analysis"))
    state["dependency_analysis"] = {
        **deepcopy(document),
        "environment": state["environment"]["fingerprint"],
        "model_configs": {
            key: row["config_hash"]
            for key, row in state.get("model_inventory", {}).items()
        },
    }
    if state["inputs"]["mode"] == "full":
        state["dependency_analysis"]["upstream_review"].setdefault("model_variants", [])
    state["completed_at"] = None


def analysis_issues(state):
    if state["inputs"]["mode"] != "full":
        return []
    document = state.get("dependency_analysis", {})
    if not document:
        return [
            "Complete global dependency/model-contract analysis with analysis-put before adaptation"
        ]
    review = document.get("upstream_review")
    if not review:
        return ["Record upstream changes and MACA decisions with analysis-put"]
    if "model_variants" not in review and (
        state.get("model_inventory")
        or model_variants.PLUGIN_REGISTRY in state["inventory"]
        or any(
            set(change["paths"]) & set(model_variants.UPSTREAM_REGISTRIES)
            for change in review["changes"]
        )
    ):
        return ["Refresh model architecture decisions with analysis-put"]
    try:
        target = _upstream_git(state, "rev-parse", "--verify", "HEAD^{commit}").strip()
    except ValueError as exc:
        return [str(exc)]
    if target != review.get("target"):
        return ["Recheck upstream changes for the selected target revision"]
    if document.get("environment") != state["environment"]["fingerprint"]:
        return [
            "Recheck dependency/model contracts for the changed confirmed environment"
        ]
    if document.get("model_configs", {}) != {
        key: row["config_hash"] for key, row in state.get("model_inventory", {}).items()
    }:
        return [
            "Recheck dependency/model contracts for changed model sample configurations"
        ]
    missing = set(state["inventory"]) - set(document.get("files", []))
    missing_models = set(state.get("model_inventory", {})) - set(
        document.get("models", [])
    )
    return (
        [
            "Update dependency analysis for added files/models: "
            + ", ".join(sorted(missing | missing_models))
        ]
        if missing or missing_models
        else []
    )


def put_checks(state, task_id, document):
    task = state["tasks"][task_id]
    changes = document.get("changes")
    if (
        not isinstance(changes, list)
        or not changes
        or not all(isinstance(v, str) and v in CHANGES for v in changes)
        or ("none" in changes and len(changes) != 1)
    ):
        raise ValueError(
            "Declare semantic change kinds; none cannot accompany another kind"
        )
    if not isinstance(document.get("reason"), str) or not document["reason"].strip():
        raise ValueError("Local check selection needs a reviewed reason")
    if "capability_decisions" in document:
        if state["inputs"]["mode"] == "full":
            raise ValueError("Record full-run capability decisions in analysis-put")
        issues = capability_issues(state, document["capability_decisions"])
        if issues:
            raise ValueError("; ".join(issues))
    if state["inputs"]["mode"] != "full":
        _keep_required(
            (task.get("local_checks") or {}).get("capability_decisions", []),
            document.get("capability_decisions", []),
        )
    replacement_apis = api_contracts.definitions(task, document)
    required = {"static", "review"}
    if set(changes) - {"none"} or replacement_apis:
        required.add("contract")
    if set(changes) & NUMERICAL:
        required.add("component_numeric")
    if set(changes) - {"none"} and not document.get("cases"):
        raise ValueError("Semantic changes need discriminating component cases")
    defer = document.get("defer_numeric")
    if defer:
        matches = [
            row
            for row in state.get("workflow", {}).get("unverified", [])
            if row.get("feature") == defer.get("feature")
            and row.get("chip") == defer.get("chip")
            and set(task["files"]) <= set(row.get("files", []))
        ]
        if (
            "component_numeric" not in required
            or not matches
            or not defer.get("reason")
        ):
            raise ValueError(
                "Numerical deferral needs a matching explicit unavailable-chip coverage record"
            )
    store = _store()
    store.invalidate(state, {task_id}, "Component check policy updated")
    task["local_checks"] = {
        **deepcopy(document),
        "required": sorted(required),
        "environment": state["environment"]["fingerprint"],
    }
    task["requires"] = sorted(set(task["requires"]) | required)


def deferred_kinds(state, task_id):
    task = state["tasks"][task_id]
    checks = task.get("local_checks", {})
    defer = checks.get("defer_numeric")
    if not defer or checks.get("environment") != state["environment"]["fingerprint"]:
        return set()
    for row in state.get("workflow", {}).get("unverified", []):
        if (
            row.get("feature") == defer.get("feature")
            and row.get("chip") == defer.get("chip")
            and set(task["files"]) <= set(row.get("files", []))
        ):
            return {"component_numeric"}
    return set()


def source_issues(state, task_id):
    task = state["tasks"][task_id]
    issues = api_contracts.source_issues(task)
    if state["inputs"]["mode"] != "full" and task.get("phase") != "models":
        return issues
    if task["files"] and not task.get("local_checks"):
        issues.append(
            "Classify source changes and required component checks with checks-put"
        )
    checks = task.get("local_checks", {})
    if checks and not set(checks["required"]) <= set(task["requires"]):
        issues.append("Required component evidence is missing from task acceptance")
    return issues
