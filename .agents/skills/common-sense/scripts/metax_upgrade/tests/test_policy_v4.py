# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Scoped invalidation, mandatory local checks, model audits and baseline coverage."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from metax_upgrade import acceptance, model_coverage, planning, state as store, workflow
from metax_upgrade.tests import test_upgrade as fixtures
from metax_upgrade.tests import test_workflow as full_fixtures


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.UpgradeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.approve()
        self.fixture.task("op")
        self.fixture.task("consumer", dependency="op")
        self.fixture.task("unrelated")

    def test_contract_updates_only_touch_participants_and_consumers(self):
        state = store.load(self.fixture.run)
        before = {
            key: (store.source_signature(state, key), store.task_signature(state, key))
            for key in state["tasks"]
        }
        contract = {
            "id": "layout",
            "upstream": "confirmed-target",
            "summary": "cache layout",
            "invariants": ["block-relative indices"],
            "producer": "op",
            "consumers": ["consumer"],
        }
        store.put_contract(state, contract)
        self.assertEqual(
            before["unrelated"],
            (
                store.source_signature(state, "unrelated"),
                store.task_signature(state, "unrelated"),
            ),
        )
        self.assertNotEqual(before["op"][0], store.source_signature(state, "op"))
        self.assertNotEqual(
            before["consumer"][0], store.source_signature(state, "consumer")
        )
        store.put_contract(state, {**contract, "consumers": ["unrelated"]})
        self.assertTrue(state["tasks"]["consumer"].get("revalidation_reason"))
        self.assertTrue(state["tasks"]["unrelated"].get("revalidation_reason"))

    def test_matrix_changes_preserve_local_source_evidence(self):
        self.fixture.check()
        state = store.load(self.fixture.run)
        before = store.source_signature(state, "op")
        final_before = store.task_signature(state, "op")
        acceptance.put_matrix(
            state,
            {
                "rows": [
                    {
                        "id": "model",
                        "status": "supported",
                        "configuration": {"dtype": "bf16"},
                        "tasks": ["op"],
                        "requires": ["e2e"],
                    }
                ]
            },
        )
        self.assertEqual(before, store.source_signature(state, "op"))
        self.assertNotEqual(final_before, store.task_signature(state, "op"))
        self.assertFalse(store.missing_evidence(state, "op"))

    def test_layout_and_index_changes_need_contract_and_component_numerics(self):
        state = store.load(self.fixture.run)
        planning.put_checks(
            state,
            "op",
            {
                "changes": ["layout", "indexing"],
                "reason": "Cache byte stride and index units changed",
                "cases": ["unaligned block", "mixed prefill/decode"],
            },
        )
        self.assertTrue(
            {"static", "review", "contract", "component_numeric"}
            <= set(state["tasks"]["op"]["requires"])
        )
        with self.assertRaisesRegex(ValueError, "matching explicit"):
            planning.put_checks(
                state,
                "op",
                {
                    "changes": ["quantization"],
                    "reason": "FP8",
                    "cases": ["scales"],
                    "defer_numeric": {
                        "feature": "fp8",
                        "chip": "C5xx",
                        "reason": "unsupported",
                    },
                },
            )

    def test_matrix_change_keeps_component_closure_but_invalidates_model_closure(self):
        self.fixture.check()
        state = store.load(self.fixture.run)
        task = state["tasks"]["op"]
        task["requires"].append("closure")
        original = dict(task["evidence"][0])
        component = {
            **original,
            "kind": "closure",
            "execution_scope": "component",
            "signature": store.source_signature(state, "op"),
        }
        model = {
            **original,
            "kind": "closure",
            "execution_scope": "model",
            "signature": store.task_signature(state, "op"),
        }
        task["evidence"].extend([component, model])
        acceptance.put_matrix(
            state,
            {
                "rows": [
                    {
                        "id": "model",
                        "status": "supported",
                        "configuration": {"dtype": "fp16"},
                        "tasks": ["op"],
                        "requires": ["e2e"],
                    }
                ]
            },
        )
        store.invalidate(
            state, {"op"}, "Model matrix changed", kinds=workflow.MODEL_KINDS
        )
        self.assertFalse(component["stale"])
        self.assertTrue(model["stale"])
        self.assertNotIn("closure", store.missing_evidence(state, "op"))

    def test_global_analysis_is_required_before_source_work(self):
        state = store.load(self.fixture.run)
        state["inputs"]["mode"] = "full"
        workflow.initialize(state)
        workflow.register_task(state, "op", "framework")
        with self.assertRaisesRegex(ValueError, "global dependency"):
            workflow.assert_task_start(state, "op")

    def test_full_analysis_requires_upstream_path_coverage_and_current_target(self):
        state = store.load(self.fixture.run)
        state["inputs"]["mode"] = "full"
        workflow.initialize(state)
        plan = {
            "files": list(state["inventory"]),
            "models": [],
            "summary": "Synthetic upstream test",
            "edges": [],
            "cycles": [],
        }
        with self.assertRaisesRegex(ValueError, "Record upstream_review"):
            planning.put_analysis(state, plan)

        review = fixtures.synthetic_upstream_review(state)
        plan["upstream_review"] = {**review, "changes": []}
        with self.assertRaisesRegex(
            ValueError, "Undecided upstream paths: vllm/__init__"
        ):
            planning.put_analysis(state, plan)

        plan["upstream_review"] = {
            **review,
            "changes": [
                {
                    **review["changes"][0],
                    "decision": "adapt",
                    "local_files": ["vllm_metax/__init__.py"],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "task-owned local files"):
            planning.put_analysis(state, plan)

        plan["upstream_review"] = review
        planning.put_analysis(state, plan)
        self.assertEqual(planning.analysis_issues(state), [])
        subprocess.run(
            ["git", "-C", str(self.fixture.vllm), "checkout", "-q", review["base"]],
            check=True,
        )
        self.assertIn("selected target revision", planning.analysis_issues(state)[0])

    def test_full_feature_fallback_requires_current_probe_and_preserves_scope(self):
        state = store.load(self.fixture.run)
        state["inputs"]["mode"] = "full"
        workflow.initialize(state)
        workflow.register_task(state, "op", "framework")
        review = fixtures.synthetic_upstream_review(state)
        row = review["changes"][0]
        row.update(
            feature="HiSparse host-cache gather",
            decision="fallback",
            local_files=state["tasks"]["op"]["files"],
            validation="Force eviction and verify a host miss, refill and reuse",
        )
        plan = {
            "files": list(state["inventory"]),
            "models": [],
            "summary": "Review gather",
            "upstream_review": review,
            "edges": [],
            "cycles": [],
        }
        with self.assertRaisesRegex(ValueError, "primitive, provider and alternative"):
            planning.put_analysis(state, plan)
        probe = self.fixture.run / "gather-probe.txt"
        probe.write_text(
            "Synthetic provider probe: synchronous refill succeeds; overlap unavailable."
        )
        record = {
            "required": False,
            "primitive": "async host row gather",
            "provider": "synthetic provider v1",
            "alternative": "synchronous refill",
            "evidence_file": probe.name,
            "sha256": store.file_hash(probe),
        }
        row["capability"] = record
        planning.put_analysis(state, plan)
        self.assertEqual(planning.capability_finish_issues(state), [])
        probe.write_text("different probe")
        self.assertTrue(
            any(
                "changed capability evidence" in issue
                for issue in acceptance.validate_finish(state)
            )
        )
        record.update(required=True, sha256=store.file_hash(probe))
        planning.put_analysis(state, plan)
        self.assertEqual(planning.analysis_issues(state), [])
        self.assertTrue(
            any(
                "required capability remains fallback" in issue
                for issue in acceptance.validate_finish(state)
            )
        )
        row["decision"] = "adapt"
        with self.assertRaisesRegex(ValueError, "declare the activation row"):
            planning.put_analysis(state, plan)
        record.update(activation_row="host-cache", dispatch={"host_cache_miss": True})
        planning.put_analysis(state, plan)
        self.assertTrue(
            any(
                "missing current feature dispatch" in issue
                for issue in planning.capability_finish_issues(state)
            )
        )

    def test_component_feature_distinguishes_missing_device_from_rejection(self):
        state = store.load(self.fixture.run)
        record = {
            "required": True,
            "primitive": "rank-local merge",
            "provider": "target collective provider",
            "alternative": "two-rank reference comparison",
        }
        row = {
            "feature": "decode CP",
            "decision": "unverified",
            "reason": "Only one rank available",
            "validation": "Check rank-local indices and the merge on an uneven partition",
            "capability": record,
        }
        checks = {
            "changes": ["communication"],
            "reason": "DCP execution path",
            "cases": ["uneven partition"],
            "capability_decisions": [row],
        }
        planning.put_checks(state, "op", checks)
        self.assertTrue(
            any(
                "required capability remains unverified" in issue
                for issue in acceptance.validate_finish(state)
            )
        )
        with self.assertRaisesRegex(ValueError, "Retain required capabilities"):
            planning.put_checks(state, "op", {**checks, "capability_decisions": []})
        row["decision"] = "reject"
        with self.assertRaisesRegex(ValueError, "evidence file"):
            planning.put_checks(state, "op", checks)
        row["decision"] = "unverified"
        record.update(
            required=False,
            scope_change="Requested scope was narrowed to single-rank execution",
        )
        planning.put_checks(state, "op", checks)
        self.assertEqual(planning.capability_finish_issues(state), [])

    def test_registry_change_inside_one_file_needs_each_architecture(self):
        state = store.load(self.fixture.run)
        state["inputs"]["mode"] = "full"
        workflow.initialize(state)
        registry = self.fixture.vllm / "vllm/model_executor/models/registry.py"
        registry.parent.mkdir(parents=True)
        registry.write_text(
            '_TEXT_GENERATION_MODELS = {"Old": ("a", "Old"), "Keep": ("a", "K")}\n'
        )
        prior = fixtures.synthetic_upstream_review(state)["target"]
        registry.write_text(
            '_TEXT_GENERATION_MODELS = {"New": ("a", "New"), "Keep": ("b", "K")}\n'
        )
        subprocess.run(
            [
                "git",
                "-C",
                self.fixture.vllm,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=a@b.test",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-qam",
                "Change models",
                "--no-gpg-sign",
            ],
            check=True,
        )
        review = fixtures.synthetic_upstream_review(state)
        review.update(base=prior)
        review["changes"][0]["paths"] = [str(registry.relative_to(self.fixture.vllm))]
        plan = {
            "files": list(state["inventory"]),
            "models": [],
            "edges": [],
            "cycles": [],
            "summary": "Review architecture changes",
            "upstream_review": review,
        }
        with self.assertRaisesRegex(
            ValueError, "Missing architecture decisions: Keep, New, Old"
        ):
            planning.put_analysis(state, plan)
        review["model_variants"] = [
            {
                "architecture": arch,
                "variant": "text",
                "decision": decision,
                "reason": "Synthetic migration",
                "matrix_rows": rows,
            }
            for arch, decision, rows in [
                ("Old", "retire", {}),
                ("New", "upstream", {"new": ["text"]}),
                ("Keep", "plugin", {"keep": ["regression"]}),
            ]
        ]
        planning.put_analysis(state, plan)
        self.assertEqual(planning.analysis_issues(state), [])
        # A plugin-only alias can appear during implementation, after the initial review.
        local = self.fixture.metax / "vllm_metax/models/__init__.py"
        local.parent.mkdir(exist_ok=True)
        local.write_text(
            'ModelRegistry.register_model(model_arch="LocalAlias", model_cls="vllm_metax.models.a:K")'
        )
        self.assertIn(
            "Refresh model architecture decisions: LocalAlias",
            workflow.finish_issues(state),
        )

    def test_declared_dependency_cycles_need_a_coordinated_strategy(self):
        state = store.load(self.fixture.run)
        state["inputs"]["mode"] = "full"
        workflow.initialize(state)
        paths = list(state["inventory"])[:2]
        plan = {
            "files": list(state["inventory"]),
            "models": [],
            "summary": "Synthetic mutually dependent interfaces",
            "upstream_review": fixtures.synthetic_upstream_review(state),
            "edges": [
                {"producer": paths[0], "consumer": paths[1], "contract": "layout"},
                {"producer": paths[1], "consumer": paths[0], "contract": "metadata"},
            ],
            "cycles": [],
        }
        with self.assertRaisesRegex(ValueError, "Dependency cycle"):
            planning.put_analysis(state, plan)
        planning.put_analysis(
            state,
            {
                **plan,
                "cycles": [
                    {
                        "files": paths,
                        "strategy": "Adapt both interfaces as one coordinated source unit",
                    }
                ],
            },
        )

    def test_shared_models_apis_are_allowed_and_indirect_concrete_import_is_rejected(
        self,
    ):
        root = self.fixture.metax
        model = root / "vllm_metax/models/example.py"
        model.parent.mkdir(parents=True)
        model.write_text(
            "from vllm.model_executor.models.interfaces import SupportsPP\n"
            "from vllm.model_executor.models.utils import AutoWeightsLoader\n"
            "from vllm.models.common.ops.sequence_parallel import sp_shard\n"
            "from vllm_metax.helper import Layer\n"
        )
        helper = root / "vllm_metax/helper.py"
        helper.write_text(
            "from vllm.models.deepseek_v4 import DeepseekV4ForCausalLM\n"
            "from vllm.models.example.common.layout import Shape\n"
        )
        auditor = (
            Path(model_coverage.__file__).resolve().parents[3]
            / "model-adaptation/scripts/audit_imports.py"
        )
        command = [
            sys.executable,
            "-B",
            str(auditor),
            "--source",
            str(root),
            "--entry",
            "vllm_metax/models/example.py",
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            json.loads(result.stdout)["prohibited_imports"],
            [
                {
                    "file": "vllm_metax/helper.py",
                    "line": 1,
                    "module": "vllm.models.deepseek_v4",
                    "symbol": "DeepseekV4ForCausalLM",
                },
                {
                    "file": "vllm_metax/helper.py",
                    "line": 2,
                    "module": "vllm.models.example.common.layout",
                    "symbol": "Shape",
                },
            ],
        )
        helper.write_text("from vllm.config import VllmConfig\n")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "vllm.models.common.ops.sequence_parallel",
            json.loads(result.stdout)["public_framework_boundaries"],
        )

    def test_framework_dynamic_review_is_bound_to_the_exact_model_closure(self):
        root = self.fixture.metax
        entry = "vllm_metax/models/example/__init__.py"
        site = "vllm_metax/patch/example.py"
        model = root / entry
        model.parent.mkdir(parents=True)
        model.write_text("from vllm_metax.patch.example import install\n")
        patch = root / site
        patch.parent.mkdir()
        patch.write_text(
            "from importlib import import_module\ndef install(target):\n    return import_module(target)\n"
        )
        auditor = (
            Path(model_coverage.__file__).resolve().parents[3]
            / "model-adaptation/scripts/audit_imports.py"
        )
        command = [
            sys.executable,
            "-B",
            str(auditor),
            "--source",
            str(root),
            "--entry",
            entry,
        ]
        upstream = self.fixture.vllm
        subprocess.run(["git", "init", "-q", upstream], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                upstream,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.test",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-q",
                "--allow-empty",
                "--no-gpg-sign",
                "-m",
                "Fixture",
            ],
            check=True,
        )
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
        ).strip()

        def raw_audit():
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            return json.loads(result.stdout)

        review_file = self.fixture.run / "framework-review.json"
        reviewed_command = command + [
            "--framework-review",
            str(review_file),
            "--upstream-source",
            str(upstream),
        ]

        def declare(sites, *, target=revision):
            sources = raw_audit()["files"]
            declaration = {
                "entry": entry,
                "upstream_revision": target,
                "closure_sha256": hashlib.sha256(
                    json.dumps(sources, sort_keys=True).encode()
                ).hexdigest(),
                "sites": sites,
            }
            review_file.write_text(json.dumps(declaration))

        site_review = {
            "file": site,
            "line": 3,
            "reason": "Resolve a known framework hook.",
        }
        declare([site_review])
        result = subprocess.run(reviewed_command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        reviewed = json.loads(result.stdout)
        self.assertEqual(reviewed["dynamic_imports"], [])
        self.assertEqual(
            reviewed["reviewed_framework_dynamic_imports"][0]["file"], site
        )

        in_tree_review = model.with_name("framework-review.json")
        in_tree_review.write_text(review_file.read_text())
        result = subprocess.run(
            reviewed_command + ["--framework-review", str(in_tree_review)],
            capture_output=True,
            text=True,
        )
        self.assertIn("outside the source tree", result.stderr)

        model.write_text(
            model.read_text() + "from vllm.models.example import ConcreteModel\n"
        )
        result = subprocess.run(reviewed_command, capture_output=True, text=True)
        self.assertIn("review is stale", result.stderr)
        declare([site_review])
        result = subprocess.run(reviewed_command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            json.loads(result.stdout)["prohibited_imports"][0]["module"],
            "vllm.models.example",
        )

        declare([site_review], target="0" * 40)
        result = subprocess.run(reviewed_command, capture_output=True, text=True)
        self.assertIn("different vLLM revision", result.stderr)

        model.write_text(model.read_text() + "__import__(module_name)\n")
        declare(
            [site_review, {"file": entry, "line": 3, "reason": "Model-owned site."}]
        )
        result = subprocess.run(reviewed_command, capture_output=True, text=True)
        self.assertIn("unique framework patch sites", result.stderr)


class BaselineCoverageTests(unittest.TestCase):
    def setUp(self):
        self.fixture = full_fixtures.WorkflowTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.cli = self.fixture.cli
        self.run = self.fixture.run
        self.key = "tools/models/example-dummy"
        config = self.fixture.metax / self.key / "config.json"
        config.parent.mkdir(parents=True)
        config.write_text('{"architectures": ["ExampleForCausalLM"]}')
        self.cli("status")
        state = store.load(self.run)
        plan = self.run / "analysis.json"
        plan.write_text(
            json.dumps(
                {
                    "files": list(state["inventory"]),
                    "models": [self.key],
                    "model_contracts": {
                        self.key: {
                            "framework_interfaces": "Synthetic scalar module",
                            "cache_layout": "No cache in fixture",
                            "quantization": "No quantization in fixture",
                        }
                    },
                    "edges": [],
                    "cycles": [],
                    "summary": "Synthetic independent model",
                    "upstream_review": fixtures.synthetic_upstream_review(state),
                }
            )
        )
        self.cli("analysis-put", "--file", plan)

    def test_model_review_scopes_upstream_reuse_to_the_declared_symbol_and_entry(self):
        self.fixture.reach("models")
        upstream = self.fixture.fixture.vllm
        subprocess.run(["git", "init", "-q", upstream], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                upstream,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.test",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-q",
                "--allow-empty",
                "--no-gpg-sign",
                "-m",
                "Fixture",
            ],
            check=True,
        )
        revision = subprocess.check_output(
            ["git", "-C", upstream, "rev-parse", "HEAD"], text=True
        ).strip()
        entry, spec = self.fixture.files["models"]
        state = store.load(self.run)
        other = "vllm_metax/models/another.py"
        state["tasks"]["models"]["files"].append(other)
        store.save(self.run, state)
        root = self.fixture.metax
        module = "vllm.model_executor.models.qwen3_next"
        import_statement = f"from {module} import Qwen3NextAttention as Attention"
        (root / entry).write_text(import_statement + "\n")
        (root / other).write_text("# independent model entry\n")
        plan_file = self.run / "analysis.json"
        plan = json.loads(plan_file.read_text())
        plan["files"].append(other)
        plan["upstream_review"] = fixtures.synthetic_upstream_review(state)
        plan_file.write_text(json.dumps(plan))
        self.cli("analysis-put", "--file", plan_file)
        declaration = {
            "entry": entry,
            "file": entry,
            "symbol": module + ".Qwen3NextAttention",
            "upstream_revision": revision,
            "use": "Construct a compatible attention layer",
        }

        def write_spec(commit):
            (root / spec).write_text(
                "# Fixture\n\n## Upstream component reuse\n\n```json\n"
                + json.dumps([{**declaration, "upstream_revision": commit}])
                + "\n```\n"
            )

        write_spec(revision)
        command = ("model-review", "--id", "models", "--entry", entry, "--spec", spec)
        self.cli(*command, "--entry", other)
        checked = store.load(self.run)["tasks"]["models"]["model_review"]["audit"]
        self.assertEqual(
            checked["upstream_component_reuse"],
            [{**declaration, "spec": spec, "lines": [1]}],
        )

        (root / entry).write_text(import_statement + ", Qwen3NextForCausalLM\n")
        with self.assertRaisesRegex(ValueError, '"symbol": "Qwen3NextForCausalLM"'):
            self.cli(*command)
        for broad_import in (f"import {module} as upstream", f"from {module} import *"):
            with self.subTest(import_statement=broad_import):
                (root / entry).write_text(import_statement + "\n" + broad_import + "\n")
                with self.assertRaisesRegex(ValueError, '"line": 2'):
                    self.cli(*command)
        (root / entry).write_text(import_statement + "\n")
        (root / other).write_text(
            "from vllm_metax.models.example.model import Attention\n"
        )
        with self.assertRaisesRegex(
            ValueError, '"entry": "vllm_metax/models/another.py"'
        ):
            self.cli(*command, "--entry", other)
        write_spec("0" * len(revision))
        with self.assertRaisesRegex(ValueError, "revision differs"):
            self.cli(*command)

    def bind(self):
        state = store.load(self.run)
        row = state["support_matrix"]["models"]
        row["model_sample"] = self.key
        row["dispatch"] = {
            "model_classes": {"ExampleForCausalLM": "vllm_metax.models.example.Model"}
        }
        row["configuration"] = {
            "model_path": str(self.fixture.metax / self.key),
            "load_format": "dummy",
            "validation_mode": "dummy_smoke",
        }
        matrix = self.run / "matrix.json"
        matrix.write_text(json.dumps({"rows": list(state["support_matrix"].values())}))
        self.cli("matrix-put", "--file", matrix)
        bindings = self.run / "bindings.json"
        bindings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "id": self.key,
                            "spec": self.fixture.files["models"][1],
                            "matrix_rows": ["models"],
                        }
                    ]
                }
            )
        )
        self.cli("model-bind", "--file", bindings)

    def test_first_port_can_bind_upstream_sample_without_local_spec(self):
        state = store.load(self.run)
        plan_file = self.run / "analysis.json"
        plan = json.loads(plan_file.read_text())
        decision = plan["upstream_review"]["model_variants"][0]
        decision["decision"] = "upstream"
        plan_file.write_text(json.dumps(plan))
        self.cli("analysis-put", "--file", plan_file)
        key = "ExampleForCausalLM"
        row = state["support_matrix"]["models"]
        row.update(
            model_sample=self.key,
            dispatch={"model_classes": {key: "vllm.models.example.Example"}},
        )
        row["configuration"] = {"model_path": self.key, "validation_mode": "accuracy"}
        matrix = self.run / "matrix.json"
        matrix.write_text(json.dumps({"rows": list(state["support_matrix"].values())}))
        self.cli("matrix-put", "--file", matrix)
        bindings = self.run / "bindings.json"
        bindings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "id": self.key,
                            "upstream_architecture": key,
                            "matrix_rows": ["models"],
                        }
                    ]
                }
            )
        )
        self.cli("model-bind", "--file", bindings)
        state = store.load(self.run)
        self.assertEqual(
            state["model_inventory"][self.key]["upstream_architecture"], key
        )
        state["support_matrix"]["models"]["dispatch"] = {}
        self.assertIn(
            "Refresh upstream model binding: " + self.key,
            model_coverage.finish_issues(state),
        )

    def test_unbound_model_sample_blocks_completion(self):
        state = store.load(self.run)
        self.assertIn(self.key, state["model_inventory"])
        self.assertTrue(
            any("not bound" in value for value in model_coverage.finish_issues(state))
        )

    def test_resource_skip_never_waives_local_checks_and_stales_with_evidence(self):
        self.fixture.reach("validation")
        self.bind()
        evidence = self.run / "gpu-inventory.txt"
        evidence.write_text("Synthetic inventory: 1 GPU available, 2 required\n")
        with self.assertRaisesRegex(ValueError, "real GPU-count or VRAM deficit"):
            self.cli(
                "model-skip",
                "--id",
                self.key,
                "--reason-code",
                "insufficient_gpus",
                "--required",
                "1",
                "--available",
                "2",
                "--evidence-file",
                evidence,
                "--note",
                "Not a deficit",
            )
        self.cli(
            "model-skip",
            "--id",
            self.key,
            "--reason-code",
            "insufficient_gpus",
            "--required",
            "2",
            "--available",
            "1",
            "--evidence-file",
            evidence,
            "--note",
            "Synthetic two-rank case cannot fit on one GPU",
        )
        state = store.load(self.run)
        self.assertTrue(model_coverage.valid_skip(state, self.key, "models"))
        self.assertFalse(model_coverage.valid_skip(state, self.key, "another-variant"))
        self.assertFalse(
            {"e2e", "batched_test"} & set(store.missing_evidence(state, "models"))
        )
        for phase in self.fixture.files:
            self.cli("task-set", "--id", phase, "--status", "done")
        self.cli("finish")
        state = store.load(self.run)
        self.assertTrue(state["completed_at"])
        self.assertEqual(state["model_inventory"][self.key]["status"], "skipped")
        evidence.write_text("Resource inventory changed\n")
        self.assertFalse(model_coverage.valid_skip(state, self.key))
        self.assertTrue(model_coverage.finish_issues(state))
        self.assertIn("e2e", store.missing_evidence(state, "models"))

    def test_model_review_is_required_and_spec_changes_close_source_gate(self):
        self.fixture.reach("models")
        with self.assertRaisesRegex(ValueError, "model spec"):
            self.fixture.check("models")
        self.fixture.implement("models")
        state = store.load(self.run)
        self.assertFalse(model_coverage.review_issues(state, "models"))
        (self.fixture.metax / self.fixture.files["models"][1]).write_text(
            "Changed model difference spec\n"
        )
        self.assertTrue(model_coverage.review_issues(state, "models"))
        self.assertFalse(workflow.source_ready(state, "models"))

    def test_every_bound_sample_needs_its_own_current_e2e_and_batched_result(self):
        self.fixture.reach("validation")
        self.bind()
        self.assertEqual(
            self.fixture.check("models", "e2e", "model", self.fixture.report_code()), 0
        )
        self.assertTrue(model_coverage.finish_issues(store.load(self.run)))
        self.assertEqual(
            self.fixture.check(
                "models", "batched_test", "model", self.fixture.report_code()
            ),
            0,
        )
        state = store.load(self.run)
        self.assertFalse(model_coverage.finish_issues(state))
        self.assertEqual(state["model_inventory"][self.key]["status"], "passed")
        (self.fixture.metax / self.key / "config.json").write_text(
            '{"architectures": ["ModifiedModel"]}'
        )
        self.cli("status")
        state = store.load(self.run)
        self.assertTrue(model_coverage.finish_issues(state))
        self.assertEqual(state["model_inventory"][self.key]["status"], "pending")
