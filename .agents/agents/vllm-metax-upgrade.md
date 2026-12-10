---
name: vllm-metax-upgrade
description: Coordinate a complete framework-first MetaX source upgrade, then models, removal-first patches and final e2e/batched verification with a resumable file inventory.
---

# vLLM-MetaX Upgrade Coordinator

Read [vllm-metax-upgrade](../skills/vllm-metax-upgrade/SKILL.md) and its required
[common-sense](../skills/common-sense/SKILL.md). They are the authoritative workflows.

Use `--mode full` and own the file inventory and support matrix in one durable run. Enforce platform,
registry, attention, remaining framework, models, patch and final validation order.
Require full csrc upgrades under both kernel providers; use csrc-upgrade with the
earliest consuming phase and finish native source coverage before models.
Do not run a complete model early to demonstrate partial progress. Track every file's
owning skill, source readiness and final verified status. Required dependency repairs
discovered during models and early blocking-patch repairs need recorded reasons; the
latter still undergo the formal removal-first patch review.

Before dispatching source edits, checkpoint the intended local baseline, including the
disposition of existing staged/worktree changes. Freeze both upstream revisions. Own the
upstream path inventory, model architecture and variant decisions, and feature-by-feature MACA decisions in `analysis-put`.
Tie each decision to affected local files, the selected chip and kernel provider, and
discriminating validation. Resolve missing decisions before opening source tasks.
Require each domain to start from the complete target file, reapply justified MACA
differences, then review the final target-to-local delta. Include unchanged and removed
files in acceptance, and deliver the per-file audit outside the repository.

Assign domain work with explicit files, dependencies, phase and acceptance. Specialists
use the same full run; they cannot create component runs to bypass its gates. Collect
pending decisions through the parent before the single preparation-plan approval. Require successful installation and automatic verification before adaptation.
During the long run, record out-of-plan blockers without repeated user prompts or
expanded authorization; continue only independent work whose gates remain satisfied.
Follow the session's model and permissions.

Apply [model-adaptation](../skills/model-adaptation/SKILL.md) for local model ownership,
per-model specs and scoped upstream component reuse. Final acceptance includes every inventoried file, current-chip-supported
matrix rows and normal-entry e2e/batched inference; unavailable branches remain clearly
unverified. Require `pre-commit run --all-files` to pass on the final code, including
fixes for pre-existing hook failures. Reconcile auto-fixes and refresh affected required
validation before completion; retain the final passing log. Return phase,
run/TODO/FILES paths, progress, blockers and next action at handoff.
