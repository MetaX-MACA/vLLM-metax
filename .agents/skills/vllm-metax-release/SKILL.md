---
name: vllm-metax-release
description: Coordinate vLLM-MetaX version updates across the GitHub release and same-version development branches. Covers stable release snapshots, mx/vX.Y.Z-dev sync, validation, and accompanying master documentation. Also applies to explicitly scoped single-branch releases.
---

# vLLM-MetaX release

Use the repository's [AGENTS.md](../../../AGENTS.md) for review and PR rules. Track the release branch, the GitHub Release page and assets, and the documentation PR to `master` as separate deliverables. A branch and tag can exist before a Release page is created.

A version update includes both GitHub branches for the same version. Prepare and verify each branch against its own source snapshot. A request that names just one branch can still run on its own.

| Branch in the version update | Internal source | GitHub destination |
| --- | --- | --- |
| Stable release | `origin/<complete-internal-release-branch>` | `upstream/releases/vX.Y.Z` |
| Development | `origin/mx/vX.Y.Z-dev` | `upstream/vX.Y.Z-dev` |

For example, ask for a full local preparation with this request.

```text
Use $vllm-metax-release to update vX.Y.Z.
Prepare the release and dev branches with docs and keep both candidates local.
```

## 1. Confirm the inputs before adapting

Copy the [release input sheet](assets/RELEASE_INPUT.md) into private run state. Start with its five-row summary and prefill it from the request, Git refs, and recent releases. Surface only the decisions or ambiguities that affect the requested stage. Give recommendations for real choices and use decisions the user has already made. Keep evidence details in the private record and complete them as the work reaches each stage.

For local preparation, resolve the source and the allowed edit scope first. Continue source inspection or candidate work while the date, final artifact details, or future publication permissions are pending, provided those items do not affect the work underway. Resolve a pending item when it becomes necessary, such as the confirmed date before finalizing dated release notes or the actual artifact before publishing its download command.

- Verify the remotes. In the usual workspace, `origin` is internal Gerrit and `upstream` is the public GitHub repository. Fetch the relevant refs and check that the public destination belongs to the intended repo before writing.
- Record the complete internal source branch name and SHA, the complete GitHub baseline branch name and SHA, and the exact GitHub destination branch. Use fully qualified branch names in the summary even when the baseline and destination are the same public branch. Record the previous public release tag, matching upstream vLLM ref, and public `master` SHA when they apply.
- **Stable release.** For an existing `releases/vX.Y.Z`, use its GitHub tip as the baseline. For a new release branch, the usual baseline is the same-version GitHub dev commit before the dev sync. Pin both baselines before advancing either branch. Check the stable baseline and synchronized paths for dev-only changes before publishing. For v0.30.0, the source was `origin/vLLM-metax-0.30.0_rel3.9.2`, the base was `upstream/v0.30.0-dev`, and the destination was GitHub `releases/v0.30.0`.
- **Development release.** For `origin/mx/vX.Y.Z-dev`, the destination is GitHub `vX.Y.Z-dev`. Use the current GitHub branch tip as the baseline when it exists. If creating the branch, choose the appropriate public starting branch and record its full name and SHA. Compare the internal and public trees for public-only changes that need to be preserved.
- Check for existing public release refs and open or recent overlapping work. Compare each candidate base with its internal source to plan the sync. Compare the previous public stable tag with the stable candidate to describe release changes. Use the previous public dev tip for the dev change summary.
- In a paired update, keep preparing the branch whose inputs are available if the other branch depends on a pending source or build. Record the pending branch and its blocker in the shared input sheet.
- Confirm the documentation template per destination, date precision, artifact source, and which support claims have evidence. The branch suffix, commit timestamp, and current date can differ from the published MACA version and release date.
- Confirm the requested extent of the run. A request to inspect or prepare locally permits useful local work. Push, tag publication, PR creation, and Release publication follow the user's requested scope. Record branch protection expectations and the intended publisher when external publication is in scope.

## 2. Prepare the release snapshot

Use separate worktrees for the stable and development candidates in a paired update. For a public site update, prepare another worktree from the selected GitHub `master` base. Copy the agreed source paths from the pinned internal tree. Inspect deletions and renames and preserve documented public-only files, CI, and history.

1. **Commit the source sync first.** Stage the copied tree and compare the staged source paths against the internal SHA. Keep formatting, test repairs, runtime fixes, and doc updates out of this commit. If a check fails or a hook rewrites the snapshot, record the result, restore the staged snapshot if needed, and skip the failing hooks for this local commit. Use a one-command skip such as `SKIP=<hook-id-list> git commit -s ...` when applicable. Preserve the project commit attribution and keep the repository hook configuration intact.
2. **Fix pre-commit in a new commit.** Run the checks again and put their generated edits and in-scope fixes in a separate commit. Annotate their reason and behavior impact. Review runtime fixes as substantive source changes. When the requested change scope excludes a necessary fix, report it and keep the candidate local until resolved. Keep the source sync commit intact.
3. **Commit the docs separately.** Keep the source sync, pre-commit repairs, and documentation reviewable on their own. Run the required checks on the resulting final candidate.

Review every commit that will become public for internal paths, private ticket references, credentials, and restricted artifacts, including attachments. If the raw snapshot contains restricted material, keep its exact commit private. Prepare a cleared public commit from the public base, record the disclosure differences, and retain approved technical findings. A cleanup in a later commit leaves the original content in the published history.

## 3. Update the correct documentation

- **Release branch.** Follow its existing README, compatibility table, installation guide, and versioned notes. Installation examples should select the intended public plugin ref and matching upstream vLLM ref. Keep historical notes and navigation. The file layout can differ between older release branches and `master`.
- **Development branch.** Update the docs on GitHub `vX.Y.Z-dev` to match the synchronized snapshot. Check its README, Quickstart, source installation commands, dependency baseline, and user-facing changes. Source installation should point to the public dev branch and verified vLLM counterpart. Use the development branch's layout and label development material clearly. Update stable compatibility tables or the master announcement only if those changes are separately in scope.
- **Master docs PR.** Follow recent public announce commits and the current site layout. Usually update the root `README.md`, both Quickstart languages, and the new directory under `docs/release/`. Retain the established README news format and tone. Use the confirmed date in the README and both notes, at the available precision. Use the shared deployment and installation guides in links where the site already provides them.
- **Sources for the notes.** Use the last public release as the writing and layout example. Treat internal notes as a starting draft and reconcile them with the final source SHA, including subsequent commits. Use the candidate's dependency files for source pins, wheel metadata for wheel dependencies, and the validated release image and download page for exact tags, runtime versions, and URLs. Update sample commands when their artifacts are verified. Keep unconfirmed values out of published install commands.
- **Claims.** Distinguish upstream features, plugin integration, and runtime verification. Document user-visible changes and breaking changes. Check that English and Chinese agree on versions, supported configurations, and caveats. Carry forward prior known issues with their evidence version when they have yet to be revalidated.

For a concrete example, v0.29.0 used `ae1df26a` for the release branch's install and Quickstart updates and `870e565e` for the site's separate bilingual update. Use the latest relevant precedent if the doc layout has changed.

## 4. Validate the exact candidate

When a release follows an upgrade run, read the validated commit SHAs and relevant evidence from the local upgrade records. Reuse evidence for the matching revision and configuration. Keep internal results, logs, and environment details in local, private run state. Use only public-safe validation summaries in public release notes and PR descriptions.

Record each command, result, candidate SHA, environment or artifact version, and the claims it covers in private run state. Include the following as applicable to the requested release.

- Run `git diff --check` and review the source deviations. Existing CRLF files can be checked with `git -c core.whitespace=cr-at-eol diff --check` without normalizing them.
- Run `pre-commit run --all-files` on the final candidate before pushing or opening a PR. A local source-commit skip does not carry over to this validation. Incorporate in-scope hook changes in the separate repair commit, then rerun on the final tree. Build the affected site trees with `mkdocs build --strict` and check the rendered version entry, language switches, anchors, and install links.
- Validate the build and install with the matching MetaX environment and vLLM version. Compare actual versions and wheel metadata with the candidate pins. When present, `tools/sync_maca_private.py --check` can help. Review its unresolved entries and check the artifacts directly before changing any pins.
- Select inference smoke, model, accuracy, and distributed regressions that support the intended public claims. Record the part of the work a test proves. A build on a close but different runtime dependency set, or a dummy or operator test, only supports its tested scope. Update claims or record pending checks based on the evidence.

## 5. Publish the authorized pieces and verify

- **Stable publication.** Recheck the remote destination refs and the validated candidate SHA. For a new stable release, normally create `releases/vX.Y.Z` and its authorized `vX.Y.Z` tag at the same SHA, using an atomic push when supported. For an existing release branch, verify a fast-forward update and preserve previously issued tags. If a ref already exists, compare its target and metadata first. Discuss conflicting refs before any overwrite or force-push. For an annotated tag, compare its peeled SHA with the intended release commit.
- **Development publication.** When authorized, push only the confirmed GitHub `vX.Y.Z-dev` branch. Use an explicit branch refspec and `git push --no-follow-tags`. Keep tags and GitHub Release pages out of a dev push. Inspect the workflows that apply to the candidate, including [.github/workflows/update_tag.yml](../../../.github/workflows/update_tag.yml). Older release bases may still match `v*-dev` and force-push the unsuffixed tag. Remove that trigger from the candidate before the dev push if present, and verify that the same-version tag is unchanged afterward.
- The tag workflow uses the `v*-release` pattern. GitHub branches named `releases/vX.Y.Z` require separate tag and GitHub Release publication steps when requested.
- Publish or update the documentation PR according to [AGENTS.md](../../../AGENTS.md). Fill the English [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md) as `PR_BODY.md` in private run state. For this template, run the repository's shared validator in validation mode.

    ```bash
    python .agents/skills/vllm-metax-branch-port/scripts/publish_branch_port.py \
      validate-pr-body --repo . --body-file "$run_dir/PR_BODY.md"
    ```

- Verify the published branch SHAs, stable tag SHA, Release page and assets if requested, and docs PR target and head. After the docs merge, check the site version and download links when in scope. Summarize stable and dev separately with the source SHA, published or prepared SHA, validation, and pending items. Count a paired version update as complete at the requested stage once both branches are verified or already current.
- When asked to clean up a published candidate, verify that the relevant GitHub branch contains the local tip and that the worktree is clean. Remove the worktree, then delete the local candidate branch if requested.
