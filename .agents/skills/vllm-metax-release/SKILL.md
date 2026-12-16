---
name: vllm-metax-release
description: Coordinate vLLM-MetaX version updates across the GitHub release and same-version development branches. Covers stable release snapshots, mx/vX.Y.Z-dev sync, validation, local GitHub Release notes for manual publication, and accompanying master documentation. Also use for standalone release note drafts, bilingual release documentation and release templates.
---

# vLLM-MetaX release

Follow [AGENTS.md](../../../AGENTS.md#user-approval-for-every-push) for every push. Prepare local commits for review. Track the stable branch, tag, development branch, GitHub Release notes and documentation PR to `master` separately. **The user creates and publishes the GitHub Release manually.** Supply the notes locally. Never create or edit a Release, save a remote draft or upload assets, including through a workflow.

For a writing-only request, use the [release note templates](#release-note-templates) with the confirmed refs and artifacts. Drafting notes or maintaining templates does not start a branch sync, publication or PR.

A version update includes both GitHub branches for the same version. Prepare and verify each branch against its own source snapshot. A request that names just one branch can still run on its own.

| Branch in the version update | Internal source | GitHub destination |
| --- | --- | --- |
| Stable release | `origin/<complete-internal-release-branch>` | `upstream/releases/vX.Y.Z` |
| Development | `origin/mx/vX.Y.Z-dev` | `upstream/vX.Y.Z-dev` |

## Release note templates

| Output | Starting point | Destination |
| --- | --- | --- |
| Short GitHub Release | [Title and body](assets/GITHUB_RELEASE.md) | Give the user the title and tag separately and save only the body in `$run_dir/GITHUB_RELEASE.md` |
| Bilingual release notes | [English](assets/RELEASE_NOTES.en.md) and [Chinese](assets/RELEASE_NOTES.zh.md) | `docs/release/<version>/{en,zh}.md` on each requested documentation branch |
| Private inputs, evidence and per-push review | [Release input sheet](assets/RELEASE_INPUT.md) | Private run directory |
| Master docs PR | [Repository PR template](../../../.github/PULL_REQUEST_TEMPLATE.md) | `$run_dir/PR_BODY.md`, validated in step 5 |

### Short GitHub Release

Use the [v0.32.0 announcement](https://github.com/MetaX-MACA/vLLM-metax/releases/tag/v0.32.0) as a style example. Read the published text when revising an existing release so manual edits survive.

1. Use the plugin tag as the default title. Remove the template heading from the body. Open with the matching upstream vLLM release and confirmed date. Use `vX.Y.Z` for tags and `X.Y.Z` for versions in paths and dependency tables. Keep plugin and upstream versions independent.
2. Repeat the template bullet for each distinct user-facing change. Group related changes and lead with the most important ones. There is no minimum or maximum count. Remove the template comment before sharing. Give each a short bold topic and a sentence describing the affected path, condition and new behavior. For example, “Eligible single-token FP32 gates use a Triton matrix-vector kernel.” Explain required migration steps prominently if behavior breaks compatibility.
3. Finish with one line of public links separated by ` · `. Match the image label to the confirmed artifact. Check links against the actual document revision. A tag can predate documentation fixes on the stable branch. If so, use a verified corrected public ref and record the choice privately. Never move a tag to fix a link.
4. Omit unconfirmed fields, empty bullets and unavailable links with their separators. Remove the date sentence if the month is unknown. Keep known issues, failure counts and private evidence out of public notes. Check the final Markdown for leftover `{{...}}`, duplicate titles and stale links.

### Bilingual documentation

Use the same confirmed version, release date precision, comparison tag, image and feature scope in both languages. Localize the prose and date. Repeat the main change bullet as needed, keeping the same topics in both languages. Repeat rows for actual source dependencies and affected models. Include configuration names, defaults, compatibility constraints and concrete upgrade steps where relevant. Drop inapplicable sections in both languages and renumber the rest. Match the language switch and guide paths to each destination tree.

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
- Confirm which deliverables to prepare. Record branch protection and any local-only instructions. A request to release a version defines scope only. Leave push approvals pending until the user has reviewed the exact local commits.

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
- **Homepage announcement.** Preserve previous entries. Vary the emoji and use a short, playful line. Preserve the user's wording verbatim. Use the confirmed month in the existing format.

    ```markdown
    - [{{year}}/{{month}}] Released vllm-metax **{{plugin_tag}}** {{emoji}} — aligned with vLLM *{{vllm_tag}}*. {{playful_line}}
    ```

- **Quickstart.** Where both languages include [releases.inc.md](../../../docs/getting_started/quickstart/releases.inc.md), add one shared row. Follow the destination's column order on older branches.

    ```markdown
    | {{plugin_tag}} | {{maca_version}} | {{mcoplib_version}} | [vllm-metax:{{version}}]({{image_url}}) |
    ```

- **Image links.** Prefer the user-confirmed package URL, such as [the v0.32.0 PyTorch 2.10 package](https://developer.metax-tech.com/softnova/docker?package_name=vllm-metax:0.32.0-torch2.10). Pair it with `PyTorch 2.10` in that example. A Python-filtered listing needs its own verified label and URL. Never infer a new package from the previous release. Check all target-version links across the announcement and docs, preserving any deliberate user edits and flagging discrepancies.
- **Sources for the notes.** Use the last public release as the writing and layout example. Treat internal notes as a starting draft and reconcile them with the final source SHA, including subsequent commits. Use the candidate's dependency files for source pins, wheel metadata for wheel dependencies, and the validated release image and download page for exact tags, runtime versions, and URLs. Update sample commands when their artifacts are verified. Keep unconfirmed values out of published install commands.
- **Claims.** Distinguish upstream features, plugin integration, and runtime verification. Document user-visible changes and breaking changes. Check that English and Chinese agree on versions, supported configurations, and caveats. Track unresolved issues and the version of their evidence in the private validation report. Omit Known Issues sections and regression failure summaries from both languages of the release notes.

For a concrete example, v0.29.0 used `ae1df26a` for the release branch's install and Quickstart updates and `870e565e` for the site's separate bilingual update. Use the latest relevant precedent if the doc layout has changed.

## 4. Validate the exact candidate

When a release follows an upgrade run, read the validated commit SHAs and relevant evidence from the local upgrade records. Reuse evidence for the matching revision and configuration. Keep internal results, logs, and environment details in local, private run state. Use only public-safe validation summaries in public release notes and PR descriptions.

Record each command, result, candidate SHA, environment or artifact version, and the claims it covers in private run state. Include the following as applicable to the requested release.

- Run `git diff --check` and review the source deviations. Existing CRLF files can be checked with `git -c core.whitespace=cr-at-eol diff --check` without normalizing them.
- Run `pre-commit run --all-files` on the final candidate before pushing or opening a PR. A local source-commit skip does not carry over to this validation. Incorporate in-scope hook changes in the separate repair commit, then rerun on the final tree. Build the affected site trees with `mkdocs build --strict` and check the rendered version entry, language switches, anchors, and install links.
- Validate the build and install with the matching MetaX environment and vLLM version. Compare actual versions and wheel metadata with the candidate pins. When present, `tools/sync_maca_private.py --check` can help. Review its unresolved entries and check the artifacts directly before changing any pins.
- Select inference smoke, model, accuracy, and distributed regressions that support the intended public claims. Record the part of the work a test proves. A build on a close but different runtime dependency set, or a dummy or operator test, only supports its tested scope. Update claims or record pending checks based on the evidence.
- If regressions fail, report the counts, affected behavior and risks to the user in the private validation summary. Keep runtime changes and test repairs out of a documentation update. Get a separate decision on fixes or proceeding with documented failures. A decision to keep the original runtime does not authorize a push.

## 5. Hand off release notes and local commits

- For a stable release, hand off the [short GitHub Release](#short-github-release) as copy-ready English Markdown with the proposed title and tag. Share the local file or paste the body for manual publication.
- Report each local branch, worktree, final SHA, diff summary, validation and pending items. Include a local review command. Stop here for local review unless the user explicitly approves a specific remote operation.
- When a docs PR is in scope, prepare the English [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md) as `PR_BODY.md` in private run state. Follow [AGENTS.md](../../../AGENTS.md) and run the shared validator locally.

    ```bash
    python .agents/skills/vllm-metax-branch-port/scripts/publish_branch_port.py \
      validate-pr-body --repo . --body-file "$run_dir/PR_BODY.md"
    ```

## 6. Verify and perform only individually approved operations

1. Inspect workflows for the exact candidate and destination, including [update_tag.yml](../../../.github/workflows/update_tag.yml). Patterns such as `v*-dev` and `v*-release` can trigger a forced tag update or automatic Release creation. If a workflow would publish a Release, or if a dev push would create or move a stable tag, stop and explain the conflict. Do not change workflows or push temporary branches to publish a Release. Explain the effects of any proposed CI change and obtain separate approval before editing it.
2. Before **each** push, show the final SHA, logical remote, exact refs and effects, then wait for explicit user approval. Recheck the candidate and destination before executing. If either changed or the push needs a retry, ask again. Use explicit refspecs and `--no-follow-tags`.
3. **Stable branch and tag.** For a new release, an atomic push is eligible only if the user approved both `releases/vX.Y.Z` and `vX.Y.Z` together at the same commit. Never silently fall back to separate pushes. Check existing refs first, fast-forward an existing branch and preserve issued tags. Verify the remote branch and peeled tag SHAs after publication.
4. **Development branch.** Push only the approved `vX.Y.Z-dev` branch. Verify its SHA and that the same-version tag is unchanged.
5. **Master docs PR.** Obtain approval for the docs branch push and separately for creating or updating the PR. Verify the approved PR head and `master` base. After merge, check the site version and links when in scope. Report which refs were pushed, which remain local and which notes were handed to the user.

- When asked to clean up a published candidate, verify that the relevant GitHub branch contains the local tip and that the worktree is clean. Remove the worktree, then delete the local candidate branch if requested.
