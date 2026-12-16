# vLLM-MetaX release input sheet

Copy this sheet into private run state. Reuse the five rows for the stable and dev pair in a version update. Prefill from the request and Git, and surface only unresolved decisions that affect the current step. Omit unused details for a single-branch request.

## Before preparing the candidate

| Topic | Proposed or confirmed value |
| --- | --- |
| Release source, baseline, and destination | Stable to `upstream/releases/vX.Y.Z` and dev to `upstream/vX.Y.Z-dev`. For each, record the full internal source branch and SHA, plus the full GitHub baseline branch and SHA |
| Source sync and follow-up | Paths to copy and public files to preserve. Commit source first. Put hook fixes, including any approved manual edits, in a separate commit |
| Documentation | Prior public docs to follow on each destination, stable or dev links, internal draft ref if available, confirmed date precision, image label and URL, bilingual notes ref and README line |
| Deliverables for this run | List local stable, tag, dev and master docs PR candidates in scope. Supply `GITHUB_RELEASE.md` for manual publication by the user |
| Immediate dependencies or constraints | A missing input or condition that changes the current work, or `None`. Check for automatic tag pushes and Release creation |

For example, a stable release can use `origin/vLLM-metax-0.30.0_rel3.9.2` as its source, `upstream/v0.30.0-dev` as its baseline, and GitHub `releases/v0.30.0` as its destination. A development release uses `origin/mx/v0.X.Y-dev` as its source and GitHub `v0.X.Y-dev` as its destination. Record the actual baseline branch and pinned SHAs for each run.

## Private evidence as the release progresses

Record only what applies to the release.

- **After resolving Git refs.** Save the full source and base SHAs, previous public tag, matching upstream vLLM ref, and findings about existing refs or overlapping PRs.
- **After syncing the source.** Record the source sync commit, any failed or skipped hooks, and the separate repair and doc commits. List material deviations with their path, reason, and behavior impact.
- **While finalizing docs.** Note the draft and template refs, confirmed date, public links, and evidence for model support and known issues. Keep known issues and test failure summaries in the private record. Check that the English, Chinese and GitHub Release notes omit them.
- **When builds are available.** Record the source and build provenance, image tag or digest, wheel filename or checksum, source pins and actual artifact versions, and verified download links.
- **Local review.** Record worktrees, branch names, final SHAs, validation results, known failures, the user's decision on runtime changes and pending claims. Record the title, tag and path to the release notes handed to the user.
- **For each push attempt.** Start with approval pending. Record the logical remote, exact refs and SHAs, protection rules, side effects and the user's explicit decision. Reconfirm any retry or changed plan. Track PR creation or edits separately.
- **After an approved operation.** Verify the affected remote branch, peeled tag or PR head and base. Check that a dev push left the stable tag unchanged. Identify any remaining local work.

## Local review and push request

Use a fresh copy for each proposed push. Keep it private. Omit the approval request when the user wants local review only.

| Local branch or tag | Final SHA | Logical remote | Full destination ref | Current remote SHA or absent |
| --- | --- | --- | --- | --- |
| {{source_ref}} | {{sha}} | {{remote}} | {{destination_ref}} | {{old_sha}} |

- **Review.** {{worktree}}, {{review_command}}, {{change_summary}}
- **Validation.** {{checks_and_results}}, {{risks_and_pending_items}}
- **Effects.** {{operation_and_scope}}, {{branch_protection}}, {{ci_tag_and_pr_effects}}
- **Decision.** Pending explicit user confirmation for this attempt only.

List every ref in an atomic push. Record PR edits separately. A filled sheet grants no permission to push.
