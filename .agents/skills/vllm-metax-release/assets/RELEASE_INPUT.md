# vLLM-MetaX release input sheet

Copy this sheet into private run state. Reuse the five rows for the stable and dev pair in a version update. Prefill from the request and Git, and surface only unresolved decisions that affect the current step. Omit unused details for a single-branch request.

## Before preparing the candidate

| Topic | Proposed or confirmed value |
| --- | --- |
| Release source, baseline, and destination | Stable to `upstream/releases/vX.Y.Z` and dev to `upstream/vX.Y.Z-dev`. For each, record the full internal source branch and SHA, plus the full GitHub baseline branch and SHA |
| Source sync and follow-up | Paths to copy and public files to preserve. Commit source first. Put hook fixes, including any approved manual edits, in a separate commit |
| Documentation | Prior public docs to follow on each destination, stable or dev links, internal draft ref if available, and confirmed release date if applicable |
| Deliverables for this run | Prepare or publish both branch updates, or one explicitly scoped branch. Record stable tag, GitHub Release, and master docs PR when requested |
| Immediate dependencies or constraints | A missing input or condition that changes the current work, or `None`. Verify that no workflow will create or move a tag on a dev push |

For example, a stable release can use `origin/vLLM-metax-0.30.0_rel3.9.2` as its source, `upstream/v0.30.0-dev` as its baseline, and GitHub `releases/v0.30.0` as its destination. A development release uses `origin/mx/v0.X.Y-dev` as its source and GitHub `v0.X.Y-dev` as its destination. Record the actual baseline branch and pinned SHAs for each run.

## Private evidence as the release progresses

Record only what applies to the release.

- **After resolving Git refs.** Save the full source and base SHAs, previous public tag, matching upstream vLLM ref, and findings about existing refs or overlapping PRs.
- **After syncing the source.** Record the source sync commit, any failed or skipped hooks, and the separate repair and doc commits. List material deviations with their path, reason, and behavior impact.
- **While finalizing docs.** Note the draft and template refs, confirmed date, public links, and evidence for model support and known issues. Check both languages.
- **When builds are available.** Record the source and build provenance, image tag or digest, wheel filename or checksum, source pins and actual artifact versions, and verified download links.
- **Before publishing.** Record the candidate SHA, validation commands and results, covered and pending claims, the authorized destinations, and any relevant repository protection. A missing artifact detail can stay pending while preparing the candidate locally.
- **After publishing.** Record both remote branch SHAs or the pending status for each. Include any published stable tag, Release, or PR. For the dev push, verify the same-version tag stayed unchanged.
