# First model adaptation

Start from the exact upstream entry and the actual checkpoint config. Record the
requested features and chip/provider. Trace config rewrites, model registration,
weight loading, attention/cache and kernel dispatch for those features. For
speculative or multimodal requests, resolve the draft and processor separately.

Locate the first boundary where target behavior depends on the device.
Establish what the installed MACA component accepts, returns and stores.
Use a small input with a known outcome to decide implementation ownership.

| Finding | Implementation and evidence |
| --- | --- |
| Existing plugin extensions serve the target model | Keep the upstream registration. Verify the worker's upstream model class and the active MACA backend through the consuming configuration. |
| A shared component needs repair | Assign the change and component check to the shared owner. Verify the upstream model through the repaired extension. |
| A model-private path needs MACA behavior | Follow the [local port rules](local-implementation.md), register the local entry and write its first recipe, including the reason for each difference. |
| Evidence is incomplete or a required primitive is unavailable | Investigate compatible operations or compositions. Record unverified cases separately from established capability limits. For a confirmed unsupported configuration, exercise its explicit rejection. |

For an upstream-owned entry, attach model execution to a validation task that
depends on the consuming framework tasks. Bind a bundled sample using the
architecture in its checkpoint config and the class observed after any rewrite.
Keep the reusable model recipe with plugin-owned source when a local port is needed.

Plan an activation case for each changed branch. For example, a draft that
shares the main decoder may use a different layer index, weight mapping or
cache slot. Exercise that difference and observe the actual draft class.
In a full upgrade, collect source and component evidence in the owning phases
and confirm complete-model behavior in final validation.
