# Upgrade an existing model

Pin the previous upstream implementation, the current MetaX baseline and the
target upstream revision. Read the model recipe alongside the source, including
main, auxiliary and draft entries.

1. Compare previous upstream with MetaX. Recover the reason for each local
   change and the configurations it affected. Investigate unexplained differences.
2. Compare previous and target upstream. Follow renamed or split modules,
   changed constructors and defaults, replaced weight loaders, registration
   aliases and new or retired branches through their callers.
3. For each prior difference, decide whether it is still needed, superseded
   upstream or needs a new implementation on this chip. Give each newly
   introduced variant its own [first-port decision](first-port.md).
4. For a plugin-owned entry, start from the complete target and reconcile the
   final target-to-local diff with the [local port rules](local-implementation.md).
   For an upstream-owned entry, recheck the selected class and shared dispatch.
   When retiring an override, verify every remaining consumer and alias first.

Keep representative previously supported checkpoints in the regression matrix.
For a changed config default or loader, record a case using the old checkpoint
and a case selecting the new behavior. Compare observable values against an
independent reference with an appropriate tolerance. Record the evidence for
each supported configuration and the reason for any retired one.
