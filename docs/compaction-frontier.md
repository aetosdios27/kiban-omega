# Compaction experiments after lane isolation

The current ordered generation is a memory structure. Recovery still uses the WAL.
The compaction unit on disk is a lane, so a small logical update can still trigger
a rewrite proportional to the lane's live bytes. Verify this separately from lock
wait time. The public full compactor and the opt-in dirty lane operation exercise
different maintenance work and cannot be compared on operations per second alone.

## Experiments in dependency order

1. Instrument bytes submitted for normal WAL, parity, replacement, and index
   construction separately. Divide physical submission bytes by logical writes,
   report bytes read for GC, and measure post-drain disk size and pending work.
   Include a no-maintenance control, then force the same final maintenance.
2. Test immutable durable segments with a small manifest and a sealed WAL tail.
   Preserve causal frontiers and latest-key order across lanes. Pin old segments
   until readers release them. Crash before and after each file sync, manifest
   publication and retirement. Prove no resurrection before dropping tombstones.
3. Sweep segment sizes and compare fixed byte cuts against aligned subdivisions
   within a lane. Group short-lived and stable records separately. Keep very hot
   tenants splittable. A segment may cross tenant boundaries only when retention
   semantics allow it. Existing mixed-lane deletes make simple prefix drops unsafe.
4. Hold input traces fixed and compare FIFO, oldest-first and reclaimable bytes
   per unit cost, including copy bytes and sync latency. Vary live density, payload
   size, compressibility, and hotspot migration. A segment of size B with live
   fraction f yields (1-f)B free bytes for fB copied bytes. At f=0.9 each freed
   byte costs nine copied bytes. At f=0.1 it costs one ninth. This is an 81-fold
   range in copying work per reclaimed byte, excluding scan and index costs.
5. Only after measuring these costs, fit workload-robust policies. Test abrupt
   switches between read-heavy, sustained ingestion, overwrites and expiration.
   Report scheduled-arrival p99.9, worst stall, memory, durable throughput and
   debt after drain. Reject apparent wins that defer work indefinitely.

The 24-epoch soak changes keys uniformly. It does not exercise expiration, stale
segment selection or per-tenant skew. Keep it for comparability and add those
traces before selecting a policy.
