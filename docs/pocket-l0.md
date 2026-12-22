# The pocket L0 tier

`KibanOmegaOptions::pocket_l0 = Some(PocketL0Config { .. })` puts a `kiban-pocket` engine
in front of the ordered index and the WAL lanes ("the cold tier"). It serves `put`,
`delete`, `get`, `scan`, their batches, and `put_key`/`get_key`. Memories (`put_new`,
cognitive calls) do not go through it. The default is off. Needs x86-64 Linux with AVX2.

## Who decides about a key

An entry in the hot tier, live or buried (deleted), hides whatever the cold tier has. Only
unknown keys are looked up there. Scans merge both by the same rule.

## Draining

At `drain_at` (75 %) of `memory_budget` a thread moves entries to the cold tier until
`drain_to` (50 %), those first that have not been written for long. `drain_to_cold()` moves
everything; `try_compact()` drains only if the tier is above `drain_at`. The order is:

1. copy a batch, and wait until it is durable in the hot tier's journal;
2. apply it to the cold tier and sync the WAL lanes;
3. forget each entry that is still what was copied.

After a crash at any point, a drained entry is in at least one tier, and if it is in both,
the hot one wins. An entry overwritten during the drain stays. If step 2 fails, nothing is
forgotten, and once the budget is used up, writers get the error.

## Durability

Writes return a token with `lane_id == L0_LANE`. Use `KibanOmega::wait_durable`,
`is_durable`, `output_gate` or `sync_all`. **`db.wal().sync_all()` covers the cold tier
only.** Without waiting, a write is durable after `commit_interval` (5 ms) plus the time
the disk takes.

## Limits

* The budget bounds the hot tier, **not the process**: the cold tier keeps every key and
  value in memory too, in its index and its value store. Data larger than RAM needs a cold
  tier that reads from disk.
* "Cold" means not *written* recently. Reads leave no trace, and reading a cold key does
  not bring it back into the hot tier.
* The hot tier has no order. Each `scan` and each `snapshot` reads its whole table.
* A batch read is not atomic. Without the tier, keys of one index shard are read together;
  with it, even the same key twice in one batch can give two values.
* Draining deletes rebuilds the affected index shards, once per batch of up to 16384
  entries, and has to wait for a running compaction.
* Older builds do not see the tier. Open the store once with `pocket_l0: None` before going
  back to one: that moves everything to the cold tier and removes the directory.
* If the journal has failed, `output_gate` panics rather than release output
  that is not durable. The other calls return errors.
