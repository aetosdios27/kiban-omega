# The pocket L0 tier

`KibanOmegaOptions::pocket_l0 = Some(PocketL0Config { .. })` puts a `kiban-pocket` engine
in front of the ordered index and the WAL lanes ("the cold tier"). It serves `put`,
`delete`, `get`, `scan`, their batches, and `put_key`/`get_key`. Memories (`put_new`,
cognitive calls) do not go through it. The default is off. Needs x86-64 Linux with AVX2.

## Who decides about a key

An entry in the hot tier, live or buried (deleted), hides whatever the cold tier has. Only
unknown keys are looked up there. Scans merge both by the same rule.

## The cold tier on disk

By default the cold tier is the ordered index and its value store, in memory. With
`cold_on_disk` it is a list of runs in `cold/`, newest first. A run is an immutable, sorted
file of 4 KiB blocks, each padded to a whole page, so that a lookup never reads two pages for
one small entry. Memory holds the first key and the hash of each block, and a Bloom
filter of 12 bits per key. A lookup asks the hot tier, then the runs, then the ordered index,
and reads one block from each run whose filter says yes. A scan first asks the disk for its
part of all runs at once, then merges them.

Every run costs syncs and has to be merged later, so a drain collects a quarter of the budget
before it writes one. The budget is used differently too: the table starts small and grows
only if there are many small entries, sessions have smaller journals, and the hot tier is
checkpointed once its journal is twice as long as the budget, which keeps opening fast.

Each batch that is drained becomes a run. Runs are written by a thread of their own, past the
page cache where the file system allows it. Otherwise they fill it with pages to be written,
and Linux then stops every thread that writes, up to 0.2 s at a time. A run is synced before `MANIFEST`, which lists the
runs with the hash of each, is replaced by a rename. Files that are not listed are removed
when the store is opened. Three threads merge neighbours of similar size, and one of them
leaves merges of more than 256 MiB to the others. From 24 runs on writers are slowed down,
more and more, and at 48 drains wait.

The first open with `cold_on_disk` moves the ordered index to disk. There is no way back.
Runs from before blocks were padded are still read, and go when they are merged. Builds from
that time cannot read the new ones.

An eighth of the memory the process may use is a good `memory_budget`. What the process does
not take is left for the page cache, and that is what makes reads fast.

## Order

The hot tier is a hash table. The first `scan` starts a sorted list of its keys, and from
then on sessions note each key they add. A scan sorts what was noted since the last one,
walks the list, and looks each key up in the table. The list holds no values, and a
background thread merges its parts and drops keys that are gone.

## Slowing down

Each write that enters an epoch's journal has a price once the disk falls behind: the time
the disk takes to write it, as measured. Writers sleep it off in small portions. They also
help to encode large epochs. Both replace a queue that filled up and stopped everyone.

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
the disk takes. While the disk cannot keep up, epochs that nobody waits for last 80 ms, so
that more overwrites fall into the same one.

## Limits

* The budget bounds the hot tier, **not the process**: without `cold_on_disk` the cold tier
  keeps every key and value in memory too, in its index and its value store.
* With `cold_on_disk`, reads panic if the disk fails or a block does not match its hash, as
  `get` cannot return errors. Merging needs up to twice the space of the data.
* "Cold" means not *written* recently. Reads leave no trace, and reading a cold key does
  not bring it back into the hot tier.
* The first `scan` reads the hot tier's whole table, and so does each `snapshot`.
* A batch read is not atomic. Without the tier, keys of one index shard are read together;
  with it, even the same key twice in one batch can give two values.
* Draining deletes rebuilds the affected index shards, once per batch of up to 16384
  entries, and has to wait for a running compaction.
* Older builds do not see the tier. Open the store once with `pocket_l0: None` before going
  back to one: that moves everything to the cold tier and removes the directory.
* If the journal has failed, `output_gate` panics rather than release output
  that is not durable. The other calls return errors.
