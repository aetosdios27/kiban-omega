# Kiban-Ω crash testing

## Reproduce locally

Run from the repository root on Linux. The last command needs device mapper with
the flakey target, loop devices, ext4 tools and sudo. It creates a temporary
128 MiB image in /var/tmp and accepts no existing device as input. The database
process runs as the invoking user. Only the filesystem setup and fault injection
need root privileges.

```sh
cargo test --lib
cargo test --release --lib
cargo build --example flakey
sudo bash tools/dm-flakey.sh
```

The simulator test crash_reopen_preserves_binary_values_and_decay uses 32 seeds.
It snapshots the public top ten for two agents after sync, then checks replay
before and after compaction. It compares ordered rank, exact floating-point
bits and locators. The original input bytes are the oracle for overwritten
keys and minted IDs. Both fast and fallback lookup paths run. This checks
recovery fidelity. A ranking error already present before the crash can survive
this comparison.

The [Linux dm-flakey target](https://docs.kernel.org/admin-guide/device-mapper/dm-flakey.html)
rejects writes during the fault window. The probe requires sync_all to fail
with EIO or EROFS. After removing the mapping and remounting the loop device, a fresh
process checks the previously synced 8,193-byte payload and decay metadata.
The failed write has an unknown outcome. The remount is orderly and the host
retains power.

## Six fault campaigns

Run `bash tools/bosses.sh` from the root as a regular user on x86-64 Linux.
Use `bash tools/bosses.sh --kernel` to include both privileged probes. These
need sudo, the flakey and log-writes targets, ext4, loop devices and free
space under /var/tmp. The other tests use Rust, Python 3, a C compiler,
GNU timeout and Cargo access to Loom. The runner never cycles host power.

| Campaign | Scope and observed result |
| --- | --- |
| Margit | 148 one-shot and persistent injections across update and cold WAL replacement, two reopens each. The separate failed-sync test checks a two-lane gate before and after retry. dm-flakey returned EROFS and the synced state survived remount. |
| Godrick | All 625 length-four histories over two lane-specific puts, sync, causal gate and compact. Checked 5,176 independent simulated images against legal versions per key. |
| Radahn | 16 trials of 12 concurrent rounds with two writers, a reader and a flush/compaction worker. Loom checked the production two-word seqlock with two writers and one reader, bounded to two preemptions. |
| Morgott | Replayed all 98 prefixes of one 97-write ext4 log. The second payload became mandatory at the commit mark after write 21. The compaction mark followed write 84. |
| Maliketh | 32 seeds, one damaged frame in each of two lanes, 842 pairs of cuts during repair and reopening. Verified another append, sync and reboot. |
| Malenia | 16 process kills with 493 witnessed two-lane gates. Verified the 986 payloads twice. Actual power loss remains untested. |

Margit follows [SQLite's I/O testing](https://www.sqlite.org/testing.html).
Its preload shim intercepts write, pwrite64, fsync, fdatasync and rename.
It injects EIO, ENOSPC and partial writes. An expected error may terminate
the probe via Rust unwrap. Both reopens must still preserve acknowledged data.
This checks persistence across process exits, without guaranteeing continued
use of an open handle after an error.

Godrick uses [bounded histories](https://www.usenix.org/conference/osdi18/presentation/mohan).
It samples one torn-write outcome per boundary. Simulated lane replacement is
atomic. Morgott instead captures [Linux block writes](https://docs.kernel.org/admin-guide/device-mapper/log-writes.html)
and mounts independent replay copies. The parser accepts v1 logs without
discards. A prefix represents one ordering of logged writes. Other device
orders, XFS and physical hardware failures remain outside this run.

Radahn found stale transport slots after overwrites. The fix updates the
indexed value under the ordered map lock and includes WAL publication in
that critical section. Contention cost has not been benchmarked. The kernel
runs preceded this fix. The [Loom](https://docs.rs/loom/latest/loom/) harness
substitutes instrumented atomics and cooperative yields in a temporary copy
of the seqlock. Whole-engine schedules use native threads.

One release suite run alongside debug tests missed the scheduler's 6 ms
limit at 18.54 ms. The full rerun and 20 isolated repetitions passed with
the original threshold. The cause remains unresolved.

## Power cuts on two MCP memory servers

`tools/powercut` cuts the power of a virtual machine while an MCP memory server saves. The
drive is simulated. It may lose, keep or tear each write that it had not flushed. A save
counts as confirmed when the client has the reply to its tool call. After each cut, the
server starts again and has to return every confirmed save.

Four clients share one store. Each saves about once a second, for 65 to 85 seconds. A run is
one such session, cut at 27 moments: when the machine was killed, and at 26 others picked at
random after the first confirmed save. Each row is four runs, with seeds 11 to 14.

| Server | File system | Cuts that lost confirmed saves | Confirmed saves lost per cut | Oldest save lost |
| --- | --- | ---: | ---: | ---: |
| `@modelcontextprotocol/server-memory` 2.2.4 | ext4 | 108 of 108 | 1 to 89 | 22.5 s |
| `@modelcontextprotocol/server-memory` 2.2.4 | btrfs | 108 of 108 | 2 to 113 | 30.2 s |
| Kiban at `6fd16db` | ext4 | 0 of 108 | 0 | none |
| Kiban at `6fd16db` | btrfs | 0 of 108 | 0 | none |

The first server is the reference memory server of the MCP project. It writes its file and
renames it, and does not sync either. After one cut on ext4 it returned an empty graph.

With a sync of the file before the rename, and of the directory after it, the same server
lost no confirmed save in 108 cuts, with seeds 21 and 22 on both file systems.

Measured on 2026-12-31 with Linux 7.3.11 and Node.js 26.13.1. To repeat a run:

```sh
tools/powercut/run.sh --load reference --fs ext4 --rounds 1 --cuts 26 --seed 11
tools/powercut/run.sh --load paced --fs ext4 --rounds 1 --cuts 26 --seed 11
```

The first command is expected to report failures. The moments differ between runs, because the
seed does not control the timing of the machine.

## Independent power-loss witness

Use a dedicated expendable test machine and an independently powered observer.
The worker requires a new directory and emits a gate number and two LSNs
only after both lane tokens pass the output gate. Payloads are deterministic
from the gate number and lane. On the observer, substitute the real host and
absolute binary path in these commands. Use a fresh witness file for each run.

```sh
ssh test-host '/path/malenia write /scratch/trial1' | python3 tools/malenia.py trial1.acks
# After the test machine has restarted, preserve the disk image before recovery.
ssh test-host '/path/malenia verify /scratch/trial1' < trial1.acks
```

The observer flushes each complete line with fsync. Only witnessed gates are
required. A partial last line is excluded. No power control is automated.
A normal worker exit after 4,096 gates is a clean control run. The local
SIGKILL rehearsal keeps the kernel page cache alive.

## Regression sensitivity

In separate disposable source copies, replacing recovered ordered values with
equal-length zero buffers failed on seed 1, reboot 0, key config/0/0. Replacing
recovered decay metadata with (1.0, 0.0) failed the same seed and reboot at
the ordered top-ten comparison. The unmodified library passed all 175 tests
in debug and release.
