# hotrace

Replays the same operations against kiban-omega, [FASTER](https://github.com/microsoft/FASTER) (its C++ version, at `332ea7d`) and [Tsavorite](https://github.com/microsoft/garnet/tree/main/libs/storage/Tsavorite) (at `178f0aa`), with all data in memory. Tsavorite is FASTER's successor in C# and the store inside Microsoft Garnet.

```console
$ ./build.sh          # fetches both at those commits, builds everything in work/
$ ./race.sh 64        # 64-byte values, 5 rounds of 3 s; or ./race.sh 8
```

There are 5 million keys and 16 threads, each doing one operation at a time from a list prepared in advance. The engines take turns, in a different order each round. Every read is copied out and checked, and `bad` counts the wrong ones. One operation in 127 is timed.

What each engine promises:

| | Saves | A crash loses |
| --- | --- | --- |
| `kiban-5ms` | every 5 ms, up to 80 ms if the disk falls behind | that much, plus the time of a sync |
| `faster-1s`, `tsavorite-1s` | a checkpoint every second | up to a second, plus the time of a checkpoint |
| `*-memory` | nothing | everything |

`kiban-memory` is the hot tier, `kiban-pocket`, on its own.

Settings: FASTER has one index bucket per two keys, rounded up to a power of two, and a 6 GiB log. Tsavorite has a 512 MiB index, a 4 GiB log, snapshot checkpoints, server GC and no tiered compilation. Other index sizes, page sizes and mutable fractions made little difference. FASTER cannot write 64 bytes at once in place, so [the harness](faster/race.cc) guards them with a sequence lock, as its interface intends.

The results are in the [main README](../../README.md#performance).
