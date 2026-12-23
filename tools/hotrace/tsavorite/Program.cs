// Replays the trace files of kiban-omega's harness, op for op, against Tsavorite.
// usage: trace <keys> <threads> <ops/thread in stream> <stream> <write%> <warm s> <run s> <ckpt every ms, 0=never> <dir>
// env: VAL=8|64 INDEX_MB LOG_MB PAGE_MB MUTABLE CKPT=foldover|snapshot
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Tsavorite.core;

namespace Tsavorite.kvbench
{
    using KvAllocator = ObjectAllocator<StoreFunctions<SpanByteComparer, SpanByteRecordTriggers>>;
    using KvStoreFunctions = StoreFunctions<SpanByteComparer, SpanByteRecordTriggers>;

    /// 64 steps per octave, as in the other two harnesses.
    sealed class Hist
    {
        readonly long[] n = new long[64 * 64];
        long max, cnt;
        public void Add(long x)
        {
            int i = (int)x;
            if (x >= 64) { int e = 63 - BitOperations.LeadingZeroCount((ulong)x); i = (e - 5) * 64 + (int)((x >> (e - 6)) & 63); }
            n[i]++; cnt++; if (x > max) max = x;
        }
        public void Merge(Hist o) { for (int i = 0; i < n.Length; i++) n[i] += o.n[i]; cnt += o.cnt; max = Math.Max(max, o.max); }
        long P(double q)
        {
            long want = (long)(cnt * q), c = 0;
            for (int i = 0; i < n.Length; i++) { c += n[i]; if (c > want) return i < 64 ? i : (64L + (i & 63)) << (i / 64 - 1); }
            return max;
        }
        public void Print(string name) { if (cnt > 0) Console.WriteLine($"{name} p50={P(.5)} p99={P(.99)} p99.9={P(.999)} p99.99={P(.9999)} max={max} n={cnt} ns"); }
    }

    /// Copies the whole value, unlike KV.benchmark's 32 bytes: whoever reads wants all of it.
    sealed class Funcs<V> : SpanByteFunctions<Empty> where V : unmanaged
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override bool Reader<T>(in T src, ref PinnedSpanByte input, ref SpanByteAndMemory output, ref ReadInfo info)
        {
            Unsafe.WriteUnaligned(ref MemoryMarshal.GetReference(output.SpanByte.Span), Unsafe.ReadUnaligned<V>(ref MemoryMarshal.GetReference(src.ValueSpan)));
            return true;
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override bool InPlaceWriter(ref LogRecord rec, ref PinnedSpanByte input, ReadOnlySpan<byte> v, ref SpanByteAndMemory output, ref UpsertInfo info)
        {
            Unsafe.WriteUnaligned(ref MemoryMarshal.GetReference(rec.ValueSpan), Unsafe.ReadUnaligned<V>(ref MemoryMarshal.GetReference(v)));
            return true;
        }
        public override bool InitialWriter(ref LogRecord rec, in RecordSizeInfo size, ref PinnedSpanByte input, ReadOnlySpan<byte> v, ref SpanByteAndMemory output, ref UpsertInfo info)
        {
            v.CopyTo(rec.ValueSpan);
            return true;
        }
    }
    [InlineArray(64)] struct V64 { byte b; }

    static class Program
    {
        static long Env(string k, long d) => long.TryParse(Environment.GetEnvironmentVariable(k), out var v) ? v : d;
        static int Main(string[] a) => Env("VAL", 64) == 8 ? new Run<long>().Go(a, 8) : new Run<V64>().Go(a, 64);

        sealed class Run<V> where V : unmanaged
        {
            volatile int phase;
            long bad, total;

            public unsafe int Go(string[] a, int val)
            {
                long n = long.Parse(a[0]); int threads = int.Parse(a[1]), m = int.Parse(a[2]);
                uint w = uint.Parse(a[4]); double warm = double.Parse(a[5]), secs = double.Parse(a[6]); int every = int.Parse(a[7]);
                var dir = a[8];
                uint* ops = (uint*)NativeMemory.AlignedAlloc((nuint)((long)threads * m * 4), 4096);
                using (var f = File.OpenRead(a[3])) f.ReadExactly(new Span<byte>(ops, threads * m * 4));

                IDevice dev = every == 0 ? Devices.CreateLogDevice(null, deviceType: DeviceType.Null)
                    : new NativeStorageDevice(Path.Combine(dir, "hlog"), deleteOnClose: true, disableFileBuffering: true);
                var settings = new KVSettings
                {
                    IndexSize = Env("INDEX_MB", 256) << 20,
                    LogDevice = dev,
                    LogMemorySize = Env("LOG_MB", 4096) << 20,
                    PageSize = Env("PAGE_MB", 16) << 20,
                    SegmentSize = 1L << 30,
                    MutableFraction = Env("MUTABLE", 90) / 100.0,
                    CheckpointDir = every == 0 ? null : dir,
                };
                using var store = new TsavoriteKV<KvStoreFunctions, KvAllocator>(settings,
                    StoreFunctions.Create(SpanByteComparer.Instance, new SpanByteRecordTriggers()), (x, y) => new KvAllocator(x, y));

                var t0 = Stopwatch.GetTimestamp();
                var load = Enumerable.Range(0, 8).Select(t => new Thread(() =>
                {
                    using var s = store.NewSession<KvKey, PinnedSpanByte, SpanByteAndMemory, Empty, Funcs<V>>(new Funcs<V>());
                    var c = s.BasicContext;
                    byte* v = stackalloc byte[64]; new Span<byte>(v, 64).Fill((byte)'m');
                    KvKey k = default;
                    for (long i = t; i < n; i += 8) { k.Value = i; Fill(v, val, i, 0); c.Upsert(k, new ReadOnlySpan<byte>(v, val), Empty.Default); }
                    c.CompletePending(true);
                })).ToArray();
                foreach (var t in load) t.Start(); foreach (var t in load) t.Join();
                Console.WriteLine($"load={Stopwatch.GetElapsedTime(t0).TotalSeconds:F2}s"); Rss("loaded");

                Hist r = new(), q = new();
                var work = Enumerable.Range(0, threads).Select(t => new Thread(() => Work(store, ops + (long)t * m, m, w, val, r, q))).ToArray();
                GC.Collect();
                foreach (var t in work) t.Start();
                int ckpts = 0; double longest = 0;
                void Wait(double s)
                {
                    long from = Stopwatch.GetTimestamp(), last = from;
                    while (Stopwatch.GetElapsedTime(from).TotalSeconds < s)
                    {
                        Thread.Sleep(5);
                        if (every == 0 || Stopwatch.GetElapsedTime(last).TotalMilliseconds < every) continue;
                        last = Stopwatch.GetTimestamp();
                        var type = Environment.GetEnvironmentVariable("CKPT") == "snapshot" ? CheckpointType.Snapshot : CheckpointType.FoldOver;
                        var (ok, _) = store.TakeHybridLogCheckpointAsync(type).AsTask().GetAwaiter().GetResult();
                        if (ok) { ckpts++; longest = Math.Max(longest, Stopwatch.GetElapsedTime(last).TotalMilliseconds); }
                    }
                }
                Wait(warm); phase = 1; var t1 = Stopwatch.GetTimestamp(); Wait(secs); phase = 2; var span = Stopwatch.GetElapsedTime(t1).TotalSeconds;
                foreach (var t in work) t.Join();
                Console.WriteLine($"ops/s={total / span:F0} bad={bad} ckpts={ckpts} longest_ckpt_ms={longest:F0} log_tail_mb={store.Log.TailAddress >> 20} gc={GC.CollectionCount(2)}");
                r.Print("read"); q.Print("write"); Rss("end");
                Console.Out.Flush();
                return bad == 0 ? 0 : 1;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static unsafe void Fill(byte* v, int val, long id, long ver)
            {
                if (val == 8) *(long*)v = ver << 24 | id;
                else { *(long*)v = id; *(long*)(v + 8) = ver; }
            }

            unsafe void Work(TsavoriteKV<KvStoreFunctions, KvAllocator> store, uint* ops, int m, uint w, int val, Hist allR, Hist allQ)
            {
                using var s = store.NewSession<KvKey, PinnedSpanByte, SpanByteAndMemory, Empty, Funcs<V>>(new Funcs<V>());
                var ctx = s.BasicContext;
                byte* v = stackalloc byte[128]; v = (byte*)(((nuint)v + 63) & ~(nuint)63); new Span<byte>(v, 64).Fill((byte)'m');
                byte* o = stackalloc byte[128]; o = (byte*)(((nuint)o + 63) & ~(nuint)63);
                Hist r = new(), q = new();
                Loop(ctx, ops, m, w, val, v, o, r, q);
                lock (this) { allR.Merge(r); allQ.Merge(q); }
            }

            unsafe void Loop(BasicContext<KvKey, PinnedSpanByte, SpanByteAndMemory, Empty, Funcs<V>, KvStoreFunctions, KvAllocator, BasicSessionLocker<KvStoreFunctions, KvAllocator>> ctx,
                uint* ops, int m, uint w, int val, byte* v, byte* o, Hist r, Hist q)
            {
                var output = SpanByteAndMemory.FromPinnedSpan(new Span<byte>(o, val));
                KvKey key = default; bool on = false; long done = 0, wrong = 0; int at = 0, tick = 0;
                for (long c = 0; ; c++)
                {
                    if ((c & 63) == 0)
                    {
                        int p = phase;
                        if (p == 2) break;
                        if (p == 1 && !on) { on = true; done = 0; }
                        if ((c & 1023) == 0) ctx.CompletePending(false);
                    }
                    uint x = ops[at]; if (++at == m) at = 0;
                    long id = x & 0xFFFFFF; bool write = x >> 24 < w;
                    bool timed = ++tick == 127; if (timed) { tick = 0; timed = on; }
                    long t0 = timed ? Stopwatch.GetTimestamp() : 0;
                    key.Value = id;
                    if (write) { Fill(v, val, id, c); ctx.Upsert(key, new ReadOnlySpan<byte>(v, val), Empty.Default); }
                    else
                    {
                        var st = ctx.Read(key, ref output, Empty.Default);
                        long got = *(long*)o; if (val == 8) got &= 0xFFFFFF;
                        if (!st.Found || got != id) wrong++;
                    }
                    if (timed) (write ? q : r).Add(Stopwatch.GetTimestamp() - t0);
                    done++;
                }
                ctx.CompletePending(true);
                Interlocked.Add(ref total, done); Interlocked.Add(ref bad, wrong);
            }

            static void Rss(string tag)
            {
                string G(string k) => File.ReadLines("/proc/self/status").First(l => l.StartsWith(k)).Split(' ', StringSplitOptions.RemoveEmptyEntries)[1];
                Console.WriteLine($"{tag} rss_kb={G("VmRSS:").Trim()} peak_rss_kb={G("VmHWM:").Trim()}");
            }
        }
    }
}
