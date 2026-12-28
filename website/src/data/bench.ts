/** Every number here is from README.md or BENCHMARKS.md. Change them there first. */

export type Saving = "saving" | "memory";
export type Size = "8" | "64";
export type Mix = "r" | "z5" | "z50" | "u50";

export const MIXES: Record<Mix, string> = {
  r: "Reads only",
  z5: "5% writes",
  z50: "50% writes",
  u50: "50% writes, uniform keys",
};

/** Millions of operations a second: kiban, FASTER, Tsavorite. README, "In memory". */
export const HOT: Record<Saving, Record<Size, Partial<Record<Mix, readonly [number, number, number]>>>> = {
  saving: {
    "8": { z5: [259.1, 75.3, 53.7], z50: [139.0, 36.3, 33.1], u50: [107.8, 19.7, 20.0] },
    "64": { z5: [115.1, 62.2, 46.5], z50: [76.3, 31.5, 34.8], u50: [52.7, 17.8, 18.7] },
  },
  memory: {
    "8": { r: [280.9, 131.9, 61.5], z5: [316.9, 128.3, 56.7], z50: [160.8, 110.8, 49.7], u50: [161.8, 69.5, 38.4] },
    "64": { r: [158.3, 107.6, 54.7], z5: [136.6, 101.8, 53.8], z50: [107.7, 80.0, 46.2], u50: [81.6, 55.9, 33.3] },
  },
};

/** Under full load while saving, 64-byte values, 50% writes. README, "In memory". */
export const LATENCY = [
  ["kiban-omega", ["216 ns", "608 ns", "0.9 µs"], ["210 ns", "592 ns", "1.8 µs"]],
  ["FASTER", ["497 ns", "2.1 µs", "4.7 µs"], ["475 ns", "2.9 µs", "5.8 µs"]],
  ["Tsavorite", ["396 ns", "1.8 µs", "5.6 µs"], ["392 ns", "3.6 µs", "7.6 µs"]],
] as const;

export interface DiskRow {
  what: string;
  how: string;
  kiban: number;
  /** RocksDB tuned for reads, and tuned for writes. */
  rocks: readonly [number, number];
  unit: string;
  less?: true;
}

/** Thousands of operations a second unless there is a unit. README, "Larger than memory". */
export const DISK: readonly DiskRow[] = [
  { what: "Load", how: "8 threads", kiban: 1452, rocks: [859, 937], unit: "K/s" },
  { what: "Half writes, Zipf", how: "16 threads", kiban: 789, rocks: [482, 524], unit: "K/s" },
  { what: "Half writes, uniform", how: "16 threads", kiban: 292, rocks: [143, 214], unit: "K/s" },
  { what: "Reopen", how: "less is better", kiban: 143, rocks: [468, 323], unit: "ms", less: true },
  { what: "Read keys that don’t exist", how: "1 thread", kiban: 481, rocks: [326, 179], unit: "K/s" },
  { what: "Scan 100 keys", how: "1 thread", kiban: 5.0, rocks: [3.4, 1.8], unit: "K/s" },
  { what: "Read", how: "1 thread", kiban: 12.4, rocks: [11.1, 11.0], unit: "K/s" },
  { what: "Read keys that don’t exist", how: "16 threads", kiban: 5390, rocks: [4990, 2912], unit: "K/s" },
  { what: "Read", how: "16 threads", kiban: 141, rocks: [151, 151], unit: "K/s" },
  { what: "Peak memory", how: "less is better", kiban: 450, rocks: [409, 390], unit: "MB", less: true },
  { what: "Longest write stall", how: "while loading, less is better", kiban: 181, rocks: [56, 15], unit: "ms", less: true },
];

/** How many times better kiban-omega is than the better of the two RocksDB tunings. */
export function lead(row: DiskRow): number {
  return row.less ? Math.min(...row.rocks) / row.kiban : row.kiban / Math.max(...row.rocks);
}

/** 24 products held out from tuning, share of the answers' items in the top 20. README, "How it compares". */
export const HERB = [
  ["kiban-omega", 52.2],
  ["Vectors and BM25", 49.3],
  ["Vectors", 40.5],
] as const;

/** 100 questions, 768-dimensional embeddings. BENCHMARKS.md, V4: Macro@5 in percent, index RAM in MiB. */
export const LONGMEM = [
  ["kiban-omega", 89.0, 1.39],
  ["Exact f32 vectors", 72.0, 7.73],
  ["HNSW", 47.0, 8.06],
] as const;

/** BENCHMARKS.md, "Hyperbolic Search in Local Frames": points, 2-bit recall and µs, Möbius recall and µs, faster. */
export const MOBIUS = [
  ["Separate clouds", "100,000 × 128", "9–13%", "443–485", "99.9–100%", "7.5–8.1", "56–63×"],
  ["Separate clouds", "100,000 × 768", "14–30%", "1,345–1,657", "100%", "24–29", "50–62×"],
  ["16 large clouds", "100,000 × 128", "3–4%", "422–516", "99.8%", "13", "33–40×"],
  ["Overlapping clouds", "100,000 × 128", "2–7%", "422–481", "100%", "17–20", "23–26×"],
  ["No clouds at all", "100,000 × 128", "64–69%", "437–442", "92–96%", "133–139", "3.2–3.3×"],
] as const;
