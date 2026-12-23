"""Writes the operations to replay: z.bin (Zipf 0.99) and u.bin (uniform). usage: traces.py <dir>   needs: numpy

Each operation is 32 bits: the key in the low 24, and a number below 100 above it. It is a
write if that number is less than the wanted percentage.
"""
import sys

import numpy as np

KEYS, THREADS, OPS = 5_000_000, 16, 1 << 21

r = np.random.default_rng(7)
ids = r.integers(0, KEYS, THREADS * OPS, dtype=np.uint32)
(ids | r.integers(0, 100, THREADS * OPS, dtype=np.uint32) << 24).astype("<u4").tofile(f"{sys.argv[1]}/u.bin")

r = np.random.default_rng(9)
c = np.cumsum(1 / np.arange(1, KEYS + 1) ** 0.99)
rank = np.searchsorted(c / c[-1], r.random(THREADS * OPS)).clip(0, KEYS - 1)
ids = r.permutation(KEYS).astype(np.uint32)[rank]
(ids | r.integers(0, 100, THREADS * OPS, dtype=np.uint32) << 24).astype("<u4").tofile(f"{sys.argv[1]}/z.bin")
