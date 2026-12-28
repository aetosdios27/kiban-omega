/** GF(2^8) mod x^8 + x^4 + x^3 + x + 1, the same field and the same code as src/simd/gf256.rs. */
export function mul(a: number, b: number): number {
  let acc = 0;
  for (let i = 0; i < 8; i++) {
    if (b & 1) acc ^= a;
    a = a & 0x80 ? ((a << 1) & 0xff) ^ 0x1b : a << 1;
    b >>= 1;
  }
  return acc;
}

export function inv(a: number): number {
  for (let x = 1; x < 256; x++) if (mul(a, x) === 1) return x;
  throw new RangeError("0 has no inverse");
}

/** Parity = sum of (i + 1) * frame i. */
export function encode(frames: readonly Uint8Array[]): Uint8Array {
  return Uint8Array.from(frames[0], (_, n) => frames.reduce((p, f, i) => p ^ mul(f[n], i + 1), 0));
}

/** Frame `missing` from the others and the parity. What `frames[missing]` holds is not looked at. */
export function rebuild(frames: readonly Uint8Array[], parity: Uint8Array, missing: number): Uint8Array {
  const undo = inv(missing + 1);
  return parity.map((p, n) => mul(frames.reduce((acc, f, i) => (i === missing ? acc : acc ^ mul(f[n], i + 1)), p), undo));
}
