/**
 * A small LtHash: like src/integrity/lthash.rs, records hash to vectors of 16-bit numbers that are
 * added up lane by lane. This one has 24 lanes and a simpler hash per record, the engine has 1,024.
 */
export const LANES = 24;
export type Digest = Uint16Array;

export function ofRecord(key: string, value: string): Digest {
  let h = 0x811c9dc5;
  for (const c of `${key}\0${value}`) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193);
  return Uint16Array.from({ length: LANES }, () => {
    h = (h + 0x9e3779b9) | 0;
    let z = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) & 0xffff;
  });
}

export const add = (a: Digest, b: Digest): Digest => a.map((x, i) => x + b[i]);
export const sub = (a: Digest, b: Digest): Digest => a.map((x, i) => x - b[i]);
export const equal = (a: Digest, b: Digest): boolean => a.every((x, i) => x === b[i]);

export const ofRun = (run: readonly (readonly [string, string])[]): Digest =>
  run.reduce<Digest>((d, [k, v]) => add(d, ofRecord(k, v)), new Uint16Array(LANES));
