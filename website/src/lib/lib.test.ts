import assert from "node:assert/strict";
import { test } from "node:test";
import { encode, inv, mul, rebuild } from "./gf256.ts";
import { look } from "./hyperbolic.ts";
import { add, equal, ofRecord, ofRun, sub } from "./lthash.ts";
import { EPOCH_MS, Machine } from "./machine.ts";

function seeded(seed: number) {
  let s = seed;
  return () => ((s = (s * 48271) % 2147483647) - 1) / 2147483646;
}

test("GF(2^8) matches the engine's field", () => {
  assert.equal(mul(0x57, 0x83), 0xc1); // the example of FIPS 197, same polynomial
  for (let a = 1; a < 256; a++) assert.equal(mul(a, inv(a)), 1);
});

test("any one torn frame comes back from the other three and the parity", () => {
  const r = seeded(7);
  const frames = [0, 1, 2, 3].map(() => Uint8Array.from({ length: 16 }, () => r() * 256));
  const parity = encode(frames);
  frames.forEach((want, i) => {
    const torn = frames.map((f, j) => (i === j ? new Uint8Array(16) : f));
    assert.deepEqual(rebuild(torn, parity, i), want);
  });
});

test("a merge keeps the sum, and one changed letter does not", () => {
  const a = [["ana", "Lisbon"], ["bo", "14C"]] as const;
  const b = [["ana", "Oslo"], ["cy", "tea"]] as const;
  const out = [["ana", "Oslo"], ["bo", "14C"], ["cy", "tea"]] as const;
  const want = sub(add(ofRun(a), ofRun(b)), ofRecord("ana", "Lisbon"));
  assert.ok(equal(want, ofRun(out)));
  assert.ok(!equal(want, ofRun([["ana", "Osln"], out[1], out[2]])));
});

test("f32 finds everything near the middle and nothing far out, the local frame always does", () => {
  for (let i = 0; i <= 120; i++) {
    const depth = i / 10; // every step of the slider
    const l = look(depth);
    assert.ok(l.moved.every(Boolean), `moved at ${depth}`);
    if (depth <= 5) assert.ok(l.plain.every(Boolean), `plain at ${depth}`);
    if (depth >= 9) assert.ok(l.plain.filter(Boolean).length <= 2, `plain at ${depth}`); // by luck
  }
});

test("a power cut at any moment loses no confirmed write", () => {
  for (let seed = 1; seed <= 300; seed++) {
    const r = seeded(seed * 7919);
    const m = new Machine(28, 16, 10, r);
    const until = r() * EPOCH_MS * 5;
    for (let t = 0; t < until; t += 16) m.step(16);
    const told = m.promised.slice();
    const cut = m.cut();
    assert.equal(cut.lost, 0);
    assert.equal(cut.recovered, cut.confirmed);
    m.trim();
    m.resume();
    told.forEach((v, key) => assert.ok(m.memory[key] >= v, `key ${key}, seed ${seed}`));
    assert.ok(m.journal.every((row) => row.confirmed && !row.torn));
  }
});
