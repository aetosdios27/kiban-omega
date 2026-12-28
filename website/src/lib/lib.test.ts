import assert from "node:assert/strict";
import { test } from "node:test";
import { encode, inv, mul, rebuild } from "./gf256.ts";
import { look } from "./hyperbolic.ts";
import { add, equal, ofRecord, ofRun, sub } from "./lthash.ts";
import { DOTS, LAP, passed, saved, SAVES, track, unsaved } from "./track.ts";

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

test("the race goes once around the Ω, and a crash costs at most what came since the last save", () => {
  const line = track();
  assert.equal(new Set(line).size, DOTS);
  assert.ok(line[0].x < 24 && line[DOTS - 1].x > 230);
  // No jumps: after the seven rows of the start, every dot touches one passed before it or in the same moment.
  for (let i = 14; i < DOTS; i++) {
    assert.ok(line.slice(0, i + 8).some((d) => d !== line[i] && Math.hypot(d.x - line[i].x, d.y - line[i].y) < 8), `dot ${i}`);
  }
  assert.equal(Math.round(passed(0, LAP)), DOTS);
  for (let t = 0; t <= LAP; t += 0.0013) {
    for (const who of [0, 1, 2]) {
      const gone = passed(who, t) - saved(who, t);
      assert.ok(gone >= -1e-6 && gone <= passed(who, SAVES[who]) + 1e-6);
      assert.ok(Math.abs(unsaved(who, t) - gone * 0.05) < 1e-9);
    }
  }
});
