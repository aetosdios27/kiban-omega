import { HOT } from "../data/bench.ts";
import { OMEGA } from "../data/omega.ts";

/** The Ω is a race track: from its left foot, over the arch, to its right foot. One dot is a million operations. */
export const DOTS = OMEGA.length / 3;
/** Millions of operations a second while saving, 8-byte values, 5% writes: kiban-omega, FASTER, Tsavorite. */
export const RATES = HOT.saving["8"].z5 as readonly [number, number, number];
/** Seconds between two saves. tools/hotrace/README.md, "What a crash can cost". */
export const SAVES = [0.005, 1, 1] as const;
const WRITES = 0.05;
/** Seconds until kiban-omega is through. */
export const LAP = DOTS / RATES[0];

/** How many dots a runner has passed after `t` seconds. */
export const passed = (who: number, t: number) => Math.min(DOTS, RATES[who] * t);
/** The same for what is on disk. Saving itself takes no time here, which flatters all three alike. */
export const saved = (who: number, t: number) => passed(who, Math.floor(t / SAVES[who] + 1e-9) * SAVES[who]);
/** Millions of writes that the next save would have taken along. */
export const unsaved = (who: number, t: number) => (passed(who, t) - saved(who, t)) * WRITES;

export interface Dot {
  x: number;
  y: number;
  r: number;
}

/** The dots in the order in which a runner passes them, on the 256 x 256 field of the logo. */
export function track(): Dot[] {
  const dots = Array.from({ length: DOTS }, (_, i) => ({ x: OMEGA[3 * i], y: OMEGA[3 * i + 1], r: OMEGA[3 * i + 2] }));
  const near = dots.map((a) => {
    const js: number[] = [];
    for (let j = 0; j < DOTS; j++) if ((a.x - dots[j].x) ** 2 + (a.y - dots[j].y) ** 2 < 64) js.push(j);
    return js;
  });
  // The way through the dots from one end of the Ω.
  const from = (start: (d: Dot) => boolean) => {
    const far = dots.map((d) => (start(d) ? 0 : Infinity));
    const open = new Set(dots.keys());
    while (open.size) {
      let at = -1;
      for (const i of open) if (at < 0 || far[i] < far[at]) at = i;
      open.delete(at);
      for (const j of near[at]) far[j] = Math.min(far[j], far[at] + Math.sqrt((dots[j].x - dots[at].x) ** 2 + (dots[j].y - dots[at].y) ** 2));
    }
    return far;
  };
  const a = from((d) => d.x < 24 && d.y > 204);
  const b = from((d) => d.x > 234 && d.y > 204);
  // Measured from both ends, the front stands straight across the stroke. The sum grows only off the way, in
  // the inner ends of the feet, so those light up from the leg outwards.
  return dots.map((d, i) => ({ d, at: a[i] - b[i] + 0.08 * (a[i] + b[i]) })).sort((p, q) => p.at - q.at).map(({ d }) => d);
}
