/**
 * A cloud of points near depth r of hyperbolic space, and its nearest neighbours three ways: in f64,
 * in f32 as it is, and in f32 after the Lorentz boost that takes the cloud to the origin. The last is
 * what MobiusConeIndex does before it quantizes (src/vector/mobius.rs).
 */
export const DIM = 16;
export const POINTS = 400;
const K = 10;
const f = Math.fround;

type Point = Float64Array; // Lorentz: [time, ...space]

function random(seed: number) {
  let s = seed;
  const next = () => ((s = (s * 48271) % 2147483647) - 1) / 2147483646;
  return () => Math.sqrt(-2 * Math.log(next() || 1e-9)) * Math.cos(2 * Math.PI * next());
}

/** The point at distance `r` from the origin, in the direction `v`. */
function at(v: Float64Array, r: number): Point {
  const n = Math.hypot(...v);
  const p = new Float64Array(DIM + 1);
  p[0] = Math.cosh(r);
  for (let i = 0; i < DIM; i++) p[i + 1] = (v[i] / n) * Math.sinh(r);
  return p;
}

/** The Lorentz boost that takes the origin to `c`. */
function boost(c: Point, x: Point): Point {
  let d = 0;
  for (let i = 1; i <= DIM; i++) d += c[i] * x[i];
  const k = d / (1 + c[0]) + x[0];
  const y = new Float64Array(DIM + 1);
  for (let i = 1; i <= DIM; i++) y[i] = x[i] + k * c[i];
  y[0] = c[0] * x[0] + d;
  return y;
}

const cosh64 = (q: Point, x: Point) => {
  let s = q[0] * x[0];
  for (let i = 1; i <= DIM; i++) s -= q[i] * x[i];
  return s;
};

/** The same, but every number is rounded to 32 bits, as in a loop over f32. */
const cosh32 = (q: Point, x: Point) => {
  let s = 0;
  for (let i = 1; i <= DIM; i++) s = f(s + f(f(q[i]) * f(x[i])));
  return f(f(f(q[0]) * f(x[0])) - s);
};

const top = (score: (i: number) => number) =>
  Array.from({ length: POINTS }, (_, i) => [score(i), i] as const)
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
    .slice(0, K)
    .map(([, i]) => i);

const gauss = random(19);
const direction = () => Float64Array.from({ length: DIM }, gauss);
const heading = direction();
const query = at(direction(), 0.3);
const cloud = Array.from({ length: POINTS }, () => at(direction(), 0.6 + 0.12 * Math.abs(gauss())));
// The ten neighbours are the same at every depth: a boost changes no distance.
export const NEIGHBOURS = top((i) => cosh64(query, cloud[i]));

export interface Look {
  /** Which of the ten true neighbours a search finds, in order. */
  plain: boolean[];
  moved: boolean[];
  /** cosh of the distance to the nearest neighbour. */
  truth: number;
  plainAnswer: number;
  movedAnswer: number;
}

export function look(depth: number): Look {
  const c = at(heading, depth);
  const q = boost(c, query);
  const far = cloud.map((x) => boost(c, x));
  // Back to the origin in f64, as the engine does it. Only what is left there is rounded to f32.
  const back = c.map((v, i) => (i ? -v : v));
  const nearQ = boost(back, q);
  const near = far.map((x) => boost(back, x));
  const a = top((i) => cosh32(q, far[i]));
  const b = top((i) => cosh32(nearQ, near[i]));
  const best = NEIGHBOURS[0];
  return {
    plain: NEIGHBOURS.map((i) => a.includes(i)),
    moved: NEIGHBOURS.map((i) => b.includes(i)),
    truth: cosh64(query, cloud[best]),
    plainAnswer: cosh32(q, far[best]),
    movedAnswer: cosh32(nearQ, near[best]),
  };
}
