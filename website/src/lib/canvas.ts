export interface Tick {
  w: number;
  h: number;
  /** Seconds since the canvas was first drawn, and milliseconds since the last frame. */
  t: number;
  dt: number;
  resized: boolean;
  /** The visitor asked for less motion: draw a still. */
  calm: boolean;
  color: (name: `--${string}`) => string;
}
export interface Frame extends Tick {
  g: CanvasRenderingContext2D;
}

export interface Mounted {
  stop: () => void;
  /** Draws again, also after `draw` said that it is done. */
  repaint: () => void;
}

/**
 * Runs `draw` on every frame of the screen, 60 or 144 a second, for a canvas that fills its CSS box:
 * at the resolution of the screen, and only while it can be seen. Once nothing moves `draw` returns
 * true, and it is left alone until `repaint`. With less motion it draws once per change.
 */
export function loop(canvas: HTMLCanvasElement, draw: (f: Tick) => boolean | undefined, fit?: (dpr: number) => void): Mounted {
  const less = matchMedia("(prefers-reduced-motion: reduce)");
  let colors = new Map<string, string>();
  let raf = 0;
  let seen = false;
  let first = 0;
  let prev = 0;
  let w = 0;
  let h = 0;
  let resized = true;

  const color = (name: string) => {
    let c = colors.get(name);
    if (!c) colors.set(name, (c = getComputedStyle(canvas).getPropertyValue(name).trim()));
    return c;
  };
  const paint = (now: number) => {
    raf = 0;
    if (!w || !h) return;
    const calm = less.matches;
    first ||= now;
    const dt = prev ? Math.max(0, Math.min(50, now - prev)) : 8;
    prev = now;
    const done = draw({ w, h, t: (now - first) / 1000, dt, resized, calm, color });
    resized = false;
    if (calm || done) prev = 0;
    else ask();
  };
  const ask = () => {
    if (!raf && seen && !document.hidden) raf = requestAnimationFrame(paint);
  };
  const size = () => {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(2, devicePixelRatio || 1);
    w = Math.round(box.width);
    h = Math.round(box.height);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    fit?.(dpr);
    resized = true;
    ask();
  };
  const fresh = () => {
    colors = new Map();
    resized = true;
    ask();
  };
  const back = () => {
    prev = 0;
    ask();
  };

  const ro = new ResizeObserver(size);
  const io = new IntersectionObserver(([e]) => {
    seen = e.isIntersecting;
    back();
  });
  const mo = new MutationObserver(fresh);
  ro.observe(canvas);
  io.observe(canvas);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
  less.addEventListener("change", fresh);
  document.addEventListener("visibilitychange", back);
  canvas.addEventListener("webglcontextrestored", fresh);
  const stop = () => {
    cancelAnimationFrame(raf);
    ro.disconnect();
    io.disconnect();
    mo.disconnect();
    less.removeEventListener("change", fresh);
    document.removeEventListener("visibilitychange", back);
    canvas.removeEventListener("webglcontextrestored", fresh);
  };
  return { stop, repaint: ask };
}

/** `loop` with a 2D context whose unit is a CSS pixel. */
export function mount(canvas: HTMLCanvasElement, draw: (f: Frame) => boolean | undefined): Mounted {
  const g = canvas.getContext("2d");
  if (!g) return { stop: () => undefined, repaint: () => undefined };
  return loop(
    canvas,
    (f) => draw({ ...f, g }),
    (dpr) => g.setTransform(dpr, 0, 0, dpr, 0, 0),
  );
}

/** Moves `at` towards `to` by what is left of it: after `ms` a third remains, whatever the frame rate. */
export function glide(at: number, to: number, dt: number, ms: number): number {
  const next = to + (at - to) * Math.exp(-dt / ms);
  return Math.abs(next - to) < 1e-3 ? to : next;
}

/** The distance between rows of a hexagonal lattice, for a distance of 1 between columns. */
export const HEX = 0.8742;

export type Rgb = [number, number, number];

/** A color of the page as three numbers from 0 to 1. */
export function rgb(css: string): Rgb {
  const g = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d");
  if (!g) return [0, 0, 0];
  g.fillStyle = css;
  g.fillRect(0, 0, 1, 1);
  const [r, a, b] = g.getImageData(0, 0, 1, 1).data;
  return [r / 255, a / 255, b / 255];
}
