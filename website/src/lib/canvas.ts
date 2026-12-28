export interface Frame {
  g: CanvasRenderingContext2D;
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

export interface Mounted {
  stop: () => void;
  repaint: () => void;
}

/**
 * Runs `draw` for a canvas that fills its CSS box: at the resolution of the screen, only while it can
 * be seen, and once per change when the visitor asked for less motion.
 */
export function mount(canvas: HTMLCanvasElement, draw: (f: Frame) => void, fps = 60): Mounted {
  const g = canvas.getContext("2d");
  if (!g) return { stop: () => undefined, repaint: () => undefined };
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
    const calm = less.matches;
    if (!calm) ask();
    if (prev && !resized && !calm && now - prev < 1000 / fps - 2) return;
    if (!w || !h) return;
    first ||= now;
    const dt = prev ? Math.min(50, now - prev) : 16;
    prev = now;
    draw({ g, w, h, t: (now - first) / 1000, dt, resized, calm, color });
    resized = false;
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
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    resized = true;
    ask();
  };
  const fresh = () => {
    colors = new Map();
    resized = true;
    ask();
  };

  const ro = new ResizeObserver(size);
  const io = new IntersectionObserver(([e]) => {
    seen = e.isIntersecting;
    prev = 0;
    ask();
  });
  const mo = new MutationObserver(fresh);
  ro.observe(canvas);
  io.observe(canvas);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
  less.addEventListener("change", fresh);
  document.addEventListener("visibilitychange", ask);
  const stop = () => {
    cancelAnimationFrame(raf);
    ro.disconnect();
    io.disconnect();
    mo.disconnect();
    less.removeEventListener("change", fresh);
    document.removeEventListener("visibilitychange", ask);
  };
  return { stop, repaint: fresh };
}

/** Prints a field of brightness, 0 to 1, as the hexagonal halftone of the logo. */
export function halftone(g: CanvasRenderingContext2D, field: Float32Array, cols: number, rows: number, p: number, ink: string) {
  g.fillStyle = ink;
  g.beginPath();
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const r = p * 0.6 * Math.sqrt(Math.min(1, field[y * cols + x]));
      if (r < p * 0.13) continue;
      const X = (x + (y & 1) * 0.5) * p;
      const Y = y * p * HEX;
      g.moveTo(X + r, Y);
      g.arc(X, Y, r, 0, 6.2832);
    }
  }
  g.fill();
}
/** The distance between rows of a hexagonal lattice, for a distance of 1 between columns. */
export const HEX = 0.8742;
