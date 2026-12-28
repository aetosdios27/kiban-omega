import type { Rgb } from "./canvas.ts";

/**
 * Compiles a program, or returns null without a graphics card: there the 2D canvas is faster. It compiles again if
 * the browser takes the card away for a while.
 */
export function program(canvas: HTMLCanvasElement, vertex: string, fragment: string, ready: (gl: WebGLRenderingContext, p: WebGLProgram) => void) {
  const gl = canvas.getContext("webgl", { antialias: false, failIfMajorPerformanceCaveat: true });
  if (!gl) return null;
  const make = () => {
    const p = gl.createProgram();
    for (const [type, code] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ] as const) {
      const s = gl.createShader(type);
      if (!s) return;
      gl.shaderSource(s, code);
      gl.compileShader(s);
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, 0, "mark");
    gl.linkProgram(p);
    gl.useProgram(p);
    gl.enableVertexAttribArray(0);
    ready(gl, p);
  };
  canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
  canvas.addEventListener("webglcontextrestored", make);
  make();
  return gl;
}

const VERTEX = `
attribute vec4 mark;
uniform vec2 size;
uniform float dpr;
varying float r;
varying float mixed;
void main() {
  r = mark.z * dpr;
  mixed = mark.w;
  gl_Position = vec4(mark.xy / size * vec2(2., -2.) + vec2(-1., 1.), 0., 1.);
  gl_PointSize = 2. * r + 2.;
}`;
const FRAGMENT = `
precision highp float;
uniform vec3 one;
uniform vec3 two;
varying float r;
varying float mixed;
void main() {
  float d = length(gl_PointCoord - .5) * (2. * r + 2.);
  float a = clamp(r + .5 - d, 0., 1.) * min(1., r * 2.);
  gl_FragColor = vec4(mix(one, two, mixed) * a, a);
}`;

export interface Layer {
  /** x, y, radius, and how much of the second color, for each dot. */
  data: Float32Array;
  n: number;
  one: Rgb;
  two: Rgb;
  /** The same dots as the last time, so they are on the graphics card already. */
  same?: boolean;
}

/** Draws thousands of round dots. The graphics card does it, or the 2D canvas where there is none. */
export function dots(canvas: HTMLCanvasElement): { fit: (dpr: number) => void; paint: (w: number, h: number, layers: Layer[]) => void } {
  let dpr = 1;
  let at: Record<string, WebGLUniformLocation | null> = {};
  let buffers: (WebGLBuffer | null)[] = [];
  let sent: (Float32Array | undefined)[] = [];
  const gl = program(canvas, VERTEX, FRAGMENT, (g, p) => {
    buffers = [];
    sent = [];
    at = Object.fromEntries(["size", "dpr", "one", "two"].map((n) => [n, g.getUniformLocation(p, n)]));
    g.enable(g.BLEND);
    g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
  });
  const g2 = gl ? null : canvas.getContext("2d");

  return {
    fit: (v) => {
      dpr = v;
      gl?.viewport(0, 0, canvas.width, canvas.height);
      g2?.setTransform(v, 0, 0, v, 0, 0);
    },
    paint: (w, h, layers) => {
      if (gl) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform2f(at.size, w, h);
        gl.uniform1f(at.dpr, dpr);
        layers.forEach(({ data, n, one, two, same }, i) => {
          buffers[i] ??= gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buffers[i]);
          if (!same || sent[i] !== data) gl.bufferData(gl.ARRAY_BUFFER, data.subarray(0, n * 4), same ? gl.STATIC_DRAW : gl.STREAM_DRAW);
          sent[i] = data;
          gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
          gl.uniform3fv(at.one, one);
          gl.uniform3fv(at.two, two);
          gl.drawArrays(gl.POINTS, 0, n);
        });
        return;
      }
      if (!g2) return;
      g2.clearRect(0, 0, w, h);
      for (const { data, n, one, two } of layers) {
        for (const [c, second] of [
          [one, false],
          [two, true],
        ] as const) {
          g2.fillStyle = `rgb(${c.map((v) => v * 255).join(" ")})`;
          g2.beginPath();
          for (let i = 0; i < n * 4; i += 4) {
            if (data[i + 3] > 0.5 !== second) continue;
            g2.moveTo(data[i] + data[i + 2], data[i + 1]);
            g2.arc(data[i], data[i + 1], data[i + 2], 0, 6.2832);
          }
          g2.fill();
        }
      }
    },
  };
}
