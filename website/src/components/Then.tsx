import { type PointerEvent, useEffect, useRef, useState } from "react";
import { glide, type Mounted, mount, type Rgb, rgb } from "../lib/canvas.ts";
import { Roll } from "./Roll.tsx";
import { Slider } from "./Slider.tsx";

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const JUNE = 5; // Ana moves
const AUGUST = 7; // and the agent hears of it
const PRESETS = [
  ["In March?", 2, 11],
  ["In June?", JUNE, 11],
  ["In June, as it believed in June?", JUNE, JUNE],
] as const;

/** What a bitemporal search returns: the newest fact that was true then, out of those known by then. */
const oslo = (then: number, known: number) => then >= JUNE && known >= AUGUST;

const near = (a: number, b: number) => Math.max(0, 1 - Math.abs(a - b));

/** Twelve by twelve months. The cross runs to where `to` points, and the squares near it grow and light up. */
function plane(canvas: HTMLCanvasElement, to: { x: number; y: number; held: boolean }): Mounted {
  const at = { x: to.x, y: to.y };
  let [dim, fg]: Rgb[] = [];
  return mount(canvas, ({ g, w, h, dt, calm, color, resized }) => {
    if (resized) [dim, fg] = [rgb(color("--dim")), rgb(color("--fg"))];
    const ms = to.held ? 26 : 70;
    at.x = calm ? to.x : glide(at.x, to.x, dt, ms);
    at.y = calm ? to.y : glide(at.y, to.y, dt, ms);
    const dpr = canvas.width / w;
    const pitch = w / 12;
    // Squares rest at half, 7/10 or all of their place, on whole pixels, and move freely in between.
    const edge = (v: number) => Math.round(v * pitch * dpr) / dpr;
    const span = (i: number, on: number, both: number) => {
      const [a, b, c] = [0.25, 0.15, 0].map((m) => [edge(i + m), edge(i + 1 - m)]);
      return [0, 1].map((k) => a[k] + (b[k] - a[k]) * on + (c[k] - b[k]) * both);
    };
    g.clearRect(0, 0, w, h);
    for (let y = 0; y < 12; y++) {
      const row = near(y, at.y);
      for (let x = 0; x < 12; x++) {
        const col = near(x, at.x);
        const on = Math.max(row, col);
        const [x0, x1] = span(x, on, row * col);
        const [y0, y1] = span(11 - y, on, row * col);
        g.fillStyle = oslo(x, y) ? color("--or") : on ? `rgb(${dim.map((v, i) => (v + (fg[i] - v) * on) * 255).join(" ")})` : color("--dim");
        g.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
    return at.x === to.x && at.y === to.y;
  });
}

export default function Then() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const view = useRef<Mounted>(null);
  const to = useRef({ x: 2, y: 11, held: false });
  const [then, setThen] = useState(2);
  const [known, setKnown] = useState(11);
  const moved = oslo(then, known);
  const short = (m: number) => MONTHS[m].slice(0, 3).toLowerCase();

  useEffect(() => {
    const v = canvas.current && plane(canvas.current, to.current);
    view.current = v;
    return () => v?.stop();
  }, []);
  useEffect(() => {
    if (!to.current.held) Object.assign(to.current, { x: then, y: known });
    view.current?.repaint();
  }, [then, known]);

  const point = (e: PointerEvent<HTMLCanvasElement>) => {
    if (e.type === "pointerdown") {
      e.currentTarget.setPointerCapture(e.pointerId);
      to.current.held = true;
    }
    if (!to.current.held) return;
    // The cross follows the pointer, the answer the month it is closest to.
    const r = e.currentTarget.getBoundingClientRect();
    const month = (v: number, size: number) => Math.max(0, Math.min(11, (v / size) * 12 - 0.5));
    const x = month(e.clientX - r.left, r.width);
    const y = 11 - month(e.clientY - r.top, r.height);
    Object.assign(to.current, { x, y });
    setThen(Math.round(x));
    setKnown(Math.round(y));
    view.current?.repaint();
  };
  const drop = () => {
    Object.assign(to.current, { x: Math.round(to.current.x), y: Math.round(to.current.y), held: false });
    view.current?.repaint();
  };

  const facts = [
    {
      text: "Ana moved to Oslo",
      when: "true from June, learned in August",
      state: moved ? "answer" : known < AUGUST ? "not known yet" : "not true yet",
    },
    {
      text: "Ana lives in Lisbon",
      when: "true from January, learned in January",
      state: moved ? "superseded" : "answer",
    },
  ];
  if (!moved) facts.reverse();

  return (
    <div className="then">
      <div className="plane">
        <p className="plane-y" aria-hidden="true">
          What it knew by <b><Roll ms={300}>{MONTHS[known]}</Roll></b>
        </p>
        <p className="plane-m" aria-hidden="true">
          {[...MONTHS].reverse().map((m, i) => (
            <span key={m} className={11 - i === known ? "on" : undefined}>
              {m[0]}
            </span>
          ))}
        </p>
        <canvas ref={canvas} onPointerDown={point} onPointerMove={point} onPointerUp={drop} onPointerCancel={drop} aria-hidden="true" />
        <p className="plane-x" aria-hidden="true">
          {MONTHS.map((m, i) => (
            <span key={m} className={i === then ? "on" : undefined}>
              {m[0]}
            </span>
          ))}
        </p>
        <p className="plane-t" aria-hidden="true">
          Asked about <b><Roll ms={300}>{MONTHS[then]}</Roll></b>
        </p>
      </div>
      <div className="ask">
        <p className="q">Where did Ana live in <Roll ms={300}>{`${MONTHS[then]}?`}</Roll></p>
        <p className={moved ? "a os" : "a"} role="status">
          <Roll ms={650}>{moved ? "Oslo." : "Lisbon."}</Roll>
        </p>
        <ol className="facts">
          {facts.map((f) => (
            <li key={f.text} className={f.state === "answer" ? "hit" : undefined}>
              <span>
                {f.text}
                <small>{f.when}</small>
              </span>
              <em><Roll>{f.state}</Roll></em>
            </li>
          ))}
        </ol>
        <div className="dials">
          <label>
            <span>
              Ask about <b>{MONTHS[then]}</b>
            </span>
            <Slider max={11} value={then} onChange={setThen} text={MONTHS[then]} />
          </label>
          <label>
            <span>
              Using what it knew by <b>{MONTHS[known]}</b>
            </span>
            <Slider max={11} value={known} onChange={setKnown} text={MONTHS[known]} />
          </label>
        </div>
        <div className="presets">
          {PRESETS.map(([text, t, k]) => (
            <button
              key={text}
              type="button"
              className="mini"
              aria-pressed={t === then && k === known}
              onClick={() => {
                setThen(t);
                setKnown(k);
              }}
            >
              {text}
            </button>
          ))}
        </div>
      </div>
      <pre className="call">
        <code>
          db.search_cognitive(42, "where does Ana live?", q, <b>as_of_valid={short(then)}</b>, <b>as_of_tx={short(known)}</b>)
        </code>
      </pre>
    </div>
  );
}
