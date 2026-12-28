import { useEffect, useRef, useState } from "react";
import { loop, type Mounted, type Rgb, rgb, type Tick } from "../lib/canvas.ts";
import { dots as printer } from "../lib/gl.ts";
import { DOTS, LAP, passed, saved, track, unsaved } from "../lib/track.ts";
import { Roll } from "./Roll.tsx";
import "../styles/track.css";

type Phase = "race" | "dark" | "back";
const HOLD = 6; // seconds the result stays
const CLEAR = 0.7; // and in which it goes away
const DARK = 1500;
const BACK = 5200;
const NAMES = ["kiban-omega", "FASTER", "Tsavorite"] as const;
const HOW = ["synced every 5 ms", "saved every second", "saved every second"] as const;

const unit = (v: number) => Math.max(0, Math.min(1, v));
/** A dot lands: it swells past its size and settles. */
const land = (age: number) => {
  const k = unit(age / 0.34);
  return k < 0.35 ? (k / 0.35) * 1.5 : 1 + 0.5 * (1 - (k - 0.35) / 0.65) ** 2;
};
const count = (m: number) => (m < 1 ? `${Math.round(m * 1000)}K` : `${m.toFixed(1)}M`);

export default function Track() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const field = useRef<HTMLDivElement>(null);
  const clock = useRef<HTMLElement>(null);
  const tally = useRef<HTMLDListElement>(null);
  const view = useRef<Mounted>(null);
  // `t` is the time of the race in seconds, and `since` that of the phase.
  const live = useRef({ phase: "race" as Phase, t: 0, since: 0 });
  const [phase, setPhase] = useState<Phase>("race");
  const [cut, setCut] = useState<number>();

  useEffect(() => {
    const el = canvas.current;
    const box = field.current;
    if (!el || !box || !clock.current || !tally.current) return;
    const time = clock.current;
    const cells = tally.current.querySelectorAll("b");
    const tags = box.querySelectorAll<HTMLElement>(".tk-tag");
    const line = track();
    const chance = line.map(() => Math.random());
    const { fit, paint } = printer(el);
    const ghost = new Float32Array(DOTS * 4);
    const bright = new Float32Array(DOTS * 4);
    const grey = new Float32Array(DOTS * 4);
    let [fg, orange, block, dust]: Rgb[] = [];
    let [ox, oy, k] = [0, 0, 1];
    const write = (e: Element, text: string) => {
      if (e.textContent !== text) e.textContent = text;
    };

    const draw = ({ w, h, dt, calm, color, resized }: Tick) => {
      if (resized) {
        [fg, orange, block, dust] = (["--fg", "--or", "--block", "--dust"] as const).map((n) => rgb(color(n)));
        [ox, oy, k] = [box.offsetLeft, box.offsetTop, box.offsetWidth / 256];
        line.forEach((d, i) => ghost.set([ox + d.x * k, oy + d.y * k, Math.max(0.6, 0.55 * k), 0], i * 4));
        // Each tag stands where its runner is when kiban-omega is through.
        tags.forEach((tag, i) => {
          const end = Math.round(passed(i + 1, LAP));
          const front = line.slice(end - 9, end);
          const y = front.reduce((s, d) => s + d.y, 0) / front.length;
          tag.style.translate = `${Math.min(...front.map((d) => d.x)) * k}px ${y * k}px`;
        });
      }
      const s = live.current;
      if (!calm) {
        s.since += dt / 1000;
        if (s.phase === "race") s.t += dt / 1000;
        if (s.t > LAP + HOLD + CLEAR) s.t = 0;
      } else if (s.phase === "race") s.t = LAP;

      const t = Math.min(s.t, LAP);
      const rest = s.t - LAP; // how long the result has been up
      const back = s.phase === "back";
      const at = [0, 1, 2].map((i) => (back ? saved : passed)(i, t));
      let [n, m] = [0, 0];
      for (let i = 0; i < DOTS; i++) {
        const d = line[i];
        let x = ox + d.x * k;
        let y = oy + d.y * k;
        let size = 0;
        let hot = 0; // how much of it is not orange yet, or not any more
        let third = false;
        if (back) {
          // From the disk, in one sweep.
          const age = calm ? 9 : s.since - (i / DOTS) * 0.8;
          if (i < Math.floor(at[0])) size = land(age);
          hot = i < at[1] ? 1 : 0.55 * (1 - unit(age / 0.3));
          third = i < at[2];
        } else {
          const age = calm ? 9 : t + Math.max(0, rest) - i / (DOTS / LAP);
          size = i < at[0] ? land(age) : 0;
          const other = t + Math.max(0, rest) - i / (passed(1, 1) || 1);
          hot = i < at[1] ? unit(calm ? 1 : other / 0.16) : 0.55 * (1 - unit(age / 0.3));
          third = i < at[2];
          if (rest > 0 && !calm) {
            // A light runs along the track, and in the end the dots leave the way they came.
            size *= 1 + 0.22 * Math.exp(-(((i - ((rest * 330) % 1500) + 60) / 38) ** 2));
            size *= 1 - unit((rest - HOLD - (i / DOTS) * (CLEAR - 0.2)) / 0.2);
          }
          if (s.phase === "dark") {
            // Memory is gone, and everything in it falls.
            const fall = calm ? 9 : Math.max(0, s.since - 0.05 - chance[i] * 0.35);
            y += 1500 * fall * fall;
            x += (chance[(i * 7) % DOTS] - 0.5) * 90 * fall;
            size *= 1 - unit(fall / 0.75);
          }
        }
        if (size <= 0) continue;
        const r = d.r * k * 1.05 * size;
        if (third) grey.set([x, y, r, 1 - hot], 4 * m++);
        else bright.set([x, y, r, 1 - hot], 4 * n++);
      }
      paint(w, h, [
        { data: ghost, n: DOTS, one: dust, two: dust, same: !resized },
        { data: bright, n, one: fg, two: orange },
        { data: grey, n: m, one: block, two: orange },
      ]);
      cells.forEach((c, i) => write(c, `${Math.floor(at[i] + 1e-6)}M`));
      write(time, t.toFixed(t < LAP ? 2 : 1));
      box.toggleAttribute("data-done", s.phase === "race" && rest >= 0 && rest < HOLD);
      return false;
    };
    const v = loop(el, draw, fit);
    view.current = v;
    return () => {
      v.stop();
      document.documentElement.classList.remove("out", "relit");
    };
  }, []);

  useEffect(() => {
    const s = live.current;
    s.phase = phase;
    s.since = 0;
    if (phase === "race") s.t = 0;
    const root = document.documentElement.classList;
    root.toggle("out", phase === "dark");
    root.toggle("relit", phase === "back");
    view.current?.repaint();
    if (phase === "race") return;
    const id = setTimeout(() => setPhase(phase === "dark" ? "back" : "race"), phase === "dark" ? DARK : BACK);
    return () => clearTimeout(id);
  }, [phase]);

  const pull = () => {
    const s = live.current;
    if (phase !== "race") return;
    // While the result goes away there is nothing to lose, so it counts as the end of the lap.
    s.t = Math.min(s.t, LAP);
    setCut(s.t);
    setPhase("dark");
  };

  return (
    <figure className="tk" data-phase={phase}>
      <div className="tk-stage">
        <p className="tk-say dims">One dot is a million operations. This is real time.</p>
        <p className="tk-how dims">16 threads, 5% writes, all of it saved to disk</p>
        <canvas ref={canvas} aria-hidden="true" />
        <div className="tk-field" ref={field} aria-hidden="true">
          <p className="tk-mid" hidden={phase !== "race"}>
            <b ref={clock}>{LAP.toFixed(1)}</b>
            <span>seconds</span>
          </p>
          {phase === "back" && (
            <p className="tk-mid tk-zero">
              <b>0</b>
              <span>
                confirmed
                <br />
                writes lost
              </span>
            </p>
          )}
          <span className="tk-tag">FASTER</span>
          <span className="tk-tag">Tsavorite</span>
        </div>
      </div>
      <figcaption className="sr">
        A race along the Ω of the logo, in which one dot is a million operations. After {LAP.toFixed(1)} seconds kiban-omega has done{" "}
        {DOTS} million, FASTER {Math.floor(passed(1, LAP))} million and Tsavorite {Math.floor(passed(2, LAP))} million.
      </figcaption>
      <div className="tk-foot">
        <dl ref={tally}>
          {NAMES.map((name, i) => (
            <div key={name}>
              <dt>
                <i />
                {name}
              </dt>
              <dd>
                <b>{`${Math.floor(passed(i, LAP) + 1e-6)}M`}</b>
                <small key={phase} className="fresh">
                  {phase === "race" || cut === undefined ? HOW[i] : `${count(unsaved(i, cut))} writes not saved`}
                </small>
              </dd>
            </div>
          ))}
        </dl>
        <button type="button" className="cut" onClick={pull} aria-disabled={phase !== "race"}>
          <i aria-hidden="true" />
          <Roll>{phase === "race" ? (cut === undefined ? "Cut the power" : "Cut it again") : phase === "back" ? "Back up" : "Power’s out"}</Roll>
        </button>
      </div>
      <p className="sr" role="status">
        {phase === "dark" && "The power is out."}
        {phase === "back" &&
          cut !== undefined &&
          `Back up. kiban-omega lost 0 confirmed writes. Not saved yet: ${NAMES.map((who, i) => `${who} ${count(unsaved(i, cut))}`).join(", ")}.`}
      </p>
    </figure>
  );
}
