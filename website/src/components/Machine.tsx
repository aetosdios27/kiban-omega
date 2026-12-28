import { useEffect, useRef, useState } from "react";
import { Roll } from "./Roll.tsx";
import { type Frame, glide, type Mounted, mount } from "../lib/canvas.ts";
import { type Cut, DROP_MS, EPOCH_MS, FRAMES, Machine as Model, type Stripe, THREADS } from "../lib/machine.ts";
import "../styles/machine.css";

type Phase = "run" | "dark" | "boot" | "back";
const DARK = 1100;
const LINE = 620;
const BOOT = LINE * 3 + 500;
const BACK = 2600;

const n = (v: number) => v.toLocaleString("en-US");
const ease = (k: number) => 1 - (1 - k) ** 3;
const unit = (v: number) => Math.max(0, Math.min(1, v));
const place = (e: HTMLElement) => ({ x: e.offsetLeft, y: e.offsetTop, w: e.offsetWidth, h: e.offsetHeight });

export default function Machine() {
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const model = useRef<Model>(null);
  const view = useRef<Mounted>(null);
  const live = useRef({ phase: "run" as Phase, since: 0 });
  const [phase, setPhase] = useState<Phase>("run");
  const [cut, setCut] = useState<Cut>();
  const [line, setLine] = useState(0);
  const [last, setLast] = useState({ epoch: 11, writes: 68, saved: 41 });

  useEffect(() => {
    const el = canvas.current;
    const box = stage.current;
    if (!el || !box) return;
    const label = box.children[0] as HTMLElement;
    const parts = [label, ...box.querySelectorAll<HTMLElement>("[data-m]")];
    let places = parts.map(place);
    let told = 0;
    // What the log shows runs after what it holds.
    const full = new WeakMap<Stripe, number[]>();
    let scrolled = -1;

    const tell = (m: Model) => {
      if (m.epoch === told) return;
      told = m.epoch;
      setLast({ epoch: m.epoch, writes: m.lastWrites, saved: m.lastSaved });
    };

    const draw = ({ g, w, h, dt, calm, color, resized }: Frame) => {
      if (resized) places = parts.map(place);
      const [left, table, gauge, journal, log] = places;
      const pitch = (table.h - 16) / THREADS;
      const cols = Math.round((table.w - 12) / (pitch * 4 + 4)) * 4;
      const rows = Math.floor((journal.h - 16 + 4) / 12);
      let m = model.current;
      if (!m || m.cols !== cols || m.journalRows !== rows) {
        model.current = m = new Model(cols, THREADS, rows);
        scrolled = -1;
      }
      const { phase } = live.current;
      if (!calm) live.current.since += dt;
      const since = live.current.since;
      if (phase === "run" && !calm) m.step(dt);
      if (phase === "boot") m.heal(calm ? 1 : (since - LINE) / LINE);
      if (phase === "back") m.restore(calm ? cols : Math.ceil((since / 700) * cols));
      tell(m);

      const fg = color("--fg");
      const or = color("--or");
      const hl = color("--hl");
      const dim = color("--dim");
      // The table lights up again from the left.
      const lit = phase === "back" && !calm ? (since / 700) * cols : cols + 9;
      const cell = Math.round(pitch * 0.7);
      const inset = Math.floor((pitch - cell) / 2);
      const X = (key: number) => {
        const c = key % cols;
        return table.x + 8 + c * pitch + (c >> 2) * 4 + inset;
      };
      const Y = (key: number) => table.y + 8 + Math.floor(key / cols) * pitch + inset;
      const lane = (i: number) => table.y + 8 + i * pitch + Math.floor(pitch / 2);
      const off = phase === "dark" || phase === "boot";
      const x0 = left.x;
      g.clearRect(0, 0, w, h);

      // The threads, each on a line of its own that ends at the table.
      for (let i = 0; i < THREADS; i++) {
        g.fillStyle = hl;
        g.fillRect(x0 + 16, lane(i), table.x - x0 - 16, 1);
        g.fillStyle = off ? hl : fg;
        g.fillRect(x0, lane(i) - 2, 12, 5);
      }

      // The table: four slots to a pocket, a pocket to a cache line.
      if (!off) {
        for (let key = 0; key < m.cells; key++) {
          const x = X(key);
          const y = Y(key);
          if (!m.memory[key]) {
            g.fillStyle = dim;
            g.fillRect(x + (cell >> 1) - 1, y + (cell >> 1) - 1, 2, 2);
            continue;
          }
          g.fillStyle = m.dirty[key] ? or : fg;
          const grown = unit((lit - (key % cols)) / 6);
          const air = ((cell - 2) / 2) * (1 - grown);
          g.fillRect(x + air, y + air, cell - 2 * air, cell - 2 * air);
          if (m.heat[key] > 0) {
            g.globalAlpha = m.heat[key] * 0.5;
            g.strokeStyle = or;
            g.lineWidth = 1;
            const o = 3 * (1 - m.heat[key]) + 0.5;
            g.strokeRect(x - o, y - o, cell + 2 * o, cell + 2 * o);
            g.globalAlpha = 1;
          }
        }
        // Writes run along the thread's line, then up or down to their slot.
        g.fillStyle = or;
        for (const f of m.flights) {
          const x1 = X(f.key) + (cell >> 1);
          const y0 = lane(f.thread);
          const y1 = Y(f.key) + (cell >> 1);
          const start = x0 + 16;
          const across = x1 - start;
          const down = Math.abs(y1 - y0);
          const gone = f.age * (across + down);
          const from = Math.max(0, gone - 22);
          if (from < across) g.fillRect(start + from, y0, Math.min(gone, across) - from, 1);
          if (gone > across) {
            const a = Math.max(0, from - across);
            const b = gone - across;
            g.fillRect(x1, y1 > y0 ? y0 + a : y0 - b, 1, b - a);
          }
          const hx = gone < across ? start + gone : x1;
          const hy = gone < across ? y0 : y0 + Math.sign(y1 - y0) * (gone - across);
          g.fillRect(hx - 2, hy - 2, 5, 5);
        }
      }

      // The epoch: a ruler of five milliseconds.
      const gx = gauge.x;
      const gw = gauge.w - 1;
      const gy = gauge.y + (gauge.h >> 1);
      const part = off || phase === "back" ? 0 : calm ? 1 : m.clock / EPOCH_MS;
      for (let i = 0; i <= 25; i++) {
        g.fillStyle = i / 25 <= part && part > 0 ? or : hl;
        const tall = i % 5 ? 5 : 11;
        g.fillRect(gx + Math.round((gw * i) / 25), gy - tall, 1, tall);
      }
      g.fillStyle = hl;
      g.fillRect(gx, gy, gw + 1, 1);
      if (part > 0) {
        g.fillStyle = or;
        g.fillRect(gx, gy - 1, gw * part, 3);
        g.fillRect(gx + gw * part - 3, gy - 3, 7, 7);
      }

      // The journal: a digest, then one mark for each key saved. The newest record is at the bottom.
      const jx = journal.x + 8;
      const jy = journal.y + 8;
      const jw = journal.w - 16;
      const row = m.journal.at(-1);
      const fresh = row && !row.confirmed && !row.torn && !calm;
      const above = Math.max(0, m.journal.length - rows);
      const slide = above && fresh && phase === "run" ? 1 - ease(Math.min(1, m.clock / 320)) : 0;
      const most = Math.floor((jw - 12) / 4);
      g.save();
      g.beginPath();
      g.rect(jx, journal.y + 1, jw, journal.h - 2);
      g.clip();
      m.journal.forEach((r, i) => {
        // The row that leaves at the top fades out on its way.
        const seen = i < above ? slide : 1;
        if (!seen) return;
        g.globalAlpha = seen;
        const y = jy + (i - above + slide) * 12;
        const keys = Math.min(most, r.keys.length);
        const done = r.torn ? Math.floor(keys * r.written) : keys * r.written;
        g.fillStyle = r.confirmed ? fg : or;
        if (r.written > 0) g.fillRect(jx, y, 8, 8);
        for (let k = 0; k < done; k++) {
          // A torn record: what had been on its way got there in part.
          if (r.torn && k > done * 0.55 && (k * 7) % 5 < 2) continue;
          const short = r.torn && k > done * 0.55 ? (k * 5) % 5 : 0;
          g.fillRect(jx + 12 + k * 4, y, 3 * Math.min(1, done - k), 8 - short);
        }
        if (r.torn) {
          g.globalAlpha = 0.45;
          for (let k = done; k < keys; k++) g.fillRect(jx + 12 + k * 4, y + 7, 3, 1);
        }
        g.globalAlpha = 1;
      });
      g.restore();
      // Keys on their way from memory to the record.
      if (phase === "run") {
        g.fillStyle = or;
        m.drops.forEach((d, k) => {
          const e = d.age * d.age;
          const x1 = jx + 12 + (k % most) * 4 + 1;
          const y1 = jy + (rows - 1) * 12 + 4;
          const x = X(d.key) + cell / 2;
          const y = Y(d.key) + cell / 2;
          const s = Math.max(3, cell * (1 - e));
          g.fillRect(x + (x1 - x) * e - s / 2, y + (y1 - y) * e - s / 2, s, s);
        });
      }

      // The log: stripes of four frames and their parity.
      const lx = log.x + 8;
      const ly = log.y + 8;
      const lw = log.w - 16;
      const fw = Math.floor((lw - 4 * (FRAMES - 1)) / FRAMES);
      const step = (lw - fw) / (FRAMES - 1);
      scrolled = scrolled < 0 || calm ? m.striped : glide(scrolled, m.striped, dt, 90);
      const hidden = Math.max(0, m.stripes.length - rows);
      const late = Math.min(1, m.striped - scrolled);
      m.stripes.forEach((s, i) => {
        const seen = i < hidden ? late : 1;
        if (!seen) return;
        g.globalAlpha = seen;
        const y = ly + (i - hidden + late) * 12;
        let have = full.get(s);
        if (!have) full.set(s, (have = scrolled === m.striped ? [...s.frames] : s.frames.map(() => 0)));
        s.frames.forEach((want, k) => {
          const part = (have[k] = calm ? want : glide(have[k], want, dt, 110));
          const x = Math.round(lx + k * step);
          g.fillStyle = hl;
          g.fillRect(x, y + 7, fw, 1);
          if (part <= 0) return;
          if (s.torn === k && s.healed < 1) {
            // Half of the frame is missing. It fills up again from the left as it is computed.
            g.fillStyle = or;
            for (let q = 0; q < fw; q += 4) if ((q * 13) % 7 < 3) g.fillRect(x + q, y + ((q * 5) % 3), 3, 6 - ((q * 3) % 4));
            g.fillRect(x, y, fw * s.healed, 8);
            return;
          }
          g.fillStyle = s.torn === k ? or : fg;
          if (k < FRAMES - 1) g.fillRect(x, y, fw * part, 8);
          else for (let q = 0; q < fw * part; q += 4) g.fillRect(x + q, y, 2, 8);
        });
        if (s.torn >= 0 && s.healed > 0 && s.healed < 1 && phase === "boot") {
          g.fillStyle = or;
          g.fillRect(lx, y + 9, lw * Math.min(1, s.healed * 1.4), 1);
        }
      });
      g.globalAlpha = 1;
      return false;
    };

    const v = mount(el, draw);
    view.current = v;
    // With less motion, epochs pass without anything flying.
    const less = matchMedia("(prefers-reduced-motion: reduce)");
    const slow = setInterval(() => {
      const m = model.current;
      if (!m || !less.matches || document.hidden || live.current.phase !== "run") return;
      for (let t = 0; t < EPOCH_MS + DROP_MS; t += 16) m.step(16);
      v.repaint();
    }, 4000);
    return () => {
      clearInterval(slow);
      v.stop();
      document.documentElement.classList.remove("out");
    };
  }, []);

  useEffect(() => {
    live.current = { phase, since: 0 };
    const root = document.documentElement.classList;
    root.toggle("out", phase === "dark" || phase === "boot");
    root.toggle("relit", phase === "back");
    if (phase === "back") model.current?.trim();
    view.current?.repaint();
    const later: number[] = [];
    const at = (ms: number, f: () => void) => later.push(window.setTimeout(f, ms));
    if (phase === "dark") at(DARK, () => setPhase("boot"));
    if (phase === "boot") {
      at(120, () => setLine(1));
      at(LINE * 1, () => {
        model.current?.trim();
        setLine(2);
      });
      at(LINE * 2, () => setLine(3));
      at(BOOT, () => setPhase("back"));
    }
    if (phase === "back") {
      at(BACK, () => {
        model.current?.resume();
        setPhase("run");
      });
    }
    return () => later.forEach(clearTimeout);
  }, [phase]);

  const pull = () => {
    if (phase !== "run" || !model.current) return;
    setCut(model.current.cut());
    setLine(0);
    setPhase("dark");
  };

  return (
    <figure className="mx" data-phase={phase}>
      <div className="mx-stage" ref={stage}>
        <span className="mx-l mx-l1">16 threads</span>
        <span className="mx-l mx-l2">
          <span>kiban-pocket, in memory</span>
          <span className="mx-q">4 slots = 1 cache line</span>
        </span>
        <div className="plate mx-table" data-m="">
          {phase === "boot" && cut && (
            <ol className="mx-log">
              {line > 0 && (
                <li>
                  <b>Epoch {n(cut.epoch)} was half written.</b> It was never confirmed, so it is cut off.
                </li>
              )}
              {line > 1 && (
                <li>
                  <b>Frame {cut.frame} of a stripe is torn.</b> Rebuilt from the other three and the parity, in GF(2⁸).
                </li>
              )}
              {line > 2 && (
                <li>
                  <b>New checkpoint.</b> LtHash in = LtHash out.
                </li>
              )}
            </ol>
          )}
          {phase === "back" && cut && (
            <div className="mx-zero">
              <b>{cut.lost}</b>
              <span>
                confirmed writes lost.
                <br />
                {n(cut.confirmed)} keys were safe, {n(cut.recovered)} are back.
              </span>
            </div>
          )}
        </div>
        <span className="mx-l mx-l3">5 ms</span>
        <div className="mx-gauge" data-m="" />
        <span className="mx-l mx-l4">disk</span>
        <span className="mx-l mx-l5">
          <span className="mx-w">journal, 1 record per epoch</span>
          <span className="mx-n">journal</span>
        </span>
        <span className="mx-l mx-l6">
          <span className="mx-w">log, 4 frames + parity</span>
          <span className="mx-n">log + parity</span>
        </span>
        <div className="plate mx-journal" data-m="" />
        <div className="plate mx-lanes" data-m="" />
        <canvas ref={canvas} aria-hidden="true" />
      </div>
      <figcaption className="sr">
        Sixteen threads write into a table in memory. Every 5 milliseconds, shown 300 times slower, the last value of each key
        that changed goes to disk as one record.
      </figcaption>
      <div className="mx-foot">
        <dl>
          <div>
            <dt>Epoch</dt>
            <dd><Roll>{phase === "run" ? n(last.epoch) : "—"}</Roll></dd>
          </div>
          <div>
            <dt>Writes</dt>
            <dd><Roll>{phase === "run" ? n(last.writes) : "—"}</Roll></dd>
          </div>
          <div>
            <dt>Saved</dt>
            <dd><Roll>{phase === "run" ? n(last.saved) : "—"}</Roll></dd>
          </div>
        </dl>
        <button type="button" className="cut" onClick={pull} aria-disabled={phase !== "run"}>
          <i aria-hidden="true" />
          <Roll>{phase === "run" ? (cut ? "Cut it again" : "Cut the power") : phase === "back" ? "Back up" : "Power’s out"}</Roll>
        </button>
      </div>
      <p className="sr" role="status">
        {phase === "dark" && "The power is out."}
        {phase === "back" && cut && `Back up. ${cut.confirmed} keys were confirmed, ${cut.recovered} are back, ${cut.lost} lost.`}
      </p>
    </figure>
  );
}
