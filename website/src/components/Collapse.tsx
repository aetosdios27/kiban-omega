import { useState } from "react";
import { Roll } from "./Roll.tsx";
import { Slider } from "./Slider.tsx";
import { type Look, look, POINTS } from "../lib/hyperbolic.ts";

function answer(v: number) {
  if (Math.abs(v) >= 100 || Number.isInteger(v)) return Math.round(v).toLocaleString("en-US").replace("-", "−");
  return v.toFixed(2);
}

// A drag passes the same depths again and again.
const seen = new Map<number, Look>();
function at(depth: number): Look {
  let l = seen.get(depth);
  if (!l) seen.set(depth, (l = look(depth)));
  return l;
}

export default function Collapse() {
  const [depth, setDepth] = useState(10);
  const l = at(depth);
  const sides = [
    ["32-bit floats, as they are", l.plain, l.plainAnswer],
    ["Moved to the middle first", l.moved, l.movedAnswer],
  ] as const;
  return (
    <div className="fall">
      <label className="depth">
        <span>
          How far from the middle <b><Roll ms={240}>{depth.toFixed(1)}</Roll></b>
        </span>
        <Slider max={12} step={0.1} value={depth} onChange={setDepth} />
        <span className="ticks" aria-hidden="true">
          {[0, 2, 4, 6, 8, 10, 12].map((t) => (
            <i key={t}>{t}</i>
          ))}
        </span>
      </label>
      {sides.map(([name, found, v]) => {
        const hits = found.filter(Boolean).length;
        return (
          <div key={name} className="side">
            <h3>{name}</h3>
            <p className="ten" aria-hidden="true">
              {found.map((ok, i) => (
                <i key={i} className={ok ? "ok" : undefined} />
              ))}
            </p>
            <p className="res" role="status">
              <b><Roll ms={300}>{`${hits} of 10`}</Roll></b> nearest memories found
            </p>
            <p className="res">
              closest one scores <b><Roll ms={300}>{answer(v)}</Roll></b>, should be <b><Roll ms={300}>{answer(l.truth)}</Roll></b>
            </p>
          </div>
        );
      })}
      <p className="fine">
        Worked out in your browser as you drag: {POINTS} points in 16 dimensions, a new query, and the same Lorentz boost the engine uses.
      </p>
    </div>
  );
}
