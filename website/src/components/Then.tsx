import { type PointerEvent, useState } from "react";
import { Roll } from "./Roll.tsx";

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

export default function Then() {
  const [then, setThen] = useState(2);
  const [known, setKnown] = useState(11);
  const moved = oslo(then, known);
  const short = (m: number) => MONTHS[m].slice(0, 3).toLowerCase();

  const point = (e: PointerEvent<SVGSVGElement>) => {
    if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
    else if (!e.buttons) return;
    const r = e.currentTarget.getBoundingClientRect();
    const cell = (at: number, size: number) => Math.max(0, Math.min(11, Math.floor((at / size) * 12)));
    setThen(cell(e.clientX - r.left, r.width));
    setKnown(11 - cell(e.clientY - r.top, r.height));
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
        <svg viewBox="0 0 120 120" onPointerDown={point} onPointerMove={point} aria-hidden="true" shapeRendering="crispEdges">
          {Array.from({ length: 144 }, (_, i) => {
            const x = i % 12;
            const y = 11 - Math.floor(i / 12);
            const on = x === then || y === known;
            const s = x === then && y === known ? 10 : on ? 7 : 5;
            return (
              <rect
                key={i}
                x={x * 10 + (10 - s) / 2}
                y={(11 - y) * 10 + (10 - s) / 2}
                width={s}
                height={s}
                className={oslo(x, y) ? "os" : on ? "li on" : "li"}
              />
            );
          })}
        </svg>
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
              Ask about <b><Roll ms={300}>{MONTHS[then]}</Roll></b>
            </span>
            <input type="range" min={0} max={11} value={then} onChange={(e) => setThen(+e.target.value)} aria-valuetext={MONTHS[then]} />
          </label>
          <label>
            <span>
              Using what it knew by <b><Roll ms={300}>{MONTHS[known]}</Roll></b>
            </span>
            <input type="range" min={0} max={11} value={known} onChange={(e) => setKnown(+e.target.value)} aria-valuetext={MONTHS[known]} />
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
          db.search_cognitive(42, "where does Ana live?", q, <b>as_of_valid=<Roll ms={300}>{short(then)}</Roll></b>, <b>as_of_tx=<Roll ms={300}>{short(known)}</Roll></b>)
        </code>
      </pre>
    </div>
  );
}
