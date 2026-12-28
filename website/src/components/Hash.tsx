import { useState } from "react";
import { Roll } from "./Roll.tsx";
import { add, type Digest, equal, ofRecord, ofRun, sub } from "../lib/lthash.ts";

const OLD = [["ana", "Lisbon"], ["bo", "14C"]] as const;
const NEW = [["ana", "Oslo"], ["dee", "9:30"]] as const;
const MERGED = [["ana", "Oslo"], ["bo", "14C"], ["dee", "9:30"]] as const;
const BAD = [["ana", "Osln"], ...MERGED.slice(1)] as const;

const a = ofRun(OLD);
const b = ofRun(NEW);
const gone = ofRecord("ana", "Lisbon");
const want = sub(add(a, b), gone);

/** A digest as a row of bars, one for each 16-bit lane. */
function Bars({ of, bad }: { of: Digest; bad?: Digest }) {
  return (
    <svg viewBox="0 0 96 32" preserveAspectRatio="none" aria-hidden="true" shapeRendering="crispEdges">
      {Array.from(of, (v, i) => {
        const h = 2 + Math.round((v / 65535) * 30);
        return <rect key={i} x={i * 4} y={32 - h} width={2} height={h} className={bad && bad[i] !== v ? "bad" : undefined} />;
      })}
    </svg>
  );
}

export default function Hash() {
  const [flipped, setFlipped] = useState(false);
  const got = ofRun(flipped ? BAD : MERGED);
  const same = equal(want, got);
  const rows = [
    ["", "older run", OLD, a],
    ["+", "newer run", NEW, b],
    ["−", "overwritten", [["ana", "Lisbon"]], gone],
    ["=", "merged run", flipped ? BAD : MERGED, got],
  ] as const;
  return (
    <div className="hash">
      <div className="sum">
        {rows.map(([sign, name, run, digest], i) => (
          <div key={name} className={i === 3 ? "total" : undefined}>
            <span className="sign">{sign}</span>
            <span className="run">
              {name}
              <small>{run.map(([k, v]) => `${k}: ${v}`).join(", ")}</small>
            </span>
            {i === 3 ? <Bars of={digest} bad={want} /> : <Bars of={digest} />}
          </div>
        ))}
      </div>
      <p className="say">
        <span role="status"><Roll>{same ? "The sums match. The merge is kept." : "The sums differ. The merge is refused."}</Roll></span>
        <button type="button" className="mini" onClick={() => setFlipped(!flipped)}>
          {flipped ? "Undo" : "Corrupt a letter"}
        </button>
      </p>
    </div>
  );
}
