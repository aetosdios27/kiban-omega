import { useEffect, useMemo, useState } from "react";
import { encode, rebuild } from "../lib/gf256.ts";

const TEXT = ["Ana lives in Lis", "bon. In June Ana", " moved to Oslo. ", "Seat 14C, LX39. "];
const FRAMES = TEXT.map((s) => Uint8Array.from(s, (c) => c.charCodeAt(0)));
const PARITY = encode(FRAMES);
const WIDTH = 16;
const hex = (b: number) => b.toString(16).padStart(2, "0");

export default function Parity() {
  const [torn, setTorn] = useState(-1);
  const [done, setDone] = useState(WIDTH);
  // What comes back is computed from the three other frames and the parity, not remembered.
  const back = useMemo(() => {
    if (torn < 0) return undefined;
    const disk = FRAMES.map((f, i) => (i === torn ? new Uint8Array(WIDTH) : f));
    return rebuild(disk, PARITY, torn);
  }, [torn]);

  useEffect(() => {
    if (done >= WIDTH) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const id = setTimeout(() => setDone(still ? WIDTH : done + 1), done ? 45 : 900);
    return () => clearTimeout(id);
  }, [done]);

  const tear = (i: number) => {
    setTorn(i);
    setDone(0);
  };
  const right = back ? back.filter((b, i) => b === FRAMES[torn][i]).length : 0;

  return (
    <div className="parity">
      <div className="stripe">
        {FRAMES.map((frame, i) => (
          <button key={i} type="button" onClick={() => tear(i)} aria-label={`Tear frame ${i + 1}: “${TEXT[i].trim()}”`}>
            <span className="fr-n">{i + 1}</span>
            {Array.from(frame, (byte, c) => {
              const gone = i === torn && c >= done;
              const healed = i === torn && c < done;
              const shown = healed && back ? back[c] : byte;
              return (
                <span key={c} className={gone ? "b gone" : healed ? "b new" : "b"}>
                  {gone ? "" : String.fromCharCode(shown)}
                </span>
              );
            })}
          </button>
        ))}
        <div className="par">
          <span className="fr-n">P</span>
          {Array.from(PARITY, (b, c) => (
            <span key={c} className="b">
              {hex(b)}
            </span>
          ))}
        </div>
      </div>
      <p className="say" role="status">
        {torn < 0 ? (
          "Click a frame to tear it."
        ) : done < WIDTH ? (
          <>Frame {torn + 1} fails its checksum.</>
        ) : (
          <>
            Frame {torn + 1} is back, {right} of {WIDTH} bytes right. Tear another.
          </>
        )}
      </p>
    </div>
  );
}
