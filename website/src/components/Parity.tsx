import { useEffect, useMemo, useState } from "react";
import { encode, rebuild } from "../lib/gf256.ts";

const TEXT = ["Ana lives in Lis", "bon. In June Ana", " moved to Oslo. ", "Seat 14C, LX39. "];
const FRAMES = TEXT.map((s) => Uint8Array.from(s, (c) => c.charCodeAt(0)));
const PARITY = encode(FRAMES);
const WIDTH = 16;
const WAIT = 900; // before the first byte is back
const EACH = 45; // and from one byte to the next
const hex = (b: number) => b.toString(16).padStart(2, "0");

export default function Parity() {
  const [torn, setTorn] = useState(-1);
  const [turn, setTurn] = useState(0);
  const [done, setDone] = useState(true);
  // What comes back is computed from the three other frames and the parity, not remembered.
  const back = useMemo(() => {
    if (torn < 0) return undefined;
    const disk = FRAMES.map((f, i) => (i === torn ? new Uint8Array(WIDTH) : f));
    return rebuild(disk, PARITY, torn);
  }, [torn]);

  useEffect(() => {
    if (!turn) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const id = setTimeout(() => setDone(true), still ? 0 : WAIT + WIDTH * EACH + 120);
    return () => clearTimeout(id);
  }, [turn]);

  const tear = (i: number) => {
    setTorn(i);
    setTurn(turn + 1);
    setDone(false);
  };
  const right = back ? back.filter((b, i) => b === FRAMES[torn][i]).length : 0;

  return (
    <div className="parity">
      <div className="stripe">
        {FRAMES.map((frame, i) => (
          <button key={i} type="button" onClick={() => tear(i)} aria-label={`Tear frame ${i + 1}: “${TEXT[i].trim()}”`}>
            <span className="fr-n">{i + 1}</span>
            {Array.from(frame, (byte, c) =>
              i === torn && back ? (
                <span key={`${turn} ${c}`} className="b torn" style={{ "--at": `${WAIT + c * EACH}ms` } as React.CSSProperties}>
                  <i>{String.fromCharCode(back[c])}</i>
                </span>
              ) : (
                <span key={c} className="b">
                  {String.fromCharCode(byte)}
                </span>
              ),
            )}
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
        ) : !done ? (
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
