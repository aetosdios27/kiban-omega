import { useState } from "react";
import { HOT, MIXES, type Mix, type Saving, type Size } from "../data/bench.ts";
import { Roll } from "./Roll.tsx";
import { Switch } from "./Switch.tsx";

const NAMES = ["kiban-omega", "FASTER", "Tsavorite"] as const;
/** One block of a bar is so many million operations. */
const BLOCK = 4;

export default function Race() {
  const [saving, setSaving] = useState<Saving>("saving");
  const [size, setSize] = useState<Size>("8");
  const [mix, setMix] = useState<Mix>("z5");
  const table = HOT[saving][size];
  const row = table[mix] ?? table.z5 ?? [0, 0, 0];
  const names = saving === "memory" ? ["kiban-pocket", ...NAMES.slice(1)] : NAMES;
  const how =
    saving === "saving"
      ? ["syncs every 5 ms", "checkpoint every second", "checkpoint every second"]
      : ["nothing saved", "nothing saved", "nothing saved"];
  const pick = (s: Saving) => {
    setSaving(s);
    if (s === "saving" && mix === "r") setMix("z5");
  };

  return (
    <div className="race">
      <div className="race-bar">
        <Switch
          label="Saving"
          value={saving}
          onChange={pick}
          options={[
            ["saving", "Saving to disk"],
            ["memory", "Memory only"],
          ]}
        />
        <Switch
          label="Value size"
          value={size}
          onChange={setSize}
          options={[
            ["8", "8 B"],
            ["64", "64 B"],
          ]}
        />
        <Switch
          label="Workload"
          value={mix}
          onChange={setMix}
          options={(["z5", "z50", "u50", "r"] as const).map((m) => [m, MIXES[m], !table[m]] as const)}
        />
      </div>
      <table>
        <caption className="sr">
          Millions of operations a second, 16 threads, {size}-byte values, {MIXES[mix].toLowerCase()}
        </caption>
        <thead className="sr">
          <tr>
            <th scope="col">Engine</th>
            <th scope="col">Bar</th>
            <th scope="col">Million operations a second</th>
          </tr>
        </thead>
        <tbody aria-live="polite">
          {row.map((v, i) => (
            <tr key={NAMES[i]} className={i ? undefined : "us"}>
              <th scope="row">
                <Roll>{names[i]}</Roll>
                <small key={how[i]} className="fresh">
                  {how[i]}
                </small>
              </th>
              <td className="track" aria-hidden="true">
                <i style={{ "--v": v / BLOCK } as React.CSSProperties}>
                  <b />
                </i>
              </td>
              <td className="num">
                <Roll>{v.toFixed(1)}</Roll>
                <small>{i ? <Roll>{`${(row[0] / v).toFixed(1)}× slower`}</Roll> : "M ops/s"}</small>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        One block is {BLOCK} million operations a second. 5 million keys, 16 threads, one operation at a time, median of 5 runs. Zipf keys
        unless marked uniform.
      </p>
    </div>
  );
}
