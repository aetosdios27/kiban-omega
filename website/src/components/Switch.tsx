import { useId } from "react";

interface Props<T extends string> {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: readonly (readonly [T, string, boolean?])[];
}

/** A row of radio buttons that looks like one switch. */
export function Switch<T extends string>({ label, value, onChange, options }: Props<T>) {
  const name = useId();
  return (
    <fieldset className="switch">
      <legend className="sr">{label}</legend>
      {options.map(([v, text, off]) => (
        <label key={v}>
          <input type="radio" name={name} value={v} checked={v === value} disabled={off} onChange={() => onChange(v)} />
          <span>{text}</span>
        </label>
      ))}
    </fieldset>
  );
}
