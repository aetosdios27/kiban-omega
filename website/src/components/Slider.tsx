import { type PointerEvent, useState } from "react";

interface Props {
  max: number;
  step?: number;
  value: number;
  onChange: (value: number) => void;
  /** What a screen reader says instead of the number. */
  text?: string;
}

const KNOB = 14;

/**
 * A range input whose knob follows the pointer exactly, also between two steps, and glides to the step
 * when it is let go. The input itself does the rest: keys, focus and screen readers.
 */
export function Slider({ max, step = 1, value, onChange, text }: Props) {
  const [held, setHeld] = useState<number>();
  const grab = (down: PointerEvent<HTMLInputElement>) => {
    const r = down.currentTarget.getBoundingClientRect();
    const follow = (e: { clientX: number }) => setHeld(Math.max(0, Math.min(1, (e.clientX - r.left - KNOB / 2) / (r.width - KNOB))));
    const drop = () => {
      setHeld(undefined);
      removeEventListener("pointermove", follow);
      for (const type of ["pointerup", "pointercancel"]) removeEventListener(type, drop);
    };
    if (down.button) return;
    follow(down);
    addEventListener("pointermove", follow);
    for (const type of ["pointerup", "pointercancel"]) addEventListener(type, drop);
  };
  return (
    <span className="slide" data-held={held === undefined ? undefined : ""}>
      <input
        type="range"
        min={0}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(+e.target.value)}
        onPointerDown={grab}
        aria-valuetext={text}
      />
      <i style={{ "--at": held ?? value / max } as React.CSSProperties} />
    </span>
  );
}
