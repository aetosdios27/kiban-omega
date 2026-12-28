import Scritto from "@scritto/react";
import { useEffect, useRef, useState } from "react";

interface Props {
  children: string;
  /** Milliseconds for one letter. Shorter where a slider drives the value. */
  ms?: number;
}

type Show = (text: string) => void;
const REST = 120; // between two rolls of the same text
const queue = new Map<Show, string>();
const began = new WeakMap<Show, number>();
let raf = 0;

/** One click can change eight texts, and to start them all costs more than a frame. So two start in each. */
function next(now: number) {
  let left = 2;
  for (const [show, text] of queue) {
    if (now - (began.get(show) ?? 0) < REST) continue;
    queue.delete(show);
    began.set(show, now);
    show(text);
    if (!--left) break;
  }
  raf = queue.size ? requestAnimationFrame(next) : 0;
}

let sharp: CSSStyleSheet | undefined;
/** Scritto blurs each letter on its way. That takes half of the time of a frame, and at 120 a second nobody sees it. */
function unblur(root?: ShadowRoot | null) {
  if (!root) return;
  if (!sharp) (sharp = new CSSStyleSheet()).replaceSync(".char { filter: none !important; }");
  root.adoptedStyleSheets = [...root.adoptedStyleSheets, sharp];
}

/**
 * A short text that rolls to its next value, only where it differs. Every letter on the move is a layer of
 * its own, so sentences fade in instead (.fresh). Screen readers get the plain copy at once.
 */
export function Roll({ children, ms = 480 }: Props) {
  const [text, show] = useState(children);
  const plain = useRef<HTMLSpanElement>(null);
  useEffect(() => unblur(plain.current?.nextElementSibling?.shadowRoot), []);
  useEffect(() => {
    if (children === text) return;
    queue.set(show, children);
    raf ||= requestAnimationFrame(next);
    return () => void queue.delete(show);
  }, [children, text]);
  return (
    <>
      <span className="sr" ref={plain}>{children}</span>
      <Scritto value={text} transition={{ duration: ms }} role="presentation" aria-label={undefined} aria-hidden="true" />
    </>
  );
}
