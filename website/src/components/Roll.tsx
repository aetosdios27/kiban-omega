import Scritto from "@scritto/react";

interface Props {
  children: string;
  /** Milliseconds for one letter. Shorter where a slider drives the value. */
  ms?: number;
}

/** Text that rolls to its next value, only where it differs. Screen readers get the plain copy. */
export function Roll({ children, ms = 480 }: Props) {
  return (
    <>
      <span className="sr">{children}</span>
      <Scritto value={children} transition={{ duration: ms }} role="presentation" aria-label={undefined} aria-hidden="true" />
    </>
  );
}
