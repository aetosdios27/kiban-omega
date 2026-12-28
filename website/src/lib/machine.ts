/**
 * What the hero draws: 16 threads write keys into a table in memory, and every epoch the last value
 * of each key that changed becomes one record in the journal. Keys that stay cold drain into a log
 * whose stripes hold four frames and a parity frame. Everything the page says about a power cut is
 * counted from this model, not written down beforehand.
 */
export const THREADS = 16;
export const EPOCH_MS = 1500; // 5 ms, slowed down 300 times
export const SYNC_MS = 260;
const WRITE_MS = 21;
const FLY_MS = 380;
export const DROP_MS = 420;
export const FRAMES = 5; // four of data, one of parity

export interface Flight {
  thread: number;
  key: number;
  age: number;
}
export interface Row {
  epoch: number;
  keys: { key: number; version: number }[];
  /** 0 to 1: how much of it is on disk. */
  written: number;
  confirmed: boolean;
  torn: boolean;
}
export interface Stripe {
  /** How full each frame is, 0 to 1. The last one is the parity. */
  frames: number[];
  torn: number;
  healed: number;
}
export interface Cut {
  epoch: number;
  confirmed: number;
  recovered: number;
  lost: number;
  dropped: number;
  frame: number;
}

export type Random = () => number;

export class Machine {
  readonly cols: number;
  readonly rows: number;
  readonly journalRows: number;
  readonly cells: number;
  /** The version in memory, 0 for an empty slot. */
  readonly memory: Uint32Array;
  readonly dirty: Uint8Array;
  /** When a slot was last written, for the glow. */
  readonly heat: Float32Array;
  /** The newest confirmed version of each key: what the user was told is safe. */
  readonly promised: Uint32Array;
  /** What the journal and the log can give back. */
  readonly onDisk: Uint32Array;
  flights: Flight[] = [];
  drops: { key: number; age: number }[] = [];
  /** The records on screen, and one more that has just left it at the top. The same goes for `stripes`. */
  journal: Row[] = [];
  stripes: Stripe[] = [];
  /** How many stripes there have ever been. */
  striped = 0;
  epoch = 1;
  clock = 0;
  writes = 0;
  lastWrites = 0;
  lastSaved = 0;
  confirmed = 0;
  private debt = 0;
  private version = 1;
  private readonly random: Random;

  constructor(cols: number, rows: number, journalRows: number, random: Random = Math.random) {
    this.cols = cols;
    this.rows = rows;
    this.journalRows = journalRows;
    this.random = random;
    this.cells = cols * rows;
    this.memory = new Uint32Array(this.cells);
    this.dirty = new Uint8Array(this.cells);
    this.heat = new Float32Array(this.cells);
    this.promised = new Uint32Array(this.cells);
    this.onDisk = new Uint32Array(this.cells);
    for (let i = 0; i < this.cells * 1.1; i++) this.set(this.pick());
    this.dirty.fill(0);
    this.heat.fill(0);
    this.promised.set(this.memory);
    this.onDisk.set(this.memory);
    for (let i = 0; i < journalRows - 1; i++) {
      const keys = new Set(Array.from({ length: 30 + Math.floor(random() * 24) }, () => this.pick()));
      this.journal.push({
        epoch: this.epoch++,
        keys: [...keys].map((key) => ({ key, version: 0 })),
        written: 1,
        confirmed: true,
        torn: false,
      });
      this.confirmed += keys.size;
    }
    for (let i = 0; i < journalRows - 1; i++) this.stripes.push({ frames: [1, 1, 1, 1, 1], torn: -1, healed: 1 });
    this.stripes.push({ frames: [1, 0.6, 0, 0, 0], torn: -1, healed: 1 });
    this.writes = 0;
    this.lastWrites = 68;
    this.lastSaved = this.journal.at(-1)?.keys.length ?? 0;
  }

  /** Some keys are written far more often than others, and they are spread over the table. */
  private pick(): number {
    return (Math.floor(this.random() ** 2.4 * this.cells) * 37) % this.cells;
  }

  private set(key: number) {
    this.memory[key] = this.version++;
    this.dirty[key] = 1;
    this.heat[key] = 1;
    this.writes++;
  }

  step(dt: number) {
    this.debt += dt;
    while (this.debt >= WRITE_MS) {
      this.debt -= WRITE_MS;
      this.flights.push({ thread: Math.floor(this.random() * THREADS), key: this.pick(), age: 0 });
    }
    this.flights = this.flights.filter((f) => {
      f.age += dt / FLY_MS;
      if (f.age < 1) return true;
      this.set(f.key);
      return false;
    });
    this.drops = this.drops.filter((d) => (d.age += dt / DROP_MS) < 1);
    for (let i = 0; i < this.cells; i++) if (this.heat[i] > 0) this.heat[i] = Math.max(0, this.heat[i] - dt / 260);

    const row = this.journal.at(-1);
    if (row && !row.confirmed) {
      // It starts once the keys have fallen to the disk, and is confirmed when the sync is back.
      if (this.clock > DROP_MS * 0.7) row.written = Math.min(1, row.written + dt / SYNC_MS);
      if (row.written >= 1) this.confirm(row);
    }
    this.clock += dt;
    if (this.clock >= EPOCH_MS) this.close();
  }

  /** Ends the epoch: the last value of each changed key goes to the journal, once. */
  close(fall = true) {
    const open = this.journal.at(-1);
    if (open && !open.confirmed) this.confirm(open);
    const keys: Row["keys"] = [];
    for (let key = 0; key < this.cells; key++) {
      if (!this.dirty[key]) continue;
      this.dirty[key] = 0;
      keys.push({ key, version: this.memory[key] });
      if (fall) this.drops.push({ key, age: 0 });
    }
    this.lastWrites = this.writes;
    this.lastSaved = keys.length;
    this.writes = 0;
    this.clock = 0;
    this.epoch++;
    this.journal.push({ epoch: this.epoch, keys, written: fall ? 0 : 1, confirmed: false, torn: false });
    while (this.journal.length > this.journalRows + 1) this.journal.shift();
    if (!fall) this.confirm(this.journal.at(-1) as Row);
    this.drain();
  }

  private confirm(row: Row) {
    row.written = 1;
    row.confirmed = true;
    for (const { key, version } of row.keys) {
      this.onDisk[key] = version;
      this.promised[key] = version;
    }
    this.confirmed += row.keys.length;
  }

  private drain() {
    let left = 1.3;
    while (left > 0) {
      let s = this.stripes.at(-1);
      if (!s || s.frames[FRAMES - 1] === 1) {
        s = { frames: [0, 0, 0, 0, 0], torn: -1, healed: 1 };
        this.stripes.push(s);
        this.striped++;
        while (this.stripes.length > this.journalRows + 1) this.stripes.shift();
      }
      const i = s.frames.findIndex((f) => f < 1);
      const put = Math.min(left, 1 - s.frames[i]);
      s.frames[i] += put;
      left -= put;
      if (s.frames[3] >= 1) s.frames[4] = 1;
    }
  }

  /** The power goes. Memory is gone, the record being written is torn, and so is a frame of the log. */
  cut(): Cut {
    let row = this.journal.at(-1);
    if (!row || row.confirmed) {
      const keys: Row["keys"] = [];
      this.dirty.forEach((d, key) => d && keys.push({ key, version: this.memory[key] }));
      row = { epoch: ++this.epoch, keys, written: 0, confirmed: false, torn: false };
      this.journal.push(row);
      while (this.journal.length > this.journalRows + 1) this.journal.shift();
    }
    row.torn = true;
    row.written = Math.min(0.7, Math.max(0.35, row.written));
    const whole = this.stripes.filter((s) => s.frames[FRAMES - 1] === 1);
    const stripe = whole[Math.floor(whole.length * 0.6)];
    const frame = 1 + Math.floor(this.random() * 2);
    if (stripe) {
      stripe.torn = frame;
      stripe.healed = 0;
    }

    let unconfirmed = this.flights.length;
    for (let i = 0; i < this.cells; i++) if (this.memory[i] > this.promised[i]) unconfirmed++;
    this.flights = [];
    this.drops = [];
    this.memory.fill(0);
    this.dirty.fill(0);
    this.heat.fill(0);

    // What comes back is what is on disk without the torn record. Compare it with what was promised.
    let promised = 0;
    let recovered = 0;
    for (let i = 0; i < this.cells; i++) {
      if (!this.promised[i]) continue;
      promised++;
      if (this.onDisk[i] >= this.promised[i]) recovered++;
    }
    return {
      epoch: row.epoch,
      confirmed: promised,
      recovered,
      lost: promised - recovered,
      dropped: unconfirmed,
      frame: frame + 1,
    };
  }

  /** Cuts the torn record off. The rows above it stay where they are. */
  trim() {
    if (!this.journal.at(-1)?.torn) return;
    this.journal.pop();
    if (this.journal.length === this.journalRows) this.journal.shift();
  }

  heal(part: number) {
    for (const s of this.stripes) if (s.torn >= 0) s.healed = Math.min(1, part);
  }

  /** Puts back everything up to column `cols`. */
  restore(cols: number) {
    for (let i = 0; i < this.cells; i++) if (i % this.cols < cols) this.memory[i] = this.onDisk[i];
  }

  resume() {
    this.restore(this.cols);
    for (const s of this.stripes) s.torn = -1;
    this.clock = 0;
    this.writes = 0;
    this.debt = 0;
  }
}
