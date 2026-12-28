export const VERSION = "0.3.0";

const repo = "https://github.com/aetosdios27/kiban-omega";
const file = (path: string) => `${repo}/blob/master/${path}`;
const dir = (path: string) => `${repo}/tree/master/${path}`;

export const LINKS = {
  repo,
  issues: `${repo}/issues`,
  release: `${repo}/releases/tag/v${VERSION}`,
  crate: "https://crates.io/crates/kiban-omega",
  pocketCrate: "https://crates.io/crates/kiban-pocket",
  pypi: "https://pypi.org/project/kiban-omega/",
  docs: "https://docs.rs/kiban-omega",
  pocketDocs: "https://docs.rs/kiban-pocket",
  readme: `${repo}#readme`,
  benchmarks: file("BENCHMARKS.md"),
  architecture: file("ARCHITECTURE.md"),
  license: file("LICENSE"),
  header: file("crates/kiban-omega-ffi/kiban_omega.h"),
  mobius: file("src/vector/mobius.rs"),
  hyperbolic: file("src/vector/hyperbolic.rs"),
  killMe: file("examples/kill_me.rs"),
  agentMemory: file("examples/agent_memory.rs"),
  parity: file("src/simd/gf256.rs"),
  lthash: file("src/integrity/lthash.rs"),
  pocket: dir("crates/kiban-pocket"),
  hotrace: dir("tools/hotrace"),
  diskrace: dir("tools/diskrace"),
  powercut: dir("tools/powercut"),
  herb: dir("tools/herb"),
  longmemeval: dir("tools/longmemeval"),
  draft: file("docs/gojo_infinity_storage_engine_draft.md"),
} as const;
