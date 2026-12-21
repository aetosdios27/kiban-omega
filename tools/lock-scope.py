"""Build an isolated A/B binary without exposing the unsafe control in production."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name in ["Cargo.toml", "Cargo.lock"]:
        shutil.copy(name, root)
    for name in ["src", "crates", "benches"]:
        shutil.copytree(name, root / name)
    db = root / "src/db.rs"
    source = db.read_text()
    start = source.index("    pub fn put_key(")
    end = source.index("\n    }", start) + 6
    method = source[start:end]
    lock = "        let mut aux = self.ordered[hash as usize % self.ordered.len()]\n            .lock()\n            .unwrap();\n"
    put = '        let (_, tok) = self.wal.put(lane_id, b"kv:", key, value, None, None)?;\n'
    if method.count(lock + put) != 1:
        raise RuntimeError("review put_key before generating control")
    control = method.replace(lock + put, put + lock).replace(
        "fn put_key(", "fn narrow_control("
    )
    db.write_text(source[:end] + "\n" + control + source[end:])
    (root / "examples").mkdir()
    shutil.copy("tools/lock-scope.rs", root / "examples/scope.rs")
    subprocess.run(
        ["cargo", "run", "--locked", "--release", "--example", "scope"],
        cwd=root,
        env=dict(os.environ, CARGO_TARGET_DIR=str(Path.cwd() / "target/lock-scope")),
        check=True,
    )
