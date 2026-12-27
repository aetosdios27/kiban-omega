"""Deterministic feature hashing. Query and memory use the same encoder."""

import hashlib
import math
import re

N, DIM, PENDING = 10000, 384, 640
PROJECTS = [
    "billing",
    "catalog",
    "auth",
    "deploy",
    "storage",
    "routing",
    "frontend",
    "telemetry",
]
TOPICS = [
    "retry",
    "timeout",
    "migration",
    "schema",
    "rollback",
    "release",
    "cache",
    "index",
    "audit",
    "session",
    "quota",
    "replica",
]
RULES = [
    "Drain pending jobs before restarting the worker",
    "Regenerate the client after changing a field",
    "Use a fresh database for the integration suite",
    "Keep both formats readable until the last node upgrades",
    "Check the tenant scope before clearing state",
    "Replay the log before rebuilding the snapshot",
    "Run the smoke test with the staging profile",
]


def document(i):
    return (
        f"{PROJECTS[i % 8]} {TOPICS[(i // 8) % 12]} issue{i} in module{i % 53}. "
        f"{RULES[(i // 96) % 7]}. See change {i}."
    )


def encode(text):
    result = [0.0] * DIM
    for term in re.findall(r"\w+", text.lower()):
        key = int.from_bytes(hashlib.blake2s(term.encode(), digest_size=4).digest())
        result[key % DIM] += 1 if key >> 31 else -1
    norm = math.sqrt(sum(x * x for x in result)) or 1
    return [x / norm for x in result]
