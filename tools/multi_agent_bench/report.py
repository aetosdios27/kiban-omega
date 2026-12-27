"""Regenerate the Markdown tables and reject incomplete runs."""

import json
from pathlib import Path
from statistics import median

from common import percentiles
from concurrent_hammer import BACKENDS


def rows(name):
    return [json.loads(line) for line in Path(name).read_text().splitlines()]


def spread(values):
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def table(headers, data):
    for row in [headers, ["---"] * len(headers), *data]:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def hammer(data):
    latency, resources, counts, overlap = [], [], [], []
    if len(data) != len(BACKENDS) * 5:
        raise ValueError("expected five rounds per backend")
    for b in BACKENDS:
        runs = [r for r in data if r["backend"] == b]
        if [r["round"] for r in runs] != list(range(1, 6)):
            raise ValueError(f"expected five rounds of {b}")
        for r in runs:
            errors = sum(r["errors"].values())
            if (
                sum(r["readers"]) + r["writes"] + errors != r["attempts"]
                or r["writes"] + 32 != r["acknowledged"]
                or len(r["readers"]) != 6
                or min(r["readers"]) < 1
                or not 0 < r["writes_during_sleep"] <= r["writes"]
                or not 0 < r["reads_during_sleep"] <= sum(r["readers"])
                or not 0 <= r["target_hits"] <= r["searches"] <= sum(r["readers"])
                or abs((r["attempts"] - errors) / r["seconds"] - r["ops_s"]) > 0.02
            ):
                raise ValueError(f"inconsistent counts: {r}")
            if not errors and r["single_embeddings"] != r["searches"] + r["writes"] + 1:
                raise ValueError(f"unexpected embedding count: {r}")
        latency.append(
            [
                b,
                *[
                    spread([r["reader_ms"][p] for r in runs])
                    for p in ("p50", "p95", "p99")
                ],
                spread([r["ops_s"] for r in runs]),
            ]
        )
        resources.append(
            [
                b,
                *[
                    spread([r[k] for r in runs])
                    for k in ("peak_mib", "cold_ms", "host_cores", "driver_cores")
                ],
            ]
        )
        totals = {
            k: sum(r[k] for r in runs)
            for k in (
                "attempts",
                "lock_errors",
                "acknowledged",
                "target_hits",
                "searches",
                "writes",
                "reads_during_sleep",
                "writes_during_sleep",
                "batch_rows",
                "recovered_batch_rows",
            )
        }
        failed = sum(sum(r["errors"].values()) for r in runs)
        n = totals["attempts"]
        counts.append(
            [
                b,
                n,
                f"{failed} ({failed / n:.2%})",
                f"{totals['lock_errors']} ({totals['lock_errors'] / n:.2%})",
                f"{sum(len(r['lost']) for r in runs)}/{totals['acknowledged']}",
                f"{totals['target_hits']}/{totals['searches']}",
            ]
        )
        overlap.append(
            [
                b,
                f"{totals['reads_during_sleep']}/{sum(sum(r['readers']) for r in runs)}",
                f"{totals['writes_during_sleep']}/{totals['writes']}",
                f"{totals['recovered_batch_rows']}/{totals['batch_rows']}",
            ]
        )
    table(
        ["Backend", "Reader p50 ms", "Reader p95 ms", "Reader p99 ms", "Ops/s"], latency
    )
    table(
        ["Backend", "Peak RSS MiB", "Cold start ms", "Host cores", "Driver cores"],
        resources,
    )
    table(
        [
            "Backend",
            "Attempts",
            "Errors",
            "Lock errors",
            "Lost/acknowledged",
            "Target in top 5",
        ],
        counts,
    )
    table(
        [
            "Backend",
            "Reads within a delay",
            "Writes acknowledged in a delay",
            "Recovered/embedded rows",
        ],
        overlap,
    )


def handoff(data):
    if [r["round"] for r in data] != list(range(1, 6)):
        raise ValueError("expected five handoff rounds")
    summary = []
    for r in data:
        if (
            len(r["scores"]) != r["tasks"]
            or r["at5"] != sum((s["rank"] or 11) <= 5 for s in r["scores"].values())
            or r["at10"] != sum(bool(s["rank"]) for s in r["scores"].values())
            or r["turn_ms"] != percentiles([s["ms"] for s in r["scores"].values()])
            or sum(s["tokens"] for s in r["scores"].values()) != r["top5_tokens"]
        ):
            raise ValueError("invalid handoff counts")
        summary.append(
            [
                r["round"],
                f"{r['at5']}/{r['tasks']}",
                f"{r['at10']}/{r['tasks']}",
                f"{r['reversals']}/{r['decisions']}",
                r["top5_tokens"],
                r["transcript_tokens"] * r["tasks"],
                r["full_tokens"] * r["tasks"],
                r["turn_ms"]["p50"],
                r["turn_ms"]["p99"],
            ]
        )
    table(
        [
            "Round",
            "Recall@5",
            "Recall@10",
            "Reversals",
            "Top 5 tokens",
            "Notes only",
            "Docs + notes",
            "p50 ms",
            "p99 ms",
        ],
        summary,
    )


if __name__ == "__main__":
    hammer(rows("hammer.jsonl"))
    handoff(rows("handoff.jsonl"))
