"""Aggregate versioned backend score JSONL files without running inference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.schemas import iter_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(run_dir.glob("*.jsonl")):
        for row in iter_jsonl(path):
            grouped[str(row["backend"])].append(row)
    summary = []
    for backend, rows in sorted(grouped.items()):
        decisions = [row for row in rows if row["decision"]]
        latencies = np.asarray([row["inference_ms"] for row in rows], dtype=np.float64)
        summary.append(
            {
                "backend": backend,
                "frames": len(rows),
                "decisions": len(decisions),
                "valid_window_ratio": len(decisions) / max(1, len(rows)),
                "triggered_windows": sum(bool(row["triggered"]) for row in decisions),
                "classifier_p50_ms": float(np.percentile(latencies, 50)) if len(latencies) else None,
                "classifier_p95_ms": float(np.percentile(latencies, 95)) if len(latencies) else None,
                "classifier_p99_ms": float(np.percentile(latencies, 99)) if len(latencies) else None,
            }
        )
    (run_dir / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if summary:
        with (run_dir / "aggregate.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    lines = [
        "# Fall-backend comparison",
        "",
        "> This mechanical summary is not a promotion decision. Join it with the locked clip labels ",
        "> to calculate event recall, false alerts/device-hour, precision, and time-to-detect.",
        "",
        "| Backend | Frames | Decisions | Valid-window ratio | Triggers | p95 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['backend']} | {row['frames']} | {row['decisions']} | "
        f"{row['valid_window_ratio']:.3f} | {row['triggered_windows']} | "
        f"{row['classifier_p95_ms']:.3f} |"
        for row in summary
    )
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
