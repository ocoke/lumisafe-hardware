"""Versioned file schemas shared by offline evaluation commands."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator


SCORE_SCHEMA_VERSION = 1
RAW_CAPTURE_SCHEMA_VERSION = 1
POSE_REPLAY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ScoreRecord:
    schema_version: int
    clip_id: str
    backend: str
    monotonic_timestamp: float
    epoch_timestamp: float
    raw_score: float | None
    confidence: float | None
    threshold: float
    triggered: bool | None
    decision: bool
    valid_frame_ratio: float | None
    inference_ms: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = payload.get("clips") if isinstance(payload, dict) else payload
    if not isinstance(clips, list):
        raise ValueError("manifest must be a list or an object containing a clips list")
    return [dict(item) for item in clips]


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
