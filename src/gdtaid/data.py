"""Explicit local-file loading and subject-level split checks. No uploader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"row {number}: expected object")
            rows.append(row)
    if not rows:
        raise ValueError("empty dataset")
    return rows


def subject_split(subject_id: str, salt: str, ratios=(0.70, 0.15, 0.15)) -> str:
    """Stable grouping, not anonymization or a guarantee of exact group counts."""
    import math
    if not subject_id or not salt or len(ratios) != 3 or any(not math.isfinite(v) or v <= 0 for v in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("nonempty pseudonymous ID, salt and three positive ratios summing to one required")
    digest = hashlib.sha256((salt + "\0" + subject_id).encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if value < ratios[0] else "validation" if value < sum(ratios[:2]) else "test"


def assert_disjoint_subjects(splits: dict[str, Iterable[str]]) -> None:
    seen: set[str] = set()
    for name, ids in splits.items():
        current = set(ids)
        if current & seen:
            raise ValueError(f"subject leakage across splits: {name}")
        seen |= current


def validate_training_rows(rows: list[dict], task: str) -> None:
    required = {"sft": {"prompt", "response"}, "dpo": {"prompt", "chosen", "rejected"}, "classifier": {"text", "label"}}[task]
    for i, row in enumerate(rows):
        if not required <= row.keys():
            raise ValueError(f"row {i}: missing {sorted(required - row.keys())}")
        if row.get("split") != "train":
            raise ValueError(f"row {i}: only explicitly marked train rows may be optimized")
        if row.get("source") not in {"synthetic", "public", "clinical_local"}:
            raise ValueError(f"row {i}: source required")
        if not isinstance(row.get("subject_id"), str) or not row["subject_id"]:
            raise ValueError(f"row {i}: pseudonymous subject_id required")
        for key in required - {"label"}:
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"row {i}: {key} must be nonempty text")
        if task == "classifier" and (type(row["label"]) is not int or not 0 <= row["label"] <= 3):
            raise ValueError(f"row {i}: label must be integer 0..3")
        if task == "dpo" and row["chosen"] == row["rejected"]:
            raise ValueError(f"row {i}: identical preference pair")


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
