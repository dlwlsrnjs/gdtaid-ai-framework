"""Fit M5 baselines to synthetic fixtures or explicitly supplied private logs.

Local JSONL schema: context, action, reward, propensity, next_context, done,
safe_mask, next_safe_mask, split, source, subject_id. Only split=train rows
are accepted. Use pseudonymous subject IDs and split all sessions for the same
subject together before invoking this trainer. Contexts contain numeric features only; never add
raw conversations, names or patient identifiers to public training artifacts.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from gdtaid.m5_policy import CQLAgent, CQLConfig, LinUCB


def synthetic_rows(config: CQLConfig, count: int = 128) -> list[dict]:
    rng = np.random.default_rng(config.seed)
    coefficients = rng.normal(size=(config.n_actions, config.n_features))
    rows = []
    for _ in range(count):
        context = rng.normal(size=config.n_features)
        safe = rng.random(config.n_actions) > 0.2
        safe[0] = True
        action = int(rng.choice(np.flatnonzero(safe)))
        rows.append({"context": context.tolist(), "action": action,
                     "reward": float(np.tanh(context @ coefficients[action]) + rng.normal(scale=0.05)),
                     "propensity": float(1.0 / safe.sum()),
                     "next_context": (0.8 * context + rng.normal(scale=0.1, size=config.n_features)).tolist(),
                     "done": bool(rng.random() < 0.1), "safe_mask": safe.tolist(),
                     "next_safe_mask": safe.tolist(), "split": "train", "source": "synthetic",
                     "subject_id": f"synthetic-{len(rows):05d}"})
    return rows


def load_rows(path: Path, config: CQLConfig) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty behavior log")
    validator = LinUCB(config.n_actions, config.n_features)
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("only explicitly marked train rows may be optimized")
        if row.get("source") not in {"synthetic", "public", "clinical_local"}:
            raise ValueError("source must identify synthetic, public or clinical_local records")
        if not isinstance(row.get("subject_id"), str) or not row["subject_id"].strip():
            raise ValueError("nonempty pseudonymous subject_id required")
        safe = np.asarray(row["safe_mask"])
        if safe.shape != (config.n_actions,) or safe.dtype.kind != "b":
            raise ValueError("each safe_mask must be a boolean action vector")
        action = row["action"]
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < config.n_actions:
            raise ValueError("action must be an in-range integer")
        if not safe[action]:
            raise ValueError("logged action violates its safety mask")
        validator.scores(row["context"])
        validator.scores(row["next_context"])
        if not np.isfinite(row["reward"]) or not 0 < row["propensity"] <= 1:
            raise ValueError("finite reward and propensity in (0,1] required")
        if not isinstance(row["done"], bool):
            raise ValueError("done must be boolean")
        next_safe = np.asarray(row["next_safe_mask"])
        if next_safe.shape != (config.n_actions,) or next_safe.dtype.kind != "b":
            raise ValueError("each next_safe_mask must be a boolean action vector")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m5.json"))
    parser.add_argument("--algorithm", choices=["linucb", "cql"], default="linucb")
    parser.add_argument("--data", type=Path, help="private local JSONL behavior log; omitted = synthetic only")
    parser.add_argument("--output", type=Path, default=Path("outputs/m5"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    config = CQLConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    rows = load_rows(args.data, config) if args.data else synthetic_rows(config)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"algorithm": args.algorithm, "source": "private_local" if args.data else "synthetic",
                     "n_training_rows": len(rows), "seed": config.seed,
                     "clinical_validation": False, "evaluation": "training diagnostics only"}
    if args.algorithm == "linucb":
        model = LinUCB(config.n_actions, config.n_features)
        for row in rows:
            model.update(row["context"], row["action"], row["reward"])
        model.save(args.output / "linucb.npz")
        metrics["per_action_counts"] = model.counts.tolist()
    else:
        model = CQLAgent(config, args.device)
        rng = np.random.default_rng(config.seed)
        losses = []
        for _ in range(args.steps):
            selected = [rows[i] for i in rng.integers(len(rows), size=args.batch_size)]
            losses.append(model.train_batch({
                "states": [r["context"] for r in selected],
                "actions": [r["action"] for r in selected],
                "rewards": [r["reward"] for r in selected],
                "next_states": [r["next_context"] for r in selected],
                "dones": [r["done"] for r in selected],
                "safe_masks": [r["safe_mask"] for r in selected],
                "next_safe_masks": [r["next_safe_mask"] for r in selected],
            }))
        model.save(args.output / "cql.pt")
        metrics["steps"] = args.steps
        metrics["last_training_batch"] = losses[-1]
    (args.output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    (args.output / "training_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
