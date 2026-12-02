"""Evaluate a frozen policy on a subject-disjoint local holdout, never training rows."""
from __future__ import annotations
import argparse
from gdtaid.data import read_jsonl, write_json, assert_disjoint_subjects
from gdtaid.m5_policy import LinUCB, CQLAgent, evaluate_off_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--algorithm", choices=["linucb", "cql"], default="linucb")
    parser.add_argument("--data", required=True, help="held-out JSONL logs with true recorded propensities")
    parser.add_argument("--training-data", required=True, help="training JSONL used to enforce disjoint pseudonymous subjects")
    parser.add_argument("--output", default="artifacts/policy-evaluation.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip-weight", type=float)
    args = parser.parse_args()
    train, evaluation = read_jsonl(args.training_data), read_jsonl(args.data)
    if any(r.get("split") != "train" for r in train) or any(r.get("split") not in {"validation", "test"} for r in evaluation):
        parser.error("explicit training and heldout splits required")
    for row in train + evaluation:
        if not isinstance(row.get("subject_id"), str) or not row["subject_id"] or row.get("source") not in {"synthetic", "public", "clinical_local"}:
            parser.error("source and pseudonymous subject_id required")
    assert_disjoint_subjects({"train": [r["subject_id"] for r in train], "evaluation": [r["subject_id"] for r in evaluation]})
    policy = LinUCB.load(args.policy) if args.algorithm == "linucb" else CQLAgent.load(args.policy, args.device)
    rewards, propensities, target_probs = [], [], []
    abstained = 0
    for row in evaluation:
        action = row["action"]
        safe = row["safe_mask"]
        if type(action) is not int or not 0 <= action < len(safe) or not safe[action]:
            parser.error("invalid logged action")
        chosen = policy.select_action(row["context"], safe)
        if chosen is None:
            abstained += 1
        rewards.append(row["reward"])
        propensities.append(row["propensity"])
        target_probs.append(float(chosen == action))
    report = evaluate_off_policy(rewards, propensities, target_probs, clip_weight=args.clip_weight)
    report.update({"algorithm": args.algorithm, "clinical_validation": False, "subject_overlap": False,
                   "abstained": abstained, "abstention_interpretation": "no action gives zero target probability on logged actions; handoff reward is not estimated"})
    write_json(args.output, report)
    print("Held-out offline estimator written; full behavior support must be assessed independently.")


if __name__ == "__main__":
    main()
