import json
from pathlib import Path
import tempfile
import unittest

from gdtaid.contracts import UserState
from gdtaid.data import (assert_disjoint_subjects, read_jsonl, subject_split,
                         validate_training_rows, write_json)


class DataTests(unittest.TestCase):
    def test_subject_grouping_is_stable_and_disjoint_across_repeated_sessions(self):
        assignments = {name: [] for name in ("train", "validation", "test")}
        for index in range(200):
            subject = f"synthetic-subject-{index}"
            split = subject_split(subject, "synthetic-test-salt")
            for _ in range(3):
                self.assertEqual(subject_split(subject, "synthetic-test-salt"), split)
                assignments[split].append(subject)
        assert_disjoint_subjects(assignments)
        self.assertTrue(all(assignments.values()))

    def test_cross_split_subject_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            assert_disjoint_subjects({"train": ["same"], "test": ["same"]})

    def test_invalid_split_configuration_is_rejected(self):
        for subject, salt, ratios in [("", "salt", (0.7, 0.15, 0.15)),
                                      ("s", "", (0.7, 0.15, 0.15)),
                                      ("s", "salt", (0.8, 0.2, 0.1)),
                                      ("s", "salt", (float("nan"), 0.2, 0.8))]:
            with self.subTest(subject=subject, ratios=ratios), self.assertRaises(ValueError):
                subject_split(subject, salt, ratios)

    def test_only_explicit_train_rows_with_source_and_subject_are_optimized(self):
        valid = {"prompt": "synthetic prompt", "response": "synthetic response",
                 "split": "train", "source": "synthetic", "subject_id": "synthetic-001"}
        validate_training_rows([valid], "sft")
        for changed in [{"split": "test"}, {"split": "validation"},
                        {"source": "unknown"}, {"subject_id": ""}, {"response": " "}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_training_rows([{**valid, **changed}], "sft")

    def test_preference_pairs_and_risk_labels_are_checked(self):
        base = {"split": "train", "source": "synthetic", "subject_id": "fixture-001"}
        with self.assertRaises(ValueError):
            validate_training_rows([{**base, "prompt": "p", "chosen": "same", "rejected": "same"}], "dpo")
        for label in [True, -1, 4, 1.5]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate_training_rows([{**base, "text": "fixture", "label": label}], "classifier")

    def test_jsonl_objects_and_nonempty_file_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.jsonl"
            path.write_text('\n{"source":"synthetic"}\n', encoding="utf-8")
            self.assertEqual(read_jsonl(path), [{"source": "synthetic"}])
            path.write_text("[]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_jsonl(path)
            path.write_text("\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_jsonl(path)

    def test_export_rejects_nonfinite_numeric_values(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_json(Path(directory) / "bad.json", {"confidence": float("nan")})

    def test_state_source_finite_bounds_and_schema_validation(self):
        base = {"arousal": 0.5, "negative_affect": 0.5, "engagement": 0.5, "confidence": 0.9}
        for changed in [{"source": "clinical_verified"}, {"confidence": float("nan")},
                        {"arousal": float("inf")}, {"confidence": True},
                        {"missing_fraction": -0.1}, {"schema_version": "2.0"}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                UserState(**{**base, **changed})


if __name__ == "__main__":
    unittest.main()
