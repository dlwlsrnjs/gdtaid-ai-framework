from pathlib import Path
import tempfile
import unittest
import importlib.util

import numpy as np

from gdtaid.m5_policy import CQLAgent, CQLConfig, LinUCB, evaluate_off_policy


class LinUCBTests(unittest.TestCase):
    def test_known_linear_reward_and_safety(self):
        model = LinUCB(2, 2, alpha=0)
        for _ in range(50):
            model.update([1, 0], 0, 1)
            model.update([1, 0], 1, -1)
        self.assertEqual(model.select_action([1, 0]), 0)
        self.assertEqual(model.select_action([1, 0], [False, True]), 1)
        self.assertIsNone(model.select_action([1, 0], [False, False]))

    def test_uncertainty_handoff_and_safe_fallback(self):
        model = LinUCB(2, 2)
        self.assertIsNone(model.select_action([1, 0], max_uncertainty=0.1))
        self.assertEqual(model.select_action([1, 0], max_uncertainty=0.1, fallback_action=1), 1)
        with self.assertRaises(ValueError):
            model.select_action([1, 0], [True, False], max_uncertainty=0.1, fallback_action=1)

    def test_save_roundtrip(self):
        model = LinUCB(2, 2)
        model.update([1, 2], 1, 0.5)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "policy.npz"
            model.save(file)
            restored = LinUCB.load(file)
        np.testing.assert_allclose(model.scores([2, 1]), restored.scores([2, 1]))

    def test_rejects_invalid_context_and_mask(self):
        model = LinUCB(2, 2)
        with self.assertRaises(ValueError):
            model.select_action([np.nan, 1])
        with self.assertRaises(ValueError):
            model.select_action([1, 1], [1, 0])


class OPETests(unittest.TestCase):
    def test_exact_estimator(self):
        result = evaluate_off_policy([1, 2, 3, 4], [0.5]*4, [1, 0, 1, 0])
        self.assertAlmostEqual(result["ips"], 2)
        self.assertAlmostEqual(result["snips"], 2)
        self.assertAlmostEqual(result["effective_sample_size"], 2)
        self.assertEqual(result["logged_overlap_fraction"], 0.5)
        self.assertFalse(result["full_action_support_verified"])

    def test_no_overlap_does_not_claim_value(self):
        result = evaluate_off_policy([1, 2], [0.5, 0.5], [0, 0])
        self.assertIsNone(result["snips"])
        self.assertEqual(result["effective_sample_size"], 0)

    def test_clipping_reported_and_invalid_propensity_rejected(self):
        result = evaluate_off_policy([1], [0.01], [1], clip_weight=10)
        self.assertEqual(result["clipped_count"], 1)
        self.assertEqual(result["ips"], 10)
        with self.assertRaises(ValueError):
            evaluate_off_policy([1], [0], [1])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class CQLTests(unittest.TestCase):
    def test_terminal_backup_and_conservative_formula(self):
        agent = CQLAgent(CQLConfig(n_features=2, n_actions=2, hidden_size=4, conservative_weight=1))
        torch = agent.torch
        with torch.no_grad():
            for p in agent.q.parameters():
                p.zero_()
            for p in agent.target.parameters():
                p.zero_()
            agent.target[-1].bias.fill_(100)
        result = agent.train_batch({"states": [[0, 0]], "next_states": [[0, 0]],
                                    "actions": [0], "rewards": [2], "dones": [True]})
        self.assertAlmostEqual(result["td_loss"], 4.0, places=5)
        self.assertAlmostEqual(result["conservative_loss"], float(np.log(2)), places=5)

    def test_masked_backup_and_handoff(self):
        agent = CQLAgent(CQLConfig(n_features=2, n_actions=2, hidden_size=4, gamma=1))
        with agent.torch.no_grad():
            for p in agent.q.parameters():
                p.zero_()
            for p in agent.target.parameters():
                p.zero_()
            agent.target[-1].bias.copy_(agent.torch.tensor([1., 100.]))
        result = agent.train_batch({"states": [[0, 0], [0, 0]], "next_states": [[0, 0], [0, 0]],
                                   "actions": [0, 0], "rewards": [0, 0], "dones": [False, False],
                                   "next_safe_masks": [[True, False], [False, False]]})
        self.assertAlmostEqual(result["td_loss"], 0.5, places=5)
        self.assertEqual(result["handoff_next_states"], 1)
        self.assertIsNone(agent.select_action([0, 0], [False, False]))

    def test_roundtrip_and_unsafe_logs_rejected(self):
        agent = CQLAgent(CQLConfig(n_features=2, n_actions=2, hidden_size=4))
        with self.assertRaises(ValueError):
            agent.train_batch({"states": [[0, 0]], "next_states": [[0, 0]],
                               "actions": [1], "rewards": [0], "dones": [False],
                               "safe_masks": [[True, False]]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            agent.save(path)
            loaded = CQLAgent.load(path)
        self.assertEqual(agent.select_action([1, 0]), loaded.select_action([1, 0]))


if __name__ == "__main__":
    unittest.main()
