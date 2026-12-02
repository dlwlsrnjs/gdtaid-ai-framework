import copy
import math
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from gdtaid.training import (
    collate_completions, completion_log_probs, encode_completion, encode_preference_pair,
    freeze_reference, preference_weights, sft_loss, weighted_dpo_loss,
)


class StubTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(char) % 20 for char in text]


class TinyCausalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(24, 8)
        self.output = nn.Linear(8, 24)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.output(self.embedding(input_ids)))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.tokenizer = StubTokenizer()

    def test_completion_only_labels_and_padding(self):
        first = encode_completion(self.tokenizer, "prompt", "yes", 32)
        second = encode_completion(self.tokenizer, "p", "no", 32)
        prompt_length = 1 + len("prompt")
        self.assertEqual(first["labels"][:prompt_length], [-100] * prompt_length)
        self.assertEqual(first["labels"][-1], self.tokenizer.eos_token_id)
        batch = collate_completions([first, second], self.tokenizer.pad_token_id)
        self.assertTrue((batch["labels"][batch["attention_mask"] == 0] == -100).all())
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)

    def test_truncation_preserves_nonempty_boundary(self):
        example = encode_completion(self.tokenizer, "long prompt", "long response", 4)
        self.assertEqual(len(example["input_ids"]), 4)
        self.assertEqual(example["labels"][0], -100)
        self.assertTrue(all(value != -100 for value in example["labels"][1:]))
        self.assertNotEqual(example["labels"][-1], self.tokenizer.eos_token_id)

    def test_autoregressive_logprob_excludes_prompt_and_padding(self):
        logits = torch.zeros(2, 5, 24, requires_grad=True)
        labels = torch.tensor([[-100, -100, 5, 6, -100], [-100, 3, -100, -100, -100]])
        actual = completion_log_probs(logits, labels)
        expected = torch.tensor([-2 * math.log(24), -math.log(24)])
        self.assertTrue(torch.allclose(actual, expected))
        (-actual.sum()).backward()
        self.assertTrue((logits.grad[0, 0] == 0).all())
        self.assertGreater(logits.grad[0, 1].abs().sum(), 0)
        self.assertTrue((logits.grad[:, -1] == 0).all())

    def test_dpo_uses_identical_prompt_when_responses_have_different_lengths(self):
        chosen, rejected = encode_preference_pair(self.tokenizer, "long shared prompt", "yes", "long response", 8)
        chosen_prompt = [token for token, label in zip(chosen["input_ids"], chosen["labels"]) if label == -100]
        rejected_prompt = [token for token, label in zip(rejected["input_ids"], rejected["labels"]) if label == -100]
        self.assertTrue(chosen_prompt)
        self.assertEqual(chosen_prompt, rejected_prompt)
        self.assertLessEqual(len(chosen["input_ids"]), 8)
        self.assertLessEqual(len(rejected["input_ids"]), 8)

    def test_sft_backward_updates_only_policy(self):
        model = TinyCausalModel()
        batch = collate_completions([encode_completion(self.tokenizer, "a", "yes", 16)], 0)
        loss = sft_loss(model(**{k:v for k,v in batch.items() if k != "labels"}).logits, batch["labels"])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.output.weight.grad.abs().sum(), 0)

    def test_dpo_reference_frozen_and_policy_has_gradients(self):
        model = TinyCausalModel()
        reference = freeze_reference(copy.deepcopy(model))
        chosen = collate_completions([encode_completion(self.tokenizer, "a", "yes", 16)], 0)
        rejected = collate_completions([encode_completion(self.tokenizer, "a", "no", 16)], 0)
        def score(net, batch):
            return completion_log_probs(net(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits, batch["labels"])
        with torch.no_grad():
            ref_chosen, ref_rejected = score(reference, chosen), score(reference, rejected)
        loss = weighted_dpo_loss(score(model, chosen), score(model, rejected), ref_chosen, ref_rejected)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertGreater(model.output.weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in reference.parameters()))
        self.assertFalse(reference.training)

    def test_experimental_weights_change_objective(self):
        pc = torch.tensor([3.0, -2.0], requires_grad=True)
        pr, rc, rr = torch.zeros(2), torch.zeros(2), torch.zeros(2)
        weights = preference_weights([{"preference_confidence": 0.5, "risk_weight": 2}, {"preference_confidence": 0}], "cpu")
        loss = weighted_dpo_loss(pc, pr, rc, rr, weights, beta=0.2)
        expected = -torch.nn.functional.logsigmoid(torch.tensor(0.6))
        self.assertTrue(torch.allclose(loss, expected))
        with self.assertRaises(ValueError):
            preference_weights([{"risk_weight": -1}], "cpu")
        with self.assertRaises(ValueError):
            weighted_dpo_loss(pc, pr, rc, rr, torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
