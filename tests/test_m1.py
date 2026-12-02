import unittest

import torch

from gdtaid.m1_biosignal import (
    BioConfig, BioTransformer, masked_reconstruction_loss,
    state_classification_loss,
)


class BioTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = BioConfig(channels=3, patch_size=8, d_model=24,
                                n_heads=4, n_layers=1, ffn_dim=48,
                                max_patches=8, dropout=0)
        self.model = BioTransformer(self.config)
        self.signals = torch.randn(2, 3, 32)

    def test_reconstruction_and_classification_backward(self):
        output = self.model(self.signals, mask_ratio=0.5)
        self.assertEqual(output.embedding.shape, (2, 24))
        self.assertEqual(output.reconstruction.shape, self.signals.shape)
        self.assertTrue(torch.allclose(output.probabilities.sum(-1), torch.ones(2)))
        self.assertTrue(((output.uncertainty >= 0) & (output.uncertainty <= 1.000001)).all())
        loss = masked_reconstruction_loss(output, self.signals)
        loss = loss + state_classification_loss(output, torch.tensor([0, 2]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.patch_projection.weight.grad).all())

    def test_missing_channel_values_do_not_change_embedding(self):
        self.model.eval()
        availability = torch.tensor([[True, True, False], [True, False, True]])
        altered = self.signals.clone()
        altered[~availability] = float("nan")
        first = self.model(self.signals, availability)
        second = self.model(altered, availability)
        self.assertTrue(torch.allclose(first.embedding, second.embedding, atol=1e-6))
        self.assertFalse(second.reconstruction_mask.any())
        zero = masked_reconstruction_loss(second, altered)
        self.assertEqual(zero.item(), 0.0)

    def test_mask_targets_exclude_missing_channels(self):
        availability = torch.tensor([[True, False, False], [False, True, True]])
        output = self.model(self.signals, availability, mask_ratio=1)
        expected = availability.unsqueeze(-1).expand(2, 3, 4)
        self.assertTrue(torch.equal(output.reconstruction_mask, expected))

    def test_directional_attention_has_finite_output(self):
        config = BioConfig(**{**self.config.to_dict(), "attention": "directional"})
        model = BioTransformer(config)
        output = model(self.signals, mask_ratio=0.2)
        self.assertTrue(torch.isfinite(output.logits).all())

    def test_invalid_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            self.model(self.signals, torch.zeros(2, 3, dtype=torch.bool))
        with self.assertRaises(ValueError):
            self.model(self.signals[:, :, :31])
        bad = self.signals.clone()
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.model(bad)
        with self.assertRaises(ValueError):
            self.model(self.signals, quality=torch.full((2, 3), 1.1))


if __name__ == "__main__":
    unittest.main()
