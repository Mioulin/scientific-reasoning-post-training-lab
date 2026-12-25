"""Check the training budget, correct order and scope of the gradient penalties."""

import unittest

import torch

from design import DRAWS, LEARN, SEEDS, read
from fit import indices, objective, schedule


class Training(unittest.TestCase):
    def test_decks(self):
        data = read()
        for draw in DRAWS:
            deck = data["train"][str(draw)]
            common = indices(deck, "ordinary")[:, :6]
            for arm in LEARN:
                rows = indices(deck, arm)
                self.assertEqual(rows.shape, (32, 10, 2))
                self.assertTrue(torch.equal(common, rows[:, :6]))
                self.assertEqual(
                    rows[:, :, 0].unique().numel(), 192 if arm == "ordinary" else 320
                )
                for b, ix in zip(deck, rows, strict=True):
                    self.assertEqual(
                        [int(data["pairs"][r][1]) for r in ix[:, 0]], b["values"] * 5
                    )
                    self.assertEqual(
                        [int(data["pairs"][r][1]) for r in ix[:, 1]],
                        b["values"][::-1] * 5,
                    )
        for seed in SEEDS:
            for epoch in schedule(seed).reshape(-1, 32):
                self.assertEqual(sorted(epoch.tolist()), list(range(32)))

    def test_scope(self):
        m = torch.arange(10.0, dtype=torch.double).unsqueeze(0).requires_grad_(True)
        base = torch.ones_like(m)
        ordinary, _, _, _ = objective(m, base, "balance")
        pen, _, _, _ = objective(m, base, "penalty")
        anchored, _, _, _ = objective(m, base, "anchor")
        self.assertAlmostEqual((pen - ordinary).item(), 0.2)
        dp = torch.autograd.grad(pen - ordinary, m, retain_graph=True)[0]
        da = torch.autograd.grad(anchored - pen, m)[0]
        self.assertEqual(dp[:, :6].abs().sum(), 0)
        self.assertLess(da[:, 6:].abs().sum(), 1e-14)
        torch.testing.assert_close(dp[:, 6:8], -dp[:, 8:], rtol=0, atol=1e-14)
        self.assertGreater(da[:, :6].abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
