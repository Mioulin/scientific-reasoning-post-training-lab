"""Check exact affine sweeps against toy crossings and a dense grid."""

import unittest

import numpy as np

from explore import envelope, states


class Sweep(unittest.TestCase):
    def test_reversal(self):
        a = np.array([[[-1.0, 2.0], [-2.0, 1.0]]])
        b = np.array([[[2.0, -1.0], [1.0, -2.0]]])
        np.testing.assert_array_equal(states(a), [[0, 0]])
        np.testing.assert_array_equal(states(b), [[1, 1]])
        result = envelope(a, b)
        self.assertEqual(result["min_instability"], 0.0)
        self.assertEqual(result["max_complete"], 1.0)
        self.assertEqual(result["regions"], 3)
        self.assertEqual(envelope(a, -a)["min_instability"], 1.0)

    def test_dense(self):
        rng = np.random.default_rng(10)
        for _ in range(7):
            a, b = rng.normal(size=(2, 8, 2, 2))
            z = envelope(a, b)
            t = np.linspace(0, 1, 5001)[:, None, None, None]
            m = a + (b - a) * t
            u = (np.sign(m[..., 0]) != np.sign(m[..., 1])).mean((1, 2))
            all_correct = ((m[:, :, 0, :] > 0) & (m[:, :, 1, :] < 0)).all(2).mean(1)
            self.assertLessEqual(z["min_instability"], u.min())
            self.assertGreaterEqual(z["max_complete"], float(all_correct.max()))
