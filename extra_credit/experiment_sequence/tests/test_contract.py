"""Verify padding, truncation boundaries and the forward/training contracts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiment_sequence.data import encode
from experiment_sequence.training import SequenceNet, load_model, save_torch, setup_torch


class Contract(unittest.TestCase):
    def test_empty_and_singleton_are_distinguishable(self):
        empty, n = encode(np.array([], dtype=int), np.array([]), 0)
        self.assertEqual(n, 0)
        self.assertFalse(empty.any())
        single, n = encode(np.array([-1]), np.array([1.]), 0)
        self.assertEqual(n, 1)
        self.assertEqual(single[0, 0], -1)
        self.assertFalse(single[1].any())
        self.assertFalse(single[:, 1:].any())

    def test_head_tail_boundary_does_not_create_an_interval(self):
        direction = np.array([1, -1, 1, -1, 1, -1, 1])
        times = np.array([0., .01, .02, .03, .04, .06, .09])
        features, count = encode(direction, times, 0, width=4)
        self.assertEqual(count, 7)
        np.testing.assert_array_equal(features[0], [1, -1, -1, 1])
        np.testing.assert_allclose(features[1], np.log1p([0, 10, 20, 30]) / 10, rtol=1e-3)

    def test_cutoff_and_removed_prefix(self):
        direction = np.array([1, -1, 1, -1])
        times = np.array([0., 1., 51., 52.])
        features, n = encode(direction, times, 1)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(features[0, :3], [-1, 1, 0])

    def test_finite_and_identical_reloaded_outputs(self):
        setup_torch()
        torch.manual_seed(1)
        model = SequenceNet(2, 4).eval()
        x = torch.zeros((3, 2, 1024))
        x[1, 0, 0] = -1
        x[2, 0, :33] = 1
        with TemporaryDirectory() as directory:
            path = Path(directory)
            save_torch(path / "model.pt", {"weights": model.state_dict(), "classes": 4, "channels": 2})
            loaded, channels = load_model(path)
            self.assertEqual(channels, 2)
            with torch.no_grad():
                p = loaded.eval()(x).softmax(dim=1)
                self.assertTrue(torch.isfinite(p).all())
                torch.testing.assert_close(p.sum(dim=1), torch.ones(3))
                torch.testing.assert_close(model(x), loaded(x))
