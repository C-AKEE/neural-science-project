import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.information import phase_diagram
from dropvar.analysis import analyse_population
from dropvar.data import development_indices
from dropvar.model import SixLayerCNN
from dropvar.train import _decorr_stats, train_one
from tools.covariance_intervention import recolour


class Corrections(unittest.TestCase):
    def test_one_bn_and_inference_suffix(self):
        for pre in (True, False):
            m = SixLayerCNN(channels=[4]*6, norm_before_relu=pre)
            x = torch.randn(5, 3, 32, 32)
            m(x)
            self.assertEqual([int(b.num_batches_tracked) for b in m.bns], [1]*6)
            m.eval()
            logits, acts = m(x, capture=True)
            for i in range(1, 6):
                torch.testing.assert_close(m.read_from(acts[i], i), logits)

    def test_class_contrasts_and_gradient(self):
        torch.manual_seed(102)
        x = torch.randn(8, 3, 1, 1, requires_grad=True)
        y = torch.randn_like(x)
        label = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        d = (x-y).flatten(1)
        means = ((x+y)/2).reshape(4, 2, 3).mean(1)
        cov = d.T @ d
        total = diag = 0
        for i in range(4):
            for j in range(i):
                f = means[i]-means[j]
                total += f @ cov @ f
                diag += f.square() @ cov.diag()
        value = _decorr_stats(x, y, label, "target")
        torch.testing.assert_close(value, total / diag - 1)
        value.backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)
        r = torch.corrcoef(d.T)
        torch.testing.assert_close(_decorr_stats(x, y, label), (r.sum()-3)/6)

    def test_split(self):
        tr, va = development_indices()
        self.assertEqual((len(tr), len(va)), (45000, 5000))
        np.testing.assert_array_equal(np.sort(np.concatenate([tr, va])), np.arange(50000))
        np.testing.assert_array_equal(va, development_indices()[1])

    def test_train_uses_validation_and_actual_l6(self):
        ds = torch.utils.data.TensorDataset(torch.rand(8, 3, 32, 32), torch.arange(8) % 2)
        with tempfile.TemporaryDirectory() as root:
            cfg = load_config(overrides=dict(data=dict(batch_size=8, num_workers=0),
                model=dict(channels=[4, 5, 6, 7, 8, 9]), output=dict(dir=root),
                train=dict(epochs=1, decorr={"lambda": .1, "mode": "target", "layer": "L6"})))
            with patch("dropvar.train.development_datasets", return_value=(ds, ds)), \
                 patch("dropvar.train._decorr_stats", wraps=_decorr_stats) as stat:
                summary = train_one(cfg, device=torch.device("cpu"))
            self.assertEqual(stat.call_args.args[0].shape[1], 9)
            self.assertIn("final_val_acc", summary)
            self.assertNotIn("best_test_acc", summary)
            ck = torch.load(Path(root)/"ckpt"/"seed0"/"best_val.pt", weights_only=True)
            self.assertEqual(int(ck["model"]["bns.5.num_batches_tracked"]), 1)

    def test_legacy_s6_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"old.npz"
            np.savez(file, signal_noise_L6=np.ones((2, 20)))
            with self.assertRaisesRegex(ValueError, "Legacy"):
                phase_diagram(str(file))

    def test_recolour_population(self):
        torch.manual_seed(121)
        cal = torch.randn(40, 6) * torch.arange(1, 7)
        cal[:, 1] += 2 * cal[:, 0]
        cal[:, -1] = 7
        s = torch.cov(cal.T, correction=0)
        shared, independent = torch.randn(50000, 40), torch.randn(50000, 6)
        for alpha in (0., .5, 1.):
            y = recolour(cal, shared, independent, alpha)
            target = .9*alpha*s + (1-.9*alpha)*s.diag().diag()
            self.assertGreater(float(torch.linalg.eigvalsh(target[:-1, :-1]).min()), 0)
            torch.testing.assert_close(y.mean(0), cal.mean(0), atol=.08, rtol=.02)
            torch.testing.assert_close(torch.cov(y.T), target, atol=.28, rtol=.03)
            self.assertTrue((y[:, -1] == 7).all())

    def test_cov_not_corr_and_mode_residual(self):
        rng = np.random.default_rng(4)
        # Four units sampled at the central sites of one channel per layer.
        a = rng.lognormal(size=(80, 4)).astype("f") * np.array([1, 4, 2, 9], dtype="f")
        u = np.array([1., 1., 0., 0.]) / np.sqrt(2)
        fake = SixLayerCNN(channels=[1]*6)
        with patch("dropvar.analysis.trial_activations", return_value=[a]*6), \
             patch("dropvar.analysis.shared_cov_from_fa", return_value=(np.outer(u, u), u[:, None])):
            res = analyse_population(fake, torch.zeros(3, 3, 32, 32), torch.device("cpu"),
                                     80, 20, .9, 1, 3, 3, 0, 100, 0)
        r = res["L6"]
        np.testing.assert_allclose(r["covs"][0], np.cov(a.T), rtol=1e-5)
        ix = np.triu_indices(4, 1)
        expected = np.corrcoef(a.T) - np.outer(u, u)
        self.assertAlmostEqual(r["resid"], expected[ix].mean(), places=6)


if __name__ == "__main__":
    unittest.main()
