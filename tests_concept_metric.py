import unittest
import torch
from model.concept_metric import ConceptMetric


class MetricTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(13)
        self.x = torch.randn(15, 6, generator=g, dtype=torch.double)
        self.y = torch.arange(3).repeat(5)
        self.v = self.x + torch.randn(15, 6, generator=g, dtype=torch.double)
        self.model = ConceptMetric.fit(self.x, self.y, 3, [self.v])

    def test_distance(self):
        x, y = self.x, self.y
        mu = torch.stack([x[y == i].mean(0) for i in range(3)])
        a, b = x - mu[y], self.v - x
        metric = (a.T @ a / a.square().sum() + b.T @ b / b.square().sum()
                  + torch.eye(x.shape[1], dtype=x.dtype) / x.shape[1]).inverse()
        d = x[:, None] - mu
        ref = -0.5 * ((d @ metric) * d).sum(-1)
        got = self.model(x)
        torch.testing.assert_close(got - got[:, :1], ref - ref[:, :1])

    def test_inference(self):
        x = self.x
        saved = ConceptMetric.fit(x, self.y, 3, mode="lda")
        saved.load_state_dict(self.model.state_dict())
        base = x[:, :3]
        torch.testing.assert_close(saved(x, base)[:1], self.model(x[:1], base[:1]))
        torch.testing.assert_close(saved(x, base), saved(x, 2 * base + 4))
        self.assertFalse(list(saved.parameters()))

    def test_singular(self):
        x = torch.ones_like(self.x)
        m = ConceptMetric.fit(x, self.y, 3, [x])
        self.assertTrue(torch.isfinite(m(x, m(x))).all())

    def test_invalid(self):
        for n, views in [(4, [self.v]), (3, []), (3, [self.v[:-1]])]:
            with self.assertRaises(ValueError):
                ConceptMetric.fit(self.x, self.y, n, views)


if __name__ == "__main__":
    unittest.main()
