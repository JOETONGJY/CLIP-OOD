import unittest
import torch
from model.ch4_candidates import fit, METHODS


class CandidateTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5)
        self.x = torch.randn(21, 8, generator=g)
        self.v = torch.randn(21, 8, generator=g)
        self.y = torch.arange(3).repeat(7)
        self.head = torch.nn.Sequential(torch.nn.Linear(8, 3))

    def test_heads(self):
        for kind in METHODS:
            with self.subTest(kind=kind):
                before = torch.random.get_rng_state()
                def build():
                    return fit(kind, self.x, [self.v], self.y, self.head, 4, epochs=2, width=16)
                m = build()
                result = m(self.x)
                replay = build()(self.x)
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                single = m(self.x[:1])
                for k, score in result.items():
                    self.assertEqual(score.shape, (21, 3))
                    self.assertTrue(torch.isfinite(score).all())
                    torch.testing.assert_close(score, replay[k])
                    torch.testing.assert_close(score[:1], single[k], atol=1e-5, rtol=1e-4)
                self.assertTrue(all(p.grad is None for p in self.head.parameters()))

    def test_permutation(self):
        def calc(i):
            return fit("proto", self.x[i], [self.v[i]], self.y[i], self.head, 1)(self.x)
        a, b = calc(torch.arange(21)), calc(torch.arange(20, -1, -1))
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=1e-4, atol=1e-5)

    def test_shape(self):
        with self.assertRaises(ValueError):
            fit("dsal", self.x, [self.v[:-1]], self.y, self.head, 1)


if __name__ == "__main__":
    unittest.main()
