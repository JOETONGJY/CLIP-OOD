import unittest
import torch
from model.reference_head import ReferenceHead
from model.concept_metric import ConceptMetric


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(8)
        self.raw=[torch.randn(30,12,generator=g) for _ in range(3)]
        self.ad=[x+torch.randn(30,12,generator=g)*.1 for x in self.raw]
        self.y=torch.arange(3).repeat(10)

    def test_roundtrip(self):
        for mode in ("clean","paired","pooled"):
            fit=ReferenceHead.fit(self.raw,self.ad,self.y,mode)
            copy=ReferenceHead.fit(self.raw,self.raw,self.y)
            copy.load_state_dict(fit.state_dict())
            r,c=self.raw[0],self.ad[0]
            torch.testing.assert_close(fit(r,c)[:1],copy(r[:1],c[:1]))
            self.assertFalse(list(fit.parameters()))

    def test_discriminant(self):
        fit=ReferenceHead.fit(self.raw,self.ad,self.y)
        d=ConceptMetric.fit(self.ad[0],self.y,3,self.ad[1:])
        torch.testing.assert_close(fit.discriminant.weight,d.weight)
        torch.testing.assert_close(fit.discriminant.bias,d.bias)
        self.assertTrue(torch.isfinite(fit(fit.center[None],self.ad[0][:1])).all())

    def test_permutation(self):
        m=ReferenceHead.fit(self.raw,self.ad,self.y)
        n=ReferenceHead.fit([x.flip(0) for x in self.raw],[x.flip(0) for x in self.ad],self.y.flip(0))
        r,c=self.raw[0],self.ad[0]
        torch.testing.assert_close(m(r,c),n(r,c),atol=1e-5,rtol=1e-4)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ReferenceHead.fit(self.raw,self.ad[:1],self.y)


if __name__=="__main__":
    unittest.main()
