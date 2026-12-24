"""Source-fitted angular reference and discriminant evidence. Inputs are concepts only."""
import torch
from torch import nn
from torch.nn import functional as F
from model.concept_metric import ConceptMetric, unit_scores
from model.joint_readout import JointReadout


class ReferenceHead(nn.Module):
    def __init__(self, center, angular, discriminant):
        super().__init__()
        self.register_buffer("center", center)
        self.angular = angular
        self.discriminant = discriminant

    @staticmethod
    @torch.no_grad()
    def fit(raw, adapted, labels, control="paired", strength=.01):
        if len(raw) != len(adapted) or len(raw)<2 or any(
            x.shape != raw[0].shape for x in (*raw,*adapted)):
            raise ValueError("Expected aligned clean and augmented concepts")
        if strength <= 0:
            raise ValueError("Positive regularization required")
        ref = JointReadout(raw, raw, labels, "raw")
        angle = ref.head(strength, control=control, angular=True)
        n = ref.mu.size(0)
        if control == "pooled":
            disc = ConceptMetric.fit(torch.cat(adapted), labels.repeat(len(adapted)), n, mode="lda")
        else:
            disc = ConceptMetric.fit(adapted[0], labels, n, adapted[1:],
                                     "paired" if control=="paired" else "lda")
        return ReferenceHead(ref.means[0], angle, disc)

    def forward(self, raw, adapted):
        angle = self.angular(F.normalize(raw-self.center, dim=-1))
        return unit_scores(angle) + unit_scores(self.discriminant(adapted))
