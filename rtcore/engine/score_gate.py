import math

import torch
from torch import nn


def predictive_entropy(logits):

    logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    return -(logp.exp() * logp).sum(dim=-1, keepdim=True)


class EntropyExit(nn.Module):


    def __init__(self, head, limit):
        super().__init__()
        if not math.isfinite(limit) or limit < 0:
            raise ValueError('Expected a finite nonnegative entropy threshold')
        self.head = head
        self.limit = float(limit)

    def forward(self, hidden):

        h = predictive_entropy(self.head(hidden))
        return torch.where(h <= self.limit, torch.inf, -torch.inf)
