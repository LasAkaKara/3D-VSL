import math

import torch
import torch.nn as nn
import torchvision

from i3d import InceptionI3d


class I3D(nn.Module):
    """Input (B, T, C, H, W) in [-1, 1] (pytorch-i3d convention)."""

    def __init__(self, num_classes, weights=None):
        super().__init__()
        self.net = InceptionI3d(400, in_channels=3, dropout_keep_prob=0.5)
        if weights:
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.replace_logits(num_classes)

    def forward(self, x):
        return self.net(x)["logits"]


class Swin3DT(nn.Module):
    """torchvision swin3d_t; input (B, T, C, H, W) normalised with Kinetics mean/std."""

    def __init__(self, num_classes, weights=None):
        super().__init__()
        self.net = torchvision.models.video.swin3d_t()
        if weights:
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.head = nn.Linear(self.net.head.in_features, num_classes)

    def forward(self, x):
        return self.net(x.permute(0, 2, 1, 3, 4))


class SPOTER(nn.Module):
    """SPOTER (Bohacek & Hruz, WACV-W 2022): transformer encoder-decoder with one class query.

    Deviations from the official code: batched with a padding mask, and a learned per-frame
    position embedding instead of the official single shared embedding.
    """

    def __init__(self, num_classes, num_points=54, max_len=256):
        super().__init__()
        d = num_points * 2
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.class_query = nn.Parameter(torch.rand(1, 1, d))
        self.transformer = nn.Transformer(d, 9, 6, 6, batch_first=True)
        self.head = nn.Linear(d, num_classes)

    def forward(self, x, pad_mask):
        # x (B, T, P, 2), pad_mask (B, T) True on padding
        h = x.flatten(2) + self.pos[:, : x.shape[1]]
        q = self.class_query.expand(x.shape[0], -1, -1)
        out = self.transformer(h, q, src_key_padding_mask=pad_mask, memory_key_padding_mask=pad_mask)
        return self.head(out[:, 0])


def build(name, num_classes, weights=None):
    return {"i3d": I3D, "swin3d_t": Swin3DT}[name](num_classes, weights) if name != "spoter" else SPOTER(num_classes)
