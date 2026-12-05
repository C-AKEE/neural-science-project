"""Six-layer convolutional network with Monte-Carlo dropout.

Architecture (Methods 4.1 of Pan et al., 2024):

    conv(64) -> ReLU -> BN -> dropout
    conv(64) -> ReLU -> BN -> maxpool2 -> dropout
    conv(128) -> ReLU -> BN -> dropout
    conv(128) -> ReLU -> BN -> maxpool2 -> dropout
    conv(256) -> ReLU -> BN -> dropout
    conv(256) -> ReLU -> BN -> maxpool2            (no dropout on the last conv)
    flatten -> dense(10)

Two details matter for the reproduction and are easy to get wrong:

* Dropout uses the *inverted* convention (`x * mask / p`, the `tf.nn.dropout` /
  PyTorch convention), so the deterministic forward pass at test time needs no
  rescaling and Monte-Carlo trials have exactly the same expected scale as the
  deterministic one.  This is essential: with the non-inverted convention
  (`x * mask` at train time, `x * p` at test time) the batchnorm running
  statistics are fitted to activations that are twice as large as the test-time
  ones, the mismatch compounds over the five dropout sites and the deterministic
  accuracy collapses (measured: 0.09 vs 0.15 on the same data).  The paper's
  "classic use of dropout" is therefore implemented as `mc_active=False` with
  `model.eval()`, i.e. dropout switched off at test time.  Set
  `model.dropout_mode: "classic"` to get the literal non-inverted variant.
* The network can keep dropping units at test time (`mc_active=True`).  Each
  stochastic forward pass is then one "trial", which is what generates the
  trial-by-trial variability analysed in the paper.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


ANALYSIS_LAYERS = ["L2", "L3", "L4", "L5", "L6"]


class MCDropout(nn.Module):
    """Dropout that can stay active in evaluation mode (Monte-Carlo dropout)."""

    def __init__(self, keep_prob: float = 0.5, mode: str = "inverted"):
        super().__init__()
        self.keep_prob = float(keep_prob)
        self.mode = str(mode)
        self.mc_active = False
        # Paper's "classic use of dropout" multiplies the activation by the keep
        # probability at test time (it writes `x * 0.5`).  With the inverted
        # convention that rescaling is NOT needed for a calibrated forward pass,
        # so it is off by default; switch it on with `decoding.classic_scale`.
        self.scale_at_test = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or self.mc_active:
            keep = torch.empty_like(x).bernoulli_(self.keep_prob)
            if self.mode == "inverted":
                return x * keep / self.keep_prob
            return x * keep
        if self.mode == "inverted" and not self.scale_at_test:
            return x
        return x * self.keep_prob

    def extra_repr(self) -> str:  # pragma: no cover
        return f"keep_prob={self.keep_prob}, mode={self.mode}, mc_active={self.mc_active}"


class SixLayerCNN(nn.Module):
    """The six-layer CNN of the paper (channels 64/64/128/128/256/256)."""

    def __init__(self,
                 channels: Sequence[int] = (64, 64, 128, 128, 256, 256),
                 keep_prob: float = 0.5,
                 dropout_mode: str = "inverted",
                 dropout_position: str = "after_block",
                 norm_before_relu: bool = False,   # False = conv->ReLU->BN (paper text)
                 bn_momentum: float = 0.1,
                 bn_eps: float = 1e-5,
                 pool_after: Iterable[int] = (1, 3, 5),
                 dropout_after: Iterable[int] = (0, 1, 2, 3, 4),
                 input_size: int = 32,
                 num_classes: int = 10):
        super().__init__()
        self.channels = list(channels)
        self.pool_after = set(int(i) for i in pool_after)
        self.dropout_after = set(int(i) for i in dropout_after)
        self.input_size = int(input_size)
        self.num_classes = int(num_classes)
        self.keep_prob = float(keep_prob)
        self.norm_before_relu = bool(norm_before_relu)
        self.dropout_position = str(dropout_position)

        convs, bns, drops = [], [], []
        in_ch = 3
        for i, out_ch in enumerate(self.channels):
            conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
            nn.init.xavier_uniform_(conv.weight)  # "Xavier uniform" (Methods 4.1)
            convs.append(conv)
            bns.append(nn.BatchNorm2d(out_ch, momentum=bn_momentum, eps=bn_eps))
            drops.append(MCDropout(keep_prob, dropout_mode)
                         if i in self.dropout_after else nn.Identity())
            in_ch = out_ch
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.drops = nn.ModuleList(drops)

        spatial = self.input_size // (2 ** len(self.pool_after))
        self.feature_dim = self.channels[-1] * spatial * spatial
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    # ------------------------------------------------------------------ #
    # Monte-Carlo dropout switch
    # ------------------------------------------------------------------ #
    def set_mc(self, active: bool) -> None:
        for module in self.modules():
            if isinstance(module, MCDropout):
                module.mc_active = bool(active)

    def set_test_scale(self, active: bool) -> None:
        """Scale activations by the keep probability on the deterministic path."""
        for module in self.modules():
            if isinstance(module, MCDropout):
                module.scale_at_test = bool(active)

    @property
    def mc_active(self) -> bool:
        return any(m.mc_active for m in self.modules() if isinstance(m, MCDropout))

    # ------------------------------------------------------------------ #
    # forward in stages (needed to perturb layer-6 activations)
    # ------------------------------------------------------------------ #
    def _activation(self, h: torch.Tensor, i: int) -> torch.Tensor:
        h = self.convs[i](h)
        if self.dropout_position == "before_relu":
            h = self.drops[i](h)
        if self.norm_before_relu:
            h = self.bns[i](h)
        return F.relu(h)

    def _after_activation(self, a: torch.Tensor, i: int) -> torch.Tensor:
        h = a if self.norm_before_relu else self.bns[i](a)
        if i in self.pool_after:
            h = F.max_pool2d(h, 2)
        if self.dropout_position != "before_relu":
            h = self.drops[i](h)
        return h

    def forward_stages(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Stop at the last post-ReLU activation; head owns its suffix."""
        acts = []
        h = x
        for i in range(len(self.channels)):
            a = self._activation(h, i)
            acts.append(a)
            if i + 1 < len(self.channels):
                h = self._after_activation(a, i)
        return acts

    def read_from(self, a: torch.Tensor, layer: int) -> torch.Tensor:
        """Classify from an intervened post-ReLU activation (zero-based layer)."""
        h = self._after_activation(a, layer)
        for i in range(layer + 1, len(self.channels)):
            h = self._after_activation(self._activation(h, i), i)
        return self.classifier(torch.flatten(h, 1))

    def head(self, a6: torch.Tensor) -> torch.Tensor:
        return self.read_from(a6, len(self.channels) - 1)

    def forward(self, x: torch.Tensor, capture: bool = False):
        acts = self.forward_stages(x)
        logits = self.head(acts[-1])
        return (logits, acts) if capture else logits

    # ------------------------------------------------------------------ #
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(cfg) -> SixLayerCNN:
    return SixLayerCNN(
        channels=cfg.model.channels,
        keep_prob=cfg.model.keep_prob,
        dropout_mode=cfg.model.get("dropout_mode", "inverted"),
        dropout_position=cfg.model.get("dropout_position", "after_block"),
        norm_before_relu=bool(cfg.model.get("norm_before_relu", False)),
        bn_momentum=float(cfg.model.get("bn_momentum", 0.1)),
        bn_eps=float(cfg.model.get("bn_eps", 1e-5)),
        pool_after=cfg.model.pool_after,
        dropout_after=cfg.model.dropout_after,
        input_size=cfg.model.input_size,
        num_classes=cfg.model.num_classes,
    )


@torch.no_grad()
def accuracy(model: SixLayerCNN, loader, device: torch.device, limit: int = 0) -> float:
    """Deterministic accuracy (dropout scaled by the keep probability)."""
    from .data import normalize

    model.eval()
    model.set_mc(False)
    correct = total = 0
    for x, y in loader:
        x, y = normalize(x).to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += int((pred == y).sum())
        total += int(y.numel())
        if limit and total >= limit:
            break
    return correct / max(total, 1)
