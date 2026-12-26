"""The neural networks that approximate u."""

from itertools import pairwise
from typing import Literal

import torch
from torch import Tensor, nn


class MLP(nn.Module):
    """A fully connected network from points (N, 2) to values (N, 1)."""

    def __init__(self, width: int = 50, depth: int = 4, activation: str = "tanh") -> None:
        """Build depth hidden layers with width neurons each."""
        super().__init__()
        if activation == "relu":
            raise ValueError(
                "relu does not work here: its second derivative is 0 almost everywhere, so -Δu "
                "would be 0 whatever the weights are. Use tanh."
            )
        if activation != "tanh":
            raise ValueError(f"unknown activation {activation!r}, expected 'tanh'")
        if width < 1 or depth < 1:
            raise ValueError(f"width and depth must be at least 1, got {width} and {depth}")

        layers: list[nn.Module] = []
        for inputs, outputs in pairwise([2] + [width] * depth):
            layers += [nn.Linear(inputs, outputs), nn.Tanh()]
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))
        # Glorot initialisation keeps the signals about equally large from layer to layer, so that
        # tanh starts in its curved middle part and not where it is flat.
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, xy: Tensor) -> Tensor:
        return self.layers(xy)


class HardBC(nn.Module):
    """Multiplies a network by x(1-x) y(1-y), so that u = 0 holds exactly on the boundary."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, xy: Tensor) -> Tensor:
        x, y = xy[:, :1], xy[:, 1:]
        return x * (1 - x) * y * (1 - y) * self.net(xy)


def build_model(bc: Literal["soft", "hard"], width: int, depth: int, seed: int) -> nn.Module:
    """Build the network. The same seed gives the same weights, also between soft and hard."""
    if bc not in ("soft", "hard"):
        raise ValueError(f"unknown bc {bc!r}, expected 'soft' or 'hard'")
    with torch.random.fork_rng(devices=[]):  # leaves the global random state as it was
        torch.manual_seed(seed)
        net = MLP(width, depth)
    return HardBC(net) if bc == "hard" else net
