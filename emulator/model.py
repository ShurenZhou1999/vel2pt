from __future__ import annotations

import torch
from torch import nn


class CoefficientMLP(nn.Module):
    """MLP mapping cosmological parameters to PCA coefficients."""

    def __init__(
        self,
        n_params: int,
        n_coeffs: int,
        hidden: tuple[int, ...] = (128, 128, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = n_params
        for width in hidden:
            layers.extend(
                [
                    nn.Linear(last, width),
                    nn.SiLU(),
                    nn.LayerNorm(width),
                ]
            )
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = width
        layers.append(nn.Linear(last, n_coeffs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

