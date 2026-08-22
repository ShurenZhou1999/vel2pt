from __future__ import annotations

import torch
from torch import nn


class OutputMLP(nn.Module):
    """MLP mapping physical parameters to transformed correlation outputs."""

    def __init__(
        self,
        n_params: int,
        n_outputs: int | None = None,
        hidden: tuple[int, ...] = (128, 128, 128),
        dropout: float = 0.0,
        n_coeffs: int | None = None,
    ) -> None:
        super().__init__()
        # ``n_coeffs`` loads checkpoints created before the output terminology
        # was made representation-independent.
        if n_outputs is None:
            n_outputs = n_coeffs
        elif n_coeffs is not None and n_outputs != n_coeffs:
            raise ValueError("n_outputs and legacy n_coeffs disagree.")
        if n_outputs is None or n_outputs <= 0:
            raise ValueError("n_outputs must be positive.")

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
        layers.append(nn.Linear(last, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Backward-compatible public name used by older checkpoints and notebooks.
CoefficientMLP = OutputMLP
