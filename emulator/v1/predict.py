from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import PCATransform, Standardizer
from .model import CoefficientMLP


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    return torch.load(
            path,
            map_location=torch.device(device),
            weights_only=False,
        )


class CorrfuncEmulator:
    """Reusable predictor that loads model state only once."""

    def __init__(
        self,
        checkpoint: dict,
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.x_scaler = Standardizer.from_state_dict(checkpoint["x_scaler"])
        self.y_scaler = Standardizer.from_state_dict(checkpoint["y_scaler"])
        self.pca = PCATransform.from_state_dict(checkpoint["pca"])
        self.output_shape = tuple(checkpoint["output_shape"])
        self.n_params = int(checkpoint["model_config"]["n_params"])
        self.r = checkpoint.get("r")

        self.model = CoefficientMLP(**checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict | str | Path,
        device: str | torch.device = "cpu",
    ) -> "CorrfuncEmulator":
        if not isinstance(checkpoint, dict):
            checkpoint = load_checkpoint(checkpoint, device=device)
        return cls(checkpoint=checkpoint, device=device)

    def predict(
        self,
        params: np.ndarray,
        *,
        return_coefficients: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        params = np.asarray(params, dtype=np.float32)
        if params.ndim == 1:
            params = params[None, :]
        if params.ndim != 2:
            raise ValueError(f"params must have shape (n_eval, n_params), got {params.shape}.")
        if params.shape[1] != self.n_params:
            raise ValueError(f"Expected {self.n_params} parameters, got {params.shape[1]}.")

        x = torch.from_numpy(self.x_scaler.transform(params)).to(self.device)
        with torch.no_grad():
            coeffs = self.model(x).cpu().numpy()

        y_std = self.pca.inverse_transform(coeffs)
        y_flat = self.y_scaler.inverse_transform(y_std)
        prediction = y_flat.reshape((params.shape[0],) + self.output_shape)

        if return_coefficients:
            return prediction, coeffs
        return prediction

    def __call__(
        self,
        params: np.ndarray,
        *,
        return_coefficients: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        return self.predict(params, return_coefficients=return_coefficients)


def load_emulator(
    checkpoint: dict | str | Path,
    device: str | torch.device = "cpu",
) -> CorrfuncEmulator:
    """Load a checkpoint once and return a reusable callable emulator."""
    return CorrfuncEmulator.from_checkpoint(checkpoint, device=device)


def predict_emulator(
    checkpoint: dict | str | Path,
    params: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    return_coefficients: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Convenience one-shot prediction. For repeated calls, use load_emulator."""
    emulator = load_emulator(checkpoint, device=device)
    return emulator(params, return_coefficients=return_coefficients)
