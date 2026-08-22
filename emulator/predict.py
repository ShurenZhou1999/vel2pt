from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import PCATransform, RadialRescaling, Standardizer, TargetTransform
from .model import OutputMLP


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    return torch.load(path, map_location=torch.device(device), weights_only=False)


class CorrelationFunctionEmulator:
    """Reusable parameter-to-correlation-function predictor."""

    def __init__(
        self,
        checkpoint: dict,
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.x_scaler = Standardizer.from_state_dict(checkpoint["x_scaler"])
        self.y_scaler = Standardizer.from_state_dict(checkpoint["y_scaler"])
        self.y_transform = TargetTransform.from_state_dict(
            checkpoint.get("y_transform", {"kind": "identity", "scale": None})
        )
        self.radial_rescaling = RadialRescaling.from_state_dict(
            checkpoint.get("radial_rescaling")
        )
        # Checkpoints created before direct prediction was introduced have no
        # explicit representation field and are therefore PCA checkpoints.
        self.representation = checkpoint.get("representation", "pca")
        pca_state = checkpoint.get("pca")
        self.pca = None if pca_state is None else PCATransform.from_state_dict(pca_state)
        if self.representation == "pca" and self.pca is None:
            raise ValueError("A PCA checkpoint is missing its PCA transform.")
        self.output_shape = tuple(checkpoint["output_shape"])
        self.n_params = int(checkpoint["model_config"]["n_params"])
        self.s = checkpoint.get("s", checkpoint.get("r"))
        self.r = self.s  # Backward-compatible attribute.

        self.model = OutputMLP(**checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict | str | Path,
        device: str | torch.device = "cpu",
    ) -> "CorrelationFunctionEmulator":
        if not isinstance(checkpoint, dict):
            checkpoint = load_checkpoint(checkpoint, device=device)
        return cls(checkpoint=checkpoint, device=device)

    def predict(
        self,
        params: np.ndarray,
        *,
        return_model_output: bool = False,
        return_coefficients: bool | None = None,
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
            model_output = self.model(x).cpu().numpy()

        y_std = model_output if self.pca is None else self.pca.inverse_transform(model_output)
        y_trans = self.y_scaler.inverse_transform(y_std)
        y_scaled = self.y_transform.inverse_transform(y_trans)
        y_flat = self.radial_rescaling.inverse_transform(y_scaled)
        prediction = y_flat.reshape((params.shape[0],) + self.output_shape)

        if return_coefficients is not None:
            return_model_output = return_coefficients
        if return_model_output:
            return prediction, model_output
        return prediction

    def __call__(
        self,
        params: np.ndarray,
        *,
        return_model_output: bool = False,
        return_coefficients: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        return self.predict(
            params,
            return_model_output=return_model_output,
            return_coefficients=return_coefficients,
        )


# Backward-compatible short name.
CorrfuncEmulator = CorrelationFunctionEmulator


def load_emulator(
    checkpoint: dict | str | Path,
    device: str | torch.device = "cpu",
) -> CorrelationFunctionEmulator:
    """Load a checkpoint once and return a reusable callable emulator."""
    return CorrelationFunctionEmulator.from_checkpoint(checkpoint, device=device)


def predict_emulator(
    checkpoint: dict | str | Path,
    params: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    return_model_output: bool = False,
    return_coefficients: bool | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Convenience one-shot prediction. For repeated calls, use load_emulator."""
    emulator = load_emulator(checkpoint, device=device)
    return emulator(
        params,
        return_model_output=return_model_output,
        return_coefficients=return_coefficients,
    )
