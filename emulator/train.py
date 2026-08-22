from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from .data import (
    PCATransform,
    RadialRescaling,
    Standardizer,
    TargetTransform,
    create_correlation_dataset,
    train_val_split,
)
from .model import OutputMLP


@dataclass
class EmulatorConfig:
    """Training configuration for a robust direct-output emulator.

    The defaults avoid PCA: finite numerical divergences in one training
    correlation function can otherwise rotate the shared PCA basis and affect
    every reconstruction.
    """

    profile: str = "robust"
    representation: str = "direct"
    pca: int | float = 0.999
    loss: str = "huber"
    huber_delta: float = 1.0
    npow: float = 0.0
    epochs: int = 2000
    batch_size: int = 64
    hidden: tuple[int, ...] = (128, 128, 128)
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    validation_fraction: float = 0.2
    patience: int = 200
    seed: int = 1234
    bad_value_limit: float | None = 1.0e10
    device: str | torch.device = "auto"


def _profile_preprocessing(profile: str) -> tuple[str, str, bool]:
    if profile == "robust":
        return "asinh", "feature", True
    if profile == "dynamic_range":
        return "asinh", "global", False
    if profile == "standard":
        return "identity", "feature", False
    raise ValueError("profile must be 'robust', 'dynamic_range', or 'standard'.")


def _validate_training_choices(config: EmulatorConfig) -> None:
    if config.representation not in {"direct", "pca"}:
        raise ValueError("representation must be 'direct' or 'pca'.")
    if config.loss not in {"mse", "huber"}:
        raise ValueError("loss must be 'mse' or 'huber'.")
    if config.huber_delta <= 0:
        raise ValueError("huber_delta must be positive.")
    if not np.isfinite(config.npow):
        raise ValueError("npow must be finite.")


def _as_hidden_tuple(hidden: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    widths = tuple(int(width) for width in hidden)
    if not widths or any(width <= 0 for width in widths):
        raise ValueError("hidden must contain positive layer widths.")
    return widths


def _resolve_scale_grid(
    s: np.ndarray | None,
    legacy_r: np.ndarray | None,
) -> np.ndarray | None:
    if s is None:
        return legacy_r
    if legacy_r is not None and not np.array_equal(s, legacy_r):
        raise ValueError("Supply only `s`, or provide identical `s` and legacy `r` grids.")
    return s


def _pca_choice(pca: int | float) -> tuple[int | None, float | None]:
    if isinstance(pca, int):
        if pca <= 0:
            raise ValueError("Integer pca values must be positive.")
        return pca, None
    if isinstance(pca, float):
        if not 0.0 < pca <= 1.0:
            raise ValueError("Float pca values must be in (0, 1].")
        return None, pca
    raise TypeError("pca must be an int number of modes or a float variance target.")


def relative_rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2)
    denom = torch.sqrt(torch.mean(target**2)).clamp_min(1.0e-12)
    return torch.sqrt(mse) / denom


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def save_checkpoint(checkpoint: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def train_emulator(
    params: np.ndarray,
    corr: np.ndarray,
    s: np.ndarray | None = None,
    *,
    r: np.ndarray | None = None,
    config: EmulatorConfig | None = None,
    out_dir: str | Path | None = None,
    progress: bool = True,
) -> dict:
    """Train an emulator from in-memory arrays and return model/checkpoint objects.

    Parameters
    ----------
    params:
        Cosmological parameters with shape ``(n_samples, n_params)``.
    corr:
        Correlation functions with shape ``(n_samples, n_channels, n_s)`` or
        ``(n_samples, n_outputs)``.
    s:
        Optional separation grid. Required when ``config.npow != 0``.
    r:
        Deprecated alias for ``s`` retained for compatibility.
    config:
        Compact emulator configuration. The default uses direct prediction,
        asinh target compression, median/MAD feature scaling, and Huber loss.
        These choices limit the influence of large-but-finite divergent labels.
    out_dir:
        Optional directory. When set, writes ``checkpoint.pt``, ``history.json``,
        and ``summary.json``.
    """
    config = config or EmulatorConfig()
    _validate_training_choices(config)
    target_transform, output_standardization, robust_output_scaling = _profile_preprocessing(
        config.profile
    )
    pca_components, pca_variance = (None, None)
    if config.representation == "pca":
        pca_components, pca_variance = _pca_choice(config.pca)

    hidden = _as_hidden_tuple(config.hidden)
    device = resolve_device(config.device)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    scale_grid = _resolve_scale_grid(s, r)
    dataset = create_correlation_dataset(
        params=params,
        corr=corr,
        s=scale_grid,
        bad_value_limit=config.bad_value_limit,
    )
    train_idx, val_idx = train_val_split(
        len(dataset.params),
        config.validation_fraction,
        config.seed,
    )

    x_scaler = Standardizer.fit(dataset.params[train_idx])
    radial_rescaling = RadialRescaling.fit(dataset.s, dataset.output_shape, config.npow)
    y_train_scaled = radial_rescaling.transform(dataset.corr_flat[train_idx])
    y_val_scaled = radial_rescaling.transform(dataset.corr_flat[val_idx])
    y_transform = TargetTransform.fit(y_train_scaled, kind=target_transform)
    y_train_trans = y_transform.transform(y_train_scaled)
    y_val_trans = y_transform.transform(y_val_scaled)
    y_scaler = Standardizer.fit(
        y_train_trans,
        mode=output_standardization,
        robust=robust_output_scaling,
    )

    x_train = x_scaler.transform(dataset.params[train_idx])
    x_val = x_scaler.transform(dataset.params[val_idx])
    y_train_std = y_scaler.transform(y_train_trans)
    y_val_std = y_scaler.transform(y_val_trans)

    pca = None
    train_targets = y_train_std
    val_targets = y_val_std
    if config.representation == "pca":
        pca = PCATransform.fit(
            y_train_std,
            n_components=pca_components,
            variance=pca_variance,
        )
        train_targets = pca.transform(y_train_std)
        val_targets = pca.transform(y_val_std)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(train_targets)),
        batch_size=config.batch_size,
        shuffle=True,
    )

    x_val_t = torch.from_numpy(x_val).to(device)
    target_val_t = torch.from_numpy(val_targets).to(device)
    y_val_t = torch.from_numpy(y_val_std).to(device)
    pca_components_t = None if pca is None else torch.from_numpy(pca.components).to(device)
    pca_mean_t = None if pca is None else torch.from_numpy(pca.mean).to(device)

    model = OutputMLP(
        n_params=dataset.params.shape[1],
        n_outputs=train_targets.shape[1],
        hidden=hidden,
        dropout=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_fn: torch.nn.Module
    if config.loss == "huber":
        loss_fn = torch.nn.HuberLoss(delta=config.huber_delta)
    else:
        loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    history: list[dict[str, float]] = []
    best_checkpoint: dict | None = None

    iterator = trange(1, config.epochs + 1, desc="training", disable=not progress)
    for epoch in iterator:
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, target_batch in train_loader:
            xb = xb.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, target_batch)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)
            train_count += len(xb)

        model.eval()
        with torch.no_grad():
            network_pred = model(x_val_t)
            val_objective = loss_fn(network_pred, target_val_t).item()
            if pca is None:
                y_pred_std = network_pred
            else:
                assert pca_components_t is not None and pca_mean_t is not None
                y_pred_std = network_pred @ pca_components_t + pca_mean_t
            val_rel_rmse = relative_rmse(y_pred_std, y_val_t).item()

        train_loss = train_loss_sum / max(train_count, 1)
        history.append(
            {
                "epoch": float(epoch),
                "train_objective": float(train_loss),
                "val_objective": float(val_objective),
                "val_std_relative_rmse": float(val_rel_rmse),
            }
        )

        # A robust validation objective prevents a divergent validation label
        # from controlling early stopping. MSE retains the historical behavior.
        selection_metric = val_objective if config.loss == "huber" else val_rel_rmse
        if selection_metric < best_val:
            best_val = selection_metric
            best_epoch = epoch
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": {
                    "n_params": dataset.params.shape[1],
                    "n_outputs": train_targets.shape[1],
                    "hidden": hidden,
                    "dropout": 0.0,
                },
                "x_scaler": x_scaler.state_dict(),
                "y_scaler": y_scaler.state_dict(),
                "y_transform": y_transform.state_dict(),
                "radial_rescaling": radial_rescaling.state_dict(),
                "representation": config.representation,
                "pca": None if pca is None else pca.state_dict(),
                "output_shape": dataset.output_shape,
                "s": dataset.s,
                "train_config": {
                    **asdict(config),
                    "device": str(device),
                    "pca_components": pca_components,
                    "pca_variance": pca_variance,
                    "target_transform": target_transform,
                    "output_standardization": output_standardization,
                    "robust_output_scaling": robust_output_scaling,
                },
                "data_filter": {
                    "n_original": dataset.n_original,
                    "n_removed": dataset.n_removed,
                    "bad_value_limit": config.bad_value_limit,
                },
                "best_epoch": best_epoch,
                "best_val_selection_metric": best_val,
                "best_val_std_relative_rmse": val_rel_rmse,
                "best_val_objective": val_objective,
            }
            best_checkpoint = checkpoint

        if epoch - best_epoch >= config.patience:
            break

    if best_checkpoint is None:
        raise RuntimeError("Training finished without creating a checkpoint.")

    summary = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_original": int(dataset.n_original or len(dataset.params)),
        "n_removed_bad": int(dataset.n_removed),
        "n_used": int(len(dataset.params)),
        "n_params": int(dataset.params.shape[1]),
        "output_shape": dataset.output_shape,
        "n_outputs_flat": int(dataset.corr_flat.shape[1]),
        "representation": config.representation,
        "network_output_size": int(train_targets.shape[1]),
        "n_pca_components": 0 if pca is None else int(pca.components.shape[0]),
        "pca_variance_retained": None
        if pca is None
        else float(pca.explained_variance_ratio.sum()),
        "best_epoch": int(best_epoch),
        "best_val_selection_metric": float(best_val),
        "best_val_std_relative_rmse": float(best_checkpoint["best_val_std_relative_rmse"]),
        "best_val_objective": float(best_checkpoint["best_val_objective"]),
        "target_transform": target_transform,
        "target_transform_scale": None
        if y_transform.scale is None
        else np.asarray(y_transform.scale).tolist(),
        "output_standardization": output_standardization,
        "robust_output_scaling": robust_output_scaling,
        "loss": config.loss,
        "npow": config.npow,
        "profile": config.profile,
        "device": str(device),
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_checkpoint(best_checkpoint, out_path / "checkpoint.pt")
        with (out_path / "history.json").open("w", encoding="utf-8") as fp:
            json.dump(history, fp, indent=2)
        with (out_path / "summary.json").open("w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2)

    model.load_state_dict(best_checkpoint["model_state"])
    model.eval()
    return {
        "model": model,
        "checkpoint": best_checkpoint,
        "history": history,
        "summary": summary,
    }
