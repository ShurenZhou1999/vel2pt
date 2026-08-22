from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from .data import PCATransform, Standardizer, create_corrfunc_dataset, train_val_split
from .model import CoefficientMLP


def _as_hidden_tuple(hidden: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    return tuple(int(width) for width in hidden)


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
    r: np.ndarray | None = None,
    *,
    pca_components: int | None = None,
    pca_variance: float | None = 0.999,
    hidden: tuple[int, ...] | list[int] = (128, 128, 128),
    dropout: float = 0.0,
    epochs: int = 2000,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-5,
    val_fraction: float = 0.2,
    seed: int = 1234,
    patience: int = 200,
    device: str | torch.device = "auto",
    out_dir: str | Path | None = None,
    progress: bool = True,
    bad_value_threshold: float | None = 1.0e10,
    filter_bad: bool = True,
) -> dict:
    """Train an emulator from in-memory arrays and return model/checkpoint objects.

    Parameters
    ----------
    params:
        Cosmological parameters with shape ``(n_samples, n_params)``.
    corr:
        Training outputs with shape ``(n_samples, n_corrfunc, n_r)`` or
        ``(n_samples, n_outputs)``.
    r:
        Optional scale grid. Stored in the checkpoint for later use.
    bad_value_threshold:
        Samples containing non-finite values or absolute values above this
        threshold are removed before scaling and PCA. Set to ``None`` to only
        filter non-finite values.
    filter_bad:
        If ``True``, remove bad samples. If ``False``, raise an error when bad
        samples are present.
    out_dir:
        Optional directory. When set, writes ``checkpoint.pt``, ``history.json``,
        and ``summary.json``.
    """
    if pca_components is None and pca_variance is None:
        pca_variance = 0.999

    hidden = _as_hidden_tuple(hidden)
    device = resolve_device(device)

    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = create_corrfunc_dataset(
        params=params,
        corr=corr,
        r=r,
        bad_value_threshold=bad_value_threshold,
        filter_bad=filter_bad,
    )
    train_idx, val_idx = train_val_split(len(dataset.params), val_fraction, seed)

    x_scaler = Standardizer.fit(dataset.params[train_idx])
    y_scaler = Standardizer.fit(dataset.corr_flat[train_idx])

    x_train = x_scaler.transform(dataset.params[train_idx])
    x_val = x_scaler.transform(dataset.params[val_idx])
    y_train_std = y_scaler.transform(dataset.corr_flat[train_idx])
    y_val_std = y_scaler.transform(dataset.corr_flat[val_idx])

    pca = PCATransform.fit(
        y_train_std,
        n_components=pca_components,
        variance=pca_variance,
    )
    c_train = pca.transform(y_train_std)
    c_val = pca.transform(y_val_std)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(c_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    x_val_t = torch.from_numpy(x_val).to(device)
    c_val_t = torch.from_numpy(c_val).to(device)
    y_val_t = torch.from_numpy(y_val_std).to(device)
    pca_components_t = torch.from_numpy(pca.components).to(device)
    pca_mean_t = torch.from_numpy(pca.mean).to(device)

    model = CoefficientMLP(
        n_params=dataset.params.shape[1],
        n_coeffs=pca.components.shape[0],
        hidden=hidden,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    history: list[dict[str, float]] = []
    best_checkpoint: dict | None = None

    iterator = trange(1, epochs + 1, desc="training", disable=not progress)
    for epoch in iterator:
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, cb in train_loader:
            xb = xb.to(device)
            cb = cb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, cb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)
            train_count += len(xb)

        model.eval()
        with torch.no_grad():
            c_pred = model(x_val_t)
            val_coeff_mse = loss_fn(c_pred, c_val_t).item()
            y_pred_std = c_pred @ pca_components_t + pca_mean_t
            val_rel_rmse = relative_rmse(y_pred_std, y_val_t).item()

        train_loss = train_loss_sum / max(train_count, 1)
        history.append(
            {
                "epoch": float(epoch),
                "train_coeff_mse": float(train_loss),
                "val_coeff_mse": float(val_coeff_mse),
                "val_std_relative_rmse": float(val_rel_rmse),
            }
        )

        if val_rel_rmse < best_val:
            best_val = val_rel_rmse
            best_epoch = epoch
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": {
                    "n_params": dataset.params.shape[1],
                    "n_coeffs": pca.components.shape[0],
                    "hidden": hidden,
                    "dropout": dropout,
                },
                "x_scaler": x_scaler.state_dict(),
                "y_scaler": y_scaler.state_dict(),
                "pca": pca.state_dict(),
                "output_shape": dataset.output_shape,
                "r": dataset.r,
                "train_config": {
                    "pca_components": pca_components,
                    "pca_variance": pca_variance,
                    "hidden": hidden,
                    "dropout": dropout,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "val_fraction": val_fraction,
                    "seed": seed,
                    "patience": patience,
                    "device": str(device),
                    "bad_value_threshold": bad_value_threshold,
                    "filter_bad": filter_bad,
                },
                "data_filter": {
                    "n_original": dataset.n_original,
                    "n_removed": dataset.n_removed,
                    "bad_value_threshold": bad_value_threshold,
                    "filter_bad": filter_bad,
                },
                "best_epoch": best_epoch,
                "best_val_std_relative_rmse": best_val,
            }
            best_checkpoint = checkpoint

        if epoch - best_epoch >= patience:
            break

    summary = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_original": int(dataset.n_original or len(dataset.params)),
        "n_removed_bad": int(dataset.n_removed),
        "n_used": int(len(dataset.params)),
        "n_params": int(dataset.params.shape[1]),
        "output_shape": dataset.output_shape,
        "n_outputs_flat": int(dataset.corr_flat.shape[1]),
        "n_pca_components": int(pca.components.shape[0]),
        "pca_variance_retained": float(pca.explained_variance_ratio.sum()),
        "best_epoch": int(best_epoch),
        "best_val_std_relative_rmse": float(best_val),
        "device": str(device),
    }

    if best_checkpoint is None:
        raise RuntimeError("Training finished without creating a checkpoint.")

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
