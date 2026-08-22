from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1.0e-12) -> "Standardizer":
        mean = x.mean(axis=0, keepdims=True)
        scale = x.std(axis=0, keepdims=True)
        scale = np.where(scale < eps, 1.0, scale)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return (x * self.scale + self.mean).astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean, "scale": self.scale}

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "Standardizer":
        return cls(mean=state["mean"], scale=state["scale"])


@dataclass
class PCATransform:
    mean: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        n_components: int | None = None,
        variance: float | None = None,
    ) -> "PCATransform":
        if n_components is None and variance is None:
            raise ValueError("Set either n_components or variance.")
        if variance is not None and not 0.0 < variance <= 1.0:
            raise ValueError("variance must be in (0, 1].")

        mean = y.mean(axis=0, keepdims=True)
        centered = y - mean
        _, s, vh = np.linalg.svd(centered, full_matrices=False)

        explained = s**2
        ratio = explained / explained.sum()
        if variance is not None:
            n_components = int(np.searchsorted(np.cumsum(ratio), variance) + 1)

        assert n_components is not None
        n_components = min(n_components, vh.shape[0])
        return cls(
            mean=mean.astype(np.float32),
            components=vh[:n_components].astype(np.float32),
            singular_values=s[:n_components].astype(np.float32),
            explained_variance_ratio=ratio[:n_components].astype(np.float32),
        )

    def transform(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.mean) @ self.components.T).astype(np.float32)

    def inverse_transform(self, coeffs: np.ndarray) -> np.ndarray:
        return (coeffs @ self.components + self.mean).astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "mean": self.mean,
            "components": self.components,
            "singular_values": self.singular_values,
            "explained_variance_ratio": self.explained_variance_ratio,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "PCATransform":
        return cls(
            mean=state["mean"],
            components=state["components"],
            singular_values=state["singular_values"],
            explained_variance_ratio=state["explained_variance_ratio"],
        )


@dataclass
class CorrfuncDataset:
    params: np.ndarray
    corr_flat: np.ndarray
    output_shape: tuple[int, ...]
    r: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    n_original: int | None = None
    n_removed: int = 0


def create_corrfunc_dataset(
    params: np.ndarray,
    corr: np.ndarray,
    r: np.ndarray | None = None,
    *,
    bad_value_threshold: float | None = 1.0e10,
    filter_bad: bool = True,
) -> CorrfuncDataset:
    """Create an emulator dataset directly from in-memory training arrays."""
    params = np.asarray(params, dtype=np.float32)
    corr = np.asarray(corr, dtype=np.float32)
    r = np.asarray(r, dtype=np.float32) if r is not None else None
    if params.ndim != 2:
        raise ValueError(f"`params` must have shape (n_samples, n_params), got {params.shape}.")
    if corr.shape[0] != params.shape[0]:
        raise ValueError("`params` and `corr` must have the same number of samples.")
    if corr.ndim < 2:
        raise ValueError("`corr` must have shape (n_samples, ...) with at least one output dimension.")

    output_shape = tuple(corr.shape[1:])
    n_original = int(params.shape[0])
    valid_mask = np.isfinite(params).all(axis=1)
    valid_mask &= np.isfinite(corr.reshape(corr.shape[0], -1)).all(axis=1)

    if bad_value_threshold is not None:
        threshold = float(bad_value_threshold)
        if threshold <= 0:
            raise ValueError("bad_value_threshold must be positive or None.")
        valid_mask &= (np.abs(params) <= threshold).all(axis=1)
        valid_mask &= (np.abs(corr.reshape(corr.shape[0], -1)) <= threshold).all(axis=1)

    n_removed = int((~valid_mask).sum())
    if filter_bad:
        if valid_mask.sum() == 0:
            raise ValueError("All training samples were removed by the bad-data filter.")
        params = params[valid_mask]
        corr = corr[valid_mask]
    elif n_removed > 0:
        raise ValueError(
            f"Found {n_removed} bad samples. Set filter_bad=True to remove them, "
            "or bad_value_threshold=None to disable threshold filtering."
        )

    corr_flat = corr.reshape(corr.shape[0], -1)
    return CorrfuncDataset(
        params=params,
        corr_flat=corr_flat,
        output_shape=output_shape,
        r=r,
        valid_mask=valid_mask,
        n_original=n_original,
        n_removed=n_removed,
    )


def train_val_split(
    n_samples: int,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1).")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    n_val = max(1, int(round(n_samples * val_fraction)))
    return indices[n_val:], indices[:n_val]
