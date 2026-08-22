from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    mode: str = "feature"
    robust: bool = False

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        eps: float = 1.0e-12,
        mode: str = "feature",
        robust: bool = False,
    ) -> "Standardizer":
        axis = 0 if mode == "feature" else None
        if mode not in {"feature", "global"}:
            raise ValueError("mode must be 'feature' or 'global'.")

        if robust:
            mean = np.median(x, axis=axis, keepdims=True)
            # 1.4826 * MAD estimates the standard deviation for Gaussian data,
            # while remaining stable when a minority of labels have diverged.
            scale = 1.4826 * np.median(np.abs(x - mean), axis=axis, keepdims=True)
        else:
            mean = np.mean(x, axis=axis, keepdims=True)
            scale = np.std(x, axis=axis, keepdims=True)

        # Constant features should remain unchanged rather than being amplified.
        scale = np.where(scale < eps, 1.0, scale)
        return cls(
            mean=np.asarray(mean, dtype=np.float32),
            scale=np.asarray(scale, dtype=np.float32),
            mode=mode,
            robust=robust,
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return (x * self.scale + self.mean).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "mean": self.mean,
            "scale": self.scale,
            "mode": self.mode,
            "robust": self.robust,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "Standardizer":
        return cls(
            mean=state["mean"],
            scale=state["scale"],
            mode=state.get("mode", "feature"),
            robust=bool(state.get("robust", False)),
        )


@dataclass
class TargetTransform:
    kind: str = "identity"
    scale: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        kind: str = "identity",
        scale: float | np.ndarray | None = None,
        eps: float = 1.0e-30,
    ) -> "TargetTransform":
        if kind not in {"identity", "asinh", "signed_log1p"}:
            raise ValueError("kind must be 'identity', 'asinh', or 'signed_log1p'.")
        if kind == "identity":
            return cls(kind=kind, scale=None)

        if scale is None:
            nonzero = np.abs(y[np.abs(y) > eps])
            fitted_scale = np.percentile(nonzero, 5.0) if nonzero.size else 1.0
            fitted_scale = max(float(fitted_scale), eps)
            scale_arr = np.asarray([[fitted_scale]], dtype=np.float32)
        else:
            scale_arr = np.asarray(scale, dtype=np.float32)
            if scale_arr.ndim == 0:
                scale_arr = scale_arr.reshape(1, 1)
            if np.any(scale_arr <= 0):
                raise ValueError("target transform scale must be positive.")

        return cls(kind=kind, scale=scale_arr.astype(np.float32))

    def transform(self, y: np.ndarray) -> np.ndarray:
        if self.kind == "identity":
            return y.astype(np.float32)
        if self.scale is None:
            raise ValueError("Non-identity target transform requires a scale.")
        z = y / self.scale
        if self.kind == "asinh":
            return np.arcsinh(z).astype(np.float32)
        if self.kind == "signed_log1p":
            return (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32)
        raise ValueError(f"Unknown target transform: {self.kind}.")

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        if self.kind == "identity":
            return z.astype(np.float32)
        if self.scale is None:
            raise ValueError("Non-identity target transform requires a scale.")
        if self.kind == "asinh":
            return (self.scale * np.sinh(z)).astype(np.float32)
        if self.kind == "signed_log1p":
            return (self.scale * np.sign(z) * np.expm1(np.abs(z))).astype(np.float32)
        raise ValueError(f"Unknown target transform: {self.kind}.")

    def state_dict(self) -> dict[str, np.ndarray | str | None]:
        return {"kind": self.kind, "scale": self.scale}

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray | str | None]) -> "TargetTransform":
        return cls(kind=str(state.get("kind", "identity")), scale=state.get("scale"))


@dataclass
class RadialRescaling:
    """Reversible ``xi(s) <-> s**npow xi(s)`` target preconditioning."""

    npow: float = 0.0
    factor: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        s: np.ndarray | None,
        output_shape: tuple[int, ...],
        npow: float = 0.0,
    ) -> "RadialRescaling":
        npow = float(npow)
        if not np.isfinite(npow):
            raise ValueError("npow must be finite.")
        if npow == 0.0:
            return cls()
        if s is None:
            raise ValueError("A separation grid `s` is required when npow is nonzero.")

        s = np.asarray(s, dtype=np.float64)
        if s.ndim != 1 or s.size != output_shape[-1]:
            raise ValueError(
                "`s` must be one-dimensional and match the last correlation-function "
                f"dimension ({output_shape[-1]}), got {s.shape}."
            )
        if not np.isfinite(s).all() or np.any(s <= 0.0):
            raise ValueError("`s` must contain finite, strictly positive separations.")

        radial_factor = np.power(s, npow)
        factor = np.broadcast_to(radial_factor, output_shape).reshape(1, -1)
        if not np.isfinite(factor).all() or np.any(factor == 0.0):
            raise ValueError("s**npow is not finite and nonzero on the supplied grid.")
        return cls(npow=npow, factor=factor.astype(np.float32))

    def transform(self, xi: np.ndarray) -> np.ndarray:
        if self.factor is None:
            return xi.astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = xi * self.factor
        if not np.isfinite(scaled).all():
            raise ValueError("s**npow causes non-finite rescaled correlation values.")
        return scaled.astype(np.float32)

    def inverse_transform(self, scaled_xi: np.ndarray) -> np.ndarray:
        if self.factor is None:
            return scaled_xi.astype(np.float32)
        return (scaled_xi / self.factor).astype(np.float32)

    def state_dict(self) -> dict:
        return {"npow": self.npow, "factor": self.factor}

    @classmethod
    def from_state_dict(cls, state: dict | None) -> "RadialRescaling":
        if state is None:
            return cls()
        return cls(npow=float(state.get("npow", 0.0)), factor=state.get("factor"))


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
class CorrelationDataset:
    params: np.ndarray
    corr_flat: np.ndarray
    output_shape: tuple[int, ...]
    s: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    n_original: int | None = None
    n_removed: int = 0


def create_correlation_dataset(
    params: np.ndarray,
    corr: np.ndarray,
    s: np.ndarray | None = None,
    *,
    bad_value_limit: float | None = 1.0e10,
) -> CorrelationDataset:
    """Validate and flatten an in-memory correlation-function dataset."""
    params = np.asarray(params, dtype=np.float32)
    corr = np.asarray(corr, dtype=np.float32)
    s = np.asarray(s, dtype=np.float32) if s is not None else None
    if params.ndim != 2:
        raise ValueError(f"`params` must have shape (n_samples, n_params), got {params.shape}.")
    if corr.shape[0] != params.shape[0]:
        raise ValueError("`params` and `corr` must have the same number of samples.")
    if corr.ndim < 2:
        raise ValueError(
            "`corr` must have shape (n_samples, ...) with at least one output dimension."
        )

    output_shape = tuple(corr.shape[1:])
    if s is not None:
        if s.ndim != 1 or s.size != output_shape[-1]:
            raise ValueError(
                "`s` must be one-dimensional and match the last correlation-function "
                f"dimension ({output_shape[-1]}), got {s.shape}."
            )
        if not np.isfinite(s).all():
            raise ValueError("`s` must contain only finite values.")

    n_original = int(params.shape[0])
    valid_mask = np.isfinite(params).all(axis=1)
    valid_mask &= np.isfinite(corr.reshape(corr.shape[0], -1)).all(axis=1)

    if bad_value_limit is not None:
        threshold = float(bad_value_limit)
        if threshold <= 0:
            raise ValueError("bad_value_limit must be positive or None.")
        valid_mask &= (np.abs(params) <= threshold).all(axis=1)
        valid_mask &= (np.abs(corr.reshape(corr.shape[0], -1)) <= threshold).all(axis=1)

    n_removed = int((~valid_mask).sum())
    if valid_mask.sum() == 0:
        raise ValueError("All training samples were removed by the bad-data filter.")
    params = params[valid_mask]
    corr = corr[valid_mask]

    corr_flat = corr.reshape(corr.shape[0], -1)
    return CorrelationDataset(
        params=params,
        corr_flat=corr_flat,
        output_shape=output_shape,
        s=s,
        valid_mask=valid_mask,
        n_original=n_original,
        n_removed=n_removed,
    )


# Backward-compatible names used by the initial release.
CorrfuncDataset = CorrelationDataset


def create_corrfunc_dataset(
    params: np.ndarray,
    corr: np.ndarray,
    r: np.ndarray | None = None,
    *,
    bad_value_limit: float | None = 1.0e10,
) -> CorrelationDataset:
    return create_correlation_dataset(
        params=params,
        corr=corr,
        s=r,
        bad_value_limit=bad_value_limit,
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
