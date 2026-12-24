"""DRAT client policy. Use a fixed column order throughout.

Fit on source images only. On new images the only byte counts observed
before choosing are the original file size and a single Q50 probe.
"""

import numpy as np


def _positive(x, name, ndim=1):
    a = np.asarray(x, dtype=float)
    if a.ndim != ndim or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must be nonempty, positive, finite and {ndim}D")
    return a


def _features(probe, pixels):
    return np.log(np.column_stack((_positive(probe, "probe"),
                                   _positive(pixels, "pixels"))))


def fit_cost(probe, pixels, sizes, *, clean_idx=None, probe_idx=None, seed=0):
    """Fit log-byte ridge and calibrate multiplicative errors on held-out rows.

    Each source image contributes one row of K encoded sizes, plus a Q50
    byte count and original pixel count. Mark exact columns if available.
    Returned parameters can be serialized directly with json.dumps.
    """
    x = _features(probe, pixels)
    y = np.log(_positive(sizes, "sizes", 2))
    n, k = y.shape
    if n < 2 or len(x) != n:
        raise ValueError("need at least two aligned source images")
    exact = [i for i in (clean_idx, probe_idx) if i is not None]
    if len(set(exact)) != len(exact) or any(
        not isinstance(i, (int, np.integer)) or not 0 <= i < k for i in exact
    ):
        raise ValueError("exact columns must be distinct valid indices")
    if probe_idx is not None and not np.array_equal(np.asarray(sizes)[:, probe_idx], probe):
        raise ValueError("probe_idx must refer to the actual Q50 encoding")

    order = np.random.default_rng(seed).permutation(n)
    cut = max(1, n // 5)
    cal, train = order[:cut], order[cut:]
    center = x[train].mean(axis=0)
    intercept = y[train].mean(axis=0)
    z = x - center
    w = np.linalg.solve(z[train].T @ z[train] + 1e-3 * np.eye(2),
                        z[train].T @ (y[train] - intercept))
    errors = y[cal] - (intercept + z[cal] @ w)
    # 32 equal-mass bins represented by their central quantiles.
    factors = np.exp(np.quantile(errors, (np.arange(32) + .5) / 32, axis=0))
    factors[:, exact] = 1.
    return dict(center=center.tolist(), intercept=intercept.tolist(),
                weights=w.tolist(), factors=factors.T.tolist(),
                clean_idx=None if clean_idx is None else int(clean_idx),
                probe_idx=None if probe_idx is None else int(probe_idx),
                seed=int(seed), n_fit=len(train), n_cal=len(cal))


def predict_cost(model, probe, pixels, *, clean_bytes=None):
    """Predict [N,K] sizes in bytes, substituting available exact columns."""
    x = _features(probe, pixels)
    sizes = np.exp((x - model["center"]) @ model["weights"] + model["intercept"])
    if model["clean_idx"] is not None:
        clean = _positive(clean_bytes, "clean_bytes")
        if len(clean) != len(x):
            raise ValueError("unaligned original byte counts")
        sizes[:, model["clean_idx"]] = clean
    if model["probe_idx"] is not None:
        sizes[:, model["probe_idx"]] = probe
    return sizes


def clean_only(n, clean_idx):
    """Select original files directly without paying for a probe."""
    return np.full(n, clean_idx, dtype=np.intp)


def choose(model, predicted, accuracy, fixed_ms, bw_mbps, deadline_ms):
    """Return one candidate index per image, without observing target labels.

    Score = source validation accuracy times estimated on-time probability.
    This factorization is an approximation. Include decision, probe, final
    encoding (if needed), network overhead and compute in fixed_ms, shaped
    as a scalar, [K], [N,1], or [N,K]. Bandwidth uses decimal Mbps.
    Ties (including all-zero scores) favor the fastest point estimate.
    """
    sizes = _positive(predicted, "predicted", 2)
    n, k = sizes.shape
    acc = np.asarray(accuracy, dtype=float)
    if acc.shape != (k,) or not np.all((acc >= 0) & (acc <= 1)):
        raise ValueError("accuracy must be K probabilities")
    fixed = np.broadcast_to(np.asarray(fixed_ms, dtype=float), sizes.shape)
    if not np.all(np.isfinite(fixed) & (fixed >= 0)):
        raise ValueError("invalid fixed costs")
    bw = float(_positive(bw_mbps, "bw_mbps", 0))
    deadline = float(_positive(deadline_ms, "deadline_ms", 0))
    factors = _positive(model["factors"], "factors", 2)
    if len(factors) != k:
        raise ValueError("candidate count differs from calibration")
    upload = sizes / (125. * bw)
    score = np.empty((n, k))
    for j, quantiles in enumerate(factors):
        if j in (model["probe_idx"], model["clean_idx"]):
            probability = fixed[:, j] + upload[:, j] <= deadline
        else:
            limit = (deadline - fixed[:, j]) / upload[:, j]
            probability = np.searchsorted(quantiles, limit, side="right") / len(quantiles)
        score[:, j] = acc[j] * probability
    best = score == score.max(axis=1, keepdims=True)
    return np.where(best, fixed + upload, np.inf).argmin(axis=1)
