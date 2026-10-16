"""Causal window features of the nine common signals for the random-forest baseline.

Ported from ``src/disruption_detect/statistical_baselines.py`` (``causal_features``,
``method='rf'``) and ``scripts/paper_revision/train_random_forest_baseline.py``
(``paper_signal_indices``) of the research repository. Only the RF protocol is kept:
the linear-CPH variant (a single 50 ms window) is not used in the paper.

For every landmark ``t`` on the common 5 ms grid the feature vector is the current
value of each signal followed by, for each of the two windows (50 ms, 250 ms), the
mean, standard deviation and least-squares slope (per second) over the inclusive
causal window ``[t - window, t]``, i.e. the last ``round(window / 5 ms) + 1`` samples
(fewer at the start of a shot). That gives 9 + 2 * 3 * 9 = 63 features.
"""
from __future__ import annotations

import numpy as np

STEP_SECONDS = 0.005
WINDOWS_SECONDS = (0.05, 0.25)

# Order matters: it fixes the feature column order (scripts/prepare_fusion_data.py).
PAPER_PHYSICAL_SIGNALS = [
    "beta_p",
    "li",
    "q95",
    "n_equal_1_normalized",
    "Greenwald_fraction",
    "lower_gap",
    "kappa",
    "ip_error_normalized",
    "v_loop",
]
N_SIGNALS = len(PAPER_PHYSICAL_SIGNALS)
N_FEATURES = N_SIGNALS * (1 + 3 * len(WINDOWS_SECONDS))  # 63


def paper_signal_indices(signal_names):
    """Column indices of the nine common physical signals, in paper order."""
    names = list(signal_names)
    if len(names) != len(set(names)) or not set(PAPER_PHYSICAL_SIGNALS).issubset(names):
        raise ValueError("RF baseline requires the prepared nine physical signals")
    return [names.index(name) for name in PAPER_PHYSICAL_SIGNALS]


def feature_names(signal_names=PAPER_PHYSICAL_SIGNALS):
    """Names of the 63 feature columns returned by :func:`causal_features`."""
    names = list(signal_names)
    for window in WINDOWS_SECONDS:
        tag = f"{round(window * 1000)}ms"
        for stat in ("mean", "std", "slope"):
            names += [f"{name}_{stat}_{tag}" for name in signal_names]
    return names


def causal_features(values):
    """Return float32 features ``[T, 63]`` for float inputs ``[T, 9]`` on the 5 ms grid.

    Running sums make every statistic O(T). Standard deviation is the population
    value (``ddof=0``); the slope is the ordinary least-squares slope against
    sample index, divided by the 5 ms step to obtain units per second, and zero for
    windows with a single sample.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_SIGNALS or not np.isfinite(values).all():
        raise ValueError("RF features require finite [time, 9 signal] inputs")
    n = len(values)
    stop = np.arange(1, n + 1)
    zeros = np.zeros((1, N_SIGNALS))
    cumulative = np.vstack([zeros, np.cumsum(values, axis=0)])
    squares = np.vstack([zeros, np.cumsum(values ** 2, axis=0)])
    weighted = np.vstack([zeros, np.cumsum(values * np.arange(n)[:, None], axis=0)])
    parts = [values]
    # Inclusive windows contain the landmark and all grid points t-window..t.
    for duration in WINDOWS_SECONDS:
        start = np.maximum(0, stop - (round(duration / STEP_SECONDS) + 1))
        count = (stop - start)[:, None]
        total = cumulative[stop] - cumulative[start]
        mean = total / count
        variance = np.maximum(0, (squares[stop] - squares[start]) / count - mean ** 2)
        center = ((start + stop - 1) / 2)[:, None]
        covariance = weighted[stop] - weighted[start] - center * total
        denominator = count * (count ** 2 - 1) / 12 * STEP_SECONDS
        slope = np.divide(covariance, denominator, out=np.zeros_like(covariance),
                          where=denominator > 0)
        parts.extend([mean, np.sqrt(variance), slope])
    return np.concatenate(parts, axis=1).astype(np.float32)
