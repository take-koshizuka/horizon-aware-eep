"""Causal RF window features (heep.baselines.features).

The regression tests import the original implementation from the research
repository (``HEEP_ORIGINAL_REPO``, default ``$HEEP_ORIGINAL_REPO``)
and are skipped when it is not available.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from heep.baselines.features import (
    N_FEATURES,
    PAPER_PHYSICAL_SIGNALS,
    causal_features,
    feature_names,
    paper_signal_indices,
)

ORIGINAL = Path(os.environ.get("HEEP_ORIGINAL_REPO", "/nonexistent"))


def original_causal_features():
    if not (ORIGINAL / "src/disruption_detect/statistical_baselines.py").is_file():
        pytest.skip("original research repository not available")
    path = str(ORIGINAL / "src")
    if path not in sys.path:
        sys.path.insert(0, path)
    from disruption_detect.statistical_baselines import causal_features as original

    return original


@pytest.mark.parametrize("length", [1, 2, 5, 10, 11, 12, 50, 51, 52, 333])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_features_match_original_exactly(length, dtype):
    original = original_causal_features()
    rng = np.random.default_rng(length)
    values = (np.cumsum(rng.normal(size=(length, 9)), axis=0) * rng.uniform(0.01, 100, size=9)).astype(dtype)
    expected = original(values, "rf")
    actual = causal_features(values)
    assert actual.dtype == np.float32 and actual.shape == (length, N_FEATURES)
    np.testing.assert_array_equal(actual, expected)


def test_windows_are_causal_and_slopes_have_seconds_units():
    # Port of tests/test_paper_statistical_baselines.py of the original repository.
    x = np.arange(60)[:, None] * 0.005 * np.arange(1, 10)[None, :]
    features = causal_features(x)
    assert features.shape == (60, 63)
    np.testing.assert_allclose(features[30, 27:36], np.arange(1, 10), rtol=1e-5)  # 50 ms slope
    np.testing.assert_allclose(features[30, 54:63], np.arange(1, 10), rtol=1e-5)  # 250 ms slope
    changed = x.copy()
    changed[31:] = 10000
    np.testing.assert_array_equal(features[:31], causal_features(changed)[:31])
    np.testing.assert_array_equal(causal_features(x[:31]), features[:31])


def test_window_lengths_mean_and_std():
    x = np.tile(np.arange(100, dtype=float)[:, None], (1, 9))
    features = causal_features(x)
    t = 80
    np.testing.assert_allclose(features[t, 9:18], np.mean(x[t - 10:t + 1, 0]))  # 11 samples
    np.testing.assert_allclose(features[t, 18:27], np.std(x[t - 10:t + 1, 0]), rtol=1e-6)
    np.testing.assert_allclose(features[t, 36:45], np.mean(x[t - 50:t + 1, 0]))  # 51 samples
    np.testing.assert_allclose(features[t, 45:54], np.std(x[t - 50:t + 1, 0]), rtol=1e-6)
    np.testing.assert_array_equal(features[0, 27:36], 0)  # single-sample slope is zero


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        causal_features(np.zeros((10, 8)))
    bad = np.zeros((10, 9))
    bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        causal_features(bad)


def test_signal_selection_by_name():
    extras = ["n1rms_normalized", "radiated_fraction", "zcur"]
    names = extras + list(reversed(PAPER_PHYSICAL_SIGNALS))
    indices = paper_signal_indices(names)
    assert [names[i] for i in indices] == PAPER_PHYSICAL_SIGNALS
    assert paper_signal_indices(PAPER_PHYSICAL_SIGNALS + extras) == list(range(9))
    with pytest.raises(ValueError, match="nine physical signals"):
        paper_signal_indices(names[:-1])
    with pytest.raises(ValueError, match="nine physical signals"):
        paper_signal_indices(names + ["li"])


def test_feature_names():
    names = feature_names()
    assert len(names) == N_FEATURES == len(set(names))
    assert names[:9] == PAPER_PHYSICAL_SIGNALS
    assert names[9] == "beta_p_mean_50ms" and names[-1] == "v_loop_slope_250ms"
