"""Tiny synthetic ``records`` for tests and smoke runs (not used by experiments).

Records follow the ``records.pkl`` format of :mod:`heep.data.prepare`: keys
``0..N-1``, 200 Hz grids, ``time_until_disrupt = event - time`` for disruptive
shots (reaching 0 at the last frame) and ``+inf`` otherwise.  Disruptive
shots carry a precursor in channel 0 during their last ``precursor_s``
seconds so that a model can learn something.
"""

from __future__ import annotations

import numpy as np


def make_synthetic_records(n_shots=30, n_channels=4, *, machine="d3d", min_len=40, max_len=300,
                           disruptive_fraction=0.4, sample_rate_hz=200.0, precursor_s=0.08,
                           seed=0) -> dict:
    rng = np.random.default_rng(seed)
    dt = 1.0 / float(sample_rate_hz)
    names = [f"signal_{index}" for index in range(n_channels)]
    labels = np.zeros(n_shots, dtype=int)
    labels[: max(2, int(round(disruptive_fraction * n_shots)))] = 1
    rng.shuffle(labels)
    records = {}
    for index in range(n_shots):
        length = int(rng.integers(min_len, max_len + 1))
        start = float(rng.uniform(0.0, 0.5))
        time = (start + np.arange(length) * dt).astype(np.float32)
        data = rng.normal(size=(length, n_channels)).astype(np.float32)
        data += rng.normal(scale=3.0, size=(1, n_channels)).astype(np.float32)
        label = int(labels[index])
        if label:
            event = float(time[-1])
            ttd = np.maximum(event - time.astype(float), 0.0).astype(np.float32)
            data[:, 0] += (3.0 * (ttd <= precursor_s)).astype(np.float32)
        else:
            ttd = np.full(length, np.inf, dtype=np.float32)
        records[index] = {
            "machine": machine,
            "shot_id": 100000 + index,
            "label": label,
            "data": data,
            "time": time,
            "time_until_disrupt": ttd,
            "signal_names": list(names),
            "sample_rate_hz": float(sample_rate_hz),
        }
    return records
