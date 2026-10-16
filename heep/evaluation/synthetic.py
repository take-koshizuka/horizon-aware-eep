"""Synthetic unrolled predictions for tests and smoke runs (no real data).

Shots are sampled at 200 Hz. Disruptive shots end shortly before their
disruption and their scores rise towards the end; normal shots have low noisy
scores with occasional excursions. Some scores are rounded to create ties. The
items follow the unrolled-prediction format and additionally carry ``deadline``
(the 40 ms deadline index, as stored by the research repository) and ``onset``.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

SAMPLE_PERIOD = 0.005


def make_unrolled(n_normal=40, n_disruptive=20, seed=0, min_length=30, max_length=160,
                  separation=1.0, id_offset=0) -> dict:
    """Return ``{str(shot_id): item}`` with random scores in ``[0, 1]``."""
    rng = np.random.default_rng(seed)
    output = {}
    labels = [0] * n_normal + [1] * n_disruptive
    rng.shuffle(labels)
    for index, label in enumerate(labels):
        n = int(rng.integers(min_length, max_length + 1))
        t0 = float(rng.uniform(0.0, 0.5))
        time = (t0 + SAMPLE_PERIOD * np.arange(n)).astype(np.float32).astype(float)
        noise = rng.normal(0.0, 0.08, n)
        if label:
            offset = float(rng.uniform(0.0, SAMPLE_PERIOD))
            remaining = (SAMPLE_PERIOD * (n - 1 - np.arange(n)) + offset).astype(np.float32).astype(float)
            lead = float(rng.uniform(0.0, 0.25))
            ramp = 1.0 / (1.0 + np.exp(-(lead - remaining) * 40.0 * separation))
            scores = 0.15 + 0.8 * ramp + noise
            useful = np.flatnonzero(remaining >= 0.040 - max(0.040 * 1e-6, 1e-9))
            deadline = int(useful[-1]) if useful.size else -1
            onset = max(0, deadline - 20)
        else:
            remaining = np.full(n, np.inf)
            scores = 0.15 + noise
            if rng.uniform() < 0.3:
                start = int(rng.integers(0, n))
                scores[start:start + int(rng.integers(1, 6))] += rng.uniform(0.3, 0.8)
            deadline = n - 1
            onset = -1
        scores = np.clip(scores, 0.0, 1.0)
        if rng.uniform() < 0.4:
            scores = np.round(scores, 2)
        shot_id = str(id_offset + 1000 + index)
        output[shot_id] = {
            "proba_shot": scores.astype(float),
            "time_shot": time,
            "time_until_disrupt": remaining.copy(),
            "warning_time_until_disrupt": remaining.copy(),
            "label_shot": int(label),
            "onset": int(onset),
            "deadline": int(deadline),
        }
    return output


def perturb(unrolled, scale=0.05, seed=0) -> dict:
    """Same shots with perturbed scores (another 'method' or 'seed')."""
    rng = np.random.default_rng(seed)
    output = {}
    for shot_id, item in unrolled.items():
        scores = np.clip(np.asarray(item["proba_shot"]) + rng.normal(0.0, scale, len(item["proba_shot"])), 0, 1)
        output[shot_id] = {**item, "proba_shot": scores}
    return output


def write_run(run_dir, predictions, config=None) -> Path:
    """Write ``predictions/{split}.pkl`` (and ``config.yaml``) for a run directory."""
    run_dir = Path(run_dir)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    for split, unrolled in predictions.items():
        with (run_dir / "predictions" / f"{split}.pkl").open("wb") as handle:
            pickle.dump(unrolled, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if config is not None:
        import yaml

        (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return run_dir
