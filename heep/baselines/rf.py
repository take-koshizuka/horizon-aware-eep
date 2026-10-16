"""Random-forest (RF) baseline: hard fixed-horizon target on causal window features.

Ported from the research repository:

* ``scripts/paper_revision/train_random_forest_baseline.py`` -- ``training_landmarks``
  (landmark sampling, hard target) and ``train`` (estimator, training cohort);
* ``src/disruption_detect/statistical_baselines.py`` -- ``StatisticalModel.predict_risk_horizon``
  (per-landmark positive-class probability) and ``causal_features`` (see ``features.py``);
* ``scripts/calibrate_fusiondp_threshold.py`` / ``scripts/evaluate_fusiondp_disruptionbench.py``
  with ``scripts/unrolled_predictions.py`` -- how the fitted forest scores the calibration,
  monitor and test shots (``prediction_mode=survival``, full shots, 40 ms data module).

Protocol (one fit, no checkpoint selection):

* inputs: the nine common signals selected by name from the *standardized* prepared
  channels (scaler fitted on the training split, exactly as for the neural models);
* features: 63 causal window features per landmark (``features.causal_features``);
* target: ``1{R <= H}`` at each landmark, ``R`` = time until disruption (``+inf`` for
  non-disruptive shots), compared in float32 as in the original;
* training landmarks: at most 200 per training shot, drawn uniformly without
  replacement by a single ``numpy.random.default_rng(seed)`` that is consumed shot
  by shot in split order;
* estimator: ``RandomForestClassifier(n_estimators=500, min_samples_leaf=20,
  class_weight=None, random_state=seed)``;
* data cohorts: the training cohort is the training split loaded with
  ``t_useful = H`` (the RF reference configs set ``dataset.params.t_useful`` to the
  horizon), the calibration/monitor/test cohorts are loaded with ``t_useful = 0.040``,
  and -- as in the original evaluation scripts, which rebuild the data module with
  ``--t-useful 0.040`` -- the scaler used for scoring is refitted on the training split
  under ``t_useful = 0.040``.

Command line::

    python -m heep.baselines.rf --machine d3d --horizon-ms 120 --seed 0 \
        --data-dir data/prepared --out runs/d3d/rf/h120/seed0

writes ``model.pkl``, ``config.yaml``, ``train_log.jsonl`` and
``predictions/{calibration,monitor,test}.pkl`` (unrolled score sequences, ``proba_shot``
= predicted probability of the positive class at every landmark).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier

from heep.baselines.features import (
    N_FEATURES,
    PAPER_PHYSICAL_SIGNALS,
    STEP_SECONDS,
    causal_features,
    paper_signal_indices,
)

MODEL_FORMAT = "heep_rf_v1"
HORIZONS_MS = (20, 40, 80, 120, 240, 360)
SPLITS = ("calibration", "monitor", "test")

# Values of the paper's RF runs (``cfg.train.statistical_baseline`` in the resolved
# configs, e.g. reports/paper_revision/causal_ffill_full_20261011/.../d3d_rf_h120ms_*/
# fusiondp_resolved_config.yaml). configs/rf.yaml holds the same values.
DEFAULT_CONFIG = {
    "method": "rf",
    "signals": list(PAPER_PHYSICAL_SIGNALS),
    "step_ms": 5,
    "windows_ms": [50, 250],
    "feature_count": N_FEATURES,
    "max_training_landmarks_per_shot": 200,
    "n_estimators": 500,
    "min_samples_leaf": 20,
    "class_weight": None,
    "split_seed": 42,
    "evaluation_t_useful": 0.040,
    "horizons_ms": list(HORIZONS_MS),
}


# --------------------------------------------------------------------------- targets
def hard_target(time_until_disrupt, label, horizon_seconds):
    """Hard fixed-horizon label ``1{R <= H}`` per landmark (int array).

    ``R`` follows ``time_until_disrupt_for_shot`` (fusion-dp ``datamodules/lucas_processing.py``):
    all ``+inf`` for a non-disruptive shot, non-finite values mapped to ``+inf``, kept in
    float32. The comparison is float32 against ``float32(H)`` exactly like the original
    ``float32_array <= python_float`` (this matters for H = 0.36 s, whose float32 value is
    above 0.36). ``R`` is clipped at 0 by the data preparation, so the last sample of a
    disruptive shot (``R == 0``) is positive.
    """
    values = np.asarray(time_until_disrupt, dtype=np.float32).copy()
    if int(label) <= 0:
        values[:] = np.inf
    values[~np.isfinite(values)] = np.inf
    return (values <= np.float32(horizon_seconds)).astype(int)


# ------------------------------------------------------------------------- landmarks
def training_landmarks(shots, horizon_seconds, seed, max_landmarks=200):
    """Sample training landmarks and return ``(features, targets, per-shot counts)``.

    ``shots`` is a sequence (in split order) of dicts with ``x`` (standardized nine
    signals, ``[T, 9]``), ``time``, ``time_until_disrupt``, ``label`` and ``shot_id``.
    A single generator ``default_rng(seed)`` is consumed by every shot in order, and
    ``rng.choice`` is called even when the shot has at most ``max_landmarks`` samples
    (it then permutes all of them), exactly as in the original.
    """
    rng = np.random.default_rng(seed)
    features, targets, counts = [], [], []
    for shot in shots:
        x = shot["x"]
        length = len(x)
        times = np.asarray(shot["time"][:length], dtype=float)
        if len(times) > 1 and not np.allclose(np.diff(times), STEP_SECONDS, rtol=0, atol=2e-6):
            raise ValueError("RF baseline requires the common 5 ms grid")
        indices = np.sort(rng.choice(length, min(length, max_landmarks), replace=False))
        features.append(causal_features(x)[indices])
        target = hard_target(shot["time_until_disrupt"][:length], shot["label"], horizon_seconds)
        targets.append(target[indices])
        counts.append({"shot_id": str(shot["shot_id"]), "n_available": length,
                       "n_training": len(indices)})
    if not features:
        raise ValueError("empty RF training split")
    return np.concatenate(features), np.concatenate(targets), counts


def fit_forest(features, targets, seed, config=DEFAULT_CONFIG, n_jobs=None):
    """Fit the forest once on all sampled landmarks (no validation-based selection)."""
    estimator = RandomForestClassifier(
        n_estimators=int(config["n_estimators"]),
        min_samples_leaf=int(config["min_samples_leaf"]),
        class_weight=config["class_weight"],
        random_state=seed,
        n_jobs=_default_n_jobs() if n_jobs is None else n_jobs,
    )
    return estimator.fit(features, targets)


def predict_shot(estimator, x):
    """Positive-class probability at every landmark of one shot (float64 ``[T]``)."""
    features = causal_features(x)
    classes = list(estimator.classes_)
    if 1 in classes:
        risk = estimator.predict_proba(features)[:, classes.index(1)]
    else:
        risk = np.zeros(len(features))
    risk = np.asarray(risk, dtype=np.float64)
    if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
        raise ValueError("nonfinite or invalid RF probabilities")
    return risk


def unrolled_item(record, probability, label):
    """One entry of the unrolled prediction format (``scripts/unrolled_predictions.py``).

    ``build_unrolled_item`` without its onset-annotation branch (the prepared records
    carry no onset annotations) and without the ``onset``/``deadline`` loader indices.
    """
    probability = np.asarray(probability, dtype=float).ravel()
    n = len(probability)
    time_shot = np.asarray(record["time"][:n], dtype=float)
    time_until_disrupt = np.asarray(record["time_until_disrupt"][:n], dtype=float)
    warning_time_until_disrupt = time_until_disrupt.copy()
    if int(label) == 0:
        time_until_disrupt = np.full_like(time_shot, np.inf, dtype=float)
        warning_time_until_disrupt = np.full_like(time_shot, np.inf, dtype=float)
    return {"proba_shot": probability, "time_until_disrupt": time_until_disrupt,
            "warning_time_until_disrupt": warning_time_until_disrupt,
            "time_shot": time_shot, "label_shot": int(label)}


# ------------------------------------------------------------------------ data access
def _numpy(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _key_by_shot(records):
    keys = {}
    for key, record in records.items():
        shot_id = int(record["shot_id"])
        if shot_id in keys:
            raise ValueError(f"duplicate shot_id {shot_id} in prepared records")
        keys[shot_id] = key
    return keys


def fit_split_scaler(records, train_keys, t_useful):
    """Scaler fitted on the training shots that the loader keeps under ``t_useful``.

    ``LucasDataModule.setup`` refits the scaler for every data module it builds, so the
    training cohort (``t_useful = H``) and the scoring cohorts (``t_useful = 0.040``)
    use slightly different scalers whenever the two eligible training sets differ.
    """
    from heep.data.dataset import fit_scaler

    return fit_scaler(records, list(train_keys), t_useful=t_useful)


def load_shots(records, keys, scaler, t_useful, signal_indices):
    """Standardized nine-signal shots of ``keys`` kept by the loader under ``t_useful``."""
    from heep.data.dataset import ShotDataset

    dataset = ShotDataset(records, list(keys), scaler, t_useful=t_useful)
    key_by_shot = _key_by_shot(records)
    shots = []
    for index in range(len(dataset)):
        item = dataset[index]
        key = item["key"] if "key" in item else key_by_shot[int(_numpy(item["shot_id"]))]
        record = records[key]
        x = _numpy(item["x"], dtype=np.float32)
        length = len(x)
        shots.append({
            "key": key,
            "shot_id": record["shot_id"],
            "label": int(record["label"]),
            "x": x[:, signal_indices],
            "time": np.asarray(record["time"][:length]),
            "time_until_disrupt": np.asarray(record["time_until_disrupt"][:length]),
        })
    return shots


def _split_order(keys):
    # fusion-dp safe_time_validation.split_dataset_by_group returns every split sorted
    # by str(key); the loader keeps that order, which fixes the landmark RNG stream.
    return sorted(keys, key=str)


# ------------------------------------------------------------------------- pipeline
def fit_and_predict(records, splits, horizon_ms, seed, config=None, n_jobs=None):
    """Fit the RF for one (horizon, seed) and score the calibration/monitor/test shots.

    Returns ``(estimator, metadata, predictions)`` where ``predictions[split]`` is the
    unrolled ``dict[str(shot_id) -> item]``.
    """
    config = {**DEFAULT_CONFIG, **(config or {})}
    if list(config["signals"]) != PAPER_PHYSICAL_SIGNALS or list(config["windows_ms"]) != [50, 250] \
            or int(config["step_ms"]) != 5:
        raise ValueError("the RF feature protocol is fixed (nine signals, 50/250 ms windows, 5 ms grid)")
    if int(horizon_ms) not in config["horizons_ms"]:
        raise ValueError(f"horizon {horizon_ms} ms not in {config['horizons_ms']}")
    horizon_seconds = int(horizon_ms) / 1000
    evaluation_t_useful = float(config["evaluation_t_useful"])
    signal_names = list(next(iter(records.values()))["signal_names"])
    signal_indices = paper_signal_indices(signal_names)
    train_keys = _split_order(splits["train"])

    start = time.monotonic()
    train_scaler = fit_split_scaler(records, train_keys, horizon_seconds)
    train_shots = load_shots(records, train_keys, train_scaler, horizon_seconds, signal_indices)
    features, targets, counts = training_landmarks(
        train_shots, horizon_seconds, seed, int(config["max_training_landmarks_per_shot"]))
    del train_shots
    estimator = fit_forest(features, targets, seed, config, n_jobs)
    training_seconds = time.monotonic() - start
    # n_jobs does not change the fitted trees, but threaded predict_proba adds the tree
    # probabilities in completion order; score with one job so the sum order is fixed.
    estimator.set_params(n_jobs=1)

    evaluation_scaler = fit_split_scaler(records, train_keys, evaluation_t_useful)
    predictions = {}
    for split in SPLITS:
        shots = load_shots(records, _split_order(splits[split]), evaluation_scaler,
                           evaluation_t_useful, signal_indices)
        unrolled = {}
        for shot in shots:
            probability = predict_shot(estimator, shot["x"])
            unrolled[str(shot["shot_id"])] = unrolled_item(records[shot["key"]], probability, shot["label"])
        if len(unrolled) != len(shots):
            raise ValueError(f"{split} split contains duplicate shot IDs")
        predictions[split] = unrolled

    metadata = {
        "format": MODEL_FORMAT, "method": "rf", "horizon_ms": int(horizon_ms),
        "horizon_seconds": horizon_seconds, "seed": int(seed),
        "train_t_useful": horizon_seconds, "evaluation_t_useful": evaluation_t_useful,
        "input_feature_names": signal_names, "input_signal_indices": signal_indices,
        "physical_signal_names": list(PAPER_PHYSICAL_SIGNALS),
        "n_training_shots": len(counts), "n_training_landmarks": int(len(features)),
        "n_positive_landmarks": int(np.sum(targets)), "n_features": int(features.shape[1]),
        "training_seconds": training_seconds, "training_shots": counts,
        "n_prediction_shots": {split: len(predictions[split]) for split in SPLITS},
    }
    return estimator, metadata, predictions


def save_model(path, estimator, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"format": MODEL_FORMAT, "estimator": estimator, "metadata": metadata}, handle)


def load_model(path):
    """Return ``(estimator, metadata)`` from ``model.pkl``."""
    with Path(path).open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict) or value.get("format") != MODEL_FORMAT:
        raise ValueError("unsupported RF model file")
    return value["estimator"], value["metadata"]


def records_path(data_dir, machine):
    """``<data_dir>/<machine>/records.pkl`` (``heep.data.prepare`` layout)."""
    path = Path(data_dir) / machine / "records.pkl"
    if not path.is_file() and (Path(data_dir) / "records.pkl").is_file():
        path = Path(data_dir) / "records.pkl"
    return path


def load_config(path=None):
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with Path(path).open(encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        unknown = set(loaded) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"unknown RF config keys: {sorted(unknown)}")
        config.update(loaded)
    return config


def _default_n_jobs():
    return int(os.environ.get("OMP_NUM_THREADS", "4"))


def run(machine, horizon_ms, seed, data_dir, out, config_path=None, n_jobs=None):
    """CLI body: load records, split, fit, and write the run directory."""
    from heep.data.splits import split_shots

    out = Path(out)
    if (out / "model.pkl").exists():
        raise FileExistsError(f"{out / 'model.pkl'} exists; refusing to refit in the same run")
    config = load_config(config_path)
    source = records_path(data_dir, machine)
    with source.open("rb") as handle:
        records = pickle.load(handle)
    machines = {str(record["machine"]) for record in records.values()}
    if machines != {machine}:
        raise ValueError(f"records in {source} are from {sorted(machines)}, not {machine!r}")
    splits = split_shots(records, seed=int(config["split_seed"]))

    n_jobs = _default_n_jobs() if n_jobs is None else int(n_jobs)
    resolved = {**config, "machine": machine, "horizon_ms": int(horizon_ms), "seed": int(seed),
                "train_t_useful": int(horizon_ms) / 1000, "records": str(source), "n_jobs": n_jobs}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)

    estimator, metadata, predictions = fit_and_predict(records, splits, horizon_ms, seed, config, n_jobs)
    save_model(out / "model.pkl", estimator, {**metadata, "machine": machine})
    (out / "predictions").mkdir(exist_ok=True)
    for split, unrolled in predictions.items():
        with (out / "predictions" / f"{split}.pkl").open("wb") as handle:
            pickle.dump(unrolled, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "train_log.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"status": "completed", "machine": machine, **metadata}) + "\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit the RF baseline and write unrolled predictions.")
    parser.add_argument("--machine", required=True, choices=("cmod", "d3d", "east"))
    parser.add_argument("--horizon-ms", required=True, type=int, choices=HORIZONS_MS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="directory holding <machine>/records.pkl from heep.data.prepare")
    parser.add_argument("--out", required=True, type=Path, help="run directory")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML overriding the defaults (configs/rf.yaml has the paper values)")
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="threads for fitting the forest (default $OMP_NUM_THREADS or 4); "
                             "does not change the fitted trees")
    args = parser.parse_args(argv)
    run(args.machine, args.horizon_ms, args.seed, args.data_dir, args.out, args.config, args.n_jobs)


if __name__ == "__main__":
    main()
