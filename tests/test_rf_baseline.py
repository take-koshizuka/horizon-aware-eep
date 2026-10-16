"""Random-forest baseline (heep.baselines.rf) on small synthetic records.

Regression tests run the original research code (``HEEP_ORIGINAL_REPO``, default
``$HEEP_ORIGINAL_REPO``; skipped when absent) on the same
records: ``ModelReadyDataset`` + ``StandardScaler`` + ``training_landmarks`` +
``RandomForestClassifier`` + ``StatisticalModel.predict_risk_horizon`` +
``build_unrolled_item``, and require bit-identical landmarks and predictions.

INTEGRATION NOTE: ``heep.data`` (splits/dataset) was written in parallel. The tests use
the real modules when importable; ``test_pipeline_matches_original`` additionally runs
against a minimal stand-in of the ``heep.data`` interface (ShotDataset eligibility +
normalization, fit_scaler, split_shots; ported from fusion-dp
``datamodules/lucas_processing.py`` and ``safe_time_validation.split_dataset_by_group``)
so that the RF code is checked independently of the data modules. The stand-in can be
deleted once the real modules pass the same test.
"""
import json
import os
import pickle
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from heep.baselines import rf
from heep.baselines.features import PAPER_PHYSICAL_SIGNALS, paper_signal_indices

ORIGINAL = Path(os.environ.get("HEEP_ORIGINAL_REPO", "/nonexistent"))
REPO = Path(__file__).resolve().parents[1]
# Channel order of the prepared d3d records (feature_set "all").
D3D_SIGNALS = ["Greenwald_fraction", "n1rms_normalized", "beta_p", "ip_error_normalized", "kappa", "li",
               "lower_gap", "n_equal_1_normalized", "q95", "radiated_fraction", "v_loop", "zcur"]


# ----------------------------------------------------------------------------- helpers
def original_modules():
    if not (ORIGINAL / "scripts/paper_revision/train_random_forest_baseline.py").is_file():
        pytest.skip("original research repository not available")
    for sub in ("fusion-dp", "src", "scripts", "scripts/paper_revision"):
        path = str(ORIGINAL / sub)
        if path not in sys.path:
            sys.path.insert(0, path)
    from datamodules.lucas_processing import ModelReadyDataset, time_until_disrupt_for_shot
    from disruption_detect.statistical_baselines import StatisticalModel
    from train_random_forest_baseline import training_landmarks
    from unrolled_predictions import build_unrolled_item

    return types.SimpleNamespace(ModelReadyDataset=ModelReadyDataset, StatisticalModel=StatisticalModel,
                                 training_landmarks=training_landmarks, build_unrolled_item=build_unrolled_item,
                                 time_until_disrupt_for_shot=time_until_disrupt_for_shot)


def make_record(shot_id, length, label, rng, t0=0.3, machine="d3d"):
    time = (t0 + np.arange(length) * 0.005).astype(np.float32)
    scale = np.array([0.5, 1e-3, 1.0, 0.05, 1.7, 1.1, 0.04, 1e-4, 4.0, 0.3, 2.0, 1e-2])
    data = (np.cumsum(rng.normal(size=(length, 12)), axis=0) * scale * 0.1 + scale).astype(np.float32)
    if label:
        event = float(time[-1])  # last sample at the event: R == 0 (prepare_fusion_data clips at 0)
        ttd = np.maximum(event - time.astype(float), 0.0).astype(np.float32)
        ramp = np.clip(1 - ttd / 0.3, 0, None)
        data[:, 2] += (3 * ramp).astype(np.float32)
        data[:, 10] -= (2 * ramp).astype(np.float32)
    else:
        ttd = np.full(length, np.inf, dtype=np.float32)
    return {"machine": machine, "shot_id": shot_id, "label": int(label), "data": data, "time": time,
            "time_until_disrupt": ttd, "signal_names": list(D3D_SIGNALS)}


def synthetic_records(seed=0, n=48):
    rng = np.random.default_rng(seed)
    records = {}
    for i in range(n):
        label = int(i % 3 == 0)
        length = int(rng.integers(40, 450))
        records[1000 + i] = make_record(160000 + 7 * i, length, label, rng)
    # loader eligibility edge cases
    records[2000] = make_record(170000, 10, 0, rng)    # shorter than 15 samples: dropped
    records[2001] = make_record(170001, 2100, 0, rng)  # longer than 2048 samples: dropped
    for j in range(4):                                  # max R 75-90 ms: kept at t_useful=40 ms only
        records[2002 + j] = make_record(170002 + j, 16 + j, 1, rng)
    return records


def manual_splits(records):
    keys = sorted(records, key=str)
    special = [k for k in keys if k >= 2000]
    regular = [k for k in keys if k < 2000]
    return {"train": regular[:30] + special, "calibration": regular[30:36],
            "monitor": regular[36:42], "test": regular[42:]}


# ------------------------------------------------------------ heep.data stand-in (integration)
def _stand_in_eligible(record, t_useful, min_len=15, max_len=2048):
    length = len(record["data"])
    if not min_len <= length <= max_len:
        return False
    if int(record["label"]) == 0:
        return True
    values = np.asarray(record["time_until_disrupt"][:length], dtype=float)
    tolerance = max(abs(float(t_useful)) * 1e-6, 1e-9)
    return bool(np.any(np.isfinite(values) & (values >= float(t_useful) - tolerance)))


class _StandInShotDataset:
    """INTEGRATION STAND-IN for heep.data.dataset.ShotDataset (ModelReadyDataset rules)."""

    def __init__(self, records, keys, scaler=None, *, t_useful, min_len=15, max_len=2048,
                 truncate_at_horizon=False):
        if truncate_at_horizon:
            raise NotImplementedError
        self.items = []
        for key in keys:
            record = records[key]
            if not _stand_in_eligible(record, t_useful, min_len, max_len):
                continue
            data = np.asarray(record["data"], dtype=np.float32)
            ttd = np.asarray(record["time_until_disrupt"][:len(data)], dtype=np.float32).copy()
            ttd[(~np.isfinite(ttd)) | (int(record["label"]) <= 0)] = np.inf
            # The original passes torch tensors to StandardScaler.transform, which upcasts
            # them to float64; the float32 result is rounded once, after the division.
            x = ((data.astype(np.float64) - scaler.mean_) / scaler.scale_).astype(np.float32)
            self.items.append({"x": torch.from_numpy(x), "label": int(record["label"]),
                               "time": torch.tensor(record["time"]), "time_until_disrupt": torch.from_numpy(ttd),
                               "shot_id": int(record["shot_id"]), "key": key})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def _stand_in_fit_scaler(records, train_keys, *, t_useful=0.040, min_len=15, max_len=2048):
    keys = [k for k in train_keys if _stand_in_eligible(records[k], t_useful, min_len, max_len)]
    return StandardScaler().fit(np.concatenate([np.asarray(records[k]["data"], dtype=np.float32) for k in keys]))


def _stand_in_split_shots(records, seed=42, calibration=0.1, monitor=0.1, test=0.2):
    fractions = {"train": 1 - calibration - monitor - test, "calibration": calibration,
                 "monitor": monitor, "test": test}
    groups = {}
    for key, record in records.items():
        groups.setdefault(record.get("group_id", record.get("shot_id", key)), []).append(key)
    by_label = {}
    for group, keys in groups.items():
        by_label.setdefault(1 if any(int(records[k]["label"]) for k in keys) else 0, []).append(group)
    rand = random.Random(seed)
    names = list(fractions)
    chosen = {name: set() for name in names}
    for label in sorted(by_label):
        class_groups = by_label[label]
        rand.shuffle(class_groups)
        assigned = 0
        for name in names[:-1]:
            count = min(int(round(len(class_groups) * fractions[name])), len(class_groups) - assigned)
            chosen[name].update(class_groups[assigned:assigned + count])
            assigned += count
        chosen[names[-1]].update(class_groups[assigned:])
    return {name: sorted((k for g in chosen[name] for k in groups[g]), key=str) for name in names}


def _install_stand_in(monkeypatch, splits=True, dataset=True):
    if splits:
        module = types.ModuleType("heep.data.splits")
        module.split_shots = _stand_in_split_shots
        monkeypatch.setitem(sys.modules, "heep.data.splits", module)
    if dataset:
        module = types.ModuleType("heep.data.dataset")
        module.ShotDataset = _StandInShotDataset
        module.fit_scaler = _stand_in_fit_scaler
        monkeypatch.setitem(sys.modules, "heep.data.dataset", module)


def _importable(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


@pytest.fixture
def data_api(monkeypatch):
    """Real heep.data modules when importable, otherwise the stand-ins above (per module)."""
    used = {name: _importable(f"heep.data.{name}") for name in ("splits", "dataset")}
    _install_stand_in(monkeypatch, splits=not used["splits"], dataset=not used["dataset"])
    return used


@pytest.fixture(params=["heep.data", "stand-in"])
def data_backend(request, monkeypatch):
    """Run a test against the real heep.data.dataset and against the stand-in."""
    if request.param == "stand-in":
        _install_stand_in(monkeypatch, splits=False)
    elif not _importable("heep.data.dataset"):
        pytest.skip("heep.data.dataset not available yet")
    return request.param


# ------------------------------------------------------------------------------ tests
def test_config_file_matches_defaults():
    with (REPO / "configs/rf.yaml").open() as handle:
        assert yaml.safe_load(handle) == rf.DEFAULT_CONFIG


def test_hard_target_matches_original_float32_comparison():
    original = original_modules()
    time = (np.arange(80) * 0.005).astype(np.float32)
    ttd = np.maximum(float(time[-1]) - time.astype(float), 0).astype(np.float32)
    ttd[7] = np.float32(0.36)  # float32(0.36) > 0.36 in float64
    ttd[5] = np.nan
    record = {"label": 1, "time": time, "time_until_disrupt": ttd}
    for horizon in (0.02, 0.04, 0.08, 0.12, 0.24, 0.36):
        expected = (original.time_until_disrupt_for_shot(record, len(time)).numpy() <= horizon).astype(int)
        np.testing.assert_array_equal(rf.hard_target(ttd, 1, horizon), expected)
    target = rf.hard_target(ttd, 1, 0.36)
    assert target[7] == 1 and target[5] == 0 and target[-1] == 1  # R == 0 is positive
    assert not rf.hard_target(ttd, 0, 0.36).any()


@pytest.mark.parametrize("horizon_ms", [20, 120, 360])
def test_training_landmarks_match_original(horizon_ms):
    original = original_modules()
    rng = np.random.default_rng(5)
    records = {k: make_record(9000 + k, n, k % 2, rng) for k, n in enumerate([15, 150, 200, 201, 640, 37])}
    indices = paper_signal_indices(D3D_SIGNALS)
    xs = [torch.from_numpy(rng.normal(size=(len(r["data"]), 12)).astype(np.float32)) for r in records.values()]

    class Dataset:  # what the original reads: dataset[i][0] and dataset.metas[i]["ind"]
        metas = [{"ind": key} for key in records]

        def __len__(self):
            return len(xs)

        def __getitem__(self, i):
            return (xs[i],)

    horizon = horizon_ms / 1000
    x0, y0, _, counts0 = original.training_landmarks(Dataset(), records, "rf", horizon, 11,
                                                     input_signal_indices=indices)
    shots = [{"x": x.numpy()[:, indices], "time": r["time"], "time_until_disrupt": r["time_until_disrupt"],
              "label": r["label"], "shot_id": r["shot_id"]} for x, r in zip(xs, records.values())]
    x1, y1, counts1 = rf.training_landmarks(shots, horizon, 11)
    np.testing.assert_array_equal(x1, x0)
    np.testing.assert_array_equal(y1, y0)
    assert counts1 == counts0
    assert [c["n_training"] for c in counts1] == [15, 150, 200, 200, 200, 37]


def test_training_landmarks_reject_off_grid_time():
    shot = {"x": np.zeros((20, 9), np.float32), "time": np.arange(20) * 0.01,
            "time_until_disrupt": np.full(20, np.inf), "label": 0, "shot_id": 1}
    with pytest.raises(ValueError, match="5 ms grid"):
        rf.training_landmarks([shot], 0.04, 0)


@pytest.mark.parametrize("horizon_ms,seed", [(20, 1), (120, 0), (360, 2)])
def test_pipeline_matches_original(data_backend, horizon_ms, seed):
    original = original_modules()
    records = synthetic_records(seed=horizon_ms)
    splits = manual_splits(records)
    horizon = horizon_ms / 1000
    names = records[1000]["signal_names"]
    indices = paper_signal_indices(names)

    def loader(keys, t_useful):
        keys = sorted(keys, key=str)
        return original.ModelReadyDataset(
            shots=[records[k] for k in keys], inds=keys, end_cutoff=None, end_cutoff_timesteps=0,
            machine_hyperparameters={"cmod": 1.0, "d3d": 1.0, "east": 1.0},
            taus={"cmod": 10, "d3d": 75, "east": 200}, t_useful=t_useful, sliding_window_timesteps=1,
            return_time_until_disrupt=True, defer_sliding_window=True)

    # original training (t_useful = H) ...
    train = loader(splits["train"], horizon)
    train.standardize()
    x0, y0, _, counts0 = original.training_landmarks(train, records, "rf", horizon, seed,
                                                     input_signal_indices=indices)
    forest = RandomForestClassifier(n_estimators=4, min_samples_leaf=20, class_weight=None,
                                    random_state=seed, n_jobs=1).fit(x0, y0)
    model = original.StatisticalModel(forest, {"method": "rf", "horizon_seconds": horizon,
                                               "input_feature_names": names, "input_signal_indices": indices})
    # ... and scoring with the 40 ms data module (scaler refitted on its training split)
    train40 = loader(splits["train"], 0.040)
    if horizon_ms > 40:  # the short disruptive training shots make the two scalers differ
        assert len(train40) > len(train)
    scaler40 = train40.standardize()
    expected = {}
    for split in rf.SPLITS:
        dataset = loader(splits[split], 0.040)
        dataset.standardize_with_another_scaler(scaler40)
        expected[split] = {}
        for i in range(len(dataset)):
            x, label, length, onset, deadline = dataset[i][:5]
            meta = dataset.metas[i]
            record = records[meta["ind"]]
            probability = model.predict_risk_horizon(x.T.unsqueeze(0), torch.tensor([length]))
            probability = probability.squeeze(0).numpy()[:meta["shot_len"]].astype(float)
            expected[split][str(record["shot_id"])] = original.build_unrolled_item(
                record, probability, int(label.item()), onset, deadline, meta["shot_len"])

    # ported landmarks
    train_keys = sorted(splits["train"], key=str)
    shots = rf.load_shots(records, train_keys, rf.fit_split_scaler(records, train_keys, horizon), horizon, indices)
    x1, y1, counts1 = rf.training_landmarks(shots, horizon, seed)
    np.testing.assert_array_equal(x1, x0)
    np.testing.assert_array_equal(y1, y0)
    assert counts1 == counts0 and 0 < y1.sum() < len(y1)

    # ported end-to-end
    estimator, metadata, predictions = rf.fit_and_predict(records, splits, horizon_ms, seed,
                                                          {"n_estimators": 4}, n_jobs=1)
    assert metadata["training_shots"] == counts0
    assert metadata["n_training_landmarks"] == len(x0) and metadata["n_features"] == 63
    for split in rf.SPLITS:
        assert list(predictions[split]) == list(expected[split])
        for shot_id, item in predictions[split].items():
            reference = expected[split][shot_id]
            assert set(item) == {"proba_shot", "time_shot", "time_until_disrupt",
                                 "warning_time_until_disrupt", "label_shot"}
            for field in item:
                np.testing.assert_array_equal(item[field], reference[field], err_msg=f"{split} {shot_id} {field}")
                assert np.asarray(item[field]).dtype == np.asarray(reference[field]).dtype
    eligible = {str(records[k]["shot_id"]) for k in splits["test"]}
    assert set(predictions["test"]) == eligible


def test_cli_writes_run_directory(data_api, tmp_path):
    records = synthetic_records(seed=3, n=60)
    data_dir = tmp_path / "prepared"
    (data_dir / "d3d").mkdir(parents=True)
    with (data_dir / "d3d/records.pkl").open("wb") as handle:
        pickle.dump(records, handle)
    config = tmp_path / "rf_small.yaml"
    config.write_text("n_estimators: 3\n")
    out = tmp_path / "runs/d3d/rf/h80/seed1"
    rf.main(["--machine", "d3d", "--horizon-ms", "80", "--seed", "1", "--data-dir", str(data_dir),
             "--out", str(out), "--config", str(config), "--n-jobs", "1"])

    resolved = yaml.safe_load((out / "config.yaml").read_text())
    assert resolved["horizon_ms"] == 80 and resolved["seed"] == 1 and resolved["n_estimators"] == 3
    assert resolved["train_t_useful"] == 0.08 and resolved["evaluation_t_useful"] == 0.04
    estimator, metadata = rf.load_model(out / "model.pkl")
    assert len(estimator.estimators_) == 3 and estimator.random_state == 1 and estimator.n_jobs == 1
    assert metadata["physical_signal_names"] == PAPER_PHYSICAL_SIGNALS
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert log[0]["status"] == "completed" and log[0]["n_training_landmarks"] == metadata["n_training_landmarks"]
    by_shot = {str(r["shot_id"]): r for r in records.values()}
    for split in rf.SPLITS:
        with (out / "predictions" / f"{split}.pkl").open("rb") as handle:
            unrolled = pickle.load(handle)
        assert unrolled
        for shot_id, item in unrolled.items():
            record = by_shot[shot_id]
            n = len(record["time"])
            assert len(item["proba_shot"]) == len(item["time_shot"]) == len(item["time_until_disrupt"]) == n
            assert np.all((item["proba_shot"] >= 0) & (item["proba_shot"] <= 1))
            assert item["label_shot"] == record["label"]
            if record["label"] == 0:
                assert np.isinf(item["time_until_disrupt"]).all()
    with pytest.raises(FileExistsError):
        rf.main(["--machine", "d3d", "--horizon-ms", "80", "--seed", "1", "--data-dir", str(data_dir),
                 "--out", str(out), "--config", str(config)])


def test_predictions_are_causal(data_api):
    records = synthetic_records(seed=4)
    splits = manual_splits(records)
    estimator, _, predictions = rf.fit_and_predict(records, splits, 40, 0, {"n_estimators": 3}, n_jobs=1)
    key = splits["test"][0]
    record = records[key]
    cut = len(record["time"]) // 2
    truncated = dict(record, data=record["data"][:cut], time=record["time"][:cut],
                     time_until_disrupt=record["time_until_disrupt"][:cut])
    _, _, again = rf.fit_and_predict({**records, key: truncated}, splits, 40, 0, {"n_estimators": 3}, n_jobs=1)
    full = predictions["test"][str(record["shot_id"])]["proba_shot"]
    np.testing.assert_array_equal(again["test"][str(record["shot_id"])]["proba_shot"], full[:cut])


def test_rejects_unknown_horizon_and_config_keys(data_api, tmp_path):
    records = synthetic_records(seed=5, n=12)
    with pytest.raises(ValueError, match="horizon"):
        rf.fit_and_predict(records, manual_splits(records), 30, 0)
    bad = tmp_path / "bad.yaml"
    bad.write_text("n_trees: 3\n")
    with pytest.raises(ValueError, match="unknown RF config keys"):
        rf.load_config(bad)
