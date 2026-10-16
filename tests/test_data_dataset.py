"""Tests for heep.data.dataset (eligibility, normalization, batching)."""

import numpy as np
import pytest
import torch

from heep.data.dataset import ShotDataset, collate, eligible_keys, fit_scaler, mitigation_deadline_index
from heep.data.synthetic import make_synthetic_records


def _record(length, label, ttd_last=0.0, machine="d3d", shot_id=1):
    time = (np.arange(length) * 0.005).astype(np.float32)
    if label:
        ttd = (ttd_last + (length - 1 - np.arange(length)) * 0.005).astype(np.float32)
    else:
        ttd = np.full(length, np.inf, dtype=np.float32)
    data = np.random.default_rng(length).normal(size=(length, 3)).astype(np.float32)
    return {"machine": machine, "shot_id": shot_id, "label": label, "data": data, "time": time,
            "time_until_disrupt": ttd, "signal_names": ["a", "b", "c"], "sample_rate_hz": 200.0}


def test_eligibility_rules():
    records = {
        0: _record(14, 0),            # too short
        1: _record(15, 0),            # shortest allowed
        2: _record(2048, 0),          # longest allowed
        3: _record(2049, 0),          # too long
        4: _record(20, 1),            # 95 ms of warning: eligible at 40 ms
        5: _record(8, 1),             # too short anyway
        6: _record(16, 1),            # 75 ms of warning: not eligible at 80 ms
    }
    assert eligible_keys(records, list(records), t_useful=0.040) == [1, 2, 4, 6]
    assert eligible_keys(records, list(records), t_useful=0.080) == [1, 2, 4]
    # deadline: last index with R >= t_useful (relative tolerance 1e-6)
    assert mitigation_deadline_index(records[4], 0.040) == 20 - 1 - 8
    assert mitigation_deadline_index(records[1], 0.040) == -1


def test_scaler_and_items():
    records = make_synthetic_records(40, 3, seed=2)
    keys = list(records)
    scaler = fit_scaler(records, keys, t_useful=0.040)
    rows = np.concatenate([records[k]["data"] for k in eligible_keys(records, keys, t_useful=0.040)])
    np.testing.assert_allclose(scaler.mean_, rows.astype(np.float64).mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(scaler.scale_, rows.astype(np.float64).std(axis=0), rtol=1e-10)

    dataset = ShotDataset(records, keys, scaler, t_useful=0.040)
    item = dataset[0]
    record = records[item["key"]]
    expected = ((record["data"].astype(np.float64) - scaler.mean_) / scaler.scale_).astype(np.float32)
    assert torch.equal(item["x"], torch.from_numpy(expected))  # one float64 -> float32 rounding
    assert item["x"].dtype == torch.float32 and item["time"].dtype == torch.float32
    assert item["shot_id"] == record["shot_id"]
    for index in range(len(dataset)):
        it = dataset[index]
        if it["label"] == 0:
            assert torch.isinf(it["time_until_disrupt"]).all() and it["onset"] == -1 and it["deadline"] == -1
        else:
            assert torch.isfinite(it["time_until_disrupt"]).all()
            assert it["onset"] == max(0, it["deadline"] - 75 + 1)


def test_truncate_at_horizon():
    records = {0: _record(60, 1), 1: _record(60, 0, shot_id=2)}
    full = ShotDataset(records, [0, 1], None, t_useful=0.040)
    cut = ShotDataset(records, [0, 1], None, t_useful=0.040, truncate_at_horizon=True)
    assert cut[0]["x"].shape[0] == full[0]["deadline"] + 1
    assert float(cut[0]["time_until_disrupt"][-1]) >= 0.040 - 1e-6
    assert cut[1]["x"].shape[0] == 60  # normal shots are untouched


def test_collate_pads():
    records = {0: _record(20, 1), 1: _record(33, 0, shot_id=2)}
    dataset = ShotDataset(records, [0, 1], None, t_useful=0.040)
    batch = collate([dataset[0], dataset[1]])
    assert batch["x"].shape == (2, 33, 3)
    assert batch["lengths"].tolist() == [20, 33]
    assert batch["labels"].tolist() == [1, 0]
    assert batch["mask"].sum(dim=1).tolist() == [20, 33]
    assert torch.isinf(batch["time_until_disrupt"][0, 20:]).all()
    assert torch.all(batch["x"][0, 20:] == 0)
    assert batch["shot_ids"] == [1, 2]


def test_fit_scaler_requires_eligible_shots():
    with pytest.raises(ValueError):
        fit_scaler({0: _record(5, 0)}, [0])
