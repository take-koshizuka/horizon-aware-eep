"""Tests for heep.data.splits."""

import pytest

from heep.data.splits import split_shots
from heep.data.synthetic import make_synthetic_records


def _records(n=30):
    return {k: {"machine": "d3d", "shot_id": 5000 + 7 * k, "label": int(k % 3 == 0)} for k in range(n)}


def test_reproduces_original_split():
    # Expected values computed with the original research code
    # (get_train_test_indices_from_Jinxiang_cases(case 9) + split_dataset_by_group, seed 42).
    splits = split_shots(_records())
    assert splits == {
        "train": [0, 10, 12, 14, 15, 16, 19, 20, 21, 22, 23, 26, 27, 28, 29, 6, 7, 8],
        "calibration": [17, 2, 3],
        "monitor": [18, 25, 4],
        "test": [1, 11, 13, 24, 5, 9],
    }


def test_partition_stratification_and_order():
    records = make_synthetic_records(211, 2, seed=4)
    splits = split_shots(records)
    keys = [k for name in ("train", "calibration", "monitor", "test") for k in splits[name]]
    assert sorted(keys) == sorted(records)  # disjoint and complete
    for values in splits.values():
        assert values == sorted(values, key=str)
    for label in (0, 1):
        n = sum(1 for r in records.values() if r["label"] == label)
        counts = {name: sum(1 for k in v if records[k]["label"] == label) for name, v in splits.items()}
        assert abs(counts["train"] - n * 0.6) <= 0.5
        assert abs(counts["calibration"] - n * 0.1) <= 0.5
        assert abs(counts["monitor"] - n * 0.1) <= 0.5
        assert abs(counts["test"] - n * 0.2) <= 1.5
    assert split_shots(records) == splits  # deterministic


def test_seed_changes_split():
    records = make_synthetic_records(100, 2, seed=1)
    assert split_shots(records, seed=42) != split_shots(records, seed=43)


def test_invalid_fractions_and_machines():
    records = _records()
    with pytest.raises(ValueError):
        split_shots(records, calibration=0.5, monitor=0.3, test=0.3)
    records[3]["machine"] = "east"
    with pytest.raises(ValueError):
        split_shots(records)
    assert sum(len(v) for v in split_shots(records, machine="d3d").values()) == 29
