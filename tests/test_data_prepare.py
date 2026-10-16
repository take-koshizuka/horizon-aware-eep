"""Tests for heep.data.prepare (causal forward-fill preparation)."""

import pickle
import zipfile

import numpy as np
import pytest
import scipy.io as sio

from heep.data.prepare import (
    MACHINE_INDICATORS,
    PAPER_PHYSICAL_SIGNALS,
    build_records,
    load_records,
    prepare_machine,
    resample_discharge,
)


def _mat_dict(rows, names):
    """rows: list of (shot, time, time_until_disrupt, {name: value})."""
    out = {
        "shot": np.array([[r[0]] for r in rows], dtype=float),
        "time": np.array([[r[1]] for r in rows], dtype=float),
        "time_until_disrupt": np.array([[r[2]] for r in rows], dtype=float),
        "signal_names": np.array(names, dtype=object).reshape(1, -1),
    }
    for name in names:
        out[name] = np.array([[r[3][name]] for r in rows], dtype=float)
    return out


def _write_zip(tmp_path, member, mat):
    mat_path = tmp_path / member
    sio.savemat(mat_path, mat)
    archive = tmp_path / "20ja072_fig4_data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(mat_path, member)
    return archive


def test_forward_fill_is_causal_and_drops_unobserved_prefix():
    time = np.array([0.000, 0.003, 0.007, 0.012, 0.021])
    values = np.array([[np.nan, 1.0], [2.0, np.nan], [3.0, 5.0], [4.0, np.nan], [6.0, 7.0]])
    result = resample_discharge(values.astype(np.float32), time, np.full(5, np.inf), 200.0)
    assert result is not None
    data, grid, ttd = result
    # grid starts at 0.000 every 5 ms; row 0 is dropped (signal 0 unobserved).
    np.testing.assert_allclose(grid, np.array([0.005, 0.010, 0.015, 0.020], dtype=np.float32))
    # each value is the last observation at or before the grid point
    np.testing.assert_array_equal(data[:, 0], np.array([2.0, 3.0, 4.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(data[:, 1], np.array([1.0, 5.0, 5.0, 5.0], dtype=np.float32))
    assert np.isinf(ttd).all()


def test_disruptive_shot_is_cut_at_the_event():
    time = np.arange(0.0, 0.1, 0.004)
    event = 0.06
    values = np.stack([np.arange(time.size), -np.arange(time.size)], axis=1).astype(np.float32)
    data, grid, ttd = resample_discharge(values, time, event - time, 200.0)
    assert grid[-1] <= event + 1e-6
    np.testing.assert_allclose(ttd, np.maximum(event - grid.astype(float), 0.0), atol=1e-6)
    assert ttd[-1] == pytest.approx(0.0, abs=1e-6)
    assert data.shape == (grid.size, 2)


def test_prepare_machine_writes_records(tmp_path):
    names = ["a", "b", "c"]
    rows = []
    rng = np.random.default_rng(0)
    for shot, disruptive in ((300, True), (100, False), (200, True)):
        t = np.arange(0.0, 0.5, 0.0025)
        ttd = (0.4 - t) if disruptive else np.full(t.size, np.inf)
        for i, ti in enumerate(t):
            rows.append((shot, ti, ttd[i], {n: rng.normal() for n in names}))
    archive = _write_zip(tmp_path, "d3d_for_nn.mat", _mat_dict(rows, names))
    path = prepare_machine(archive, "d3d", tmp_path / "out")
    assert path == tmp_path / "out" / "d3d" / "records.pkl"
    records = pickle.loads(path.read_bytes())
    assert list(records) == [0, 1, 2]
    assert [records[k]["shot_id"] for k in records] == [100, 200, 300]  # ascending shot order
    assert [records[k]["label"] for k in records] == [0, 1, 1]
    for record in records.values():
        assert record["machine"] == "d3d"
        assert record["signal_names"] == names
        assert record["data"].dtype == np.float32 and record["data"].shape[1] == 3
        assert record["time"].dtype == np.float32 and record["time_until_disrupt"].dtype == np.float32
        assert np.all(np.diff(record["time"]) > 0)
        if record["label"]:
            assert record["time_until_disrupt"][-1] == pytest.approx(0.0, abs=1e-5)
            assert record["time"][-1] == pytest.approx(0.4, abs=1e-5)
        else:
            assert np.isinf(record["time_until_disrupt"]).all()
    assert load_records(tmp_path / "out", "d3d").keys() == records.keys()
    assert (tmp_path / "out" / "d3d" / "summary.json").is_file()


def test_paper12_feature_set_for_cmod(tmp_path):
    names = PAPER_PHYSICAL_SIGNALS + ["unused"]
    t = np.arange(0.0, 0.2, 0.005)
    rows = [(7, ti, np.inf, {n: float(j) for j, n in enumerate(names)}) for ti in t]
    sio.savemat(tmp_path / "C_Mod_for_nn.mat", _mat_dict(rows, names))
    mat = sio.loadmat(tmp_path / "C_Mod_for_nn.mat")
    records = build_records(mat, "cmod")
    record = records[0]
    assert record["signal_names"] == PAPER_PHYSICAL_SIGNALS + MACHINE_INDICATORS
    assert record["data"].shape[1] == 12
    np.testing.assert_array_equal(record["data"][0, 9:], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(record["data"][0, :9], np.arange(9, dtype=np.float32))


def test_rejects_non_causal_resampling(tmp_path):
    with pytest.raises(ValueError):
        prepare_machine(tmp_path / "missing.zip", "d3d", tmp_path, resample="linear")
