"""Convert the Dataverse MAT files into per-machine ``records.pkl`` files.

Port of ``scripts/prepare_fusion_data.py`` from the research repository,
restricted to the configuration used in the paper:

* causal forward-fill resampling (``--resample-method ffill``) onto a uniform
  200 Hz grid; the prefix before every signal has been observed is dropped;
* rows after the disruption event are removed and the grid ends at the event;
* feature set ``all`` (every signal of the MAT file) for DIII-D and EAST and
  ``paper12`` (9 physical signals + 3 machine one-hot indicators) for C-Mod;
* no flattop or onset annotations (the MAT rows are assumed to be flattop).

The linear-interpolation path of the original script used the next sample and
is not causal; it is intentionally not ported.

Output: ``<out_dir>/<machine>/records.pkl``, a ``dict[int, dict]`` whose keys
are consecutive integers (``0..N-1`` in ascending shot-number order, exactly as
the original ``lucas_data_f32.pickle``) and whose values contain ``machine``,
``shot_id``, ``label``, ``data`` (float32 ``[T, C]``), ``time`` (float32 ``[T]``,
seconds), ``time_until_disrupt`` (float32 ``[T]``, seconds, ``+inf`` for
non-disruptive shots), ``signal_names`` and ``sample_rate_hz``.  A
``summary.json`` with counts is written next to it.
"""

from __future__ import annotations

import io
import json
import pickle
import warnings
import zipfile
from pathlib import Path

import numpy as np

RECORDS_FILENAME = "records.pkl"

#: MAT member of ``20ja072_fig4_data.zip`` for each machine.  The archive is
#: the Harvard Dataverse file doi:10.7910/DVN/XIOHW1 (datafile id 4841984,
#: MD5 b605a694bc3ff5038dc3b27c5e91b23b); download it manually.
MACHINE_MEMBERS = {
    "cmod": "C_Mod_for_nn.mat",
    "d3d": "d3d_for_nn.mat",
    "east": "EAST_for_nn.mat",
}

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
MACHINE_INDICATORS = ["machine_cmod", "machine_d3d", "machine_east"]
MACHINE_INDICATOR_VALUES = {
    "cmod": [1.0, 0.0, 0.0],
    "d3d": [0.0, 1.0, 0.0],
    "east": [0.0, 0.0, 1.0],
}

#: Feature set used in the paper for each machine.
FEATURE_SETS = {"cmod": "paper12", "d3d": "all", "east": "all"}


def _signal_names(mat_dict):
    names = []
    for item in mat_dict["signal_names"].ravel():
        if isinstance(item, np.ndarray):
            names.append(str(item[0]))
        else:
            names.append(str(item))
    return names


def _load_mat(path, member):
    import scipy.io as sio

    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return sio.loadmat(io.BytesIO(archive.read(member)))
    return sio.loadmat(path)


def _feature_matrix(mat, names, machine, feature_set):
    if feature_set == "all":
        return (
            np.column_stack([mat[name].ravel() for name in names]).astype("float32"),
            list(names),
        )
    if feature_set != "paper12":
        raise ValueError(f"unknown feature_set: {feature_set!r}")

    missing = [name for name in PAPER_PHYSICAL_SIGNALS if name not in names]
    if missing:
        raise KeyError(f"Missing paper12 signals in MAT file: {missing}")

    physical = np.column_stack(
        [mat[name].ravel() for name in PAPER_PHYSICAL_SIGNALS]
    ).astype("float32")
    indicators = np.tile(
        np.asarray(MACHINE_INDICATOR_VALUES[machine], dtype="float32"),
        (physical.shape[0], 1),
    )
    return (
        np.concatenate([physical, indicators], axis=1).astype("float32", copy=False),
        PAPER_PHYSICAL_SIGNALS + MACHINE_INDICATORS,
    )


def _unique_time_rows(time, values):
    """Sort rows by time and average rows that share a timestamp."""
    order = np.argsort(time, kind="mergesort")
    time = np.asarray(time, dtype=float)[order]
    values = np.asarray(values)[order]
    unique_time, inverse = np.unique(time, return_inverse=True)
    if unique_time.size == time.size:
        return time, values

    merged = np.empty((unique_time.size, values.shape[1]), dtype="float64")
    for idx in range(unique_time.size):
        rows = values[inverse == idx]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN column
            merged[idx] = np.nanmean(rows, axis=0)
    return unique_time, merged


def _uniform_grid(start, end, sample_rate_hz):
    dt = 1.0 / float(sample_rate_hz)
    if not np.isfinite(start) or not np.isfinite(end) or end < start:
        return np.array([], dtype="float32")
    count = int(np.floor((end - start) * float(sample_rate_hz) + 1e-6)) + 1
    if count <= 0:
        return np.array([], dtype="float32")
    return (float(start) + np.arange(count, dtype="float64") * dt).astype("float32")


def _disruption_event_time(time, time_until_disrupt):
    """Median of ``time + time_until_disrupt`` over finite rows (None if none)."""
    time = np.asarray(time, dtype=float).ravel()
    time_until_disrupt = np.asarray(time_until_disrupt, dtype=float).ravel()
    finite = np.isfinite(time_until_disrupt)
    if not finite.any():
        return None
    event_samples = time[finite] + time_until_disrupt[finite]
    event_samples = event_samples[np.isfinite(event_samples)]
    if event_samples.size == 0:
        return None
    return float(np.nanmedian(event_samples))


def _ffill_columns(time, values, grid):
    """Causal forward fill of every column onto ``grid``.

    Grid points before a column's first finite observation stay NaN; the
    caller drops that unobserved prefix.
    """
    output = np.empty((grid.size, values.shape[1]), dtype="float32")
    for col in range(values.shape[1]):
        column = np.asarray(values[:, col], dtype=float)
        valid = np.isfinite(time) & np.isfinite(column)
        if valid.sum() == 0:
            output[:, col] = np.nan
            continue
        source_time = time[valid]
        source_values = column[valid]
        index = np.searchsorted(source_time, grid, side="right") - 1
        leading = index < 0
        output[:, col] = source_values[np.maximum(index, 0)].astype("float32")
        output[leading, col] = np.nan
    return output


def resample_discharge(feature_matrix, time, time_until_disrupt, sample_rate_hz):
    """Resample one discharge; returns ``(features, grid, ttd)`` or ``None``.

    Port of ``_resample_discharge`` (ffill branch, no flattop interval).
    """
    time = np.asarray(time, dtype=float).ravel()
    feature_matrix = np.asarray(feature_matrix, dtype="float32")
    time_until_disrupt = np.asarray(time_until_disrupt, dtype="float32").ravel()

    finite_time = np.isfinite(time)
    if finite_time.sum() < 2:
        return None

    clipped_time = time[finite_time]
    clipped_features = feature_matrix[finite_time]
    clipped_ttd = time_until_disrupt[finite_time]
    event_time = _disruption_event_time(clipped_time, clipped_ttd)
    if event_time is not None:
        tolerance = max((1.0 / float(sample_rate_hz)) * 1.0e-6, 1.0e-9)
        before_or_at_event = clipped_time <= event_time + tolerance
        clipped_time = clipped_time[before_or_at_event]
        clipped_features = clipped_features[before_or_at_event]
        clipped_ttd = clipped_ttd[before_or_at_event]

    unique_time, unique_features = _unique_time_rows(clipped_time, clipped_features)
    if unique_time.size < 2:
        return None

    grid_end = unique_time[-1]
    if event_time is not None:
        grid_end = min(float(grid_end), float(event_time))
    grid = _uniform_grid(unique_time[0], grid_end, sample_rate_hz)
    if grid.size == 0:
        return None

    resampled = _ffill_columns(unique_time, unique_features, grid)
    observed_rows = np.isfinite(resampled).all(axis=1)
    if observed_rows.any():
        first = int(np.flatnonzero(observed_rows)[0])
        resampled = resampled[first:]
        grid = grid[first:]
    if not np.isfinite(resampled).all():
        return None

    if event_time is not None:
        ttd = np.maximum(event_time - grid.astype(float), 0.0).astype("float32")
    else:
        ttd = np.full(grid.shape, np.inf, dtype="float32")
    return resampled, grid, ttd


def build_records(mat, machine, *, feature_set=None, sample_rate_hz=200.0):
    """Return the ``records`` dict for one loaded MAT file."""
    feature_set = feature_set or FEATURE_SETS[machine]
    names = _signal_names(mat)
    shot = mat["shot"].ravel()
    time = mat["time"].ravel()
    time_until_disrupt = mat["time_until_disrupt"].ravel()
    features, feature_names = _feature_matrix(mat, names, machine, feature_set)

    records = {}
    for shot_id in np.unique(shot):
        mask = shot == shot_id
        result = resample_discharge(
            features[mask], time[mask], time_until_disrupt[mask], sample_rate_hz
        )
        if result is None:
            continue
        data, grid, ttd = result
        records[len(records)] = {
            "machine": machine,
            "shot_id": int(shot_id),
            "label": int(np.isfinite(ttd).any()),
            "data": data.astype("float32", copy=False),
            "time": grid.astype("float32", copy=False),
            "time_until_disrupt": ttd.astype("float32", copy=False),
            "signal_names": list(feature_names),
            "sample_rate_hz": float(sample_rate_hz),
        }
    return records


def prepare_machine(
    raw_path,
    machine,
    out_dir,
    sample_rate_hz=200,
    resample="ffill",
    seed=42,
    *,
    member=None,
    feature_set=None,
) -> Path:
    """Prepare ``<out_dir>/<machine>/records.pkl`` from the Dataverse archive.

    ``raw_path`` is ``20ja072_fig4_data.zip`` (the MAT member is chosen from the
    machine) or a single ``*_for_nn.mat`` file.  ``seed`` is accepted for
    interface compatibility; preparation is deterministic and the split is
    computed later by :func:`heep.data.splits.split_shots`.
    """
    del seed
    if machine not in MACHINE_MEMBERS:
        raise ValueError(f"machine must be one of {sorted(MACHINE_MEMBERS)}")
    if resample != "ffill":
        raise ValueError("only causal forward-fill resampling ('ffill') is supported")
    mat = _load_mat(raw_path, member or MACHINE_MEMBERS[machine])
    records = build_records(
        mat, machine, feature_set=feature_set, sample_rate_hz=float(sample_rate_hz)
    )

    machine_dir = Path(out_dir) / machine
    machine_dir.mkdir(parents=True, exist_ok=True)
    path = machine_dir / RECORDS_FILENAME
    with path.open("wb") as handle:
        pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)

    labels = np.array([record["label"] for record in records.values()], dtype=int)
    lengths = np.array([record["data"].shape[0] for record in records.values()], dtype=int)
    summary = {
        "machine": machine,
        "source": str(raw_path),
        "feature_set": feature_set or FEATURE_SETS[machine],
        "resample": resample,
        "sample_rate_hz": float(sample_rate_hz),
        "raw_shots": int(np.unique(mat["shot"].ravel()).size),
        "shots": int(len(records)),
        "disruptive_shots": int(labels.sum()),
        "non_disruptive_shots": int((labels == 0).sum()),
        "rows": int(lengths.sum()),
        "min_rows_per_shot": int(lengths.min()) if lengths.size else 0,
        "max_rows_per_shot": int(lengths.max()) if lengths.size else 0,
        "signal_names": next(iter(records.values()))["signal_names"] if records else [],
    }
    (machine_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def load_records(data_dir, machine=None) -> dict:
    """Load ``records.pkl`` from ``data_dir`` or ``data_dir/<machine>``."""
    data_dir = Path(data_dir)
    candidates = [data_dir / RECORDS_FILENAME]
    if machine is not None:
        candidates.insert(0, data_dir / machine / RECORDS_FILENAME)
    for path in candidates:
        if path.is_file():
            with path.open("rb") as handle:
                return pickle.load(handle)
    raise FileNotFoundError(
        "records.pkl not found; looked in " + ", ".join(str(p) for p in candidates)
    )


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Prepare records.pkl for one machine.")
    parser.add_argument("--raw", required=True, help="20ja072_fig4_data.zip or *_for_nn.mat")
    parser.add_argument("--machine", required=True, choices=sorted(MACHINE_MEMBERS))
    parser.add_argument("--out", required=True, help="output root; writes <out>/<machine>/records.pkl")
    parser.add_argument("--sample-rate-hz", type=float, default=200.0)
    args = parser.parse_args(argv)
    print(prepare_machine(args.raw, args.machine, args.out, sample_rate_hz=args.sample_rate_hz))


if __name__ == "__main__":
    main()
