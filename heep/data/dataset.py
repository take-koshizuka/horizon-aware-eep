"""Per-shot torch dataset, normalization and batching.

Port of ``fusion-dp/datamodules/lucas_processing.py::ModelReadyDataset`` and
``fusion-dp/datamodules/lucas.py::collate_fn`` for the configuration used in
the paper (all resolved configs): full shots (``end_cutoff_timesteps=0``), no
length augmentation (``augment=false``), no time/STFT features, no sliding
window input features (``sliding_window_timesteps=1``; the encoder has its
own causal window MLP), unit label weights, and
``return_time_until_disrupt=true``.

Eligibility (``ModelReadyDataset.__init__``): a shot is kept when
``min_len <= T <= max_len`` (15 and 2048) and, for disruptive shots, when at
least one timestep has a finite ``time_until_disrupt >= t_useful`` (within a
relative tolerance of 1e-6).  ``t_useful`` is the cohort horizon of the run.

Normalization (``ModelReadyDataset.standardize``): an sklearn
``StandardScaler`` fitted on the concatenated rows of the *eligible* training
shots, applied to every split.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

#: ``taus`` of the original datamodule (timesteps); only used for the
#: ``onset`` field of the prediction pickles (tau proxy window start).
MACHINE_TAU = {"cmod": 10, "d3d": 75, "east": 200}

MIN_LEN = 15
MAX_LEN = 2048


def mitigation_deadline_index(record, t_useful, length=None):
    """Last index whose finite ``time_until_disrupt >= t_useful`` (``None`` if none).

    Port of the deadline part of ``lucas_processing.hazard_window_bounds``.
    Non-disruptive shots return ``-1``.
    """
    if int(record["label"]) == 0:
        return -1
    length = len(record["data"]) if length is None else int(length)
    values = np.asarray(record["time_until_disrupt"][:length], dtype=float)
    tolerance = max(abs(float(t_useful)) * 1e-6, 1e-9)
    useful = np.flatnonzero(np.isfinite(values) & (values >= float(t_useful) - tolerance))
    if useful.size == 0:
        return None
    return int(useful[-1])


def is_eligible(record, t_useful, min_len=MIN_LEN, max_len=MAX_LEN):
    """``ModelReadyDataset`` eligibility of one record."""
    length = len(record["data"])
    if not (min_len <= length <= max_len):
        return False
    return mitigation_deadline_index(record, t_useful, length) is not None


def eligible_keys(records, keys, *, t_useful, min_len=MIN_LEN, max_len=MAX_LEN):
    """Keys (in the given order) of records that pass :func:`is_eligible`."""
    return [key for key in keys if is_eligible(records[key], t_useful, min_len, max_len)]


def fit_scaler(records, train_keys, *, t_useful=0.040, min_len=MIN_LEN, max_len=MAX_LEN):
    """Fit the per-channel ``StandardScaler`` on the eligible training shots.

    Reproduces ``ModelReadyDataset.standardize``: rows of every *eligible*
    training shot are concatenated in ``train_keys`` order (float32) and an
    sklearn ``StandardScaler`` is fitted on them; its ``mean_`` and
    ``scale_`` are the per-channel mean and standard deviation.  Eligibility
    depends on ``t_useful`` (the cohort horizon), so pass the same value as
    for :class:`ShotDataset`.
    """
    keys = eligible_keys(records, train_keys, t_useful=t_useful, min_len=min_len, max_len=max_len)
    if not keys:
        raise ValueError("no eligible training shots to fit the scaler")
    combined = np.concatenate(
        [np.asarray(records[key]["data"], dtype=np.float32) for key in keys], axis=0
    )
    scaler = StandardScaler()
    # The original passed a float32 torch tensor, which sklearn converts to
    # float64 before fitting.
    scaler.fit(combined.astype(np.float64))
    return scaler


def _time_until_disrupt(record, length):
    """``lucas_processing.time_until_disrupt_for_shot``: +inf for normal shots."""
    if int(record["label"]) <= 0:
        return torch.full((length,), float("inf"), dtype=torch.float32)
    values = np.asarray(record["time_until_disrupt"][:length], dtype="float32").copy()
    values[~np.isfinite(values)] = np.inf
    return torch.from_numpy(values)


class ShotDataset(Dataset):
    """Eligible, normalized shots of one split.

    Each item is a dict with ``x`` (float32 ``[T, C]``), ``label`` (int),
    ``time`` (float32 ``[T]``), ``time_until_disrupt`` (float32 ``[T]``, +inf for
    non-disruptive shots), ``shot_id`` (int), plus ``key`` (record key),
    ``onset`` and ``deadline`` (tau-proxy alarm window, ``-1`` for normal
    shots) used by the prediction pickles.

    ``scaler`` is a fitted ``StandardScaler`` (see :func:`fit_scaler`) or
    ``None`` for raw inputs.  ``truncate_at_horizon=True`` truncates
    *disruptive* shots after their mitigation deadline (the last timestep with
    ``time_until_disrupt >= t_useful``), as the CCNN training protocol
    (``scripts/paper_revision/ccnn_protocol.py::TrainPositiveLeadCutoff``).
    """

    def __init__(
        self,
        records,
        keys: Iterable,
        scaler=None,
        *,
        t_useful: float,
        min_len: int = MIN_LEN,
        max_len: int = MAX_LEN,
        truncate_at_horizon: bool = False,
    ):
        self.t_useful = float(t_useful)
        self.truncate_at_horizon = bool(truncate_at_horizon)
        self.keys = []
        self.xs = []
        self.labels = []
        self.times = []
        self.time_until_disrupts = []
        self.shot_ids = []
        self.onsets = []
        self.deadlines = []
        self.machines = []
        for key in keys:
            record = records[key]
            data = np.asarray(record["data"], dtype=np.float32)
            length = int(data.shape[0])
            if not (min_len <= length <= max_len):
                continue
            deadline = mitigation_deadline_index(record, self.t_useful, length)
            if deadline is None:
                continue
            label = int(record["label"])
            if label:
                tau = int(MACHINE_TAU.get(record["machine"], 0))
                onset = max(0, deadline - tau + 1)
            else:
                onset = -1
            if scaler is not None:
                # Original: scaler.transform(float32 torch tensor) -> sklearn converts
                # to float64 first, so normalize in float64 and round once.
                data = scaler.transform(data.astype(np.float64)).astype("float32")
            self.keys.append(key)
            self.xs.append(torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)))
            self.labels.append(label)
            self.times.append(torch.as_tensor(np.asarray(record["time"][:length], dtype=np.float32)))
            self.time_until_disrupts.append(_time_until_disrupt(record, length))
            self.shot_ids.append(int(record["shot_id"]))
            self.onsets.append(int(onset))
            self.deadlines.append(int(deadline))
            self.machines.append(record["machine"])

    @property
    def lengths(self) -> list[int]:
        """Full (untruncated) length of every shot."""
        return [int(x.shape[0]) for x in self.xs]

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, index: int) -> dict:
        x = self.xs[index]
        time = self.times[index]
        ttd = self.time_until_disrupts[index]
        label = self.labels[index]
        onset = self.onsets[index]
        if self.truncate_at_horizon and label > 0:
            end = self.deadlines[index] + 1
            x, time, ttd = x[:end], time[:end], ttd[:end]
            onset = min(onset, end - 1)
        return {
            "x": x,
            "label": label,
            "time": time,
            "time_until_disrupt": ttd,
            "shot_id": self.shot_ids[index],
            "key": self.keys[index],
            "onset": onset,
            "deadline": self.deadlines[index],
        }


def collate(batch: Sequence[dict]) -> dict:
    """Pad a list of :class:`ShotDataset` items to the longest sequence.

    Returns ``x [B, T, C]`` (zero padded), ``lengths [B]`` (long),
    ``labels [B]`` (long), ``time_until_disrupt [B, T]`` (padded with +inf),
    ``mask [B, T]`` (bool, True on real timesteps) and the list ``shot_ids``.
    """
    xs = [item["x"] for item in batch]
    lengths = torch.tensor([int(x.shape[0]) for x in xs], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    ttd = torch.nn.utils.rnn.pad_sequence(
        [item["time_until_disrupt"] for item in batch],
        batch_first=True,
        padding_value=float("inf"),
    )
    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    mask = torch.arange(x.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return {
        "x": x,
        "lengths": lengths,
        "labels": labels,
        "time_until_disrupt": ttd,
        "mask": mask,
        "shot_ids": [int(item["shot_id"]) for item in batch],
    }
