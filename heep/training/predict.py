"""Write the per-shot alarm-score sequences ("unrolled predictions").

Port of ``scripts/unrolled_predictions.py`` (``build_unrolled_item``) and of
the prediction paths of ``scripts/calibrate_fusiondp_threshold.py``
(``_predict_sequences``, calibration and monitor splits) and
``scripts/evaluate_fusiondp_disruptionbench.py`` (test split).

Every reported result was produced by those scripts with ``--t-useful 0.040``:
they rebuild the datamodule with the 40 ms *evaluation* cohort, which means
that (i) disruptive shots of each split must have a timestep at least 40 ms
before the disruption and (ii) the input ``StandardScaler`` is refitted on the
training shots eligible under that cohort (it can differ slightly from the
training-time scaler when the training cohort horizon is not 40 ms).  This
module reproduces that behaviour (``eval_t_useful=0.040``).

Output: ``<run_dir>/predictions/<split>.pkl`` for ``calibration``, ``monitor``
and ``test``; each is ``dict[str(shot_id) -> item]`` with ``proba_shot``,
``time_shot``, ``time_until_disrupt``, ``warning_time_until_disrupt``,
``label_shot``, ``onset`` and ``deadline``.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from heep.data.dataset import ShotDataset, collate, fit_scaler

PREDICTION_SPLITS = ("calibration", "monitor", "test")


def build_unrolled_item(record, probability, label, onset, deadline, shot_len=None):
    """``unrolled_predictions.build_unrolled_item`` (records carry no onset annotations)."""
    probability = np.asarray(probability, dtype=float).ravel()
    shot_len = len(probability) if shot_len is None else int(shot_len)
    time = np.asarray(record["time"][:shot_len], dtype=float)
    time_until_disrupt = np.asarray(record["time_until_disrupt"][:shot_len], dtype=float)
    warning_time_until_disrupt = time_until_disrupt.copy()
    if int(label) == 0:
        time_until_disrupt = np.full_like(time, np.inf, dtype=float)
        warning_time_until_disrupt = np.full_like(time, np.inf, dtype=float)
    return {
        "proba_shot": probability,
        "time_until_disrupt": time_until_disrupt,
        "warning_time_until_disrupt": warning_time_until_disrupt,
        "time_shot": time,
        "label_shot": int(label),
        "onset": int(onset),
        "deadline": int(deadline),
    }


@torch.no_grad()
def predict_unrolled(model, dataset: ShotDataset, records, *, device="cpu", batch_size=50) -> dict:
    """Alarm probabilities ``sigmoid(model.alarm_logits)`` for every shot of ``dataset``."""
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    output = {}
    offset = 0
    try:
        for batch in loader:
            x = batch["x"].to(device)
            lengths = batch["lengths"].to(device)
            probabilities = torch.sigmoid(model.alarm_logits(x, lengths)).detach().cpu()
            for index, length in enumerate(batch["lengths"].tolist()):
                item = dataset[offset + index]
                record = records[item["key"]]
                shot_id = str(record["shot_id"])
                if shot_id in output:
                    raise ValueError(f"duplicate shot id {shot_id}")
                output[shot_id] = build_unrolled_item(
                    record,
                    probabilities[index, :length].numpy(),
                    item["label"],
                    item["onset"],
                    item["deadline"],
                    length,
                )
            offset += len(batch["lengths"])
    finally:
        model.train(was_training)
    return output


def write_predictions(model, records, splits, run_dir, *, eval_t_useful=0.040, device="cpu",
                      batch_size=50, min_len=15, max_len=2048) -> dict:
    """Write ``predictions/{calibration,monitor,test}.pkl``; return their paths."""
    scaler = fit_scaler(records, splits["train"], t_useful=eval_t_useful,
                        min_len=min_len, max_len=max_len)
    directory = Path(run_dir) / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in PREDICTION_SPLITS:
        dataset = ShotDataset(records, splits[split], scaler, t_useful=eval_t_useful,
                              min_len=min_len, max_len=max_len)
        # Calibration/monitor were scored in padded batches (calibration script),
        # test one shot at a time (evaluation script); this keeps every value
        # bit-identical to the original pickles.
        split_batch = 1 if split == "test" else batch_size
        unrolled = predict_unrolled(model, dataset, records, device=device, batch_size=split_batch)
        path = directory / f"{split}.pkl"
        with path.open("wb") as handle:
            pickle.dump(unrolled, handle, protocol=pickle.HIGHEST_PROTOCOL)
        paths[split] = path
    return paths
