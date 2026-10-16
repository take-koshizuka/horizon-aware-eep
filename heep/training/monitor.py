"""Monitor-split metrics used for early stopping and checkpoint selection.

Port of the validation logic of ``ClassificationWrapper`` in
``fusion-dp/models/lightning_wrappers.py`` for ``loss_type in {tls, survtls}``:

* ``time_step_auprc`` - average precision of the per-timestep alarm
  probabilities against the hard target ``1{R <= h_true}`` over all valid
  monitor timesteps (``val/time_step_auprc``).  This is the *early-stopping*
  monitor of the original runs (``train.tls.monitor_metric=time_step_auprc``).
* ``deadline_auroc`` - shot-level deadline AUROC at ``w = 40 ms`` with the
  alarm operator ``smoothing=1, min_consecutive=1, cooldown=0``
  (``val/deadline_auroc_40ms``).  The checkpoint used for every reported
  result (``best_alarm_40ms.ckpt``) maximises this value.

Both values are rounded to float32, matching the tensors that PyTorch
Lightning compared in the original runs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from heep.models.targets import TLS_EPS, hard_target

from heep.evaluation.ranking import deadline_auroc  # noqa: E402


def _float32(value: float) -> float:
    return float(np.float32(value))


@torch.no_grad()
def collect_monitor_outputs(model, loader, device):
    """Run ``model.alarm_logits`` over ``loader``; return per-shot float32 arrays.

    Returns a list of ``(probabilities, time_until_disrupt, label)`` tuples, one
    per shot, truncated to the shot length.
    """
    was_training = model.training
    model.eval()
    shots = []
    try:
        for batch in loader:
            x = batch["x"].to(device)
            lengths = batch["lengths"].to(device)
            probabilities = torch.sigmoid(model.alarm_logits(x, lengths)).float().cpu()
            ttd = batch["time_until_disrupt"].float().cpu()
            for index, length in enumerate(batch["lengths"].tolist()):
                if length <= 0:
                    continue
                shots.append((
                    probabilities[index, :length].numpy(),
                    ttd[index, :length].numpy(),
                    int(batch["labels"][index].item() > 0),
                ))
    finally:
        model.train(was_training)
    return shots


def time_step_auprc(shots, h_true, eps=TLS_EPS) -> float:
    """Average precision of per-timestep probabilities vs ``1{R <= h_true}``."""
    if not shots:
        return math.nan
    scores = np.concatenate([probabilities for probabilities, _, _ in shots])
    ttd = torch.from_numpy(np.concatenate([values for _, values, _ in shots]))
    targets = hard_target(ttd, h_true, eps).numpy().astype(int)
    if targets.min() == targets.max():
        return math.nan
    return float(average_precision_score(targets, scores.astype(np.float64)))


def monitor_metrics(model, loader, device, *, h_true, deadline=0.040) -> dict:
    """``{"time_step_auprc", "deadline_auroc"}`` on the monitor split (float32-rounded)."""
    shots = collect_monitor_outputs(model, loader, device)
    unrolled = {
        index: {
            "label_shot": label,
            "proba_shot": probabilities,
            "warning_time_until_disrupt": ttd,
        }
        for index, (probabilities, ttd, label) in enumerate(shots)
    }
    return {
        "time_step_auprc": _float32(time_step_auprc(shots, h_true)),
        "deadline_auroc": _float32(deadline_auroc(unrolled, w=float(deadline))),
    }
