"""Tests for heep.training.loop and heep.training.monitor."""

import json
import math

import numpy as np
import pytest
import torch

from heep.training import monitor
from heep.training.loop import _BestCheckpoint, _EarlyStopping, fit


def test_checkpoint_semantics_match_lightning():
    model = torch.nn.Linear(1, 1)
    best = _BestCheckpoint()
    assert best.update(float("nan"), 0, model)  # first epoch always kept (NaN counts as -inf)
    assert best.score == -math.inf
    assert best.update(0.5, 1, model)
    assert not best.update(0.5, 2, model)  # ties keep the earlier epoch
    assert not best.update(float("nan"), 3, model)
    assert best.update(0.6, 4, model) and best.epoch == 4


def test_early_stopping_semantics_match_lightning():
    stopper = _EarlyStopping(patience=2)
    assert stopper.should_stop(0.1) == (False, None)
    assert not stopper.should_stop(0.1)[0]  # no strict improvement: wait 1
    assert stopper.should_stop(0.05)[0]  # wait 2 >= patience
    assert _EarlyStopping(5).should_stop(float("nan"))[0]  # non-finite stops immediately


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))


def _loader(n_batches):
    return [{"x": torch.ones(1)} for _ in range(n_batches)]


class _NoSchedule:
    def step(self):
        pass


def test_fit_selects_best_epoch_and_stops_early(tmp_path):
    torch.manual_seed(0)
    model = _Toy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scores = iter([0.2, 0.5, 0.4, 0.45, 0.3, 0.9])
    ts_auprc = iter([0.1, 0.2, 0.15, 0.15, 0.1, 0.5])

    def evaluate(m):
        return {"deadline_auroc": next(scores), "time_step_auprc": next(ts_auprc)}

    result = fit(model, lambda m, b: (m.weight ** 2).sum(), _loader(2), optimizer, _NoSchedule(),
                 evaluate, epochs=6, checkpoint_metric="deadline_auroc",
                 early_stop_metric="time_step_auprc", patience=3, log_path=tmp_path / "log.jsonl",
                 grad_clip=0.0, verbose=False)
    assert result.best_epoch == 1 and result.best_score == 0.5
    assert result.epochs_run == 5 and result.stop_reason.startswith("early_stopping")
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(lines) == 5 and lines[1]["checkpoint_improved"]
    # the best state is the weight after two epochs of SGD on w^2 (w <- 0.8 w per step)
    assert float(result.best_state["weight"]) == pytest.approx(0.8 ** 4)


def test_fit_stops_on_nonfinite_loss_and_keeps_finite_weights():
    model = _Toy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = {"n": 0}

    def loss_fn(m, b):
        calls["n"] += 1
        if calls["n"] == 3:
            return m.weight.sum() * float("nan")
        return (m.weight ** 2).sum()

    result = fit(model, loss_fn, _loader(2), optimizer, _NoSchedule(),
                 lambda m: {"deadline_auroc": 0.5, "time_step_auprc": 0.5}, epochs=5,
                 checkpoint_metric="deadline_auroc", early_stop_metric="time_step_auprc",
                 patience=10, grad_clip=0.0, verbose=False)
    assert result.stop_reason.startswith("stopped_nonfinite") and result.epochs_run == 2
    assert result.best_epoch == 0 and float(result.best_state["weight"]) == pytest.approx(0.64)
    assert float(model.weight) == pytest.approx(0.64)  # the offending update was not applied


def test_time_step_auprc_and_deadline_auroc():
    shots = [
        (np.array([0.1, 0.2, 0.9], dtype=np.float32), np.array([0.1, 0.05, 0.0], dtype=np.float32), 1),
        (np.array([0.3, 0.1], dtype=np.float32), np.array([np.inf, np.inf], dtype=np.float32), 0),
    ]
    # targets 1{R <= 0.04}: only the last step of shot 0 -> ranked first -> AP = 1
    assert monitor.time_step_auprc(shots, 0.04) == pytest.approx(1.0)
    unrolled = {
        i: {"label_shot": label, "proba_shot": p, "warning_time_until_disrupt": r}
        for i, (p, r, label) in enumerate(shots)
    }
    # deadline score of shot 0 uses steps with R >= 40 ms only: max(0.1, 0.2) = 0.2 < 0.3
    assert monitor.deadline_auroc(unrolled, w=0.040) == pytest.approx(0.0)
    assert monitor.deadline_auroc(unrolled, w=0.0) == pytest.approx(1.0)
