"""Generic epoch loop: gradient clipping, monitor-based checkpointing, early stopping.

Replaces the PyTorch Lightning ``Trainer`` configuration of
``scripts/train_fusiondp.py`` (``_make_trainer``) and the training hooks of
``fusion-dp/models/lightning_wrappers.py`` for the paper settings:

* every optimizer step: forward, loss, backward, float64-norm gradient clipping
  to 1.0 (:func:`heep.training.optim.stable_clip_grad_norm_`), AdamW step, LR
  scheduler step;
* non-finite loss or gradient norm (``train.nonfinite_action=stop_and_evaluate``):
  the offending update is discarded and training stops; the best checkpoint so
  far is used (or the current, finite, weights if no epoch was validated);
* after every epoch the monitor split is evaluated (``evaluate_fn``);
* checkpoint selection (Lightning ``ModelCheckpoint(mode="max", save_top_k=1)``):
  the first validated epoch is always kept (a NaN score counts as ``-inf``),
  later epochs replace it only when strictly better;
* early stopping (Lightning ``EarlyStopping(mode="max", patience, check_finite=True)``):
  stop when the early-stopping metric is non-finite or has not strictly
  improved for ``patience`` consecutive epochs.  In the paper the early-stop
  metric (time-step AUPRC) differs from the checkpoint metric (deadline AUROC).

The loop draws from the global torch RNG in the same places as Lightning
(DataLoader iterator creation and shuffling), so with the same seed and the same
model construction order the run reproduces the original initialisation and
shot order.  Lightning 2.0.6 additionally creates (and discards) one training
DataLoader iterator before the first epoch (``_check_dataloader_iterable``);
with the paper's single DataLoader worker this consumes two draws (worker base
seed and the prefetched sampler seed), emulated by ``rng_compat_draws=2``.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from .optim import stable_clip_grad_norm_


@dataclass
class FitResult:
    best_state: dict
    best_epoch: int | None
    best_score: float
    epochs_run: int
    stop_reason: str
    history: list = field(default_factory=list)


def _is_finite(value) -> bool:
    return value is not None and math.isfinite(float(value))


class _BestCheckpoint:
    """``ModelCheckpoint(mode="max", save_top_k=1)`` semantics."""

    def __init__(self):
        self.score = None
        self.epoch = None
        self.state = None

    def update(self, score, epoch, model) -> bool:
        value = float(score) if _is_finite(score) else -math.inf
        if self.state is None or value > self.score:
            self.score = value
            self.epoch = epoch
            self.state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            return True
        return False


class _EarlyStopping:
    """``EarlyStopping(mode="max", min_delta=0, check_finite=True)`` semantics."""

    def __init__(self, patience: int):
        self.patience = int(patience)
        self.best = -math.inf
        self.wait = 0

    def should_stop(self, value) -> tuple[bool, str | None]:
        if not _is_finite(value):
            return True, f"early-stopping metric is not finite ({value})"
        if float(value) > self.best:
            self.best = float(value)
            self.wait = 0
            return False, None
        self.wait += 1
        if self.wait >= self.patience:
            return True, f"no improvement in {self.wait} epochs (best {self.best:.6g})"
        return False, None


def fit(
    model: torch.nn.Module,
    loss_fn: Callable[[torch.nn.Module, dict], torch.Tensor],
    train_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    evaluate_fn: Callable[[torch.nn.Module], dict],
    *,
    epochs: int,
    checkpoint_metric: str,
    early_stop_metric: str,
    patience: int,
    grad_clip: float = 1.0,
    device: torch.device | str = "cpu",
    log_path: str | Path | None = None,
    verbose: bool = True,
    rng_compat_draws: int = 2,
) -> FitResult:
    """Train ``model`` and return the best state by ``checkpoint_metric``.

    ``loss_fn(model, batch)`` returns a scalar loss for one collated batch (the
    batch is moved to ``device`` by the caller-supplied function).
    ``evaluate_fn(model)`` returns a dict of monitor metrics that must contain
    ``checkpoint_metric`` and ``early_stop_metric``.  One JSON line per epoch
    is appended to ``log_path``.  ``rng_compat_draws`` global torch RNG draws
    are made before the first epoch to keep the original shuffle order (see the
    module docstring); pass 0 to disable.
    """
    device = torch.device(device)
    best = _BestCheckpoint()
    stopper = _EarlyStopping(patience)
    history = []
    stop_reason = "max_epochs"
    epochs_run = 0
    log_handle = Path(log_path).open("a", encoding="utf-8") if log_path is not None else None

    def log(entry):
        history.append(entry)
        if log_handle is not None:
            log_handle.write(json.dumps(entry) + "\n")
            log_handle.flush()

    for _ in range(int(rng_compat_draws)):
        torch.empty((), dtype=torch.int64).random_()

    try:
        for epoch in range(int(epochs)):
            model.train()
            started = time.time()
            losses, grad_norms = [], []
            nonfinite = None
            for batch in train_loader:
                loss = loss_fn(model, batch)
                if not bool(torch.isfinite(loss.detach()).all().item()):
                    nonfinite = "training loss became non-finite"
                    optimizer.zero_grad(set_to_none=True)
                    break
                optimizer.zero_grad()
                loss.backward()
                try:
                    total_norm, _ = stable_clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
                        max_norm=float(grad_clip) if grad_clip and grad_clip > 0 else float("inf"),
                        error_if_nonfinite=True,
                    )
                except RuntimeError:
                    nonfinite = "non-finite gradient norm"
                    optimizer.zero_grad(set_to_none=True)
                    break
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu()))
                grad_norms.append(float(total_norm))
            epochs_run = epoch + 1

            if nonfinite is not None:
                stop_reason = f"stopped_nonfinite: {nonfinite}"
                log({"epoch": epoch, "event": "stopped_nonfinite", "reason": nonfinite,
                     "train_loss": _mean(losses)})
                break

            metrics = evaluate_fn(model)
            improved = best.update(metrics[checkpoint_metric], epoch, model)
            stop, reason = stopper.should_stop(metrics[early_stop_metric])
            entry = {
                "epoch": epoch,
                "train_loss": _mean(losses),
                "grad_norm_mean": _mean(grad_norms),
                "lr": float(optimizer.param_groups[0]["lr"]),
                **{f"monitor/{key}": float(value) for key, value in metrics.items()},
                "checkpoint_improved": bool(improved),
                "early_stop_wait": int(stopper.wait),
                "seconds": round(time.time() - started, 3),
            }
            log(entry)
            if verbose:
                shown = ", ".join(f"{key}={float(value):.4f}" for key, value in metrics.items())
                print(f"[epoch {epoch}] loss={entry['train_loss']:.5f} {shown}", flush=True)
            if stop:
                stop_reason = f"early_stopping: {reason}"
                break
    finally:
        if log_handle is not None:
            log_handle.close()

    if best.state is None:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
            raise RuntimeError("training stopped before any validation and the weights are non-finite")
        best.state, best.epoch, best.score = copy.deepcopy(state), None, math.nan
    return FitResult(
        best_state=best.state,
        best_epoch=best.epoch,
        best_score=best.score,
        epochs_run=epochs_run,
        stop_reason=stop_reason,
        history=history,
    )


def _mean(values):
    return float(sum(values) / len(values)) if values else math.nan
