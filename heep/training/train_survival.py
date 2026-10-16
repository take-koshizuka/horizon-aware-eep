"""Train one DSM or DCPH run and write its prediction pickles.

Usage::

    python -m heep.training.train_survival --config configs/dsm.yaml --machine d3d \
        --seed 0 --data-dir data/prepared --out runs/d3d/dsm/h40_k3/seed0 \
        [--set target.horizon=0.08 --set model.k=1] [--device cuda]

Replaces ``scripts/train_fusiondp.py --model {dsm,dcph}`` with
``--parity-baseline {dsm_fair,dcph}`` (``src/disruption_detect/auton_survival_adapter.py``:
``train_auton_survival_model``, ``_fit_dsm`` with ``training_protocol=tls_fair``,
``_fit_dcph``, the epoch monitors ``_DsmDeadlineAurocMonitor`` and
``_DcphEpochMonitor``; ``auton-survival/.../dsm/utilities.py::train_dsm`` and
``.../cph/dcph_utilities.py::train_dcph`` as patched in the research
repository) plus the calibration / evaluation prediction dumps
(``scripts/calibrate_fusiondp_threshold.py``,
``scripts/evaluate_fusiondp_disruptionbench.py``, ``prediction_mode=survival``,
``--t-useful 0.040``).

Pipeline (both methods):

1. seed; load ``records.pkl``; split with :func:`heep.data.splits.split_shots`;
2. training and monitor datasets with the *training horizon* ``H`` as
   ``t_useful`` (a disruptive shot needs a landmark with ``R >= H``) and the
   scaler fitted on the eligible training shots;
3. survival targets per landmark (:func:`survival_targets`): residual time to
   the disruption (event) or to the end of a non-disruptive shot (censored),
   clamped to ``>= 1e-6`` s;
4. network built under ``torch.manual_seed(seed)``; AdamW (lr 1e-3, no weight
   decay) with the warm-up + cosine schedule of :mod:`heep.training.optim`
   stepped once per optimizer update; mini-batches of 50 shots; gradient-norm
   clipping 1.0 (``torch.nn.utils.clip_grad_norm_``); at most 210 epochs;
5. after every epoch: loss on the monitor split (early stopping, patience 100)
   and the monitor deadline AUROC at ``w = 40 ms`` of the horizon risk
   ``1 - S(H | z)``; checkpoint = best monitor deadline AUROC (fallback: lowest
   monitor loss);
6. predictions ``1 - S(H | z)`` of the selected checkpoint for the calibration,
   monitor and test splits with the 40 ms evaluation cohort.

DSM specifics (:func:`train_dsm`): float64 network; one unconditional Weibull
is first fitted to the training landmarks (:func:`heep.models.dsm.pretrain_weibull`,
at most 10,000 Adam steps at lr 1e-2 with the original stopping rule) and its
shape/scale initialise every component; every valid landmark is used, the loss
is averaged over time within a shot and then over shots; the exact mixture
likelihood (``elbo=False``) is optimised; the epoch shuffle uses the global
torch RNG on the shot order shuffled once with ``np.random.seed(seed)``; the
monitor is also evaluated once before the first epoch (epoch ``-1``); early
stopping counts epochs whose monitor NLL is not lower than the previous
epoch's.

DCPH specifics (:func:`train_dcph`): float32 network; risk sets are all valid
landmarks of a mini-batch of shots; batches without any disruptive landmark
are skipped (no optimizer or scheduler step); the shuffle of epoch ``e`` uses a
dedicated generator seeded with ``seed + e`` on the shot order shuffled once
with ``np.random.RandomState(seed)``; the monitor loss is the partial
likelihood over all monitor landmarks; early stopping counts epochs whose
monitor loss is not lower than the best one; each monitor evaluation and the
final model use a Breslow baseline fitted on all training landmarks.

Run directory: ``config.yaml``, ``checkpoint.pt``, ``train_log.jsonl``,
``predictions/{calibration,monitor,test}.pkl``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from heep.data.dataset import ShotDataset, collate, eligible_keys, fit_scaler
from heep.data.prepare import load_records
from heep.data.splits import split_shots
from heep.evaluation.ranking import deadline_auroc
from heep.models.dcph import BreslowBaseline, build_dcph, cox_partial_likelihood, survival_at_horizon
from heep.models.dsm import (
    build_dsm,
    dsm_timestep_nll,
    dsm_nll_shotmean,
    per_shot_mean,
    pretrain_weibull,
)
from heep.models.encoder import DEFAULT_ENCODER_CONFIG
from heep.training.optim import WarmupCosineSchedule, build_optimizer, iters_per_epoch
from heep.training.predict import PREDICTION_SPLITS, build_unrolled_item
from heep.training.train import _deep_update, _set_path, seed_everything

METHODS = ("dsm", "dcph")

#: ``lucas_processing.SURVIVAL_DURATION_EPSILON_SECONDS`` / ``auton_survival_adapter.SURVIVAL_EPS``.
SURVIVAL_EPS = 1.0e-6

DEFAULT_CONFIG = {
    "method": "dsm",
    "target": {},
    "model": {},
    "pretrain": {"iters": 10000, "lr": 1.0e-2, "threshold": 1.0e-4, "patience": 3},
    "encoder": dict(DEFAULT_ENCODER_CONFIG),
    "data": {
        "split_seed": 42,
        "calibration_fraction": 0.1,
        "monitor_fraction": 0.1,
        "test_fraction": 0.2,
        "min_len": 15,
        "max_len": 2048,
        "eval_t_useful": 0.040,
    },
    "train": {
        "lr": 1.0e-3,
        "batch_size": 50,
        "epochs": 210,
        "warmup_epochs": 10,
        "grad_clip": 1.0,
        "patience": 100,
        "monitor_deadline": 0.040,
    },
    "machines": {},
}

_DSM_MODEL_KEYS = {"k", "distribution", "temp", "discount", "elbo"}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def load_config(path, machine: str, overrides=()) -> dict:
    """Defaults <- YAML file <- ``machines.<machine>`` <- ``--set`` overrides."""
    with Path(path).open(encoding="utf-8") as handle:
        file_config = yaml.safe_load(handle) or {}
    config = _deep_update(copy.deepcopy(DEFAULT_CONFIG), file_config)
    _deep_update(config, (config.get("machines") or {}).get(machine) or {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_path(config, key.strip(), yaml.safe_load(raw))
    config.pop("machines", None)
    config["machine"] = machine
    method = config["method"]
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    target = dict(config["target"])
    horizon = float(target.pop("horizon"))
    if target:
        raise ValueError(f"unknown target options: {sorted(target)}")
    if not horizon > 0:
        raise ValueError("target.horizon must be positive")
    model = dict(config.get("model") or {})
    unknown = set(model) - (_DSM_MODEL_KEYS if method == "dsm" else set())
    if unknown:
        raise ValueError(f"unknown {method} model options: {sorted(unknown)}")
    if method == "dcph":
        config.pop("pretrain", None)
    return config


# ---------------------------------------------------------------------------
# survival targets and datasets
# ---------------------------------------------------------------------------
def survival_targets(time, time_until_disrupt, label, eps: float = SURVIVAL_EPS):
    """Per-landmark residual time, monitor warning time and event flag of one shot.

    Port of ``fusion-dp/datamodules/lucas_processing.py::survival_targets_for_shot``
    followed by the conversion of ``auton_survival_adapter._dataset_to_split``:

    * disruptive shot: ``event_time = max_t (time_t + ttd_t)`` over finite
      ``ttd`` (float32), duration ``event_time - time`` (float32), event 1;
    * non-disruptive shot: duration ``time[-1] - time`` (float32), event 0;
    * float32 clamp at ``eps``.

    Returns ``(durations, warning, events)`` as float64 arrays, where
    ``durations = max(float64(d32), eps)`` are the training targets and
    ``warning = float64(d32)`` is the remaining time the original epoch monitor
    used for the deadline eligibility of disruptive landmarks.
    """
    times = np.asarray(time, dtype=np.float32).reshape(-1)
    if times.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    if int(label) > 0:
        ttd = np.asarray(time_until_disrupt, dtype=np.float32).reshape(-1)
        finite = np.isfinite(ttd)
        if finite.any():
            event_time = np.float32(np.nanmax(times[finite] + ttd[finite]))
        else:
            event_time = np.float32(times[-1])
        durations = event_time - times
        events = np.ones_like(durations, dtype=np.float32)
    else:
        durations = np.float32(times[-1]) - times
        events = np.zeros_like(durations, dtype=np.float32)
    durations = np.maximum(durations.astype(np.float32, copy=False), np.float32(eps))
    warning = durations.astype(np.float64)
    training = np.maximum(warning, float(eps))
    return training, warning, (events.astype(np.float64) > 0.5).astype(np.float64)


class SurvivalShots(Dataset):
    """A :class:`ShotDataset` whose items also carry ``durations`` and ``events``."""

    def __init__(self, shots: ShotDataset):
        self.shots = shots
        self.durations, self.warnings, self.events = [], [], []
        for index in range(len(shots)):
            durations, warning, events = survival_targets(
                shots.times[index].numpy(), shots.time_until_disrupts[index].numpy(), shots.labels[index]
            )
            self.durations.append(torch.from_numpy(durations))
            self.warnings.append(warning)
            self.events.append(torch.from_numpy(events))

    @property
    def labels(self):
        return self.shots.labels

    def __len__(self) -> int:
        return len(self.shots)

    def __getitem__(self, index: int) -> dict:
        item = dict(self.shots[index])
        item["durations"] = self.durations[index]
        item["events"] = self.events[index]
        return item


def survival_collate(batch) -> dict:
    """:func:`heep.data.dataset.collate` plus ``durations``/``events`` ``[B, T]`` (NaN padded, float64)."""
    output = collate(batch)
    for key in ("durations", "events"):
        output[key] = torch.nn.utils.rnn.pad_sequence(
            [item[key] for item in batch], batch_first=True, padding_value=float("nan")
        )
    return output


def _padded(sequences, order) -> torch.Tensor:
    """``[N, T_max]`` float64 matrix of ``sequences[order]`` padded with NaN."""
    width = max(int(len(sequences[i])) for i in order)
    output = torch.full((len(order), width), float("nan"), dtype=torch.float64)
    for row, index in enumerate(order):
        values = sequences[index]
        output[row, : len(values)] = values
    return output


def _batches(dataset, order, batch_size):
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        if len(indices):
            yield survival_collate([dataset[int(i)] for i in indices])


# ---------------------------------------------------------------------------
# monitor
# ---------------------------------------------------------------------------
def survival_monitor_score(risks, warnings, labels, deadline: float = 0.040):
    """Monitor deadline AUROC of horizon-risk sequences (``None`` if invalid).

    Port of ``_DsmDeadlineAurocMonitor.__call__`` / ``_DcphEpochMonitor.__call__``
    (``metric = deadline_auroc``): the score is discarded when fewer than 99.9%
    of the monitor risks are finite, when their standard deviation is
    ``<= 1e-12`` or when the AUROC is not finite.  Disruptive landmarks are
    eligible when their survival residual time is ``>= deadline``.
    """
    flat = np.concatenate([np.asarray(r, dtype=float) for r in risks]) if risks else np.empty(0)
    finite = np.isfinite(flat)
    finite_fraction = float(np.mean(finite)) if flat.size else 0.0
    finite_std = float(np.std(flat[finite])) if finite.any() else 0.0
    unrolled = {}
    for index, (risk, warning, label) in enumerate(zip(risks, warnings, labels)):
        label = int(label)
        remaining = np.asarray(warning, dtype=float) if label else np.full(len(risk), np.inf)
        unrolled[index] = {
            "proba_shot": np.asarray(risk, dtype=float),
            "warning_time_until_disrupt": remaining,
            "time_until_disrupt": remaining,
            "label_shot": label,
        }
    raw = deadline_auroc(unrolled, w=float(deadline))
    score = raw
    if finite_fraction < 0.999 or finite_std <= 1.0e-12 or raw is None or not math.isfinite(float(raw)):
        score = None
    details = {"raw_auroc": _jsonable(raw), "finite_prediction_fraction": finite_fraction,
               "finite_prediction_std": finite_std}
    return score, details


class _Selection:
    """Checkpoint selection of ``train_dsm``/``train_dcph``.

    Best monitor score (strictly greater, finite scores only); if no finite
    score was ever produced, the epoch with the lowest finite monitor loss
    (first one on ties).
    """

    def __init__(self):
        self.monitor_state = None
        self.monitor_score = None
        self.monitor_epoch = None
        self.loss_state = None
        self.loss_value = None
        self.loss_epoch = None

    @staticmethod
    def _copy(model):
        return copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    def record_monitor(self, model, epoch, score) -> bool:
        if score is None:
            return False
        if self.monitor_score is None or float(score) > self.monitor_score:
            self.monitor_score = float(score)
            self.monitor_epoch = int(epoch)
            self.monitor_state = self._copy(model)
            return True
        return False

    def record_loss(self, model, epoch, value) -> None:
        if value is None or not math.isfinite(float(value)):
            return
        if self.loss_value is None or float(value) < self.loss_value:
            self.loss_value = float(value)
            self.loss_epoch = int(epoch)
            self.loss_state = self._copy(model)

    def select(self, model) -> dict:
        if self.monitor_state is not None:
            model.load_state_dict(self.monitor_state)
            return {"monitor": "deadline_auroc", "best_epoch": self.monitor_epoch,
                    "best_score": self.monitor_score}
        if self.loss_state is not None:
            model.load_state_dict(self.loss_state)
            return {"monitor": "monitor_loss", "best_epoch": self.loss_epoch,
                    "best_score": self.loss_value}
        return {"monitor": "none", "best_epoch": None, "best_score": None}


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _clip(model, grad_clip):
    max_norm = float("inf") if grad_clip is None or float(grad_clip) <= 0 else float(grad_clip)
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm, error_if_nonfinite=True)


def _make_optimization(model, n_train, train_cfg):
    optimizer = build_optimizer(model, float(train_cfg["lr"]))
    scheduler = WarmupCosineSchedule(
        optimizer,
        iters_per_epoch=iters_per_epoch(n_train, int(train_cfg["batch_size"])),
        epochs=int(train_cfg["epochs"]),
        warmup_epochs=int(train_cfg["warmup_epochs"]),
    )
    return optimizer, scheduler


# ---------------------------------------------------------------------------
# DSM
# ---------------------------------------------------------------------------
@torch.no_grad()
def dsm_monitor_pass(model, dataset: SurvivalShots, horizon, device, batch_size=50):
    """Monitor NLL (exact mixture likelihood) and float64 horizon risks of every shot."""
    was_training = model.training
    model.eval()
    means, has_valid, risks = [], [], []
    try:
        for batch in _batches(dataset, np.arange(len(dataset)), batch_size):
            x = batch["x"].to(device=device, dtype=torch.float64)
            lengths = batch["lengths"].to(device)
            shape, scale, logits = model(x, lengths)
            per_t, valid = dsm_timestep_nll(shape, scale, logits, batch["durations"].to(device),
                                            batch["events"].to(device), batch["mask"].to(device),
                                            elbo=False, discount=model.discount)
            shot_means, ok = per_shot_mean(per_t, valid)
            means.append(shot_means.cpu())
            has_valid.append(ok.cpu())
            log_s = model.log_survival_from_parameters(shape, scale, logits, horizon)
            risk = np.clip(1.0 - np.exp(log_s.cpu().numpy().astype("float64")), 0.0, 1.0)
            for row, length in enumerate(batch["lengths"].tolist()):
                risks.append(risk[row, :length])
    finally:
        model.train(was_training)
    means = torch.cat(means)
    has_valid = torch.cat(has_valid)
    loss = float(means[has_valid].mean()) if bool(has_valid.any()) else 0.0
    return loss, risks


def train_dsm(model, train_set: SurvivalShots, monitor_set: SurvivalShots, *, seed: int, horizon: float,
              train_cfg: dict, pretrain_cfg: dict, elbo: bool = False, device="cpu", monitor: bool = True,
              log=None, verbose: bool = True) -> dict:
    """Pretrain + train a float64 :class:`heep.models.dsm.DSMNetwork` in place.

    ``model`` must have been built right after ``torch.manual_seed(seed)``.
    Returns a summary dict (``best_epoch``, ``best_score``, ``stop_reason``,
    ``pretraining``...).  ``monitor=False`` disables the deadline-AUROC
    monitor (selection then uses the monitor loss), as in auton-survival
    without ``epoch_callback``.
    """
    device = torch.device(device)
    log = log or (lambda entry: None)
    batch_size = int(train_cfg["batch_size"])
    deadline = float(train_cfg.get("monitor_deadline", 0.040))
    patience = int(train_cfg["patience"])

    # PrefixDeepSurvivalMachines._preprocess_training_data: one numpy shuffle.
    order = list(range(len(train_set)))
    np.random.seed(int(seed))
    np.random.shuffle(order)
    order = np.asarray(order, dtype=np.int64)

    # train_dsm: reseed, float64, pretraining (consumes the torch RNG as the original).
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model.double().to(device)
    shape, scale, pretraining = pretrain_weibull(
        _padded(train_set.durations, order), _padded(train_set.events, order),
        _padded(monitor_set.durations, range(len(monitor_set))),
        _padded(monitor_set.events, range(len(monitor_set))),
        n_iter=int(pretrain_cfg["iters"]), lr=float(pretrain_cfg["lr"]),
        threshold=float(pretrain_cfg["threshold"]), patience=int(pretrain_cfg["patience"]),
        grad_clip=train_cfg.get("grad_clip"), device=device,
    )
    model.fill_distribution(shape, scale)
    log({"event": "pretraining", **{k: _jsonable(v) for k, v in pretraining.items() if k != "validation_loss"},
         "final_validation_loss": _jsonable(pretraining["validation_loss"][-1]) if pretraining["validation_loss"] else None})
    optimizer, scheduler = _make_optimization(model, len(train_set), train_cfg)
    selection = _Selection()

    def run_monitor(epoch, train_loss, validation_loss, risks):
        if not monitor:
            return None, {}
        score, details = survival_monitor_score(risks, [monitor_set.warnings[i] for i in range(len(monitor_set))],
                                                monitor_set.labels, deadline)
        selection.record_monitor(model, epoch, score)
        return score, details

    _, risks = dsm_monitor_pass(model, monitor_set, horizon, device, batch_size) if monitor else (None, None)
    score, details = run_monitor(-1, None, None, risks)
    log({"epoch": -1, "monitor/deadline_auroc": _jsonable(score), **details})
    stop_reason = "max_epochs"
    epochs_run = 0
    if pretraining["stop_reason"] == "nonfinite":
        stop_reason = "stopped_nonfinite: pretraining"
    else:
        old_cost = math.inf
        patience_counter = 0
        n = len(train_set)
        for epoch in range(int(train_cfg["epochs"])):
            permutation = torch.randperm(n, device=device).cpu().numpy()
            epoch_order = order[permutation]
            n_batches = int(n / batch_size) + 1
            losses = []
            nonfinite = None
            for j in range(n_batches):
                indices = epoch_order[j * batch_size : (j + 1) * batch_size]
                if len(indices) == 0:
                    continue
                batch = survival_collate([train_set[int(i)] for i in indices])
                optimizer.zero_grad()
                shape_, scale_, logits = model(batch["x"].to(device=device, dtype=torch.float64),
                                               batch["lengths"].to(device))
                loss = dsm_nll_shotmean(shape_, scale_, logits, batch["durations"].to(device),
                                        batch["events"].to(device), batch["mask"].to(device),
                                        elbo=elbo, discount=model.discount)
                if not bool(torch.isfinite(loss).all().item()):
                    nonfinite = "training loss became non-finite"
                    break
                loss.backward()
                try:
                    _clip(model, train_cfg.get("grad_clip"))
                except RuntimeError:
                    nonfinite = "gradients became non-finite"
                    break
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu()))
            if nonfinite is not None:
                optimizer.zero_grad(set_to_none=True)
                stop_reason = f"stopped_nonfinite: {nonfinite}"
                log({"epoch": epoch, "event": "stopped_nonfinite", "reason": nonfinite})
                break
            epochs_run = epoch + 1
            validation_loss, risks = dsm_monitor_pass(model, monitor_set, horizon, device, batch_size)
            if not math.isfinite(validation_loss):
                stop_reason = "stopped_nonfinite: monitor loss"
                log({"epoch": epoch, "event": "stopped_nonfinite", "reason": "monitor loss"})
                break
            train_loss = float(np.mean(losses)) if losses else None
            selection.record_loss(model, epoch, validation_loss)
            score, details = run_monitor(epoch, train_loss, validation_loss, risks)
            entry = {"epoch": epoch, "train_loss": train_loss, "monitor_loss": validation_loss,
                     "monitor/deadline_auroc": _jsonable(score), **details,
                     "lr": float(optimizer.param_groups[0]["lr"])}
            if validation_loss >= old_cost:
                patience_counter += 1
            else:
                patience_counter = 0
            entry["early_stop_wait"] = patience_counter
            log(entry)
            if verbose:
                print(f"[dsm epoch {epoch}] loss={train_loss:.5f} monitor_nll={validation_loss:.5f} "
                      f"deadline_auroc={score}", flush=True)
            if patience_counter >= patience:
                stop_reason = f"early_stopping: monitor loss did not decrease for {patience_counter} epochs"
                break
            old_cost = validation_loss
    chosen = selection.select(model)
    return {**chosen, "stop_reason": stop_reason, "epochs_run": epochs_run, "pretraining": {
        k: _jsonable(v) for k, v in pretraining.items() if k != "validation_loss"}}


# ---------------------------------------------------------------------------
# DCPH
# ---------------------------------------------------------------------------
@torch.no_grad()
def dcph_scores(model, dataset: SurvivalShots, device, batch_size=50):
    """Float32 log-risk sequence of every shot (dataset order), eval mode."""
    was_training = model.training
    model.eval()
    output = []
    try:
        for batch in _batches(dataset, np.arange(len(dataset)), batch_size):
            scores = model(batch["x"].to(device=device, dtype=torch.float32), batch["lengths"].to(device))
            scores = scores.detach().cpu().numpy()
            for row, length in enumerate(batch["lengths"].tolist()):
                output.append(scores[row, :length])
    finally:
        model.train(was_training)
    return output


def fit_breslow(model, dataset: SurvivalShots, device, batch_size=50) -> BreslowBaseline:
    """Breslow baseline on every landmark of ``dataset`` (``_fit_prefix_dcph_breslow``)."""
    scores = np.concatenate(dcph_scores(model, dataset, device, batch_size)).astype("float64")
    durations = np.concatenate([d.numpy() for d in dataset.durations])
    events = np.concatenate([e.numpy() for e in dataset.events])
    return BreslowBaseline.fit(scores, events, durations)


def dcph_monitor_loss(score_sequences, dataset: SurvivalShots) -> float:
    """Partial likelihood over all monitor landmarks (``_prefix_dcph_partial_likelihood``)."""
    scores = torch.from_numpy(np.concatenate(score_sequences).astype("float64"))
    durations = torch.from_numpy(np.concatenate([d.numpy() for d in dataset.durations]))
    events = torch.from_numpy(np.concatenate([e.numpy() for e in dataset.events]))
    return float(cox_partial_likelihood(scores, durations, events, reduction="mean_events"))


def train_dcph(model, train_set: SurvivalShots, monitor_set: SurvivalShots, *, seed: int, horizon: float,
               train_cfg: dict, device="cpu", monitor: bool = True, log=None, verbose: bool = True):
    """Train a float32 :class:`heep.models.dcph.DCPHNetwork` in place.

    Returns ``(summary, baseline)`` where ``baseline`` is the Breslow baseline
    of the selected checkpoint on the training landmarks.
    """
    device = torch.device(device)
    log = log or (lambda entry: None)
    batch_size = max(1, int(train_cfg["batch_size"]))
    deadline = float(train_cfg.get("monitor_deadline", 0.040))
    patience = int(train_cfg["patience"])

    # PrefixDeepCoxPH._preprocess_training_data
    order = np.arange(len(train_set))
    np.random.RandomState(int(seed)).shuffle(order)
    # train_dcph
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model.float().to(device)
    optimizer, scheduler = _make_optimization(model, len(train_set), train_cfg)
    selection = _Selection()
    warnings = [monitor_set.warnings[i] for i in range(len(monitor_set))]

    best_validation = math.inf
    patience_counter = 0
    stop_reason = "max_epochs"
    epochs_run = 0
    n = len(train_set)
    for epoch in range(int(train_cfg["epochs"])):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + epoch)
        epoch_order = order[torch.randperm(n, generator=generator).numpy()]
        losses, skipped, nonfinite = [], 0, None
        for start in range(0, n, batch_size):
            indices = epoch_order[start : start + batch_size]
            if len(indices) == 0:
                continue
            batch = survival_collate([train_set[int(i)] for i in indices])
            mask = batch["mask"]
            durations = batch["durations"][mask].to(device=device, dtype=torch.float32)
            events = batch["events"][mask].to(device=device, dtype=torch.float32)
            if not bool((events > 0.5).any().item()):
                skipped += 1
                continue
            optimizer.zero_grad()
            scores = model(batch["x"].to(device=device, dtype=torch.float32), batch["lengths"].to(device))
            loss = cox_partial_likelihood(scores[mask.to(device)], durations, events, reduction="mean_events")
            if not bool(torch.isfinite(loss).all().item()):
                nonfinite = "training loss became non-finite"
                break
            loss.backward()
            try:
                _clip(model, train_cfg.get("grad_clip"))
            except RuntimeError:
                nonfinite = "gradients became non-finite"
                break
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        if nonfinite is not None:
            optimizer.zero_grad(set_to_none=True)
            stop_reason = f"stopped_nonfinite: {nonfinite}"
            log({"epoch": epoch, "event": "stopped_nonfinite", "reason": nonfinite})
            break
        if not losses:
            raise ValueError("DCPH epoch contains no batch with observed events")
        epochs_run = epoch + 1
        monitor_scores = dcph_scores(model, monitor_set, device, batch_size)
        validation_loss = dcph_monitor_loss(monitor_scores, monitor_set)
        if not math.isfinite(validation_loss):
            stop_reason = "stopped_nonfinite: monitor loss"
            log({"epoch": epoch, "event": "stopped_nonfinite", "reason": "monitor loss"})
            break
        train_loss = float(np.mean(losses))
        selection.record_loss(model, epoch, validation_loss)
        score, details = None, {}
        if monitor:
            try:
                baseline = fit_breslow(model, train_set, device, batch_size)
                risks = [np.clip(1.0 - survival_at_horizon(s, baseline, horizon), 0.0, 1.0)
                         for s in monitor_scores]
                score, details = survival_monitor_score(risks, warnings, monitor_set.labels, deadline)
            except Exception as exc:  # the original monitor reports failures as a missing score
                score, details = None, {"error": f"{type(exc).__name__}: {exc}"}
            selection.record_monitor(model, epoch, score)
        if validation_loss >= best_validation:
            patience_counter += 1
        else:
            best_validation = validation_loss
            patience_counter = 0
        log({"epoch": epoch, "train_loss": train_loss, "monitor_loss": validation_loss,
             "skipped_no_event_batches": skipped, "monitor/deadline_auroc": _jsonable(score), **details,
             "lr": float(optimizer.param_groups[0]["lr"]), "early_stop_wait": patience_counter})
        if verbose:
            print(f"[dcph epoch {epoch}] loss={train_loss:.5f} monitor_pll={validation_loss:.5f} "
                  f"deadline_auroc={score}", flush=True)
        if patience_counter >= patience:
            stop_reason = f"early_stopping: monitor loss did not improve for {patience_counter} epochs"
            break
    chosen = selection.select(model)
    baseline = fit_breslow(model, train_set, device, batch_size)
    return {**chosen, "stop_reason": stop_reason, "epochs_run": epochs_run}, baseline


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------
def _prediction_horizon(horizon: float) -> float:
    """``AutonSurvivalModel.predict_survival_curve`` passes ``H`` through a float32 tensor."""
    return max(float(np.float32(horizon)), SURVIVAL_EPS)


def _float32_risk(survival) -> np.ndarray:
    """``(1 - clip(S, 0, 1)).clamp(0, 1)`` computed on a float32 tensor, returned as float64."""
    s32 = torch.as_tensor(np.clip(np.asarray(survival, dtype=np.float64), 0.0, 1.0), dtype=torch.float32)
    return (1.0 - s32).clamp(0.0, 1.0).numpy().astype(float)


@torch.no_grad()
def alarm_scores(model, method, x, lengths, *, horizon, baseline=None) -> np.ndarray:
    """Alarm score ``1 - S(H | z)`` ``[B, T]`` as written to the prediction pickles.

    Reproduces the evaluation path of the research code
    (``AutonSurvivalModel.predict_risk_horizon``): ``H`` rounded to float32,
    survival clipped to ``[0, 1]`` and ``1 - S`` computed in float32.
    """
    horizon = _prediction_horizon(horizon)
    if method == "dsm":
        log_s = model.log_survival(x.to(dtype=torch.float64), lengths, horizon)
        survival = np.exp(log_s.detach().cpu().numpy().astype("float64"))
    elif method == "dcph":
        scores = model(x.to(dtype=torch.float32), lengths).detach().cpu().numpy()
        survival = survival_at_horizon(scores, baseline, horizon)
    else:
        raise ValueError(f"unknown method {method!r}")
    return _float32_risk(survival)


@torch.no_grad()
def predict_survival_unrolled(model, method, dataset: ShotDataset, records, *, horizon, baseline=None,
                              device="cpu", batch_size=50) -> dict:
    """Unrolled predictions of every shot of ``dataset`` (``heep.training.predict`` format)."""
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    output, offset = {}, 0
    try:
        for batch in loader:
            scores = alarm_scores(model, method, batch["x"].to(device), batch["lengths"].to(device),
                                  horizon=horizon, baseline=baseline)
            for row, length in enumerate(batch["lengths"].tolist()):
                item = dataset[offset + row]
                record = records[item["key"]]
                shot_id = str(record["shot_id"])
                if shot_id in output:
                    raise ValueError(f"duplicate shot id {shot_id}")
                output[shot_id] = build_unrolled_item(record, scores[row, :length], item["label"],
                                                      item["onset"], item["deadline"], length)
            offset += len(batch["lengths"])
    finally:
        model.train(was_training)
    return output


def write_survival_predictions(model, method, records, splits, run_dir, *, horizon, baseline=None,
                               eval_t_useful=0.040, device="cpu", batch_size=50, min_len=15,
                               max_len=2048) -> dict:
    """Write ``predictions/{calibration,monitor,test}.pkl`` (40 ms evaluation cohort)."""
    scaler = fit_scaler(records, splits["train"], t_useful=eval_t_useful, min_len=min_len, max_len=max_len)
    directory = Path(run_dir) / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in PREDICTION_SPLITS:
        dataset = ShotDataset(records, splits[split], scaler, t_useful=eval_t_useful,
                              min_len=min_len, max_len=max_len)
        unrolled = predict_survival_unrolled(model, method, dataset, records, horizon=horizon,
                                             baseline=baseline, device=device, batch_size=batch_size)
        path = directory / f"{split}.pkl"
        with path.open("wb") as handle:
            pickle.dump(unrolled, handle, protocol=pickle.HIGHEST_PROTOCOL)
        paths[split] = path
    return paths


def build_model(method, input_dim, config):
    if method == "dsm":
        return build_dsm(input_dim, config["encoder"],
                         {k: v for k, v in (config.get("model") or {}).items() if k != "elbo"})
    return build_dcph(input_dim, config["encoder"])


def load_checkpoint(path, device="cpu"):
    """Return ``(model, baseline, checkpoint)`` from a ``checkpoint.pt`` of this module."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = {"encoder": checkpoint["encoder"], "model": checkpoint.get("model") or {}}
    model = build_model(checkpoint["method"], checkpoint["input_dim"], config)
    model = model.double() if checkpoint["method"] == "dsm" else model.float()
    model.load_state_dict(checkpoint["state_dict"])
    baseline = None
    if checkpoint.get("baseline") is not None:
        baseline = BreslowBaseline.from_state_dict(checkpoint["baseline"])
    return model.to(device).eval(), baseline, checkpoint


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def run(config: dict, *, seed: int, data_dir, out, device=None, predict=True, verbose=True) -> dict:
    """Train one DSM/DCPH run described by a loaded config; return a summary dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    method, machine = config["method"], config["machine"]
    data_cfg, train_cfg = config["data"], config["train"]
    horizon = float(config["target"]["horizon"])

    seed_everything(int(seed))
    torch.set_float32_matmul_precision("high")

    records = load_records(data_dir, machine)
    splits = split_shots(records, seed=int(data_cfg["split_seed"]),
                         calibration=float(data_cfg["calibration_fraction"]),
                         monitor=float(data_cfg["monitor_fraction"]),
                         test=float(data_cfg["test_fraction"]), machine=machine)
    limits = {"min_len": int(data_cfg["min_len"]), "max_len": int(data_cfg["max_len"])}
    scaler = fit_scaler(records, splits["train"], t_useful=horizon, **limits)
    train_set = SurvivalShots(ShotDataset(records, splits["train"], scaler, t_useful=horizon, **limits))
    monitor_set = SurvivalShots(ShotDataset(records, splits["monitor"], scaler, t_useful=horizon, **limits))
    input_dim = int(train_set.shots.xs[0].shape[1])

    # _gen_torch_model: np/torch seeds right before the network is built.
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    model = build_model(method, input_dim, config)

    resolved = copy.deepcopy(config)
    resolved["seed"] = int(seed)
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    log_path = out / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    def log(entry):
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({k: _jsonable(v) for k, v in entry.items()}) + "\n")

    log({"event": "start", "method": method, "machine": machine, "seed": int(seed), "device": str(device),
         "horizon": horizon, "split_sizes": {name: len(keys) for name, keys in splits.items()},
         "train_shots": len(train_set), "monitor_shots": len(monitor_set), "input_dim": input_dim,
         "parameters": int(sum(p.numel() for p in model.parameters()))})

    baseline = None
    if method == "dsm":
        summary = train_dsm(model, train_set, monitor_set, seed=int(seed), horizon=horizon,
                            train_cfg=train_cfg, pretrain_cfg=config["pretrain"],
                            elbo=bool((config.get("model") or {}).get("elbo", False)),
                            device=device, log=log, verbose=verbose)
    else:
        summary, baseline = train_dcph(model, train_set, monitor_set, seed=int(seed), horizon=horizon,
                                       train_cfg=train_cfg, device=device, log=log, verbose=verbose)

    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "method": method, "machine": machine, "seed": int(seed), "input_dim": input_dim,
        "encoder": dict(config["encoder"]), "model": dict(config.get("model") or {}),
        "horizon": horizon, "baseline": None if baseline is None else baseline.state_dict(),
        "checkpoint_metric": "monitor deadline_auroc (w=40 ms) of 1 - S(H|z)", **summary,
    }, out / "checkpoint.pt")

    prediction_paths = {}
    if predict:
        prediction_paths = write_survival_predictions(
            model, method, records, splits, out, horizon=horizon, baseline=baseline,
            eval_t_useful=float(data_cfg["eval_t_useful"]), device=device,
            batch_size=int(train_cfg["batch_size"]), **limits)
    result = {
        "event": "end", **summary,
        "eval_cohort_shots": {
            name: len(eligible_keys(records, splits[name], t_useful=float(data_cfg["eval_t_useful"]), **limits))
            for name in PREDICTION_SPLITS
        },
        "predictions": {name: str(path) for name, path in prediction_paths.items()},
    }
    log(result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train one DSM / DCPH run.")
    parser.add_argument("--config", required=True, help="YAML config (configs/dsm.yaml or configs/dcph.yaml)")
    parser.add_argument("--machine", required=True, choices=["d3d", "cmod", "east"])
    parser.add_argument("--seed", type=int, required=True, help="training seed (the split seed is fixed)")
    parser.add_argument("--data-dir", required=True, help="prepared data root (<dir>/<machine>/records.pkl)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. target.horizon=0.08 or model.k=1")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.machine, args.overrides)
    summary = run(config, seed=args.seed, data_dir=args.data_dir, out=args.out, device=args.device)
    print(json.dumps({k: _jsonable(v) for k, v in summary.items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
