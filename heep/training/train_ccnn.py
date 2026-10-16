"""Train one CCNN (binary shot classification, "BC") run and write prefix-final predictions.

Usage::

    python -m heep.training.train_ccnn --config configs/ccnn.yaml --machine d3d \
        --seed 0 --data-dir data/prepared --out runs/d3d/ccnn/h120/seed0 [--horizon-ms 120]

Replaces the ``METHOD=ccnn`` branch of ``scripts/run_d3d_gru_train.sh``
(``experiment=<m>_binary_lead_time model=binary_lead_time
model.prefix_deadline_monitor=true``), i.e. ``scripts/train_fusiondp.py
--model ccnn --loss-type binary --prefix-deadline-monitor`` with
``scripts/paper_revision/ccnn_protocol.py`` (``LeadCutoffDataModule``,
``PrefixDeadlineAUROC``), followed by the ``prediction_mode=prefix_final``
calibration/evaluation dumps (``scripts/calibrate_fusiondp_threshold.py``,
``scripts/evaluate_fusiondp_disruptionbench.py``, ``--t-useful 0.040``).

Protocol (checked against the 30 resolved CCNN configs of the paper, see
``docs/ccnn.md``):

1. seed ``random``/``numpy``/``torch``; load ``records.pkl``; fixed split
   (seed 42); scaler fitted on the training shots eligible under the training
   horizon ``H`` (``t_useful = H``);
2. training set: every eligible training shot, **disruptive shots truncated
   after their last sample with time-to-disruption ``>= H``**
   (``TrainPositiveLeadCutoff``); non-disruptive shots are kept whole (no
   random clipping: ``dataset.augment=false``, ``end_cutoff_timesteps=0``);
   monitor set: the monitor split under ``t_useful = H``, untruncated;
3. network :class:`heep.models.ccnn.CCNN`; the kernel length is fixed by a
   no-grad, eval-mode forward of the first monitor batch, reproducing
   Lightning's sanity check (RNG state isolated as in Lightning);
4. loss ``BCEWithLogits(pos_weight=1)`` of the shot logit (masked time average)
   against the shot label; AdamW lr 1e-3, weight decay 0, linear warm-up (10
   epochs) + cosine, batches of 50 shuffled shots, gradient-norm clip 1.0,
   at most 210 epochs (:mod:`heep.training.optim`, :mod:`heep.training.loop`);
5. after every epoch: monitor-split deadline AUROC at ``w = 40 ms`` of the
   **prefix-final** scores; it is both the checkpoint metric and the
   early-stopping metric (patience 100);
6. the best checkpoint writes ``predictions/{calibration,monitor,test}.pkl`` with
   prefix-final scores for the 40 ms evaluation cohort
   (:func:`heep.training.predict.write_predictions`).

Run directory: ``config.yaml``, ``checkpoint.pt``, ``train_log.jsonl``,
``predictions/*.pkl``.  Config overrides: ``--set train.epochs=1`` (YAML
values); ``machines.<machine>`` is merged before the overrides.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from heep.data.dataset import ShotDataset, collate, eligible_keys, fit_scaler
from heep.data.prepare import load_records
from heep.data.splits import split_shots
from heep.models.ccnn import (
    DEFAULT_CCNN_CONFIG,
    MIN_PREFIX_LENGTH,
    PREFIX_BATCH_SIZE,
    CCNNClassifier,
)
from heep.training.loop import fit
from heep.training.monitor import monitor_metrics
from heep.training.optim import WarmupCosineSchedule, build_optimizer, iters_per_epoch
from heep.training.predict import write_predictions
from heep.training.train import seed_everything

METHOD = "ccnn"

DEFAULT_CONFIG = {
    "method": METHOD,
    "target": {"horizon": None},
    "network": dict(DEFAULT_CCNN_CONFIG),
    "inference": {
        "min_prefix_length": MIN_PREFIX_LENGTH,
        "prefix_batch_size": PREFIX_BATCH_SIZE,
    },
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
        "pos_weight": 1.0,
    },
    "machines": {},
}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def _merge(base: dict, update: dict) -> dict:
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(path, machine: str, overrides=(), horizon_ms=None) -> dict:
    """Defaults <- YAML file <- ``machines.<machine>`` <- ``--set`` <- ``--horizon-ms``."""
    file_config = {}
    if path is not None:
        with Path(path).open(encoding="utf-8") as handle:
            file_config = yaml.safe_load(handle) or {}
    config = _merge(copy.deepcopy(DEFAULT_CONFIG), file_config)
    _merge(config, (config.get("machines") or {}).get(machine) or {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = config
        keys = key.strip().split(".")
        for part in keys[:-1]:
            node = node.setdefault(part, {})
        node[keys[-1]] = yaml.safe_load(raw)
    if horizon_ms is not None:
        config["target"]["horizon"] = float(horizon_ms) / 1000.0
    config.pop("machines", None)
    config["machine"] = machine
    if config.get("method", METHOD) != METHOD:
        raise ValueError(f"config method must be {METHOD!r}, got {config.get('method')!r}")
    horizon = config["target"].get("horizon")
    if horizon is None or not float(horizon) > 0:
        raise ValueError("target.horizon (training horizon H in seconds) must be set and positive")
    config["target"]["horizon"] = float(horizon)
    unknown = set(config["target"]) - {"horizon"}
    if unknown:
        raise ValueError(f"unknown target options for ccnn: {sorted(unknown)}")
    return config


# ---------------------------------------------------------------------------
# pieces of the training run
# ---------------------------------------------------------------------------
def make_loss_fn(device, pos_weight: float = 1.0):
    """Shot-level ``BCEWithLogitsLoss(pos_weight)`` (``ClassificationWrapper._shot_loss``)."""
    weight = torch.tensor(float(pos_weight), dtype=torch.float, device=device)

    def loss_fn(model, batch):
        logits = model(batch["x"].to(device), batch["lengths"].to(device)).view(-1)
        labels = batch["labels"].to(device).float().view(-1)
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)

    return loss_fn


def sanity_forward(model: CCNNClassifier, dataset, batch_size: int, device) -> int:
    """Fix the CCNN kernel length with the first monitor batch, as Lightning's sanity check did.

    In the original runs the first network call was ``Trainer.fit``'s sanity
    check: ``validation_step`` on the first validation (monitor) batch, model
    in eval mode, under ``torch.no_grad`` and ``isolate_rng``.  That call set
    every ``SeparableFlexConv.train_length`` to the padded batch length and
    applied the Chang initialisation.  Returns the kernel train length.
    """
    if len(dataset) == 0:
        raise ValueError("the monitor split has no eligible shots")
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)))
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(batch["x"].to(device), batch["lengths"].to(device))
        finally:
            model.train(was_training)
    return model.network.kernel_train_length


def build_model(input_dim: int, config: dict) -> CCNNClassifier:
    inference = config.get("inference") or {}
    return CCNNClassifier(
        input_dim,
        config.get("network"),
        min_prefix_length=int(inference.get("min_prefix_length", MIN_PREFIX_LENGTH)),
        prefix_batch_size=int(inference.get("prefix_batch_size", PREFIX_BATCH_SIZE)),
    )


def load_model(checkpoint, device="cpu") -> CCNNClassifier:
    """Rebuild a trained :class:`CCNNClassifier` from ``checkpoint.pt`` (path, run dir or dict).

    The kernel length (``train_length``) and Chang-initialisation flags are
    buffers of the state dict, so no sanity forward is needed.
    """
    if not isinstance(checkpoint, dict):
        path = Path(checkpoint)
        if path.is_dir():
            path = path / "checkpoint.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(int(checkpoint["input_dim"]), {
        "network": checkpoint["network"], "inference": checkpoint["inference"],
    })
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def run(config: dict, *, seed: int, data_dir, out, device=None, predict=True, verbose=True) -> dict:
    """Train one CCNN run described by a loaded config; return a summary dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    machine = config["machine"]
    data_cfg, train_cfg = config["data"], config["train"]
    horizon = float(config["target"]["horizon"])

    seed_everything(int(seed))
    torch.set_float32_matmul_precision("high")

    records = load_records(data_dir, machine)
    splits = split_shots(
        records,
        seed=int(data_cfg["split_seed"]),
        calibration=float(data_cfg["calibration_fraction"]),
        monitor=float(data_cfg["monitor_fraction"]),
        test=float(data_cfg["test_fraction"]),
        machine=machine,
    )
    limits = {"min_len": int(data_cfg["min_len"]), "max_len": int(data_cfg["max_len"])}
    scaler = fit_scaler(records, splits["train"], t_useful=horizon, **limits)
    train_ds = ShotDataset(records, splits["train"], scaler, t_useful=horizon,
                           truncate_at_horizon=True, **limits)
    monitor_ds = ShotDataset(records, splits["monitor"], scaler, t_useful=horizon, **limits)

    input_dim = int(train_ds.xs[0].shape[1])
    model = build_model(input_dim, config).to(device)

    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    steps_per_epoch = iters_per_epoch(len(train_ds), batch_size)
    optimizer = build_optimizer(model, float(train_cfg["lr"]))
    scheduler = WarmupCosineSchedule(optimizer, iters_per_epoch=steps_per_epoch, epochs=epochs,
                                     warmup_epochs=int(train_cfg["warmup_epochs"]))
    kernel_length = sanity_forward(model, monitor_ds, batch_size, device)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    monitor_loader = DataLoader(monitor_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    resolved = copy.deepcopy(config)
    resolved["seed"] = int(seed)
    resolved["resolved"] = {
        "input_dim": input_dim,
        "kernel_train_length": kernel_length,
        "iters_per_train_epoch": steps_per_epoch,
        "total_train_iters": steps_per_epoch * epochs,
        "training_protocol": "positive_training_prefix_cutoff_at_H",
        "prediction_mode": "prefix_final",
    }
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    log_path = out / "train_log.jsonl"
    header = {
        "event": "start",
        "method": METHOD,
        "machine": machine,
        "seed": int(seed),
        "device": str(device),
        "horizon": horizon,
        "split_sizes": {name: len(keys) for name, keys in splits.items()},
        "train_shots": len(train_ds),
        "train_disruptive_shots_truncated": int(sum(train_ds.labels)),
        "monitor_shots": len(monitor_ds),
        "input_dim": input_dim,
        "kernel_train_length": kernel_length,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    log_path.write_text(json.dumps(header) + "\n", encoding="utf-8")

    deadline = float(train_cfg["monitor_deadline"])
    result = fit(
        model,
        make_loss_fn(device, float(train_cfg["pos_weight"])),
        train_loader,
        optimizer,
        scheduler,
        lambda m: monitor_metrics(m, monitor_loader, device, h_true=horizon, deadline=deadline),
        epochs=epochs,
        checkpoint_metric="deadline_auroc",
        early_stop_metric="deadline_auroc",
        patience=int(train_cfg["patience"]),
        grad_clip=float(train_cfg["grad_clip"]),
        device=device,
        log_path=log_path,
        verbose=verbose,
    )

    model.load_state_dict(result.best_state)
    torch.save(
        {
            "state_dict": result.best_state,
            "method": METHOD,
            "machine": machine,
            "seed": int(seed),
            "input_dim": input_dim,
            "network": dict(model.network_config),
            "inference": {"min_prefix_length": model.min_prefix_length,
                          "prefix_batch_size": model.prefix_batch_size},
            "target": {"horizon": horizon},
            "kernel_train_length": kernel_length,
            "best_epoch": result.best_epoch,
            "checkpoint_metric": "monitor prefix-final deadline_auroc (w=40 ms)",
            "best_score": result.best_score,
            "stop_reason": result.stop_reason,
        },
        out / "checkpoint.pt",
    )

    prediction_paths = {}
    if predict:
        prediction_paths = write_predictions(
            model, records, splits, out,
            eval_t_useful=float(data_cfg["eval_t_useful"]), device=device,
            batch_size=batch_size, **limits,
        )

    summary = {
        "event": "end",
        "best_epoch": result.best_epoch,
        "best_monitor_deadline_auroc": _jsonable(result.best_score),
        "epochs_run": result.epochs_run,
        "stop_reason": result.stop_reason,
        "eval_cohort_shots": {
            name: len(eligible_keys(records, splits[name], t_useful=float(data_cfg["eval_t_useful"]),
                                    **limits))
            for name in ("calibration", "monitor", "test")
        },
        "predictions": {name: str(path) for name, path in prediction_paths.items()},
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary) + "\n")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train one CCNN (binary classification) run.")
    parser.add_argument("--config", required=True, help="YAML config (configs/ccnn.yaml)")
    parser.add_argument("--machine", required=True, choices=["d3d", "cmod", "east"])
    parser.add_argument("--seed", type=int, required=True, help="training seed (the split seed is fixed)")
    parser.add_argument("--data-dir", required=True, help="prepared data root (<dir>/<machine>/records.pkl)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--horizon-ms", type=float, default=None,
                        help="training horizon H in ms (default: target.horizon of the config/machine)")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. train.epochs=2")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.machine, args.overrides, horizon_ms=args.horizon_ms)
    summary = run(config, seed=args.seed, data_dir=args.data_dir, out=args.out, device=args.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
