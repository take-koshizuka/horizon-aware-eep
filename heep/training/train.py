"""Train one Hard EEP / TLS / survTLS run and write its prediction pickles.

Usage::

    python -m heep.training.train --config configs/tls.yaml --machine d3d \
        --seed 0 --data-dir data/prepared --out runs/d3d/tls/h40/seed0

Replaces ``scripts/train_fusiondp.py`` (``--model tls``) plus the
calibration/evaluation prediction dumps used for the paper:

1. seed ``random``, ``numpy`` and ``torch`` (``pl.seed_everything``);
2. load ``records.pkl``; split with :func:`heep.data.splits.split_shots`
   (fixed split seed 42, independent of the training seed);
3. build the training and monitor datasets with the *cohort horizon*
   ``h_true`` as ``t_useful`` and the scaler fitted on the eligible training
   shots;
4. build the network (survTLS: output bias from the training hazard labels);
5. AdamW + warm-up/cosine schedule, batches of 50 shuffled shots, gradient
   clipping 1.0, at most ``epochs`` epochs; after each epoch evaluate the
   monitor split; early stopping on time-step AUPRC (patience 100);
   checkpoint = best monitor deadline AUROC at 40 ms;
6. reload the checkpoint and write ``predictions/{calibration,monitor,test}.pkl``
   with the 40 ms evaluation cohort (see :mod:`heep.training.predict`).

Run directory contents: ``config.yaml`` (resolved), ``checkpoint.pt``,
``predictions/*.pkl``, ``train_log.jsonl``.

Config overrides: ``--set train.epochs=2 --set target.h_max=0.36`` (values are
parsed as YAML).  Per-machine values live under ``machines.<machine>`` in the
config and are merged before ``--set`` overrides.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from heep.data.dataset import ShotDataset, collate, eligible_keys, fit_scaler
from heep.data.prepare import load_records
from heep.data.splits import split_shots
from heep.models.eep import METHODS, build_network
from heep.models.encoder import DEFAULT_ENCODER_CONFIG
from heep.models.losses import survtls_sequence_loss, tls_sequence_loss
from heep.training.loop import fit
from heep.training.monitor import monitor_metrics
from heep.training.optim import WarmupCosineSchedule, build_optimizer, iters_per_epoch
from heep.training.predict import write_predictions

DEFAULT_CONFIG = {
    "method": "tls",
    "target": {},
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
        "pos_weight": 1.0,
    },
    "machines": {},
}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def _deep_update(base: dict, update: dict) -> dict:
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _set_path(config: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(path, machine: str, overrides=()) -> dict:
    """Defaults <- YAML file <- ``machines.<machine>`` <- ``--set`` overrides."""
    with Path(path).open(encoding="utf-8") as handle:
        file_config = yaml.safe_load(handle) or {}
    config = _deep_update(copy.deepcopy(DEFAULT_CONFIG), file_config)
    machine_config = (config.get("machines") or {}).get(machine) or {}
    _deep_update(config, machine_config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_path(config, key.strip(), yaml.safe_load(raw))
    config.pop("machines", None)
    config["machine"] = machine
    if config["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    return config


def resolve_target(method: str, target: dict) -> dict:
    """Map the public target options to the original TLS/survTLS parameters.

    ``h_true`` is the cohort horizon: it is the dataset ``t_useful`` (eligible
    disruptive shots need a landmark at least ``h_true`` before the event), the
    horizon of the early-stopping time-step AUPRC and, for Hard EEP and
    survTLS, the prediction horizon.
    """
    target = dict(target)
    if method == "hard_eep":
        horizon = float(target.pop("horizon"))
        cohort = target.pop("cohort_horizon", None)
        resolved = {"smoothing_fn": "q_kro", "h_true": horizon, "h_min": horizon, "h_max": horizon,
                    "cohort": horizon if cohort is None else float(cohort)}
    elif method == "tls":
        resolved = {
            "smoothing_fn": "q_exp_param",
            "h_true": float(target["cohort_horizon"]),
            "cohort": float(target.pop("cohort_horizon")),
            "h_min": float(target.pop("h_min")),
            "h_max": float(target.pop("h_max")),
            "gamma": float(target.pop("gamma", 25.0)),
        }
        if resolved["h_max"] + 1.0e-8 < resolved["h_min"]:
            raise ValueError("TLS h_max must be >= h_min")
    elif method == "survtls":
        time_step = target.pop("time_step", None)
        resolved = {
            "h_true": float(target["horizon"]),
            "cohort": float(target.pop("horizon")),
            "t_max": float(target.pop("t_max")),
            "time_step": None if time_step is None else float(time_step),
            "length_scale": float(target.pop("length_scale", 10.0)),
            "gamma": float(target.pop("gamma", 25.0)),
            "bias_init": bool(target.pop("bias_init", True)),
        }
    else:
        raise ValueError(f"unknown method {method!r}")
    if target:
        raise ValueError(f"unknown target options for {method}: {sorted(target)}")
    return resolved


def data_time_step(records, keys) -> float:
    """Smallest sampling interval of the given records (survTLS default bin width)."""
    steps = []
    for key in keys:
        record = records[key]
        rate = record.get("sample_rate_hz")
        if rate is not None and float(rate) > 0:
            steps.append(1.0 / float(rate))
            continue
        diffs = np.diff(np.asarray(record["time"], dtype=np.float64))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            steps.append(float(diffs.min()))
    if not steps:
        raise ValueError("cannot infer the data time step")
    return float(min(steps))


def make_loss_fn(method: str, target: dict, pos_weight: float, device):
    def move(batch):
        return (batch["x"].to(device), batch["lengths"].to(device),
                batch["time_until_disrupt"].to(device))

    if method in ("hard_eep", "tls"):
        def loss_fn(model, batch):
            x, lengths, ttd = move(batch)
            return tls_sequence_loss(
                model(x, lengths), lengths, ttd,
                smoothing_fn=target["smoothing_fn"], h_true=target["h_true"],
                h_min=target["h_min"], h_max=target["h_max"],
                gamma=target.get("gamma", 25.0), pos_weight=pos_weight,
            )
    else:
        def loss_fn(model, batch):
            x, lengths, ttd = move(batch)
            return survtls_sequence_loss(
                model(x, lengths), lengths, ttd,
                time_step_seconds=target["time_step"], h_true=target["h_true"],
                length_scale=target["length_scale"],
            )
    return loss_fn


def seed_everything(seed: int) -> None:
    """Same effect as ``pytorch_lightning.seed_everything(seed)``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def run(config: dict, *, seed: int, data_dir, out, device=None, predict=True) -> dict:
    """Train one run described by a loaded config; return a summary dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    method = config["method"]
    machine = config["machine"]
    data_cfg, train_cfg = config["data"], config["train"]
    target = resolve_target(method, config["target"])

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
    h_true = float(target["h_true"])
    length_limits = {"min_len": int(data_cfg["min_len"]), "max_len": int(data_cfg["max_len"])}
    cohort = float(target["cohort"])  # dataset t_useful (training cohort)
    scaler = fit_scaler(records, splits["train"], t_useful=cohort, **length_limits)
    train_ds = ShotDataset(records, splits["train"], scaler, t_useful=cohort, **length_limits)
    monitor_ds = ShotDataset(records, splits["monitor"], scaler, t_useful=cohort, **length_limits)
    if method == "survtls" and target["time_step"] is None:
        target["time_step"] = data_time_step(records, train_ds.keys)

    input_dim = int(train_ds.xs[0].shape[1])
    model = build_network(method, input_dim, config["encoder"], target)
    if method == "survtls" and target["bias_init"]:
        model.initialize_bias(train_ds.time_until_disrupts, train_ds.lengths,
                              length_scale=target["length_scale"])
    model.to(device)

    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    optimizer = build_optimizer(model, float(train_cfg["lr"]))
    scheduler = WarmupCosineSchedule(
        optimizer,
        iters_per_epoch=iters_per_epoch(len(train_ds), batch_size),
        epochs=epochs,
        warmup_epochs=int(train_cfg["warmup_epochs"]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    monitor_loader = DataLoader(monitor_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    resolved = copy.deepcopy(config)
    resolved["seed"] = int(seed)
    resolved["resolved_target"] = dict(target)
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    log_path = out / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    header = {
        "event": "start",
        "method": method,
        "machine": machine,
        "seed": int(seed),
        "device": str(device),
        "split_sizes": {name: len(keys) for name, keys in splits.items()},
        "train_shots": len(train_ds),
        "monitor_shots": len(monitor_ds),
        "input_dim": input_dim,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")

    deadline = float(train_cfg["monitor_deadline"])
    result = fit(
        model,
        make_loss_fn(method, target, float(train_cfg["pos_weight"]), device),
        train_loader,
        optimizer,
        scheduler,
        lambda m: monitor_metrics(m, monitor_loader, device, h_true=h_true, deadline=deadline),
        epochs=epochs,
        checkpoint_metric="deadline_auroc",
        early_stop_metric="time_step_auprc",
        patience=int(train_cfg["patience"]),
        grad_clip=float(train_cfg["grad_clip"]),
        device=device,
        log_path=log_path,
    )

    model.load_state_dict(result.best_state)
    torch.save(
        {
            "state_dict": result.best_state,
            "method": method,
            "machine": machine,
            "seed": int(seed),
            "input_dim": input_dim,
            "encoder": dict(config["encoder"]),
            "target": dict(target),
            "best_epoch": result.best_epoch,
            "checkpoint_metric": "monitor deadline_auroc (w=40 ms)",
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
            batch_size=batch_size, **length_limits,
        )

    summary = {
        "event": "end",
        "best_epoch": result.best_epoch,
        "best_monitor_deadline_auroc": _jsonable(result.best_score),
        "epochs_run": result.epochs_run,
        "stop_reason": result.stop_reason,
        "eval_cohort_shots": {
            name: len(eligible_keys(records, splits[name], t_useful=float(data_cfg["eval_t_useful"]),
                                    **length_limits))
            for name in ("calibration", "monitor", "test")
        },
        "predictions": {name: str(path) for name, path in prediction_paths.items()},
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary) + "\n")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train one Hard EEP / TLS / survTLS run.")
    parser.add_argument("--config", required=True, help="YAML config (configs/{hard_eep,tls,survtls}.yaml)")
    parser.add_argument("--machine", required=True, choices=["d3d", "cmod", "east"])
    parser.add_argument("--seed", type=int, required=True, help="training seed (the split seed is fixed)")
    parser.add_argument("--data-dir", required=True, help="prepared data root (<dir>/<machine>/records.pkl)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. train.epochs=2")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.machine, args.overrides)
    summary = run(config, seed=args.seed, data_dir=args.data_dir, out=args.out, device=args.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
