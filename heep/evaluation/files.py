"""Reading run directories and writing JSON results.

Prediction files follow the "unrolled predictions" format of
``scripts/unrolled_predictions.py`` in the research repository:
``<run_dir>/predictions/<split>.pkl`` holds ``{str(shot_id): item}`` with
``proba_shot``, ``time_shot``, ``time_until_disrupt``,
``warning_time_until_disrupt`` (``+inf`` for non-disruptive shots) and
``label_shot``. JSON conversion follows ``scripts/paper_revision/common.py``
(non-finite floats become ``null``).
"""

from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path

import numpy as np

SPLITS = ("calibration", "monitor", "test")
REQUIRED_KEYS = ("proba_shot", "time_shot", "label_shot")


def load_predictions(path) -> dict:
    """Load and sanity-check one unrolled-prediction pickle."""
    with Path(path).open("rb") as handle:
        unrolled = pickle.load(handle)
    if not isinstance(unrolled, dict):
        raise ValueError(f"expected a dict of shot predictions: {path}")
    for shot_id, item in unrolled.items():
        missing = [key for key in REQUIRED_KEYS if key not in item]
        if missing:
            raise ValueError(f"shot {shot_id!r} in {path} lacks {missing}")
        if "warning_time_until_disrupt" not in item and "time_until_disrupt" not in item:
            raise ValueError(f"shot {shot_id!r} in {path} lacks remaining-time information")
        n = np.asarray(item["proba_shot"]).size
        if np.asarray(item["time_shot"]).size != n:
            raise ValueError(f"shot {shot_id!r} in {path}: proba_shot/time_shot length mismatch")
    return unrolled


def load_run_predictions(run_dir, splits=SPLITS) -> dict:
    """``{split: unrolled}`` for the requested splits of a run directory."""
    root = Path(run_dir) / "predictions"
    return {split: load_predictions(root / f"{split}.pkl") for split in splits}


def read_config(run_dir) -> dict:
    """The run's ``config.yaml`` as a dict (empty if absent)."""
    path = Path(run_dir) / "config.yaml"
    if not path.is_file():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_seed(run_dir, config=None):
    """Training seed from ``config.yaml`` (``seed``) or a ``seed<k>`` directory name."""
    config = read_config(run_dir) if config is None else config
    if isinstance(config, dict) and config.get("seed") is not None:
        return int(config["seed"])
    match = re.fullmatch(r"seed(\d+)", Path(run_dir).name)
    return int(match.group(1)) if match else None


def jsonable(value):
    """Convert numpy containers to JSON types; non-finite floats become ``None``."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
