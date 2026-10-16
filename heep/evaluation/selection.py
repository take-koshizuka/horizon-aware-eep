"""Configuration selection on the monitor split (training seed 0).

Ported from ``scripts/paper_revision/select_baseline_configs.py``
(``configuration``, ``candidate``, ``choice_key``) and
``scripts/paper_revision/interval_followup_selection.py`` (``candidate``).

For every candidate configuration (training horizon, TLS bounds, DSM mixture
count, survTLS bin width and learning rate) trained with seed 0, the policy is
calibrated on the calibration split and applied to the monitor split. The
configuration with the highest monitor Deadline F1 at the middle FAR budget is
selected; ties are broken by monitor deadline recall, alarm precision, lower
FAR, shorter horizon, fewer mixture components, then (to make exact ties
deterministic) lower learning rate, smaller survTLS bin width and run path.
Undefined monitor metrics count as 0 (F1, recall, precision) or +inf (FAR).
Test data never enter the selection.
"""

from __future__ import annotations

import math

from heep.evaluation.protocol import PRIMARY_BUDGET

# Leaf keys searched in config.yaml, in priority order, with the factor to milliseconds.
_HORIZON_KEYS = (("horizon_ms", 1.0), ("h_true", 1000.0), ("horizon_seconds", 1000.0),
                 ("horizon", 1000.0), ("t_useful", 1000.0))
_K_KEYS = ("k", "n_components", "mixture_components", "dsm_k")
_LR_KEYS = ("lr", "learning_rate")
_DELTA_KEYS = ("survtls_time_step_seconds", "time_step_seconds", "delta_h", "time_step")


def _find(config, names):
    """First non-null value of any key in ``names`` (priority order), breadth first."""
    for name in names:
        stack = [config]
        while stack:
            node = stack.pop(0)
            if isinstance(node, dict):
                if name in node and node[name] is not None and not isinstance(node[name], dict):
                    return node[name]
                stack.extend(v for v in node.values() if isinstance(v, dict))
    return None


def configuration_from_config(config) -> dict:
    """Selection-relevant fields of a run configuration (``None`` when absent).

    The horizon is the first of ``horizon_ms`` (ms) or ``h_true`` /
    ``horizon_seconds`` / ``horizon`` / ``t_useful`` (s) found in ``config.yaml``;
    for TLS this is ``h_true`` (the cohort horizon), as in the original selector.
    """
    config = config or {}
    horizon_ms = None
    for key, factor in _HORIZON_KEYS:
        value = _find(config, (key,))
        if value is not None:
            horizon_ms = round(float(value) * factor, 6)
            break
    k = _find(config, _K_KEYS)
    lr = _find(config, _LR_KEYS)
    delta = _find(config, _DELTA_KEYS)
    return {"horizon_ms": horizon_ms, "k": int(k) if k is not None else None,
            "learning_rate": float(lr) if lr is not None else None,
            "survtls_time_step_seconds": float(delta) if delta is not None else None}


def _number(value, default=math.nan):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def candidate_row(run_dir, metrics, configuration=None, budget=PRIMARY_BUDGET) -> dict:
    """Selection row from an ``evaluate_run`` result (``metrics.json``)."""
    point = metrics["operating_points"][budget]
    monitor = point["monitor"]
    configuration = configuration if configuration is not None else metrics.get("configuration", {})
    return {
        "run_dir": str(run_dir),
        **{key: configuration.get(key) for key in ("horizon_ms", "k", "learning_rate",
                                                   "survtls_time_step_seconds")},
        "threshold": point["threshold"],
        "monitor_deadline_f1": monitor["deadline_f1"],
        "monitor_recall": monitor["deadline_recall"],
        "monitor_precision": monitor["deadline_precision"],
        "monitor_far_per_24h": monitor["far_per_24h"],
    }


def choice_key(row):
    """Sort key; the smallest key is the selected configuration."""
    horizon = row.get("horizon_ms")
    return (-_number(row["monitor_deadline_f1"], -math.inf), -_number(row["monitor_recall"], -math.inf),
            -_number(row["monitor_precision"], -math.inf), _number(row["monitor_far_per_24h"], math.inf),
            horizon if horizon is not None else math.inf, row.get("k") or 0,
            row.get("learning_rate") or 0, row.get("survtls_time_step_seconds") or 0, row["run_dir"])


def select_configuration(rows) -> dict:
    """Return the selected row and all rows in selection order."""
    rows = list(rows)
    if not rows:
        raise ValueError("no candidate configurations")
    ranking = sorted(rows, key=choice_key)
    return {"selected": ranking[0], "ranking": ranking, "selection_split": "monitor",
            "selection_metric": f"deadline_f1@{PRIMARY_BUDGET}", "uses_test_labels": False}
