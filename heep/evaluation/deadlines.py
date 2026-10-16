"""Operational deadline of a disruptive shot and event-sequence adaptation.

Ported from ``src/disruptionbench/shot_classification.py``
(``_lead_time_tolerance``, ``_warning_time_array``, ``_positive_valid_mask``) and
``src/disruptionbench/paper_metrics.py`` (``event_sequences``).

For a required lead time ``w`` the last eligible landmark of a disruptive shot
is the last sample whose remaining time ``warning_time_until_disrupt`` is at
least ``w`` (with a relative tolerance of 1e-6). A disruptive shot without such
a sample gets the deadline index ``-1``: it can never be detected. Remaining
time is taken from ``warning_time_until_disrupt`` (falling back to
``time_until_disrupt``), i.e. the raw remaining time, never an onset-masked one.
"""

from __future__ import annotations

import numpy as np

from heep.evaluation.protocol import DEADLINE_SECONDS


def lead_time_tolerance(w) -> float:
    """Absolute tolerance used when comparing remaining time with ``w``."""
    return max(abs(float(w)) * 1.0e-6, 1.0e-12)


def warning_time_array(item, length) -> np.ndarray:
    """Remaining time to disruption per sample (``+inf`` when unavailable)."""
    time_until = np.asarray(
        item.get(
            "warning_time_until_disrupt",
            item.get("time_until_disrupt", np.full(length, np.inf)),
        ),
        dtype=float,
    ).ravel()
    if time_until.size != length:
        return np.full(length, np.inf)
    return time_until


def positive_valid_mask(item, w=DEADLINE_SECONDS) -> np.ndarray:
    """Samples of a disruptive shot at which an alarm still meets deadline ``w``."""
    scores = np.asarray(item["proba_shot"], dtype=float).ravel()
    warning_time = warning_time_array(item, scores.size)
    return np.isfinite(warning_time) & (warning_time >= float(w) - lead_time_tolerance(w))


def event_sequences(unrolled, w=DEADLINE_SECONDS, *, stored_deadline=False) -> list[dict]:
    """Convert unrolled predictions to the sequences used by the alarm metrics.

    Each sequence is ``{"probabilities", "time", "label", "onset", "deadline",
    "group_id"}``. For disruptive shots the inclusive deadline index is derived
    from ``w`` (``-1`` if no sample is eligible). ``stored_deadline=True`` uses an
    item's stored ``"deadline"`` instead (legacy research-repository pickles);
    the two coincide whenever the stored deadline was computed at the same ``w``.
    """
    output = []
    for shot_id, item in unrolled.items():
        scores = np.asarray(item["proba_shot"], dtype=float).ravel()
        times = np.asarray(item["time_shot"], dtype=float).ravel()
        if scores.size != times.size:
            raise ValueError(f"shot {shot_id}: score/time length mismatch")
        label = bool(item.get("label_shot", 0))
        deadline = int(item.get("deadline", scores.size - 1))
        if label and not stored_deadline:
            valid = positive_valid_mask(item, w)
            indices = np.flatnonzero(valid)
            deadline = int(indices[-1]) if indices.size else -1
            if indices.size and not np.all(valid[: deadline + 1]):
                raise ValueError(f"shot {shot_id}: remaining time is not monotone")
        output.append(
            {
                "probabilities": scores,
                "time": times,
                "label": label,
                "onset": int(item.get("onset", -1)),
                "deadline": deadline,
                "group_id": shot_id,
            }
        )
    return output
