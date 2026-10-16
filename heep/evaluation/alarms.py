"""Causal alarm operator and exact alarm transition levels.

Ported from ``fusion-dp/safe_time_validation.py`` of the research repository
(``normalize_alarm_config``, ``causal_smooth_probabilities``,
``_generate_alarm_events_from_smoothed``, ``generate_alarm_events``,
``_duration_seconds``, ``_rolling_minimum``, ``_exact_effective_alarm_scores``,
``_run_interval_thresholds``, ``build_exact_alarm_transition_levels``).

An alarm configuration has three integers: ``smoothing`` (length of a causal
moving average of the score), ``min_consecutive`` (number of consecutive
samples at or above the threshold required before an alarm) and ``cooldown``
(samples after an alarm during which no new alarm may start). The paper fixes
``smoothing=1, min_consecutive=1, cooldown=0``; the alarm operator then emits one
alarm at the first sample of every run of scores ``>= threshold``.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def normalize_alarm_config(alarm_config=None) -> dict:
    """Return ``{"smoothing", "min_consecutive", "cooldown"}`` with defaults 1/1/0."""
    alarm_config = dict(alarm_config or {})
    smoothing = alarm_config.get("smoothing", alarm_config.get("smoothing_window", 1))
    if smoothing in (None, False):
        smoothing = 1
    config = {
        "smoothing": int(smoothing),
        "min_consecutive": int(alarm_config.get("min_consecutive", 1)),
        "cooldown": int(alarm_config.get("cooldown", 0)),
    }
    if config["smoothing"] < 1 or config["min_consecutive"] < 1:
        raise ValueError("smoothing and min_consecutive must be at least 1")
    if config["cooldown"] < 0:
        raise ValueError("cooldown must be non-negative")
    return config


def causal_smooth(scores, smoothing=1) -> np.ndarray:
    """Causal moving average over the last ``smoothing`` samples (shorter at the start)."""
    scores = np.asarray(scores, dtype=float).ravel()
    smoothing = int(smoothing)
    if smoothing < 1:
        raise ValueError("smoothing must be at least 1")
    if smoothing == 1 or scores.size == 0:
        return scores
    cumulative = np.concatenate(([0.0], np.cumsum(scores)))
    indices = np.arange(scores.size)
    starts = np.maximum(0, indices - smoothing + 1)
    return (cumulative[indices + 1] - cumulative[starts]) / (indices - starts + 1)


def alarm_events_from_smoothed(smoothed, threshold, alarm_config=None) -> list[int]:
    """Alarm indices for already-smoothed scores (exact policy semantics)."""
    config = normalize_alarm_config(alarm_config)
    above = np.asarray(smoothed, dtype=float).ravel() >= float(threshold)
    if above.size == 0 or not np.any(above):
        return []
    padded = np.concatenate(([False], above, [False])).astype(np.int8)
    transitions = np.diff(padded)
    run_starts = np.flatnonzero(transitions == 1)
    run_ends = np.flatnonzero(transitions == -1) - 1

    alarms = []
    last_alarm = None
    min_consecutive = config["min_consecutive"]
    cooldown = config["cooldown"]
    for run_start, run_end in zip(run_starts, run_ends):
        first_eligible = int(run_start + min_consecutive - 1)
        if first_eligible > run_end:
            continue
        if last_alarm is not None:
            first_eligible = max(first_eligible, last_alarm + cooldown + 1)
        if first_eligible <= run_end:
            alarms.append(first_eligible)
            last_alarm = first_eligible
    return alarms


def alarm_events(scores, threshold, alarm_config=None) -> list[int]:
    """Indices of the alarm events emitted for one score sequence at ``threshold``.

    Every emitted index is one alarm event; a sustained active state counts once.
    """
    config = normalize_alarm_config(alarm_config)
    smoothed = causal_smooth(scores, config["smoothing"])
    return alarm_events_from_smoothed(smoothed, threshold, config)


def duration_seconds(times) -> float:
    """Observed duration of a shot, including its final (median) sampling interval."""
    times = np.asarray(times, dtype=float).ravel()
    if times.size <= 1:
        return 0.0
    positive_deltas = np.diff(times)
    positive_deltas = positive_deltas[positive_deltas > 0]
    step = float(np.median(positive_deltas)) if positive_deltas.size else 0.0
    return max(0.0, float(times[-1] - times[0]) + step)


def rolling_minimum(values, window) -> np.ndarray:
    """Rolling minima in O(n), one value per complete window."""
    values = np.asarray(values, dtype=float).ravel()
    window = int(window)
    if window < 1:
        raise ValueError("window must be at least 1")
    if values.size < window:
        return np.asarray([], dtype=float)
    if window == 1:
        return values.copy()
    minima = np.empty(values.size - window + 1, dtype=float)
    candidates = deque()
    for index, value in enumerate(values):
        while candidates and candidates[0] <= index - window:
            candidates.popleft()
        while candidates and values[candidates[-1]] >= value:
            candidates.pop()
        candidates.append(index)
        if index >= window - 1:
            minima[index - window + 1] = values[candidates[0]]
    return minima


def effective_alarm_scores(scores, alarm_config=None) -> np.ndarray:
    """Scores whose runs at or above a threshold each emit exactly one alarm.

    ``q[j] = min(smoothed[j : j + min_consecutive])`` is aligned with the alarm
    index ``j + min_consecutive - 1``. Requires finite scores in ``[0, 1]``.
    """
    config = normalize_alarm_config(alarm_config)
    scores = np.asarray(scores, dtype=float).ravel()
    if not np.all(np.isfinite(scores)):
        raise ValueError("exact threshold search requires finite probabilities")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("exact threshold search requires probabilities in [0, 1]")
    smoothed = causal_smooth(scores, config["smoothing"])
    return rolling_minimum(smoothed, config["min_consecutive"])


def run_interval_thresholds(effective_scores):
    """Return (+run, -run) thresholds for a descending threshold sweep.

    A run beginning at position t exists exactly when
    ``q[t - 1] < threshold <= q[t]``. Crossing ``q[t]`` adds the run, crossing the
    finite ``q[t - 1]`` removes it by merging two active regions.
    """
    effective_scores = np.asarray(effective_scores, dtype=float).ravel()
    if effective_scores.size == 0:
        empty = np.asarray([], dtype=float)
        return empty, empty
    previous = np.empty_like(effective_scores)
    previous[0] = -math.inf
    previous[1:] = effective_scores[:-1]
    rising = effective_scores > previous
    add_thresholds = effective_scores[rising]
    remove_thresholds = previous[rising & np.isfinite(previous)]
    return add_thresholds, remove_thresholds


def exact_alarm_transition_levels(score_sequences, alarm_config=None) -> list[float]:
    """Score levels (descending) at which the alarm events of any sequence change.

    ``score_sequences`` is an iterable of score arrays (or of dicts with a
    ``"probabilities"`` entry). Requires ``cooldown=0``.
    """
    config = normalize_alarm_config(alarm_config)
    if config["cooldown"] != 0:
        raise ValueError("exact threshold search currently requires cooldown=0")
    chunks = []
    for sequence in score_sequences:
        scores = sequence["probabilities"] if isinstance(sequence, dict) else sequence
        additions, removals = run_interval_thresholds(effective_alarm_scores(scores, config))
        if additions.size:
            chunks.append(additions)
        if removals.size:
            chunks.append(removals)
    if not chunks:
        return []
    return [float(level) for level in np.unique(np.concatenate(chunks))[::-1]]
