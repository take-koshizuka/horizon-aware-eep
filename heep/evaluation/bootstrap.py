"""Paired shot bootstrap over test shots and the calibration bootstrap.

Ported from

* ``src/disruptionbench/paper_metrics.py``: ``paired_bootstrap``;
* ``scripts/paper_revision/build_revised_eval_tables.py``: ``_bootstrap_data``
  (here :func:`shot_statistics`) and ``_bootstrap_functions``, extended as in
  ``followup_recompute.py`` (``compact``, ``bootstrap_functions``) and
  ``tls_label_window_report.py`` (``metric_functions``);
* ``scripts/paper_revision/cached_calibration.py`` (``CachedPolicy``) and
  ``scripts/paper_revision/threshold_stability.py`` (``evaluate_stability``,
  ``_summary``), here :func:`calibration_bootstrap`.

Paired bootstrap: test shots common to every compared method and training seed
are resampled with replacement within the disruptive and the non-disruptive
shots separately (``B = 2000``, ``numpy.random.default_rng(20261007)``). The same
resampled shots are used for every method and seed; each metric is averaged
over the seeds within a replicate; 95 % percentile intervals are reported for
each method and for method differences (non-finite replicates are dropped).
Training seeds are not resampled, so the intervals are conditional on them.

Calibration bootstrap: calibration shots are resampled (stratified, with
replacement; ``B = 1000`` per calibration-size fraction) and the threshold is
re-selected at the middle budget, with the checkpoint (scores) and the test
data fixed; the test metrics of each re-selected threshold are summarized.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve

from heep.evaluation.alarms import causal_smooth
from heep.evaluation.deadlines import event_sequences
from heep.evaluation.policy import ThresholdIndex, calibrate, event_metrics, select_operating_point
from heep.evaluation.protocol import (
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    CALIBRATION_BOOTSTRAP_B,
    CALIBRATION_BOOTSTRAP_FRACTIONS,
    CONFIGURED_THRESHOLDS,
    DEADLINE_SECONDS,
    MAX_AUTO_THRESHOLD_CANDIDATES,
    PAPER_ALARM_CONFIG,
)
from heep.evaluation.ranking import deadline_score_table

STAT_FIELDS = ("event_count", "deadline_hit_count", "false_alarm_count", "normal_false_alarm_count",
               "normal_observation_hours", "normal_sequences_with_alarm", "normal_sequence_count")


def shot_statistics(unrolled, threshold, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Per-shot sufficient statistics of one run for the paired bootstrap.

    Returns ``{shot_id: {"label_shot", "score", <STAT_FIELDS>}}`` where ``score``
    is the deadline shot score and the counts are the fixed-policy alarm
    statistics of that shot at the frozen ``threshold``.
    """
    table = deadline_score_table(unrolled, w, alarm_config)
    sequences = event_sequences(unrolled, w)
    output = {}
    for index, (shot_id, item) in enumerate(unrolled.items()):
        fixed = event_metrics([sequences[index]], float(threshold), alarm_config, allow_empty_deadline=True)
        output[shot_id] = {"label_shot": int(item["label_shot"]), "score": float(table["scores"][index]),
                           **{key: fixed[key] for key in STAT_FIELDS}}
    return output


def _labels_scores(sample):
    return sample["label_shot"], sample["score"]


def _isum(sample, field):
    return int(np.sum(sample[field]))


def _fsum(sample, field):
    # Sequential summation, as the original ``sum(...)`` over shot records.
    return sum(sample[field].tolist())


def _auroc(sample):
    y, s = _labels_scores(sample)
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else math.nan


def _auprc(sample):
    y, s = _labels_scores(sample)
    return average_precision_score(y, s) if len(np.unique(y)) == 2 else math.nan


def _recall_at(target):
    def evaluate(sample):
        y, s = _labels_scores(sample)
        if len(np.unique(y)) < 2:
            return math.nan
        fpr, tpr, _ = roc_curve(y, s)
        return float(max(tpr[fpr <= target]))
    return evaluate


def _pauc(sample):
    y, s = _labels_scores(sample)
    if len(np.unique(y)) < 2:
        return math.nan
    fpr, tpr, _ = roc_curve(y, s)
    stop = np.searchsorted(fpr, 0.05, side="right")
    xs, ys = fpr[:stop], tpr[:stop]
    if xs[-1] < 0.05:
        xs = np.append(xs, 0.05)
        ys = np.append(ys, np.interp(0.05, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1]))
    return auc(xs, ys) / 0.05


def _pauc_mcclish(sample):
    return .5 * (1 + (_pauc(sample) * .05 - .5 * .05 ** 2) / (.05 - .5 * .05 ** 2))


def _f1(sample):
    hits = _isum(sample, "deadline_hit_count")
    denominator = hits + _isum(sample, "event_count") + _isum(sample, "false_alarm_count")
    return 2 * hits / denominator if denominator else math.nan


def _far(sample):
    hours = _fsum(sample, "normal_observation_hours")
    return 24 * _isum(sample, "normal_false_alarm_count") / hours if hours else math.nan


def _recall(sample):
    n = _isum(sample, "event_count")
    return _isum(sample, "deadline_hit_count") / n if n else math.nan


def _precision(sample):
    hits = _isum(sample, "deadline_hit_count")
    n = hits + _isum(sample, "false_alarm_count")
    return hits / n if n else math.nan


def _normal_shot_fpr_pct(sample):
    total = _isum(sample, "normal_sequence_count")
    return 100 * _isum(sample, "normal_sequences_with_alarm") / total if total else math.nan


# Same order as the original (``_bootstrap_functions`` extended by ``bootstrap_functions``).
METRIC_FUNCTIONS = {
    "deadline_auprc": _auprc,
    "deadline_auroc": _auroc,
    "recall_at_1pct_fpr": _recall_at(.01),
    "pauc_0p05": _pauc,
    "f1": _f1,
    "far_per_24h": _far,
    "recall_at_0p5pct_fpr": _recall_at(.005),
    "recall_at_5pct_fpr": _recall_at(.05),
    "recall": _recall,
    "precision": _precision,
    "normal_shot_fpr_pct": _normal_shot_fpr_pct,
    "pauc_mcclish_0p05": _pauc_mcclish,
}

#: Metrics of the paired comparisons reported in the paper.
PAPER_COMPARISON_METRICS = ("deadline_auprc", "f1")


def bootstrap_metric_functions(names=None) -> dict:
    """Metric functions evaluated on a resample (dict of per-shot columns).

    ``f1`` is ``2 TP / (2 TP + FP + FN)``, i.e. 0 when no disruption is detected.
    """
    if names is None:
        return dict(METRIC_FUNCTIONS)
    unknown = set(names) - set(METRIC_FUNCTIONS)
    if unknown:
        raise ValueError(f"unknown bootstrap metrics: {sorted(unknown)}")
    return {name: METRIC_FUNCTIONS[name] for name in names}


def _columns(records, ids):
    fields = records[ids[0]].keys()
    return {field: np.asarray([records[k][field] for k in ids]) for field in fields}


def point_metrics(records, metric_fns=None) -> dict:
    """Metrics of one run on all of its own shots (no resampling)."""
    metric_fns = bootstrap_metric_functions() if metric_fns is None else metric_fns
    columns = _columns(records, list(records))
    return {name: float(fn(columns)) for name, fn in metric_fns.items()}


def _interval(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {"ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [math.nan, math.nan],
            "n_finite_replicates": len(finite), "n_undefined_replicates": len(values) - len(finite)}


def paired_bootstrap(runs_by_method, metric_fns=None, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED,
                     stratify_by_label=True, pairs=None) -> dict:
    """Paired, label-stratified shot bootstrap across methods and training seeds.

    ``runs_by_method[method][training_seed]`` is the output of
    :func:`shot_statistics` for that run. ``metric_fns`` maps names to functions
    of a resample (default: all of :data:`METRIC_FUNCTIONS`). ``pairs`` lists
    ``(left, right)`` differences (default: all method pairs).
    """
    if B < 1 or len(runs_by_method) < 1:
        raise ValueError("positive B and at least one method are required")
    metric_fns = bootstrap_metric_functions() if metric_fns is None else dict(metric_fns)
    normalized = {m: (v if isinstance(v, dict) else dict(enumerate(v))) for m, v in runs_by_method.items()}
    seed_sets = [set(v) for v in normalized.values()]
    if any(v != seed_sets[0] for v in seed_sets[1:]):
        raise ValueError("paired methods require identical training seed sets")
    methods = list(normalized)
    seeds = sorted(seed_sets[0], key=str)
    runs = {(m, s): normalized[m][s] for m in methods for s in seeds}
    common = set.intersection(*(set(data) for data in runs.values()))
    if not common:
        raise ValueError("no common shot IDs across all methods and seeds")
    ids = sorted(common, key=lambda v: (type(v).__name__, str(v)))
    first = runs[(methods[0], seeds[0])]
    labels = np.asarray([int(first[k]["label_shot"]) for k in ids])
    for data in runs.values():
        if any(int(data[k]["label_shot"]) != labels[i] for i, k in enumerate(ids)):
            raise ValueError("shot labels differ across paired methods/seeds")
    columns = {key: _columns(data, ids) for key, data in runs.items()}
    strata = ([np.flatnonzero(labels == label) for label in np.unique(labels)]
              if stratify_by_label else [np.arange(len(ids))])
    rng = np.random.default_rng(seed)
    draws = {m: {name: [] for name in metric_fns} for m in methods}

    def evaluate(indices):
        result = {m: {name: [] for name in metric_fns} for m in methods}
        for (method, _), cols in columns.items():
            sample = {field: values[indices] for field, values in cols.items()}
            for name, fn in metric_fns.items():
                result[method][name].append(float(fn(sample)))
        return {m: {name: float(np.mean(v)) for name, v in metrics.items()} for m, metrics in result.items()}

    estimates = evaluate(np.arange(len(ids)))
    for _ in range(B):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        values = evaluate(indices)
        for method in methods:
            for name in metric_fns:
                draws[method][name].append(values[method][name])

    differences = []
    for left, right in (pairs if pairs is not None else combinations(methods, 2)):
        for name in metric_fns:
            values = np.asarray(draws[left][name]) - np.asarray(draws[right][name])
            finite = values[np.isfinite(values)]
            differences.append({"left": left, "right": right, "metric": name,
                                "estimate": estimates[left][name] - estimates[right][name],
                                **_interval(values),
                                "p_diff_le_zero": float(np.mean(finite <= 0)) if len(finite) else math.nan})
    return {
        "B": int(B), "seed": int(seed), "stratify_by_label": bool(stratify_by_label),
        "pairing": "common_shots_across_all_methods_and_all_seeds", "training_seeds": seeds,
        "n_common_shots": len(ids),
        "n_disruptive_per_replicate": int(np.sum(labels == 1)) if stratify_by_label else None,
        "n_normal_per_replicate": int(np.sum(labels == 0)) if stratify_by_label else None,
        "excluded_by_method_seed": {m: {str(s): len(runs[(m, s)]) - len(common) for s in seeds} for m in methods},
        "method_metrics": {m: {name: {"estimate": estimates[m][name], **_interval(v)}
                               for name, v in metrics.items()} for m, metrics in draws.items()},
        "differences": differences,
    }


class CachedPolicy:
    """Calibration policy re-evaluated quickly for weighted (resampled) calibration shots.

    Candidate thresholds follow :func:`heep.evaluation.policy.threshold_candidates`
    with multiplicity-weighted nearest quantiles; selection uses one FAR limit.
    """

    def __init__(self, unrolled, far_limit, w=DEADLINE_SECONDS, alarm_config=None,
                 configured_thresholds=CONFIGURED_THRESHOLDS,
                 max_auto_candidates=MAX_AUTO_THRESHOLD_CANDIDATES):
        config = PAPER_ALARM_CONFIG if alarm_config is None else alarm_config
        self.index = ThresholdIndex.from_unrolled(unrolled, config, w)
        self.far_limit = float(far_limit)
        self.configured = np.asarray(configured_thresholds, dtype=float)
        self.max_auto_candidates = int(max_auto_candidates)
        values, owners = [], []
        for i, sequence in enumerate(self.index.sequences):
            scores = causal_smooth(sequence["probabilities"], self.index.config["smoothing"])
            scores = scores[np.isfinite(scores) & (scores >= 0) & (scores <= 1)]
            values.extend(scores)
            owners.extend([i] * len(scores))
        order = np.argsort(values, kind="stable")
        self.values = np.asarray(values, dtype=float)[order]
        self.owners = np.asarray(owners, dtype=int)[order]

    def candidates(self, counts):
        maximum = self.max_auto_candidates
        weights = np.asarray(counts, dtype=np.int64)[self.owners]
        present = weights > 0
        scores, weights = self.values[present], weights[present]
        unique = np.unique(scores)
        if maximum <= 0 or not len(unique):
            sampled = np.asarray([])
        elif len(unique) <= maximum:
            sampled = unique
        else:
            q_count = max(1, maximum // 2)
            ranks = np.rint(np.linspace(0, 1, q_count) * (weights.sum() - 1)).astype(np.int64)
            quantiles = scores[np.searchsorted(np.cumsum(weights), ranks, side="right")]
            tail_count = maximum - q_count
            tail = unique[-tail_count:] if tail_count > 0 else np.asarray([])
            sampled = np.unique(np.concatenate([quantiles, tail]))
        thresholds = np.concatenate([self.configured, sampled, np.nextafter(sampled, 1.0)])
        thresholds = thresholds[np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)]
        return np.unique(thresholds)

    def select(self, counts):
        candidates = self.index.metrics(self.candidates(counts), counts)
        return {**select_operating_point(candidates, self.far_limit), "far_limit": self.far_limit,
                "n_threshold_candidates": len(candidates)}

    def draw_counts(self, rng, fraction):
        counts = np.zeros(len(self.index.sequences), dtype=int)
        for label in (0, 1):
            group = np.flatnonzero(self.index.labels == label)
            if group.size:
                draws = rng.choice(group, max(1, round(len(group) * fraction)), replace=True)
                counts += np.bincount(draws, minlength=len(counts))
        return counts


def summarize(values) -> dict:
    """Median, 95 % percentile interval and sample SD of the finite values."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {"median": float(np.median(finite)) if len(finite) else math.nan,
            "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [math.nan, math.nan],
            "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else math.nan,
            "n_finite": len(finite), "n_undefined": len(values) - len(finite)}


def calibration_bootstrap(calibration_unrolled, test_unrolled, far_limit, w=DEADLINE_SECONDS,
                          alarm_config=None, B=CALIBRATION_BOOTSTRAP_B, seed=BOOTSTRAP_SEED,
                          fractions=CALIBRATION_BOOTSTRAP_FRACTIONS,
                          configured_thresholds=CONFIGURED_THRESHOLDS,
                          max_auto_candidates=MAX_AUTO_THRESHOLD_CANDIDATES, check_reference=True) -> dict:
    """Resample calibration shots, re-select the threshold, evaluate it on fixed test data.

    One random stream is shared by all fractions, drawn in the given order (the
    paper reports the ``"1.0"`` fraction of the default
    ``(0.25, 0.5, 0.75, 1.0)`` sequence). Test F1 uses the zero-hit F1 = 0
    convention.
    """
    if B < 1 or not fractions or any(not 0 < f <= 1 for f in fractions):
        raise ValueError("B must be positive and fractions must be in (0, 1]")
    cached = CachedPolicy(calibration_unrolled, far_limit, w, alarm_config,
                          configured_thresholds, max_auto_candidates)
    test_index = ThresholdIndex.from_unrolled(test_unrolled, cached.index.config, w)
    test_counts = np.ones(len(test_index.sequences), dtype=int)
    if check_reference:
        reference = calibrate(calibration_unrolled, {"limit": far_limit}, w, cached.index.config,
                              configured_thresholds=configured_thresholds,
                              max_auto_candidates=max_auto_candidates)["operating_points"]["limit"]
        accelerated = cached.select(np.ones(len(cached.index.sequences), dtype=int))
        reference_metrics = {**reference["calibration_metrics"], "threshold": reference["threshold"]}
        for key in ("threshold", "deadline_recall", "deadline_precision", "far_per_24h"):
            # Hours are summed in a different order (dot product), hence the relative tolerance.
            if not math.isclose(reference_metrics[key], accelerated[key], rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError(f"cached calibration differs from the calibration selector: {key}")
    rng = np.random.default_rng(seed)
    outputs = {}
    for fraction in fractions:
        samples = []
        for _ in range(B):
            selected = cached.select(cached.draw_counts(rng, fraction))
            test_metrics = test_index.metrics([selected["threshold"]], test_counts)[0]
            if test_metrics["deadline_hit_count"] == 0 and test_metrics["event_count"]:
                test_metrics["deadline_f1"] = 0.0
            samples.append({"threshold": selected["threshold"],
                            **{k: test_metrics[k] for k in
                               ("deadline_recall", "deadline_precision", "deadline_f1", "far_per_24h")}})
        outputs[str(fraction)] = {"fraction": fraction, "samples": samples,
                                  "summaries": {k: summarize([v[k] for v in samples]) for k in samples[0]}}
    return {"B": int(B), "seed": int(seed), "far_limit": float(far_limit), "w": float(w),
            "n_calibration_shots": len(cached.index.sequences), "n_test_shots": len(test_index.sequences),
            "sampling": "stratified_shot_bootstrap_with_replacement_at_each_fraction",
            "calibration_sizes": outputs}


def calibration_summary(results, metric="deadline_f1", fraction="1.0") -> dict:
    """Seed average of the per-run median and 95 % interval (paper's calibration table)."""
    rows = [result["calibration_sizes"][str(fraction)]["summaries"][metric] for result in results]
    return {"metric": metric, "fraction": str(fraction), "n_runs": len(rows),
            "median": float(np.mean([r["median"] for r in rows])),
            "ci95_low": float(np.mean([r["ci95"][0] for r in rows])),
            "ci95_high": float(np.mean([r["ci95"][1] for r in rows]))}
