"""Fidelity tests: ported evaluation functions vs. the research-repository originals.

The original code is imported read-only from ``$HEEP_ORIGINAL_REPO``
(skipped when absent). Bytecode writing is disabled so that importing never
creates files in that repository. Functions living in scripts whose import has
side effects (directory creation, matplotlib configuration, heavy model
imports) are extracted from the source with ``ast`` and executed in a namespace
that provides their dependencies; their bodies run unchanged.
"""

from __future__ import annotations

import os

import ast
import copy
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True

ORIGINAL = Path(os.environ.get("HEEP_ORIGINAL_REPO", "/nonexistent"))
if not (ORIGINAL / "src" / "disruptionbench" / "paper_metrics.py").is_file():
    pytest.skip("original research repository not available", allow_module_level=True)

sys.path.insert(0, str(ORIGINAL / "src"))
try:
    from disruptionbench import paper_metrics as orig_paper  # noqa: E402
    from disruptionbench import shot_classification as orig_shot  # noqa: E402
finally:
    sys.path.remove(str(ORIGINAL / "src"))
orig_safe = orig_paper._validation

from heep.evaluation import alarms, bootstrap, curves, deadlines, policy, ranking, selection  # noqa: E402
from heep.evaluation.disruptionbench import disruptionbench_metrics  # noqa: E402
from heep.evaluation.protocol import MULTI_DEADLINES  # noqa: E402
from heep.evaluation.synthetic import make_unrolled, perturb  # noqa: E402

CONFIGS = [
    {"smoothing": 1, "min_consecutive": 1, "cooldown": 0},
    {"smoothing": 3, "min_consecutive": 2, "cooldown": 0},
]
# Synthetic shots are short (about 20 s of normal exposure), so the FAR budgets
# are scaled up to give non-trivial operating points.
LIMITS = {"low": 5000.0, "middle": 15000.0, "high": 60000.0}
SCRIPTS = ORIGINAL / "scripts"
REVISION = SCRIPTS / "paper_revision"


def extract(path, names, namespace):
    """Execute the named top-level functions/classes of ``path`` in ``namespace``."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    found = {node.name for node in nodes}
    assert found == set(names), f"missing in {path}: {set(names) - found}"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def same(a, b, tol=0.0):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def assert_same(mine, original, keys=None, tol=0.0):
    keys = original.keys() if keys is None else keys
    for key in keys:
        assert same(mine[key], original[key], tol), (key, mine[key], original[key])


@pytest.fixture(scope="module")
def data():
    return {
        "calibration": make_unrolled(40, 20, seed=1, id_offset=0),
        "monitor": make_unrolled(40, 20, seed=2, id_offset=10000),
        "test": make_unrolled(50, 25, seed=3, id_offset=20000),
    }


@pytest.fixture(scope="module")
def candidate_builder():
    namespace = {"np": np, "normalize_alarm_config": orig_safe.normalize_alarm_config}
    extract(SCRIPTS / "calibrate_fusiondp_threshold.py",
            ["_smoothed_scores", "_sample_score_thresholds", "build_threshold_candidates_from_predictions"],
            namespace)
    return namespace["build_threshold_candidates_from_predictions"]


@pytest.fixture(scope="module")
def revision(candidate_builder):
    """Original paper-revision functions (selection policy, cached calibration, bootstrap)."""
    far_limits = {"synthetic": dict(LIMITS)}
    ns = {"np": np, "math": math, "paper": orig_paper, "safe": orig_safe, "FAR_LIMITS": far_limits,
          "build_threshold_candidates_from_predictions": candidate_builder}
    extract(REVISION / "calibration_policy.py", ["select_policy"], ns)
    extract(REVISION / "cached_calibration.py", ["ThresholdIndex", "CachedPolicy"], ns)
    return ns


def test_causal_smoothing_and_alarm_events(data):
    rng = np.random.default_rng(0)
    configs = CONFIGS + [{"smoothing": 2, "min_consecutive": 3, "cooldown": 4},
                         {"smoothing": 1, "min_consecutive": 1, "cooldown": 2}]
    for item in data["test"].values():
        scores = item["proba_shot"]
        for config in configs:
            smoothed = alarms.causal_smooth(scores, config["smoothing"])
            np.testing.assert_array_equal(smoothed, orig_safe.causal_smooth_probabilities(scores, config["smoothing"]))
            np.testing.assert_array_equal(smoothed, orig_shot.causal_smooth_scores(scores, config["smoothing"]))
            for threshold in rng.uniform(0, 1, 3).tolist() + [0.5]:
                mine = alarms.alarm_events(scores, threshold, config)
                assert mine == orig_safe.generate_alarm_events(scores, threshold, config)
                assert mine == orig_shot.alarm_events(scores, threshold, config)


def test_exact_transition_levels(data):
    sequences = orig_paper.event_sequences(data["test"])
    for config in CONFIGS:
        assert alarms.exact_alarm_transition_levels(sequences, config) == \
            orig_safe.build_exact_alarm_transition_levels(sequences, config)
    for sequence in sequences:
        assert alarms.duration_seconds(sequence["time"]) == orig_safe._duration_seconds(sequence["time"])


def test_event_sequences(data):
    for w in MULTI_DEADLINES:
        mine = deadlines.event_sequences(data["test"], w)
        original = orig_paper.event_sequences(data["test"], w)
        assert [s["deadline"] for s in mine] == [s["deadline"] for s in original]
    # The w-derived 40 ms deadline equals the deadline stored by the original data module.
    mine = deadlines.event_sequences(data["test"], 0.040)
    stored = orig_paper.event_sequences(data["test"], None)
    assert [s["deadline"] for s in mine] == [s["deadline"] for s in stored]
    assert any(s["deadline"] == -1 for s in deadlines.event_sequences(data["test"], 0.300))


def test_deadline_ranking(data):
    unrolled = data["test"]
    for w in MULTI_DEADLINES:
        for config in CONFIGS:
            table = ranking.deadline_score_table(unrolled, w, config)
            original = orig_paper.deadline_shot_scores(unrolled, w, config)
            assert table["shot_ids"] == original["shot_ids"]
            np.testing.assert_array_equal(table["labels"], original["labels"])
            np.testing.assert_array_equal(table["scores"], original["scores"])
            assert table["n_disruptive_without_valid_landmark"] == original["n_disruptive_without_valid_landmark"]
            labels, scores = ranking.deadline_shot_scores(unrolled, w, config)
            np.testing.assert_array_equal(scores, original["scores"])

            mine = ranking.deadline_ranking_metrics(unrolled, w, config)
            reference = orig_shot.deadline_ranking_metrics(unrolled, w, config)
            assert_same(mine, reference, ("n", "n_disruptive", "n_normal", "auroc", "auprc"))
            assert ranking.deadline_auroc(unrolled, w, config) == reference["auroc"]
            assert ranking.deadline_auprc(unrolled, w, config) == reference["auprc"]

            assert same(ranking.recall_at_normal_fpr(unrolled, w, alarm_config=config),
                        orig_paper.recall_at_normal_fpr(unrolled, w, alarm_config=config))
            assert same(ranking.partial_auroc(unrolled, w, alarm_config=config),
                        orig_paper.partial_auroc(unrolled, w, alarm_config=config))
    assert ranking.deadline_score_table(unrolled, 0.300)["n_disruptive_without_valid_landmark"] > 0


def test_deadline_auroc_on_training_monitor_items(data):
    """Training passes items with only label, float32 scores and remaining time."""
    items = {i: {"label_shot": item["label_shot"], "proba_shot": item["proba_shot"].astype(np.float32),
                 "warning_time_until_disrupt": item["warning_time_until_disrupt"].astype(np.float32)}
             for i, item in enumerate(data["monitor"].values())}
    reference = orig_shot.deadline_ranking_metrics(items, t_useful=0.040,
                                                   alarm_config={"smoothing": 1, "min_consecutive": 1, "cooldown": 0})
    assert ranking.deadline_auroc(items, 0.040) == reference["auroc"]


def test_fixed_policy_metrics(data):
    configs = CONFIGS + [{"smoothing": 2, "min_consecutive": 1, "cooldown": 3}]
    for w in MULTI_DEADLINES:
        for config in configs:
            for threshold in (0.0, 0.2, 0.5, 0.8, 0.95, 1.0):
                mine = policy.fixed_policy_metrics(data["test"], threshold, w, config)
                original = orig_paper.fixed_policy_metrics(data["test"], threshold, w, config)
                original.pop("alarm_policy")
                assert_same(mine, original)
                assert mine.keys() == original.keys()


def test_threshold_candidates(data, candidate_builder):
    for unrolled in (data["calibration"], data["test"]):
        sequences = deadlines.event_sequences(unrolled, 0.040)
        for config in CONFIGS:
            for max_auto in (512, 20, 3):
                mine = policy.threshold_candidates(sequences, (0.5,), config, max_auto)
                original = candidate_builder(sequences, [0.5], [config], max_auto_candidates=max_auto)
                assert mine == original


def test_calibration_matches_original_selectors(data, candidate_builder, revision):
    unrolled = data["calibration"]
    stored = orig_paper.event_sequences(unrolled)
    for config in CONFIGS + [{"smoothing": 2, "min_consecutive": 1, "cooldown": 2}]:
        for max_auto in (512, 20):
            mine = policy.calibrate(unrolled, LIMITS, 0.040, config, max_auto_candidates=max_auto)
            direct = policy.calibrate(unrolled, LIMITS, 0.040, config, max_auto_candidates=max_auto, search="direct")
            assert same(mine["operating_points"], direct["operating_points"])
            # Calibration script: select_alarm_configurations over the auto/512 grid.
            thresholds = candidate_builder(stored, [0.5], [config], max_auto_candidates=max_auto)
            assert mine["n_threshold_candidates"] == len(thresholds)
            selected, _ = orig_safe.select_alarm_configurations(stored, thresholds, [config], list(LIMITS.values()))
            for name, limit in LIMITS.items():
                point = mine["operating_points"][name]
                original = selected[limit]
                assert point["threshold"] == original["threshold"]
                assert point["far_constraint_satisfied"] == (original["far_per_24h"] <= limit)
                original = {k: v for k, v in original.items() if k != "alarm_policy"}
                assert_same(point["calibration_metrics"], original)
    # Paper-revision selector (middle budget) on saved traces.
    reference = revision["select_policy"](unrolled, {}, "synthetic")
    point = policy.calibrate(unrolled, LIMITS)["operating_points"]["middle"]
    assert point["threshold"] == reference["threshold"]
    assert_same(point["calibration_metrics"],
                {k: v for k, v in reference.items() if k in point["calibration_metrics"] and k != "alarm_policy"})
    # Other deadlines (multi_deadline_alarm_eval) use the w-derived deadline.
    for w in (0.010, 0.100, 0.300):
        reference = revision["select_policy"](unrolled, {}, "synthetic", w)
        point = policy.calibrate(unrolled, LIMITS, w)["operating_points"]["middle"]
        assert point["threshold"] == reference["threshold"]
        assert point["calibration_metrics"]["deadline_recall"] == reference["deadline_recall"]


def test_threshold_index_matches_cached_calibration(data, revision):
    unrolled = data["calibration"]
    rng = np.random.default_rng(5)
    for config in CONFIGS:
        original = revision["ThresholdIndex"](unrolled, config)
        mine = policy.ThresholdIndex.from_unrolled(unrolled, config, 0.040)
        thresholds = np.unique(np.concatenate([rng.uniform(0, 1, 50), [0.0, 0.5, 1.0]]))
        counts = rng.integers(0, 3, len(mine.sequences))
        for weights in (None, counts):
            ours = mine.metrics(thresholds, None if weights is None else weights)
            theirs = original.metrics(thresholds, weights)
            for a, b in zip(ours, theirs):
                assert_same(a, b, tol=0.0 if weights is not None else 1e-12)


def test_recall_far_curve(data):
    for w in (0.010, 0.040, 0.300):
        for config in CONFIGS:
            mine = curves.recall_far_curve(data["test"], w, config)
            original = orig_paper.recall_far_curve(data["test"], w, config, stored_deadline=False)
            assert same(mine["curve"], original["curve"])
            for key in ("transition_level_count", "evaluated_state_count", "event_update_count",
                        "no_alarm_threshold", "normal_observation_hours"):
                assert mine[key] == original[key]
            assert same(curves.recall_at_far(mine, LIMITS), orig_paper.recall_at_far(original, LIMITS))
            assert same(curves.resample_far_curve(mine), orig_paper.resample_far_curve(original))
            grid = np.logspace(2, 5, 37)
            assert same(curves.resample_far_curve(mine, grid), orig_paper.resample_far_curve(original, grid))
    sequences = deadlines.event_sequences(data["test"], 0.040)
    mine, mine_diag = curves.exact_far_operating_points(sequences, list(LIMITS.values()), CONFIGS[1])
    theirs, their_diag = orig_safe.compute_exact_far_operating_points(sequences, list(LIMITS.values()), CONFIGS[1])
    assert mine_diag["selected_thresholds"] == their_diag["selected_thresholds"]
    for limit in LIMITS.values():
        assert_same(mine[limit], {k: v for k, v in theirs[limit].items() if k != "alarm_policy"})


def test_warning_times(data):
    for w in (0.040, 0.100):
        for threshold in (0.3, 0.6, 0.9):
            mine = policy.warning_time_distribution(data["test"], threshold, w)
            assert same(mine, orig_paper.warning_time_distribution(data["test"], threshold, w))


def test_disruptionbench_metrics(data):
    for threshold in (0.35, 0.7):
        mine = disruptionbench_metrics(data["test"], threshold, 0.040)
        original = orig_paper.official_disruptionbench_metrics(copy.deepcopy(data["test"]), threshold,
                                                               sweep_thresholds=[0.5])["validation_calibrated"]
        assert mine["parameters"] == original["parameters"]
        assert same(mine["awt_seconds"], original["awt_seconds"])
        for key in ("tpr", "fpr", "f1_score", "precision_score", "roc_auc_score", "AUC_zhu",
                    "best_thr_zhu", "tpr_at_5%fpr_zhu"):
            assert same(mine["metrics"][key], original["metrics"][key], tol=1e-12), key


def _original_compact(revision, unrolled, threshold, alarm, monkeypatch):
    """Original per-shot statistics: ``_bootstrap_data`` extended by ``compact``."""
    import json

    ns = {"np": np, "math": math, "metrics": orig_paper, "read_pickle": lambda path: unrolled,
          "auc": __import__("sklearn.metrics", fromlist=["auc"]).auc}
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    ns.update(average_precision_score=average_precision_score, roc_auc_score=roc_auc_score, roc_curve=roc_curve)
    extract(REVISION / "build_revised_eval_tables.py", ["_bootstrap_data", "_bootstrap_functions"], ns)
    fake = types.ModuleType("build_revised_eval_tables")
    fake._bootstrap_data = ns["_bootstrap_data"]
    fake._bootstrap_functions = ns["_bootstrap_functions"]
    monkeypatch.setitem(sys.modules, "build_revised_eval_tables", fake)
    follow = {"np": np, "math": math, "json": json, "read_pickle": lambda path: unrolled,
              "cohort_fingerprint": lambda data: None}
    extract(REVISION / "followup_recompute.py", ["compact", "bootstrap_functions"], follow)
    row = {"test_pickle": "unused", "alarm_config_middle": json.dumps(alarm),
           "selected_threshold_middle": threshold}
    values, _ = follow["compact"](row)
    return values, follow["bootstrap_functions"]()


def test_shot_statistics_and_paired_bootstrap(data, revision, monkeypatch):
    alarm = {"smoothing": 1, "min_consecutive": 1, "cooldown": 0}
    base = data["test"]
    runs = {"A": {0: base, 1: perturb(base, 0.05, 1), 2: perturb(base, 0.05, 2)},
            "B": {0: perturb(base, 0.15, 3), 1: perturb(base, 0.15, 4), 2: perturb(base, 0.15, 5)}}
    thresholds = {"A": [0.55, 0.6, 0.65], "B": [0.5, 0.7, 0.75]}
    mine, theirs, original_functions = {}, {}, None
    for method, by_seed in runs.items():
        mine[method], theirs[method] = {}, {}
        for seed, unrolled in by_seed.items():
            threshold = thresholds[method][seed]
            ours = bootstrap.shot_statistics(unrolled, threshold, 0.040, alarm)
            original, original_functions = _original_compact(revision, unrolled, threshold, alarm, monkeypatch)
            assert list(ours) == list(original)
            for shot_id in ours:
                assert_same(ours[shot_id], original[shot_id])
                assert ours[shot_id].keys() == original[shot_id].keys()
            mine[method][seed], theirs[method][seed] = ours, original
    # Drop a few shots from one run: the comparison must use the common shots.
    for shot_id in list(mine["B"][1])[:3]:
        del mine["B"][1][shot_id], theirs["B"][1][shot_id]
    ours_functions = bootstrap.bootstrap_metric_functions()
    assert set(ours_functions) == set(original_functions)
    for method in runs:
        for seed in runs[method]:
            point = bootstrap.point_metrics(mine[method][seed])
            for name, fn in original_functions.items():
                assert same(point[name], fn(theirs[method][seed]), tol=1e-12), name
    ours = bootstrap.paired_bootstrap(mine, ours_functions, B=40, seed=20261007)
    original = orig_paper.paired_bootstrap(theirs, original_functions, B=40, seed=20261007)
    assert ours["n_common_shots"] == original["n_common_shots"] == len(base) - 3
    assert ours["excluded_by_method_seed"] == original["excluded_by_method_seed"]
    assert same(ours["method_metrics"], original["method_metrics"], tol=1e-12)

    def keyed(differences):
        return {(d["left"], d["right"], d["metric"]): d for d in differences}

    assert same(keyed(ours["differences"]), keyed(original["differences"]), tol=1e-12)
    assert list(ours_functions) == list(original_functions)
    # Paper comparison: Deadline AUPRC and F1 only, one pair.
    subset = bootstrap.bootstrap_metric_functions(("f1", "deadline_auprc"))
    ours = bootstrap.paired_bootstrap(mine, subset, B=25, pairs=[("A", "B")])
    original = orig_paper.paired_bootstrap(theirs, {k: original_functions[k] for k in subset}, B=25,
                                           seed=20261007, pairs=[("A", "B")])
    assert same(ours["differences"], original["differences"], tol=1e-12)


def test_calibration_bootstrap(data, revision):
    import json

    calibration, monitor, test = data["calibration"], data["monitor"], data["test"]
    pickles = {"cal": calibration, "mon": monitor, "test": test}
    ns = dict(revision)
    ns.update(validation_paths=lambda row, root=None: ("cal", "mon"), read_pickle=pickles.__getitem__,
              read_json=lambda path: {}, code_commit=lambda: "test", json=json)
    extract(REVISION / "threshold_stability.py", ["_summary", "evaluate_stability"], ns)
    row = {"test_pickle": "test", "calibration_json": "unused", "run_dir": "synthetic", "machine": "synthetic",
           "method": "synthetic", "seed": 0}
    original = ns["evaluate_stability"](row, None, B=12, seed=20261007, search="historical", fractions=(0.5, 1.0))
    mine = bootstrap.calibration_bootstrap(calibration, test, LIMITS["middle"], B=12, fractions=(0.5, 1.0))
    for fraction in ("0.5", "1.0"):
        assert same(mine["calibration_sizes"][fraction]["samples"],
                    original["calibration_sizes"][fraction]["samples"])
        assert same(mine["calibration_sizes"][fraction]["summaries"],
                    original["calibration_sizes"][fraction]["summaries"])


def test_selection_choice_key():
    ns = {"math": math}
    extract(SCRIPTS / "build_dcph_legacy_comparison_report.py", ["_number"], ns)
    extract(REVISION / "select_baseline_configs.py", ["choice_key"], ns)
    rng = np.random.default_rng(3)
    rows = []
    for index in range(60):
        rows.append({
            "run_dir": f"runs/x/{index:03d}",
            "monitor_deadline_f1": rng.choice([0.2, 0.4, None, float("nan")]),
            "monitor_recall": rng.choice([0.3, 0.5]),
            "monitor_precision": rng.choice([0.1, 0.6, None]),
            "monitor_far_per_24h": rng.choice([10.0, 100.0, None]),
            "horizon_ms": int(rng.choice([20, 40, 80, 120])),
            "k": rng.choice([None, 1, 3]),
            "learning_rate": float(rng.choice([1e-3, 1e-4])),
            "survtls_time_step_seconds": rng.choice([None, 0.001, 0.005]),
        })
    assert sorted(rows, key=selection.choice_key) == sorted(rows, key=ns["choice_key"])
    assert selection.select_configuration(rows)["selected"] == min(rows, key=ns["choice_key"])
