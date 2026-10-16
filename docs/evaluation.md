# Notes: evaluation (`heep/evaluation/`)

Scope: everything that turns saved score sequences (`predictions/<split>.pkl`,
unrolled format) into the paper's metrics, alarm policies and comparisons.
Numerics are ported unchanged; `tests/test_evaluation_regression.py` checks the
port against the original functions on synthetic predictions.

## Ported

| Module | Content | Original |
|---|---|---|
| `protocol.py` | deadline 40 ms, deadlines 10/40/100/300 ms, FAR budgets (d3d 110/220/1100, cmod 650/1300/6500, east 63/126/630), alarm config 1/1/0, configured threshold 0.5, 512 auto candidates, B=2000 / B=1000, seed 20261007 | `scripts/fixed_deadline40_evaluation_protocol.sh`, `scripts/calibrate_fusiondp_threshold.py`, `scripts/paper_revision/common.py` |
| `alarms.py` | alarm config, causal smoothing, alarm events, duration `D_i` (+ final median interval), exact transition levels | `fusion-dp/safe_time_validation.py` |
| `deadlines.py` | remaining-time mask (rel. tol. 1e-6), deadline index (`-1` = no landmark), event sequences | `src/disruptionbench/shot_classification.py`, `paper_metrics.event_sequences` |
| `ranking.py` | deadline shot scores, Deadline AUROC/AUPRC, recall at normal-shot FPR, partial AUROC | `shot_classification.py`, `paper_metrics.py` |
| `policy.py` | event metrics, selection conventions, threshold candidates, calibration per budget, `ThresholdIndex`, fixed-policy metrics, warning times | `safe_time_validation.py`, `calibrate_fusiondp_threshold.py`, `paper_revision/calibration_policy.py`, `cached_calibration.py`, `paper_metrics.py` |
| `curves.py` | exact Recall-FAR sweep, recall at FAR, log-grid resampling, multi-deadline ranking and policies | `safe_time_validation.compute_exact_far_operating_points`, `paper_metrics.py`, `paper_revision/compute_posthoc_metrics.py`, `multi_deadline_alarm_eval.py` |
| `bootstrap.py` | per-shot statistics, 12 bootstrap metrics, paired bootstrap, calibration bootstrap | `paper_metrics.paired_bootstrap`, `paper_revision/build_revised_eval_tables.py`, `followup_recompute.py`, `cached_calibration.py`, `threshold_stability.py` |
| `selection.py`, `select.py` | monitor-split selection (`choice_key`) | `paper_revision/select_baseline_configs.py`, `interval_followup_selection.py` |
| `disruptionbench.py` | DisruptionBench TPR/FPR/F1/precision/ROC AUC, Zhu AUC, mean warning time (appendix table) | `src/disruptionbench/metrics.py`, `paper_metrics.official_disruptionbench_metrics` |
| `evaluate_run.py`, `compare.py` | CLIs | calibration/evaluation scripts above |

## Dropped

wandb logging; protocol/provenance/SHA checks, manifests, fingerprints and
campaign/report machinery; model loading and inference (training code writes the
pickles); joint search over several alarm configurations; the bounded "sampled"
test-matched FAR search (`build_threshold_candidates_from_sequences`,
`compute_test_threshold_curve`); shot-level `shot_precision`; time-step AUPRC;
probability calibration (Brier/ECE); change-point metrics; the 21-threshold
DisruptionBench sweep; pooled calibration+monitor sensitivity; table and figure
rendering; `alarm_policy` metadata in metric dicts.

## Code vs. manuscript (code followed)

1. **Threshold candidates.** The paper's calibration used
   `build_threshold_candidates_from_predictions`: configured `{0.5}` plus up to
   512 sampled smoothed score levels in [0, 1] (all unique levels if <= 512,
   else 256 multiplicity-weighted nearest quantiles + the 256 largest unique
   values), each with `nextafter(level, 1)`. So up to 1025 thresholds are
   evaluated, and `{0, 1}` are *not* added. The manuscript says "at most 512
   automatically generated threshold candidates". The variant with fixed
   `{0, 1}` and 512 candidates in total (`build_threshold_candidates_from_sequences`)
   was used only by the non-default sampled test-matched FAR search and is not
   ported.
2. **Deadline AUPRC** is `sklearn.metrics.average_precision_score`, a step-wise
   sum rather than an integral of an interpolated PR curve.
3. **Selection tie-breaks.** After monitor F1, recall, precision, lower FAR,
   shorter horizon and fewer mixture components, the code also uses lower
   learning rate, smaller survTLS bin width and the run path.
4. **Calibration bootstrap.** 1000 replicates are drawn for each
   calibration-size fraction (0.25, 0.5, 0.75, 1.0), in that order, from one
   random stream; the reported table uses fraction 1.0. To reproduce its numbers
   keep the default fractions. Each replicate re-selects the threshold at the
   middle budget only.
5. **Recall-FAR resampling grid** is `logspace(0, 4, 200)` alarms per 24 h, i.e.
   recall is 0 below the first curve point and FAR values above 10^4 are not shown.

## Behaviour to know

- **Deadlines are derived from `w`.** The original 40 ms evaluation used the
  deadline index stored by the data module (`hazard_window_bounds`). The port
  derives it from `warning_time_until_disrupt` (tolerance
  `max(1e-6 w, 1e-12)` vs. `max(1e-6 w, 1e-9)`; the same for w >= 1 ms). The
  regression test checks that they agree. `stored_deadline=True` is available
  for legacy pickles that carry `deadline`.
- **Eligibility comes from the data, not from evaluation.** The paper evaluates
  the 40 ms cohort (`t_useful = 0.040` for calibration, monitor and test pickles,
  whatever the training horizon), and uses the same test pickle for every `w`.
  A disruptive shot with no landmark at least `w` before the disruption gets
  deadline `-1` (never detected, counted as a missed event) and ranking score
  `-1`, below the valid score range.
- **F1 conventions.** Raw `deadline_f1` is NaN when undefined. Selection uses
  0 (`selection_metrics`). Reports use `reported_f1` (0 when there are disruptive
  shots but no hit), and bootstrap F1 is `2TP/(2TP+FP+FN)`.
- **Calibration speed.** By default the candidates are scored with
  `ThresholdIndex` (exact per-shot alarm statistics, cooldown 0). This is
  identical to regenerating the alarms (`search="direct"`, checked in tests).
  The selected point is then recomputed with `event_metrics`.
- **Calibration bootstrap.** It uses the original cached policy, whose FAR sums
  hours with a dot product, so it agrees with direct calibration only to about
  1e-12 relative. The built-in reference check therefore uses
  `rel_tol = abs_tol = 1e-12` (the original used `abs_tol=1e-12` only, which is
  too strict when FAR values are large).
- **Paired bootstrap** uses the shot intersection across methods and seeds
  (reported in `excluded_by_method_seed`). The paper's final comparisons
  additionally required identical cohorts; with predictions from the same split
  and evaluation cohort the intersection is the full set.
- **Bootstrap recall at FPR** uses `roc_curve` with `drop_intermediate=True`, as
  in the original. The point estimate uses `drop_intermediate=False` with
  explicit ties, so the two can differ for collinear ROC points.
- **DisruptionBench metrics.** The original evaluator omits a metric it cannot
  compute; the port returns NaN. Zhu's AUC uses a strict `score > threshold`
  over 3001 thresholds and is vectorized with a running maximum (exact for
  float64 scores). `roc_curve_zhu` is not stored.
- **Warning times.** `before_onset_fraction` needs an `onset` index in the items.
  The public pickle format has none, so it is NaN (it is not reported in the paper).
- **Selection inputs.** `select` reads the monitor metrics from `metrics.json`
  (or recomputes them from calibration/monitor pickles; test pickles are never
  read). It reads the configuration from `config.yaml` by key search: horizon
  from `horizon_ms` (ms) or `h_true`/`horizon_seconds`/`horizon`/`t_useful` (s),
  `k`/`n_components`, `lr`/`learning_rate`,
  `survtls_time_step_seconds`/`time_step`. Runs whose seed is not 0 (from
  `config.yaml` `seed` or a `seed<k>` directory) are skipped.

## Unsure

- DSM/DCPH run configs were not written yet when this was done. If their
  mixture count is stored under a key other than `k`/`n_components`/
  `mixture_components`/`dsm_k`, extend `selection._K_KEYS`.
- The regression test executes some original script functions extracted with
  `ast`, because importing those scripts has side effects (directory creation
  and matplotlib configuration inside the original repository).
