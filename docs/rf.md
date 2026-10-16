# Implementation notes: random-forest baseline (`heep.baselines`)

## Ported

| New | Original research code |
|---|---|
| `heep/baselines/features.py::causal_features` | `src/disruption_detect/statistical_baselines.py::causal_features` (`method='rf'`) |
| `heep/baselines/features.py::paper_signal_indices`, `PAPER_PHYSICAL_SIGNALS` | `scripts/paper_revision/train_random_forest_baseline.py::paper_signal_indices`, `scripts/prepare_fusion_data.py::PAPER_PHYSICAL_SIGNALS` |
| `heep/baselines/rf.py::training_landmarks`, `hard_target`, `fit_forest` | `train_random_forest_baseline.py::training_landmarks`, `train`; `fusion-dp/datamodules/lucas_processing.py::time_until_disrupt_for_shot` |
| `heep/baselines/rf.py::predict_shot` | `statistical_baselines.py::StatisticalModel.predict_risk_horizon` |
| `heep/baselines/rf.py::fit_and_predict` (cohorts, scalers) | `train` + `scripts/calibrate_fusiondp_threshold.py` / `scripts/evaluate_fusiondp_disruptionbench.py` (`prediction_mode=survival`, `--t-useful 0.040`) |
| `heep/baselines/rf.py::unrolled_item` | `scripts/unrolled_predictions.py::build_unrolled_item` |
| `configs/rf.yaml` | `cfg.train.statistical_baseline` of the resolved RF configs, e.g. `reports/paper_revision/causal_ffill_full_20261011/heartbeat_20261011_062230/CPU_seven_retrieved/outputs/.../d3d_rf_h120ms_causal_ffill_full_20261011_rf/fusiondp_resolved_config.yaml`; H=240/360 from `scripts/paper_revision/interval_followup_contract.py::rf_reference` |

Run: `python -m heep.baselines.rf --machine d3d --horizon-ms 120 --seed 0 --data-dir <prepare out_dir> --out runs/d3d/rf/h120/seed0 [--config configs/rf.yaml] [--n-jobs 4]`.
Writes `config.yaml`, `model.pkl` (`{'format','estimator','metadata'}`, `rf.load_model`),
`train_log.jsonl` (one line, includes the per-shot training landmark counts that the
original stored in `training_termination.json` as `training_shots`) and
`predictions/{calibration,monitor,test}.pkl`.

## Protocol as found in the code

- Inputs are the **standardized** prepared channels (scaler fitted on the training
  split, all channels, per channel), from which the nine signals are selected by name.
  Machine indicators and the extra d3d/east channels are not used.
- Features: current value + causal inclusive 50 ms (11 samples) and 250 ms (51 samples)
  window mean, population std and OLS slope per second; 63 columns; computed in float64
  and returned as float32.
- Training cohort = the training split loaded with `t_useful = H` (the RF reference
  configs set `dataset.params.t_useful` to the horizon for every H, including 240/360):
  shots of length 15..2048, disruptive shots without a sample with `R >= t_useful` dropped.
  Training shots are visited in split order (sorted by `str(key)`).
- Landmarks: one `np.random.default_rng(seed)` for the whole split;
  `np.sort(rng.choice(T, min(T, 200), replace=False))` per shot (called even when T <= 200).
- Target: `R <= H` on `time_until_disrupt` (float32, `+inf` for non-disruptive shots),
  compared in **float32** (`float32_array <= python_float` in the original). This matters
  for H = 0.36 s because `float32(0.36) > 0.36`.
- `RandomForestClassifier(n_estimators=500, min_samples_leaf=20, class_weight=None,
  random_state=seed)`, one fit, no checkpoint/epoch selection. The RF seed is the run seed;
  the data split seed is fixed at 42.
- Scoring: calibration/monitor/test shots loaded with `t_useful = 0.040`; the scaler is
  **refitted on the training split under `t_useful = 0.040`** because the original
  evaluation scripts rebuild the data module with `--t-useful 0.040`. When the eligible
  training sets under H and 0.040 differ (short disruptive training shots), the
  training-time and scoring-time scalers differ slightly; this is reproduced on purpose.
  `proba_shot[t]` = `predict_proba(features[t])[:, class 1]` over the full shot.

## Dropped

Linear CPH (`method='cph'`, 36 features, auton-survival), the `StatisticalModel` torch
wrapper and checkpoint-format probing, OmegaConf/Lightning data module, config parity
checks, provenance/code-commit metadata, the post-training calibration/evaluation
subprocesses (handled by `heep.evaluation`), `onset`/`deadline` fields and the
onset-annotation branch of `build_unrolled_item` (prepared records have no onset
annotations; the public prediction format omits them).

## Behaviour to be aware of / unsure about

1. **Paper vs code target.** The paper writes `1{0 < R <= H}`; the code uses `1{R <= H}`.
   Data preparation clips `R` at 0, so the final sample of a disruptive shot (`R == 0`)
   is a positive training landmark. Ported as in the code.
2. **Normalization rounding.** The original calls `StandardScaler.transform` on torch
   tensors, which sklearn upcasts to float64, so the input is normalized in float64 and
   rounded once to float32. `heep.data.dataset` does the same.
3. **Scaler cohorts.** `rf.fit_split_scaler` calls `fit_scaler(records, train_keys,
   t_useful=...)`, which fits on the training shots eligible under that `t_useful`
   (H for training, 0.040 for scoring).
4. **Tests.** `tests/test_rf_baseline.py` uses the real `heep.data` modules and, for the
   end-to-end regression, also a stand-in of `ShotDataset`/`fit_scaler` with the original
   normalization, so the RF code is verified independently of the data module. The
   regression compares bit-exact landmarks, targets, training counts and
   calibration/monitor/test predictions with the original `ModelReadyDataset` +
   `training_landmarks` + `StatisticalModel` + `build_unrolled_item` for H = 20, 120, 360.
   The stand-in can be deleted once the real module passes.
5. **Prediction threads.** The original scored with `n_jobs = OMP_NUM_THREADS`; threaded
   `predict_proba` sums tree probabilities in completion order (last-bit nondeterminism).
   The port fits with `--n-jobs` (trees are identical for any value) and scores with
   `n_jobs=1` (tree order). Bit-identical forests also require the same scikit-learn
   version as the original runs.
6. `records_path` mirrors `heep.data.prepare.load_records` (`<data_dir>/<machine>/records.pkl`,
   falling back to `<data_dir>/records.pkl`).
