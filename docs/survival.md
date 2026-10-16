# Implementation notes: DSM and DCPH (`heep.models.dsm`, `heep.models.dcph`, `heep.training.train_survival`)

## Ported

| New | Original research code |
|---|---|
| `models/dsm.py::DSMNetwork` | `src/disruption_detect/prefix_dsm.py::PrefixDeepSurvivalMachinesTorch`, `auton-survival/.../dsm/dsm_torch.py::_init_dsm_layers` (single-risk Weibull only) |
| `models/dsm.py::weibull_log_terms`, `dsm_timestep_nll`, `dsm_nll_shotmean`, `unconditional_weibull_nll_shotmean` | `src/disruption_detect/dsm_nll.py` (`_component_log_terms`, `PrefixDsmNllShotMeanObjective`, `UnconditionalDsmNllShotMeanObjective`) |
| `models/dsm.py::DSMNetwork.log_survival*`, `horizon_risk` | `auton-survival/.../dsm/losses.py::_weibull_cdf`, `auton_survival_adapter._predict_recurrent_dsm_risk_horizon` |
| `models/dsm.py::pretrain_weibull` | `auton-survival/.../dsm/utilities.py::pretrain_dsm` |
| `models/dcph.py::DCPHNetwork` | `src/disruption_detect/prefix_dcph.py::PrefixDeepCoxPHTorch` |
| `models/dcph.py::cox_partial_likelihood` | `auton-survival/.../cph/dcph_utilities.py::partial_ll_loss` (`eps=0`) |
| `models/dcph.py::BreslowBaseline` | `fit_breslow_from_scores` + `sksurv.linear_model.coxph.BreslowEstimator` (written from the definition; same floating-point order) |
| `models/dcph.py::survival_at_horizon`, `horizon_risk` | `dcph_utilities.predict_survival` (fast path), `_predict_prefix_dcph_risk_horizon` |
| `training/train_survival.py::survival_targets` | `fusion-dp/datamodules/lucas_processing.py::survival_targets_for_shot` + `_dataset_to_split` |
| `train_dsm` | `utilities.py::train_dsm`, `DSMBase.fit`, `PrefixDeepSurvivalMachines._preprocess_training_data`, `_fit_dsm` (`tls_fair`) |
| `train_dcph` | `dcph_utilities.py::train_dcph`/`train_step`, `PrefixDeepCoxPH._preprocess_training_data`, `_fit_dcph` |
| `survival_monitor_score`, `dsm_monitor_pass`, `fit_breslow`, `dcph_monitor_loss` | `_DsmDeadlineAurocMonitor`, `_DcphEpochMonitor`, `_fit_prefix_dcph_breslow`, `_prefix_dcph_partial_likelihood` |
| `alarm_scores`, `write_survival_predictions` | `AutonSurvivalModel.predict_risk_horizon` via `calibrate_fusiondp_threshold.py` / `evaluate_fusiondp_disruptionbench.py` (`--t-useful 0.040`) |
| `configs/dsm.yaml`, `configs/dcph.yaml` | resolved `fusiondp_resolved_config.yaml` with `model.type` dsm (`training_protocol: tls_fair`, 54 files) / dcph (19 files) |

Run: `python -m heep.training.train_survival --config configs/dsm.yaml --machine d3d --seed 0 --data-dir <prepared> --out runs/d3d/dsm/h40_k3/seed0 --set target.horizon=0.04 --set model.k=3` (DCPH: `configs/dcph.yaml`, only `target.horizon`).
Grids: DSM H ∈ {20,40,80,120} ms × M ∈ {1,3}; DCPH H ∈ {20,40,80,120} ms.

## Settings confirmed in the resolved configs (all machines, seeds)
`t_useful = horizon_seconds = H`; encoder gru_mlp (64, LayerNorm, BPTT 256, MLP window 10/64/2); AdamW lr 1e-3, wd 0, cosine with 10 warm-up epochs (`paper_optimizer_protocol: fusiondp`); batch 50 shots; 210 epochs; grad clip 1.0; `max_epochs_no_improvement: 100`; `nonfinite_action: stop_and_evaluate`; DSM: Weibull, epoch sampling disabled, pretraining 10000 iters / lr 1e-2 / threshold 1e-4 / patience 3, monitor deadline AUROC at 40 ms; DCPH: risk_set_mode minibatch, monitor deadline AUROC at 40 ms.

## Behaviour reproduced (verified against the originals in `tests/test_survival_regression.py`)
- Same seed gives the same initial weights. The pretraining model creates auton-survival's unused `Linear(1,1)` layers, so the torch RNG state afterwards matches. That state drives the DSM epoch shuffles.
- DSM: float64; the shot order is shuffled once with `np.random.seed(seed)`, then `torch.randperm` runs every epoch; `int(n/bs)+1` batches. A monitor evaluation also runs at epoch −1, after pretraining. Early stopping counts epochs whose monitor NLL is `>=` the *previous* epoch's. The checkpoint is the best monitor deadline AUROC; if no score was ever finite, it is the lowest monitor NLL.
- Pretraining stopping rule: a counter goes up whenever |Δ val loss| < 1e-4 and is never reset; training stops at 3. The final parameters are returned, not the best. Gradient clipping at 1.0 is applied here too.
- DSM horizon: `_weibull_cdf` builds `torch.tensor(t)` in float32, so **H is rounded to float32** in both the monitor and the predictions.
- DCPH: float32; shuffle with `RandomState(seed)`, then a per-epoch generator seeded with `seed+epoch`. Batches without any event skip both the optimizer step and the scheduler step. The monitor loss is a single partial likelihood over all monitor landmarks, in float64. Early stopping compares against the best loss. A Breslow fit on the training split is redone at every monitor evaluation and once more for the final model.
- DCPH risk uses `S0` at the **first baseline time ≥ H** (historical bfill lookup), with `exp(g)` computed in float32. The monitor uses float64 H. Predictions use float32(H).
- Monitor eligibility uses the survival residual time (`event_time − time`, float32), not the record's `time_until_disrupt`, exactly as `_dataset_recurrent_sequence_payload`. A score is discarded when fewer than 99.9% of risks are finite or their std is ≤ 1e-12.
- Prediction pickles: 40 ms evaluation cohort with the scaler refitted (as in `heep.training.predict`). The score is `(1 − float32(clip(S,0,1))).clamp(0,1)`, which reproduces the float32 quantisation (and the resulting ties) of the original evaluation path. This is checked bit-for-bit for DSM.
- End-to-end parity: 3 epochs of `train_dsm` against `PrefixDeepSurvivalMachines.fit` give the same selected epoch and weights to 1e-8. For `train_dcph` against `PrefixDeepCoxPH.fit`, weights agree to about 1e-8, except two biases that only shift every log-risk by a constant (the LayerNorm output bias and the last window-MLP bias). The partial likelihood does not depend on them, so their gradients are rounding noise that Adam turns into ±lr steps. The horizon risk does not depend on them either, and it is compared directly.

## Dropped
Normal/LogNormal distributions, competing risks, the legacy DSM protocol (one sampled landmark per shot, `epoch_sampling`), recurrent/MLP DSM, DCM, the DSM-survTLS loss, time-step-AUPRC monitors, `risk_set_mode=full`, the random tie jitter (`tie_eps>0`), diagnostics/wandb/gradient-debug, chunked inference, and pickled auton-survival checkpoints. The checkpoint is now `checkpoint.pt` holding the state dict and the Breslow arrays; `load_checkpoint` reads it.

## Unsure / to flag
- **The paper says DSM optimises a lower bound (ELBO), but every run used `elbo=False`** (exact mixture likelihood, hard-coded in `_fit_dsm`). The config default is `model.elbo: false`, which matches the code. `elbo: true` is also implemented. The manuscript wording (method.tex, appendix table) may need changing.
- Batches are padded to the batch maximum, not the global maximum, and monitor quantities are computed in batches. Differences are ulp-level only.
- The original computed the DSM validation loss in train mode with grad enabled; here it uses eval mode under `no_grad`. Values are identical (dropout is 0; BPTT chunking does not change forward values).
- Licensing: the auton-survival code is MIT, and the notice is reproduced in `heep/models/dsm.py`. scikit-survival is GPL-3.0, so no sksurv code was copied. The Breslow estimator is written from its definition, and tests show it matches sksurv 0.26 bit-for-bit.
- Possible hook for other areas: `heep.training.predict.predict_unrolled` hard-codes `sigmoid(model.alarm_logits)`. Adding a `score_fn` argument would let `predict_survival_unrolled` reuse it. `heep.training.loop.fit` was not reused because the survival loops differ in shuffling, epoch −1 monitoring, no-event batch skipping, loss-based early stopping and fallback selection.
- `heep.training.optim.WarmupCosineSchedule` divides by zero when `epochs == warmup_epochs`, and gives huge learning rates when `epochs < 2*warmup` with few iterations. Only tiny test configs hit this. It belongs to the optim owner.
