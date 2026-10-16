# Implementation notes: data pipeline, shared encoder, fixed-horizon EEP, training loop

## What was ported

| New module | Original source |
|---|---|
| `heep/data/prepare.py` | `scripts/prepare_fusion_data.py` (ffill path only, no flattop/onset annotations) |
| `heep/data/splits.py` | `lucas_processing.get_train_test_indices_from_Jinxiang_cases` (case 9) + `safe_time_validation.split_dataset_by_group`, called as in `LucasDataModule.setup` |
| `heep/data/dataset.py` | `lucas_processing.ModelReadyDataset` (eligibility, `time_until_disrupt_for_shot`, deadline/onset of `hazard_window_bounds`, `standardize`), `lucas.collate_fn`, CCNN `TrainPositiveLeadCutoff` (`truncate_at_horizon`) |
| `heep/data/synthetic.py` | new: tiny synthetic records for tests |
| `heep/models/encoder.py` | `models/sequence_encoder.py::PrefixSequenceEncoder` (`gru_mlp`, `gru`, `mlp` only) |
| `heep/models/targets.py` | `lightning_wrappers._tls_smoothing_target` (`q_kro`, `q_exp_param`), `_tls_hard_target`, `fusion-dp/models/survtls.py` |
| `heep/models/losses.py` | `lightning_wrappers._masked_shotmean`, `_tls_sequence_loss` (`loss_type=tls`), `_survtls_sequence_loss` |
| `heep/models/eep.py` | `models/tls_original.py::TLSOriginalSequenceEncoder` / `build_tls_original` (incl. survTLS bias init and priority-risk alarm logits) |
| `heep/training/optim.py` | `fusion-dp/optim.py` (AdamW, LinearLR + CosineAnnealingLR), ckconv `ChainedScheduler`, `lightning_wrappers.stable_clip_grad_norm_` |
| `heep/training/loop.py` | the PyTorch Lightning configuration of `scripts/train_fusiondp.py::_make_trainer` (ModelCheckpoint / EarlyStopping semantics, `nonfinite_action=stop_and_evaluate`) |
| `heep/training/monitor.py` | `ClassificationWrapper.validation_step` / `on_validation_epoch_end` (`val/time_step_auprc`, `val/deadline_auroc_40ms`) |
| `heep/training/predict.py` | `scripts/unrolled_predictions.py::build_unrolled_item`, prediction paths of `calibrate_fusiondp_threshold.py` and `evaluate_fusiondp_disruptionbench.py` |
| `heep/training/train.py` | `scripts/train_fusiondp.py --model tls` + the `--t-useful 0.040` calibration/evaluation dumps |
| `configs/{hard_eep,tls,survtls}.yaml` | values checked against the ~420 `fusiondp_resolved_config.yaml` files under `reports/` |

Run one experiment:

```
python -m heep.data.prepare --raw /path/to/20ja072_fig4_data.zip --machine d3d --out data/prepared
python -m heep.training.train --config configs/tls.yaml --machine d3d --seed 0 \
    --data-dir data/prepared --out runs/d3d/tls/h40/seed0 \
    [--set target.h_max=0.36 --set encoder.encoder=gru ...]
```

Tests: `python -m pytest tests/test_data_*.py tests/test_eep_*.py tests/test_training_*.py`
(run from the repository root).

## Verification against the original code (not shipped)

Scratch scripts imported the original modules and compared outputs on synthetic
data (CPU, torch 2.5.1, PL 2.0.6 as in `uv.lock`). All comparisons were
**bit-identical**:

* `prepare_machine` vs `prepare_fusion_data.main --resample-method ffill` (d3d/all,
  cmod/paper12, east/all; NaNs, duplicate timestamps, leading gaps, post-event rows);
* `split_shots` + `ShotDataset` + `collate` vs `LucasDataModule.setup()` (keys,
  order, normalized inputs, `time_until_disrupt`, onset/deadline) for 36 settings;
* network initialisation (same seed), logits, losses, gradients and alarm
  probabilities vs `build_tls_original` + `ClassificationWrapper` for q_kro,
  q_exp_param and survTLS with each encoder;
* four complete training runs vs `scripts/train_fusiondp.py` (TLS q_exp 14 epochs,
  Hard EEP with early stopping, survTLS, GRU-only with H=120 ms): identical
  per-epoch monitor metrics, best epoch, stop epoch and final weights;
* prediction pickles vs `calibrate_fusiondp_threshold.py --t-useful 0.040`
  (`val_{calibration,monitor}_unrolled.pkl`) and `evaluate_fusiondp_disruptionbench.py`
  (`test_unrolled_predictions.pkl`).

## Behaviour kept on purpose (worth knowing)

1. **Two monitors.** Early stopping (patience 100) uses the monitor-split
   *time-step AUPRC* against `1{R <= h_true}`; the checkpoint used for every
   reported result (`best_alarm_40ms.ckpt`) maximises the monitor *deadline AUROC
   at 40 ms*. Only the latter checkpoint is saved (`checkpoint.pt`). Values are
   rounded to float32 before comparison; ties keep the earlier epoch; the first
   epoch is always kept even if its score is NaN; a non-finite time-step AUPRC
   stops training (Lightning `check_finite`).
2. **Cohort horizon `h_true`** = dataset `t_useful` = training cohort: disruptive
   shots need a landmark with `R >= h_true`; the scaler is fitted on the eligible
   training shots; the monitor split during training uses the same cohort. Hard
   EEP: `h_true = horizon`; TLS: `h_true = cohort_horizon` (q_exp ignores it; it
   only sets the cohort and the early-stopping AUPRC horizon); survTLS:
   `h_true = horizon` = loss horizon = alarm `h_max`.
3. **Prediction pickles use the 40 ms evaluation cohort** (`data.eval_t_useful`):
   the original calibration/evaluation scripts rebuilt the datamodule with
   `t_useful = 0.040`, so the StandardScaler used for scoring is *refitted* on the
   training shots eligible at 40 ms and can differ slightly from the training
   scaler when `h_true != 40 ms`. Reproduced exactly (verified with an H=120 ms run).
4. **Normalization** is done in float64 and rounded once to float32 (the original
   passed float32 torch tensors to sklearn, which converts to float64).
5. **Test-split inference is one shot at a time**, calibration/monitor in padded
   batches of 50, as in the original scripts (keeps the pickles bit-identical).
6. **LR schedule.** `iters_per_epoch = n_train // 50` (floor, although epochs have
   `ceil` batches); LinearLR(1e-8 -> 1, 10 epochs) chained multiplicatively with
   CosineAnnealingLR(last_epoch = -warm-up). At paper scale this is warm-up +
   cosine within 0.6 % of the nominal curve; for tiny datasets it oscillates.
7. **RNG compatibility.** PL 2.0.6 creates and discards one training-DataLoader
   iterator before the first epoch; with the paper's single worker this consumes
   two global torch draws, emulated by `fit(..., rng_compat_draws=2)`. With it,
   same seed => same initial weights and shuffle order as the original runs.
8. **Gradient clipping** uses the float64 global norm (`stable_clip_grad_norm_`,
   paper runs had `nonfinite_action=stop_and_evaluate`); a non-finite loss or norm
   discards the update and stops training, keeping the best checkpoint so far.
9. **survTLS details:** `K = ceil(t_max / dt)` output bins but only the first
   `ceil(H / dt)` enter the loss; priority weights are zero for bin end-times
   beyond `H` (and ~0 at `H`), so bins beyond `H` are only bias-initialised; bias
   = logit of the timestep-averaged hazard labels of the training cohort over all
   `K` bins; alarm probability = `sigmoid(logit(clamp(risk, finfo.eps)))`. The
   at-risk weight is `u_k = 1 - sum_{j<k} pmf_j` (current `survtls.py`).
10. `pos_weight` = 1 for every resolved config (the shell default 1000 for q_kro
    was overridden); kept as `train.pos_weight`.
11. Prediction items also carry `onset` (tau-proxy: `deadline - tau + 1`, tau =
    10/75/200 steps for cmod/d3d/east) and `deadline` exactly as the original.
12. The split seed is fixed (42) and independent of the training `--seed`.

## Dropped

Linear interpolation (non-causal) and flattop/onset annotation options of the
preparation script; preparation statistics/summary fields; Jinxiang cases other
than 9; length augmentation, time/STFT/sliding-window input features, label
weights (all inactive in every resolved config); transformer and GELU encoder
variants; loss types other than `tls` (`q_kro`, `q_exp_param`) and `survtls`;
the L2-penalty implementation of weight decay (paper: 0) and the FlexConv/S4
parameter groups; Lightning, Hydra, OmegaConf, wandb, the gradient debugger,
the time-step-AUPRC `best.ckpt`, run audits/provenance. The Dataverse download
helper was removed on request (prepare takes the manually downloaded archive or
an extracted `*_for_nn.mat`).

## Decisions

* The evaluation-cohort scaler refit is kept, as in the original evaluation.
* `fit_scaler(records, train_keys, *, t_useful=0.040, ...)` returns a fitted
  sklearn `StandardScaler`; each method passes its own cohort horizon.
* The training cohort is `target.cohort_horizon` (TLS, Hard EEP) or
  `target.horizon` (survTLS); Hard EEP's target horizon can differ from its cohort.
* `train.py` writes `train_log.jsonl` (start line, one line per epoch, end line)
  instead of the original summary JSON.
