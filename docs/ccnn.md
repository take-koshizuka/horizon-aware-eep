# Implementation notes: CCNN binary-classification baseline (`heep.models.ccnn`, `heep.training.train_ccnn`)

## Ported

| New | Original research code |
|---|---|
| `heep/models/ccnn/functional.py` | `fusion-dp/ckconv/nn/functional/causal_conv.py` (causal, separable branch only) |
| `heep/models/ccnn/magnet.py` | `fusion-dp/ckconv/nn/ck/magnet.py`, `ck/mfn.py` (`MFNBase`, `gaussian_window`) |
| `heep/models/ccnn/flexconv.py` | `fusion-dp/ckconv/nn/ckconv.py::CKConvBase`, `ckconv/nn/flexconv.py` (`FlexConvBase`, `SeparableFlexConv`, Gaussian mask/root functions) |
| `heep/models/ccnn/network.py` | `fusion-dp/models/resnet.py` (`ResNetBase`, `ResNet_sequence.forward`), `models/modules/s4_block.py`, `models/ccnn.py` |
| `heep/models/ccnn/prefix.py` | `scripts/prefix_final_inference.py::prefix_final_probabilities` |
| `heep/training/train_ccnn.py` | `scripts/run_d3d_gru_train.sh` (METHOD=ccnn), `scripts/train_fusiondp.py` (`--model ccnn --loss-type binary --prefix-deadline-monitor`), `scripts/paper_revision/ccnn_protocol.py` (`TrainPositiveLeadCutoff`, `PrefixDeadlineAUROC`), `models/lightning_wrappers.py` (binary `_shot_loss`), prefix_final paths of `calibrate_fusiondp_threshold.py` / `evaluate_fusiondp_disruptionbench.py` |
| `configs/ccnn.yaml` | the 30 resolved CCNN configs `reports/paper_revision/causal_ffill_full_20261011/**/ccnn/**/fusiondp_resolved_config.yaml` |

The MIT licence of fusion-dp/ckconv (Copyright (c) 2022 David Knigge) is reproduced in the
`heep/models/ccnn/__init__.py` docstring. Parameter/buffer names equal the original, and
`CCNNClassifier` stores the network as `network.` like the Lightning checkpoints.

Reused (not duplicated): `heep.data` (records, split, `fit_scaler`, `ShotDataset(truncate_at_horizon=True)`,
`collate`), `heep.training.optim`, `heep.training.loop.fit`, `heep.training.monitor.monitor_metrics`
(deadline AUROC, w=40 ms), `heep.training.predict.write_predictions`, `heep.training.train.seed_everything`.
The classifier exposes `alarm_logits(x [B,T,C], lengths)` = prefix-final logits (`-inf` where the
original fixes the score at 0), so monitor and prediction code work unchanged.

Run: `python -m heep.training.train_ccnn --config configs/ccnn.yaml --machine d3d --seed 0 --data-dir <prepared> --out runs/d3d/ccnn/h120/seed0 [--horizon-ms 120] [--set train.epochs=1]`.
`load_model(run_dir)` rebuilds the trained classifier.

## Protocol verified against the resolved configs (all 30 identical except machine, H, seed)

- `model.type=ccnn`, `train.loss_type=binary` (BCEWithLogits, `pos_weight=1` tensor), shot logit =
  `out_layer(masked time mean of BN(blocks(x)))`.
- Network: ResNet, 18 channels, 2 S4 blocks (prenorm, BatchNorm, GELU), SeparableFlexConv, causal,
  `use_fft=true`, MAGNet kernel (8 hidden, 1 layer, omega_0 9.54596, chang init), Gaussian mask
  (init 0.075, threshold 0.1, dynamic cropping, fixed mean), dropout 0.
- **Learning rate 1e-3 confirmed** in all 30 runs (`optimizer.lr: 0.001`). The repo defaults
  (`fusion-dp/cfg/config.yaml` 2e-2, `configs/train.yaml` 0.002) are overridden by the run script.
  AdamW, weight decay 0, warm-up 10 epochs + cosine per step, batch 50, max 210 epochs, grad clip 1.0
  (float64 norm), `nonfinite_action=stop_and_evaluate`.
- **H grid {20,40,80,120} ms confirmed** (`dataset.params.t_useful = train.tls.h_true = H`). The
  per-device default in `configs/ccnn.yaml` (cmod 20, d3d 120, east 120) is *inferred* from the
  seed-1/2 replica runs (`replicas_encoders_20261011_140401/fits/ccnn_<m>_h<H>_...`); no explicit
  selection file was found.
- **No random clipping confirmed**: `dataset.augment=false` (forced when the prefix monitor is on),
  `end_cutoff_timesteps=0`; `len_aug_args.nondisr_cut_prob=0.3` is present but inert.
- Truncation (`TrainPositiveLeadCutoff`): only *disruptive training* shots, keeping `x[:d+1]` with `d`
  the last sample with `R >= H`; monitor/calibration/test untruncated. Scaler fitted on the full
  eligible training shots (cohort `t_useful=H`) before truncation.
- Monitor (`PrefixDeadlineAUROC`): prefix-final deadline AUROC at 40 ms on the monitor split of the
  training cohort (`t_useful=H`), alarm config (1,1,0). It is **both** the checkpoint and the
  early-stopping metric (patience 100) — unlike TLS, which early-stops on time-step AUPRC.
- Predictions: prefix-final, `min_prefix_length=15` (score 0 before), `prefix_batch_size=128`,
  40 ms evaluation cohort with the scaler refitted on that cohort (as `--t-useful 0.04` in the
  original calibration/evaluation scripts).

## Behaviour reproduced on purpose / to be aware of

1. **Data-dependent kernel length.** `kernel.size=same` fixes every FlexConv's `train_length` at the
   first forward call; in the original that was Lightning's sanity check (fit-time val loop: eval,
   `torch.no_grad`, `isolate_rng`) on the first monitor batch (50 shots) → kernel positions span the
   padded length of that batch; Chang init also happens then. `train_ccnn.sanity_forward` reproduces
   this (RNG isolated); the length is logged as `kernel_train_length` and saved in the state dict.
   (Lightning ≥2.0 uses `torch.no_grad` here; with inference mode the original training would crash.)
2. **FFT convolution bug.** `fftconv1d` calls `irfft` without `n`; when the padded length
   `T + K - 1` is odd the result is not the convolution (≈85 % relative error in a test) and is not
   causal. The FFT path is used when the cropped kernel exceeds 50 taps (kernel ≈ 8 % of
   `train_length`). Kept verbatim (fixing it changes results). In prefix-final scoring the input
   beyond the prefix is zero padding, so scores never use future samples, but they depend on the
   padded chunk length — which is why the 128-prefix chunking is kept exactly.
3. BatchNorm batch statistics in training include zero-padded time steps (original behaviour).
4. `sigmoid(alarm_logits)` used by `heep.training.predict`/`monitor` may differ from the original
   per-chunk sigmoid by ≤1 float32 ulp (vectorised vs scalar kernels). `CCNNClassifier.alarm_probabilities`
   / `prefix_final_probabilities` are bit-identical to the original.
5. RNG: model construction draws identical to the original (tested); per epoch the loop draws as
   Lightning (train loader + one monitor DataLoader iterator), so CPU runs follow the original stream.
   GPU runs cannot be reproduced bit-for-bit.

## Hooks suggested for the shared modules (not edited)

- `heep.training.predict.predict_unrolled` and `heep.training.monitor.collect_monitor_outputs`: use
  `model.alarm_probabilities(x, lengths)` when the model defines it (else `sigmoid(alarm_logits)`),
  to get bit-exact original CCNN probabilities (item 4).
- `monitor_metrics` always computes `time_step_auprc`; for CCNN it is logged but unused.

## Dropped

All other ckconv kernels (SIREN, MLP, RFNet, Fourier/GaborNet, steerable MAGNet), sigmoid/Hann masks,
non-causal/non-separable/point-cloud convs, S4/S4-hazy, other residual blocks, width factors,
downsampling, `forward_unrolled`, zero-probability dropout layers, stored `conv_kernel`, hooks,
visualisation, wandb, Lightning, gradient-debug artifacts, config parity/provenance, focal loss.

## Tests

`tests/test_ccnn_model.py` (units), `tests/test_ccnn_regression.py` (original code via `sys.path`:
same-seed init, identical outputs/gradients for same weights and input in FFT and direct regimes,
3 identical AdamW steps, bit-identical prefix probabilities, lead-cutoff dataset, prefix monitor
AUROC, config vs all 30 resolved configs), `tests/test_ccnn_cli.py` (config layering, sanity forward,
1-epoch `python -m` smoke run).
