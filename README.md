# Horizon-Aware Early Event Prediction for Tokamak Disruption Alarms

[![arXiv](https://img.shields.io/badge/arXiv-2609.24443-b31b1b.svg)](https://arxiv.org/abs/2609.24443)

Code for the paper *Horizon-Aware Early Event Prediction for Tokamak
Disruption Alarms* ([arXiv:2609.24443](https://arxiv.org/abs/2609.24443)). It trains and evaluates the seven predictors compared in
the paper on the DIII-D, Alcator C-Mod, and EAST databases of DisruptionBench:

| Method | Prediction target | Entry point | Config |
|---|---|---|---|
| CCNN | binary classification (shot label) | `heep.training.train_ccnn` | `configs/ccnn.yaml` |
| DSM | survival analysis (Weibull mixture) | `heep.training.train_survival` | `configs/dsm.yaml` |
| DCPH | survival analysis (deep Cox PH) | `heep.training.train_survival` | `configs/dcph.yaml` |
| survTLS | horizon-truncated survival analysis | `heep.training.train` | `configs/survtls.yaml` |
| RF | fixed-horizon EEP, hard target | `heep.baselines.rf` | `configs/rf.yaml` |
| Hard EEP | fixed-horizon EEP, hard target | `heep.training.train` | `configs/hard_eep.yaml` |
| TLS | fixed-horizon EEP, temporal label smoothing | `heep.training.train` | `configs/tls.yaml` |

All neural predictors except CCNN share one causal encoder (a GRU over the
discharge history and an MLP over the most recent 10 samples). Every run
writes the alarm score of every landmark for the calibration, monitoring, and
test shots; `heep.evaluation` turns these scores into the paper's metrics.

## Installation

Python 3.11 or later and PyTorch 2.2 to 2.7 (the paper used PyTorch 2.5.1).
From PyTorch 2.8 on, the chained warm-up/cosine learning-rate schedule
produces different learning rates, so `pyproject.toml` caps the version.

```bash
pip install -e .
```

Runs on CPU or a CUDA GPU (`--device cuda`). The paper's runs used one GPU
per training run.

## Data

The experiments use the DIII-D, Alcator C-Mod, and EAST disruption databases
of Zhu et al., which are also the databases of DisruptionBench. Download
`20ja072_fig4_data.zip` (182 MB) from the Harvard Dataverse dataset
[doi:10.7910/DVN/XIOHW1](https://doi.org/10.7910/DVN/XIOHW1), either from the
web page or with

```bash
mkdir -p raw
curl -L -o raw/20ja072_fig4_data.zip \
  "https://dataverse.harvard.edu/api/access/datafile/4841984"
md5sum raw/20ja072_fig4_data.zip   # b605a694bc3ff5038dc3b27c5e91b23b
```

The archive contains `d3d_for_nn.mat`, `C_Mod_for_nn.mat`, and
`EAST_for_nn.mat`. Prepare each device once:

```bash
for m in d3d cmod east; do
  python -m heep.data.prepare --raw raw/20ja072_fig4_data.zip --machine $m --out data
done
```

This places every signal on a causal 5 ms grid by forward filling only
previously observed values, removes the rows after the disruption and the
leading rows before every signal has been observed, and writes
`data/<machine>/records.pkl` with a JSON summary. DIII-D and EAST keep all
twelve database signals; C-Mod uses the nine common signals plus three
machine-indicator channels. The split into training (60%), calibration (10%),
monitoring (10%), and test (20%) shots is fixed (seed 42, stratified by
outcome) and recomputed by every run.

## Training

Each command trains one configuration with one seed and writes a run
directory containing `config.yaml`, the checkpoint, `train_log.jsonl`, and
`predictions/{calibration,monitor,test}.pkl`.

```bash
# TLS with the bounds selected for DIII-D (configs/tls.yaml, section machines)
python -m heep.training.train --config configs/tls.yaml --machine d3d --seed 0 \
  --data-dir data --out runs/d3d/tls/selected/seed0 --device cuda

# any option can be overridden, e.g. a candidate of the TLS search
python -m heep.training.train --config configs/tls.yaml --machine d3d --seed 0 \
  --data-dir data --out runs/d3d/tls/h20_80/seed0 \
  --set target.h_min=0.02 --set target.h_max=0.08 --set target.cohort_horizon=0.12

python -m heep.training.train_survival --config configs/dsm.yaml --machine d3d --seed 0 \
  --data-dir data --out runs/d3d/dsm/h120_k1/seed0 --set target.horizon=0.12 --set model.k=1
python -m heep.training.train_ccnn --config configs/ccnn.yaml --machine d3d --seed 0 \
  --data-dir data --out runs/d3d/ccnn/h120/seed0 --horizon-ms 120
python -m heep.baselines.rf --machine d3d --horizon-ms 120 --seed 0 \
  --data-dir data --out runs/d3d/rf/h120/seed0
```

Times are in seconds in the configs (`0.04` = 40 ms). The `machines` section
of each config holds the configuration selected for each device in the paper;
it is applied automatically and can be overridden with `--set`. The search
grids are listed in the configs (`sweep`, `horizons_ms`) and in Appendix B of
the paper:

- CCNN, DSM, DCPH: H in {20, 40, 80, 120} ms; DSM also M in {1, 3}.
- RF, survTLS: H in {20, 40, 80, 120, 240, 360} ms; survTLS also
  (bin width, learning rate) in {(1 ms, 1e-4), (5 ms, 1e-4), (5 ms, 1e-3)}.
- TLS: the 22 intervals (h_min, h_max) of Table 11 of the paper (listed in `configs/tls.yaml`).
- Hard EEP: H = h_min (main) or H = h_max of the selected TLS bounds,
  trained on the TLS cohort (`target.cohort_horizon`).
- Encoder ablation: `--set encoder.encoder=gru` or `mlp`.

## Selection and evaluation

The protocol of the paper is:

1. Train every candidate configuration with seed 0.
2. Evaluate each run: thresholds are calibrated on the calibration shots for
   the device's three false-alarm budgets, and the monitoring shots give the
   fixed-policy Deadline F1.
   ```bash
   python -m heep.evaluation.evaluate_run --run-dir runs/d3d/tls/h20_80/seed0 --machine d3d
   ```
3. Select the configuration with the largest monitoring Deadline F1 at the
   middle budget (test data are never read):
   ```bash
   python -m heep.evaluation.select --runs 'runs/d3d/tls/*/seed0' --machine d3d
   ```
4. Train the selected configuration with seeds 1 and 2 and evaluate all three
   seeds. `metrics.json` contains the test Deadline AUPRC/AUROC, recall at a
   normal-shot false-positive rate, the fixed-policy Deadline Recall, alarm
   precision, Deadline F1 and false alarms per 24 h for each budget, the
   ranking at the deadlines 10, 40, 100, and 300 ms, warning times, and the
   Recall–FAR curve. `--calibration-bootstrap 1000` adds the calibration
   resampling of the paper.
5. Compare two methods with the paired shot-level bootstrap
   (2,000 replicates, stratified by outcome):
   ```bash
   python -m heep.evaluation.compare --machine d3d \
     --left runs/d3d/tls/selected/seed{0,1,2} --right runs/d3d/rf/h120/seed{0,1,2} \
     --left-name TLS --right-name RF
   ```

## Checking the installation

```bash
bash scripts/smoke_test.sh     # every method for two epochs on synthetic data
pytest tests                   # unit tests
```

Some tests compare the implementation with the original research code; they
are skipped unless that code is available (`HEEP_ORIGINAL_REPO`).

## Repository layout

```
heep/data/         preprocessing (causal forward fill), split, normalization, datasets
heep/models/       shared encoder, TLS / Hard EEP / survTLS heads and targets, DSM, DCPH, CCNN
heep/baselines/    random forest with causal window features
heep/training/     optimizer and schedule, training loops, checkpoint monitor, prediction writer
heep/evaluation/   alarm operator, calibration, metrics, curves, bootstrap, selection
configs/           paper settings and the selected configuration per device
docs/              implementation notes per component
```

## Implementation notes

This code reproduces the numerical behaviour of the research code used for the
paper; `docs/` lists the details per component. Points worth knowing:

- The checkpoint is the epoch with the largest monitoring Deadline AUROC at
  40 ms. Early stopping (100 epochs) uses the monitoring time-step AUPRC for
  the EEP family and the Deadline AUROC for CCNN.
- Calibration, monitoring, and test scores are computed on the 40 ms
  evaluation cohort, with the normalization refitted on the training shots
  eligible at 40 ms, as in the original evaluation.
- The end of a non-disruptive discharge is treated as right censoring by DSM
  and DCPH and as a terminal event (negative labels) by the EEP targets and
  survTLS.
- survTLS weights the hazard loss of bin k by the soft at-risk probability
  1 - sum_{j<k} f_j.
- DSM is trained with the exact mixture likelihood (no ELBO).
- CCNN keeps the original FFT convolution, which is inexact for odd padded
  lengths; prefix-final scoring nevertheless uses no future samples.

## License and credits

MIT License (see `LICENSE`). `heep/models/ccnn` is adapted from the CCNN code
of D. Knigge et al. (MIT), and `heep/models/dsm.py` and `heep/models/dcph.py`
port parts of Auton-Survival (Carnegie Mellon University Auton Lab, MIT).
The original licence texts are kept in the module headers.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{koshizuka2026horizon,
  title         = {Horizon-Aware Early Event Prediction for Tokamak Disruption Alarms},
  author        = {Koshizuka, Takeshi and Yaguchi, Takaharu},
  journal       = {arXiv preprint arXiv:2609.24443},
  year          = {2026},
  eprint        = {2609.24443},
  archivePrefix = {arXiv},
  primaryClass  = {physics.plasm-ph},
  url           = {https://arxiv.org/abs/2609.24443}
}
```
