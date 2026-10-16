"""Constants of the fixed evaluation protocol used in the paper.

The values reproduce the ``deadline40_far3_v3_exact`` protocol of the research
repository:

* ``scripts/fixed_deadline40_evaluation_protocol.sh`` (deadline, FAR budgets,
  configured threshold 0.5, 512 automatic candidates, alarm configuration 1/1/0),
* ``scripts/calibrate_fusiondp_threshold.py`` (``DEFAULT_FAR_LIMITS_BY_MACHINE``),
* ``scripts/paper_revision/common.py`` (``FAR_LIMITS``),
* ``scripts/paper_revision/compute_posthoc_metrics.py`` (evaluation deadlines),
* ``scripts/paper_revision/build_revised_eval_tables.py`` and
  ``threshold_stability.py`` (bootstrap sizes and seed).
"""

from __future__ import annotations

#: Required warning lead time ``w`` of the primary evaluation (seconds).
DEADLINE_SECONDS = 0.040

#: Deadlines of the multi-deadline analysis (seconds).
MULTI_DEADLINES = (0.010, 0.040, 0.100, 0.300)

#: Names of the three FAR budgets, in increasing order; ``middle`` is primary.
FAR_LIMIT_NAMES = ("low", "middle", "high")
PRIMARY_BUDGET = "middle"

#: Device-specific FAR ceilings in alarms per 24 normal observation hours.
FAR_LIMITS = {
    "d3d": {"low": 110.0, "middle": 220.0, "high": 1100.0},
    "cmod": {"low": 650.0, "middle": 1300.0, "high": 6500.0},
    "east": {"low": 63.0, "middle": 126.0, "high": 630.0},
}

#: Fixed alarm post-processing: one-sample smoothing, one crossing, no cooldown.
PAPER_ALARM_CONFIG = {"smoothing": 1, "min_consecutive": 1, "cooldown": 0}

#: Threshold candidates: configured values plus automatic score levels.
CONFIGURED_THRESHOLDS = (0.5,)
MAX_AUTO_THRESHOLD_CANDIDATES = 512

#: Shot-level ranking diagnostics.
NORMAL_FPR_TARGETS = (0.005, 0.01, 0.05)
PAUC_MAX_FPR = 0.05

#: Warning-time summary thresholds (seconds).
WARNING_EARLY_TIMES = (0.3, 1.0)

#: Paired shot bootstrap over test shots.
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261007

#: Calibration bootstrap (resampling calibration shots, test data fixed).
CALIBRATION_BOOTSTRAP_B = 1000
CALIBRATION_BOOTSTRAP_FRACTIONS = (0.25, 0.5, 0.75, 1.0)

#: Training seed used for configuration selection.
SELECTION_SEED = 0


def far_limits(machine: str) -> dict[str, float]:
    """Return the ``{low, middle, high}`` FAR ceilings of a device."""
    key = str(machine).lower()
    if key not in FAR_LIMITS:
        raise ValueError(f"unknown machine {machine!r}; expected one of {sorted(FAR_LIMITS)}")
    return dict(FAR_LIMITS[key])
