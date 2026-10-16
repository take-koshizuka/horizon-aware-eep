"""Evaluation of saved score sequences ("unrolled predictions").

Modules
-------
protocol        fixed protocol constants (deadline, FAR budgets, bootstrap sizes)
alarms          causal alarm operator and exact alarm transition levels
deadlines       operational deadline and event-sequence adaptation
ranking         deadline shot scores, Deadline AUROC/AUPRC, recall at FPR, pAUC
policy          event metrics, threshold candidates, FAR-budget calibration, warning times
curves          Recall-FAR curves, multi-deadline ranking and policies
bootstrap       paired shot bootstrap and calibration bootstrap
selection       configuration selection on the monitor split
disruptionbench DisruptionBench shot metrics (appendix table)
files           run-directory I/O
synthetic       synthetic unrolled predictions for tests and smoke runs

Command-line entry points: ``python -m heep.evaluation.evaluate_run``,
``python -m heep.evaluation.select`` and ``python -m heep.evaluation.compare``.
"""
