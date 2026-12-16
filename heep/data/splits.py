"""Shot-level train / calibration / monitor / test split.

Exact port of the split used by the research code:

1. ``fusion-dp/datamodules/lucas_processing.py::get_train_test_indices_from_Jinxiang_cases``
   with ``case_number=9`` (train and test on the target machine only).  For a
   single-machine ``records.pkl`` this keeps every record, but it is ported
   step by step because the resulting Python ``set`` defines the iteration
   order seen by the next step.
2. ``fusion-dp/safe_time_validation.py::split_dataset_by_group`` with
   ``seed=42`` and fractions ``train = 1 - 0.1 - 0.1 - 0.2``,
   ``val_calibration = 0.1``, ``val_monitor = 0.1``, ``test = 0.2``, called on
   ``{index: records[index] for index in eligible_set}`` exactly as
   ``fusion-dp/datamodules/lucas.py::LucasDataModule.setup`` does.

Splits are stratified by shot label, grouped by ``group_id`` (falling back to
``shot_id``; every shot is its own group in the prepared data), and each
returned list is sorted by ``str(key)`` as in the original.
"""

from __future__ import annotations

import math
import random

ORIGINAL_SPLIT_NAMES = ("train", "val_calibration", "val_monitor", "test")
_PUBLIC_NAMES = {
    "train": "train",
    "val_calibration": "calibration",
    "val_monitor": "monitor",
    "test": "test",
}


def _case9_eligible_indices(records, machine, seed, test_percentage=0.2):
    """Return ``set(train_inds) | set(test_inds)`` of Jinxiang case 9."""
    rand = random.Random(seed)

    def take(inds, p):
        n = math.ceil(p * len(inds))
        assert n <= len(inds)
        inds = list(inds)
        rand.shuffle(inds)
        return set(inds[:n])

    new = set()
    for key in records.keys():
        if records[key]["machine"] == machine:
            new.add(key)
    test_inds = take(new, test_percentage)
    new.difference_update(test_inds)
    train_inds = list(new)
    test_list = list(test_inds)
    rand.shuffle(train_inds)
    rand.shuffle(test_list)
    return set(train_inds) | set(test_list)


def split_dataset_by_group(dataset, seed=42, fractions=None, group_key="group_id",
                           stratify_key="label"):
    """Port of ``safe_time_validation.split_dataset_by_group`` (no fixed test set)."""
    fractions = fractions or {
        "train": 0.6,
        "val_calibration": 0.1,
        "val_monitor": 0.1,
        "test": 0.2,
    }
    if set(fractions) != set(ORIGINAL_SPLIT_NAMES):
        raise ValueError(f"fractions must contain exactly {ORIGINAL_SPLIT_NAMES}")
    if any(float(value) < 0 for value in fractions.values()):
        raise ValueError("split fractions must be non-negative")

    groups = {}
    for index, record in dataset.items():
        group_id = record.get(group_key, record.get("shot_id", index))
        groups.setdefault(group_id, []).append(index)

    allocation_names = ORIGINAL_SPLIT_NAMES
    allocation_total = sum(float(fractions[name]) for name in allocation_names)
    if allocation_total <= 0:
        raise ValueError("split fractions must have a positive sum")
    normalized = {name: float(fractions[name]) / allocation_total for name in allocation_names}

    split_groups = {name: set() for name in ORIGINAL_SPLIT_NAMES}
    stratified_groups = {}
    for group in groups:
        labels = {int(dataset[index].get(stratify_key, 0)) for index in groups[group]}
        class_label = 1 if any(labels) else 0
        stratified_groups.setdefault(class_label, []).append(group)

    rand = random.Random(seed)
    for class_label in sorted(stratified_groups):
        class_groups = stratified_groups[class_label]
        rand.shuffle(class_groups)
        assigned = 0
        for name in allocation_names[:-1]:
            count = int(round(len(class_groups) * normalized[name]))
            count = min(count, len(class_groups) - assigned)
            split_groups[name].update(class_groups[assigned : assigned + count])
            assigned += count
        split_groups[allocation_names[-1]].update(class_groups[assigned:])

    splits = {
        name: [index for group in split_groups[name] for index in groups[group]]
        for name in ORIGINAL_SPLIT_NAMES
    }
    for values in splits.values():
        values.sort(key=str)
    return splits


def split_shots(records, seed=42, calibration=0.1, monitor=0.1, test=0.2, *, machine=None):
    """Split record keys into ``train``, ``calibration``, ``monitor`` and ``test``.

    ``machine`` defaults to the single machine present in ``records``.  The
    training fraction is ``max(0, 1 - calibration - monitor - test)``, computed
    in the same floating-point order as ``LucasDataModule.setup``.
    """
    if calibration <= 0 or monitor <= 0 or test <= 0 or calibration + monitor + test >= 1:
        raise ValueError("calibration, monitor and test must be positive and sum to < 1")
    if machine is None:
        machines = {record["machine"] for record in records.values()}
        if len(machines) != 1:
            raise ValueError(f"records contain several machines {sorted(machines)}; pass machine=")
        machine = machines.pop()

    eligible = _case9_eligible_indices(records, machine, seed)
    split_source = {index: records[index] for index in eligible}
    splits = split_dataset_by_group(
        split_source,
        seed=seed,
        fractions={
            "train": max(0.0, 1.0 - calibration - monitor - test),
            "val_calibration": calibration,
            "val_monitor": monitor,
            "test": test,
        },
    )
    if not all(splits[name] for name in ORIGINAL_SPLIT_NAMES):
        raise ValueError("group split produced an empty train, calibration, monitor, or test split")
    return {_PUBLIC_NAMES[name]: list(values) for name, values in splits.items()}
