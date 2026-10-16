"""Tests for heep.training.optim."""

import math

import pytest
import torch

from heep.training.optim import WarmupCosineSchedule, build_optimizer, iters_per_epoch, stable_clip_grad_norm_

# Learning rates of the first 50 steps of the original fusion-dp
# construct_scheduler(name=cosine, warmup_epochs=10, iters_per_train_epoch=3,
# total_train_iters=42) with lr=1e-3 (computed with the research code).
ORIGINAL_LRS = [
    1.2588190451e-11, 5.00000145e-05, 0.000113807134679, 0.000186602557173, 0.000262123460543,
    0.00033333335, 0.000393185180985, 0.000435405941856, 0.000455228487502, 0.0004500000105,
    0.00041960635676, 0.000366666673, 0.000296472386406, 0.0002166666695, 0.000136683503675,
    6.69872987777e-05, 1.81728928048e-05, 0.0, 1.70370868555e-05, 7.07088146073e-05,
    0.000162718454625, 0.000291666665972, 0.000452943915509, 0.000638888886574, 0.000839212693238,
    0.00104166666181, 0.00123291044676, 0.00139951904506, 0.00152905341135, 0.00158366246117,
    0.00161036013696, 0.0015285281289, 0.00139835220291, 0.00122870363324, 0.00103114368954,
    0.000819135755493, 0.000607127821447, 0.000409567877746, 0.000239919308071, 0.000109743382088,
    2.79113740255e-05, 0.0, 1.70370868555e-05, 6.69872981078e-05, 0.000146446609407, 0.00025,
    0.000370590477449, 0.0005, 0.000629409522551, 0.00075,
]


def test_schedule_matches_original():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = build_optimizer(torch.nn.ParameterList([param]), 1e-3)
    schedule = WarmupCosineSchedule(optimizer, iters_per_epoch=3, epochs=14, warmup_epochs=10)
    lrs = []
    for _ in range(50):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    assert lrs == pytest.approx(ORIGINAL_LRS, rel=1e-9, abs=1e-15)


def test_schedule_at_paper_scale_is_warmup_then_cosine():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = build_optimizer(torch.nn.ParameterList([param]), 1e-3)
    schedule = WarmupCosineSchedule(optimizer, iters_per_epoch=40, epochs=210, warmup_epochs=10)
    lrs = []
    for _ in range(40 * 210):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    # the chained schedulers realise linear warm-up + cosine decay to within 1 %
    warmup, total = 400, 40 * 200
    ideal = [1e-3 * (i / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) / total)))
             for i in range(len(lrs))]
    assert lrs[0] < 1e-10
    assert max(abs(a - b) for a, b in zip(lrs, ideal)) < 1e-5
    assert lrs[-1] < 1e-6


def test_iters_per_epoch_uses_floor():
    assert iters_per_epoch(156, 50) == 3
    assert iters_per_epoch(18, 50) == 1


def test_stable_clip_grad_norm():
    a = torch.nn.Parameter(torch.zeros(3))
    b = torch.nn.Parameter(torch.zeros(4))
    a.grad = torch.tensor([3.0, 0.0, 0.0])
    b.grad = torch.tensor([0.0, 4.0, 0.0, 0.0])
    norm, scale = stable_clip_grad_norm_([a, b], 1.0)
    assert float(norm) == pytest.approx(5.0)
    assert float(scale) == pytest.approx(1.0 / (5.0 + 1e-6))
    assert float(torch.cat([a.grad, b.grad]).norm()) == pytest.approx(1.0, rel=1e-6)
    a.grad = torch.tensor([0.1, 0.0, 0.0])
    b.grad = None
    stable_clip_grad_norm_([a, b], 1.0)
    assert torch.equal(a.grad, torch.tensor([0.1, 0.0, 0.0]))  # below the limit: untouched
    a.grad = torch.tensor([float("nan"), 0.0, 0.0])
    with pytest.raises(RuntimeError):
        stable_clip_grad_norm_([a], 1.0, error_if_nonfinite=True)
