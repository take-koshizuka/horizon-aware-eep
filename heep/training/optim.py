"""AdamW, linear warm-up + cosine learning-rate schedule, and gradient clipping.

Ports of ``fusion-dp/optim.py`` (``construct_optimizer`` /
``construct_scheduler`` with ``name=cosine``), the ``ChainedScheduler`` of
``fusion-dp/ckconv/nn/scheduler.py`` and ``stable_clip_grad_norm_`` of
``fusion-dp/models/lightning_wrappers.py``.

Schedule (stepped once per optimizer step):

* ``iters_per_epoch = max(1, n_train_shots // batch_size)`` (floor, although an
  epoch has ``ceil`` batches - kept as in ``scripts/train_fusiondp.py``);
* ``warmup = LinearLR(start_factor=1e-8, end_factor=1, total_iters=W)`` with
  ``W = warmup_epochs * iters_per_epoch``;
* ``cosine = CosineAnnealingLR(T_max=epochs * iters_per_epoch - W, last_epoch=-W)``;
* both are stepped together.  Because torch schedulers are chainable
  (multiplicative), the realised learning rate is the product of the two
  factors; this is the exact behaviour of the original runs.

The original applied weight decay as an explicit L2 penalty; the paper uses
``weight_decay = 0`` so only that value is supported here.
"""

from __future__ import annotations

import torch


def build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """AdamW over all parameters with default betas/eps and no weight decay."""
    return torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.0)


def iters_per_epoch(n_train: int, batch_size: int) -> int:
    """Scheduler iterations per epoch as computed by ``train_fusiondp.py``."""
    return max(1, int(n_train) // max(1, int(batch_size)))


class WarmupCosineSchedule:
    """Linear warm-up chained with cosine annealing (both stepped every iteration)."""

    def __init__(self, optimizer, *, iters_per_epoch: int, epochs: int, warmup_epochs: int = 10):
        warmup_iterations = int(warmup_epochs) * int(iters_per_epoch)
        total_iterations = int(iters_per_epoch) * int(epochs)
        self.optimizer = optimizer
        self.warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_iterations
        )
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=total_iterations - warmup_iterations,
            last_epoch=-warmup_iterations,
        )

    def step(self) -> None:
        self.warmup.step()
        self.cosine.step()

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {"warmup": self.warmup.state_dict(), "cosine": self.cosine.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.warmup.load_state_dict(state["warmup"])
        self.cosine.load_state_dict(state["cosine"])


def stable_clip_grad_norm_(parameters, max_norm, *, error_if_nonfinite=False):
    """Clip gradients by global L2 norm computed in float64.

    Returns ``(total_norm, clip_scale)``; gradients are multiplied by
    ``min(1, max_norm / (total_norm + 1e-6))``.  With
    ``error_if_nonfinite=True`` a non-finite norm raises ``RuntimeError``
    before any gradient is modified.
    """
    parameters = list(parameters)
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError("max_norm must be non-negative")
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return torch.zeros((), dtype=torch.float64), torch.ones((), dtype=torch.float64)

    norm_device = gradients[0].device
    gradient_norms = []
    for gradient in gradients:
        values = gradient.coalesce().values() if gradient.is_sparse else gradient
        gradient_norms.append(
            torch.linalg.vector_norm(values.detach().to(device=norm_device, dtype=torch.float64).reshape(-1))
        )
    total_norm = torch.linalg.vector_norm(torch.stack(gradient_norms))
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise RuntimeError("the float64 total gradient norm is non-finite")

    clip_scale = torch.clamp(total_norm.new_tensor(max_norm) / (total_norm + 1.0e-6), max=1.0)
    for gradient in gradients:
        gradient.mul_(clip_scale.to(device=gradient.device, dtype=gradient.dtype))
    return total_norm, clip_scale
