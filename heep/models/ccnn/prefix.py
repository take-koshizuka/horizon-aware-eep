"""Prefix-final scoring of the CCNN and the classifier wrapper used by the training code.

Port of ``scripts/prefix_final_inference.py`` (``prefix_final_probabilities``)
of the research repository.  The CCNN is a sequence-to-label classifier; its
alarm score at landmark ``t`` is the shot-label probability for the prefix
``x[:t+1]``::

    s_t = sigmoid(f(x[:t+1]))      for t + 1 >= min_prefix_length (15)
    s_t = 0                        otherwise

Prefixes of one shot are evaluated in chunks of ``batch_size`` (128)
consecutive prefix lengths, each chunk zero-padded to its longest prefix.
The chunking is kept because the network output depends (numerically, and
through the FFT path of :func:`heep.models.ccnn.functional.fftconv1d` for odd
padded lengths) on the padded length.  Zero padding after the prefix means
that no sample after ``t`` is ever used for ``s_t``.

:class:`CCNNClassifier` wraps :class:`~heep.models.ccnn.network.CCNN` with the
``[B, T, C]`` batch convention of :mod:`heep.data` and exposes
``alarm_logits(x, lengths)`` (prefix-final logits, ``-inf`` where the score is
fixed at 0) so that :mod:`heep.training.monitor` and
:mod:`heep.training.predict` can be reused unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from .network import CCNN, DEFAULT_CCNN_CONFIG

MIN_PREFIX_LENGTH = 15
PREFIX_BATCH_SIZE = 128


def _prefix_chunks(length: int, min_prefix_length: int, batch_size: int):
    prefix_lengths = list(range(min_prefix_length, length + 1))
    for start in range(0, len(prefix_lengths), batch_size):
        yield prefix_lengths[start : start + batch_size]


@torch.no_grad()
def prefix_final_logits(network: CCNN, x: torch.Tensor, *, min_prefix_length: int = MIN_PREFIX_LENGTH,
                        batch_size: int = PREFIX_BATCH_SIZE) -> torch.Tensor:
    """Logit of ``f(x[:t+1])`` for every ``t`` of one shot ``x [T, C]``; ``-inf`` for short prefixes.

    The network is used in its current mode (call ``eval()`` first, as the
    original scripts did).  Returns a float32 tensor ``[T]`` on ``x.device``.
    """
    length = int(x.shape[0])
    min_prefix_length = max(1, int(min_prefix_length))
    batch_size = max(1, int(batch_size))
    logits = torch.full((length,), float("-inf"), dtype=torch.float32, device=x.device)
    for chunk_lengths in _prefix_chunks(length, min_prefix_length, batch_size):
        batch = torch.zeros((len(chunk_lengths), x.shape[1], max(chunk_lengths)), dtype=x.dtype, device=x.device)
        for row, prefix_len in enumerate(chunk_lengths):
            batch[row, :, :prefix_len] = x[:prefix_len].T
        lengths = torch.as_tensor(chunk_lengths, device=x.device, dtype=torch.long)
        chunk_logits = network(batch, lengths).view(-1)
        logits[chunk_lengths[0] - 1 : chunk_lengths[-1]] = chunk_logits.to(torch.float32)
    return logits


@torch.no_grad()
def prefix_final_probabilities(network: CCNN, x: torch.Tensor, device=None, *,
                               min_prefix_length: int = MIN_PREFIX_LENGTH,
                               batch_size: int = PREFIX_BATCH_SIZE) -> np.ndarray:
    """``prefix_final_probabilities`` of the original: float32 numpy scores ``[T]`` (0 for short prefixes).

    The sigmoid is applied per chunk exactly as in the original script, so the
    result is bit-identical to it (``sigmoid(alarm_logits)`` may differ by one
    float32 ulp because vectorised and scalar sigmoid kernels round differently).
    """
    device = x.device if device is None else torch.device(device)
    x = x.to(device)
    length = int(x.shape[0])
    scores = np.zeros(length, dtype=np.float32)
    min_prefix_length = max(1, int(min_prefix_length))
    batch_size = max(1, int(batch_size))
    if length < min_prefix_length:
        return scores
    for chunk_lengths in _prefix_chunks(length, min_prefix_length, batch_size):
        batch = torch.zeros((len(chunk_lengths), x.shape[1], max(chunk_lengths)), dtype=x.dtype, device=device)
        for row, prefix_len in enumerate(chunk_lengths):
            batch[row, :, :prefix_len] = x[:prefix_len].T
        lengths = torch.as_tensor(chunk_lengths, device=device, dtype=torch.long)
        probs = torch.sigmoid(network(batch, lengths).view(-1)).detach().cpu().numpy()
        for prefix_len, prob in zip(chunk_lengths, probs):
            scores[prefix_len - 1] = float(prob)
    return scores


class CCNNClassifier(torch.nn.Module):
    """CCNN with the ``heep`` batch interface (``x [B, T, C]``, ``lengths [B]``).

    * ``forward(x, lengths)`` - shot-label logits ``[B]`` (training);
    * ``alarm_logits(x, lengths)`` - prefix-final logits ``[B, T]`` (monitor
      and prediction; ``-inf`` before ``min_prefix_length`` and beyond ``lengths``).

    The network is stored as ``self.network`` so state-dict keys are
    ``network.<original key>``, as in the original Lightning checkpoints.
    """

    def __init__(self, input_dim: int, network_config: dict | None = None, *,
                 min_prefix_length: int = MIN_PREFIX_LENGTH, prefix_batch_size: int = PREFIX_BATCH_SIZE):
        super().__init__()
        config = dict(DEFAULT_CCNN_CONFIG)
        unknown = set(network_config or {}) - set(config)
        if unknown:
            raise ValueError(f"unknown CCNN options {sorted(unknown)}")
        config.update(network_config or {})
        self.network_config = config
        self.network = CCNN(int(input_dim), **config)
        self.min_prefix_length = int(min_prefix_length)
        self.prefix_batch_size = int(prefix_batch_size)

    def forward(self, x: torch.Tensor, lengths) -> torch.Tensor:
        return self.network(x.transpose(1, 2), lengths).view(-1)

    @torch.no_grad()
    def alarm_logits(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        output = torch.full(x.shape[:2], float("-inf"), dtype=torch.float32, device=x.device)
        for index, length in enumerate(torch.as_tensor(lengths).tolist()):
            if length <= 0:
                continue
            output[index, :length] = prefix_final_logits(
                self.network, x[index, :length],
                min_prefix_length=self.min_prefix_length, batch_size=self.prefix_batch_size,
            )
        return output

    @torch.no_grad()
    def alarm_probabilities(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """Bit-exact original prefix-final probabilities ``[B, T]`` (0 before the minimum prefix)."""
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        output = torch.zeros(x.shape[:2], dtype=torch.float32)
        for index, length in enumerate(torch.as_tensor(lengths).tolist()):
            if length <= 0:
                continue
            output[index, :length] = torch.from_numpy(prefix_final_probabilities(
                self.network, x[index, :length],
                min_prefix_length=self.min_prefix_length, batch_size=self.prefix_batch_size,
            ))
        return output.to(x.device)
