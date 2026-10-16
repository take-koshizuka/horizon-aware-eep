"""Unit tests of heep.models.ccnn on tiny synthetic inputs (no original code needed)."""

import math

import numpy as np
import pytest
import torch

from heep.models.ccnn import (
    CCNN,
    CCNNClassifier,
    SeparableFlexConv,
    prefix_final_logits,
    prefix_final_probabilities,
)
from heep.models.ccnn import functional


def _first_forward(network, length, channels=None, batch=2):
    network.eval()
    with torch.no_grad():
        network(torch.randn(batch, channels or network.in_channels, length), torch.full((batch,), length))


def _cropped_kernel_size(conv: SeparableFlexConv, length: int) -> int:
    with torch.no_grad():
        return int(conv.construct_masked_kernel(torch.zeros(1, conv.in_channels, length)).shape[-1])


def test_fft_conv_equals_direct_conv_for_even_padded_length():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 200, dtype=torch.float64)
    for size in (61, 62):  # odd kernel / even kernel (padded to odd): padded length 260 is even
        kernel = torch.randn(1, 3, size, dtype=torch.float64)
        bias = torch.randn(3, dtype=torch.float64)
        torch.testing.assert_close(functional.fftconv1d(x, kernel, bias), functional.conv1d(x, kernel, bias))


def test_fft_conv_odd_padded_length_reproduces_original_irfft_behaviour():
    # The original calls irfft without n: for an odd padded length the result is not the
    # convolution (and is not causal).  This is reproduced on purpose (docs/ccnn.md).
    torch.manual_seed(0)
    x = torch.randn(1, 1, 201, dtype=torch.float64)
    kernel = torch.randn(1, 1, 61, dtype=torch.float64)
    assert (functional.fftconv1d(x, kernel) - functional.conv1d(x, kernel)).abs().max() > 1e-3


def test_direct_conv_is_causal():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 50)
    kernel = torch.randn(1, 2, 9)
    y = x.clone()
    y[..., 30:] += 5.0
    torch.testing.assert_close(functional.conv1d(x, kernel)[..., :30], functional.conv1d(y, kernel)[..., :30])


@pytest.mark.parametrize("length", [60, 900])
def test_kernel_length_fixed_by_first_forward_and_chang_init_once(length):
    torch.manual_seed(0)
    network = CCNN(3)
    assert network.kernel_train_length == 0
    before = network.conv1.Kernel.output_linear.weight.detach().clone()
    _first_forward(network, length)
    assert all(int(conv.train_length[0]) == length for conv in network.flex_convs())
    assert all(bool(conv.initialized[0]) for conv in network.flex_convs())
    kernel_size = _cropped_kernel_size(network.conv1, length)
    # Gaussian mask (mean 1, width 0.075, threshold 0.1) keeps about the last 8% of the positions.
    root = 1.0 - 0.075 * math.sqrt(-2.0 * math.log(0.1))
    assert abs(kernel_size - (length - math.floor((root + 1.0) / (2.0 / (length - 1))))) <= 1
    torch.testing.assert_close(network.conv1.Kernel.output_linear.weight, before * math.sqrt(1.0 / kernel_size))
    # A later input of another length changes neither the kernel length nor the weights.
    after = network.conv1.Kernel.output_linear.weight.detach().clone()
    _first_forward(network, length // 2 + 3)
    assert network.kernel_train_length == length
    assert torch.equal(network.conv1.Kernel.output_linear.weight, after)
    # FFT is used above 50 kernel taps.
    assert (kernel_size > 50) == (length == 900)


def test_padding_does_not_change_shot_logit_in_eval_mode():
    torch.manual_seed(1)
    network = CCNN(4)
    _first_forward(network, 120)
    x = torch.randn(1, 4, 80)
    padded = torch.cat([x, torch.zeros(1, 4, 40)], dim=-1)
    with torch.no_grad():
        a = network(x, torch.tensor([80]))
        b = network(padded, torch.tensor([80]))
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert a.shape == (1, 1)


def test_prefix_final_scores_are_causal_and_zero_before_min_prefix():
    torch.manual_seed(2)
    network = CCNN(3)
    _first_forward(network, 100)
    x = torch.randn(70, 3)
    y = x.clone()
    y[40:] += 3.0
    logits_x = prefix_final_logits(network, x, batch_size=16)
    logits_y = prefix_final_logits(network, y, batch_size=16)
    assert torch.isinf(logits_x[:14]).all() and torch.isfinite(logits_x[14:]).all()
    # chunking with 16 prefixes changes the padded length only; scores up to t=39 use x[:40] only
    torch.testing.assert_close(logits_x[:40], logits_y[:40], rtol=0, atol=1e-5)
    probs = prefix_final_probabilities(network, x, batch_size=16)
    assert probs.dtype == np.float32 and np.all(probs[:14] == 0)
    np.testing.assert_allclose(probs[14:], torch.sigmoid(logits_x[14:]).numpy(), rtol=0, atol=1e-7)
    # each prefix score equals a direct evaluation of that prefix (up to float rounding)
    with torch.no_grad():
        direct = network(x[:30].T.unsqueeze(0), torch.tensor([30])).item()
    assert abs(direct - float(logits_x[29])) < 1e-4
    assert np.all(prefix_final_probabilities(network, x[:10]) == 0)


def test_classifier_interface_and_state_dict_roundtrip():
    torch.manual_seed(3)
    model = CCNNClassifier(4, min_prefix_length=15, prefix_batch_size=32)
    x = torch.randn(3, 50, 4)
    lengths = torch.tensor([50, 31, 12])
    model.eval()
    with torch.no_grad():
        shot_logits = model(x, lengths)  # first forward fixes the kernel length (50)
    assert shot_logits.shape == (3,)
    assert model.network.kernel_train_length == 50
    alarm = model.alarm_logits(x, lengths)
    assert alarm.shape == (3, 50)
    assert torch.isinf(alarm[0, :14]).all() and torch.isfinite(alarm[0, 14:]).all()
    assert torch.isinf(alarm[1, 31:]).all() and torch.isinf(alarm[2]).all()
    probabilities = model.alarm_probabilities(x, lengths)
    torch.testing.assert_close(probabilities, torch.sigmoid(alarm), rtol=0, atol=1e-7)
    assert torch.all(probabilities[2] == 0)

    state = {k: v.clone() for k, v in model.state_dict().items()}
    assert all(key.startswith("network.") for key in state)
    torch.manual_seed(99)
    fresh = CCNNClassifier(4, min_prefix_length=15, prefix_batch_size=32)
    fresh.load_state_dict(state)
    fresh.eval()
    assert fresh.network.kernel_train_length == 50
    assert torch.equal(fresh.alarm_logits(x, lengths), alarm)
    assert all(torch.equal(fresh.state_dict()[k], state[k]) for k in state)  # no second Chang scaling


def test_unknown_network_option_rejected():
    with pytest.raises(ValueError):
        CCNNClassifier(3, {"kernel_type": "SIREN"})
