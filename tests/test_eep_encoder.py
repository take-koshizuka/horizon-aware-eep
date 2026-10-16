"""Tests for heep.models.encoder and heep.models.eep."""

import pytest
import torch

from heep.models.eep import BinaryEEPNetwork, SurvTLSNetwork, build_network
from heep.models.encoder import PrefixSequenceEncoder, build_encoder
from heep.models.targets import mean_hazard_labels_from_time_until


@pytest.mark.parametrize("encoder,dim", [("gru_mlp", 128), ("gru", 64), ("mlp", 64)])
def test_output_dims_and_modules(encoder, dim):
    enc = build_encoder(3, {"encoder": encoder})
    assert enc.output_dim == dim
    out = enc(torch.randn(2, 30, 3))
    assert out.shape == (2, 30, dim)
    if encoder == "mlp":
        assert enc.sequence_model is None and enc.gru_output_norm is None
    else:
        assert isinstance(enc.gru_output_norm, torch.nn.LayerNorm)
        assert enc.gru_bptt_chunk_timesteps == 256


@pytest.mark.parametrize("encoder", ["gru_mlp", "gru", "mlp"])
def test_encoder_is_causal(encoder):
    torch.manual_seed(0)
    enc = build_encoder(3, {"encoder": encoder}).eval()
    x = torch.randn(1, 40, 3)
    y = x.clone()
    y[:, 25:] += 5.0
    torch.testing.assert_close(enc(x)[:, :25], enc(y)[:, :25])
    assert not torch.allclose(enc(x)[:, 25:], enc(y)[:, 25:])


def test_window_mlp_sees_last_ten_samples_only():
    torch.manual_seed(0)
    enc = build_encoder(2, {"encoder": "mlp"}).eval()
    x = torch.randn(1, 30, 2)
    y = x.clone()
    y[:, 5] += 3.0
    diff = (enc(x) - enc(y)).abs().sum(-1)[0]
    assert torch.all(diff[:5] == 0) and torch.all(diff[5:15] > 0) and torch.all(diff[15:] == 0)


def test_truncated_bptt_keeps_forward_values():
    torch.manual_seed(0)
    enc = PrefixSequenceEncoder(3, encoder="gru", gru_bptt_chunk_timesteps=16)
    x = torch.randn(2, 50, 3, requires_grad=True)
    enc.train()
    out_train = enc(x)
    enc.eval()
    out_eval = enc(x)
    torch.testing.assert_close(out_train, out_eval)
    # the gradient of a late output does not reach inputs of earlier chunks
    enc.train()
    weights = torch.randn(enc.output_dim)  # (a plain sum is constant under LayerNorm)
    (enc(x)[:, -1] * weights).sum().backward()
    assert torch.all(x.grad[:, :48] == 0) and torch.any(x.grad[:, 48:] != 0)


def test_padding_is_masked_and_does_not_leak():
    torch.manual_seed(0)
    net = BinaryEEPNetwork(3).eval()
    x = torch.randn(2, 20, 3)
    lengths = torch.tensor([20, 12])
    logits = net(x, lengths)
    assert logits.shape == (2, 20) and torch.all(logits[1, 12:] == 0)
    torch.testing.assert_close(logits[1, :12], net(x[1:2, :12])[0])


def test_survtls_network_and_bias_init():
    torch.manual_seed(0)
    target = {"h_true": 0.04, "t_max": 0.12, "time_step": 0.005, "gamma": 25.0}
    net = build_network("survtls", 3, None, target)
    assert isinstance(net, SurvTLSNetwork) and net.num_bins == 24
    x = torch.randn(2, 15, 3)
    hazards = net(x, torch.tensor([15, 9]))
    assert hazards.shape == (2, 15, 24)
    alarm = net.alarm_logits(x, torch.tensor([15, 9]))
    assert alarm.shape == (2, 15) and torch.all(alarm[1, 9:] == 0)
    probs = torch.sigmoid(alarm[0])
    assert torch.all((probs > 0) & (probs < 1))
    ttd = [torch.full((10,), float("inf")), torch.linspace(0.05, 0.0, 11)]
    net.initialize_bias(ttd, [10, 11], length_scale=10.0)
    means = mean_hazard_labels_from_time_until(ttd, [10, 11], 24, 0.005, 10.0)
    torch.testing.assert_close(net.out_layer.bias.detach(), torch.logit(means))
    with pytest.raises(ValueError):
        build_network("survtls", 3, None, {**target, "t_max": 0.02})


def test_same_seed_same_initialisation():
    torch.manual_seed(3)
    a = build_network("tls", 4, None, {"h_true": 0.04})
    torch.manual_seed(3)
    b = build_network("hard_eep", 4, None, {"h_true": 0.04})
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)
    with pytest.raises(ValueError):
        build_encoder(3, {"encoder": "transformer"})
    with pytest.raises(ValueError):
        build_encoder(3, {"unknown_option": 1})
