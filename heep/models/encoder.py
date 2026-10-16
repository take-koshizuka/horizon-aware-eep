"""Shared causal per-timestep encoder (GRU + window MLP).

Port of ``models/sequence_encoder.py::PrefixSequenceEncoder`` of the research
repository, keeping only the encoders used in the paper:

* ``gru_mlp`` (default): linear input embedding -> 1-layer GRU over the whole
  prefix (output LayerNorm, truncated BPTT in chunks of 256 steps during
  training) concatenated with an MLP (hidden 64, depth 2) over the flattened
  causal window of the last 10 input samples;
* ``gru``: the GRU branch only;
* ``mlp``: the window-MLP branch only.

Inputs are ``[batch, time, features]``; outputs are ``[batch, time,
output_dim]`` with positions at or beyond ``lengths`` set to zero.  Every
output at time ``t`` depends only on inputs at times ``<= t``.  The module
construction order is kept identical to the original so that the same torch
seed gives the same initial weights.  Transformer variants were dropped.
"""

from __future__ import annotations

import torch

ENCODERS = ("gru_mlp", "gru", "mlp")

#: Paper defaults (``model.sequence_encoder`` of the resolved configs).
DEFAULT_ENCODER_CONFIG = {
    "encoder": "gru_mlp",
    "hidden_dim": 64,
    "embedding_depth": 1,
    "embedding_dropout": 0.0,
    "dropout": 0.0,
    "recurrent_layers": 1,
    "gru_output_layer_norm": True,
    "gru_bptt_chunk_timesteps": 256,
    "mlp_window_timesteps": 10,
    "mlp_hidden_dim": 64,
    "mlp_depth": 2,
    "mlp_dropout": 0.0,
}


class MLPEmbedding(torch.nn.Module):
    """Linear layers with LayerNorm + ReLU + Dropout between them."""

    def __init__(self, input_dim, hidden_dim, depth=1, dropout=0.0, layer_norm=True):
        super().__init__()
        depth = int(depth)
        if depth < 1:
            raise ValueError("embedding depth must be at least 1")
        layers = []
        for index in range(depth):
            in_dim = input_dim if index == 0 else hidden_dim
            layers.append(torch.nn.Linear(in_dim, hidden_dim))
            if depth > 1 and index < depth - 1:
                if layer_norm:
                    layers.append(torch.nn.LayerNorm(hidden_dim))
                layers.append(torch.nn.ReLU())
                layers.append(torch.nn.Dropout(float(dropout)))
        self.embedding_layer = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.embedding_layer(x)


class CausalWindowMLP(torch.nn.Module):
    """MLP over the flattened causal window ``x[t-W+1 .. t]`` (zero left padding)."""

    def __init__(self, input_dim, window_timesteps, hidden_dim, depth=2, dropout=0.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.window_timesteps = int(window_timesteps)
        if self.window_timesteps < 1:
            raise ValueError("mlp_window_timesteps must be at least 1")
        self.hidden_dim = int(hidden_dim)
        self.mlp = MLPEmbedding(
            input_dim=self.input_dim * self.window_timesteps,
            hidden_dim=self.hidden_dim,
            depth=int(depth),
            dropout=float(dropout),
        )

    def _windows(self, x):
        batch, steps, features = x.shape
        if features != self.input_dim:
            raise ValueError(f"expected {self.input_dim} features, got {features}")
        padding = x.new_zeros(batch, self.window_timesteps - 1, features)
        padded = torch.cat([padding, x], dim=1)
        pieces = [padded[:, offset : offset + steps, :] for offset in range(self.window_timesteps)]
        return torch.cat(pieces, dim=-1)

    def forward(self, x):
        return self.mlp(self._windows(x))


class PrefixSequenceEncoder(torch.nn.Module):
    """Causal per-timestep encoder shared by Hard EEP, TLS, survTLS, DSM and DCPH."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        encoder: str = "gru_mlp",
        embedding_depth: int = 1,
        embedding_dropout: float = 0.0,
        dropout: float = 0.0,
        recurrent_layers: int = 1,
        gru_output_layer_norm: bool = True,
        gru_bptt_chunk_timesteps: int = 256,
        mlp_window_timesteps: int = 10,
        mlp_hidden_dim: int | None = None,
        mlp_depth: int = 2,
        mlp_dropout: float = 0.0,
    ):
        super().__init__()
        encoder = str(encoder).lower()
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {encoder!r}")
        self.encoder = encoder
        self.use_gru = encoder in {"gru_mlp", "gru"}
        self.use_window_mlp = encoder in {"gru_mlp", "mlp"}
        hidden_dim = int(hidden_dim)
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.mlp_hidden_dim = hidden_dim if mlp_hidden_dim is None else int(mlp_hidden_dim)
        self.output_dim = 0
        self.gru_bptt_chunk_timesteps = int(gru_bptt_chunk_timesteps)
        if self.gru_bptt_chunk_timesteps < 0:
            raise ValueError("gru_bptt_chunk_timesteps must be non-negative")

        self.embedding_layer = None
        self.sequence_model = None
        self.gru_output_norm = None
        if self.use_gru:
            self.embedding_layer = MLPEmbedding(
                input_dim=int(input_dim),
                hidden_dim=hidden_dim,
                depth=int(embedding_depth),
                dropout=float(embedding_dropout),
            )
            self.output_dim += hidden_dim
            recurrent_layers = int(recurrent_layers)
            if recurrent_layers < 1:
                raise ValueError("recurrent_layers must be at least 1")
            self.sequence_model = torch.nn.GRU(
                hidden_dim,
                hidden_dim,
                recurrent_layers,
                dropout=float(dropout) if recurrent_layers > 1 else 0.0,
                batch_first=True,
            )
            if bool(gru_output_layer_norm):
                self.gru_output_norm = torch.nn.LayerNorm(hidden_dim, eps=1.0e-5)
        elif bool(gru_output_layer_norm) or self.gru_bptt_chunk_timesteps != 0:
            raise ValueError("gru_output_layer_norm / gru_bptt_chunk_timesteps require a GRU encoder")

        self.window_mlp = None
        if self.use_window_mlp:
            self.window_mlp = CausalWindowMLP(
                input_dim=int(input_dim),
                window_timesteps=int(mlp_window_timesteps),
                hidden_dim=self.mlp_hidden_dim,
                depth=int(mlp_depth),
                dropout=float(mlp_dropout),
            )
            self.output_dim += self.mlp_hidden_dim

    def _gru(self, temporal):
        chunk = self.gru_bptt_chunk_timesteps
        if self.training and chunk > 0:
            # Truncated BPTT: detach the hidden state between chunks.
            chunks = []
            hidden = None
            for start in range(0, temporal.shape[1], chunk):
                stop = min(start + chunk, temporal.shape[1])
                out, hidden = self.sequence_model(temporal[:, start:stop, :], hidden)
                chunks.append(out)
                if stop < temporal.shape[1]:
                    hidden = hidden.detach()
            return torch.cat(chunks, dim=1)
        out, _ = self.sequence_model(temporal)
        return out

    def forward(self, x, lengths=None):
        """Encode ``x [B, T, C]``; zero the outputs at padded positions."""
        if x.ndim != 3:
            raise ValueError("encoder expects input with shape [batch, time, features]")
        outputs = []
        if self.use_gru:
            temporal = self._gru(self.embedding_layer(x))
            if self.gru_output_norm is not None:
                temporal = self.gru_output_norm(temporal)
            outputs.append(temporal)
        if self.use_window_mlp:
            outputs.append(self.window_mlp(x))
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        if lengths is not None:
            lengths = torch.as_tensor(lengths, device=out.device, dtype=torch.long)
            mask = torch.arange(out.shape[1], device=out.device).unsqueeze(0) < lengths.unsqueeze(1)
            out = out.masked_fill(~mask.unsqueeze(-1), 0.0)
        return out


def build_encoder(input_dim: int, config: dict | None = None) -> PrefixSequenceEncoder:
    """Build a :class:`PrefixSequenceEncoder` from a (partial) config dict.

    Missing keys take :data:`DEFAULT_ENCODER_CONFIG`.  For ``encoder='mlp'`` the
    GRU-only options are switched off as in the paper's MLP-only ablation.
    """
    values = dict(DEFAULT_ENCODER_CONFIG)
    values.update(config or {})
    unknown = set(values) - set(DEFAULT_ENCODER_CONFIG)
    if unknown:
        raise ValueError(f"unknown encoder options: {sorted(unknown)}")
    if str(values["encoder"]).lower() == "mlp":
        values["gru_output_layer_norm"] = False
        values["gru_bptt_chunk_timesteps"] = 0
    return PrefixSequenceEncoder(
        input_dim=int(input_dim),
        hidden_dim=int(values["hidden_dim"]),
        encoder=str(values["encoder"]),
        embedding_depth=int(values["embedding_depth"]),
        embedding_dropout=float(values["embedding_dropout"]),
        dropout=float(values["dropout"]),
        recurrent_layers=int(values["recurrent_layers"]),
        gru_output_layer_norm=bool(values["gru_output_layer_norm"]),
        gru_bptt_chunk_timesteps=int(values["gru_bptt_chunk_timesteps"]),
        mlp_window_timesteps=int(values["mlp_window_timesteps"]),
        mlp_hidden_dim=int(values["mlp_hidden_dim"]),
        mlp_depth=int(values["mlp_depth"]),
        mlp_dropout=float(values["mlp_dropout"]),
    )
