"""GRU eye model with two heads (training only; the Pi runs the ONNX export, never this file).

Per frame x_t (15 inputs, wakeguard/vision/features.FEATURE_NAMES) -> Linear 15->32 + GELU -> GRU 48 ->
  episode head: p_t = sigmoid(.)  "in a drowsy episode now"   (trained on NTHU frame labels)
  fatigue head: f_t = sigmoid(.)  "this stretch is a drowsy-state video" (trained on UTA video labels, by taking the
                mean logit over a 60 s crop: multiple-instance style, because most frames of a drowsy UTA video look
                awake; the label belongs to the stretch, not to any one frame)
Two heads, not one: the episode head must fire within seconds, the fatigue level moves over minutes. A single head
trained on both would be pulled toward "drowsy video = drowsy every frame" and fire constantly on UTA drowsy videos.

Export: StepModel wraps one time step (x_t, h_{t-1}) -> (p_t, f_t, h_t) so the Pi calls ONNX once per frame.
"""
from __future__ import annotations

import torch
from torch import nn

N_IN, N_EMB, N_HID = 15, 32, 48


class EyeGRU(nn.Module):
    def __init__(self, n_in: int = N_IN, n_emb: int = N_EMB, n_hid: int = N_HID, dropout: float = 0.1):
        super().__init__()
        # input scaling from the training people (set_scaler); inside the model so the ONNX export carries it
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        self.embed = nn.Sequential(nn.Linear(n_in, n_emb), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(n_emb, n_hid, batch_first=True)
        self.episode = nn.Linear(n_hid, 1)
        self.fatigue = nn.Linear(n_hid, 1)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        """x (B, T, 15) -> episode logits (B, T), fatigue logits (B, T), h_T (1, B, H)."""
        y, h = self.gru(self.embed((x - self.mu) / self.sd), h0)
        return self.episode(y).squeeze(-1), self.fatigue(y).squeeze(-1), h


    def set_scaler(self, mu, sd) -> None:
        self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.as_tensor(sd, dtype=torch.float32).clamp_min(1e-3))


class StepModel(nn.Module):
    """One frame: x (1, 15), h (1, 48) -> p (1,), f (1,), h (1, 48). Temperatures folded in."""

    def __init__(self, model: EyeGRU, t_episode: float = 1.0, t_fatigue: float = 1.0):
        super().__init__()
        self.m, self.te, self.tf = model.eval(), t_episode, t_fatigue
        self.cell = nn.GRUCell(model.gru.input_size, model.gru.hidden_size)
        self.cell.load_state_dict({k.replace("_l0", ""): v for k, v in model.gru.state_dict().items()})

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        h = self.cell(self.m.embed((x - self.m.mu) / self.m.sd), h)
        return (torch.sigmoid(self.m.episode(h).squeeze(-1) / self.te),
                torch.sigmoid(self.m.fatigue(h).squeeze(-1) / self.tf), h)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
