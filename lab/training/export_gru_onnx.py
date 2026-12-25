"""Export a trained eye GRU to a one-frame ONNX step model + a JSON sidecar (training machine only).

    python3 -m lab.training.export_gru_onnx RUN_DIR/fold0.pt --out models/eye_gru

Writes <out>.onnx and <out>.json, plus <out>.ref.npz (a reference input sequence and the PyTorch outputs) that
lab/training/check_gru_onnx.py replays on ONNX Runtime alone (no torch), as the Pi would.

ONNX graph, one call per frame:
  inputs  x (1, 15) float32 = wakeguard/vision/features.FEATURE_NAMES, h (1, H) float32 (zeros at trip start)
  outputs z_episode (1,) logit, z_fatigue (1,) logit, h_next (1, H)
Logits, not probabilities: the runtime subtracts the driver's calibration offset from z_episode before comparing
with threshold_offset_logit (docs/design/pipeline-gru.md, bench 2026-11-20); temperatures are in the sidecar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wakeguard.vision.features import FEATURE_NAMES
from lab.training.gru_model import EyeGRU


class Step(nn.Module):
    def __init__(self, m: EyeGRU):
        super().__init__()
        self.m = m.eval()
        self.cell = nn.GRUCell(m.gru.input_size, m.gru.hidden_size)
        self.cell.load_state_dict({k.replace("_l0", ""): v for k, v in m.gru.state_dict().items()})

    def forward(self, x, h):
        h = self.cell(self.m.embed((x - self.m.mu) / self.m.sd), h)
        return self.m.episode(h).squeeze(-1), self.m.fatigue(h).squeeze(-1), h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hid = c.get("hidden", c["state_dict"]["episode.weight"].shape[1])
    model = EyeGRU(n_hid=hid)
    model.load_state_dict(c["state_dict"])
    model.eval()
    step = Step(model).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    x0, h0 = torch.zeros(1, len(FEATURE_NAMES)), torch.zeros(1, hid)
    torch.onnx.export(step, (x0, h0), str(args.out.with_suffix(".onnx")), input_names=["x", "h"],
                      output_names=["z_episode", "z_fatigue", "h_next"], opset_version=17, dynamo=False)
    # reference: random-walk inputs through the full-sequence PyTorch model
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.1, (600, len(FEATURE_NAMES))), axis=0).astype(np.float32)
    x[:, -1] = (rng.random(600) > 0.05).astype(np.float32)  # face flag
    with torch.no_grad():
        ze, zf, _ = model(torch.from_numpy(x)[None])
    np.savez(args.out.with_suffix(".ref.npz"), x=x, z_episode=ze[0].numpy(), z_fatigue=zf[0].numpy())
    meta = {"source_checkpoint": str(args.ckpt), "hidden": hid, "features": FEATURE_NAMES,
            "test_people_of_this_fold": c.get("test_people"),
            "t_episode": c["t_episode"], "t_fatigue": c["t_fatigue"], "threshold_prob_global": c["threshold"],
            "threshold_offset_logit": c.get("threshold_offset_logit"), "fps": 12,
            "calibration": "offset = median z_episode over the calibration frames (first 30 s with a face)"}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {args.out.with_suffix('.onnx')} ({args.out.with_suffix('.onnx').stat().st_size} B), hidden {hid}")


if __name__ == "__main__":
    main()
