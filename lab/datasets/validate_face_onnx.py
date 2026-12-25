"""Compare wakeguard/vision/face_onnx.py against MediaPipe Tasks on the same frames (dev machine; needs mediapipe).

    python -m lab.datasets.validate_face_onnx img1.jpg img2.jpg ...   # stills: fresh detection per image
    python -m lab.datasets.validate_face_onnx --motion img.jpg        # synthetic head motion: tracking path

Reports landmark error (% inter-ocular distance), blendshape abs error, head-pose rotation error (deg).
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from wakeguard.vision.face_onnx import FaceOnnx
from lab.datasets.landmarker import BLENDSHAPE_NAMES, Landmarker

KEY_BS = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "eyeSquintLeft", "mouthSmileLeft")


def rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    r = a[:3, :3] @ b[:3, :3].T
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def compare(ref, got, w: int, h: int) -> dict:
    p_ref, p_got = ref.landmarks[:, :2] * (w, h), got.landmarks[:, :2] * (w, h)
    iod = np.linalg.norm(p_ref[33] - p_ref[263])
    err = np.linalg.norm(p_ref - p_got, axis=1)
    bs = np.abs(ref.blendshapes - got.blendshapes)
    z_corr = float(np.corrcoef(ref.landmarks[:, 2], got.landmarks[:, 2])[0, 1])
    z_ratio = float(np.std(got.landmarks[:, 2]) / np.std(ref.landmarks[:, 2]))
    return {"lm_mean_pct_iod": 100 * err.mean() / iod, "lm_max_px": err.max(), "bs_max": bs.max(),
            "bs_mean": bs.mean(), "bs_key": {k: (float(ref.blendshapes[BLENDSHAPE_NAMES.index(k)]),
                                                  float(got.blendshapes[BLENDSHAPE_NAMES.index(k)])) for k in KEY_BS},
            "rot_deg": rot_err_deg(ref.matrix, got.matrix), "z_corr": z_corr, "z_std_ratio": z_ratio,
            "t_ref": ref.matrix[:3, 3], "t_got": got.matrix[:3, 3]}


def show(name: str, c: dict) -> None:
    key = " ".join(f"{k}={a:.2f}/{b:.2f}" for k, (a, b) in c["bs_key"].items())
    print(f"{name:28} lm={c['lm_mean_pct_iod']:.2f}%IOD max={c['lm_max_px']:.1f}px  bs max={c['bs_max']:.3f} "
          f"mean={c['bs_mean']:.4f}  rot={c['rot_deg']:.1f}deg  z corr={c['z_corr']:.3f} ratio={c['z_std_ratio']:.2f}")
    print(f"{'':28} MP/ONNX {key}  t_mp={np.round(c['t_ref'], 1)} t_onnx={np.round(c['t_got'], 1)}")


def motion_frames(img: np.ndarray, n: int = 90):
    """Smooth translation + roll + scale sweep, like a head moving in front of a fixed camera."""
    h, w = img.shape[:2]
    for i in range(n):
        s = np.sin(2 * np.pi * i / n)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 15 * s, 1.0 + 0.1 * np.cos(2 * np.pi * i / n))
        m[:, 2] += (40 * s, 15 * np.sin(4 * np.pi * i / n))
        yield cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--motion", action="store_true")
    args = ap.parse_args()
    load = lambda p: cv2.cvtColor(cv2.resize(cv2.imread(p), (640, 480)), cv2.COLOR_BGR2RGB)

    if not args.motion:
        mp_img = Landmarker(running_mode="image")
        for p in args.images:
            rgb = load(p)
            onnx = FaceOnnx()  # fresh tracker: detector path
            ref, got = mp_img.detect(rgb, 0), onnx.detect(rgb)
            if not (ref.found and got.found):
                print(f"{p}: found mp={ref.found} onnx={got.found}")
                continue
            show(p.rsplit("/", 1)[-1], compare(ref, got, 640, 480))
        return

    mp_vid, onnx = Landmarker(running_mode="video"), FaceOnnx()
    rows, t_mp, t_onnx = [], [], []
    for i, rgb in enumerate(motion_frames(load(args.images[0]))):
        a = time.perf_counter(); ref = mp_vid.detect(rgb, i * 33); t_mp.append(time.perf_counter() - a)
        a = time.perf_counter(); got = onnx.detect(rgb); t_onnx.append(time.perf_counter() - a)
        if ref.found and got.found:
            rows.append(compare(ref, got, 640, 480))
    pick = lambda k: np.array([r[k] for r in rows])
    print(f"motion: frames=90 both_found={len(rows)} detector_runs={onnx.stats['detector_runs']} lost={onnx.stats['lost']}")
    for k in ("lm_mean_pct_iod", "bs_max", "bs_mean", "rot_deg"):
        v = pick(k)
        print(f"  {k:16} median={np.median(v):.3f} p95={np.percentile(v, 95):.3f} max={v.max():.3f}")
    print(f"  ms/frame (this machine) mediapipe={1000 * np.median(t_mp):.1f} onnx={1000 * np.median(t_onnx):.1f}")


if __name__ == "__main__":
    main()
