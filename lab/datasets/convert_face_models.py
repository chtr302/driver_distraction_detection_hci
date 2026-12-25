"""Convert MediaPipe's face_landmarker.task into the ONNX files used by wakeguard/vision/face_onnx.py (dev machine only).

    python -m lab.datasets.convert_face_models                      # writes models/face_onnx/

Needs tensorflow + tf2onnx (+ mediapipe for the geometry proto); none of these are used on the Pi.
Every converted model is checked against the original TFLite on a fixed input before it is kept.
The weights are Google's (Apache-2.0); only the container format changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from lab.config import FACE_LANDMARKER_PATH
from wakeguard.config import MODELS_DIR

MODELS = {  # name inside the .task -> deterministic test input
    "face_detector": lambda rng: rng.uniform(-1, 1, (1, 128, 128, 3)).astype(np.float32),
    "face_landmarks_detector": lambda rng: rng.uniform(0, 1, (1, 256, 256, 3)).astype(np.float32),
    "face_blendshapes": lambda rng: rng.uniform(100, 500, (1, 146, 2)).astype(np.float32),
}
MAX_ABS_DIFF = 1e-3


def convert(task: Path, out_dir: Path, opset: int) -> dict:
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx
    from mediapipe.modules.face_geometry.protos import geometry_pipeline_metadata_pb2

    tf.config.set_visible_devices([], "GPU")  # tensorflow-metal hangs in device init during conversion
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"source": task.name, "source_sha256": hashlib.sha256(task.read_bytes()).hexdigest(), "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(task).extractall(tmp)
        for name, make_input in MODELS.items():
            src, dst = Path(tmp) / f"{name}.tflite", out_dir / f"{name}.onnx"
            tf2onnx.convert.from_tflite(str(src), opset=opset, output_path=str(dst))

            x = make_input(np.random.default_rng(0))
            interp = tf.lite.Interpreter(model_path=str(src))
            interp.allocate_tensors()
            interp.set_tensor(interp.get_input_details()[0]["index"], x)
            interp.invoke()
            ref = [interp.get_tensor(d["index"]) for d in interp.get_output_details()]
            sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
            got = sess.run(None, {sess.get_inputs()[0].name: x})
            diff = max(float(np.abs(g.reshape(-1) - r.reshape(-1)).max()) for g, r in zip(got, ref))
            if diff > MAX_ABS_DIFF:
                dst.unlink()
                raise RuntimeError(f"{name}: ONNX differs from TFLite by {diff:.2e}")
            report["models"][name] = {"sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "max_abs_diff": diff}
            print(f"{name:26} ok  max|onnx - tflite| = {diff:.2e}")

        meta = geometry_pipeline_metadata_pb2.GeometryPipelineMetadata()
        meta.ParseFromString((Path(tmp) / "geometry_pipeline_metadata_landmarks.binarypb").read_bytes())
    vertices = np.array(meta.canonical_mesh.vertex_buffer, dtype=np.float32).reshape(-1, 5)[:, :3]
    basis_ids = np.array([b.landmark_id for b in meta.procrustes_landmark_basis], dtype=np.int32)
    basis_w = np.array([b.weight for b in meta.procrustes_landmark_basis], dtype=np.float32)
    np.savez(out_dir / "canonical_face.npz", vertices=vertices, basis_ids=basis_ids, basis_weights=basis_w)
    print(f"canonical_face.npz         {len(vertices)} vertices (cm), {len(basis_ids)} Procrustes basis points")
    (out_dir / "conversion.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=Path, default=FACE_LANDMARKER_PATH)
    ap.add_argument("--out", type=Path, default=MODELS_DIR / "face_onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    convert(args.task, args.out, args.opset)


if __name__ == "__main__":
    main()
