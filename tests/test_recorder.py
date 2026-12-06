"""--record: the demo recording writes a readable video, with or without a face."""
import cv2
import numpy as np

from wakeguard.recorder import SIZE, Recorder


def test_writes_readable_video(tmp_path):
    path = tmp_path / "demo.avi"
    rec = Recorder(path, fps=12, backlog=64)
    lm = np.zeros((478, 3), np.float32)
    lm[:, 0] = np.linspace(0.3, 0.7, 478)
    lm[:, 1] = np.linspace(0.2, 0.8, 478)
    for i in range(12):
        rec.write(np.full((480, 640, 3), 100, np.uint8), lm if i % 2 else None, state="MONITORING",
                  kind=["ok", "microsleep", "sleep"][i % 3], led=["green", "red", "red"][i % 3],
                  closed_s=i * 0.25, l1_share=0.1, l1_threshold=0.3, fps=12.0, ms=65.0)
    rec.close()
    cap = cv2.VideoCapture(str(path))
    n, size = 0, None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        n, size = n + 1, (img.shape[1], img.shape[0])
    assert n == 12 and size == SIZE


def test_full_backlog_drops_video_frames_not_time(tmp_path):
    rec = Recorder(tmp_path / "d.avi", fps=12, backlog=1)
    for _ in range(5):
        rec.write(np.zeros((480, 640, 3), np.uint8), None, state="MONITORING", kind="ok", led="green",
                  closed_s=0, l1_share=0, l1_threshold=0.3, fps=12, ms=60)
    rec.close()
    assert rec.frames + rec.dropped == 5
