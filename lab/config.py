"""Settings of the old MLP version and its "water tank" score. Only lab/ uses them; the product does not."""
from wakeguard.config import MODELS_DIR

FACE_LANDMARKER_PATH = MODELS_DIR / "mediapipe" / "face_landmarker.task"
DEFAULT_MODEL_PATH = MODELS_DIR / "mlp" / "wakeguard_mlp.onnx"
LATEST_MODEL_INFO = MODELS_DIR / "mlp" / "latest_model.txt"

# Face points: left eye, right eye, inner mouth
ALL_POINTS = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 78, 191, 80, 81, 82, 13, 312, 311]
CALIBRATION_SECONDS = 3.0

# Water tank: points added or drained per frame
MAX_SCORE = 150
THRESHOLD_LV1 = 50   # warning
THRESHOLD_LV2 = 100  # critical
SCORE_INCREMENT_MODEL = 5
SCORE_INCREMENT_POSE = 3
SCORE_DECAY = 2
