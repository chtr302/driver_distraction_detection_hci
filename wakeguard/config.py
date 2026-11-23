from pathlib import Path

# --- DIRECTORIES ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

# --- MODELS ---
FACE_LANDMARKER_PATH = MODELS_DIR / "mediapipe" / "face_landmarker.task"  # reference pipeline (lab only)
DEFAULT_MODEL_PATH = MODELS_DIR / "mlp" / "wakeguard_mlp.onnx"  # old MLP, baseline B1 (lab/baselines/mlp)
LATEST_MODEL_INFO = MODELS_DIR / "mlp" / "latest_model.txt"

# --- CAMERA ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- LANDMARK GROUPS ---
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_INNER = [78, 191, 80, 81, 82, 13, 312, 311]
ALL_POINTS = LEFT_EYE + RIGHT_EYE + MOUTH_INNER

# --- THRESHOLDS ---
YAW_THRESHOLD = 20
PITCH_THRESHOLD = 20
CALIBRATION_SECONDS = 3.0

# --- WATER TANK ALERT LOGIC ---
MAX_SCORE = 150
THRESHOLD_LV1 = 50   # Warning (Yellow)
THRESHOLD_LV2 = 100  # Critical (Red + Buzzer)

SCORE_INCREMENT_MODEL = 5 
SCORE_INCREMENT_POSE = 3  
SCORE_DECAY = 2           

# --- RASPBERRY PI GPIO CONFIG (BCM MODE) ---
GPIO_LED_RED = 17     # Đỏ
GPIO_LED_GREEN = 27   # Xanh lá (Kết hợp với Đỏ ra Vàng)
GPIO_LED_BLUE = 22    # Xanh dương
GPIO_BUZZER = 23      # Còi báo
