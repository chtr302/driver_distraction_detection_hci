from pathlib import Path

# --- DIRECTORIES ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

# --- MODELS ---
FACE_LANDMARKER_PATH = MODELS_DIR / "mediapipe" / "face_landmarker.task"  # lab only
DEFAULT_MODEL_PATH = MODELS_DIR / "mlp" / "wakeguard_mlp.onnx"  # old model, lab only
LATEST_MODEL_INFO = MODELS_DIR / "mlp" / "latest_model.txt"

# --- CAMERA ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PI_CAMERA_ROTATION = 180  # camera is mounted upside down (0 or 180)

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
BUZZER_ACTIVE_HIGH = True  # HIGH = sound; silent when the pin is not driven

# --- ALERT RULES (docs/design/scoring-water-tank.md) ---
FPS = 12                     # frames per second, as in training
FACE_THREADS = 0             # 0 = one per core
CALIB_S = 30.0               # seconds
CALIB_MIN_FACE = 0.5         # share of frames with a face, else calibrate again

# Eyes closed: blink > baseline + delta and EAR < ratio x baseline, both eyes
CLOSURE_BLINK_DELTA = 0.3
CLOSURE_EAR_RATIO = 0.7
# Average eyes, used until calibration ends
POP_BASE_BLINK = (0.147, 0.124)  # eyeBlinkLeft, eyeBlinkRight
POP_BASE_EAR = (0.311, 0.303)    # earLeft, earRight

# L1: share of the window with a score above delta
L1_WINDOW_S = 120.0
L1_DELTA = 2.0
L1_SHARE = 0.3
L1_MIN_FACE_SHARE = 0.5      # share of the window with a face
L1_REFRACTORY_S = 300.0
L1_DISPLAY_S = 300.0         # seconds the message stays
L1_BOUNDS = {"window_s": (60.0, 120.0), "delta": (2.0, 3.0), "share": (0.1, 0.5)}

# Learning: picks which L1 arm alerts on a trip
RL_ENABLED = True            # False: always A2
RL_PRIOR = {"A1": (5, 5), "A2": (7, 3), "A3": (5, 5), "A4": (5, 5)}  # Beta(alpha, beta) at the start; A2 favoured
RL_MC_DRAWS = 2000
RL_WINDOW_S = 300.0          # arms that fired this close to the event count
# Rewards (arm fired, arm silent); provisional values
RL_REWARD_REVIEW = {"correct": (1, 0), "wrong": (-1, 1)}
RL_REWARD_CLOSURE = (1, -1)  # after an L2/L3

# L2 / L3: seconds of closed eyes; cannot be muted
L2_CLOSED_S = 2.0
L2_OPEN_CLEAR_S = 1.0        # open this long ends the alert
L3_CLOSED_S = 3.0
L3_OPEN_CLEAR_S = 2.0
L3_UNRESPONSIVE_S = 6.0

# Distraction: head turned away from the calibration pose
DISTRACT_YAW_DEG = 25.0
DISTRACT_PITCH_DOWN_DEG = 20.0
DISTRACT_S = 3.0             # default time looking away, seconds
DISTRACT_S_CHOICES = (2.0, 3.0, 4.0, 5.0)  # what a driver may choose
DISTRACT_GAP_S = 0.5         # shorter looks back do not reset the time
DISTRACT_CLEAR_S = 1.0       # looking back this long ends the alert
# Off by default: up to 19 alerts/h on awake drivers, and the speed is unknown. Each driver may turn it on.
DISTRACTION_ALERTS = False

# Yawn: mouth open wider than 0.4 for 1 s. Chosen on own data: 18 of 60 acted yawns caught, 1 false count.
YAWN_JAW_OPEN = 0.4
YAWN_HOLD_S = 1.0
YAWN_CLOSE_S = 0.5           # closed this long before the next yawn counts
YAWN_WINDOW_S = 600.0        # last 10 minutes
YAWN_COUNT = 3               # default
YAWN_COUNT_CHOICES = (2, 3, 4, 5)
YAWN_REFRACTORY_S = 600.0    # quiet time after an alert
YAWN_DISPLAY_S = 30.0        # seconds the message stays

# Health
NO_FACE_S = 10.0             # tell the driver within 10 s (Euro NCAP)
NO_FACE_BEEP_EVERY_S = 300.0
FAULT_BEEP_EVERY_S = 300.0   # a new camera fault beeps at most this often
CAMERA_STALL_S = 2.0         # no frame this long = fault
L3_STALL_HOLD_S = 30.0       # L3 keeps sounding this long without a camera
LOOP_STALL_S = 5.0           # main loop silent this long = fault
CALIB_OPEN_PCT = 10          # percentile taken as the driver's open eyes
CALIB_MAX_BASE_BLINK = 0.5   # above this the lids were half down
CALIB_LOOK_RETRIES = 2       # retries before accepting with a warning
CALIB_MAX_CLOSED = 0.35      # more closed frames than this: calibrate again
MIN_FPS = 8.0                # below this = degraded
HEALTH_FPS_WINDOW_S = 5.0

# --- EVENT LOG ---
LOG_DIR = PROJECT_ROOT / "logs"

# --- WEB / PROFILES ---
WEB_PORT = 5051
PROFILE_DIR = PROJECT_ROOT / "profiles"   # personal data, git-ignored
DEFAULT_PROFILE = "Tài xế 1"

# --- CAMERA CHECK (calibration/quality.py), same limits as the data collector ---
QUALITY_WINDOW_S = 10.0
QUALITY_MIN_FACE = 0.95
QUALITY_BRIGHTNESS = (40.0, 220.0)   # mean gray level
QUALITY_MIN_FPS = 10.0
