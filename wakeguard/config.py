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
PI_CAMERA_ROTATION = 180  # the OV5647 is mounted upside down in the enclosure; the sensor flips it (0 or 180)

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
BUZZER_ACTIVE_HIGH = True  # buzzer switched by a MOSFET module (MKE-M06): HIGH = sound, and with no drive
                           # (boot, crash, power-off) the gate falls low and it stays silent; LEDs stay active-low

# --- ALERT RULES (docs/design/scoring-water-tank.md "Proposed rule", 2026-11-23) ---
FPS = 12                     # processing rate, the GRU's training rate
FACE_THREADS = 0             # onnxruntime threads for the face models; 0 = one per core (docs/design/pipeline-gru.md)
CALIB_S = 30.0               # trip-start calibration (awake driving)
CALIB_MIN_FACE = 0.5         # share of calibration frames with a face, else calibration restarts

# Eye closure: both eyeBlink > baseline + DB and both EAR < ER x baseline EAR (relative to the driver)
CLOSURE_BLINK_DELTA = 0.3
CLOSURE_EAR_RATIO = 0.7
# Used until calibration ends: median calibration baseline over 2,484 public-data sessions (2026-11-23)
POP_BASE_BLINK = (0.147, 0.124)  # eyeBlinkLeft, eyeBlinkRight
POP_BASE_EAR = (0.311, 0.303)    # earLeft, earRight

# L1 drowsiness state: share of face frames in the window with EMA > delta; RL moves these within bounds
L1_WINDOW_S = 120.0
L1_DELTA = 2.0
L1_SHARE = 0.3
L1_MIN_FACE_SHARE = 0.5      # at least this much of the window must have a face
L1_REFRACTORY_S = 300.0
L1_DISPLAY_S = 300.0         # message stays until acknowledged or this long
L1_BOUNDS = {"window_s": (60.0, 120.0), "delta": (2.0, 3.0), "share": (0.1, 0.5)}

# Per-driver adaptation (wakeguard/learning): a bandit names which L1 arm sounds on a trip; it changes nothing else.
RL_ENABLED = True            # False: always arm A2
RL_PRIOR = {"A1": (5, 5), "A2": (7, 3), "A3": (5, 5), "A4": (5, 5)}  # Beta(alpha, beta); A2 favoured
RL_MC_DRAWS = 2000           # draws behind the logged selection probabilities
RL_WINDOW_S = 300.0          # an arm "fired" if it had an onset this close to the alert or eye closure
# Rewards (arm fired, arm silent). Provisional (2026-12-05): not fitted, not the table of lab/eval/rl_sim.py
RL_REWARD_REVIEW = {"correct": (1, 0), "wrong": (-1, 1)}
RL_REWARD_CLOSURE = (1, -1)  # L2/L3 onset, looking back only

# L2 microsleep / L3 sleep: continuous closure; cannot be muted
L2_CLOSED_S = 2.0
L2_OPEN_CLEAR_S = 1.0        # eyes open this long ends the alert
L3_CLOSED_S = 3.0
L3_OPEN_CLEAR_S = 2.0
L3_UNRESPONSIVE_S = 6.0

# Distraction: head away from the calibration pose (measured 2026-11-23 on NTHU-18 head_aside, untuned on own data)
DISTRACT_YAW_DEG = 25.0
DISTRACT_PITCH_DOWN_DEG = 20.0
DISTRACT_S = 3.0             # accumulated off-road time (default; each driver picks from DISTRACT_S_CHOICES)
DISTRACT_S_CHOICES = (2.0, 3.0, 4.0, 5.0)  # per-driver setting, nothing above 5 s (Euro NCAP: 3-4 s)
DISTRACT_GAP_S = 0.5         # on-road gaps shorter than this do not reset the count
DISTRACT_CLEAR_S = 1.0       # back on road this long ends the alert
# Default for a driver who has not chosen: logged, silent. Since 2026-12-22 each driver may turn the alert on in the
# app. Why off by default: up to 19 onsets/h on real-car awake clips (SUST, an upper bound: no distraction labels),
# and no speed signal, so a long look away while stopped also alerts.
DISTRACTION_ALERTS = False

# Yawn: jawOpen > YAWN_JAW_OPEN held YAWN_HOLD_S counts one yawn; YAWN_COUNT yawns within YAWN_WINDOW_S give a soft
# alert (mutable). Chosen 2026-12-21 on own data (10 sessions, 9 people, 60 acted yawns, 4 min of talking; labels
# lag the script, so a yawn counts within 5 s after its label): 0.4 / 1.0 s caught 18 of 60 yawns, 1 count in all
# the talking, 0 in normal driving and eye/nod segments. Acted yawns are short; real ones are longer.
YAWN_JAW_OPEN = 0.4
YAWN_HOLD_S = 1.0
YAWN_CLOSE_S = 0.5           # mouth closed this long before the next yawn can count (one yawn, one count)
YAWN_WINDOW_S = 600.0        # yawns counted over the last 10 min
YAWN_COUNT = 3               # default; each driver picks from YAWN_COUNT_CHOICES
YAWN_COUNT_CHOICES = (2, 3, 4, 5)
YAWN_REFRACTORY_S = 600.0    # after an alert, the count starts again and no new alert for 10 min
YAWN_DISPLAY_S = 30.0        # message stays this long (or until acknowledged)

# Health
NO_FACE_S = 10.0             # Euro NCAP: tell the driver within 10 s when monitoring is not possible
NO_FACE_BEEP_EVERY_S = 300.0
CAMERA_STALL_S = 2.0         # no frame this long -> FAULT
L3_STALL_HOLD_S = 30.0       # an L3 that was sounding when the frames stopped keeps sounding this long, then FAULT
LOOP_STALL_S = 5.0           # the camera loop gave the outputs no command for this long: they announce a fault alone
CALIB_OPEN_PCT = 10          # percentile of the calibration window taken as the driver's own open eyes
CALIB_MAX_BASE_BLINK = 0.5   # a baseline eyeBlink above this in either eye = eyelids half down (driver looking down)
CALIB_LOOK_RETRIES = 2       # ask to look ahead and calibrate again this often, then accept it with a warning
CALIB_MAX_CLOSED = 0.35      # more of the window closed against those open eyes: calibrate again (awake max 0.21)
MIN_FPS = 8.0                # processed fps over HEALTH_FPS_WINDOW_S below this -> DEGRADED
HEALTH_FPS_WINDOW_S = 5.0

# --- EVENT LOG (wakeguard/events/log.py): one JSONL file per trip, decisions only, no images ---
LOG_DIR = PROJECT_ROOT / "logs"

# --- WEB / PROFILES (wakeguard/web) ---
WEB_PORT = 5051
PROFILE_DIR = PROJECT_ROOT / "profiles"   # one JSON per driver; git-ignored (personal data)
DEFAULT_PROFILE = "Tài xế 1"

# --- CAMERA QUALITY GATES (wakeguard/calibration/quality.py), shared by the data collector's pre-check and the
# product's calibration, so recorded data and live use pass the same bar (decided 2026-11-24) ---
QUALITY_WINDOW_S = 10.0
QUALITY_MIN_FACE = 0.95
QUALITY_BRIGHTNESS = (40.0, 220.0)   # mean gray level of the frame
QUALITY_MIN_FPS = 10.0
