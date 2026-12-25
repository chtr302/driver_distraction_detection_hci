"""All settings of the product in one place. Times are in seconds unless the name says otherwise."""
from pathlib import Path

# --- Folders ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"
PROFILE_DIR = PROJECT_ROOT / "profiles"  # personal data, git-ignored

# --- Camera and speed ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PI_CAMERA_ROTATION = 180  # the camera is mounted upside down (0 or 180)
FPS = 12                  # frames per second, as in training
FACE_THREADS = 0          # processor threads for the face model; 0 = one per core

# --- LED and buzzer pins (BCM numbers) ---
GPIO_LED_RED = 17
GPIO_LED_GREEN = 27
GPIO_LED_BLUE = 22
GPIO_BUZZER = 23
BUZZER_ACTIVE_HIGH = True  # HIGH = sound; silent when the pin is not driven

# --- Calibration: learns the driver's normal eyes and head pose at the start of a trip ---
CALIB_S = 30.0
CALIB_MIN_FACE = 0.5        # fewer frames with a face than this: start again
CALIB_OPEN_PCT = 10         # percentile taken as the driver's open eyes
CALIB_MAX_CLOSED = 0.35     # more closed frames than this: start again
CALIB_MAX_BASE_BLINK = 0.5  # above this the driver was looking down: ask to look ahead
CALIB_LOOK_RETRIES = 2      # ask this often, then accept with a warning

# --- Closed eyes: blink > normal + delta and eye opening (EAR) < ratio x normal, both eyes ---
CLOSURE_BLINK_DELTA = 0.3
CLOSURE_EAR_RATIO = 0.7
POP_BASE_BLINK = (0.147, 0.124)  # average person, left and right eye; used until calibration ends
POP_BASE_EAR = (0.311, 0.303)

# --- L2 and L3: eyes closed this long. Cannot be muted ---
L2_CLOSED_S = 2.0
L2_OPEN_CLEAR_S = 1.0    # eyes open this long: the alert ends
L3_CLOSED_S = 3.0
L3_OPEN_CLEAR_S = 2.0
L3_UNRESPONSIVE_S = 6.0  # the message adds "no response"

# --- L1: drowsy when this share of the window has a GRU score above delta ---
L1_WINDOW_S = 120.0
L1_DELTA = 2.0
L1_SHARE = 0.3
L1_MIN_FACE_SHARE = 0.5  # the window needs at least this share of frames with a face
L1_REFRACTORY_S = 300.0  # quiet time after an alert
L1_DISPLAY_S = 300.0     # the message stays this long
L1_BOUNDS = {"window_s": (60.0, 120.0), "delta": (2.0, 3.0), "share": (0.1, 0.5)}  # learning stays inside

# --- Learning: picks which L1 arm (A1-A4) alerts on a trip ---
RL_ENABLED = True  # False: always A2
RL_PRIOR = {"A1": (5, 5), "A2": (7, 3), "A3": (5, 5), "A4": (5, 5)}  # starting (alpha, beta); A2 favoured
RL_MC_DRAWS = 2000    # draws used to estimate each arm's chance
RL_WINDOW_S = 300.0   # an arm "fired" if it did so this close to the event
RL_REWARD_REVIEW = {"correct": (1, 0), "wrong": (-1, 1)}  # (arm fired, arm silent); provisional values
RL_REWARD_CLOSURE = (1, -1)                               # the same, after an L2 or L3

# --- Looking away: head turned from its calibrated position ---
DISTRACTION_ALERTS = False  # up to 19 alerts/h on awake drivers and the speed is unknown: each driver may turn it on
DISTRACT_YAW_DEG = 25.0
DISTRACT_PITCH_DOWN_DEG = 20.0
DISTRACT_S = 3.0
DISTRACT_S_CHOICES = (2.0, 3.0, 4.0, 5.0)  # what a driver may choose
DISTRACT_GAP_S = 0.5    # a shorter look back does not reset the time
DISTRACT_CLEAR_S = 1.0  # looking back at the road this long ends the alert

# --- Yawns: mouth open wider than YAWN_JAW_OPEN for YAWN_HOLD_S ---
YAWN_JAW_OPEN = 0.4
YAWN_HOLD_S = 1.0
YAWN_CLOSE_S = 0.5         # the mouth must close this long before the next yawn counts
YAWN_COUNT = 3             # yawns within YAWN_WINDOW_S that give an alert
YAWN_COUNT_CHOICES = (2, 3, 4, 5)  # what a driver may choose
YAWN_WINDOW_S = 600.0
YAWN_REFRACTORY_S = 600.0  # quiet time after an alert
YAWN_DISPLAY_S = 30.0      # the message stays this long

# --- Faults: when the system cannot watch the driver ---
START_REMIND_S = 60.0        # a driver in the seat this long without starting a trip: one beep
NO_FACE_S = 10.0              # tell the driver within 10 s (Euro NCAP)
NO_FACE_BEEP_EVERY_S = 300.0  # beep at most this often
CAMERA_STALL_S = 2.0          # no frame this long = fault
FAULT_BEEP_EVERY_S = 300.0    # beep at most this often
L3_STALL_HOLD_S = 30.0        # a sounding L3 goes on this long without a camera
LOOP_STALL_S = 5.0            # main loop silent this long = fault
MIN_FPS = 8.0                 # slower than this = degraded
HEALTH_FPS_WINDOW_S = 5.0     # speed is measured over this time

# --- Web page ---
WEB_PORT = 5051
DEFAULT_PROFILE = "Tài xế 1"

# --- Camera check, same limits as the data collector ---
QUALITY_WINDOW_S = 10.0
QUALITY_MIN_FACE = 0.95
QUALITY_BRIGHTNESS = (40.0, 220.0)  # mean gray level
QUALITY_MIN_FPS = 10.0
