# E05_DDD
Offline driver drowsiness and distraction monitor for the Raspberry Pi 4. A camera watches the driver's eyes and head;
an RGB LED and a buzzer warn the driver; a phone on the same Wi-Fi shows the status and the trip history.
Everything runs on the device: no cloud calls, no images written to disk. A few pictures of each
alert stay in memory until the driver answers "Đúng" or "Sai".

## How it works
camera (12 fps) -> face landmarks -> 15 features, relative to the driver's own calibration -> GRU ensemble and rules
-> one alert at a time -> LED, buzzer, web app

| Alert | Fires when | Can be muted |
|---|---|---|
| L3 sleep | eyes closed for 3 s | no |
| L2 microsleep | eyes closed for 2 s | no |
| Camera fault | no frame for 2 s | - |
| L1 drowsiness | 30% of the last 120 s scored drowsy by the GRU (default setting) | yes |

A reinforcement-learning layer (Thompson sampling) picks one of four measured L1 settings per driver. It cannot change
L2, L3 or the mute rules. All thresholds are in `wakeguard/config.py`.

This is a graduation project, tested on public datasets and a small set of our own recordings. It is not a certified
safety device.

## Layout
| Folder | Content |
|---|---|
| `wakeguard/` | the product, the only code deployed to the Pi (numpy, onnxruntime, opencv, flask) |
| `models/` | ONNX models |
| `lab/` | training, evaluation, data collection, demo, and the first MLP version kept as a baseline |
| `tests/` | unit tests, runtime boundary, safety lock |
| `docs/` | design documents; start with `docs/ARCHITECTURE.md` |

## Run on a laptop
Python 3.11 or newer.
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r deploy/requirements-pi.txt
python -m wakeguard.app                     # webcam
python -m wakeguard.app --video clip.mp4    # a recording instead of the camera
```
Open http://localhost:5051/. Press "Bắt đầu chuyến"; the first 30 s are the calibration: look at the road, eyes open.
Nothing is monitored before that. `--start-trip` skips the button; `--no-web` always does.

## Run on the Raspberry Pi
Raspberry Pi OS with `rpicam-apps`, OV5647 camera, LED and buzzer wired as in `docs/design/hardware.md`.
```bash
python3 -m venv .venv
.venv/bin/pip install -r deploy/requirements-pi.txt
.venv/bin/python -m wakeguard.app --backend rpicam
```
`deploy/Dockerfile` builds the same runtime for USB cameras and video files; it has no access to the Pi camera stack.
The app does not start by itself at boot yet.

## Development
```bash
pip install -r requirements.txt pytest ruff basedpyright
sh dev/install-hooks.sh       # runs the tests before every commit
python3 -m pytest -q tests
ruff check .
basedpyright
```
`tests/test_protected.py` fails when a safety rule, a model or a safety test changes. Such a change needs the team
lead's approval. Training runs on Kaggle and needs PyTorch: `docs/design/pipeline-gru.md`.
