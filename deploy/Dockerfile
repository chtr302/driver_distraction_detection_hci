# E05_DDD runtime image: wakeguard/ and its ONNX models, nothing from lab/.
# Build from the repo root:  docker build -f deploy/Dockerfile -t e05-ddd .
# The Pi camera is read through `rpicam-vid`, which this Debian image does not contain: on the Pi, run the app
# natively (README "Run on the Raspberry Pi"). The image is for USB cameras (--device /dev/video0) and video files.
FROM python:3.11-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN apt-get update && apt-get install -y --no-install-recommends gcc python3-dev libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY deploy/requirements-pi.txt .
RUN uv pip install --system --no-cache -r requirements-pi.txt

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY wakeguard ./wakeguard
COPY models/eye_gru_v3 ./models/eye_gru_v3
COPY models/face_onnx ./models/face_onnx
ENV PYTHONUNBUFFERED=1
EXPOSE 5051
CMD ["python", "-m", "wakeguard.app"]
