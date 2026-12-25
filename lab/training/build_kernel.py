"""Write a Kaggle kernel that carries the training code itself (dev machine only).

    python -m lab.training.build_kernel --jobs B0 A:0 C:0          # -> lab.kaggle/train_v3/run.py + kernel-metadata.json
    lab.kaggle kernels push -p lab.kaggle/train_v3

Why: the v2 kernel read its code from the dataset (`code/`), so every code change meant a new 780 MB dataset
version and a wait for Kaggle to process it before the kernel could see it. Now the dataset holds data only and
the code travels inside run.py (a base64 tar.gz), so a code change is a kernel push of a few kB.
Job "ARM[:SEED]" runs `python -m lab.training.train_v3 --arm ARM --seed SEED`, one after another; every job writes its
own folder and log in /kaggle/working, so one failing job does not lose the others.
Local check: KERNEL_WORK=<dir> KERNEL_DATA=data/kaggle_pack KERNEL_EXTRA="--quick" python lab.kaggle/train_v3/run.py
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

from lab.training.eye_dataset import ROOT

CODE = ["wakeguard/config.py", "wakeguard/vision/features.py",
        "lab/training/eye_dataset.py", "lab/training/eye_eval.py", "lab/training/gru_data.py",
        "lab/training/gru_model.py",
        "lab/training/train_v3.py", "lab/training/train_gru.py", "lab/eval/bench_gru.py", "lab/eval/eval_b0.py", "lab/eval/eval_new_data.py"]
PACKAGES = ["wakeguard", "wakeguard/vision", "lab", "lab/training", "lab/eval", "lab/datasets"]
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"

TEMPLATE = '''"""Kaggle kernel: WakeGuard GRU v3 (code embedded by lab/training/build_kernel.py; data from the private dataset).
Jobs: {jobs}"""
import base64, glob, io, os, subprocess, sys, tarfile, time

WORK = os.environ.get("KERNEL_WORK", "/kaggle/working")
CODE_DIR = os.path.join(WORK, "code")
BLOB = "{blob}"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(CODE_DIR)

data = os.environ.get("KERNEL_DATA")
if not data:
    # dataset v7+: one plain tar per source (lab/training/bundle_kaggle.py), unpacked to local disk first
    t0 = time.time()
    packs = glob.glob(os.path.join(os.environ.get("KERNEL_INPUT", "/kaggle/input"), "**", "*.pack"), recursive=True)
    if packs:
        data = os.environ.get("KERNEL_UNPACK", "/kaggle/temp/data")
        os.makedirs(data, exist_ok=True)
        for p in sorted(packs):
            with tarfile.open(p) as t:
                t.extractall(data)
        print("unpacked", sorted(os.path.basename(p) for p in packs), "to", data,
              "seconds", round(time.time() - t0, 1), flush=True)
    else:  # older versions: loose files
        data = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/sust", recursive=True)
                    if os.path.isdir(os.path.join(os.path.dirname(p), "nthu18")))
env = dict(os.environ, WAKEGUARD_DATA=os.path.abspath(data), PYTHONUNBUFFERED="1")
import torch, sklearn
print("torch", torch.__version__, "sklearn", sklearn.__version__, "cuda", torch.cuda.is_available(), "data", data, flush=True)
if os.environ.get("KERNEL_DRYRUN"):  # local check of unpacking + loading only, no training
    print(subprocess.run([sys.executable, "-c", "from lab.training.eye_dataset import load_all; "
                          "s = load_all(uta=True, nthu18=True, sust=True); print('sessions', len(s))"],
                         cwd=CODE_DIR, env=env, capture_output=True, text=True).stdout, flush=True)
    sys.exit(0)
extra = os.environ.get("KERNEL_EXTRA", "").split()
rc = 0
for job in {jobs!r}:
    arm, _, seed = job.partition(":")
    name = arm + ("_s" + seed if seed else "")
    out = os.path.join(WORK, name)
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "-m", "lab.training.train_v3", "--arm", arm, "--seed", seed or "0", "--out", out] + {args!r} + extra
    t0 = time.time()
    print("== job", name, " ".join(cmd[3:]), flush=True)
    with open(os.path.join(out, "log.txt"), "w") as log:
        p = subprocess.Popen(cmd, cwd=CODE_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            print(line, end="", flush=True)
        code = p.wait()
    print("== job", name, "exit", code, "minutes", round((time.time() - t0) / 60, 1), flush=True)
    rc |= code
sys.exit(rc)
'''


def blob() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for c in CODE:
            tar.add(ROOT / c, arcname=c)
        for pkg in PACKAGES:
            info = tarfile.TarInfo(f"{pkg}/__init__.py")
            info.size = 0
            tar.addfile(info, io.BytesIO(b""))
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", nargs="+", required=True, help="ARM[:SEED], e.g. B0 A:0 C:0")
    ap.add_argument("--args", default="", help="extra train_v3 arguments for every job, e.g. '--epochs 10'")
    ap.add_argument("--out", type=Path, default=ROOT / "lab.kaggle/train_v3")
    ap.add_argument("--slug", default="chtrn302/wakeguard-train-v3")
    ap.add_argument("--cpu", action="store_true", help="CPU kernel (no GPU session needed; train_v3 falls back to CPU)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run = TEMPLATE.format(jobs=a.jobs, blob=blob(), args=a.args.split())
    (a.out / "run.py").write_text(run, encoding="utf-8")
    meta = {"id": a.slug, "title": a.slug.split("/")[1], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_internet": False,
            "dataset_sources": ["chtrn302/wakeguard-eye-inputs"], "competition_sources": [], "kernel_sources": []}
    # No machine_shape / docker_image (2026-11-21): every kernel that named "NvidiaTeslaT4" sat QUEUED (with or
    # without the pinned image, with or without the dataset), while a GPU kernel with no machine_shape got a T4 in
    # under a minute with the dataset mounted. The default image is fine: run.py prints the torch version it got.
    # DOCKER is kept for reference only.
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{a.out / 'run.py'}: {len(run) / 1024:.0f} kB, jobs {a.jobs}")


if __name__ == "__main__":
    main()
