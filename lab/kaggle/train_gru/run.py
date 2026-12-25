"""Kaggle kernel: train the two-head eye GRU on the private dataset (code shipped inside the dataset).
v2: regularized (12 epochs, dropout 0.3, weight decay 0.05), two sizes: GRU 48 and GRU 24."""
import glob, os, shutil, subprocess, sys

src = next(p for p in glob.glob("/kaggle/input/**/code", recursive=True) if os.path.isdir(p + "/tools"))
data = os.path.dirname(src)
shutil.copytree(src, "/kaggle/working/code", dirs_exist_ok=True)
env = dict(os.environ, WAKEGUARD_DATA=data, PYTHONUNBUFFERED="1")
import torch, sklearn
print("torch", torch.__version__, "sklearn", sklearn.__version__, "cuda", torch.cuda.is_available(), flush=True)
rc = 0
for h in (48, 24):
    rc |= subprocess.call([sys.executable, "-m", "tools.train_gru", "--out", f"/kaggle/working/gru_h{h}", "--hidden", str(h)],
                          cwd="/kaggle/working/code", env=env)
sys.exit(rc)
