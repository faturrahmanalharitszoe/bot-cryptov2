"""
Kaggle debug kernel: data/label stats + one CUDA forward/backward batch.

Runs the label experiment in --debug mode (no training) to find why the GPU
training produced NaN losses.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO_NAME = "bot-cryptov2"


def main() -> None:
    bundles = sorted(INPUT.rglob("*.zip"))
    if bundles:
        with zipfile.ZipFile(bundles[0]) as zf:
            zf.extractall(WORK)
        repo = WORK / REPO_NAME
        if not (repo / "main.py").exists():
            for cand in WORK.iterdir():
                if cand.is_dir() and (cand / "main.py").exists():
                    repo = cand
                    break
    else:
        src = next(iter(sorted(INPUT.rglob("main.py")))).parent
        repo = WORK / REPO_NAME
        shutil.copytree(src, repo, dirs_exist_ok=True)

    env = dict(os.environ)
    vendor = repo / "vendor"
    if vendor.exists():
        env["PYTHONPATH"] = str(vendor) + os.pathsep + env.get("PYTHONPATH", "")

    subprocess.check_call(
        [sys.executable, "experiments/label_experiment.py", "--debug",
         "--stride", "2", "--out", "data/experiments/debug.json"],
        cwd=repo, env=env,
    )


if __name__ == "__main__":
    main()
