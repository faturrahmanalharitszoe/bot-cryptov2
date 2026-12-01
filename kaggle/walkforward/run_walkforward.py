"""
Kaggle script kernel: walk-forward evaluation + signal precision + baselines.

Dataset: faturahmanalul/bot-cryptov2-bundle.
Output: /kaggle/working/output/walk_forward.json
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

    probe = subprocess.run(
        [sys.executable, "-c",
         "import torch;print(torch.cuda.is_available(), torch.cuda.device_count())"],
        capture_output=True, text=True,
    )
    print("cuda:", probe.stdout.strip(), flush=True)
    if "True" not in probe.stdout:
        raise SystemExit("no GPU on this runtime — aborting")

    subprocess.check_call(
        [sys.executable, "experiments/walk_forward_eval.py",
         "--out", "data/experiments/walk_forward.json"],
        cwd=repo, env=env,
    )

    out = WORK / "output"
    out.mkdir(exist_ok=True)
    shutil.copy2(repo / "data" / "experiments" / "walk_forward.json",
                 out / "walk_forward.json")
    print("report:", out / "walk_forward.json", flush=True)


if __name__ == "__main__":
    main()
