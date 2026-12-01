"""
Kaggle script kernel: run the label-design sweep on a GPU runtime.

Dataset: faturahmanalul/bot-cryptov2-bundle (code + parquet + vendored deps).
Output: /kaggle/working/output/label_experiment.json
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO_NAME = "bot-cryptov2"


def find_repo() -> Path:
    direct = WORK / REPO_NAME
    if (direct / "main.py").exists():
        return direct
    for cand in WORK.iterdir():
        if cand.is_dir() and (cand / "main.py").exists():
            return cand
    raise SystemExit("repo not found after extraction")


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd, env=env)


def main() -> None:
    bundles = sorted(INPUT.rglob("*.zip"))
    if bundles:
        with zipfile.ZipFile(bundles[0]) as zf:
            zf.extractall(WORK)
        repo = find_repo()
    else:
        src = None
        for main_py in sorted(INPUT.rglob("main.py")):
            src = main_py.parent
            break
        if src is None:
            raise SystemExit("no repo under /kaggle/input")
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

    run([sys.executable, "experiments/label_experiment.py",
         "--epochs", "20", "--stride", "2",
         "--out", "data/experiments/label_experiment.json"],
        cwd=repo, env=env)

    out = WORK / "output"
    out.mkdir(exist_ok=True)
    src_report = repo / "data" / "experiments" / "label_experiment.json"
    shutil.copy2(src_report, out / "label_experiment.json")
    print("report:", out / "label_experiment.json", flush=True)


if __name__ == "__main__":
    main()
