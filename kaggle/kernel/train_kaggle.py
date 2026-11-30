"""
Kaggle script kernel: train bot-cryptov2 on a GPU runtime.

Expects the dataset `faturahmanalul/bot-cryptov2-bundle` (bundle.zip with the
code + parquet data). Outputs land in /kaggle/working/output:
    models_saved/ensemble_best.pt      trained checkpoint
    data_snapshots/.../manifest.json   reproducibility manifest
    logs/bot.log                       training log
"""

from __future__ import annotations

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


def find_repo_in_input() -> Path | None:
    """Kaggle auto-extracts uploaded zips, so the repo may sit in /kaggle/input."""
    for main in sorted(INPUT.rglob("main.py")):
        return main.parent
    return None


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def main() -> None:
    bundles = sorted(INPUT.rglob("*.zip"))
    if bundles:
        print("bundle:", bundles[0], flush=True)
        with zipfile.ZipFile(bundles[0]) as zf:
            zf.extractall(WORK)
        repo = find_repo()
    else:
        src = find_repo_in_input()
        if src is None:
            raise SystemExit("no bundle zip and no main.py under /kaggle/input")
        print("extracted dataset repo:", src, flush=True)
        repo = WORK / REPO_NAME
        # /kaggle/input is read-only — copy so training can write models/logs
        shutil.copytree(src, repo, dirs_exist_ok=True)

    print("repo:", repo, flush=True)

    run([sys.executable, "-m", "pip", "install", "-q", "-r",
         str(repo / "requirements-kaggle.txt")])

    info = subprocess.run(
        [sys.executable, "-c",
         "import torch; print('cuda', torch.cuda.is_available(),"
         " torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
        capture_output=True, text=True,
    )
    print("torch:", info.stdout.strip(), flush=True)

    run([sys.executable, "main.py", "--mode", "train"], cwd=repo)

    out = WORK / "output"
    for rel in ("models/saved", "data/snapshots", "logs"):
        src = repo / rel
        if src.exists():
            shutil.copytree(src, out / rel.replace("/", "_"),
                            dirs_exist_ok=True)
    print("OUTPUT FILES:", flush=True)
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(p, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
