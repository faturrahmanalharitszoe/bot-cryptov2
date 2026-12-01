"""
Build the Kaggle dataset bundle (code + data) for GPU training.

The bundle is a single zip so the dataset stays one file and the kernel just
extracts it. Gold/private dataset; no credentials inside.

Usage:
    python kaggle/build_bundle.py               # build zip only
    python kaggle/build_bundle.py --upload      # build + upload dataset version
    python kaggle/build_bundle.py --run         # build + upload + push kernel

Auth: reads KAGGLE_API_TOKEN from the environment, or the token stored in
`kaggle.json` at the repo root (KGAT_... token, NOT committed).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = Path(__file__).resolve().parent
DATASET_DIR = KAGGLE_DIR / "dataset"
KERNEL_DIR = KAGGLE_DIR / "kernel"
ZIP_PATH = DATASET_DIR / "bundle.zip"

DATASET_ID = "faturahmanalul/bot-cryptov2-bundle"
KERNEL_ID = "faturahmanalul/bot-cryptov2-train"

# Code that training imports (keep lean: no tests, no tooling)
INCLUDE = [
    "main.py",
    "config.yaml",
    "requirements-kaggle.txt",
    "experiments",
    "storage",
    "features",
    "models",
    "monitoring",
    "scrapers",
    "signals",
    "execution",
    "backtest",
]
DATA_INCLUDE = ["data/ohlcv", "data/orderbook", "data/raw/sentiment"]
EXCLUDE_SUFFIXES = {".pyc", ".pt", ".pth", ".onnx", ".pkl", ".zip"}
EXCLUDE_PARTS = {"__pycache__", ".git", "saved"}


def _add(zf: zipfile.ZipFile, path: Path) -> None:
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_dir() or p.name.startswith("."):
                continue
            if "__pycache__" in p.parts or p.suffix in EXCLUDE_SUFFIXES:
                continue
            zf.write(p, f"bot-cryptov2/{p.relative_to(ROOT).as_posix()}")
    elif path.exists():
        zf.write(path, f"bot-cryptov2/{path.relative_to(ROOT).as_posix()}")


def _add_dir_as(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> None:
    """Add a package directory under a custom prefix in the zip."""
    for p in sorted(src.rglob("*")):
        if p.is_dir() or p.name.startswith("."):
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        zf.write(p, f"{arc_prefix}/{p.relative_to(src).as_posix()}")


def _find_ta_dir() -> Path | None:
    """Locate the pure-python `ta` package in the local venv for vendoring.

    Kaggle kernels without internet cannot pip install at runtime, so `ta` is
    vendored into the bundle and exposed via PYTHONPATH by the kernel.
    """
    for p in (ROOT / "venv").glob("**/site-packages/ta"):
        if (p / "__init__.py").exists():
            return p
    return None


def build_bundle() -> Path:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ZIP_PATH.with_suffix(".tmp")
    # Marker file: lets us verify which bundle version Kaggle actually mounted.
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
        ).strip()
    except Exception:
        git_hash = "unknown"
    from datetime import datetime, timezone
    version = f"{git_hash} {datetime.now(timezone.utc).isoformat()}"

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bot-cryptov2/VERSION", version)
        for item in INCLUDE:
            _add(zf, ROOT / item)
        for item in DATA_INCLUDE:
            _add(zf, ROOT / item)

        ta_dir = _find_ta_dir()
        if ta_dir is not None:
            _add_dir_as(zf, ta_dir, "bot-cryptov2/vendor/ta")
            print(f"vendored: ta ({ta_dir})")
        else:
            print("WARNING: ta not found in venv — advanced indicators will be NaN")
    tmp.replace(ZIP_PATH)
    size_mb = ZIP_PATH.stat().st_size / 1024 / 1024
    print(f"bundle: {ZIP_PATH} ({size_mb:.1f} MB) version={version}")
    return ZIP_PATH


def _env() -> dict[str, str]:
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN"):
        token_file = ROOT / "kaggle.json"
        if token_file.exists():
            env["KAGGLE_API_TOKEN"] = token_file.read_text(encoding="utf-8").strip()
    if not env.get("KAGGLE_API_TOKEN"):
        raise SystemExit("No Kaggle token: set KAGGLE_API_TOKEN or add kaggle.json")
    return env


def _kaggle(*args: str) -> None:
    cmd = [sys.executable, "-m", "kaggle", *args]
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT, env=_env())


def upload_dataset() -> None:
    # First upload creates the dataset; later uploads create a new version.
    try:
        _kaggle("datasets", "create", "-p", str(DATASET_DIR))
    except subprocess.CalledProcessError:
        _kaggle("datasets", "version", "-p", str(DATASET_DIR),
                "-m", "bundle update")


def push_kernel() -> None:
    _kaggle("kernels", "push", "-p", str(KERNEL_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    build_bundle()
    if args.upload or args.run:
        upload_dataset()
    if args.run:
        push_kernel()
    return 0


if __name__ == "__main__":
    sys.exit(main())
