"""
GPU diagnostic kernel — answers "is this Kaggle account actually getting a GPU?"

Push:
    kaggle kernels push -p kaggle/diag
    kaggle kernels output faturahmanalul/gpu-diag -p gpu_diag_out

Expected on a GPU runtime:
    nvidia-smi present, /dev/nvidia* present, torch.version.cuda not None,
    torch.cuda.is_available() == True
Expected on CPU-only runtime (unverified account, quota exhausted):
    nvidia-smi: not found, /dev/nvidia*: no such file, torch +cpu
"""

import os
import subprocess
import sys


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print((r.stdout or r.stderr)[:1500], flush=True)


def main() -> None:
    print("exe:", sys.executable, flush=True)
    print("python:", sys.version.split()[0], flush=True)
    print("CUDA_VISIBLE_DEVICES:", repr(os.environ.get("CUDA_VISIBLE_DEVICES")), flush=True)

    sh("nvidia-smi")
    sh("ls -l /dev/nvidia* 2>&1 | head -5")

    print("--- torch ---", flush=True)
    try:
        import torch
        print(
            "torch", torch.__version__,
            "| cuda build:", torch.version.cuda,
            "| available:", torch.cuda.is_available(),
            "| count:", torch.cuda.device_count(),
            flush=True,
        )
    except Exception as e:  # pragma: no cover - diagnostic only
        print("torch import failed:", e, flush=True)


if __name__ == "__main__":
    main()
