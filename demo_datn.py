"""Run from PyCharm after training a checkpoint as described in the README."""
from pathlib import Path

import torch

from datn.demo import predict


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    runs = [
        ("quick/phase2/M4_13", "taobao_5k", 138),
        ("phase2/M4_13", "taobao_5k", 138),
        ("dynamic/M3_13", "pilot", 1970),
        ("repro/M3_13", "repro", 1970),
    ]
    for run, cohort, user in runs:
        folder = root / "outputs" / run
        if (folder / "best.pt").exists():
            print(predict(folder, root / "data" / cohort, user=user))
            break
    else:
        raise SystemExit("Chưa có checkpoint. Xem phần 3 trong README.md.")
