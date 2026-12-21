"""Run directly from PyCharm after the pilot or README reproduction run."""
from pathlib import Path

import torch

from cdtn.demo import predict


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    for experiment, cohort in [("dynamic", "pilot"), ("repro", "repro")]:
        folder = root / "outputs" / experiment / "M3_13"
        if (folder / "best.pt").exists():
            print(predict(folder, root / "data" / cohort, user=1970))
            break
    else:
        raise SystemExit("Chưa có checkpoint M3_13. Xem bước 2 trong README.md.")
