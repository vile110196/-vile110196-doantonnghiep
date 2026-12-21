"""One-factor-at-a-time sensitivity on Taobao Validation, with isolated workers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .compare import compare
from .diagnose import write_csv

VARIANTS = {
    "reference": (),
    "dim64": ("--dim","64"),
    "dim128": ("--dim","128"),
    "heads2": ("--heads","2"),
    "heads4": ("--heads","4"),
    "layers2": ("--layers","2"),
    "layers3": ("--layers","3"),
    "lr_0.001": ("--lr",".001"),
    "lr_0.01": ("--lr",".01"),
    "batch8192": ("--batch","8192"),
    "neg3": ("--negatives","3"),
    "buy_weight4": ("--weights",".1",".3",".5","4"),
}


def train(data, root, epochs):
    folders = []
    timings = []
    for name,flags in VARIANTS.items():
        folder = root/name
        folders.append(folder)
        resume = ["--resume"] if (folder/"protocol.json").exists() else []
        # Later flags override only the chosen factor.
        subprocess.run([sys.executable,"-u","-m","cdtn.run",str(data),str(folder),
                        "--models","M0","--update","snapshot","--dim","32","--batch","65536",
                        "--seeds","13","42","73","--epochs",str(epochs),*flags,*resume],check=True)
        for seed in (13,42,73):
            report = json.loads((folder/f"M0_{seed}"/"report.json").read_text())
            timings.append(dict(variant=name,seed=seed,
                                train_seconds=sum(e["train_seconds"] for e in report["log"]),
                                peak_bytes=report["process_peak_bytes"],
                                epochs=len(report["log"])))
    scores = root/"paired.csv"
    if not scores.exists():
        compare(folders,scores,"validation","reference/M0")
    write_csv(root/"resources.csv",timings)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--epochs",type=int,default=1)
    a = p.parse_args()
    train(a.data,a.output,a.epochs)
