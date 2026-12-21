"""Run paired Validation ablations. No access to Test."""
import argparse
from pathlib import Path
from .run import main
from .compare import compare

PAIRS = {
    "H1_H2": ("tgn",{"full":"--frozen","no_behavior":"--frozen --shared",
                     "no_time":"--frozen --no-time"}),
    "H3_H4": ("M0",{"early":"--reader early","separate":"--reader separate",
                    "cross":"--reader separate --cross"}),
    "base": ("M0",{"base":"","no_time":"--no-time","no_decay":"--decay none",
                    "no_gru":"--no-gru","no_gate":"--no-gate","uniform":"--fusion uniform",
                    "fixed":"--fusion fixed","no_pv":"--drop pv","no_fav":"--drop fav",
                    "no_cart":"--drop cart","buy":"--drop pv fav cart"}),
    "decay": ("M1",{"context":"","no_context":"--no-context","no_state":"--no-state",
                     "personal":"--decay personal","behavior":"--decay behavior",
                     "message":"--location message","both":"--location both"}),
    "windows": ("M3",{"24h":"","6h":"--hours 6","12h":"--hours 12",
                      "seq20":"--length 20","seq30":"--length 30"})}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group",choices=PAIRS)
    p.add_argument("data")
    p.add_argument("out",type=Path)
    p.add_argument("--quick",action="store_true",help="Smoke only, one epoch and one seed")
    p.add_argument("--epochs",type=int,default=5)
    a = p.parse_args()
    model,variants = PAIRS[a.group]
    folders = []
    for name,flags in variants.items():
        folder = a.out/name
        folders.append(folder)
        options = ["--epochs","1","--seeds","13","--dim","16"] if a.quick else [
            "--epochs",str(a.epochs),"--batch","65536"]
        resume = ["--resume"] if (folder/"protocol.json").exists() else []
        main([a.data,str(folder),"--models",model,*flags.split(),*options,*resume])
    result = a.out/"paired.csv"
    if not result.exists():
        compare(folders,result,"validation",next(iter(variants))+"/"+model)
