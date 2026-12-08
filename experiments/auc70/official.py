"""Обучение зафиксированной смеси на train и оценка на официальной val."""

import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from choose import prediction
from experiment import save_result
from prepare import ROOT, SOURCE


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(SOURCE / script), *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT / "selection.json").read_text())
    weights = plan["best"]["weights"]
    tree = plan["tree"]
    neural = next(key for key in weights if key not in ("catboost",tree,"logit"))

    if not args.score_only:
        run("prepare.py", "--split", "val")
        if weights[tree]:
            if tree != "windows":
                run(f"{tree}.py", "--split", "val")
            run("boost.py", "--model", "lightgbm", "--features", tree, "--cut", "official", "--iterations", "125")
        if weights["catboost"]:
            run("boost.py", "--model", "catboost", "--features", "base", "--cut", "official", "--iterations", "375")
        if weights[neural]:
            for network in plan["networks"]:
                options = ["--seed", "84" if "s84" in network else "42"]
                if network.endswith("-raw"):
                    options += ["--content", "raw"]
                if network.endswith("-rank"):
                    options += ["--rank"]
                run("sequence_net.py", "--cut", "official", "--variant", "current", *options)
        if weights.get("logit"):
            run("cross_logit.py", "--cut", "official", "--cross")

    fit = pd.read_parquet(ROOT / "context-train.parquet")
    ctx = pd.read_parquet(ROOT / "context-val.parquet")
    y = pd.read_parquet(ROOT / "labels-val.parquet")["clicked"]
    models = {"catboost": ["catboost-base-{cut}-375"], tree:[plan["lightgbm"]],
              neural:plan["networks"], "logit":["logit-cross-{cut}"]}
    score = np.zeros(len(y))
    for key, weight in weights.items():
        if weight:
            component = np.mean([prediction(model,"official",y.index) for model in models[key]], axis=0)
            score += weight * component
    assert np.isfinite(score).all() and (score >= 0).all() and (score <= 1).all()
    save_result("locked-ensemble-official",y,score,ctx,fit,{"weights":weights,"locked_at":plan["locked_at"]})
    pd.Series(score,index=y.index,name="click_probability").to_csv(ROOT / "val_predictions.csv")


if __name__ == "__main__":
    main()
