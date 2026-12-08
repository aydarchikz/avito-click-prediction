"""Выбирает признаки и веса по двум временным срезам train."""

import argparse
import json
from datetime import datetime
from itertools import product
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prepare import ROOT

CUTS = ("24", "36")


def prediction(name, cut, rows):
    p = pd.read_parquet(ROOT / (name.format(cut=cut) + ".parquet"))["click_probability"]
    if p.index.equals(rows) and rows.is_unique:
        return p.to_numpy(dtype=np.float64)
    if len(p) != len(rows) or not p.index.is_unique or not rows.isin(p.index).all():
        raise ValueError(f"Ключи {name} не совпадают со срезом {cut}")
    return p.loc[rows].to_numpy(dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-logit", action="store_true")
    args = parser.parse_args()
    all_labels = pd.read_parquet(ROOT / "labels-train.parquet")["clicked"]
    labels = {}
    scores = {}
    for cut in CUTS:
        control_path = ROOT / f"catboost-base-{cut}-375.parquet"
        rows = pd.read_parquet(control_path).index
        labels[cut] = all_labels.loc[rows]
        scores[cut] = {"catboost": prediction("catboost-base-{cut}-375", cut, rows)}

    tree_choices = {name: [f"lightgbm-{name}-{{cut}}-125"] for name in ("windows", "semantic", "behavior")}
    network_choices = {
        "pca42": ["net-current-windows-{cut}-s42"],
        "pca2": ["net-current-windows-{cut}-s42", "net-current-windows-{cut}-s84"],
        "pca_raw": ["net-current-windows-{cut}-s42", "net-current-windows-{cut}-s84",
                    "net-current-windows-{cut}-s42-raw"],
        "rank": ["net-current-windows-{cut}-s42-rank"],
    }

    def evaluate(group):
        table = {}
        for name, members in group.items():
            aucs = {}
            for cut in CUTS:
                rows = labels[cut].index
                scores[cut][name] = np.mean([prediction(member,cut,rows) for member in members],axis=0)
                aucs[cut] = roc_auc_score(labels[cut],scores[cut][name])
            table[name] = aucs
        return table

    choices = evaluate(tree_choices | network_choices)
    family_best = lambda group: max(group,key=lambda name: np.mean(list(choices[name].values())))
    tree, neural = family_best(tree_choices), family_best(network_choices)
    families = ["catboost",tree, neural]
    if args.include_logit:
        log = {"logit": ["logit-cross-{cut}"]}
        choices.update(evaluate(log))
        families.append("logit")
    combinations = []
    control = {cut: roc_auc_score(labels[cut],scores[cut]["catboost"]) for cut in CUTS}
    for num_tree, num_net, num_logit in product((0,1,2), (1,2,3), (0,1) if args.include_logit else (0,)):
        num_control = 4 - num_tree - num_net - num_logit
        if num_control < 0:
            continue
        actual = np.array([num_control,num_tree,num_net,num_logit][:len(families)])/4
        aucs = {}
        for cut in CUTS:
            values = np.sum([a*scores[cut][key] for a,key in zip(actual,families)],axis=0)
            aucs[cut] = roc_auc_score(labels[cut],values)
        combinations.append({"weights": dict(zip(families,actual.tolist())), "auc": aucs})
    best = max(combinations,key=lambda row: np.mean(list(row["auc"].values())))
    assert all(best["auc"][cut] > control[cut] for cut in CUTS)
    output = {
        "locked_at": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
        "control": control, "component_aucs": choices, "best": best, "tree": tree,
        "networks": network_choices[neural], "lightgbm": tree_choices[tree][0],
        "auc_comparison": combinations,
    }
    (ROOT / "selection.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({key:output[key] for key in ("control","component_aucs","best","networks","lightgbm")},indent=2))


if __name__ == "__main__":
    main()
