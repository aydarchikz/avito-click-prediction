"""Выбор признаков на train и проверка состава на официальной val."""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from choose import CUTS, prediction
from experiment import save_result
from official import run
from prepare import ROOT


TREE_PROFILES = ("feed_stage", "feed_exposure", "feed", "feed_order")
CONTROL = "catboost-base-{cut}-375"


def combine(cut, ids, tree, networks, weights):
    p = weights[0] * prediction(CONTROL, cut, ids)
    p += weights[1] * prediction(tree, cut, ids)
    p += weights[2] * np.mean([prediction(net, cut, ids) for net in networks], axis=0)
    return p


def select():
    original = json.loads((ROOT / "selection.json").read_text())
    base_tree = original["tree"]
    raw_weights = original["best"]["weights"]
    network_weight = next(weight for key, weight in raw_weights.items() if key not in ("catboost", base_tree))
    weights = [raw_weights["catboost"], raw_weights[base_tree], network_weight]
    trees = {base_tree: original["lightgbm"]}
    trees.update({profile: f"lightgbm-{profile}-{{cut}}-125" for profile in TREE_PROFILES})
    nets = {"original": original["networks"],
            "feed": [name.replace("-windows-", "-feed_windows-") for name in original["networks"]]}
    results = [{"tree": tree, "mlp": mlp, "auc": {}} for tree in trees for mlp in nets]
    all_labels = pd.read_parquet(ROOT / "labels-train.parquet")["clicked"]
    proxy = pd.read_parquet(ROOT / "feed_exposure-train.parquet", columns=[
        "stream_session_log_request_distinct", "feed_item_first_request_lift_all",
    ])
    proxy_auc = {}
    for cut in CUTS:
        rows = pd.read_parquet(ROOT / (CONTROL.format(cut=cut) + ".parquet")).index
        scores = {key: prediction(value, cut, rows) for key, value in trees.items()}
        nets_scores = {key: np.mean([prediction(net, cut, rows) for net in values], axis=0)
                       for key, values in nets.items()}
        control = prediction(CONTROL, cut, rows)
        labels = all_labels.loc[rows]
        slice_proxy = proxy.loc[rows].dropna()
        proxy_auc[cut] = roc_auc_score(slice_proxy["stream_session_log_request_distinct"].eq(0),
                                       slice_proxy["feed_item_first_request_lift_all"])
        for result in results:
            p = weights[0] * control + weights[1] * scores[result["tree"]] + weights[2] * nets_scores[result["mlp"]]
            result["auc"][cut] = roc_auc_score(labels, p)
    baseline, *candidates = results
    best = max(candidates, key=lambda row: np.mean(list(row["auc"].values())))
    plan = {"locked_at": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
            "weights": weights, "baseline": baseline, "candidate": best, "results": results,
            "first_observed_request_auc": proxy_auc,
            "tree_file": trees[best["tree"]], "network_files": nets[best["mlp"]]}
    (ROOT / "feed-selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))


def evaluate(score_only):
    plan = json.loads((ROOT / "feed-selection.json").read_text())
    chosen = plan["candidate"]
    tree = chosen["tree"]
    if not score_only:
        if tree in ("feed_stage", "feed_exposure", "feed") or chosen["mlp"] == "feed":
            run("feed/feed_position.py", "--split", "val")
        if tree == "feed_order":
            run("feed/feed_order.py", "--split", "val")
        if tree in TREE_PROFILES:
            run("boost.py", "--model", "lightgbm", "--features", tree, "--cut", "official", "--iterations", "125")
        if chosen["mlp"] == "feed":
            for net in plan["network_files"]:
                seed = "84" if "s84" in net else "42"
                content = "raw" if net.endswith("-raw") else "pca"
                run("sequence_net.py", "--features", "feed_windows", "--cut", "official",
                    "--variant", "current", "--seed", seed, "--content", content)

    labels = pd.read_parquet(ROOT / "labels-val.parquet")["clicked"]
    past = pd.read_parquet(ROOT / "context-train.parquet")
    current = pd.read_parquet(ROOT / "context-val.parquet")
    assert labels.index.equals(current.index)
    candidate = combine("official", labels.index, plan["tree_file"], plan["network_files"], plan["weights"])
    assert np.isfinite(candidate).all() and (candidate >= 0).all() and (candidate <= 1).all()
    previous = pd.read_csv(ROOT / "val_predictions.csv", index_col="row_id").loc[labels.index, "click_probability"]
    base_auc = roc_auc_score(labels, previous)
    data = {"plan": chosen, "locked_at": plan["locked_at"], "baseline_auc": base_auc,
            "delta": roc_auc_score(labels, candidate) - base_auc}
    save_result("feed-official", labels, candidate, current, past, data)
    pd.Series(candidate, index=labels.index, name="click_probability").to_csv(ROOT / "feed_val_predictions.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "evaluate", "score"))
    action = parser.parse_args().action
    if action == "select":
        select()
    else:
        evaluate(score_only=action == "score")


if __name__ == "__main__":
    main()
