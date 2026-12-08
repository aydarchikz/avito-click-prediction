"""Подбирает смесь для новых устройств по временным срезам train."""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from choose import CUTS, prediction
from experiment import save_result, temporal_masks
from feed.feed_assess import combine
from official import run
from prepare import ROOT
from src.compare import probabilities


TREES = ("cold_history_tree", "cold_graph_tree", "cold_market_tree")
NETS = {
    "net-current-cold_history-{cut}-s42": ("cold_history", ()),
    "net-current-cold_profile-{cut}-s42": ("cold_profile", ()),
    "net-current-cold_graph-{cut}-s42": ("cold_graph", ()),
    "net-current-cold_graph-{cut}-s42-raw": ("cold_graph", ("--content", "raw")),
    "net-current-cold_graph-{cut}-s42-cold3": ("cold_graph", ("--cold-weight", "3")),
    "net-current-cold_graph-{cut}-s42-raw-items-cold3": (
        "cold_graph", ("--content", "raw", "--cold-weight", "3", "--item-effects"),
    ),
    "net-current-cold_market-{cut}-s42": ("cold_market", ()),
}
MODELS = {
    f"lightgbm-{field}-{{cut}}-125": ("boost.py", "--features", field, "--model", "lightgbm", "--iterations", "125")
    for field in TREES
}
MODELS.update({
    name: ("sequence_net.py", "--features", field, "--variant", "current", *options)
    for name, (field, options) in NETS.items()
})
GROUPS = {
    "attributes": ["lightgbm-cold_history_tree-{cut}-125", "net-current-cold_history-{cut}-s42"],
    "profile": ["net-current-cold_profile-{cut}-s42"],
    "coview": ["lightgbm-cold_graph_tree-{cut}-125", "net-current-cold_graph-{cut}-s42",
               "net-current-cold_graph-{cut}-s42-raw"],
    "weighted": ["net-current-cold_graph-{cut}-s42-cold3", "net-current-cold_graph-{cut}-s42-raw-items-cold3"],
    "market": ["lightgbm-cold_market_tree-{cut}-125", "net-current-cold_market-{cut}-s42"],
    "all_models": list(MODELS),
}


def current_cut(cut):
    train = pd.read_parquet(ROOT / "context-train.parquet")
    if cut == "official":
        split = "val"
        context = pd.read_parquet(ROOT / "context-val.parquet")
    else:
        split = "train"
        earlier, later = temporal_masks(train, int(cut) * 60)
        context, train = train.loc[later], train.loc[earlier]
    labels = pd.read_parquet(ROOT / f"labels-{split}.parquet")["clicked"].loc[context.index]
    history = pd.read_parquet(ROOT / f"base-{split}.parquet", columns=["history_count"]).loc[context.index]
    new = ~context.user_id.isin(train.user_id.unique()).to_numpy()
    have_history = history["history_count"].gt(0).to_numpy()
    masks = {"all": np.ones(len(context), bool), "new": new, "new_with_history": new & have_history,
             "new_without_history": new & ~have_history, "known": ~new}
    return train, context, labels, masks


def baseline(cut, ids):
    if cut == "official":
        return probabilities(ROOT / "feed_val_predictions.csv", ids)
    plan = json.loads((ROOT / "feed-selection.json").read_text())
    return combine(cut, ids, plan["tree_file"], plan["network_files"], plan["weights"])


def blend(base, auxiliary, masks, scope, weight):
    use = masks[scope]
    out = base.copy()
    out[use] += weight * (auxiliary[use] - base[use])
    return out


def select():
    scopes = ("all", "new", "new_with_history", "new_without_history")
    cases = [{"group": name, "scope": scope, "weight": weight, "auc": {}}
             for name in GROUPS for scope in scopes for weight in (.25, .50)]
    base_result = {}
    models_result = {}
    for cut in CUTS:
        _, ctx, labels, masks = current_cut(cut)
        base = baseline(cut, ctx.index)
        scores = {name: prediction(name, cut, ctx.index) for name in MODELS}
        pools = {name: np.mean([scores[m] for m in members], axis=0) for name, members in GROUPS.items()}
        relevant = {name: masks[name] for name in ("all", "new")}
        base_result[cut] = {name: roc_auc_score(labels[mask], base[mask]) for name, mask in relevant.items()}
        models_result[cut] = {key: {name: roc_auc_score(labels[mask], score[mask]) for name, mask in masks.items()}
                              for key, score in (scores | pools).items()}
        for case in cases:
            p = blend(base, pools[case["group"]], masks, case["scope"], case["weight"])
            case["auc"][cut] = {name: roc_auc_score(labels[mask], p[mask]) for name, mask in relevant.items()}
    for case in cases:
        changes = {cut: {name: auc - base_result[cut][name] for name, auc in numbers.items()}
                   for cut, numbers in case["auc"].items()}
        case["delta"] = changes
    best = max(cases, key=lambda case: (
        all(delta["new"] > 0 and delta["all"] > 0 for delta in case["delta"].values()),
        np.mean([delta["new"] for delta in case["delta"].values()]),
        np.mean([delta["all"] for delta in case["delta"].values()]),
    ))
    plan = {"locked_at": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
            "baseline": base_result, "candidate": best, "members": GROUPS[best["group"]],
            "models": models_result, "variants": cases}
    (ROOT / "cold-selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({key: plan[key] for key in ("locked_at", "baseline", "candidate", "members")}, indent=2))


def evaluate(score_only):
    plan = json.loads((ROOT / "cold-selection.json").read_text())
    members = plan["members"]
    if not score_only:
        run("cold/history_profile.py", "--split", "val")
        if any("cold_graph" in member or "cold_market" in member for member in members):
            run("cold/coview.py", "--split", "val")
        if any("cold_market" in member for member in members):
            run("cold/market.py", "--split", "val")
        for member in members:
            run(*MODELS[member], "--cut", "official")
    train, ctx, labels, masks = current_cut("official")
    base = baseline("official", ctx.index)
    auxiliary = np.mean([prediction(member, "official", ctx.index) for member in members], axis=0)
    case = plan["candidate"]
    p = blend(base, auxiliary, masks, case["scope"], case["weight"])
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    results = {}
    for name, mask in masks.items():
        old = roc_auc_score(labels[mask], base[mask])
        new = roc_auc_score(labels[mask], p[mask])
        results[name] = {"rows": int(mask.sum()), "baseline": old, "auc": new, "delta": new - old}
    info = {"locked_at": plan["locked_at"], "candidate": case, "members": members, "cohorts": results}
    save_result("cold-official", labels, p, ctx, train, info)
    pd.Series(p, index=ctx.index, name="click_probability").to_csv(ROOT / "cold_val_predictions.csv")


def bootstrap():
    _, ctx, labels, masks = current_cut("official")
    base = baseline("official", ctx.index)
    candidate = probabilities(ROOT / "cold_val_predictions.csv", ctx.index)
    intervals = {}
    for name in ("all", "new"):
        mask = masks[name]
        y = labels.to_numpy()[mask]
        old, new = base[mask], candidate[mask]
        group, sessions = pd.factorize(ctx.loc[mask, "session_id"])
        rng = np.random.default_rng(42)
        deltas = []
        for _ in range(300):
            weights = np.bincount(rng.integers(len(sessions), size=len(sessions)), minlength=len(sessions))[group]
            deltas.append(roc_auc_score(y, new, sample_weight=weights) - roc_auc_score(y, old, sample_weight=weights))
        low, high = np.quantile(deltas, [.025, .975])
        intervals[name] = {"low": float(low), "high": float(high), "sessions": len(sessions), "repeats": len(deltas)}
    (ROOT / "cold-bootstrap.json").write_text(json.dumps(intervals, indent=2) + "\n")
    print(json.dumps(intervals, indent=2))


def verify(member):
    from verify_official import check_networks, check_tree

    field = MODELS[member][2]
    if member in NETS:
        check_networks({"networks": [member]}, field)
    else:
        check_tree("lightgbm", {"tree": field, "lightgbm": member})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select", "evaluate", "score", "bootstrap", "verify"))
    parser.add_argument("--cut", choices=CUTS)
    parser.add_argument("--member", choices=tuple(MODELS))
    args = parser.parse_args()
    if args.action == "fit":
        if args.cut is None:
            parser.error("Для fit укажите --cut")
        for command in MODELS.values():
            run(*command, "--cut", args.cut)
    elif args.action == "select":
        select()
    elif args.action == "bootstrap":
        bootstrap()
    elif args.action == "verify":
        if args.member is not None:
            verify(args.member)
        else:
            plan = json.loads((ROOT / "cold-selection.json").read_text())
            for member in plan["members"]:
                run("cold/assess.py", "verify", "--member", member)
    else:
        evaluate(score_only=args.action == "score")


if __name__ == "__main__":
    main()
