"""Сравнение новых моделей с ансамблем ROC-AUC 0,66089."""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from choose import CUTS, prediction
from cold import assess as previous
from experiment import save_result
from official import run
from prepare import ROOT
from src.compare import probabilities


MODELS = {
    f"native-{name}-{{cut}}-{trees}": ("next/native.py", "--variant", name, "--steps", str(trees))
    for name in ("content", "keys") for trees in (100, 180, 300)
}
MODELS.update({
    "joint-bias-pca-{cut}": ("next/joint.py", "--variant", "bias"),
    "joint-factors-raw-{cut}": ("next/joint.py", "--variant", "factors", "--content", "raw"),
    "residual-neighbors-{cut}": ("next/residual.py",),
    "lightgbm-collaborative_tree-{cut}-125": (
        "boost.py", "--model", "lightgbm", "--features", "collaborative_tree", "--iterations", "125",
    ),
    "net-current-collaborative-{cut}-s42": ("sequence_net.py", "--features", "collaborative", "--variant", "current"),
    "specialists-{cut}": ("next/specialists.py",),
    "catboost-cold_market_tree-{cut}-375": (
        "boost.py", "--model", "catboost", "--features", "cold_market_tree", "--iterations", "375",
    ),
    "catboost-collaborative_tree-{cut}-375": (
        "boost.py", "--model", "catboost", "--features", "collaborative_tree", "--iterations", "375",
    ),
    "net-current-cold_market-{cut}-s42-raw": (
        "sequence_net.py", "--features", "cold_market", "--variant", "current", "--content", "raw",
    ),
    "net-current-cold_market-{cut}-s84": (
        "sequence_net.py", "--features", "cold_market", "--variant", "current", "--seed", "84",
    ),
    "lightgbm-audience_tree-{cut}-125": (
        "boost.py", "--model", "lightgbm", "--features", "audience_tree", "--iterations", "125",
    ),
    "net-current-audience-{cut}-s42": ("sequence_net.py", "--features", "audience", "--variant", "current"),
    "net-cross-cold_market-{cut}-s42": ("sequence_net.py", "--features", "cold_market", "--variant", "cross"),
    "net-cross-audience-{cut}-s42-raw": (
        "sequence_net.py", "--features", "audience", "--variant", "cross", "--content", "raw",
    ),
})
COLLAB = ["lightgbm-collaborative_tree-{cut}-125", "net-current-collaborative-{cut}-s42"]
JOINT = ["joint-bias-pca-{cut}", "joint-factors-raw-{cut}"]
MARKET = ["net-current-cold_market-{cut}-s42-raw", "net-current-cold_market-{cut}-s84"]
AUDIENCE = ["lightgbm-audience_tree-{cut}-125", "net-current-audience-{cut}-s42"]
GROUPS = {name: [name] for name in MODELS} | {
    "collaborative": COLLAB,
    "joint": JOINT,
    "market_networks": MARKET,
    "audience": AUDIENCE,
    "cross": ["net-cross-cold_market-{cut}-s42", "net-cross-audience-{cut}-s42-raw"],
    "catboost": ["catboost-cold_market_tree-{cut}-375", "catboost-collaborative_tree-{cut}-375"],
    "mixed": [*COLLAB, "native-content-{cut}-180", "specialists-{cut}", "residual-neighbors-{cut}"],
}


def baseline(cut, ids, masks):
    if cut == "official":
        return probabilities(ROOT / "cold_val_predictions.csv", ids)
    plan = json.loads((ROOT / "cold-selection.json").read_text())
    base = previous.baseline(cut, ids)
    extra = np.mean([prediction(member, cut, ids) for member in plan["members"]], axis=0)
    case = plan["candidate"]
    return previous.blend(base, extra, masks, case["scope"], case["weight"])


def select():
    cases = [{"group": name, "weight": weight, "auc": {}}
             for name in GROUPS for weight in (.125, .25, .50)]
    base_auc, solo = {}, {}
    for cut in CUTS:
        _, ctx, y, masks = previous.current_cut(cut)
        base = baseline(cut, ctx.index, masks)
        base_auc[cut] = roc_auc_score(y, base)
        scores = {name: prediction(name, cut, ctx.index) for name in MODELS}
        solo[cut] = {key: roc_auc_score(y, p) for key, p in scores.items()}
        groups = {name: np.mean([scores[m] for m in members], axis=0) for name, members in GROUPS.items()}
        for case in cases:
            p = base + case["weight"] * (groups[case["group"]] - base)
            case["auc"][cut] = roc_auc_score(y, p)
        if cut == "36":
            reference = "lightgbm-cold_market_tree-{cut}-125"
            curve = {hour: roc_auc_score(y, pd.read_parquet(ROOT / (reference.format(cut=hour) + ".parquet"))
                                         ["click_probability"].loc[y.index])
                     for hour in ("12", "24", "36")}
    for case in cases:
        case["delta"] = {cut: case["auc"][cut] - base_auc[cut] for cut in CUTS}
    chosen = max(cases, key=lambda case: (min(case["delta"].values()) > 0, np.mean(list(case["delta"].values()))))
    output = {"locked_at": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
              "baseline": base_auc, "candidate": chosen, "members": GROUPS[chosen["group"]],
              "individual": solo, "learning_curve": curve, "variants": cases}
    (ROOT / "next-selection.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in ("locked_at", "baseline", "candidate", "members", "learning_curve")},
                     indent=2))


def evaluate(score_only):
    plan = json.loads((ROOT / "next-selection.json").read_text())
    if not score_only:
        if any("collaborative" in member or member == "specialists-{cut}" for member in plan["members"]):
            run("next/collaborative.py", "--split", "val")
        if any("-audience" in member for member in plan["members"]):
            run("next/audience.py", "--split", "val")
        for member in plan["members"]:
            run(*MODELS[member], "--cut", "official")
    train, ctx, labels, masks = previous.current_cut("official")
    base = baseline("official", ctx.index, masks)
    members = [prediction(member, "official", ctx.index) for member in plan["members"]]
    p = base + plan["candidate"]["weight"] * (np.mean(members, axis=0) - base)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    cohort = {name: {"rows": int(mask.sum()), "baseline": roc_auc_score(labels[mask], base[mask]),
                    "auc": roc_auc_score(labels[mask], p[mask])} for name, mask in masks.items()}
    info = {"locked_at": plan["locked_at"], "candidate": plan["candidate"], "members": plan["members"], "cohorts": cohort}
    save_result("next-official", labels, p, ctx, train, info)
    pd.Series(p, index=ctx.index, name="click_probability").to_csv(ROOT / "next_val_predictions.csv")


def verify(member):
    command = MODELS[member]
    script, *options = command
    if script == "next/residual.py":
        ids = pd.read_parquet(ROOT / "context-val.parquet").index
        expected = prediction(member, "official", ids)
        run(*command, "--cut", "official")
        np.testing.assert_array_equal(expected, prediction(member, "official", ids))
        print(member, "max delta 0.0")
    elif script.startswith("next/"):
        run(*command, "--cut", "official", "--verify")
    else:
        from verify_official import check_networks, check_tree, same

        features = options[options.index("--features") + 1]
        if script == "sequence_net.py":
            check_networks({"networks": [member]}, features)
        elif member.startswith("lightgbm"):
            check_tree("lightgbm", {"tree": features, "lightgbm": member})
        else:
            import joblib

            from experiment import datasets

            _, _, _, _, frame, labels, _, _, _ = datasets("official", features)
            model = joblib.load(ROOT / f"catboost-{features}-official.joblib")
            same(member, model.predict_proba(frame)[:, 1], labels.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select", "evaluate", "score", "verify"))
    parser.add_argument("--cut", choices=CUTS)
    parser.add_argument("--member", choices=tuple(MODELS))
    args = parser.parse_args()
    if args.action == "fit":
        if args.cut is None:
            parser.error("Для fit укажите --cut")
        for name, command in MODELS.items():
            if name.startswith("native") and not name.endswith("-300"):
                continue
            run(*command, "--cut", args.cut)
    elif args.action == "select":
        select()
    elif args.action == "verify":
        if args.member is not None:
            verify(args.member)
        else:
            plan = json.loads((ROOT / "next-selection.json").read_text())
            for name in plan["members"]:
                run("next/assess.py", "verify", "--member", name)
    else:
        evaluate(score_only=args.action == "score")


if __name__ == "__main__":
    main()
