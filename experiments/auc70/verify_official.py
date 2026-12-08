"""Повтор оценки на val с сохраненными моделями."""

import argparse
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from choose import prediction
from experiment import datasets
from prepare import ROOT


def same(tag, observed, ids):
    expected = prediction(tag, "official", ids)
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-7)
    print(tag, "max delta", float(np.max(np.abs(observed-expected))), flush=True)


def neural_arrays(val, ctx, fields, transform, vocab):
    numeric = val.drop(columns=fields).to_numpy(np.float32,copy=True)
    mask = ~np.isfinite(numeric[:,transform["missing"]])
    numeric -= transform["mean"]
    numeric /= transform["std"]
    np.clip(numeric,-10.,10.,out=numeric)
    np.nan_to_num(numeric,copy=False)
    x=np.concatenate([numeric,mask.astype(np.float32)],axis=1)
    sources=[val[c] for c in fields]
    if len(vocab)>len(sources):
        sources.extend(ctx[c] for c in ("item_id","user_id"))
    codes=np.stack([labels.get_indexer(values)+1 for labels,values in zip(vocab,sources)],axis=1).astype(np.int32)
    return x,codes


def check_tree(component, plan):
    features = plan["tree"] if component == "lightgbm" else "base"
    _, _, _, _, val, labels, _, _, _ = datasets("official", features)
    if component == "lightgbm":
        model, encoder = joblib.load(ROOT / f"lightgbm-{features}-official.joblib")
        observed = model.booster_.predict(encoder.transform(val), num_iteration=125, num_threads=4)
        same(plan["lightgbm"], observed, labels.index)
    else:
        model = joblib.load(ROOT / "catboost-base-official.joblib")
        same("catboost-base-{cut}-375", model.predict_proba(val)[:, 1], labels.index)


def check_networks(plan, features):
    import torch

    from sequence_net import CandidateScorer, load_sequences, score

    _, _, _, _, val, labels, ctx, rows, config = datasets("official", features)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    val_sequences=load_sequences("val",rows,device)
    for tag in plan["networks"]:
        name=tag.format(cut="official")
        prep=joblib.load(ROOT / f"{name}-pre.joblib")
        numeric,cat=neural_arrays(val,ctx,config["categorical"],prep["numeric"],prep["vocab"])
        content="catalog-raw.npy" if prep["content"]=="raw" else "catalog.npy"
        catalog=torch.as_tensor(np.load(ROOT/content),device=device)
        model=CandidateScorer(numeric.shape[1],[len(v)+1 for v in prep["vocab"]],catalog.shape[1],
                              prep["variant"],prep["use_ids"],prep.get("item_effects", False)).to(device)
        arrays=(torch.as_tensor(numeric,device=device),torch.as_tensor(cat,device=device),*val_sequences)
        snapshots=[]
        for epoch in (3,4,6):
            model.load_state_dict(torch.load(ROOT / f"{name}-{epoch}.pt",map_location="cpu",weights_only=True))
            snapshots.append(score(model,arrays,catalog,4096))
        same(tag,np.mean(snapshots,axis=0),labels.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("lightgbm", "catboost", "mlp"))
    parser.add_argument("--feed", action="store_true")
    args = parser.parse_args()
    if args.component is None:
        options = ["--feed"] if args.feed else []
        for key in ("lightgbm", "catboost", "mlp"):
            subprocess.run([sys.executable, "-u", __file__, "--component", key, *options], check=True)
        return
    features = "windows"
    if args.feed:
        candidate = json.loads((ROOT / "feed-selection.json").read_text())
        plan = {"tree": candidate["candidate"]["tree"], "lightgbm": candidate["tree_file"],
                "networks": candidate["network_files"]}
        if candidate["candidate"]["mlp"] == "feed":
            features = "feed_windows"
    else:
        plan = json.loads((ROOT / "selection.json").read_text())
    if args.component == "mlp":
        check_networks(plan, features)
    else:
        check_tree(args.component, plan)


if __name__ == "__main__":
    main()
