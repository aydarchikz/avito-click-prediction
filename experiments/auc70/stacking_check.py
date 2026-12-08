"""Проверка калибровки смеси внутри второго дня train."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from choose import prediction
from prepare import ROOT
from src.past import absolute_minute


def inputs(cut, ids, plan, frames):
    p = np.column_stack([
        prediction("catboost-base-{cut}-375",cut,ids),
        prediction(plan["lightgbm"],cut,ids),
        np.mean([prediction(net,cut,ids) for net in plan["networks"]],axis=0),
    ])
    logged = np.clip(p,1e-6,1-1e-6)
    logged = np.log(logged / (1-logged))
    frame=frames.loc[ids]
    groups=np.column_stack([frame["history_count"].gt(0),frame["stream_user_item_log_shows"].gt(0),
                            frame["stream_user_log_shows"].gt(0),frame["stream_session_item_log_shows"].gt(0)]).astype(float)
    inter=(logged[:,:,None]*groups[:,None,:]).reshape(len(p),-1)
    return p,logged,np.column_stack([logged,groups,inter])


def main():
    plan=json.loads((ROOT / "selection.json").read_text())
    x=pd.read_parquet(ROOT / "base-train.parquet",columns=["history_count","stream_user_item_log_shows",
            "stream_user_log_shows","stream_session_item_log_shows"])
    ctx=pd.read_parquet(ROOT / "context-train.parquet")
    labels=pd.read_parquet(ROOT / "labels-train.parquet")["clicked"]
    first_cut=pd.read_parquet(ROOT / "catboost-base-24-375.parquet").index
    before=absolute_minute(ctx.loc[first_cut]).lt(36*60).to_numpy()
    early=first_cut[before]
    late=pd.read_parquet(ROOT / "catboost-base-36-375.parquet").index
    assert early.intersection(late).empty
    _, a, ax=inputs("24",first_cut,plan,x)
    p, b, bx=inputs("36",late,plan,x)
    outcome=labels.loc[late]
    result={"weighted_mean":roc_auc_score(outcome,p @ np.array(list(plan["best"]["weights"].values())))}
    for name,left,right in (("logits",a,b),("with_activity",ax,bx)):
        model=LogisticRegression(C=.05,max_iter=400).fit(left[before],labels.loc[early])
        result[name]=roc_auc_score(outcome,model.predict_proba(right)[:,1])
    print(len(early),len(late),json.dumps(result),flush=True)
    (ROOT / "stacking-check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
