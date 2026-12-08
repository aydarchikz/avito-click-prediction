"""Повторы и темп по предыдущим показам устройства."""

import argparse

import numpy as np
import pandas as pd

from prepare import ROOT
from src.history_features import BATCH_SIZE


def summarize(ids, visits, recent, age, in_session):
    n = len(ids)
    columns = {}
    previous_minute = (age == age[:, :1]) & (recent > 0)
    active = recent > 0
    session = in_session.astype(bool) & active
    same_item = (recent == ids[:, None]) & active
    changes = active[:, 1:] & (age[:, 1:] != age[:, :-1])
    columns["pace_last_minute_shows"] = np.log1p(previous_minute.sum(1))
    columns["pace_last_minute_session_shows"] = np.log1p((previous_minute & session).sum(1))
    columns["pace_device_minutes"] = np.log1p(active[:, 0].astype(int) + changes.sum(1))
    columns["pace_session_total"] = np.log1p(session.sum(1))
    columns["pace_span"] = np.where(active[:,0], age.max(1) - age[:,0], np.nan)
    columns["pace_other_shows_after_repeat"] = np.where(same_item.any(1), same_item.argmax(1), np.nan)
    columns["pace_earliest_repeat"] = np.where(same_item.any(1), np.where(same_item, age, 0).max(1), np.nan)
    for name, mask in (("device",active),("session",session)):
        ordered = np.sort(np.where(mask, recent, 0),axis=1)
        different = (ordered[:,1:] > 0) & (ordered[:,1:] != ordered[:,:-1])
        distinct = (ordered[:,0] > 0).astype(int) + different.sum(1)
        columns[f"pace_{name}_distinct"] = np.log1p(distinct)
        columns[f"pace_{name}_repeat_share"] = np.divide(mask.sum(1)-distinct, mask.sum(1),
                                                          out=np.full(n,np.nan),where=mask.any(1))
    matches = np.zeros(n, dtype=np.float32)
    for start in range(0,n,BATCH_SIZE):
        end = min(start+BATCH_SIZE,n)
        overlap = (recent[start:end,:,None] == visits[start:end,None,:]).any(axis=2) & active[start:end]
        matches[start:end] = np.log1p(overlap.sum(1))
    columns["pace_past_viewed_items"] = matches
    return columns


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("train","val"),required=True)
    args=parser.parse_args()
    x=pd.read_parquet(ROOT / f"windows-{args.split}.parquet")
    with np.load(ROOT / f"sequences-{args.split}.npz") as f:
        cols=summarize(*(f[k] for k in ("items","visits","recent","recent_age","in_session")))
    out=x.join(pd.DataFrame(cols,index=x.index,dtype=np.float32))
    out.to_parquet(ROOT / f"behavior-{args.split}.parquet")
    print(args.split,out.shape,flush=True)


if __name__ == "__main__":
    main()
