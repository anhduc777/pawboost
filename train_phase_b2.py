
# -*- coding: utf-8 -*-
# Phase B v2: AdoptionSpeed LightGBM — scandir-indexed metadata (fast)
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
warnings.filterwarnings("ignore")

BASE = r"D:/NetMind/kaggle_petfinder/data/petfinder-adoption-prediction"
OUT = r"D:/NetMind/kaggle_petfinder/app"
os.makedirs(OUT, exist_ok=True)

def index_dir(d):
    idx = {}
    for e in os.scandir(d):
        idx[e.name] = e.path
    return idx

MD_IDX = {"train": index_dir(f"{BASE}/train_metadata"), "test": index_dir(f"{BASE}/test_metadata")}
SEN_IDX = {"train": index_dir(f"{BASE}/train_sentiment"), "test": index_dir(f"{BASE}/test_sentiment")}

def meta_feats(petid, split):
    fs = {"m_maxscore": 0.0, "m_ndesc": 0, "m_has_pet_label": 0, "s_score": 0.0, "s_magnitude": 0.0}
    p = MD_IDX[split].get(f"{petid}-1.json")
    if p:
        try:
            d = json.load(open(p, encoding="utf-8"))
            props = d.get("labelAnnotations", [])
            fs["m_ndesc"] = len(props)
            if props:
                fs["m_maxscore"] = max(x["score"] for x in props)
            for x in props:
                v = x.get("description","").lower()
                if "dog" in v or "puppy" in v or "cat" in v or "kitten" in v:
                    fs["m_has_pet_label"] = 1
                    break
        except Exception: pass
    sp = SEN_IDX[split].get(f"{petid}.json")
    if sp:
        try:
            d = json.load(open(sp, encoding="utf-8"))
            ds = d.get("documentSentiment", {})
            fs["s_score"] = ds.get("score", 0)
            fs["s_magnitude"] = ds.get("magnitude", 0)
        except Exception: pass
    return fs

def build(df, split):
    parts = [meta_feats(pid, split) for pid in df["PetID"]]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(parts)], axis=1)

train = pd.read_csv(f"{BASE}/train/train.csv")
test = pd.read_csv(f"{BASE}/test/test.csv")
print("feats train...", flush=True)
tr = build(train, "train")
print("feats test...", flush=True)
te = build(test, "test")

DROP = ["PetID","Name","RescuerID","Description","AdoptionSpeed"]
CAT = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3","State","Vaccinated","Dewormed","Sterilized","Health"]
FEATS = [c for c in tr.columns if c not in DROP]
tr_f = tr[FEATS].copy(); te_f = te[FEATS].copy()
for c in CAT:
    tr_f[c] = tr_f[c].astype("category"); te_f[c] = te_f[c].astype("category")

y = tr["AdoptionSpeed"].values
params = dict(objective="multiclass", num_class=5, metric="multi_logloss",
              learning_rate=0.05, num_leaves=63, min_child_samples=30,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=42)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = np.zeros((len(tr_f), 5))
for a, b in skf.split(tr_f, y):
    m = lgb.train(params, lgb.Dataset(tr_f.iloc[a], y[a]), 3000,
                  valid_sets=[lgb.Dataset(tr_f.iloc[b], y[b])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[b] = m.predict(tr_f.iloc[b], num_iteration=m.best_iteration)
qwk = cohen_kappa_score(y, oof.argmax(1), weights="quadratic")
print("AdoptionSpeed 5-fold QWK:", round(qwk, 4), flush=True)

m_full = lgb.train(params, lgb.Dataset(tr_f, y), 800, callbacks=[lgb.log_evaluation(0)])
m_full.save_model(f"{OUT}/adoption_lgbm.txt")
json.dump({"feats": FEATS, "cat": CAT, "qwk": float(qwk)}, open(f"{OUT}/adoption_features.json", "w"), indent=2)
print("saved", flush=True)
