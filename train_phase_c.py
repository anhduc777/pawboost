# -*- coding: utf-8 -*-
# Phase C: retrain adoption (numeric cats) + export cả 2 model ONNX cho browser
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb, onnxmltools
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
warnings.filterwarnings("ignore")

BASE = r"D:/NetMind/kaggle_petfinder/data/petfinder-adoption-prediction"
OUT = r"D:/NetMind/kaggle_petfinder/app"

# ---- reuse the fast feature builder from b2 ----
exec(open(r"D:/NetMind/kaggle_petfinder/train_phase_b2.py", encoding="utf-8").read()
     .split('train = pd.read_csv')[0])  # imports + index_dir + meta_feats + build

train = pd.read_csv(f"{BASE}/train/train.csv")
print("feats train...", flush=True)
tr = build(train, "train")

DROP = ["PetID","Name","RescuerID","Description","AdoptionSpeed"]
CAT = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3","State","Vaccinated","Dewormed","Sterilized","Health"]
FEATS = [c for c in tr.columns if c not in DROP]
tr_f = tr[FEATS].copy()
for c in CAT:  # numeric codes — browser app feeds the same codes
    tr_f[c] = tr_f[c].astype(int)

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
print("AdoptionSpeed (numeric cats) 5-fold QWK:", round(qwk, 4), flush=True)

m_full = lgb.train(params, lgb.Dataset(tr_f, y), 800, callbacks=[lgb.log_evaluation(0)])

# ---- ONNX: adoption multiclass ----
from onnxmltools.convert.common.data_types import FloatTensorType
on_ad = onnxmltools.convert_lightgbm(m_full, name="adoption", initial_types=[
    ("input", FloatTensorType([1, len(FEATS)]))])
onnxmltools.utils.save_model(on_ad, f"{OUT}/adoption.onnx")
print("adoption.onnx saved", flush=True)

# ---- ONNX: pawpularity regression ----
paw = pd.read_csv(r"D:/NetMind/kaggle_petfinder/pawpularity_features.csv")
ATTRS = [c for c in paw.columns if c not in ("Id","Pawpularity") and not c.startswith("if_")]
IMGF = [c for c in paw.columns if c.startswith("if_")]
PFEATS = ATTRS + IMGF
Xp = paw[PFEATS].astype(np.float32); yp = paw["Pawpularity"].values.astype(np.float32)
mp = lgb.train(dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=31,
                    min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8,
                    bagging_freq=1, verbosity=-1, seed=42),
               lgb.Dataset(Xp, yp), 800)
on_paw = onnxmltools.convert_lightgbm(mp, name="pawpularity", initial_types=[
    ("input", FloatTensorType([1, len(PFEATS)]))])
onnxmltools.utils.save_model(on_paw, f"{OUT}/pawpularity.onnx")
print("pawpularity.onnx saved", flush=True)

json.dump({"adopt_feats": FEATS, "adopt_qwk": float(qwk),
           "paw_feats": PFEATS},
          open(f"{OUT}/model_schema.json", "w"), indent=2)
print("ALL EXPORTED", flush=True)
