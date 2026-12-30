"""Wait-time model behind "Sponsor the Long Wait".

Predicts AdoptionSpeed (0 same day, 1 1-7 days, 2 8-30, 3 31-90, 4 not adopted after 100 days) from a pet
profile, then expected days in care and a sponsorship goal. Validation: 5-fold GroupKFold by RescuerID (the
same rescuer's pets look alike, so a random split leaks). Compares a majority baseline, a multinomial
logistic model (exportable to JSON and run in the browser) and LightGBM (an upper reference).

    python src/model.py [--data DIR] [--export app/model.json] [--report reports/validation.json]
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parents[1]
# Days in care for each AdoptionSpeed class (class midpoints; class 4 = "over 100 days", taken as 150).
DAYS = np.array([0.5, 4.0, 19.0, 60.0, 150.0])
N_HASH = 2048  # hashed description tokens; the browser uses the same hash
CAT = {"Type": [1, 2], "Gender": [1, 2, 3], "MaturitySize": [1, 2, 3, 4], "FurLength": [1, 2, 3],
       "Vaccinated": [1, 2, 3], "Dewormed": [1, 2, 3], "Sterilized": [1, 2, 3], "Health": [1, 2, 3]}
TOKEN = re.compile(r"[a-z]{3,}")


def fnv1a(s: str) -> int:
    """32-bit FNV-1a; mirrored exactly in app/model.js."""
    h = 0x811C9DC5
    for ch in s.encode("utf-8"):
        h ^= ch
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tokens(text: str) -> set[str]:
    return set(TOKEN.findall((text or "").lower()))


def dense_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Profile features the app can compute from a form. Same order as app/model.js."""
    cols, names = [], []

    def add(v, n):
        cols.append(np.asarray(v, float)); names.append(n)

    age = df["Age"].clip(0, 240)
    add(np.log1p(age), "log_age")
    add(age <= 3, "age_le_3m")
    add(age >= 24, "age_ge_2y")
    add(np.log1p(df["Fee"].clip(0, 3000)), "log_fee")
    add(df["Fee"] == 0, "free")
    add(np.log1p(df["PhotoAmt"].clip(0, 30)), "log_photos")
    add(df["PhotoAmt"] == 0, "no_photo")
    add(df["VideoAmt"] > 0, "has_video")
    add(np.log1p(df["Quantity"].clip(1, 20)), "log_quantity")
    add(df["Breed1"] == 307, "mixed_breed")
    add((df["Breed2"] > 0) & (df["Breed2"] != df["Breed1"]), "two_breeds")
    desc = df["Description"].fillna("")
    add(np.log1p(desc.str.split().str.len().fillna(0)), "log_desc_words")
    add(df["Name"].isna() | df["Name"].fillna("").str.contains(r"no name|unknown|^\W*$", case=False), "no_name")
    for c, levels in CAT.items():
        for lv in levels[1:]:
            add(df[c] == lv, f"{c}={lv}")
    return np.column_stack(cols), names


def hashed_text(df: pd.DataFrame) -> np.ndarray:
    token_hash = lru_cache(maxsize=8192)(fnv1a)
    X = np.zeros((len(df), N_HASH), np.float32)
    for i, t in enumerate(df["Description"].fillna("")):
        for tok in tokens(t):
            X[i, token_hash(tok) % N_HASH] = 1.0
    return X


def expected_days(P: np.ndarray) -> np.ndarray:
    return P @ DAYS


def qwk(y, P):
    return cohen_kappa_score(y, P.argmax(1), weights="quadratic")


class Logit:
    """Standardised dense features + hashed text, multinomial logistic regression."""

    def __init__(self, C=0.05):
        self.C = C

    def fit(self, D, T, y):
        self.mu, self.sd = D.mean(0), D.std(0) + 1e-9
        X = np.hstack([(D - self.mu) / self.sd, T])
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
        return self

    def predict(self, D, T):
        return self.m.predict_proba(np.hstack([(D - self.mu) / self.sd, T]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data/petfinder-adoption-prediction/train/train.csv"))
    ap.add_argument("--export", default=str(HERE / "app/model.json"))
    ap.add_argument("--report", default=str(HERE / "reports/validation.json"))
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    y = df["AdoptionSpeed"].values
    D, names = dense_features(df)
    T = hashed_text(df)
    groups = df["RescuerID"].values
    P = {k: np.zeros((len(df), 5)) for k in ("majority", "logit_dense", "logit", "lgbm")}
    for fi, vi in GroupKFold(n_splits=5).split(D, y, groups):
        prior = np.bincount(y[fi], minlength=5) / len(fi)
        P["majority"][vi] = prior
        P["logit_dense"][vi] = Logit().fit(D[fi], np.zeros((len(fi), 0)), y[fi]).predict(D[vi], np.zeros((len(vi), 0)))
        P["logit"][vi] = Logit().fit(D[fi], T[fi], y[fi]).predict(D[vi], T[vi])
        try:
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.6, verbose=-1, random_state=0)
            m.fit(np.hstack([D[fi], T[fi]]), y[fi])
            P["lgbm"][vi] = m.predict_proba(np.hstack([D[vi], T[vi]]))
        except ImportError:
            P.pop("lgbm", None)

    days_true = DAYS[y]
    report = {"n": int(len(df)), "class_share": (np.bincount(y, minlength=5) / len(y)).round(4).tolist(),
              "cv": "5-fold GroupKFold by RescuerID", "models": {}}
    for k, p in P.items():
        ed = expected_days(p)
        report["models"][k] = {
            "log_loss": round(float(log_loss(y, p, labels=range(5))), 4),
            "qwk": round(float(qwk(y, p)), 4) if k != "majority" else 0.0,
            "auc_long_wait": round(float(roc_auc_score(y == 4, p[:, 4])), 4),
            "mae_days": round(float(np.abs(ed - days_true).mean()), 2),
        }
    # Error analysis on the exported model: calibration of P(long wait) by decile, and where it errs.
    SHIP = "logit_dense"  # hashed text overfits (log loss 1.451 vs 1.373); the app ships the dense model
    p4 = P[SHIP][:, 4]
    dec = pd.qcut(p4, 10, labels=False, duplicates="drop")
    report["calibration_long_wait"] = [
        {"decile": int(d), "pred": round(float(p4[dec == d].mean()), 3), "obs": round(float((y[dec == d] == 4).mean()), 3)}
        for d in np.unique(dec)]
    seg = pd.DataFrame({"type": df["Type"].map({1: "dog", 2: "cat"}), "age_ge_2y": df["Age"] >= 24,
                        "err": np.abs(expected_days(P[SHIP]) - days_true), "hit": P[SHIP].argmax(1) == y})
    report["error_by_segment"] = seg.groupby(["type", "age_ge_2y"]).agg(
        n=("err", "size"), mae_days=("err", "mean"), acc=("hit", "mean")).round(3).reset_index().to_dict("records")
    # Top-decile lift: share of truly long-wait pets among the 10% the model would put first for sponsors.
    top = p4 >= np.quantile(p4, 0.9)
    report["top_decile_long_wait_rate"] = round(float((y[top] == 4).mean()), 3)
    report["base_long_wait_rate"] = round(float((y == 4).mean()), 3)

    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    print(json.dumps(report["models"], indent=1))
    print("top-decile long-wait rate", report["top_decile_long_wait_rate"], "base", report["base_long_wait_rate"])

    # Fit the browser model on all data and export it.
    final = Logit().fit(D, np.zeros((len(D), 0)), y)
    W = final.m.coef_  # (5, n_dense)
    out = {"version": 1, "classes": [0, 1, 2, 3, 4], "days": DAYS.tolist(),            "dense_names": names, "mu": final.mu.round(6).tolist(), "sd": final.sd.round(6).tolist(),
           "intercept": final.m.intercept_.round(6).tolist(),
           "w_dense": W[:, :len(names)].round(5).tolist(),
           "validation": report["models"][SHIP], "top_decile_long_wait_rate": report["top_decile_long_wait_rate"],
           "base_long_wait_rate": report["base_long_wait_rate"]}
    Path(a.export).parent.mkdir(parents=True, exist_ok=True)
    Path(a.export).write_text(json.dumps(out, separators=(",", ":")))
    print("exported", a.export, Path(a.export).stat().st_size // 1024, "KiB")


if __name__ == "__main__":
    main()
