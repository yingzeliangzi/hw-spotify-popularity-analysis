"""Stage 05 - 实验与调参记录

三块实验，每块结果都落盘成 CSV，最优配置打印：
  1. 划分比例扫描   : 回归·artist 层，Ridge/RF/LightGBM × test_size {0.2..0.8}
                      -> data/processed/exp_split_ratio.csv
  2. 回归超参数搜索 : Ridge(网格) + RF(随机) + LightGBM(随机)，5 折 CV，scoring=R²
                      -> data/processed/exp_tuning_reg.csv
  3. 分类超参数搜索 : Logistic(网格) + RF(随机) + LightGBM(随机)，5 折 CV，scoring=F1
                      -> data/processed/exp_tuning_clf.csv

所有尝试过的配置（每个候选的参数 + CV 分数）都完整保存在上述 CSV 中。

用法:  python scripts/05_experiments.py
"""
import sys
import pathlib
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, RandomizedSearchCV,
                                     GridSearchCV, KFold, StratifiedKFold)
from sklearn.base import clone
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src import config, utils, features

warnings.filterwarnings("ignore")
RS = config.RANDOM_STATE
ARTIST_COLS = features.feature_columns("artist")


def _pipe(model):
    return Pipeline([("pre", features.build_preprocessor("artist")),
                     ("model", model)])


# ---------- 实验 1：划分比例扫描 ----------
def exp_split_ratio(df):
    print("\n=== EXP1: train/test split-ratio sweep (regression, artist tier) ===")
    y = df[config.TARGET].values
    X = df[ARTIST_COLS]
    models = {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=RS),
        "LightGBM": lgb.LGBMRegressor(n_estimators=600, random_state=RS, n_jobs=-1, verbose=-1),
    }
    rows = []
    for ts in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=RS)
        for name, model in models.items():
            pipe = _pipe(clone(model))  # 每次拟合用全新实例，避免跨 split 状态污染
            pipe.fit(Xtr, ytr)
            m = utils.regression_metrics(yte, pipe.predict(Xte))
            rows.append({"model": name, "test_size": ts,
                         "train_frac": round(1 - ts, 2), "n_train": len(Xtr), **m})
            print(f"  {name:12s} test_size={ts:.1f} (train={len(Xtr):5d})  "
                  f"R2={m['R2']:.3f}  MAE={m['MAE']:.2f}")
    out = pd.DataFrame(rows)
    out.to_csv(config.DATA_PROC / "exp_split_ratio.csv", index=False)
    best = out.loc[out["R2"].idxmax()]
    print(f"  -> best R2: {best['model']} @ train_frac={best['train_frac']} "
          f"(R2={best['R2']:.3f})")
    return out


def _collect(search, model_name):
    cv = pd.DataFrame(search.cv_results_)
    keep = ["mean_test_score", "std_test_score", "rank_test_score"]
    params = [c for c in cv.columns if c.startswith("param_")]
    cv = cv[keep + params].copy()
    cv.insert(0, "model", model_name)
    return cv.sort_values("rank_test_score")


# ---------- 实验 2：回归超参数搜索 ----------
def exp_tuning_reg(df):
    print("\n=== EXP2: hyperparameter search (regression, artist tier, 5-fold CV R2) ===")
    y = df[config.TARGET].values
    X = df[ARTIST_COLS]
    cv = KFold(n_splits=5, shuffle=True, random_state=RS)
    trials = []

    ridge = GridSearchCV(_pipe(Ridge()),
                         {"model__alpha": [0.01, 0.1, 1, 10, 100, 300, 1000]},
                         scoring="r2", cv=cv, n_jobs=-1)
    ridge.fit(X, y)
    trials.append(_collect(ridge, "Ridge"))
    print(f"  Ridge      best R2={ridge.best_score_:.3f}  params={ridge.best_params_}")

    rf = RandomizedSearchCV(
        _pipe(RandomForestRegressor(n_jobs=1, random_state=RS)),
        {"model__n_estimators": [200, 400, 600],
         "model__max_depth": [None, 16, 24, 32],
         "model__min_samples_leaf": [1, 2, 5, 10],
         "model__max_features": ["sqrt", 0.5, 1.0]},
        n_iter=30, scoring="r2", cv=cv, n_jobs=-1, random_state=RS)
    rf.fit(X, y)
    trials.append(_collect(rf, "RandomForest"))
    print(f"  RandomForest best R2={rf.best_score_:.3f}  params={rf.best_params_}")

    lgbm = RandomizedSearchCV(
        _pipe(lgb.LGBMRegressor(random_state=RS, n_jobs=1, verbose=-1)),
        {"model__n_estimators": [300, 600, 1000],
         "model__learning_rate": [0.02, 0.05, 0.1],
         "model__num_leaves": [31, 63, 127, 255],
         "model__max_depth": [-1, 8, 12, 16],
         "model__min_child_samples": [20, 50, 100],
         "model__subsample": [0.8, 1.0],
         "model__colsample_bytree": [0.8, 1.0]},
        n_iter=50, scoring="r2", cv=cv, n_jobs=-1, random_state=RS)
    lgbm.fit(X, y)
    trials.append(_collect(lgbm, "LightGBM"))
    print(f"  LightGBM   best R2={lgbm.best_score_:.3f}  params={lgbm.best_params_}")

    out = pd.concat(trials, ignore_index=True)
    out.to_csv(config.DATA_PROC / "exp_tuning_reg.csv", index=False)
    return out


# ---------- 实验 3：分类超参数搜索 ----------
def exp_tuning_clf(df):
    print("\n=== EXP3: hyperparameter search (classification, artist tier, 5-fold CV F1) ===")
    y = (df[config.TARGET].values >= 50).astype(int)
    X = df[ARTIST_COLS]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    trials = []

    logit = GridSearchCV(
        _pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1", cv=cv, n_jobs=-1)
    logit.fit(X, y)
    trials.append(_collect(logit, "Logistic"))
    print(f"  Logistic   best F1={logit.best_score_:.3f}  params={logit.best_params_}")

    rf = RandomizedSearchCV(
        _pipe(RandomForestClassifier(n_jobs=1, random_state=RS, class_weight="balanced")),
        {"model__n_estimators": [200, 400, 600],
         "model__max_depth": [None, 16, 24, 32],
         "model__min_samples_leaf": [1, 2, 5, 10],
         "model__max_features": ["sqrt", 0.5, 1.0]},
        n_iter=25, scoring="f1", cv=cv, n_jobs=-1, random_state=RS)
    rf.fit(X, y)
    trials.append(_collect(rf, "RandomForest"))
    print(f"  RandomForest best F1={rf.best_score_:.3f}  params={rf.best_params_}")

    lgbm = RandomizedSearchCV(
        _pipe(lgb.LGBMClassifier(random_state=RS, n_jobs=1, verbose=-1,
                                 class_weight="balanced")),
        {"model__n_estimators": [300, 600, 1000],
         "model__learning_rate": [0.02, 0.05, 0.1],
         "model__num_leaves": [31, 63, 127, 255],
         "model__max_depth": [-1, 8, 12, 16],
         "model__min_child_samples": [20, 50, 100],
         "model__subsample": [0.8, 1.0],
         "model__colsample_bytree": [0.8, 1.0]},
        n_iter=40, scoring="f1", cv=cv, n_jobs=-1, random_state=RS)
    lgbm.fit(X, y)
    trials.append(_collect(lgbm, "LightGBM"))
    print(f"  LightGBM   best F1={lgbm.best_score_:.3f}  params={lgbm.best_params_}")

    out = pd.concat(trials, ignore_index=True)
    out.to_csv(config.DATA_PROC / "exp_tuning_clf.csv", index=False)
    return out


def main():
    utils.enable_utf8_stdout()
    df = pd.read_parquet(config.DATA_PROC / "spotify_features.parquet")
    print(f"loaded: {df.shape}")
    exp_split_ratio(df)
    exp_tuning_reg(df)
    exp_tuning_clf(df)
    print("\n[ok] all experiments saved to data/processed/exp_*.csv")


if __name__ == "__main__":
    main()
