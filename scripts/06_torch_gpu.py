"""Stage 06 - MLP vs 树模型

训练 MLP，与 RF/LightGBM 在同一 hold-out 测试集上对比，
回答表格数据上深度学习能否打败树模型。

划分：train 64% / val 16% / test 20%（NN 用 val 早停，树模型用 train+val）。
所有模型共用同一 test，apples-to-apples。

用法:  py -3.12 scripts/06_torch_gpu.py
"""
import sys
import pathlib
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src import config, utils, features, torch_mlp

TIER = "artist"


def densify(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def prep(df, y, itr, iva, ite):
    """防泄漏：预处理器只在 train 上 fit（含 y 用于目标编码）。"""
    pre = features.build_preprocessor(TIER)
    cols = features.feature_columns(TIER)
    Xtr = densify(pre.fit_transform(df.iloc[itr][cols], y[itr]))
    Xva = densify(pre.transform(df.iloc[iva][cols]))
    Xte = densify(pre.transform(df.iloc[ite][cols]))
    return Xtr, Xva, Xte


def tree_on_split(df, y, itr, iva, ite, model):
    cols = features.feature_columns(TIER)
    tr = np.concatenate([itr, iva])
    pipe = Pipeline([("pre", features.build_preprocessor(TIER)), ("m", model)])
    pipe.fit(df.iloc[tr][cols], y[tr])
    return pipe.predict(df.iloc[ite][cols])


def main():
    utils.enable_utf8_stdout()
    dev = torch_mlp.get_device()
    name = torch_mlp.torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print(f"torch device: {dev} | {name}")

    df = pd.read_parquet(config.DATA_PROC / "spotify_features.parquet")
    y_reg = df[config.TARGET].values.astype("float32")
    y_clf = (df[config.TARGET].values >= 50).astype(int)

    idx = np.arange(len(df))
    itr, ite = train_test_split(idx, test_size=0.2,
                                random_state=config.RANDOM_STATE, stratify=y_clf)
    itr, iva = train_test_split(itr, test_size=0.2,
                                random_state=config.RANDOM_STATE, stratify=y_clf[itr])
    print(f"split: train={len(itr)} val={len(iva)} test={len(ite)}\n")

    rows = []

    # ---------- 回归 ----------
    Xtr, Xva, Xte = prep(df, y_reg, itr, iva, ite)
    pred, info = torch_mlp.fit_predict(Xtr, y_reg[itr], Xva, y_reg[iva], Xte, task="reg")
    m = utils.regression_metrics(y_reg[ite], pred)
    rows.append({"task": "reg", "model": "MLP", **m})
    print(f"[reg] MLP     R2={m['R2']:.3f} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f}"
          f"  ({info['device_name']}, {info['epochs_run']} ep, {info['train_seconds']}s)")
    for nm, mdl in [("RandomForest", RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=config.RANDOM_STATE)),
                    ("LightGBM", lgb.LGBMRegressor(n_estimators=600, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1))]:
        p = tree_on_split(df, y_reg, itr, iva, ite, mdl)
        mm = utils.regression_metrics(y_reg[ite], p)
        rows.append({"task": "reg", "model": nm, **mm})
        print(f"[reg] {nm:13s} R2={mm['R2']:.3f} MAE={mm['MAE']:.2f} RMSE={mm['RMSE']:.2f}")

    # ---------- 分类 ----------
    Xtr, Xva, Xte = prep(df, y_clf, itr, iva, ite)
    pred, info = torch_mlp.fit_predict(Xtr, y_clf[itr], Xva, y_clf[iva], Xte, task="clf")
    m = utils.classification_metrics(y_clf[ite], pred)
    rows.append({"task": "clf", "model": "MLP", **m})
    print(f"\n[clf] MLP     F1={m['F1']:.3f} ACC={m['ACC']:.3f} PRE={m['PRE']:.3f} REC={m['REC']:.3f}"
          f"  ({info['device_name']}, {info['epochs_run']} ep, {info['train_seconds']}s)")
    for nm, mdl in [("RandomForest", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=config.RANDOM_STATE, class_weight="balanced")),
                    ("LightGBM", lgb.LGBMClassifier(n_estimators=600, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced"))]:
        p = tree_on_split(df, y_clf, itr, iva, ite, mdl)
        mm = utils.classification_metrics(y_clf[ite], p)
        rows.append({"task": "clf", "model": nm, **mm})
        print(f"[clf] {nm:13s} F1={mm['F1']:.3f} ACC={mm['ACC']:.3f} PRE={mm['PRE']:.3f} REC={mm['REC']:.3f}")

    pd.DataFrame(rows).to_csv(config.DATA_PROC / "gpu_mlp_results.csv", index=False)
    print("\n[ok] saved gpu_mlp_results.csv")


if __name__ == "__main__":
    main()
