"""Stage 07 - genre 详细分类的效果

去重时我们只保留了主 genre。本实验把丢弃的多 genre 归属找回来，
对比两种 genre 表示对预测的影响：
  primary  : 只用主 genre，单列均值目标编码（当前基线）
  multihot : 用一首歌归属的全部 genre，114 维 multi-hot（多标签 0/1）

在 context 层（无 artist，genre 为主信号）与 artist 层都测，模型 RF + LightGBM，5 折 CV。
multi-hot 是目标无关的（只是归属），无泄漏，可全局构造。

用法:  py -3.12 scripts/07_genre_detail.py
"""
import sys
import pathlib
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.model_selection import cross_validate, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src import config, utils, features

RS = config.RANDOM_STATE
LOW = ["key", "mode", "time_signature", "explicit"]


def build_multihot():
    """从原始数据构造 track_id × genre 的 multi-hot（114 列）。"""
    raw = pd.read_csv(config.RAW_CSV, usecols=["track_id", "track_genre"])
    mh = pd.crosstab(raw["track_id"], raw["track_genre"])
    mh = (mh > 0).astype("int8")
    mh.columns = [f"g_{c}" for c in mh.columns]
    return mh


def prep_primary(tier):
    return features.build_preprocessor(tier), features.feature_columns(tier)


def prep_multihot(tier, genre_cols):
    num = features.AUDIO_NUM + ["n_genres"]
    trans = [("num", StandardScaler(), num),
             ("low", OneHotEncoder(handle_unknown="ignore"), LOW),
             ("mh", "passthrough", genre_cols)]
    cols = num + LOW + genre_cols
    if tier == "artist":
        trans.append(("art", TargetEncoder(target_type="continuous", random_state=RS), ["artists"]))
        cols = cols + ["artists"]
    return ColumnTransformer(trans, remainder="drop"), cols


def models(task):
    if task == "reg":
        return {"RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RS),
                "LightGBM": lgb.LGBMRegressor(n_estimators=400, random_state=RS, n_jobs=-1, verbose=-1)}
    return {"RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RS, class_weight="balanced"),
            "LightGBM": lgb.LGBMClassifier(n_estimators=400, random_state=RS, n_jobs=-1, verbose=-1, class_weight="balanced")}


def main():
    utils.enable_utf8_stdout()
    df = pd.read_parquet(config.DATA_PROC / "spotify_features.parquet")
    mh = build_multihot()
    df = df.merge(mh, left_on="track_id", right_index=True, how="left")
    genre_cols = [c for c in df.columns if c.startswith("g_")]
    df[genre_cols] = df[genre_cols].fillna(0).astype("int8")
    print(f"loaded {df.shape}; multi-hot genre cols: {len(genre_cols)}")

    specs = {
        "reg": (df[config.TARGET].values.astype(float),
                KFold(5, shuffle=True, random_state=RS), "r2", "R2"),
        "clf": ((df[config.TARGET].values >= 50).astype(int),
                StratifiedKFold(5, shuffle=True, random_state=RS), "f1", "F1"),
    }

    rows = []
    for task, (y, cv, scoring, label) in specs.items():
        for tier in ["context", "artist"]:
            configs = {"primary": prep_primary(tier),
                       "multihot": prep_multihot(tier, genre_cols)}
            for cfg, (pre, cols) in configs.items():
                for mname, model in models(task).items():
                    sc = cross_validate(Pipeline([("pre", pre), ("m", model)]),
                                        df[cols], y, cv=cv, scoring=scoring, n_jobs=1)
                    val = sc["test_score"].mean()
                    rows.append({"task": task, "tier": tier, "genre_repr": cfg,
                                 "model": mname, label: round(val, 4),
                                 f"{label}_std": round(sc["test_score"].std(), 4)})
                    print(f"  [{task}] {tier:8s} {cfg:8s} {mname:12s} {label}={val:.4f}")
    out = pd.DataFrame(rows)
    out.to_csv(config.DATA_PROC / "exp_genre_detail.csv", index=False)

    print("\n=== summary: primary vs multihot (delta = multihot - primary) ===")
    for task, label in [("reg", "R2"), ("clf", "F1")]:
        for tier in ["context", "artist"]:
            for mname in ["RandomForest", "LightGBM"]:
                sub = out[(out.task == task) & (out.tier == tier) & (out.model == mname)]
                p = sub[sub.genre_repr == "primary"][label].values[0]
                m = sub[sub.genre_repr == "multihot"][label].values[0]
                print(f"  {task} {tier:8s} {mname:12s} primary={p:.4f} multihot={m:.4f} delta={m-p:+.4f}")
    print("\n[ok] saved exp_genre_detail.csv")


if __name__ == "__main__":
    main()
