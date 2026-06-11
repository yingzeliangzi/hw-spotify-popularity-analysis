"""Stage 08 - 艺人组级泄漏诊断与修正

随机 KFold 让同一艺人的歌跨 train/test，artist 目标编码会"背诵"艺人均值热度 → R² 虚高。
本脚本用 GroupKFold（按 artists 分组）重评，给出两套数字：
  random  : 已知艺人的新歌（乐观，含记忆红利）
  grouped : 新艺人冷启动（泛化）

用法:  py -3.12 scripts/08_group_leakage.py
"""
import sys
import pathlib
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import (cross_validate, KFold, GroupKFold,
                                     StratifiedKFold, StratifiedGroupKFold)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src import config, utils, features

RS = config.RANDOM_STATE


def models(task):
    if task == "reg":
        return {"RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RS),
                "LightGBM": lgb.LGBMRegressor(n_estimators=400, random_state=RS, n_jobs=-1, verbose=-1)}
    return {"RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RS, class_weight="balanced"),
            "LightGBM": lgb.LGBMClassifier(n_estimators=400, random_state=RS, n_jobs=-1, verbose=-1, class_weight="balanced")}


def main():
    utils.enable_utf8_stdout()
    df = features.add_safe_features(pd.read_parquet(config.CLEAN_PARQUET))
    groups = df["artists"].values
    # 量化同艺人内 popularity 几乎恒定，这里是泄漏的根源
    within = df.groupby("artists")[config.TARGET].std().dropna()
    print(f"rows={len(df)}  unique artists={df['artists'].nunique()}")
    print(f"median within-artist popularity std = {within.median():.2f}  (vs global std = {df[config.TARGET].std():.2f})")

    rows = []
    for task, label, scoring in [("reg", "R2", "r2"), ("clf", "F1", "f1")]:
        y = df[config.TARGET].values if task == "reg" else (df[config.TARGET].values >= 50).astype(int)
        for tier in ["context", "artist"]:
            cols = features.feature_columns(tier)
            for proto in ["random", "grouped"]:
                if task == "reg":
                    cv = KFold(5, shuffle=True, random_state=RS) if proto == "random" else GroupKFold(5)
                else:
                    cv = (StratifiedKFold(5, shuffle=True, random_state=RS) if proto == "random"
                          else StratifiedGroupKFold(5, shuffle=True, random_state=RS))
                g = None if proto == "random" else groups
                for mname, model in models(task).items():
                    sc = cross_validate(
                        Pipeline([("pre", features.build_preprocessor(tier)), ("m", model)]),
                        df[cols], y, cv=cv, groups=g, scoring=scoring, n_jobs=1)
                    rows.append({"task": task, "tier": tier, "model": mname, "protocol": proto,
                                 label: round(sc["test_score"].mean(), 4),
                                 f"{label}_std": round(sc["test_score"].std(), 4)})
                    print(f"  [{task}] {tier:8s} {mname:12s} {proto:8s} {label}={sc['test_score'].mean():.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(config.DATA_PROC / "exp_group_leakage.csv", index=False)
    print("\n=== warm(random, 已知艺人) vs cold(grouped, 新艺人) ===")
    for task, label in [("reg", "R2"), ("clf", "F1")]:
        for tier in ["context", "artist"]:
            for m in ["RandomForest", "LightGBM"]:
                sub = out[(out.task == task) & (out.tier == tier) & (out.model == m)]
                r = sub[sub.protocol == "random"][label].values[0]
                gg = sub[sub.protocol == "grouped"][label].values[0]
                print(f"  {task} {tier:8s} {m:12s} random={r:.3f} grouped={gg:.3f} drop={r-gg:+.3f}")
    print("\n[ok] saved exp_group_leakage.csv")


if __name__ == "__main__":
    main()
