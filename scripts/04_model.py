"""Stage 04 - 预测建模与模型比较

设计：
  - 任务：回归(预测 popularity) + 二分类(高流行: popularity>=50) 对照。
  - 三层消融：audio / context(+genre) / artist(+artist)。
  - 模型：线性(逻辑) / 随机森林 / LightGBM。
  - 评价：5 折交叉验证（mean ± std），每折独立重拟合编码器 -> 防泄漏的稳健泛化估计。
      回归 MAE/RMSE/R²，分类 ACC/PRE/REC/F1。
  - 敏感性检验：最佳回归模型在剔除 popularity==0 后复评，比较 R²。

产出：data/processed/model_results.csv，figures/model_comparison_{reg,clf}.png

用法:  python scripts/04_model.py
"""
import sys
import pathlib
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, KFold, StratifiedKFold, train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src import config, utils, features

warnings.filterwarnings("ignore")  # TargetEncoder 内部 CV / 弃用等良性告警

HIT_THRESHOLD = 50  # D13: popularity>=50 视为高流行（约 Top 25%）
N_SPLITS = 5


def get_models(task):
    rs = config.RANDOM_STATE
    if task == "reg":
        return {
            "Linear": LinearRegression(),
            "RandomForest": RandomForestRegressor(
                n_estimators=200, n_jobs=-1, random_state=rs),
            "LightGBM": lgb.LGBMRegressor(
                n_estimators=400, random_state=rs, n_jobs=-1, verbose=-1),
        }
    return {
        "Logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=rs, class_weight="balanced"),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=400, random_state=rs, n_jobs=-1, verbose=-1,
            class_weight="balanced"),
    }


def evaluate(task, X, y):
    if task == "reg":
        scoring = {"MAE": "neg_mean_absolute_error",
                   "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
        neg = {"MAE", "RMSE"}
    else:
        scoring = {"ACC": "accuracy", "PRE": "precision",
                   "REC": "recall", "F1": "f1"}
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                             random_state=config.RANDOM_STATE)
        neg = set()

    rows = []
    for tier in features.TIERS:
        cols = features.feature_columns(tier)
        for name, model in get_models(task).items():
            res = cross_validate(
                Pipeline([("pre", features.build_preprocessor(tier)),
                          ("model", model)]),
                X[cols], y, cv=cv, scoring=scoring, n_jobs=1)
            row = {"task": task, "tier": tier, "model": name}
            for m in scoring:
                vals = res[f"test_{m}"]
                vals = -vals if m in neg else vals
                row[m] = vals.mean()
                row[f"{m}_std"] = vals.std()
            rows.append(row)
            print(f"  [{task}] {tier:8s} {name:12s} done")
    return pd.DataFrame(rows)


def fig_comparison(res, metric, title, fname, plt, sns):
    plot = res.copy()
    plot["tier"] = plot["tier"].map(features.TIER_LABELS)
    order = [features.TIER_LABELS[t] for t in features.TIERS]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot, x="tier", y=metric, hue="model", order=order, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("feature tier")
    fig.tight_layout()
    return utils.save_fig(fig, fname)


def sensitivity_excluding_zero(df):
    """D9：最佳回归模型(LightGBM, artist 层)在剔除 popularity==0 后复评。
    用 5 折 CV（与头条同口径），报告 mean，避免单次 hold-out 不可比。"""
    cols = features.feature_columns("artist")
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    scoring = {"R2": "r2", "MAE": "neg_mean_absolute_error",
               "RMSE": "neg_root_mean_squared_error"}
    out = {}
    for label, sub in [("full", df), ("excl_pop0", df[df[config.TARGET] > 0])]:
        pipe = Pipeline([("pre", features.build_preprocessor("artist")),
                         ("model", lgb.LGBMRegressor(
                             n_estimators=400, random_state=config.RANDOM_STATE,
                             n_jobs=-1, verbose=-1))])
        sc = cross_validate(pipe, sub[cols], sub[config.TARGET].values,
                            cv=cv, scoring=scoring, n_jobs=1)
        out[label] = {"R2": sc["test_R2"].mean(),
                      "MAE": -sc["test_MAE"].mean(),
                      "RMSE": -sc["test_RMSE"].mean()}
    return out


def main():
    utils.enable_utf8_stdout()
    plt, sns = utils.setup_plotting()

    df = pd.read_parquet(config.DATA_PROC / "spotify_features.parquet")
    y_reg = df[config.TARGET].values
    y_clf = (y_reg >= HIT_THRESHOLD).astype(int)
    print(f"rows={len(df)}  hit rate (popularity>={HIT_THRESHOLD}) = {y_clf.mean():.3f}\n")

    print("cross-validating regression models...")
    res_reg = evaluate("reg", df, y_reg)
    print("cross-validating classification models...")
    res_clf = evaluate("clf", df, y_clf)
    res = pd.concat([res_reg, res_clf], ignore_index=True)
    res.to_csv(config.DATA_PROC / "model_results.csv", index=False)

    show_reg = ["tier", "model", "MAE", "RMSE", "R2", "R2_std"]
    show_clf = ["tier", "model", "ACC", "PRE", "REC", "F1", "F1_std"]
    print("\n=== REGRESSION (5-fold CV mean) ===")
    print(res_reg[show_reg].round(3).to_string(index=False))
    print("\n=== CLASSIFICATION (5-fold CV mean) ===")
    print(res_clf[show_clf].round(3).to_string(index=False))

    fig_comparison(res_reg, "R2", "Regression: CV R2 by tier and model",
                   "model_comparison_reg.png", plt, sns)
    fig_comparison(res_clf, "F1", "Classification: CV F1 by tier and model",
                   "model_comparison_clf.png", plt, sns)

    sens = sensitivity_excluding_zero(df)
    print("\n=== sensitivity (LightGBM, artist tier) ===")
    for k, v in sens.items():
        print(f"  {k}: R2={v['R2']:.3f}  MAE={v['MAE']:.2f}  RMSE={v['RMSE']:.2f}")

    print("\n[ok] model_results.csv + comparison figures saved")


if __name__ == "__main__":
    main()
