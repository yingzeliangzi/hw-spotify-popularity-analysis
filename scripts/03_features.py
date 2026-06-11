"""Stage 03 - 特征工程与特征选择

产出：
  - data/processed/spotify_features.parquet   （加了 duration_log 的特征集）
  - 互信息（原始数值特征 vs popularity，无泄漏）
  - Model B 排列重要性（permutation importance，含 genre/artist 目标编码）
  - figures/feature_importance.png

用法:  python scripts/03_features.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression

from src import config, utils, features


def main():
    utils.enable_utf8_stdout()
    plt, sns = utils.setup_plotting()

    df = pd.read_parquet(config.CLEAN_PARQUET)
    df = features.add_safe_features(df)
    feat_path = config.DATA_PROC / "spotify_features.parquet"
    df.to_parquet(feat_path, index=False)
    print(f"features saved: {df.shape} -> {feat_path.name}")

    y = df[config.TARGET].values

    # 1) 互信息：原始数值特征 vs popularity（不涉及目标编码，无泄漏）
    num_cols = config.AUDIO_UNIT + ["loudness", "tempo", "duration_log", "n_genres"]
    # n_genres 是小整数计数，按离散处理以免连续 kNN 估计 MI 有偏
    disc = [num_cols.index("n_genres")] if "n_genres" in num_cols else False
    mi = mutual_info_regression(df[num_cols], y, discrete_features=disc,
                                random_state=config.RANDOM_STATE)
    mi_s = pd.Series(mi, index=num_cols).sort_values(ascending=False)
    print("\n=== mutual information (raw numeric vs popularity) ===")
    print(mi_s.round(4).to_string())

    # 2) 全特征(artist 层)管线（含 genre/artist 目标编码），看排列重要性 + 早期 R2
    colsB = features.feature_columns("artist")
    X = df[colsB]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE)
    pipe = Pipeline([
        ("pre", features.build_preprocessor("artist")),
        ("rf", RandomForestRegressor(n_estimators=150, n_jobs=-1,
                                     random_state=config.RANDOM_STATE)),
    ])
    pipe.fit(Xtr, ytr)
    print(f"\n[Model B / RF preview] train R2={pipe.score(Xtr, ytr):.3f}  "
          f"test R2={pipe.score(Xte, yte):.3f}")

    rng = np.random.RandomState(config.RANDOM_STATE)
    idx = rng.choice(len(Xte), size=min(5000, len(Xte)), replace=False)
    pi = permutation_importance(
        pipe, Xte.iloc[idx], yte[idx], n_repeats=5,
        random_state=config.RANDOM_STATE, n_jobs=-1)
    pi_s = pd.Series(pi.importances_mean, index=colsB).sort_values(ascending=False)
    print("\n=== permutation importance (Model B, drop in R2) ===")
    print(pi_s.round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    order = pi_s.sort_values()
    colors = ["#d8553b" if v < 0 else "#1DB954" for v in order.values]
    ax.barh(order.index, order.values, color=colors)
    ax.set_title("Permutation importance (Model B / RF)")
    ax.set_xlabel("mean drop in R2 when shuffled")
    fig.tight_layout()
    utils.save_fig(fig, "feature_importance.png")
    print("\n[ok] feature_importance.png saved")


if __name__ == "__main__":
    main()
