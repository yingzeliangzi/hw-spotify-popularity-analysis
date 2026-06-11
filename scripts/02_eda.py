"""Stage 02 - 探索性数据分析 EDA

产出（打印 + 存图到 data/processed/figures/）：
  1. 描述统计                          -> eda_describe.csv
  2. 目标分布（popularity，含 0 值尖峰）-> popularity_distribution.png
  3. 单变量 直方图：音频特征分布网格     -> feature_distributions.png
  4. 单变量 箱线图：音频特征离群点       -> audio_boxplots.png
  5. 变量关系：与 popularity 的相关性   -> popularity_correlation.png
  6. 相关矩阵热力图                     -> correlation_heatmap.png
  7. 变量关系 散点图：音频 vs popularity -> feature_scatter.png
  8. 分组比较：genre / explicit         -> genre_popularity.png
  9. 0 值诊断                           -> pop_zero_diagnosis.png

用法:  python scripts/02_eda.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src import config, utils

NUM_FEATURES = config.AUDIO_UNIT + config.AUDIO_CONT + ["n_genres"]


def load_clean():
    return pd.read_parquet(config.CLEAN_PARQUET)


def describe_stats(df):
    desc = df[[config.TARGET] + NUM_FEATURES].describe().T
    desc.to_csv(config.DATA_PROC / "eda_describe.csv")
    print("=== describe (target + numeric features) ===")
    print(desc.round(3).to_string())
    return desc


def fig_target_distribution(df, plt, sns):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[config.TARGET], bins=50, ax=axes[0], color="#1DB954")
    axes[0].set_title("Popularity distribution (with zero spike)")
    axes[0].set_xlabel("popularity")
    sns.histplot(df.loc[df[config.TARGET] > 0, config.TARGET], bins=50,
                 ax=axes[1], color="#1DB954")
    axes[1].set_title("Popularity distribution (popularity > 0)")
    axes[1].set_xlabel("popularity")
    fig.tight_layout()
    return utils.save_fig(fig, "popularity_distribution.png")


def fig_feature_distributions(df, plt, sns):
    cols = config.AUDIO_UNIT + config.AUDIO_CONT
    n = len(cols)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    axes = axes.flatten()
    for i, c in enumerate(cols):
        sns.histplot(df[c], bins=40, ax=axes[i], color="#3b7dd8")
        axes[i].set_title(c)
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Audio feature distributions", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return utils.save_fig(fig, "feature_distributions.png")


def corr_analysis(df, plt, sns):
    # Pearson + Spearman 与 popularity 的相关
    pear = df[NUM_FEATURES + [config.TARGET]].corr(method="pearson")[config.TARGET].drop(config.TARGET)
    spear = df[NUM_FEATURES + [config.TARGET]].corr(method="spearman")[config.TARGET].drop(config.TARGET)
    corr_tbl = pd.DataFrame({"pearson": pear, "spearman": spear}).sort_values("pearson")
    print("\n=== correlation with popularity ===")
    print(corr_tbl.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    order = corr_tbl["pearson"].sort_values()
    colors = ["#d8553b" if v < 0 else "#1DB954" for v in order.values]
    ax.barh(order.index, order.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Pearson correlation of features with popularity")
    ax.set_xlabel("correlation")
    fig.tight_layout()
    p1 = utils.save_fig(fig, "popularity_correlation.png")

    # 热力图：特征间相关矩阵
    heat_cols = config.AUDIO_UNIT + config.AUDIO_CONT + [config.TARGET]
    cm = df[heat_cols].corr()
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, cbar_kws={"shrink": .8}, ax=ax2)
    ax2.set_title("Feature correlation heatmap")
    fig2.tight_layout()
    p2 = utils.save_fig(fig2, "correlation_heatmap.png")
    return corr_tbl, p1, p2


def group_analysis(df, plt, sns):
    # genre 平均流行度 top/bottom 10
    g = df.groupby("genre")[config.TARGET].agg(["mean", "count"]).sort_values("mean")
    top = g.tail(10)
    bot = g.head(10)
    print("\n=== genre mean popularity: TOP 10 ===")
    print(top.round(2).to_string())
    print("\n=== genre mean popularity: BOTTOM 10 ===")
    print(bot.round(2).to_string())

    # explicit 效应
    ex = df.groupby("explicit")[config.TARGET].agg(["mean", "count"])
    print("\n=== popularity by explicit ===")
    print(ex.round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sub = pd.concat([bot, top])
    colors = ["#d8553b"] * len(bot) + ["#1DB954"] * len(top)
    axes[0].barh(sub.index, sub["mean"], color=colors)
    axes[0].set_title("Mean popularity by genre (bottom 10 / top 10)")
    axes[0].set_xlabel("mean popularity")
    sns.boxplot(data=df, x="explicit", y=config.TARGET, hue="explicit",
                legend=False, palette=["#3b7dd8", "#d8553b"], ax=axes[1])
    axes[1].set_title("Popularity by explicit flag")
    fig.tight_layout()
    p = utils.save_fig(fig, "genre_popularity.png")
    return g, ex, p


def pop_zero_diagnosis(df, plt, sns):
    """对比 popularity==0 与 >0 两组的特征是否系统性不同。"""
    grp = df.assign(group=np.where(df["pop_is_zero"] == 1, "pop==0", "pop>0"))
    cols = config.AUDIO_UNIT + config.AUDIO_CONT
    means = grp.groupby("group")[cols].mean().T
    means["abs_diff"] = (means["pop==0"] - means["pop>0"]).abs()
    # 标准化差异（用整体标准差），便于跨量纲比较
    stds = df[cols].std()
    means["std_diff"] = ((grp[grp.group == "pop==0"][cols].mean()
                          - grp[grp.group == "pop>0"][cols].mean()) / stds)
    means = means.sort_values("std_diff")
    print("\n=== pop==0 vs pop>0 : feature means (std-diff sorted) ===")
    print(means.round(3).to_string())

    # 0 值占比最高的 genre
    z_by_genre = df.groupby("genre")["pop_is_zero"].mean().sort_values(ascending=False)
    print("\n=== genres with highest share of popularity==0 (top 12) ===")
    print((z_by_genre.head(12) * 100).round(1).astype(str).add(" %").to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    order = means["std_diff"].sort_values()
    colors = ["#d8553b" if v < 0 else "#1DB954" for v in order.values]
    ax.barh(order.index, order.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Standardized feature diff: (pop==0) minus (pop>0)")
    ax.set_xlabel("difference in standard deviations")
    fig.tight_layout()
    p = utils.save_fig(fig, "pop_zero_diagnosis.png")
    return means, z_by_genre, p


def fig_audio_boxplots(df, plt, sns):
    """单变量·箱线图：[0,1] 量纲音频特征的分布与离群点（一张图可比）。"""
    cols = config.AUDIO_UNIT  # 同在 [0,1]，可同图比较
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=df[cols], orient="h", ax=ax, color="#3b7dd8", fliersize=1)
    ax.set_title("Audio feature boxplots (spread & outliers)")
    ax.set_xlabel("value (0-1 scaled features)")
    fig.tight_layout()
    return utils.save_fig(fig, "audio_boxplots.png")


def fig_feature_scatter(df, plt, sns):
    """变量关系·散点图：音频特征 vs popularity（采样 + 趋势线，直观展示弱关联）。"""
    pairs = ["loudness", "energy", "danceability", "instrumentalness"]
    s = df.sample(min(8000, len(df)), random_state=config.RANDOM_STATE)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, c in zip(axes.flatten(), pairs):
        ax.scatter(s[c], s[config.TARGET], s=6, alpha=0.18, color="#1DB954",
                   edgecolors="none")
        # 线性趋势线（视觉强化"几乎平"的关系）
        b, a = np.polyfit(s[c], s[config.TARGET], 1)
        xs = np.linspace(s[c].min(), s[c].max(), 50)
        ax.plot(xs, a + b * xs, color="#d8553b", lw=2)
        r = df[c].corr(df[config.TARGET])
        ax.set_title(f"{c} vs popularity  (r={r:.2f})")
        ax.set_xlabel(c)
        ax.set_ylabel("popularity")
    fig.suptitle("Audio features vs popularity: weak, near-flat relationships",
                 y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return utils.save_fig(fig, "feature_scatter.png")


def main():
    utils.enable_utf8_stdout()
    plt, sns = utils.setup_plotting()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    print(f"loaded clean: {df.shape}\n")

    describe_stats(df)
    fig_target_distribution(df, plt, sns)
    fig_feature_distributions(df, plt, sns)
    fig_audio_boxplots(df, plt, sns)
    corr_analysis(df, plt, sns)
    fig_feature_scatter(df, plt, sns)
    group_analysis(df, plt, sns)
    pop_zero_diagnosis(df, plt, sns)

    print("\n[ok] EDA figures saved to", config.FIGURES)


if __name__ == "__main__":
    main()
