"""复用工具：stdout 编码保护、绘图风格、结构体检、评估指标"""
import sys
from pathlib import Path
import pandas as pd


def enable_utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def setup_plotting():
    import matplotlib
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
    matplotlib.rcParams["figure.dpi"] = 110
    matplotlib.rcParams["savefig.dpi"] = 130
    matplotlib.rcParams["axes.titleweight"] = "bold"
    return plt, sns


def save_fig(fig, name, figures_dir=None):
    from src import config
    d = Path(figures_dir) if figures_dir else config.FIGURES
    d.mkdir(parents=True, exist_ok=True)
    path = d / name
    fig.savefig(path, bbox_inches="tight")
    return path


def overview(df, name="df"):
    print(f"[{name}] shape: {df.shape}")
    print(f"[{name}] dtypes:\n{df.dtypes.to_string()}")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    print(f"[{name}] missing: " + ("none" if miss.empty else "\n" + miss.to_string()))


# ---------- 评估指标 ----------
def regression_metrics(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(rmse),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_pred):
    from sklearn.metrics import (accuracy_score, precision_score,
                                 recall_score, f1_score)
    return {
        "ACC": float(accuracy_score(y_true, y_pred)),
        "PRE": float(precision_score(y_true, y_pred, zero_division=0)),
        "REC": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
