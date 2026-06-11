"""Stage 01 - 数据预处理

用法:  python scripts/01_preprocess.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config, utils


def load_raw():
    df = pd.read_csv(config.RAW_CSV)
    # 丢掉导出时残留的整数索引列
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")],
                 errors="ignore")
    return df


def clean(df):
    report = {"rows_in": len(df)}

    # 1) 填补 3 个缺失文本单元格
    for c in ["artists", "album_name", "track_name"]:
        if c in df.columns:
            df[c] = df[c].fillna("unknown")

    # 诊断同一 track_id 的 popularity 是否一致
    pop_spread = df.groupby("track_id")["popularity"].nunique()
    report["tracks_with_varying_pop"] = int((pop_spread > 1).sum())

    # 2) 丢弃物理上不可能的记录
    bad = pd.Series(False, index=df.index)
    if "duration_ms" in df:    bad |= df["duration_ms"] <= 0
    if "tempo" in df:          bad |= df["tempo"] <= 0
    if "time_signature" in df: bad |= df["time_signature"] <= 0
    report["dropped_invalid"] = int(bad.sum())
    df = df[~bad].copy()

    # 3) 先算 n_genres，再按 track_id 去重为每曲一行
    df["n_genres"] = df.groupby("track_id")["track_genre"].transform("nunique")
    df = (df.sort_values("track_id")               # 主 genre 取确定性的首条
            .drop_duplicates("track_id", keep="first")
            .reset_index(drop=True))
    df = df.rename(columns={"track_genre": "genre"})
    report["rows_after_dedup"] = len(df)

    # 4) 保留 popularity==0，仅打标记供 EDA 诊断
    df["pop_is_zero"] = (df["popularity"] == 0).astype(int)
    report["pop_zero_count"] = int(df["pop_is_zero"].sum())

    # 5) 声明"本质类别"的列（紧凑存储，下游当类别处理）
    for c in ["key", "mode", "time_signature"]:
        if c in df.columns:
            df[c] = df[c].astype("int16")
    df["explicit"] = df["explicit"].astype(bool)

    report["rows_out"] = len(df)
    return df, report


def main():
    utils.enable_utf8_stdout()
    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    print("=== Stage 01: preprocess ===")

    raw = load_raw()
    print(f"raw: {raw.shape}")

    clean_df, rep = clean(raw)
    print("report:")
    for k, v in rep.items():
        print(f"  {k}: {v}")
    utils.overview(clean_df, "clean")

    clean_df.to_parquet(config.CLEAN_PARQUET, index=False)
    clean_df.to_csv(config.CLEAN_CSV, index=False)
    print(f"[ok] saved -> {config.CLEAN_PARQUET.name}, {config.CLEAN_CSV.name}")


if __name__ == "__main__":
    main()
