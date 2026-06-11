"""Stage 00 - 获取/校验原始数据

用法:  python scripts/00_get_data.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import config, utils


def main():
    utils.enable_utf8_stdout()
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    if config.RAW_CSV.exists():
        import pandas as pd
        head = pd.read_csv(config.RAW_CSV, nrows=5)
        size_mb = config.RAW_CSV.stat().st_size / 1e6
        print(f"[ok] raw already present: {config.RAW_CSV.name} ({size_mb:.1f} MB)")
        print("columns:", list(head.columns))
        return

    print(f"[..] raw not found; downloading from HuggingFace: {config.HF_DATASET}")
    from datasets import load_dataset
    df = load_dataset(config.HF_DATASET, split="train").to_pandas()
    df.to_csv(config.RAW_CSV, index=False)
    print(f"[ok] saved {len(df):,} rows -> {config.RAW_CSV}")


if __name__ == "__main__":
    main()
