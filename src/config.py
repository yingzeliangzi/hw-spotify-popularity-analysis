from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = DATA_PROC / "figures"

RAW_CSV = DATA_RAW / "spotify_114k.csv"
CLEAN_CSV = DATA_PROC / "spotify_clean.csv"
CLEAN_PARQUET = DATA_PROC / "spotify_clean.parquet"

# 重新下载用（datasets 库），仅当本地 raw 不存在
HF_DATASET = "maharshipandya/spotify-tracks-dataset"

# ---------- 列分组 ----------
TARGET = "popularity"

# 取值在 [0,1] 的音频特征
AUDIO_UNIT = ["danceability", "energy", "speechiness", "acousticness",
              "instrumentalness", "liveness", "valence"]
# 其它连续音频特征（不同量纲，需标准化）
AUDIO_CONT = ["loudness", "tempo", "duration_ms"]
# 本质是类别的"音频描述"（存为数字，但数值无大小含义）
AUDIO_CAT = ["key", "mode", "time_signature"]

AUDIO_FEATURES = AUDIO_UNIT + AUDIO_CONT + AUDIO_CAT

# 基础元数据（Model A "可控杠杆模型"允许使用）
META_BASIC = ["explicit", "genre", "n_genres"]

# 标识列（不进入模型）
ID_COLS = ["track_id", "artists", "album_name", "track_name"]

# 复现用随机种子
RANDOM_STATE = 42
