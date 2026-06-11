"""附录 - ReccoBeats 自采小样本演示

演示"数据采集"环节，并交叉校验：
  1. 从本地数据集抽样 N 首 track_id
  2. GET /v1/track?ids=<spotify_ids>      -> 映射 Spotify id -> ReccoBeats id（批量）
  3. GET /v1/track/<rb_id>/audio-features -> 实拉音频特征
  4. 与本地 spotify_clean 对齐，比较一致性（验证数据集完整性）
  5. 检查 popularity 是否可得（音频特征可自采，popularity 不可得）

用法:  py -3.12 scripts/91_reccobeats_demo.py
"""
import sys
import pathlib
import time
import re

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
import requests

from src import config, utils

BASE = "https://api.reccobeats.com/v1"
N = 30
FEATS = ["acousticness", "danceability", "energy", "instrumentalness", "key",
         "liveness", "loudness", "mode", "speechiness", "tempo", "valence"]


def spotify_id_from_href(href):
    m = re.search(r"/track/([A-Za-z0-9]+)", href or "")
    return m.group(1) if m else None


def lookup_ids(spotify_ids):
    """Spotify id -> ReccoBeats id（批量，每次最多 40）。"""
    out = {}
    for i in range(0, len(spotify_ids), 40):
        chunk = spotify_ids[i:i + 40]
        try:
            r = requests.get(f"{BASE}/track", params={"ids": ",".join(chunk)}, timeout=30)
            if r.status_code == 200:
                for item in r.json().get("content", []):
                    sid = spotify_id_from_href(item.get("href"))
                    if sid:
                        out[sid] = item.get("id")
        except requests.RequestException as e:
            print("  lookup error:", e)
        time.sleep(0.3)
    return out


def fetch_features(rb_id):
    try:
        r = requests.get(f"{BASE}/track/{rb_id}/audio-features", timeout=30)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def main():
    utils.enable_utf8_stdout()
    df = pd.read_parquet(config.CLEAN_PARQUET)
    sample = df.sample(N, random_state=config.RANDOM_STATE)
    sids = sample["track_id"].tolist()

    print(f"[1] sampling {N} tracks; calling ReccoBeats...")
    id_map = lookup_ids(sids)
    print(f"[2] mapped {len(id_map)}/{N} spotify ids -> reccobeats ids")

    rows = []
    for sid in sids:
        rb = id_map.get(sid)
        if not rb:
            continue
        f = fetch_features(rb)
        if f:
            f["track_id"] = sid
            rows.append(f)
        time.sleep(0.3)
    api = pd.DataFrame(rows).set_index("track_id")
    print(f"[3] fetched audio-features for {len(api)} tracks")

    local = sample.set_index("track_id")
    common = [c for c in FEATS if c in local.columns and c in api.columns]
    comp = []
    for c in common:
        a = api[c].astype(float)
        b = local.loc[api.index, c].astype(float)
        comp.append({"feature": c, "mean_abs_diff": round((a - b).abs().mean(), 5),
                     "corr": round(a.corr(b), 4)})
    print("\n=== ReccoBeats vs local dataset (same tracks) ===")
    print(pd.DataFrame(comp).to_string(index=False))

    print("\n=== popularity availability ===")
    print("ReccoBeats audio-features fields:", sorted(api.columns.tolist()))
    print("-> popularity available via ReccoBeats?", "popularity" in api.columns)

    api.join(local[common], rsuffix="_local").to_csv(config.DATA_PROC / "reccobeats_demo.csv")
    print("\n[ok] saved reccobeats_demo.csv")


if __name__ == "__main__":
    main()
