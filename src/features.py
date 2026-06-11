"""特征工程与防泄漏管线构建

三层消融：声音 vs 场景 vs 明星
  audio   : 仅音频特征（创作端真正可控的"声音"旋钮）
  context : audio + genre（场景）+ explicit + n_genres
  artist  : context + artists（明星名气先验）

防泄漏：
  - 目标无关的确定性变换（log duration）全局做，不泄漏。
  - 目标相关的编码（genre/artist 目标编码、标准化）封进 sklearn 管线，
    只在训练折 fit，TargetEncoder 交叉拟合从根上堵死泄漏。
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder

from src import config

TIERS = ["audio", "context", "artist"]
TIER_LABELS = {
    "audio": "Audio only",
    "context": "+ Genre/context",
    "artist": "+ Artist (full)",
}

# ---- 列分组 ----
AUDIO_NUM = config.AUDIO_UNIT + ["loudness", "tempo", "duration_log"]
AUDIO_CAT = ["key", "mode", "time_signature"]
CONTEXT_NUM = ["n_genres"]
CONTEXT_LOW = ["explicit"]
GENRE = ["genre"]
ARTIST = ["artists"]


def add_safe_features(df):
    """目标无关的确定性变换"""
    df = df.copy()
    df["duration_log"] = np.log1p(df["duration_ms"])
    return df


def _groups(tier):
    """返回某层的 (数值列, 低基数类别列, 高基数类别列)"""
    num, low, high = list(AUDIO_NUM), list(AUDIO_CAT), []
    if tier in ("context", "artist"):
        num += CONTEXT_NUM
        low += CONTEXT_LOW
        high += GENRE
    if tier == "artist":
        high += ARTIST
    return num, low, high


def feature_columns(tier):
    """返回某层所需的原始列（供建模时取 X）"""
    num, low, high = _groups(tier)
    return num + low + high


def build_preprocessor(tier):
    """构建 ColumnTransformer：
      数值 -> StandardScaler，低基数 -> OneHot，高基数(genre[,artist]) -> TargetEncoder。
    所有用到目标的步骤在 fit 时只见训练折。
    """
    num, low, high = _groups(tier)
    transformers = [
        ("num", StandardScaler(), num),
        ("low", OneHotEncoder(handle_unknown="ignore"), low),
    ]
    if high:
        # target_type="continuous"：popularity 是整数 0-100，若用 "auto" 会被误判为 101 类多分类 -> 每个高基数特征输出 101 列。强制 continuous ->
        # 单列均值编码回归=平均 popularity，二分类=命中率），符合基线热度的设计意图。
        transformers.append(
            ("high", TargetEncoder(target_type="continuous",
                                   random_state=config.RANDOM_STATE), high))
    return ColumnTransformer(transformers, remainder="drop")
