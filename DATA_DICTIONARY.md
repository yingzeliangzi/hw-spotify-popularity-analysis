# 数据说明文件

## 1. 数据来源

| 项 | 内容 |
|---|---|
| 数据集 | Spotify Tracks Dataset |
| 来源平台 | Hugging Face Datasets |
| 作者 / 标识 | maharshipandya/spotify-tracks-dataset |
| 可点击链接 | https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset |
| 获取方式 | datasets.load_dataset("maharshipandya/spotify-tracks-dataset")或见 scripts/00_get_data.py |
| 数据性质 | Spotify Audio Features API 历史快照（接口已于 2024-11-27 对新应用关闭、2026-02 移除新应用 popularity，故只能用快照 |
| 时效性 | 2024-11 之前的一次性快照，不可增量更新 |
| 许可 / 合规 | 社区自声明许可，课堂非商业使用，注明来源、不商用、不再分发原始数据 |

### 选题归属说明
本作业完成的是 题目 1：Spotify 音乐流行度分析与预测。题目 1 原指定数据集为 zaheenhamidani/ultimate-spotify-tracks-db，本项目对其做了有据替换，改用同类的 Spotify 快照 maharshipandya/spotify-tracks-dataset，理由：

1. 两者均为 Spotify 同款 Audio Features 快照，字段对齐（音频特征 + popularity 目标 + genre + artists），分析方法与结论对题目 1 完全适用。
2. maharshipandya 为 114 个 genre 的均衡采样、字段干净、零门槛，而且还无需 Kaggle token。
3. 去重后 89,578 首曲目的规模更利于稳健的交叉验证与高基数 artists 目标编码。
4. <del>想稍微给自己提提难度（）</del>

同时，本项目按题目 4 补齐了：数据来源说明、数据获取方案、数据说明文件、原始数据链接。

## 2. 数据规模

| 阶段 | 形状 | 说明 |
|---|---|---|
| 原始（raw） | 114,000 行 × 21 列 | 含导出索引列 Unnamed: 0（已删） |
| 清洗后（clean） | 89,578 行 × 22 列 | 删 164 行物理无效记录，按 track_id 去重为每曲一行，新增 2 派生列 |

## 3. 字段字典（清洗后数据集 spotify_clean.parquet）

角色：目标 / 音频特征 / 元数据 / 标识 / 派生

| 列名 | 类型 | 角色 | 含义 | 取值范围 / 示例 |
|---|---|---|---|---|
| track_id | str | 标识 | Spotify 曲目唯一 ID（去重键） | 89,578 个唯一值，e.g. 0000vdREvCVMxbQTkS888c |
| artists | str | 元数据(高基数) | 表演艺人名（可含多位，分号/逗号分隔）→ artist 层目标编码输入 | 31,387 个唯一值 |
| album_name | str | 元数据 | 专辑名（不进入模型） | 46,529 个唯一值 |
| track_name | str | 元数据 | 曲名（不进入模型） | 73,466 个唯一值 |
| popularity | int64 | 目标变量 | Spotify 流行度（近期加权热度分，非累计播放量） | [0, 100]，均值 33.2、中位 33、std 20.6 |
| duration_ms | int64 | 音频/元数据 | 时长（毫秒）→ 派生 duration_log 压缩长尾 | [15,833, 5,237,295]，均值 ≈229k（≈3.8 分钟） |
| explicit | bool | 元数据(低基数) | 是否含敏感歌词 | {False, True} |
| danceability | float64 | 音频 | 适合舞动程度 | [0.051, 0.985]，均值 0.563 |
| energy | float64 | 音频 | 能量/强度感 | [2.0e-5, 1.0]，均值 0.635 |
| key | int16 | 音频(类别) | 调性（Pitch class，数值无大小义）→ OneHot | {0,1,…,11}（12 类） |
| loudness | float64 | 音频 | 整体响度（分贝） | [-46.6, 4.53] dB，均值 −8.47 |
| mode | int16 | 音频(类别) | 调式（1=大调，0=小调）→ OneHot | {0, 1} |
| speechiness | float64 | 音频 | 人声/口语占比 | [0.022, 0.965]，均值 0.088（高度右偏） |
| acousticness | float64 | 音频 | 原声/不插电程度 | [0, 0.996]，均值 0.328 |
| instrumentalness | float64 | 音频 | 纯器乐（无人声）程度 | [0, 1]，均值 0.173（中位 0，高度右偏） |
| liveness | float64 | 音频 | 现场/观众感 | [0.009, 1.0]，均值 0.217 |
| valence | float64 | 音频 | 情绪正向度（愉悦↔消极） | [0, 0.995]，均值 0.470 |
| tempo | float64 | 音频 | 速度（BPM） | [30.2, 243]，均值 122 |
| time_signature | int16 | 音频(类别) | 拍号（每小节拍数）→ OneHot | {1, 3, 4, 5} |
| genre | str | 类别(高基数) | 主 genre（去重保留首条）→ context 层目标编码输入（原列名 track_genre） | 114 个唯一值 |
| n_genres | int64 | 派生特征 | 该曲在原始数据中归属的 genre 数（去重前统计） | {1,…,9}，均值 1.27 |
| pop_is_zero | int32 | 派生标记 | popularity == 0 标记（供 EDA 诊断，D9） | {0, 1}，1 占比 10.5% |

### 建模期派生列
| 列名 | 来源 | 说明 |
|---|---|---|
| duration_log | log1p(duration_ms) | 目标无关的安全变换，压缩 87 分钟长尾（src/features.py） |
| genre/artists 目标编码 | TargetEncoder(target_type="continuous") | 仅在训练折 fit，交叉拟合防泄漏 |

## 4. 与分析目标的关系

-  popularity：被预测对象，二分类阈值 ≥50（约 Top 25%）。
-  音频特征：创作端可控杠杆，但实证关联极弱（线性 R²≈0.03）。
-  genre / artists：流行度的真实主驱动 / 强混杂，artists 须用按艺人分组的评估（GroupKFold）防止记忆已知艺人高估。

