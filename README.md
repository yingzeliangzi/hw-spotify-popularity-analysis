# Spotify 歌曲流行度预测 数据分析项目

> 结论：一首歌火不火，几乎不取决于它听起来怎么样（也就是音频特征），对已知艺人（artist），最相关是谁做的（artist 历史热度），对新艺人则是场景（genre）。

## 主要发现

1. 音频特征与流行度关联极弱：线性 R²=0.03、所有 |r|≤0.13、重要性 ≤0.015。听起来如何几乎不决定火不火。
2. genre + artist主导，但需要分场景，随机评估三层 R² 0.03→0.32→0.55。按艺人分组评估（新艺人冷启动）则 artist 退化、genre 主导。
3. popularity==0 是真实低热度（genre/市场驱动，集中于 jazz/古典/地区曲），非缺失噪声。
4. 多 genre 细节有用：保留一首歌属多个 genre的 multi-hot 比单一主 genre 提升 +0.05–0.06 R²（context 层），意味着更好的特征 > 更精的调参。
5. 模型基本接近天花板：调参仅 +0.01 R²，瓶颈在可得特征本身，而非模型/调参。

## 数据背景

- 数据集：[`maharshipandya/spotify-tracks-dataset on Hugging Face`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)，包含了Spotify Audio Features 历史快照，约 11.4 万行。
- 选题归属：本作业完成题目 1。题目 1 原指定数据集为 zaheenhamidani/ultimate-spotify-tracks-db，~~想稍微给自己提提难度（）~~，所以做了有据替换。改用同类 Spotify 快照 maharshipandya（字段对齐、114 个 genre 均衡采样、去重后 8.96 万曲），并按题目 4 开放式的更高标准补齐了数据来源说明、获取方案、数据说明文件与原始数据链接。
- 硬约束：Spotify 于 2024-11-27 对新应用关闭 Audio Features 接口、2026-02 移除新应用 popularity。所以原本考虑过注册 app 拉取这套特征+流行度不可行，因此只能用 2024-11 前的历史快照。

## 目录结构

```
spotify-analyze/
├── DATA_DICTIONARY.md                  # 数据说明文件：来源链接 + 字段字典
├── spotify_popularity_analysis.ipynb   # 汇总 Notebook
├── report/                             # 分析报告：分析报告.md + .html + .pdf
├── requirements.txt
├── src/                                # 复用模块
│   ├── config.py                       # 路径、列分组、常量
│   ├── utils.py                        # IO、绘图、评估指标
│   ├── features.py                     # 三层特征集 + 防泄漏管线
│   └── torch_mlp.py                    # 神经网络
├── scripts/                            # 各阶段可单独运行
│   ├── 00_get_data.py        # 获取/校验原始数据
│   ├── 01_preprocess.py      # 预处理
│   ├── 02_eda.py             # EDA
│   ├── 03_features.py        # 特征工程与重要性
│   ├── 04_model.py           # 建模（三层×三模型，5折CV）
│   ├── 05_experiments.py     # 划分比例 + 超参数搜索
│   ├── 06_torch_gpu.py       # 神经网络 vs 树模型
│   ├── 07_genre_detail.py    # genre 详细分类（multi-hot）实验
│   └── 91_reccobeats_demo.py # 附录：ReccoBeats 自采小样本演示
└── data/                               # 不随仓库分发
    ├── raw/  └── processed/{*.csv,*.parquet,figures/}
```

## 环境与运行

Python 3.12，GPU 神经网络对比用 ROCm PyTorch（实测 AMD RX 9070 XT，torch 2.9.1+rocm7.2.1），其余为 CPU。

```bash
# 1) 装依赖（torch 按硬件单独装，见 requirements.txt 注释）
py -3.12 -m pip install -r requirements.txt

# 2) 按阶段运行
py -3.12 scripts/01_preprocess.py     # 清洗 -> data/processed/spotify_clean.*
py -3.12 scripts/02_eda.py            # EDA 图 -> figures/
py -3.12 scripts/03_features.py       # 特征工程 + 重要性
py -3.12 scripts/04_model.py          # 建模（5 折 CV）-> model_results.csv
py -3.12 scripts/05_experiments.py    # 划分比例 + 调参 -> exp_*.csv
py -3.12 scripts/06_torch_gpu.py      # GPU 神经网络对比（需 ROCm/CUDA torch）
py -3.12 scripts/07_genre_detail.py   # genre 详细分类实验
py -3.12 scripts/91_reccobeats_demo.py# 附录：自采演示（需联网）

# 3) 复现汇总 Notebook
py -3.12 -m nbconvert --to notebook --execute --inplace spotify_popularity_analysis.ipynb
```

## 方法要点

- 防数据泄漏：标准化 / 类别编码全部封进 sklearn 管线，只在训练折 fit，高基数 genre/artist 用 TargetEncoder 交叉拟合。整数目标须 target_type="continuous"（否则被误判为多分类。
- 三层消融：audio / +genre / +artist，量化各层贡献。
- 评估：回归 MAE/RMSE/R²，分类 ACC/PRE/REC/F1，统一 5 折交叉验证。

## 合规

数据为社区上传、自声明许可，课堂非商业使用、不商用、不再分发原始数据（仅附获取脚本）。Spotify 条款不允许公开二次发布其 API 数据、禁止用于训练商业 ML 模型。本项目为教学/研究用途。
