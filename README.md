# KuaiRand 短视频多目标长序列精排与推理加速实战

面向字节跳动推荐/商业化算法面试的 3 天工业级实战项目，结合 **短视频多目标精排建模（MTL + 时长去偏 + 曝光无偏评估）** 与 **大模型序列 Scaling + AI Infra 训推性能调优**。

---

## 目录结构

```text
recommend/
├── configs/
│   ├── pure.yaml                   # KuaiRand-Pure 快速验证配置
│   └── 1k.yaml                     # KuaiRand-1K 主力实验配置 (128G RAM + RTX 4080)
├── scripts/
│   ├── 00_smoke_test.py            # 无需真实数据，10秒验证全链路代码可运行
│   ├── 01_convert_to_parquet.py    # DuckDB CSV -> Parquet 极速转换与类型压缩
│   ├── 02_eda.py                   # DuckDB/Polars 业务深度 EDA，输出 Markdown 报告
│   ├── 03_preprocess_and_split.py  # 防穿越时间切分 + 滞后统计特征 + D2Q标签 + Memmap序列索引
│   ├── 04_train_lgbm_baseline.py   # Day 1 LightGBM 单目标基线 (验证零穿越)
│   └── 05_train_mtl_nn.py          # Day 1 PyTorch 多目标精排 (SharedBottom / MMoE + BF16)
└── src/
    ├── utils/common.py             # 配置、日志、随机种子、GPU 监控工具
    ├── data/dataset.py             # Parquet + Memmap 变长动作序列高吞吐 DataLoader
    ├── metrics/evaluator.py        # 工业级6维评测 (GAUC / LogLoss / PCOC / XAUC / NDCG@K / Slice分析)
    └── models/
        ├── layers.py               # 稀疏Embedding、DCNv2、MLP、序列编码器基类
        └── mtl_models.py           # SharedBottom / MMoE (预留 Day 2 DIN / PLE / HSTU 扩展位)
```

---

## 远程环境快速启动（128G 内存 + RTX 4080 16G）

### 1. 安装依赖
```bash
conda create -n recsys python=3.11 -y
conda activate recsys

# 安装支持 CUDA 12.x 的 PyTorch (RTX 4080 推荐 CUDA 12.4)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. 下载数据
从 [https://kuairand.com/](https://kuairand.com/) 下载 `KuaiRand-Pure`（用于快速联调）和 `KuaiRand-1K`（用于正式实验），解压至：
```text
data/KuaiRand-Pure/data/...
data/KuaiRand-1K/data/...
```

### 3. 本地/远程无数据自检（10 秒）
```bash
python scripts/00_smoke_test.py
```

### 4. 第一阶段（Day 1）全链路运行命令
先用 `pure.yaml` 跑通确认无误（约 2~5 分钟），再切换为 `1k.yaml` 跑主力实验：

```bash
# Step 1: DuckDB CSV -> Parquet (压缩体积、提速 10x+)
python scripts/01_convert_to_parquet.py --config configs/1k.yaml

# Step 2: 深度业务 EDA (生成 reports/1k/eda_report.md，务必细读每一项数字！)
python scripts/02_eda.py --config configs/1k.yaml

# Step 3: 零穿越切分 + 滞后统计特征 + 词表/分桶 + D2Q 时长分位数 + Memmap 序列构建
python scripts/03_preprocess_and_split.py --config configs/1k.yaml

# Step 4: Day 1 树模型单目标 Sanity Baseline (验证零穿越 & 建立基准 GAUC)
python scripts/04_train_lgbm_baseline.py --config configs/1k.yaml

# Step 5: Day 1 神经网络多目标基线对比 (SharedBottom vs MMoE)
python scripts/05_train_mtl_nn.py --config configs/1k.yaml --model shared_bottom
python scripts/05_train_mtl_nn.py --config configs/1k.yaml --model mmoe
```

---

## 第一阶段（Day 1）交付物检查清单
跑完上述 5 步后，你将在 `reports/1k/` 中得到：
1. `eda_report.md`：记住核心业务数字（正样本率、时长偏差、`tab` 分布、`is_rand=0` vs `1` 曝光偏差、用户序列分位数）。
2. `lgbm_baseline_metrics.json`：树模型在 Standard Test（有偏）和 Random Test（无偏）上的双分布 GAUC。
3. `nn_shared_bottom_*_metrics.json` 与 `nn_mmoe_*_metrics.json`：多目标精排基线结果。

---

## 第二阶段（Day 2）核心升级与一键消融

针对 Day 1 在 `KuaiRand-1K` 暴露的真实业务痛点（77.1% 冷启率、One-Epoch Overfitting、8% 零时长图文卡片、多目标跷跷板、曝光偏差），Day 2 新增：
* **序列建模升级**（`src/models/sequence_encoders.py`）：`mean_pool` → `din`（Target Attention）→ `hstu`（Causal Transformer + Target Cross-Attention，内置 Day 3 KV-Cache 共享解耦接口）；
* **多目标解耦升级**（`src/models/mtl_models.py`）：`shared_bottom` / `mmoe` → `ple`（多层 CGC 任务独有/共享 Expert 解耦）；
* **抗冷启与去偏增强**（`src/data/dataset.py` & `scripts/05_train_mtl_nn.py`）：`video_id_dropout`、Sparse/Dense 分离优化器、Epoch 内高频验证（`eval_every_fraction=0.25`）、`duration<=0` 掩码隔离、`d2q_quantile` 时长去偏、IPS / PopDrop 曝光去偏；
* **自动消融汇总**（`scripts/06_summarize_experiments.py`）：一键生成 `reports/1k/ablation_summary.md`。

```bash
# 分组或全量运行 Day 2 消融实验 (支持: mtl_d2q / seq / scaling / debias / all)
bash scripts/run_day2_ablations.sh mtl_d2q configs/1k.yaml
bash scripts/run_day2_ablations.sh seq     configs/1k.yaml
bash scripts/run_day2_ablations.sh scaling configs/1k.yaml
bash scripts/run_day2_ablations.sh debias  configs/1k.yaml

# 汇总全部实验指标为 Markdown 总表
python scripts/06_summarize_experiments.py --config configs/1k.yaml
```
