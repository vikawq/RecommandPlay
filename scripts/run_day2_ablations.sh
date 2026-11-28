#!/usr/bin/env bash
# ==============================================================================
# Day 2 核心算法消融一键运行脚本 (KuaiRand-1K on RTX 4080 16G)
#
# 用法:
#   bash scripts/run_day2_ablations.sh all        # 跑完整 Day 2 消融 (~45~60分钟)
#   bash scripts/run_day2_ablations.sh seq        # 只跑 序列架构对比 (MeanPool -> DIN -> HSTU)
#   bash scripts/run_day2_ablations.sh scaling    # 只跑 长序列 Scaling (L=20 -> 100 -> 300 -> 500)
#   bash scripts/run_day2_ablations.sh mtl_d2q    # 只跑 PLE 多目标解耦 + D2Q 时长去偏
#   bash scripts/run_day2_ablations.sh debias     # 只跑 曝光去偏 (IPS / PopDrop)
# ==============================================================================
set -euo pipefail

STAGE="${1:-all}"
CFG="${2:-configs/1k.yaml}"
PY="${PYTHON_BIN:-python}"

echo ">>> 运行 Day 2 消融阶段: ${STAGE} | 配置: ${CFG} | Python: ${PY}"

run_mtl_d2q() {
  echo "=== [Group 1] 抗冷启/单轮防过拟合 + PLE 解耦 + D2Q 时长去偏 ==="
  # 1.1 MMoE + MeanPool + video_id_dropout=0.15 + log_play_time (对比 Day 1 纯 MMoE)
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model mmoe --seq_encoder mean_pool --seq_len 100 \
    --watch_time_target log_play_time --video_id_dropout 0.15 --epochs 2

  # 1.2 PLE + MeanPool + log_play_time (纯验证 MMoE -> PLE 多目标解耦收益)
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder mean_pool --seq_len 100 \
    --watch_time_target log_play_time --video_id_dropout 0.15 --epochs 2

  # 1.3 PLE + MeanPool + d2q_quantile (纯验证 log_play_time -> D2Q 时长去偏收益)
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder mean_pool --seq_len 100 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2
}

run_seq() {
  echo "=== [Group 2] 序列编码架构升级: MeanPool -> DIN -> HSTU Transformer ==="
  # 2.1 PLE + DIN (Target Attention, L=100)
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder din --seq_len 100 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2

  # 2.2 PLE + HSTU (Causal Transformer + Target Cross-Attention, L=100)
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder hstu --seq_len 100 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2
}

run_scaling() {
  echo "=== [Group 3] 推荐大模型核心实验: 长序列 Scaling Law (L=20 -> 100 -> 300 -> 500) ==="
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder hstu --seq_len 20 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2

  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder hstu --seq_len 300 --batch_size 2048 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2

  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder hstu --seq_len 500 --batch_size 1024 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 --epochs 2
}

run_debias() {
  echo "=== [Group 4] 曝光去偏实验 (对比 Standard 有偏集 vs Random 无偏集) ==="
  # 4.1 IPS 逆倾向加权
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder din --seq_len 100 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 \
    --debias_mode ips --ips_gamma 0.25 --epochs 2

  # 4.2 Pop-Feature Dropout
  ${PY} scripts/05_train_mtl_nn.py --config "${CFG}" \
    --model ple --seq_encoder din --seq_len 100 \
    --watch_time_target d2q_quantile --video_id_dropout 0.15 \
    --debias_mode pop_drop --epochs 2
}

case "${STAGE}" in
  mtl_d2q) run_mtl_d2q ;;
  seq)     run_seq ;;
  scaling) run_scaling ;;
  debias)  run_debias ;;
  all)
    run_mtl_d2q
    run_seq
    run_scaling
    run_debias
    ;;
  *)
    echo "未知参数: ${STAGE} (可选: all / mtl_d2q / seq / scaling / debias)"
    exit 1
    ;;
esac

echo "=== 汇总全部实验指标表 ==="
${PY} scripts/06_summarize_experiments.py --config "${CFG}"
