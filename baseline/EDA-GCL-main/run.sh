#!/bin/bash
# EDA-GCL 一键运行脚本（训练 + 社区搜索）

DATASET=${1:-ACM}
GPU_ID=${2:-0}
HIDDEN=${3:-256}
EPOCHS=${4:-200}
PERTURBED=${5:-}

echo "=========================================="
echo "EDA-GCL 一键运行"
echo "=========================================="
echo "数据集: $DATASET"
echo "GPU: $GPU_ID"
echo "隐藏层: $HIDDEN"
echo "训练轮数: $EPOCHS"
if [ -n "$PERTURBED" ]; then
    echo "遮蔽数据: $PERTURBED"
fi
echo "=========================================="

# 步骤1: 训练
echo ""
echo "[步骤 1/2] 训练模型..."
if [ -n "$PERTURBED" ]; then
    python train_homo.py --dataset $DATASET --gpu_id $GPU_ID --num_hidden $HIDDEN --num_epochs $EPOCHS --perturbed_data $PERTURBED
else
    python train_homo.py --dataset $DATASET --gpu_id $GPU_ID --num_hidden $HIDDEN --num_epochs $EPOCHS
fi

# 步骤2: 社区搜索
echo ""
echo "[步骤 2/2] 社区搜索..."
if [ -n "$PERTURBED" ]; then
    python community_search.py --dataset $DATASET --topk_ratio 0.2 --num_queries 150 --perturbed_data $PERTURBED
else
    python community_search.py --dataset $DATASET --topk_ratio 0.2 --num_queries 150
fi

echo ""
echo "=========================================="
echo "完成！"
echo "=========================================="
