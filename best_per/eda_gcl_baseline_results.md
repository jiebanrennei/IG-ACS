# EDA-GCL 基线实验结果

记录 EDA-GCL 基线方法在社区搜索任务上的表现。

---

## 📊 实验设置

### 数据集
- **ACM** (遮蔽数据)
  - 节点数: 4,019
  - 原始边数: 28,926
  - 遮蔽后边数: 27,869
  - 删除边数: 1,057 (3.65%)

### 模型配置
```bash
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 \
    --perturbed_data ../../data/ACM_masked/marginal
```

### 社区搜索配置
```bash
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 \
    --perturbed_data ../../data/ACM_masked/marginal
```

---

## 📈 实验结果

### 基础指标

| 指标 | 值 |
|------|-----|
| **Precision** | 0.7711 ± 0.2462 |
| **Recall** | 0.5059 ± 0.2262 |
| **F1** | 0.5975 ± 0.2272 |
| **Jaccard** | 0.4617 ± 0.2239 |

### 遮蔽恢复指标（新增）

| 指标 | 值 | 说明 |
|------|-----|------|
| **ARR** (对抗恢复率) | 0.5585 ± 0.2799 | 成功恢复 55.85% 被遮蔽的真实社区成员 |
| **MDR** (遮蔽检测率) | 0.1515 ± 0.0444 | 发现 15.15% 的被删除边 |
| **ACS** (对抗社区得分) | 0.4624 ± 0.2005 | 综合得分 (F1 + ARR + IntentAlign) |

---

## 🔍 指标解释

### ARR (Adversarial Recovery Rate)
在所有被遮蔽（边被删）的社区成员中，方法成功找回了多少？

```
ARR = |预测社区 ∩ 真实社区 ∩ 遮蔽节点| / |真实社区 ∩ 遮蔽节点|
```

- **0.5585** 表示找回了 55.85% 被遮蔽的真实成员

### MDR (Masking Detection Rate)
方法能正确识别出多少被篡改的边？

```
MDR = |预测发现的被删边| / |实际被删边总数|
```

启发式规则：如果两个节点都被预测为社区成员，但原始图中没有边，则推断这条边被删除。

- **0.1515** 表示发现了 15.15% 的被删除边

### ACS (Adversarial Community Score)
综合衡量恢复的社区的"对抗性质量"

```
ACS = α·F1 + β·ARR + γ·IntentAlign
默认权重: α=0.4, β=0.4, γ=0.2
```

- **0.4624** 是综合得分

---

## 📊 与其他方法对比

| 方法 | F1 | ARR | MDR | ACS |
|------|-----|-----|-----|-----|
| **EDA-GCL (基线)** | **0.5975** | 0.5585 | **0.1515** | **0.4624** |
| IG-ACS (GCN) | 0.3976 | **0.6378** | 0.00 | 0.4141 |
| IG-ACS (HII) | 0.0699 | 0.0883 | 0.00 | 0.0633 |

### 关键发现

1. **EDA-GCL 的 F1 最高** (0.5975)
   - 社区搜索准确性最好
   - 比 IG-ACS (GCN) 高 20 个百分点

2. **IG-ACS (GCN) 的 ARR 最高** (0.6378)
   - 恢复被遮蔽成员的能力最强
   - 比 EDA-GCL 高 8 个百分点

3. **MDR 都很低**
   - EDA-GCL: 0.1515 (只能发现 15% 的被删边)
   - IG-ACS: 0.00 (完全没有边检测能力)

4. **ACS 相近**
   - EDA-GCL: 0.4624
   - IG-ACS (GCN): 0.4141
   - 差距不大

---

## 📝 运行记录

**运行时间**: 2026-10-29  
**工作目录**: `D:\binZhao\IG-ACS\baseline\EDA-GCL-main`

### 完整运行命令

```bash
# 进入目录
cd D:\binZhao\IG-ACS\baseline\EDA-GCL-main

# 步骤1: 训练模型（会保存嵌入到 ./embeddings/ACM_emb.pt）
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 \
    --perturbed_data ../../data/ACM_masked/marginal

# 步骤2: 社区搜索（加载嵌入并评估）
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 \
    --perturbed_data ../../data/ACM_masked/marginal
```

### 数据集路径

- **遮蔽数据**: `D:\binZhao\IG-ACS\data\ACM_masked\marginal\`
  - `p_feat.npz`: 节点特征 (4019 × 1918)
  - `labels.npy`: 节点标签
  - `pap.npz`: PAP 关系的邻接矩阵
  - `psp.npz`: PSP 关系的邻接矩阵
  - `edges_deleted.npy`: 被删除的边列表 (1057 条)
  - `edges_added.npy`: 被添加的边列表 (0 条)
  - `pert_info.json`: 扰动元信息

### 输出文件

- **嵌入文件**: `./embeddings/ACM_emb.pt` (模型训练后保存)
- **搜索结果**: `./results/ACM_community_search.txt`

---

## 🔧 代码修改说明

为支持遮蔽恢复指标（ARR、MDR、ACS），对 EDA-GCL 基线代码做了以下修改：

### 1. `train_homo.py`

**添加的参数**:
```python
parser.add_argument('--perturbed_data', type=str, default=None,
                    help='Path to perturbed data directory')
```

**修改的数据加载逻辑**:
- 如果指定 `--perturbed_data`，从目录加载遮蔽数据
- 否则使用原始数据集

**修改的确定性设置**:
```python
# 原来
torch.use_deterministic_algorithms(True)

# 修改为（避免 scatter_add_cuda_kernel 报错）
torch.use_deterministic_algorithms(True, warn_only=True)
```

### 2. `community_search.py`

**新增导入**:
```python
from eval_masking import (
    adversarial_recovery_rate,
    masking_detection_rate,
    adversarial_community_score,
    intent_alignment
)
```

**修改的 `load_data` 函数**:
- 添加 `perturbed_data` 参数
- 加载遮蔽信息（`edges_deleted.npy`, `edges_added.npy`）

**修改的 `evaluate` 函数**:
- 返回 7 个指标（原来 4 个 + 新增 ARR, MDR, ACS）
- MDR 使用启发式规则：如果两个节点都被预测为社区成员但无边，推断为被删边

**修改的 `main` 函数**:
- 添加 `--perturbed_data` 参数
- 输出新增指标

---

## 🚀 一键运行脚本

创建了 `run.sh` (Linux/Mac) 和 `run.bat` (Windows) 脚本：

### Windows 用户
```cmd
cd D:\binZhao\IG-ACS\baseline\EDA-GCL-main

run.bat ACM 0 256 200 ..\..\data\ACM_masked\marginal
```

### Linux/Mac 用户
```bash
cd D:\binZhao\IG-ACS\baseline\EDA-GCL-main

bash run.sh ACM 0 256 200 ../../data/ACM_masked/marginal
```

脚本会自动执行：
1. 训练模型
2. 社区搜索
3. 输出所有指标

---

## 💡 结论

1. EDA-GCL 在社区搜索任务上表现良好 (F1=0.5975)
2. 遮蔽恢复能力中等 (ARR=0.5585)
3. 边检测能力较弱 (MDR=0.1515)
4. 综合得分 ACS=0.4624，可作为基线参考

---

## 🔗 相关文件

- 训练脚本: `baseline/EDA-GCL-main/train_homo.py`
- 社区搜索: `baseline/EDA-GCL-main/community_search.py`
- 评估指标: `eval_masking.py`
