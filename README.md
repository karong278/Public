# ADRec 复现：扩散模型在序列推荐中的应用

本仓库是机器学习（理论）期末大作业的代码部分，对应报告 `实验报告.md`。

我们复现了 **KDD 2025** 论文《Unlocking the Power of Diffusion Models in Sequential Recommendation: A Simple and Effective Approach》提出的 **ADRec** 模型，将其移植到 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架中，并与两个同类别序列推荐基线 **SASRec**、**GRU4Rec** 在 **Amazon Grocery** 与 **MovieLens 1M** 两个数据集上进行了对比实验。

## 目录结构

```
.
├── ReChorus/                # 推荐框架（含 ADRec 移植代码）
│   ├── src/models/sequential/ADRec.py   # ADRec 模型（核心）
│   ├── src/models/sequential/SASRec.py  # 基线
│   ├── src/models/sequential/GRU4Rec.py # 基线
│   ├── data/Grocery_and_Gourmet_Food/   # 数据集 1（框架自带）
│   ├── data/ML_1MTOPK/                  # 数据集 2（已预处理）
│   ├── log/  model/                     # 训练日志 / 模型权重
│   └── src/main.py                      # 训练入口
├── ADRec/                   # 官方源码参考（github.com/Nemo-1024/ADRec）
├── run_remaining.sh         # 一键运行剩余实验的脚本
├── 实验报告.md               # 实验报告（3000-5000 字）
└── 进度记录.md               # 复现过程与踩坑记录
```

## 环境要求

- Python 3.10
- PyTorch 2.4.0（CUDA 版，已在 RTX 4060 上验证）
- 依赖包：`numpy`、`pandas`、`scikit-learn`、`scipy`、`tqdm`、`PyYAML`

```bash
pip install numpy pandas scikit-learn scipy tqdm pyyaml
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
```

## 快速开始

### 1. 进入源码目录

```bash
cd ReChorus/src
```

### 2. 运行模型

`main.py` 的常用参数：`--model_name`（模型名）、`--dataset`（数据集）、`--path`（数据路径）、`--gpu`、`--epoch`、`--batch_size`、`--emb_size` 等。

**ADRec @ MovieLens 1M**：

```bash
python main.py --model_name ADRec --dataset ML_1MTOPK --path ../data/ --gpu 0 \
  --num_workers 0 --epoch 20 --early_stop 0 --batch_size 256 --eval_batch_size 256 \
  --history_max 20 --emb_size 64 --diffusion_steps 32 --lr 1e-3 --l2 1e-5
```

**ADRec @ Grocery**：将上面 `--dataset` 改为 `Grocery_and_Gourmet_Food` 即可。

**基线 SASRec**：

```bash
python main.py --model_name SASRec --dataset ML_1MTOPK --path ../data/ --gpu 0 \
  --num_workers 0 --emb_size 64 --num_layers 1 --num_heads 1 \
  --lr 1e-4 --l2 1e-6 --history_max 20 --epoch 20 --early_stop 0
```

**基线 GRU4Rec**：

```bash
python main.py --model_name GRU4Rec --dataset ML_1MTOPK --path ../data/ --gpu 0 \
  --num_workers 0 --emb_size 64 --hidden_size 100 \
  --lr 1e-3 --l2 1e-4 --history_max 20 --epoch 20 --early_stop 0
```

也可直接运行脚本 `run_remaining.sh` 一键跑完剩余实验（结果写入 `run_remaining_*.log`）。

## ⚠️ 关键注意事项

1. **必须加 `--num_workers 0`**：在 Windows 上，多进程 DataLoader 的 spawn 启动会清零子进程中的 CUDA 权重，导致 loss 卡在 `ln(物品数)`、HitRate 恒为 0。
2. **数据路径用 `--path ../data/`**：默认的 `data/` 是错的，因为 `main.py` 在 `src/` 下运行。
3. 首次运行会生成 `SeqReader.pkl` 缓存（数据预处理），之后直接复用。

## 模型说明

ADRec 将序列推荐表述为条件生成任务：用因果 Transformer 编码历史序列，再通过扩散模型在物品嵌入的连续空间上"生成"下一个物品的表示，最后与候选物品嵌入做内积打分。其关键设计：

- **token 级独立扩散**：目标序列每个位置独立采样时间步 `t`；
- **推理仅去噪最后一个位置**：将反向去噪复杂度从 `O(TL)` 降到 `O(T)`；
- **联合损失**：`L = L_CE + λ·L_MSE`（交叉熵 + 扩散重建 MSE）。

移植代码见 `ReChorus/src/models/sequential/ADRec.py`。

## 实验结果（Test 集，20 轮，emb_size=64）

| 模型 | 数据集 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|
| ADRec | Grocery | 0.2790 | 0.2013 | 0.3789 | 0.2334 |
| SASRec | Grocery | 0.3617 | 0.2569 | 0.4632 | 0.2898 |
| GRU4Rec | Grocery | 0.3445 | 0.2398 | 0.4579 | 0.2764 |
| **ADRec** | **ML-1M** | **0.6591** | **0.5078** | **0.7715** | **0.5441** |
| SASRec | ML-1M | 0.6412 | 0.4790 | 0.7627 | 0.5186 |
| GRU4Rec | ML-1M | 0.5582 | 0.3946 | 0.7125 | 0.4447 |

**结论**：在交互稠密、序列较长的 MovieLens 1M 上，ADRec 全面领先；在稀疏的 Grocery 上 ADRec 受限于训练不充分与过早过拟合，表现不及基线。

## 参考

- Chen J., Xu Y., Jiang Y. *Unlocking the Power of Diffusion Models in Sequential Recommendation: A Simple and Effective Approach.* KDD 2025. ([arXiv:2505.19544](https://arxiv.org/abs/2505.19544))
- ReChorus: https://github.com/THUwangcy/ReChorus
- Kang W.-C., McAuley J. *Self-Attentive Sequential Recommendation.* ICDM 2018.
- Hidasi B., et al. *Session-based Recommendations with Recurrent Neural Networks.* ICLR 2016.
