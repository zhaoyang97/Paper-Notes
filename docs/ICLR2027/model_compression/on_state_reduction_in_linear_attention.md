---
title: >-
  [论文解读] On State Reduction in Linear Attention
description: >-
  [ICLR 2027][模型压缩][线性注意力] 本文从理论与实证两方面剖析了预训练线性注意力模型循环隐藏状态的低秩冗余问题，并提出一种兼容深度因果卷积与现有高速算子的轴对齐结构化剪枝框架及基于强秩揭示 QR 分解的联合通道选择方法 DRRQR，在 DeltaNet、Gated DeltaNet、Mamba-2 与 Qwen3.5 9B 上可将循环状态减半并带来最高约 1.47 倍的端到端解码加速，同时仅造成轻微的语言建模困惑度上升。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "线性注意力"
  - "状态压缩"
  - "结构化剪枝"
  - "秩揭示 QR 分解"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On State Reduction in Linear Attention

**会议**: ICLR 2027  
**arXiv**: [2602.04852](https://arxiv.org/abs/2602.04852)  
**代码**: [https://github.com/camail-official/LinearAttentionPruning](https://github.com/camail-official/LinearAttentionPruning)  
**领域**: 模型压缩  
**关键词**: 线性注意力, 状态压缩, 结构化剪枝, 秩揭示 QR 分解, 推理加速  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/](https://papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/)  

## 一句话总结
本文从理论与实证两方面剖析了预训练线性注意力模型循环隐藏状态的低秩冗余问题，并提出一种兼容深度因果卷积与现有高速算子的轴对齐结构化剪枝框架及基于强秩揭示 QR 分解的联合通道选择方法 DRRQR，在 DeltaNet、Gated DeltaNet、Mamba-2 与 Qwen3.5 9B 上可将循环状态减半并带来最高约 1.47 倍的端到端解码加速，同时仅造成轻微的语言建模困惑度上升。

## 研究背景与动机
线性注意力（如 DeltaNet、Gated DeltaNet、Mamba-2 等）通过将历史序列压缩进固定大小的矩阵隐藏状态，实现了线性时间分块并行训练与常数显存推理，已成为纯循环大模型和混合架构（如 Qwen3.5）的核心序列混合模块。然而，近期实证研究表明，预训练后的线性注意力状态矩阵往往呈现明显的低有效秩特征，大量奇异值集中在长尾部分。把隐藏状态视作线性联想记忆时，这种低秩现象意味着模型在实践中并未充分利用标称的记忆容量，既浪费了推理时的显存带宽，也可能影响数值稳定性。

直接把传统大模型剪枝方法搬到线性注意力上存在根本障碍：像 SparseGPT 或 Wanda 这类非结构化或半结构化剪枝虽然能稀疏化权重矩阵，但无法缩减键向量的维度，状态矩阵的物理尺寸保持不变，因而不能带来真实的算子加速；而若尝试用 PCA 等稠密正交旋转来降维，又会与线性注意力层中广泛使用的逐通道深度因果卷积（depthwise `Conv1D`）发生错位——一旦通道被旋转混合，原本对角化的轻量卷积核就会被迫退化为昂贵的稠密矩阵。

本文从状态矩阵的有效秩与条件数出发，先在理论上证明低秩利用率会在查询读出阶段放大相对噪声，再抓住序列混合器在正交变换下的不变性与卷积层的轴对齐约束，将状态压缩转化为键和查询通道的联合筛选问题。**核心 idea：将线性注意力隐藏状态压缩表述为兼容逐通道卷积的轴对齐结构化剪枝，并利用强秩揭示 QR 分解（DRRQR）对联合键-查询激活矩阵筛选条件数有界的通道子集，从而在不修改底层加速核的前提下直接缩小循环状态尺寸。**

## 方法详解

### 整体框架
本文针对预训练线性注意力模型（DeltaNet、Gated DeltaNet、Mamba-2 及混合模型中的线性层）提出了一套训练后状态压缩流水线。给定预训练模型与少量校准文本，方法首先从理论上建立键条件数、状态秩利用率与读出误差放大之间的联系，进而将状态维度缩减约束为键和查询共享的轴对齐通道选择，再通过 DRRQR（或适配后的 $L^1$、S-Wanda、Grad）为每个注意力头选出目标维度 $d_k' < d_k$ 的通道索引，最后同步切片投影权重与深度卷积核，并辅以轻量恢复微调（RFT）补回精度损失。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练线性注意力模型<br/>+ 校准集"] --> B["秩利用率与读出敏感度分析<br/>以键条件数刻画状态低秩与噪声放大"]
    B --> C["轴对齐结构化剪枝框架<br/>利用正交不变性并兼容深度因果卷积"]
    C --> D["基于 DRRQR 的联合通道选择<br/>对 [K; Q] 做强秩揭示 QR 筛选 d_k' 通道"]
    D --> E["同步切片 W_Q、W_K 与 Conv1D<br/>压缩隐藏状态至 d_v × d_k'"]
    E --> F["恢复微调（LoRA + 知识蒸馏）<br/>免改 FLA 算子实现推理加速"]
```

### 关键设计

**1. 秩利用率与读出敏感度分析：解释低秩状态为何浪费容量并放大误差**

在线性注意力递推 $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$ 中，隐藏状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 的行空间和列空间分别受限于历史键和值张成的子空间，代数秩满足 $\operatorname{rank}(\mathbf{S}_t) \le \min(\operatorname{rank}(\mathbf{K}_t), \operatorname{rank}(\mathbf{V}_t))$。由于真实激活含噪，作者采用连续可微的有效秩 $\operatorname{er}(\mathbf{S}) = \|\mathbf{S}\|_F^2 / \|\mathbf{S}\|_2^2$，并将其与理论最大容量 $d = \min(d_k, d_v)$ 之比定义为秩利用率 $u(\mathbf{S}) = \operatorname{er}(\mathbf{S}) / d$。通过将值矩阵投影到键的行空间（对 DeltaNet 引入伪值 $\mathbf{u}_t = \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)$ 即可统一处理），作者证明了状态有效秩受键矩阵条件数 $\kappa(\mathbf{K}_t)$ 的平方反比下界控制：

$$\frac{\nu(\mathbf{V}_t)}{d\,\kappa^2(\mathbf{K}_t)} \le u(\mathbf{S}_t)$$

进一步地，在记忆读出 $\mathbf{o} = \mathbf{S}\tilde{\mathbf{q}}$ 时，若查询向量带有微小扰动 $\bm{\varepsilon}$，相对误差放大率 $R(\mathbf{q}^*, \bm{\varepsilon})$ 的最坏情况恰好等于状态的条件数 $\kappa(\mathbf{S})$，且满足：

$$\max_{\|\mathbf{q}^*\|_2=1}\max_{\bm{\varepsilon}\neq\mathbf{0}} R(\mathbf{q}^*, \bm{\varepsilon}) = \kappa(\mathbf{S}) \ge \frac{1}{\sqrt{u(\mathbf{S})}}$$

当 $u(\mathbf{S}) \ll 1$ 时，奇异值谱严重偏斜，只要扰动落在强奇异方向而查询落在弱奇异方向，读出误差就会被急剧放大（且反向传播中查询权重梯度的条件数同样受此下界恶化）。这一结论说明，去除长尾冗余维度、改善键矩阵条件数不仅能缩小状态体积，还能提升状态秩利用率与数值稳定性。

**2. 轴对齐结构化剪枝框架：在保持递推等价的同时绕开深度卷积失配**

把隐藏状态按行展开，线性注意力本质上是 $d_v$ 个共享转移矩阵 $\mathbf{A}_t = \mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 的并行线性时变（LTV）动力系统。虽然一般可逆状态变换不保持 $\mathbf{A}_t$ 的对称增量结构，但作者证明只要对键和查询施加同一个正交变换 $(\mathbf{k}_t, \mathbf{q}_t) \mapsto (\mathbf{T}\mathbf{k}_t, \mathbf{T}\mathbf{q}_t)$（$\mathbf{T} \in O(d_k)$），(Gated) DeltaNet 的序列混合映射完全不变。然而，若直接使用 PCA 等稠密半正交矩阵把维度从 $d_k$ 压到 $d_k'$，由于现代线性注意力在投影后紧接逐通道的深度因果 `Conv1D` 与 SiLU，稠密旋转会混合通道，导致原始对角卷积核与旋转后的通道错位（即使在 Frobenius 范数下用 $(\mathbf{T}\odot\mathbf{T})\mathbf{W}$ 做最优对角近似，实验也表明在非共享卷积下困惑度会崩塌至 $3.2\times 10^5$ 以上）。

为兼顾真实墙钟加速与模型精度，框架将变换空间限制为轴对齐的半正交投影矩阵 $\mathbf{P}_{\mathcal{I}} = [\mathbf{e}_{i_1}, \dots, \mathbf{e}_{i_{d_k'}}]^\top \in \mathbb{R}^{d_k' \times d_k}$。该操作等价于对每个注意力头联合保留通道索引集合 $\mathcal{I}$，直接从 $\mathbf{W}_{\mathbf{Q}}$、$\mathbf{W}_{\mathbf{K}}$ 中切掉对应列并从 `Conv1D` 滤波器中删去对应通道。裁剪后隐藏状态严格缩小为 $\mathbb{R}^{d_v \times d_k'}$，无需改动 `flash-linear-attention`（FLA）的 Triton 加速核即可直接运行。

**3. 基于 DRRQR 的联合通道选择：为键-查询子空间提供确定性条件数保证**

由于正交不变性要求键和查询必须同步裁剪，作者将两类主流思路引入框架：一是适配三类已有打分准则作为对照，包括权重幅值 $L^1$（$s_j = \|\mathbf{W}_{\mathbf{Q},:j}\|_1 + \|\mathbf{W}_{\mathbf{K},:j}\|_1$）、考虑输入激活范数的结构化 Wanda（S-Wanda）以及基于校准损失一阶泰勒展开的梯度敏感度法（Grad，唯一跨层且任务感知的方法）；二是依据上述条件数理论提出核心算法 **Deep Rank Revealing QR（DRRQR）**。

DRRQR 在每个头上收集校准集的键和查询激活，沿样本维拼接为联合矩阵 $\mathbf{M} = [\mathbf{K}; \mathbf{Q}] \in \mathbb{R}^{2N \times d_k}$，随后执行 Gu & Eisenstat 的强秩揭示 QR 分解：先用列主元 QR 分解（QRCP）获得初始基块 $\mathbf{A}_{d_k'}$ 与残差块 $\mathbf{C}_{d_k'}$，再不断计算基列 $i$ 与候选列 $j$ 的交换增益 $\rho_{ij} = \sqrt{|U_{ij}|^2 + (\gamma_j(\mathbf{C}_{d_k'})/\omega_i(\mathbf{A}_{d_k'}))^2}$（其中 $\mathbf{U} = \mathbf{A}_{d_k'}^{-1}\mathbf{B}_{d_k'}$），只要最大增益超过容差阈值 $f \ge 1$ 就交换两列并重新三角化，直至所有列对满足 $\rho_{ij} \le f$。终止时所选通道组成的基块满足确定性条件数上界：

$$\kappa(\mathbf{A}_{d_k'}) \le \sqrt{1 + f^2 d_k'(d_k - d_k')}\,\frac{\sigma_1(\mathbf{M})}{\sigma_{d_k'}(\mathbf{M})}$$

相比 $L^1$ 和 S-Wanda 容易误删高能量方向、且对键通道权重分布敏感，DRRQR 直接保住联合键-查询子空间的主奇异方向并显著拉高最小奇异值 $\sigma_{\min}$；相比依赖任务损失梯度的 Grad，DRRQR 无需反向传播，也几乎不受校准语料分布偏移的影响。

### 损失函数 / 训练策略
校准阶段默认使用 128 条长度为 2048 的 FineWeb 序列，其中 DRRQR 从每个头的激活中随机子采样 2.5k 个键向量与 2.5k 个查询向量。剪枝后的恢复微调（RFT）基于 `flame` 框架使用 LoRA（秩 $r=32$、$\alpha=64$）在 32k 条 FineWeb 序列（batch size 16、长度 2048）上进行，学习率经 5% warmup 后从 $10^{-4}$ 衰减至 $10^{-5}$；微调时同时解冻参数占比极小的因果卷积层与全部归一化层，并以原始未压缩模型为教师施加知识蒸馏损失。对于混合模型 Qwen3.5 9B，仅对 Gated DeltaNet 层做剪枝与 RFT，所有 Softmax 注意力层保持冻结。

## 实验关键数据

### 主实验
作者在 DeltaNet（370M / 1.3B）、Gated DeltaNet（370M / 1.3B）、Mamba-Codestral-7B（Mamba-2 架构，对 $\mathbf{B}, \mathbf{C}$ 剪枝）以及混合模型 Qwen3.5 9B 上系统验证了方法，评测指标涵盖 WikiText-2 / LAMBADA 困惑度、6 项零样本常识推理平均准确率（lm-eval-harness）、RULER / NIAH 长上下文召回以及 H100-SXM 端到端推理延迟。

| 模型与设置 | 压缩率 | 方法 | WikiText-2 ↓ | LAMBADA ↓ | 零样本平均 ↑ |
|---|---|---|---|---|---|
| Gated DeltaNet 1.3B（RFT 后） | 0% | Baseline | 16.8 | 9.7 | 59.4 |
| Gated DeltaNet 1.3B（RFT 后） | 30% | DRRQR / Grad | **15.9** / **15.9** | 10.7 / **9.9** | 58.8 / **59.0** |
| Gated DeltaNet 1.3B（RFT 后） | 50% | DRRQR / Grad | **16.3** / 16.4 | 12.0 / **10.5** | 58.0 / **58.3** |
| Gated DeltaNet 1.3B（RFT 后） | 50% | S-Wanda / L1 | 16.6 / 16.8 | 11.7 / 13.0 | 57.8 / 57.2 |
| Gated DeltaNet 1.3B（RFT 后） | 75% | DRRQR / Grad | 17.9 / **17.8** | 14.7 / **12.5** | 56.2 / **56.8** |
| Gated DeltaNet 1.3B（RFT 后） | 75% | S-Wanda / L1 | 18.2 / 18.6 | 15.1 / 16.8 | 55.4 / 55.3 |
| Mamba-Codestral-7B（RFT 前） | 0% | Baseline | 14.5 | 6.7 | 64.4 |
| Mamba-Codestral-7B（RFT 前） | 50% | Grad / DRRQR | **16.7** / 17.6 | **12.7** / 28.7 | **59.9** / 57.1 |
| Mamba-Codestral-7B（RFT 前） | 50% | L1 | 25.7 | 73.7 | 48.8 |
| Qwen3.5 9B（RFT 前） | 0% | Baseline | 9.0 | 3.8 | 73.3 |
| Qwen3.5 9B（RFT 前） | 50% | DRRQR / L1 | **11.6** / 38.0 | **5.7** / 33.4 | **71.4** / 50.9 |

在长上下文召回（50% 压缩、RFT 后）与推理效率方面，纯循环模型与混合模型呈现出鲜明对比：

| 模型 / 评测项 | 指标 | Baseline（0%） | DRRQR（50%） | DRRQR（75%） |
|---|---|---|---|---|
| Gated DeltaNet 1.3B（长上下文） | RULER 4K / NIAH 4K ↑ | 38.8 / 81.3 | 27.5 / 61.9 | — |
| Qwen3.5 9B（长上下文，仅压线性层） | RULER 4K / NIAH 4K ↑ | 93.9 / 100.0 | **93.6 / 100.0** | — |
| Gated DeltaNet 1.3B（H100 解码，$B=64$） | 端到端加速比 ↑ | 1.00×（11.61 ms/tok） | **1.47×** | **1.94×** |
| Gated DeltaNet 1.3B（H100 预填充，$B\ge 4$） | 端到端加速比 ↑ | 1.00× | **1.14–1.16×** | **1.21–1.24×** |
| Gated DeltaNet 1.3B（仅序列混合器，$B=32$） | 预填充加速 / 峰值显存 | 1.00× / 1.00× | 1.28× / 0.72× | 1.51× / 0.59× |

### 消融实验
作者重点检验了校准集分布偏移与规模敏感性（DeltaNet 370M、75% 压缩、RFT 前）以及联合选择 $(\mathbf{K}, \mathbf{Q})$ 与单独依据 $\mathbf{K}$ 或 $\mathbf{Q}$ 选择的差异（DeltaNet 1.3B 与 Gated DeltaNet 1.3B、50% 压缩、RFT 前，指标均为 WikiText-2 困惑度 ↓）：

| 消融维度 | 配置 | DRRQR | Grad | L1 | S-Wanda |
|---|---|---|---|---|---|
| 校准集规模与语料（DN 370M, 75%） | FineWeb ($n=8$) | **41.7** | 44.9 | — | — |
| 校准集规模与语料（DN 370M, 75%） | FineWeb ($n=128$) | **41.6** | 44.9 | — | — |
| 校准集规模与语料（DN 370M, 75%） | PG19 ($n=128$) | **41.5** | 53.8 | — | — |
| 校准集规模与语料（DN 370M, 75%） | Pile ($n=128$) | **41.7** | 51.0 | — | — |
| 通道选择依据（DN 1.3B, 50%, Base 16.7） | 联合 $(\mathbf{K}, \mathbf{Q})$ | **20.5** | **18.3** | 66.1 | 60.0 |
| 通道选择依据（DN 1.3B, 50%, Base 16.7） | 仅 $\mathbf{K}$ / 仅 $\mathbf{Q}$ | 566.9 / 22.9 | 20.3 / 19.5 | 1596.3 / 34.9 | 1604.4 / 29.1 |
| 通道选择依据（GDN 1.3B, 50%, Base 16.8） | 联合 $(\mathbf{K}, \mathbf{Q})$ | **17.3** | **17.4** | 26.5 | 21.9 |
| 通道选择依据（GDN 1.3B, 50%, Base 16.8） | 仅 $\mathbf{K}$ / 仅 $\mathbf{Q}$ | 21.9 / 22.0 | 18.3 / 17.7 | 29.75 / 24.5 | 22.5 / 21.5 |

### 关键发现
- **半数状态可安全移除，RFT 后甚至逼近或小幅优于基线**：在 370M 和 1.3B 的 DeltaNet / Gated DeltaNet 上，50% 压缩经轻量 RFT 后 WikiText-2 困惑度从 16.8 降至 16.3（GDN 1.3B），零样本平均仅掉约 1.1–1.4 个点；在 7B Mamba-2 和 9B Qwen3.5 上甚至未做 RFT 就远胜幅值剪枝（Qwen3.5 9B 上 DRRQR 50% 保持 71.4% 零样本准确率，而 L1 跌至 50.9%）。
- **DRRQR 跨语料极度稳健，且与梯度法隐式高度一致**：在 DeltaNet 370M 75% 压缩下，DRRQR 与 Grad 每头保留的 32 个通道中位数重合达 26 个（随机仅 8 个），说明梯度法也在隐式寻找保秩子空间；但换用 PG19 或 Pile 校准集时，Grad 困惑度从 44.9 恶化到 53.8 / 51.0，而 DRRQR 稳定维持在 41.5–41.7，且仅需 8 条校准样本即可收敛。
- **秩利用率与谱结构显著改善**：在 DeltaNet 370M 75% 压缩（RFT 前）中，平均每头秩利用率从基线的 0.053 提升至 DRRQR 的 0.170（与基线每头结构皮尔逊相关 $\rho=0.96$，而 L1 仅 0.124、$\rho=0.68$）；所选 $[\mathbf{Q}; \mathbf{K}]$ 子空间的 $\sigma_{\min}$ 从 0.10 升至 0.96 且完整保留 $\sigma_{\max}=49.4$，条件数从 529 降至 65。
- **幅值法只看键会严重崩塌，联合选择对优化类方法至关重要**：幅值类方法（$L^1$、S-Wanda）仅用键权重筛选时困惑度会暴涨（DeltaNet 1.3B 达 1596+），甚至仅看查询也优于简单相加键和查询，说明模型存在键权重大但查询权重小的冗余通道；DRRQR 与 Grad 则始终在联合 $(\mathbf{K}, \mathbf{Q})$ 选择下取得最佳结果。
- **纯循环模型与混合模型在长上下文召回上分工明显**：50% 状态压缩会令纯循环 Gated DeltaNet 1.3B 的 NIAH 4K 从 81.3 跌至 61.9，但在混合模型 Qwen3.5 9B 上，仅压缩其线性层后 RULER 4K（93.9→93.6）与 NIAH 4K（100.0→100.0）几乎无损，印证了精确 Softmax 注意力层承担了主要的长程检索路径。

## 亮点与洞察
- **用有效秩与条件数把“低秩现象”升级为可操作的剪枝准则**：此前工作多停留在观察线性注意力状态呈低秩的经验层面，本文不仅给出 $\kappa(\mathbf{S}) \ge 1/\sqrt{u(\mathbf{S})}$ 的读出噪声放大界，还把键条件数直接转化为 Strong RRQR 通道筛选目标，使理论与算法严丝合缝。
- **精准识别“深度因果卷积破坏正交旋转”的工程约束**：文章没有盲目照搬 SliceGPT / QuaRot 的旋转压缩范式，而是通过理论推导与对比实验（非共享卷积下 PCA 崩塌 vs 共享卷积下 PCA 恢复）证明轴对齐切片才是兼容现有线性注意力架构与 Triton 算子的务实解。
- **无需反向传播、极低样本量的校准鲁棒性**：DRRQR 仅需前向采集少量激活（低至 8 条序列）即可在 7B/9B 模型上完成高质量剪枝，完全规避了梯度类方法在超大模型上反传显存开销大、易受校准域偏移影响的痛点，适合迁移到 Mamba-2、RWKV、GLA 等各类状态空间与线性注意力变体。

## 局限与展望
- **非完全无损，竞争力依赖 RFT 且纯循环模型长程召回受损**：作者明确指出，在 50%–75% 高压缩率下通常仍需 LoRA + 蒸馏的恢复微调才能逼近原始精度；此外，对纯循环模型而言，状态维度直接决定有限联想记忆上限，压缩 50% 后 RULER/NIAH 等长程检索任务下降明显。
- **均匀按头裁剪未利用头间异质性**：附录 C.1 已经发现不同 `(layer, head)` 的秩利用率相差一个数量级（0.01 到 0.16），但本文目前对所有头采用相同的目标维度 $d_k'$ 以保持张量规整；若结合非均匀按头分配预算或分组状态尺寸，有望在相同总状态量下进一步保住长程召回。
- **小批量解码加速有限与稀疏路由结合待探索**：在 batch size $B=1$ 时端到端解码加速仅 1.03–1.05×（瓶颈在 MLP 权重访存而非状态读写），收益主要在大批量高吞吐场景释放；未来可将本方法的通道维状态压缩与 token 维稀疏缓存/混合层分工设计结合起来。

## 相关工作与启发
- **vs SliceGPT / LLM-Pruner**：SliceGPT 通过旋转裁剪残差流（影响 $\mathbf{W}_{\mathbf{Q}}, \mathbf{W}_{\mathbf{K}}$ 的行），注意力内部状态维度不变；本文裁剪的是 $\mathbf{W}_{\mathbf{Q}}, \mathbf{W}_{\mathbf{K}}$ 的列，直接缩减序列混合器的状态维度，两者在结构上正交互补。
- **vs ThinK / KV Cache 压缩**：ThinK 针对 Softmax Transformer 的 KV Cache 按注意力权重幅值裁剪键通道，而本文面向线性注意力的固定大小循环矩阵状态，需要同时保证递推结构的正交不变性与逐通道因果卷积的对齐。
- **vs FWSVD / ASVD 与线性注意力量化（Quamba / MambaQuant / SSDi8）**：低秩分解只压缩投影矩阵参数量，递推仍运行在原始 $d_k$ 空间，无法加速序列混合器；量化则沿数值精度维度压缩，与本文缩减状态物理维度的结构化剪枝天然正交，可叠加使用。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将有效秩与条件数理论转化为兼容因果卷积的线性注意力状态结构化剪枝框架，DRRQR 设计简洁且有确定性界。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 370M 至 9B 四大架构（DeltaNet、GDN、Mamba-2、Qwen3.5 混合模型），兼具困惑度、零样本、长上下文召回、校准偏移与 H100 端到端速度评测。
- 写作质量: ⭐⭐⭐⭐⭐ 理论动机、架构约束、算法推导与实验验证层层相扣，附录证明和消融非常扎实。
- 价值: ⭐⭐⭐⭐☆ 对当前快速普及的线性注意力与混合架构大模型部署具有直接工程指导意义，尤其揭示了混合模型线性层存在可观的状态压缩红利。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[NeurIPS 2025\] Linear Attention for Efficient Bidirectional Sequence Modeling](../../NeurIPS2025/model_compression/linear_attention_for_efficient_bidirectional_sequence_modeling.md)
- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)
- [\[ICLR 2027\] LinQuant: Functional Invariances for Low-Precision Linear Recurrences](linquant_functional_invariances_for_low-precision_linear_recurrences.md)
- [\[ICLR 2026\] SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse–Linear Attention](../../ICLR2026/model_compression/sla_beyond_sparsity_in_diffusion_transformers_via_fine-tunable_sparselinear_atte.md)

</div>

<!-- RELATED:END -->
