---
title: >-
  [论文解读] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies
description: >-
  [ICLR 2027][LLM效率][KV 缓存压缩] RACE 提出了一种无需运行时重构和定制算子的后训练注意力头降维方法：通过证明坐标选择与预训练 RoPE 可交换的充要条件是保留完整旋转对，并基于联合 Q/K 激活能量挑选旋转对与低秩 Value 子空间、折叠进投影权重，在 50% KV 缓存保留率与 256K 上下文下将总推理 FLOPs 降低 47.8%、吞吐提升 1.79 倍，同时质量与重构类方法持平。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "KV 缓存压缩"
  - "旋转位置编码"
  - "注意力头降维"
  - "近似矩阵乘法"
  - "长上下文推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies

**会议**: ICLR 2027  
**arXiv**: [2610.28385](https://arxiv.org/abs/2610.28385)  
**OpenReview**: [https://openreview.net/forum?id=MLdEdeBNWU](https://openreview.net/forum?id=MLdEdeBNWU)  
**领域**: LLM效率  
**关键词**: KV 缓存压缩, 旋转位置编码, 注意力头降维, 近似矩阵乘法, 长上下文推理  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/](https://papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/)  

## 一句话总结
RACE 提出了一种无需运行时重构和定制算子的后训练注意力头降维方法：通过证明坐标选择与预训练 RoPE 可交换的充要条件是保留完整旋转对，并基于联合 Q/K 激活能量挑选旋转对与低秩 Value 子空间、折叠进投影权重，在 50% KV 缓存保留率与 256K 上下文下将总推理 FLOPs 降低 47.8%、吞吐提升 1.79 倍，同时质量与重构类方法持平。

## 研究背景与动机
长上下文自回归语言模型推理日益受限于 KV 缓存的显存与带宽开销。沿着注意力头维度压缩 Key 和 Value（如 EigenAttention、PALU）本来有潜力同时削减 KV 缓存占用与注意力计算量，但现有基于稠密低秩投影的方法存在一个棘手障碍：它们的压缩子空间在预训练旋转位置编码（RoPE）变换下并不具备不变性。因此，这些方法在推理阶段不得不把低维缓存的 Key 重新解压回原始全维度后再施加 RoPE 并计算注意力；即便像 PALU 这样用定制融合算子避免显式物化全维张量，解码期的计算量依然被稠密重构基矩阵主导，在 50% 缓存保留率下其解码注意力 FLOPs 甚至高达标准注意力的 21.92 倍（EigenAttention 也达 11.42 倍）。

这就暴露出一个核心矛盾：压缩 KV 缓存存储并不自动等价于降低推理计算成本，要想真正实现原生低维注意力执行（既降显存、又降 FLOPs 与参数量，且直接复用标准 PyTorch/FlashAttention 后端），Q/K 降维必须在 RoPE 之前就能等价实现，从而折叠进预训练权重中。而同期或相近的无重构方法要么只压 Key 保留全维 Value（如 Thin Keys，缓存与计算节省受限且精度掉点严重），要么依赖梯度和任务损失计算单侧 Fisher 分数（如 RAP，只看 Key 梯度且有反向传播开销）。

本文从受约束的近似矩阵乘法（Constrained AMM）视角切入：注意力 logits 由施加 RoPE 后的 $QK^\top$ 决定，因而 Q/K 应当共享同一个低维特征子空间，并联合 Q 与 K 的校准统计量来挑选保留维度；进一步地，把降维约束到坐标选择族并要求与预训练 RoPE 算子可交换，就能彻底绕开运行时重构。**核心 idea：证明坐标选择与预训练 RoPE 可交换当且仅当保留完整的二维旋转对，并在该可行族内用纯前向的联合 Q/K 激活能量筛选旋转对、配合 SVD 压缩 Value 子空间后直接折叠进模型权重，把预训练注意力转化为原生低维注意力层。**

## 方法详解

### 整体框架
RACE 是一种后训练（post-training）注意力压缩流程：输入预训练 LLM、少量无标签校准文本（默认 32,768 tokens 的 FineWeb-Edu）以及目标头维度 $r_k, r_v$，输出一个可直接运行在原生低维空间中的压缩模型。整个流程分为三步：首先前向收集每层各头的 Q/K/V 激活，在 RoPE 兼容约束下按联合 Q/K 激活能量挑选保留的完整旋转对；其次对不受 RoPE 约束的 Value 激活做 SVD 提取主子空间；最后把 Q/K 选择矩阵与 V 投影矩阵直接折叠进预训练的 $W_Q, W_K, W_V, W_O$ 权重并截取对应的原始 RoPE 频率表，在激进压缩（如 50%）时可选配一次极短的 KL 蒸馏恢复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练模型 + 校准集<br/>收集每层 Q/K/V 激活"] --> B["RoPE 兼容坐标选择<br/>保留完整旋转对与原频率"]
    B --> C["联合 Q/K 激活能量筛选<br/>按 Em 选 Top rk/2 旋转对"]
    A --> D["Value 低秩投影与权重折叠<br/>V 做 SVD 取前 rv 右奇异向量"]
    C --> D
    D --> E["原生低维权重与受限 RoPE<br/>WQ/WK/WV/WO 均降维折叠"]
    E -->|50% 激进压缩可选| F["轻量 KL 蒸馏恢复<br/>1M tokens 仅更新注意力权重"]
    E -->|常规压缩直接推理| G["标准 SDPA/FlashAttention<br/>无重构、无定制算子"]
    F --> G
```

### 关键设计

**1. RoPE 兼容坐标选择：确保降维可前移至 RoPE 之前且无需重构**

要在推理期彻底消除 Key 解压开销，共享的 Q/K 降维矩阵 $P_{QK} \in \mathbb{R}^{d_k \times r_k}$ 必须满足与预训练 RoPE 算子 $R_t$ 的交换律：$R_t P_{QK} = P_{QK} R_t^{(\mathcal{S})}$ 对所有位置 $t$ 成立，其中 $R_t^{(\mathcal{S})}$ 是原始旋转矩阵在保留子集 $\mathcal{S}$ 上的限制。作者从受约束 AMM 出发，给出并证明了 Theorem 1：只要每个旋转对至少在某个位置存在非平凡旋转（$\sin \phi_{m,t} \neq 0$），一个坐标选择矩阵与预训练 RoPE 可交换，**当且仅当它选中的坐标恰好构成若干完整二维旋转对的并集**。反证逻辑非常直接：一旦只保留某对中的一个坐标，旋转就会把能量泄漏到被丢弃的另一个坐标上，破坏子空间不变性。

在工程实现上，RACE 区分逻辑旋转对与物理内存排布，同时兼容 LLaMA/Qwen 式的 split-half 排布 $(m, m+M)$ 与 GPT-J 式的相邻对排布 $(2m-1, 2m)$，也能无缝支持部分 RoPE（非旋转维度不受成对约束，可逐维选择）和分组查询注意力 GQA（同一 KV 组内的所有 Query 头与共享 Key 头联合统计并采用同一套选中的旋转对 $\mathcal{S}_g$）。一个极易踩坑的细节是频率保留：降维后绝不能按新维度 $r_k$ 重新初始化 RoPE 频率表，而是必须直接复制所保留旋转对对应的原始频率 $\theta_m$ 及缩放规则，从而保证这是一种严格的代数限制而非位置编码失配。

**2. 联合 Q/K 激活能量筛选：纯前向最小化 RoPE 后内积误差上界**

确定了「完整旋转对」这一可行族后，核心问题变为如何排序挑选 $r_k/2$ 个旋转对。由于注意力 logits 取决于 RoPE 之后的交互项 $\widetilde{Q}\widetilde{K}^\top$，仅凭单侧 Q 或单侧 K 的统计量容易误删对双边内积贡献大的维度。RACE 为第 $m$ 个旋转对定义了联合查询-键激活能量：

$$
E_m = \|Q_m\|_F^2 + \|K_m\|_F^2
$$

其中 $Q_m, K_m$ 是该旋转对对应的两列校准激活，选出 $E_m$ 最大的前 $r_k/2$ 对构成二值选择矩阵 $P_{QK}$。作者在 Proposition 1 中证明，按块分解后利用三角不等式与均值不等式，截断带来的后 RoPE 乘积误差满足可分离上界：

$$
\left\|\widetilde{Q}\widetilde{K}^{\top}-\sum_{m\in\mathcal{S}}\widetilde{Q}_{m}\widetilde{K}_{m}^{\top}\right\|_{F} \leq \sum_{m\notin\mathcal{S}}\|\widetilde{Q}_{m}\|_{F}\|\widetilde{K}_{m}\|_{F} \leq \frac{1}{2}\sum_{m\notin\mathcal{S}} E_{m}
$$

同时因为二维旋转矩阵正交保范数，$\|\widetilde{Q}_m\|_F = \|Q_m\|_F$ 且 $\|\widetilde{K}_m\|_F = \|K_m\|_F$，所以 $E_m$ 在施加 RoPE 之前或之后计算完全等价。相比需要显式 $O(S^2)$ 注意力矩阵计算的 Attention-Product 打分，或需要反向传播与任务损失的梯度 Fisher 打分（如 RAP），RACE 的能量准则纯前向、任务无关且校准极快（2.72 秒 vs. 11.62 秒 / 8.29 秒），显存占用也最低。

**3. Value 低秩投影与权重折叠：将压缩彻底吸收为原生架构**

Value 不受 RoPE 旋转约束，因此不必局限于坐标选择。RACE 沿用成熟的激活子空间思路，对校准集上的 Value 激活做 SVD，取前 $r_v$ 个右奇异向量组成投影矩阵 $P_V \in \mathbb{R}^{d_v \times r_v}$。随后将 $P_{QK}$ 与 $P_V$ 一次性静态折叠进预训练权重：$W_Q^{\mathrm{fold}} = W_Q P_{QK}$、$W_K^{\mathrm{fold}} = W_K P_{QK}$、$W_V^{\mathrm{fold}} = W_V P_V$、$W_O^{\mathrm{fold}} = P_V^\top W_O$。

折叠完成后，模型架构本身就变成了头维度为 $r_k$ 和 $r_v$ 的原生紧凑注意力层（保留原 $1/\sqrt{d_k}$ 缩放因子以维持 logits 尺度）。前向推理时直接生成低维 $Q', K', V'$，在低维空间内完成受限 RoPE、KV 缓存读写、点积注意力与输出映射，全程既不物化被丢弃的维度，也不依赖任何自定义 CUDA/Triton 算子，可直接跑在 PyTorch SDPA、Eager 或 FlashAttention-3 上。在 50% 压缩率下，KV 缓存、注意力参数量、Prefill 主导 FLOPs 和 Decode 主导 FLOPs 同步减半。

### 损失函数 / 训练策略
RACE 本身是零训练的后训练压缩方法，折叠后即可直接推理。在 75% 和 87.5% KV 缓存保留率下，直接折叠的权重质量已非常接近微调后水平；但在 50% 激进压缩时，离散的维度截断会带来较明显的困惑度退化。为此，论文引入了一个可选的一次性轻量恢复阶段：冻结原未压缩模型作为教师，仅更新折叠后的低维注意力权重（$W_Q^{\mathrm{fold}}, W_K^{\mathrm{fold}}, W_V^{\mathrm{fold}}, W_O^{\mathrm{fold}}$），其余 FFN 等参数全部冻结，在约 1M FineWeb-Edu tokens 上以温度 $T=2$ 最小化输出分布的 KL 散度（序列长 512、micro-batch 2、梯度累积 4、共 250 步）。主实验中的 RACE 与对比基线 RAP 均统一执行该恢复步骤以保证公平对比。

## 实验关键数据

### 主实验
在 Qwen2.5-7B、Llama-3.2-3B-Instruct 和 Granite-4.1-3B 三个模型家族上评估 WikiText 困惑度（越低越好）、15 项零样本任务平均准确率以及 16 项英文 LongBench 长上下文平均分（越高越好）。下表节选代表性的 75%（均衡压缩 $r_k=r_v$）与 50% KV 缓存保留率主结果：

| 模型 / 保留率 | 指标 | RACE (本文) | RAP (无重构) | PALU (需重构) | EigenAttention (需重构) | Base (100%) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (75%, 96/96) | WikiText PPL ↓ / 15-Task Avg ↑ | **10.968** / **0.660** | 12.023 / 0.628 | 12.290 / 0.650 | 11.043 / 0.647 | 10.976 / 0.671 |
| Qwen2.5-7B (50%, 64/64) | WikiText PPL ↓ / 15-Task Avg ↑ | **13.538** / 0.600 | 14.691 / 0.549 | 17.240 / **0.605** | 21.050 / 0.519 | 10.976 / 0.671 |
| Llama-3.2-3B (75%, 96/96) | WikiText PPL ↓ / 15-Task Avg ↑ | **14.520** / 0.584 | 15.226 / 0.548 | 14.719 / **0.585** | 16.347 / 0.576 | 13.397 / 0.599 |
| Llama-3.2-3B (50%, 64/64) | WikiText PPL ↓ / 15-Task Avg ↑ | **16.016** / **0.522** | 18.540 / 0.460 | 22.435 / **0.522** | 30.778 / 0.476 | 13.397 / 0.599 |
| Granite-4.1-3B (75%, 48/48) | WikiText PPL ↓ / 15-Task Avg ↑ | 13.148 / **0.607** | **12.795** / 0.577 | 13.615 / 0.601 | 13.481 / 0.601 | 11.578 / 0.629 |
| Granite-4.1-3B (50%, 32/32) | WikiText PPL ↓ / 15-Task Avg ↑ | **16.210** / 0.537 | 17.766 / 0.460 | 17.483 / **0.551** | 23.361 / 0.465 | 11.578 / 0.629 |
| Llama-3.2-3B LongBench (75% / 50%) | 16-Task Avg ↑ | **38.88** / 26.51 | 34.33 / 14.64 | 37.07 / **28.63** | - | 43.03 |
| Qwen2.5-7B LongBench (75% / 50%) | 16-Task Avg ↑ | **33.80** / **25.70** | 28.12 / 21.18 | 31.02 / 24.15 | - | 34.23 |

在单张 NVIDIA H100 80GB 上测得的长上下文系统收益（Llama-3.2-3B-Instruct，256K prompt + 128 output，50% KV 保留率）：Prefill 吞吐提升 **1.76×**、Decode 吞吐提升 **1.90×**、总体吞吐提升 **1.79×**，TTFT 降低 **43.22%**，GPU 已分配显存降低 **28.06%**，总推理 FLOPs 降低 **47.75%**。

### 消融实验
在 50% KV 缓存保留率下对比不同的 RoPE 完整旋转对打分准则（WikiText PPL、9 项零样本任务平均准确率以及校准开销）：

| 配置（RoPE 对选择准则） | WikiText PPL ↓ | 9-Task Avg ↑ | 校准耗时 (s) | 校准显存 (GB) | 说明 |
|---|---|---|---|---|---|
| Joint QK Energy (RACE) | **16.02** | **0.54** | **2.717** | **6.142** | 完整方法，纯前向、无任务损失，综合最优 |
| Energy K only | 20.32 | 0.52 | - | - | 仅看 Key 能量，PPL 明显恶化（+4.30） |
| Energy Q only | 21.01 | 0.52 | - | - | 仅看 Query 能量，误差最大（层均误差 0.1159 vs. 0.1051） |
| Gradient Fisher | 17.80 | 0.48 | 8.290 | 9.218 | 需反向传播与任务损失，精度反而落后 6 个点 |
| Attention Score | 17.86 | 0.48 | 11.616 | 10.592 | 需显式 $O(S^2)$ 注意力打分，耗时 4.3× 且精度更低 |
| Magnitude | 18.73 | 0.45 | 2.925 | 6.142 | 简单幅值打分在激进压缩下掉点严重 |
| Random | 26.09 | 0.41 | - | - | 数据无关基线，性能崩溃 |

### 关键发现
- **联合 Q/K 统计至关重要**：无论在层间 $QK^\top$ 归一化近似误差（联合 0.1051 vs. 仅 K 0.1120 vs. 仅 Q 0.1159）还是 50% 压缩的困惑度与准确率上，同时考虑 Q 和 K 都稳定优于单侧筛选，且压缩越激进差距越大。
- **极简前向能量击败高开销梯度/注意力准则**：不需要反向传播和显式 $O(S^2)$ 注意力矩阵的 $E_m$ 在校准速度、显存和最终质量三方面全面胜出，说明抓住 RoPE 旋转对误差上界比复杂的梯度估计更稳健。
- **与 Token 驱逐和量化的正交组合性**：在 Qwen2.5-7B 上将 75% RACE 叠加在 50% 缓存的 H2O、SnapKV 和 4-bit KIVI 之上（总缓存降至 37.5%），三者均可获得额外 25% 的显存与特征维 FLOPs 削减；其中与 KIVI 量化的互补性最好（5 任务平均准确率从 0.702 仅降至 0.678，PPL 从 15.70 升至 16.58），而先驱逐 Token 后再压头维度的叠加退化略大。
- **预训练架构启示（更少、更宽的注意力头）**：在从零预训练的三个约 245M 参数模型中（宽头 $4\times 256$、标准 $8\times 128$、窄头 $16\times 64$），未压缩时困惑度相当，但在 RACE 激进压缩下宽头模型显著更抗压，因为更宽的头暴露了更多可供挑选的 RoPE 旋转对。
- **校准集分布影响温和**：用下游同分布数据校准相比通用 FineWeb-Edu 最多带来约 5.4% 增益，但多数任务差异在 6% 以内，通用 FineWeb-Edu 已足够稳健。

## 亮点与洞察
- **把工程痛点抽象为清晰的代数充要条件**：以往头降维工作常把「与 RoPE 不兼容」当作只能靠运行时重构或定制算子硬扛的既成事实，本文通过 Theorem 1 直接刻画了坐标选择与 RoPE 可交换的充要条件（完整旋转对），一举打通了「压缩缓存 = 降低 FLOPs = 复用标准算子」的闭环。
- **正交保范带来的「前/后 RoPE 等价性」**：由于二维旋转不改变 Frobenius 范数，联合能量 $E_m$ 既严格控制了后 RoPE 乘积误差的理论可分离上界，又可以在前 RoPE 或后 RoPE 空间零差异地前向统计，理论优雅且实现零负担。
- **对大模型预训练架构的反向指导**：实验证明在总注意力宽度不变时，「少头宽维（fewer, wider heads）」在部署期后训练头降维时显著占优，这一思路可迁移到需要面向边缘或超长上下文弹性裁剪的预训练模型设计中。

## 局限与展望
- **激进压缩仍依赖轻量微调恢复**：在 50% KV 缓存保留率下，不经过 1M tokens KL 蒸馏的直接折叠模型（w/o FT）困惑度会出现明显上升，意味着 2× 以上的纯零训练压缩仍有待突破。
- **静态均匀压缩分配**：当前 RACE 对各层、各 KV 头采用固定的目标维度 $r_k, r_v$，尚未像 MatryoshkaKV 或 STAR-KV 那样根据各层/各头的能量谱分布做异构秩分配（heterogeneous rank allocation）。
- **仅限于坐标选择族**：为了与标准 RoPE 可交换，Q/K 压缩被限制在二值坐标选择而非更一般的块对角正交旋转；未来可探索在相同频率或近似频率分组内结合可学习的轻量旋转/重参数化，进一步逼近低秩投影的表达力上限。

## 相关工作与启发
- **vs PALU / EigenAttention**: 它们通过对权重或激活做稠密低秩分解压缩 KV 缓存，但因低秩基与 RoPE 不交换，解码时必须重构全维 Key（导致 Decode FLOPs 飙升至 11×–22× 且常需定制算子）；RACE 用 RoPE 对齐的完整旋转对选择实现原生低维计算，在零重构和标准算子下取得相近甚至更优的困惑度与长上下文得分。
- **vs RAP (Xin et al., 2026)**: 同期工作 RAP 同样得到 RoPE 对齐的原生低维注意力架构，但它从结构化参数剪枝出发，依赖反向传播和任务损失计算仅基于 $W_K$ 的经验 Fisher 分数；RACE 从受约束 AMM 出发，采用纯前向、无任务损失的联合 Q/K 激活能量，在所有模型与压缩比下稳定领先 RAP，且校准更快、显存更省。
- **vs Thin Keys (Yao et al., 2026)**: Thin Keys 同样避免 Key 重构但保留全维 Value，且仅单侧选择，导致 75% 缓存上限且精度大幅崩塌；RACE 联合筛选 Q/K 并对 Value 做 SVD 折叠，在更低缓存下保持高可用质量。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从受约束 AMM 视角给出 RoPE 兼容坐标选择的充要条件与联合能量上界，理论简洁有力，但坐标选择和 V 侧 SVD 本身较为直观。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大模型家族、15 项零样本与 16 项 LongBench、256K 实测系统指标、与 Token 驱逐/量化的组合实验以及从零预训练的头宽分析，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象清晰、数学推导严谨、附录 FLOPs 分析与实现细节完整透明。
- 价值: ⭐⭐⭐⭐⭐ 无需定制算子即可同时削减 KV 缓存、注意力参数与长上下文推理 FLOPs，工程落地门槛极低，实用价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICLR 2027\] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)
- [\[ICLR 2027\] BasisKV: Value Latents for Communication and Key Routing](basiskv_value_latents_for_communication_and_key_routing.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ACL 2025\] Boosting Long-Context Information Seeking via Query-Guided Activation Refilling](../../ACL2025/llm_efficiency/boosting_long-context_information_seeking_via_query-guided_activation_refilling.md)

</div>

<!-- RELATED:END -->
