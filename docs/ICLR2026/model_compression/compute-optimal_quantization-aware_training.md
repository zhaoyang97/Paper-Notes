---
title: >-
  [论文解读] Compute-Optimal Quantization-Aware Training
description: >-
  [ICLR 2026][模型压缩][量化感知训练] 本文通过 757 组 QAT 实验（86M-2.2B 参数，1-6 bit）发现：QAT 的最优训练比例随总计算量增长而增大（与先前认为固定 10% 的结论相反），并提出 tokens-per-parameter-byte 统计量和新的 loss scaling law 来精确预测最优 QAT 分配策略和最终损失。
tags:
  - "ICLR 2026"
  - "模型压缩"
  - "量化感知训练"
  - "Scaling Law"
  - "计算最优分配"
  - "tokens-per-parameter-byte"
  - "低比特量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/model_compression/compute-optimal_quantization-aware_training/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/model_compression/compute-optimal_quantization-aware_training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Compute-Optimal Quantization-Aware Training

**会议**: ICLR 2026  
**arXiv**: [2509.22935](https://arxiv.org/abs/2509.22935)  
**代码**: 无  
**领域**: 模型压缩 / LLM效率  
**关键词**: 量化感知训练, Scaling Law, 计算最优分配, tokens-per-parameter-byte, 低比特量化  
**网页版**: [https://papernotes.org/ICLR2026/model_compression/compute-optimal_quantization-aware_training/](https://papernotes.org/ICLR2026/model_compression/compute-optimal_quantization-aware_training/)  

## 一句话总结
本文通过 757 组 QAT 实验（86M-2.2B 参数，1-6 bit）发现：QAT 的最优训练比例随总计算量增长而增大（与先前认为固定 10% 的结论相反），并提出 tokens-per-parameter-byte 统计量和新的 loss scaling law 来精确预测最优 QAT 分配策略和最终损失。

## 研究背景与动机

**领域现状**：QAT 是训练高质量量化模型的主流方法，通常采用"先全精度（FP）训练→再 QAT 微调"的两阶段流程。Liu et al. (2025) 建议 QAT 阶段占总训练步数的 10%。

**现有痛点**：
   - 先前关于"10%最优"的结论在有限计算预算下得出，未验证是否在更大规模下成立
   - PTQ 引入的量化误差随预训练数据量增长而增大（Kumar et al.），暗示 FP-QAT 分配应与规模相关
   - 现有 QAT scaling law（Chen et al.）将 Dfp=0（从头开始 QAT），不处理"FP→QAT"的两阶段场景
   - 没有跨 bit-width 的统一 scaling law

**核心矛盾**：QAT 步数太少→模型无法适应低精度；QAT 步数太多→压缩 FP 阶段→用噪声梯度训练太久。随着总计算量增长，这个平衡点如何变化？

**本文目标**
   - 最优 QAT fraction 如何随模型大小、总 token 数、bit-width 变化？
   - 能否用一个统一的 scaling law 预测所有配置下的最终损失？
   - 能否进一步优化训练流程（如合并 cooldown 和 QAT）？

**切入角度**：引入 tokens-per-parameter-byte $S = D/(N \cdot B/8)$ 作为统一的缩放变量——它同时编码了模型大小、数据量和量化精度的信息。

**核心 idea**：QAT 的最优时间分配不是固定的 10%，而是随 tokens-per-parameter-byte 增长的函数，可用一个统一 scaling law 精确建模。

## 方法详解

### 整体框架
低比特量化模型的标准训法是两阶段：先做全精度（full-precision, FP）训练（$D_{fp}$ tokens），再切到量化感知训练（QAT，$D_{qat}$ tokens），总计 $D_{total} = D_{fp} + D_{qat}$。整篇围绕一个问题展开：给定模型规模 $N$、总 token 预算 $D_{total}$、量化位宽 $B$，最优的 QAT 比例 $f^* = D_{qat}^*/D_{total}$ 到底是多少，它又怎么随规模变化？

本文不改训练算子，而是把这个分配问题做成可预测的：第一步先找到把 $N,D,B$ 揉成一维的缩放变量 tokens-per-parameter-byte（设计 1），用它直接拟合出最优比例的闭式公式（设计 2）；第二步再退一步，把整条 loss 曲线建成一个跨规模、跨位宽的统一 scaling law（设计 3），从中同时反推最优比例和最终损失；最后给训练流程一个实用改进——把学习率 cooldown 和 QAT 融合起来跑（设计 4）。前两个设计回答"该花多少做 QAT"，第三个把答案推广到"最终能到多少 loss"，第四个则在不加预算的前提下省掉一段冗余计算。

### 关键设计

**1. Tokens-per-Parameter-Byte 统计量：找一个把模型大小、数据量、精度三者揉成一维的缩放变量**

最优 QAT fraction 到底该随什么变化？直觉上它同时受模型大小 $N$、总数据量 $D$、量化位宽 $B$ 三个因素牵制，如果各自单列就很难看出统一规律。本文把这三者合并成一个量：$S_{total} = D_{total}/(N \cdot B/8)$，即用量化后的字节数 $N \cdot B/8$ 去归一化训练 token 数。这个变量同时编码了三种"难量化"的方向——大模型更容易量化（$N$ 大 → $S$ 小），低 bit 更难量化（$B$ 小 → $S$ 大），训练更久也更难量化（$D$ 大 → $S$ 大）。它有效的证据很直接：在普通 token 坐标下，不同 bit-width 的最优点四散分布；换到 tokens-per-parameter-byte 坐标后（图 2），各 bit-width 的最优点几乎落在同一条线上，说明这才是支配 QAT 分配的真正自变量。

**2. 最优 QAT Fraction 预测：把"该花多少比例做 QAT"压成一个单参数公式**

有了 $S_{total}$ 这个对的变量，预测最优分配就只剩拟合一条曲线。本文观察到 $S_{total}$ 与最优 $S_{qat}$ 在对数坐标下近似线性，再叠加 $D_{qat} \leq D_{total}$ 这个物理约束，得到闭式预测：

$$\hat{f}(D_{total}, N, B) = \frac{\exp(\log S_{total} - a/\log S_{total})}{S_{total}}$$

整条曲线只有 $a=6.7297$ 一个待拟合参数，却能在全部配置上把最优 fraction 预测到 MAE 仅 0.091。这意味着给定算力预算和位宽，可以直接算出该把多少 token 留给 QAT，不必每个规模都重新扫一遍。

**3. 统一 Loss Scaling Law：跨模型大小、token 数、bit-width 一次性预测最终损失**

光预测分配比例还不够，工程上更想直接预测"最终能到多少 loss"。本文在 Chinchilla 框架上加一个 QAT 感知的惩罚项 $\delta$：

$$L = \text{Chinchilla-like} + \delta(N, D_{qat}, D_{fp}, B)$$

惩罚项 $\delta$ 被拆成三块、各自对应一种误差来源：**不可约 QAT 误差** $\theta \cdot 2^{-\kappa B}$ 是位宽决定的精度下限，bit 越低这一项越大；**纯 QAT 惩罚** $\frac{\phi \cdot 2^{-\chi B}}{N^\psi \cdot S_{qat}^\omega}$ 刻画 QAT 步数不够时残留的误差；**FP/QAT 交互项** $\frac{\lambda \cdot 2^{-\mu B}}{N^\nu \cdot S_{fp}^\xi \cdot S_{qat}^\rho}$ 则惩罚 FP 阶段拖得太长、反而让后续量化更困难。这套设计的关键好处是修掉了旧 scaling law 的一个硬伤——旧公式在 $D \to \infty$ 时 loss 反而发散到无穷，不合理；这里所有惩罚项都随 $S$ 增大而衰减，保证 loss 最终收敛。757 个实验点拟合后，它能同时准确预测最优 fraction 和最终 loss。

**4. Cooldown + QAT 融合：把学习率衰减和 QAT 叠在一起跑，省掉一段白练的 FP 更新**

标准流程是 FP 训练 → cooldown 学习率衰减 → 再开 QAT，但 cooldown 段那些 FP 更新对最终的量化模型其实价值不大。本文的做法是从 FP 阶段的最高学习率处就直接切入 QAT，让学习率衰减和 QAT 微调同时进行，而不是等 cooldown 全部跑完再开始。这样在不增加总 token 数的前提下消除了一段冗余计算，实测能达到甚至超过标准 FP+cooldown+QAT 方案。

### 损失函数 / 训练策略
- QAT 使用 straight-through estimator 处理量化操作的不可导性
- 757 组实验覆盖 86M-2.2B 模型、1/2/4/6-bit、2.3B-1.4T tokens
- Huber loss + 梯度下降拟合 scaling law 参数

## 实验关键数据

### 主发现：最优 QAT Fraction 随规模增长

| 模型大小 | 总 tokens | 2-bit 最优 f* | 4-bit 最优 f* | 6-bit 最优 f* |
|---------|----------|-------------|-------------|-------------|
| 86M | 短 | ~10% | ~8% | ~5% |
| 86M | 长 | ~40% | ~25% | ~15% |
| 396M | 中 | ~25% | ~15% | ~10% |
| 759M | 长 | ~30%+ | ~20% | ~12% |

### Scaling Law 预测精度

| 预测对象 | 误差 |
|---------|------|
| 最优 QAT fraction (直接拟合) | MAE = 0.091 |
| Loss scaling law (757 实验) | 准确预测所有配置 |
| 跨 bit-width 最优选择 | 正确预测 |
| Cooldown+QAT 融合 vs 标准 | 达到或超越标准方案 |

### 关键发现
- **推翻"10%通适"结论**：在大计算量下，最优 QAT fraction 可达 30-40%（低 bit）
- **低 bit 需要更多 QAT**：2-bit 比 6-bit 在相同规模下需要更多 QAT 步数
- **大模型更容易量化**：相同 $D_{total}$ 下，大模型需要更少的 QAT fraction
- **Cooldown 融合有效**：在不增加总 token 数的前提下，融合方案达到或超越标准 FP+QAT
- **4-bit QAT 最具性价比**：在大多数内存约束下，4-bit 在 loss 和内存之间最优

## 亮点与洞察
- **tokens-per-parameter-byte 是极巧妙的统一变量**：一个量就同时编码了模型大小、数据量和精度——不同配置在此坐标下呈现统一规律。这种"找对的变量"的方法论值得借鉴。
- **推翻先前结论的方法论价值**：通过更大规模的系统性实验证明先前的结论是局部的——这在 scaling law 研究中是常见且重要的工作。
- **Scaling law 的工程实用性**：拟合 757 个实验后，可以直接回答"给定计算预算和内存约束，应该用多少 bit 的量化、花多少比例做 QAT"——对大规模训练计划有直接指导价值。

## 局限与展望
- 仅测试到 2.2B 参数，未在 7B+ 大模型上验证
- 仅考虑 weight quantization，未涉及 activation quantization
- Scaling law 有 15+ 个可拟合参数，可能存在过拟合风险
- cooldown+QAT 融合的学习率调度策略较简单，可能有更优的调度方案
- 未考虑 MoE 架构、不同数据质量等变量

## 相关工作与启发
- **vs Chen et al. (2025b)**: 他们的 QAT scaling law 仅管从头训练（$D_{fp}=0$）且每个 bit-width 单独拟合；本文统一处理 FP→QAT 且跨 bit-width
- **vs Kumar et al. (2025)**: 他们发现 PTQ 误差随数据量增长——本文在 QAT 场景下验证了类似趋势，并给出了如何应对的方案
- **vs Chinchilla**: 本文的 scaling law 在 Chinchilla 框架上加入 QAT 感知项，是 Chinchilla 在量化训练场景的自然推广

## 评分
- 新颖性: ⭐⭐⭐⭐ 推翻已有结论+提出统一scaling law，但方法论并非全新
- 实验充分度: ⭐⭐⭐⭐⭐ 757组实验，多模型大小/bit-width/token数，工程量巨大
- 写作质量: ⭐⭐⭐⭐⭐ 图表设计精美，逻辑推导清晰，变量选择有充分动机说明
- 价值: ⭐⭐⭐⭐⭐ 对LLM量化训练的实际计划有直接指导价值，Apple出品质量保证

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs](towards_quantization-aware_training_for_ultra-low-bit_reasoning_llms.md)
- [\[ICLR 2026\] Post-Training Quantization for Video Matting](post-training_quantization_for_video_matting.md)
- [\[ICLR 2026\] SliderQuant: Accurate Post-Training Quantization for LLMs](sliderquant_accurate_post-training_quantization_for_llms.md)
- [\[ICLR 2026\] Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs](optimal_brain_restoration_for_joint_quantization_and_sparsification_of_llms.md)
- [\[ICLR 2026\] Dataset Distillation as Pushforward Optimal Quantization](dataset_distillation_as_pushforward_optimal_quantization.md)

</div>

<!-- RELATED:END -->
