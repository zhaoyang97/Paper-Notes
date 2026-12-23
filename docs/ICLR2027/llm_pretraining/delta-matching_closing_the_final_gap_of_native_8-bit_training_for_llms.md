---
title: >-
  [论文解读] Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs
description: >-
  [ICLR 2027][预训练][FP8 训练] 本文揭示了原生 FP8 注意力训练失败的根因——FlashAttention 复用前向保存输出的反向行修正快捷方式在量化下产生「陈旧 $\delta$（Stale Delta）」并破坏 Softmax 梯度的零行和不变式，进而提出 Delta-Matching，利用未量化概率与 FP8 反向操作数的 FP32 乘积直接重构行修正项，在全部七个注意力核心矩阵乘法均采用原生分块缩放 FP8 的条件下，跨架构、跨规模与长上下文扩展阶段全面追平 BF16/FP32 混合精度训练。
tags:
  - "ICLR 2027"
  - "预训练"
  - "FP8 训练"
  - "低精度注意力"
  - "Softmax 反向传播"
  - "数值一致性"
  - "大语言模型预训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs

**会议**: ICLR 2027  
**arXiv**: [2609.37852](https://arxiv.org/abs/2609.37852)  
**OpenReview**: [https://openreview.net/forum?id=P5WG3ugXiS](https://openreview.net/forum?id=P5WG3ugXiS)  
**领域**: 预训练  
**关键词**: FP8 训练, 低精度注意力, Softmax 反向传播, 数值一致性, 大语言模型预训练  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/](https://papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/)  

## 一句话总结
本文揭示了原生 FP8 注意力训练失败的根因——FlashAttention 复用前向保存输出的反向行修正快捷方式在量化下产生「陈旧 $\delta$（Stale Delta）」并破坏 Softmax 梯度的零行和不变式，进而提出 Delta-Matching，利用未量化概率与 FP8 反向操作数的 FP32 乘积直接重构行修正项，在全部七个注意力核心矩阵乘法均采用原生分块缩放 FP8 的条件下，跨架构、跨规模与长上下文扩展阶段全面追平 BF16/FP32 混合精度训练。

## 研究背景与动机
在 Hopper 与 Blackwell 等新一代 GPU 上，FP8 Tensor Core 的峰值算力约为 BF16 的两倍，是加速大语言模型（LLM）预训练与降低显存占用的关键路径。当前主流低精度训练系统（如 FP8-LM、COAT、DeepSeek-V3、Ling-1T）已经能够稳定地量化训练状态存储，或将前向与反向的线性层投影与 FFN GEMM 全部迁入 FP8，但复杂度为 $O(N^2)$ 的注意力核心却仍普遍保留在更高精度。尽管针对推理的低精度注意力（如 SageAttention、FlashAttention-3 前向核）已十分成熟，但现有 FP8 训练核（如 cuDNN/TE FP8、SageBwd）在更大参数规模、大 batch 或长周期预训练中依然频繁出现损失抬升与下游性能塌陷。

这一瓶颈背后的核心矛盾在于：FlashAttention 为避免保存 $O(N^2)$ 注意力概率矩阵，在反向传播中采用保存前向输出 $O$ 的快捷方式计算行修正项 $\delta_i = \langle dO_i, O_i \rangle$，这在精确算术下与真实梯度严格等价；但在原生 FP8 训练中，前向与反向操作数分别量化，导致该快捷方式隐含的代数恒等式被破坏。已有研究（如 SageBwd 和针对 BF16 混合精度的分析）主要停留在亚十亿参数或短程训练区间，掩盖了随优化步数和模型规模放大的误差累积；而依赖 QK 归一化、移除位置编码（NoPE）、加大头维度或引入额外前向辅助输出等工程规避手段，要么只能推迟退化而无法消除性能鸿沟，要么牺牲部分注意力矩阵乘法的 FP8 加速或改变原有优化动力学。

本文从 Softmax 反向传播的数值不变量切入，证明前向与反向的量化不一致会直接产生「陈旧 $\delta$」，使分数梯度 $dS$ 违背零行和不变式，并在反向更新中对特定通道的 RMSNorm 增益施加持续定向放大，最终诱发注意力饱和与训练退化。**核心 idea：放弃复用前向保存输出的快捷方式，在反向传播中直接基于未量化的 FP32 重构概率与 FP8 反向操作数的 FP32 乘积计算匹配行修正项（Delta-Matching），在不改动模型架构、不增加额外前向输出且全部七个注意力核心矩阵乘法均保持原生 FP8 的前提下，严格恢复 Softmax 梯度的零行和不变式。**

## 方法详解

### 整体框架
Delta-Matching 面向原生分块缩放（block-scaled）E4M3 FP8 注意力训练，覆盖注意力核心全部 7 个矩阵乘法（前向 2 个：$QK^\top$、$PV$；反向 5 个：$QK^\top$ 重算、$dOV^\top$、$P^\top dO$、$dS^\top Q$、$dSK$）。前向传播采用在线分块 Softmax 编码，将查询、键、值按块量化为 FP8，保存 BF16 输出与 FP32 对数求和指数（LSE）；反向传播复用输入 FP8 编码与缩放因子，不直接读取前向输出 $O$ 计算行修正，而是先通过一个独立的匹配修正通道基于未量化 FP32 概率与 FP8 反向操作数乘积计算精确匹配的 $\delta^{\mathrm{matched}}$，再将其送入分数梯度计算与分块量化阶段，最终完成 $dV$、$dK$、$dQ$ 三个梯度的 FP8 矩阵乘法计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Q, K, V 与上游梯度 dO<br/>分块量化为 E4M3 FP8 + FP32 缩放因子"] --> B["前向在线分块 FP8 注意力<br/>保存 FP32 LSE 与 BF16 输出"]
    B --> C["零行和不变式违背诊断<br/>弃用保存输出快捷方式，消除概率与梯度量化失配"]
    C --> D["Delta-Matching 反向行修正<br/>用未量化 FP32 概率与 FP8 反向乘积计算匹配 δ"]
    D --> E["原生 FP8 反向梯度计算<br/>分块量化 dS，全 FP8 计算 dV, dK, dQ"]
    E --> F["输出 BF16 梯度 dQ, dK, dV"]
```

### 关键设计

**1. 零行和不变式违背诊断：揭示陈旧 $\delta$ 的双重量化误差来源与通道增益失控机制**

在精确算术下，Softmax 反向传播计算 $dS = P \odot (dP - \delta)$，其中 $\delta_i = \sum_j P_{ij} dP_{ij}$。由于注意力概率满足归一化 $\sum_j P_{ij} = 1$，分数梯度天然满足零行和不变式 $\sum_j dS_{ij} = 0$，这也是 Softmax 平移不变性的直接体现，同时保证了键梯度在每个通道上跨 token 求和为零。然而，朴素 FP8 注意力沿用 FlashAttention 的快捷方式 $\delta_i^{\mathrm{stale}} = \langle dO_i, \widehat{O}_i \rangle$，其中 $\widehat{O} = \widehat{P}\widehat{V}$ 来自前向 FP8 量化后的概率 $\widehat{P}$，而反向计算的 $\widehat{dP} = \widehat{dO}\widehat{V}^\top$ 使用量化后的 $\widehat{dO}$ 且在形成 $dS$ 时乘以未量化的 FP32 概率 $P$。作者推导证明，这种前向与反向的精度错位会产生非零的分数梯度行和残差：

$$\sum_{j} dS_{ij}^{\mathrm{stale}} = \sum_{k} \widehat{dO}_{ik}\Big(\sum_{j}(P_{ij} - \widehat{P}_{ij})\widehat{V}_{jk}\Big) + \sum_{k}(\widehat{dO}_{ik} - dO_{ik})\Big(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\Big)$$

该分解清晰指出了两个独立误差源：前向与反向概率表示不一致带来的「概率量化误差」，以及快捷方式使用 BF16 $dO$ 而反向矩阵乘法使用 FP8 $\widehat{dO}$ 带来的「梯度量化误差」。仅把快捷方式中的 $dO$ 替换为量化后的 $\widehat{dO}$（即 Consistent $dO$）只能消除第二项，第一项依然存在并持续损伤训练。更重要的是，行和残差 $\varepsilon_i = \sum_j dS_{ij}^{\mathrm{stale}}$ 等价于在正确梯度上叠加了偏移项 $\varepsilon_i P_{ij}$：当 $\varepsilon_i < 0$ 时偏置推动注意力行变尖锐，当 $\varepsilon_i > 0$ 时推动其变平坦。尽管跨行残差近似抵消，但在通道维度上并不会抵消——受尖锐行偏爱的特定通道会受到持续正向的键 RMSNorm 增益推力，在优化过程中滚雪球式放大，最终少数通道可占据受影响层 $\sum_c (g_{q,c} g_{k,c})^2$ 的 99% 以上，诱发 Softmax 饱和与训练崩坏。

**2. Delta-Matching 反向行修正：在全 FP8 矩阵乘法下唯一且严格地恢复零行和不变式**

为了在不退回高精度矩阵乘法、也不引入额外前向辅助输出的前提下根除陈旧 $\delta$，本文在反向传播中直接基于当前反向阶段实际使用的操作数构造行修正项。给定归一化后的未量化 FP32 重构概率 $P$ 与由 FP8 操作数经 FP32 累加得到的 $\widehat{dP} = \widehat{dO}\widehat{V}^\top$，要求 $dS_{ij} = P_{ij}(\widehat{dP}_{ij} - c_i)$ 满足零行和条件 $\sum_j dS_{ij} = 0$，可唯一确定行修正项为：

$$\delta_i^{\mathrm{matched}} = \sum_j P_{ij} \widehat{dP}_{ij}$$

具体实现时，反向传播新增一个独立的匹配修正通道：利用前向保存的 FP32 LSE 与复用的 FP8 查询、键编码及缩放因子，在 FP32 中按块重构未量化的注意力概率 $P$，同时用 FP8 Tensor Core 计算 $\widehat{dO}\widehat{V}^\top$ 并在 FP32 中应用缩放得到 $\widehat{dP}$，按 32 个键为一组在 FP32 中归约 $P \odot \widehat{dP}$ 并用 FP64 累加器汇总，最终将 $\delta^{\mathrm{matched}}$ 存为 FP32。这样彻底脱离了前向保存输出 $O$（同时规避了 BF16 输出存储舍入误差），将 $dS$ 量化前的行和残差中位数从 $1.1\times 10^{-2}$–$4.7\times 10^{-2}$ 压低至 FP32 舍入级别的 $1.4\times 10^{-7}$–$7.1\times 10^{-7}$；即便在后续对 $dS$ 进行 FP8 量化后，陈旧 $\delta$ 的残差仍比 Delta-Matching 大 5.3–6.3 倍。

**3. 原生分块缩放 FP8 反向核与周期性 FP32 提升：兼顾全 8-bit 精度与数值稳定**

Delta-Matching 使全部七个注意力核心矩阵乘法均能以 E4M3 FP8 运行，但要同时保证长序列训练稳定与可观吞吐，核函数在量化粒度与累加策略上做了精细配合。前向与反向共享基于块绝对最大值 $\max|X|/448$ 的 E4M3 量化编码与 FP32 缩放因子，并在量化前对键按序列位置做通道均值中心化（采用直通梯度），查询则预先乘以注意力缩放系数 $D^{-1/2}$。针对 FP8 Tensor Core 内部累加精度有限的问题，长序列归约采用周期性提升机制，在固定窗口（如 $P V$ 256/128 键、$dV$ 512 查询行、$dK$ 64 查询行、$dQ$ 512 键）将部分和提升至独立的 FP32 累加器，防止长程累加漂移。对于分数梯度 $dS$，核函数按 $64\times 128$（头维 128）或 $64\times 64$（头维 256）分块量化为 E4M3 并附带动态底限保护的块缩放因子 $\psi$，以供后续 $dK$ 与 $dQ$ 的全 FP8 矩阵乘法使用。尽管多出一次行修正重算通道（使反向耗时比陈旧 $\delta$ 核增加约 21%–28%），该核在 H100 上前向+反向总吞吐仍高于 Hopper 优化的 BF16 FlashAttention-3，且在头维 128 下达到 cuDNN/TE FP8 的 1.05 倍。

### 损失函数 / 训练策略
实验采用标准自回归交叉熵预训练目标。主实验基于 1.67B 参数的 GDN/GQA 混合架构（18 层 Gated DeltaNet + 6 层 GQA，16 个查询头、4 个 KV 头、头维 128，默认启用 QK RMSNorm 与 1/4 头维 RoPE），在 8K 上下文长度下使用 30B Nemotron-CC token 预训练，每组配置均跑 2 个初始化随机种子。对比基准为 BF16/FP32 混合精度注意力（配 FP8 FFN），而全 FP8 配置同时将注意力核心全部 7 个矩阵乘法与注意力投影、FFN GEMM 量化为 FP8，但保留 RMSNorm、嵌入层、非线性激活与优化器状态为高精度。除默认的 AdamW 外，作者还在单种子全量训练上验证了 Muon 优化器（隐藏层矩阵用 Muon，QK 归一化增益等其余参数用 AdamW），并开展了从 8K 到 64K（28,000 步、峰值学习率 $8\times 10^{-4}$）的长上下文继续预训练实验。

## 实验关键数据

### 主实验
主实验在 1.67B GDN/GQA 默认配置及三种注意力变体（NoPE、去除 QK-norm、头维 256）上，对比了 BF16/FP32 混合精度、cuDNN/TE FP8、Naive FP8（陈旧 $\delta$）、Consistent $dO$ 与 Delta-Matching（两随机种子均值 $\pm$ 标准误，下游任务为百分比，CS9 为 9 项常识推理基准均值）：

| 配置 | 方法 | Validation CE ↓ | RULER-4K ↑ | RULER-8K ↑ | Extraction ↑ | TriviaQA ↑ | MMLU ↑ | CS9 ↑ |
|------|------|-----------------|------------|------------|--------------|------------|--------|-------|
| Default | BF16/FP32 MP | 1.4178 ± 0.0004 | 61.5 ± 3.0 | 52.3 ± 2.3 | 65.7 ± 2.0 | 15.5 ± 0.2 | 35.4 ± 1.4 | 58.8 ± 0.2 |
| Default | cuDNN/TE FP8 | 1.6105 ± 0.0600 | 38.8 ± 3.9 | 31.0 ± 3.9 | 57.4 ± 1.9 | 7.0 ± 1.9 | 28.5 ± 1.0 | 53.2 ± 1.5 |
| Default | Naive FP8 (Stale Delta) | 1.8970 ± 0.0296 | 24.8 ± 0.3 | 19.8 ± 2.1 | 44.7 ± 2.8 | 2.7 ± 0.1 | 26.3 ± 0.1 | 47.0 ± 0.9 |
| Default | Naive FP8 (Consistent $dO$) | 1.4667 ± 0.0175 | 54.4 ± 3.0 | 43.2 ± 2.3 | 63.6 ± 2.1 | 12.9 ± 0.8 | 33.0 ± 0.5 | 57.3 ± 0.5 |
| Default | **Delta-Matching (ours)** | **1.4162 ± 0.0006** | **61.4 ± 1.2** | **47.8 ± 0.5** | **68.0 ± 0.5** | **15.6 ± 0.2** | **34.0 ± 0.7** | **59.0 ± 0.2** |
| NoPE | BF16/FP32 MP | 1.4210 ± 0.0000 | 58.0 ± 3.0 | 51.0 ± 2.6 | 65.4 ± 0.8 | 16.0 ± 0.4 | 35.2 ± 0.4 | 58.5 ± 0.1 |
| NoPE | Naive FP8 (Stale Delta) | 1.6572 ± 0.0973 | 38.2 ± 2.7 | 29.3 ± 2.7 | 53.3 ± 2.7 | 6.3 ± 1.8 | 28.9 ± 1.9 | 51.8 ± 2.7 |
| NoPE | **Delta-Matching (ours)** | **1.4216 ± 0.0021** | **58.6 ± 1.1** | **49.7 ± 1.4** | **64.7 ± 0.1** | **15.7 ± 0.1** | **32.7 ± 1.2** | **58.9 ± 0.2** |
| No QK-norm | BF16/FP32 MP | 1.4214 ± 0.0012 | 58.5 ± 1.9 | 46.5 ± 5.2 | 65.7 ± 0.0 | 16.1 ± 0.3 | 35.0 ± 0.7 | 59.1 ± 0.2 |
| No QK-norm | Naive FP8 (Stale Delta) | 训练发散 | — | — | — | — | — | — |
| No QK-norm | **Delta-Matching (ours)** | **1.4208 ± 0.0014** | **60.5 ± 0.6** | **50.3 ± 0.4** | **64.7 ± 0.9** | **15.9 ± 0.0** | **34.5 ± 1.4** | **58.9 ± 0.5** |
| Head 256 | BF16/FP32 MP | 1.4135 ± 0.0003 | 62.9 ± 1.6 | 52.8 ± 2.1 | 66.2 ± 2.4 | 16.4 ± 0.2 | 36.0 ± 0.2 | 59.4 ± 0.8 |
| Head 256 | Naive FP8 (Stale Delta) | 2.0709 ± 0.0289 | 11.5 ± 0.2 | 7.7 ± 0.7 | 29.6 ± 3.4 | 1.4 ± 0.0 | 26.1 ± 0.2 | 44.0 ± 0.4 |
| Head 256 | **Delta-Matching (ours)** | **1.4146 ± 0.0014** | **62.3 ± 1.2** | **53.9 ± 2.9** | **66.9 ± 0.8** | **16.1 ± 0.2** | **34.9 ± 1.7** | **58.9 ± 0.2** |

### 消融实验
下表汇总参数规模扩展（0.569B vs 5.289B GDN/GQA）、跨混合架构（1.67B GDN/MLA、KDA/GQA、Mamba-2/GQA）以及 8K→64K 长上下文扩展的核心对比，体现陈旧 $\delta$ 的尺度放大规律与 Delta-Matching 的普适性：

| 维度 / 架构 | 方法 | Validation CE ↓ | RULER-8K ↑ | CS9 ↑ | 说明 |
|-------------|------|-----------------|------------|-------|------|
| 0.569B GDN/GQA | BF16/FP32 MP | 1.5233 ± 0.0005 | 37.8 ± 0.4 | 54.7 ± 0.1 | 亚十亿规模下陈旧 $\delta$ 退化较轻 |
| 0.569B GDN/GQA | Naive FP8 (Stale Delta) | 1.5399 ± 0.0144 | 40.6 ± 1.1 | 53.8 ± 0.6 | CE 仅高 0.0166，易掩盖隐患 |
| 0.569B GDN/GQA | **Delta-Matching** | **1.5228 ± 0.0015** | **38.2 ± 0.8** | **54.6 ± 0.0** | 与 BF16/FP32 持平 |
| 5.289B GDN/GQA | BF16/FP32 MP | 1.3349 ± 0.0011 | 53.5 ± 1.8 | 63.1 ± 0.1 | 大规模参考基线 |
| 5.289B GDN/GQA | Naive FP8 (Stale Delta) | 1.9327 ± 0.0349 | 16.3 ± 5.8 | 45.4 ± 0.3 | 规模放大后彻底塌陷（CE +0.5978） |
| 5.289B GDN/GQA | **Delta-Matching** | **1.3374 ± 0.0005** | **58.6 ± 0.1** | **62.0 ± 0.4** | CE 差距仅 0.0025，RULER 反超参考 |
| 1.67B GDN/MLA | BF16/FP32 MP | 1.4178 ± 0.0032 | 47.4 ± 0.1 | 59.2 ± 0.0 | MLA 混合架构参考 |
| 1.67B GDN/MLA | Naive FP8 (Stale Delta) | 1.9268 ± 0.0844 | 18.9 ± 5.3 | 46.0 ± 1.3 | CE 暴涨 0.5090 |
| 1.67B GDN/MLA | **Delta-Matching** | **1.4181 ± 0.0024** | **50.0 ± 1.7** | **59.2 ± 0.3** | CE 差距仅 0.0003 |
| 1.67B KDA/GQA | BF16/FP32 MP | 1.3994 ± 0.0004 | 50.0 ± 2.3 | 60.2 ± 0.3 | KDA 混合架构参考 |
| 1.67B KDA/GQA | Naive FP8 (Stale Delta) | 1.8224 ± 0.1100 | 22.9 ± 9.2 | 48.5 ± 2.2 | CE 暴涨 0.4230 |
| 1.67B KDA/GQA | **Delta-Matching** | **1.3988 ± 0.0001** | **50.7 ± 2.2** | **60.0 ± 0.1** | 全面追平 BF16/FP32 |
| 1.67B Mamba-2/GQA | Naive FP8 (Stale Delta) | 1.4191 ± 0.0024 | 49.0 ± 1.3 | 58.2 ± 0.4 | 表面收敛但末层增益乘积达 404.1（参考 4.4） |
| 1.67B Mamba-2/GQA | **Delta-Matching** | **1.4152 ± 0.0004** | **48.0 ± 0.6** | **58.4 ± 0.6** | 增益乘积恢复至 4.2，彻底消除隐性畸变 |

在 8K→64K 上下文扩展中（Table 4），BF16/FP32、cuDNN/TE FP8、Naive FP8 与 Delta-Matching 的 RULER-64K 得分分别为 46.0%、38.5%、40.1% 与 **45.6%**（且 cuDNN/TE 首个种子原始运行发散）；同时在约 19,000 步（20B token）之后陈旧 $\delta$ 的损失差距才突破 0.01，说明低学习率与短程训练容易掩盖累积误差。在替代方案消融中（Appendix C.4），引入额外 BF16 前向输出算 $\delta$ 仍留下 +0.0976 nats 的验证 CE 鸿沟；仿 SageBwd 仅将 $dP$ 保留在 BF16 虽能维持低损失（1.4175），但仍出现严重键增益失衡（部分层超过半数通道 $g_{k,c}>4$，最高达 27.1）且牺牲了一个注意力矩阵乘法的 FP8 加速。

### 关键发现
- **亚十亿规模与短程训练会系统性掩盖 FP8 隐患**：0.569B 模型上陈旧 $\delta$ 的验证 CE 差距仅 0.0166，通道增益几乎无异常增长；但在 1.67B 与 5.29B 下通道增益迅速失控且在 5.29B 上来得更早、跌幅更剧烈（CE 差达 0.5978），说明仅在百兆级模型验证低精度注意力核具有高度误导性。
- **损失收敛不等于内部动力学健康**：在 1.67B Mamba-2/GQA 与 2.58B 纯 GQA 模型上，陈旧 $\delta$ 的验证 CE 仅比参考高 0.0039 与 0.0064，但末层最大 QK 增益乘积分别飙升至 404.1（参考 4.4）与 878.9（参考 2.2），且 87%–89% 的增益能量集中于 6 个通道；遮蔽探针表明网络其它部分在被动代偿被破坏的注意力层，而在 Delta-Matching 下增益完全恢复正常。
- **结构与优化器干预均无法根治陈旧 $\delta$**：去除 QK 归一化会让陈旧 $\delta$ 直接发散，而保留 QK 归一化或启用 NoPE 只能减轻或推迟退化；将优化器从 AdamW 换为 Muon 后，陈旧 $\delta$ 依然造成 +0.4089 nats 的验证 CE 恶化，Delta-Matching 则以 $-0.00024$ nats 精准贴合 Muon BF16/FP32 参考。
- **核级吞吐已具实用价值**：在 H100 SXM 上，Delta-Matching 前向+反向吞吐在头维 128 达到 470.2 TFLOP/s（为 FA3 BF16 的 1.80 倍、cuDNN/TE FP8 的 1.05 倍），在头维 256（8/16 查询头）达到 479.5 / 477.7 TFLOP/s（为 FA3 BF16 的 1.07 / 1.03 倍），其中独立行修正通道仅引入约 21%–28% 的反向额外耗时。

## 亮点与洞察
- **从单个数学不变量精准切入并定位根因**：作者没有把 FP8 注意力崩溃笼统归咎于「量化噪声过大」，而是抓住 Softmax 反向传播的零行和不变式，严格推导出概率量化误差与梯度量化误差两项显式残差，将底层数值误差与宏观通道增益失控、注意力饱和串联成完整的因果链条。
- **以极简代数修正换取全 7-GEMM 原生 FP8**：Delta-Matching 仅通过按反向实际操作数重算行修正项 $\delta_i^{\mathrm{matched}} = \sum_j P_{ij} \widehat{dP}_{ij}$，就免除了前向辅助输出、架构修改和混合高精度保护，使注意力核心全部七个矩阵乘法真正统一到原生分块 FP8。
- **提出「内部动力学探针」作为低精度训练验收标准**：在 Mamba-2/GQA 与 2.58B 纯 GQA 上发现「低损失掩盖 400 倍增益畸变」的现象极具启发，表明未来设计或评测任何 FP8/FP4 训练方案时，除监控训练损失和下游指标外，应将 QK 增益集中度与梯度不变式残差纳入常规诊断指标。

## 局限与展望
- **系统级端到端优化尚未拉满**：当前行修正使用独立核通道完成，且基准计时剥离了输入量化与 autograd 封装开销，在头维 128 下仍慢于 cuDNN BF16（470.2 vs 503.6 TFLOP/s）；此外反向仍在通道间存储 $O(N^2)$ 的 FP8 $dS$ 块，未完全消除二次方中间显存。将修正通道融合进现有反向核并与相邻算子融合量化，是后续工程落地的关键方向。
- **超大规模与长程训练外推仍有待验证**：实验最大止步于 5.29B 参数和 30B 预训练 token，尚未验证数十亿至千亿规模、万亿 token 级训练中 Mamba-2/GQA 或纯 GQA 的隐性增益代偿何时会崩溃，也尚未建立预测退化起始步数与幅度的定量标度律。
- **仅保证 $dS$ 量化前的不变式且面向 FP8 范畴**：Delta-Matching 在后续将 $dS$ 量化为 FP8 后仍会引入微小带符号残差（$2.7\times 10^{-3}$–$3.4\times 10^{-3}$），且优化器验证仍以 AdamW 为主（Muon 仅测单配置单种子）；该方法能否平滑推广到 NVFP4/MXFP4 等 4-bit 注意力训练值得进一步探索。

## 相关工作与启发
- **vs FlashAttention-2/3 与 cuDNN/TE FP8**：FlashAttention 利用保存的前向输出 $O$ 省去一次反向归约，在 BF16/FP16 下效率极高，但 cuDNN/TE FP8 沿用这一思路在原生 FP8 下会因前反向操作数失配而大幅退化；Delta-Matching 放弃保存输出快捷方式，用可控的重算开销换取全 FP8 下的严格数值一致性。
- **vs Qiu & Yao (2026)（BF16 FlashAttention 失效分析）**：前作率先在亚十亿规模 GPT-2 的 BF16/FP32 混合精度训练中指出保存输出舍入误差并测试直接行修正；本文将该洞察推广到原生分块 FP8 的双重量化失配场景，给出了显式误差分解、大规模通道增益放大机制分析及跨架构/长上下文的完整验证。
- **vs SageBwd / SageAttention3 与 Attn-QAT**：SageBwd 通过将脆弱操作（如 $dP$）保留在更高精度来稳定小规模训练，Attn-QAT 则依赖前向假量化与额外辅助输出构造一致修正；本文证明保护 $dP$ 仍会留下严重增益失衡且损失吞吐，而额外 BF16 辅助输出无法消除反向操作数失配，Delta-Matching 在无需辅助输出和精度例外的前提下同时兼顾了数值稳定与全 8-bit 计算。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从零行和不变式违背精准揪出原生 FP8 注意力训练失败的隐蔽根因，并以简洁的 Delta-Matching 实现全 7-GEMM 原生 8-bit 稳定训练。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 569M–5.29B 规模、多种混合与纯注意力架构、注意力变体、AdamW/Muon 优化器及 8K→64K 上下文扩展，并配有严谨的增益与残差探针分析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导、机理可视化与受控实验环环相扣，对局限性与计时口径披露坦诚克制。
- 价值: ⭐⭐⭐⭐⭐ 扫清了迈向真正端到端 8-bit LLM 预训练的最后一块核心障碍，对未来 FP8/FP4 注意力核与底层训练框架设计具有直接指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Final-Model-Only Data Attribution with a Unifying View of Gradient-Based Methods](../../NeurIPS2025/llm_pretraining/final-model-only_data_attribution_with_a_unifying_view_of_gradient-based_methods.md)
- [\[CVPR 2025\] Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior](../../CVPR2025/llm_pretraining/bridging_the_vision-brain_gap_with_an_uncertainty-aware_blur_prior.md)
- [\[ICCV 2025\] Image Intrinsic Scale Assessment: Bridging the Gap Between Quality and Resolution](../../ICCV2025/llm_pretraining/image_intrinsic_scale_assessment_bridging_the_gap_between_quality_and_resolution.md)
- [\[NeurIPS 2026\] A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs](../../NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami.md)
- [\[ACL 2025\] Synthesizing Post-Training Data for LLMs through Multi-Agent Simulation](../../ACL2025/llm_pretraining/synthesizing_post-training_data_for_llms_through_multi-agent_simulation.md)

</div>

<!-- RELATED:END -->
