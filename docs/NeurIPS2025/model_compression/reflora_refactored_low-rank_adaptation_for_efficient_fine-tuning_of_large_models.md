---
title: >-
  [论文解读] RefLoRA: Refactored Low-Rank Adaptation for Efficient Fine-Tuning of Large Models
description: >-
  [NeurIPS 2025][模型压缩][LoRA] RefLoRA 通过在每次迭代中选择最优的低秩分解形式（最小化损失上界），解决了 LoRA 因分解不唯一性导致的权重更新不一致和不平衡问题，在几乎不增加计算开销的前提下加速收敛并提升微调性能。 1. 大模型微调成本高昂：LLM 参数量从数十亿到数万亿…
tags:
  - "NeurIPS 2025"
  - "模型压缩"
  - "LoRA"
  - "参数高效微调"
  - "低秩分解"
  - "矩阵重分解"
  - "大语言模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/model_compression/reflora_refactored_low-rank_adaptation_for_efficient_fine-tuning_of_large_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/model_compression/reflora_refactored_low-rank_adaptation_for_efficient_fine-tuning_of_large_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RefLoRA: Refactored Low-Rank Adaptation for Efficient Fine-Tuning of Large Models

**会议**: NeurIPS 2025  
**arXiv**: [2505.18877](https://arxiv.org/abs/2505.18877)  
**代码**: [zhangyilang/RefLoRA](https://github.com/zhangyilang/RefLoRA)  
**领域**: 模型压缩  
**关键词**: LoRA, 参数高效微调, 低秩分解, 矩阵重分解, 大语言模型  
**网页版**: [https://papernotes.org/NeurIPS2025/model_compression/reflora_refactored_low-rank_adaptation_for_efficient_fine-tuning_of_large_models/](https://papernotes.org/NeurIPS2025/model_compression/reflora_refactored_low-rank_adaptation_for_efficient_fine-tuning_of_large_models/)  

## 一句话总结

RefLoRA 通过在每次迭代中选择最优的低秩分解形式（最小化损失上界），解决了 LoRA 因分解不唯一性导致的权重更新不一致和不平衡问题，在几乎不增加计算开销的前提下加速收敛并提升微调性能。

## 背景与动机

1. **大模型微调成本高昂**：LLM 参数量从数十亿到数万亿，全参数微调对 GPU 内存和计算能力要求极高，普通用户和机构难以承受。
2. **LoRA 的低秩假设高效但性能有差距**：LoRA 假设权重增量为低秩矩阵 $\Delta W = AB^\top$，大幅减少可训参数量，但与全量微调仍有明显性能差距。
3. **低秩分解非唯一性引发问题**：给定 $AB^\top$，存在无穷多等价分解 $(AP, BP^{-\top})$，不同分解会导致不同的权重更新 $\Delta W$，造成训练不一致。
4. **初始化导致因子不平衡**：LoRA 标准初始化 $A_0 \sim \mathcal{N}(0, \sigma^2)$、$B_0 = 0$，使得首步 $A$ 梯度为零而 $B$ 梯度非零，产生严重的因子和梯度不平衡，拖慢早期收敛。
5. **现有改进方法代价过高**：LoRA-Pro 需要 $O(m^2r)$ 时间复杂度，LoRA-RITE 需要自定义梯度计算和矩估计，实现复杂且开销大。
6. **缺乏理论指导的最优分解选择**：此前工作虽认识到分解非唯一性问题，但未从优化角度系统地寻找最优分解形式。

## 方法详解

### 核心思想

RefLoRA 的核心是：在每一步优化前，将当前低秩因子 $(A_t, B_t)$ 重分解为最优形式 $(\tilde{A}_t, \tilde{B}_t)$，使得后续梯度下降产生的权重更新 $\Delta \tilde{W}_t$ 最小化损失上界。

### 分解空间的刻画

在满秩假设 $\text{rank}(A_t) = \text{rank}(B_t) = r$ 下，所有等价分解可参数化为：

$$(\tilde{A}_t, \tilde{B}_t) = (A_t P_t, B_t P_t^{-\top}), \quad P_t \in GL(r)$$

权重更新 $\Delta \tilde{W}_t$ 仅取决于对称正定矩阵 $S_t := P_t P_t^\top \in \mathbb{S}_{++}^r$，与 $P_t$ 的右奇异矩阵无关。

### 损失上界最小化

利用 Lipschitz 平滑性假设，对损失进行二次上界展开后进一步松弛，将 $\nabla \ell(W_t)$ 因子分离出来，得到仅依赖 $S_t$ 的优化目标：

$$\min_{S_t \in \mathbb{S}_{++}^r} \left( \|A_t S_t^{1/2}\|_F^2 + \|B_t S_t^{-1/2}\|_F^2 - \frac{1}{L\eta} \right)^2$$

### 闭式全局最优解

**定理 3** 给出全局最优 $S_t^* = \tilde{S}_t$（当学习率 $\eta$ 不太小时），其中 $\tilde{S}_t$ 是矩阵几何均值：

$$\tilde{S}_t = (A_t^\top A_t)^{-1/2} \left[ (A_t^\top A_t)^{1/2} B_t^\top B_t (A_t^\top A_t)^{1/2} \right]^{1/2} (A_t^\top A_t)^{-1/2}$$

### 与自适应优化器的兼容

为兼容 Adam 等优化器，RefLoRA 在梯度下降后执行"反向重分解"，将更新等价表达为带预条件矩阵的梯度下降：

$$A_{t+1} = A_t - \eta \nabla \ell(W_t) B_t \tilde{S}_t^{-1}, \quad B_{t+1} = B_t - \eta \nabla \ell(W_t)^\top A_t \tilde{S}_t$$

这消除了对矩估计器变换的需要，可直接使用标准 Adam。

### RefLoRA-S 简化版

将 $S_t$ 限制为标量 $s_t I_r$，最优标量为 $s_t^* = \|B_t\|_F / \|A_t\|_F$，时间复杂度降至 $O((m+n)r)$，空间仅 $O(1)$。

### 关键理论性质

- **平衡性**：$\tilde{A}_t^\top \tilde{A}_t = \tilde{B}_t^\top \tilde{B}_t$，消除因子不平衡
- **一致性**（定理 6）：对任意等价分解 $(A_t', B_t')$，RefLoRA 的权重更新 $\Delta \tilde{W}_t' = \Delta \tilde{W}_t$
- **黎曼优化视角**：RefLoRA 等价于商流形上关于特定黎曼度量的最速下降

## 实验关键数据

### GLUE 自然语言理解（DeBERTaV3-base, r=8）

| 方法 | 参数量 | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE | 平均 |
|------|--------|------|-------|------|-------|-----|------|------|-----|------|
| LoRA | 1.33M | 69.82 | 94.95 | 89.95 | 91.60 | 91.99 | 90.65 | 93.87 | 85.20 | 88.50 |
| DoRA | 1.33M | 70.85 | 95.79 | 90.93 | 91.79 | 92.07 | 90.29 | 94.10 | 86.04 | 88.98 |
| AdaLoRA | 1.27M | 71.45 | 96.10 | 90.69 | 91.84 | 92.23 | 90.76 | 94.55 | 88.09 | 89.46 |
| LoRA-RITE | 1.33M | 69.55 | 95.41 | 90.93 | 91.79 | 92.02 | 90.22 | 94.42 | 85.20 | 88.69 |
| **RefLoRA** | 1.33M | **71.73** | 95.99 | **91.42** | **92.03** | 92.28 | 90.23 | 94.40 | **88.09** | **89.52** |

### 常识推理（LLaMA 系列, r=32）

| 模型 | 方法 | BoolQ | PIQA | SIQA | HS | WG | ARCe | ARCc | OBQA | 平均 |
|------|------|-------|------|------|-----|-----|------|------|------|------|
| LLaMA-7B | DoRA | 69.7 | 83.4 | 78.6 | 87.2 | 81.0 | 81.9 | 66.2 | 79.2 | 78.4 |
| LLaMA-7B | **RefLoRA** | 69.60 | 82.48 | **79.53** | **88.25** | **82.56** | 81.57 | **66.64** | 80.20 | **78.85** |
| LLaMA2-7B | LoRA-RITE | 71.04 | 82.43 | 79.79 | 89.12 | 84.53 | 83.88 | 68.77 | 81.20 | 80.10 |
| LLaMA2-7B | **RefLoRA** | **72.54** | 83.79 | **80.04** | 86.94 | **84.85** | **86.36** | **71.50** | 80.20 | **80.78** |
| LLaMA3-8B | LoRA-RITE | 74.19 | 89.44 | 81.52 | 95.44 | 86.74 | 90.45 | 80.12 | 86.60 | 85.56 |
| LLaMA3-8B | **RefLoRA** | **75.35** | 88.74 | 80.91 | **95.71** | 86.66 | 90.49 | 80.20 | **87.40** | **85.68** |

### 计算开销对比（相对 LoRA 基准）

| 方法 | 吞吐率 | 额外显存 |
|------|--------|---------|
| LoRA-Pro | 60.2% | +134 MB |
| LoRA-RITE | 72.6% | +140 MB |
| **RefLoRA** | **88.5%** | +132 MB |
| **RefLoRA-S** | **98.7%** | **<1 MB** |

## 亮点

1. **闭式全局最优解**：不同于需要迭代优化的方法，RefLoRA 的最优重分解有解析解，避免了内层优化循环。
2. **极低额外开销**：RefLoRA-S 仅需 $O((m+n)r)$ 时间和 $O(1)$ 空间，吞吐率几乎不受影响（98.7%）。
3. **理论与实践一致**：平坦损失面的理论分析在实验中得到验证——RefLoRA 允许更大学习率且收敛更稳定。
4. **多模态适用性**：不仅在 NLU 和推理任务上有效，还在 Stable Diffusion 图像生成微调上取得 14% 的损失降低。
5. **黎曼几何视角**：将 LoRA 重分解与商流形上的最速下降联系起来，为 PEFT 方法提供了新的理论框架。

## 局限与展望

1. **满秩假设依赖**：Assumption 1 要求 $A_t, B_t$ 全列秩，而 LoRA 标准初始化 $B_0 = 0$ 违反此假设，需要 PiSSA 等 SVD-based 初始化配合。
2. **仅验证语言和图像生成**：尚未在视觉 Transformer、语音模型等更广泛架构上验证。
3. **收敛速率缺乏理论分析**：论文承认未给出 RefLoRA 的收敛速率证明，仅基于经验观察。
4. **RefLoRA-S 不保证一致性**：简化标量版本无法保证定理 6 的一致性性质，理论保证有所削弱。
5. **与其他 PEFT 技术的结合**：未探索 RefLoRA 与 adapter、prompt tuning 等其他 PEFT 方法的组合效果。

## 与相关工作的对比

- **vs DoRA**：DoRA 将权重分解为幅度和方向分量，是启发式设计；RefLoRA 是由最优化理论驱动的原则性方法，且无额外参数。
- **vs LoRA-Pro**：LoRA-Pro 使梯度匹配全量微调方向，需 $O(m^2r)$ 复杂度；RefLoRA 通过重分解达到类似效果，复杂度显著更低。
- **vs LoRA-RITE**：LoRA-RITE 需自定义梯度计算和矩估计，实现复杂；RefLoRA 遵循标准反向传播，仅修改预条件矩阵。
- **vs PiSSA**：PiSSA 通过 SVD 初始化解决早期不平衡问题；RefLoRA 在每步动态维持平衡，效果持续整个训练过程。
- **vs ScaledGD (PrecLoRA/NoRA+)**：ScaledGD 是 RefLoRA-S 的特例，RefLoRA 的矩阵版本更具表达力。

## 评分

- 新颖性: ⭐⭐⭐⭐ 从优化角度系统解决 LoRA 分解非唯一性问题，闭式解优雅
- 实验充分度: ⭐⭐⭐⭐ 覆盖 NLU/推理/图像生成，含充分消融和开销分析
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨清晰，从问题定义到解的推导逻辑流畅
- 价值: ⭐⭐⭐⭐ 实用性强，几乎无额外开销即可提升 LoRA 性能，代码已开源

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Data Efficient Adaptation in Large Language Models via Continuous Low-Rank Fine-Tuning](data_efficient_adaptation_in_large_language_models_via_continuous_low-rank_fine-.md)
- [\[NeurIPS 2025\] Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models](gated_integration_of_low-rank_adaptation_for_continual_learning_of_large_languag.md)
- [\[NeurIPS 2025\] C-LoRA: Contextual Low-Rank Adaptation for Uncertainty Estimation in Large Language Models](c-lora_contextual_low-rank_adaptation_for_uncertainty_estimation_in_large_langua.md)
- [\[NeurIPS 2025\] GoRA: Gradient-Driven Adaptive Low Rank Adaptation](gora_gradient-driven_adaptive_low_rank_adaptation.md)
- [\[NeurIPS 2025\] Accurate and Efficient Low-Rank Model Merging in Core Space](accurate_and_efficient_low-rank_model_merging_in_core_space.md)

</div>

<!-- RELATED:END -->
