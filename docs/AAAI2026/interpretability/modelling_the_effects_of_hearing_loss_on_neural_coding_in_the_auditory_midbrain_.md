---
title: >-
  [论文解读] Modelling the Effects of Hearing Loss on Neural Coding in the Auditory Midbrain with Variational Conditioning
description: >-
  [AAAI 2026][可解释性][听觉中脑建模] 提出 ψ-ICNet，一种变分条件深度神经网络模型，通过仅 6 个可学习的条件参数 ψ 来编码听力损失的效应，从真实神经活动记录中直接学习听力损失的低维表示空间，在预测正常和听力受损动物的听觉中脑神经响应方面达到与动物特定模型相当的精度，并可通过贝叶斯优化快速拟合未见过的新动物。
tags:
  - "AAAI 2026"
  - "可解释性"
  - "听觉中脑建模"
  - "听力损失"
  - "变分条件模型"
  - "神经编码"
  - "贝叶斯优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/interpretability/modelling_the_effects_of_hearing_loss_on_neural_coding_in_the_auditory_midbrain_/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/interpretability/modelling_the_effects_of_hearing_loss_on_neural_coding_in_the_auditory_midbrain_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Modelling the Effects of Hearing Loss on Neural Coding in the Auditory Midbrain with Variational Conditioning

**会议**: AAAI 2026  
**arXiv**: [2506.03088](https://arxiv.org/abs/2506.03088)  
**代码**: 无  
**领域**: 音频语音  
**关键词**: 听觉中脑建模, 听力损失, 变分条件模型, 神经编码, 贝叶斯优化  
**网页版**: [https://papernotes.org/AAAI2026/interpretability/modelling_the_effects_of_hearing_loss_on_neural_coding_in_the_auditory_midbrain_/](https://papernotes.org/AAAI2026/interpretability/modelling_the_effects_of_hearing_loss_on_neural_coding_in_the_auditory_midbrain_/)  

## 一句话总结

提出 ψ-ICNet，一种变分条件深度神经网络模型，通过仅 6 个可学习的条件参数 ψ 来编码听力损失的效应，从真实神经活动记录中直接学习听力损失的低维表示空间，在预测正常和听力受损动物的听觉中脑神经响应方面达到与动物特定模型相当的精度，并可通过贝叶斯优化快速拟合未见过的新动物。

## 研究背景与动机

听觉系统的计算建模对理解听力和听力损失至关重要。当前的听觉模型面临几个关键限制：

**耳蜗层面的参数化模型（如 Verhulst 2018）**：基于已知生物物理机制（如内/外毛细胞损失）参数化听力损失，但：
   - 做了关于听力损失效应的假设，可能不完整
   - 计算速度慢且不可微分
   - 无法捕捉大脑可塑性导致的中枢听觉通路变化

**DNN 近似模型（如 Baby 2021）**：用深度学习近似这些解析模型，快速且可微分，但训练数据来自原始模型，继承了其偏差和假设。

**ICNet（Drakopoulos 2025）**：直接在真实听觉中脑（下丘 IC）的神经活动记录上训练 DNN 模型，能准确模拟正常和听力受损的大脑活动。但局限是：每个动物需要从头训练一个独立模型，无法推广到新动物。多分支 ICNet 虽能在多个正常听力动物间共享动态，但无法处理每个受损系统特有的不同失真模式。

**核心动机**：能否学习一个通用模型，用少量参数编码听力损失的空间，使模型能为未见过的听力状况生成逼真的神经活动？这对未来开发参数化听力补偿模型（助听器）具有直接的应用前景。

## 方法详解

### 整体框架

ψ-ICNet 在 ICNet 的编码器-解码器架构基础上引入变分条件模块。核心假设是听力损失对神经编码的影响可以用一小组参数 ψ 来参数化，模型近似函数 $f(s|\theta, \psi)$，其中 θ 是跨动物共享的参数，ψ 编码个体的听力损失效应。

**架构组成**（图 1）：
- **卷积编码器**：SincNet 层（48 滤波器）+ 5 层因果卷积（246 核，size 60）+ 最终层（64 核），提取共享声学特征表示 $\hat{r}_b$
- **变分条件模块**：将 ψ 参数扩展为特征图 $\hat{r}_\psi$，与共享表示拼接
- **融合层**：4 层卷积将共享和动物特定特征融合，降维回 320×64
- **共享解码器**：输出分类概率分布 $p(\hat{R}|s, \psi)$，预测每个通道每个时间步的尖峰计数

### 关键设计

#### 1. **变分条件模块**：编码听力损失空间

条件参数 ψ 是模型中唯一针对特定动物学习的部分。其设计要点：

- **变分采样**：ψ 的均值 $\mu_\psi^t$ 是可学习参数，构成多元高斯分布。用重参数化技巧从中采样，协方差矩阵 $\Sigma_\psi$ 为对角矩阵
- **时间迁移函数**：考虑到录音期间动物状态会随时间变化（模拟听力损失加重），用分段迁移函数修改 ψ 均值：

$$T_\psi(\psi, t) = \begin{cases} \psi, & \text{if } t \leq o_t \\ \psi + \vec{s}_t \odot \sigma(\vec{W}_t(t-\vec{o}_t)-6) - I, & \text{otherwise} \end{cases}$$

其中 $\vec{s}_t$ 控制衰退最大幅度，$\vec{W}_t$ 控制衰退斜率，$\vec{o}_t$ 控制衰退起始时间。这满足三个观察：单调性、初始小时无退化、快速/慢速退化两种模式。

- **ψ 扩展网络**：3 层卷积（$N_\psi$, $2N_\psi$, $3N_\psi$ 核）将 ψ 从低维扩展为 320×$3N_\psi$ 的特征图

#### 2. **ABRNet 对照实验**：听力学测量 vs 数据驱动

为验证从数据直接学习条件参数优于使用听力学测量，实现了 ABRNet 变体：用 ABR 阈值（1, 2, 4, 8, 16 kHz 五个频率的听觉脑干反应阈值）替代学习的 ψ 均值。ABR 阈值相当于人的听力图，但研究表明听力图不能充分描述听力损失（如"隐性听力损失"现象）。

#### 3. **跨大脑对齐**：保留听力损失信息的通道对齐

即使两只正常听力动物也会因 IC 空间组织差异产生不同响应。关键要求：对齐方法必须保留听力损失造成的差异（包括尺度差异），同时消除空间组织差异。

采用**最优传输**找到通道排列，使每个大脑到参考正常听力动物的 Wasserstein 距离最小。这仅允许通道顺序的置换，不丢失任何尺度信息。

### 损失函数 / 训练策略

总损失函数：
$$\mathcal{L} = \mathcal{L}_{CE}(R, p(\hat{R})) + \alpha_{KL} D_{KL} + \alpha_{ABR} \mathcal{L}_{ABR}$$

- **交叉熵损失**：模型输出与真实 MUA 的 one-hot 表示之间
- **KL 散度正则化**：$\alpha_{KL} = 10^{-3}$，约束 ψ 分布趋近目标分布（协方差 = $\frac{1}{N_A} \cdot \mathbb{I}$）
- **ABR 引导损失**（前 10 epoch）：$\alpha_{ABR} = 0.02$，惩罚 ABR 阈值差异大但 ψ 编码接近的动物对，鼓励 ψ 空间中聚类结构与听力状态一致

训练配置：Adam 优化器，学习率 4e-4，最多 120 epochs（early stopping 10 epochs），编码器用 12 只正常听力动物的 ICNet 权重初始化。

## 实验关键数据

### 主实验

在 9 只沙鼠（3 只正常听力 NH + 6 只噪声暴露听力受损 HI）上训练，评估 FEVE（可解释方差占比）和 KL 散度。

| 模型 | NH FEVE | HI FEVE | NH KL/10⁻³ | HI KL/10⁻³ |
|------|---------|---------|------------|------------|
| ICNet (单分支) | 67±14 | 71±11 | 8.4±2 | 10.4±4 |
| ABRNet | -5.6±4 | -3.7±10 | -0.36±3 | -0.35±6 |
| ψNet-3 | -7.2±5 | -3.5±10 | -0.98±3 | -1.0±4 |
| ψNet-6 | **-5.3±5** | **-2.1±7** | -1.1±3 | -1.3±4 |

（数值为与 ICNet 的中位差异 ± 中位绝对偏差。ψNet-6 在 HI 动物上仅比 ICNet 低 2.1% FEVE，KL 散度上甚至持平或更优。）

### 消融实验：未见动物的泛化

用贝叶斯优化搜索 ψ 参数拟合新动物，比较 9 动物模型和 20 动物模型。

| 条件 | 9 动物模型 | 20 动物模型 |
|------|-----------|-----------|
| 样本内 FEVE | 55.6% | 50.7% |
| 未见动物 FEVE | 7.8% | **26.9%** |
| 拟合迭代次数 | 15-30 次 | 15-35 次 |

- 训练数据量增加使未见动物 FEVE 从 7.8% 提升至 26.9%（+245%），但样本内性能略降
- ψ 空间的损失曲面平滑，NH 和 HI 动物的损失曲面形态明显不同
- 贝叶斯优化能在 15-30 次迭代内收敛到目标损失的 2% 以内

### 关键发现

1. **数据驱动优于听力学测量**：ψ-ICNet 在所有指标上优于 ABRNet，证明从数据直接学习的条件空间比 ABR 阈值更好地捕捉听力损失
2. **ψ 空间具有平滑结构**：正常和听力受损动物在 ψ 空间中有明显区分，且损失曲面连续平滑
3. **更多动物改善泛化**：20 动物模型在未见动物上表现显著优于 9 动物模型，表明仍能受益于更多训练数据
4. **6 参数足够**：增加 ψ 维数并未改善性能，反而增加拟合时间
5. **时间迁移函数有效**：成功捕捉了录音期间动物状态的渐进退化

## 亮点与洞察

- **从"每脑一模型"到"通用参数化模型"的范式转变**：用 6 个参数编码整个听力损失谱系，使得模型可以快速适配新用户
- **变分条件的巧妙应用**：不仅引入随机性增强泛化，还通过 KL 散度正则化约束 ψ 空间的结构
- **从数据直接学习听力损失空间**：不依赖先验假设（如听力图），能捕捉"隐性听力损失"等复杂现象
- **面向助听器的实际应用**：参数化模型可以训练补偿策略，通过人在回路优化为新用户快速定制

## 局限与展望

1. 样本内性能仍略低于动物特定 ICNet，尤其在正常听力动物上
2. 未见动物的性能（26.9% FEVE）与样本内（50.7%）差距仍大，可能因通道对齐残差不泛化
3. 训练数据仅 9-20 只沙鼠，还需要更大规模数据验证
4. 时间迁移函数的设计较为 heuristic，可能不适用于所有退化模式
5. 目前仅在沙鼠 IC 数据上验证，向人类听力损失模型的迁移需要额外工作

## 相关工作与启发

- **ICNet**（Drakopoulos 2025）：本文直接扩展的基础模型，已证明能准确模拟正常听力的中脑活动
- **Neural Data Transformer**（Ye 2023）：条件嵌入用于跨主体/会话的神经活动重建，本文应用了类似思路
- **Bysted 2022**：用听力图条件化耳蜗 DNN 模型的权重，但仅限于外周听觉系统
- 启发：**低维条件空间 + 贝叶斯优化**的组合为"通用模型 + 快速个性化"提供了优雅的解决方案，可推广到其它神经接口领域

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 首个参数化听力损失的听觉中脑通用模型，理念新颖
- **实验充分度**: ⭐⭐⭐⭐ — 多模型对比、ψ空间可视化、泛化测试充分，但动物数量有限
- **写作质量**: ⭐⭐⭐⭐ — 技术清晰，动机阐述充分，图示精美
- **实用价值**: ⭐⭐⭐⭐⭐ — 对未来助听器/听力补偿技术有直接潜力，应用前景明确

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] The Anatomy of Evidence: An Investigation Into Explainable ICD Coding](../../ACL2025/interpretability/the_anatomy_of_evidence_an_investigation_into_explainable_icd_coding.md)
- [\[AAAI 2026\] ElementaryNet: A Non-Strategic Neural Network for Predicting Human Behavior in Normal-Form Games](elementarynet_a_non-strategic_neural_network_for_predicting_human_behavior_in_no.md)
- [\[ACL 2026\] How Language Models Conflate Logical Validity with Plausibility: A Representational Analysis of Content Effects](../../ACL2026/interpretability/how_language_models_conflate_logical_validity_with_plausibility_a_representation.md)
- [\[NeurIPS 2025\] What Happens During the Loss Plateau? Understanding Abrupt Learning in Transformers](../../NeurIPS2025/interpretability/what_happens_during_the_loss_plateau_understanding_abrupt_learning_in_transforme.md)
- [\[ICLR 2026\] Provably Explaining Neural Additive Models](../../ICLR2026/interpretability/provably_explaining_neural_additive_models.md)

</div>

<!-- RELATED:END -->
