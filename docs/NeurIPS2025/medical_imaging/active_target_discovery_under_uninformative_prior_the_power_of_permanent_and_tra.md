---
title: >-
  [论文解读] Active Target Discovery under Uninformative Prior: The Power of Permanent and Transient Memory
description: >-
  [NEURIPS2025][医学图像][active target discovery] 提出 EM-PTDM 框架，受神经科学双记忆系统启发，利用预训练扩散模型作为"永久记忆"并结合基于 Doob's h-transform 的轻量"瞬时记忆"模块，在**无领域先验数据**的条件下实现高效的主动目标发现，理论保证先验单调改进。
tags:
  - "NEURIPS2025"
  - "医学图像"
  - "active target discovery"
  - "扩散模型"
  - "Doob's h-transform"
  - "dual memory"
  - "EM algorithm"
  - "uninformative prior"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/medical_imaging/active_target_discovery_under_uninformative_prior_the_power_of_permanent_and_tra/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/medical_imaging/active_target_discovery_under_uninformative_prior_the_power_of_permanent_and_tra/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Active Target Discovery under Uninformative Prior: The Power of Permanent and Transient Memory

**会议**: NEURIPS2025  
**arXiv**: [2510.16676](https://arxiv.org/abs/2510.16676)  
**代码**: 待确认  
**领域**: 医学图像  
**关键词**: active target discovery, diffusion model, Doob's h-transform, dual memory, EM algorithm, uninformative prior  
**网页版**: [https://papernotes.org/NeurIPS2025/medical_imaging/active_target_discovery_under_uninformative_prior_the_power_of_permanent_and_tra/](https://papernotes.org/NeurIPS2025/medical_imaging/active_target_discovery_under_uninformative_prior_the_power_of_permanent_and_tra/)  

## 一句话总结

提出 EM-PTDM 框架，受神经科学双记忆系统启发，利用预训练扩散模型作为"永久记忆"并结合基于 Doob's h-transform 的轻量"瞬时记忆"模块，在**无领域先验数据**的条件下实现高效的主动目标发现，理论保证先验单调改进。

## 研究背景与动机

**主动目标发现 (ATD)** 是科学与工程领域的核心问题：在医学影像、环境监测、遥感等场景中，数据采集代价高昂，需要在有限预算内策略性地采样以发现目标区域。
2. 已有方法 DiffATD 利用领域内样本训练扩散模型作为强先验来指导采样，在已有充分数据的领域表现优秀。

**关键瓶颈**：在新兴疾病诊断、珍稀物种发现、未充分探索的地理区域等场景中，根本无法获取足够的领域样本来学习强先验，DiffATD 类方法失效。

**神经科学启发**：人脑依赖新皮层（永久记忆/结构化通用知识）与海马体（瞬时记忆/快速任务适应）的双系统协同来处理全新环境。
5. 现有 RL 方法依赖全可观测和大规模标注数据；贝叶斯决策理论方法也受限于完全可观测假设。
6. 本文核心目标：**在无任何领域先验样本的条件下**，设计一个可解释、有理论保证、能快速适应的 ATD 框架。

## 方法详解

### 整体框架：EM-PTDM

框架基于期望最大化 (EM) 算法迭代优化先验模型，核心保证每次观测后先验单调改进：

- **E 步**：利用当前先验 $q_{\phi_k}(x|y)$ 从后验采样
- **M 步**：用后验样本更新先验 $q_{\phi_{k+1}}(x)$，使其更好地逼近真实数据分布

优化目标为最小化 $\text{KL}(p(y) \| q_\phi(y))$，确保每步更新后期望对数证据单调递增。

### 三大核心设计

#### 1. 永久记忆 (Permanent Memory)

- 使用大规模预训练扩散模型 $s_t^{\theta^*}(x)$ 作为永久记忆
- 编码跨领域的通用结构化知识（如 ImageNet 预训练）
- 参数 $\theta^*$ 固定不更新（或在连续同域任务间用后验样本微调）

#### 2. 瞬时记忆 (Transient Memory)：Doob's h-transform

- 引入轻量级神经网络 $h_t^\zeta(x, y)$ 近似 Doob's h-transform
- 后验 score 自然分解为两项：

$$\nabla_x \log p_t(x | Y=y) \approx \underbrace{s_t^{\theta^*}(x)}_{\text{永久记忆}} + \underbrace{h_t^\zeta(x, y)}_{\text{瞬时记忆}}$$

- h-model 仅学习残差噪声分量，作为对预训练 score 的**修正机制**
- 训练损失（类似 denoising score matching）：

$$\min_\zeta \mathbb{E}_{(X_0,Y), \varepsilon, t} \| (h_t^\zeta(H_t, Y) + s_t^{\theta^*}(H_t)) - \varepsilon \|^2$$

- 关键优势：只需前向评估预训练模型，无需反向传播 $\theta^*$，因此**极其轻量**，可在少量观测下快速适应

#### 3. h-model 更新调度策略

- 不在每次观测后立刻更新（早期数据太稀疏会导致过拟合/提前收敛）
- 采用**动态频率调度器**：早期低频更新 → 后期随观测积累逐渐加频
- 实验验证：延迟更新产生更稳定、更连贯的后验样本

### 采样策略：探索-利用平衡

采样 score 由探索项和利用项加权组合：

$$\text{Score}_{(\phi,\eta)}(q_t) = \alpha(\mathcal{B}) \cdot \text{expl}_\phi^{\text{score}}(q_t) + (1-\alpha(\mathcal{B})) \cdot \text{exploit}_{(\phi,\eta)}^{\text{score}}(q_t)$$

- **探索 (Exploration)**：基于最大熵策略，选择后验样本预测分歧最大的位置（高不确定性区域）
- **利用 (Exploitation)**：结合在线训练的奖励模型 $r_\eta$ 预测目标概率 × 后验样本一致性高的区域
- $\alpha(\mathcal{B}) = \frac{\mathcal{B}-t}{\mathcal{B}+t}$：预算充裕时偏重探索，预算减少时逐渐转向利用

### 损失函数

- **h-model 训练**：残差 denoising score matching loss（公式 7）
- **奖励模型 $r_\eta$**：二元交叉熵损失，基于每步新观测的监督数据在线更新

## 实验

### 主要结果

**表 1：物种发现 — 用 Gladicosa+Gonioctena 分布作先验发现 Coccinella Septempunctata**

| 方法 | B=150 | B=200 | B=250 |
|------|-------|-------|-------|
| Random Search | 0.162 | 0.233 | 0.278 |
| DiffATD | 0.342 | 0.437 | 0.481 |
| Greedy-Adaptive | 0.406 | 0.507 | 0.557 |
| **EM-PTDM** | **0.498** | **0.650** | **0.699** |

**表 2：遥感目标发现 — 用 ImageNet 地面图像先验发现 DOTA 航拍目标**

| 方法 | B=250 | B=300 | B=350 |
|------|-------|-------|-------|
| Random Search | 0.233 | 0.285 | 0.321 |
| DiffATD | 0.514 | 0.639 | 0.735 |
| Greedy-Adaptive | 0.478 | 0.566 | 0.656 |
| **EM-PTDM** | **0.562** | **0.701** | **0.826** |

**表 3：永久记忆更新的效果（DOTA 任务）**

| 是否更新 $s^{\theta^*}$ | B=250 | B=300 | B=350 |
|------------------------|-------|-------|-------|
| 否 | 0.562 | 0.701 | 0.826 |
| 是 | 0.586 | 0.719 | 0.846 |

### 关键发现

1. EM-PTDM 在**所有预算设定**下均大幅超越所有基线，特别是在预算较充裕时优势更加明显
2. 瞬时记忆消融：去掉 h-model 后后验估计严重偏离真实分布，$L_2$ 语义不相似度下降速度显著变慢
3. **重要洞察**：ATD 的关键不在于精确重建整个搜索空间，而在于准确建模**目标富集区域**；EM-PTDM 重建质量不如 DiffATD，但对目标区域的聚焦更精准
4. 连续同域任务中更新永久记忆可累积领域知识，带来额外性能提升

## 亮点

1. **无先验数据的 ATD**：首次在完全无领域先验样本的条件下实现高效主动目标发现，显著扩展了方法的适用范围
2. **理论保证**：通过 EM 框架严格证明先验单调改进（Theorem 3），以及 score 估计越来越准确（Theorem 4）
3. **神经科学可解释性**：永久-瞬时双记忆设计不是黑箱策略，而是有清晰认知科学对应的可解释架构
4. **工程高效**：h-model 只学残差、只需前向评估主模型、极为轻量，完美适配数据稀缺场景
5. **动态调度策略**：避免早期稀疏数据导致的过拟合，实验验证了其必要性

## 局限性

1. **计算成本**：尽管 h-model 轻量，但每步需要从后验采样多个样本 + 扩散逆过程，整体推理成本仍较高
2. **网格化假设**：搜索空间被离散化为等大网格，对于连续空间或不规则区域的适用性未讨论
3. **领域跨度有限**：实验仅涵盖物种分布和遥感，缺少医学影像（如 MRI 肿瘤检测）等场景的实际验证
4. **$\alpha(\mathcal{B})$ 的选择**：探索-利用权重用简单线性函数，可能非最优，缺少自适应学习的讨论
5. **永久记忆的选择**：依赖预训练扩散模型质量，文中未讨论不同预训练模型对性能的影响

## 相关工作

- **RL 方法** (Uzkent 2020, Sarkar 2023/2024)：需要全可观测 + 大规模标注数据
- **贝叶斯决策理论** (Garnett 2012, Jiang 2017/2019)：无需训练但假设完全可观测
- **部分可观测方法** (Rangrej 2022, Pirinen 2022)：处理部分可观测但仍需大量标注
- **DiffATD** (Sarkar 2025)：无需标注、处理部分可观测，但依赖领域先验样本
- **EM-PTDM（本文）**：首次实现无领域先验 + 部分可观测 + 无标注的 ATD

## 评分

- 新颖性: ⭐⭐⭐⭐ — 神经科学双记忆+Doob's h-transform+EM 框架的结合颇具创意，无先验 ATD 是新设定
- 实验充分度: ⭐⭐⭐⭐ — 两个领域、多预算设定、丰富消融实验，但缺少医学影像等核心应用场景验证
- 写作质量: ⭐⭐⭐⭐ — 理论推导清晰，动机阐述充分，图示直观，可读性强
- 价值: ⭐⭐⭐⭐ — 在数据极度稀缺的高成本采样场景有重要实用价值，理论贡献扎实

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Online Feedback Efficient Active Target Discovery in Partially Observable Environments](online_feedback_efficient_active_target_discovery_in_partially_observable_enviro.md)
- [\[NeurIPS 2025\] Dynamic Causal Discovery in Alzheimer's Disease through Latent Pseudotime Modelling](dynamic_causal_discovery_in_alzheimers_disease_through_latent_pseudotime_modelli.md)
- [\[CVPR 2025\] Accelerating Stroke MRI with Diffusion Probabilistic Models through Large-Scale Pre-training and Target-Specific Fine-Tuning](../../CVPR2025/medical_imaging/accelerating_stroke_mri_with_diffusion_probabilistic_models_through_large-scale_.md)
- [\[ICCV 2025\] AcZeroTS: Active Learning for Zero-shot Tissue Segmentation in Pathology Images](../../ICCV2025/medical_imaging/aczerots_active_learning_for_zeroshot_tissue_segmentation_in.md)
- [\[ICML 2025\] Enhancing Statistical Validity and Power in Hybrid Controlled Trials: A Randomization Inference Approach with Conformal Selective Borrowing](../../ICML2025/medical_imaging/enhancing_statistical_validity_and_power_in_hybrid_controlled_trials_a_randomiza.md)

</div>

<!-- RELATED:END -->
