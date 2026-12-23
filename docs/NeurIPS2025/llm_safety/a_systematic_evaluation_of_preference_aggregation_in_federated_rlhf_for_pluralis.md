---
title: >-
  [论文解读] A Systematic Evaluation of Preference Aggregation in Federated RLHF for Pluralistic Alignment of LLMs
description: >-
  [NEURIPS2025][LLM安全][联邦学习] 提出一种自适应 Alpha 聚合策略，在联邦 RLHF 框架中根据各用户群体的历史对齐表现动态调整奖励权重，从而在多元偏好对齐中同时实现高公平性和强对齐性能。 标准 RLHF 的集中式困境： 传统 RLHF 依赖集中式偏好数据，既存在隐私风险，又容易偏向狭窄人群的偏好…
tags:
  - "NEURIPS2025"
  - "LLM安全"
  - "联邦学习"
  - "RLHF"
  - "Pluralistic Alignment"
  - "Preference Aggregation"
  - "Fairness"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_safety/a_systematic_evaluation_of_preference_aggregation_in_federated_rlhf_for_pluralis/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_safety/a_systematic_evaluation_of_preference_aggregation_in_federated_rlhf_for_pluralis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Systematic Evaluation of Preference Aggregation in Federated RLHF for Pluralistic Alignment of LLMs

**会议**: NEURIPS2025  
**arXiv**: [2512.08786](https://arxiv.org/abs/2512.08786)  
**代码**: 待确认  
**领域**: LLM对齐  
**关键词**: federated learning, RLHF, Pluralistic Alignment, Preference Aggregation, Fairness  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_safety/a_systematic_evaluation_of_preference_aggregation_in_federated_rlhf_for_pluralis/](https://papernotes.org/NeurIPS2025/llm_safety/a_systematic_evaluation_of_preference_aggregation_in_federated_rlhf_for_pluralis/)  

## 一句话总结

提出一种自适应 Alpha 聚合策略，在联邦 RLHF 框架中根据各用户群体的历史对齐表现动态调整奖励权重，从而在多元偏好对齐中同时实现高公平性和强对齐性能。

## 研究背景与动机

**标准 RLHF 的集中式困境**: 传统 RLHF 依赖集中式偏好数据，既存在隐私风险，又容易偏向狭窄人群的偏好，无法真正反映多元用户群体的价值观

**联邦学习与 RLHF 结合**: FL 允许分散数据上训练，保护隐私并捕获更广泛的人类偏好，但引入了一个核心挑战——如何聚合来自不同群体的异质偏好信号

**聚合策略决定对齐行为**: 奖励聚合方式不是技术细节，而是直接决定谁的偏好被优先、谁被边缘化的评估协议

**现有方法的不足**: GPO、GRPO、MaxMin-RLHF 等方法虽考虑多群体，但仍依赖集中处理用户数据

**PluralLLM 的基础**: 前期工作 PluralLLM 将 GPO 扩展至联邦架构，为每个群体训练轻量级偏好预测器作为本地奖励模型

**零样本对齐范式**: 整个方法仅使用聚合后的群体奖励信号而无需任务示范，确保可迁移性

## 方法详解

### 整体框架

- **系统设置**: 每个群体 $g_i$ 作为联邦客户端，维护私有偏好数据集 $D_{g_i}$，数据不离开本地
- **流程**: 服务器基于当前策略 $\pi_\theta^{policy}$ 生成 rollout → 分发到各群体 → 各群体用 PluralLLM 评估生成群体奖励 → 服务器聚合奖励 → PPO 更新策略 → 迭代

### 关键设计 1: 分布式奖励生成

- 每个群体使用 PluralLLM（轻量级 transformer）作为本地奖励模型
- 对收到的 rollout 生成偏好概率，转化为标量奖励
- 支持两种任务模式: **偏好概率预测**（直接用预测概率）和 **偏好排序**（概率→排名）
- 六种奖励指标: 距离类（Wasserstein、Cosine、KL）+ 排序类（Kendall Tau、Borda、Binary）

### 关键设计 2: 自适应 Alpha 聚合

核心创新——用群体特定的动态权重 $\alpha_g^t$ 替代固定全局 $\alpha$:

$$Agg_\alpha(\mathbf{r}^t) = \begin{cases} \frac{1}{|G|}\sum_{g} r_g^t & \text{if } FI \geq 0.9 \\ \log\left(\frac{1}{|G|}\sum_{g}\exp(\alpha_g^t \cdot r_g^t)\right) & \text{otherwise} \end{cases}$$

- 权重计算: $\alpha_g^t = \text{softmax}((1 - h_g^{t-1}) / T)$，温度 $T=0.1$
- 历史对齐表现差的群体获得更高权重，被优先关注
- 当 FI ≥ 0.9 时各群体奖励已足够均匀，退化为简单平均

### 关键设计 3: 公平性指标 (FI)

$$FI = \frac{1}{|X|}\sum_{q_j \in X} \frac{1}{1 + \text{CoV}^2(q_j)}$$

- 基于变异系数 (CoV) 衡量群体间奖励差异
- $FI \in [0, 1]$，1 表示完全公平，0 表示最大不公平
- 既作为评估指标，也作为聚合策略的切换条件

### 损失函数

使用标准 PPO 损失进行策略更新，关键在于奖励信号 $r_{final}$ 由上述聚合策略产生。LoRA rank=32, lr=$1\times10^{-5}$，4-bit 量化加速训练。

## 实验关键数据

### 实验设置

| 项目 | 配置 |
|------|------|
| 基座模型 | Gemma-2-2B-it |
| 数据集 | Pew Research Center Global Attitudes Surveys（2554 道多选题，跨国家群体） |
| 对比方法 | SFT baseline、Min/Max/Avg/Alpha 聚合 |
| 评估指标 | FI（公平性）、Avg AS（平均对齐分）、Min AS（最差群体对齐分） |

### 偏好概率预测任务（核心结果）

| 方法 | 奖励函数 | FI (Cos) | Avg AS (Cos) | Min AS (Cos) |
|------|----------|----------|--------------|--------------|
| SFT | — | 0.97 | 0.82 | 0.77 |
| Alpha | Wasserstein | **0.99** | 0.90 | 0.89 |
| Alpha | Cosine | **0.99** | **0.92** | **0.90** |
| Max | Cosine | 0.99 | 0.93 | 0.91 |
| Min | Cosine | 0.99 | 0.92 | 0.90 |
| Alpha | KL | 0.99 | 0.92 | 0.90 |

### 偏好排序任务

| 方法 | 奖励函数 | FI (Borda) | Avg AS (Borda) | Min AS (Kendall) |
|------|----------|------------|----------------|------------------|
| SFT | — | 0.87 | 0.50 | 0.25 |
| Alpha | Kendall | 0.81 | 0.47 | **0.47** |
| Alpha | Borda | **0.95** | **0.61** | 0.34 |
| Avg | Borda | 0.92 | 0.58 | 0.35 |

### 关键发现

1. **距离类奖励显著优于排序类**: Wasserstein/Cosine 奖励 + Alpha 聚合达到 FI≈0.99、Avg AS≈0.90-0.92
2. **Alpha 聚合全面领先**: 几乎在所有奖励函数下实现最高 FI，同时保持竞争力的 Avg AS 和 Min AS
3. **Max 聚合的陷阱**: 虽可提升 Avg AS，但以牺牲弱势群体为代价，Min AS 下降明显
4. **SFT 基线不充分**: 排序任务中 SFT 的 Min AS 仅 0.25-0.41，说明均匀偏好训练无法捕获群体间差异

## 亮点与洞察

- **"聚合即评估协议"的视角新颖**: 将技术选择（聚合方式）提升到价值选择的高度
- **自适应机制优雅简洁**: 通过反向 softmax + FI 阈值切换实现动态平衡，无需复杂调参
- **评估框架全面系统**: 6 种奖励指标 × 4 种聚合策略 × 2 种任务类型，覆盖充分
- **零样本泛化**: 不依赖任务特定示范，聚合策略可直接迁移到新场景
- **最差群体保护**: 重点关注 Min AS 指标，确保"no group left behind"

## 局限性

1. **仅使用 PPO**: 未验证 DPO/GRPO 等更轻量 RL 框架下的表现
2. **模型规模受限**: 仅 Gemma-2B-it，未在更大模型上验证可扩展性
3. **数据集偏合作性**: Pew 调查数据中群体间冲突程度有限，未测试对抗性场景
4. **任务类型单一**: 仅多选 QA 任务，生成式任务（摘要、对话、代码）尚未涉及
5. **群体定义固定**: 以国家为群体划分，未探讨更细粒度或动态的群体划分

## 相关工作

- **GPO** (Group Preference Optimization): 引入群体特定对齐，但集中式
- **GRPO / MaxMin-RLHF**: 在集中式 RLHF 中关注鲁棒性，但需集中处理数据
- **PluralLLM**: 本文直接基础，将 GPO 扩展至联邦架构的轻量级偏好预测器
- **Alpha Aggregation** (Park et al.): 引入 $\alpha$ 参数控制聚合共识，本文将其扩展为自适应版本
- **联邦 RLHF**: 新兴方向，本文贡献了系统性的评估框架

## 评分
- 新颖性: ⭐⭐⭐⭐ — 自适应 Alpha 聚合思路简洁有效，评估框架设计系统
- 实验充分度: ⭐⭐⭐⭐ — 多维度评估覆盖全面，但仅单一模型和数据集
- 写作质量: ⭐⭐⭐⭐ — 论述清晰，公式推导完整，实验表格信息密度高
- 价值: ⭐⭐⭐⭐ — 为联邦多元对齐提供了实用基线和评估协议

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Position: The Complexity of Perfect AI Alignment -- Formalizing the RLHF Trilemma](position_the_complexity_of_perfect_ai_alignment_--_formalizing_the_rlhf_trilemma.md)
- [\[ICML 2025\] Reward-Augmented Data Enhances Direct Preference Alignment of LLMs](../../ICML2025/llm_safety/reward-augmented_data_enhances_direct_preference_alignment_of_llms.md)
- [\[ICML 2025\] POPri: Private Federated Learning using Preference-Optimized Synthetic Data](../../ICML2025/llm_safety/popri_private_federated_learning_using_preference-optimized_synthetic_data.md)
- [\[NeurIPS 2025\] Evaluation of Vision-LLMs in Surveillance Video](evaluation_of_vision-llms_in_surveillance_video.md)
- [\[NeurIPS 2025\] FedSVD: Adaptive Orthogonalization for Private Federated Learning with LoRA](fedsvd_adaptive_orthogonalization_for_private_federated_learning_with_lora.md)

</div>

<!-- RELATED:END -->
