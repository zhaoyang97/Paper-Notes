---
title: >-
  [论文解读] Ask and Remember: A Questions-Only Replay Strategy for Continual Visual Question Answering
description: >-
  [ICCV 2025][安全][持续学习] 提出QUAD——一种仅存储过去任务问题（不存储图像）的持续VQA方法，通过问题重放和注意力一致性蒸馏，在保护隐私的同时超越存储图像的现有方法。 持续学习在VQA中面临独特挑战：模型必须在视觉和语言两个模态上同时：保持稳定性（保留旧知识）和可塑性（学习新任务）…
tags:
  - "ICCV 2025"
  - "安全"
  - "持续学习"
  - "视觉问答"
  - "问题重放"
  - "注意力蒸馏"
  - "隐私保护"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/llm_safety/ask_and_remember_a_questions-only_replay_strategy_for_continual_visual_question_/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/llm_safety/ask_and_remember_a_questions-only_replay_strategy_for_continual_visual_question_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Ask and Remember: A Questions-Only Replay Strategy for Continual Visual Question Answering

**会议**: ICCV 2025  
**arXiv**: [2502.04469](https://arxiv.org/abs/2502.04469)  
**代码**: [https://github.com/IemProg/QUAD](https://github.com/IemProg/QUAD)  
**领域**: 安全  
**关键词**: 持续学习, 视觉问答, 问题重放, 注意力蒸馏, 隐私保护  
**网页版**: [https://papernotes.org/ICCV2025/llm_safety/ask_and_remember_a_questions-only_replay_strategy_for_continual_visual_question_/](https://papernotes.org/ICCV2025/llm_safety/ask_and_remember_a_questions-only_replay_strategy_for_continual_visual_question_/)  

## 一句话总结

提出QUAD——一种仅存储过去任务问题（不存储图像）的持续VQA方法，通过问题重放和注意力一致性蒸馏，在保护隐私的同时超越存储图像的现有方法。

## 研究背景与动机

持续学习在VQA中面临独特挑战：模型必须在视觉和语言两个模态上**同时**保持稳定性（保留旧知识）和可塑性（学习新任务），还需具备组合泛化能力（将已学技能迁移到新物体）。

现有方法的核心矛盾：
- **记忆重放方法**（ER、VQACL等）：存储图像-问题-答案三元组，降低遗忘但引发严重的**隐私问题**（图像包含身份信息、车牌等敏感数据）和**存储开销**（每任务5000个样本）
- **无记忆方法**（EWC、MAS等）：不存储数据，保护隐私但性能差
- **关键问题**：**真的需要存储图像吗？仅存储问题是否足够？**

本文发现了一个关键现象——**答案集外问题（Out-of-Answer-Set Problem）**：顺序微调时，模型过拟合到当前任务的答案空间，导致对过去任务的问题用当前task的答案回答（如学完颜色任务后，对计数问题回答"Red"而非"Two"）。这与类增量学习中的**类近因偏差**高度相似。存储问题进行重放可天然解决此问题。

## 方法详解

### 整体框架

QUAD（QUestion-only replay with Attention Distillation）包含三个组件：(1) **问题记忆库**：仅存储过去任务的问题文本；(2) **问题重放机制**：将存储的旧问题与当前任务图像配对，用旧模型生成伪标签；(3) **注意力一致性蒸馏**：保持跨任务的注意力模式一致性。

总体损失函数：

$$\mathcal{L}_{\text{VQACL}} = (1-\lambda)\mathcal{L}_{\text{Plasticity}} + \lambda\mathcal{L}_{\text{Stability}}$$

其中 $\mathcal{L}_{\text{Stability}} = \mathcal{L}_{\text{QR}} + \mathcal{L}_{\text{ACD}}$，$\lambda=0.5$。

### 关键设计

1. **问题重放（Question-only Replay, $\mathcal{L}_{\text{QR}}$）**：对当前任务的每张图像 $x^t$，从记忆库中采样过去任务的问题 $q^m$，用旧模型 $\phi^{t-1}$ 生成软伪标签（不取argmax），训练当前模型 $\phi^t$ 保持输出一致：

$$\mathcal{L}_{\text{QR}} = \mathbb{E}_{x^t \sim \mathcal{T}^t} \mathbb{E}_{q^m \sim \mathcal{M}} \mathcal{L}_{\text{CE}}[\phi^t(x^t, q^m), \phi^{t-1}(x^t, q^m)]$$

   核心原理：虽然 $(x^t, q^m)$ 可能语义不完全匹配，但它迫使模型记住多种问题类型的答案格式和分布，防止答案集外问题。

   **问题选择策略**：不随机配对，而是优先选择与当前视觉子任务物体类别相关的问题。例如当前学习计数汽车时，优先选择"What's the color of the car?"等关于汽车的历史问题，确保语义连贯性。

2. **注意力一致性蒸馏（Attention Consistency Distillation, $\mathcal{L}_{\text{ACD}}$）**：问题重放仅保证输出层一致，不能约束内部表征——自注意力会在顺序微调中逐渐漂移。为此对所有注意力头的注意力分布施加跨任务一致性约束：

$$\mathcal{L}_{\text{ACD}} = \mathbb{E}_{x^t,q^m} \mathbb{E}_{k \sim \mathcal{K}_\phi} \mathcal{L}_{\text{CE}}[A_k^t(x^t,q^m), A_k^{t-1}(x^t,q^m)]$$

   **与L1基线的关键区别**：ACD在softmax归一化后的注意力分布上计算交叉熵，梯度为 $\partial\mathcal{L}/\partial A^t = -A^{t-1}/A^t + 1$，对高关注区域（$A^{t-1}$大）施加更强约束，低关注区域保留灵活性。而L1在原始query-key乘积上操作，均匀惩罚所有偏差，过于刚性。

3. **多模态注意力保持**：VQA模型将图像和文本token编码在统一Transformer序列中，自注意力自然捕捉模态内（text-text, image-image）和跨模态（text-image）依赖关系。ACD同时保持这三类关系的稳定，确保视觉-语言关联不因新任务学习而丢失。

### 损失函数 / 训练策略

- VQA骨干：T5（12层编码器+12层解码器，12注意力头）
- VQAv2：存储5000问题/任务；NExT-QA：存储500问题/任务
- 每任务训练3 epoch，batch size 80，Adam lr=1e-4
- 不存储任何视觉或问题原型（对比VQACL基线需要原型）

## 实验关键数据

### 主实验

| 方法 | 记忆类型 | VQAv2 AP↑ | VQAv2 Forget↓ | VQAv2 Novel AP↑ | NExT-QA AP↑ | NExT-QA Forget↓ |
|------|----------|-----------|---------------|-----------------|-------------|-----------------|
| Vanilla | 无 | 14.92 | 30.80 | 11.79 | 12.68 | 25.94 |
| EWC | 无 | 15.77 | 30.62 | 12.83 | 13.01 | 24.06 |
| ER | 问题+图像 | 36.99 | 5.99 | 33.78 | 30.55 | 4.91 |
| VQACL | 问题+图像 | 37.46 | 6.96 | 35.40 | 30.86 | 4.12 |
| **QUAD** | **仅问题** | **39.25** | **4.91** | **40.00** | **31.70** | **2.91** |

*QUAD仅用问题就超越存储图像+问题的所有方法。*

### 消融实验

| $\mathcal{L}_{\text{QR}}$ | $\mathcal{L}_{\text{ACD}}$ | VQAv2 AP↑ | VQAv2 Forget↓ | NExT-QA AP↑ | NExT-QA Forget↓ |
|:-:|:-:|-----------|---------------|-------------|-----------------|
| ✓ | ✗ | 30.72 | 13.74 | 29.04 | 4.58 |
| ✗ | ✓ | 13.34 | 32.08 | 13.24 | 24.56 |
| **✓** | **✓** | **39.25** | **4.91** | **31.70** | **2.91** |

*两个组件缺一不可：单独QR有效但不够；单独ACD约束内部表征但无法防止答案集外问题。*

| 蒸馏方法 | VQAv2 AP↑ | VQAv2 Forget↓ | NExT-QA AP↑ | NExT-QA Forget↓ |
|----------|-----------|---------------|-------------|-----------------|
| QR + Attn-dist (L1) | 34.56 | 7.91 | 30.14 | 5.78 |
| QR + Asym-Attn | 38.15 | 5.57 | 31.18 | 4.13 |
| **QUAD (CE)** | **39.25** | **4.91** | **31.70** | **2.91** |

*交叉熵优于L1和非对称ReLU+L1方法。*

### 关键发现

- 问题匹配策略（object-matched）显著优于随机配对，且随记忆量增大差距扩大
- 在BLIP-2上QUAD同样有效（AP=50.27 vs VQACL=49.80）
- 熵差分析显示QUAD在任务切换时注意力分布漂移最小（降低83.5%）
- 仅问题存储的存储复杂度从 $O(N \cdot (I+L_q+L_a))$ 降至 $O(N \cdot L_q)$

## 亮点与洞察

- **反直觉结论**：不存储图像反而比存储图像效果更好——说明持续VQA的核心瓶颈是答案空间偏移而非视觉特征遗忘
- **隐私友好**：完全消除视觉数据存储，符合GDPR等隐私法规要求
- **答案集外问题**的诊断和可视化（混淆矩阵）非常直观有说服力
- 注意力蒸馏在归一化概率分布上操作的设计思路优雅

## 局限与展望

- 对强依赖视觉空间推理的任务（如物体类型识别、空间关系判断），问题重放可能不够
- 当前评估限于VQAv2和NExT-QA，未验证开放域VQA
- 不能防御模型反演攻击等更高级的隐私威胁
- 混合方法（选择性保留少量关键图像 + 问题重放）可能进一步提升性能

## 相关工作与启发

- 与unimodal持续学习中的经验重放(ER)形成有趣对比：多模态设置下可利用模态间的信息冗余
- 注意力一致性蒸馏可推广到其他多模态持续学习场景（视频理解、图像描述等）
- VQACL-QR作为新的中间设定（介于无记忆和完全记忆之间）有独立研究价值

## 评分

- 新颖性: ⭐⭐⭐⭐ (问题仅重放+ACD组合新颖，VQACL-QR设定有意义)
- 实验充分度: ⭐⭐⭐⭐⭐ (两个数据集+多基线+详尽消融+注意力漂移分析)
- 写作质量: ⭐⭐⭐⭐ (动机阐述清晰，混淆矩阵可视化出色)
- 价值: ⭐⭐⭐⭐ (隐私保护+性能提升的实际意义)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] A Framework for Double-Blind Federated Adaptation of Foundation Models](a_framework_for_doubleblind_federated_adaptation_of_foundati.md)
- [\[ICCV 2025\] Find a Scapegoat: Poisoning Membership Inference Attack and Defense to Federated Learning](find_a_scapegoat_poisoning_membership_inference_attack_and_defense_to_federated_.md)
- [\[ICCV 2025\] FedVLA: Federated Vision-Language-Action Learning with Dual Gating Mixture-of-Experts for Robotic Manipulation](fedvla_federated_vision-language-action_learning_with_dual_gating_mixture-of-exp.md)
- [\[ICCV 2025\] FedMeNF: Privacy-Preserving Federated Meta-Learning for Neural Fields](fedmenf_privacy-preserving_federated_meta-learning_for_neural_fields.md)
- [\[ICCV 2025\] Membership Inference Attacks with False Discovery Rate Control](membership_inference_attacks_with_false_discovery_rate_control.md)

</div>

<!-- RELATED:END -->
