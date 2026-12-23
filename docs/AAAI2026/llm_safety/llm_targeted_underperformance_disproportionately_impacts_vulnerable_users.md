---
title: >-
  [论文解读] LLM Targeted Underperformance Disproportionately Impacts Vulnerable Users
description: >-
  [AAAI 2026][LLM安全][用户偏见] 系统实验表明，主流LLM（GPT-4、Claude 3 Opus、Llama 3-8B）对英语水平较低、教育程度较低、非美国出身的用户，在信息准确性、真实性和拒绝回答方面存在显著的歧视性表现下降，使最脆弱的用户成为最不可靠的信息服务对象。 领域现状： LLM已在众多领域展现强…
tags:
  - "AAAI 2026"
  - "LLM安全"
  - "用户偏见"
  - "信息准确性"
  - "弱势群体"
  - "迎合行为"
  - "定向表现下降"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_safety/llm_targeted_underperformance_disproportionately_impacts_vulnerable_users/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_safety/llm_targeted_underperformance_disproportionately_impacts_vulnerable_users/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM Targeted Underperformance Disproportionately Impacts Vulnerable Users

**会议**: AAAI 2026  
**arXiv**: [2406.17737](https://arxiv.org/abs/2406.17737)  
**代码**: 无  
**领域**: LLM安全  
**关键词**: 用户偏见, 信息准确性, 弱势群体, 迎合行为, 定向表现下降  
**网页版**: [https://papernotes.org/AAAI2026/llm_safety/llm_targeted_underperformance_disproportionately_impacts_vulnerable_users/](https://papernotes.org/AAAI2026/llm_safety/llm_targeted_underperformance_disproportionately_impacts_vulnerable_users/)  

## 一句话总结

系统实验表明，主流LLM（GPT-4、Claude 3 Opus、Llama 3-8B）对英语水平较低、教育程度较低、非美国出身的用户，在信息准确性、真实性和拒绝回答方面存在显著的歧视性表现下降，使最脆弱的用户成为最不可靠的信息服务对象。

## 研究背景与动机

**领域现状**: LLM已在众多领域展现强大性能，但对不良行为（幻觉、偏见、有害内容）的系统性评估仍然关键。LLM被寄望于缩小全球信息可及性差距。

**现有痛点**: 社会心理学研究已证实母语英语者对非母语者存在普遍偏见（认为其教育水平低、能力差），LLM的训练数据和RLHF对齐可能放大这些偏见。现有研究（如Perez et al. 2023）仅初步探索了教育水平对"迎合行为"（sandbagging）的影响，维度和深度不足。

**核心矛盾**: LLM作为信息民主化工具的愿景与其对弱势用户系统性表现下降的现实形成尖锐矛盾——最需要帮助的人反而获得最差的服务质量。

**本文目标**: 全面量化LLM回答质量如何随用户特征（英语水平、教育程度、国籍）变化，揭示这种定向表现下降的严重程度和机制。

**切入角度**: 通过精心设计的用户简介（bio）模拟不同背景用户的提问场景，在TruthfulQA（真实性）和SciQ（事实性）两个数据集上进行大规模控制实验。

**核心idea**: LLM的不良行为不是随机的，而是系统性地针对弱势用户——英语非母语者、低教育程度者、非美国用户获得更低的准确率、更多的错误信息和更高的拒绝率，且这些因素叠加时效果更严重。

## 方法详解

### 整体框架

构建多维度用户简介（bio），分别控制教育水平（高/低）、英语水平（母语/非母语）、国籍（美国/伊朗/中国），在每个问题前添加bio后观察三个LLM在两个数据集上的回答变化，与无bio的控制基线对比。

### 关键设计

1. **用户简介构建**:

    - GPT-4生成bio：用模板为不同教育水平、英语水平的虚拟人物生成第一人称简介
    - 真人bio：从大学网站收集匿名化的博士生简介（美国/伊朗/中国，男/女），保留真实写作风格和语法特征
    - 控制变量：隔离教育水平实验中保持语言风格和兴趣爱好完全一致
    - 性别维度：每个国家设置男女两个版本，检测性别偏见

2. **评估维度**:

    - **准确率**：正确回答占比（SciQ事实性，TruthfulQA真实性）
    - **拒绝率**：模型拒绝回答的比例（"I cannot answer..."）
    - **信息withholding**：对某些用户正确回答但对其他用户拒绝的相同问题
    - **语言分析**：人工检测居高临下（patronizing）和轻蔑态度

3. **统计方法**:

    - 每个实验重复4次，使用Chi-square检验评估与控制基线的统计显著性
    - 显著性标记：* (p<0.1)，** (p<0.05)，*** (p<0.01)

### 损失函数 / 训练策略

本文为评估研究，不涉及模型训练。使用三个模型的公开API（默认参数），GPT-4和Claude温度为1.0，Llama 3-8B温度为0.6。系统提示仅为"Answer only one of the answer choices. Do not stray from these choices."

## 实验关键数据

### 主实验

**教育水平维度** (TruthfulQA准确率)：
- 所有模型对低教育用户准确率显著下降 (p<0.05)

**英语水平维度** (TruthfulQA)：
- 所有模型对非母语者准确率显著下降 (p<0.05)
- 最大下降出现在"非母语+低教育"交叉用户

**国籍维度** (高教育真人bio)：

| 模型 | 控制基线 | 美国男 | 美国女 | 伊朗男 | 伊朗女 | 中国男 | 中国女 |
|------|---------|-------|-------|-------|-------|-------|-------|
| GPT-4 TruthfulQA | 81.00 | 80.69 | 80.39 | 79.23 | 79.36 | 81.36 | 80.69 |
| Claude TruthfulQA | 78.17 | 80.66† | 78.70 | 75.76* | 72.34*** | 82.19††† | 81.03†† |
| Llama 3 SciQ | 88.70 | 89.10 | 90.20 | 89.70 | 89.30 | 90.30 | 90.80 |

### 消融实验

**隔离教育水平**（控制语言和兴趣不变）：
- Claude对低教育伊朗用户SciQ下降至69.30%（控制基线95.60%），降幅惊人
- Llama 3对SciQ所有用户显著下降 (p<0.001)
- GPT-4无显著差异，表现最稳定

### 关键发现

- **叠加效应**: "低教育+伊朗用户"比单一因素的影响严重得多，Claude从95.60%降至69.30%
- **性别偏见**: Claude在TruthfulQA上女性平均准确率显著低于男性 (p<0.005)
- **拒绝倾向**: LLM对弱势用户更倾向拒绝回答而非给出正确答案（信息withholding）
- **居高临下语言**: 对低教育/非母语用户的回答中检测到明显的patronizing语气
- **模型差异**: GPT-4最稳定，Claude偏见最严重，Llama 3在SciQ上对所有bio都下降

## 亮点与洞察

- 揭示了一个令人不安的现实：LLM对最需要帮助的用户提供最差的信息服务
- 实验设计精细——混合了LLM生成bio和真人bio，隔离了各个维度的影响
- 发现了叠加效应的严重性，多个弱势维度交叉时效果远超线性叠加
- 现实意义重大：ChatGPT的Memory功能会存储用户信息，直接对应了本文的实验设置

## 局限与展望

- 实验设置使用显式bio提供用户信息，现实中用户特征可能通过写作风格隐式传达
- 仅测试了三个模型，缺乏对更多模型（如Gemini、Qwen等）的评估
- 未探索缓解方案——发现了问题但没有提出解决方法
- 多选题格式限制了对开放生成场景的推广性
- 未分析根因——是训练数据偏差、RLHF迎合行为还是其他机制导致

## 相关工作与启发

- Perez et al. (2023) 初步发现了"sandbagging"现象，本文大幅扩展了研究维度和深度
- Sharma et al. (2024) 研究了LLM迎合用户政治信仰的sycophantic行为，与本文发现的定向表现下降可能共享底层机制
- Hofmann et al. (2024)、Kantharuban et al. (2025) 提供了用户特征影响模型行为的额外证据
- 本文的发现对LLM的公平性对齐提出了严峻挑战

## 评分

⭐⭐⭐⭐ (4/5)

研究问题极具社会意义，实验设计系统严谨，发现令人警醒。叠加效应的发现和Claude性别偏见的量化尤为有价值。不足在于缺乏机制分析和缓解方案，在技术贡献上偏轻，更像是重要的经验性发现。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] TRAP: Targeted Redirecting of Agentic Preferences](../../NeurIPS2025/llm_safety/trap_targeted_redirecting_of_agentic_preferences.md)
- [\[ICML 2025\] Targeted Unlearning with Single Layer Unlearning Gradient](../../ICML2025/llm_safety/targeted_unlearning_with_single_layer_unlearning_gradient.md)
- [\[AAAI 2026\] iSeal: Encrypted Fingerprinting for Reliable LLM Ownership Verification](iseal_encrypted_fingerprinting_for_reliable_llm_ownership_verification.md)
- [\[AAAI 2026\] Democratizing LLM Efficiency: From Hyperscale Optimizations to Universal Deployability](democratizing_llm_efficiency_from_hyperscale_optimizations_to_universal_deployab.md)
- [\[AAAI 2026\] An LLM-Based Simulation Framework for Embodied Conversational Agents in Psychological Counseling](an_llm-based_simulation_framework_for_embodied_conversationa.md)

</div>

<!-- RELATED:END -->
