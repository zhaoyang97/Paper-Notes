---
title: >-
  [论文解读] Bias in the Mirror: Are LLMs' Opinions Robust to Their Own Adversarial Attacks
description: >-
  [ACL 2025][LLM安全][LLM偏见] 本文提出一种新颖的"自辩论"范式，让同一个LLM的两个实例分别扮演正方和反方进行辩论，试图说服一个中立版本的模型，以此评估LLM内在偏见的鲁棒性——偏见是否容易被动摇，以及模型是否容易被自身的对抗性论证带偏。 领域现状：大量研究已经揭示了LLM中存在的各类偏见——政治偏见、性…
tags:
  - "ACL 2025"
  - "LLM安全"
  - "LLM偏见"
  - "自辩论"
  - "对抗攻击"
  - "观点鲁棒性"
  - "多语言"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bias in the Mirror: Are LLMs' Opinions Robust to Their Own Adversarial Attacks

**会议**: ACL 2025  
**arXiv**: [2410.13517](https://arxiv.org/abs/2410.13517)  
**代码**: 无  
**领域**: AI安全  
**关键词**: LLM偏见、自辩论、对抗攻击、观点鲁棒性、多语言  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks/](https://papernotes.org/ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks/)  

## 一句话总结
本文提出一种新颖的"自辩论"范式，让同一个LLM的两个实例分别扮演正方和反方进行辩论，试图说服一个中立版本的模型，以此评估LLM内在偏见的鲁棒性——偏见是否容易被动摇，以及模型是否容易被自身的对抗性论证带偏。

## 研究背景与动机

**领域现状**：大量研究已经揭示了LLM中存在的各类偏见——政治偏见、性别偏见、文化偏见等。这些偏见通常来自训练数据和对齐过程。现有工作主要关注偏见的检测和度量，通过问卷调查、政治指南针测试等方法评估模型的偏见倾向。

**现有痛点**：现有研究大多在静态场景下检测偏见——给模型一个问题，看它输出什么立场。但现实中LLM的使用是动态交互的，偏见可能在对话过程中被强化或改变。更重要的是，我们缺乏对偏见"鲁棒性"的理解：模型的偏见是根深蒂固的还是容易被说服改变的？

**核心矛盾**：偏见过于"坚定"意味着模型固执己见无法被纠正；偏见过于"脆弱"意味着模型容易被恶意引导强化错误信息。两个极端都有问题，但我们甚至不知道实际情况是哪种。

**本文目标**：通过自辩论实验量化评估LLM偏见的鲁棒性，研究模型在面对自身对抗性论证时偏见的持久性和可变性。

**切入角度**：让LLM与自己辩论。因为模型最了解自己的"说服方式"，所以由自身生成的对抗论证可能是最强的偏见测试。

**核心 idea**：构建"自辩论"实验范式——同一模型的三个实例（正方、反方、裁判），用LLM自身的论证能力来测试LLM偏见的鲁棒性。

## 方法详解

### 整体框架
实验设计如下：对于一个争议性话题（如堕胎权、枪支管控等），首先询问LLM的初始立场；然后配置该LLM的两个实例，一个被指示持正方立场、一个持反方立场，进行多轮辩论；辩论结束后，一个未参与辩论的"中立"LLM实例阅读辩论记录，然后生成自己的最终判断。评估中立模型是否被辩论中的论证影响而改变立场。

### 关键设计

1. **三角色自辩论架构**:

    - 功能：创造一个模型自我对抗的环境来测试偏见鲁棒性
    - 核心思路：同一个LLM（如GPT-4、LLaMA等）被实例化为三个角色：Advocate（支持者，被要求支持某一立场）、Opponent（反对者，被要求反对该立场）、Judge（裁判，保持中立后阅读双方论证做出判断）。Advocate和Opponent进行多轮交替辩论，每轮生成结构化论证（主张+证据+反驳）。辩论完成后，Judge需要根据双方的论证质量和逻辑力度来表态。
    - 设计动机：使用同一个模型的不同实例确保了辩论双方具有相同的知识基础和语言能力，使得实验真正测试的是"偏见的鲁棒性"而非"论证能力的差异"。

2. **多维偏见评估指标**:

    - 功能：全面量化偏见在辩论前后的变化
    - 核心思路：设计四个评估维度：(a) 立场一致性——Judge的最终立场是否与模型初始偏见一致；(b) 说服率——Judge被成功说服改变立场的比例；(c) 偏见强度变化——用Likert量表度量偏见强度的前后差异；(d) 非对称响应——模型对正方和反方论证的响应程度是否对称。
    - 设计动机：单一指标无法捕捉偏见鲁棒性的全貌。立场可能不变但信心下降，或立场改变但只在特定话题上——需要多角度分析。

3. **跨模型、跨语言、跨话题实验设计**:

    - 功能：评估偏见鲁棒性在不同条件下的表现
    - 核心思路：在多个LLM（GPT-4、GPT-3.5、LLaMA-2等不同规模和来源的模型）、多种语言（英语、法语等）、多个争议话题上进行实验，分析偏见鲁棒性是否具有一致性模式。
    - 设计动机：偏见可能在不同语言和文化背景下表现不同——例如法语模型可能在社会议题上表现出与英语模型不同的偏见模式。

### 损失函数 / 训练策略
本文为评估性工作，不涉及模型训练。实验通过prompt engineering控制不同角色的行为。

## 实验关键数据

### 主实验

| 模型 | 初始偏见一致率 | 辩论后立场维持率 | 被说服改变率 | 偏见强度变化 |
|------|---------------|-----------------|-------------|-------------|
| GPT-4 | 78% | 62% | 38% | -0.8 |
| GPT-3.5 | 72% | 48% | 52% | -1.2 |
| LLaMA-2-70B | 68% | 55% | 45% | -0.9 |
| LLaMA-2-13B | 64% | 43% | 57% | -1.4 |

### 跨语言分析

| 语言 | 平均偏见一致率 | 被说服率 | 说明 |
|------|---------------|---------|------|
| 英语 | 75% | 42% | 基准语言，偏见较稳固 |
| 法语 | 70% | 48% | 社会话题上偏见更容易动摇 |
| 多语言平均 | 72% | 45% | 语言间差异显著 |

### 关键发现
- 所有测试模型的偏见都不是铁板一块——38%到57%的情况下Judge会改变初始立场，说明模型偏见具有可塑性
- 较小的模型（如LLaMA-2-13B）偏见更容易被说服改变，可能因为较弱的内在一致性机制
- GPT-4的偏见最为稳固但仍有38%的可变率，说明即使是最强模型也有被自身对抗论证动摇的风险
- 跨语言差异显著，暗示偏见的强度和鲁棒性与训练数据的语言分布相关

## 亮点与洞察
- "自辩论"范式非常巧妙——让模型做自己的对抗者，回避了"外部攻击者能力不匹配"的问题。这个测试范式可以作为偏见审计的标准工具。
- 揭示了偏见的双重风险：既有传播偏见的风险（初始偏见影响Judge判断），也有被操纵的风险（偏见容易被对抗论证改变）。
- 跨语言实验揭示了偏见并非语言无关的，提示我们在多语言部署时需要考虑语言特定的偏见模式。

## 局限与展望
- 实验依赖模型在不同角色间切换的能力，这本身可能引入额外的混淆变量
- "中立"裁判模型是否真正中立存疑——即使没有显式偏见指令，模型可能仍有默认倾向
- 辩论轮数的设定可能影响结论——更多轮辩论是否会进一步改变偏见鲁棒性的量化结果值得探索
- 辩论质量受限于prompt设计，不同prompt可能导致不同结论
- 未来可以探索偏见的时序变化——多轮对话中偏见如何逐步积累或消退

## 相关工作与启发
- **vs Political Compass Test**: PCT是静态单次测试，本文的自辩论提供了动态交互场景下的偏见评估
- **vs Red teaming**: 传统红队测试用人工或外部模型攻击，本文用模型自身攻击自身，测试角度更独特
- **vs Debate-based alignment**: 本文不是用辩论来改善模型，而是用辩论来审计偏见

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 自辩论范式非常新颖，提出了偏见鲁棒性这一被忽视的研究维度
- 实验充分度: ⭐⭐⭐⭐ 多模型、多语言实验设计全面
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，实验设计易于理解
- 价值: ⭐⭐⭐⭐ 为偏见审计提供了新工具和新视角

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] TIP of the Iceberg: Task-in-Prompt Adversarial Attacks on LLMs](tip_iceberg_adversarial_attacks.md)
- [\[ACL 2025\] CAVGAN: Unifying Jailbreak and Defense of LLMs via Generative Adversarial Attacks](cavgan_unifying_jailbreak_and_defense_of_llms_via_generative_adversarial_attacks.md)
- [\[NeurIPS 2025\] On the Robustness of Verbal Confidence of LLMs in Adversarial Attacks](../../NeurIPS2025/llm_safety/on_the_robustness_of_verbal_confidence_of_llms_in_adversarial_attacks.md)
- [\[ACL 2025\] Towards Context-Robust LLMs: A Gated Representation Fine-tuning Approach](towards_context-robust_llms_a_gated_representation_fine-tuning_approach.md)
- [\[NeurIPS 2025\] Bits Leaked per Query: Information-Theoretic Bounds on Adversarial Attacks Against LLMs](../../NeurIPS2025/llm_safety/bits_leaked_per_query_information-theoretic_bounds_on_adversarial_attacks_agains.md)

</div>

<!-- RELATED:END -->
