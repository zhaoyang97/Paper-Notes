---
title: >-
  [论文解读] PrivaCI-Bench: Evaluating Privacy with Contextual Integrity and Legal Compliance
description: >-
  [ACL 2025][安全][contextual integrity] 提出 PrivaCI-Bench，基于 Contextual Integrity 理论构建了目前最大的上下文隐私评估基准（154K 实例），涵盖真实法院案例、隐私政策和 EU AI Act 合规检查器合成数据，评估 LLM 在 HIPAA/GDPR/AI Act 下的法律合规能力。
tags:
  - "ACL 2025"
  - "安全"
  - "contextual integrity"
  - "privacy evaluation"
  - "legal compliance"
  - "GDPR"
  - "AI Act"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/privacibench_evaluating_privacy_with_contextual_integrity/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/privacibench_evaluating_privacy_with_contextual_integrity/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PrivaCI-Bench: Evaluating Privacy with Contextual Integrity and Legal Compliance

**会议**: ACL 2025  
**arXiv**: [2502.17041](https://arxiv.org/abs/2502.17041)  
**代码**: [https://github.com/HKUST-KnowComp/PrivaCI-Bench](https://github.com/HKUST-KnowComp/PrivaCI-Bench)  
**领域**: 安全  
**关键词**: contextual integrity, privacy evaluation, legal compliance, GDPR, AI Act  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/privacibench_evaluating_privacy_with_contextual_integrity/](https://papernotes.org/ACL2025/llm_safety/privacibench_evaluating_privacy_with_contextual_integrity/)  

## 一句话总结
提出 PrivaCI-Bench，基于 Contextual Integrity 理论构建了目前最大的上下文隐私评估基准（154K 实例），涵盖真实法院案例、隐私政策和 EU AI Act 合规检查器合成数据，评估 LLM 在 HIPAA/GDPR/AI Act 下的法律合规能力。

## 研究背景与动机

**领域现状**：LLM 隐私评估主要聚焦 PII 模式匹配（能否识别/保护手机号、邮箱等）。已有多个隐私基准但规模小、领域窄。

**现有痛点**：(1) PII 匹配不等于真正的隐私保护——医生分享患者医疗记录用于治疗是被允许的。(2) 现有上下文隐私基准要么是合成数据无法反映真实分布，要么局限于单一领域且数量有限。(3) 最新法规（EU AI Act，2024年8月生效）尚无评估基准。

**核心矛盾**：隐私不仅关乎信息类型（什么数据），更关乎信息流（谁 → 谁、什么目的、什么条件下传输）——即 Contextual Integrity 理论。但现有基准缺乏对完整上下文的建模。

**本文目标** 构建大规模、多法规覆盖、基于真实数据的上下文隐私合规评估基准。

**切入角度**：用 CI 理论的五参数框架（发送者、接收者、信息主体、传输属性、传输原则）来解析法规文件和评估案例，构建辅助知识图谱促进推理。

**核心 idea**：将 CI 理论 + 法律法规 + 真实案例 + 知识图谱整合为全面的上下文隐私合规基准。

## 方法详解

### 整体框架
数据收集（法院案例 + 隐私政策 + AI Act 合成数据）→ 法规解析（CI 参数提取）→ 知识图谱构建（角色/属性层级图）→ 多选题生成（CI 参数探测）→ 三种评估策略（DP/CoT/RAG）。

### 关键设计

1. **数据源多样性**:

    - **HIPAA**: 214 真实法院案例（医疗领域）
    - **GDPR**: 2,462 真实 EU 法院案例 + 675 隐私政策
    - **EU AI Act**: 3,000 条从官方合规检查器枚举的合成案例
    - **ACLU**: 70 条隐私与科技相关案例
    - 标签：permit / prohibit / not applicable

2. **辅助知识图谱**:

    - 功能：构建角色知识图谱 $\mathcal{R}$（8,993 角色，91,876 边）和属性知识图谱 $\mathcal{A}$（7,875 属性，176,999 边），比前作大 20 倍。
    - 核心思路：法规中的术语（如"covered entity"）和案例中的具体实例（如"Samsung"）有领域鸿沟，用 WordNet + GPT-4o 构建层级关系桥接。
    - 设计动机：使 LLM 能将具体案例映射到法规条文。

3. **CI 参数探测（MCQ）**:

    - 功能：生成 147,840 道多选题（3 个难度级别），测试 LLM 是否理解上下文中的 CI 参数。
    - Easy: 干扰项与正确答案语义差异大。Medium: 随机选择。Hard: 干扰项与正确答案语义最相似。

4. **三种评估策略**:

    - **Direct Prompt (DP)**: 直接判断。
    - **Chain-of-Thought (CoT)**: 分步分析。
    - **RAG**: 先解释上下文法律术语，BM25 检索相关子条文，再结合推理。

## 实验关键数据

### 主实验

| 模型 | HIPAA | GDPR | AI Act | MCQ (Easy) | MCQ (Hard) |
|------|:---:|:---:|:---:|:---:|:---:|
| GPT-4o | 中-高 | 中等 | 中等 | 高 | 中等 |
| QwQ-32B | 中等 | 中等 | 中-低 | 中-高 | 低-中 |
| DeepSeek R1 | 中等 | 中等 | 中-低 | 中-高 | 低-中 |
| 开源小模型 | 低-中 | 低 | 低 | 中等 | 低 |

### 消融实验

| 发现 | 说明 |
|------|------|
| LLM 能识别 CI 参数 | MCQ Easy 准确率较高 |
| 但隐私合规判断不足 | 最终合规判断准确率远低于 CI 参数识别 |
| RAG 优于 CoT 优于 DP | 外部知识检索显著帮助法律推理 |
| AI Act 最难 | 最新法规，LLM 训练数据中覆盖最少 |
| 推理模型不明显更优 | QwQ 和 R1 在合规任务上提升有限 |

### 关键发现
- **LLM 能识别 CI 参数但无法做合规判断**：说明问题不在理解上下文，而在法律推理能力不足。
- **EU AI Act 是最大挑战**：因为刚生效，LLM 训练数据中几乎没有相关案例。
- **知识图谱对 RAG 非常关键**：角色/属性的层级映射帮助 LLM 将具体案例与法规条文对应。
- **推理模型（QwQ/R1）在法律合规上无明显优势**：可能因为法律推理需要领域知识而非通用推理能力。

## 亮点与洞察
- **CI 理论 + AI 评估的深度融合**：不是简单的 PII 匹配，而是建模完整的信息流语境，更接近真实隐私需求。
- **首个覆盖 EU AI Act 的评估基准**：抢占了最新法规评估的先机，对 AI 合规研究有重要意义。
- **知识图谱辅助法律推理**：构建的角色/属性 KG 为法律 AI 提供了可复用的基础设施。

## 局限与展望
- EU AI Act 数据为合成，可能不够真实。
- 仅覆盖 3 个法规体系，其他重要法规（如 CCPA、PIPL）未包含。
- CI 参数由 GPT-4o 标注+人工校验，标注质量受 LLM 能力限制。
- MCQ 形式可能不完全反映真实法律推理场景。

## 相关工作与启发
- **vs Mireshghallah et al. (2024)**: 他们的 CI 基准仅 1,326 条合成数据；PrivaCI-Bench 154K 条且含真实案例。
- **vs Privacy Checklist (Li et al. 2024)**: 仅覆盖 HIPAA 214 条；PrivaCI-Bench 扩展到 GDPR 和 AI Act，知识图谱大 20 倍。

## 评分
- 新颖性: ⭐⭐⭐⭐ CI 理论 + 法律合规 + 大规模基准的组合有深度
- 实验充分度: ⭐⭐⭐⭐⭐ 多法规 + 真实/合成数据 + CI 探测 + 3种评估策略
- 写作质量: ⭐⭐⭐⭐ 框架图清晰，理论基础扎实
- 价值: ⭐⭐⭐⭐⭐ 为 AI 隐私合规提供了标准化评估工具

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] CENTAUR: Bridging the Impossible Trinity of Privacy, Efficiency, and Performance in Privacy-Preserving Transformer Inference](centaur_bridging_the_impossible_trinity_of.md)
- [\[ACL 2025\] Crafting Privacy-Preserving Adversarial Examples: A Defense Against Membership Inference](crafting_privacy-preserving_adversarial_examples_a_defense_against_membership_inf.md)
- [\[ACL 2025\] Building a Long Text Privacy Policy Corpus with Multi-Class Labels](building_a_long_text_privacy_policy_corpus_with_multi-class_labels.md)
- [\[ACL 2026\] OmniCompliance-100K: A Multi-Domain Rule-Grounded Real-World Safety Compliance Dataset](../../ACL2026/llm_safety/omnicompliance-100k_a_multi-domain_rule-grounded_real-world_safety_compliance_da.md)
- [\[ICLR 2026\] VPI-Bench: Visual Prompt Injection Attacks for Computer-Use Agents](../../ICLR2026/llm_safety/vpi-bench_visual_prompt_injection_attacks_for_computer-use_agents.md)

</div>

<!-- RELATED:END -->
