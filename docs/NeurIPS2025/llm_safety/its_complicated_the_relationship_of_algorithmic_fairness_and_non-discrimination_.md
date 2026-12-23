---
title: >-
  [论文解读] It's Complicated: The Relationship of Algorithmic Fairness and Non-Discrimination Provisions for High-Risk Systems in the EU AI Act
description: >-
  [NeurIPS 2025][安全][EU AI Act] 本文系统分析了欧盟AI法案（EU AI Act）中针对高风险AI系统的反歧视条款与机器学习算法公平性领域之间的复杂关系，揭示了法律条文在输入侧偏差检测、输出侧保护缺失、标准化挑战等方面的关键缝隙，为计算机科学与法学跨学科协作提供了基础框架。
tags:
  - "NeurIPS 2025"
  - "安全"
  - "EU AI Act"
  - "高风险AI系统"
  - "算法公平性"
  - "反歧视法"
  - "标准化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_safety/its_complicated_the_relationship_of_algorithmic_fairness_and_non-discrimination_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_safety/its_complicated_the_relationship_of_algorithmic_fairness_and_non-discrimination_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# It's Complicated: The Relationship of Algorithmic Fairness and Non-Discrimination Provisions for High-Risk Systems in the EU AI Act

**会议**: NeurIPS 2025  
**arXiv**: [2501.12962](https://arxiv.org/abs/2501.12962)  
**代码**: 无  
**领域**: 安全  
**关键词**: EU AI Act, 高风险AI系统, 算法公平性, 反歧视法, 标准化  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_safety/its_complicated_the_relationship_of_algorithmic_fairness_and_non-discrimination_/](https://papernotes.org/NeurIPS2025/llm_safety/its_complicated_the_relationship_of_algorithmic_fairness_and_non-discrimination_/)  

## 一句话总结

本文系统分析了欧盟AI法案（EU AI Act）中针对高风险AI系统的反歧视条款与机器学习算法公平性领域之间的复杂关系，揭示了法律条文在输入侧偏差检测、输出侧保护缺失、标准化挑战等方面的关键缝隙，为计算机科学与法学跨学科协作提供了基础框架。

## 研究背景与动机

**领域现状**：欧盟于2024年通过了全球首部综合性AI法规——AI法案（AIA），建立了基于风险分级的监管框架，将AI系统分为不可接受风险、高风险、特定风险和一般系统四个等级。与此同时，机器学习领域的算法公平性已发展为成熟的研究方向，拥有丰富的公平性度量指标（如统计均等、机会均等等）和偏差缓解方法（预处理、训练中、后处理三个阶段）。

**现有痛点**：AI法案虽然包含了反歧视相关条款，但法律语言与技术概念之间存在显著鸿沟。法律学者难以理解算法公平性的技术实现，计算机科学家也难以把握法律条文的精确含义。更关键的是，AI法案对偏差（bias）未给出明确定义，条款主要关注训练数据的输入侧，而对算法输出的歧视性缺乏直接规制。

**核心矛盾**：AI法案本质上是一部产品安全法规，而非个人权利保护法。这导致其反歧视条款偏向于对AI提供商（provider）的产品合规要求，而非对受影响个人的权利保障。此外，不同公平性度量之间存在数学上的不可兼容性，AI法案选择哪种度量标准将直接影响合规判断。

**本文目标** (1) 为计算机科学背景的学者提供EU非歧视法的入门介绍；(2) 系统分析AI法案中高风险系统的反歧视条款与算法公平性的关系；(3) 探讨标准化进程和传统非歧视法与AI法案的互动。

**切入角度**：从跨学科视角出发，逐条分析AI法案中与反歧视相关的条款（Articles 9, 10, 13, 15等），将法律文本映射到算法公平性的技术概念上。

**核心 idea**：EU AI法案的反歧视条款主要关注输入侧偏差检测而忽略输出侧，且作为产品安全法缺乏个人权利保护维度，需要与传统非歧视法协同工作。

## 方法详解

### 整体框架

本文采用法律文本分析方法，首先扫描AI法案全文中与"discrimination"、"fundamental right"、"fairness"、"bias"相关的术语，定位核心条款，然后逐条分析其技术含义和实施挑战，最终讨论标准化进程和与现有法律的互动关系。

### 关键设计

1. **EU反歧视法体系梳理（Section 2.1）**:

    - 功能：为技术研究者建立法律概念基础
    - 核心思路：EU反歧视法区分三种歧视类型——**直接歧视**（基于受保护属性的差别对待，不要求故意）、**间接歧视**（看似中立的规则产生歧视性效果，可通过正当目的辩护）和**交叉歧视**（多个受保护属性交叉产生的歧视，如性别×年龄）。特别是交叉歧视对AI系统尤为重要，因为模型使用多维输入且歧视可能只出现在属性交叉处。
    - 设计动机：技术研究者普遍不了解法律中的歧视分类，而这直接影响对AI法案条款的理解

2. **高风险系统反歧视条款深度分析（Section 3.3）**:

    - 功能：将AI法案的法律条文映射到算法公平性的技术框架
    - 核心思路：识别出三个核心条款——
        - **Article 10(2)(f)**：要求对训练/验证/测试数据进行偏差检查，但仅针对输入侧，且"bias"未定义
        - **Article 10(2)(g)**：要求实施偏差检测、预防和缓解措施，看似借鉴了公平性度量，但同样只针对输入数据
        - **Article 15(4)**：唯一涉及输出侧的条款，但仅限于持续学习系统的反馈循环场景
    - 设计动机：揭示AI法案在输入-输出保护上的不对称性，这可能导致系统性的保护缺失

3. **标准化与传统法律互动分析（Sections 4-5）**:

    - 功能：讨论AI法案落地实施的关键路径和潜在问题
    - 核心思路：AI法案的具体技术要求将通过CEN/CENELEC的标准化进程确定，但标准化工作必须在法律条文的边界内进行——如果法律只要求输入侧偏差分析而不涉及输出侧，标准化也不一定能超越这一范围。同时，由于AI法案作为lex specialis可能优先于一般法律适用，但在其不覆盖的领域（如输出侧歧视），传统EU非歧视法（如种族平等指令2000/43/EC）和基本权利宪章（CFR）仍然适用。
    - 设计动机：防止标准化过程产生虚假的安全感，并强调多层法律保护的重要性

## 实验关键数据

### 主要发现总结

| AI法案条款 | 关注焦点 | 算法公平性关联 | 关键缺陷 |
|-----------|----------|--------------|---------|
| Article 9 AIA | 风险管理体系 | 间接链接（通过基本权利） | 不直接提及歧视 |
| Article 10(2)(f) | 训练数据偏差检查 | 直接关联 | 仅输入侧、bias未定义 |
| Article 10(2)(g) | 偏差缓解措施 | 直接关联 | 方法不明确、标准待定 |
| Article 15(4) | 输出偏差（反馈循环） | 直接关联 | 仅限持续学习系统 |
| Article 10(5) | 允许处理特殊个人数据 | 间接关联 | 仅限高风险体制 |

### 法律保护覆盖分析

| 保护层面 | AI法案覆盖? | 传统非歧视法覆盖? | 说明 |
|---------|-----------|----------------|------|
| 训练数据偏差 | ✓ (Art.10) | 间接 | AI法案主要保护区域 |
| 算法输出歧视 | △ (仅反馈循环) | ✓ | AI法案明显缺口 |
| 部署后影响评估 | 仅公共机构 (Art.27) | ✓ | 私营企业不受约束 |
| 交叉歧视 | 不明确 | 争议中 | ECJ尚未明确承认 |

### 关键发现
- AI法案中"bias"一词从未被定义，这给后续标准化工作带来了巨大的解释空间和不确定性
- AI法案作为产品安全法规，其反歧视保护是面向提供商的合规义务，而非面向个人的权利——这与GDPR形成鲜明对比
- 公平性度量的不可兼容性（Chouldechova定理、Kleinberg不可能结果）意味着满足一个度量可能违反另一个，而AI法案未指定使用哪种度量

## 亮点与洞察
- **输入-输出保护不对称性的发现**是本文最核心的洞察——Article 10只规制训练数据偏差，Article 15仅覆盖反馈循环输出，这意味着非持续学习系统的歧视性输出在AI法案框架内几乎不受规制。这个发现对AI合规实践有直接指导意义
- **"fairness hacking"概念的引用**——由于公平性度量可自由选择，提供商可以挑选对自己最有利的度量来声称合规（d-hacking），这提醒标准化过程需要前置地确定度量选择策略
- **lex specialis框架的应用**清晰地理顺了AI法案与传统非歧视法的关系——AI法案覆盖的领域优先适用，不覆盖的领域由一般法律补充，这可迁移到其他新兴技术法规的分析中

## 局限与展望
- 论文聚焦于高风险系统的条款分析，对通用人工智能（GPAI）模型的反歧视规制讨论较少，而LLM正属于GPAI范畴
- 分析主要基于法律文本，缺乏实证案例——AI法案2025年才开始分阶段实施，学术研究如何转化为标准化实践仍有待观察
- 未深入讨论LLM时代公平性度量的特殊挑战（如生成文本中的偏见衡量），仅简要提及
- 对如何在技术上实现Article 10(2)(f)要求的"输入数据偏差检查"缺乏具体方案建议

## 相关工作与启发
- **vs Wachter et al. (2021)**: 他们提出了连接算法公平性与ECJ判例法的度量指标，但发表于AI法案通过之前，未涉及AIA条文分析
- **vs Weerts et al. (2023)**: 在计算机科学与法学互动方面最相似的工作，但未聚焦AI法案
- **vs Bosoer et al. (2023)**: 也分析了AI法案的反歧视条款，但仅基于草案版本且未强调与计算机科学的交互

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次系统性地将AI法案反歧视条款与算法公平性技术对齐分析
- 实验充分度: ⭐⭐⭐ 法律文本分析细致，但缺乏实证验证和技术实验
- 写作质量: ⭐⭐⭐⭐ 跨学科写作清晰，术语使用精准，结构逻辑严密
- 价值: ⭐⭐⭐⭐ 对AI法规合规实践和标准化进程具有重要参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Unifying Proportional Fairness in Centroid and Non-Centroid Clustering](unifying_proportional_fairness_in_centroid_and_non-centroid_clustering.md)
- [\[NeurIPS 2025\] Fairness under Competition](fairness_under_competition.md)
- [\[NeurIPS 2025\] Keep It Real: Challenges in Attacking Compression-Based Adversarial Purification](keep_it_real_challenges_in_attacking_compression-based_adversarial_purification.md)
- [\[NeurIPS 2025\] Influence Functions for Edge Edits in Non-Convex Graph Neural Networks](influence_functions_for_edge_edits_in_non-convex_graph_neural_networks.md)
- [\[ICML 2026\] Exploring Systems-Thinking Approaches to Loss of Control Risk](../../ICML2026/llm_safety/exploring_systems-thinking_approaches_to_loss_of_control_risk.md)

</div>

<!-- RELATED:END -->
