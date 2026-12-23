---
title: >-
  [论文解读] Bridging the Skills Gap: A Course Model for Modern Generative AI Education
description: >-
  [AAAI 2026 (EAAI Symposium)][生成式AI教育] 本文提出了一个面向本科和研究生计算机科学学生的生成式 AI 应用课程模型，通过混合方法调查表明该课程在弥合产业界与学术界之间的生成式 AI 技能差距方面效果显著，学生普遍认为课程有价值且有效。 领域现状：生成式 AI（如 ChatGPT、GitHub…
tags:
  - "AAAI 2026 (EAAI Symposium)"
  - "生成式AI教育"
  - "课程设计"
  - "技能差距"
  - "计算机科学教育"
  - "软件开发"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/others/bridging_the_skills_gap_a_course_model_for_modern_generative_ai_education/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/others/bridging_the_skills_gap_a_course_model_for_modern_generative_ai_education/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bridging the Skills Gap: A Course Model for Modern Generative AI Education

**会议**: AAAI 2026 (EAAI Symposium)  
**arXiv**: [2511.11757](https://arxiv.org/abs/2511.11757)  
**代码**: 无  
**领域**: AI 教育  
**关键词**: 生成式AI教育, 课程设计, 技能差距, 计算机科学教育, 软件开发  
**网页版**: [https://papernotes.org/AAAI2026/others/bridging_the_skills_gap_a_course_model_for_modern_generative_ai_education/](https://papernotes.org/AAAI2026/others/bridging_the_skills_gap_a_course_model_for_modern_generative_ai_education/)  

## 一句话总结

本文提出了一个面向本科和研究生计算机科学学生的生成式 AI 应用课程模型，通过混合方法调查表明该课程在弥合产业界与学术界之间的生成式 AI 技能差距方面效果显著，学生普遍认为课程有价值且有效。

## 研究背景与动机

**领域现状**：生成式 AI（如 ChatGPT、GitHub Copilot、Midjourney 等）工具已经深刻改变了软件开发和各行业的工作方式。产业界对掌握生成式 AI 工具的人才需求急剧增长，AI 素养已成为就业市场的重要竞争力。

**现有痛点**：作者观察到两个明显的断裂：（1）产业界日益重视生成式 AI 能力，但高等教育机构尚未将其纳入正式课程体系。即便是美国排名最靠前的计算机科学系，教授的也主要是 AI 的底层机制和框架（如机器学习原理、深度学习架构），而非现有生成式 AI 工具的实际应用；（2）学生在课外自发使用生成式 AI 工具，但缺乏正式的指导和培训，可能导致不当使用、依赖性过强或错失工具的真正潜力。

**核心矛盾**：教育者对在课堂中教授生成式 AI 工具持犹豫态度（担心学术诚信、工具快速迭代等问题），但学生和产业界的需求真实且迫切。这种"教育供给"与"市场需求"之间的鸿沟持续扩大。

**本文目标**：（1）设计一门系统性的生成式 AI 应用课程；（2）评估该课程的教学效果；（3）提供可复制的课程模型和实施建议。

**切入角度**：作者从一所私立研究型大学的实际教学经验出发，由授课教师和一名研究生共同撰写，结合数据分析和双视角反思（教师+学生），提供第一手的课程实施与评估报告。

**核心 idea**：设计并实施一门专注于生成式 AI 工具在软件开发中应用的课程，通过混合方法实证研究验证其效果，并提炼可推广的课程模型。

## 方法详解

### 整体框架

课程面向计算机科学本科和研究生，核心目标是教授学生如何负责地、专业地使用生成式 AI 工具进行软件开发。课程结构包括：理论讲授（生成式 AI 基础原理）、工具实操（主流 AI 编码助手的使用）、项目实践（使用 AI 工具完成软件工程项目）、以及伦理讨论（负责任使用 AI 的准则）。

### 关键设计

1. **课程内容模块化设计**:

    - 功能：覆盖从基础概念到高级应用的完整知识体系。
    - 核心思路：课程分为多个模块，包括 prompt engineering、代码生成与审查、AI 辅助调试、AI 工具评估与选择、以及 AI 伦理与责任使用。每个模块包含理论讲解和动手实验（lab），确保知识的即学即用。
    - 设计动机：生成式 AI 工具更新迅速，因此课程设计强调"方法论"而非特定工具，让学生掌握评估和适应新工具的能力。

2. **混合方法评估体系**:

    - 功能：系统评估课程的有效性和学生的学习体验。
    - 核心思路：使用两轮混合方法调查（mixed method surveys），结合定量评分（Likert 量表）和定性反馈（开放式问题），从课程价值感知、技能提升、课程内容满意度等多个维度进行评估。
    - 设计动机：单一的定量指标无法捕捉教育的复杂性，混合方法可以兼顾统计显著性和深层理解。

3. **双视角反思机制**:

    - 功能：提供教学实施的多维度洞察。
    - 核心思路：论文独特地由授课教师和一名选课研究生共同撰写，分别从教学设计者和学习者的角度反思课程的优势、挑战和改进方向。
    - 设计动机：教育研究常常只呈现教师视角，缺乏学生的真实感受。双视角写作增强了研究的可信度和全面性。

### 损失函数 / 训练策略

不适用（本文为教育研究论文，非技术方法论文）。

## 实验关键数据

### 主实验

| 评估维度 | 指标 | 结果 | 说明 |
|----------|------|------|------|
| 课程价值 | 学生认为有价值的比例 | 绝大多数 (overwhelming) | 学生普遍认同课程填补了教育空白 |
| 课程效果 | 学生认为有效的比例 | 绝大多数 (overwhelming) | 技能提升感知显著 |
| 技能差距 | 课前vs课后AI工具熟练度 | 显著提升 | 自我评估的AI能力大幅增长 |
| 就业准备 | 就业市场准备度 | 提升 | 学生感到更有信心面对AI驱动的工作环境 |

### 消融实验

| 课程组成部分 | 效果评估 | 说明 |
|-------------|---------|------|
| 理论+实操完整课程 | 最佳 | 完整课程体验最受欢迎 |
| 仅理论讲授 | 不足 | 学生需要动手实践才能真正掌握工具使用 |
| 仅工具实操 | 不足 | 缺乏理论基础导致使用效率低下 |
| 含伦理讨论 | 增值 | 帮助学生建立负责任使用AI的意识 |

### 关键发现

- 学生对课程的整体满意度非常高，认为这类课程在当前高等教育中严重缺乏。
- Prompt engineering 和 AI 辅助代码审查是学生认为最有价值的技能。
- 学生在课后对 AI 工具的使用更加审慎和有策略性，而非盲目依赖。
- 研究生和本科生对课程的需求侧重点有所不同：研究生更关注研究场景中的 AI 应用，本科生更关注就业竞争力。

## 亮点与洞察

- **填补教育空白的及时性**：这是少有的系统性研究如何在正式课程中教授生成式 AI 应用的论文，对全球计算机科学教育具有参考价值。
- **双视角写作**：教师与学生共同撰文的方式在教育研究中少见，提供了更全面和诚实的课程评估。
- **可复制性强**：论文提供了详细的课程结构和实施建议，其他院校可以快速参考和调整。

## 局限与展望

- 研究在单一大学进行，缺乏多校验证，样本量可能有限。
- 课程效果的长期追踪缺失——学生毕业后是否真的在工作中更好地使用了 AI 工具？
- 生成式 AI 工具迭代极快，课程内容的时效性是一个持续挑战。
- 未涉及非 CS 专业学生的 AI 素养培养，但这一需求同样迫切。
- 可以考虑引入更客观的技能评估指标（如编码任务完成质量）来补充自评数据。

## 相关工作与启发

- **vs 传统 AI/ML 课程**: 传统课程教授 AI 原理和模型训练，本课程聚焦于现有 AI 工具的应用，两者互补而非替代。
- **vs 行业培训**: 企业内部 AI 培训通常针对特定工具，缺乏系统性和学术深度。本课程在学术框架内提供更全面的知识体系。
- 这篇论文提示我们：AI 教育不应该只停留在"教会机器学习"层面，更应该包含"如何使用 AI 工具"的实践技能培养。

## 评分

- 新颖性: ⭐⭐⭐ 课程设计本身不算技术创新，但研究视角和双视角写作有新意
- 实验充分度: ⭐⭐⭐ 混合方法调查有一定说服力，但样本有限且缺乏对照组
- 写作质量: ⭐⭐⭐⭐ 结构清晰，教师和学生双视角的叙事方式引人入胜
- 价值: ⭐⭐⭐⭐ 对AI教育领域有重要的实践参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] STEM Faculty Perspectives on Generative AI in Higher Education](stem_faculty_perspectives_on_generative_ai_in_higher_education.md)
- [\[AAAI 2026\] Judging by the Rules: Compliance-Aligned Framework for Modern Slavery Statement Monitoring](judging_by_the_rules_compliance-aligned_framework_for_modern_slavery_statement_m.md)
- [\[ICML 2026\] Comprehensive AI Governance Requires Addressing Non-Model Gains](../../ICML2026/others/comprehensive_ai_governance_requires_addressing_non-model_gains.md)
- [\[ICML 2026\] Beyond Model Readiness: Institutional Readiness for AI Deployment in Public Systems](../../ICML2026/others/beyond_model_readiness_institutional_readiness_for_ai_deployment_in_public_syste.md)
- [\[AAAI 2026\] Model Change for Description Logic Concepts](model_change_for_description_logic_concepts.md)

</div>

<!-- RELATED:END -->
