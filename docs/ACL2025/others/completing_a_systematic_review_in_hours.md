---
title: >-
  [论文解读] Completing A Systematic Review in Hours instead of Months with Interactive AI Agents
description: >-
  [ACL 2025][systematic review] 提出 InsightAgent，一个以人为中心的交互式多 Agent 系统，通过语义聚类分区、多 agent 并行阅读和实时用户交互，将医学系统综述的撰写时间从数月缩短到约 1.5 小时，达到人类撰写质量的 79.7%。 领域现状：系统综述（Systematic R…
tags:
  - "ACL 2025"
  - "systematic review"
  - "multi-agent"
  - "interactive AI"
  - "human-in-the-loop"
  - "evidence synthesis"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/completing_a_systematic_review_in_hours/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/completing_a_systematic_review_in_hours/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Completing A Systematic Review in Hours instead of Months with Interactive AI Agents

**会议**: ACL 2025  
**arXiv**: [2504.14822](https://arxiv.org/abs/2504.14822)  
**代码**: [https://github.com/OSU-NLP-Group/InsightAgent](https://github.com/OSU-NLP-Group/InsightAgent)  
**领域**: 其他  
**关键词**: systematic review, multi-agent, interactive AI, human-in-the-loop, evidence synthesis  
**网页版**: [https://papernotes.org/ACL2025/others/completing_a_systematic_review_in_hours/](https://papernotes.org/ACL2025/others/completing_a_systematic_review_in_hours/)  

## 一句话总结
提出 InsightAgent，一个以人为中心的交互式多 Agent 系统，通过语义聚类分区、多 agent 并行阅读和实时用户交互，将医学系统综述的撰写时间从数月缩短到约 1.5 小时，达到人类撰写质量的 79.7%。

## 研究背景与动机

**领域现状**：系统综述（Systematic Review）是医学等高风险领域循证实践的基石，PubMed 上年发表量从 1990 年代的不到 50 篇增长到 2022 年的近 36,000 篇。现有 LLM 自动化方法（如 ChatCite、AutoSurvey）主要是全自动的文献调研系统。

**现有痛点**：传统系统综述极为耗时，需要数月完成。现有 LLM 方法存在三大问题：(1) 记录筛选精度低（precision 仅 20%），(2) 生成的综述内容泛泛且来源不可追溯，(3) 缺乏领域专家的实时介入机制，不适合严格的系统综述标准。

**核心矛盾**：完全自主的 AI agent 缺乏领域知识引导，导致筛选不准和总结不充分；而完全人工又耗时过长。如何在保证质量的前提下大幅加速？

**本文目标** 设计一个人-AI 协作的系统综述框架，让临床专家能实时监控和引导 AI agent 的文献阅读和综合过程。

**切入角度**：借鉴系统综述方法学中"多审稿人策略"的理念，将文献库语义分区后派多个 agent 并行处理，并提供直觉可视化界面让用户实时干预。

**核心 idea**：通过语义聚类分区 + 多 agent 并行阅读 + 可视化人机交互，实现高效高质的系统综述自动化。

## 方法详解

### 整体框架
三阶段 pipeline：Stage 1（语料映射和分区）→ Stage 2（多 Agent 并行阅读与证据综合，支持用户交互）→ Stage 3（最终综合）。输入为文献语料库 + 研究问题，输出为完整的系统综述报告。

### 关键设计

1. **语料映射与分区 (Stage 1)**:

    - 功能：将大规模文献库投影到 2D 可视化空间并自动分区。
    - 核心思路：使用 RSS (Radial Relevance-Similarity) Map 进行可视化——与研究问题更相关的文章放在圆心附近，语义相似的文章聚在一起。然后用 K-means 聚类（Elbow 法自动选 K，平均 9 个簇）对文献分区。
    - 设计动机：减少单个 agent 的工作负载和噪声干扰，同时为用户提供全局视图。实验证明相比单 agent，多 agent 分区设计的综述质量显著更高。

2. **多 Agent 并行阅读与证据综合 (Stage 2)**:

    - 功能：每个 agent 被分配一个文献簇，从最相关文章开始向外探索，筛选相关文献并增量式生成综合摘要。
    - 核心思路：agent 从 RSS Map 中心开始，每步选择 8 个最近邻文章中最相关的阅读。对每篇相关文章生成分笔记，遇到重叠或矛盾信息时与已有记忆合并：$M_{k+1} = f(M_k, S_j)$。所有合并操作记录在溯源树中，确保每个结论可追溯。各 agent 的记忆彼此隔离，直到最终综合阶段。
    - 设计动机：受系统综述多审稿人策略启发——不同子集分给不同审稿人可以减少个体偏差并加速初筛。增量式综合避免冗余并逐步构建连贯的知识库。

3. **用户交互机制**:

    - 功能：提供三种实时交互方式让领域专家引导 agent。
    - 核心思路：(1) **Path Navigation**: 用户在 RSS Map 上拖拽 agent 指针到被遗漏的文章。(2) **Chat Navigation**: 用自然语言指令调整 agent 策略（如"聚焦随机对照试验"）。(3) **Instruct Navigation**: 直接修改 agent 参数（如更严格的纳入标准）。每次交互后 agent 进入反思阶段，调和记忆冲突并调整策略。
    - 设计动机：完全自主的 agent 无法替代领域专家知识，交互让专家能纠正 agent 错误并注入领域洞察。实验显示交互使文章识别 F1 提升 47%。

4. **最终综合 (Stage 3)**:

    - 功能：整合各 agent 的局部证据库为连贯的系统综述报告。
    - 核心思路：按用户指定模板（引言、研究设计、关键发现、讨论、结论）生成最终报告，使用引用编号链接回原始文献和中间摘要，更新溯源树确保证据可追溯。

## 实验关键数据

### 主实验

| 系统 | 记录筛选 F1 (%) | 综述质量 (满分 100) |
|------|-------------|-----------------|
| BM25 (Top-100) | 25.3 | - |
| ChatCite (GPT-4) | - | 47.1 |
| AutoSurvey (GPT-4o) | 31.6 | 54.0 |
| InsightAgent_auto (Llama 3.3) | 64.3 | 60.9 |
| InsightAgent_auto (GPT-4o) | 60.0 | 62.4 |
| InsightAgent (Llama 3.3) | 83.8 | 70.2 |
| **InsightAgent (GPT-4o)** | **88.2** | **79.7** |

**关键结果**: InsightAgent(GPT-4o) 记录筛选 recall 达 98.5%，综述质量 79.7 分（人类撰写的 100 分中的 79.7%），用户平均仅需约 1.5 小时完成。

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 无交互 (auto) vs 有交互 | +27.2% 质量 | p = 3.43×10⁻⁷，统计显著 |
| 单 agent vs 多 agent | 多 agent 明显更优 | 减少噪声和工作负载 |
| Path Navigation 贡献 | 综合性和准确性提升最大 | 帮助 agent 发现遗漏文章 |
| Chat Navigation 贡献 | 研究深度提升最大 | 引导 agent 聚焦特定方面 |
| Instruct Navigation 贡献 | 写作质量提升最大 | 细粒度控制生成格式 |

### 关键发现
- **交互次数与信任度正相关**：用户交互越多，对系统的信任度越高（回归分析图 3 清晰展示了这一趋势）。
- **弱模型 + 好框架 > 强模型 + 弱框架**：InsightAgent_auto (Llama 3.3 70B) 就超过了 AutoSurvey (GPT-4o)。
- **GPT-4o 比 Llama 更擅长协作**：GPT-4o 作为 backbone 时，用户交互带来的质量提升更大 (+17.3 vs +9.3)。
- **用户满意度**: 交互模式下整体满意度提升 34.4%，"对系统推荐的信心"从 2.8/5 提升到 4.5/5。

## 亮点与洞察
- **溯源树（Provenance Tree）设计**非常巧妙：叶节点为文章级摘要，中间节点为增量综合，不同颜色标识不同 agent 的贡献。在高风险领域（医学），这种可追溯性是关键的信任机制。可以迁移到法律、金融等需要证据可追溯的场景。
- **RSS Map 可视化 + agent 轨迹展示**：将 agent 的"思考过程"可视化，让用户不仅看到结果还能理解过程。这对 agent 系统的可解释性有重要启发。
- **三种交互模式的层次化设计**：从粗粒度（Path）到中粒度（Chat）到细粒度（Instruct），覆盖了不同用户需求，是人机协作界面设计的好范例。

## 局限与展望
- 仅使用文章标题和摘要（受 LLM 上下文长度限制），未使用全文，可能遗漏关键细节。
- 评估的 15 篇系统综述全部来自生物医学领域，其他领域（如社会科学、工程）的适用性未验证。
- 综述质量评估依赖人工打分（2 位评估者），评估者间一致性和主观偏差是潜在问题。
- 1.5 小时的用户投入虽然远少于数月，但仍需要领域专家，无法完全取代专业知识。

## 相关工作与启发
- **vs AutoSurvey**: AutoSurvey 先检索 top-100 再自动生成，precision 低且无用户交互；InsightAgent 通过语义分区和多 agent 设计大幅提升精度，通过交互进一步拉开差距。
- **vs ChatCite**: ChatCite 做增量式反思摘要但不做检索，依赖用户提供文章集；InsightAgent 整合了检索和综合的全流程。

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个结合语义可视化 + 多 agent + 人机交互的系统综述框架
- 实验充分度: ⭐⭐⭐⭐ 15 篇 SR + 9 位医学专家用户研究，多维度评估
- 写作质量: ⭐⭐⭐⭐ 图文并茂，工作流清晰
- 价值: ⭐⭐⭐⭐⭐ 实际加速系统综述从数月到 1.5 小时，达到 79.7% 人类质量，极具应用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] IRIS: Interactive Research Ideation System for Accelerating Scientific Discovery](iris_interactive_research_ideation_system_for_accelerating_scientific_discovery.md)
- [\[NeurIPS 2025\] Evaluating In Silico Creativity: An Expert Review of AI Chess Compositions](../../NeurIPS2025/others/evaluating_in_silico_creativity_an_expert_review_of_ai_chess_compositions.md)
- [\[ACL 2025\] STRICTA: Structured Reasoning in Critical Text Assessment for Peer Review and Beyond](stricta_structured_reasoning_in_critical_text_assessment_for_peer_review_and_bey.md)
- [\[ACL 2025\] What Matters in Evaluating Book-Length Stories? A Systematic Study of Long Story Evaluation](what_matters_in_evaluating_book-length_stories_a_systematic_study_of_long_story_.md)
- [\[ACL 2025\] Contextual Experience Replay for Self-Improvement of Language Agents](contextual_experience_replay_for_self-improvement_of_language_agents.md)

</div>

<!-- RELATED:END -->
