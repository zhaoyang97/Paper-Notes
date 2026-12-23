---
title: >-
  [论文解读] Consistency in Language Models: Current Landscape, Challenges, and Future Directions
description: >-
  [ICML 2025 (Workshop on Reliable and Responsible Foundation Models)][LLM评测][LLM一致性] 系统综述了 LLM 一致性研究的全景，提出包含逻辑一致性（否定/对称/传递）、语义一致性、事实/信息一致性和非逻辑一致性（道德/规范）的分类体系，分析了 2019-2025 年间评测方法的不足，并呼吁建立标准化多语言基准和跨学科方法。
tags:
  - "ICML 2025 (Workshop on Reliable and Responsible Foundation Models)"
  - "LLM评测"
  - "LLM一致性"
  - "行为一致性"
  - "评测框架"
  - "多语言"
  - "可信AI"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/llm_evaluation/consistency_in_language_models_current_landscape_challenges_and_future_direction/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/llm_evaluation/consistency_in_language_models_current_landscape_challenges_and_future_direction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Consistency in Language Models: Current Landscape, Challenges, and Future Directions

**会议**: ICML 2025 (Workshop on Reliable and Responsible Foundation Models)  
**arXiv**: [2505.00268](https://arxiv.org/abs/2505.00268)  
**代码**: 无  
**领域**: LLM 可靠性 / 评测与基准  
**关键词**: LLM一致性, 行为一致性, 评测框架, 多语言, 可信AI  
**网页版**: [https://papernotes.org/ICML2025/llm_evaluation/consistency_in_language_models_current_landscape_challenges_and_future_direction/](https://papernotes.org/ICML2025/llm_evaluation/consistency_in_language_models_current_landscape_challenges_and_future_direction/)  

## 一句话总结

系统综述了 LLM 一致性研究的全景，提出包含逻辑一致性（否定/对称/传递）、语义一致性、事实/信息一致性和非逻辑一致性（道德/规范）的分类体系，分析了 2019-2025 年间评测方法的不足，并呼吁建立标准化多语言基准和跨学科方法。

## 研究背景与动机

**一致性是信任的前提**：一致性——在相似场景产生相似输出、避免自相矛盾——是用户信任 AI 系统的基本期望，也是在高风险领域（医疗、法律、金融）部署的必要条件。然而当前最先进的 LLM 频繁表现出不一致行为。

**概念混乱与标准缺失**：现有研究对"一致性"没有统一定义，作者各自定义、互相矛盾甚至直接省略定义。评测指标分散、数据集碎片化、方法不可复现，导致无法准确估计模型的一致性水平，存在高估性能和低估风险的危险。

**核心动机**：梳理一致性研究的完整版图，建立清晰的分类体系，识别研究空白，为社区提供未来方向的路线图。本文限于纯文本 LLM 的一致性分析。

## 方法详解

### 整体框架

本文是综述/立场论文，采用系统文献回顾方法，聚焦 2019-2025 年间显式研究 LLM 一致性的同行评审论文和有影响力的预印本。分析维度包括：(1) 一致性的术语与分类；(2) 涵盖的 NLP 任务；(3) 数据集规模与可获取性；(4) 评估模型类型；(5) 评估方法与指标；(6) 改进一致性的方法。

### 关键设计

1. **行为一致性的二级分类体系**:
    - 功能：将散乱的一致性概念组织为结构化分类，区分逻辑/形式一致性与非逻辑/非形式一致性
    - 核心分类：
        - **逻辑一致性** (Jang et al., 2022)：(a) 否定一致性 $p \Leftrightarrow \neg p$ 为假；(b) 对称一致性 $f(x,y) = f(y,x)$；(c) 传递一致性 $X \to Y \land Y \to Z \Rightarrow X \to Z$；(d) 语义一致性 $f(X) = f(Y)$ 当 $X, Y$ 语义等价
        - **非逻辑一致性**：道德一致性（跨场景保持非矛盾道德立场）、规范一致性（相似情境应用相同规范）
        - **事实/信息一致性**：生成内容不与源文档矛盾（关联幻觉/忠实性问题）
    - 设计动机：现有研究术语混乱是阻碍进展的核心问题，建立清晰分类是标准化评测的第一步

2. **评测方法的系统分析与批判**:
    - 功能：从输入采样、输出采样、基础指标、聚合方式四个层面分析现有评测框架的优劣
    - 核心发现：
        - 输入采样（创建释义/等价提示）比输出采样更可靠，因为高温度采样会人为放大不一致性
        - 基础指标从早期 token 匹配（完全匹配率）进化到语义相似度（BERTScore、蕴含/矛盾分数）
        - 聚合方式几乎都是简单平均，仅 Mündler et al. (2024) 使用矛盾分数的序贯聚合，Kuhn et al. (2023) 使用语义熵
    - 设计动机：揭示评测方法的局限性，为设计更全面的基准提供依据

3. **多语言与跨语言一致性的空白分析**:
    - 功能：识别一致性研究中最被忽视的维度——跨语言一致性
    - 核心证据：Shen et al. (2024) 发现安全护栏在非英语中更易被绕过；Xing et al. (2024) 发现不同语言查询同一知识会得到不一致的事实信息；Jin et al. (2023) 发现跨语言医疗建议不一致；Zhou & Zhang (2024) 发现双语模型在不同语言中表达不同政治立场
    - 设计动机：73% 的 LLM 训练数据为英语（Longpre et al., 2023），语言间的训练数据不平衡必然导致跨语言一致性问题，这对全球部署至关重要

### 改进一致性的现有方法

现有方法分为两类：(1) **微调方法**——Elazar et al. (2021) 设计自定义损失函数，Raj et al. (2025) 使用知识蒸馏和合成一致性数据集；(2) **自一致性方法**——Wang et al. (2023) 的 self-consistency 和 Wei et al. (2022) 的 chain-of-thought 确保推理过程与答案一致。论文指出这些方法仅治标不治本，缺乏从表征空间、预训练策略、架构设计层面的根本性解决方案。

## 实验关键数据

### 主实验：一致性研究现状统计

| 分析维度 | 统计结果 | 说明 |
|---------|---------|------|
| 模型架构 | >2/3 使用 decoder-only/encoder-decoder (GPT/OPT/BART/T5) | 约 1/4 研究涉及 BERT 类 encoder-only 模型 |
| 专有模型 | >50% 论文测试 GPT-4 等闭源模型 | 权重不公开限制了复现和根因分析 |
| 任务类型 | QA > 摘要 > NLI > 推理 | 约 1/3 研究使用非标准自定义任务 |
| 数据集共享 | 多数公开 | 部分仅描述创建过程未共享数据 |
| 评测方法 | 输入扰动采样为主 | 输出采样（高温度）可能人为放大不一致 |

### 一致性维度覆盖度

| 一致性类型 | 研究数量 | 标准化程度 | 评测质量 |
|-----------|---------|-----------|---------|
| 语义一致性 | 多（最常见） | 中等 | 中等 |
| 逻辑一致性 (否定/对称/传递) | 少 | 低（仅 Jang et al. 2022 系统化） | 低 |
| 事实一致性 | 中等 | 中等 | 中等 |
| 跨语言一致性 | 极少 | 无标准 | 低 |
| 道德/规范一致性 | 极少 | 无标准 | 低 |

### 改进方法统计

| 方法类别 | 代表工作 | 效果 | 局限 |
|---------|---------|------|------|
| 自定义损失微调 | Elazar et al. (2021) | 提升释义一致性 | 可能降低其他任务性能 |
| 知识蒸馏 | Raj et al. (2025) | 从更一致的教师模型学习 | 依赖教师模型质量 |
| 合成一致性数据 | Raj et al. (2025); Zhao et al. (2024) | 构造成组的一致输入输出 | 合成数据的覆盖度有限 |
| 自一致性解码 | Wang et al. (2023) | 多次采样取多数投票 | 增加推理成本，仅治标 |

### 关键发现

- 一致性研究缺乏统一的术语和定义体系，是阻碍进展的首要障碍
- 绝大多数研究仅针对英语，多语言一致性和跨语言一致性几乎是空白
- 现有评测主要依赖自动指标，缺乏人工评估基线，尤其在文化敏感场景
- 一致性与创造性/多样性存在张力——降低不一致性可能牺牲有益的响应多样性
- 闭源模型的广泛使用严重限制了不一致性根因分析和可复现研究

## 亮点与洞察

- **一致性不等于正确性**：模型可以一致地错误，但不一致一定意味着某些输出是错的。一致性是可信度的必要非充分条件
- **不一致性的积极面**：适度的不一致可能带来有益的多样性和创造性，还能促使用户批判性地审视 AI 输出而非盲目信任
- **分类体系的价值**：将一致性分为逻辑/非逻辑两大类、再细分为 5+ 子类型，为构建全面基准提供了清晰的组织框架
- **自一致性 vs 忠实性**：自一致性检验输入变化下输出的稳定性，忠实性检验解释是否真实反映推理过程——两者相关但评测方法完全不同

## 局限与展望

- 作为综述/立场论文，未提出新的一致性度量方法或评测基准
- 限于纯文本 LLM，多模态一致性仅在附录中简要提及
- 对各一致性类型之间的层级关系和相互影响缺乏深入分析
- 未提供不同一致性类型的量化比较或统一评测框架方案
- 建议性内容较多但具体实施路径不够清晰，如"需要跨学科方法"但未详述如何操作

## 相关工作与启发

- **BeCel 基准** (Jang et al., 2022)：首个系统性的 LLM 一致性基准，定义了否定/对称/传递/语义四种逻辑一致性——本文在此基础上扩展了非逻辑一致性
- **SelfCheckGPT** (Manakul et al., 2023)：利用信息一致性做零资源幻觉检测，展示了一致性评测的实用价值
- **Semantic Entropy** (Kuhn et al., 2023)：通过语义熵量化输出不确定性，是超越简单成对相似度的聚合方法
- **启发**：一致性评测可作为 LLM 部署前的审计工具；在安全关键场景中，一致性基准可能比纯性能基准更有价值；跨语言一致性问题可能需要从表征对齐的角度解决

## 评分

- 新颖性: ⭐⭐⭐ 综述论文无新方法，但分类体系和空白分析有贡献
- 实验充分度: ⭐⭐ 无实验，文献调研为主
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、分析深入、论述有力
- 价值: ⭐⭐⭐⭐ 为一致性研究提供了全面的方向指引，对社区有重要参考意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Evaluating Temporal Consistency in Multi-Turn Language Models](../../ACL2026/llm_evaluation/evaluating_temporal_consistency_in_multi-turn_language_models.md)
- [\[ICML 2025\] Correlated Errors in Large Language Models](correlated_errors_in_large_language_models.md)
- [\[ACL 2025\] CoPrUS: Consistency Preserving Utterance Synthesis Towards More Realistic Benchmark](../../ACL2025/llm_evaluation/coprus_consistency_preserving_utterance_synthesis_towards_more_realistic_benchma.md)
- [\[ICML 2025\] Position: Theory of Mind Benchmarks are Broken for Large Language Models](position_theory_of_mind_benchmarks_are_broken_for_large_language_models.md)
- [\[ICML 2025\] Fleet of Agents: Coordinated Problem Solving with Large Language Models](fleet_of_agents_coordinated_problem_solving_with_large_language_models.md)

</div>

<!-- RELATED:END -->
