---
title: >-
  [论文解读] MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents
description: >-
  [ACL 2025][LLM 其他][memory evaluation] 构建了首个同时覆盖参与/观察两种场景、事实/反思两种记忆层次、准确性/召回/容量/效率四种指标的 LLM Agent 记忆能力评估基准 MemBench，在 7 种记忆机制上的评测显示简单的 RetrievalMemory 在大规模记忆（100K token）下表现最佳（准确率 0.833），而复杂机制（MemGPT、GenerativeAgent）未展现优势。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "memory evaluation"
  - "LLM agent"
  - "reflective memory"
  - "factual memory"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/membench_towards_more_comprehensive_evaluation_on_the_memory_of_llm-based_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/membench_towards_more_comprehensive_evaluation_on_the_memory_of_llm-based_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents

**会议**: ACL 2025  
**arXiv**: [2506.21605](https://arxiv.org/abs/2506.21605)  
**代码**: [https://github.com/import-myself/Membench](https://github.com/import-myself/Membench)  
**领域**: LLM NLP / Agent 记忆  
**关键词**: memory evaluation, LLM agent, reflective memory, factual memory, benchmark  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/membench_towards_more_comprehensive_evaluation_on_the_memory_of_llm-based_agents/](https://papernotes.org/ACL2025/llm_nlp/membench_towards_more_comprehensive_evaluation_on_the_memory_of_llm-based_agents/)  

## 一句话总结
构建了首个同时覆盖参与/观察两种场景、事实/反思两种记忆层次、准确性/召回/容量/效率四种指标的 LLM Agent 记忆能力评估基准 MemBench，在 7 种记忆机制上的评测显示简单的 RetrievalMemory 在大规模记忆（100K token）下表现最佳（准确率 0.833），而复杂机制（MemGPT、GenerativeAgent）未展现优势。

## 研究背景与动机

**领域现状**：LLM-based Agent 的记忆模块是存储信息和积累经验的核心基础设施，GenAgent、MemGPT、MemoryBank 等记忆机制相继提出。但如何科学评估这些机制的记忆能力仍是开放问题。

**现有痛点**：现有评估存在三大不足：(1) 记忆层次单一——仅测试事实记忆（"用户喜欢什么菜"），忽略反思记忆（"用户的口味偏好是什么"），后者需要从多次交互中归纳总结；(2) 交互场景单一——仅覆盖 Agent 直接与用户对话的参与场景，忽略 Agent 作为旁观者记录信息的观察场景；(3) 评估指标单一——只看准确性，忽略效率（读写耗时）和容量（记忆量增大后性能是否崩塌）。

**核心矛盾**：Agent 记忆机制的设计目标是多元的——既要记得准（准确性）、记得全（召回）、记得快（效率），还要记得多（容量）。但现有 benchmark 无法同时测量这些维度，导致不同机制的优势和瓶颈难以全面比较。

**本文目标** (1) 构建包含事实记忆和反思记忆两种层次的评估数据集；(2) 设计参与和观察两种交互场景；(3) 提出准确性、召回率、容量、效率四维度的综合评估基准。

**切入角度**：从推荐系统数据集（MovieLens, Food, Goodreads）中提取真实的用户偏好层级关系，构建"低级具体偏好→高级抽象偏好"的映射字典，作为反思记忆的 ground truth。

**核心 idea**：首个多场景（参与/观察）、多层次（事实/反思）、多指标（准确/召回/容量/效率）的 Agent 记忆评估基准。

## 方法详解

### 整体框架
数据生成 pipeline：构建用户关系图（profile + 关联实体）→ 从推荐数据集采样高层偏好属性 → 构建高低层偏好映射 → 生成包含关键证据对话的多轮会话 → 按时间线组织为参与/观察两种数据格式 → 插入噪声会话控制难度 → 用4个指标在7种记忆机制上评测。

### 关键设计

1. **双场景数据构造（Participation + Observation Scenarios）**:

    - 功能：分离 Agent"主动参与对话"和"被动观察信息流"两种记忆需求
    - 核心思路：**参与场景**——Agent 与用户多轮对话，需要记住用户说的内容和自己的回复（如推荐后需记住推荐了什么）。数据为多 session 的对话形式。**观察场景**——Agent 仅被动接收用户的消息流（如群聊记录），不做任何回应。数据为带时间戳的消息列表。为消除其他模块（推理等）对记忆的干扰，参与场景中 Agent 的回复被预定义
    - 设计动机：现有 benchmark（LoCoMo、LongMemEval）仅有参与场景，但实际应用中 Agent 常作为观察者（监控群聊、记录会议纪要），两种场景对记忆机制的要求不同

2. **双层次记忆内容（Factual + Reflective Memory）**:

    - 功能：区分显式信息提取和隐式偏好归纳两种记忆能力
    - 核心思路：**事实记忆**——直接从对话中提取的具体属性（亲属年龄、事件时间等），测试信息提取、跨 session 推理、知识更新、时间推理等能力。**反思记忆**——从多次低层偏好表达中归纳高层偏好（"喜欢星球大战+喜欢银翼杀手 → 科幻电影爱好者"）。用 MovieLens/Food/Goodreads 数据集中用户-物品关系对提取真实高层偏好类别作为 ground truth
    - 设计动机：事实记忆是"记住说了什么"，反思记忆是"理解意味着什么"——后者更接近人类记忆的工作方式，但之前完全未被评估

3. **四维度评估指标（Accuracy / Recall / Capacity / Efficiency）**:

    - 功能：全方位衡量记忆机制的综合性能
    - 核心思路：**准确性**——所有问题设为选择题，答案与 ground truth 比对。**召回率**——针对检索型机制，用 Recall@10 衡量关键证据对话是否被成功检索。**容量**——逐步增加记忆 token 数（10K→100K），观察准确率是否出现断崖式下降。**效率**——测量每轮消息的读写耗时（秒/操作）
    - 设计动机：准确率高但读写耗时 6 秒/操作的机制在实际应用中不可接受；容量指标能暴露记忆窗口的硬限制

### 数据统计
参与场景：事实记忆 51K session/39K 问题，反思记忆 3.5K session/3.5K 问题；观察场景：事实记忆 8.5K 消息列表/8.5K 问题，反思记忆 2K/2K。平均 token 数：参与事实 10,285 TPT，观察事实 617 TPT。

## 实验关键数据

### 主实验（事实记忆，基于 Qwen2.5-7B）

| 记忆方法 | 参与-Acc(10K) | 参与-Acc(100K) | 观察-Acc(1K) | 观察-Acc(100K) | 写耗时(s) |
|----------|-------------|---------------|-------------|---------------|-----------|
| FullMemory | 0.647 | 0.489 | 0.786 | 0.631 | <0.001 |
| RecentMemory | 0.639 | 0.422 | 0.800 | 0.512 | <0.001 |
| **RetrievalMemory** | **0.692** | **0.833** | **0.883** | **0.933** | 0.058 |
| GenerativeAgent | 0.478 | 0.455 | 0.779 | 0.476 | 6.116 |
| MemoryBank | 0.442 | 0.456 | 0.721 | 0.488 | 8.047 |
| MemGPT | 0.455 | 0.411 | 0.789 | 0.488 | 0.106 |
| SCMemory | 0.355 | 0.444 | 0.529 | 0.429 | 2.276 |

### 反思记忆评测

| 记忆方法 | 参与-Acc(10K) | 参与-Acc(100K) | 观察-Acc(1K) | 观察-Acc(100K) |
|----------|-------------|---------------|-------------|---------------|
| FullMemory | 0.733 | 0.533 | 0.883 | 0.333 |
| RetrievalMemory | 0.692 | 0.833 | 0.883 | 0.933 |
| GenerativeAgent | 0.742 | 0.333 | 0.883 | 0.200 |
| MemoryBank | 0.692 | 0.400 | 0.900 | 0.333 |
| MemGPT | 0.733 | 0.367 | 0.883 | 0.200 |

### 关键发现
- RetrievalMemory 在 100K token 场景下碾压所有复杂机制（事实 0.833 vs GenerativeAgent 0.455），反直觉地证明简单检索比复杂记忆管理更可靠
- FullMemory 和 RecentMemory 在 100K 时严重退化（0.647→0.489, 0.800→0.512），因关键信息被推出上下文窗口
- GenerativeAgent 写耗时 6.1 秒/操作、MemoryBank 8.0 秒/操作，在实时场景中不实用
- 反思记忆上，大多数机制在 100K 时准确率暴跌至 0.2-0.4，仅 RetrievalMemory 保持 0.933（观察场景），说明高级归纳能力在大规模记忆下几乎完全失效
- RetrievalMemory 的 Recall@10 在 10K 时 0.776、100K 时 0.749，检索质量稳定是其性能保持的关键

## 亮点与洞察
- "反思记忆"概念的引入是核心贡献——将 Agent 记忆评估从"记住了什么"提升到"理解了什么"层面。用推荐系统数据构建高低层偏好映射作为 ground truth 的方法可复用性强
- 四维指标暴露了复杂记忆机制的"虚假繁荣"——GenerativeAgent 准确率不高+写耗时 6 秒，在实际部署中性价比极低
- 容量测试揭示了一个关键阈值效应：当记忆量从 10K 增到 100K 时，Window-based 方法断崖式下降，而 Retrieval-based 方法反而提升（因为噪声更多但检索精度稳定），这对 Agent 记忆架构设计有直接指导意义

## 局限与展望
- 仅用 Qwen2.5-7B 作为基础模型，未测试更强的 LLM（如 GPT-4o、Claude 3.5）可能改变排名格局
- 反思记忆的测试量较少（120/60 条），统计效力有限
- 未考虑记忆的"遗忘"机制——实际场景中 Agent 应能选择性遗忘无关信息
- 噪声数据仅为新闻文本，与对话内容的领域差异可能影响评估的真实性

## 相关工作与启发
- **vs LoCoMo**: LoCoMo 仅参与场景+事实记忆，无用户 profile；MemBench 增加观察场景+反思记忆+用户 profile，维度全面升级
- **vs LongMemEval**: LongMemEval 侧重长期对话中的事实记忆评估；MemBench 补充了反思记忆和多指标维度
- **vs MemGPT**: MemGPT 的层级记忆管理在 MemBench 上表现不佳（Acc 0.411@100K），暗示其记忆组织策略可能在实际工作负载下失效
- 启发：Agent 记忆架构的设计应优先保证检索精度而非追求复杂的记忆管理机制

## 评分
- 新颖性: ⭐⭐⭐⭐ 反思记忆+观察场景+四维指标的组合是首创，填补评估空白
- 实验充分度: ⭐⭐⭐⭐ 7种记忆机制的全面对比+容量/效率分析，但基础模型单一
- 写作质量: ⭐⭐⭐⭐ 框架清晰、图表丰富，数据构建管线描述详细
- 价值: ⭐⭐⭐⭐ 对 Agent 记忆设计有直接指导意义——简单检索的胜出是有价值的发现

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] C²LEVA: Toward Comprehensive and Contamination-Free Language Model Evaluation](c2leva_toward_comprehensive_and_contamination-free_language_model_evaluation.md)
- [\[ACL 2025\] TReMu: Towards Neuro-Symbolic Temporal Reasoning for LLM-Agents with Memory in Multi-Session Dialogues](tremu_towards_neuro-symbolic_temporal_reasoning_for_llm-agents_with_memory_in_mu.md)
- [\[ACL 2025\] Can LLMs Reason About Program Semantics? A Comprehensive Evaluation of LLMs on Formal Specification Inference](can_llms_reason_about_program_semantics_a_comprehensive_evaluation_of_llms_on_fo.md)
- [\[ACL 2025\] Embracing Imperfection: Simulating Students with Diverse Cognitive Levels Using LLM-based Agents](simulating_diverse_students.md)
- [\[ACL 2025\] Language Models, Graph Searching, and Supervision Adulteration: When More Supervision is Less and How to Make More More](lm_graph_search_supervision.md)

</div>

<!-- RELATED:END -->
