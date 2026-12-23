---
title: >-
  [论文解读] LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks
description: >-
  [ACL 2025][LLM效率][长上下文基准] LongBench v2 是一个包含 503 道高难度多选题的长上下文评测基准，上下文长度从 8k 到 2M 词，覆盖六大任务类型，人类专家在 15 分钟限制下仅达到 53.7% 准确率，而最强直接回答模型（GPT-4o 2024-08）仅 50.1%，推理模型 o1-preview 达到 57.7%，凸显了推理时计算扩展对长上下文深层理解的重要性。
tags:
  - "ACL 2025"
  - "LLM效率"
  - "长上下文基准"
  - "深层理解"
  - "推理评测"
  - "多任务"
  - "推理时计算"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_efficiency/longbench_v2_towards_deeper_understanding_and_reasoning_on_realistic_long-contex/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_efficiency/longbench_v2_towards_deeper_understanding_and_reasoning_on_realistic_long-contex/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks

**会议**: ACL 2025  
**arXiv**: [2412.15204](https://arxiv.org/abs/2412.15204)  
**代码**: [GitHub](https://github.com/THUDM/LongBench)  
**领域**: LLM效率 / 长文本评测  
**关键词**: 长上下文基准, 深层理解, 推理评测, 多任务, 推理时计算  
**网页版**: [https://papernotes.org/ACL2025/llm_efficiency/longbench_v2_towards_deeper_understanding_and_reasoning_on_realistic_long-contex/](https://papernotes.org/ACL2025/llm_efficiency/longbench_v2_towards_deeper_understanding_and_reasoning_on_realistic_long-contex/)  

## 一句话总结

LongBench v2 是一个包含 503 道高难度多选题的长上下文评测基准，上下文长度从 8k 到 2M 词，覆盖六大任务类型，人类专家在 15 分钟限制下仅达到 53.7% 准确率，而最强直接回答模型（GPT-4o 2024-08）仅 50.1%，推理模型 o1-preview 达到 57.7%，凸显了推理时计算扩展对长上下文深层理解的重要性。

## 研究背景与动机

**领域现状**：LLM 的上下文窗口不断扩展（128k→1M→4M token），但现有长上下文基准（如 LongBench v1、RULER、Needle-in-a-Haystack）主要考察浅层的信息检索和抽取能力，而非真正的深层理解和推理。

**现有痛点**：(1) 现有基准的问题可以通过简单的关键词搜索或模式匹配解决，不能反映真实应用场景中对长文档的理解需求；(2) 难度不足导致模型间区分度低——许多模型在现有基准上已接近饱和；(3) 数据来源和任务类型单一，未覆盖代码仓库理解、结构化数据理解等实际场景。

**核心矛盾**：模型号称支持超长上下文，但在需要真正读懂并推理整篇长文档的任务上，表现远不如在简单检索任务上。现有基准无法暴露这一差距。

**本文目标**：构建一个真正具有挑战性的长上下文基准，要求模型在深层理解和逻辑推理方面展现能力，而非仅仅检索信息。

**切入角度**：邀请近 100 位来自不同专业背景的高学历个体参与数据构建，确保题目质量——只有那些需要深入阅读和思考才能回答的问题才被保留。

**核心 idea**：通过严格的人工+自动质控流程构建高难度长上下文多选题基准，使其足以区分当前最强的 LLM 并暴露深层理解的不足。

## 方法详解

### 整体框架

LongBench v2 是一个评测基准，不涉及训练方法。核心工作是数据集的设计、收集和质控。标注者上传长文档并提出多选题，经过自动和人工审核后纳入基准。评测时模型接收完整上下文和问题，输出选项答案。

### 关键设计

1. **多层次任务设计**:

    - 功能：覆盖现实长上下文场景的六大类任务
    - 核心思路：六大类任务包括：(1) 单文档 QA——基于单篇长文的深度理解；(2) 多文档 QA——跨多篇文档的信息整合和比较；(3) 长上下文学习（Long ICL）——在超长上下文中学习模式并应用；(4) 长对话历史理解——理解超长对话中的逻辑线索；(5) 代码仓库理解——分析大型代码库的结构和依赖；(6) 长结构化数据理解——处理表格、数据库等结构化信息。每类任务都要求超越简单检索的深层推理
    - 设计动机：现实场景中长上下文的使用远不止"大海捞针"，需要全面覆盖

2. **严格的质控流程（Automated + Manual Review）**:

    - 功能：确保每道题目都具有足够难度和质量
    - 核心思路：标注者提出问题后需通过两重审核：(1) 自动审核检测是否可用简单文本搜索解答、选项是否均有迷惑性；(2) 人工审核验证答案正确性和推理深度。只有通过所有审核的数据才获得标注奖励，否则标注者需要修改后重新提交。最终还经过人类专家实测——设定 15 分钟时间限制，确认人类专家也不能轻松解答
    - 设计动机：防止基准被"刷分"，确保结果能真正反映模型的深层理解能力

3. **多维度评测设计**:

    - 功能：从多个角度分析模型在长上下文任务上的表现
    - 核心思路：将 503 道题按上下文长度分为三个区间：Short（0-32k 词）、Medium（32k-128k 词）、Long（128k-2M 词）。同时支持两种测试模式：w/o CoT（直接回答）和 w/ CoT（允许先推理后回答）。所有题目统一为多选题格式，确保评估的客观性和可复现性
    - 设计动机：长度分层有助于分析模型在不同上下文规模下的表现衰减模式

### 损失函数 / 训练策略

作为评测基准，无训练过程。

## 实验关键数据

### 主实验（模型性能排名，w/ CoT）

| 模型 | 上下文 | Overall | Short | Medium | Long |
|------|--------|---------|-------|--------|------|
| Gemini-2.5-Pro 🧠 | 1M | **63.3** | 75.0 | 56.1 | 71.0 |
| o1-preview 🧠 | 128k | 57.7 | 66.8 | 52.1 | 58.1 |
| 人类专家 | - | 53.7 | 100* | 25.1 | 53.7 |
| GPT-4o (2024-08) | 128k | 51.2 | 57.9 | 47.1 | 47.7 |
| Claude 3.5 Sonnet | 200k | 46.7 | 55.2 | 41.5 | 44.4 |
| Qwen2.5-72B | 128k | 43.5 | 47.9 | 40.8 | 39.8 |
| Llama 3.1 70B | 128k | 36.2 | 35.9 | 36.3 | 25.9 |
| 随机猜测 | - | 25.0 | 25.0 | 25.0 | 25.0 |

### 消融分析

| 对比维度 | 发现 |
|----------|------|
| 推理 vs 非推理模型 | 推理模型（o1-preview, DeepSeek-R1）显著优于直接回答模型 |
| 长度影响 | Medium 段最难，Long 段不一定更差（任务分布不同） |
| w/ CoT vs w/o CoT | CoT 对大多数模型带来显著提升（3-10个点） |
| RAG 辅助 | 长上下文 LLM + RAG 在部分任务上有提升，但非所有 |

### 关键发现

- 人类专家在 15 分钟限制下仅 53.7%，且 8% 的题目专家选择放弃回答，证实了基准的高难度
- o1-preview（57.7%）是首个超越人类基线的模型，表明推理时计算扩展对长上下文理解至关重要
- 直接回答模型（GPT-4o best 50.1%）与推理模型之间存在明显差距，说明深层理解需要 extended thinking
- 模型在 Short 子集上分数不一定最高，因为 Short 子集排除了人类答错的"容易"题目
- 中等长度（32k-128k）区间对模型最具挑战性，可能因为这个长度需要既理解全局又抓住细节
- 截至 2025 年 4 月，Gemini-2.5-Pro 以 63.3% 领先排行榜，支持 1M 上下文的优势明显

## 亮点与洞察

- **推理时计算扩展 vs 长上下文扩展**的核心洞察：长上下文能力并非仅依赖更长的窗口，推理时的深度思考同样关键。这为长上下文 LLM 的发展方向提供了重要启示——应同时投入推理能力的提升
- **"人类不够聪明作为上限"**的实验设计选择：设定 15 分钟限制让人类基线成为有意义的参照物，而非不可超越的天花板。这种设计使得基准能够激励模型超越人类
- **数据质量控制的工程实践**值得学习：双重审核+修改重提的机制确保了每道题的质量

## 局限与展望

- 503 道题的规模相对有限，可能存在数据选择偏差
- 多选题格式虽然评估客观，但不能完全反映模型的开放式长文本理解能力
- 标注者以高学历个体为主，题目可能偏向学术化场景
- Long 子集的题目较少，统计显著性可能不足
- 人类基线仅基于 15 分钟限制，不同时间限制下人类表现可能差异很大
- 未来可考虑加入多语言、多模态的长上下文评测

## 相关工作与启发

- **vs LongBench v1**: v1 主要测浅层检索和简单抽取，v2 专注深层理解和推理，难度大幅提升
- **vs RULER**: RULER 测试模型的记忆和检索极限，但题目模式固定；v2 覆盖真实应用场景
- **vs Needle-in-a-Haystack**: 经典的"大海捞针"测试本质是字符串匹配，无法评估理解能力；v2 要求逻辑推理
- **vs ∞Bench**: 都目标超长上下文评测，但 v2 的质控更严格且覆盖更多实际任务类型

## 评分

- 新颖性: ⭐⭐⭐⭐ 将长上下文评测从"检索"提升到"深层理解+推理"的新维度
- 实验充分度: ⭐⭐⭐⭐⭐ 超过35个模型评测、人类基线、leaderboard持续更新，覆盖全面
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰，可视化优秀，项目网站交互性强
- 价值: ⭐⭐⭐⭐⭐ 已成为长上下文能力评测的重要标杆，leaderboard持续活跃

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] FocusLLM: Precise Understanding of Long Context by Dynamic Condensing](focusllm_precise_understanding_of_long_context_by_dynamic_condensing.md)
- [\[ACL 2025\] Ref-Long: Benchmarking the Long-Context Referencing Capability of Long-Context Language Models](ref-long_benchmarking_the_long-context_referencing_capability_of_long-context_la.md)
- [\[ACL 2025\] On Many-Shot In-Context Learning for Long-Context Evaluation](on_many-shot_in-context_learning_for_long-context_evaluation.md)
- [\[NeurIPS 2025\] LooGLE v2: Are LLMs Ready for Real World Long Dependency Challenges?](../../NeurIPS2025/llm_efficiency/loogle_v2_are_llms_ready_for_real_world_long_dependency_challenges.md)
- [\[ACL 2025\] SEAL: Scaling to Emphasize Attention for Long-Context Retrieval](seal_scaling_to_emphasize_attention_for_long-context_retrieval.md)

</div>

<!-- RELATED:END -->
