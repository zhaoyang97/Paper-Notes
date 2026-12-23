---
title: >-
  [论文解读] Beyond Itinerary Planning: A Real-World Benchmark for Multi-Turn and Tool-Using Travel Tasks
description: >-
  [ACL 2026][LLM评测][旅行规划基准] 提出 TravelBench，首个融合真实用户查询、隐式用户偏好、多轮交互、不可解任务识别和10种真实工具的旅行规划基准，通过沙箱环境实现可复现评估，揭示前沿模型在不同能力维度上表现不均衡。 领域现状：旅行规划是评估LLM Agent多步推理、工具使用和用户交互能力的理想测…
tags:
  - "ACL 2026"
  - "LLM评测"
  - "旅行规划基准"
  - "工具使用"
  - "多轮对话"
  - "隐式偏好"
  - "不可解任务"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/llm_evaluation/beyond_itinerary_planning-a_real-world_benchmark_for_multi-turn_and_tool-using_t/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/llm_evaluation/beyond_itinerary_planning-a_real-world_benchmark_for_multi-turn_and_tool-using_t/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Itinerary Planning: A Real-World Benchmark for Multi-Turn and Tool-Using Travel Tasks

**会议**: ACL 2026  
**arXiv**: [2512.22673](https://arxiv.org/abs/2512.22673)  
**代码**: [GitHub](https://github.com/small-xiangcheng/TravelBench)  
**领域**: 推荐系统  
**关键词**: 旅行规划基准, 工具使用, 多轮对话, 隐式偏好, 不可解任务  
**网页版**: [https://papernotes.org/ACL2026/llm_evaluation/beyond_itinerary_planning-a_real-world_benchmark_for_multi-turn_and_tool-using_t/](https://papernotes.org/ACL2026/llm_evaluation/beyond_itinerary_planning-a_real-world_benchmark_for_multi-turn_and_tool-using_t/)  

## 一句话总结

提出 TravelBench，首个融合真实用户查询、隐式用户偏好、多轮交互、不可解任务识别和10种真实工具的旅行规划基准，通过沙箱环境实现可复现评估，揭示前沿模型在不同能力维度上表现不均衡。

## 研究背景与动机

**领域现状**：旅行规划是评估LLM Agent多步推理、工具使用和用户交互能力的理想测试场景。现有基准（TravelPlanner、ChinaTravel等）已取得进展，但仍存在关键不足。

**现有痛点**：（1）用户偏好和约束通常是预定义的，注入指令或由模拟器逐步揭示，无法动态引出用户的隐式偏好；（2）大多基准仅覆盖行程规划，忽略POI探索、路线规划、方案比较等多样化真实旅行需求；（3）要么不支持工具使用，要么依赖合成查询，无法反映真实数据分布；（4）缺少不可解任务的评估——实际场景中Agent必须识别能力边界。

**核心矛盾**：现有基准的性能不能真实反映Agent在实际旅行规划中的表现，因为它们在任务范围、用户交互方式和评估覆盖度上与真实需求差距显著。

**本文目标**：构建一个"真正面向真实世界"的旅行规划基准，全面评估Agent的三个核心能力：独立解决问题、交互引出隐式偏好、识别能力边界。

**切入角度**：从阿里巴巴高德地图的真实用户日志中收集查询和偏好，集成10种真实旅行工具，构建约20万条缓存的工具调用轨迹。

**核心idea**：将旅行规划基准从"行程规划"扩展到覆盖POI探索、路线规划、方案比较等多领域，引入隐式偏好的多轮引出和不可解任务识别两个全新维度。

## 方法详解

### 整体框架

TravelBench 把"真实世界的旅行规划"拆解成三类查询来分别考察 Agent 的三种核心能力：500 个单轮查询考察独立用工具解题，500 个多轮查询考察通过对话引出用户没说出口的隐式偏好，100 个不可解查询考察识别能力边界。运行时，一个由 LLM 加用户画像驱动的模拟器扮演真实用户，Agent 在集成 10 种真实旅行工具的沙箱里推理、调用工具并产出方案；输出再经过一套"规则判定 + LLM 打分 + 元评审校准 + 工具错误惩罚"的协议折算成最终分数。整个流程从真实查询进入、经沙箱内的多轮工具交互、到分层评分输出，构成一条可复现的闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    SRC["高德真实用户日志<br/>32 省 / 243 城"]
    SRC --> PREF["隐式偏好与多轮交互<br/>用户画像仅交给模拟器持有"]
    SRC --> UNS["不可解任务子集<br/>三模型一致判不可解 → 100 条"]
    PREF --> SIM["用户模拟器 ↔ Agent<br/>多轮追问套出偏好"]
    UNS --> SIM
    SIM --> BOX["可复现沙箱与工具缓存<br/>20 万轨迹缓存 / 未命中→嵌入检索+ICL"]
    BOX --> EVAL["三层评估协议<br/>规则 + LLM 打分 + 元评审校准 + 工具惩罚"]
    EVAL --> SCORE["三子集平均 → 模型总分"]
```

### 关键设计

**1. 隐式偏好与多轮交互：让 Agent 自己把偏好问出来**

真实用户往往不会主动报全自己的偏好，现有基准要么把偏好预定义注入指令、要么由模拟器逐步揭示，Agent 始终是被动接收方，无从考察它会不会主动追问。本文从高德的真实用户数据中匿名化提取偏好，构建包含性别、家庭结构、生活方式等维度的用户画像，并把画像**只交给用户模拟器持有**——Agent 想知道任何偏好都必须通过多轮提问从模拟器口中套出来。一个查询究竟算单轮还是多轮，则由 3 个模型各跑 2 次试验来判定，看缺省偏好是否真的需要交互才能补全。

**2. 不可解任务子集：评估 Agent 何时该说"我做不到"**

实际场景里 Agent 必须知道自己的能力边界，强行给出一个错误答案比承认无能为力更危险。本文用 GPT-5.1、Qwen3-235B、Qwen-Plus 三个模型分别标注每个查询是否可解，**只有三者一致判为不可解**的才进入不可解子集，并归为三类原因：缺少工具支持、缺少必要上下文、没有明确可执行意图。被测 Agent 在这些查询上需要主动输出特殊标签 `[Unsolved]` 才算识别成功，从而把"知道放弃"这一能力单独量化出来。

**3. 可复现沙箱与工具缓存：把不稳定的真实 API 冻结成可复现环境**

直接调用外部旅行 API 每次返回都可能不同，会破坏评估的可复现性与公平比较。本文先用多个模型在真实 API 上跑出约 20 万条工具调用轨迹缓存下来；评估时优先从缓存按参数精确匹配工具响应，缓存未命中时再通过嵌入检索加 ICL 模拟生成一条风格一致的响应。与此同时沙箱对每次调用做严格的参数验证并记录工具调用错误率，使得"任务看似完成、但工具其实用错"的轨迹也能被捕捉。

**4. 三层评估协议：规则、打分与校准互相兜底**

最终分数由三层协议汇总：不可解子集用基于规则的标准直接算准确率；单轮（3 个维度）和多轮（4 个维度，多出 user_interaction 一项）查询交给 LLM-as-judge 打 1–5 分；再由一层元评审校准 judge 容易给出的过高分数，并叠加工具调用错误率惩罚。三个子集的平均即为模型总分，使得任务完成度与工具使用可靠性被同时纳入考量。

## 实验关键数据

### 主实验

| 模型 | 多轮(惩罚后) | 单轮(惩罚后) | 不可解 | 总分 |
|------|------------|------------|--------|------|
| Qwen-Plus | 62.56 | 82.64 | 83.67 | **76.29** |
| GPT-5.1 | 71.31 | 73.81 | 80.00 | 75.04 |
| Kimi-K2-Th | 71.83 | 77.31 | 73.67 | 74.27 |
| DeepSeek-V3.2 | 82.80 | 83.29 | 51.33 | 72.47 |
| Qwen3-235B-It | 61.78 | 70.74 | 80.00 | 70.84 |
| DeepSeek-R1 | 35.67 | 76.93 | 83.67 | 65.42 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 评分稳定性 | std ≈ 0.01 | 3次重复运行标准差极小 |
| 离线 vs 在线评分 | <1分差异 | 缓存沙箱与真实API评估高度一致 |
| 人工验证 | 97%标签一致 | 不可解和单/多轮标签与人工判断高度吻合 |
| Judge MAE | 0.52 vs 人类间0.48 | 接近人类间分歧水平 |

### 关键发现
- 最强模型也仅约76分，说明真实旅行规划仍具挑战性
- 能力不均衡普遍存在：DeepSeek-V3.2在单/多轮最强但不可解识别差（51.33），Kimi-K2-0925不可解最强（94）但任务完成差
- 推理模型的工具调用错误率普遍低于指令遵循模型，但在不可解任务上反而倾向偏低——过强的推理让模型更"不愿放弃"
- 多轮任务的工具调用错误率高于单轮，说明多轮交互增加了工具使用的难度
- 工具惩罚对MiniMax-M2影响最大（78→67），有效区分了"看似正确但工具使用有问题"的轨迹

## 亮点与洞察
- **真正面向真实世界**：从高德真实日志出发，覆盖32个省级区域、243个城市，任务分布反映真实用户需求
- **三个核心能力的统一评估**：独立解决、交互引出偏好、识别边界——这是Agent实用化的完整能力画像
- **工具惩罚机制创新**：不仅看任务是否完成，还看工具使用过程是否可靠
- **能力不均衡的发现重要**：指出当前模型在"强推理 vs 知道放弃"之间的张力

## 局限与展望
- **仅覆盖中国旅行场景**：地理和文化范围有限，国际旅行需求未覆盖
- **用户模拟器的局限**：LLM模拟的用户交互可能与真实用户行为有偏差
- **评估依赖LLM judge**：虽然人工验证显示高一致性，但仍可能存在盲点
- 未来方向：扩展到国际旅行、引入更复杂的动态约束变化、研究Agent如何更好地平衡能力和边界识别

## 相关工作与启发
- **vs TravelPlanner**：首个旅行规划基准但已被求解器方法解决，任务过于简单
- **vs ChinaTravel**：引入真实查询和更严格约束，但不支持多轮交互和不可解任务
- **vs COMPASS**：关注软偏好优化但不使用真实查询和工具

## 评分
- 新颖性: ⭐⭐⭐⭐ 隐式偏好引出和不可解任务识别是重要的新维度，任务覆盖面远超前作
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖12+个模型，有稳定性分析、人工验证和在线/离线对比
- 写作质量: ⭐⭐⭐⭐ 结构清晰，评估协议描述详尽
- 价值: ⭐⭐⭐⭐ 为旅行规划Agent评估提供了最全面的基准，能力不均衡的发现对Agent设计有指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] TripTailor: A Real-World Benchmark for Personalized Travel Planning](../../ACL2025/llm_evaluation/triptailor_a_real-world_benchmark_for_personalized_travel_planning.md)
- [\[ACL 2026\] ReCoQA: A Benchmark for Tool-Augmented and Multi-Step Reasoning in Real Estate Question and Answering](recoqa_a_benchmark_for_tool-augmented_and_multi-step_reasoning_in_real_estate_qu.md)
- [\[ACL 2026\] TaxPraBen: A Scalable Benchmark for Structured Evaluation of LLMs in Chinese Real-World Tax Practice](taxpraben_a_scalable_benchmark_for_structured_evaluation_of_llms_in_chinese_real.md)
- [\[ACL 2026\] Evaluating Temporal Consistency in Multi-Turn Language Models](evaluating_temporal_consistency_in_multi-turn_language_models.md)
- [\[ACL 2025\] TripCraft: A Benchmark for Spatio-Temporally Fine Grained Travel Planning](../../ACL2025/llm_evaluation/tripcraft_a_benchmark_for_spatio-temporally_fine_grained_travel_planning.md)

</div>

<!-- RELATED:END -->
