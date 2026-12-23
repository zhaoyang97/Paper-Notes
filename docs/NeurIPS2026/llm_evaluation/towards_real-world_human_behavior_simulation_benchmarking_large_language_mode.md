---
title: >-
  [论文解读] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces
description: >-
  [NeurIPS 2026][LLM评测][用户行为模拟] 基于快手平台 200 名用户连续 3 个月、超 212 万条真实交互轨迹构建首个全域真实用户模拟基准 OmniBehavior，系统评测揭示当前前沿大模型存在严重的“积极平庸人”结构性偏差与长上下文收益瓶颈。 人类数字行为本质上并非孤立交互片段的简单拼接…
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "用户行为模拟"
  - "大语言模型评测"
  - "跨场景长序列"
  - "行为异构性"
  - "偏置分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces

**会议**: NeurIPS 2026  
**arXiv**: [2604.08362](https://arxiv.org/abs/2604.08362)  
**代码**: [https://github.com/OmniBehavior/OmniBehavior](https://github.com/OmniBehavior/OmniBehavior)  
**领域**: LLM评测  
**关键词**: 用户行为模拟, 大语言模型评测, 跨场景长序列, 行为异构性, 偏置分析  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/)  

## 一句话总结
基于快手平台 200 名用户连续 3 个月、超 212 万条真实交互轨迹构建首个全域真实用户模拟基准 OmniBehavior，系统评测揭示当前前沿大模型存在严重的“积极平庸人”结构性偏差与长上下文收益瓶颈。

## 研究背景与动机
人类数字行为本质上并非孤立交互片段的简单拼接，而是跨越长时序、穿透多场景、包含丰富异构动作的动态连续叙事。随着大语言模型（LLM）的快速演进，利用 LLM 构建通用用户模拟器以预测个性化决策、辅助交互系统演化与推荐机制评测，成为了极具吸引力的前沿方向。然而，现有的行为模拟评测基准存在严重的碎片化缺陷，多数仅局限于单一垂直场景（如仅针对短视频浏览、纯直播互动或单纯电商对话），动作空间狭窄单一，或者依赖合成对话与角色扮演数据，割裂了真实决策链条。

这种碎片化评测使得模型评测陷入“管窥效应”。在工业级数字生态中，用户的真实决策往往依赖跨场景因果积累，例如一次最终的电商购买往往源于数天前短视频中的无意种草，随后的直播咨询与评论反馈则反映实际决策复核。传统基准由于缺乏长时序跨场景数据支撑，不仅无法准确评估 LLM 捕捉复杂因果机制的能力，还往往掩盖了合成数据与真实人类行为之间的本质分布偏差。

为此，本研究打破单场景与合成数据的局限，利用全球超 4 亿日活平台的真实工业全链路日志构建多场景长程基准，系统考察前沿 LLM 建模真实人类行为的能力界限与失效机理。**核心 idea：基于快手全生态构建首个涵盖 5 大场景、22 类异构行为、长达 3 个月时序的真实用户模拟基准 OmniBehavior，系统量化跨场景长程因果依赖，并揭示 LLM 模拟器趋向过度活跃、群体同质化与乌托邦礼貌倾向的“积极平均人”本质偏差。**

## 方法详解

### 整体框架
OmniBehavior 构建了一套覆盖真实工业场景的数据管线与统一评测协议。输入端整合用户的静态画像 $p_u$、按时间戳严格交错排序的历史行为轨迹序列 $\mathcal{H}_u = \{(c_1, a_1), \dots, (c_{t-1}, a_{t-1})\}$，以及当前候选场景的详尽上下文 $c_t$（包括视频多模态特征、商品信息或多轮对话历史）；模拟器 $f_\theta$ 的目标是端到端估计用户在当前场景中的综合反应 $\hat{y}_t = f_\theta(\mathcal{H}_u, c_t, p_u)$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["快手多场景全链路日志<br/>5大场景 / 22类异构动作"] --> B["双层数据清洗<br/>长尾播放截断 + 语义纠错压缩"]
    B --> C["聚类表征采样<br/>人口属性/活跃度/兴趣/场景偏好4维编码"]
    C --> D["时序因果轨迹构建<br/>200用户×3个月 / 平均8,143步交互"]
    D --> E["多任务行为模拟评测<br/>二元分类 / 连续时长 / 文本生成"]
```

### 关键设计

**1. 双层去噪与高密度语义压缩：过滤假性行为并重构轻量上下文**
针对工业日志中广泛存在的误触、挂机播放及非结构化多模态文本噪声，基准设计了两级级联清洗机制。在行为层面，采用基于播放时长 99.9 分位数的硬截断策略，视频端以 879 秒为限，直播端以 9,601 秒为限，剔除异常冗长记录，每位用户中位数过滤 91 条噪声样本。在文本层面，针对 OCR 与 ASR 中充斥的乱码、口吃与格式杂质，首先通过规则正则过滤结构噪声，随后引入 Qwen2.5-72B-Instruct 对残余语义错误进行纠正与高密度精炼，使 OCR 文本压缩率达 85.9%，ASR 文本压缩率达 5.2%，在显著降低输入 token 负担的同时保留核心决策语义。

**2. 4维空间聚类代表性采样：在兼顾规模与多样性中覆盖长尾人群**
为了在有限的 LLM 评测预算下最大化代表真实生态的人群分布，研究没有采用随机采样，而是将全体候选用户投影至 4 维特征向量 $v_u$ 中：包括人口统计学属性（年龄、性别）、交互活跃度（总动作频次与活跃天数）、兴趣分布（游戏、三农、新闻等内容类目偏好）以及场景偏好（五大场景交互分布）。在此归一化向量空间上执行 K-Means 聚类，筛选各簇质心最近邻的 200 名代表性用户，构筑出平均轨迹跨度超 8,143 步（最长达 10 万步以上）、整体总计 212 万次真实交互的长序列测评基准。

**3. 三模态评测体系与长时序跨场景因果量化：全方位测算行为保真度**
评测协议针对 22 类异构行为设立了针对性的评估指标：对于二元交互决策（点赞、收藏、转发、关注等）采用 F1-score；对于连续消费行为（视频观看时长），为消除长短视频基数带来的尺度方差，采用归一化平均绝对误差（NMAE，公式见下）；对于客服多轮对话等文本生成行为，采用强模型裁判在真实意图保真度、人设拟合度、知识边界与语义对齐 4 个维度进行综合打分。同时，设计因果回溯分析工具链，量化跨场景与长时序在转化路径中的依存比例。

$$
\text{NMAE} = \frac{1}{N} \sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{D_i}
$$

其中 $y_i$ 与 $\hat{y}_i$ 分别表示真实与预测观看时长，$D_i$ 为对应视频的真实总时长。

**4. 结构性偏置审计机制：解耦过度活跃、群体同质化与乌托邦礼貌**
为了探究大模型模拟失效的底层病理，评测体系建立了三大偏差量化维度：第一，过度活跃偏差（Hyper-activity Bias），统计不同场景下模拟交互率与真实发生率的比值，量化模型对隐式拒绝信号的漠视程度；第二，人格同质化（Personality Homogenization），提取 19 维行为频率向量，对比用户内部距离（Intra-user Distance）与用户间距离（Inter-user Distance）的比值（Ratio = Intra / Inter）；第三，乌托邦倾向（Utopian Tendency），在真实客服冲突场景下，对文本表达的情感极性分布以及 5 维礼貌修辞策略进行定量对比。

## 实验关键数据

### 主实验
在 32K 全局上下文窗口下，涵盖 11 个主流闭源与开源大模型在 OmniBehavior 上 6,000 个采样任务的综合评测表现如下表所示：

| 模型类型 | 模型名称 | 视频二元 (F1) | 视频连续 (1-NMAE) | 直播二元 (F1) | 广告二元 (F1) | 电商二元 (F1) | 电商文本 (Score) | 综合得分 (Overall) |
|---|---|---|---|---|---|---|---|---|
| 闭源模型 | Claude-Opus-4.5 | **33.05** | 64.19 | **31.70** | **51.16** | 29.98 | **57.21** | **44.55** |
| 闭源模型 | Claude-Sonnet-4.5 | 18.85 | **65.95** | 25.00 | 42.77 | **36.13** | 54.26 | 40.49 |
| 闭源模型 | Claude-Haiku-4.5 | 22.84 | 63.26 | 26.11 | 30.00 | 26.37 | 50.29 | 36.48 |
| 闭源模型 | Claude-Sonnet-4 | 25.29 | 64.62 | 28.86 | 36.81 | 16.50 | 49.13 | 36.87 |
| 闭源模型 | Gemini-3-Flash | 22.09 | 53.79 | 25.61 | 24.64 | 19.65 | 49.80 | 32.60 |
| 闭源模型 | GPT-5.2 | 31.54 | 65.01 | 28.63 | 33.60 | 29.32 | 46.29 | 39.07 |
| 闭源模型 | GPT-4o | 27.88 | 62.75 | 28.15 | 25.24 | 28.66 | 44.92 | 36.27 |
| 开源模型 | GLM-4.7 | 26.86 | 64.43 | 28.97 | 40.34 | 32.90 | 55.25 | 41.46 |
| 开源模型 | DeepSeek-V3 | 21.42 | 63.98 | 27.92 | 25.74 | 33.31 | 52.13 | 37.42 |
| 开源模型 | Kimi-K2-Instruct | 23.30 | 64.80 | 28.60 | 31.19 | 29.94 | 47.83 | 37.61 |
| 开源模型 | Qwen3-235B | 18.26 | 62.38 | 23.84 | 23.19 | 19.22 | 45.74 | 32.11 |

### 消融实验与机制分析
下表对比了以 Qwen3-235B 为基座时，不同长时序记忆管理机制在四大核心二元预测任务上的效果差异：

| 记忆管理机制 | 视频 (F1) | 直播 (F1) | 广告 (F1) | 电商 (F1) | 平均得分 (Avg F1) | 相对基线变化 |
|---|---|---|---|---|---|---|
| Truncation (固定窗口截断) | 18.26 | 23.84 | 23.19 | 19.22 | 21.13 | 基准 |
| RAG (bge-m3 语义检索 Top-100) | 17.90 | 24.44 | 23.03 | 16.14 | 20.38 | -3.6% |
| Summary (Qwen3-32B 增量摘要) | 20.70 | 31.06 | 24.86 | 20.45 | 24.27 | +14.9% |

### 关键发现
- **真实因果链条对跨场景长序列极度敏感**：因果回溯统计显示，超过 80%（81.8%）的高价值转化路径跨越多个场景，且超过 60% 的决策线索源自 3 天前的历史交互。合成基准（如 LoCoMo）的兴趣漂移率仅为 0.1698，呈现僵硬任务跳跃，而真实用户兴趣平滑演进漂移率达 0.6311。
- **长上下文收益迅速饱和**：当将上下文长度从 16K 拓宽至 32K、64K 乃至 128K 时，多数模型模拟能力并没有持续增长，反而呈现平台期甚至性能震荡。纯粹的 RAG 机制破坏了连续时序因果，使电商预测 F1 从 19.22% 反降至 16.14%。
- **“积极平均人”偏置普遍存在**：真实用户正向互动行为极度稀疏（发生率低于 10%），但大模型普遍将正向概率虚增 40%–60%；在行为聚类上，真实用户 Intra/Inter 距离比率约为 0.29（个体差异极其显著），而模型生成样本的比率高达 0.70–0.87，个性完全同质化。在客服场景中，大模型充斥着过度礼貌辞令（如“请问”、“非常抱歉”），无法模拟愤怒用户的攻击性与追责逻辑。

## 亮点与洞察
- **工业级全链路闭环评测**：首次直接利用真实短视频平台未被割裂的跨场景、长周期日志替代合成或单场景沙盒，为社交与经济模拟提供了真正符合“真实人类生态”的评测标准。
- **揭穿指令微调模型的虚假拟真**：深刻指出当前 RLHF/对齐技术培育出的模型固化倾向——模型不是在“模拟特定某个人”，而是在退化为“彬彬有礼、极度配合、随大流的积极平庸人”，这对利用 LLM 开展反欺诈、流失预警及对抗测试构成根本性警示。

## 局限与展望
- **算力开销制约超长轨迹推理**：完整 3 个月历史（长达 8,000 至 10 万步）直接输入端到端 LLM 的 token 开销极大，评测主要在 32K 下采样及部分 128K 样本上进行，未来亟需研发具备结构化因果感知的高效长序列记忆架构。
- **多模态原始信号的文本折损**：目前视听多模态特征主要通过 OCR、ASR 及元数据文本化输入大模型，尚未直接接入端到端视频多模态大模型进行原始帧级感知评测。

## 相关工作与启发
- **vs 单场景/会话级基准 (KuaiRec, KuaiLive, JDDC 2.0)**：传统基准将用户的短视频、直播或电商互动切分为离散孤岛，导致“因果截肢”；OmniBehavior 保持全场景时间戳对齐，复原了跨场景决策链条。
- **vs 合成角色扮演基准 (Generative Agents, LoCoMo, SimBench)**：合成基准依赖预设提示词与 LLM 互构沙盒，缺乏真实工业生态的长尾分布与真实随机性；OmniBehavior 证实了合成数据在兴趣漂移度量上的失真。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出全真实跨场景长周期工业级行为模拟基准，立意深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 11 款主流闭源与开源前沿大模型，剖析三模态指标及多维度偏差。
- 写作质量: ⭐⭐⭐⭐⭐ 叙述流畅，因果论证严谨，案例研究生动鲜活。
- 价值: ⭐⭐⭐⭐⭐ 对推荐系统评测、数字孪生、用户流失建模及社交科学 AI 代理研究具深远参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Benchmark for Assessing Olfactory Perception of Large Language Models](benchmark_for_assessing_olfactory_perception_of_large_language_models.md)
- [\[NeurIPS 2026\] FindStatBench: Evaluating Large Language Models on Combinatorial Code Synthesis](https://papernotes.org/NeurIPS2026/llm_evaluation/findstatbench_evaluating_large_language_models_on_combinatorial_code_synthesis/)
- [\[NeurIPS 2026\] PCEval: A Benchmark for Evaluating Physical Computing Capabilities of Large Language Models](https://papernotes.org/NeurIPS2026/llm_evaluation/pceval_a_benchmark_for_evaluating_physical_computing_capabilities_of_large_la/)
- [\[NeurIPS 2026\] OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling](omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling.md)
- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_met/)

</div>

<!-- RELATED:END -->
