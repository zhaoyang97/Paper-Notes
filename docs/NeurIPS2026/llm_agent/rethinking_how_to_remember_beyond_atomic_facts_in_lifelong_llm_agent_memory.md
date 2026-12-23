---
title: >-
  [论文解读] Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory
description: >-
  [NeurIPS 2026][LLM Agent][终身记忆系统] 针对现有 LLM Agent 记忆系统依赖静态 Prompt 抽取原子事实导致的细节丢失与浅层推理缺陷，本文提出三粒度记忆系统 TriMem，通过原文溯源锚点保障存储保真度、实体画像实现高阶语义综合，并利用 TextGrad 实现提示词终身无参数演化。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "终身记忆系统"
  - "三粒度表征"
  - "实体画像"
  - "提示词演化"
  - "长程交互"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory

**会议**: NeurIPS 2026  
**arXiv**: [2605.19952](https://arxiv.org/abs/2605.19952)  
**代码**: [https://TMLR-TriMem.github.io](https://TMLR-TriMem.github.io)  
**领域**: LLM Agent  
**关键词**: 终身记忆系统、三粒度表征、实体画像、提示词演化、长程交互  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/](https://papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/)  

## 一句话总结
针对现有 LLM Agent 记忆系统依赖静态 Prompt 抽取原子事实导致的细节丢失与浅层推理缺陷，本文提出三粒度记忆系统 TriMem，通过原文溯源锚点保障存储保真度、实体画像实现高阶语义综合，并利用 TextGrad 实现提示词终身无参数演化。

## 研究背景与动机
大语言模型智能体在多轮对话与长期交互中极易受上下文窗口限制出现文本溢出，进而遗忘历史关键交互与上下文逻辑。主流 Agent 记忆系统（如 Mem0、MemoryOS、SimpleMem 等）普遍建立在「抽取事实（extracted facts）」范式之上：依赖手工编写的固定 Prompt 将原始对话压缩为原子事实片段，以此为基准进行存储、相似度检索并拼接入下游推理。

然而，这一以事实为中心的范式在存储、检索与推理三个阶段面临不可调和的内在矛盾。首先，将长对话高倍率压缩为结构化事实虽然极大提升了语义匹配检索效率，却不可避免地造成了有损存储，细粒度修饰词和上下文语境丢失（实验显示抽取事实比原始对话多损失 14.5% 的答案关键 Token 信息）。其次，单跳事实匹配只能回答表面线索问题，面对多证据推理、情感倾向归纳和实体综合认知等高阶问题时，离散的事实碎片导致智能体陷入「浅层推理」瓶颈。此外，不同用户的对话风格高度异质，静态 Prompt 无法动态适配语义粒度变化，极易引起系统表现剧烈波动。

本文的核心思路是打破单一粒度事实存储的教条，将保真存储、高效定位与深度理解解耦到不同表征层级中。**核心 idea：构建融合「原始对话片段、抽取原子事实、聚合实体画像」的三粒度记忆架构 TriMem，以原子事实高效定位、以原文锚点无损还原细节、以实体画像预整合高阶理解，并通过 TextGrad 基于答案反馈进行无需权重更新的提示词终身演化。**

## 方法详解

### 整体框架
TriMem 的核心思想是将智能体长期记忆解耦为三级表征结构：底层的完整原始对话（保证存储保真度）、中层的多维结构化原子事实（保证检索效率）以及顶层的聚合实体画像（支撑高阶推理）。整个记忆生命周期分为记忆构建、多路索引检索与推理、以及基于反馈的提示词演化三个阶段。

在记忆写入时，长对话通过滑动窗口分段，由多维抽取提示词提取事实元组，并显式为每个事实绑定源对话片段索引与所属人物实体；随后，同一人物的事实被增量融合成动态演化的多维度实体画像。在记忆检索时，系统先分析用户问题提炼搜索意图与关键词，匹配高相关事实项，再顺着双向索引快速召回对应的原始对话段落和实体全局画像共同注入上下文。最后，利用高级模型评估回答质量并将反思信号反向传播，实现提示词的自主迭代。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始长对话流"] --> B["滑动窗口切分与多维事实抽取<br/>重叠滑窗保障边界语义连贯"]
    B --> C["双向溯源锚点绑定<br/>事实绑定原文 ID 与实体 ID"]
    C --> D["实体画像增量聚合<br/>人物属性/性格/关系高阶归纳"]
    E["输入用户问题"] --> F["意图解析与搜索查询生成<br/>拆解关键信息需求与关键词"]
    F --> G["事实相似度匹配检索<br/>向量定位 Top-K 关键事实"]
    G --> H["三粒度上下文重构<br/>按锚点召回原文细节 + 实体画像"]
    H --> I["大模型综合推理回答"]
    I --> J["TextGrad 提示词终身演化<br/>基于答案反馈迭代优化提示词"]
```

### 关键设计

**1. 兼顾高保真存储与高效检索的密集溯源机制：以原子事实为检索锚点还原原始细节**

纯文本 RAG 检索受冗余噪声干扰严重，而纯原子事实抽取则面临细节不可逆丢失的痛点。为在两者间取得平衡，TriMem 提出保留完整原始对话作为密集存储底座，同时在中层抽取轻量事实作为检索桥梁。

具体而言，系统先用重叠滑动窗口 $f_{\text{seg}}(\mathcal{H}; l, s)$ 将长历史切分为覆盖上下文的窗口序列 $w_i = \{(r_t, u_t)\}_{t=(i-1)s+1}^{\min(T, (i-1)s+l)}$，防止跨窗口事实被机械切断。抽取提示词 $\mathbf{p}_e$ 规定了多维抽取模式，包含无损事实陈述 $f_{\text{restate}}$、绝对时间 $f_{\text{time}}$、涉及人物 $f_{\text{person}}$ 以及位置、关键词等槽位。核心设计在于引入原始来源指针维度 $f_{\text{src}}$，使得抽取出的每个事实元组 $e_i$ 都自带原文索引 $e_i.\mathrm{src} \triangleq \{r_t, u_t \in w_i\}$。检索时，系统先基于查询向量在轻量原子事实空间中快速找出 Top-$K$ 最相关条目 $\mathcal{E}^*(q)$，再通过 $e_i.\mathrm{src}$ 立即按图索骥展开原始对话片段，使下游 LLM 既享受事实检索的高信噪比，又能查阅无损上下文细节。

**2. 散点事实聚合的实体画像模块：消除浅层推理的高阶语义预整合**

当用户查询涉及多轮对话跨度、多事件关联或实体行为倾向时，离散的事实片段往往令模型无从下手，极易诱发推理错误。TriMem 设计了实体级画像模块 $\mathrm{Prof}(p)$，将跨窗口分散沉淀的离散事实在写入时即进行认知沉淀。

系统按照涉及的人物实体标识符 $p \in \mathcal{V}$，对记忆库中的事实进行归类聚集得到 $\mathcal{E}_p = \{e_i \in \mathcal{E} \mid f_{\text{person}}^{(i)} = p\}$。在画像构建提示词 $\mathbf{p}_\psi$ 引导下，将该人物的历史碎片增量综合为系统化的实体肖像：
$$\mathrm{Prof}(p) = \phi(\mathcal{E}_p, \mathbf{p}_\psi)$$
该画像涵盖人物静态属性（如性别、年龄、籍贯）、推断出的性格特征、教育与职业履历、兴趣偏好以及人际互动动态与行为模式。在推理阶段，命中的事实所对应的人物画像会一同附赠至上下文，将昂贵的跨事实复杂归纳前置为结构化的先验理解，从根源上缓解了浅层匹配推理的局限。

**3. 基于 TextGrad 的提示词终身演化：无需微调的自适应抽取与画像粒度优化**

静态人工 Prompt 难以兼顾现实交互中多样化的表达风格与隐式概念（如番茄工作法显式提及与隐式描述的粒度差异），且参数微调在闭源商用 API 场景下不可行。TriMem 创新性地引入 TextGrad 框架，将系统中的抽取提示词 $\mathbf{p}_e$ 与画像提示词 $\mathbf{p}_\psi$ 视为可优化的自然语言参数 $\boldsymbol{\theta} = (\mathbf{p}_e, \mathbf{p}_\psi) \in \Sigma^* \times \Sigma^*$。

系统运行过程中，智能体基于检索上下文 $\mathcal{R}(q)$ 生成回答，资深评价模型（如 Claude Opus 4.6）对比真实标准答案计算回答质量得分 $\mathrm{Score}_{\mathrm{LLM}}$，并将失误案例归因于上游抽取或画像构建的不足：
$$\mathbf{g}_e, \mathbf{g}_\psi = \frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}} = \mathrm{TextGrad}_{\mathrm{LLM}}(\mathcal{L}, \boldsymbol{\theta}) \in \Sigma^*$$
获得的自然语言编辑建议（文本梯度）随后作用于提示词更新算子：$\mathbf{p}_e^{(t+1)} = \mathbf{p}_e^{(t)} \oplus \mathbf{g}_e^{(t)}$，$\mathbf{p}_\psi^{(t+1)} = \mathbf{p}_\psi^{(t)} \oplus \mathbf{g}_\psi^{(t)}$。通过迭代演化，提示词自主学习到将相对时间转为绝对日期、避免多事实过度合并、提取画像时保留原词修饰符等精密策略，实现跨模型与跨数据集的终身自适应泛化。

### 一个完整示例
以 LoCoMo 中的多轮时间与活动查询为例：
1. **记忆摄入与三粒度组织**：用户在 Session 1 提及「最近在备考，每天用 25 分钟专注 5 分钟休息的方式复习」，Session 8 提及「明天是 2024 年 10 月 12 日，要参加计算机二级考试」。滑窗首先抽取事实条目 $e_1$（人物: Bob，时间: 2024-10-01，陈述: 采用 25+5 分钟工作休息法复习），并附带对应原文指针 $e_1.\mathrm{src}$；实体画像模块在增量更新时归纳出 Bob 的行为画像「学习习惯：践行番茄工作法，重视时间管理；近期目标：参加计算机等级考」。
2. **问题解析与检索定位**：当用户提出问题「Bob 在考前主要使用哪种时间管理方法？」，查询解析模块先提炼关键词与检索需求「Bob, 时间管理方法, 考前习惯」，在事实库中高相似度命中 $e_1$。
3. **三粒度重构推理**：系统不仅提供 $e_1$ 本身，还通过锚点加载对应原始对话片段（复核确切字句与语境）并注入 Bob 的综合实体画像（明确标注「番茄工作法」）。最终大语言模型无需在零散 token 间生硬推导，直接给出准确详尽的推理回答。

## 实验关键数据

### 主实验
在代表性超长对话基准 LoCoMo 上，评估不同模型基座下各记忆系统的 QA 表现与检索 Token 开销（覆盖单跳、多跳、时间与开放域四类问题）。

| 模型基座 | 记忆方法 | MultiHop (BLEU / F1) | Temporal (BLEU / F1) | OpenDomain (BLEU / F1) | SingleHop (BLEU / F1) | Average (BLEU / F1) | Token 消耗 |
|---------|---------|----------------------|----------------------|------------------------|-----------------------|---------------------|-----------|
| **GPT-4.1-mini** | LoCoMo (Full-Context) | 8.00 / 17.26 | 10.17 / 14.89 | 8.29 / 16.28 | 17.43 / 19.36 | 13.62 / 17.85 | 16,863 |
| GPT-4.1-mini | Naïve RAG | 11.49 / 13.24 | 20.52 / 28.80 | 11.79 / 10.75 | 22.85 / 30.29 | 19.59 / 25.64 | 1,119 |
| GPT-4.1-mini | Mem0 | 28.81 / 31.44 | 35.41 / 46.24 | 18.51 / 17.93 | 31.25 / 35.34 | 30.88 / 35.81 | 1,153 |
| GPT-4.1-mini | MemoryOS | 16.46 / 24.02 | 34.78 / 46.52 | 14.89 / 19.58 | 36.18 / 43.92 | 30.95 / 39.30 | 936 |
| GPT-4.1-mini | A-Mem | 15.11 / 20.66 | 41.57 / 50.94 | 11.18 / 13.20 | 38.25 / 43.72 | 33.01 / 39.10 | 1,276 |
| GPT-4.1-mini | LightMem | 32.93 / 40.33 | 47.53 / 55.23 | 18.31 / 21.91 | 37.68 / 48.39 | 37.66 / 46.69 | 695 |
| GPT-4.1-mini | SimpleMem | 32.40 / 39.33 | 43.69 / 58.01 | 19.56 / 24.50 | 43.41 / 53.99 | 39.97 / 50.30 | 587 |
| GPT-4.1-mini | **TriMem (Ours)** | **35.20** / **42.59** | **49.56** / **64.72** | **36.86** / **43.88** | **45.25** / **55.36** | **43.79** / **54.26** | 1,217 |
| **GPT-4o** | SimpleMem | 31.34 / 35.58 | 35.78 / 46.96 | 18.96 / 17.01 | 37.11 / 43.94 | 34.64 / 41.36 | 627 |
| GPT-4o | **TriMem (Ours)** | **40.36** / **46.00** | **51.39** / **60.41** | **39.27** / **50.15** | **40.61** / **47.78** | **42.73** / **50.23** | 1,272 |
| **Qwen3-8B** | SimpleMem | 23.39 / 30.39 | 24.66 / 34.51 | 14.04 / 15.39 | 35.73 / 41.26 | 29.81 / 36.25 | 608 |
| Qwen3-8B | xMemory | 28.44 / 39.13 | 28.65 / 35.41 | 17.76 / 21.57 | 40.66 / 50.57 | 34.49 / 43.51 | 2,230 |
| Qwen3-8B | **TriMem (Ours)** | **33.09** / **41.22** | **38.71** / **53.13** | **30.59** / **37.64** | **45.10** / **52.52** | **40.66** / **49.65** | 1,339 |

### 消融实验
在 LoCoMo 基准上针对实体画像（Profile）和原始对话（Raw Dialogue）模块进行的详细消融对比（以 GPT-4.1-mini 与 Qwen3-8B 为代表）：

| 模型基座 | 实验配置 | MultiHop (BLEU/F1) | Temporal (BLEU/F1) | OpenDomain (BLEU/F1) | SingleHop (BLEU/F1) | Average (BLEU/F1) | 说明 |
|---------|---------|--------------------|--------------------|----------------------|---------------------|-------------------|------|
| GPT-4.1-mini | Full Model (Ours) | 35.20 / 42.59 | 49.56 / 64.72 | 36.86 / 43.88 | 45.25 / 55.36 | 43.79 / 54.26 | 完整三粒度记忆系统 |
| GPT-4.1-mini | w/o profile | 30.92 / 39.01 | 48.35 / 57.80 | 27.03 / 34.31 | 44.12 / 55.03 | 41.52 / 51.38 | 移除画像导致开放域/多跳显著掉点 |
| GPT-4.1-mini | w/o dialogue | 31.88 / 39.20 | 48.66 / 57.25 | 30.61 / 39.50 | 40.34 / 50.26 | 39.92 / 49.02 | 移除原文溯源导致单跳/细节严重受损 |
| Qwen3-8B | Full Model (Ours) | 33.09 / 41.22 | 38.71 / 53.13 | 30.59 / 37.64 | 45.10 / 52.52 | 40.66 / 49.65 | 开源端完整模型 |
| Qwen3-8B | w/o profile | 32.36 / 36.68 | 38.43 / 50.56 | 28.02 / 38.16 | 37.82 / 46.89 | 36.34 / 45.24 | 平均 F1 骤降 4.41% |
| Qwen3-8B | w/o dialogue | 32.93 / 40.33 | 35.04 / 48.08 | 20.94 / 36.59 | 38.53 / 44.64 | 35.68 / 44.07 | 平均 F1 骤降 5.58% |

在扩展基准 PerLTQA（Qwen3-8B 准确率：画像 92.46% vs SimpleMem 88.12%，对话推理 55.79% vs 42.09%）以及 LongMemEval（GPT-4.1-mini 平均准确率：82.80% vs SimpleMem 76.87%）上，TriMem 均展现出卓越且均衡的跨任务泛化性能。

### 关键发现
- **两模块协同互补**：在消融实验中，缺少实体画像使得开放域和复杂归纳问题性能显著滑坡（GPT-4.1-mini 的 OpenDomain F1 从 43.88% 骤降至 34.31%）；缺少原始对话则让强依赖精密修饰词的单跳和时间问题大幅掉点（F1 从 55.36% 跌至 50.26%）。
- **演化步数的最佳边界**：TextGrad 演化步数在第 4 轮达到峰值，过高的优化轮次（如 5 轮及以上）会导致提示词过度精细化、约束冲突，进而突破基础模型长指令跟随的承载边界。
- **检索容量适中准则**：Top-$K$ 检索条目在 25 处达到最高综合性能，过少（如 10）导致关键线索漏检，过多（如 40+）则引入冗余噪声破坏 LLM 专注度。

## 亮点与洞察
- **解耦存储保真度与检索效率**：采用「原子事实索引 + 原文双向锚点」的轻重分离设计，打破了以往「要么存全文检索低效噪声大，要么抽事实丢失细节无法挽回」的二元对立局面。
- **结构化实体画像化解浅层推理**：将离散多轮的信息整合工作转移至记忆构建阶段，以实体为聚合单元生成画像，显著降低了推理时多跳跨证据分析的认知负载。
- **免微调的提示词梯度演化**：巧妙将 TextGrad 引入记忆提示词工程，仅在极少量样本上基于错误归因反馈生成自然语言重写梯度，赋予系统在闭源 API 下低成本终身自适应进化的能力。

## 局限与展望
- **作者承认的局限**：当前的实体画像仅局限于人物实体（Person），未能进一步推广至事件链条、动态社交网络演化或因果轨迹等更高阶的宏观关系拓扑结构；此外，TextGrad 优化主要依赖最终答案反馈，缺乏对中间检索轨迹细粒度状态的直接监督。
- **实际应用局限**：引入原文片段与画像拼接使得最终检索上下文的 Token 开销（约 1.2k~1.3k tokens）略高于纯事实极简方案（SimpleMem 约 600 tokens），对极端延迟或极致成本敏感的边缘场景存在权衡。
- **未来改进方向**：探索跨实体关系的全局图记忆结构，并将强化学习或过程级中间奖惩反馈融入提示词演化循环。

## 相关工作与启发
- **vs SimpleMem**: SimpleMem 强调极致的无损语义压缩并直接以此事实做推理，Token 开销极低；TriMem 则指出其丢失原始对话细节且在多证据高阶推理时受限，通过挂载原文锚点和构建高阶实体画像实现了更高的推理上限。
- **vs Mem0 / A-Mem**: 传统方法通过维护动态增删改或笔记网络组织事实，但推理时依然是将抽取的短句打平拼接；TriMem 明确将记忆组织拆解为「对话-事实-画像」三个正交粒度协同工作。
- **vs MemAgent / MemBuilder**: 后者依赖基于强化学习的模型参数微调，训练代价大且无法应用于主流闭源商业大模型；TriMem 采用 TextGrad 在提示词空间做自然语言梯度迭代，无须调整底层权重即可终身自进化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从「存储保真-检索效率-推理质量」三维视角系统剖析 Agent 记忆瓶颈，提出兼顾三者的三粒度解耦架构与 TextGrad 演化方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 LoCoMo、PerLTQA、LongMemEval 三大基准，评测涵盖 GPT-4o、GPT-5-nano 到 Qwen3-8B 等多种尺寸模型，消融与超参分析详实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰直观，理论形式化严谨，实验图表信息密实。
- 价值: ⭐⭐⭐⭐⭐ 为长程个性化助手、智能体交互系统提供了极具落地实操价值的免训练、高性能记忆架构参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] AnchorMem: Anchored Facts with Associative Contexts for Building Memory in Large Language Models](../../ACL2026/llm_agent/anchormem_anchored_facts_with_associative_contexts_for_building_memory_in_large_.md)
- [\[NeurIPS 2025\] LLM Agents for Knowledge Discovery in Atomic Layer Processing](../../NeurIPS2025/llm_agent/llm_agents_for_knowledge_discovery_in_atomic_layer_processing.md)
- [\[ICLR 2026\] How Dark Patterns Manipulate Web Agents](../../ICLR2026/llm_agent/how_dark_patterns_manipulate_web_agents.md)
- [\[ACL 2026\] How Adversarial Environments Mislead Agentic AI](../../ACL2026/llm_agent/how_adversarial_environments_mislead_agentic_ai.md)
- [\[ICML 2026\] Beyond Majority Voting: LLM Aggregation by Leveraging Higher-Order Information](https://papernotes.org/ICML2026/llm_agent/beyond_majority_voting_llm_aggregation_by_leveraging_higher-order_information/)

</div>

<!-- RELATED:END -->
