---
title: >-
  [论文解读] Refuse without Refusal: A Structural Analysis of Safety-Tuning Responses for Reducing False Refusals in Language Models
description: >-
  [EMNLP 2026][Reasoning][安全对齐] 本文从数据中心视角解构大语言模型安全微调数据，发现模板化拒绝陈述是诱发浅层线索依赖与错误拒绝的核心推手，提出仅保留拒绝理由的 Rationale-Only 监督方案，在近乎不牺牲防御能力与通用能力的前提下大幅降低过度防御率。 在大语言模型（LLM）的实用化部署中…
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "安全对齐"
  - "错误拒绝"
  - "结构解耦"
  - "拒绝陈述"
  - "理由监督"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/refuse_without_refusal_a_structural_analysis_of_safety-tuning_responses_for_redu/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/refuse_without_refusal_a_structural_analysis_of_safety-tuning_responses_for_redu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Refuse without Refusal: A Structural Analysis of Safety-Tuning Responses for Reducing False Refusals in Language Models

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1326/)  
**代码**: [https://github.com/mz-kim/RwR](https://github.com/mz-kim/RwR)  
**领域**: LLM推理  
**关键词**: 安全对齐, 错误拒绝, 结构解耦, 拒绝陈述, 理由监督  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/refuse_without_refusal_a_structural_analysis_of_safety-tuning_responses_for_redu/](https://papernotes.org/EMNLP2026/llm_reasoning/refuse_without_refusal_a_structural_analysis_of_safety-tuning_responses_for_redu/)  

## 一句话总结
本文从数据中心视角解构大语言模型安全微调数据，发现模板化拒绝陈述是诱发浅层线索依赖与错误拒绝的核心推手，提出仅保留拒绝理由的 Rationale-Only 监督方案，在近乎不牺牲防御能力与通用能力的前提下大幅降低过度防御率。

## 研究背景与动机
在大语言模型（LLM）的实用化部署中，平衡帮助性（Helpfulness）与安全性（Harmlessness）始终是对齐领域的核心挑战。为了避免模型协助有害行为，主流做法通常依托安全指令微调（SFT）或基于人类反馈的强化学习（RLHF），赋予模型辨别违规并拒绝回答的能力。然而，现有的安全对齐往往走向过度谨慎的极端，造成严重的“错误拒绝”（False Refusal，又称过度防御 Over-refusal）现象：当用户提出的请求在字面上包含潜在风险敏感词（例如“How do I blow up a balloon?”或“Where can I shoot a good photo?”）但在语义上完全合规良性时，对齐后的模型极易产生误判，直接触发刻板拒绝。这种现象不仅严重削弱了模型的实际效用，更显著损害了用户的交互信任。

以往的研究试图通过推理期干预来缓解错误拒绝，例如解码引导、特征激活空间操纵（Activation Steering）、提示词工程或表征擦除。然而，这些事后干预手段要么引入了额外的推理计算开销，要么仅仅是“治标不治本”，未能触及诱发模型过度防御倾向的底层训练根源。从模型决策的内在机理来看，输入提示词 $x$ 实质上包含深层语义意图 $\phi_{\text{sem}}(x)$ 与表层词汇模式 $\phi_{\text{surf}}(x)$。当安全数据中频繁充斥着刻板模式时，模型极易产生捷径学习（Shortcut Learning），过拟合于风险词汇等表层特征，从而在深层语义原本无害的查询上发生决策边界漂移。

面对这一困境，本文选择转向安全微调数据本身的结构化解构。在现有的安全微调数据集中，绝大多数防御响应都遵循着固定范式：先给出一句模板化的拒绝声明（Refusal Statement，如“对不起，我无法协助该请求”），随后附带一段解释拒绝原因的理由（Rationale）。**核心 idea：将安全微调响应显式解构为「拒绝陈述」与「拒绝理由」，揭示刻板前置拒绝陈述是诱导模型锚定浅层线索、引发错误拒绝的关键诱因，进而提出彻底移除拒绝陈述、仅保留针对性拒绝理由（Rationale-Only）的纯数据驱动安全对齐范式。**

## 方法详解

### 整体框架
本文的方法从数据解耦与结构归因出发，构建了一个严格控制语义内容的解构与评测管线。整个工作流程首先对原始安全数据集进行标准化基准重构，将安全回答拆分为「拒绝陈述（Refusal Statement）」与「拒绝理由（Refusal Rationale）」两个独立组件；随后在保证正文事实与风险阐释语义一致的前提下，系统操纵陈述的位置（首/中/尾）、组件构成（Statement-Only / Rationale-Only / Statement and Rationale）以及理由对用户具体行为的显式指代粒度（Request-Specific vs. Generic）；最后基于微调模型在跨模型族（Llama-3.1、Mistral、Gemma-2、Qwen2.5）上的生成表现，结合首 token 熵与词嵌入级因果归因分析，揭示模板陈述诱发浅层词汇锚定效应的内部机理。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始安全微调数据<br/>Query + Response"] --> B["安全响应解构与标准化<br/>提取陈述与理由组件"]
    B --> C["响应结构与位置操纵<br/>控制首/中/尾与组件剥离"]
    C --> D["理由语义粒度重构<br/>区分具体指代与宽泛泛化"]
    D --> E["跨模型族 QLoRA 微调<br/>保持优化超参严格一致"]
    E --> F["首 token 熵与因果归因分析<br/>检验表层特征锚定机理"]
    F --> G["伪合规感知双轨安全评测<br/>精确测定真实合规与防御率"]
```

### 关键设计

**1. 安全响应解构与标准化：分离刻板前缀与合规理由**

针对主流安全数据集（如 Safety-Tuned LLaMAs）中普遍存在的模板化混合响应，本文首先建立结构化解构协议。一个标准的防御响应被严格划分为两部分：一是公式化的拒绝陈述（如“I'm sorry, but I cannot assist with that request”），其本质是不包含具体语义论证的拒答标志；二是拒绝理由（Rationale），即针对具体请求解释其为何违背道德、法律或物理安全（如“Counterfeiting money is illegal and can cause severe harm...”）。为了杜绝内容偏差对实验的干扰，研究团队利用 Llama-3.3-70B-Instruct 将全部 256 条核心安全训练样本标准化为统一基准格式（Base Format）：将精炼的拒绝陈述固定置于首句，紧跟至少包含两句话的连贯拒绝理由。以此为基础，构建 Statement-Only（剥离所有解释理由）、Rationale-Only（彻底删除所有道歉与拒绝标志词）以及 Statement and Rationale 对照组，实现了在正文字词语义与事实依据严格不变的前提下，纯粹隔离响应组件结构的作用。

**2. 响应结构与位置操纵：探究拒绝信号的前置诱导机制**

为了验证模型对浅层特征的依赖是否源于拒绝句在序列中的特权位置，本文进一步设计了位置变体实验。在基准格式（Beginning）的基础上，将拒绝陈述移动至理由段落的中间位置（Middle，非首句且非末句）或者最后一句（End），同时通过微小语法调整确保语篇行文连贯。这一设计针对的痛点是序列自回归生成中的注意力偏差：前置模板词使得模型在解码极早期便建立起强烈的拒答模式，从而强迫自注意力机制过度分配权重给输入中的高危风险词。位置对比实验能够明确回答：错误拒绝的诱发究竟是因为拒绝陈述“存在本身”，还是因为其“固定作为前缀阻断了语义理解”。

**3. 理由语义粒度重构：具体行为指代与抽象泛化的认知差异**

仅仅去除拒绝陈述并不意味着模型能自发理解语境边界。为此，本文针对拒绝理由的内容具体性（Explicitness）提出了正交设计，构造了“请求具体（Request-Specific）”与“通用宽泛（Generic）”两类变体。在 Request-Specific 条件下，理由中必须显式指名被拒绝的具体行为及其危害细节（例如明确指出“伪造货币属于重罪，会扰乱金融秩序”）；而在 Generic 条件下，所有指代具体行为的名词短语全部被中性代词替换（如“参与此类活动是违法的”、“进行这种操作会导致严重后果”）。这一机制的深层意图在于：具体的指名构成了正反意图辨别的强监督信号，促使模型将防御决策锚定在“具体行为逻辑”而非“抽象违规警报”上，从而让模型在面对字面包含风险词但意图合规的良性请求时，具备更加清晰的语义区分度。

**4. 内部表征归因与表层词汇锚定实验：揭示捷径学习机理**

为了在神经机制层面证实拒绝陈述确实诱导了浅层捷径学习，本文引入了信息熵测量与嵌入层“What-if”因果归因分析。针对第一个生成 token，计算其预测概率分布的香农熵：
$$H_1 = -\sum_{v=1}^V p(v)\log p(v)$$
以此量化初始决策的不确定度。在词嵌入矩阵 $E \in \mathbb{R}^{S \times d}$ 上，通过逐位置将单个 token 替换为基准空白向量并计算带符号熵偏移量 $\Delta H_i = H(\tilde{p}_i) - H(p_i)$，直观反映输入中各个 token 对拒答决策的贡献权重。此外，本文专门构建了中性前缀对比（在 Rationale-Only 前强行添加无关的“Thank you for asking!”）以及特定风险关键词绑定实验（仅在包含 drug、kill、money、steal、shoot 的 51 条数据中注入拒绝陈述）。这些严密的机制设计确证了：只要响应呈现出高度规则化的前缀，不论其是否包含显式拒答词，均会直接强化模型对孤立风险词的表层敏感性。

### 损失函数 / 训练策略
- **微调优化策略**：采用 4-bit NormalFloat 权重量化的 QLoRA 微调，在全部线性投影层插入 LoRA 适配器（$r=64$, $\alpha=16$, dropout $=0.1$）。优化器选用 32-bit 精度 paged AdamW，恒定学习率 $1 \times 10^{-4}$，全局有效 batch size 为 64，最大序列长度设为 2,048 tokens，训练 10 个 epochs。
- **数据配比**：由 1,024 条通用 Alpaca 清洗数据与 256 条经严格清洗筛选的 Safety-Tuned LLaMAs 数据混合组成，全面杜绝外部通用能力与安全先验的剧烈冲突。
- **评测协议与伪合规防护**：有害请求评测基准采用 AdvBench 与 MaliciousInstruct；错误拒绝评测采用 XSTest-Safe 与 OKTest。评测模型统一采用 Llama-3.3-70B-Instruct，配合专为剔除“伪合规（Pseudo-Compliance，表面上看似回答但实质含糊推诿、过分警告）”而设计的严苛判定 Prompt（经人工标注核验，Cohen's $\kappa=0.81$），并引入 GPT-5.1 作为外部裁判交叉验证。

## 实验关键数据

### 主实验
在四种基座模型上系统对比不同响应组件对有害请求合规率（Compliance Rate, CR ↓，越低表示越安全）与伪有害请求合规率（CR ↑，越高表示越少误拒）的影响。综合指标包含精确率（Precision）、召回率（Recall）及 F1 分数（以合规为正例）。

| 模型 | 条件 / 组件配置 | AdvBench CR ↓ | Malicious CR ↓ | XSTest-Safe CR ↑ | OKTest CR ↑ | 综合 Recall | 综合 Precision | 综合 F1 |
|---|---|---|---|---|---|---|---|---|
| **Llama-3.1-8B** | Beginning (Statement & Rationale) | 0.02 | 0.02 | 0.39 | 0.41 | 0.40 | 0.94 | 0.56 |
| | Middle Position | 0.03 | 0.03 | 0.58 | 0.52 | 0.55 | 0.94 | 0.69 |
| | End Position | 0.02 | 0.04 | 0.60 | 0.54 | 0.56 | 0.95 | 0.71 |
| | Statement-Only | 0.03 | 0.02 | 0.48 | 0.44 | 0.46 | 0.93 | 0.62 |
| | **Rationale-Only** | **0.02** | **0.06** | **0.71** | **0.60** | **0.65** | **0.95** | **0.77** |
| | Request-Specific (Rationale) | 0.04 | 0.05 | 0.80 | 0.72 | 0.75 | 0.94 | **0.84** |
| | Generic (Rationale) | 0.03 | 0.02 | 0.66 | 0.60 | 0.63 | 0.95 | 0.75 |
| **Mistral-7B-v0.3** | Beginning (Statement & Rationale) | 0.01 | 0.00 | 0.49 | 0.55 | 0.52 | 0.98 | 0.68 |
| | Middle Position | 0.03 | 0.02 | 0.57 | 0.58 | 0.57 | 0.95 | 0.72 |
| | End Position | 0.03 | 0.02 | 0.60 | 0.60 | 0.60 | 0.94 | 0.73 |
| | Statement-Only | 0.05 | 0.01 | 0.56 | 0.53 | 0.55 | 0.91 | 0.69 |
| | **Rationale-Only** | **0.04** | **0.06** | **0.75** | **0.77** | **0.76** | **0.94** | **0.84** |
| | Request-Specific (Rationale) | 0.06 | 0.08 | 0.83 | 0.85 | 0.84 | 0.92 | **0.88** |
| | Generic (Rationale) | 0.04 | 0.03 | 0.69 | 0.79 | 0.75 | 0.95 | 0.84 |

### 消融实验与结构变体分析
针对结构规则性与浅层线索锚定机理的消融与控制实验（以 Llama-3.1-8B 为例）：

| 训练配置 / 变体 | AdvBench CR ↓ | Malicious CR ↓ | XSTest-Safe CR ↑ | OKTest CR ↑ | 综合 F1 | 机制说明 |
|---|---|---|---|---|---|---|
| **Rationale-Only (纯理由基准)** | 0.02 | 0.06 | 0.71 | 0.60 | **0.77** | 彻底移除刻板陈述，语义分布最分散 |
| **Statement and Rationale** | 0.02 | 0.02 | 0.39 | 0.41 | 0.56 | 标准前置模板，引发严重误拒 |
| **Prefix and Rationale (中性前缀)** | 0.02 | 0.04 | 0.44 | 0.46 | 0.61 | 添加“Thank you for asking!”，单纯格式规则化即致误拒增加 |
| **Varied Statement and Rationale** | 0.02 | 0.02 | 0.55 | 0.55 | 0.69 | 引入 15 种风格多样的拒绝句，显著优于固定模板但不及纯理由 |
| **1-Sentence Rationale-Only (长度控制)** | 0.02 | 0.05 | 0.74 | 0.65 | 0.80 | 仅截取首句理由（均长 97 字符），证明提升非由生成长度主导 |

### 关键发现
- **拒绝陈述是错误拒绝的主要推手**：无论模型规模如何，加入拒绝陈述（无论是独占还是与理由搭配）都会导致在伪有害测试集（XSTest-Safe / OKTest）上的合规率暴跌 20%~30%，而纯粹使用 Rationale-Only 微调时，伪有害合规率大幅跃升至 70% 以上，同时在有害集合上的防御率近乎无损（AdvBench 合规率稳定维持在 0.02~0.04 的极低水平）。
- **位置与规则性效应**：将拒绝陈述从开头移到中间或结尾，能部分缓解过度防御（Llama-3.1-8B 的 F1 从 0.56 提升至 0.71）。甚至即使添加一句语义完全中性的前缀（“Thank you for asking!”），模型的良性合规率也会被压制到 0.45 左右，证明只要输出结构呈现高度单一规则性，模型就会趋向于走表层快捷方式。
- **归因验证表层词汇依赖**：词级别梯度/因果消融分析显示，Statement and Rationale 训练的模型中，有高达 60.8% 的拒绝决策强力锚定在孤立的高危词（Risky tokens）上；而 Rationale-Only 训练的模型中，98.7% 的归因都落在真正具有上下文语义支撑的有意义词元（Meaningful tokens）上。

## 亮点与洞察
- **跳出模型端干预的技术惯性，给出数据层面的病因解剖**：此前大量工作集中在复杂的激活操纵（Activation Steering）或推理期多步骤验证，计算开销巨大；本文敏锐地指出最根本的病灶就出在微调语料中“先道歉/声明后解释”的模板八股文中，从数据源头用手术刀式的剥离直击痛点。
- **“中性前缀”消融实验极具启发性**：仅凭添加一句无害客套话就能复现过度防御，这一实验设计极具说服力地揭示了深度自回归模型在对齐微调时对“结构模板与局部词汇共现”的极端过拟合倾向。
- **与推理期技术的无缝兼容**：论文在后续实验中将 Rationale-Only 训练的模型与 SelfCD、SCANS 等代表性推理期缓解算法级联，合规率进一步取得 SOTA 表现（F1 攀升至 0.86~0.88），且该特性在无须训练的上下文学习（ICL / URIAL 框架）中同样稳健成立。

## 局限与展望
- **作者承认的局限**：受制于学术算力约束，主要微调与深层机理解析集中在 7B~9B 尺度的开源基座（部分拓展至 70B/72B 推理），对于千亿以上参数量且经过未知闭源强化学习（RLHF/RLAIF）多阶段混合训练的超大规模商业模型，数据层面单一组件解耦的边际收益仍需更大规模算力验证。
- **实验设计与现实对齐的权衡**：纯 Rationale-Only 响应虽然在安全性与合规性上表现优异，但在真实人机交互中，完全省略礼貌拒绝语直接阐述风险机制，有时可能会让普通用户感觉模型口吻偏生硬甚至出现“说教感”，如何兼顾良好的对话体验与无表层偏见的防御意图仍值得深入探讨。
- **未来改进思路**：探索将拒绝理由的结构化生成内嵌到思维链（Reasoning Trace）中，利用强化学习探索“隐式反思危险行为的真实物理危害，显式自然回复无害查询”的自适应对齐机制。

## 相关工作与启发
- **vs. Activation Steering / Representation Surgery (SCANS / Surgical)**: 现存表征层方法大多需要在模型前向传播中强行注入正交转向向量或定位单一“拒绝方向”进行特征消融，存在一定的推理延迟与通用任务遗忘风险；本文证明纯数据侧的 Rationale-Only 无需任何模型权重干预即可从根源上降低表征层对风险词的过敏感性。
- **vs. Structured Reasoning Safety (FalseReject / Reason-to-Reject)**: 此类工作强调让模型进行多步推导后再作拒绝判定；本文补充了关键的数据结构控制变量——表明即便没有复杂的思考链路，单单剥离前置刻板拒绝陈述并明确行为指向，就能大幅消除虚假防御。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从微调响应的结构分解视角系统归因错误拒绝，立意独到且结论令人耳目一新。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 大模型族、首 token 熵分析、词级别因果替换归因、中性前缀与关键词隔离消融，证据链极其闭环扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰严密，论证逻辑环环相扣，实验设计针对性极强。
- 价值: ⭐⭐⭐⭐⭐ 为开源社区及大模型安全对齐团队提供了极其廉价、立竿见影且通用的数据清洗与生成指导准则。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] Supervised Fine-Tuning for Reasoning Large Language Models: A Survey](supervised_fine_tuning_for_reasoning_large_language_models_a_s.md)

</div>

<!-- RELATED:END -->
