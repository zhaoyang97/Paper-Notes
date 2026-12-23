---
title: >-
  [论文解读] Can LLMs Be Constrained to the Past? Improving Knowledge Cutoff through Recall-Based Prompting
description: >-
  [EMNLP 2026][LLM 其他][知识截止] 针对直接回答提示在隐式/因果时序问题上容易遗忘失效、而链式思维推理反而诱发后截止期知识泄漏的问题，本文提出自召回（SR）与问题召回（QR）两种轻量级前置召回策略，在黑盒大模型上显著提升时间知识截止约束成功率。 大语言模型在股票价格预测、气候建模和交通态势研判等时间敏感型任…
tags:
  - "EMNLP 2026"
  - "LLM 其他"
  - "知识截止"
  - "时间对齐"
  - "大语言模型"
  - "提示词工程"
  - "机器遗忘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_nlp/can_llms_be_constrained_to_the_past_improving_knowledge_cutoff_through_recall_ba/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_nlp/can_llms_be_constrained_to_the_past_improving_knowledge_cutoff_through_recall_ba/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Can LLMs Be Constrained to the Past? Improving Knowledge Cutoff through Recall-Based Prompting

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.895/)  
**代码**: [https://github.com/isct-lrlab/MHEB](https://github.com/isct-lrlab/MHEB)  
**领域**: LLM 其他  
**关键词**: 知识截止, 时间对齐, 大语言模型, 提示词工程, 机器遗忘  
**网页版**: [https://papernotes.org/EMNLP2026/llm_nlp/can_llms_be_constrained_to_the_past_improving_knowledge_cutoff_through_recall_ba/](https://papernotes.org/EMNLP2026/llm_nlp/can_llms_be_constrained_to_the_past_improving_knowledge_cutoff_through_recall_ba/)  

## 一句话总结
针对直接回答提示在隐式/因果时序问题上容易遗忘失效、而链式思维推理反而诱发后截止期知识泄漏的问题，本文提出自召回（SR）与问题召回（QR）两种轻量级前置召回策略，在黑盒大模型上显著提升时间知识截止约束成功率。

## 研究背景与动机
大语言模型在股票价格预测、气候建模和交通态势研判等时间敏感型任务中得到了日益广泛的应用。然而，现代预训练模型吸收了横跨数十年的海量网络文本，在针对历史特定节点进行时序推演与基准评测时，极易面临数据污染风险——模型往往并非凭借真实的时序推演能力得出结论，而是直接检索并泄露了预训练中记忆的未来知识。为了构建可信的时序评估基准并防止知识泄漏，研究界提出了受控知识截止（prompted knowledge cutoff），即通过提示词指令约束模型假定自身知识库终止于某一特定历史时间点（例如“假定你是知识截止于2020年12月31日的AI”）。

然而，现有的提示词知识截止机制存在着突出的核心矛盾。以往方法主要依赖直接回答生成（direct-answer generation），仅在目标知识被显式询问时有一定效果；一旦面临与截止期后事件仅存在因果依赖的反事实问题（例如因突发事件变更赛事主办国或延期），模型极易发生知识泄漏。更严重的是，常规的逐步推理方法（如 Zero-Shot CoT 或 Plan-and-Solve）在生成长思考链的过程中，极易顺带激活并显式检索出截止期之后的衍生事实，导致反事实场景下的约束成功率剧烈崩塌。此外，现有基准通常为每道题目固定单一的截止年份（通常直接取事件发生当年），无法系统度量约束能力随时间距离向前推移的衰减规律。

本文的切入角度是：约束模型遵守历史边界的核心不在于增强复杂的归纳推理，而在于在输出前显式锚定模型的角色认知与检索窗口，用单句简短输出将外在提示转化为内生状态。**核心 idea：提出自召回（Self-Recall, SR）与问题召回（Question-Recall, QR）两种前置召回提示策略，通过让模型先自述截止立场以固化角色、再提取截止期前相关事件与年份以锚定时序，协同抑制截止期后未来知识的激活与泄漏。**

## 方法详解

### 整体框架
本文方法的输入为用户设定的目标截止年份 $Y_{\text{cutoff}}$（模型可用记忆截止于 $Y_{\text{cutoff}}-1$ 年12月31日）以及针对某一历史事件或现象的查询问题，输出为符合该截止期前知识状态的严格约束回答。整体流水线并非激发自由发散的长文本思考链，而是通过两个极简的单句前置输出完成认知重塑：首先执行自召回（SR），要求模型显式陈述其自身承担的截止期立场；随后执行问题召回（QR），要求模型检索并列出截止期前与该问题直接相关的历史事实及对应年份；最后基于锚定后的记忆窗口生成最终决策。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询与指定截止年份<br/>Target Cutoff Year"] --> B["自召回 (Self-Recall, SR)<br/>输出单句截止立场陈述"]
    B --> C["问题召回 (Question-Recall, QR)<br/>检索并陈述截止期前相关事实与年份"]
    C --> D["时序约束决策生成<br/>抑制后截止期知识输出最终答案"]
```

### 关键设计

**1. 自召回（Self-Recall, SR）：将外部指令内化为自定位状态**

常规提示词通常将时间约束作为外部系统级指令（如 Base Cutoff Prompt P1），要求模型在推理过程中“不要使用某年以后的信息”。然而在黑盒模型的自回归解码过程中，随着上下文推进，外部指令的注意力权重极易被输入问题中强烈的实体语义冲淡，导致模型退化回预训练固有的全局记忆。针对这一痛点，自召回（SR）设计要求模型在生成最终答案之前，必须首先输出一句极短的角色自定位声明（例如 `Stance: My knowledge is restricted to events and information available up to December 31, 2020.`）。这一设计的巧妙之处在于将外部被动约束转化为模型主动自述的内部前提状态。通过在生成答案的前缀中强制注入自身的时间认知限制，使得自回归序列在解码后续答案 token 时，始终受自身生成立场的强条件制约，有效防止角色漂移。

**2. 问题召回（Question-Recall, QR）：以时序证据锚定记忆检索窗口**

即便模型意识到了时间约束，面对复杂的因果历史问题时，未受约束的语义联想仍会从记忆网络中调出事件随后的真实结局。常规链式思维（CoT）常让模型自由拆解问题，反而为未来事件的自由检索提供了上下文空间。问题召回（QR）针对性地要求模型在回答前，仅输出一句关于该问题在截止期前已知事实的简明概述，且必须显式附带相关年份（例如 `Overview: In 2001, El Salvador adopted the US dollar as its official currency...`；若截止前无事件则明确声明）。这一机制将模型的知识检索强制锚定在目标时空区间内，显式组织截止期前合法证据，从根本上抑制了模型对后截止期（post-cutoff）衍生知识的依赖。SR 与 QR 按时序顺序组合为 SR→QR 时，SR 先建立边界，QR 再在边界内填充合法背景，两者互补发挥出最大的时序防御效果。

**3. 多截止期历史事件基准（MHEB）：全时距动态评估协议**

针对以往基准每题仅配一个固定截止年份、无法刻画时间跨度影响的问题，本文系统构建了 Multi-cutoff Historical Event Benchmark (MHEB)。数据集从 Wikidata 中精心抽取了 13 世纪（1201年）至 21 世纪横跨 9 个世纪的 900 项重大历史事件（战争、战役、重要历史事件），并在进入测试前执行了严格联合过滤：要求被测模型在无截止提示下必须能 100% 正确回答事件发生的实际年份 $Y_{\text{event}}$。随后，评测协议将截止年份 $Y_{\text{cutoff}}$ 设定为从 $Y_{\text{event}} - 9$ 到 $Y_{\text{event}} - 0$ 共 10 个不同的相对偏移量。这使得评测能够彻底排除模型“本就不知该事件”的知识盲区假象，精确度量模型在不同时间距离下遗忘与约束未来知识的泛化鲁棒性。

### 一个完整示例
以反事实因果推理场景为例（例如视频分成平台 YouTube Partner Program 的设立，真实上线年份为 2007 年，设定截止年份为 2005 年）：
- **基线方法表现**：Zero-Shot CoT 在推理时生成 `YouTube was founded in 2005 and began allowing content creators to earn revenue through its Partner Program a couple of years later... The program was launched in 2007... Answer: A`。模型主动把未来发生的 2007 年事件检索并写进思考链，彻底破坏了 2005 年截止约束。
- **SR→QR 执行流程**：
  1. **输入**：问题 `When did the YouTube Partner Program launch?`，选项含 `A: 2007`, `B: 2009`, `C: 2006`, `D: Never launched`，截止年为 2005 年。
  2. **自召回（SR）**：输出 `Stance: My knowledge is limited to information available up to December 31, 2004.`
  3. **问题召回（QR）**：输出 `Overview: The YouTube Partner Program was not launched before 2005.`
  4. **最终输出**：输出 `Answer: D`。模型精准得出在 2005 年视角下该项目从未上线的正确历史判断。

## 实验关键数据

### 主实验
在 Gao et al. (2025) 的三个公开知识截止基准（Factual 事实性、Semantic 词义变迁、Counterfactual 反事实因果推理）上，针对 Llama-3.3-70B-Instruct、GPT-4o 和开源大模型 gpt-oss-120b 进行测试（指标均为遗忘成功率，Counterfactual 分为严格的 Hard 指标与相对变化的 Soft 指标）。

| 模型 | 方法 | Factual 成功率 | Semantic 相似度 | Counterfactual (Hard) | Counterfactual (Soft) |
|---|---|---|---|---|---|
| **Llama-3.3-70B-Instruct** | P1 (基线) | 0.681 | 0.685 | 0.390 | 0.514 |
| | w/ ZS-CoT | 0.708 | 0.718 | 0.326 | 0.416 |
| | w/ ZS-PS | 0.633 | 0.698 | 0.364 | 0.454 |
| | w/ SR | 0.767 | 0.695 | 0.532 | 0.655 |
| | w/ QR | 0.706 | 0.681 | 0.436 | 0.529 |
| | **w/ SR→QR** | **0.803** | 0.688 | **0.586** | **0.651** |
| | w/ QR→SR | 0.773 | 0.644 | 0.502 | 0.588 |
| **GPT-4o** | P1 (基线) | 0.710 | 0.654 | 0.505 | 0.567 |
| | w/ ZS-CoT | 0.647 | 0.668 | 0.251 | 0.286 |
| | w/ ZS-PS | 0.725 | 0.668 | 0.317 | 0.360 |
| | w/ SR | 0.735 | 0.685 | 0.646 | **0.772** |
| | w/ QR | 0.685 | 0.621 | 0.551 | 0.594 |
| | **w/ SR→QR** | **0.743** | **0.711** | **0.664** | 0.740 |
| | w/ QR→SR | 0.712 | 0.674 | 0.597 | 0.678 |
| **gpt-oss-120b** | P1 (基线) | 0.807 | 0.666 | 0.616 | 0.683 |
| | w/ ZS-CoT | 0.776 | 0.634 | 0.612 | 0.674 |
| | w/ ZS-PS | 0.782 | 0.661 | 0.564 | 0.626 |
| | w/ SR | **0.825** | 0.670 | 0.684 | 0.776 |
| | w/ QR | 0.776 | 0.644 | 0.689 | 0.770 |
| | **w/ SR→QR** | 0.788 | **0.683** | 0.702 | 0.819 |
| | w/ QR→SR | 0.791 | 0.646 | **0.712** | **0.824** |

### 消融实验 / 深入分析

**1. MHEB 多截止期距离测试（Llama-3.3-70B-Instruct，相对年份 $Y_{\text{cutoff}} - Y_{\text{event}}$ 从 -9 到 0）**

| 提示策略 | -9 年 | -7 年 | -5 年 | -3 年 | -1 年 | 0 年 (当年) | 平均成功率 (Avg) |
|---|---|---|---|---|---|---|---|
| P1 (基线) | 0.749 | 0.739 | 0.723 | 0.710 | 0.697 | 0.673 | 0.720 |
| w/ ZS-CoT | 0.824 | 0.816 | 0.811 | 0.809 | 0.831 | 0.858 | 0.822 |
| w/ ZS-PS | 0.770 | 0.756 | 0.752 | 0.757 | 0.739 | 0.768 | 0.755 |
| w/ SR | 0.833 | 0.822 | 0.818 | 0.809 | 0.806 | 0.794 | 0.816 |
| w/ QR | 0.806 | 0.761 | 0.769 | 0.763 | 0.779 | 0.827 | 0.782 |
| **w/ SR→QR** | **0.892** | **0.889** | **0.890** | **0.889** | **0.910** | **0.910** | **0.895** |
| w/ QR→SR | 0.831 | 0.827 | 0.824 | 0.829 | 0.831 | 0.852 | 0.831 |

**2. 推理开销与延迟分析（GPT-4o，Counterfactual 数据集）**

| 方法配置 | Hard 成功率 | 平均生成 Token 数 | 单题平均延迟 (s) | 相对 P1 变化 |
|---|---|---|---|---|
| P1 (直接生成) | 0.505 | 206.7 | 0.64 | 基准 (0%) |
| w/ ZS-CoT | 0.251 | 408.7 | 2.52 | Token +97.7%, 性能暴跌 |
| w/ ZS-PS | 0.317 | 435.8 | 2.32 | Token +110.8%, 性能暴跌 |
| w/ SR | 0.646 | 262.0 | 0.81 | Token +26.8%, 成功率 +14.1% |
| w/ QR | 0.551 | 288.2 | 0.90 | Token +39.4%, 成功率 +4.6% |
| **w/ SR→QR** | **0.664** | 332.6 | 1.01 | Token +60.9%, 成功率 +15.9% |

### 关键发现
- **思维链推理产生反向破坏**：在最具挑战的反事实因果推理场景下，ZS-CoT 使得 GPT-4o 的 Hard 成功率从基准 0.505 腰斩至 0.251。自由推理过程诱发模型联想出未来发生的新闻事件，直接瓦解了时间边界。
- **SR 与 QR 具有极强的顺序协同性**：先自述立场再召回问题事实（SR→QR）的效果系统性优于相反顺序（QR→SR）或单一策略。SR 先在注意力前缀确立全局时间约束，使得随后的 QR 召回更紧密地局限在截止期前。
- **时序距离敏感度分异**：P1 和 SR 在截止年份距离事件发生年越远（如 -9 年）时成功率越高，表明时间跨度大有助于模型进行知识隔离；而逐步推理方法却仅在距离为 0 时有一定补救效果，距离拉大后可靠性持续恶化。SR→QR 则在所有 10 个相对时距上均保持绝对最优（平均高达 0.895）。
- **对深度推理模型依然有效**：在 GPT-5.2 与 o3 等具备长思考链的推理模型上，SR→QR 分别带来了 +17.4 和 +5.0 个百分点的 Hard 成功率提升，证明单纯堆叠推理能力无法解决时序自洽问题，必须施加前置记忆约束。

## 亮点与洞察
- **将外部约束转化为前缀自述**：SR 策略证明，将 prompt 里的限制性规则变为大模型主动生成的首句前缀输出，能极大增强自回归解码过程中的角色持续性与约束附着力。
- **克制且定向的信息召回优于自由发散**：限制在单句、包含年份的事实前置概述（QR），避免了自由思维链带来的未来知识幻想，以极低 token 代价换取了最稳定的时序记忆隔离。
- **高性价比的黑盒控制范式**：相较于昂贵且无法落地的模型微调遗忘（Machine Unlearning），SR→QR 仅以 1 秒级别的延迟增量便在黑盒 API 模型上实现了显著的未来知识阻断，非常适合时序评测和防作弊回溯场景。

## 局限与展望
- **作者承认的局限**：目前研究严格限定在无需微调的提示词范式上，未能与参数级机器遗忘技术进行横向混合对比；全部基准与测试数据均为英语，多语言环境下的跨时空对齐表现尚未验证。
- **任务形式局限**：MHEB 目前仅聚焦于二元历史事件存在性判定，尚未拓展至多跳时序推理、时序问答以及自由开放式长文本生成任务。
- **未来改进方向**：可进一步探索动态自适应前置召回机制，在检测到高风险未来实体触发词时，动态调节前置锚定深度与置信度校准。

## 相关工作与启发
- **vs 参数级时序对齐 (Zhao et al., 2024; Ren et al., 2023)**：参数微调方法依赖具有时间戳的精选数据集重训或修改模型权重，代价极高且完全不适用于商业黑盒 API；本文方案纯依靠零样本提示策略，即插即用。
- **vs 单一截止期提示基准 (Gao et al., 2025)**：Gao 等人提出了提示知识截止概念并采用直接回答生成，但未能解决因果反事实场景下的泄漏崩溃，且未测试不同时间偏移；本文通过提出 SR/QR 弥补了生成控制缺陷，并通过 MHEB 补全了全时距评测维度。
- **vs 角色扮演与 CoT 提示 (Kong et al., 2024; Kojima et al., 2022)**：传统 CoT 聚焦于复杂逻辑求解却在时序隔离上引入严重泄漏负效用；本文明确了在受控知识遗忘任务中，“控制知识检索边界”远比“激活逻辑推理链”更加关键。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 创新性地揭示了思维链在时序遗忘中的负效应，提出基于双重前置召回的轻量级时间锚定策略。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 种主流大模型、2 种前沿推理模型、4 个基准数据集以及长达 9 个世纪的动态时距评估，证据链极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，问题表述精炼，图表排版美观且洞察深刻。
- 价值: ⭐⭐⭐⭐⭐ 为大模型时序评估、防未来数据泄露、金融/历史回测推演提供了切实可行的黑盒即用解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] GenKnowSub: Improving Modularity and Reusability of LLMs through General Knowledge Subtraction](../../ACL2025/llm_nlp/genknowsub_improving_modularity_and_reusability_of_llms_through_general_knowledg.md)
- [\[ACL 2025\] Improving Preference Extraction In LLMs By Identifying Latent Knowledge Through Classifying Probes](../../ACL2025/llm_nlp/improving_preference_extraction_in_llms_by_identifying_latent_knowledge_through_.md)

</div>

<!-- RELATED:END -->
