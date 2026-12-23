---
title: >-
  [论文解读] InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents
description: >-
  [EMNLP 2026][LLM 其他][事实核查] 提出了首个面向依据文档的大模型细粒度与可解释事实核查框架 InFi-Check，通过受控合成管线构建 15.6k 训练集与 519 篇人工精筛基准 InFi-Check-FG，并训练出联合输出支持证据、6类细粒度错误标签、诊断理由与针对性修正的 InFi-Checker 模型，在细粒度平衡准确率上超越闭源 SOTA 大模型 27.65%。
tags:
  - "EMNLP 2026"
  - "LLM 其他"
  - "事实核查"
  - "大语言模型幻觉"
  - "细粒度错误分类"
  - "可解释性诊断"
  - "合成数据管线"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1136/)  
**代码**: [https://github.com/Phosphor-Bai/InFi-Check](https://github.com/Phosphor-Bai/InFi-Check)  
**领域**: LLM 其他  
**关键词**: 事实核查、大语言模型幻觉、细粒度错误分类、可解释性诊断、合成数据管线  
**网页版**: [https://papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/](https://papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/)  

## 一句话总结
提出了首个面向依据文档的大模型细粒度与可解释事实核查框架 InFi-Check，通过受控合成管线构建 15.6k 训练集与 519 篇人工精筛基准 InFi-Check-FG，并训练出联合输出支持证据、6类细粒度错误标签、诊断理由与针对性修正的 InFi-Checker 模型，在细粒度平衡准确率上超越闭源 SOTA 大模型 27.65%。

## 研究背景与动机
大语言模型（LLM）的迅猛发展彻底重塑了人机交互与知识生成范式，但其在生成过程中频繁出现的“幻觉”（Hallucination）现象严重损害了系统的可信度与高风险应用价值。为了缓解幻觉风险，学术界广泛采用基于可靠依据文档（Grounding Documents）的事实核查方案，例如基于蕴含推理（NLI）、问答一致性（QA-based）或原子事实切分（Atomic-fact）来核验生成文本的真实性。然而，现有绝大多数事实核查模型（如 MiniCheck、AlignScore、FactCG）均将该任务过度简化为二元分类（Binary Classification）任务，即仅粗暴地判定整个模型回复为“存在幻觉”或“事实正确”。

这种二元化建模方式带来了两大根深蒂固的核心缺陷。其一是严重缺乏可解释性（Lack of Interpretability）：现有核查器仅输出一个孤立的概率或二元标签，无法指出错误发生的具体句子、无法定位依据文档中的关键支撑证据，更无法解释“为什么错”以及“如何纠正”。在实际落地场景中，这种黑盒式判断极大限制了模型幻觉归因与针对性干预的能力。其二是缺乏细粒度错误辨析（Lack of Fine-Grained Fact Checking）：生成文本中的幻觉本质各异，既包含谓词倒错、实体捏造等命题内语义级错误，也包含代词指代漂移、因果逻辑倒置等跨句篇章级错误，以及引入外部未证实信息的篇外错误。将所有异质错误强行坍缩为单一“幻觉”标签，使系统无法实施分层防御与精准重写。

针对上述瓶颈，清华大学与 DeepLang AI 的研究团队提出构建端到端可解释且细粒度的事实核查体系。然而，依靠人工标注海量包含细粒度错误类型、精准证据对齐、推理链条与修复文本的数据成本极高且极易出现标注偏差。**核心 idea：设计一套基于链式思考（CoT）的可扩展受控数据合成管线，通过 9 种覆盖语义、篇章与篇外层面的扰动策略生成富含支持证据、6大细粒度错误类型、因果解释与直接修正的高质量核查数据，并据此训练具备句子级结构化诊断能力的专用核查模型 InFi-Checker。**

## 方法详解

### 整体框架
InFi-Check 框架涵盖一套严密的受控数据合成管线与端到端结构化核查模型 InFi-Checker。受控数据合成管线分为五个递进阶段：首先直接基于源文档生成严格接地的真实断言（Grounded Claim Generation），并抽取对应的句子级支持证据（Evidence Extraction）；随后引入基于框架语义学与篇章语言学的细粒度错误分类体系（Fine-Grained Error Typology），借助大模型通过链式思考执行受控扰动，生成包含特定类型错误的幻觉断言（Hallucinated Claim Construction）；最后将证据、错误标签、因果解释与修正结果统一格式化为可解释诊断输出（Output Synthesis）。基于该管线构建的 InFi-Check-TR（15,660 条样本）进行全参数监督微调，最终得到的 InFi-Checker 能够在推理阶段以句子级颗粒度逐句解析输入断言并输出完整的结构化诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入依据文档<br/>Source Document"] --> B["阶段1与2：依据断言生成与证据抽取<br/>Grounded Claim & Evidence Extraction"]
    B --> C["阶段3：细粒度错误分类体系与 CoT 设计<br/>Error Typology & Chain-of-Thought"]
    C --> D["阶段4：受控幻觉断言构建<br/>Controlled Hallucinated Claim"]
    D --> E["阶段5：句子级结构化诊断输出合成<br/>Interpretable Diagnostic Synthesis"]
    E --> F["端到端核查模型微调<br/>InFi-Checker SFT Training"]
    F --> G["句子级细粒度可解释核查结果<br/>Evidence + Label + Justification + Correction"]
```

### 关键设计

**1. 依据断言生成与证据抽取：消除预存摘要的真实性污染与证据脱节**
针对直接使用现有公开摘要数据集（如 TL;DR 或新闻抽取摘要）常出现内容超出原文支撑范围、证据对齐困难的痛点，该设计放弃外部摘要，直接以权威源文档（BBC 新闻与 DetNet 维基百科）为起点端到端生成断言。利用大语言模型（GPT-4o 与 DeepSeek-R1）在长度约束 $[100, \min(\text{doc\_len}/3 + 10, 200)]$ 词内生成高度凝练且严格依据原文的断言，随后通过句子级抽取模型逐句定位其在源文档中的精确支撑句集合。为保证事实接地的纯度，引入三模型多数投票机制（Support Determination）核验断言与证据的蕴含关系；一旦出现判定为不充分支撑的断言句子，立即交由最强模型执行迭代重写直至完全接地，从源头确保基准断言 100% 具备确凿证据支持。

**2. 细粒度错误分类体系与 CoT 受控生成：覆盖全语言学层级并消除标签混淆**
为突破以往事实核查仅区分有无错误的局限，研究团队基于 Fillmore 框架语义学和 Brown & Yule 篇章分析理论，将真实模型常见幻觉划分为三大维度、六大类别及 9 种受控构建策略：语义命题层包含谓词错误（PredE，通过关系替换与预测转事实引入）、实体错误（EntE，通过同类实体替换与短语过度压缩引入）和环境状语错误（CircE，通过时间、地点或数量等状语扰动引入）；篇章结构层包含共指错误（CorefE，通过跨代词替换与双句同位语错误合并引入）和篇章连接错误（LinkE，通过逻辑因果或时序关系逆转引入）；篇外信息层则包含外在错误（OutE，注入源文档完全未提及的合理细节）。在注入扰动时，强制大模型执行显式 CoT：先剖析原文语义元素，再执行特定策略变异，最后输出变更的因果逻辑解释。这种分步引导彻底避免了传统启发式规则替换导致的语法崩塌或标签不匹配，使错误类型标签完全可信。

**3. 句子级结构化诊断输出合成：实现证据、错误类型、因果解释与原位修正的一体化**
为了赋予核查系统完备的可解释性与下游可用性，该设计将核查目标形式化为多槽位结构化字典序列。每个断言句子均映射为一个包含 5 个关键字段的解析元组：待检断言句（`summary sentence`）、精准引用的文档支撑句列表（`related sentence(s)`）、接地布尔判定（`supported or not`）、因果诊断与原位修正（`reason`，涵盖错误发生位置 Location、机制说明 Explanation 与修正句 Correction）、以及 7 分类标签（`error type`，含 6 类错误及 `No Error`）。这种严苛的格式使模型必须学会跨句子对齐文档、识别偏离位置并完成语义还原，彻底杜绝了模型凭借浅层词汇共现“蒙对”分类标签的伪相关性问题。

### 损失函数 / 训练策略
InFi-Checker 选取 Llama-3.1-8B-Instruct 与 Qwen3-8B 作为骨干底座，基于高质量合成训练集 InFi-Check-TR（包含 1,263 篇文档生成的 15,660 条完整核查实例，涵盖各类错误分布与 3,489 条正确样本）进行全量监督微调（SFT）。训练采用自回归语言建模交叉熵损失函数：
$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|Y|} \log P_{\theta}(y_t \mid X, y_{<t})$$
其中输入 $X$ 为拼接的依据文档与待核查断言文本，目标序列 $Y$ 为格式严密的 JSON 列表结构的句子级诊断结果。优化器采用 Adam，批大小（Batch Size）设为 32，共训练 3 个 Epoch；学习率采用余弦退火策略（Cosine-decay），初始学习率为 $1\times 10^{-5}$，最终衰减至 $1\times 10^{-6}$，前 10% 步数进行线性预热（Warm-up）。对于 Qwen3-8B 模型，采用标准无思考生成模式（“no-think” setting），以统一结构化输出字段，避免推理内容溢出至自由文本区域。

## 实验关键数据

### 主实验
在严格人工质检构建的 InFi-Check-FG 基准（519 个实例，平均长度显著超过以往事实核查数据集）上，评估各主流基座模型、前沿闭源商业模型以及专用核查模型的平衡准确率（Balanced Accuracy, BAcc，7类指标等权平均）。结果显示，InFi-Checker 展现出压倒性优势，特别是解决了主流前沿模型在篇章级错误（CorefE 与 LinkE）上接近盲区的问题。

| 模型 | PredE | EntE | CircE | CorefE | LinkE | OutE | NoE | BAcc (平权) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (0-shot) | 18.82 | 9.52 | 31.03 | 3.13 | 0.00 | 0.00 | 61.11 | 17.66 |
| Qwen3-8B (1-shot) | 76.47 | 52.38 | 24.14 | 70.31 | 0.00 | 50.00 | 80.16 | 50.49 |
| Claude-3.7-Sonnet (0-shot) | 70.59 | 66.67 | 34.48 | 37.50 | 26.67 | 81.58 | 53.97 | 53.07 |
| DeepSeek-V3.2-NoThink (1-shot) | 75.29 | 71.43 | 55.17 | 15.62 | 13.33 | 89.47 | 94.05 | 59.19 |
| GPT-4o (1-shot) | 84.71 | 61.90 | 44.83 | 75.00 | 0.00 | 94.74 | 91.67 | 64.69 |
| GPT-4.1 (1-shot) | 85.88 | 76.19 | 41.38 | 56.25 | 3.33 | 68.42 | 80.95 | 58.91 |
| GPT-5 (0-shot) | 63.53 | 57.14 | 62.07 | 42.19 | 16.67 | 60.53 | 41.27 | 49.06 |
| o3 (1-shot) | 81.18 | 57.14 | 58.62 | 56.25 | 3.33 | 81.58 | 87.30 | 60.77 |
| **InFi-Checker-Llama (本文)** | **95.29** | 90.48 | 79.31 | 95.31 | 86.67 | **100.00** | 89.29 | 90.91 |
| **InFi-Checker-Qwen (本文)** | 93.51 | **91.67** | **87.50** | **100.00** | **88.89** | 96.77 | 88.01 | **92.34** |

在 6 个分布外（OOD）二元事实核查基准上的 Macro-F1（%）泛化性能测试：

| 模型类型 | 模型名称 | ClaimVerify | ExpertQA | Factcheck-Bench | REVEAL | MediaSum | MeetingBank | 平均 Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| 开源基线 | Llama-3.1-8B-Instruct | 63.6 | 49.8 | 69.8 | 78.2 | 50.8 | 62.3 | 62.4 |
| 开源基线 | Qwen3-8B | 66.1 | 55.6 | 78.4 | 83.2 | 77.7 | 74.2 | 72.5 |
| 前沿商业 | Claude-3.7-Sonnet | 83.7 | 74.4 | 86.9 | 88.0 | 85.4 | 84.0 | 83.7 |
| 前沿商业 | DeepSeek-V3.2-NoThink | 75.4 | 74.4 | 87.9 | 91.0 | 65.5 | 82.9 | 79.5 |
| 前沿商业 | GPT-4o | 78.3 | 68.3 | 86.0 | 86.9 | 71.5 | 76.9 | 78.0 |
| 前沿商业 | GPT-4.1 | 81.6 | 80.3 | 91.3 | 93.2 | 75.9 | 86.3 | 84.8 |
| 前沿商业 | GPT-5 | 87.7 | 75.9 | 90.4 | 93.7 | 80.2 | 87.6 | **85.9** |
| 前沿商业 | o3 | 83.3 | 79.6 | 86.9 | 92.2 | 82.9 | 83.8 | 84.8 |
| 专用二元模型 | AlignScore-large | 79.8 | 75.0 | 83.7 | 92.2 | 75.8 | 76.5 | 80.5 |
| 专用二元模型 | FactCG | 76.2 | 75.3 | 89.0 | 90.0 | 79.1 | 71.9 | 80.3 |
| 专用二元模型 | MiniCheck | 85.6 | 72.9 | 86.8 | 91.0 | 74.3 | 77.8 | 81.4 |
| **本文模型** | **InFi-Checker-Llama** | 75.9 | 78.3 | 83.7 | 87.7 | 73.5 | 65.8 | 77.5 |
| **本文模型** | **InFi-Checker-Qwen** | **89.6** | 75.7 | 88.0 | 90.0 | 80.4 | 78.5 | 83.7 |

### 消融实验
在 InFi-Check-FG 上针对 InFi-Checker-Llama 的核心输出构件进行逐项消融。其中 $J$ 代表输出解释诊断与修正（Justification + Correction），$E$ 代表定位支持证据句（Evidence），$S$ 代表逐句结构化分析机制（Sentence-by-sentence analysis）。同时评估严格准确率（Strict Accuracy, 要求错误类型与句子定位完全双重匹配）与句子对齐比率（SAR = 严格准确率 / 正常准确率）：

| 实验配置 / 变体 | 解释与修正 (J) | 证据句抽取 (E) | 逐句分析 (S) | BAcc (%) | 变动幅度 |
|---|:---:|:---:|:---:|:---:|:---:|
| **Full InFi-Checker (JES)** | **✓** | **✓** | **✓** | **90.91** | 基准 |
| w/o 解释与修正 (ES) | - | ✓ | ✓ | 75.02 | -15.89 |
| w/o 证据句抽取 (JS) | ✓ | - | ✓ | 69.85 | -21.06 |
| w/o 逐句分析机制 (JE) | ✓ | ✓ | - | 61.17 | -29.74 |
| 仅保留解释与修正 (J) | ✓ | - | - | 36.95 | -53.96 |
| 仅保留证据句抽取 (E) | - | ✓ | - | 53.76 | -37.15 |
| 仅保留逐句分析 (S) | - | - | ✓ | 30.02 | -60.89 |
| 原始基线预测 (Raw) | - | - | - | 20.59 | -70.32 |

单独针对 $J$ 构件解耦的补充消融（保留 $E$ 与 $S$）：
- 同时包含诊断理由与修正（Justification + Correction）：**90.91%**
- 仅包含诊断理由（Justification only）：**86.30%** (-4.61)
- 仅包含修正句（Correction only）：**83.17%** (-7.74)
- 均不包含解释与修正（No interpretable reasoning）：**75.02%** (-15.89)

### 关键发现
1. **篇章级错误是前沿大模型的严重盲区**：在基准对比中，即便是 GPT-4o、o3 或 GPT-5，在篇章连接错误（LinkE）上的准确率惨遭滑铁卢（GPT-4o 1-shot 命中率为 0.00%，o3 仅为 3.33%）。这证明现有 LLM 在单句语义理解尚可，但在跨句子时序与因果逻辑倒置的检测上存在严重感知缺陷。而 InFi-Checker 在 LinkE 上达到 86.67%~88.89%，展现出卓越的跨语义框架推理能力。
2. **细粒度监督具有向下兼容的泛化增益**：将 InFi-Checker 压缩至二元分类模式并在 6 个跨领域分布外（OOD）基准上测试，InFi-Checker-Qwen 取得了 83.7% 的平均 Macro-F1，不仅大幅超越其底座 Qwen3-8B（72.5%），且碾压了 MiniCheck（81.4%）和 AlignScore（80.5%）等专为二元分类设计的核查器，甚至逼近 GPT-4.1 与 Claude-3.7-Sonnet。证明学习辨析细粒度错误本质能够显著提高模型对幻觉特征的泛化敏锐度。
3. **逐句定位与证据绑定是核查可信度的基石**：消融实验清晰表明，去除逐句分析机制（$S$）导致准确率骤降 29.74%，去除证据抽取（$E$）导致准确率下降 21.06%。在严格准确率与 SAR 指标中，InFi-Checker 取得了高达 94.02%~94.92% 的对齐率，并通过独立外部 LLM Judge 验证发现其证据抽取错误率仅 ~4.8%，修正错误率仅 ~1.0%，确保了模型不是依靠黑盒猜测而是基于逻辑证据作出裁决。

## 亮点与洞察
- **受控逆向合成破解细粒度标注难题**：传统数据构造多基于启发式规则或无约束重写，极易引入标注噪音。InFi-Check 先确立严格接地的真实断言，再结合框架语义学定义反向注入特定错误并生成 CoT 证据链，实现了 95% 的人工验证一致率。
- **“细粒度强反哺二元核查”的认知刷新**：常识认为专精细分类模型会牺牲粗粒度检测的鲁棒性。实验证明，强迫模型在训练期学习语义、篇章与篇外层面的具体失效机理，反过来大幅强化了其在复杂对话和开放问答中识别广义幻觉的灵敏度。
- **极致的成本与延迟效益**：在 InFi-Check-FG 完整评测中，InFi-Checker-Llama 与 Qwen 的推理成本仅需 $3.9 与 $4.4，单样本耗时约 34~38 秒；相比之下，调用 o3 API 需 $12.4，GPT-5 需 $23.9，耗时约 50 秒。InFi-Checker 成功将前沿推理级核查能力蒸馏封装至 8B 级开源模型中。

## 局限与展望
- **单句多重混合错误的退化处理**：当前框架假设每个断言句子由一种主要错误类型主导。在真实长文本生成中，同一个句子可能交织了实体替换与时间状语错误，目前系统需依赖多轮迭代修正逐步剥离次级错误，未来可探索多标签联合预测范式。
- **复杂情境下的过度压缩与断言误报**：错误分析表明，InFi-Checker 对信息浓缩极为敏感。在少数案例中，源文档包含详尽展品列表，而断言采用了合理的上位概念概括，模型有时会误判为实体或共指错误（False Positive），未来需进一步解耦合法信息抽象与事实失真。
- **上下文长度导致的解析截断限制**：受限于 4096 token 的训练与评测窗口限制，模型约有 2.5%~3.3% 的样本因输出截断而无法完成合法 JSON 解析，未来在部署中可直接拓展长上下文窗口以完全消除该工程瑕疵。

## 相关工作与启发
- **vs MiniCheck (Tang et al., 2024a)**: MiniCheck 聚焦于利用轻量模型进行极快的高吞吐二元一致性核查，但其输出仅为一个实数概率，无法指出错误位置和原因。InFi-Check 不仅在二元指标上超越 MiniCheck（83.7% vs 81.4%），更首次提供了句子级证据对齐、6类细粒度归因与原位修正。
- **vs FRANK Benchmark (Pagnoni et al., 2021)**: FRANK 提出了广受认可的细粒度幻觉分类体系，但受制于高昂的人工标注成本，规模极小且仅限于摘要任务。InFi-Check 借鉴并扩充了该语言学体系，首次实现了该体系下的自动化工业级受控合成，构建出万级规模的训练集与跨域基准。
- **vs ClearCheck (Seo et al., 2025) & FactCG (Lei et al., 2025)**: ClearCheck 探索了核查前的多任务推理，FactCG 借助知识图谱增强多跳事实合成，但二者最终均停留在判定“是否为事实”。InFi-Checker 证明了端到端输出结构化诊断字典（证据+标签+解释+修改）是激活小模型深度推理与泛化能力的最优路径。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐（首次将依据文档的大模型事实核查从二元黑盒分类推进到多维受控细粒度可解释诊断，理论体系完备）
- 实验充分度: ⭐⭐⭐⭐⭐（不仅构建了 519 篇精选基准与 OOD 跨 6 大任务评测，还进行了严密的 SAR 证据对齐分析与合成器分布隔离验证）
- 写作质量: ⭐⭐⭐⭐⭐（问题驱动明确，方法形式化严密，图表对比详实且附录提供了极端丰富的案例与复现细节）
- 价值: ⭐⭐⭐⭐⭐（为大模型生成评测、对齐数据清洗以及高可靠 RAG 事实审计提供了即插即用且低成本的高精度工具）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] Advancing Fact-Checking for Large Language Models via Argumentative Reasoning](advancing_fact_checking_for_large_language_models_via_argumentative_reasoni.md)
- [\[ICLR 2026\] Fine-Grained Activation Steering: Steering Less, Achieving More](../../ICLR2026/llm_nlp/fine-grained_activation_steering_steering_less_achieving_more.md)
- [\[ACL 2025\] ChartLens: Fine-Grained Visual Attribution in Charts](../../ACL2025/llm_nlp/chartlens_fine-grained_visual_attribution_in_charts.md)
- [\[ICLR 2026\] Parameters vs. Context: Fine-Grained Control of Knowledge Reliance in Language Models](../../ICLR2026/llm_nlp/parameters_vs_context_fine-grained_control_of_knowledge_reliance_in_language_mod.md)

</div>

<!-- RELATED:END -->
