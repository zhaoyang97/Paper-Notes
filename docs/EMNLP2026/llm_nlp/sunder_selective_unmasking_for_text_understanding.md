---
title: >-
  [论文解读] SUNDER: Selective Unmasking for Text Understanding
description: >-
  [EMNLP 2026][LLM 其他][文本理解] 针对 Decoder-only 架构在命名实体识别、观点抽取等语义理解任务中因自回归单向注意力而缺失后向上下文的问题，本文提出 SUNDER，仅在输入正文边界内选择性移除因果掩码实现局部双向注意力，在保持自回归生成优势的同时带来高达 17.3 个百分点的 F1 提升。
tags:
  - "EMNLP 2026"
  - "LLM 其他"
  - "文本理解"
  - "因果掩码"
  - "选择性解掩"
  - "命名实体识别"
  - "双向注意力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SUNDER: Selective Unmasking for Text Understanding

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.825/)  
**代码**: [https://github.com/alphaeusdm/SUNDER.git](https://github.com/alphaeusdm/SUNDER.git)  
**领域**: LLM 其他  
**关键词**: 文本理解, 因果掩码, 选择性解掩, 命名实体识别, 双向注意力  
**网页版**: [https://papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/](https://papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/)  

## 一句话总结
针对 Decoder-only 架构在命名实体识别、观点抽取等语义理解任务中因自回归单向注意力而缺失后向上下文的问题，本文提出 SUNDER，仅在输入正文边界内选择性移除因果掩码实现局部双向注意力，在保持自回归生成优势的同时带来高达 17.3 个百分点的 F1 提升。

## 研究背景与动机
基于自回归因果语言模型（Causal LM）构建的纯解码器（Decoder-only）大模型在开放式生成、对话和泛化推理任务中取得了巨大的成功。然而，当把这些模型应用于诸如命名实体识别（NER）、观点抽取（ABSA）以及定义抽取（DEF）等细粒度标记跨度识别（Token Span Identification）任务时，其表现往往显著落后于 BERT、RoBERTa 等体量小得多的纯编码器（Encoder-only）模型。跨度识别对语义依赖极为敏感，某个 token 或片段的类别属性不仅取决于前文，往往更强烈地依赖其后向乃至整个句子的全局上下文信息。

为了打破这种单向因果注意力的桎梏，现有方法通常采取激进的架构改造，例如完全或跨特定层移除注意力因果掩码，并接入分类头针对 token 分类目标进行微调。然而，这类做法彻底改变了预训练阶段的因果建模目标，实质上破坏了自回归生成的内在连续性，极易造成预训练与微调目标的严重失配；在少样本或生成式 Prompt 评估下，完全解掩的解码器甚至会退化为语无伦次的乱码生成器。另一类方法则尝试在 Prompt 中重复输入文本以变相“引入未来信息”，但这不仅成倍拉长推理序列，计算冗余亦十分严重。

本文的切入视角非常精准：既然指令遵循与生成输出需要维持自回归因果性，而理解障碍仅来源于待分析文本自身的上下文截断，那么完全没有必要对整条 Prompt 做全局解掩。**核心 idea：引入 `<start>` 与 `<end>` 显式界定待分析输入，仅在输入正文区间内选择性移除因果掩码（UCM），实现局域双向交互的同时完整保留指令与生成输出的自回归因果链条。**

## 方法详解

### 整体框架
SUNDER（Selective Unmasking for Text Understanding）的核心思想是在保持标准自回归 Transformer 结构与生成目标不变的前提下，通过修改自注意力机制中的因果掩码矩阵（Causal Mask），允许输入文本内部的 token 进行双向全向交互，而 Prompt 的系统指令部分以及后续的响应生成部分依然严格遵循自回归的单向注意力约束。

其整体工作流包含三个阶段：首先在构建 Prompt 时将待识别或分析的输入文本用特制界定符 `<start>` 和 `<end>` 包裹；接着在多头自注意力计算过程中，动态构建选择性非掩码矩阵 $UCM$，在注意力得分计算中将输入区间的右上三角阻断值从 $-\infty$ 替换为 $0$；最后保持标准因果语言建模损失进行指令微调或推理生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务 Prompt 构造<br/>指令引导 + 格式定义"] --> B["输入文本界定<br/>注入特殊定界符 &lt;start&gt; 与 &lt;end&gt;"]
    B --> C["注意力掩码重构<br/>仅将输入区间内上三角从 -∞ 赋 0"]
    C --> D["自注意力计算与层间表征演化<br/>局部双向交互 + 自回归指令与输出生成"]
    D --> E["精确跨度抽取结果<br/>NER / ABSA / DEF 等结构化输出"]
```

### 关键设计

**1. 输入定界符注入：精准标识局部双向注意力的语义作用域**

为了使模型明确感知哪些 token 应当开放后向上下文访问，SUNDER 在任务输入前引入 `<start>` 和 `<end>` 两个特殊的边界标记。以往全局解掩方案往往对包括任务说明、few-shot 演示和格式规范在内的整段 Prompt 全面放开掩码，导致模型注意力过早分散到结构化指令与格式模板上，稀释了对输入语义本身的聚焦。

在实现细节上，为了避免随机初始化新的 embedding 破坏预训练特征空间，作者将 `<start>` 和 `<end>` 的词嵌入向量分别直接复用并初始化为模型的 `<bos>`（Begin of Sequence）和 `<eos>`（End of Sequence）嵌入。这一初始化保证了嵌入在向量空间中具备良好的几何分布，避免在初始微调步数内引入额外的优化扰动。

**2. 选择性非掩码矩阵构建：融合局部双向与全局自回归的注意力约束**

传统 Transformer 解码器的自注意力掩码矩阵 $CM \in \mathbb{R}^{N \times N}$ 为下三角阵：若查询位置 $i$ 大于等于键位置 $j$ 则为 $0$，否则为 $-\infty$。在经过 $Q K^T / \sqrt{d_k}$ 缩放点积后加上 $CM$ 并通过 Softmax，即可屏蔽所有 $j > i$ 的未来 token。SUNDER 重新定义了无掩码因果矩阵（Unmasked Causal Mask, $UCM$）：

$$UCM_{i,j} = \begin{cases} 0, & \text{if } (j \le i) \text{ or } (i \ge \text{inds} \text{ and } j \le \text{inde}) \\ -\infty, & \text{otherwise} \end{cases}$$

其中 $\text{inds}$ 为输入文本中 `<start>` 标记的索引位置，$\text{inde}$ 为 `<end>` 标记的索引位置。基于该掩码的注意力计算为：

$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + UCM\right) V$$

这一设计使得位于 $[\text{inds}, \text{inde}]$ 之间的所有 token 在各层自注意力中互相均可计算非零注意力分布，完全获得前向与后向的双向表征能力；而指令 token 无法看到后续输入，输入 token 亦无法提前越权看到未来的生成响应，生成 token 依然严格按时间步自回归生成。

**3. 中间层语义聚合与深层表征分化：维持因果生成先验下的语义富化机制**

传统将全部层因果掩码完全撤除（UM-All）的做法极易破坏预训练权重中编码的自回归生成动力学。而作者对微调后模型的注意力权重可视化和层间 CKA（Centered Kernel Alignment）相似度分析表明，SUNDER 的表征演化呈现精细的分工：在浅层（第 0~7 层），模型与标准 Vanilla 指令微调模型构建高度一致的底层通用表征；进入中深层（第 8~16 层），由于局部双向注意力的引入，以复合实体（如 “New York City”）为代表的跨度展现出鲜明的后向依赖聚焦，自注意力模式呈现特有的双向三角模式；到了最终高层（第 24~32 层），富集了全局双向信息的隐状态产生分化，直接输出到生成头上，使模型在生成结构化预测时具有充分的上下文置信度。

### 损失函数 / 训练策略
SUNDER 全程遵循标准的因果语言模型交叉熵损失（Next-token Prediction），无需引入任何 token 分类分类头（Token Classification Head）或 CRF 序列标注层。在训练时，仅针对响应部分（Response）计算损失：

$$\mathcal{L} = -\sum_{t \in \text{Response}} \log P(x_t \mid x_{<t})$$

实验基于 LoRA（秩 $r=16$，$\alpha=32$，dropout $0.1$）在 2 张 A100 80GB GPU 上运行 1000 步，采用 AdamW 优化器、学习率 $1\times 10^{-4}$、余弦衰减退火调度器，有效 batch size 为 16（单卡 batch size 2，梯度累积 8 步），序列截断长度 512。

## 实验关键数据

### 主实验
在英文三大核心跨度识别任务的四个基准数据集（CoNLL 2003 NER、WikiNEuRal NER、DeftEval DEF、SemEval-2014 ABSA）上，SUNDER 与编码器基线（RoBERTa）、编码器-解码器基线（Flan-T5）以及四种主流 LLM 改解掩架构（UM-All 全解掩、UM-LG 跨层解掩分别配合指令微调与 token 分类）进行了全面对比。评估指标采用严格精确匹配的 Micro F1。

| 模型与方法 | CoNLL (NER) | Wiki (NER) | DEF (定义抽取) | ABSA (观点抽取) |
|---|---|---|---|---|
| RoBERTa (Encoder) | 0.865 | 0.862 | 0.654 | 0.868 |
| Flan-T5 (Encoder-Decoder) | 0.897 | 0.818 | 0.595 | 0.791 |
| Llama-8B (UM-All-IT) | 0.000 | 0.000 | 0.212 | 0.208 |
| Llama-8B (UM-LG-TC) | 0.871 | 0.817 | 0.478 | 0.826 |
| Llama-8B (Vanilla-TC) | 0.653 | 0.744 | 0.452 | 0.732 |
| Llama-8B (Vanilla IT) | 0.875 | 0.839 | 0.684 | 0.690 |
| **Llama-8B (SUNDER)** | **0.899** | **0.881** | **0.708** | **0.863** |
| Mistral-7B (Vanilla IT) | 0.888 | 0.801 | 0.699 | 0.740 |
| **Mistral-7B (SUNDER)** | **0.898** | **0.866** | 0.699 | **0.825** |
| Qwen3-8B (Vanilla IT) | 0.875 | 0.797 | 0.682 | 0.700 |
| **Qwen3-8B (SUNDER)** | **0.888** | **0.872** | **0.690** | **0.778** |

### 消融与泛化实验

#### 1. In-Context Learning（上下文学习评测，Llama-8B-Instruct，Micro F1）

| 评测范式 | CoNLL (NER) | Wiki (NER) | DEF (定义抽取) | ABSA (观点抽取) |
|---|---|---|---|---|
| 0-shot Vanilla | **0.508** | 0.193 | 0.119 | **0.566** |
| 0-shot SUNDER | 0.492 | **0.195** | **0.124** | 0.561 |
| 3-shot Vanilla | 0.661 | **0.601** | 0.427 | 0.641 |
| 3-shot SUNDER | **0.680** | 0.565 | **0.436** | **0.651** |
| 5-shot Vanilla | **0.699** | 0.632 | 0.437 | 0.663 |
| 5-shot SUNDER | 0.679 | **0.633** | **0.457** | **0.674** |
| 10-shot Vanilla | **0.710** | 0.662 | 0.494 | 0.658 |
| 10-shot SUNDER | 0.692 | **0.680** | **0.500** | **0.691** |

#### 2. 多语言与跨任务泛化（多语言 NER 与 SQuAD 问答，Micro F1）

| 任务 / 语言 | 基准模型 | Vanilla 基线 | SUNDER | 性能提升 ($\Delta$) |
|---|---|---|---|---|
| 多语言 NER (ES 西班牙语) | Llama-8B | 0.931 | **0.953** | +0.022 |
| 多语言 NER (DE 德语) | Qwen3-8B | 0.928 | **0.942** | +0.014 |
| 多语言 NER (FR 法语) | Llama-8B | 0.925 | **0.952** | +0.027 |
| 多语言 NER (IT 意大利语) | Qwen3-8B | 0.897 | **0.930** | +0.033 |
| 多语言 NER (HI 印地语) | Qwen3-8B | 0.627 | **0.787** | **+0.160** |
| 多语言 NER (SI 僧伽罗语) | Llama-8B | 0.625 | **0.666** | +0.041 |
| SQuAD 单跳阅读问答 | Llama-8B | 0.743 | **0.824** | +0.081 |
| SQuAD 单跳阅读问答 | Mistral-7B | 0.758 | **0.818** | +0.060 |
| SQuAD 单跳阅读问答 | Qwen3-8B | 0.685 | **0.822** | **+0.137** |

### 关键发现
- 全局解掩导致生成崩溃：基线中的 UM-All-IT（在所有层移除因果掩码后指令微调）在 Llama-8B 和 Qwen3-8B 上几乎完全崩溃（CoNLL 与 Wiki 的 F1 得分跌至 0.000），因为模型失去了自回归生成的连贯性。SUNDER 证明了因果掩码的保留对指令理解和自回归生成是绝对必要的。
- 上下文依赖型标签增益最高：逐标签分析表明，在 CoNLL 中依赖全局句意消歧的 Miscellaneous 实体提升最大；在 DEF 任务中高度依赖全局前因后果的“Referential-term”（指称项）标签 F1 暴涨 30 个点；在 ABSA 中隐式、长距离的 Opinion（情感观点）抽取提升达 11 个点。
- 规模与语言通用性优异：在 Llama-3.1-70B 大尺寸模型上，SUNDER 同样稳健超越 Vanilla 70B 指令微调；在印地语（Hindi）和僧伽罗语（Sinhala）等中低资源语言以及 SQuAD 问答任务上，SUNDER 展现出最高 16 个点的突破性跃升。

## 亮点与洞察
- 巧妙的掩码局部解耦机制：无需改变 Decoder-only 的预训练自回归目标，也不用引入繁冗的外部抽取头或 CRF，仅通过对注意力因果掩码矩阵做简单区间切片索引（修改特定行列区间内的 $-\infty$ 为 0），就兼顾了双向编码的感受野与自回归解码的生成力。
- 极佳的工程兼容性与即插即用特性：通过使用 `<bos>` 和 `<eos>` 权重无缝初始化 `<start>` 与 `<end>` 嵌入，避免了词表扩充带来的重训练冷启动开销，使得任意现存主流开源 LLM（Llama、Mistral、Qwen）均可在低成本 LoRA 下直接赋能双向理解。
- 为通用语言模型设计提供了新视角：传统的“Encoder 用于理解，Decoder 用于生成”壁垒并非架构层面的硬约束，单向掩码才是造成理解短板的罪魁祸首；将局部双向能力模块化注入解码器是低成本消除该壁垒的通用路径。

## 局限与展望
- 推理与训练计算开销略微增加：作者在附录指出，每 100 步训练耗时从 Vanilla 的约 3 分钟上升至 SUNDER 的约 5.5 分钟；单样本推理延迟从 1.2 秒增至 1.6 秒。
- 零样本与少样本（ICL）表现仍未完全激发：在未经过任何微调的纯 ICL 设定下，由于预训练模型参数从未在推理时见过非因果注意力模式，直接强行注入双向掩码会导致分布偏移（甚至将部分实体切分为子跨度），提升幅度不如显式指令微调稳健；未来工作需要探索包含部分解掩的自回归预训练或退火策略。
- 专有闭源模型不可用：由于该方法依赖对注意力掩码矩阵的底层介入，在无法获取注意力权重矩阵的黑盒 API（如 GPT-4 等）上无法部署。

## 相关工作与启发
- **vs UM-All / UM-LG (Li et al., 2023; Dukić & Šnajder, 2024)**: 以往方法试图在全部层或部分层完全放开双向注意力，并将模型强行改造为 Token Classification 判别头，丧失了 LLM 的自回归生成通用性；SUNDER 维持生成目标不变，仅对正文区间解掩，彻底规避了生成坍缩。
- **vs LLM2Vec / Repetition (BehnamGhader et al., 2024; Springer et al., 2025)**: LLM2Vec 将 LLM 彻底转换为语义嵌入编码器，不可用于流式输出；Prompt 重复方法依靠两遍输入变相注入后文，计算与显存开销翻倍。SUNDER 是原生的结构性单趟处理方案。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 构思精巧直击要害，将局域双向解掩与全局因果自回归优雅融合。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大跨度抽取任务、多语言场景、SQuAD QA、模型规模扩展（最高至 70B）以及深入的 CKA 表征相似度和注意力热力图可视化。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述清晰，数学符号表述精炼，消融实验与局限性剖析客观全面。
- 价值: ⭐⭐⭐⭐⭐ 为解决 Decoder-only 架构在序列标注与信息抽取短板提供了一个优雅、开源且实用的解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Commonsense Knowledge with Negation: A Resource to Enhance Negation Understanding](../../ACL2026/llm_nlp/commonsense_knowledge_with_negation_a_resource_to_enhance_negation_understanding.md)
- [\[NeurIPS 2025\] Generalization Error Analysis for Selective State-Space Models Through the Lens of Attention](../../NeurIPS2025/llm_nlp/generalization_error_analysis_for_selective_state-space_models_through_the_lens_.md)

</div>

<!-- RELATED:END -->
