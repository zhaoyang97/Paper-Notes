---
title: >-
  [论文解读] When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models
description: >-
  [ICLR 2027][图学习][图语言模型] 本文对代表性图语言模型（LLaGA 与 TEA-GLM）开展系统性机制审计，发现图汇聚 token（graph sink tokens）虽在特定隐藏维度上呈现稀疏极端激活并偏向序列前端，却既不主导查询注意力、也非下游预测的语义或结构载体，揭示了激活显著性与图语义效用之间的严重解耦。
tags:
  - "ICLR 2027"
  - "图学习"
  - "图语言模型"
  - "注意力汇聚"
  - "机制可解释性"
  - "激活离群值"
  - "Logit Lens"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models

**会议**: ICLR 2027  
**arXiv**: [2606.03712](https://arxiv.org/abs/2606.03712)  
**OpenReview**: [https://openreview.net/forum?id=iT6uf1KolE](https://openreview.net/forum?id=iT6uf1KolE)  
**领域**: 图学习  
**关键词**: 图语言模型, 注意力汇聚, 机制可解释性, 激活离群值, Logit Lens  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/](https://papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/)  

## 一句话总结
本文对代表性图语言模型（LLaGA 与 TEA-GLM）开展系统性机制审计，发现图汇聚 token（graph sink tokens）虽在特定隐藏维度上呈现稀疏极端激活并偏向序列前端，却既不主导查询注意力、也非下游预测的语义或结构载体，揭示了激活显著性与图语义效用之间的严重解耦。

## 研究背景与动机
图语言模型（Graph Language Models, GLMs）通过将图拓扑与节点特征转化为离散或软性的「图 token」，使大语言模型（LLM）能够联合处理结构化图输入与文本指令，在节点分类和链接预测等任务上取得了亮眼的经验表现。然而，这类架构背后隐含着一个未经检验的表示假设：非欧几里得图拓扑在被展平为序列化的 token 流后，能够被 Transformer 忠实地解析，而不触发已知的序列架构病态。

这一假设与 Transformer 的内在动力学存在直接张力。文本与视觉多模态领域的机制可解释性研究表明，Transformer 在处理序列数据时往往会自发产生「注意力汇聚（attention sinks）」——少数 token 累积极端隐藏激活或不成比例的注意力权重，目的并非承载语义，而是稳定内部计算。对于 GLM 而言，图 token 本被寄望于传递关键拓扑信息，却同样暴露在这种劫持机制之下。此前虽有工作观察到图输入中的类 sink 注意力模式，但一个更核心的问题仍悬而未决：当某个图 token 在 LLM 内部变得极其「响亮」时，模型究竟是在利用它进行拓扑推理，还是仅仅借用图 token 构造了非语义的架构伪影？

本文选择从激活力学切入，对两类主流 GLM 范式——节点对齐式（LLaGA）与编码器投影式（TEA-GLM）——进行从观测到因果干预再到表示解码的全链路审计。**核心 idea：将图汇聚 token 严格定义为特定隐藏维度上的激活离群值，结合注意力剖析、剪枝/交换/重排因果干预与 Logit Lens 解码，证明当前 GLM 中图 token 的激活显著性与图结构语义效用存在根本性解耦。**

## 方法详解

### 整体框架
本文构建了一套面向图语言模型的四阶段机制审计流程，针对固定长度图 token 序列的 LLaGA（节点分类 $K=111$，链接预测 $K=222$）与 TEA-GLM（两任务均固定 $K=5$）展开分析（附录另在 InstructGLM 上做了原型验证）。流程以混合「文本指令 + 图 token」提示词的前向推理为起点，首先依据隐藏状态在特定维度的极端幅值定位图汇聚 token，随后在预填充（pre-fill）阶段与跨层维度上检验其是否主导查询注意力，接着通过剪枝、交换与重排等因果干预以及剪枝后再检测评估其对下游预测的真实贡献，最后借助 Logit Lens 将隐藏状态投射回词表空间以揭示其编码的语义层次。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["混合输入序列<br/>文本指令 + 图 Token"] --> B["基于激活离群值的<br/>Sink 检测"]
    B --> C["查询到图注意力审计<br/>跨查询偏移与跨层热图"]
    C --> D["因果图 Token 干预<br/>剪枝 / 交换 / 重排与再检测"]
    D --> E["Logit Lens 语义解码<br/>逐层词表投影"]
    E --> F["机制诊断<br/>激活显著性与图语义效用解耦"]
```

### 关键设计

**1. 基于激活离群值的 Sink 检测：摆脱对注意力的先验绑定，直接从隐藏维度定位图汇聚 token**

传统研究往往以高注意力权重定义 sink token，但在图模态下高激活与高注意力未必重合。本文沿用视觉与语言大模型中的 massive activation 视角，在混合序列中记图 token 索引集合为 $\mathcal{I}_g$，第 $l$ 层位置 $j$ 的隐藏状态为 $\mathbf{x}^l_j \in \mathbb{R}^d$，将超过阈值 $\tau$ 的图 token 判定为该层的图汇聚 token：

$$\widehat{\mathcal{I}}^l_g = \left\{ j \in \mathcal{I}_g \;\middle|\; \phi(\mathbf{x}^{l-1}_j) \ge \tau \right\}, \quad \phi(\mathbf{x}^{l-1}_j) = \max_{\bar{d} \in \mathcal{D}_{\mathrm{sink}}} \left| \mathrm{RMSNorm}(\mathbf{x}^{l-1}_j)_{\bar{d}} \right|$$

其中 $\mathcal{D}_{\mathrm{sink}}$ 为显著激活维度集合，主实验统一取 $\tau = 15.0$（附录 InstructGLM 取 $\tau = 10$）。这种定义使研究者得以区分两类来源的 sink 维度：实验发现除了继承自 LLaMA2-7B 的已知维度（如 2533，出现在 LLaGA 节点分类中），维度 1512 在 LLaGA 与 TEA-GLM 两套截然不同的架构、三个数据集和两个任务上反复成为主导 sink 维度，表明图信息映射到 LLM 空间本身会诱导出新的激活离群通道。同时，由于两个模型都使用固定长度图 token，该方法能精确统计 sink 的位置分布，直接暴露出强烈的早期位置偏置（TEA-GLM 集中于索引 0 和 1；LLaGA 的 Top-2 sink 在全部设置下均为 `[PAD]` token，而索引 0 的中心节点从未成为 sink）。

**2. 查询到图注意力审计：检验内部激活显著性是否转化为信息路由主导权**

为了验证这些在激活空间中极其「响亮」的图 token 是否真的垄断了信息流，本文在 pre-fill 阶段计算查询 token 对每个图 token 位置的注意力权重，并对多头与测试样本取平均（LLaGA 每数据集 500 样本，TEA-GLM 每数据集 300 样本），同时绘制「查询偏移 × 图索引」与「Transformer 层 × 图索引」两类注意力图谱。

这套双视角审计打破了「高激活即注意力汇聚」的直觉。在 TEA-GLM 中，sink 集中于前两个槽位（索引 0、1），但查询注意力反而在后段图 token（索引 2–4）上更强，尤其在中低层尤为明显；在 LLaGA 中，尽管注意力图呈现跨越查询偏移和网络层数的细窄竖带，但这些竖带同时落在 sink 与非 sink 区域，且并非针对查询内容自适应分配，加之最强 sink 为 `[PAD]`，说明激活显著性并不能推出注意力主导权。

**3. 因果图 Token 干预：通过对照实验与剪枝后动力学剥离结构效用**

观测性分析无法回答「这些 token 到底有没有参与预测」，因此本文固定每个测试样本上检测出的 sink 位置，设计了三类核心因果干预加一项位置破坏测试：Top-2 Sink 剪枝（移除激活幅值最大的 2 个 sink token）、Non-sink 随机剪枝（随机移除 2 个非 sink 图 token 作为序列缩短对照组，15 个随机种子平均）、Swap 交换（将 2 个 sink 位置与 2 个随机非 sink 位置互换，5 个随机种子平均），以及面向 LLaGA 的重排测试（将 Top-2 或全部 sink 移至图 token 序列最前端以破坏 ND 模板的固定拓扑位序）。

此外，为了进一步查明 sink 行为的成因与稳定性，本文配套了两个诊断实验：一是统计 LLaGA 中非填充图 token 占比与 Top-2 sink 所获平均注意力的相关性，发现图内容越稀疏（`[PAD]` 越多），模型越倾向把注意力倾倒在 `[PAD]` sink 上；二是在剪除全部已检测 sink token 后重新执行 sink 检测，揭示出两类架构截然不同的动力学——LLaGA 会在更广泛的图位置上重新生成新的 sink token，而 TEA-GLM 整体激活幅值下降，剩余 token 基本不再满足 sink 判据，进一步坐实其局部激活伪影的属性。

**4. Logit Lens 语义解码：透视图 token 隐藏状态承载的词表级信息**

为了从内部表示层面确认图汇聚 token 究竟编码了什么，本文对结构紧凑（$K=5$）且槽位跨样本对齐的 TEA-GLM 实施了 Logit Lens 分析：筛选 sink 出现在 $g_0, g_1$ 的测试样本，将每一层每个图 token 的隐藏状态直接通过 LM head 投射到词表空间，统计各位置最高频的 Top-1 解码词及其跨样本平均概率。

结果显示，大多数层与位置解码出的只是零散子词、标点或通用词，且平均概率普遍偏低；唯一跨三个数据集高度一致的现象是，从约第 20 层起，sink 位置 $g_0, g_1$ 频繁解码为通用领域词 `paper`。由于 TEA-GLM 是在 Arxiv 上预训练并零样本迁移到 Cora 与 PubMed 的，这表明早期的图汇聚槽位主要残留了宽泛的引文领域先验，而非面向具体数据集的类别判别特征或拓扑结构语义。

### 损失函数 / 训练策略
本文不提出新的训练损失，所有分析均在确定性贪婪解码（`do_sample=False`, `temperature=0.0`, `num_beams=1`, `max_new_tokens=1024`, 随机种子 42）与开启 KV cache 的统一推理设置下于两张 NVIDIA A100 GPU 上完成。LLaGA 直接采用公开的 `vicuna-7b-v1.5-16k` 权重配合 SimTeG 4096 维节点嵌入和 ND 模板（每跳采样 10 个邻居，最大 2 跳）；TEA-GLM 在冻结的 `vicuna-7b-v1.5` 上，基于预训练两层 GraphSAGE（隐藏维 2048，输出维 4096）与跨模态线性投影器在 ogbn-Arxiv 上训练 50 个 epoch（AdamW，学习率 $1\times 10^{-4}$，余弦退火，warmup 0.03，每卡 batch size 8，梯度累积 2 步，$K=5$），随后零样本迁移至 Cora 与 PubMed 评估。

## 实验关键数据

### 主实验
下表汇总了节点分类任务（表 1）在三类图 token 干预下的准确率表现，括号或 $\pm$ 为多种子标准差（Non-sink 15 种子，Swap 5 种子）：

| 模型 | 干预配置 | Arxiv | Cora | PubMed |
|------|----------|-------|------|--------|
| LLaGA | Baseline | 77.00 | 88.40 | 94.60 |
| LLaGA | Top-2 Sink 剪枝 | 77.00 | 88.00 | 95.00 |
| LLaGA | Non-sink 剪枝（对照） | 74.36±1.44 | 80.48±2.47 | 89.16±4.58 |
| LLaGA | Swap 交换 | 76.64±0.27 | 87.74±0.39 | 94.12±0.27 |
| TEA-GLM | Baseline | 56.67 | 13.33 | 83.67 |
| TEA-GLM | Top-2 Sink 剪枝 | 56.67 | 13.00 | 83.67 |
| TEA-GLM | Non-sink 剪枝（对照） | 44.40±1.13 | 12.80±1.72 | 83.40±1.09 |
| TEA-GLM | Swap 交换 | 56.40±0.43 | 12.87±0.18 | 83.27±0.43 |

### 消融实验
下表汇总了附录中链接预测干预（表 2）及 LLaGA 重排干预（表 3）的补充对照结果，进一步验证不同任务与强位置扰动下的稳定性：

| 任务与模型 | 干预配置 | Arxiv | Cora | PubMed | 说明 |
|------------|----------|-------|------|--------|------|
| 链接预测 · LLaGA | Baseline | 91.40 | 83.60 | 87.00 | 原始性能 |
| 链接预测 · LLaGA | Top-2 Sink 剪枝 | 90.80 | 83.60 | 87.60 | 与基线几乎持平甚至略升 |
| 链接预测 · LLaGA | Non-sink 剪枝 | 90.76±0.39 | 82.04±0.39 | 87.08±0.37 | Cora 掉点大于剪 sink |
| 链接预测 · TEA-GLM | Baseline | 57.33 | 63.67 | 62.33 | 原始性能 |
| 链接预测 · TEA-GLM | Top-2 Sink 剪枝 | 52.67 | 60.33 | 60.67 | 虽有下降但幅度有限 |
| 链接预测 · TEA-GLM | Non-sink 剪枝 | 54.04±3.22 | 59.20±2.35 | 61.42±2.62 | Cora 掉点大于剪 sink |
| 节点分类 · LLaGA | Top-2 / All Sink 前置 | 77.00 / 76.40 | 87.60 / 88.20 | 95.00 / 94.60 | 破坏位序后仍几乎无损 |
| 链接预测 · LLaGA | Top-2 / All Sink 前置 | 91.60 / 89.80 | 82.80 / 82.00 | 87.40 / 85.20 | 仅 All Sink 前置轻微下降 |

### 关键发现
- **剪除普通非 sink token 往往比剪除最强 sink token 伤害更大**：在节点分类中，剪掉 LLaGA 的 Top-2 sink 在 Arxiv/Cora/PubMed 上几乎无损（PubMed 甚至从 94.60 升至 95.00），而随机剪掉 2 个非 sink token 导致三数据集分别下降 2.64、7.92、5.44 个百分点；TEA-GLM 在 Arxiv 上剪 Top-2 sink 保持 56.67 不变，剪非 sink 则骤降 12.27 个百分点。
- **图 token 稀疏度直接驱动 LLaGA 的 sink 注意力**：在 Arxiv、Cora、PubMed 三个数据集上，随着非填充图 token 比例上升，Top-2 sink（均为 `[PAD]`）获得的平均查询注意力单调下降，说明模型在真实邻居信息匮乏时会把多余注意力倾倒在填充位。
- **剪枝后动力学暴露架构差异**：剪除全部 sink token 后，LLaGA 会在更分散的位置重新涌现出激活离群值，而 TEA-GLM 的整体激活幅值下降且基本不再产生新 sink，说明前者的 sink 源于序列级全局补偿机制，后者则是特定投影槽位的局部激活伪影。
- **零样本迁移下 TEA-GLM 对图语义依赖偏弱**：在 Cora（Baseline 13.33）和 PubMed（Baseline 83.67）上，即便剪除随机非 sink token 对 TEA-GLM 影响也微乎其微，与 Logit Lens 解码出低置信度通用词 `paper` 的现象相互印证。

## 亮点与洞察
- **区分「激活离群」与「注意力汇聚」的分析视角**：文章没有把多模态或文本里的 attention sink 概念生搬硬套到图领域，而是先用 RMSNorm 维度激活定义图汇聚 token，再独立检验注意力分配，精准捕捉到了「高激活不等于高注意力」这一关键分离现象。
- **揭示图模态特有的新诱导 sink 维度与 `[PAD]` 劫持**：发现维度 1512 在两类迥异的 GLM 架构上一致涌现，且 LLaGA 的最强 sink 始终是 `[PAD]` 而非中心节点，直接戳中了固定树模板填充机制的结构性缺陷。
- **观测 + 因果干预 + Logit Lens 的闭环证据链**：将注意力可视化、对照剪枝/重排、稀疏度相关性与词表投影四路证据交叉印证，这套审计范式可直接迁移用于诊断其他非文本模态适配器（如时间序列、分子、表格或点云 token 化大模型）是否存在「高激活低效用」的假对齐问题。

## 局限与展望
- **覆盖架构与骨干模型有限**：主实验仅围绕基于 Vicuna-7B（LLaMA 家族）的 LLaGA 和 TEA-GLM 展开，附录虽补充了 InstructGLM 的激活与位置分布，但尚未覆盖 Qwen/Mistral 等其他 LLM 骨干，也未涉及基于图文本化或图注意力深度融合的更多 GLM 变体。
- **数据集局限于引文网络且缺乏改进方案验证**：全部实验均在 Cora、Arxiv、PubMed 三个同构引文图上进行，Logit Lens 中解码出 `paper` 的结论在分子图、知识图谱或异构图上是否泛化有待检验；同时本文止步于机制诊断，尚未提出并验证具体的去 sink 或拓扑对齐改进算法。
- **可行的后续方向**：针对 LLaGA 类模板方法，可探索动态变长图序列或对 `[PAD]` 施加注意力掩码以消除填充位劫持；针对 TEA-GLM 类投影方法，可在对比对齐阶段引入显式的节点/结构级监督与激活正则，避免早期投影槽位退化为粗粒度领域偏置。

## 相关工作与启发
- **vs LLaGA / TEA-GLM**：前者通过固定树状邻域模板将节点映射为位置敏感的图 token，后者通过 GNN 编码器与线性投影生成紧凑软图 token；本文不提出新 GLM 架构，而是首次对这两条主流技术路线的内部激活与语义承载能力进行统一机制解剖，指出两者均存在激活显著性与图效用脱节的问题。
- **vs 文本与多模态 Attention Sink 研究（Sun et al. 2024/2026, Kang et al. 2025, Luo et al. 2025）**：已有工作在纯文本和视觉语言模型中发现 massive activation 与 attention sink 常共现但不严格耦合，并尝试用重排缓解视觉 sink；本文将该分析框架拓展至非欧几里得图模态，证明图汇聚 token 既不必然吸引主导注意力，重排也难以改变其低结构效用，不能简单照搬视觉或文本领域的 sink 治理假设。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次从激活离群值与因果干预角度系统剖析 GLM 中的图汇聚现象，揭示了激活显著性与图语义效用的解耦。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖两类代表性架构、两个图任务、三个数据集及多种干预与 Logit Lens 诊断，但骨干模型与图领域多样性有限。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进极为清晰，从现象定义、注意力反驳、因果干预到表示解码层层推进，可读性强。
- 价值: ⭐⭐⭐⭐☆ 为 GLM 的图 token 构造、填充处理与跨模态对齐敲响警钟，提供了可直接复用的机制审计工具箱。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning Concept Bottleneck Models from Mechanistic Explanations](../../ICLR2026/graph_learning/learning_concept_bottleneck_models_from_mechanistic_explanations.md)
- [\[ICML 2026\] When Do Graph Foundation Models Transfer? A Data-Centric Theory](../../ICML2026/graph_learning/when_do_graph_foundation_models_transfer_a_data-centric_theory.md)
- [\[CVPR 2026\] Mario: Multimodal Graph Reasoning with Large Language Models](../../CVPR2026/graph_learning/mario_multimodal_graph_reasoning_with_large_language_models.md)
- [\[ICML 2025\] Graph Attention is Not Always Beneficial: A Theoretical Analysis of Graph Attention Mechanisms via Contextual Stochastic Block Models](../../ICML2025/graph_learning/graph_attention_is_not_always_beneficial_a_theoretical_analysis_of_graph_attenti.md)
- [\[ICLR 2026\] Entropy-Guided Dynamic Tokens for Graph-LLM Alignment in Molecular Understanding](../../ICLR2026/graph_learning/entropy-guided_dynamic_tokens_for_graph-llm_alignment_in_molecular_understanding.md)

</div>

<!-- RELATED:END -->
