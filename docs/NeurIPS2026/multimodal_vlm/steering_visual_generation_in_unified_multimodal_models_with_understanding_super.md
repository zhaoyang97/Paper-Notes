---
title: >-
  [论文解读] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision
description: >-
  [NeurIPS 2026][多模态VLM][统一多模态模型] 针对统一多模态模型中理解与生成表征解耦、生成仅靠低级流匹配损失导致缺乏强语义约束的问题，清华与快手提出轻量后训练框架 UNO。冻结理解专家，将其条件接入生成器带噪中间表征，引入非 token 对齐的文本描述与元查询视觉特征回归双重监督，显著提升图像生成与编辑能力。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "统一多模态模型"
  - "视觉生成引导"
  - "理解监督"
  - "后训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Steering Visual Generation in Unified Multimodal Models with Understanding Supervision

**会议**: NeurIPS 2026  
**arXiv**: [2605.05781](https://arxiv.org/abs/2605.05781)  
**OpenReview**: [https://openreview.net/forum?id=3K0MBUbZGh](https://openreview.net/forum?id=3K0MBUbZGh)  
**代码**: [https://lzy-tony.github.io/uno](https://lzy-tony.github.io/uno)  
**领域**: 多模态VLM  
**关键词**: 统一多模态模型, 视觉生成, 理解监督, 后训练, 表征对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/](https://papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/)  

## 一句话总结
清华大学与快手团队提出理解导向后训练框架 UNO，通过冻结理解专家反向监督生成专家的带噪中间表征，结合语言描述与元查询视觉特征回归双重目标，打破统一多模态模型单向解耦瓶颈，在零额外推理开销下显著提升图像生成与编辑质量。

## 研究背景与动机
统一多模态模型（UMMs）旨在单个端到端框架内统合语言理解、视觉理解和视觉生成，支撑从任意模态到任意模态的交互与复合推理。然而在主流顶尖架构（如 BAGEL、Janus 系列等）的设计实践中，为了兼顾各单项任务的高性能并消除多模态优化冲突，普遍采用了理解与生成的解耦表征范式——例如采用独立的视觉编码器、解耦的 FFN 甚至是互不重叠的 Transformer 参数分支。这种架构虽能有效缓解语义理解所需的高层抽象与视觉生成固有的低级像素重构目标之间的相互干扰，却使得理解专家学到的丰富语义表征无法直接反哺生成组件。

这种解耦范式造成了信息流的严重单向化：生成专家仅仅在条件输入层面单向接收理解专家提取的特征，而在生成路径的参数优化上完全依赖低级流匹配（Flow Matching）或均方误差目标。这些低级回归损失对于在生成隐空间中构建严格的语义拓扑结构约束极弱，导致统一模型虽然具备极强的多模态感知与推理能力，其生成专家在面对长难指令、复杂多实体组合以及精细属性绑定时却频繁出现语义漂移与错位。

理解组件在统一模型中本就蕴含着强大的语义先验，将其仅作为输入条件而隔绝于生成分支的反馈回路之外是对模型内在潜力的巨大浪费。**核心 idea：引入理解导向后训练（UNO），将理解不仅视为独立任务，更作为直接的监督信号反哺生成表征——通过冻结理解专家并将其输入条件重定向至生成专家的带噪中间潜变量，利用语义重描述与元查询视觉特征回归两路反向梯度强力重塑生成表征空间。**

## 方法详解

### 整体框架
UNO 是一个轻量级后训练框架，无需修改原有统一多模态模型的推理架构与参数规模。其核心逻辑在于改变训练阶段的反向传播路径：在生成训练过程中，生成专家接收文本条件并对图像潜变量进行加噪与流匹配去噪；同时，生成专家处于不同时间步的带噪中间视觉表征 $V_{\text{gen}}$ 被抽取并作为条件输入送入预训练且参数冻结的理解专家中。理解专家在此基础上并行执行两路理解任务并计算损失，使得理解侧的语义梯度能够直接回传至生成专家的 Transformer 模块中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入条件与加噪图像<br/>文本 Prompt + 带噪潜变量"] --> B["生成专家<br/>Flow Matching 去噪生成"]
    B --> C["带噪中间视觉表征<br/>V_gen"]
    C --> D["冻结的理解专家<br/>接收带噪生成表征为条件"]
    D --> E["语言描述监督<br/>重描述抗泄漏自回归生成"]
    D --> F["视觉理解监督<br/>MetaQuery 特征余弦回归"]
    E --> G["双向梯度回传<br/>反向优化生成专家参数"]
    F --> G
```

### 关键设计

**1. 语言描述监督与语义重描述防泄漏机制：以高层语义抽象端到端约束生成路径**

针对生成专家难以理解复杂实体关系与长尾抽象语义的问题，UNO 构建了跨越生成到语言理解的反向通道。理解专家直接以生成专家在加噪时间步的中间隐藏状态 $V_{\text{gen}}$ 作为视觉输入，并以自回归方式预测图像对应的文本描述。由于理解专家的参数全部保持冻结，为了最小化语言生成损失，反向传播的梯度会强迫生成专家调整其内部激活空间，使得即便是带有高斯噪声的潜变量也必须保留可被语言解码的高层语义。

在此过程中存在一个严重的信息泄漏漏洞：如果直接使用生成任务的初始 prompt 文本作为理解专家的描述目标，由于图像表征具有高信息容量，生成专家会学会简单的隐写复制（Shortcut），把 prompt 的词元信号直接存储在表征中，导致描述损失虚低但生成能力并未提升。为此，UNO 采取了双重防范措施：首先在注意力掩码中完全遮蔽条件 prompt 对监督词元的可见性；其次引入语义数据增强，利用独立的多模态大模型（如 Qwen2.5-VL）对目标图像重新生成语义一致但词法与句式完全不重合的精细化重描述（Recaption），迫使模型必须从 $V_{\text{gen}}$ 中提取真实视觉语义，其损失定义为：
$$\mathcal{L}_{\text{language}} = -\sum_{i=1}^{L} \log p(\mathbf{z}_i \mid \mathbf{z}_{<i}, \mathbf{V}_{\text{gen}})$$
其中 $\mathbf{z}$ 为重描述文本词元序列。

**2. 基于 MetaQuery 的稠密视觉理解监督：弥补语言信号的 2D 空间结构缺失**

语言描述虽然能提供高层判别性语义，但文本本身具备低信息密度特性，往往省略了图像的精细几何结构、密集部件级空间布局及低级纹理连续性。为了补齐高密度的 2D 空间先验，UNO 引入了视觉理解表征对齐。由于语言模型的理解专家输出层原生面向词元离散分布，无法直接输出连续空间特征，UNO 引入了 256 个可学习的元查询词元（Metaqueries）。

这些 MetaQuery 词元与带噪生成表征拼接后送入理解专家进行自回归或双向处理，其输出的隐藏向量 $\mathbf{h}_j$ 与原始未加噪图像经原生冻结视觉编码器（SigLIP 2）提取的稠密目标视觉特征 $\mathbf{v}_j$ 算余弦相似度。该设计无需引入沉重的可学习连接器（消融实验证明简单的恒等映射效果与复杂 ViT/DiT 相当），直接建立低成本的稠密对齐目标：
$$\mathcal{L}_{\text{vision}} = -\sum_{j=1}^{N} \text{sim}(\mathbf{v}_j, \mathbf{h}_j)$$
其中 $\text{sim}(\cdot, \cdot)$ 为余弦相似度函数，$N=256$。该目标迫使生成隐状态在去噪早期就快速锚定全图的相对空间拓扑。

**3. 联合多任务序列拼接打包与梯度互补优化：高效无损地融合生成与双重理解目标**

为了保证训练吞吐并避免多阶段训练引入的灾难性遗忘，UNO 将条件文本 prompt、图像生成潜变量、重描述文本词元以及 Metaqueries 全部拼接打包（Sequence Packing）进单条序列进行端到端优化。通过针对性设计的二维注意力掩码，精确隔断条件 prompt 与监督信号之间的非因果交互。

梯度分析表明，在绝大多数网络层中，流匹配损失诱导的去噪梯度方向与理解监督带来的语义梯度方向呈现优良的近正交状态（部分层表现为正向对齐）。这表明理解监督并不会干扰底层高保真像素重构与流轨迹积分，而是作为正交的语义补充约束，将带噪潜变量拉向语义更明确的流形表面。

### 损失函数 / 训练策略
UNO 在全量后训练阶段联合优化三个目标函数：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{mse}} + \lambda_1 \mathcal{L}_{\text{language}} + \lambda_2 \mathcal{L}_{\text{vision}}$$
其中 $\mathcal{L}_{\text{mse}}$ 为原生流匹配速度场均方误差损失，超参数固定为 $\lambda_1 = 0.1$，$\lambda_2 = 0.2$。训练在 BAGEL-7B 上开展 5K 次迭代，优化器使用 AdamW，学习率为 0.0001，采用余弦学习率衰减（生成任务）或常数调度（编辑任务），EMA 衰减率为 0.9999。在整个训练过程中，理解专家与目标视觉编码器均保持严格冻结，仅更新生成专家的 Transformer 权重及 256 个 Metaqueries。

## 实验关键数据

### 主实验
在文生图（T2I）核心基准 GenEval2、DPG-Bench 以及细粒度语义评测集 UniGenBench++ 上的定量评测结果如下：

| 数据集 / 评测基准 | 指标 | BAGEL + UNO（本文） | BAGEL（原基线） | 提升幅度（Gain） |
|---|---|---|---|---|
| GenEval2 (with CoT) | Overall Score | 75.1 | 71.7 | +3.4 |
| DPG-Bench | Overall Alignment | 86.12 | 84.03 | +2.09 |
| UniGenBench++ | Overall (Ovr.) | 65.03 | 61.53 | +3.50 |
| UniGenBench++ | Attribute (属性) | 72.86 | 67.74 | +5.12 |
| UniGenBench++ | Action (动作) | 67.49 | 61.98 | +5.51 |
| UniGenBench++ | Relationship (关系) | 75.25 | 70.69 | +4.56 |
| UniGenBench++ | Compound (复合语义) | 64.82 | 58.12 | +6.70 |
| UniGenBench++ | Layout (空间布局) | 80.78 | 76.49 | +4.29 |

在图像编辑基准 GEdit-Bench-EN 与 GEdit-Bench-CN 上的评测结果如下（采用 GPT-4.1 评分，包含语义一致性 G_SC、感知质量 G_PQ 与总体表现 G_O）：

| 数据集 | 核心指标 | BAGEL + UNO（本文） | BAGEL（原基线） | Step1X-Edit | OmniGen2 |
|---|---|---|---|---|---|
| GEdit-Bench-EN | G_SC / G_PQ / G_O | **7.76** / **7.54** / **7.17** | 7.36 / 6.83 / 6.52 | 7.09 / 6.76 / 6.70 | 7.16 / 6.77 / 6.41 |
| GEdit-Bench-CN | G_SC / G_PQ / G_O | **7.80** / **7.54** / **7.20** | 7.34 / 6.85 / 6.50 | 7.20 / 6.87 / 6.86 | - / - / - |

### 消融实验
在 BAGEL 上针对后训练机制、监督目标分解及语义重描述机制的消融分析：

| 训练配置 / 监督消融 | GenEval2 | DPG-Bench | UniGenBench++ | 说明 |
|---|---|---|---|---|
| BAGEL 原生基线 | 71.7 | 84.03 | 61.53 | 未经后训练微调 |
| w/ SFT（纯生成流匹配微调） | 73.6 | 84.91 | 63.02 | 相同微调数据下的纯生成基线 |
| w/ RecA（重构对齐 baseline） | 74.3 | 85.37 | 64.12 | 复现已有表征重构对齐方法 |
| w/ Language（仅语言描述监督） | 74.6 | 85.69 | 64.38 | 仅加入非对齐重描述自回归监督 |
| w/ Visual Und.（仅视觉理解监督）| 74.0 | 85.31 | 63.60 | 仅加入 MetaQuery 稠密特征回归 |
| **Full Model（UNO 联合双重监督）** | **75.1** | **86.12** | **65.03** | 互补结合，达到最优效果 |
| - 去除语义重描述（使用原 Prompt 监督） | 74.1 | 85.26 | 64.09 | 存在快捷方式泄漏，损失骤降至 0.1 但性能受损 |
| - 解冻理解专家（联合微调理解专家） | 75.8 | 84.62 | 64.36 | 理解能力退化，导致生成语义泛化下降 |

### 关键发现
- 语言描述监督与视觉特征回归展现出清晰的互补性：仅引入语言监督在抽象概念绑定上带来较大提升，而视觉特征监督在空间布局（Layout）上作用显著，两者联合时在 UniGenBench++ 的动作、关系与复合实体上取得全方位跃升。
- 特征潜空间的主成分分析（PCA）可视化表明，在高度加噪的初始扩散时间步，原生 BAGEL 的特征图存在大量非结构化噪声且语义杂乱；而经过 UNO 训练后，生成专家的隐层特征在噪声极高阶段即展现出清晰的目标边缘、部位轮廓与语义结构。
- 冻结理解专家至关重要：一旦在后训练中解冻理解专家，由于缺少全量多模态理解基准的多任务平衡，理解专家会被代理任务带偏，其提供的监督信号质量下降，最终削弱了生成模型的泛化性能。

## 亮点与洞察
- **信息流的反向重定向思路极简而高效**：打破了“先理解再单向指导生成”的固有惯性思维，将带噪生成潜变量反哺给理解专家当作输入，使得理解能力不仅作为前向特征，更能作为反向梯度引擎，零参数增加实现能力增强。
- **语义防泄漏设计非常严谨**：精准定位了多模态表征中“隐写 prompt”的 Shortcut 现象，提出非 token 对齐的语义重描述配合因果掩码阻断，为后续多模态多任务联合训练提供了可靠的范式参考。
- **优秀的即插即用泛化性**：方法不仅在连续扩散架构 BAGEL 上取得显著突破，在离散扩散统一模型 Show-o 上同样稳定提升生成指标（GenEval2: 58.57 $\rightarrow$ 61.26），且未牺牲原生理解性能（MME 保持 1238 高分）。

## 局限与展望
- **特定垂直知识领域增益有限**：在需要细粒度世界百科知识检索的基准（如 WISE）上，UNO 并没有显著优于基线，表明单纯的通用表征对齐无法替代外部专业知识图谱或高质量垂直领域数据的显式注入（需要补充 50k 知识蒸馏数据后才见增长）。
- **对极端噪声步长的非对称监督有待深化**：当前框架对整个去噪时间步区间采用了相对固定的监督加权，但在极高噪声与近清晰状态下，理解专家所能提取的语义置信度存在天然差异，未来探索基于时间步自适应调整的动态调度机制可能进一步释放潜力。

## 相关工作与启发
- **vs RecA (Reconstruction Alignment)**：RecA 依赖外部预训练自编码器进行表征重建，而 UNO 充分盘活了统一模型自身已经具备的高质量理解专家，无需额外异构模型参与，实现了模型内在能力的自洽协同与闭环。
- **vs REPA / REPA-E**：REPA 系列主要通过在扩散去噪网络中引入对比学习或外部特征蒸馏损失加速收敛，而 UNO 专注于统一多模态大模型，利用双向反向监督解决跨模态理解与生成的割裂难题，机制上更加端到端。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ [颠覆了统一模型中生成与理解单向解耦的成见，巧妙通过冻结理解专家反向监督生成潜空间]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖文生图、图像编辑、特征 PCA 分析、梯度正交性检验以及向 Show-o 的通用性迁移]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑严密，对表征信息容量、信息泄露及正交梯度动力学的分析非常透彻]
- 价值: ⭐⭐⭐⭐⭐ [为统合视觉理解与视觉生成的后训练提供了极其干净、即插即用且开销极低的技术路径]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Enhancing Alignment for Unified Multimodal Models via Semantically-Grounded Supervision](https://papernotes.org/ECCV2026/multimodal_vlm/enhancing_alignment_for_unified_multimodal_models_via_semantically-grounded_supe/)
- [\[ICLR 2026\] MME-Unify: A Comprehensive Benchmark for Unified Multimodal Understanding and Generation Models](../../ICLR2026/multimodal_vlm/mme-unify_a_comprehensive_benchmark_for_unified_multimodal_understanding_and_gen.md)
- [\[NeurIPS 2026\] Representation Forcing for Bottleneck-Free Unified Multimodal Models](representation_forcing_for_bottleneck-free_unified_multimodal_models.md)
- [\[ECCV 2026\] Transferability Between Understanding and Generation in Unified Multimodal Models](https://papernotes.org/ECCV2026/multimodal_vlm/transferability_between_understanding_and_generation_in_unified_multimodal_model/)
- [\[NeurIPS 2026\] STARFlow2: Bridging Language Models and Normalizing Flows for Unified Multimodal Generation](https://papernotes.org/NeurIPS2026/multimodal_vlm/starflow2_bridging_language_models_and_normalizing_flows_for_unified_multimodal_/)

</div>

<!-- RELATED:END -->
