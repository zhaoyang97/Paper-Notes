---
title: >-
  [论文解读] On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs
description: >-
  [NeurIPS 2026][LLM 其他][注意力机制] 本文系统揭示了全模态大语言模型（Omni-LLMs）中注意力汇聚（Attention Sink）的全局偏置本质，推翻了汇聚头完全冗余的旧假设，并提出无需重训且仅增加 1.11 倍解码延迟的 OutRo 策略，通过自适应门控旋转与因果掩码单次松弛显著提升多模态推理能力。
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "注意力机制"
  - "Omni-LLM"
  - "全模态解码"
  - "无训练推理调制"
  - "因果掩码松弛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2603.14337](https://arxiv.org/abs/2603.14337)  
**代码**: [https://github.com/kaistmm/Outro](https://github.com/kaistmm/Outro)  
**领域**: LLM 与 NLP  
**关键词**: Attention Sink, Omni-LLM, 全模态解码, 无训练推理调制, 因果掩码松弛  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/)  

## 一句话总结
本文系统揭示了全模态大语言模型（Omni-LLMs）中注意力汇聚（Attention Sink）的全局偏置本质，推翻了汇聚头完全冗余的旧假设，并提出无需重训且仅增加 1.11 倍解码延迟的 OutRo 策略，通过自适应门控旋转与因果掩码单次松弛显著提升多模态推理能力。

## 研究背景与动机
近年来全模态大模型（Omni-LLMs）在统一架构下联合处理视频、音频与文本等多源输入取得了突破，然而视频帧与音频片段产生的海量多模态 token 占据了输入序列的绝大部分，给底层的多头注意力路由带来了巨大的冗余与表征不平衡负担。在注意力机制演化中，模型将大量注意力权重无条件分流到极少数语义贫乏的 token（如起始符、换行符或背景补丁）上的“注意力汇聚（Attention Sink）”现象普遍存在。学界以往对此分化为两种对立观点：一方面认为汇聚头对应值向量范数趋零且属于不活跃冗余，主张对其直接剪枝或门控截断以提升推理效率；另一方面在视觉 Transformer 或语言模型中，部分工作指出注意力汇聚能聚合全局信息或充当隐式偏置。

在包含极长音视频多模态序列的 Omni-LLM 环境下，注意力汇聚的真实几何结构与功能属性尚未被系统澄清。针对视觉语言模型（VLMs）提出的离群维度筛选准则在多模态长序列中发生严重退化，误将大量包含关键语义的视觉主体 token 判定为汇聚点，且基于汇聚得分的注意力头剪枝表现出高度不一致的性能剧烈波动，说明将汇聚头简单视作无用冗余存在本质缺陷。与此同时，现有多模态推理阶段引导方法（如对比解码或基于显式注意力图修改的技术）普遍需要多次前向传播或破坏底层高效注意力实现（如 FlashAttention），带来了成倍的显存与计算延迟负担。

针对上述核心矛盾，本文深入剖析了注意力汇聚的向量空间分布与特征解耦，发现汇聚 token 的值向量在注意力输出中充当了全序列共享的全局全局偏置方向，且汇聚键向量具有强烈的方向选择性。**核心 idea：将注意力汇聚视为承载全局组织信号的共享偏置，通过轻量级 ReLU-tanh 门控机制将非汇聚 token 的注意力输出自适应旋转对齐至汇聚值向量方向，并结合浅层因果掩码单次松弛强化汇聚特征，在保持 FlashAttention 兼容性与极低计算开销下直接改善全模态解码。**

## 方法详解

### 整体框架
本文提出的推理期免训练调制框架 OutRo（Output Rotation）在标准 Transformer 解码层中运行，其核心目标是在避免访问稠密注意力图或额外前向传播的前提下，充分利用注意力汇聚携带的全局偏置方向来引导多模态 token 表征。首先，在每个解码层通过大语言模型激活极值准则 $\Phi_{\text{LLM}}$ 精准定位稀疏汇聚 token 索引集合 $\mathcal{S}^{(\ell)}$，并计算对应注意力头的汇聚值向量均值 $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$。

在计算得到常规多头注意力输出后，OutRo 包含两大协同机制：一是针对非汇聚 token 位置，利用其余弦相似度构建方向对齐代理与 ReLU-tanh 软门控，对注意力头输出向量进行保范数的方向投影旋转，将非汇聚表征对齐到共享汇聚偏置方向，从而解耦模型对汇聚 token 的强迫性注意力占用，促使注意力权重自发回流到弱势模态；二是针对特定浅层（约为全网深度的 $1/7$），在计算汇聚位置自身时解除因果掩码约束，允许汇聚 token 双向跨步聚合全序列音视频上下文，进而注入更锐利的偏置引导信号。最后将处理后的注意力头输出拼接并经过线性投影，直接送入前馈网络。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入序列 X<br/>视频/音频/文本 Token 拼接"] --> B["多头注意力输出计算<br/>Q, K, V 投影与基础因果注意力"]
    B --> C["注意力汇聚准则识别与均值计算<br/>采用 Φ_LLM 判定汇聚索引 S 并求均值汇聚值向量"]
    C --> D{"当前层位置判别与分流"}
    D -->|浅层因果掩码松弛层 L_enh| E["因果掩码单次松弛强化<br/>汇聚 Query 全局双向聚合上下文"]
    D -->|常规非汇聚位置| F["自适应门控头部输出旋转<br/>ReLU-tanh 门控投影与保范数归一化"]
    E --> G["多头输出特征重组与投影 W_O<br/>送入后续 FFN 与残差连接"]
    F --> G
    G --> H["自回归生成下一 Token"]
```

### 关键设计

**1. 基于极值激活的稳健注意力汇聚准则判别**

准确识别汇聚 token 是后续特征调控的前提。针对 VLM 提出的维度判定准则 $\Phi_{\text{VLM}}$（根据预选离群维度激活的平方和归一化比值是否超过阈值 $\tau=20$）在 Omni-LLM 中出现严重退化：随着网络加深，超过半数甚至全部 token 都会被判定为汇聚点，从而吞噬真正承载物体语义的视觉 token。本文证实预选汇聚维度与模型固有的大激活离群维度高度重叠，盲目扩展阈值仍无法跨模型规模泛化。

为此，OutRo 采用基于大模型隐藏状态绝对极值激活的判别准则 $\Phi_{\text{LLM}}$，在隐藏状态 $\mathbf{X}=\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$ 中严格定义：
$$\Phi_{\text{LLM}}(\mathbf{x}_i) = \max_{d \in \{1,\dots,D\}} |\mathbf{x}_i[d]| > \max\left(100,\; 1000 \times \operatorname{median}_{\mathbf{z}\in\mathbf{X}}(|\mathbf{z}|)\right)$$
该准则在 Qwen2.5-Omni 与 video-SALMONN2+ 等异构架构中均能稳定、稀疏地在各层锁定通常仅为 1 个的结构性锚点 token（如起始 token），排除了语义 token 的干扰。

**2. ReLU-tanh 软门控注意力输出旋转**

根据注意力输出的线性分解：
$$\mathbf{O}_{h,i} = \sum_{j\in\mathcal{S}} A_{h,i,j} \mathbf{v}_{h,j} + \sum_{j\notin\mathcal{S}} A_{h,i,j} \mathbf{v}_{h,j}$$
由于全序列 token 对汇聚点的高度关注，第一项实际上作为全局共享的偏置向量累加到所有位置输出上。几何分析证明汇聚 key 和 value 虽范数较小，但并非全维度衰减，其特征方向高度结构化。若能显式为非汇聚 token 注入此偏置方向，即可释放原本被注意力汇聚吸附的注意力容量，促使其回流至未被充分关注的多模态内容上。

为了避免获取稠密注意力图带来的计算开销，OutRo 采用非汇聚输出 $\mathbf{O}_{h,ns}$ 与汇聚值向量均值 $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$ 的余弦相似度 $c_{h,ns} = \cos(\mathbf{O}_{h,ns}, \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)})$ 作为方向对齐代理（与真实汇聚得分 Pearson 相关系数达 0.7）。随后设计平滑的 ReLU-tanh 激活门控控制旋转强度：
$$g_{h,ns} = \tanh\left(\frac{\operatorname{ReLU}(c_{h,ns})}{t}\right), \quad t=0.1$$
进而执行有向增量投影并进行精确的范数重归一化，确保输出特征尺度严格不变：
$$\hat{\mathbf{O}}_{h,ns} = \mathbf{O}_{h,ns} + \gamma g_{h,ns} \frac{\mathbf{O}_{h,ns} \cdot \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}}{\|\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\|^2} \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}, \qquad \mathbf{O}_{h,ns}^{\text{rotated}} = \frac{\|\mathbf{O}_{h,ns}\|}{\|\hat{\mathbf{O}}_{h,ns}\|} \hat{\mathbf{O}}_{h,ns}$$
其中 $\gamma > 0$ 为模型级超参数（如 Qwen2.5 设为 3.0，SALMONN2+ 设为 0.5）。保范数设计确保了几何变换仅改变特征子空间朝向，不破坏网络后序层的尺度平衡。

**3. 因果掩码单次松弛的汇聚特征强化**

针对汇聚位置本身，既然其承载着全局共享偏置，提升其对多模态上下文的全局感知有助于生成更加鲁棒的偏置方向。在自回归生成初期，因果掩码限制了起始汇聚 token 只能看见自己，无法聚合后续输入的视觉与听觉信息。

OutRo 选择在网络浅层深度转折点 $\ell_{\text{enh}}$（总层数的约 $1/7$，例如 28 层的 Qwen2.5-Omni7B 选在第 4 层，36 层的模型选在第 5 层）针对汇聚 token $s \in \mathcal{S}^{(\ell_{\text{enh}})}$ 执行单次因果掩码完全松弛：
$$\mathbf{A}_{h,s,:}^{\text{relaxed}} = \operatorname{Softmax}\left(\frac{\mathbf{Q}_{h,s} \mathbf{K}_h^\top}{\sqrt{D_h}}\right), \qquad \mathbf{O}_{h,s}^{\text{relaxed}} = \mathbf{A}_{h,s,:}^{\text{relaxed}} \mathbf{V}_h$$
此时汇聚 query 能够以全双向注意力跨步检索全体音视频 key，构建出高质量的全局摘要。由于该操作仅在单层对极少数汇聚 token 触发一次，且仅替换汇聚 token 处的注意力输出，不改变其他 token 的单向自回归因果性，既极大丰富了共享偏置的语义上下文，又几乎不增加计算耗时。

### 损失函数 / 训练策略
OutRo 为**完全免训练（training-free）**的纯推理期干预策略，不修改模型原生权重参数，不引入任何梯度反向传播。

在超参数选择上，旋转强度 $\gamma$ 在 $[0.5, 4.0]$ 区间内进行网格搜寻并在每个模型架构上完全固定：Qwen2.5-Omni 设为 $\gamma=3.0$，video-SALMONN2+ 设为 $\gamma=0.5$，VideoLLaMA3 设为 $\gamma=1.5$；单次因果掩码松弛层固定在第 $\lfloor L/7 \rfloor$ 层。所有评估均采用标准贪婪解码或随机解码，在单张 NVIDIA RTX A6000 GPU 上即可高效部署。

## 实验关键数据

### 主实验
在涵盖视听多模态 QA（OmniBench、AVUT、AVHBench、DailyOmni）与纯视觉视频 QA（VideoHolmes、VideoMME、ActivityNetQA）的 7 个代表性基准上，贪婪解码下的评测准确率（%）对比结果如下：

| 模型 | 方法 | OmniBench | AVUT | AVHBench | DailyOmni | VideoHolmes | VideoMME | ActivityNetQA |
|------|------|-----------|------|----------|-----------|-------------|----------|---------------|
| Qwen2.5-Omni-3B | Baseline | 41.33 | 61.79 | 70.91 | 55.38 | 43.54 | 58.00 | 41.82 |
| Qwen2.5-Omni-3B | **+ OutRo** | **42.03** | **62.87** | **71.67** | **55.56** | **43.54** | **58.11** | **41.86** |
| Qwen2.5-Omni-7B | Baseline | 47.37 | 65.79 | 71.60 | 54.14 | 47.46 | 62.44 | 43.59 |
| Qwen2.5-Omni-7B | **+ OutRo** | **48.25** | **66.57** | **73.78** | **54.64** | **47.63** | **62.96** | **44.01** |
| video-SALMONN2+-3B | Baseline | 36.69 | 56.73 | 62.07 | 51.71 | 42.68 | 73.67 | 44.31 |
| video-SALMONN2+-3B | **+ OutRo** | **36.95** | **57.31** | **62.33** | **52.05** | **42.90** | **73.89** | **44.41** |

### 消融实验
基于 Qwen2.5-Omni 模型在 AVHBench 上的核心设计模块消融分析如下表所示：

| 消融配置 / 变体 | AVHBench A→V | AVHBench V→A | AVHBench 跨模态匹配 | Overall 准确率 (%) | 说明 |
|----------------|--------------|--------------|-------------------|-------------------|------|
| Baseline | 80.11 | 75.41 | 59.86 | 70.91 | 原生贪婪解码基线 |
| + 汇聚增强 (Mask Relaxation @ L5) | 80.37 | 75.81 | 60.18 | 71.25 | 仅单次松弛因果掩码 |
| + 头部旋转 (Cosine Gated Rotation) | 80.81 | 75.72 | 60.50 | 71.44 | 仅执行门控输出旋转 |
| **完整 OutRo (增强 + 旋转)** | **81.42** | **76.54** | **61.20** | **71.67** | 双机制协同，显著抑制幻觉 |
| 旋转替代方向：随机视频 Token | - | - | - | 61.04 | 严重劣化，偏离正常几何 |
| 旋转替代方向：随机音频 Token | - | - | - | 60.57 | 严重劣化，破坏模态平衡 |
| 旋转替代方向：全头均值 (Head Mean) | - | - | - | 55.22 | 性能暴跌，均值方向破坏性大 |
| 松弛层数调整：L3 (首次出现层) | - | - | - | 70.67 | 浅层特征尚未成型，负向迁移 |
| 松弛层数调整：每层重复松弛 | - | - | - | 71.08 | 冗余信息干扰，弱于单次松弛 |

### 推理效率对比
在 AVHBench（100 个样本）上评估的单 Token 解码延迟与 GPU 显存开销对比如下：

| 解码策略 | GPU 显存 (GiB) | 延迟 (sec/token) | 相对基线减速比 (Rel.) | 特点与兼容性 |
|----------|---------------|------------------|---------------------|-------------|
| FlashAttention 基线 | 11.48 | 0.98 | 1.00× | 基础贪婪解码 |
| **OutRo (本文)** | **11.48** | **1.09** | **1.11×** | **零显存增加，完全兼容 FlashAttention** |
| VCD (视觉对比解码) | 13.54 | 1.98 | 2.02× | 需 2 次前向传播 |
| Eager 原生注意力 | 17.87 | 2.00 | 2.04× | 无法使用 IO 优化 |
| VAR (视觉汇聚重分配) | 19.02 | 2.71 | 2.77× | 强制修改稠密注意力图，开销巨大 |
| AVCD (视听对比解码) | 27.65 | 7.88 | 8.04× | 需多达 4 次前向传播，显存与耗时严重受限 |

### 关键发现
- **汇聚注意力头不等于冗余头**：逐头剪枝实验揭示，注意力集中在汇聚 token 上的不同注意力头被剔除后，性能可能大幅提升（如 L15H3 剔除后总分提升 +1.36%），也可能造成毁灭性崩塌（如 L24H10 剔除后总分下跌 -3.91%），证明汇聚表征本身在不同层具有多样化的功能承载。
- **注意力重新分配偏向弱势模态**：在进行头部输出旋转后，全序列对汇聚 token 的注意力分配明显下降，且释放出的注意力容量自发流向原本关注度较低的模态（例如 Qwen2.5-Omni 中原本音频注意力更高，旋转后视频 token 获得的额外注意力增加量为 $+0.0127$，远高于音频的 $+0.0022$），实现了跨模态分配的自发均衡化。
- **与对比解码策略正交兼容**：OutRo 可直接叠加在现有多模态对比解码（如 AVCD、VCD）之上，在 OmniBench 与 VideoHolmes 等基准上均能在对比解码的高基线上进一步获得稳步提升（如在 Qwen2.5-Omni3B + AVCD 上 OmniBench 从 39.58% 进一步提升至 40.81%）。

## 亮点与洞察
- **从消极剪枝到积极引导的范式反转**：打破了过去将 Attention Sink 视为“垃圾桶”或被动 Softmax 产物的刻板认知，首次证明其充当了网络内在全局偏置的载体，通过几何旋转主动对齐而非粗暴抹除，开创了利用汇聚特征进行推理期调控的新路径。
- **无须注意力图介入的高效工程哲学**：巧妙利用输出特征与汇聚均值向量的余弦相似度替代精确汇聚权重，直接在投影前实施保范数旋转，规避了修改 Softmax 矩阵对 FlashAttention 算子的破坏，从而在保留工业级加速框架的同时实现性能增益。
- **跨模态与跨任务泛化潜力**：OutRo 的机制本质是 Transformer 多头输出的几何调制，除在全模态视听 QA 上发挥显著威力外，扩展实验证实其在纯图文 VLM（Qwen2.5-VL、VideoLLaMA3）、纯文本大模型（Qwen2.5-7B、Llama-3.1-8B 的 GSM8K 推理）中均表现出无缝迁移提点效果。

## 局限与展望
- **旋转强度超参数的手工敏感性**：旋转缩放系数 $\gamma$ 目前仍需针对具体模型族（Qwen 系列与 SALMONN 系列）进行小范围离线校准，不同架构之间最优值存在差异（在 0.5 到 3.0 之间波动），未来需探索基于层激活动态估计 $\gamma$ 的自适应机制。
- **提升幅度相对温和**：虽然 OutRo 在七大多模态基准与多种模型规模下均保持极其稳定的正向提升，但平均绝对提分主要集中在 0.5% 到 2.2% 之间，未来若结合多层多阶段汇聚信息动态路由，有望进一步释放更大幅度的推理增强潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Theory on Attention Dynamics for Out-of-Distribution In-Context Learning](https://papernotes.org/NeurIPS2026/llm_nlp/theory_on_attention_dynamics_for_out-of-distribution_in-context_learning/)
- [\[NeurIPS 2026\] Depth Exploration for LLM Decoding](https://papernotes.org/NeurIPS2026/llm_nlp/depth_exploration_for_llm_decoding/)
- [\[NeurIPS 2026\] DMax: Aggressive Parallel Decoding for dLLMs](dmax_aggressive_parallel_decoding_for_dllms.md)
- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
