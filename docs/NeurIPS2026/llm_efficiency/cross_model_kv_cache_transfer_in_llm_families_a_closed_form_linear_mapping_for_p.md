---
title: >-
  [论文解读] Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse
description: >-
  [NeurIPS 2026][LLM效率][KV Cache迁移] 针对同家族不同尺寸大语言模型级联推理时接收端需从头预填充的问题，本文提出基于逐头闭式岭回归的跨模型KV Cache迁移框架，通过剥离RoPE与跨层贪婪选择，在无需反向传播训练的情况下实现2.7–25倍的Prefill加速与73–98%的精度保留。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "KV Cache迁移"
  - "跨模型复用"
  - "岭回归映射"
  - "Prefill加速"
  - "LLM家族"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse

**会议**: NeurIPS 2026  
**arXiv**: [2608.03893](https://arxiv.org/abs/2608.03893)  
**领域**: LLM效率  
**关键词**: KV Cache迁移、跨模型复用、岭回归映射、Prefill加速、LLM家族  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/](https://papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/)  

## 一句话总结
针对同家族不同尺寸大语言模型级联推理时接收端需从头预填充的问题，本文提出基于逐头闭式岭回归的跨模型KV Cache迁移框架，通过剥离RoPE与跨层贪婪选择，在无需反向传播训练的情况下实现2.7–25倍的Prefill加速与73–98%的精度保留。

## 研究背景与动机
在现代大语言模型（LLM）的生产级服务部署中，多智能体协作会话导致上下文呈长程化持续累积，而为了权衡计算成本与响应质量，系统广泛采用多模型编排策略——例如在小模型初筛与大模型深思之间级联跳转、会话中途模型切换以及自适应路由。由于同家族内部不同规格的模型（如Qwen3、Llama 3.1、Ministral 3）往往共享核心架构与大量预训练语料，因此当调度器在家族内部各尺寸模型之间切换时，理应复用已有的中间表征。然而，现有服务框架在发生模型切换时，接收端模型必须从头对全部累积历史做一次完整的前向预填充（Prefill）来重建自身的KV Cache，导致首字延迟（TTFT）随提示词长度和目标模型规模剧增。

虽然针对单模型的跨请求前缀缓存（Prefix Caching）或模型内部跨层共享已被广泛应用，但跨模型间的KV Cache复用面临严峻的表征鸿沟：源模型与目标模型在网络层数、隐藏层维度以及KV注意力头配置上存在显著差异。此前尝试跨模型复用的工作通常依赖昂贵的梯度训练，例如训练专用的成对神经融合器（Neural Fusers）、学习跨模型潜在空间对齐适配器，或者直接假设模型间架构严格一致。这些方案不仅训练成本高、微调复杂，而且无法应对灵活的动态服务拓扑，限制了跨模型缓存复用在生产集群中的实用性。

本文的核心洞察在于，同家族且KV注意力头规格匹配的模型之间，其KV表征在本质上蕴含极强的线性关联。**核心 idea：利用同家族模型KV表征的高线性相关性，构建解耦位置编码的逐头闭式岭回归映射器，仅需少量校准样本即可在无梯度条件下将源模型KV Cache精确重构为目标模型所需表征，完全跳过接收端预填充。**

## 方法详解

### 整体框架
本文提出的跨模型KV Cache迁移管线由三项核心机制构成：首先，解耦Key缓存上的旋转位置编码（RoPE），在纯净的内容语义空间中进行跨模型对齐；其次，通过多源层筛选机制（Cross-Layer Selection），为目标模型的每一层挑出信息增益最高的 $k$ 个源模型层并拼接特征；最后，对目标模型的每个注意力头和每种缓存类型（K与V），独立求解闭式岭回归参数，完成从源空间到目标空间的投影并重新施加目标模型的RoPE。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源模型预填充 KV 缓存<br/>Ks (含RoPE), Vs"] --> B["RoPE 解耦与内容空间映射<br/>逆向旋转得到纯内容态 Key"]
    B --> C["跨层源特征贪婪选择<br/>根据 R2 确定各目标层 top-k 源层"]
    C --> D["逐头闭式岭回归映射<br/>无梯度求解最优线性投影矩阵 W*"]
    D --> E["目标RoPE重编码与装载<br/>重新赋予目标位置旋转并拼接"]
    E --> F["目标模型直接生成解码<br/>完全跳过目标端 Prefill 阶段"]
```

### 关键设计

**1. 逐头闭式岭回归：解耦各头容量并避免矩阵病态奇异**
为解决源模型与目标模型在层数 $L_s \neq L_t$、KV头数 $n_{\text{kv}}^s \neq n_{\text{kv}}^t$ 及各头隐藏维度 $d_h^s, d_h^t$ 上的尺寸不匹配，同时彻底摒弃反向传播训练，本文采用独立的逐头线性映射。对于目标模型的第 $l$ 层、第 $h$ 个KV头，其预测的Key与Value缓存由下式给出：

$$\hat{\mathbf{K}}_t^{l,h} = \mathbf{X}_K^l \mathbf{W}_K^{l,h} + \mathbf{b}_K^{l,h}, \qquad \hat{\mathbf{V}}_t^{l,h} = \mathbf{X}_V^l \mathbf{W}_V^{l,h} + \mathbf{b}_V^{l,h}$$

其中设计矩阵 $\mathbf{X} \in \mathbb{R}^{N \times (k \cdot n_{\text{kv}}^s \cdot d_h^s)}$ 堆叠了 $N$ 个校准token的特征。由于多层拼接导致特征维度可达数千维，且选出的顶层源表征高度共线，普通的普通最小二乘法（OLS）协方差矩阵 $\mathbf{X}^\top \mathbf{X}$ 极易出现病态奇异。本文引入Tikhonov正则项（$\lambda = 0.01$），直接采用闭式正规方程解析求解：

$$\mathbf{W}^* = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{Y}$$

通过中心化预处理直接恢复偏置向量 $\mathbf{b} = \bar{\mathbf{Y}} - \bar{\mathbf{X}}\mathbf{W}^*$。整个过程仅需在单个 8×H100 节点上耗时 47–87 分钟即可离线拟合完毕，且由于 $\mathbf{X}^\top \mathbf{X}$ 对同一层内的所有头完全共享，大幅降低了协方差构造开销。

**2. 跨层源特征选择：捕获不同深度表征的互补信息**
在模型跨尺度缩放时，深度的差异导致网络表征的演进速度并不完全同步，单对单（Single-source）的同层或线性插值映射无法还原丰富的信息。实验分析表明，在Qwen3 14B→32B中，单源层仅能解释目标Key方差的56%和Value方差的32%，而扩展到多层拼接时决定系数分别飙升至79%和65%。

因此，针对目标模型的每个层 $l$，算法利用贪婪前向选择或单源相关度排序，根据解耦后的RoPE键值与数值的平均确定系数 $R^2$ 选出预测力最强的 $k$ 个源模型层 $\{l_1, \ldots, l_k\}$。将这 $k$ 个源层的全部Key头与Value头横向拼接：

$$\mathbf{X}_K^l = [\bar{\mathbf{K}}_s^{l_1} \,\|\, \bar{\mathbf{K}}_s^{l_2} \,\|\, \cdots \,\|\, \bar{\mathbf{K}}_s^{l_k}]$$

同一目标层内的所有头共享该跨层特征集。这一设计不仅建立了层间的互补上下文流动，还允许注意力头之间发生受控的跨头信息重组，显著弥补了跨尺度时不同层语义对齐尺度的错位。

**3. RoPE解耦与内容空间映射：消除位置强耦合以保证泛化长度**
现代自回归Transformer普遍在Key上施加旋转位置编码（RoPE），导致缓存中的物理Key是语义向量经过位置旋转算子后的产物 $\mathbf{k}_{\text{RoPE}}(t) = \mathbf{R}_\Theta(t) \mathbf{k}_{\text{content}}$。若直接在包含RoPE的缓存上拟合线性矩阵，映射权重会被校准集所使用的固定序列长度（如1024）严重过拟合，且由于不同规模模型在RoPE底数 $\Theta$ 或缩放策略上的差异，映射器无法外推到长文本上下文。

本文的关键设计是将位置与内容完全解耦：利用正交矩阵 $\mathbf{R}_\Theta(t)$ 的可逆性，在拟合与推理时首先对源Key施加逆旋转 $\mathbf{R}_{\Theta_s}^{-1}(t)$，将特征还原到纯语义的“内容空间（Content Space）”；在该无位置偏置的空间内完成闭式线性变换后，再施加目标模型的旋转矩阵 $\mathbf{R}_{\Theta_t}(t)$：

$$\hat{\mathbf{K}}_t = \left( \mathbf{K}_s \mathbf{R}_{\Theta_s}^{-1}(t) \mathbf{W}_K + \mathbf{b}_K \right) \mathbf{R}_{\Theta_t}(t)$$

由于Value本身不携带位置编码，直接在原空间映射。该设计从根本上使映射器脱离了特定上下文长度分布的束缚，使其能够直接无缝泛化至 32k 甚至更长的序列推理。

## 实验关键数据

### 主实验
论文在三个主流开源模型家族（Qwen3、Llama 3.1、Ministral 3）的六个“匹配KV配置（Matched-KV，即KV头数与头维度相同）”的模型对上进行小到大（S→L）迁移评测。评测基准包括常识与科学推理（ARC-C、HellaSwag、WinoGrande、MMLU）以及多步数学推理（GSM8K）。

| 家族与模型对 | 选定 $k$ | 平均保留率 (Avg) | 归一化保留率 (Avg_fn) | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| **随机下限 (Chance Floor)** | — | — | — | 25.0% | 25.0% | 50.0% | 25.0% | ≈0.0% |
| **Qwen3 14B→32B** | 8 | 97.6% | 96.3% | 101.0% | 97.6% | 98.5% | 95.0% | 95.6% |
| **Qwen3 8B→32B** | 12 | 87.5% | 80.7% | 94.0% | 95.2% | 91.0% | 88.5% | 68.8% |
| **Llama 3.1 8B→70B** | 20 | 72.8% | 62.9% | 90.9% | 94.4% | 87.1% | 73.3% | 18.2% |
| **Ministral 3 3B→8B** | all (26) | 76.2% | 65.9% | 90.6% | 93.3% | 91.3% | 69.4% | 36.6% |
| **Ministral 3 3B→14B** | 20 | 44.2% | 14.7% | 43.6% | 68.0% | 74.0% | 32.0% | 3.2% |
| **Ministral 3 8B→14B** | 12 | 41.6% | 11.1% | 40.7% | 58.7% | 74.2% | 32.7% | 1.6% |

### 消融实验
在最佳表现对 Qwen3 14B→32B 上的组件消融与非线性扩展实验：

| 配置 / 变体 | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K | WikiText-2 PPL | 说明 |
|---|---|---|---|---|---|---|---|
| **完整方法 (Full, k=8, 岭回归, 内容空间)** | 61.60 | 80.70 | 68.98 | 78.09 | 90.98 | 7.33 | 基准完整模型 |
| **去掉推理端 RoPE 旋转** | 44.97 | 75.39 | 56.59 | 25.79 | 4.17 | 7.70 | 出现训练与评测不匹配，长程推理暴跌 |
| **保留全部 RoPE (完全耦合拟合与推理)** | 61.09 | 80.73 | 68.59 | 77.70 | 90.98 | 7.35 | 1024长度内接近Full，但无法外推长文本 |
| **去掉 RoPE 解耦 且 $k=1$ (单源层)** | 27.65 | 44.81 | 51.78 | 26.07 | 0.38 | 22.73 | 缺乏跨层互补，困惑度剧烈恶化 |
| **$k=1$ 且去掉岭回归正则项 (纯OLS)** | 36.43 | 62.26 | 51.22 | 51.26 | 1.44 | 9.86 | 矩阵数值病态，鲁棒性受损 |

在困难模型对上引入两层非线性 MLP（1024隐藏单元，ReLU激活）替代闭式岭回归：
- **Ministral 3B→14B**：HellaSwag 保留率从岭回归的 68.0% 飙升至 MLP 的 92.3%（**+24.3 pp**）；
- **Ministral 8B→14B**：HellaSwag 保留率从岭回归的 58.7% 提升至 MLP 的 95.5%（**+36.8 pp**）；
- 而在本身线性度极高的 Qwen3 14B→32B 上，MLP（97.3%）与岭回归（97.6%）基本持平甚至微跌 0.3 pp。

### 关键发现
- **跨层特征聚合至关重要**：从单层 $k=1$ 增加到 $k=8$，Key的拟合方差解释率从 0.557 提升至 0.791，在多数任务上 $k=8 \sim 12$ 即达性能饱和，过大的 $k$ 收益递减。
- **决定下游迁移质量的是误差子空间分布而非单纯的 $R^2$**：校准集上的重建 $R^2$ 与跨模型下游保留率几乎不相关（Pearson相关系数仅 $r = -0.20$）；而映射后与真实KV计算出的注意力输出余弦相似度（Attention-output Cosine）与保留率强正相关（$r = +0.57$）。MLP之所以在失败模型对上带来大幅提升，本质是将残差误差重定向到了注意力不敏感的零空间（K-concentration 降低了 2.3–2.7）。
- **极高的计算加速比**：在 Qwen3 14B→32B 上，面对 32K 上下文序列，重算 Prefill 耗时 6975.3 ms，而应用线性映射仅需 277.6 ms，获得了 **25.1 倍的速度提升**，极大降低了级联系统中的端到端首字延迟。

## 亮点与洞察
- **解耦位置的解析解优雅性**：发现跨模型KV缓存隐藏着强大的线性结构，利用 RoPE 逆变换剥离位置偏置后，纯语义空间中的逐头闭式回归以极其简单的形式解决了此前必须通过复杂神经网络融合才能实现的问题。
- **误差集中度（Error Concentration）分析理论**：提出了利用注意力查询矩阵 $Q$ 的奇异向量评估 $K$ 误差敏感性的分析方法，揭示了为何同等均方误差在不同模型对中会导致天差地别的下游表现，指出了未来注意力对齐损失函数的设计方向。
- **冷启动与多轮会话稳定性**：映射器无需常驻显存，以 4–12 GB 权重常驻内存按需换入；在 10 轮 CoQA 连续切换交互中漂移斜率极小，验证了在实际生产对话流中持续复用的鲁棒性。

## 局限与展望
- **受限于相同KV头架构（Matched-KV）**：当前闭式求解实验依赖源与目标共享 KV 头数和单头隐藏维度，对于非对称KV配置（例如不同GQA分组数或不同头维度）尚未建立直接的闭式变换。
- **部分模型对存在非线性瓶颈**：在 Ministral 3 的部分大尺度跃迁模型对（如 8B→14B）中，纯线性回归外推失效，导致保留率严重滑坡，必须引入需要反向传播微调的非线性 MLP 才能挽回。
- **跨家族通用性有待验证**：当前研究聚焦于同家族内部的不同规格模型（如 Qwen3 内部或 Llama 3 内部），跨越不同架构、不同分词器及异构预训练语料的跨家族 KV 迁移仍属未解决的开放问题。

## 相关工作与启发
- **vs C2C / LatentAlign**: 此前跨模型通信方案需要额外训练小型神经网络（Neural Fusers）或学习联合潜空间对齐，成本高且难以即插即用；本文证明在同家族匹配KV条件下，闭式岭回归无梯度即可达到极高保留率。
- **vs DroidSpeak**: DroidSpeak 仅能支持架构与超参数严格一致的同款微调变体之间共享 KV 缓存；本文突破了层数和参数规模差异的限制，支持跨尺度的 S→L 与 L→S 灵活双向迁移。
- **vs IAM**: IAM 仅迁移注意力权重分布图而不传输 KV 数值；本文直接迁移底层的 KV 缓存表征，完全解放了接收端模型的注意力计算开销。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次系统证明并利用同家族LLM跨模型KV Cache的闭式线性结构，提出免训练的RoPE解耦对齐机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大主流模型家族、六组跨尺度模型对、五项主流精度指标与PPL、消融实验、非线性拓展及误差子空间几何分析，极其详实。
- 写作质量: ⭐⭐⭐⭐⭐ 论证严密，从现象发现、闭式算法设计到误差理论剖析逻辑环环相扣，实验与理论解释高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 极大降低了大模型混合推理、动态路由与级联架构的Prefill冗余开销，具有极高的工业落地与系统优化价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CompactAttention: Accelerating Chunked Prefill with Block-Union KV Selection](https://papernotes.org/NeurIPS2026/llm_efficiency/compactattention_accelerating_chunked_prefill_with_block_union_kv_selection/)
- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[ICLR 2026\] QuoKA: Query-Oriented KV Selection for Efficient LLM Prefill](../../ICLR2026/llm_efficiency/quoka_query-oriented_kv_selection_for_efficient_llm_prefill.md)
- [\[NeurIPS 2026\] PatchKV: Weight-Space Compensation of KV Cache](https://papernotes.org/NeurIPS2026/llm_efficiency/patchkv_weight_space_compensation_of_kv_cache/)
- [\[ACL 2025\] RefreshKV: Updating Small KV Cache During Long-form Generation](../../ACL2025/llm_efficiency/refreshkv_updating_small_kv_cache_during_long-form_generation.md)

</div>

<!-- RELATED:END -->
