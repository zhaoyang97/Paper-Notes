---
title: >-
  [论文解读] OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation
description: >-
  [NeurIPS 2026][视频生成][长视频生成] 针对基于 Diffusion Transformer（DiT）的块级自回归长视频生成面临的局部偏置与记忆膨胀（Union Explosion）瓶颈，OmniMem 提出了显式全范围记忆检索框架，通过自适应窗口排除、查询共享检索与逐头离散访问，在仅增加 1.7% 显存的开销下使长视频动态度大幅提升 52.3%。
tags:
  - "NeurIPS 2026"
  - "视频生成"
  - "长视频生成"
  - "自回归视频生成"
  - "显式记忆检索"
  - "局部偏置消除"
  - "稀疏注意力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation

**会议**: NeurIPS 2026  
**arXiv**: [2605.30519](https://arxiv.org/abs/2605.30519)  
**论文**: [https://arxiv.org/abs/2605.30519](https://arxiv.org/abs/2605.30519)  
**代码**: [https://wuyushuwys.github.io/OmniMem](https://wuyushuwys.github.io/OmniMem)  
**领域**: 视频生成  
**关键词**: 长视频生成, 自回归视频生成, 显式记忆检索, 局部偏置消除, 稀疏注意力  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/](https://papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/)  

## 一句话总结
针对基于 Diffusion Transformer（DiT）的块级自回归长视频生成面临的局部偏置与记忆膨胀（Union Explosion）瓶颈，OmniMem 提出了显式全范围记忆检索框架，通过自适应窗口排除、查询共享检索与逐头离散访问，在仅增加 1.7% 显存的开销下使长视频动态度大幅提升 52.3%。

## 研究背景与动机
基于自回归（AR）扩散变换器（DiT）的视频生成框架已成为突破长视频时序生成限制的关键范式。然而，自回归生成随着生成块（chunk）数量的累积，KV 缓存呈线性爆炸式增长，带来了极高的计算与显存开销。现有的解决方案主要分为两类：一是丢弃远端 KV 状态的滑动窗口（SWA）或固定保留注意力池（Sink tokens）作为全局锚点；二是通过状态空间模型（SSM）或 3D 卷积编码器将历史状态压缩为紧凑的隐式表示。然而，滑动窗口容易导致目标身份漂移；固定 Sink 锚点虽然维持了身份，却会极度抑制动作动态，使长序列生成陷入重复动作的死锁；而隐式压缩则不可避免地丢失了保持长程一致性所必需的细粒度细节。

这种困境的核心矛盾在于：长视频既需要显式访问跨越长程的历史全分辨率细粒度特征，又必须在单步生成计算与显存占用上保持严苛的有界预算。将针对单 token 解码的稀疏注意力检索（如 Native Sparse Attention, NSA）引入到视频生成的块级自回归架构中，会遇到两个特有壁垒：其一是**局部偏置（Local Bias）**，由于视频帧间强烈的时空连续性、当前块（带噪潜变量）与邻近前序块（干净潜变量）之间的信噪比非对称性，以及块大小与 KV 块之间的粒度失配，基于压缩注意力的 Top-K 检索几乎完全被当前块附近的近邻块占据，丧失了长程检索能力；其二是**联合膨胀（Union Explosion）**，与单 token 解码不同，每个视频块包含数千个查询 token，且不同查询和不同注意力头（MHA）存在显著的检索模式发散，即便每个查询只检索少量块，跨查询与跨头的选中块并集依然迅速膨胀，使得 GPU 驻留显存与数据传输瞬间瘫痪。

针对上述两维阻碍，本文的切入点是解耦检索的物理候选范围，并在系统层面重构块级并集的显存排布。**核心 idea：通过自适应窗口排除（Adaptive Window Exclusion）强制显式检索跨越局部近邻检索长程细粒度历史，并结合查询组共享（Query-Shared KV Selection）与逐头离散访问（Per-Head Scattered KV Access），在维持稀疏计算的同时从根本上消除 Union Explosion。**

## 方法详解

### 整体框架
OmniMem 构建于因果 DiT 的块级自回归生成架构之上。针对当前生成的视频块查询 $Q$，模型并行维护三种互补的注意力分支：滑动窗口注意力（SWA）直接建模近邻局部上下文；压缩注意力（CMP）通过 2D 空间平均池化维护粗粒度的全局历史摘要；选择注意力（SLC）则基于压缩得分显式检索远端的高分辨率 KV 块。三路注意力的输出通过可学习的自适应门控权重进行融合：
$$o = \sum_{c\in\{\text{CMP}, \text{SLC}, \text{SWA}\}} g^c \cdot \text{Attn}(Q, K^c, V^c)$$

为使该检索范式在块级生成中实用且高效，OmniMem 在选择阶段引入自适应窗口排除以跳出局部偏置，在查询维度引入组内共享以收敛跨查询并集，并在底层构建二级 KV 缓存架构与基于指针表的逐头离散访问机制，避免构建跨头对齐的庞大张量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前块查询 Q 与历史 KV 缓存"] --> B["滑动窗口分支 SWA<br/>覆盖近邻局部块"]
    A --> C["压缩分支 CMP<br/>2D 空间池化全局粗粒度历史"]
    C --> D["自适应窗口排除<br/>剔除 SWA 覆盖候选块"]
    D --> E["查询共享检索<br/>相邻 G_q 查询组共享 Top-K"]
    E --> F["逐头离散访问<br/>指针表直接读取非连续高分辨率 KV"]
    B --> G["可学习门控融合"]
    C --> G
    F --> G
    G --> H["当前块潜变量去噪输出"]
```

### 关键设计

**1. 自适应窗口排除：强制跳出局部偏置并保障冷启动稳定性**  
在自回归视频 DiT 中，直接进行 Top-K 块检索时，压缩注意力得分往往被邻近时间步的 KV 块所主导。在典型的超参配置下，滑动窗口覆盖的块数量往往远超 Top-K 预算（例如窗口跨越 3 个块包含 234 个候选 KV 块，而 Top-K 通常仅设为 4 至 8），导致选择注意力退化为滑动窗口的重复计算，浪费了宝贵的稀疏检索带宽。自适应窗口排除将选择候选集约束在滑动窗口之外的真正远端历史：
$$\Omega_{\text{SLC}}^{(n)} = \begin{cases} \mathcal{H}^{(n)} \setminus \mathcal{W}^{(n)}, & \text{若 } |\mathcal{H}^{(n)} \setminus \mathcal{W}^{(n)}| \ge K \\ \mathcal{H}^{(n)}, & \text{其他情况} \end{cases}$$
该设计的精妙之处在于引入条件化排除机制：在视频生成初期，当滑动窗口外的有效历史块不足 $K$ 个时，若强行排除会导致选择注意力输入发生阶跃式剧烈突变，破坏多分支融合的稳定性；因此只有当窗口外历史累积达到阈值时才激活排除掩码，确保了训练与推理全阶段的平滑过渡。

**2. 查询共享检索：消除块内多查询发散造成的显存并集爆炸**  
单步块级生成同时处理 $S$ 个潜变量 token（通常 $S \approx 4000 \sim 5000$）。若每个查询 token 独立选择 Top-K 个历史块，在最坏情况下单个块所请求的历史块并集大小可达 $S \cdot K$，直接击穿 GPU 显存。考虑到视频在空间与时间维度具有强局部自相关性，相邻的查询 token 往往对历史上下文具有相似的检索偏好。OmniMem 将 $S$ 个查询划分为 $R = \lceil S / G_q \rceil$ 个邻近查询组，在组内对压缩注意力得分执行平均池化：
$$\bar{s}_{h, r, b} = \operatorname{AvgPool}_{q \in \mathcal{G}_r} s_{h, q, b}, \quad \mathcal{I}_{h, r}^{(n)} = \operatorname{TopK}_{b \in \Omega_{\text{SLC}}^{(n)}} \bar{s}_{h, r, b}$$
将跨查询的最坏并集上界从 $S \cdot K$ 严格压制至 $R \cdot K$（如组大小 $G_q=15$ 时检索多样性下降一个数量级）。更重要的是，组内统一选择极大地规则化了 GPU 访存，使得 Triton 稀疏算子能够以更大的密集 Tile 进行计算，显著提高 Tensor Core 的计算利用率。

**3. 逐头离散访问：指针表解耦多头差异与 GPU 物理常驻**  
在多头注意力（MHA）架构下，不同注意力头天然展现出分工特化：部分头专注于追踪远端锚点，部分头则捕获中间过渡。强行跨头共享检索会抹杀多头表达能力，但若独立检索，将各头选中的块并集拼接成跨头对齐的稠密张量，其显存占用将按 $M_{\text{merge}} \propto N_h |\bigcup_{h=1}^{N_h} \mathcal{U}_h^{(n)}|$ 膨胀，其中包含大量无效填充。OmniMem 引入逐头离散访问，建立二级缓存：一级为连续的全局压缩缓存，二级为按块存储的高分辨率 KV 列表。在 GPU 端仅构建轻量级的 int64 指针表 $\Pi_\ell$，直接将每个头选中的块索引映射为物理内存地址，由 Triton 算子通过在线 Softmax 逐指针直接读取非连续显存块：
$$M_{\text{scatter}} \propto \sum_{h=1}^{N_h} |\mathcal{U}_h^{(n)}|$$
在结合 CPU 卸载与 LRU 缓存置换机制时，未命中常驻显存的块被标记为 0 并异步重载，彻底消除了冗余跨头张量物化与无效 PCIe 传输。

### 一个完整示例
以生成 480P 分辨率视频块为例，每个视频块包含 3 帧、共 $S = 4680$ 个潜变量 token，KV 块大小设为 30（空间尺寸 $15 \times 2$）：
1. **压缩构建与窗口剔除**：历史已生成 10 个视频块，滑动窗口 $\mathcal{W}$ 覆盖最近 3 个块（计 468 个 KV 块）。当前可供选择的远端历史包含前 7 个块（计 1092 个 KV 块）。因 $1092 \ge K$（取 $K=4$），自适应窗口排除生效，候选池严格锁定在前 7 个块。
2. **组内检索与并集收敛**：$4680$ 个查询按 $G_q=15$ 划分为 $R = 312$ 个组。每个组通过组内平均得分选取 Top-4 个远端 KV 块。若无共享机制，极端情况下单头需访问高达 $4680 \times 4 = 18720$ 块次；组共享后单头最大并集被严格截断在 $312 \times 4 = 1248$ 块以内。
3. **指针映射与在线执行**：轻量级内核为每个注意力头分配选中的 int64 块物理地址填入指针表。若某远端块因 LRU 策略暂驻于 CPU pinned memory，系统触发异步 PCIe 预取；计算核心通过指针直接读取 GPU 上离散分布的 30 个 token 块，通过在线 Softmax 累加注意力输出，全程无需在显存中申请跨头对齐的合并缓冲区。

### 损失函数 / 训练策略
OmniMem 基于 Wan2.1-T2V-1.3B 基础模型，采用三阶段递进式训练流程：
1. **ODE 初始化微调**：在 VidProM 提示词集上加载基础权重并接入三分支记忆检索模块，门控参数采用正态分布初始化，以 $1 \times 10^{-5}$ 学习率、AdamW 优化器训练 10K 步，建立多分支协同基底；
2. **Self-Forcing 阶段**：以 $4 \times 10^{-7}$ 生成器学习率训练 600 步，缩小自回归展开时的训练-测试分布漂移（Train-Test Gap）；
3. **长视频微调**：遵循 LongLive 方案训练 500 步，强化模型长序列生成能力。全流程基于 4 节点 $\times$ 8 张 NVIDIA H100 GPU 开展。选择注意力前向与反向传播均由定制的 Triton 3.5.1 算子实现，保证训练与推理路径严格一致。

## 实验关键数据

### 主实验
在 60 秒长视频生成基准 VBench-Long 下，OmniMem 在配备 NVIDIA H100 的环境下与当前代表性的长视频生成方法进行了全面评测：

| 模型 | VRAM (GB) | 总评分 (Total) | 质量评分 (Quality) | 语义评分 (Semantic) | 主体一致性 (Subject) | 画面质量 (Imaging) | 动作动态度 (Dynamic) |
|---|---|---|---|---|---|---|---|
| SkyReels-V2 | 28.7 | 79.70 | 82.89 | 66.97 | 94.99 | 60.01 | 53.19 |
| RollingForcing | 25.3 | 82.46 | 84.34 | 74.95 | 94.97 | 72.22 | 47.64 |
| LongLive | 22.9 | 82.28 | 83.79 | 76.23 | 95.00 | 69.94 | 53.47 |
| MemFlow | 26.2 | 82.56 | 84.14 | 76.24 | 94.49 | 70.67 | 54.03 |
| **OmniMem** | **23.3** | **83.08** | **84.74** | **76.46** | **95.09** | **71.49** | **82.29** |

在多提示词（Multi-Prompt）切换的长视频生成评测中（6 段连续 10 秒提示词，共 100 组评测脚本），OmniMem 在维持极高一致性的同时表现出优异的指令依从性：

| 模型 | 画面质量 (IQ) | 主体一致性 (SC) | 背景一致性 (BC) | CLIP (0-10s) | CLIP (20-30s) | CLIP (50-60s) |
|---|---|---|---|---|---|---|
| LongLive | 71.94 | 97.09 | 96.08 | 27.51 | 25.67 | 24.78 |
| MemFlow | 71.44 | 97.78 | 96.51 | 27.35 | 25.79 | 24.67 |
| **OmniMem** | **73.85** | **97.72** | **96.55** | **27.43** | **26.03** | **24.99** |

### 消融实验

**1. 三路注意力分支贡献消融（20 秒视频生成设置）：**

| 配置分支 | 画面质量 (IQ) | 主体一致性 (SC) | 背景一致性 (BC) | CLIP 得分 | 说明 |
|---|---|---|---|---|---|
| SWA | 66.74 | 96.76 | 95.85 | 24.05 | 仅局部窗口，严重退化 |
| CMP + SWA | 69.31 | 97.89 | 96.80 | 24.89 | 粗粒度全局带来初步一致性 |
| SLC + SWA | 71.13 | 97.85 | 97.02 | 25.37 | 细粒度检索大幅提升质量与对齐 |
| **CMP + SLC + SWA** | **71.38** | **98.34** | **97.30** | **26.53** | 三路互补融合，效果最佳 |

**2. 自适应窗口排除大小与查询组大小消融：**

| 实验项 | 变体取值 | 画面质量 (IQ) | 主体一致性 (SC) | 背景一致性 (BC) | CLIP 得分 |
|---|---|---|---|---|---|
| **排除块数** | 0 块 (无排除) | 66.13 | 96.78 | 96.52 | 24.51 |
| | 1 块 | 68.95 | 97.77 | 96.58 | 24.67 |
| | 2 块 | 71.41 | 97.90 | 96.71 | 26.38 |
| | **3 块 (默认)** | **71.38** | **98.45** | **97.30** | **26.53** |
| **组大小 $G_q$** | 1 (无共享) | 71.43 | 98.52 | 97.24 | 26.47 |
| | **15 (默认)** | **71.38** | **98.45** | **97.30** | **26.53** |
| | 30 | 70.14 | 98.34 | 97.01 | 25.98 |
| | 60 | 69.52 | 98.26 | 96.93 | 24.80 |

### 关键发现
- **打破一致性与动态度的零和博弈**：以往长视频模型（如 LongLive、MemFlow）由于依赖固定 Sink 标记或受限记忆槽，动态度（Dynamic Degree）均被压制在 55 以下，长时展开出现明显的动作静止与重复循环；OmniMem 凭借细粒度按需检索将动态度跃升至 82.29（提升 52.3%），彻底摆脱了死锁循环。
- **显存与速度的可扩展性**：在 717 帧的长序列推理测试中，相比稠密全历史注意力，OmniMem 实现了 3.3 倍的显存节约与 2.7 倍的加速，且在显存占用上仅比纯滑动窗口+Sink 的 LongLive 高出 1.7%（23.3GB vs 22.9GB）。
- **查询共享与逐头独立的最佳平衡**：将查询组大小设为 15 可以在几乎零精度损失的前提下将查询端并集缩小 15 倍；而在头维度上，强行让 12 个注意力头共享检索会导致 CLIP 与画面质量全面骤降，证实了多头分工（部分追踪背景、部分捕捉前景动态）是长视频生成的根本属性。

## 亮点与洞察
- **跳出局部偏置的窗口排除法则**：明确揭示了视频自回归生成中局部偏置的三大成因（时空自相关、信噪比非对称性、块与 Token 粒度失配），通过直接在候选集中剔除 SWA 覆盖区，四两拨千斤地激活了远端检索潜力。
- **基于指针表的逐头离散访存体系**：不盲目把离散稀疏块拼装成对齐的显存大张量，而是通过 int64 指针表解耦逻辑索引与物理显存，配合定制 Triton 算子，在底层系统架构层面彻底驯服了 Union Explosion。
- **天然的零样本长时外推能力**：由于显式检索机制仅需对历史候选块动态重排序，模型展现出极强的长度泛化能力，仅在 5 秒片段上训练的权重即可无缝零样本外推生成 20 秒稳定连贯视频。

## 局限与展望
- **模型体量覆盖受限**：目前验证主要集中在 1.3B 规模的开源视频模型（Wan2.1-T2V-1.3B），更大规模模型（如 14B 参数）下的多头分工模式与检索开销尚待进一步拓展验证。
- **硬件内核通用性**：目前的稀疏前向与反向 Triton 算子主要针对 NVIDIA H100 架构进行了 Tile 填充与优化，在不同厂商或不同代际 GPU 上的计算利用率调优需要额外适配。

## 相关工作与启发
- **vs LongLive / RollingForcing**: 后者依赖预留固定的注意池标记（Attention Sinks）维持全局一致性，容易导致长序列动作僵死与重复循环；OmniMem 采用动态选择注意力，能够按需激活真正关键的历史片段，在维持主体一致性的同时大幅释放动作自由度。
- **vs MemFlow / VideoSSM**: 后者依赖额外的模块（如 SSM 或卷积结构）对历史 KV 进行隐式压缩存储，难免丢失局部高频细节；OmniMem 坚持全分辨率显式检索，通过指针表实现高性价比的原生特征直取。
- **vs Native Sparse Attention (NSA)**: NSA 主要针对单 token 解码的 LLM，且多依赖 GQA 共享键值；OmniMem 针对视频 DiT 块级并行查询与 MHA 架构，专门攻克了局部偏置与多头多查询 Union Explosion 难题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统剖析并彻底解决了块级自回归视频生成引入显式记忆检索时的局部偏置与 Union Explosion 瓶颈。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 60 秒长视频、多提示词切换、短视频质量以及多维细致的消融与系统吞吐评测，证据扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 论证脉络极度清晰，由浅入深层层递进，系统实现与理论推导（如 RoPE 排列等变性）完备严谨。
- 价值: ⭐⭐⭐⭐⭐ 为长视频生成与世界模型（World Models）的超长程一致性与高效显存架构提供了极具落地价值的标准范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] DynamicRad: Content-Adaptive Sparse Attention for Long Video Diffusion](https://papernotes.org/NeurIPS2026/video_generation/dynamicrad_content_adaptive_sparse_attention_for_long_video_diffusion/)
- [\[NeurIPS 2026\] Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory](advancing_narrative_long_video_generation_via_training-free_identity-aware_memor.md)
- [\[CVPR 2026\] Free-Lunch Long Video Generation via Layer-Adaptive O.O.D Correction](../../CVPR2026/video_generation/free-lunch_long_video_generation_via_layer-adaptive_ood_correction.md)
- [\[CVPR 2026\] OneStory: Coherent Multi-Shot Video Generation with Adaptive Memory](../../CVPR2026/video_generation/onestory_coherent_multi-shot_video_generation_with_adaptive_memory.md)
- [\[NeurIPS 2026\] PermaVid: Consistent Video Generation Across Edits via Disentangled Context Memory](https://papernotes.org/NeurIPS2026/video_generation/permavid_consistent_video_generation_across_edits_via_disentangled_context_memor/)

</div>

<!-- RELATED:END -->
