---
title: "Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion"
date: 2026-10-30
description: "Focused Forcing 提出一种无需训练的内容感知逐帧 KV 缓存压缩方法，针对自回归视频扩散中多帧块内上下文需求差异与注意力和相对时序距离耦合的问题，结合逐帧注意力打分与历史帧多样性打分，并通过头重要性自适应分配 KV 预算，在保持甚至提升视频质量的同时实现最高 1.48× 端到端加速。"
tags:
  - 视频生成
  - 自回归视频扩散
  - KV Cache压缩
  - 训练无关加速
  - 内容感知选择
  - 扩散模型推理加速
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion

**会议**: NeurIPS 2026  
**arXiv**: [2605.18346](https://arxiv.org/abs/2605.18346)  
**代码**: [https://github.com/sjtu-caipl/focused-forcing](https://github.com/sjtu-caipl/focused-forcing)  
**领域**: 视频生成  
**关键词**: 自回归视频扩散, KV Cache 压缩, 内容感知选择, 逐帧历史检索, 变长 FlashAttention  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/](https://papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/)  

## 一句话总结

Focused Forcing 提出了一种无需训练的细粒度 KV 缓存压缩方案，通过解耦并联合注意力与多样性打分实现逐帧历史帧选择，并基于分布匹配损失自适应分配注意力头预算，在多种自回归视频生成范式下达成最高 1.48× 端到端加速且画质更优。

## 研究背景与动机

自回归视频扩散模型通过因果时空建模与键值（KV）缓存机制，为长时序、流式以及交互式视频生成提供了极具扩展性的技术路径。然而，随着视频生成时序窗口的持续推进，累积的历史帧 KV 缓存呈线性剧烈扩张，导致去噪过程中自注意力操作的显存占用和计算延迟急剧上升。为了在有限的显存与算力约束下维持长视频连续生成，现有方法通常采用滑动窗口、Rolling-KV 丢弃、注意力槽（Attention Sinks）或基于注意力权重的粗粒度缓存剪枝策略。

然而，现存的 KV 缓存压缩策略在自回归视频扩散场景下存在显著的颗粒度失配与结构性盲区。首先，多数现有方案在块级生成（Chunk-wise generation）时，对同一个 Chunk 内生成的所有帧采用统一共享的历史检索决策；但实际上，当前块内早晚生成的不同帧所依赖的时间上下文高度分化。其次，在引入旋转位置编码（RoPE）的因果架构中，注意力打分不仅反映语义相关性，而且高度敏感于查询帧与历史帧之间的相对时序距离，仅凭注意力打分容易误删具有独特内容且距离较远的关键历史帧。最后，注意力各头在生成质量退化上的敏感度极不均匀，现有的均等切分或启发式分配缺乏精确且统一的重要性衡量准则。

针对上述瓶颈，本文的核心切入点是将长视频自回归的 KV 压缩重构为细粒度、双重维度的内容与结构自适应分配问题。**核心 idea：通过逐生成帧分别筛选历史上下文，将注意力相关性与历史 Key 的特征多样性打分线性融合以克服时序衰减偏差，并借助无条件与条件分布匹配梯度（DM Loss）量化每个注意力头的关键程度以自适应分配 KV 预算，最后由变长 FlashAttention 无缝高效执行。**

## 方法详解

### 整体框架

Focused Forcing 的整体处理流程分为离线头重要性评估与在线逐帧细粒度注意力计算两个核心阶段。在离线阶段，算法在小规模去噪轨迹上对每个网络层的各个注意力头分别执行屏蔽扰动，以分布匹配损失（Distribution Matching Loss, DM Loss）定量衡量该头失效对去噪质量分布造成的退化程度，并依据指数变换曲线将连续重要性映射为离散的头专属 KV 容量预算表 $\Pi_{\mathrm{KV}}$。在在线视频去噪与生成阶段，面对当前生成块的查询帧集合，算法在每层每个注意力头内独立计算查询帧与历史候选帧的池化注意力打分，同时计算历史帧 Key 特征相对于全局平均 Key 的余弦多样性打分；两者标准化后按预定权重加权融合，并在对应头的预算上限内执行 Top-K 挑选；最后，由于不同查询帧和不同头选出的历史长度不规则，系统利用变长 FlashAttention（Variable-Length FlashAttention）进行内存连续打包与高效稀疏注意力计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离线阶段：各注意力头单头屏蔽去噪"] --> B["基于 DM Loss 评估头重要性<br/>映射离散容量得到头预算表"]
    B --> C["在线阶段：输入当前 Chunk 查询帧与历史 KV 缓存"]
    C --> D["逐查询帧注意力与历史 Key 多样性打分<br/>加权融合并截取 Top-K 历史帧"]
    D --> E["变长 FlashAttention 打包并行计算<br/>不规则 KV 长度高效前向传播"]
    E --> F["输出去噪隐空间特征并迭代推进自回归生成"]
```

### 关键设计

**1. 基于 DM Loss 评估头重要性：以生成分布退化量为导向的非均等预算分配**

传统稀疏注意力大多对所有头分配相同的缓存配额，或者简单按头维度的注意力方差做启发式分配，无法直接量化各注意力头对去噪生成质量的实际贡献。针对这一问题，Focused Forcing 引入扩散模型专用的分布匹配损失（Distribution Matching Loss, $\mathcal{L}_{\mathrm{DM}}$）作为头重要性的代理评估指标。具体而言，对于第 $\ell$ 层第 $h$ 个注意力头构成的元组 $m=(\ell, h)$，在小规模样本和去噪时步下，将该头的输出置零遮蔽并执行单步前向传播，得到受扰动的隐状态轨迹 $\tilde{\mathbf{z}}^{(m)}$。随后，利用假样本与真样本评分函数的差异构建代理梯度：
$$g_{\mathrm{DM}}(x_t, t) = w_t \alpha_t (s_{\mathrm{fake}}(x_t, t) - s_{\mathrm{real}}(x_t, t))$$
通过真实条件与无条件预测并结合无分类器引导（CFG）计算加权梯度偏差，以此量化头重要性 $I_m$。最后将标准化后的重要性得分通过曲率超参数 $\gamma$ 映射为离散历史帧预算：
$$b_m = \mathrm{round}\left(b_{\min} + \hat{I}_m^\gamma (b_{\max} - b_{\min})\right)$$
实验显示注意力头的 DM Loss 呈现高度长尾分布，重要性分配机制确保了对视频动态连贯性敏感的少数关键头能够保留充足的历史帧，而冗余头被积极压缩。

**2. 逐查询帧注意力与历史 Key 多样性打分：内容感知与时序解耦的历史筛选机制**

在因果自回归视频扩散中，一个 Chunk 内往往包含多帧（如 $F_q = 3$ 帧）。现有方法为整个 Chunk 统一截取固定历史，忽视了块内各帧因运动推移而对历史帧产生的差异化注意偏好；同时，由于时间维因果旋转位置编码（Causal RoPE）的存在，时序内积项本质上是相对时序距离 $\Delta t = t_k - t_q$ 的显式三角函数，导致物理距离较远但语义关键的历史帧其注意力分值被系统性压制。为了消除这一偏差，Focused Forcing 首先将帧内 Token 划分为 $P$ 个组进行空间池化，计算每个查询帧 $q_f$ 与候选历史帧 $k_f$ 在指定头上的均值注意力得分 $A_{b, q_f, h, k_f}$ 并沿历史维度标准化；随后，针对历史帧 Key 特征 $K^{(k_f)}$ 计算全局历史平均表示 $\bar{K}^{\mathrm{mean}}$，以余弦相似度的相反数定义特征多样性得分：
$$D_{b, h, k_f} = - \frac{1}{L} \sum_{l=1}^L \left\langle \frac{K^{(k_f)}_{b,l,h}}{\|K^{(k_f)}_{b,l,h}\|_2 + \epsilon}, \frac{\bar{K}^{\mathrm{mean}}_{b,l,h}}{\|\bar{K}^{\mathrm{mean}}_{b,l,h}\|_2 + \epsilon} \right\rangle$$
最终对标准化后的注意力分值与多样性分值以权重 $\lambda$ 进行凸组合：
$$S_{b, q_f, h, k_f} = \lambda \tilde{A}_{b, q_f, h, k_f} + (1 - \lambda) \tilde{D}_{b, q_f, h, k_f}$$
在为每个头保留锚点帧（Anchor Frame）和邻近生成帧后，依据综合得分 $S$ 在分配预算 $b_{\ell,h}$ 内动态选出最具独特性和语义相关性的历史帧。

**3. 变长 FlashAttention 打包并行计算：解决非规则张量计算开销的高效算子调度**

逐帧且逐头的不规则历史选择使得保留的 Key-Value 序列长度各不相同，若采用填充对齐（Padding）方式在 GPU 上执行密集计算，将完全抵消稀疏选择所带来的内存与算力节约。为了解决这一问题，Focused Forcing 引入了变长 FlashAttention（Variable-Length FlashAttention）。算法将每一个查询帧和注意力头视为一个独立计算单元，将当前查询特征与挑选出的非规则历史 KV 张量沿 Token 维度紧凑拼合成一维连续内存布局 $Q_{\mathrm{pack}}, K_{\mathrm{pack}}, V_{\mathrm{pack}}$，并构建对应的累积边界指针数组 $\mathrm{cu\_q}$ 和 $\mathrm{cu\_k}$。底层的 FlashAttention 内核利用这些累积偏移直接对有效 Token 块进行分块（Tiling）IO 感知自注意力计算，完全避免对无用历史帧的浮点乘加和全局显存搬运。计算完成后，输出张量沿着原始块布局原路写回，既保留了细粒度选择所带来的灵活性，又将注意力阶段的理论计算量降至密集注意力的 25.9%。

## 实验关键数据

### 主实验

在权威长视频生成基准 VBench-Long（基于 MovieGen 扩展的 128 条长提示词，生成 486 帧、16 FPS、832×480 分辨率约 30 秒视频）上，Focused Forcing 分别集成至多种代表性自回归扩散底座，并在 8 卡 NVIDIA A100 环境下对比基线性能。

| 方法 / 架构 | 生成延迟 (s) | 端到端加速比 | 视觉质量 (Visual Quality) | 动态程度 (Dynamic Degree) | 主体一致性 | 背景一致性 | 运动平滑度 | 文本对齐度 |
|---|---|---|---|---|---|---|---|---|
| NOVA | 2558.21 | 1.00× | 66.56 | 34.08 | 90.15 | 93.35 | 98.81 | 24.63 |
| SkyReels-V2 | 1244.40 | 1.00× | 75.38 | 38.22 | 96.93 | 96.15 | 98.68 | 27.54 |
| MAGI-1 | 6740.65 | 1.00× | 74.87 | 39.10 | 97.29 | 96.53 | 99.10 | 29.41 |
| CausVid | 61.69 | 1.00× | 77.85 | 48.61 | 97.88 | 96.82 | 98.08 | 27.19 |
| **Self Forcing** (基线) | 78.06 | 1.00× | 76.58 | 41.55 | 96.61 | 96.17 | 98.27 | 28.03 |
| **+ Focused Forcing (Ours)** | **53.90** | **1.45×** | **80.00** | **61.39** | 95.84 | 95.49 | 98.04 | **28.75** |
| LongLive (基线) | 90.06 | 1.00× | 76.18 | 35.42 | 97.60 | 96.36 | 98.90 | 29.06 |
| **+ Focused Forcing (Ours)** | **68.60** | **1.31×** | **77.91** | **46.03** | 96.26 | 95.79 | 98.30 | **29.40** |
| Rolling Forcing (基线) | 83.35 | 1.00× | 75.71 | 29.67 | 97.88 | 96.47 | 98.77 | 28.85 |
| **+ Focused Forcing (Ours)** | **58.20** | **1.43×** | **77.97** | **50.03** | 96.21 | 95.40 | 97.91 | **28.99** |
| Causal Forcing (基线) | 77.99 | 1.00× | 84.40 | 94.05 | 95.66 | 94.34 | 97.56 | 26.80 |
| **+ Focused Forcing (Ours)** | **52.68** | **1.48×** | **84.81** | **97.77** | 94.53 | 94.11 | 96.63 | **28.27** |

在以 Chunk-wise Self Forcing 为骨架的模型加速对比实验中，Focused Forcing 与现有的主流稀疏化与压缩方案进行了横向对标：

| 加速方法 | 注意力延迟 (s) | 注意力加速比 | 生成延迟 (s) | 端到端加速比 | 时序质量 | 帧级质量 | 综合视觉质量 | 文本对齐度 |
|---|---|---|---|---|---|---|---|
| Self Forcing (原始密集) | 37.29 | 1.00× | 78.06 | 1.00× | 83.15 | 63.44 | 76.58 | 28.03 |
| + Attention Sink | 37.15 | 1.00× | 78.07 | 1.00× | 86.46 | 64.68 | 79.20 | 28.42 |
| MonarchRT | 33.13 | 1.13× | 72.61 | 1.08× | 85.95 | 64.04 | 78.65 | 29.24 |
| TaylorSeer | 29.77 | 1.25× | 68.88 | 1.13× | 85.67 | 64.38 | 78.57 | 28.85 |
| Dummy Forcing | 13.35 | 2.79× | 53.64 | 1.46× | 84.79 | 65.55 | 78.38 | 28.57 |
| **Focused Forcing (Ours)** | **13.48** | **2.77×** | **53.90** | **1.45×** | **87.69** | **64.61** | **80.00** | **28.75** |

### 消融实验

针对头预算范围 $(b_{\min}, b_{\max})$、注意力权重 $\lambda$ 以及头预算分配策略的系统消融实验结果如下：

| 消融维度 / 设置 | 注意力延迟 (s) | 注意力加速比 | 端到端生成延迟 (s) | 视觉质量 | 动态程度 | 文本对齐度 | 实验说明 |
|---|---|---|---|---|---|---|---|
| 原始 Self Forcing | 37.29 | 1.00× | 78.06 | 76.58 | 41.55 | 28.02 | 未经压缩的基线基准 |
| 预算 $(b_{\min}, b_{\max}) = (4, 6)$ | 11.42 | 3.27× | 52.11 | 74.67 | - | 29.44 | 过度压缩历史导致画质大幅下滑 |
| 预算 $(b_{\min}, b_{\max}) = (4, 9)$ | 12.84 | 2.90× | 53.26 | 79.71 | - | 29.19 | 激进但画质良好 |
| **预算 $(b_{\min}, b_{\max}) = (4, 12)$ (默认)** | **13.48** | **2.77×** | **53.90** | **80.00** | **61.39** | **28.75** | 质量与加速的最佳平衡点 |
| 预算 $(b_{\min}, b_{\max}) = (8, 15)$ | 19.30 | 1.93× | 59.75 | 78.38 | - | 28.58 | 保守配额，加速收益边际收敛 |
| 纯多样性打分 ($\lambda = 0.0$) | - | - | - | 77.66 | 51.95 | 28.91 | 仅选差异帧，缺乏直接注意力指导 |
| **平衡打分 ($\lambda = 0.5$) (默认)** | - | - | - | **80.00** | **61.39** | **28.75** | 注意力相关性与内容独特性互补最佳 |
| 纯注意力打分 ($\lambda = 1.0$) | - | - | - | 79.31 | 56.75 | 28.75 | 受 RoPE 时序压制影响，画质次优 |
| 预算分配：均等分配 $(8, 8)$ | - | - | - | 78.85 | 53.28 | 28.53 | 未利用头非均匀重要性，画质受限 |
| 预算分配：反向分配 $(4, 12)$ 逆序 | - | - | - | 较差 | - | - | 重要头配小预算，造成严重质量坍塌 |

### 关键发现

- **加速同时画质反常提升**：在 Self Forcing、LongLive 和 Rolling Forcing 上集成 Focused Forcing 后，视觉质量全面提升（如 Self Forcing 从 76.58 跃升至 80.00，动态程度从 41.55 暴涨至 61.39）。这证明自回归长视频生成在未压缩时，累积的大量相似冗余历史帧在密集注意力机制中形成了注意力分散与噪声累积，去除内容高度重复的帧反而能强化模型对关键动态变化特征的捕捉。
- **注意力与多样性不可偏废**：将 $\lambda$ 从 0.0 调节至 1.0 的过程中，视觉质量呈现先升后降的倒 U 型趋势，$\lambda=0.5$ 处达到峰值 80.00。纯多样性只关注运动区域而缺乏语义对齐，纯注意力容易深陷近期静态帧的局部注意陷阱，两者结合是长程连贯生成的关键。
- **注意力头异质性极其明显**：消融表 5 证实，在相同平均预算下，基于 DM Loss 的正向梯度分配显著胜过均等分配与随机分配，证明长程因果去噪任务中各注意头的专业分工差异巨大，重点保护少数核心头即可稳固全局质量。

## 亮点与洞察

- **精巧的时序偏差矫正机制**：敏锐地揭示并数学证明了因果 RoPE 使得注意力 Logit 成为相对时基距离 $\Delta t$ 的周期三角函数，从而导致传统单凭注意力打分会产生严重的近邻偏好与远距离关键帧误剪。引入历史 Key 的特征余弦多样性打分作为正则项，低成本破除了位置编码带来的时序近视。
- **无需训练的头级分布匹配代理评估**：创造性地将原本用于扩散模型单步蒸馏的 Distribution Matching Loss 引入无训练注意力头重要性打分，以实际去噪向量场的偏离程度作为金标准，彻底取代了依靠注意力激活幅度或熵值的人工启发式规则。
- **细粒度与变长算子的工程闭环**：不仅停留在理论上的“逐帧逐头非对称历史选择”，而且通过变长 FlashAttention（cu_seqlens）将离散碎片化的显存张量打包成紧凑内存流，以仅占单层 162.86 MiB 的临时缓冲区代价实现了端到端 1.45×–1.48× 的硬件加速。

## 局限与展望

- **作者承认的局限**：目前 Focused Forcing 在所有实验中采用了一组经验固定的超参数边界（如 $b_{\min}=4, b_{\max}=12, \lambda=0.5$），并未针对不同模型尺度、生成分辨率或延迟严苛程度进行动态自适应调节；此外，在不同 GPU 硬件架构和底层算子支持度下，变长 FlashAttention 带来的硬件加速比存在一定波动。
- **潜在的研究边界**：离线评估的头重要性假设各头在整个 30 秒生成轨迹中的功能角色保持恒定，但长视频中若发生镜头剧烈切换或大幅度语义场景变迁，各注意头的重要性权重可能存在动态演化，未来可探索在线轻量自适应调节预算。
- **改进与拓展思路**：可以将该框架拓展至双向与自回归混合的更大型视频生成基础模型（如 Wan 2.1、HunyuanVideo 1.5），并将内容感知选择从帧级别推进至更加自适应的空间 Token 簇级别。

## 相关工作与启发

- **vs Dummy Forcing**：Dummy Forcing 主要在注意力头维度进行激进的二值化裁剪或固定分配，忽视了同一 Chunk 内不同生成帧对历史上下文的差异化需求，且缺乏多样性矫正。Focused Forcing 实现了查询帧级、头级以及内容多维度的全方位自适应，在取得相近极限加速的同时综合画质由 78.38 显著提升至 80.00。
- **vs Relax Forcing**：Relax Forcing 将历史显存粗略划分为 Sink、History 和 Tail 等宏观语义槽位，并动态维护帧槽，但其内部计算仍建立在粗粒度的时间区域级别。Focused Forcing 则深入注意力机制底层，解耦相对时基 RoPE 引起的打分偏差，具有更通用的即插即用特性。
- **vs TaylorSeer / MonarchRT**：TaylorSeer 采用泰勒展开式预测未来步激活以跳过计算，MonarchRT 采用固定的多项式结构稀疏模式。相较之下，Focused Forcing 专攻自回归自注意力的因果时序膨胀瓶颈，完全不依赖步骤间特征相似性假设，在端到端加速与长视频运动平滑度上均展现出明显优势。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示自回归视频中块内逐帧上下文差异与 RoPE 时序偏差，并以无训练方式构建统一解耦框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 种自回归底座、主流加速基线、详尽的 VBench-Long 定量评测与深入的层级消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述深刻，数学证明与图示严谨清晰，系统架构与工程落地闭环完整。
- 价值: ⭐⭐⭐⭐⭐ 极其契合当前流式、长程视频生成与世界模型向端侧部署和低延迟交互演进的工业需求。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Dynamics-Aware Sparse Attention for Efficient Autoregressive Video Diffusion](https://papernotes.org/NeurIPS2026/video_generation/dynamics_aware_sparse_attention_for_efficient_autoregressive_video_diffusion/)
- [\[CVPR 2026\] Content-Aware Dynamic Patchification for Efficient Video Diffusion](../../CVPR2026/video_generation/content-aware_dynamic_patchification_for_efficient_video_diffusion.md)
- [\[ECCV 2026\] Ring Forcing: Towards Precise Long-Term Memory for Autoregressive Video Diffusion](https://papernotes.org/ECCV2026/video_generation/ring_forcing_towards_precise_long-term_memory_for_autoregressive_video_diffusion/)
- [\[ECCV 2026\] Direct Autoregressive Diffusion Distillation via Error-aware Causal Pretraining](https://papernotes.org/ECCV2026/video_generation/direct_autoregressive_diffusion_distillation_via_error-aware_causal_pretraining/)
- [\[NeurIPS 2026\] Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://papernotes.org/NeurIPS2026/video_generation/q-arvd_quantizing_autoregressive_video_diffusion_models/)

</div>

<!-- RELATED:END -->
