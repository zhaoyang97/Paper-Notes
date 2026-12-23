---
title: >-
  [论文解读] PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers
description: >-
  [NeurIPS 2026][图像生成][Transformer] 针对传统块稀疏注意力在高稀疏度下直接截断非关键块导致生成质量骤降的问题，PISA 提出一种免训练的分段稀疏注意力机制，对关键块精确计算、对海量非关键块通过混合阶泰勒展开进行高效近似，并在统一的在线 Softmax 框架内无缝融合，在 Wan2.1、Hunyuan-Video 与 FLUX 上实现 1.2×–2.57× 的端到端无损加速。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "Transformer"
  - "稀疏注意力"
  - "分段近似"
  - "泰勒展开"
  - "免训练加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers

**会议**: NeurIPS 2026  
**arXiv**: [2602.01077](https://arxiv.org/abs/2602.01077)  
**代码**: [https://github.com/xie-lab-ml/piecewise-sparse-attention](https://github.com/xie-lab-ml/piecewise-sparse-attention)  
**领域**: 图像生成  
**关键词**: 扩散Transformer, 稀疏注意力, 分段近似, 泰勒展开, 免训练加速  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/](https://papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/)  

## 一句话总结
针对传统块稀疏注意力在高稀疏度下直接截断非关键块导致生成质量骤降的问题，PISA 提出一种免训练的分段稀疏注意力机制，对关键块精确计算、对海量非关键块通过混合阶泰勒展开进行高效近似，并在统一的在线 Softmax 框架内无缝融合，在 Wan2.1、Hunyuan-Video 与 FLUX 上实现 1.2×–2.57× 的端到端无损加速。

## 研究背景与动机
扩散 Transformer（Diffusion Transformers, DiTs）已成为高保真图像与视频生成的核心基础架构，但随着生成分辨率迈向 2K/4K 以及视频帧数的显著增加，序列长度呈现爆炸式增长，自注意力机制二次方的时间与显存复杂度成为了推理阶段最严峻的效率瓶颈。为了打破这一计算屏障，近期工作大量探索了块稀疏注意力（Block Sparse Attention），通过静态先验或动态路由仅对部分关键键值块进行注意力计算。

然而，现存的稀疏加速范式面临着难以调和的矛盾：传统的“保留或丢弃”（keep-or-drop）硬截断策略会在高稀疏度下强行丢弃长尾块信息，打破全局上下文并引起严重的视觉模糊与闪烁，同时在较短序列（如 4K tokens）上缺乏加速收益；而采用线性注意力或简单加法混合（如 $\bm{O}_{\text{sparse}} + \bm{O}_{\text{linear}}$）的混合注意力方案则彻底破坏了预训练模型固有的 Softmax 权重归一化分布，无法直接复用开源权重，必须承受昂贵的重训练成本。

通过对预训练 DiT 模型非关键块注意力分数的统计分析，作者发现非关键块在 Softmax 前的得分呈现以零或负值为中心的对称平稳分布，具备极高的局部数学可近似性。**核心 idea：打破传统的“保留或丢弃”范式，提出“精确或近似”（exact-or-approximate）的分段稀疏注意力机制（PISA），在统一的在线 Softmax 内部同时执行关键块精确计算与非关键块泰勒展开近似，以极低硬件开销覆盖全注意力跨度。**

## 方法详解

### 整体框架
PISA 的核心理念是将注意力计算视为分段（Piecewise）过程。对于输入序列划分为块大小为 $B$ 的查询、键与值矩阵，给定查询向量，键值块被划分为经过动态路由选出的关键块集合 $\mathcal{S}_i$ 与非关键长尾块集合 $\mathcal{U}_i$。PISA 并不丢弃 $\mathcal{U}_i$，而是利用以块质心为展开点的泰勒级数对未选中的块进行低阶近似，并将精确分支与近似分支统一推导进同一个在线 Softmax 的分子与分母中。

为了消除逐块一阶泰勒展开带来的显存访存瓶颈，PISA 进一步设计了混合阶近似（零阶逐块聚合 + 全局共享一阶修正），并通过软硬件协同的单算子融合 Kernel 在 SRAM 中流水线式流水完成计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Q, K, V 序列<br/>划分尺寸为 B 的块"] --> B["准备阶段：统计量预计算与路由<br/>预计算块均值、值求和与全局协方差 H"]
    B --> C["协方差感知块路由<br/>结合语义得分与协方差范数选择关键块 S_i"]
    C --> D["阶段1：关键块精确稀疏计算<br/>加载 S_i 块至 SRAM 计算标准 Attention 并更新运行统计量"]
    D --> E["阶段2：长尾块零阶分组近似<br/>分组流式加载聚合向量，列掩码排除 S_i 并累加尾部分子分母"]
    E --> F["阶段3：全局一阶增量注入<br/>利用全局统计量 H 单次矩阵乘法完成一阶修正"]
    F --> G["统一在线归一化输出 O<br/>除以联合分母恢复完整无损分布"]
```

### 关键设计

**1. 统一在线 Softmax 内部的分段注意力量化：避免加法混合破坏归一化**
现有混合架构（如 SLA）通常将稀疏注意力输出与线性注意力输出进行显式外挂相加，直接违背了注意力权重的加权求和归一化条件。PISA 将近似直接内化到 Softmax 的分子与分母中。对任意查询向量 $\bm{q}_t$，将键值块划分为关键集合 $\mathcal{S}_i$ 与未选集合 $\mathcal{U}_i$。未选块 $j \in \mathcal{U}_i$ 围绕块中心键 $\bar{\bm{k}}_j = \frac{1}{B} \sum_{n=1}^B \bm{k}_{j,n}$ 进行一阶泰勒展开，展开中心标量为 $\alpha_{t,j} = \exp(\bm{q}_t \bar{\bm{k}}_j^{\top})$。由此得到统一归一化输出：
$$\bm{o}_t = \frac{\mathcal{N}_t}{\mathcal{D}_t}, \quad \mathcal{D}_t = \sum_{j \in \mathcal{S}_i} \sum_{n=1}^B \exp(\bm{q}_t \bm{k}_{j,n}^{\top}) + \sum_{j \in \mathcal{U}_i} B \cdot \exp(\bm{q}_t \bar{\bm{k}}_j^{\top})$$
由于中心化差值满足 $\sum_{n=1}^B (\bm{k}_{j,n} - \bar{\bm{k}}_j) = \mathbf{0}$，分母中的一阶泰勒修正项恰好精确对消为零，分母仅需累加零阶项即可保持严格的概率质量守恒；而分子 $\mathcal{N}_t$ 则完整保留关键块精确项、未选块零阶聚合项与未选块一阶修正项，在免微调前提下精准还原预训练注意力的原始数值尺度。

**2. 混合阶近似与全局统计量折叠：解决一阶展开的访存瓶颈**
虽然逐块一阶泰勒展开具有线性计算复杂度，但在硬件实现上面临严重的 Memory-bound 瓶颈：每个未选块 $j \in \mathcal{U}_i$ 都拥有独立的外积矩阵 $\bm{H}_j = \sum_{n=1}^B (\bm{k}_{j,n} - \bar{\bm{k}}_j)^{\top} \bm{v}_{j,n} \in \mathbb{R}^{d \times d}$，且各自需要乘以查询相关的标量权重，在 SRAM 与 HBM 之间流式搬运这些矩阵会导致极低的算术强度。为此，PISA 提出了混合阶近似策略：零阶项仍保持逐块计算以捕捉空间变化，一阶项则在所有未选块上进行全局池化。考虑到琴生不等式（Jensen's Inequality）会导致直接在全局质心处展开大幅低估一阶斜率，PISA 将扩展系数定义为各块局部斜率的均值，并将块依赖矩阵的平均近似为全局静态统计量 $\bar{\bm{H}} = \frac{1}{N} \sum_{j=1}^N \bm{H}_j$。最终分子的计算公式优雅化简为：
$$\mathcal{N}_t = \sum_{j \in \mathcal{S}_i} \sum_{n=1}^B \exp(\bm{q}_t \bm{k}_{j,n}^{\top}) \bm{v}_{j,n} + \sum_{j \in \mathcal{U}_i} \alpha_{t,j} \Big(\sum_{n=1}^B \bm{v}_{j,n}\Big) + \bm{q}_t \bar{\bm{H}} \sum_{j \in \mathcal{U}_i} \alpha_{t,j}$$
其中全局统计量 $\bar{\bm{H}}$ 在前向传播开始前单次遍历即可预计算完成，在实际计算时每个查询块仅需进行一次 $O(B \cdot d^2)$ 的矩阵相乘即可注入一阶梯度修正，消除了流式传输外积矩阵的全部访存开销。

**3. 协方差感知动态路由：基于理论误差上界指导块选择**
传统的动态稀疏路由仅依靠降采样注意力得分（如 $\bm{q}_t \bar{\bm{k}}_j^{\top}$）进行 Top-K 挑选，但误差分析表明，泰勒展开的逼近误差不仅受注意力得分大小影响，还严格受制于块内键值特征的协方差异质性 $M_j = \|\bm{H}_j - \bar{\bm{H}}\|_2$。若某个块注意力得分中等但内部特征方差极高，直接近似会带来严重的局部失真。PISA 基于误差界推导出协方差感知的块选择准则：
$$\text{Score}_{t,j} = \text{Softmax}\left(\frac{\bm{q}_t \bar{\bm{k}}_j^{\top}}{\sqrt{d}} + \log(M_j + \epsilon)\right)$$
该机制将语义相似度与内部协方差扰动统一纳为路由优先级，确保高方差复杂块与高语义响应块优先进入精确计算集合 $\mathcal{S}_i$，而将内部平滑均匀的块交由泰勒展开近似，从而将全注意力逼近误差压制到理论极小值。

**4. 软硬件协同的分段融合算子：零气泡单内核流水线执行**
为了将理论加速比切实转化为硬件墙上时钟加速，PISA 设计了单内核四阶段融合 GPU Kernel（Fused Kernel）。首先在准备阶段预计算块均值与全局统计量 $\bar{\bm{H}}$；在主内核中，每个 Thread Block 处理一个查询块 $\bm{Q}_i$，分三阶段流水执行：Phase 1 仅加载选中的 $\mathcal{S}_i$ 块进行标准 SRAM 在线 Softmax 计算，维护局部最大值 $m_i$ 与归一化因子 $\ell_i$；Phase 2 将预聚合的长尾向量按组（Group size $C$）合并加载，利用列级动态掩码屏蔽掉 $\mathcal{S}_i$ 中的对应列，以极高吞吐流式累加零阶项并同步记录尾部权重总和 $\ell_i^{\text{tail}}$；Phase 3 在最终归一化前，单次读取预计算的全局统计量 $\bar{\bm{H}}$，计算 $\bm{R}_i = \text{diag}(\ell_i^{\text{tail}}) (\bm{Q}_i \bar{\bm{H}}) / L$，与累计输出相加后统一除以总分母。整个流程全在 SRAM 内完成，完全无需写回全局显存。

## 实验关键数据

### 主实验
在代表性视频生成模型 Wan2.1（1.3B 与 14B）和 Hunyuan-Video（13B）以及图像生成模型 SD 3.5 和 FLUX.1 上进行了系统评测。在视频生成任务中，PISA 在约 87.5% 的高稀疏度下显著超越 SpargeAttn 与 SVG2，不仅速度更快，而且在 VBench 生成质量指标上全面领先，甚至超越了 Dense Full Attention 基线。

| 模型与任务 | 稀疏度 | VBench I.Q.↑ | VBench A.Q.↑ | SSIM↑ | PSNR↑ | LPIPS↓ | 端到端耗时↓ | 加速比↑ |
|---|---|---|---|---|---|---|---|---|
| **Wan2.1-1.3B (480P)** | | | | | | | | |
| Dense-Attn | 0.00% | 66.09 | 60.79 | – | – | – | 98 s | 1.00× |
| SpargeAttn | 87.5% | 64.89 | 58.66 | 0.761 | 20.75 | 0.138 | 51 s | 1.92× |
| SVG | 87.5% | 64.01 | 58.83 | 0.806 | 22.14 | 0.121 | 55 s | 1.78× |
| SVG2 | 87.1% | 64.51 | 59.09 | 0.809 | 22.85 | 0.104 | 62 s | 1.58× |
| **PISA (Ours)** | **87.5%** | **65.94** | **60.03** | **0.800** | **22.62** | **0.111** | **48 s** | **2.04×** |
| **Wan2.1-14B (720P)** | | | | | | | | |
| Dense-Attn | 0.00% | 67.71 | 63.08 | – | – | – | 1564 s | 1.00× |
| SpargeAttn | 87.5% | 67.11 | 62.72 | 0.766 | 21.47 | 0.144 | 844 s | 1.85× |
| SVG2 | 87.1% | 66.97 | 61.92 | 0.796 | 22.92 | 0.121 | 882 s | 1.77× |
| **PISA (Ours)** | **87.5%** | **67.88** | **63.38** | **0.787** | **22.69** | **0.124** | **818 s** | **1.91×** |
| **Hunyuan-13B (720P)** | | | | | | | | |
| Dense-Attn | 0.00% | 67.65 | 61.55 | – | – | – | 1651 s | 1.00× |
| SpargeAttn | 87.5% | 67.37 | 61.35 | 0.837 | 24.85 | 0.107 | 658 s | 2.51× |
| SVG2 | 87.1% | 63.10 | 58.58 | 0.848 | 26.40 | 0.109 | 649 s | 2.54× |
| **PISA (Ours)** | **87.5%** | **68.16** | **61.85** | **0.840** | **26.17** | **0.106** | **641 s** | **2.57×** |

在文生图模型 FLUX.1（1024×1024 分辨率，85% 稀疏度）下，Dense-Attn 的 FID 为 16.35，耗时 8.32s；MInference 的 FID 劣化至 20.02（7.60s）；SpargeAttn 的 FID 劣化至 22.13（7.47s）；而 PISA 的 FID 逆势优化达到 **15.91**，ImageReward 达到 **1.001**（超越 Dense 的 0.965），且延迟仅需 **6.87s**（1.21× 加速），在 2048×2048 分辨率下进一步加速至 1.62×。

### 消融实验
消融实验深入验证了近似阶数选择与协方差路由对保真度与实际加速比的影响（FLUX.1-dev 与 Wan2.1-14B，对比全注意力的相似度与加速比）：

| 模型 | 近似策略配置 | SSIM↑ | PSNR↑ | LPIPS↓ | 加速比↑ | 说明 |
|---|---|---|---|---|---|---|
| **FLUX.1-dev** | 仅零阶近似 (0th) | 0.643 | 16.10 | 0.274 | 1.24× | 速度快但丢失高频纹理与注意力细节 |
| | 逐块一阶展开 (1st, 显式) | 0.679 | 17.04 | 0.246 | 0.96× | 精度高但访存墙严重导致速度倒退变慢 |
| | 混合阶近似 (hyd, 无协方差) | 0.677 | 17.01 | 0.248 | 1.22× | 成功逼近精确一阶精度并保全硬件吞吐 |
| | **完整混合阶 + 协方差路由 (hyd†)** | **0.682** | **17.09** | **0.241** | **1.22×** | **精度与保真度达到最优，兼顾高吞吐** |
| **Wan2.1-14B** | 仅零阶近似 (0th) | 0.772 | 21.68 | 0.136 | 1.93× | 视频运动平滑度受损，局部细节衰减 |
| | 逐块一阶展开 (1st, 显式) | 0.788 | 22.84 | 0.122 | 0.91× | 严重访存受限，推理延迟显著恶化 |
| | 混合阶近似 (hyd, 无协方差) | 0.784 | 22.41 | 0.127 | 1.92× | 兼顾逼近质量与接近 2× 的加速比 |
| | **完整混合阶 + 协方差路由 (hyd†)** | **0.787** | **22.69** | **0.124** | **1.91×** | **最优生成保真度与视频一致性表现** |

在独立路由控制消融（Table 8）中，随机路由的 PSNR 为 11.815，仅依赖协方差路由为 15.871，仅依赖注意力得分为 16.572，而二者结合的综合路由达到 **17.266**（SSIM 0.6290），证实了协方差先验在压制近似发散中的关键作用。

### 关键发现
- **打破一阶展开的访存魔咒**：直接实现完整的块级一阶泰勒展开虽然在数学上是线性的，但在硬件上会因为频繁加载外积矩阵导致加速比跌落至 0.91×–0.96×（比密集注意力更慢）；而 PISA 提出的“全局一阶统计量折叠”以 0.03dB 忽略不计的精度差，换回了完整的理论加速比。
- **免训练泛化性极佳**：PISA 在无预热（without warmup）的极端苛刻条件下依然表现稳健，在 Wan2.1-14B 上实现了 2.75× 加速（LPIPS 0.398 对比 Sparge 的 0.520），证明其近似机制在早期噪声步和深浅层均具备强健的表达保真度。
- **短序列与高分辨率双重通吃**：在 4K 相对短序列下，传统稀疏注意力因开销常慢于 FlashAttention-3，而 PISA 依靠紧凑的零阶聚合矩阵乘实现了更快的执行时间；在 32K 极长序列下，12.5% 密度时加速比高达 3.5×。

## 亮点与洞察
- **从“二元丢弃”到“连续近似”的范式跃迁**：将长尾块从“丢弃”改为“零阶聚合+全局一阶摄动”，以极低代价补全了全图注意力质量，彻底解决了高稀疏度下的画面崩溃与闪烁问题。
- **巧用分母一阶对消保持归一化**：在数学推导中发现以块质心为中心展开时，分母的一阶摄动项因均值中心化精确求和为零，使得在线 Softmax 的分母完全无需计算一阶项，巧妙化解了复杂的归一化校准。
- **协方差先验指导注意力稀疏化**：指出了传统注意力稀疏化只看相关性得分的盲区，引入块协方差矩阵范数来衡量异质性，这一设计在特征分散度高的跨模态融合与长文本处理中具有广泛的迁移潜力。

## 局限与展望
- **依赖预热步保留密集注意力**：当前在极高质量追求下仍对扩散模型的前几步或部分敏感层采用 dense warmup 策略，在步数极少（如 1–4 步蒸馏模型）的极限场景下加速空间受限。
- **全局一阶统计量抹平了头间与层间异质性**：当前将未选块的一阶项通过全局均值 $\bar{\bm{H}}$ 统一替代，虽然消除了访存瓶颈，但在极度复杂的局部多主体交互场景下，个别注意力头的表达能力仍有微弱上限。
- **未来方向**：作者指出将探索 PISA 与少数步扩散蒸馏算法（如 DMD、FastLightGen）、特征缓存技术（如 TaylorSeers）的协同设计，并计划将其扩展验证至长上下文大语言模型（LLMs）的自回归或预填充阶段。

## 相关工作与启发
- **vs SpargeAttn / SVG / SVG2**: 传统块稀疏工作采用“keep-or-drop”策略，未命中的块直接置为 $-\infty$ 丢弃，导致高稀疏度下严重失真；PISA 采用“exact-or-approximate”分段策略，长尾块通过泰勒展开保留背景与上下文，在相似稀疏度下画质大幅提升且推理更快。
- **vs SLA / NHA**: 现有的混合注意力方法直接把稀疏分支和线性分支的结果相加（破坏了原始 Softmax 归一化）或者需要引入 RNN 槽位，严重破坏了预训练权重的分布，必须重新训练；PISA 直接在 Softmax 分子分母内部完成分段融合，严格遵循原始权重分布，具备纯免训练（training-free）即插即用优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在 DiT 领域提出精确-近似分段注意力范式，数学推导自洽且优雅化解了归一化与访存冲突。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 Wan2.1、Hunyuan-Video、SD3.5、FLUX.1 等多个顶尖开源视频与图像模型，包含内核级 Profile 与细粒度消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，图文对照极强，软硬件协同的挑战与解决方案剖析透彻。
- 价值: ⭐⭐⭐⭐⭐ 为大尺度高分辨率 DiT 及未来长上下文 Transformer 推理加速提供了极具落地前景的新基础设施。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] SPRINT: Sparse-Dense Residual Fusion for Efficient Diffusion Transformers](../../ICLR2026/image_generation/sprint_sparse-dense_residual_fusion_for_efficient_diffusion_transformers.md)
- [\[ICCV 2025\] EDiT: Efficient Diffusion Transformers with Linear Compressed Attention](../../ICCV2025/image_generation/edit_efficient_diffusion_transformers_with_linear_compressed_attention.md)
- [\[ICCV 2025\] DiTFastAttnV2: Head-wise Attention Compression for Multi-Modality Diffusion Transformers](../../ICCV2025/image_generation/ditfastattnv2_head-wise_attention_compression_for_multi-modality_diffusion_trans.md)
- [\[CVPR 2026\] DDiT: Dynamic Patch Scheduling for Efficient Diffusion Transformers](../../CVPR2026/image_generation/ddit_dynamic_patch_scheduling_for_efficient_diffusion_transformers.md)
- [\[AAAI 2026\] RelaCtrl: Relevance-Guided Efficient Control for Diffusion Transformers](../../AAAI2026/image_generation/relactrl_relevance-guided_efficient_control_for_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
