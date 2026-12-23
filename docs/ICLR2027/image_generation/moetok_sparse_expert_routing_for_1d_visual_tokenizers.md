---
title: >-
  [论文解读] MoETok: Sparse Expert Routing for 1D Visual Tokenizers
description: >-
  [ICLR 2027][图像生成][1D 视觉词元化] 本文揭示语义监督下的 1D 视觉词元化器会自发分化出负责高层语义的 Content query 与负责精细重建的 Detail query，并提出在编码器中引入稀疏混合专家路由的 MoETok，在相同激活计算量下于 ImageNet 取得 0.76 rFID、80.4% 零样本分类与 1.39 gFID 的 1D 词元化器新 SOTA，且在统一自回归多模态模型中取得 DPG-Bench 87.61 与 GenEval2 40.04 GM。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "1D 视觉词元化"
  - "稀疏专家路由"
  - "混合专家"
  - "自回归图像生成"
  - "统一多模态建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MoETok: Sparse Expert Routing for 1D Visual Tokenizers

**会议**: ICLR 2027  
**arXiv**: [2610.41992](https://arxiv.org/abs/2610.41992)  
**OpenReview**: [https://openreview.net/forum?id=iDTOFa9PjK](https://openreview.net/forum?id=iDTOFa9PjK)  
**论文**: [Project Page](https://gjhhust.github.io/moetok-project)  
**领域**: 图像生成  
**关键词**: 1D 视觉词元化, 稀疏专家路由, 混合专家, 自回归图像生成, 统一多模态建模  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/](https://papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/)  

## 一句话总结
本文揭示语义监督下的 1D 视觉词元化器会自发分化出负责高层语义的 Content query 与负责精细重建的 Detail query，并提出在编码器中引入稀疏混合专家路由的 MoETok，在相同激活计算量下于 ImageNet 取得 0.76 rFID、80.4% 零样本分类与 1.39 gFID 的 1D 词元化器新 SOTA，且在统一自回归多模态模型中取得 DPG-Bench 87.61 与 GenEval2 40.04 GM。

## 研究背景与动机
近年来，视觉词元化器（visual tokenizer）正从早期单纯面向像素重建的 VQ-VAE/VQGAN，转向同时保留精细视觉细节与高层语义表示的统一设计，以支撑下游图像生成与多模态理解。以 TiTok、GigaTok、FlexTok、ReTok 为代表的基于可学习查询（learnable query）的 1D 视觉词元化器，摆脱了固定二维空间网格的束缚，能将图像压缩成紧凑的一维离散序列，并在引入语义特征正则化后展现出更强的表示质量与扩展性。然而，已有工作几乎都只从完整序列的整体指标来评估词元化器，对“单个可学习查询究竟如何从图像块中聚合信息、不同查询在潜空间瓶颈中扮演什么角色”缺乏机制层面的理解。

通过跨多种 1D 词元化器的编码器注意力分析与单查询线性探针干预，作者发现了一个在所有带语义监督的模型中都会反复出现的现象：可学习查询会自发分化为两类功能互补的角色——极少数 **Content query** 会随图像前景目标动态转移注意力，几乎承担了全部高层语义分类能力，但单独用于解码时会完全失效；而绝大多数 **Detail query** 则稳定关注固定的空间局部区域，专门负责保存用于高保真重建的纹理与局部细节。尽管这些视觉词元（包括 patch token 与两类 query）承载着截然不同的信息分工，现有 1D 词元化器却始终使用完全共享的稠密前馈网络（dense FFN）对所有词元一视同仁地进行变换，导致高层语义抽象与底层细节保真在同一组固定参数上互相掣肘，尤其在接近离散瓶颈的深层编码器中，稠密模型的查询注意力方差会急剧坍缩。

本文从这一异质性词元分工出发，提出按词元角色动态分配参数容量：在保持激活计算量与稠密基线相当的前提下，让每个词元根据自身当前表示从更大的专家池中稀疏选择专属处理路径。**核心 idea：用逐层稀疏混合专家（MoE）层替换 1D 视觉词元化器编码器中的稠密 FFN，让 patch、Detail query 与 Content query 在重建与语义正则化联合目标驱动下自发学习角色特化的稀疏计算路径，同时保留稠密解码器以稳定像素重建。**

## 方法详解

### 整体框架
MoETok 沿用基于查询的 1D 视觉词元化架构：输入图像先被切分并映射为 patch 嵌入序列，再拼接固定数量的可学习查询（默认 256 个，亦支持 64 个）送入 Transformer 编码器；经过多层交互后，仅取出最终的查询状态进行线性投影与 StableVQ 向量量化，得到长度为 $T$ 的一维离散视觉词元序列，供稠密解码器重建图像或供下游自回归模型（如 LlamaGen、Qwen3.5-4B 统一多模态模型）进行生成与理解。与标准稠密 1D 词元化器的核心区别在于，MoETok 在编码器的每一层保留共享自注意力以实现全局信息聚合，但将稠密 FFN 全部替换为层内共享专家池的稀疏 MoE 层，由轻量路由器按词元当前表示动态选择 Top-$k$ 个专家并加权聚合；整个系统仅靠重建、量化与 SigLIP2-L 特征正则化三项任务目标端到端驱动，无需人工角色标签或显式负载均衡惩罚。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像<br/>Patch 嵌入 + 可学习 Query"] --> B["共享自注意力<br/>Query 从全图 Patch 聚合信息"]
    B --> C["全编码器稀疏专家路由<br/>Patch 与 Query 共享专家池 Top-k 激活"]
    C -->|多层堆叠形成角色特化路径| D["查询角色分化与瓶颈保持<br/>Content 语义 + Detail 细节"]
    D --> E["StableVQ 离散量化<br/>输出 1D 视觉词元序列"]
    E --> F["任务驱动联合优化<br/>稠密解码器重建 + SigLIP2 特征对齐"]
    E --> G["下游自回归模型<br/>ImageNet 生成 / 统一理解与生成"]
```

### 关键设计

**1. 查询角色分化诊断与瓶颈保持：量化并保护 Content 与 Detail 查询的互补分工**

为了回答 1D 词元化器内部不同查询究竟在学什么，作者引入了“层-查询注意力方差”指标 $V_{\ell,q}$ 来刻画每个查询是随图像内容动态游走，还是固定盯着某个空间位置。给定第 $\ell$ 层第 $q$ 个查询在图像 $x$ 上对所有 patch 的归一化注意力分布 $\mathbf{A}_{\ell,q}(x)$ 以及均匀分布 $\mathbf{U}$，注意力方差定义为跨图像方差占总偏离（跨图像方差与平均空间偏好之和）的比例：

$$V_{\ell,q}=\frac{\operatorname{Var}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]}{\operatorname{Var}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]+\left\|\mathbb{E}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]-\mathbf{U}\right\|_{2}^{2}}$$

将该指标沿编码器深度取平均得到 $V_q \in [0,1]$，并以中点 $V_q > 0.5$ 划分出 **Content query** 与 **Detail query**。在 ImageNet（5 万张验证图）与 COCO（3 万张图像）上的跨数据集检验显示，同一查询的 $V_q$ 排序高度稳定（Pearson $r \in [0.93, 1.00]$）。结合冻结线性探针的单查询遮蔽实验与逐像素 RGB $L_2$ 重建干预，作者验证了二者的严格分工：稠密模型中仅有 2 个 Content query，却能保留接近全序列的线性分类精度（66.97% vs 69.80%），而单独解码完全崩溃（rFID > 300）；遮蔽 Detail query 则会在其注意力对应的局部空间区域引发精确的重建失真。引入稀疏路由后，MoETok 将 Content query 数量从 2 个扩展到 20 个，并显著缓解了稠密模型在编码器最后一层注意力方差骤降的现象，让语义自适应注意力得以保留到离散瓶颈处。

**2. 全编码器稀疏专家路由：用条件计算匹配异质视觉词元的变换需求**

既然 Patch、Detail query 和 Content query 承担不同的表征任务，继续在每一层用同一个稠密 FFN 处理所有词元会造成明显的参数容量争抢。MoETok 在编码器的全部 Transformer 块中保留共享的多头自注意力（让查询依然能自由检索全图 patch），仅将每个块内的 FFN 替换为包含 $M$ 个专家的稀疏 MoE 层（默认配置为 E8/T2，即 8 个宽度为 $4D$ 的两层 FFN 专家、每个词元激活 Top-2，激活宽度 $8D$ 与稠密基线匹配）。

在每一层中，patch 与 query 拼接后的词元先经 LayerNorm 与一个轻量线性路由器计算专家分布，选取概率最高的 $k$ 个专家并对这 $k$ 个权重重新归一化后做加权求和更新。关键的架构取舍有两点：第一，**patch 与 query 共享层内专家池**而非硬拆两个专家池，允许路由器在训练中自行决定哪些专家偏向处理原始图像块、哪些偏向 Detail 或 Content；第二，**仅在编码器施加稀疏路由，解码器保持稠密**。消融实验表明，在解码器中引入 MoE 虽然能略微抬高语义指标，但会劣化像素重建（rFID 从 1.368 恶化至 1.458/1.813）与下游生成（gFID 从 9.59 升至 11.23），因为编码阶段需要从异质词元中解耦语义与细节，而解码阶段更依赖稳定一致的空间重建映射。

**3. 无负载均衡约束的任务驱动路由：顺应深层特化的自然演进**

在语言模型 MoE 中，通常会加入辅助负载均衡损失或无损失平衡（loss-free balancing）策略，强迫每一层的每个专家被均匀激活。但作者通过熵等效有效专家数 $N_{\mathrm{eff},\ell} = \exp H(p_\ell)$ 与三类角色条件路由分布的归一化 Jensen-Shannon 散度发现，1D 视觉词元化器的路由行为具有明显的深度非均匀性：浅层编码器倾向于集中使用少数专家做通用低层特征提取，从中层（约第 5 层）开始专家利用率迅速拓宽且角色分化达到峰值，并在靠近输出瓶颈处再次拉高。

基于这一规律，MoETok **刻意关闭负载均衡机制**，完全由下游重建、量化和语义正则化目标驱动路由器的参数分配。受控实验证实，启用类似 DeepSeek-V3 的 loss-free balancing 虽然确实把浅层到深层的有效专家数拉向均匀，却导致所有核心指标全面下滑（rFID 从 1.368 恶化到 1.491，线性探针从 60.22% 跌至 55.39%，无引导 gFID 从 9.59 飙升至 12.65）。这说明视觉词元化器在不同深度对专业化容量的需求本就不均匀，强行均摊反而破坏了自然涌现的角色特化路径。

### 损失函数 / 训练策略
MoETok 沿用 GigaTok 的三项联合训练目标：

$$\mathcal{L}=\lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}}+\lambda_{\mathrm{vq}}\mathcal{L}_{\mathrm{vq}}+\lambda_{\mathrm{reg}}\mathcal{L}_{\mathrm{reg}}$$

其中重建损失 $\mathcal{L}_{\mathrm{rec}}$ 由像素 $\ell_2$ 损失（权重 1.0）、感知损失（权重 1.1）与对抗 GAN 损失（权重 0.1，在训练进行至 30% 时开启）构成；向量量化采用 StableVQ；语义特征正则化 $\mathcal{L}_{\mathrm{reg}}$ 将量化后的查询序列解码对齐到冻结的 SigLIP2-L 视觉教师特征（patch 特征权重 1.0，全局特征权重 0.1）。主实验词元化器在 ImageNet $256\times 256$ 上训练 100 个 epoch（全局 batch size 512，AdamW，$\beta_1=0.9, \beta_2=0.95$，余弦退火学习率 $2\times 10^{-4} \to 1\times 10^{-5}$，热身 3,000 步），默认采用 256 个潜词元、潜维度 256、8K 词表与 E8/T2 专家配置（激活参数 505M / 总参数 845M）。

在统一多模态自回归建模实验中，作者以 Qwen3.5-4B 为基座，将 MoETok 的 8K 离散视觉词表直接并入语言模型词表，在统一的自回归下一词元交叉熵目标下分两阶段训练：预训练阶段共 100,000 步（每步约 105 万 packed tokens，生成与理解词元占比 60%:40%，损失权重 1.5:1.0，峰值学习率 $10^{-4}$）；监督微调（SFT）阶段共 19,073 步，将生成与理解比例反转为 40%:60%（损失权重 1.0:1.5，余弦退火 $5\times 10^{-5} \to 10^{-6}$），以同时兼顾高质量文生图与多模态理解。

## 实验关键数据

### 主实验
在 ImageNet $256\times 256$ 基准上，MoETok 在重建（rFID）、语义零样本分类（Zero-shot Top-1）与类别条件自回归生成（LlamaGen 300 epochs）三项指标上全面超越激活参数量完全相同的稠密基线，并在 1D 视觉词元化器家族中取得最优生成质量。

| 方法 | 词元数 | 词元化器参数 (A/T) | rFID ↓ | Zero-shot ↑ | 生成器参数 | gFID (w/o CFG) ↓ | gFID (w/ CFG) ↓ |
|------|--------|--------------------|--------|-------------|------------|------------------|-----------------|
| TiTok-L | 32 | 641M | 2.21 | – | 177M | 3.15 | 2.77 |
| FlexTok d18-d18 | 32 | 950M | 1.61 | – | 1.33B | – | 2.00 |
| ReTok-S-B | 256 | 232M | 1.01 | – | 775M | – | 2.27 |
| GigaTok-XL-XXL | 256 | 2.9B | 0.79 | – | 1.4B | 1.98 | – |
| Dense (GigaTok 基线) | 256 | 505M | 0.82 | 78.5 | 111M | 5.06 | 2.37 |
| **MoETok (B 生成器)** | 256 | 505M / 845M | **0.76** | **80.4** | 111M | 4.44 | 1.99 |
| **MoETok (XL 生成器)** | 256 | 505M / 845M | **0.76** | **80.4** | 775M | **1.61** | **1.39** |

将 MoETok 接入 Qwen3.5-4B 构成 4B 统一离散自回归多模态模型后，其在文本到图像生成基准上领先所有对比的自回归模型，并在多项组合与世界知识生成任务上追平或超越更大规模的扩散模型（如 BAGEL、FLUX.1-dev、Qwen-Image），同时保持与 7B-8B 离散统一模型相当的视觉理解能力。

| 模型 | 类型 / 参数 | GenEval ↑ | DPG-Bench ↑ | WISE Avg ↑ | GenEval2 GM ↑ | MME-Perc ↑ | SEED ↑ |
|------|-------------|-----------|-------------|------------|---------------|------------|--------|
| FLUX.1-dev | 扩散 | 0.66 | 83.84 | 0.42 | 21.10 | – | – |
| BAGEL | 统一扩散 (7B) | 0.82 | – | 0.35 | 23.10 (+CoT) | 1687 | – |
| Qwen-Image | 扩散 | 0.87 | 88.32 | 0.51 | 33.80 | – | – |
| Emu3 | 统一离散 AR (8B) | 0.54 | 80.60 | – | – | – | 68.2 |
| Janus-Pro-7B | 统一 AR (7B) | 0.80 | 84.19 | 0.33 | – | 1567 | 72.1 |
| ARM | 统一离散 AR (7B) | 0.79 | 84.48 | – | – | 1463 | 73.1 |
| **MoETok** | **统一离散 AR (4B)** | **0.86** | **87.61** | **0.49** | **40.04** | **1525** | **74.2** |

### 消融实验
以下受控消融均在 ImageNet $256\times 256$、20 epoch 训练与无引导（CFG=1）LlamaGen-B 评估协议下完成。

| 消融维度 | 配置 | rFID ↓ | Linear Probe ↑ | Zero-shot ↑ | gFID (w/o CFG) ↓ |
|----------|------|--------|----------------|-------------|------------------|
| 2D vs 1D 路由 | 2D Patch Dense | 1.566 | 41.83 | 61.52 | 12.18 |
| 2D vs 1D 路由 | 2D Patch MoETok (E4/T2) | 1.494 | 44.26 | 63.16 | 11.59 |
| 2D vs 1D 路由 | 1D Query Dense | 1.522 | 48.72 | 59.17 | 10.35 |
| 2D vs 1D 路由 | 1D Query MoETok (E4/T2) | **1.368** | **60.22** | **65.03** | **9.59** |
| 专家池与 Top-$k$ | E4/T2 (宽度 4D, 16D/8D) | – | 60.22 | 65.03 | 9.59 |
| 专家池与 Top-$k$ | E8/T1 (宽度 4D, 32D/4D) | – | 52.02 | 56.65 | 10.56 |
| 专家池与 Top-$k$ | **E8/T2 (宽度 4D, 32D/8D)** | – | 60.63 | 66.37 | **8.99** |
| 专家池与 Top-$k$ | E16/T2 (宽度 4D, 64D/8D) | – | 62.92 | 67.02 | 9.14 |
| 专家池与 Top-$k$ | E8/T8 (全激活, 32D/32D) | – | 63.96 | 67.62 | 8.66 |
| 路由位置 | 仅解码器 MoE (Dense/MoE) | 1.813 | 49.41 | 60.39 | 9.95 |
| 路由位置 | 编解码器双 MoE (MoE/MoE) | 1.458 | 62.75 | 66.61 | 11.23 |
| 负载均衡 | E4/T2 启用 Loss-free balancing | 1.491 | 55.39 | 63.29 | 12.65 |

### 关键发现
- **1D 查询结构显著放大稀疏路由的语义收益**：在相同激活 FFN 容量下，2D patch 词元化器加入 MoE 仅将线性探针从 41.83% 提升至 44.26%（+2.43%），而 1D 查询词元化器则从 48.72% 跃升至 60.22%（+11.50%），零样本分类也提升 5.86%，印证了 1D 架构中异质查询角色更需要条件计算。
- **E8/T2 是效率与生成质量的最佳甜点**：Top-$k$ 从 1 增至 2 带来大幅跃升（gFID 从 10.56 降至 8.99，线性探针 +8.61%），而全激活 8 个专家（计算量 4 倍）只带来有限边际收益（gFID 8.66）；固定总容量与激活容量时（16D/8D），E4/T2（宽度 4D）也优于更粗的 E2/T1（8D）和更细的 E8/T4（2D）。
- **全编码器路由且不加负载均衡效果最好**：仅路由后 4 层优于仅路由前 4 层（线性探针 51.21% vs 46.85%），但全层路由大幅领先（60.22%）；而在 Small/Base/Large 三个规模与 64/256 两种词元预算下，MoETok 均稳定压过同激活计算量的稠密模型。

## 亮点与洞察
- **先做机理发现再做架构设计**：作者没有把 MoE 当成黑盒涨点模块硬塞进视觉词元化器，而是先用注意力方差 $V_{\ell,q}$ 与单查询遮蔽干预揭示了语义监督下 Content/Detail 查询自发分化的现象，使后续的稀疏路由设计、路由深度选择与角色散度分析形成了完整闭环。
- **反直觉地去掉 MoE 负载均衡**：不同于 LLM 预训练中几乎标配的负载均衡约束，本文用量化证据说明 1D 视觉词元化器的浅层天然偏共享、中深层才高度角色分化，因此允许任务损失自由支配专家分配反而比强行均匀激活好得多（无引导 gFID 9.59 vs 12.65）。
- **架构思路易于迁移到视频与多模态压缩**：凡是采用可学习查询做信息瓶颈的模型（如 Q-Former、视频 1D 词元化器、3D/具身多模态感知压缩器），只要同时承载高层语义与细粒度重建/定位目标，都大概率存在类似的查询角色异质性，可直接复用“共享注意力 + 编码器稀疏 MoE + 稠密解码”范式。

## 局限与展望
- **分辨率与模态覆盖受限**：主实验与统一多模态模型均固定在 $256\times 256$ 分辨率与 256 个离散词元上训练，尚未验证高分辨率（如 $512\times 512$ 或任意长宽比动态词元数）以及视频时序词元化中的路由稳定性与显存开销。
- **多模态理解相对连续视觉编码器仍有差距**：4B 统一模型在 MMB（75.6）和 MMMU（39.7）上虽然与 7B 离散模型相当，但距离原生连续视觉表示的 Qwen3.5-4B（MMB 89.4，MMMU 77.6）或 BAGEL（MMMU 55.3）仍有明显差距，离散瓶颈下的细粒度图文推理与 OCR 能力仍受限于 8K 词表与 256 词元预算。
- **缺少实际推理延迟与吞吐评测**：论文主要按激活参数量（505M）与激活 FFN 宽度对标计算量，未给出 MoE 路由带来的真实 GPU 吞吐、通信开销及显存占用对比；未来可探索面向高分辨率的动态词元长度（如结合 nested dropout）与更细粒度的混合专家部署优化。

## 相关工作与启发
- **vs GigaTok**：GigaTok 证明了语义特征正则化能帮助 1D 视觉词元化器扩展到 3B 参数并提升自回归生成，但仍采用全稠密架构；MoETok 在相同的 SigLIP2-L 正则化与重建目标下引入编码器稀疏 MoE，仅用 505M 激活参数（845M 总参数）就在 rFID（0.76 vs 0.79）与无引导 gFID（1.61 vs 1.98）上超越了 2.9B 参数的 GigaTok-XL-XXL。
- **vs FlexTok / ReTok / Semanticist**：这些工作主要从序列组织方式切入（如嵌套丢弃实现粗到细有序词元、冗余填充、PCA 层级连续词元）来协调语义与细节，而 MoETok 保持标准 1D 离散词元化框架，从“编码器内部按词元角色做条件计算”这一正交维度切入，两者具备结合潜力。
- **vs UniTok / VILA-U / Emu3 / ARM**：这类统一离散多模态方法多使用 2D 网格词元化或需要多码本展开（如 UniTok 的 $256\times 8$、VILA-U 的 $256\times 4$），增加自回归序列长度或解码复杂度；MoETok 仅用单码本 256 个 1D 词元配合 4B 基座就在 GenEval、DPG-Bench、WISE 和 GenEval2 上取得更强的文本到图像生成表现。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统揭示 1D 视觉词元化器中 Content/Detail 查询自发分化现象，并据此提出面向统一视觉词元化器的稀疏 MoE 架构，动机与机制高度自洽。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖跨数据集注意力分析、2D/1D 对比、三档规模与双词元预算扩展、详尽架构消融以及 ImageNet 与 4B 统一多模态大规模评测。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事链条清晰紧凑，从问题诊断、指标定义、路由分析到下游验证层层递进，图表与定量证据对应准确。
- 价值: ⭐⭐⭐⭐⭐ 为统一理解与生成的离散视觉词元化器提供了可复用且可扩展的条件计算范式，对 1D tokenizer 与原生多模态自回归模型均有直接参考意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Prompt Yourself: Awakening Textual Semantics in 1D Visual Tokenizers](../../CVPR2026/image_generation/prompt_yourself_awakening_textual_semantics_in_1d_visual_tokenizers.md)
- [\[CVPR 2026\] VibeToken: Scaling 1D Image Tokenizers and Autoregressive Models for Dynamic Resolution Generations](../../CVPR2026/image_generation/vibetoken_scaling_1d_image_tokenizers_and_autoregressive_models_for_dynamic_reso.md)
- [\[ICLR 2026\] Aligning Visual Foundation Encoders to Tokenizers for Diffusion Models](../../ICLR2026/image_generation/aligning_visual_foundation_encoders_to_tokenizers_for_diffusion_models.md)
- [\[ICLR 2027\] AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer](affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer.md)
- [\[CVPR 2025\] MExD: An Expert-Infused Diffusion Model for Whole-Slide Image Classification](../../CVPR2025/image_generation/mexd_an_expert-infused_diffusion_model_for_whole-slide_image_classification.md)

</div>

<!-- RELATED:END -->
