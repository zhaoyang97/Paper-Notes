---
title: >-
  [论文解读] VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs
description: >-
  [ICLR 2027][VLM Efficiency][弹性视觉表征] VisionWeave 通过门控空间池化器、多深度粒度路由器与三阶段自蒸馏，赋予原生分辨率多模态大语言模型按视觉内容自适应编织细粒度与粗粒度表征的能力，在 Qwen3.8-27B 上平均节省 43.0% 视觉词元、保留 98.9% 原生性能，并在 SGLang 上实现 2.30 倍端到端吞吐加速。
tags:
  - "ICLR 2027"
  - "VLM Efficiency"
  - "弹性视觉表征"
  - "视觉词元压缩"
  - "门控空间池化"
  - "粒度路由"
  - "自蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs

**会议**: ICLR 2027  
**arXiv**: [2610.07987](https://arxiv.org/abs/2610.07987)  
**OpenReview**: [https://openreview.net/forum?id=fWZhqCfsio](https://openreview.net/forum?id=fWZhqCfsio)  
**代码**: [https://github.com/FFY0/VisionWeave](https://github.com/FFY0/VisionWeave)  
**领域**: VLM Efficiency  
**关键词**: 弹性视觉表征, 视觉词元压缩, 门控空间池化, 粒度路由, 自蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/](https://papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/)  

## 一句话总结
VisionWeave 通过门控空间池化器、多深度粒度路由器与三阶段自蒸馏，赋予原生分辨率多模态大语言模型按视觉内容自适应编织细粒度与粗粒度表征的能力，在 Qwen3.8-27B 上平均节省 43.0% 视觉词元、保留 98.9% 原生性能，并在 SGLang 上实现 2.30 倍端到端吞吐加速。

## 研究背景与动机
多模态大语言模型（MLLM）在视觉问答、文档解析与长视频理解等任务中需要处理越来越高分辨率的图像与更长帧数的视频，但主流范式仍将视觉输入切分为固定大小的 patch 并编码为稠密视觉词元序列，导致预填充计算量与 KV 缓存显存随序列长度急剧膨胀。然而视觉信息在空间上高度不均匀：密集表格或界面按钮需要细粒度细节，而大片纯色背景或大号标题只需紧凑表征。直接对输入图像做下采样会无差别损失细节，而以 FastV、VisionZip 为代表的启发式视觉词元剪枝与合并方法不仅引入训练-推理分布失配，还会在信息密集型文档和 GUI 定位任务上丢弃关键目标（例如在 Qwen3.8-27B 的 ScreenSpotV2 上精度暴跌近 48%）。此外，这类方法大多依赖预设固定压缩率，且常需提取显式注意力权重或在 LLM 内部动态删减词元，难以兼容 FlashAttention、动态批处理与分块预填充，在 SGLang、vLLM 等现代推理引擎中鲜有可用实现。

现有内容自适应表征探索同样未能成为通用前沿 MLLM 的原生能力。基于边缘密度或信息熵动态调整 ViT patch 大小的方法主要面向纯视觉任务，其粒度判据未针对多样化多模态下游目标优化；较为接近的 ViCO 按图像切片（tile）分配不同词元分辨率，但切片式架构不兼容 Qwen、Kimi 等采用原生分辨率（native-resolution）视觉编码的现代 MLLM，且单一 tile 内往往交错着高信息前景与低信息背景，需要比 tile 更精细的空间粒度分配。如何在不破坏原生分辨率架构与空间覆盖完整性的前提下，让模型端到端学会按内容分配视觉粒度并直接转化为推理引擎中的真实加速，是当前 VLM 效率研究的核心矛盾。

本文的目标是将「弹性视觉表征编织（elastic visual representation weaving）」确立为前沿 MLLM 的原生基础能力，同时满足内容自适应省词元、跨任务与跨分辨率稳健优于下采样、以及兼容现代推理基础设施三项要求。**核心 idea：在同一 MRoPE 坐标系下引入门控空间池化器构造与原生细粒度词元互补的粗粒度表征，用探测 ViT 多层特征的粒度路由器逐块决策粒度分配，仅凭三阶段离线自蒸馏便在 Qwen3.5-4B 与 Qwen3.8-27B 上内化该能力，并通过半整数 RoPE 重标定与编码器解耦布局元数据原生集成至 SGLang。**

## 方法详解

### 整体框架
VisionWeave 在原生分辨率 MLLM 的视觉编码器（ViT）与语言模型（LLM）之间插入两个轻量模块，将固定密度的视觉词元序列改造为混合粒度的弹性序列。一次 ViT 前向传播同时提取浅、中、深三层特征：末层特征一方面经原生 2×2 Merger 生成细粒度词元，另一方面经门控空间池化器与同一原生 Merger 生成 4 倍压缩的粗粒度词元，两者共享统一的 MRoPE 空间坐标系；与此同时，多深度粒度路由器在每个 4×4 patch 空间块上预测采用粗粒度的概率，按阈值筛选并按光栅顺序交织拼装为混合粒度视觉序列，最后通过针对 SGLang 定制的半整数 RoPE 缓存与预调度布局切片送入 LLM 自回归生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 / 视频帧<br/>ViT 提取多层特征 X^(0), X^(L/2), X^(L)"] --> B["原生 Merger<br/>生成细粒度词元 V_fine"]
    A --> C["门控空间池化器<br/>2×2 门控聚合 + 复用 Merger 生成 V_coarse"]
    A --> D["多深度粒度路由器<br/>局部-全局交叉注意力输出块级概率 p_IJ"]
    B --> E["按块交织为混合粒度序列<br/>共享 MRoPE 坐标（p_IJ > t 选粗粒度）"]
    C --> E
    D -->|阈值 t 决策| E
    E --> F["SGLang 原生部署适配<br/>坐标倍增半整数 RoPE + 预调度切片"]
    F --> G["LLM 骨干网络<br/>自回归生成回答"]
```

### 关键设计

**1. 门控空间池化器：在共享 MRoPE 嵌入空间内构造高表达力粗粒度词元**

简单平均池化或 pixel-unshuffle 在压缩 4×4 patch 区域时容易被 ViT 中幅值极大的离群 patch 主导，也难以区分局部前景与背景细节。门控空间池化器先对每个 2×2 patch 邻域的四个特征分别做可学习 LayerNorm 消除幅值差异，再将四个归一化特征拼接后经两层 MLP 加上位置专属偏置生成局部全局上下文；随后，门控网络结合单个 patch 特征与局部上下文在通道维度上对四个空间位置做 softmax 归一化，得到逐通道权重 $\alpha_k$，同时值网络以残差方式精炼每个 patch 特征，最后按权重加权求和输出单个池化特征：

$$\alpha_k = \operatorname*{softmax}_{k=1,\dots,4} f_{\mathrm{gate}}([u_k; g_k]), \qquad \mathcal{P}(x_{1:4}) = \sum_{k=1}^{4} \alpha_k \odot \big(u_k + f_{\mathrm{val}}([u_k; g_k])\big)$$

将池化后的特征图送入模型原有的原生 Merger，即可在不引入额外跨模态投影空间的情况下直接得到与细粒度词元同分布的粗粒度词元 $V_{\mathrm{coarse}}$，每个粗粒度块对应 4 个细粒度词元（即 75% 局部词元节省）。为保证混合序列的空间几何一致性，作者借用位置插值思想将每个粗粒度词元锚定在其对应四个细粒度词元的几何中心，赋予半整数 MRoPE 坐标 $(\tau, 2I+\frac{1}{2}, 2J+\frac{1}{2})$。此外，将门控网络与值网络的末层零初始化后，池化器在训练起点精确退化为归一化特征的均值池化，显著提升训练稳定性。

**2. 多深度粒度路由器：融合浅层细节与深层语义的块级自适应分配**

判断一块图像区域能否用粗粒度表达，既需要浅层特征中的文字笔画、边缘纹理等高频细节，也需要深层特征中的物体语义与全局重要性。路由器为每个 4×4 patch 空间块维护一个由共享可学习向量初始化的查询状态，并赋予对应块中心的 MRoPE 坐标 $(4I+\frac{3}{2}, 4J+\frac{3}{2})$。该查询依次在 ViT 的浅、中、深三个深度（$\ell \in \{0, L//2, L\}$，Qwen3.8-27B 中为 `[0, 13, 27]`）执行交替的局部与全局交叉注意力：每层深度先通过局部交叉注意力聚焦于本块自身的 4×4 patch 特征，再通过全局交叉注意力感知整帧上下文（KV 侧统一加 LayerNorm 对齐不同深度的特征尺度），共 6 个独立参数层，最后经 FP32 线性分类头输出粗粒度路由概率 $p_{IJ}$。

推理时，若某块的 $p_{IJ} > t$（默认 $t=0.5$）则选用单个粗粒度词元，否则保留 4 个原生细粒度词元，并按原始光栅顺序拼接送入 LLM。与直接丢弃词元的剪枝方法不同，混合粒度编织保证图像每一块空间区域始终保留有效表征、不产生空间空洞，因此对 GUI 定位与密集文档极其友好；同时，推理阶段无需重新训练，仅调节阈值 $t$ 即可在全细粒度（$t=1$）与高压缩率之间平滑权衡质量与算力。

**3. SGLang 原生部署适配：零自定义核函数支持半整数 RoPE 与变长混合序列**

要让理论词元节省真正转化为线上吞吐与延迟收益，必须解决推理引擎的两大工程障碍。首先，粗粒度词元的半整数 MRoPE 坐标无法直接索引 SGLang 的整数型 RoPE 缓存表；作者利用旋转相位 $\theta \cdot \text{pos} = (\theta/2) \cdot (2\cdot\text{pos})$ 的不变性，将所有位置坐标倍增、旋转频率减半，在缓存构造、预填充与解码位置更新中全程复用现有 RoPE 与注意力算子，避免引入任何自定义核函数。

其次，针对内容自适应带来的输入相关变长视觉序列，作者扩展了 SGLang 的编码器解耦阶段，在视觉编码返回结果中附带混合粒度布局元数据，于请求进入调度器之前完成词元嵌入切片与 MRoPE 坐标构造。这一预调度定型设计完整保留了动态批处理、分块预填充、KV 缓存管理与 CUDA-Graph 解码等现代引擎特性。

### 损失函数 / 训练策略
VisionWeave 完全基于离线前向 KL 自蒸馏（off-policy self-distillation）在 3 个阶段内将弹性编织内化为 MLLM 原生能力，教师模型始终为接收全细粒度词元 $V_{\mathrm{fine}}$ 的冻结原生模型，蒸馏损失在教师生成响应的每个位置上对教师 top-512 词表重归一化后计算前向 KL 散度（温度为 1）：

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{|y|} \sum_{t} \mathrm{KL}\Big(\widehat{p}_{\bar{\theta}}(\cdot \mid y_{<t}, c, V_{\mathrm{fine}}) \;\Big\|\; \widehat{p}_{\theta}(\cdot \mid y_{<t}, c, V_{\mathrm{student}})\Big)$$

三阶段分工明确：
- **Stage 1（全粗粒度自蒸馏）**：绕过路由器，所有空间块强制使用粗粒度表征（保留 25% 词元），仅训练门控空间池化器，让池化器学会在原生 Merger 与 LLM 空间中最大化保留信息。
- **Stage 2（软混合自蒸馏）**：冻结其余参数、仅训练粒度路由器。为使离散路由可微且避免细/粗词元范数差异干扰方向插值，作者将特征幅值与 L2 归一化方向解耦插值——先按 $p_{IJ}$ 线性插值 L2 范数 $m_{ij}$，再对单位方向向量线性插值并重新归一化后乘以 $m_{ij}$，并将粗粒度词元广播至对应 4 个细粒度位置构成可微混合序列 $V_{\mathrm{mix}}$。同时借鉴 MoE 负载均衡引入逐样本平衡损失 $\mathcal{L}_{\mathrm{bal}} = \frac{F}{\rho} G + \frac{1-F}{1-\rho}(1-G)$（其中 $F$ 为单样本中 $p_{IJ}\ge 0.5$ 的块比例，$G$ 为平均路由概率，目标粗粒度比例 $\rho=0.8$，权重 0.02），防止高分辨率大样本主导统计量。
- **Stage 3（混合粒度自蒸馏）**：先在训练子集上离线标定路由器分类头的标量粗粒度偏置（以 50% 视觉词元节省为目标并此后固定），再冻结 ViT、原生 Merger 与路由器，在推理一致的硬路由混合序列与真实块中心 MRoPE 坐标上联合微调池化器与 LLM，消除软混合与硬路由之间的分布鸿沟。

在 Qwen3.8-27B 上，全部三阶段共用约 77.7 万条多模态样本（LLaVA-OneVision 图像理解 246K、LLaVA-Video-178K 视频理解 281K、UGround GUI 定位 250K），单图上限 4,096 原生词元、视频单帧 512 词元且最多 64 帧，采用 BF16 与 Adam 优化器（无权重衰减、余弦衰减学习率），峰值学习率依次为 $1\times 10^{-4}$ / $1\times 10^{-5}$ / $3\times 10^{-6}$，训练步数依次为 5,257 / 2,500 / 1,000 步，总算力投入超过 30K A100 GPU-hours。

## 实验关键数据

### 主实验
在 512 词元/图（帧）的输入预算与默认路由阈值 $t=0.5$ 下，VisionWeave 在涵盖自然图像、文档/信息图、GUI 定位、幻觉、视频 OCR 与长视频理解的 8 个基准上对比下采样、FastV†（视觉编码器后选词元以兼容 SGLang）与 VisionZip（固定 50% 节省目标）：

| 模型 / 基准 | 原生模型 | 下采样 (s=50%) | FastV† (s=50%) | VisionZip (s=50%) | VisionWeave | 词元节省率 (%) |
|---|---|---|---|---|---|---|
| **Qwen3.5-4B** RealWorldQA | 74.64 | 72.16 (-3.32%) | 70.98 (-4.90%) | 70.72 (-5.25%) | **73.46** (-1.58%) | 43.2 |
| **Qwen3.5-4B** DocVQA | 91.92 | 82.71 (-10.02%) | 78.69 (-14.39%) | 76.57 (-16.70%) | **91.03** (-0.97%) | 16.0 |
| **Qwen3.5-4B** InfoVQA | 67.44 | 52.87 (-21.60%) | 51.75 (-23.27%) | 50.89 (-24.54%) | **66.11** (-1.97%) | 10.6 |
| **Qwen3.5-4B** ScreenSpotV2 | 89.86 | 80.42 (-10.51%) | 72.56 (-19.25%) | 70.44 (-21.61%) | **89.47** (-0.43%) | 24.1 |
| **Qwen3.5-4B** 8 基准均值 | 73.25 | 67.87 (-7.11%) | 66.86 (-7.96%) | 65.97 (-9.08%) | **72.59** (-0.90%) | 35.8 |
| **Qwen3.8-27B** RealWorldQA | 78.82 | 74.64 (-5.30%) | **78.43** (-0.49%) | 77.65 (-1.48%) | 77.91 (-1.15%) | 43.1 |
| **Qwen3.8-27B** DocVQA | 92.47 | 83.19 (-10.04%) | 77.05 (-16.68%) | 76.01 (-17.80%) | **91.33** (-1.23%) | 27.3 |
| **Qwen3.8-27B** InfoVQA | 74.13 | 58.48 (-21.11%) | 55.49 (-25.15%) | 53.96 (-27.21%) | **71.61** (-3.40%) | 16.5 |
| **Qwen3.8-27B** ScreenSpotV2 | 94.42 | 91.04 (-3.58%) | 49.53 (-47.54%) | 49.21 (-47.88%) | **91.43** (-3.17%) | 55.1 |
| **Qwen3.8-27B** HallusionBench | 73.25 | 72.10 (-1.57%) | 71.92 (-1.82%) | 71.66 (-2.17%) | **73.60** (+0.48%) | 44.9 |
| **Qwen3.8-27B** VideoOCR | 70.72 | 65.59 (-7.25%) | 69.69 (-1.46%) | 69.54 (-1.67%) | **70.51** (-0.30%) | 49.6 |
| **Qwen3.8-27B** Video-MME | 70.89 | 70.41 (-0.68%) | 70.70 (-0.27%) | 70.96 (+0.10%) | **71.04** (+0.21%) | 54.2 |
| **Qwen3.8-27B** LongVideoBench | 66.49 | 64.70 (-2.69%) | 65.74 (-1.13%) | 65.45 (-1.56%) | **66.42** (-0.11%) | 53.0 |
| **Qwen3.8-27B** 8 基准均值 | 77.65 | 72.52 (-6.53%) | 67.32 (-11.82%) | 66.81 (-12.46%) | **76.73** (-1.08%) | 43.0 |

在双卡 A100-80GB（BF16，TP=2，并发 4）的 SGLang 长视频推理评测（LongVideoBench，2 FPS，最多 256 帧，1024 词元/帧）中，端到端服务性能如下：

| 模型 (Qwen3.8-27B on SGLang) | 吞吐量 (req/min) ↑ | 平均 TTFT (s) ↓ | P95 TTFT (s) ↓ | 平均 TPOT (ms) ↓ | P95 TPOT (ms) ↓ |
|---|---|---|---|---|---|
| 原生模型 | 0.90 | 169.90 | 281.41 | 355.64 | 715.58 |
| VisionWeave | **2.07 (2.30×)** | **77.54 (-54.4%)** | **120.59 (-57.1%)** | **140.29 (-60.6%)** | **289.19 (-59.6%)** |

### 消融实验
以下汇总了核心组件与训练阶段的消融结果（均在 512 词元/图预算下，8 基准平均分）：

| 消融维度 / 配置 | 模型 | 8 基准均值 | ScreenSpotV2 | DocVQA | 说明 |
|---|---|---|---|---|---|
| 完整模型 (VisionWeave) | Qwen3.8-27B | **76.73** | **91.43** | **91.33** | 默认配置（含 Stage 3 + 学到的路由） |
| 随机打乱块级路由分数 (Shuffled) | Qwen3.8-27B | 71.37 (-5.36) | 59.28 (-32.15) | 88.35 (-2.98) | 保持每图节省率不变但破坏空间对齐 |
| 去掉 Stage 3 混合粒度自蒸馏 | Qwen3.8-27B | 73.15 (-3.58) | 66.59 (-24.84) | 90.76 (-0.57) | 7/8 基准退化，GUI 定位掉点最剧烈 |
| 完整模型 (VisionWeave) | Qwen3.5-4B | **72.59** | **89.47** | **91.03** | 默认配置 |
| 随机打乱块级路由分数 (Shuffled) | Qwen3.5-4B | 70.28 (-2.31) | 80.03 (-9.43) | 88.70 (-2.32) | 去掉 ScreenSpotV2 均值仍掉 1.30 分 |
| 匹配相同数据集级节省率 (FastV† / VisionZip) | Qwen3.8-27B | 70.10 / 70.33 | 43.79 / 45.68 | 88.26 / 88.51 | 即使赋予相同压缩率仍显著落后 |

此外，在 Qwen3.5-4B Stage 1 后（固定 75% 词元节省）对比粗粒度构造器，门控空间池化器在全部 8 个基准上均优于常用的 pixel-unshuffle 投影器，其中 DocVQA 提升 2.64 分、VideoOCR 提升 2.77 分；而在 Stage 3 对比 on-policy 与 off-policy 自蒸馏时，两者在 8 个基准上各胜 4 项、均值持平，说明混合粒度表征已使学生输出分布非常接近教师，离线蒸馏足以兼顾质量与效率。

### 关键发现
- **空间对齐决定成败**：保持单样本节省率完全不变而仅打乱块级路由分数，Qwen3.8-27B 均值暴跌 5.36 分（ScreenSpotV2 暴跌 32.15 分），证明「在哪分配细粒度」远比「总共省多少词元」关键；即便将 VisionWeave 各数据集的自适应节省率直接赋给 FastV† 和 VisionZip，两者均值仍落后 6.4–6.6 分。
- **Stage 3 对定位任务至关重要**：去掉 Stage 3 后，Qwen3.8-27B 在 ScreenSpotV2 上从 91.43 骤降至 66.59（-24.84 分），因为模型必须适应硬路由下的半整数块中心 MRoPE 坐标与混合粒度序列排布，才能精准回归点击坐标。
- **跨分辨率与长视频帧数稳健性**：在所有评测分辨率与视频帧上限下，VisionWeave 均稳定位于下采样 Pareto 前沿之上；在 LongVideoBench 上，256 帧上限的 VisionWeave 用更少的视觉词元反超 128 帧原生模型 1.20 分。
- **免训练推理时弹性控制**：将阈值 $t$ 调至 1（关闭压缩）可几乎无损复现原生模型上限；在 Video-MME 上将 $t$ 从 0.5 降至 0.25，Qwen3.8-27B 词元节省率从 54.2% 提至 66.0%，而得分仅下降 0.37 分。

## 亮点与洞察
- **「换粒度而非丢词元」保住空间完整性**：与 FastV/VisionZip 直接删减词元造成点击目标或文字笔画缺失不同，VisionWeave 在低信息区改用锚定几何中心的粗粒度词元，全图始终保持连续空间覆盖，从根源上解释了其在 GUI 定位和密集文档上的巨大优势。
- **方向与幅值解耦的软混合代理**：Stage 2 分别插值特征 L2 范数与单位方向向量，避免了粗/细表征范数差异劫持路由器梯度，再配合逐样本 MoE 平衡损失使路由器熵从 0.658 降至 0.427 nats，是解决离散粒度路由可微训练的干净做法。
- **半整数 MRoPE 的零核函数工程技巧**：通过坐标×2、频率÷2 的数学等价变换，无痛兼容 SGLang 的整数索引 RoPE 缓存，直接打通 FlashAttention、分块预填充与 CUDA-Graph，对所有需要非整数位置编码的多尺度 VLM 均可直接复用。
- **纯离线自蒸馏规模化验证**：不依赖昂贵人工标注或强化学习采样，仅靠原生模型前向 KL 蒸馏便在 27B 前沿模型上完成大规模验证，证明弹性视觉编织具备作为下一代基础模型原生架构原语的潜力。

## 局限与展望
- **仅支持两级粒度**：当前设计只在 1× 细粒度与 1/4 粗粒度两级之间切换，对于超高分辨率遥感图、长卷轴网页或极简背景视频，扩展到三级或更多层级的多尺度弹性编织仍有进一步提效空间。
- **后训练算力门槛高且结构搜索受限**：在 27B 模型上完成三阶段自蒸馏耗费超 30K A100 GPU-hours，导致作者难以对路由器深度、注意力结构等设计空间做更充分的消融探索。
- **仅基于视觉内容的单模态路由**：路由器目前只探测 ViT 视觉特征，未引入用户文本指令（query）条件；在「同一张密集文档只问其中一个角落」的场景下，引入轻量文本条件引导有望进一步释放压缩率。
- **后训练植入而非预训练原生**：当前能力通过后训练自蒸馏获得，未来若在基础模型预训练阶段直接引入弹性视觉编织，有望在训练与推理两端同步降低多模态基础模型的算力成本。

## 相关工作与启发
- **vs FastV / VisionZip（视觉词元剪枝与合并）**：它们通过注意力或特征相似度在编码器后或 LLM 内部按固定比例丢弃/合并词元，推理引擎集成困难且在 GUI 定位与密集文档上严重退化；VisionWeave 通过学习到的块级混合粒度保持全图覆盖与原生 SGLang 兼容，缺点是需要大规模后训练而非即插即用。
- **vs ViCO（语义感知动态高分辨率）**：ViCO 同样学习内容自适应的视觉分辨率分配，但以图像切片（tile）为决策单元，难以适配 Qwen 等原生分辨率 MLLM 且粒度过粗；VisionWeave 在原生分辨率流水线内下沉至 4×4 patch 块级路由，能在同一局部区域内精细交织前景细节与背景压缩。
- **vs Matryoshka MLLM / PARCEL**：这类多预算弹性表征方法需在外部人工指定词元预算，无法根据输入信息密度自主调节；VisionWeave 默认阈值即可自动在 InfoVQA（省 16.5%）与长视频（省 54.2%）之间动态切换，同时保留阈值旋钮支持按需调控。
- **vs KV 缓存压缩（如 AdaKV、DeepSeek-V4）**：KV 压缩缩短显存与解码带宽但无法减少预填充阶段的前馈与注意力计算；VisionWeave 直接缩短输入视觉序列长度，与学习型 KV 压缩正交互补，结合后可同时压缩预填充算力与长上下文显存。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将内容自适应混合粒度表征以自蒸馏方式确立为前沿原生分辨率 MLLM 的原生能力，架构与系统协同设计完整。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4B/27B 双规模、8 大跨领域基准、分辨率/帧数扫描、详尽组件消融与真实 SGLang 端到端吞吐延迟实测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式与工程细节交代透彻，案例可视化直观揭示了混粒度覆盖优于硬剪枝的机理。
- 价值: ⭐⭐⭐⭐⭐ 直接打通前沿 VLM 架构与 SGLang 生产级推理加速，为下一代按信息密度自适应分配算力的多模态基础模型提供了可行蓝本。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs](../../AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_.md)
- [\[ECCV 2026\] ViQ: Text-Aligned Visual Quantized Representations at Any Resolution](../../ECCV2026/vlm_efficiency/viq_text-aligned_visual_quantized_representations_at_any_resolution.md)
- [\[NeurIPS 2025\] ElasticMM: Efficient MLLM Serving with Elastic Multimodal Parallelism](../../NeurIPS2025/vlm_efficiency/elasticmm_efficient_multimodal_llms_serving_with_elastic_multimodal_parallelism.md)
- [\[ICLR 2026\] Enhancing Visual Token Representations for Video Large Language Models via Training-free Spatial-Temporal Pooling and Gridding](../../ICLR2026/vlm_efficiency/enhancing_visual_token_representations_for_video_large_language_models_via_train.md)
- [\[ICLR 2027\] Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models](just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models.md)

</div>

<!-- RELATED:END -->
