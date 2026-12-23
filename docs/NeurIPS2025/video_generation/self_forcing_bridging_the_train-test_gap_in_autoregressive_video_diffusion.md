---
title: >-
  [论文解读] Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion
description: >-
  [NeurIPS 2025 Spotlight][视频生成][自回归视频生成] 提出 Self Forcing 训练范式，通过在训练时执行自回归自展开（self-rollout）并使用整体视频级分布匹配损失（DMD/SiD/GAN），消除了 Teacher Forcing 和 Diffusion Forcing 中训练-推理分布不匹配导致的暴露偏差问题，基于 Wan2.1-1.3B 实现了单 GPU 上 17 FPS 实时流式视频生成，同时质量匹敌甚至超越慢几十倍的双向扩散模型。
tags:
  - "NeurIPS 2025 Spotlight"
  - "视频生成"
  - "自回归视频生成"
  - "暴露偏差"
  - "分布匹配"
  - "实时视频生成"
  - "KV缓存"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/video_generation/self_forcing_bridging_the_train-test_gap_in_autoregressive_video_diffusion/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/video_generation/self_forcing_bridging_the_train-test_gap_in_autoregressive_video_diffusion/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion

**会议**: NeurIPS 2025 Spotlight  
**arXiv**: [2506.08009](https://arxiv.org/abs/2506.08009)  
**代码**: [https://github.com/self-forcing](https://github.com/self-forcing) (项目页面: [https://self-forcing.github.io/](https://self-forcing.github.io/))  
**领域**: 视频生成 / 自回归扩散模型  
**关键词**: 自回归视频生成, 暴露偏差, 分布匹配, 实时视频生成, KV缓存  
**网页版**: [https://papernotes.org/NeurIPS2025/video_generation/self_forcing_bridging_the_train-test_gap_in_autoregressive_video_diffusion/](https://papernotes.org/NeurIPS2025/video_generation/self_forcing_bridging_the_train-test_gap_in_autoregressive_video_diffusion/)  

## 一句话总结

提出 Self Forcing 训练范式，通过在训练时执行自回归自展开（self-rollout）并使用整体视频级分布匹配损失（DMD/SiD/GAN），消除了 Teacher Forcing 和 Diffusion Forcing 中训练-推理分布不匹配导致的暴露偏差问题，基于 Wan2.1-1.3B 实现了单 GPU 上 17 FPS 实时流式视频生成，同时质量匹敌甚至超越慢几十倍的双向扩散模型。

## 研究背景与动机

视频扩散模型近年取得巨大进展，但主流方法（如 Wan2.1、Sora）采用双向注意力同时去噪所有帧，存在两个根本限制：(1) 未来帧可以影响过去帧，不符合因果结构；(2) 必须一次生成整段视频，无法支持实时流式应用。

自回归 (AR) 模型逐帧生成视频，天然适合实时交互场景（游戏模拟、机器人、直播等），但面临**暴露偏差 (Exposure Bias)** 这一核心挑战。具体表现为两种主流训练范式都存在训练-推理分布不匹配：

**Teacher Forcing (TF)**：训练时用真实帧作为上下文去噪下一帧，但推理时必须依赖自己之前生成的不完美帧——训练从未见过自己的错误输出，误差不断累积。

**Diffusion Forcing (DF)**：训练时给上下文帧加独立噪声，虽然覆盖了"干净上下文+噪声当前帧"的推理场景，但训练输出本身仍不属于模型推理时的真实分布。

CausVid 虽然也尝试用 DMD 匹配分布，但由于训练时使用 DF 输出（不是模型推理分布），实质上匹配的是错误的分布。

Self Forcing 的核心思路受 GAN 启发：**GAN 的生成器在训练和推理时走完全相同的过程，天然避免暴露偏差。** 应用到自回归视频扩散中，就是在训练时也必须让模型"吃自己的输出"。

## 方法详解

### 整体框架

Self Forcing 在后训练 (post-training) 阶段实施。训练时，模型通过自回归自展开按帧依次生成视频：每一帧的去噪以前面自己生成的帧（而非真实帧）为条件，利用 KV 缓存维持因果依赖。生成完整视频后，应用整体级别的分布匹配损失将生成视频分布对齐到真实视频分布。这完美镜像了推理过程，从根本上消除了暴露偏差。

### 关键设计

1. **Few-Step 扩散模型 + 随机梯度截断**：朴素地对多步扩散的完整自回归链进行反向传播计算量极大。为此，Self Forcing 使用 4 步扩散模型近似每帧的条件分布，并将梯度反传限制在每帧最后一个去噪步（随机采样 s ∈ [1,T]）。同时在帧间截断梯度——KV 缓存的梯度不回传到前面的帧。这使得训练在保持效果的同时计算可行。

2. **整体分布匹配损失**：框架支持三种不同的分布匹配目标函数：

    - **DMD (Distribution Matching Distillation)**：最小化反向 KL 散度，利用真实/伪造分数网络的差异引导梯度更新
    - **SiD (Score Identity Distillation)**：基于 Fisher 散度的分布匹配
    - **GAN (R3GAN)**：相对性配对 GAN 损失 + R1/R2 正则化
   
   关键区别于传统蒸馏：目标不是加速采样，而是通过分布匹配**消除暴露偏差**。三种损失都能取得相当好的效果。

3. **Rolling KV Cache 机制**：实现任意长度视频生成的关键创新。维护固定大小 L 帧的 KV 缓存，当生成新帧时，若缓存已满则移除最早的条目，复杂度仅为 O(TL)。之前的方法（如 CausVid/MAGI-1）在滑窗推理时需要重新计算重叠帧的 KV 缓存，复杂度 O(L² + TL)。但朴素 Rolling KV Cache 会产生严重闪烁——因为第一帧的图像潜变量统计属性特殊，模型训练时总能看到它，但 rolling 时看不到了。解决方案是训练时限制注意力窗口，使模型去噪最后一个块时看不到第一个块，模拟 rolling 场景。

### 损失函数 / 训练策略

DMD 训练使用 Wan2.1-14B 作为真实分数网络，1.3B 作为伪造分数网络。GAN 训练使用 768 的大 batch size 保持稳定性。所有三种 Self Forcing 变体在 64 块 H100 GPU 上仅需约 1.5~3 小时收敛。DMD/SiD 实现完全无数据（data-free），无需真实视频训练数据。

## 实验关键数据

### 主实验

| 模型 | 类型 | 参数量 | 分辨率 | 吞吐率(FPS)↑ | 延迟(s)↓ | VBench Total↑ | Quality↑ | Semantic↑ |
|------|------|--------|--------|-------------|---------|--------------|----------|-----------|
| Wan2.1 | 扩散 | 1.3B | 832×480 | 0.78 | 103 | 84.26 | 85.30 | 80.09 |
| CausVid | 块式AR | 1.3B | 832×480 | 17.0 | 0.69 | 81.20 | 84.05 | 69.80 |
| SkyReels-V2 | 块式AR | 1.3B | 960×540 | 0.49 | 112 | 82.67 | 84.70 | 74.53 |
| **Self Forcing (chunk)** | 块式AR | 1.3B | 832×480 | **17.0** | 0.69 | **84.31** | **85.07** | **81.28** |
| **Self Forcing (frame)** | 逐帧AR | 1.3B | 832×480 | 8.9 | **0.45** | 84.26 | 85.25 | 80.30 |

Self Forcing 在 VBench 上超越了初始化权重 Wan2.1（一个速度慢 150 倍的双向模型），也大幅超过 CausVid。

### 消融实验

| 训练范式 | 分布匹配 | VBench Total↑ (chunk) | VBench Total↑ (frame) | 说明 |
|---------|---------|----------------------|----------------------|------|
| Diffusion Forcing | 无 | 82.95 | 77.24 | DF 在逐帧 AR 下严重退化 |
| Teacher Forcing | 无 | 83.58 | 80.34 | TF 相对稳定但仍有差距 |
| DF + DMD | DMD | 82.76 | 80.56 | ≈ CausVid 复现，匹配错误分布 |
| TF + DMD | DMD | 82.32 | 78.12 | TF 输出 + DMD 也不够好 |
| **Self Forcing** | DMD | **84.31** | **84.26** | 逐帧模式几乎无退化！ |
| **Self Forcing** | SiD | 84.07 | 83.54 | SiD 也很好 |
| **Self Forcing** | GAN | 83.88 | 83.27 | GAN 同样有效 |

### 关键发现

- **暴露偏差的影响在逐帧 AR 中极为显著**：DF 从 chunk 的 82.95 暴跌到 frame 的 77.24，而 Self Forcing 保持 84.31→84.26 几乎不变。这是 Self Forcing 最强的证据。
- CausVid 饱和度随时间累积增加（过饱和伪影）——Self Forcing 完全解决
- Rolling KV Cache 使 10 秒视频的吞吐量从 4.6 FPS（需重算 KV 的方案）提升到 16.1 FPS
- Self Forcing 训练效率出人意料地高：每迭代训练时间与 TF/DF 相当，而在相同墙钟时间下质量更优。原因是 Self Forcing 使用全注意力可利用更高效的 FlashAttention-3 内核

## 亮点与洞察

- **范式级创新**：将"并行预训练+序列化后训练"提升为一个新范式，类似 LLM 中 RLHF 的思路但面向视频生成
- **AR、扩散、GAN 三大生成范式的深度融合**：AR 和扩散模型分别提供链式分解和隐变量分解，GAN 的分布匹配思想则驱动训练——三者互补
- **DMD/SiD 实现无数据训练**：无需任何真实视频训练数据，仅用预训练扩散模型的分数函数就能将双向模型转为高质量自回归模型
- **Rolling KV Cache 的简洁设计**：仅需一行"看不到第一帧"的训练修改就解决了 distribution shift 问题

## 局限与展望

- 生成远超训练上下文长度的视频时质量仍会退化
- 梯度截断策略限制了模型学习长程依赖的能力
- 目前仅验证了 1.3B 模型，更大参数量（如 14B）的 Self Forcing 效果待验证
- 未探索与时间步蒸馏等采样加速技术的组合
- 实时视频生成的伦理风险（深度伪造）需要对应的检测和水印技术

## 相关工作与启发

- CausVid 是最直接的对比基线——Self Forcing 精确指出了其"匹配错误分布"的根本缺陷
- RNN 时代的 Scheduled Sampling 和 SeqGAN 解决类似的暴露偏差问题——Self Forcing 将这一思路升级到视频扩散模型
- GANs 天然没有暴露偏差——核心启发来源
- DeepSeek 的 RLHF/GRPO 在 LLM 中推动了"并行预训练+序贯后训练"范式——Self Forcing 是视频领域的首个对应尝试

## 评分

- 新颖性: ⭐⭐⭐⭐⭐
- 实验充分度: ⭐⭐⭐⭐⭐
- 写作质量: ⭐⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] FreeInit: Bridging Initialization Gap in Video Diffusion Models](../../ECCV2024/video_generation/freeinit_bridging_initialization_gap_in_video_diffusion_models.md)
- [\[ICML 2026\] Light Forcing: Accelerating Autoregressive Video Diffusion via Sparse Attention](../../ICML2026/video_generation/light_forcing_accelerating_autoregressive_video_diffusion_via_sparse_attention.md)
- [\[NeurIPS 2025\] Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation](autoregressive_adversarial_posttraining_for_realtime_interac.md)
- [\[CVPR 2025\] Taming Teacher Forcing for Masked Autoregressive Video Generation](../../CVPR2025/video_generation/taming_teacher_forcing_for_masked_autoregressive_video_generation.md)
- [\[CVPR 2025\] From Slow Bidirectional to Fast Autoregressive Video Diffusion Models](../../CVPR2025/video_generation/from_slow_bidirectional_to_fast_autoregressive_video_diffusion_models.md)

</div>

<!-- RELATED:END -->
