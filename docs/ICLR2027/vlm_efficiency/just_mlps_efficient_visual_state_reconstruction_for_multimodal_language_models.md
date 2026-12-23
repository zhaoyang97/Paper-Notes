---
title: >-
  [论文解读] Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models
description: >-
  [ICLR 2027][VLM Efficiency][视觉状态重建] 本文提出 $\delta$-Vision，用轻量级低秩残差 MLP 适配器直接预测每层视觉记忆并作为只读 KV 上下文供文本检索，在不丢弃任何视觉 token 的前提下将视频推理 FLOPs 降至原模型的 17.90%，在同等计算预算下大幅超越主流视觉 token 剪枝方法。
tags:
  - "ICLR 2027"
  - "VLM Efficiency"
  - "视觉状态重建"
  - "多模态大语言模型"
  - "推理加速"
  - "低秩适配器"
  - "视觉记忆预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models

**会议**: ICLR 2027  
**arXiv**: [2609.34972](https://arxiv.org/abs/2609.34972)  
**OpenReview**: [https://openreview.net/forum?id=WctDNkSMuc](https://openreview.net/forum?id=WctDNkSMuc)  
**领域**: VLM Efficiency  
**关键词**: 视觉状态重建, 多模态大语言模型, 推理加速, 低秩适配器, 视觉记忆预测  
**网页版**: [https://papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/](https://papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/)  

## 一句话总结
本文提出 $\delta$-Vision，用轻量级低秩残差 MLP 适配器直接预测每层视觉记忆并作为只读 KV 上下文供文本检索，在不丢弃任何视觉 token 的前提下将视频推理 FLOPs 降至原模型的 17.90%，在同等计算预算下大幅超越主流视觉 token 剪枝方法。

## 研究背景与动机
多模态大语言模型（MLLM）处理高分辨率图像与长视频时，往往需要输入极长的视觉 token 序列，而这些视觉 token 在内部 LLM 的每一层 Transformer 中都要完整参与自注意力与前馈网络计算，导致推理开销急剧膨胀。现有加速方案（如 FastV、VisionZip、DivPrune、DART、SparseVLM 等训练无关剪枝，以及 LLaVA-Mini、EPIC 等训练式压缩）主要沿序列长度维度删减冗余视觉 token。然而 token 剪枝具有不可逆性：一旦某个视觉 token 在浅层被丢弃，后续深层推理若再需要对应的细粒度视觉证据，便彻底无法回溯。

这一痛点背后的核心矛盾在于：视觉 token 在标准 MLLM 中同时承担「为文本流提供 KV 检索上下文」和「作为活跃隐状态逐层演化」两重角色，而真正导致计算瓶颈的是后者——每层重复执行视觉查询、视觉自注意力与视觉 FFN。作者通过两项实证分析揭示了破局线索：其一，对视觉隐状态和视觉到文本注意力效应做低秩 PCA 干预与奇异值谱分析后发现，视觉表示在隐藏通道维度高度集中，仅保留远小于原生维度的少量主方向（如 $r=128$）即可几乎完全恢复模型准确率；其二，各层视觉状态相对初始视觉嵌入具有极强的可预测性，每层仅用轻量级 MLP 即可高余弦相似度、低均方误差地重建原始 Transformer 演化出的视觉表示。

由此，本文跳出「保留哪些 token」的剪枝范式，转向「如何高效构造每层视觉状态」这一互补维度。**核心 idea：冻结原始 MLLM 骨干，彻底移除视觉 token 的逐层自注意力与 FFN 计算，改用逐层低秩残差 MLP 适配器直接预测或递推生成各层视觉记忆，再经冻结的 K/V 投影作为只读上下文供全部文本查询检索，从而在保留 100% 视觉 token 的同时实现与 5% 剪枝相当的计算开销与显著更高的任务精度。**

## 方法详解

### 整体框架
$\delta$-Vision 在保持视觉编码器、多模态投影器与大语言模型骨干全部冻结的前提下，重构了视觉信息进入 LLM 各层的通路。给定输入图像或视频，视觉编码器与投影器首先提取出 $N_v$ 个初始视觉嵌入 $E \in \mathbb{R}^{N_v \times d}$。在进入第 $l$ 层 Transformer 时，视觉 token 不再作为活跃隐状态参与注意力更新或 FFN 变换，而是交由该层专属的低秩残差视觉记忆适配器直接构造出第 $l$ 层的视觉记忆 $M_l$；随后 $M_l$ 经原始冻结的 LayerNorm 与 K/V 投影矩阵生成只读视觉键值 $(K_l^v, V_l^v)$，供文本侧查询 $Q_l^t$ 联合检索，而视觉侧自身的查询、注意力输出和 FFN 全部省略。训练阶段以原始完整 MLLM 为教师，通过监督知识蒸馏（Supervised-KD）优化全部轻量适配器，并可依据不同层对视觉信息的非均匀依赖在推理时灵活跳过不敏感层的适配器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["视觉输入 + 文本提示"] --> B["冻结视觉编码器与投影器<br/>提取初始视觉嵌入 E"]
    B --> C["低秩残差视觉记忆适配器<br/>嵌入直推 / 递推更新生成 M_l"]
    C --> D["只读视觉 KV 上下文解耦<br/>冻结 LN 与 W_K/W_V 投影<br/>省略视觉 Q、注意力输出与 FFN"]
    D --> E["冻结 LLM 文本流联合注意力<br/>Q_l^t 检索 [K_l^v; K_l^t] 与 [V_l^v; V_l^t]"]
    E --> F["监督知识蒸馏与灵活跳层策略<br/>教师强制 KL 蒸馏 + 跳层加速"]
    F --> G["保留全部视觉 token 的高效输出"]
```

### 关键设计

**1. 低秩残差视觉记忆适配器：用隐藏通道低秩位移替代逐层 Transformer 演化**

原始 MLLM 在每一层都对所有 $N_v$ 个视觉 token 执行完整的自注意力与 FFN 更新，计算量随视觉序列长度线性甚至二次增长；但作者的谱分析与低秩干预实验表明，每层视觉表示相对初始嵌入的变化主要落在低维隐藏子空间内。为此，$\delta$-Vision 为第 $l$ 层设计了一个瓶颈维度为 $r \ll d$（默认 $r=128$）的残差低秩 MLP 适配器，将层特定视觉记忆参数化为对输入状态的全维残差修正：

$$
A_l(X) = X + \Delta_l(X), \quad \Delta_l(X) = \phi(X D_l) U_l
$$

其中 $D_l \in \mathbb{R}^{d \times r}$ 与 $U_l \in \mathbb{R}^{r \times d}$ 分别为降维和升维投影矩阵，$\phi(\cdot)$ 为 SiLU 激活函数，且将 $U_l$ 零初始化使适配器在训练起点等价于恒等映射。这种设计的关键在于它仅约束「状态更新量」的秩不超过 $r$，而通过残差连接保留了视觉记忆本身完整的 $d$ 维表达能力。

围绕该低秩残差结构，论文给出两种实例化变体：一是**嵌入适配器（Embedding Adapter）**，每层直接以初始视觉嵌入 $E$ 为输入预测 $M_l = A_l(E)$，各层视觉记忆在给定 $E$ 后条件独立，天然支持并行计算且无需跨层串行传播；二是**递推适配器（Recurrent Adapter）**，令 $M_0 = E$ 并按 $M_l = A_l(M_{l-1})$ 逐层累积紧凑的低秩修正，在维持极低计算量的同时显式保留了视觉状态的跨层演化轨迹，单图平均精度可在嵌入适配器基础上再提升 1.0 分。

**2. 只读视觉 KV 上下文解耦：保留全部视觉证据并彻底消除视觉侧 Transformer 计算**

传统视觉 token 剪枝之所以在细粒度识别或深层推理上掉点，是因为它在物理上删减了 token 数量 $N_v$；而在标准 MLLM 中，视觉 token 占据大量 FLOPs 的根源在于它们同时充当「被文本检索的外部记忆」和「逐层参与自注意力与 FFN 的活跃状态」。$\delta$-Vision 将这两个角色彻底解耦：每层构造出的视觉记忆 $M_l$ 仅通过原始冻结的 LayerNorm 与键值投影得到 $K_l^v$ 和 $V_l^v$，而只有 $N_t$ 个文本 token 沿用原 Transformer 路径生成查询 $Q_l^t$ 并联合注意视觉与文本键值：

$$
O_l^t = \operatorname{Attn}\left(Q_l^t, [K_l^v; K_l^t], [V_l^v; V_l^t]\right)
$$

由此，视觉查询 $Q_l^v$、视觉注意力输出以及所有视觉 token 的 FFN 计算被完全移除；每层视觉记忆 $M_l$ 作为只读上下文被文本消费后即刻释放，不再受文本侧注意力反向改写，下一层直接由对应适配器生成 $M_{l+1}$。该机制同样适配含线性注意力（如 Qwen3.5-4B 的 Gated DeltaNet）的混合注意力骨干：适配器预测的 $M_l$ 替换视觉位置后经原始冻结投影与门控写入线性注意力递推状态，供后续文本查询读取，同时全注意力层仍直接按只读 KV 方式检索。

**3. 监督知识蒸馏与灵活跳层策略：以冻结骨干低成本对齐教师分布并按层敏感度进一步提速**

由于视觉编码器、投影器与 LLM 骨干完全冻结，如何用少量训练数据让轻量适配器学会提供与原始深层演化等价的视觉上下文至关重要。若仅做标准监督微调（SFT），容易在部分任务（如 GQA）上显著退化；而采用自回归采样的在线策略蒸馏（OPD）虽然有效，却因学生 rollout 带来约 8 倍训练耗时。本文采用教师强制（teacher forcing）下的监督知识蒸馏（Supervised-KD）：教师（原始完整 MLLM）与学生（$\delta$-Vision）共享相同的多模态输入与真值答案前缀，在所有答案位置集合 $\Omega$ 上最小化教师与学生预测分布的前向 KL 散度：

$$
\mathcal{L}_{\mathrm{KD}} = \frac{1}{|\Omega|} \sum_{t \in \Omega} D_{\mathrm{KL}}\left(p_T(\cdot \mid I, x_{1:T}, y_{<t}) \,\|\, p_S(\cdot \mid I, x_{1:T}, y_{<t})\right)
$$

此外，作者通过分层视觉干预实验发现，MLLM 各层对视觉信息的依赖高度不均匀——例如 Qwen3-VL-4B 主要依赖中间层（第 13–22 层），而前 5 层与最后 10 层几乎不敏感；混合注意力模型 Qwen3.5-4B 则高度集中在少数全注意力层（第 11、15 层），取消全部 24 个线性注意力层的视觉写入影响甚微。基于这一洞察，$\delta$-Vision 可在不重训或保持主结构不变的前提下直接跳过浅层与深层不敏感层的适配器，在仅损失约 1.1 分平均精度的情况下将 FLOPs 进一步压缩至 15.64% 并将预填充加速提升至 $1.60\times$。

### 损失函数 / 训练策略
训练时冻结全部骨干权重，仅优化逐层低秩视觉记忆适配器（默认瓶颈秩 $r=128$），并在 Qwen3-VL 上统一关闭 DeepStack 以与剪枝基线公平对比。单图默认配置在 `allenai/pixmo-ask-model-anything` 上使用 8 卡、全局 batch size 32 训练 2,000 步（约 34 分 53 秒）；多图与视频配置混合 20,000 条 `Molmo2-MultiImageQA`、44,000 条 `M4-Instruct-Data` 与 64,000 条 `Video-R1-data`，相同 batch size 训练 4,000 步。优化器为 AdamW，学习率 $5 \times 10^{-5}$，权重衰减 0.01，梯度裁剪 1.0，余弦退火调度配 3% warmup 与 0.1 最小学习率比例。

## 实验关键数据

### 主实验
在 Qwen3-VL-4B 上的 9 个单图基准（MMStar、RWQA、GQA、MMB、MMB-CN、MME、POPE、SQA、VQA-v2）对比结果如下（表 1）：

| 方法 | 类别 / 保留率 | MMStar | RWQA | GQA | MMB | MMB-CN | MME | POPE | SQA | VQA-v2 | 平均分 |
|------|---------------|--------|------|-----|-----|--------|-----|------|-----|--------|--------|
| Qwen3-VL-4B | 上界 (100%) | 64.9 | 71.2 | 61.6 | 87.5 | 87.7 | 84.7 | 89.3 | 93.3 | 80.9 | 80.1 |
| FastV (ECCV24) | 训练无关 (5%) | 34.8 | 43.2 | 39.9 | 59.4 | 56.6 | 67.5 | 60.9 | 72.4 | 50.6 | 53.9 |
| VisionZip (CVPR25) | 训练无关 (5%) | 39.1 | 47.8 | 44.6 | 71.6 | 67.9 | 73.5 | 66.9 | 75.2 | 59.6 | 60.7 |
| DART (EMNLP25) | 训练无关 (5%) | 42.5 | 52.0 | 43.5 | 73.6 | 73.8 | 68.0 | 71.0 | 79.4 | 63.7 | 63.1 |
| DivPrune (CVPR25) | 训练无关 (5%) | 42.8 | 57.1 | 45.0 | 75.9 | 76.0 | 74.5 | 73.4 | 77.0 | 65.7 | 65.3 |
| DivPrune (CVPR25) | 训练无关 (20%) | 53.2 | 63.9 | 55.5 | 84.2 | 83.5 | 81.9 | 86.3 | 84.4 | 75.3 | 74.2 |
| LLaVA-Mini (ICLR25) | 训练式 (5%) | 40.8 | 51.1 | 47.3 | 78.2 | 78.4 | 70.7 | 78.0 | 76.1 | 64.3 | 65.0 |
| EPIC (NeurIPS25) | 训练式 (5%) | 38.4 | 58.8 | 49.2 | 77.8 | 76.2 | 74.7 | 81.2 | 79.6 | 66.0 | 66.9 |
| **$\delta$-Vision (Emb. Adapter)** | **本文 (100% token)** | **54.4** | **62.9** | **56.7** | **84.5** | **82.8** | **80.1** | **87.6** | **82.3** | **78.0** | **74.4** |
| **$\delta$-Vision (Rec. Adapter)** | **本文 (100% token)** | **56.9** | **64.4** | **58.4** | **85.0** | **84.6** | **80.7** | **87.8** | **82.3** | **78.5** | **75.4** |

在 Video-MME 上的推理效率对比（表 2，剪枝方法为 5% 视觉 token 保留率）及多图/视频理解性能（表 4）：

| 方法 | FLOPs (%) | 峰值显存 (GB) | 总加速 | Prefill 加速 | MuirBench | Video-MME | MVBench | 多图/视频平均 |
|------|-----------|---------------|--------|--------------|-----------|-----------|---------|---------------|
| Qwen3-VL-4B (上界) | 100.00 | 12.94 | 1.00× | 1.00× | 53.5 | 52.0 | 61.6 | 55.7 |
| FastV (5%) | 21.49 | 11.26 | 1.22× | 1.41× | 42.1 | 45.3 | 41.2 | 42.9 |
| DART (5%) | 21.23 | 11.12 | 1.13× | 1.24× | 45.1 | 51.3 | 53.3 | 49.9 |
| VisionZip (5%) | 16.62 | 10.58 | 1.30× | 1.45× | 43.6 | 48.2 | 46.5 | 46.1 |
| DivPrune (5%) | 16.58 | 10.60 | 1.30× | 1.47× | 46.1 | 51.3 | 53.3 | 50.2 |
| LLaVA-Mini (5%) | - | - | - | - | 43.8 | 47.5 | 45.2 | 45.5 |
| EPIC (5%) | - | - | - | - | 42.7 | 48.4 | 48.8 | 46.6 |
| **$\delta$-Vision (单图训练)** | **17.90** | **12.97** | **1.30×** | **1.50×** | 40.7 | 50.5 | 57.4 | 49.5 |
| **$\delta$-Vision (多图/视频训练)** | **17.90** | **12.97** | **1.30×** | **1.50×** | **45.5** | **51.0** | **59.5** | **52.0** |

跨骨干泛化实验（表 3，5% 保留率对比）表明，$\delta$-Vision 在 LLaVA-1.5-7B（61.9 vs DivPrune 59.8）、Qwen3-VL-30B-A3B（78.6 vs 71.3）和混合注意力模型 Qwen3.5-4B（71.6 vs 62.7）上均保留了原模型 94%–96% 的性能，且在 LLaVA-1.5-13B、Qwen3-VL-8B 上同样大幅领先。

### 消融实验
汇总训练目标（表 10）、跳层加速（表 14、15）以及与 token 剪枝叠加兼容性（表 13）的关键消融结果（均基于 Qwen3-VL-4B 的嵌入适配器）：

| 配置 | 9 基准平均分 | FLOPs (%) | Prefill 加速 | 训练耗时 / 说明 |
|------|--------------|-----------|--------------|-----------------|
| Emb. Adapter (Init, 未训练) | 60.7 | 17.90 | 1.50× | 零初始化下界，各层共享初始嵌入 $E$ |
| Emb. Adapter + SFT | 68.9 | 17.90 | 1.50× | 23m51s；GQA 严重掉点至 28.6 |
| Emb. Adapter + OPD | 74.0 | 17.90 | 1.50× | 4h38m08s；自回归 rollout 开销大 |
| **Emb. Adapter + Supervised-KD** | **74.4** | **17.90** | **1.50×** | **34m53s；速度较 OPD 快约 8× 且精度最高** |
| w/o First 5 & Last 10 适配器 | 73.3 | 15.64 | 1.60× | 跳层进一步降显存至 11.86 GB，总加速 1.35× |
| w/o First 10 & Last 10 适配器 | 71.9 | 14.89 | 1.64× | 峰值显存 11.49 GB，总加速 1.37× |
| Emb. Adapter + DART (50% 保留) | 73.2 | - | - | 与中等强度剪枝互补，仅降 1.2 分 |
| Emb. Adapter + DivPrune (50% 保留) | 73.1 | - | - | 验证通道维与序列维压缩可正交叠加 |

### 关键发现
- **同等算力下大幅碾压 5% 剪枝，追平甚至反超 20% 剪枝**：在 Qwen3-VL-4B 上，$\delta$-Vision 的嵌入适配器（74.4）与递推适配器（75.4）在 17.90% FLOPs（与 5% 剪枝的 16.58%–23.90% 相当）下，分别领先最强 5% 剪枝基线 DivPrune（65.3）达 9.1 与 10.1 分，并超过 20% 保留率的 DivPrune（74.2）。
- **视觉信息在隐藏维度高度低秩且跨层分布极度不均**：奇异值谱分析（表 5）显示，视觉注意力输出仅需 38.0–103.5（Qwen3-VL-4B）或 29.6–37.6（LLaVA-1.5-7B）个方向即可保留 95% 能量；序列低秩干预（表 6）中，即便屏蔽全部层的视觉到文本注意力后仅恢复 $r=128$ 个方向，Qwen3-VL-4B 的 RWQA 与 MMStar 即可从 46.1/25.6 恢复至 70.7/64.6（接近原版 71.2/64.9）。
- **监督蒸馏远胜直接 SFT，且避免 OPD 的昂贵 rollout**：SFT 仅得 68.9 分（在短答密集的 GQA 上暴跌至 28.6），而 Supervised-KD 用 35 分钟便达到 74.4 分，既快于 OPD 8 倍又精度更高。
- **两类冗余正交互补**：在 $\delta$-Vision 上叠加 50% 保留率的 DART 或 DivPrune 仅掉点 1.2–1.3 分，说明「隐藏通道维压缩视觉状态演化」与「序列维缩减 token 数量」作用于不同来源的冗余。

## 亮点与洞察
- **从「删减 token」转向「重构视觉状态演化路径」的视角切换**：本文没有继续在复杂的 token 重要性打分上内卷，而是精准切入视觉 token 在 MLLM 中「外部记忆 vs 活跃状态」的双重角色，保留前者的同时彻底砍掉后者的逐层重算，开辟了一条与剪枝正交的效率轴线。
- **从机制诊断到方法设计的闭环论证**：作者先用无中心 PCA 低秩投影、奇异值有效秩（ER）以及逐层序列化视觉干预实验，用硬数据证实「低秩充分性」与「层间依赖非均匀性」，再自然引出零初始化低秩残差适配器与跳层加速，动机与方法严丝合缝。
- **即插即用的多架构适配与低训练门槛**：仅需冻结原模型、训练约 35 分钟的轻量级 MLP 即可适配 dense Transformer、MoE（Qwen3-VL-30B-A3B）乃至混合线性注意力模型（Qwen3.5-4B），这一「预计算/轻量预测层特定只读 KV 记忆」的思路也可直接迁移至长文档 RAG、音频多模态大模型及跨模态长上下文检索场景。

## 局限与展望
- **显存占用优势不如序列剪枝**：由于保留了 100% 视觉 token 的 KV 缓存，Video-MME 上 $\delta$-Vision 的峰值显存为 12.97 GB（略高于原版 12.94 GB），而 5% 剪枝的 VisionZip/DivPrune 可降至 10.58–10.60 GB；在极长视频或受显存带宽限制的解码阶段，需配合跳层（降至 11.49 GB）或与轻度 token 剪枝、KV 量化联用。
- **需要针对每个骨干单独轻量训练，且对多图分布敏感**：与训练无关的剪枝不同，$\delta$-Vision 需要几十分钟的蒸馏训练；表 4 显示仅用单图数据训练的适配器在多图基准 MuirBench 上会从 53.5 掉至 40.7，必须补充多图/视频数据才能恢复到 45.5（仍略低于 20% 保留率的剪枝方法）。
- **固定统一秩与手工跳层仍有优化空间**：目前各层统一使用 $r=128$ 且跳层区间靠经验/干预手工选定，未来可结合层间敏感度自动分配异构秩（如中间层高秩、首尾层极低秩或跳过），并探索结合动态 token 合并进一步降低长视频的 KV 显存占用。

## 相关工作与启发
- **vs DivPrune / DART / VisionZip / FastV（视觉 token 剪枝）**：它们通过缩减视觉序列长度 $N_v$ 换取加速与显存下降，但不可逆丢弃视觉证据，在 5% 极端压缩下精度断崖式下跌；$\delta$-Vision 保留全部 $N_v$ 个 token 而压缩其逐层通道演化，在同等 FLOPs 下精度高出近 10 分，且两者可组合使用，但 $\delta$-Vision 需短暂蒸馏训练且不自动缩减 KV cache 显存。
- **vs ShortV / EE-MLLM（层间/算子级视觉计算删减）**：它们直接冻结不重要层的视觉 token 或删去视觉自注意力，仍属于在原始计算图上做删减；$\delta$-Vision 则学习一条独立的轻量低秩残差通路主动重建每层所需视觉状态，在全部层替代演化后仍能保留 93%–96% 原模型性能。
- **vs KV Prediction（辅助模型预测 KV cache）**：KV Prediction 用一个独立小模型直接预测大模型的 KV cache；$\delta$-Vision 则在 KV 投影之前用逐层低秩适配器预测视觉记忆并复用原始冻结的 LayerNorm 与 $W_K, W_V$，参数更轻且与原骨干对齐更紧密。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出视觉 token 剪枝惯性，系统揭示视觉隐状态低秩可预测性并提出只读视觉记忆重构范式，视角清晰且极具启发性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 个不同规模与架构骨干、单图/多图/视频 12 个基准、真实 FLOPs/显存/时延实测，以及谱分析、序列干预、蒸馏目标、跳层与剪枝兼容性消融。
- 写作质量: ⭐⭐⭐⭐⭐ 从经验观察到理论直觉再到方法与诊断实验层层递进，逻辑流畅、图表直观。
- 价值: ⭐⭐⭐⭐⭐ 为长视觉序列 MLLM 推理加速提供了与序列剪枝正交的实用方案，训练成本低且易于在工程中与 KV 压缩或轻度剪枝结合。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)
- [\[CVPR 2026\] VQRAE: Representation Quantization Autoencoders for Multimodal Understanding, Generation and Reconstruction](../../CVPR2026/vlm_efficiency/vqrae_representation_quantization_autoencoders_for_multimodal_understanding_gene.md)
- [\[ICCV 2025\] ShortV: Efficient Multimodal Large Language Models by Freezing Visual Tokens in Ineffective Layers](../../ICCV2025/vlm_efficiency/shortv_efficient_multimodal_large_language_models_by_freezing_visual_tokens_in_i.md)
- [\[ICLR 2026\] Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models](../../ICLR2026/vlm_efficiency/photon_speedup_volume_understanding_with_efficient_multimodal_large_language_mod.md)
- [\[CVPR 2026\] AdaptVision: Efficient Vision-Language Models via Adaptive Visual Acquisition](../../CVPR2026/vlm_efficiency/adaptvision_efficient_vision-language_models_via_adaptive_visual_acquisition.md)

</div>

<!-- RELATED:END -->
