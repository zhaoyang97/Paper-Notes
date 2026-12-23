---
title: >-
  [论文解读] LETHE: Defending against Unauthorized Image-to-Video Generation via Value Diversity Collapse
description: >-
  [ICLR 2027][安全][图像到视频生成] 本文从凸几何视角揭示了现代 DiT 架构图像到视频（I2V）扩散模型中参考帧值向量分布范围决定后续帧读取多样性的机理，提出结合值坍缩损失与注意力吸引损失的保护性扰动方法 LETHE，在 Wan2.1 与 CogVideoX 上全面大幅领先现有防御基线。
tags:
  - "ICLR 2027"
  - "安全"
  - "图像到视频生成"
  - "保护性扰动"
  - "对抗防御"
  - "注意力机制"
  - "值多样性坍缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LETHE: Defending against Unauthorized Image-to-Video Generation via Value Diversity Collapse

**会议**: ICLR 2027  
**arXiv**: [2610.13333](https://arxiv.org/abs/2610.13333)  
**OpenReview**: [https://openreview.net/forum?id=Lp8CoFiT2L](https://openreview.net/forum?id=Lp8CoFiT2L)  
**领域**: 安全  
**关键词**: 图像到视频生成, 保护性扰动, 对抗防御, 注意力机制, 值多样性坍缩  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/](https://papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/)  

## 一句话总结
本文从凸几何视角揭示了现代 DiT 架构图像到视频（I2V）扩散模型中参考帧值向量分布范围决定后续帧读取多样性的机理，提出结合值坍缩损失与注意力吸引损失的保护性扰动方法 LETHE，在 Wan2.1 与 CogVideoX 上全面大幅领先现有防御基线。

## 研究背景与动机
现代基于 Diffusion Transformer（DiT）的图像到视频（I2V）生成模型（如 Wan2.1 与 CogVideoX）已经能够仅凭一张参考照片和一段文本提示，合成主体外观高度一致、动作自然流畅的视频。这种能力在降低内容创作门槛的同时，也带来了严重的隐私与名誉滥用风险：恶意使用者可以直接将他人公开发布的个人照片驱动为虚假视频。为从源头阻断未经授权的伪造，研究者提出了保护性扰动（protective perturbation），即在发布图像前主动加入微小且人眼不易察觉的对抗噪声，使扩散模型无法忠实还原原图身份或生成高质量视频。

然而，将保护性扰动迁移到现代 DiT-based I2V 模型时，现有方法往往力不从心。早期的 PhotoGuard、AdvDM、SDS+ 主要面向图像编辑与个性化定制，通过干扰 VAE 潜表示或最大化去噪损失起作用；近期面向 I2V 的 I2VGuard 与 Anti-Prompt 虽开始针对视频扩散模型设计中间特征或去噪目标，但在常用的 $\ell_\infty$ 扰动预算 $\epsilon=16/255$ 下，它们通常只能引入局部伪影或轻微视觉变化，生成视频中的人物身份和外貌依然清晰可辨。核心症结在于：在深度堆叠的时空自注意力网络中，参考图像的特征究竟通过什么机制传递给后续帧、哪一内部物理量决定了参考信息的复现上限，此前缺乏清晰的理论刻画，导致现有方法只能在间接代理目标上消耗有限的扰动预算。

本文选择直击 I2V 模型的参考信息读取通路：在全时空注意力中，后续帧的查询（query）通过与参考帧键（key）匹配来加权读取参考帧值（value）。作者从凸包几何视角证明，无论注意力权重如何分配，后续帧读取结果的方差上界都受限于参考帧值向量最小包围球的半径；且直接干预实验表明，仅将该半径收缩 30% 就足以让生成视频彻底退化为不可辨识的色块。**核心 idea：通过「值坍缩」与「注意力吸引」两个互补目标联合优化图像扰动——前者将参考帧的值向量压缩到高度一致的均值附近以掐断可读内容的多样性，后者抬高后续帧对参考帧键的平均注意力 logit，把后续帧的读取流量强行吸向这些已被掏空的参考词元，从而在标准预算下实现彻底且鲁棒的防滥用保护。**

## 方法详解

### 整体框架
给定待发布的原始参考图像 $x_{\mathrm{ref}}$，防守方在 $\ell_\infty$ 预算 $\|\delta\|_\infty \le \epsilon$ 约束下优化加性扰动 $\delta$，得到受保护图像 $x' = x_{\mathrm{ref}} + \delta$ 后再公开。优化过程在代理 I2V 模型的去噪前向通路中展开：于采样的去噪时间步 $t$ 与选定的注意力层和头集合 $\mathcal{B}$ 内，提取参考帧词元对应的键向量与值向量以及后续帧词元的平均查询向量，分别计算「值坍缩目标」与「注意力吸引目标」并加权求和，最后通过 100 步带冲量的 MI-FGSM 迭代更新扰动 $\delta$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始参考图像 x_ref<br/>初始化扰动 δ"] --> B["加扰图像 x' = x_ref + δ<br/>输入代理 I2V 模型 (时间步 t)"]
    B --> C["提取时空注意力层与头集合 B 中的<br/>参考帧 K/V 与后续帧平均 Q"]
    C --> D["值坍缩目标<br/>压低参考帧值向量相对均值的方差占比"]
    C --> E["注意力吸引目标<br/>抬高后续帧平均查询对参考帧平均键的 logit"]
    D --> F["联合目标 L_vc + α L_aa<br/>MI-FGSM 迭代更新 δ (||δ||_∞ ≤ ε)"]
    E --> F
    F -->|未达 100 步| B
    F -->|收敛完成| G["输出受保护图像 x'"]
```

### 关键设计

**1. 凸几何读取通路分析：定位参考帧值多样性作为高效破坏杠杆**

现代 DiT-based I2V 模型将参考图像编码为对齐首帧的 $N$ 个参考词元，而 MLP 与归一化层均逐词元独立计算，因此跨帧搬运视觉信息的唯一主干是时空注意力。在单个注意力头中，第 $m$ 个后续帧词元从参考词元读取的内容 $o_m = \sum_{i=1}^N \alpha_{mi} v_i$ 满足权重非负且和为一，因此必然落在参考值向量集合 $\{v_1,\dots,v_N\}$ 张成的凸包内部。作者在 Proposition 1 中证明，若令 $R(V) = \min_c \max_i \|v_i - c\|$ 表示这组参考值向量最小包围球的半径，则无论注意力权重如何分布，所有 $M$ 个后续帧词元读取结果的方差都严格受限于该半径平方：

$$\frac{1}{M}\sum_{m=1}^{M}\big\|o_{m}-\bar{o}\big\|^{2}\;\leq\;R(V)^{2}$$

这一上界揭示了即使不直接破坏复杂的查询-键匹配结构，只要把参考值向量的分布范围压缩，不同位置的后续帧词元（如人脸与背景）就无法再读出有区分度的外观特征。作者进一步在真实 I2V 模型上进行了直接值向量收缩干预实验（将每个参考值向量向球心线性拉近至比例 $\gamma$），发现仅收缩 20%（$\gamma=0.8$）人脸即出现明显伪影，收缩 30%（$\gamma=0.7$）整个视频便彻底崩溃为无法辨认主体的色块，且即便只在部分层和时间步施加同样有效，而同量级随机扰动几乎无此效果，从而验证了值多样性坍缩的高效性。

**2. 值坍缩目标：用尺度不变的能量方差比替代难优化的包围球半径**

尽管最小包围球半径 $R(V)$ 在理论上界上清晰直观，但直接优化它面临三大障碍：每次前向都需解最小包围球问题、梯度极其稀疏（只落在边界少数几个最远向量上），以及不同层和不同头之间的数值尺度差异很大、难以直接聚合。

为此，作者设计了可微且对所有参考词元都有稠密梯度的「值坍缩损失」$\mathcal{L}_{\mathrm{vc}}$。利用能量分解恒等式 $\sum_i \|v_i\|^2 = \sum_i \|v_i - \bar{v}\|^2 + N\|\bar{v}\|^2$，每个选定层和头的损失项衡量的是参考值向量中「未被所有参考词元共享的偏离能量」占总能量的比例：

$$\mathcal{L}_{\mathrm{vc}}(\delta)\;=\;\mathbb{E}_{t}\sum_{(\ell,h)\in\mathcal{B}}\frac{\sum_{i=1}^{N}\big\|v_{i}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)-\bar{v}^{(\ell,h,t)}\big\|^{2}}{\sum_{i=1}^{N}\big\|v_{i}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)\big\|^{2}}$$

最小化该比值会迫使总能量集中到公共均值向量 $\bar{v}$ 上，把所有参考帧值向量拉向同一个方向。更重要的是，当总能量非零时，每一项天然有界于 $[0,1]$ 且对值向量的整体缩放完全不变，因此无需逐层调参或归一化即可跨层、跨头直接相加，大幅提升了扰动预算的利用效率。

**3. 注意力吸引目标：拉高参考帧键的匹配分数以放大坍缩破坏**

仅靠 $\mathcal{L}_{\mathrm{vc}}$ 存在一个现实漏洞：理论推导中注意力权重是在参考帧词元内部归一化的，但在真实全序列注意力中，后续帧词元还会把注意力分配给其他视频帧词元或文本/图像条件嵌入词元。如果参考帧在值坍缩后恰好失去注意力权重，后续帧仍可能借助其他词元绕开破坏、部分维持画面结构。

为封堵这一旁路，LETHE 引入互补的「注意力吸引损失」$\mathcal{L}_{\mathrm{aa}}$，通过扰动调整参考帧的键向量，提高后续帧平均查询 $\bar{q}$ 到参考帧平均键 $\bar{k}$ 的平均注意力 logit：

$$\mathcal{L}_{\mathrm{aa}}(\delta)\;=\;-\,\mathbb{E}_{t}\sum_{(\ell,h)\in\mathcal{B}}\frac{\bar{q}^{(\ell,h,t)\top}\,\bar{k}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)}{\sqrt{d}}$$

优化过程中将 $\bar{q}$ 视为常数（因为攻击阶段后续帧查询由用户生成过程决定，扰动只应经由参考帧键生效，同时这也显著降低了反向传播计算开销）。由于现代 DiT 模型（如 Wan2.1、CogVideoX）普遍采用 QK-Normalization，键向量范数受限，因此优化器无法靠简单放大键范数来作弊，而是必须真正把参考帧键的方向对齐到后续帧查询分布上，迫使后续帧把更高比例的注意力投向已经高度同质化的参考值向量，从而同时锁死读取内容的「质」与「源」。

### 损失函数 / 训练策略
最终保护性扰动通过联合最小化两项互补损失求解：

$$\min_{\|\delta\|_{\infty}\leq\epsilon}\ \mathcal{L}_{\mathrm{Lethe}}(\delta)\;=\;\mathcal{L}_{\mathrm{vc}}(\delta)+\alpha\,\mathcal{L}_{\mathrm{aa}}(\delta)$$

其中 $\epsilon$ 为 $\ell_\infty$ 扰动预算（默认 $16/255$），$\alpha$ 用于平衡值坍缩与注意力吸引两项权重。作者采用带冲量的迭代快速梯度符号法（MI-FGSM）优化 100 步生成最终受保护图像 $x' = x_{\mathrm{ref}} + \delta$；优化仅依赖代理模型前向提取目标层与头集合 $\mathcal{B}$ 的注意力统计量，无需对视频扩散模型权重做任何微调。

## 实验关键数据

### 主实验
作者基于 CelebV-Text（特写人像）与 Kinetics-700（自然场景人体动作）各筛选 350 个不同身份的高质量视频，抽取清晰人脸首帧并人工核验编写 I2V 动作提示词，构建了两个以人为中心的 I2V 防护评测基准。评价指标包括身份相似度（ArcFace 的 ISM-A 与 FaceNet 的 ISM-F，越低保护越强）和 Q-Align 生成质量（帧级 QAF 与视频级 QAV，越低保护越强）。在 Wan2.1-I2V-14B 与 CogVideoX-5B-I2V 白盒设定（$\epsilon=16/255$）下，LETHE 在全部 16 项指标组合上均取得最优：

| 模型 | 方法 | CelebV ISM-A ↓ | CelebV ISM-F ↓ | CelebV QAF ↓ | CelebV QAV ↓ | Kinetics ISM-A ↓ | Kinetics ISM-F ↓ | Kinetics QAF ↓ | Kinetics QAV ↓ |
|------|------|----------------|----------------|--------------|--------------|------------------|------------------|----------------|----------------|
| Wan2.1 | Clean | 0.8173 | 0.8725 | 0.9123 | 0.9462 | 0.7584 | 0.8242 | 0.7974 | 0.8381 |
| Wan2.1 | PhotoGuard | 0.7344 | 0.8224 | 0.6368 | 0.6967 | 0.6945 | 0.7747 | 0.5824 | 0.6404 |
| Wan2.1 | SDS+ | 0.6758 | 0.8018 | 0.5894 | 0.6469 | 0.6119 | 0.7377 | 0.5449 | 0.5969 |
| Wan2.1 | AdvDM | 0.6082 | 0.7470 | 0.6199 | 0.6866 | 0.5621 | 0.6914 | 0.5623 | 0.6176 |
| Wan2.1 | I2VGuard | 0.5818 | 0.7263 | 0.6285 | 0.7045 | 0.5666 | 0.6952 | 0.5843 | 0.6497 |
| Wan2.1 | Anti-Prompt | 0.5237 | 0.7122 | 0.8447 | 0.8985 | 0.4956 | 0.6663 | 0.7341 | 0.8011 |
| Wan2.1 | **LETHE (Ours)** | **0.4280** | **0.5308** | **0.3970** | **0.4976** | **0.4125** | **0.4957** | **0.3852** | **0.4745** |
| CogVideoX | Clean | 0.6611 | 0.7785 | 0.8561 | 0.9123 | 0.5742 | 0.7105 | 0.7623 | 0.8198 |
| CogVideoX | I2VGuard | 0.4920 | 0.6831 | 0.7035 | 0.7751 | 0.4535 | 0.6215 | 0.5763 | 0.6527 |
| CogVideoX | PhotoGuard | 0.4440 | 0.6236 | 0.5538 | 0.6532 | 0.4302 | 0.5912 | 0.5619 | 0.6519 |
| CogVideoX | AdvDM | 0.4356 | 0.6339 | 0.5315 | 0.5750 | 0.3854 | 0.5762 | 0.5191 | 0.5514 |
| CogVideoX | SDS+ | 0.4093 | 0.6104 | 0.5050 | 0.5549 | 0.3729 | 0.5617 | 0.4879 | 0.5273 |
| CogVideoX | Anti-Prompt | 0.3424 | 0.5598 | 0.7131 | 0.7769 | 0.3522 | 0.5621 | 0.7046 | 0.7650 |
| CogVideoX | **LETHE (Ours)** | **0.2968** | **0.4895** | **0.4235** | **0.4946** | **0.2523** | **0.4299** | **0.4223** | **0.4828** |

### 消融实验
在 Wan2.1 上对两个互补损失项进行消融（三次随机种子均值）：

| 数据集 | 配置 | ISM-A ↓ | ISM-F ↓ | QAF ↓ | QAV ↓ | 说明 |
|--------|------|---------|---------|-------|-------|------|
| CelebV-Text | Clean | 0.8173 | 0.8725 | 0.9123 | 0.9462 | 无保护原图基线 |
| CelebV-Text | 仅 $\mathcal{L}_{\mathrm{vc}}$ | 0.5899 | 0.6827 | 0.5224 | 0.6009 | 单独值坍缩已带来显著身份与画质下降 |
| CelebV-Text | $\mathcal{L}_{\mathrm{vc}} + \mathcal{L}_{\mathrm{aa}}$ (LETHE) | **0.4280** | **0.5308** | **0.3970** | **0.4976** | 加入注意力吸引后四项指标进一步大幅下降 |
| Kinetics-700 | Clean | 0.7584 | 0.8242 | 0.7974 | 0.8381 | 无保护原图基线 |
| Kinetics-700 | 仅 $\mathcal{L}_{\mathrm{vc}}$ | 0.5084 | 0.6127 | 0.4600 | 0.5324 | 单独值坍缩已强于多数基线 |
| Kinetics-700 | $\mathcal{L}_{\mathrm{vc}} + \mathcal{L}_{\mathrm{aa}}$ (LETHE) | **0.4125** | **0.4957** | **0.3852** | **0.4745** | 两项协同放大破坏，达到最优 |

### 关键发现
- **身份与画质同步破坏**：此前最强的 I2V 防御基线 Anti-Prompt 虽能较明显降低身份相似度（如 Wan2.1 CelebV ISM-A 降至 0.5237），但生成画质几乎未受损（QAF 0.8447、QAV 0.8985）；而 LETHE 将 ISM-A 压至 0.4280 的同时把 QAF 压到 0.3970，在 Qwen3-VL-8B-Instruct 的 MLLM 四维评测（主体保持、结构一致、动态一致、伪影抑制）中也全面领先。
- **极高的预算效率**：在扰动预算消融中，LETHE 仅用一半预算（$\epsilon=8/255$）就在 Wan2.1 CelebV-Text 上取得 ISM-A 0.58、QAV 0.69 的保护效果，已经与多个强基线在 $\epsilon=16/255$ 下的表现相当。
- **跨架构迁移与抗净化鲁棒性**：在 Wan2.1 上优化的扰动迁移到同架构的 LightX2V 与 AccVideo 时仍能使四项指标相对下降约 40%，迁移到结构差异很大的 LTX-Video 与 UNet 架构 SVD 时仍带来约 30% 的 ISM 降幅并全面优于 Anti-Prompt；面对 JPEG 压缩（$q=70$）、3-bit 颜色量化、高斯噪声/模糊以及 Super-Res、DiffPure、IMPRESS、GrIDPure 等对抗净化器时，即使专用净化器也只能把 ISM-A 从 0.43 拉回至约 0.56（仍远低于干净图的 ~0.80），且跨不同提示词与随机种子的波动不超过约 0.03。

## 亮点与洞察
- **凸包半径上界直击注意力读取本质**：用最小包围球半径把「值向量多样性」与「后续帧读取方差」用极其简洁的凸几何不等式联系起来，避开了分析深层非线性扩散轨迹的繁琐，直接指出最具杠杆效应的干预点。
- **从理论量到可微代理的工程转换干净利落**：将难优化、梯度稀疏、跨层尺度不一的最小包围球半径，转化为有界于 $[0,1]$、缩放不变且对全部参考词元稠密可微的能量方差比，使跨层跨头联合优化无需繁琐校准。
- **「掏空内容 + 劫持流量」的双目标协同**：只塌缩参考值可能被全序列注意力绕过，于是同步拉高参考键的平均注意力 logit，把后续帧的读取注意力「锁死」在被污染的参考词元上；这种「降熵 + 吸流」思路也可迁移到保护图像免受多模态编辑、上下文图像生成（in-context image generation）或长视频参考帧锚点滥用等基于注意力的条件生成任务。

## 局限与展望
- **依赖白盒代理模型与跨架构迁移的机理尚未完全明晰**：虽然扰动从 Wan2.1 迁移到 SVD、LTX-Video 时依然有效，但跨架构性能相对白盒仍有明显回落，作者也指出对跨架构迁移机理的深入剖析仍留待未来工作。
- **超参数与计算开销细节在正文披露有限**：正文未详细给出 $\alpha$、目标层/头集合 $\mathcal{B}$ 的选择敏感性以及 100 步 MI-FGSM 在 14B 模型上生成单张受保护图像的显存与时间成本，实际落地到普通用户端（轻量终端快速加扰）可能需要进一步加速或代理模型蒸馏。
- **面对自适应攻击与强净化仍存在一定恢复空间**：IMPRESS 和 GrIDPure 等专门去除保护性扰动的净化器可将 ISM-A 从 0.43 恢复到约 0.56，未来可结合 EoT（Expectation over Transformation）或面向扩散净化的联合对抗训练进一步增强抗净化韧性；此外，若模型没有 QK-Normalization，$\mathcal{L}_{\mathrm{aa}}$ 也需显式加入键范数约束以防退化。

## 相关工作与启发
- **vs PhotoGuard / AdvDM / SDS+**：它们主要面向文本到图像编辑与定制，通过扰动 VAE 潜特征或最大化去噪误差破坏生成；LETHE 指出这类间接代理目标在深层 DiT 视频模型上预算分散，改为直接瞄准参考帧到后续帧的时空注意力读取通路，同等预算下破坏力显著更强。
- **vs I2VGuard / Anti-Prompt**：二者专门面向 I2V 生成，但主要作用在编码器、提示词交互或通用中间特征上（如 Anti-Prompt 偏向削弱身份一致而保持较高视频画质）；LETHE 从参考值凸包几何出发同时击溃身份还原与时空视觉质量，且在半预算与黑盒迁移上优势明显。
- **vs Rolling Forcing / Deep Forcing 等长视频首帧锚点方法**：长视频生成研究正向利用「保留首帧词元作为注意力锚点」来维持长程主体一致性，而 LETHE 恰好反向利用同一通路实施防御——把首帧锚点变成低信息熵的注意力陷阱，构成很有启发性的攻防镜像。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从凸包几何视角定位 I2V 参考帧值多样性这一关键杠杆，并设计「值坍缩 + 注意力吸引」协同防御，切入点非常精准。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖两个主流 DiT 模型、四个黑盒迁移模型、八种变换与净化器、MLLM 评测及自建双人像基准，唯一不足是正文缺少 $\alpha$/层选择消融与运行耗时报告。
- 写作质量: ⭐⭐⭐⭐⭐ 问题分析—理论命题—干预验证—方法设计—实验评估环环相扣，数学表述克制且直觉清晰。
- 价值: ⭐⭐⭐⭐⭐ 针对日益严峻的个人照片被滥用于 I2V 深度伪造的现实威胁，提供了高预算效率的防御范式与两个可复用的评测基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] ImageSentinel: Protecting Visual Datasets from Unauthorized Retrieval-Augmented Image Generation](../../NeurIPS2025/llm_safety/imagesentinel_protecting_visual_datasets_from_unauthorized_retrieval-augmented_i.md)
- [\[ICLR 2027\] CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak](cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak.md)
- [\[NeurIPS 2025\] Watermarking Autoregressive Image Generation](../../NeurIPS2025/llm_safety/watermarking_autoregressive_image_generation.md)
- [\[ICLR 2027\] Securing Computer-Use Agents Against Branch Steering Attacks](securing_computer-use_agents_against_branch_steering_attacks.md)
- [\[ICCV 2025\] Temporal Unlearnable Examples: Preventing Personal Video Data from Unauthorized Exploitation](../../ICCV2025/llm_safety/temporal_unlearnable_examples_preventing_personal_video_data_from_unauthorized_e.md)

</div>

<!-- RELATED:END -->
