---
title: >-
  [论文解读] Simplifying and Improving On-Policy Distillation for Few-Step Diffusion
description: >-
  [ICLR 2027][图像生成][少步扩散蒸馏] 本文提出完全基于回归的在策略少步扩散蒸馏框架 SMD，在直接速度匹配基线上引入仅用于训练的零积分残差分支 Pivot 与弱教师排斥项，在不改动学生模型结构与推理流程的前提下，在 4-NFE 下覆盖图像、编辑、3D、视频与 33B 音视频联合生成并超越多项强基线与多步教师。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "少步扩散蒸馏"
  - "在策略蒸馏"
  - "速度匹配"
  - "代理路径"
  - "教师排斥正则"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Simplifying and Improving On-Policy Distillation for Few-Step Diffusion

**会议**: ICLR 2027  
**arXiv**: [2610.18472](https://arxiv.org/abs/2610.18472)  
**OpenReview**: [https://openreview.net/forum?id=Gw5ySwdrU1](https://openreview.net/forum?id=Gw5ySwdrU1)  
**领域**: 图像生成  
**关键词**: 少步扩散蒸馏, 在策略蒸馏, 速度匹配, 代理路径, 教师排斥正则  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/](https://papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/)  

## 一句话总结
本文提出完全基于回归的在策略少步扩散蒸馏框架 SMD，在直接速度匹配基线上引入仅用于训练的零积分残差分支 Pivot 与弱教师排斥项，在不改动学生模型结构与推理流程的前提下，在 4-NFE 下覆盖图像、编辑、3D、视频与 33B 音视频联合生成并超越多项强基线与多步教师。

## 研究背景与动机
扩散模型与流匹配模型已经成为图像、视频与 3D 生成的基础架构，但推理阶段需要数十乃至上百次串行函数评估（NFE），严重制约了实时与交互式部署。少步蒸馏通过将预训练多步教师压缩到极少步数来加速采样，其中在策略蒸馏（在学生自身采样轨迹的状态上训练学生）已成为主流范式。以 Distribution Matching Distillation（DMD）及其变体为代表的分布匹配方法，通过对学生生成样本重新加噪并维护一个在线 fake score 网络来近似逆 KL 梯度，但在实践中常出现多样性退化、训练动态不稳定和画面过饱和等问题。

为了绕开在线分数估计和对抗训练的不稳定性，近期以 $\pi$-Flow 和 PDD 为代表的轨迹回归方法改为在每个采样区间内用教师预测直接监督学生轨迹。然而，这些方法面临一个核心矛盾：在粗粒度采样步长内，密集的教师速度场往往存在显著曲率变化，单一的学生常值速度难以同时贴合区间内所有局部速度；为此，$\pi$-Flow 引入网络无关的策略与子步积分，PDD 引入可融合的并行解码头，都给生成器带来了额外的结构或推理组件，而作者进一步观察到，单纯的在策略局部速度匹配在图像生成上已经表现很强，但在视频等高曲率模态上会因目标冲突出现明显的训练抖动。

本文的目标是在保持纯回归、无 fake score 网络、无对抗训练且不改变部署生成器结构的前提下，同时解决高曲率区间的优化冲突与模式误差。**核心 idea：用仅在训练期启用、满足零积分约束的轻量残差分支 Pivot 吸收粗步长内的局部速度变化，同时构造同一教师的弱参考预测作为负信号施加排斥正则，构成 Simplified Matching Distillation（SMD）。**

## 方法详解

### 整体框架
SMD 完全以无目标数据的在策略采样展开（on-policy rollout）方式训练少步学生模型：每轮训练从高斯噪声出发，按预设粗时间网格逐步推进学生状态，且跨步长阻断梯度。在每一个粗步长内，学生只需前向一次输出区间平均速度并保留靠后层的特征；训练期附加的 Pivot 分支据此预测零积分速度残差，构造出起终点与学生粗步长完全一致的弯曲代理路径。随后在该代理路径上随机采样中间查询点，同时查询冻结教师的目标速度与弱参考速度，用“模仿目标 + 排斥弱参考”的回归损失联合更新学生与 Pivot；到了推理阶段，Pivot 与教师全部移除，学生直接按原始架构执行粗步长欧拉更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高斯噪声 + 条件<br/>按粗时间网格逐步展开"] --> B["在策略速度匹配基线<br/>学生预测粗步速度并保留末段特征"]
    B --> C["Pivot 零积分代理路径<br/>预测基函数系数构造局部弯曲路径"]
    C --> D["中间查询点采样<br/>同时查询冻结教师的目标与弱参考"]
    D --> E["弱参考教师排斥正则<br/>模仿目标速度并远离弱参考速度"]
    E -->|跨步阻断梯度继续展开| B
    E -->|推理阶段移除 Pivot 与教师| F["原始学生 4-NFE 粗步长采样"]
```

### 关键设计

**1. 在策略速度匹配基线：不依赖辅助分数网络直接学习粗步长更新**

已有方法往往认为必须依赖 fake score 模型或显式终点监督才能做好少步蒸馏，但本文首先验证了一个极简的纯回归基线。在学生从当前状态 $x_t$ 推进到 $t-\Delta$ 的粗步长内，学生仅预测一个常值速度 $v_\theta = v_\theta(x_t, t)$，沿直线插值构造中间查询状态 $x_\tau = x_t - \tau \Delta v_\theta$（对应时间 $s = t - \tau \Delta$，$\tau \sim \mathcal{U}(0,1)$），并直接最小化学生速度与冻结教师局部速度的均方误差：

$$
\mathcal{L}_{\text{base}} = \mathbb{E}_\tau \left[ \left\| v_\theta - v_T(x_\tau, s) \right\|^2 \right]
$$

整个过程不需要在中间状态再次调用学生，也不需要真实图像或视频作为目标数据。当教师轨迹曲率较低（如 Qwen-Image）时，区间内不同 $\tau$ 处的教师速度方向较为一致，这一目标能快速把原本只描述局部瞬时动力学的预训练权重适配为准确的粗步长积分器；但当教师轨迹曲率较高（如视频模型 Wan2.1-T2V-1.3B 的高噪声区）时，同一区间内的教师速度方向变化剧烈，迫使单个常值 $v_\theta$ 拟合相互冲突的局部目标，导致训练过程中出现质量骤降与反复震荡。

**2. Pivot 零积分代理路径：将区间内局部速度变化从学生粗步长解耦**

为了消除高曲率区间的优化冲突，同时保证推理时学生无需任何子步积分或额外输出头，本文引入仅在训练期启用的轻量残差网络 Pivot（参数为 $\phi$）。Pivot 从学生倒数第 $K$ 层截取特征（块交换分析表明少步生成对网络后段模块最为敏感），经过 $M$ 个 Transformer 块和零初始化的线性投影层，一次性预测 $P$ 组与速度同维度的基函数系数 $a_m$，构成时间相关残差 $r_\phi(\tau) = \sum_{m=1}^P a_m b_m(\tau)$，从而定义代理局部速度 $v(\tau) = v_\theta + r_\phi(\tau)$。关键约束在于所有基函数均满足零积分条件：

$$
\int_0^1 b_m(\tau)\,\mathrm{d}\tau = 0 \implies x_{\tau=1} = x_t - \Delta \int_0^1 v(r)\,\mathrm{d}r = x_t - \Delta v_\theta
$$

在默认的多项式参数化中，路径基函数取 $B_m(\tau) = \tau(1-\tau)(2\tau-1)^{m-1}$，其导数 $b_m(\tau) = B_m'(\tau)$ 天然满足零积分（论文还对比了谱基、分段线性基与配置点基）。零积分保证了代理路径在中间时刻可以自由弯曲以贴合教师的高曲率速度场，并同时修正中间查询状态 $x_\tau$，但起点和终点严格锁死在学生的粗步长更新上。这样学生只需专心学好决定终点的区间平均速度，而局部曲率波动完全交由训练后即丢弃的 Pivot 吸收，实现零推理开销的稳定训练。

**3. 弱参考教师排斥正则：复用同一冻结教师构造负监督以规避劣质模式**

仅靠正向模仿目标教师速度 $v_T(x_\tau, s)$ 时，学生仍可能落入模糊、平淡或语义对齐偏弱的区域。受条件引导思想启发，SMD 在同一查询状态 $(x_\tau, s)$ 上额外获取一个来自同一冻结教师的较弱参考预测 $\tilde{v}_T(x_\tau, s)$，并在速度回归损失中加入排斥项：

$$
\mathcal{L}_{\text{SMD}} = \mathbb{E}_\tau \left[ \left\| v(\tau) - v_T(x_\tau, s) \right\|^2 - \lambda \left\| v(\tau) - \tilde{v}_T(x_\tau, s) \right\|^2 \right], \quad 0 \le \lambda < 1
$$

该负参考预测可按教师的推理机制灵活构造而无需外部模型：对采用无分类器引导（CFG）的教师，可直接取无条件分支（$w=0$）或未增强条件分支（$w=1$）；对嵌入式引导模型，可传入更低的引导尺度；对已将引导蒸馏进权重的模型（如 MiniMax H3），则通过跳过某中间层（如第 25 层）的前向传播得到弱预测。适度的排斥权重（通常 $\lambda \in [0.1, 0.4]$）在不破坏目标模仿的前提下，把学生轨迹推离弱预测对应的劣质模式，显著提升文本渲染、视觉自然度与音视频清晰度。

**4. 超越自蒸馏的灵活扩展：跨模型迁移、多专家路由与双教师因果视频压缩**

由于速度匹配只要求师生输出表征兼容，SMD 天然支持三类扩展场景。其一是跨容量与跨架构蒸馏，例如用 FLUX.2-klein-9B 直接监督 4B 学生或 Lens-RL-3.8B 学生。其二是多专家路由蒸馏，将分别针对 CLIPScore、GenEval、OCR 和 PickScore 特化的四个 LoRA 教师按训练 prompt 类别动态路由给单个 SD3.5-Medium 学生，在推理时仍只保留一个 4-NFE 学生。其三是因果视频少步压缩，用冻结的多步因果教师提供局部模仿目标，同时用一个冻结的双向 Wan2.1-T2V-14B 教师在完整中间视频状态上计算条件与无条件预测差 $\Delta v_{\text{bi}} = \text{sg}(v_{\text{bi}}^{\text{uncond}} - v_{\text{bi}}^{\text{cond}})$，以 MSE 伪目标注入全局修正，无需训练 fake score 模型即可替代 Causal Forcing 中的 DMD 压缩阶段。

### 损失函数 / 训练策略
训练全部在 8 张 NVIDIA A100 GPU 上完成，无需目标图像或视频真值，仅使用提示词（以及编辑/3D/参考生成任务所需的条件输入）。每步展开中跨步长使用 `stopgrad`，每个粗步长均匀采样 1–4 个查询点 $\tau \sim \mathcal{U}(0,1)$，对整个展开内的所有步长、查询点与 batch 求平均损失后统一反向传播。学生普遍采用 LoRA（rank 128 或 256，多专家实验采用全参），Pivot 默认采用 3–7 个 Transformer 块（全参或 LoRA-128），学习率一般为 $10^{-4}$（3D 学生为 $10^{-5}$），总迭代步数仅 200–2,500 步；例如 Qwen-Image 仅以 global batch size 16 训练 1,000 步即可收敛，远小于 PDD 报告的 2,048 batch size。

## 实验关键数据

### 主实验
论文在文生图、指令图像编辑、3D 形状与纹理、文生视频与 33B 音视频联合生成五大任务上系统评测了 SMD。下表汇总核心定量基准（均在 4-NFE 下与主流少步方法对比，多步教师作参考）：

| 任务 / 模型 | 基准与指标 | 本文 (SMD, 4-NFE) | 强少步基线 (4-NFE) | 多步教师 | 相对最优少步基线提升 |
|---|---|---|---|---|---|
| FLUX.1-dev (12B) | GenEval / DPG-Bench / OneIG Overall | **0.715** / **84.8** / **0.420** | $\pi$-Flow: 0.675 / 84.3 / 0.419 | 50-NFE: 0.664 / 84.2 / 0.430 | +0.040 / +0.5 / +0.001 |
| Qwen-Image (20B) | GenEval / DPG-Bench / OneIG Text | **0.873** / **88.7** / **0.944** | PDD: 0.860 / 88.5 / 0.897 (Lightning Text: 0.921) | 50×2: 0.874 / 88.3 / 0.889 | +0.013 / +0.2 / +0.023 |
| Qwen-Image-Edit-2511 | ImgEdit Overall / GEdit Overall | **4.51** / **8.19** | Lightning: 4.48 / 8.14 | 40×2: 4.51 / 7.88 | +0.03 / +0.05 |
| Wan2.1-T2V-14B | VBench Quality / Semantic / Dynamic Degree | 85.72 / 80.52 / **83.89** | AnyFlow: 85.78 / 82.10 / 73.61 (DMD2: 84.33 / 80.26 / 49.72) | 50×2: 84.56 / 81.24 / – | Dynamic Degree +10.28 |
| MiniMax H3 (33B 音视频) | Temporal / Naturalness / Audio Clarity / Audio Quality | **3.738** / **3.638** / **3.486** / **3.514** | LightX2V-DMD v1.1: 3.644 / 3.556 / 1.829 / 3.133 | – | Audio Clarity +1.657 |
| SD3.5-Medium (多教师路由) | GenEval / OCR / PickScore / ImageReward | **0.7289** / **0.5948** / **22.56** / **1.141** | Self-distill: 0.6153 / 0.3019 / 21.60 / 0.8163 | 28-NFE: 0.6279 / 0.5813 / 21.76 / 0.8512 | 六项指标全面超越 28 步基座教师 |

在 3D 生成上，SMD 将 Hunyuan3D-2.1 形状生成以及 TRELLIS.2 级联管线中的高分辨率形状与纹理两阶段分别蒸馏至 4-NFE，定性渲染显示在固定长度隐向量与稀疏体素隐空间上都能保持完整几何与细节，避免直接 4 步采样教师时出现的碎片化。在因果视频压缩上，SMD 以纯回归替代 DMD 后 VBench Total 达到 83.95（纯模仿 $\lambda_{\text{corr}}=0$ 时达 84.22），优于参数匹配的 DMD* 基线（83.48）并紧贴 Causal Forcing（84.04）。

### 消融实验
在 Qwen-Image（OneIG-Bench-EN Overall / Text）与 Wan2.1-T2V-1.3B（VBench Quality / Semantic / Total）上对 Pivot 设计与教师排斥进行系统消融：

| 消融维度与配置 | Qwen-Image (Overall / Text) | Wan2.1-T2V-1.3B (Quality / Semantic / Total) | 说明 |
|---|---|---|---|
| w/o Pivot 残差 | 0.535 / 0.937 | 84.83 / 76.16 / 83.09 | 视频语义与总分下降明显（Total -1.05） |
| Pivot 预训练初始化 ($K=4, M=3$) | 0.538 / 0.938 | **85.61** / 78.29 / **84.14** | 视频与图像均明显优于无 Pivot |
| Pivot 随机初始化 ($K=4, M=3$) | 0.541 / 0.944 | 85.30 / **79.28** / 84.10 | 随机初始化同样有效，不依赖拷贝教师权重 |
| Pivot $M=7, K=8$（随机初始化） | **0.547** / **0.967** | – | 从更靠前层取特征配更深 Pivot 进一步抬升图像指标 |
| 基函数：Polynomial ($P=4$) vs Piecewise ($P=32$) | 0.538 vs **0.543** | **84.14** vs 83.33 (Total) | 不同基函数整体接近，视频偏好低阶多项式 |
| w/o 排斥正则 ($\lambda=0$) | 0.539 / 0.943 | 84.97 / 77.62 / 83.50 | 仅保留 Pivot 模仿的基线 |
| 无条件参考排斥 ($w=0, \lambda=0.2$) | **0.542** / 0.958 | **85.83** / 77.59 / **84.18** | 两个骨干上均取得最优综合分 |
| 条件参考排斥 ($w=1, \lambda=0.2$) | 0.538 / 0.938 | 84.66 / 75.59 / 82.85 | 弱于无条件参考，视频掉点显著 |
| 过大排斥权重 ($w=0, \lambda=0.4$) | – | 85.24 / 77.59 / 83.71 | 权重过高会削弱排斥收益 |

### 关键发现
- **Pivot 对高曲率视频模态增益最显著**：在 Wan2.1-T2V-1.3B 上去掉 Pivot 会使 VBench Total 从 84.14 掉到 83.09（Semantic 掉 2.13），且随机初始化与拷贝教师末段块效果相近，说明收益来自零积分残差本身对局部曲率的解耦而非权重初始化。
- **极低提示词覆盖下的惊人泛化能力**：在 Qwen-Image 提示词规模消融中，仅用 1 条 Text 类提示词蒸馏就能达到 OneIG Overall 0.538（30K 提示词为 0.541），且单提示词蒸馏的图像和视频学生依然能响应未见提示词，不过视频学生会一定程度残留训练提示词的局部视觉纹理。
- **无条件参考配适度权重是排斥项的最佳甜点**：$w=0, \lambda=0.2$ 在图像和视频上均优于无排斥和 $w=1$ 条件参考；若把 $\lambda$ 提高到 0.4，收益反而回落。
- **在音视频联合生成上的结构与音频优势突出**：在 33B MiniMax H3 的 4-NFE 评测中，DMD 基线出现频谱弥散、声音发闷的现象（Audio Clarity 仅 1.829），而 SMD 将音频清晰度大幅提升至 3.486，同时保持更高的时序连贯性与视觉自然度。

## 亮点与洞察
- **零积分代理路径把“训练期表达力”与“推理期极简性”彻底拆开**：借助 $\int_0^1 b_m(\tau)\,\mathrm{d}\tau=0$ 的数学构造，Pivot 可以在粗步长内任意弯曲以贴合高曲率教师轨迹，却严格不改变粗步长终点，因此训练完直接丢弃也不会产生任何分布错位或额外推理开销。
- **“先验证极简基线、再按曲率病因下药”的研究范式极具说服力**：作者没有一上来堆砌复杂模块，而是先展示纯速度匹配就能在 Qwen-Image 上跑出强 4-NFE 效果，再通过合成低/高曲率速度场精准定位 Wan2.1 震荡的原因，让 Pivot 的动机显得自然且不可替代。
- **跨教师机制通用的弱参考排斥技巧易于迁移**：无论是 CFG 无条件分支、低引导输入还是跳层前向，都可以零成本从同一冻结教师构造负参考，这一思路完全可以迁移到其他蒸馏任务或无判别器的流匹配后训练中，用来替代高方差的对抗或逆 KL 项。
- **训练资源极其节俭且可扩展至 33B 跨模态大模型**：不维护 fake score 网络意味着显存与交替更新开销大幅下降，Qwen-Image 仅用 16 的 global batch size、Wan2.1 仅用 200 步就达到极具竞争力的 4-NFE 性能，为开源社区后训练超大生成模型提供了实用蓝本。

## 局限与展望
- **极少步数（如 1-NFE）与多样性权衡仍未充分探索**：论文主实验集中在 4-NFE（音视频含 8-NFE），尚未验证纯速度回归搭配 Pivot 在 1-NFE 或 2-NFE 极限压缩下的表现；此外在 Qwen-Image 上，SMD 的 OneIG Diversity（0.144）虽高于 Lightning（0.108），但仍低于 $\pi$-Flow（0.180）和 PDD（0.192），且增大 Pivot 取特征深度 $K$ 会进一步收窄跨种子构图变化。
- **部分复杂场景的增益依赖人工配对与超参调优**：在跨架构蒸馏中，用 FLUX.2-klein-9B 指导 Lens-RL-3.8B 只提升了多样性与风格，却降低了 GenEval 与文字渲染；在因果视频蒸馏中，双向教师修正权重 $\lambda_{\text{corr}}$ 呈非单调影响，甚至 $\lambda_{\text{corr}}=0$ 时总分更高；不同骨干的跳层位置、基函数阶数与 $\lambda$ 仍需针对性选择。
- **3D 与参考条件音视频任务缺少定量评测**：Hunyuan3D-2.1、TRELLIS.2 和参考条件 H3 仅提供了定性可视化，缺少标准几何/纹理指标或大规模人工偏好评测；同时在 H3 上 SMD 的 Prompt Alignment 略低于 LightX2V-DMD，未来可探索结合自适应排斥权重或轻量偏好奖励以同时拉高指令遵循度。

## 相关工作与启发
- **vs DMD / DMD2 / SenseFlow（分布匹配范式）**：DMD 类方法通过重加噪学生样本并训练在线 fake score 网络来估计逆 KL 梯度，常伴随训练不稳定、显存翻倍、多样性下降与过饱和；SMD 完全抛弃 fake score 网络与对抗损失，只做纯回归速度匹配，训练更稳定且在 33B 音视频模型上音频清晰度优势悬殊，但在个别指标（如 H3 的 Prompt Alignment）上略逊于 DMD 变体。
- **vs $\pi$-Flow / PDD（近期轨迹回归范式）**：$\pi$-Flow 用学生预测策略并在推理期做子步积分，PDD 用并行解码头预测多步更新再融合，两者都在学生侧引入了结构或采样器改动；SMD 把区间内变化全部放进训练期专用的零积分 Pivot 分支，部署模型和采样器零改动，且 Qwen-Image 训练批大小从 PDD 的 2,048 降至 16，但多样性略低于 $\pi$-Flow 和 PDD。
- **vs Consistency Models / Flow Maps（rCM, MeanFlow, AnyFlow）**：流图与连续时间一致性方法需要学习任意时间对的解算子或计算高成本的 Jacobian-Vector Product（JVP）；SMD 不依赖 JVP 也不需要更改时间条件接口，实现远更简单，但在任意步数弹性采样能力上不如专门的 any-step 流图模型（如 AnyFlow）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 零积分训练期代理路径 Pivot 与复用弱教师的排斥正则简洁优雅，把少步蒸馏拉回纯回归范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨图像、编辑、3D、视频、33B 音视频以及跨模型/多专家/因果视频扩展，消融细致扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 从极简基线到曲率分析再到两个针对性改进，层层递进且图表与附录配置极为透明。
- 价值: ⭐⭐⭐⭐⭐ 零推理改动、显存友好、极易复现并可直接规模化到超大跨模态扩散模型后训练，工程与研究价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Uni-DAD: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation](../../CVPR2026/image_generation/uni-dad_unified_distillation_and_adaptation_of_diffusion_models_for_few-step_few.md)
- [\[NeurIPS 2026\] D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](../../NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)
- [\[CVPR 2026\] LogCD: Local-to-global Consistency Distillation for Few-step Image Generation](../../CVPR2026/image_generation/logcd_local-to-global_consistency_distillation_for_few-step_image_generation.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[CVPR 2026\] InverFill: One-Step Inversion for Enhanced Few-Step Diffusion Inpainting](../../CVPR2026/image_generation/inverfill_one-step_inversion_for_enhanced_few-step_diffusion_inpainting.md)

</div>

<!-- RELATED:END -->
