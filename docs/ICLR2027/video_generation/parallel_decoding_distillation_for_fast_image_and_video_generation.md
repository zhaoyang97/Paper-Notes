---
title: >-
  [论文解读] Parallel Decoding Distillation for Fast Image and Video Generation
description: >-
  [ICLR 2027][视频生成][并行解码蒸馏] 本文提出并行解码蒸馏（PDD），通过让共享骨干接多组线性输出头在单次前向中同时预测连续多个时间区间的平均速度，并用纯回归式的在策略（on-policy）损失对齐教师的 Runge-Kutta 步进，从而无需 VSD/GAN 损失、JVP 或有限差分即可将大规模图像与视频流模型蒸馏为 4-8 步可变 NFE 生成器，在 Wan2.1、LTX-2.3 和 Qwen-Image 上达到 SOTA 质量并显著保留样本多样性与动态幅度。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "并行解码蒸馏"
  - "流匹配"
  - "少步视频生成"
  - "轨迹蒸馏"
  - "无数据蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Parallel Decoding Distillation for Fast Image and Video Generation

**会议**: ICLR 2027  
**arXiv**: [2607.26004](https://arxiv.org/abs/2607.26004)  
**OpenReview**: [https://openreview.net/forum?id=mkncGn42Ir](https://openreview.net/forum?id=mkncGn42Ir)  
**论文**: [Project Page](https://research.nvidia.com/labs/genair/pdd)  
**领域**: 视频生成  
**关键词**: 并行解码蒸馏, 流匹配, 少步视频生成, 轨迹蒸馏, 无数据蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/](https://papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/)  

## 一句话总结
本文提出并行解码蒸馏（PDD），通过让共享骨干接多组线性输出头在单次前向中同时预测连续多个时间区间的平均速度，并用纯回归式的在策略（on-policy）损失对齐教师的 Runge-Kutta 步进，从而无需 VSD/GAN 损失、JVP 或有限差分即可将大规模图像与视频流模型蒸馏为 4-8 步可变 NFE 生成器，在 Wan2.1、LTX-2.3 和 Qwen-Image 上达到 SOTA 质量并显著保留样本多样性与动态幅度。

## 研究背景与动机
大规模扩散模型与流匹配模型已在文生图（如 Qwen-Image）、文生视频（如 Wan2.1）乃至音视频联合生成（如 LTX-2.3）上展现出极强的生成能力，但其确定性 ODE 采样往往需要数十至上百次网络前向评估，推理延迟和高算力开销成为实时视频生成、内容编辑和交互式世界模型落地的核心瓶颈。为了将多步采样压缩到 4-8 步，现有蒸馏路线主要分为基于轨迹的方法和基于分布的方法两大阵营。

在图像生成中，渐进蒸馏、一致性模型和流图（flow map）等轨迹蒸馏方法表现不错，但一旦扩展到大规模视频模型，它们要么生成质量明显退化，要么依赖昂贵且不稳定的雅可比向量积（JVP）、有限差分近似或多阶段训练流程。因此，当前视频少步蒸馏几乎被 DMD2、rCM、AnyFlow 等基于分布匹配（VSD 或对抗损失）的方法主导；然而分布匹配需要交替优化多个网络、显存开销大且对超参数高度敏感，更致命的是容易触发模式坍缩，导致生成视频多样性骤降、画面趋于静态。即便近期工作尝试用轨迹损失做正则，也未能摆脱上述优化负担与多样性损失。

本文跳出“把多步直接合并成一大步并回归速度导数”的惯性思路，也不引入复杂的策略头（如 Pi-Flow 的高斯混合头），而是从离散时间网格出发，把一个大步拆解为块内多个连续子区间的并行预测问题。**核心 idea：将流模型的采样时间离散为固定网格并划分为块，通过为预训练骨干扩展多组线性输出头来单次前向并行预测整个块内各子区间的平均速度，训练时以纯在策略 MSE 回归对齐教师的 Runge-Kutta 步进（免 JVP、免分布损失且支持无数据训练），推理时将块内线性头加权融合为单层零额外开销输出，并原生支持可变 NFE 采样。**

## 方法详解

### 整体框架
PDD 将预训练流匹配或扩散教师模型的确定性 ODE 采样时间 $[0, 1]$ 离散为固定的 $N$ 个区间，并将连续 $L$ 个区间划为一个块。学生模型复用教师的完整骨干网络，仅将最后一层线性投影复制扩展为对应全网格的 $N$ 组独立线性头。训练阶段，学生仅需一次前向即可输出从当前时间步出发的块内所有子区间平均速度，据此模拟出块内轨迹状态，再随机抽取块内某一子步让教师用一阶 Euler 或二阶 Midpoint 求解器提供平均速度目标，通过简单的均方误差完成优化；推理阶段，按目标 NFE 选择块大小 $L$，并将当前块对应的 $L$ 个线性头直接加权融合为单一线性层，以 $N/L$ 次前向完成高质量采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始噪声或路径状态"] --> B["多头并行架构<br/>共享骨干 + N 组线性头"]
    B --> C["分块并行解码<br/>单次前向输出块内 L 步平均速度"]
    C -->|训练分支| D["在策略回归与无数据推进<br/>模拟块内状态并对齐教师 RK 速度"]
    C -->|推理分支| E["推理期线性层融合<br/>块内权重加权合并，零开销跨步"]
    E --> F["N/L 步生成图像或视频"]
```

### 关键设计

**1. 多头并行架构：免双时间条件实现可变 NFE 蒸馏**

连续时间流图方法为了支持任意步长跳跃，通常要给网络额外引入第二个时间坐标条件，既破坏预训练接口又增加适配成本；而 Pi-Flow 为单块引入了高斯混合策略头，只能固定单一 NFE 采样。PDD 的架构改动极其克制：完全保留预训练教师的骨干网络，只将最后一层线性映射按时间网格数 $N$ 复制为 $N$ 个独立线性头，且全部用教师原输出层权重初始化。

由于每个线性头分别绑定到离散网格的一个固定区间，学生在任意起始步只需一次骨干前向，就能同时读出后续任意块长度 $L$ 对应的全部区间平均速度。训练时只需设定最小块长 $L_{\min}$ 与最大块长 $L_{\max}$，让起始步取 $L_{\min}$ 的整数倍、在 $[n, n+L_{\max}-1]$ 范围内随机采样子步，即可用单个模型同时覆盖多档推理预算（如 1/2/4/8 或 2/4/8 NFE），无需任何额外时间嵌入或辅助网络。

**2. 分块并行解码：将长跨度平均速度拆解为块内多步并行预测**

在流模型 ODE 求解中，精确跨过一个区间依赖该区间上的平均速度，但直接用单步去拟合跨越几十步的平均速度极难优化，往往需要 JVP 或有限差分来约束速度场导数。PDD 抓住“给定起始状态 $X_n$，后续整段确定性轨迹即被唯一确定”的性质，将 $[t_n, t_{n+L}]$ 保持为 $L$ 个细粒度子区间，让并行解码器在看到 $X_n$ 后一步预测出块内每一个子区间的平均速度。

从数学上看，给定起始状态后，只需将这 $L$ 个并行预测按时间步长累加即可递归展开整条块内并行轨迹，直接得到跨越整个块的更新规则：

$$\bar{X}_{n+L} = X_n + \sum_{k=n}^{n+L-1} (t_{k+1} - t_k)\,\bar{u}_n^\theta(k \mid X_n)$$

这样模型既在表征层面隐式学到了整段大区间的平均速度，又把难以直接求导的连续流图约束转化为离散子区间上的并行预测问题，使学生能准确拟合非线性的高曲率轨迹而非强行拉直路径。

**3. 在策略回归与无数据推进：免 JVP、免分布损失的可扩展训练**

若直接用教师的离线轨迹监督学生，高分辨率视频的缓存和生成成本高到不可接受；而改用分布匹配（VSD/GAN）又会引入对抗不稳定与模式坍缩。PDD 设计了纯回归式的在策略并行解码损失：从起始状态出发，用学生单次前向预测的块内速度快速前推得到中间状态 $\bar{X}_k$，对 $\bar{X}_k$ 施加 stop-gradient 后，仅在该随机抽中的单子区间上调用教师做一次 Euler 或 Midpoint 步进作为真值目标，计算两者的均方误差：

$$\mathcal{L}_{\text{PD}}(\theta) = \mathbb{E}\left[\left\|\bar{u}_n^\theta(k \mid X_n) - u_k\left(\text{sg}(\bar{X}_k)\right)\right\|^2\right]$$

作者证明了该损失的全局极小值能逐区间精确还原教师轨迹（误差仅受控于所选 Runge-Kutta 求解器的离散精度），且每次迭代只需 1 次学生前向和 1-2 次教师前向，完全规避了高显存的 JVP 与脆弱的有限差分。进一步地，面对大规模图文/视频缺乏高质量训练数据的现实，PDD 提出在线无数据训练方案：直接从纯高斯噪声出发，复用学生每步输出的并行预测，一边计算当前块的回归损失，一边在 stop-gradient 下按最小块长 $L_{\min}$ 推进状态，直到走完整个时间网格再重置噪声，从而完全不依赖真实图像或视频数据完成大规模蒸馏。

**4. 推理期线性层融合：零额外开销且揭示流图等价性**

虽然训练时为了构造块内中间状态 $\bar{X}_k$ 需要分别计算块内各线性头的输出，但推理时我们只关心从 $t_n$ 一步跳到 $t_{n+L}$ 的最终增量。由于这 $L$ 个线性头共享同一个骨干隐状态，块内所有步长加权求和可以直接在权重空间提前折叠为单一线性层：

$$W_{n:n+L}^\theta = \sum_{k=n}^{n+L-1} \frac{t_{k+1} - t_k}{t_{n+L} - t_n}\, W_k^\theta$$

这意味着在推理阶段，PDD 的计算量和单步流模型完全一致，显存中每块也只需保留一个融合后的线性层，彻底消除了扩展输出头带来的任何额外开销。从理论视角看，这一融合权重直接给出了大区间 $[t_n, t_{n+L}]$ 上的平均速度预测，表明共享骨干在梯度期望下学到的正是流图所需的区间平均速度表征，却省去了所有二阶导数计算。

### 损失函数 / 训练策略
所有任务均采用无权重衰减的 AdamW 优化器，将教师的 CFG 引导（以及 LTX-2.3 中的跨模态引导与时空跳层引导）直接合并进教师目标速度 $u_k$ 中，使学生在推理时无需额外执行无条件前向。时间网格在 ImageNet-256 上采用均匀划分（Euler 用 $N=128$，Midpoint 用 $N=64$，训练 300k 步、batch size 2048、lr $5\times 10^{-5}$）；在 Qwen-Image、Wan2.1 与 LTX-2.3 上则采用带偏移系数 $s$ 的非线性时间重参数化 $t_n = \text{shift}_s(n/N)$（Euler 用 $N=256$，Midpoint 用 $N=128$，lr $1\times 10^{-5}$），且全部使用无数据在线训练。具体而言，Qwen-Image 取 $s=5$、$w=4$、batch size 2048；Wan2.1 取 $s=6$、$w=5$、batch size 256，并在教师无条件分支跳过单层（1.3B 跳第 10 层、14B 跳第 12 层）；LTX-2.3 取 $s=10$、batch size 2048，分别对视频与音频潜变量计算 PD 损失后取平均，仅训练 250 步即达到强性能。

## 实验关键数据

### 主实验
在文生视频（Wan2.1 1.3B / 14B）的 VBench 评测与视频多样性评测（基于 5 次采样在 V-JEPA 2 和 VideoMAE V2 特征空间中的平均两两余弦/L2 距离）中，PDD 作为纯轨迹蒸馏方法，在 4 步与 8 步下均取得了极具竞争力的质量分数，同时大幅缓解了分布蒸馏方法的模式坍缩。

| 模型 / 方法 | NFE | VBench Overall↑ | VBench Quality↑ | VBench Semantic↑ | V-JEPA 2 Cos↑ | VideoMAE V2 Cos↑ |
|------------|-----|-----------------|-----------------|------------------|---------------|------------------|
| Wan 1.3B Teacher (UniPC) | 50×2 | 83.77 | 84.90 | 79.22 | 0.1254 | 0.02681 |
| Wan 1.3B rCM† | 4 | 84.43 | 85.38 | 80.63 | - | - |
| Wan 1.3B AnyFlow | 4 | 84.45 | 85.22 | 81.34 | 0.0704 | 0.01029 |
| Wan 1.3B DMD2 (FastGen) | 4 | 84.69 | 86.14 | 78.87 | 0.0833 | 0.01646 |
| **Wan 1.3B PDD - Midpoint (本文)** | 4 | **84.94** | **86.45** | 78.91 | **0.1032** | **0.02054** |
| Wan 14B Teacher (UniPC) | 50×2 | 83.90 | 84.56 | 81.24 | 0.1263 | 0.02497 |
| Wan 14B AnyFlow | 4 | **84.95** | 85.70 | **81.92** | 0.0786 | **0.01297** |
| Wan 14B DMD2 (FastGen) | 4 | 84.40 | 85.16 | 81.34 | 0.0568 | 0.00945 |
| **Wan 14B PDD-short - Midpoint (本文)** | 4 | 84.92 | **85.71** | 81.77 | 0.0791 | 0.01247 |
| **Wan 14B PDD-long - Midpoint (本文)** | 4 | 84.69 | 85.69 | 80.71 | **0.0846** | 0.01264 |
| Wan 14B AnyFlow | 8 | **85.08** | 85.78 | **82.28** | 0.0765 | 0.01278 |
| **Wan 14B PDD-short - Midpoint (本文)** | 8 | 84.96 | **85.83** | 81.44 | 0.0816 | 0.01276 |
| **Wan 14B PDD-long - Midpoint (本文)** | 8 | 84.70 | 85.77 | 80.41 | **0.0868** | **0.01314** |

在文生图大模型 Qwen-Image（20B）上，PDD 在 2/4/8 NFE 下的 OneIG-EN、DPG-Bench 和 GenEval 综合指标全部领先 DMD2（Lightning-v2）、Pi-Flow 与 TwinFlow，同时多样性（OneIG diversity）远高于严重模式坍缩的 DMD2。

| 方法 (Qwen-Image 20B) | NFE | OneIG-EN↑ | DPG-Bench↑ | GenEval↑ | HPSv2↑ | PickScore↑ | OneIG Diversity↑ |
|-----------------------|-----|-----------|------------|----------|--------|------------|------------------|
| Teacher (Euler) | 50×2 | 0.537 | 88.30 | 0.86 | 30.83 | 22.78 | 0.200 |
| TwinFlow | 2 | 0.493 | 86.67 | 0.82 | 29.86 | 22.26 | 0.131 |
| **PDD - Midpoint (本文)** | 2 | **0.516** | **88.10** | **0.86** | **30.15** | **22.66** | 0.177 |
| DMD2 (Lightning-v2) | 4 | 0.524 | 88.25 | 0.85 | **32.34** | **22.98** | 0.095 |
| Pi-Flow | 4 | 0.533 | 88.11 | 0.85 | 30.94 | 22.67 | 0.182 |
| **PDD - Euler (本文)** | 4 | 0.535 | 88.45 | **0.86** | 31.05 | 22.72 | **0.192** |
| **PDD - Midpoint (本文)** | 4 | **0.538** | **88.66** | **0.86** | 31.33 | 22.86 | 0.174 |
| DMD2 (Lightning-v2) | 8 | 0.526 | 88.20 | 0.84 | **32.35** | **22.95** | 0.109 |
| Pi-Flow | 8 | 0.536 | 87.90 | 0.84 | 31.09 | 22.55 | 0.186 |
| **PDD - Midpoint (本文)** | 8 | **0.541** | 88.46 | 0.85 | 31.56 | 22.86 | 0.181 |

在 ImageNet-256（SiT-XL+REPA，引导系数 $w=2.9$，1 NFE）上，PDD-Midpoint 达到 2.69 FID，优于 Pi-Flow（2.85），弱于引入额外网络的 FreeFlow（1.45），但支持 1/2/4/8 可变 NFE。在 22B 音视频联合模型 LTX-2.3（704×1280，10 秒 24 FPS）上，无数据训练仅 250 步的 8-NFE PDD 在 300 组 Gemini 3.1 Pro Preview 盲评对比中，以 142 胜 / 35 平 / 123 负（均分 2.62 vs 2.59）小幅胜出官方 8 步蒸馏模型。

### 消融实验
论文通过跨任务系统对比了教师求解器精度（Euler vs. Midpoint）、训练时长（short 200 步 vs. long 3k 步）以及同一模型上的可变 NFE 表现：

| 消融维度 / 配置 | 任务与预算 | 关键指标 | 说明 |
|----------------|-----------|----------|------|
| 求解器：PDD - Euler | ImageNet-256 (1 NFE) | FID 2.73 | 一阶近似，为公平对比在块内累积 2 个区间 |
| 求解器：PDD - Midpoint | ImageNet-256 (1 NFE) | FID **2.69** | 二阶中点法提供更准的区间平均速度目标 |
| 求解器：PDD - Euler | Wan 1.3B (4 NFE) | VBench 84.44 / V-JEPA2 0.1018 | 质量与多样性均略逊于 Midpoint |
| 求解器：PDD - Midpoint | Wan 1.3B (4 NFE) | VBench **84.94** / V-JEPA2 **0.1032** | 跨图像与视频任务一致优于 Euler |
| 训练时长：PDD-short (200 iter) | Wan 14B (4 NFE) | VBench **84.92** / V-JEPA2 0.0791 | 极快收敛，VBench 综合分最高 |
| 训练时长：PDD-long (3k iter) | Wan 14B (4 NFE) | VBench 84.69 / V-JEPA2 **0.0846** | 多样性与画面动态幅度（dynamic degree）进一步提升 |
| 可变 NFE：单模型 2 → 4 → 8 NFE | Qwen-Image (Midpoint) | OneIG 0.516 → 0.538 → **0.541** | 单权重平滑扩展至不同推理步数 |

### 关键发现
- **二阶教师近似持续受益**：在相同教师前向计算预算下，Midpoint 近似在 ImageNet-256、Qwen-Image 和 Wan2.1 上全面优于 Euler 近似；不过在 Qwen-Image 上 Euler 版本略微保留了更高的 OneIG 多样性（4 NFE 下 0.192 vs. 0.174）。
- **大 batch size 与时间重参数化最关键**：PDD 整体对超参数不敏感、训练曲线单调平稳，但时间偏移参数 $s$ 与大 batch size（如 256 到 2048）对最终生成质量影响最显著。
- **多样性与动态感显著优于分布蒸馏**：DMD2 虽然在 HPSv2 和 PickScore 等人类偏好打分模型上偏高（如 4 NFE 下 32.34 vs. 31.33），但其 OneIG 多样性几乎腰斩（0.095 vs. 0.174-0.192），在视频任务中也会导致画面僵硬；PDD 因忠实追踪教师轨迹，既保住了多样性又产生更丰富的运动，且轨迹曲率测量证实学生在块内学到了与教师高度一致的非平凡弯曲轨迹。
- **多步下 CFG 敏感性**：在 ImageNet-256 上，固定 $w=2.9$ 时 8 NFE 的 FID 反而略有回升，降低引导系数可缓解高 NFE 退化，但会轻微牺牲极低步数（1-2 NFE）的 FID。

## 亮点与洞察
- **用线性头分解替代高阶导数求导**：把连续时间流图的导数回归（需要昂贵的 JVP 或不稳定的有限差分）转化为离散网格上的并行子区间预测，并用推理期线性层融合消除全部额外开销，既在理论上与流图平均速度等价，又在工程上做到极简和低显存。
- **首个面向高分辨率视频的纯轨迹少步蒸馏方案**：过去业界普遍认为大规模视频少步蒸馏离不开 VSD 或对抗损失，PDD 证明只要把监督目标改为块内多步 Runge-Kutta 平均速度并配合在策略无数据推进，纯 MSE 回归就能在 14B 视频模型和 22B 音视频模型上做到 4-8 步 SOTA，且几百步迭代即可见效。
- **灵活的块长选择与潜在自适应采样**：因为共享骨干一次前向即可输出后续多个区间的速度，推理时无需修改模型就能动态切换 NFE；未来甚至可以结合置信度或轻量验证器，在轨迹曲率平缓区自动加大块长、在复杂细节区缩小块长，实现逐样本自适应加速，这一思路也可迁移到离散自回归或扩散语言模型的并行解码中。

## 局限与展望
- **大规模实验完全依赖无数据设定**：除 ImageNet-256 外，Qwen-Image、Wan2.1 与 LTX-2.3 均采用无数据在线训练，PDD 在高质量图文/视频真实数据上的有数据蒸馏表现及其与教师分布的对齐上限尚未系统验证。
- **极致单步生成仍有差距**：在 ImageNet-256 的 1 NFE 设定下，PDD-Midpoint（FID 2.69）虽优于 Pi-Flow（2.85），但仍落后于专门针对单步优化并引入额外网络的 FreeFlow（1.45）；在纯单步极速生成场景下，纯轨迹回归的表达上限有待进一步探索。
- **固定离散网格与大 batch 算力门槛**：方法需预先选定网格大小 $N$ 和时间偏移 $s$，且实验显示大 batch size（256-2048）对高分辨率生成尤为关键，中小算力团队复现时的梯度累积与显存调度成本仍需评估；此外，LTX-2.3 尚未提供自动化音视频客观指标，主要依赖 VLM 盲评。

## 相关工作与启发
- **vs Pi-Flow**：Pi-Flow 同样利用“初始状态决定块内轨迹”的洞察，但通过引入高斯混合策略头来拟合连续时间瞬时速度，且固定为单一 NFE；PDD 改为离散网格上的并行多线性头，直接回归教师的 Runge-Kutta 平均速度，训练更简单、推理通过层融合零额外开销且支持可变 NFE。
- **vs Flow Map / MeanFlow / Align Your Flow**：连续流图方法通过引入双时间条件 $(t, s)$ 和 JVP 或有限差分来学习任意区间平均速度，在大规模视频模型上显存与稳定性受限；PDD 用固定离散网格的 $N$ 组线性头隐式编码区间分解，无需双时间条件和 JVP 即可学到区间平均速度表征。
- **vs DMD2 / rCM / AnyFlow**：分布匹配及其混合正则方法依靠 VSD 或对抗损失在视频少步蒸馏中占主导，但存在多网络交替优化、超参敏感和严重模式坍缩问题；PDD 完全摒弃分布损失，以单一 MSE 目标取得相当甚至更高的视频质量，并在多样性与运动幅度上显著占优。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将流图平均速度巧妙转化为多头并行子区间解码与推理期层融合，视角清奇且直击视频蒸馏痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨 ImageNet-256、20B 文生图、1.3B/14B 文生视频及 22B 音视频模型，但缺少有数据设定与 LTX-2.3 客观量化消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入精准、公式与伪代码克制清晰，与流图及 Pi-Flow 的理论联系交代透彻。
- 价值: ⭐⭐⭐⭐⭐ 极简、免数据、低显存且即插即用的纯轨迹蒸馏范式，对工业界大规模视频与多模态模型加速具有极高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Generating, Fast and Slow: Scalable Parallel Video Generation with Video Interface Networks](../../ICCV2025/video_generation/generating_fast_and_slow_scalable_parallel_video_generation_with_video_interface.md)
- [\[CVPR 2026\] Transition Matching Distillation for Fast Video Generation](../../CVPR2026/video_generation/transition_matching_distillation_for_fast_video_generation.md)
- [\[ICLR 2027\] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation](enhancing_autoregressive_video_generation_via_representation_adversarial_distill.md)
- [\[NeurIPS 2026\] CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](../../NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation.md)
- [\[ICLR 2027\] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)

</div>

<!-- RELATED:END -->
