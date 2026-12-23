---
title: >-
  [论文解读] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models
description: >-
  [ICLR 2027][视频生成][视频扩散模型] 本文提出 Projected Distribution Matching Distillation（PDMD），仅需对 DMD 学生更新做一行代码改动——将更新方向在学生-评论家端点残差上的平行分量投影剔除，在不引入任何额外网络、损失或前向开销的前提下显著抑制视频扩散蒸馏中的评论家误差与过饱和退化，在 Wan2.1（VBench 83.73）和 MiniMax-H3 音视频联合生成（VideoGen-Eval 83.17）4-NFE 蒸馏上全面超越基线。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "视频扩散模型"
  - "分布匹配蒸馏"
  - "步数蒸馏"
  - "误差过滤"
  - "少步生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PDMD: Projected Distribution Matching Distillation for Video Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2609.35768](https://arxiv.org/abs/2609.35768)  
**OpenReview**: [https://openreview.net/forum?id=qOH29wi5Iw](https://openreview.net/forum?id=qOH29wi5Iw)  
**代码**: [https://pdmd2026.github.io/](https://pdmd2026.github.io/)  
**领域**: 视频生成  
**关键词**: 视频扩散模型, 分布匹配蒸馏, 步数蒸馏, 误差过滤, 少步生成  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/](https://papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/)  

## 一句话总结
本文提出 Projected Distribution Matching Distillation（PDMD），仅需对 DMD 学生更新做一行代码改动——将更新方向在学生-评论家端点残差上的平行分量投影剔除，在不引入任何额外网络、损失或前向开销的前提下显著抑制视频扩散蒸馏中的评论家误差与过饱和退化，在 Wan2.1（VBench 83.73）和 MiniMax-H3 音视频联合生成（VideoGen-Eval 83.17）4-NFE 蒸馏上全面超越基线。

## 研究背景与动机
现代视频扩散 Transformer（如 Sora、Wan、Seedance、MiniMax-H3）在视觉保真度与运动建模上进步迅速，但推理往往需要数十次函数评估（NFE），且每一步都要处理极长的时空 token 序列。分布匹配蒸馏（Distribution Matching Distillation, DMD）通过最小化少步学生模型与冻结多步教师模型之间的反向 KL 散度，将推理步数压缩到 4 步左右。然而，DMD 在训练过程中极易失稳：随着迭代推进，生成视频会逐渐出现过饱和、高频斑点与不自然纹理，最终彻底退化。

这种失稳的根源在于 DMD 的在线评论家（critic）模型。评论家与学生交替训练，需要实时追踪不断变化的学生分布，因此不可避免地存在近似误差和滞后误差（critic lag）；而评论家分数直接进入学生的分数差更新，导致误差在每轮更新中不断注入并累积。现有改进路线（如 DMD2、rCM、AnyFlow、ADV 等）通常通过增加每轮评论家更新步数、引入额外对抗判别器、或叠加一致性轨迹/正则化目标来缓解退化，但这不可避免地带来额外的显存占用、前向计算、多阶段训练与耦合优化难度。

本文跳出“外挂模块或辅助损失”的思路，转而追问能否仅利用 DMD 内部已经算出的量把更新中的评论家误差直接过滤掉。**核心 idea：利用评论家分数零开销换算出的单步去噪端点与学生样本之差（即学生-评论家端点残差）作为固定噪声查询下评论家误差的无偏估计，直接从 DMD 更新向量中投影剔除平行于该残差的分量，在高维空间中以极小代价移除常数比例的评论家误差。**

## 方法详解

### 整体框架
PDMD 完全沿用标准 DMD 的学生-教师-评论家三方架构与交替训练流程，不新增任何网络、数据、辅助损失或额外前向传播。给定高斯噪声与文本条件，少步学生生成干净端点并按教师调度重新加噪得到噪声查询；冻结教师与在线评论家在同一查询点分别输出分数，计算分数差更新的同时，评论家分数线性换算得到评论家单步预测端点；随后构造学生-评论家端点残差，并执行正交投影过滤掉更新中平行于残差的分量，最后用过滤后的更新反传优化学生参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高斯噪声 z + 文本条件 c"] --> B["少步学生生成干净端点 x0^s<br/>并重加噪得查询 x_t"]
    B --> C["冻结教师与在线评论家<br/>计算分数差更新 d"]
    C --> D["学生-评论家端点残差构建<br/>零开销换算 x0^c 并算 r = x0^c - x0^s"]
    D --> E["正交投影误差过滤<br/>剔除 d 中平行于 r 的分量得 d_perp"]
    E --> F["反向传播更新学生参数<br/>与评论家交替训练"]
```

### 关键设计

**1. 学生-评论家端点残差构建：零开销获取评论家误差的无偏估计**

DMD 的学生更新向量为评论家分数与冻结教师分数之差 $\bm{d} = \bm{s}_{\mathrm{critic}}(\bm{x}_t, t, \bm{c}) - \bm{s}_{\mathrm{teacher}}(\bm{x}_t, t, \bm{c})$。虽然隐藏在评论家分数中的近似误差与滞后误差是导致训练崩坏的元凶，但该误差本身无法直接观测，也就不能简单相减。作者观察到，在线评论家是在学生自身重加噪样本 $\bm{x}_t = \alpha_t \bm{x}_0^s + \sigma_t \bm{\epsilon}$ 上以平方 $\ell_2$ 去噪损失训练的，因此在固定噪声查询 $Q = q$ 下，理论最优评论家端点恰好是学生端点的条件期望 $\bm{c}^\star(q) = \mathbb{E}[\bm{x}_0^s \mid Q=q]$。

评论家分数无需额外前向即可通过线性公式直接换算为单步去噪端点 $\bm{x}_0^c = (\bm{x}_t + \sigma_t^2 \bm{s}_{\mathrm{critic}}) / \alpha_t$。由此定义学生-评论家端点残差 $\bm{r} = \bm{x}_0^c - \bm{x}_0^s$，它可以严格分解为真实的评论家端点误差 $\bm{e} = \bm{x}_0^c - \bm{c}^\star(q)$ 减去零均值的条件采样涨落 $\bm{\xi} = \bm{x}_0^s - \bm{c}^\star(q)$，满足无偏性：

$$\mathbb{E}[\bm{R} \mid Q=q] = \bm{e}, \qquad \bm{R} = \bm{x}_0^c - \bm{S} = \bm{e} - \bm{\xi}$$

由于在固定噪声水平下端点预测与分数之间仅差一个标量缩放因子，该残差方向天然携带了评论家在分数空间中的误差方向（包括在线追踪滞后产生的滞后误差），而且完全复用现有前向结果，不增加任何推理或显存成本。

**2. 正交投影误差过滤：一行代码抑制评论家误差并保留高维有效信号**

拿到残差方向 $\bm{r}$ 后，PDMD 将原 DMD 更新 $\bm{d}$ 投影到与 $\bm{r}$ 正交的超平面上，直接剔除两者平行的分量（当 $\bm{r}=\bm{0}$ 时保持不变）：

$$\bm{d}_{\perp} = \bm{P}_{\bm{r}}^{\perp}\bm{d} = \bm{d} - \frac{\langle \bm{d}, \bm{r} \rangle}{\|\bm{r}\|^2}\bm{r}$$

在代码实现上，这只相当于在标准 DMD 更新前插入一行向量投影。针对音视频联合生成模型（如 MiniMax-H3），该投影按样本分别独立作用于视频潜变量和音频潜变量，各自使用对应的端点残差。

作者在理论上给出了误差移除比例 $\gamma_e(\bm{R}) = \|\bm{P}_{\bm{R}}\bm{e}\|^2 / \|\bm{e}\|^2$ 的条件期望下界：

$$\mathbb{E}\!\left[\gamma_e(\bm{R}) \mid Q=q\right] \geq \frac{\|\bm{e}\|^2}{\|\bm{e}\|^2 + \operatorname{tr}\bm{\Sigma}(q)}$$

其中 $\operatorname{tr}\bm{\Sigma}(q)$ 为给定查询下学生端点的条件方差（等价于贝叶斯风险）。当评论家误差与条件方差同量级时，投影平均至少滤掉 50% 的评论家误差能量；且当评论家因滞后导致误差增大时，衰减系数自动变强，而在评论家追上学生、误差趋零时则自然放行。在高维视频潜空间中，理想 DMD 信号与随机采样噪声近乎正交，因此在高维集中与弱对齐假设下，这一秩一投影移除的是常数比例的评论家误差，而仅损失趋近于零的有效分布匹配信号（在 MiniMax-H3 上中位仅削减 12% 的视频更新范数，却明显消除了更新目标中的高频斑点）。

### 损失函数 / 训练策略
PDMD 保持 DMD 的原始损失函数、优化器与交替训练策略不变。在 Wan2.1-T2V-1.3B（全参微调，81 帧 480×832）上，使用 42K 纯文本描述（无真实视频），64 张 H100 全局 batch 为 64，AdamW 优化器（学生学习率 $4\times 10^{-7}$，评论家 $8\times 10^{-8}$），学生与评论家更新比为 1:1，教师引导系数为 5，无判别器损失。在 MiniMax-H3-33B（音视频联合 DiT，5 秒 544p 多宽高比）上，学生与评论家均使用 rank=128、scaling=128 的 LoRA，采用 248K VidProM 纯文本提示，16 张 H100 全局 batch 为 16，学生/评论家学习率为 $5\times 10^{-5} / 1\times 10^{-5}$，默认沿用 TTUR 1:5 更新比（并验证了 1:1 同样有效）。

## 实验关键数据

### 主实验
在 Wan2.1-T2V-1.3B 的 4-NFE 文生视频任务（944 条 AnyFlow 增强 VBench 提示，每条 5 个种子）上，PDMD 不仅在 VBench 总分与动态度上全面领先，还在 20 人双盲偏好评测中击败包括 50 步教师在内的全部对比方法：

| 方法 | NFE | VBench Total | Quality | Dynamic | Semantic | 人工偏好 Visual (Win-Loss%) | 人工偏好 Motion (Win-Loss%) |
|------|-----|--------------|---------|---------|----------|----------------------------|----------------------------|
| Wan2.1-T2V-1.3B (Teacher) | 50×2 | 83.06 | 85.02 | 68.61 | 75.23 | +17.6 | +24.3 |
| rCM | 4 | 83.13 | 85.14 | 78.06 | 75.10 | +33.8 | +17.7 |
| ADV | 4 | 81.47 | 83.61 | 63.89 | 72.91 | +34.6 | +19.2 |
| AnyFlow | 4 | 83.54 | 85.28 | 59.44 | 76.57 | +24.0 | +28.9 |
| DMD† | 4 | 82.70 | 85.06 | 86.39 | 73.24 | +53.6 | +35.2 |
| DMD2† | 4 | 83.44 | 85.84 | 76.67 | 73.84 | +39.5 | +30.9 |
| **PDMD (Ours)** | **4** | **83.73** | **85.89** | **89.72** | 75.09 | – | – |

在 33B 参数的 MiniMax-H3 音视频联合生成任务（387 条 VideoGen-Eval 提示，544p）上，PDMD 在视觉总分、全部 6 项音频指标以及 4-NFE 人工偏好评测中均取得第一：

| 方法 | NFE | Video Total | Quality | Dynamic | Semantic | Audio PQ | Audio IB | DeSync ↓ | 人工 Overall (Win-Loss%) |
|------|-----|-------------|---------|---------|----------|----------|----------|----------|-------------------------|
| MiniMax-H3-33B (Teacher) | 50 | 82.41 | 82.22 | 66.67 | 83.20 | 6.567 | 0.229 | 0.797 | -37.0 |
| H3 Turbo LoRA | 4 | 81.57 | 81.29 | 54.78 | 82.69 | 6.406 | 0.183 | 0.839 | +34.6 |
| rCM† | 4 | 81.18 | 80.98 | 58.40 | 81.95 | 6.063 | 0.194 | 0.916 | +43.7 |
| AnyFlow† | 4 | 81.97 | 81.82 | 64.60 | 82.60 | 6.092 | 0.161 | 0.905 | +59.2 |
| DMD† | 4 | 82.76 | 82.68 | 61.76 | 83.05 | 6.381 | 0.176 | 0.905 | +29.7 |
| DMD2† | 4 | 82.27 | 82.51 | 59.95 | 81.34 | 6.305 | 0.153 | 0.921 | +35.1 |
| **PDMD (Ours)** | **4** | **83.17** | **83.25** | **71.83** | 82.86 | **6.530** | **0.195** | **0.802** | – |

### 消融实验
作者通过 MiniMax-H3 的关键对照（不同更新比、2-NFE、学习率缩放、部分投影）与 2D 滞后评论家实验验证了投影方向本身（而非简单的步长缩放）决定了稳定性：

| 配置（MiniMax-H3 VideoGen-Eval） | NFE | Student:Critic | Video Total | Quality | Audio PQ | DeSync ↓ | 说明 |
|----------------------------------|-----|----------------|-------------|---------|----------|----------|------|
| DMD† (1:1) | 4 | 1:1 | 82.37 | 82.24 | 6.321 | 0.891 | 无投影，单步评论家更新 |
| DMD† (1:5, 1/10 lr) | 4 | 1:5 | 82.76 | 82.68 | 6.381 | 0.905 | 降学习率至 1/10 才在 5,500 步达峰值，仍过饱和 |
| PDMD (1:1) | 4 | 1:1 | 82.90 | 83.14 | 6.538 | 0.808 | 不依赖 TTUR 即超过所有 4-NFE 基线 |
| PDMD (1:5, Full) | 4 | 1:5 | 83.17 | 83.25 | 6.530 | 0.802 | 与 TTUR 兼容，效果进一步提升 |
| PDMD (1.25× student lr) | 4 | 1:5 | 83.18 | – | – | – | 放大步长仍稳定训练至 5,000 步，排除纯缩放效应 |
| Partial PDMD ($\beta=0.5$) | 4 | 1:5 | 74.90 | – | – | – | 恢复一半平行分量后 4,000 步即跌破 4 步基座（79.48） |
| DMD† (2-NFE) | 2 | 1:5 | 81.58 | 81.87 | 4.529 | 1.022 | 2 步下音频和视频同步明显劣化 |
| PDMD (2-NFE) | 2 | 1:5 | 82.88 | 82.83 | 6.061 | 0.838 | 2 步下全程保持 80+ 总分，音频显著领先 |

### 关键发现
- **方向远比幅值重要**：在 6 种投影方向对照（无投影、随机方向、评论家分数、教师端点残差、保留残差平行分量、PDMD 剔除残差平行分量）中，随机方向几乎不删减范数且照常退化；仅保留残差平行分量（仅留 11% 范数）反而最快崩坏为与提示无关的鹅卵石纹理；唯有 PDMD（中位删减 12% 范数、保留 88%）在 500–3,000 步保持平稳。将 PDMD 学习率放大 1.25 倍仍稳定在 83.18，直接排除了“只是变相减小学习率”的假说。
- **训练稳定性与长程抗退化**：在 Wan2.1 上，匹配配置的 DMD† 在 1,500 步达到峰值 82.70 后迅速崩坏（5,000 步跌至 63.04，7,500 步跌至 56.09），而 PDMD 在 5,000 步仍达 83.44 并在 10,000 步内持续保持 83.5 以上。色彩统计也证实 PDMD 将平均饱和度从 DMD† 的 0.709（Wan2.1）/ 0.460（MiniMax-H3）分别压低至 0.476 / 0.357。
- **2D 理论验证吻合**：在 8 高斯环上，PDMD 相比 DMD 将相对理想更新的均方误差在 $\sigma \in [0.15, 1.1]$ 区间降低 28%，且在评论家学习率慢 20 倍的双模态滞后实验中，将模式坍缩率从 DMD 的 14/20（随机投影 16/20）降至 3/20。

## 亮点与洞察
- **极简的“一行代码”滤波机制**：不依赖额外判别器、真实视频数据、多阶段预训练或额外前向传播，仅靠已有计算图中的评论家端点残差即可完成无偏误差估计与正交投影，几乎零工程侵入且极易叠加到现有 DMD 管线中。
- **自适应的滞后阻尼直觉**：最让人眼前一亮的理论洞察在于 $\rho(q) = \operatorname{tr}\bm{\Sigma}(q) / (\|\bm{e}\|^2 + \operatorname{tr}\bm{\Sigma}(q))$ 的自适应性——当评论家滞后严重、误差主导时，投影自动强力阻尼错误反馈；当评论家追上学生时，误差归零、正常更新信号得以通过，这解释了为何简单的全局降学习率或随机投影都无法复现相同效果。
- **可直接迁移至多模态与其他蒸馏框架**：在 MiniMax-H3 上按模态（视频潜变量与音频潜变量）独立投影即可同步大幅改善音画同步（DeSync 从 0.905 降至 0.802）与音频质量；同一误差过滤思路也可直接迁移到图像/3D 扩散模型的 DMD、DMD2、rCM 或 AnyFlow 等含在线评论家的蒸馏流程中。

## 局限与展望
- **单步（1-NFE）生成仍未解决**：作者坦承在 1-NFE 下 PDMD 生成结果依然存在模糊涂抹感，要做好单步视频生成可能仍需结合判别器损失等额外目标，或探索方差更小的有偏误差估计器。
- **理论假设与完美评论家边界**：理论仅保证条件误差移除而非耦合优化的全局收敛；当有效信号恰好与残差方向对齐，或评论家已经完全准确时，投影仍可能误删部分有效信号。
- **前沿大模型上的感知差距与多样性评测缺失**：在 33B MiniMax-H3 上，尽管 PDMD 的自动指标总分（83.17）高于 50 步教师（82.41），但人工评测中 50 步教师仍以 37.0% 的净胜率占优，既说明少步蒸馏与顶级教师间仍有感知差距，也暴露了现有自动指标的局限；此外实验尚未系统验证跨种子/提示的生成多样性保持情况。

## 相关工作与启发
- **vs DMD / DMD2**：DMD 直接使用原始分数差，受在线评论家误差累积影响易过饱和；DMD2 通过多步评论家更新（TTUR）和对抗判别器缓解追踪误差但增加显存与调参复杂度。PDMD 不改架构和损失，直接从更新向量内部过滤评论家误差，既可在 1:1 更新比下独立奏效，也能与 DMD2 的 TTUR 互补叠加。
- **vs rCM / AnyFlow / ADV**：rCM 和 AnyFlow 需要两阶段训练（先轨迹/流映射预训练再接 DMD），ADV 在 DMD 外叠加自适应回归损失与时序正则项。PDMD 保持单阶段、纯 DMD 范式，在 4-NFE 视频质量、动态度与音视频指标上均优于上述更复杂的混合方案。
- **vs Perp-Neg / APG**：Perp-Neg 与 APG 在推理阶段对无分类器引导（CFG）分量做正交投影以抑制过饱和与语义冲突；PDMD 则把正交投影思想引入训练阶段的分布匹配蒸馏梯度，且投影方向是具有严格无偏性证明的学生-评论家端点残差。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 DMD 过饱和与崩坏精准归因于评论家误差，并发现端点残差的无偏误差估计性质与一行正交投影解法，简洁而深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 2D 理论验证、1.3B Wan2.1 与 33B MiniMax-H3 音视频联合生成，包含多方向/步长/更新比/2-NFE 消融及大规模人工评测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定位、理论推导、可视化解码对照与实验叙事环环相扣，逻辑极其清晰。
- 价值: ⭐⭐⭐⭐⭐ 零额外计算与显存开销、一行代码即可接入现有 DMD 视频/多模态蒸馏管线，实用与启发价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Adversarial Distribution Matching for Diffusion Distillation Towards Efficient Image and Video Synthesis](../../ICCV2025/video_generation/adversarial_distribution_matching_for_diffusion_distillation_towards_efficient_i.md)
- [\[ICLR 2027\] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation](enhancing_autoregressive_video_generation_via_representation_adversarial_distill.md)
- [\[NeurIPS 2026\] CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](../../NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation.md)
- [\[CVPR 2026\] Transition Matching Distillation for Fast Video Generation](../../CVPR2026/video_generation/transition_matching_distillation_for_fast_video_generation.md)
- [\[ICLR 2027\] Video Diffusion Avatars: Taming Video Diffusion Models into Controllable 3D Avatars](video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata.md)

</div>

<!-- RELATED:END -->
