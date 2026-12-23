---
title: >-
  [论文解读] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning
description: >-
  [ICLR 2027][图像生成][流匹配] 本文发现流匹配生成模型在 RL 后训练中普遍出现 5%–15% 的速度场范数膨胀并引发图像过锐化与色偏，且推理期重归一化无法修复；据此提出单侧合页正则项 NormGuard，在训练期抑制超额范数增长，在基本保持奖励增益的同时跨模型与算法一致提升了视觉质量与真实感。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "流匹配"
  - "强化学习后训练"
  - "奖励过度优化"
  - "速度范数约束"
  - "图像真实感"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2606.27771](https://arxiv.org/abs/2606.27771)  
**OpenReview**: [https://openreview.net/forum?id=lrpwOygf1b](https://openreview.net/forum?id=lrpwOygf1b)  
**领域**: 图像生成  
**关键词**: 流匹配, 强化学习后训练, 奖励过度优化, 速度范数约束, 图像真实感  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/](https://papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/)  

## 一句话总结
本文发现流匹配生成模型在 RL 后训练中普遍出现 5%–15% 的速度场范数膨胀并引发图像过锐化与色偏，且推理期重归一化无法修复；据此提出单侧合页正则项 NormGuard，在训练期抑制超额范数增长，在基本保持奖励增益的同时跨模型与算法一致提升了视觉质量与真实感。

## 研究背景与动机
强化学习（RL）后训练已成为将流匹配（Flow Matching）文生图模型对齐人类偏好的标准手段，NFT、AWM 与 Diffusion-DPO 等方法都能显著拉高 PickScore 或 HPSv2 等代理奖励分数。然而，奖励提升往往伴随着典型的奖励过度优化：生成图像出现边缘过锐化、对比度夸张、色彩过饱和以及不自然的光照与白平衡。现有的常规抑制手段——如早停和以速度空间均方误差 $\|v_\theta - v_{\text{ref}}\|^2$ 形式施加的 KL 正则——把微调漂移当作一个整体标量来约束，无法区分漂移中究竟哪一部分带来了视觉伪影，因此要么压不住伪影，要么一并牺牲了与奖励对齐的有效更新。

作者绕开宏观漂移指标，直接检视去噪轨迹上每一步的速度范数 $\|v_\theta(x_t, t)\|$，发现了一个跨算法高度一致的结构性特征：在 SD3.5-Medium 上无论采用 NFT、AWM 还是 DPO，RL 后训练都会沿整条去噪轨迹把速度范数均匀拉高 5% 到 15%。从能量守恒的角度看，由于最终潜变量是速度场沿轨迹积分得到的位移，速度场整体放大 $1+\delta$ 会使生成潜变量的二阶矩上升约 $2\delta$；解码到图像空间后，这部分多余能量直接表现为亮度非直流能量 $E_{\text{lum}}$ 暴涨 24%–46% 以及色度能量 $E_{\text{chroma}}$ 偏离参考分布，正好对应肉眼可见的过锐化、阴影压黑与色彩失真。虽然无分类器引导（CFG）中也有类似的范数膨胀，且 STIV 通过在推理期将引导速度重缩放到参考范数即可消除伪影，但作者实测发现把同样操作搬到 RL 微调模型上完全失效——奖励既未提升，图像依然存在过锐化与光照失真，因为 RL 引发的范数膨胀已经与网络权重共同适应，强行在推理期缩放会破坏已耦合的动力学。

既然干预必须前移到训练期，随之而来的关键问题是：在训练中压制速度范数会不会把真正的奖励信号一并抹掉？作者通过伴随敏感度分析计算了一阶奖励对速度幅值缩放的敏感度，在 6,400 个样本上发现批次平均敏感度接近于零，噪声信号比高达 $3\times$ 到 $100\times$，说明沿范数膨胀方向并不存在稳定的批次级一阶奖励信号。**核心 idea：在训练期向速度局部的 RL 后训练目标叠加一个单侧参考范数合页正则（NormGuard），仅当预测速度范数超过预训练参考模型时施加径向惩罚，从而在不干扰方向性奖励更新的前提下精准消除视觉伪影。**

## 方法详解

### 整体框架
NormGuard 的设计围绕「速度输出空间内的局部约束」展开。对于每一训练步采样的带噪潜变量状态 $(x_t, t, c)$，系统并行前向计算可训练策略速度 $v_\theta(x_t, t, c)$ 与冻结的预训练参考速度 $v_{\text{ref}}(x_t, t, c)$：一方面通过速度局部基线损失（如 NFT、AWM 或 DPO）驱动方向与偏好对齐，另一方面通过单侧参考范数预算合页正则检查 $\|v_\theta\|_2^2$ 是否超出 $\|v_{\text{ref}}\|_2^2$。一旦超标，正则项产生纯径向梯度与基线损失相加回传，在不压制奖励对齐方向更新的同时将速度幅值稳定在参考预算内。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样状态 (x_t, t, c)<br/>并行计算 v_θ 与冻结 v_ref"] --> B["速度局部基线损失统一<br/>计算 NFT / AWM / DPO 局部速度残差"]
    A --> C["单侧参考范数预算合页正则<br/>比较 ||v_θ||² 与 ||v_ref||²"]
    B --> D["径向-方向解耦更新<br/>合并基线梯度与径向约束梯度"]
    C -->|超出参考范数预算| D
    C -->|未超出预算| E["合页归零<br/>仅沿基线损失更新"]
    E --> D
    D --> F["奖励保持、低伪影的<br/>流匹配生成模型"]
```

### 关键设计

**1. 速度局部基线损失统一：明确 NormGuard 可无缝叠加的目标结构**

不同 RL 后训练算法的损失形式差异较大，若直接从策略梯度层面修改容易引入实现耦合。作者先形式化定义了「速度局部（velocity-local）」后训练目标：只要参数梯度可以写成单步速度残差平方的加权期望

$$\nabla_\theta \mathcal{L}_{\text{post}} = \mathbb{E}\!\left[w(x_t, t, c)\,\nabla_\theta \|v_\theta(x_t, t, c) - \tilde{v}(x_t, t, c)\|_2^2\right]$$

该算法就在与流匹配预训练相同的局部速度输出空间中完成更新。论文在附录中逐一推导验证，NFT（奖励加权的流匹配残差）、AWM（FM-ELBO 代理下化简为优势加权的流匹配残差与速度空间 KL）以及 Diffusion-DPO（胜负样本对上的 sigmoid 加权参考速度偏差）均满足该定义；相反，Flow-GRPO 的梯度经由逆向 SDE 高斯转移的轨迹级似然比反传，速度场仅间接进入转移均值，因此不属于速度局部目标。这一刻画清晰划定了 NormGuard 的适用边界，并确保正则项与基线损失处于同一输出坐标系。

**2. 单侧参考范数预算合页正则：只截断超额膨胀而不惩罚正常收缩**

针对 RL 后训练沿去噪轨迹均匀拉高速度范数、进而导致潜变量二阶矩按 $1+2\delta$ 放大并引发图像亮度与色度能量异常的痛点，作者没有采用把速度拉向参考点的对称 MSE 惩罚，而是构造了一个仅在超预算时激活的单侧相对平方范数合页正则：

$$\mathcal{R}_{\text{norm}}(\theta; x_t, t, c) = \lambda \cdot \max\!\left\{0,\; \frac{\|v_\theta(x_t, t, c)\|_2^2 - \|v_{\text{ref}}(x_t, t, c)\|_2^2}{\|v_{\text{ref}}(x_t, t, c)\|_2^2}\right\}$$

其中 $\lambda > 0$ 是唯一新增的标量超参数。用 $\|v_{\text{ref}}\|_2^2$ 做归一化使得不同时间步上的惩罚尺度自动对齐，而单侧 $\max\{0, \cdot\}$ 保证只要当前速度范数不超过预训练参考预算，模型更新完全不受额外限制。相比常规 KL 正则对方向偏离与幅值偏离「一刀切」地惩罚，该合页设计精准锁死了引发过锐化与色偏的超额径向能量注入。

**3. 径向-方向解耦更新：以伴随敏感度为依据保全奖励信号**

训练期压制范数之所以安全有效，建立在伴随状态敏感度分析与梯度几何特性之上。将速度场做一阶乘性缩放 $v_\theta \mapsto (1+\varepsilon)v_\theta$ 时，奖励的一阶变化由每步敏感度 $S(t) = v_\theta(x_t, t)^\top a(t)$ 决定（$a(t) = \partial R / \partial x_t$ 为奖励伴随状态）。作者在 6,400 个样本上测得 $S(t)$ 在不同提示词间正负异号、方差极大，批次均值接近于零（$\sigma / |\mu|$ 达 $3\times$–$100\times$），表明径向幅值缩放不承载一致的批次级奖励信号。当合页正则激活时，其对参数的梯度正比于 $J_\theta^\top v_\theta$，在速度输出空间中纯粹沿径向将过长的速度向量拉回参考球面以内，而不直接对抗基线损失在切向（方向）上推动的偏好对齐，从而在联合优化 $\mathcal{L} = \mathcal{L}_{\text{base}} + \mathbb{E}[\mathcal{R}_{\text{norm}}]$ 时实现质量修复与奖励保持的解耦。

### 损失函数 / 训练策略
总训练目标为基线速度局部损失与批次平均 NormGuard 正则的直接加和：$\mathcal{L} = \mathcal{L}_{\text{base}} + \mathbb{E}[\mathcal{R}_{\text{norm}}(\theta; x_t, t, c)]$。实验基于 Flow-Factory 在 8 卡 GPU 上使用 AdamW（权重衰减 $10^{-4}$，梯度裁剪 1.0）与 LoRA（SD3.5-Medium 秩 $r=32$，分辨率 512；FLUX.2-klein-base-4B 秩 $r=64$，分辨率 384）微调。正则强度在 NFT 与 DPO 下统一取 $\lambda = 1.0$，在 AWM 下取 $\lambda = 0.01$；训练提示词来自 PickScore 数据集，测试在 HPDv3 上完成。

## 实验关键数据

### 主实验
在 2 个基座模型（SD3.5-M、FLUX.2-4B）、3 种 RL 算法（NFT、DPO、AWM）与 2 种奖励模型（PickScore、HPSv2）组成的全部 7 组配置中，使用 Qwen3.5-35B-A3B 与 GPT-4.1 按六大真实感维度做双盲两两评判（3 组随机种子 × 300 样本平均），并以 Forensic-Chat 测算取证真实感分数（RealScore）：

| 奖励模型 | 基座模型 | 方法 | Reward (基线→本文) | Qwen3.5 胜率 (基线/本文/平) | GPT-4.1 胜率 (基线/本文/平) | RealScore (基线→本文) |
|---|---|---|---|---|---|---|
| PickScore | SD3.5-M | NFT | 0.869 → 0.866 | 35% / **64%** / 1% | 30% / **67%** / 2% | 0.248 → **0.310** |
| PickScore | SD3.5-M | DPO | 0.849 → **0.851** | 28% / **68%** / 4% | 20% / **47%** / 33% | 0.468 → **0.472** |
| PickScore | SD3.5-M | AWM | 0.869 → **0.880** | 28% / **72%** / 0% | 23% / **73%** / 4% | **0.283** → 0.269 |
| PickScore | FLUX.2-4B | NFT | 0.905 → **0.910** | 38% / **47%** / 15% | 46% / **51%** / 3% | 0.239 → **0.274** |
| PickScore | FLUX.2-4B | AWM | 0.886 → 0.886 | 41% / **59%** / 0% | 38% / **55%** / 7% | 0.277 → **0.320** |
| HPSv2 | SD3.5-M | NFT | 0.308 → **0.309** | 42% / **58%** / 0% | 47% / **52%** / 1% | 0.218 → **0.299** |
| HPSv2 | FLUX.2-4B | NFT | 0.315 → 0.311 | 36% / **63%** / 1% | 36% / **60%** / 4% | 0.240 → **0.274** |

### 消融实验
在 FLUX.2-4B + NFT + PickScore 设置下，论文分别验证了少步数推理鲁棒性、与早停的区分度，以及与 KL 正则的互补性：

| 消融维度 | 配置 | PickScore↑ | RealScore↑ | MLLM 胜率 / 绝对分↑ | 说明 |
|---|---|---|---|---|---|
| 少步推理 | 28 步（默认） | — | 0.239 → **0.274** | 38% vs **47%** (平 15%) | 胜率优势 +9% |
| 少步推理 | 10 步 | — | 0.233 → **0.264** | 39% vs **61%** (平 0%) | 胜率优势扩大至 +22% |
| 少步推理 | 4 步 | — | 0.189 → **0.221** | 40% vs **60%** (平 0%) | 基线 RealScore 骤降，本文更稳健 |
| 早停对照 | Baseline Iter 160 | 0.8978 | 0.259 | 6.08 | 较早检查点质量略高于 Iter 200 |
| 早停对照 | Baseline Iter 180 | 0.9010 | 0.252 | 5.99 | 奖励上升伴随真实感下滑 |
| 早停对照 | Baseline Iter 200 | 0.9053 | 0.240 | 6.05 | 完整基线出现明显过优化 |
| 早停对照 | Ours Iter 200 | **0.9103** | **0.274** | **6.16** | 三项指标全面超越所有基线早停点 |
| KL 互补 | $\beta_{\text{KL}}=0.001, \lambda=0 \to 1.0$ | 0.9034 → 0.8993 | 0.256 → **0.329** | — | 强 KL 下叠加 NormGuard 仍大幅涨真 |
| KL 互补 | $\beta_{\text{KL}}=0.0001, \lambda=0 \to 1.0$ | 0.9004 → **0.9110** | 0.270 → **0.278** | — | 弱 KL 下奖励与真实感双升 |
| KL 互补 | $\beta_{\text{KL}}=0, \lambda=0 \to 1.0$ | 0.8978 → **0.9103** | 0.259 → **0.274** | — | 无 KL 时单独生效且收益明显 |

### 关键发现
- **全配置一致的感知质量收益**：Qwen3.5 与 GPT-4.1 在全部 7 组配置上一致偏好 NormGuard，RealScore 在 6/7 组中提升（仅 SD3.5-M + AWM 下 RealScore 小幅回落 0.283→0.269，但 MLLM 胜率高达 72%/73%），同时 PickScore 变化控制在 $-0.003$ 至 $+0.011$、HPSv2 在 $-0.004$ 至 $+0.001$，实现了近乎垂直的「质量上升、奖励不掉」轨迹。
- **图像空间能量链得到实证闭环**：在 $\mathrm{YC_bC_r}$ 空间测量显示，朴素 RL 将亮度交流能量 $E_{\text{lum}}$ 拉高了 24% 与 46% 并显著偏移色度能量 $E_{\text{chroma}}$，而 NormGuard 明显压低了两者的偏离幅度，直接印证了「速度范数膨胀→潜变量二阶矩放大→图像对比度与色偏异常」的物理传导链。
- **少步数推理下优势显著放大**：当采样步数从 28 步压缩到 10 步与 4 步时，ODE 积分步长变大使得速度范数膨胀引发的离散化误差急剧放大，基线 RealScore 从 0.239 跌至 0.189，而 NormGuard 保持更高稳定性且 MLLM 胜率差从 +9% 拉大到 +20% 以上。
- **非早停效应、与 KL 互补且对超参不敏感**：NormGuard 在第 200 步同时超越基线 160/180/200 步的所有检查点，排除「只是拖慢收敛」的混淆因素；在 $\beta_{\text{KL}} \in \{0, 10^{-4}, 10^{-3}\}$ 各档位上叠加 $\lambda=1.0$ 均能进一步拉高 RealScore；在 $\lambda \in \{0.1, 1, 10\}$ 范围内均优于 $\lambda=0$，其中 $\lambda=1$ 表现最佳、$\lambda=10$ 仅在训练初期略显过约束。

## 亮点与洞察
- **用极简能量守恒链打通「内部统计量」与「肉眼伪影」**：论文把 RL 奖励过度优化中难以量化的过锐化和色偏，直接追溯到 5%–15% 的速度范数膨胀，并通过位移积分与 Parseval 恒等式严格关联到亮度/色度 AC 能量，诊断清晰且极具说服力。
- **对比 CFG 重归一化失败的诊断实验非常扎实**：不是拍脑袋提出训练期正则，而是先测试 STIV 式推理期重缩放（证明其因权重共适应而失效），再做 6,400 样本的伴随敏感度分析（证明压制范数不伤批次级一阶奖励信号），两步实证严丝合缝地推导出唯一合理的干预时机与形式。
- **单侧合页 + 单超参的极简即插即用设计**：相比需要额外检测器、配对排序或复杂动态门控的防 hacking 方案，NormGuard 仅需几行代码和一个标量 $\lambda$，零额外推理开销，可直接迁移到视频流匹配模型或音频流匹配模型的 RL 后训练中抑制幅值过冲导致的闪烁与失真。

## 局限与展望
- **范数膨胀的动力学成因尚未揭示**：作者明确承认，目前只观察并定量刻画了 RL 后训练必然引发径向膨胀，但为何优化器在各类奖励下都会系统性推高 $\|v_\theta\|$ 仍是开放问题。
- **仅保证批次级一阶奖励中性**：伴随敏感度分析表明单样本层面的径向扰动确实会影响奖励，只是跨提示词平均后相互抵消；在特定细粒度风格或高对比度美学任务上，统一以 $v_{\text{ref}}$ 范数为硬上限可能存在轻微保守。
- **尚未覆盖轨迹级策略梯度方法**：当前分析与实验限定在 NFT、AWM、DPO 等速度局部损失上，如何将该范数预算思想推广到 Flow-GRPO 这类通过逆向 SDE 转移似然比更新的轨迹级 RL 算法，以及探索按时间步自适应的范数预算上限，是值得推进的后续方向。

## 相关工作与启发
- **vs STIV（CFG-Renormalization）**: STIV 在推理期将 CFG 引导速度重缩放到条件速度范数即可消除过饱和伪影；本文证明该推理期修复在 RL 后训练模型上失效（因范数膨胀已写入权重），从而把范数预算前移到训练期，用单侧合页正则在源头阻止共适应发生。
- **vs KL 正则化（$\|v_\theta - v_{\text{ref}}\|^2$）**: 常规 KL 对速度场的方向与幅值偏离施加各向同性惩罚，容易连带抑制有用的偏好对齐；本文只约束超额径向范数而放行方向更新，实证表明两者针对不同失真模式且可加性互补。
- **vs RealGen / GARDO / GRPO-Guard**: RealGen 靠引入取证检测器改写奖励，GARDO 与 GRPO-Guard 分别从自适应门控/多样性探索或重要性比率裁剪入手缓解 reward hacking；NormGuard 不更换奖励模型也不改动采样探索机制，直接从流匹配速度场的几何范数切入，成本更低且可与上述方法正交结合。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准定位流匹配 RL 的速度范数膨胀签名，并以能量链与伴随敏感度严谨推导出极简训练期合页正则。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖双基座、三算法、双奖励与双 MLLM/取证评测，少步数、早停、KL 互补消融齐全，唯缺 Flow-GRPO 拓展验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机递进清晰、数学推导克制准确、图表与论点高度呼应，读来一气呵成。
- 价值: ⭐⭐⭐⭐⭐ 几行代码、零推理开销即可普遍缓解文生图 RL 的过锐化与色偏，对实际后训练管线具有直接落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)
- [\[NeurIPS 2025\] Composite Flow Matching for Reinforcement Learning with Shifted-Dynamics Data](../../NeurIPS2025/image_generation/composite_flow_matching_for_reinforcement_learning_with_shifted-dynamics_data.md)
- [\[ECCV 2026\] Curvature-Adaptive Consistency Flow Matching: Autonomous Trajectory Optimization via Reinforcement Learning](../../ECCV2026/image_generation/curvature-adaptive_consistency_flow_matching_autonomous_trajectory_optimization_.md)
- [\[ICLR 2026\] Flow Matching with Injected Noise for Offline-to-Online Reinforcement Learning](../../ICLR2026/image_generation/flow_matching_with_injected_noise_for_offline-to-online_reinforcement_learning.md)
- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](../../NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)

</div>

<!-- RELATED:END -->
