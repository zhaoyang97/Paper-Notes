---
title: >-
  [论文解读] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models
description: >-
  [NeurIPS 2026][图像生成][扩散模型] 提出奖励得分匹配（RSM）通用框架，将基于强化学习、最优控制和直接奖励反传等分散的流与扩散模型微调方法统一为针对价值引导目标的分数匹配，揭示了阶数与时间步权重的偏差-方差权衡，并据此设计出计算代价削减高达 5 倍的优化方案。 基于奖励的模型微调（Reward-based…
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型"
  - "流匹配"
  - "奖励微调"
  - "价值得分匹配"
  - "强化学习对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

<!-- 由 src/gen_stubs.py 自动生成 -->
# Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models

**会议**: NeurIPS 2026  
**arXiv**: [2604.17415](https://arxiv.org/abs/2604.17415)  
**OpenReview**: [https://openreview.net/forum?id=1kkqc5AcDy](https://openreview.net/forum?id=1kkqc5AcDy)  
**代码**: [https://github.com/jaylee2000/rsm](https://github.com/jaylee2000/rsm)  
**领域**: 图像生成  
**关键词**: 扩散模型, 流匹配, 奖励微调, 价值得分匹配, 强化学习对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/](https://papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/)  

## 一句话总结
提出奖励得分匹配（RSM）通用框架，将基于强化学习、最优控制和直接奖励反传等分散的流与扩散模型微调方法统一为针对价值引导目标的分数匹配，揭示了阶数与时间步权重的偏差-方差权衡，并据此设计出计算代价削减高达 5 倍的优化方案。

## 研究背景与动机
基于奖励的模型微调（Reward-based Fine-tuning）已成为对齐预训练流匹配（Flow Matching）与扩散模型（Diffusion Models）的核心技术，旨在使模型生成高奖励样本的同时保持在预训练先验分布附近。然而，现有对齐算法的理论出发点极度分散：包括基于软强化学习（Soft RL / PPO / GRPO）的马尔可夫决策过程建模、基于随机最优控制（Optimal Control）的连续时间漂移控制、基于 Tweedie 公式或直接奖励梯度的反向传播（DRaFT, ReFL），以及基于生成流网络（GFlowNets）的轨迹平衡优化。这种形式上的割裂导致领域内充斥着针对特定视角的经验启发式技巧，研究人员难以厘清不同算法在本质机制上的异同。

这种分散性带来的核心矛盾在于：缺乏一个统一的分析视角来量化高维空间中难以解析求解的“最优价值引导”（Optimal Value Guidance）。为规避解析不可解性，一阶方法依赖局部 Tweedie 近似，导致低信噪比（低 SNR）时间步引入巨大的近似偏差；而零阶（策略梯度）方法虽具无偏性，却在高信噪比（高 SNR）时间步面临极高的方差爆炸风险。现有工作通过复杂的辅助修正网络（如残差估计网络）、启发式截断或各异的时间步重加权来掩盖这些病态特征，不仅增加了算法复杂度与计算开销，还使真正的优化瓶颈变得模糊。

本文的核心思路是跳出特定推导视角的局限，在仿射条件流与反向随机微分方程的统一数学表象下建立统一的回归目标。**核心 idea：将所有代表性奖励微调算法严格统一为“奖励得分匹配”（Reward Score Matching, RSM）框架下的 $L_2$ 分数匹配目标，明确现有方法在本质上只是最优价值引导的不同阶数估计器，并基于偏差-方差-计算预算权衡重新设计更简洁、高效的时间步资源与置信域分配策略。**

## 方法详解

### 整体框架
奖励得分匹配（RSM）将对齐过程抽象为分数网络对“参考模型得分加上最优价值引导信号”的带权最小二乘回归。在该框架下，生成轨迹上的反向扩散核与流匹配被表述为连续概率流在离散时间步上的仿射高斯转移，策略更新统一呈现为有效价值引导、参考模型 KL 正则化以及历史策略置信域锚定三者之间的动态博弈。

算法的执行流与优化拆解如下图所示：首先通过反向 SDE/ODE 进行前向轨迹采样并获取末端奖励，随后根据估计器类型（零阶全展开 vs 一阶末端图像蒸馏）计算时间步梯度，并通过归一化影响力指标动态调整时间步权重与公平置信域裁剪，最终实现对分数网络参数的稳健更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：预训练流/扩散模型<br/>参考分布与奖励函数"] --> B["阶段1：仿射流轨迹采样<br/>反向 SDE/ODE 离散转移"]
    B --> C["阶段2：价值引导估计器构建<br/>区分一阶末端导数与零阶采样"]
    C --> D["阶段3：时间步归一化影响力加权<br/>依据 SNR 动态调节优化强度"]
    D --> E["阶段4：时间步公平置信域裁剪<br/>移除扰动尺度偏差防止过度约束"]
    E --> F["输出：RSM 优化更新梯度<br/>有效引导 + KL 正则 + 置信域锚定"]
```

### 关键设计

**1. 价值引导估计器构建：在无偏性与计算可行性间建立理论统一**

在熵正则化控制与软强化学习框架下，最优边缘分布 $p_t^\star({\bm{x}}_t)$ 是参考边缘 $p_t^{\text{ref}}({\bm{x}}_t)$ 经由价值函数 $V_t({\bm{x}}_t)$ 倾斜后的分布，其对应的理想分数函数满足 ${\bm{s}}_t^\star({\bm{x}}_t) = {\bm{s}}_t^{\text{ref}}({\bm{x}}_t) + \frac{1}{\alpha}\nabla_{{\bm{x}}_t}V_t({\bm{x}}_t)$。然而，直接计算最优价值引导项 $\mathbf{\Psi}_{t_i}^\star$ 涉及高维后验积分，在实际中完全不可行。RSM 明确指出，所有现有算法本质上都是在构建该引导项的近似估计器 $\hat{\mathbf{\Psi}}_{t_i}$，并将其划分为一阶（First-Order, FO）与零阶（Zeroth-Order, ZO）两大体系：
- 一阶局部方法（如 VGG-Flow、ReFL、Residual $\nabla$-DB）通过 Tweedie 公式 $\hat{\bm{x}}_{0|t_i}$ 构造当前步或单步前瞻导数。由于高噪声阶段高斯去噪期望严重平滑了复杂多峰结构，产生不可忽视的 Jensen 间隙，导致低 SNR 时间步存在极大的系统性偏差。虽然部分方法引入辅助神经网络 $g_\phi$ 试图学习该残差，但缺乏中间监督使其在谱偏差影响下趋于坍缩。
- 零阶策略梯度方法（如 PPO、GRPO、PCPO）利用 Stein 恒等式，通过完整轨迹前瞻将高阶导数转化为末端奖励加权的高斯扰动。其数学期望严格收敛至无偏价值梯度，但在小噪声的高 SNR 时间步，方差与步长尺度反比缩放，导致梯度估计方差急剧发散：
$$\mathrm{Cov}\left(\hat{\mathbf{\Psi}}_{t_i}^{\mathrm{LA},0} \mid {\bm{x}}_{t_i}\right) \propto \frac{1}{K_i}\left(\frac{\sigma_{t_i}}{\alpha\Omega(t_i)}\right)^2$$
在此洞察下，作者提出改进策略：针对一阶方法，舍弃有偏差且计算昂贵的局部 Jacobian 链与无效的辅助网络 $g_\phi$，直接使用干净末端图像奖励梯度 $\nabla_{{\bm{x}}_0}r({\bm{x}}_0)$ 构建轻量级的奖励得分蒸馏更新；针对零阶方法，则通过显式分支采样调整各时间步的样本数 $K_i$，使局部估计方差可控。

**2. 时间步归一化影响力加权：消除参数化差异并指导优化强度重分配**

不同算法往往混合了不同的网络参数化输出（如噪声预测 $\boldsymbol{\epsilon}$、速度场 $\boldsymbol{v}$ 或原始分数 $\boldsymbol{s}$）以及多样的时间步重加权启发式，掩盖了各时间步实际接收到的优化强度。RSM 引入参数化转换因子 $\delta(t_i)$ 与“归一化影响力指标”（Normalized Influence Metric, $h(t_i)$），将各类损失函数对网络参数的规范梯度统一映射到有效奖励梯度空间：
$$h(t_i) := \delta(t_i) C_1(t_i) \times \begin{cases} \gamma(t_i)/\alpha, & (\text{当前状态一阶估计}) \\ \gamma(t_i)\sigma_{t_i}^2 / (\alpha\Omega(t_i)), & (\text{前瞻多步估计}) \end{cases}$$
该指标清晰揭示了现有算法的时间步优化偏向：一阶方法因恐惧低 SNR 阶段 Tweedie 偏差，人为压制甚至丢弃大噪声时间步的引导；而改良的零阶方法则由于高 SNR 阶段方差爆炸，选择性抑制靠近终点的生成步骤。RSM 指出，压制低 SNR 阶段阻碍了语义全局结构的生成，压制高 SNR 阶段则损害细节纹理的精细对齐。基于 RSM 的重新设计推翻了不合理的时间步压制，在第一阶段对语义主导任务（如 GenEval）直接将计算与权重集中在低 SNR 阶段，而在细节保真任务中对一阶方法反向补偿低 SNR 衰减权重（例如将 $\gamma_{t_i}=(1-t_i)^2$ 替换为线性衰减 $(1-t_i)/2$），从而实现更高效的全轨迹监督。

**3. 时间步公平置信域裁剪：解除步长尺度的非对称限制**

在在线强化学习与软流匹配微调中，为防止策略崩溃，算法通常借由 PPO 式比率截断或二次范数惩罚项 $C_2(t_i)$ 建立针对参考策略与历史策略 $\theta^\dagger$ 的置信域。在连续流匹配反向 SDE 离散化过程中，由于各步扩散系数 $\tilde{\sigma}_{t_i}$ 及时间间隔 $\Delta t_i$ 随采样进程剧烈变化，传统直接作用于似然比指数项的截断机制导致截断阈值在不同时间步上产生了极大的非对称性。特别是靠近终端的步骤（如 $t_9$），因步长极小导致数值剧烈放大，绝大多数样本被死锁在截断边界上，不仅无法吸收有效的梯度，反而浪费了采样计算。

RSM 提出了“时间步公平置信域裁剪”机制，将含有时间步依赖方差缩放因子的项移出截断算子外部：
$$\text{clip}_{\xi}\left(\frac{\|\mu_{t_i}^\theta - \mu_{t_i}^{\theta^\dagger}\|^2}{2\tilde{\sigma}_{t_i}^2\Delta t_i}\right) \longrightarrow \frac{1}{\tilde{\sigma}_{t_i}^2\Delta t_i}\text{clip}_{\xi}\left(\frac{\|\mu_{t_i}^\theta - \mu_{t_i}^{\theta^\dagger}\|^2}{2}\right)$$
该设计使得置信域保护在几何空间上具备跨时间步的一致性，防止高信噪比时间步被过度剪枝。结合时间步方差感知计算分配（对于高方差步增加分支数 $K_i$，对于方差不可控的病态边缘步直接冻结更新并重分配至其余步骤），彻底释放了多步扩散微调中的有效更新容量。

### 损失函数 / 训练策略
统一的奖励得分匹配损失函数形式为：
$$\mathcal{L}(\theta) = \mathbb{E}_{t_i, {\bm{x}}_{t_i}, \boldsymbol{\epsilon}}\left[ C_1(t_i) \left( \|{\bm{s}}_{t_i}^\theta - ({\bm{s}}_{t_i}^{\text{ref}} + \mathbf{\Psi}_{t_i})\|^2 + C_2(t_i)\|{\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\theta^\dagger}\|^2 \right) \right]$$
对应 Canonical 梯度形式分解为三大竞争力量：
$$\nabla_\theta \mathcal{L}(\theta) = 2\mathbb{E}\left[\mathbf{J}_\theta({\bm{s}}_{t_i}^\theta)^\top C_1(t_i)\left( -\mathbf{\Psi}_{t_i}({\bm{x}}_{t_i}) + ({\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\text{ref}}) + C_2(t_i)({\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\theta^\dagger}) \right)\right]$$
其中第一项为有效价值引导，促使生成分布趋向高奖励区域；第二项为参考策略 KL 正则化，防止模型偏离原始泛化先验；第三项为置信域锚定约束，保证在线迭代优化过程的平滑稳定。

## 实验关键数据

### 主实验
基于 RSM 指导的重新设计在以 Stable Diffusion 3.5-M（流匹配）和 Stable Diffusion 1.5（扩散模型）为骨干网络的基准任务上展开，对比了零阶与一阶算法在代表性奖励模型下的优化效率。下表汇报了在 GenEval 语义对齐评测上的细分结果与计算收益：

| 评估基准与方法 | 骨干模型 | 总体得分 (GenEval) | 单目标 | 双目标 | 计数 | 颜色 | 位置 | 训练算力需求 |
|---|---|---|---|---|---|---|---|---|
| SD3.5-M Base | SD3.5-M | 0.63 | 0.98 | 0.78 | 0.50 | 0.81 | 0.24 | - |
| TempFlow-GRPO 基线 | SD3.5-M | 0.97 | 1.00 | 1.00 | 0.96 | 0.95 | 0.99 | 1.0x (基线) |
| **RSM 零阶重设计 (Ours)** | SD3.5-M | **0.97** | 1.00 | 0.99 | **0.98** | 0.93 | 0.98 | **~0.2x (5x 加速)** |

在跨奖励模型鲁棒性评估（防止奖励作弊）方面，微调模型在未见奖励下的对比数据如下：

| 模型 | GenEval (目标奖励) | CLIPScore (泛化对齐) | PickScore (通用美学偏好) | 评估说明 |
|---|---|---|---|---|
| SD3.5-M Base | 0.63 | 0.289 | 22.67 | 原始预训练底座 |
| **RSM 微调模型 (Ours)** | **0.97** | **0.316** | 22.28 | CLIP 分数显著上升，美学偏好维持稳定 |

### 消融实验
针对零阶与一阶关键改进模块的消融评测（在 SD3.5-M 及 SD1.5 上分别评估美学度 Aesthetic Score 及 HPSv2.1 偏好，统计达到目标奖励时的收敛质量与分布漂移）：

| 模型配置 / 消融变体 | 目标奖励达到收敛步长 | 相对 GPU 时长 | 漂移指标 ($\mathcal{D}_{\text{KL}}$ / 均值偏移) | 说明 |
|---|---|---|---|---|
| **RSM 完整零阶重设计** | 最快收敛 (约 30 epoch) | 1.0x | 适度 (处于最优 Pareto 前沿) | 公平截断 + 方差感知分支重分配 |
| 均匀分支分配 (Uniform) | 较慢 (约 60 epoch) | 1.8x | 相当 | 仅做公平截断，未按方差调整 $K_i$ |
| 原始 TempFlow-GRPO | 慢 (约 150 epoch) | 4.8x | 严重剪枝导致滞后 | 原始非对称截断且固定分支 |
| **RSM 完整一阶重设计** | 极速收敛 (50 epoch) | 1.0x | 最优 Pareto 曲线 | 末端梯度蒸馏 + 弱化低 SNR 衰减 |
| 一阶 + 线性衰减权重 A | 中速 (100 epoch) | 1.9x | 略高 | 保留 Tweedie 导数，仅修改权重 |
| 原始 VGG-Flow (含 $g_\phi$) | 极慢 (200 epoch) | 3.5x | 漂移较大且显存开销翻倍 | 包含无效辅助网络与平方阻尼衰减 |

### 关键发现
- **消除无效辅助组件大幅节约显存**：在 Residual $\nabla$-DB 与 VGG-Flow 中的实验证明，辅助残差修正网络 $g_\phi$ 的梯度模长远小于解析奖励梯度模长（$\|g_\phi\| \ll \frac{\tilde{\gamma}_t}{\alpha}\|\nabla r(\hat{\bm{x}}_0)\|$），在训练过程中迅速趋向于零。移除 $g_\phi$ 与高阶易发散的反向详细平衡损失 $\mathcal{L}_{\text{backward}}$ 后，显存开销降低近 50%，且不会对优化质量造成任何负面影响。
- **算力向高收益时间步倾斜带来数倍加速**：在零阶语义奖励微调中，将原本平均分配给所有时间步的采样分支预算集中倾斜到前部低 SNR 语义决定阶段（例如 $K=[6,6,8,10,0,0,0,0,0]$），相比全时间步盲目搜索直接实现了高达 5 倍的墙钟训练时间缩减。
- **末端蒸馏替代局部 Tweedie 导数根治低 SNR 偏倚**：一阶方法中将局部的 $\nabla_{{\bm{x}}_t}r(\hat{\bm{x}}_{0|t})$ 替换为末端生成图的无偏导数 $\nabla_{{\bm{x}}_0}r({\bm{x}}_0)$，配合平缓的时间步加权，成功激活了低 SNR 时间步的学习潜力，在多目标与空间关系生成上带来了显著的准确率飞跃。

## 亮点与洞察
- **一阶与零阶算法的统一物理表象**：揭示了看似截然不同的流匹配微调算法本质上都在拟合同一个理想的价值引导漂移项，差异仅在于使用单步 Tweedie 近似构造高偏低差的一阶导数，还是使用蒙特卡洛展开构造无偏高差的零阶扰动。
- **时间步加权的“补偿假象”得以解构**：指出了以往算法中形形色色启发式时间步加权并非最优信噪比设计，而是用于弥补各自估计器在特定时间步固有缺陷的补丁——一阶方法被迫在低 SNR 阶段衰减以掩盖高斯平滑偏差，零阶方法被迫在高 SNR 阶段抑制以压制方差失控。
- **公平裁剪原则可广泛迁移**：提出的外置时间步方差公平裁剪机制（Fair Clipping）直接解决了扩散与流模型中不同去噪时间步截断率极端失衡的通用顽疾，可即插即用迁移至所有基于 PPO/GRPO 的连续生成对齐任务。

## 局限与展望
- **未根本解决奖励作弊（Reward Hacking）问题**：尽管 RSM 提供了极高计算效率的分数拟合器，但微调依然受限于外部奖励模型本身的缺陷，随着训练步数深入，仍需警惕生成样本在特定判别器上的非自然过度优化。
- **未覆盖离线偏好配对优化（Offline DPO）**：当前 RSM 框架主要统一的是在线强化学习与前向/反向引导匹配范式，尚未将完全依赖静态配对偏好数据的隐式奖励算法（如 Diffusion-DPO）在数学层面上直接纳入。
- **连续时间与完全软价值梯度的探索空间**：实际落地中为了与现有代码库对齐，算法采用了瞬时 KL 修正的“硬价值梯度”代理，未来系统性地探索完全融入熵增回报的软价值（Soft-Value）自洽连续控制具有显著的理论价值。

## 相关工作与启发
- **vs Soft RL (DDPO / Flow-GRPO / PCPO)**：后者从强化学习 MDP 视点出发，受制于传统 PPO 的启发式实现与时间步无序方差；RSM 证明了其本质即为多粒子零阶分数匹配，并通过公平裁剪与方差分配显著提升了训练效率。
- **vs GFlowNet (Residual $\nabla$-DB)**：后者借由详细平衡与前向搜索技巧推导，引入了复杂的辅助残差网络与反向损失；RSM 证明其网络 $g_\phi$ 处于坍缩闲置状态，剥除冗余项后直接还原为带阻尼的一阶分数匹配。
- **vs 梯度引导与最优控制 (VGG-Flow / Adjoint Matching)**：后者直接在速度场或伴随状态上做最优控制；RSM 揭示了其 Tweedie 假设在低 SNR 阶段的致命缺陷，通过引入无偏差的末端奖励得分蒸馏替代方案，在同等算力下大幅拓宽了有效对齐带宽。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 建立了贯通软强化学习、生成流网络、最优控制与直接求导算法的统一框架，理论视野极其宽广且推导完备。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 2D 玩具实验解析检验、消融分析、显存与时间代价剖析，并在 SD1.5 与 SD3.5-M 双架构及多评测集上得到稳健验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严密，数学符号体系高度统领，从理论缺陷洞察到工程化重设计的落地脉络自然流畅。
- 价值: ⭐⭐⭐⭐⭐ 彻底清理了扩散与流模型微调领域繁杂而冗余的算法启发式，为后续更高效的对齐算法研发提供了极为坚实的标准化基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Efficient Adjoint Matching for Fine-tuning Diffusion Models](efficient_adjoint_matching_for_fine-tuning_diffusion_models.md)
- [\[NeurIPS 2026\] Preconditioned Flow Matching](preconditioned_flow_matching.md)
- [\[NeurIPS 2026\] MiniDog: Dog-Breed Text-to-image Flow Matching from Pretraining to Fine-Tuning on 4 Consumer GPUs](https://papernotes.org/NeurIPS2026/image_generation/minidog_dog_breed_text_to_image_flow_matching_from_pretraining_to_fine_tu/)
- [\[NeurIPS 2026\] The Reward Was in Your Data All Along: Correcting Flow Matching with Discriminator-Guided RL](https://papernotes.org/NeurIPS2026/image_generation/the_reward_was_in_your_data_all_along_correcting_flow_matching_with_discriminato/)
- [\[CVPR 2026\] Reward Sharpness-Aware Fine-Tuning for Diffusion Models](../../CVPR2026/image_generation/reward_sharpness-aware_fine-tuning_for_diffusion_models.md)

</div>

<!-- RELATED:END -->
