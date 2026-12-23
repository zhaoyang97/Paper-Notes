---
title: >-
  [论文解读] Efficient Adjoint Matching for Fine-tuning Diffusion Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][图像生成][扩散模型微调] EAM 重设随机最优控制的参考漂移与终端代价，省去训练中的完整随机轨迹和反向伴随模拟。理想设定下它保留同一最优受控路径分布；在所测配置中，GPU 小时为标准 AM 基线的四分之一。 扩散模型与流匹配模型已成为现代…
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型微调"
  - "随机最优控制"
  - "伴随匹配"
  - "奖励微调"
  - "线性基础漂移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficient Adjoint Matching for Fine-tuning Diffusion Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.11480](https://arxiv.org/abs/2605.11480)  
**代码**: [https://github.com/swswss/EAM](https://github.com/swswss/EAM)  
**领域**: 图像生成  
**关键词**: 扩散模型微调, 随机最优控制, 伴随匹配, 奖励微调, 线性基础漂移  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/](https://papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/)  

## 一句话总结
EAM 重设随机最优控制的参考漂移与终端代价，省去训练中的完整随机轨迹和反向伴随模拟。理想设定下它保留同一最优受控路径分布；在所测配置中，GPU 小时为标准 AM 基线的四分之一。

## 研究背景与动机
扩散模型与流匹配模型已成为现代大规模文生图生成任务的核心骨架，但在标准预训练目标下生成的图像往往难以完美契合人类偏好、美学质量以及复杂的 Prompt 描述指令。为了解决这一错位，基于奖励函数的后训练微调逐渐成为主流范式。在各类奖励微调方法中，基于奖励梯度的微调技术能够直接利用可微偏好模型（如 PickScore、HPSv2、ImageReward）对样本输入的局部梯度指引更新方向，相较于需要对每个 Prompt 密集采样 12 到 24 张图像的无梯度强化学习策略，展现出极高的样本利用效率。

在此技术脉络下，伴随匹配（Adjoint Matching, AM）通过将奖励微调建立为严格的随机最优控制（Stochastic Optimal Control, SOC）问题，奠定了具有分布收敛保证的严谨理论基准。然而，AM 在训练迭代效率上面临严重的计算瓶颈。其根源在于：AM 继承了预训练模型的非平凡漂移项作为基础动力学，为了满足无记忆性条件以获得无偏控制估计，必须使用前向随机 SDE 求解器生成完整的长轨迹（通常需要 40 步函数评估 NFE），并在显存中缓存整条轨迹；随后还必须沿着该轨迹执行反向伴随 ODE 积分，每一步都需要对预训练网络的输入计算雅可比转置与伴随向量的乘积，导致极高的时间与显存开销。

这种效率瓶颈的核心矛盾在于：现有 SOC 形式强行将预训练生成漂移绑定为参考基准过程，导致前向与反向动力学均陷入对网络昂贵微分与多步随机仿真的依赖。本文的切入角度是打破参考基准漂移与预训练模型强绑定的思维定势——只要终端受控边缘分布与最优路径测度保持等价，基础动力学可以完全重构。**核心 idea：将 SOC 的基础漂移重新设计为满足无记忆性与无偏采样的线性形式，并相应推导补偿终端代价，在前向阶段仅需少步数确定性 ODE 采样终点加噪即可构造轨迹，在反向阶段导出解析闭式解彻底消除伴随状态模拟，在保证最优路径测度完全等价的同时实现至多 4 倍的微调加速。**

## 方法详解

### 整体框架
Efficient Adjoint Matching（EAM）改写的是随机最优控制的参考过程，而不是用线性模型替换生成网络。每次更新时，算法用停止梯度的当前速度场生成终点 $X_1$，通过端点条件加噪得到 $X_t$；修正终端代价的梯度同时使用 $X_1$ 上的奖励梯度和 $X_t$ 上的预训练得分估计，再经闭式伴随缩放变成控制回归的监督。图中是训练数据流；推理时只用微调后的速度场采样，不需要奖励、终端代价或伴随计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始高斯噪声"] --> B["少步 ODE 采样<br/>停止梯度，得到 X1"]
    B --> C["端点条件加噪<br/>原加噪核生成 Xt"]
    B -->|终点奖励梯度| D["修正终端代价<br/>合成梯度估计"]
    C -->|预训练得分估计| D
    D --> E["闭式伴随缩放<br/>乘以时间系数"]
    C -->|控制网络输入| F["控制回归<br/>更新速度网络 LoRA"]
    E -->|回归监督| F
```

### 关键设计

**1. 端点条件加噪：只生成损失需要的状态对**

EAM 保留扩散系数 $\sigma(t)=\sqrt{2(1-t)/t}$，将基础漂移写成 $b(x,t)=D(t)x$，并要求参考过程满足两条条件：$X_0$ 与 $X_1$ 独立（论文所说的无记忆性），且给定终点的条件加噪核仍是 $q_t(X_t|X_1)=\mathcal{N}(tX_1,(1-t)^2I)$。命题 3.1 给出的漂移族可以写成：

$$D(t)=\frac{2Ct^2-1}{t(2Ct^2-2t+1)},\qquad C>\frac{1}{2}.$$

在最优控制下，给定 $X_1$ 的 $X_t$ 恰按 $q_t$ 分布（式 12）。算法 1 因此先用当前速度场的停止梯度版本做确定性 ODE 采样（主实验为 10 次函数评估），再均匀抽取 $t$ 并令 $X_t=tX_1+(1-t)\epsilon$，其中 $\epsilon\sim\mathcal{N}(0,I)$。训练不再需要模拟或保存整条随机轨迹。把这种采样用于当前非最优控制时，状态对的联合分布只是近似；最优控制是理想回归的不动点，并不意味着实际迭代一定收敛。

**2. 修正终端代价：抵消参考分布的改变**

线性参考过程以 $\mathcal{N}(0,(2C-1)I)$ 为终端分布；若沿用 AM 的纯奖励代价，奖励就会倾斜这个高斯分布，而不是预训练终端分布。最优终端密度正比于 $p_1^{\text{base}}e^{-g}$，所以 EAM 在 $-\beta r$ 上加入参考终端与预训练终端的对数密度差。定理 3.3 在预训练速度精确的理想化假设下进一步证明：两种 SOC 形式不仅有相同的奖励倾斜终端分布，而且有相同的最优受控漂移和路径测度；相对于各自参考过程的最优控制则不同。

实现时，精确代价梯度中的预训练终端得分 $\nabla\log p_1^{\text{pt}}(X_1)$ 不直接可得。EAM 在已抽取的 $(X_t,t)$ 上用 Tweedie 公式估计得分，再与高斯参考项及 $X_1$ 的奖励梯度合成（式 21）：

$$\widehat{\nabla g}=-\frac{X_1}{2C-1}+\frac{X_t-t v^{\text{pt}}(X_t,t)}{1-t}-\beta\nabla r(X_1).$$

这省去额外加噪，并避免刻意在 $t\approx1$ 处评估速度（此时误差会被 $1/(1-t)$ 放大）；代价是 $t$ 离 1 较远时估计有偏。理论上精确的终端代价与实际用来训练的估计量不能混为一谈。

**3. 闭式伴随缩放：无需沿轨迹反向积分**

AM 的基础漂移含预训练速度网络，反向积分的每一步都要计算雅可比转置与伴随向量的乘积。EAM 的基础漂移雅可比只有 $D(t)I$，所以伴随 ODE 变成逐坐标共享系数的线性方程。式 47 给出闭式缩放：$a(t;X_t)=\Phi_t\nabla g(X_1)$，其中 $\Phi_t=(2C-1)t/(2Ct^2-2t+1)$。这个映射对给定的精确终端梯度是精确的，不需要沿路径访问 $X_t$；实际监督代入上一节的梯度估计，估计过程本身仍用到 $X_t$。省去的是伴随路径上的反向传播，不是奖励梯度或训练损失的反向传播。

### 损失函数 / 训练策略
控制由微调速度场 $v^{\text{ft}}$ 参数化：$u(x,t)=(-D(t)x-x/t+2v^{\text{ft}}(x,t))/\sigma(t)$。代回受控漂移 $b+\sigma u$ 后，参考漂移抵消；以预训练速度初始化 LoRA 模型时，受控 SDE 就恢复预训练生成动力学。在采样得到的状态对上，使用终端代价的梯度估计，未加实现权重的回归写为：

$$\mathcal{L}_{\text{EAM}}=\mathbb{E}\left[\frac{1}{2}\left\|u(X_t,t)+\sigma(t)\Phi_t\widehat{\nabla g}\right\|^2\right].$$

梯度只通过这一步的可训练控制更新 LoRA，不穿过终点采样器。实际训练用 $w(t)=(1-t)^{0.9}/t^{1.5}$ 缩放奖励项，并用 $1/w(t)$ 加权损失；默认 $C=0.51$。

## 实验关键数据

### 主实验
实验基于 Stable Diffusion 3.5-Medium（SD3.5-M）在 4 块 NVIDIA A100 GPU 上训练，采用 LoRA（rank=32）微调，训练提示词来自 Pick-a-Pic，并在 DrawBench 基准上使用 10 步 DPM-Solver++ 评估。下表给出了在单奖励（PickScore）及多奖励（PickScore + HPSv2.1 + Aesthetics）设定下的生成质量主对比：

| 方法 | 优化奖励设定 | PickScore ↑ | CLIPScore ↑ | ImageReward ↑ | HPSv2.1 ↑ | Aesthetics ↑ |
|---|---|---|---|---|---|---|
| SD3.5-M (基线) | 无微调 | 20.34 | 0.226 | -0.58 | 0.214 | 5.29 |
| SD3.5-M + CFG | 无微调 (推理引导) | 21.82 | **0.275** | 0.65 | 0.265 | 5.41 |
| AM (Adjoint Matching) | PickScore | 23.00 | 0.259 | **0.97** | 0.292 | 6.25 |
| **EAM (本文方法)** | PickScore | **23.16** | 0.252 | 0.95 | **0.297** | **6.27** |
| AM (Adjoint Matching) | Pick + HPS + Aesthetic | 23.06 | 0.253 | 0.83 | 0.303 | 6.21 |
| **EAM (本文方法)** | Pick + HPS + Aesthetic | 22.93 | **0.261** | **0.98** | **0.306** | **6.56** |

### 消融实验
为了量化 EAM 训练效率与显存优势的来源，论文对前向轨迹生成与反向伴随计算进行了匹配 NFE 与单步开销的系统分解：

| 评估配置 / 阶段 | 采样方法与 NFE | 训练耗时 (GPU hrs) ↓ | 单迭代耗时 (s) ↓ | 峰值显存 (GB) ↓ | PickScore ↑ |
|---|---|---|---|---|---|
| AM 基准 | SDE, 40 NFE | 64 | - | - | 23.00 |
| AM 低步数尝试 | SDE, 10 NFE | 80 | - | - | 23.03 |
| **EAM (本文)** | **ODE, 10 NFE** | **16** | - | - | **23.16** |
| 前向轨迹阶段 (AM) | SDE 轨迹模拟 | - | 16.7 | 27.4 | - |
| 前向轨迹阶段 (EAM) | ODE 端点采样 | - | **4.5** (-73%) | **27.2** | - |
| 伴随反向阶段 (AM) | ODE 伴随回传+JVP | - | 34.7 | 73.6 | - |
| 伴随反向阶段 (EAM) | 闭式解析计算 | - | **0.4** (-99%) | **1.6** (-98%) | - |

SD3.5-M 的 $C$ 消融中，$C=0.501,0.51,1.0$ 分别得到 PickScore 22.53、23.16、21.97（表 4）。更小的 $C$ 更侧重端点与噪声之差；作者指出，过大的 $C$ 会让额外噪声项占主导。另一个消融在 SANA 1.0 上进行：仅保留奖励梯度，PickScore 从 23.30 降到 21.68（表 8a）。这与理论预期一致：去掉修正项会改变目标分布。

### 关键发现
- **训练成本为基准 AM 的四分之一，多数指标持平或更好**：SD3.5-M 从 64 降至 16 GPU 小时，SANA 1.0 从 36 降至 9，SANA 1.5 从 120 降至 30（表 3a、表 6）。这不是所有指标均提升：SD3.5-M 的单奖励设置下，EAM 的 CLIPScore 和 ImageReward 略低；多奖励设置下 PickScore 略低，且两种方法的奖励权重和缩放系数分别调过（附录 B）。
- **伴随阶段是主要节省来源**：每迭代耗时从 34.7 秒降至 0.4 秒，峰值显存从 73.6 GB 降至 1.6 GB。表 3b 只统计轨迹和伴随阶段，不含双方共有的奖励梯度与损失反向传播开销。
- **定性样例显示 EAM 倾向于保留更多细节**：作者将这一现象归因于训练时沿用原加噪核，以及训练和评估都用 10 NFE 的 ODE 生成终点；这并不意味着训练构造的中间态就是推理 ODE 的轨迹。

## 亮点与洞察
- **解耦 SOC 基准过程与生成主干**：敏锐地洞察到伴随匹配的瓶颈本质上并非 SOC 范式本身，而是「机械采用预训练模型漂移作为基准」这一默认假设。通过换用线性漂移，巧妙将繁重微分转化为解析标量运算。
- **同一理论最优解，不同训练目标**：在精确预训练速度场与精确终端代价的理想设定下，两种方法的最优受控路径测度相同，但参考漂移、相对控制和优化目标不同。实际实现使用近似终端得分，不能由此推出训练轨迹或最终模型等价。
- **训练与推理的终点采样一致**：同样的少步 ODE 采样方式减少了终点分布失配；训练中间态仍由加噪核单独构造。

## 局限与展望
- **收敛性依赖不动点迭代机制**：中间态采样公式在非最优解时属于近似，虽然最优解是算法的不动点，但由于漂移差异，有限网络容量下的局部优化景观与经验路径可能与理论最优点存在微小偏差。
- **理论可行范围不等于实测推荐值**：线性漂移族要求 $C>0.5$；$0.51$ 是本文实验的默认值，而非普遍最优值。表 4 中 $C=0.501$ 和 $C=1.0$ 的 PickScore 均低于 $C=0.51$。
- **优化策略仍有扩展空间**：当前算法单步直接更新，未来可结合经验回放池（Replay Buffer）、旧策略离线轨迹混合以及自适应退火学习率等强化学习常用技巧进一步挖掘极限潜力。

## 相关工作与启发
- **vs Adjoint Matching (AM)**：AM 沿随机轨迹反向计算伴随量，EAM 则从 ODE 终点和条件加噪构造状态对。在 SD3.5-M 的同预算对照中，训练采样均为 10 NFE，但 AM 耗费 80 GPU 小时，EAM 耗费 16；文中的四倍差距以 40-NFE、64 GPU 小时的 AM 为基准。
- **奖励值与奖励梯度**：§5 提到部分基于奖励值的方法每个提示词生成 12–24 张图像。EAM 每个状态对使用一个端点的奖励梯度，但要求奖励可微；采样张数不是等质量下的端到端成本对照。
- **vs Adjoint Sampling**：Adjoint Sampling 仅针对从 Dirac 先验到 Boltzmann 分布的采样，采用零漂移；而 EAM 针对复杂的预训练连续扩散模型微调，构建了满足原扩散加噪核的非平凡线性漂移族并修正了终端代价。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙重构 SOC 基础漂移与终端代价，以纯解析形式彻底颠覆了伴随状态的反向仿真计算。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 SD3.5-M、SANA 1.0、SANA 1.5 跨架构实验，多奖励评测、时间显存细粒度分解与严谨消融非常详实。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严密清晰，从痛点剖析、性质刻画到定理证明逻辑一气呵成。
- 价值: ⭐⭐⭐⭐⭐ 为扩散与流模型的高效对齐提供了坚实的理论工具与实用算法，极大降低了奖励梯度微调的算力门槛。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Discrete Adjoint Matching](../../ICLR2026/image_generation/discrete_adjoint_matching.md)
- [\[CVPR 2026\] Reward Sharpness-Aware Fine-Tuning for Diffusion Models](../../CVPR2026/image_generation/reward_sharpness-aware_fine-tuning_for_diffusion_models.md)
- [\[AAAI 2026\] DogFit: Domain-guided Fine-tuning for Efficient Transfer Learning of Diffusion Models](../../AAAI2026/image_generation/dogfit_domain-guided_fine-tuning_for_efficient_transfer_learning_of_diffusion_mo.md)
- [\[ECCV 2024\] Memory-Efficient Fine-Tuning for Quantized Diffusion Model](../../ECCV2024/image_generation/memory-efficient_fine-tuning_for_quantized_diffusion_model.md)
- [\[CVPR 2025\] Personalized Preference Fine-tuning of Diffusion Models](../../CVPR2025/image_generation/personalized_preference_fine-tuning_of_diffusion_models.md)

</div>

<!-- RELATED:END -->
