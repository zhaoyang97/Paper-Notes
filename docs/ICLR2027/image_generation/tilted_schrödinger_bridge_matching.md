---
title: >-
  [论文解读] Tilted Schrödinger Bridge Matching
description: >-
  [ICLR 2027][图像生成][薛定谔桥] 本文提出 Tilted Schrödinger Bridge Matching（TSBM），通过将预训练薛定谔桥作为相对参考测度并交替执行控制器匹配与校正器匹配，在保持源分布不变的前提下精确微调出目标边缘分布按 $p_1^r \propto p_1 e^r$ 倾斜的新薛定谔桥，在 Colored MNIST 和 CelebA 无配对图像翻译中以与原模型相同的推理开销取得最优的泛化奖励与视觉保真度。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "薛定谔桥"
  - "奖励倾斜"
  - "随机最优控制"
  - "伴随匹配"
  - "无配对图像翻译"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tilted Schrödinger Bridge Matching

**会议**: ICLR 2027  
**arXiv**: [2609.34642](https://arxiv.org/abs/2609.34642)  
**OpenReview**: [https://openreview.net/forum?id=k6thgLDk5O](https://openreview.net/forum?id=k6thgLDk5O)  
**领域**: 图像生成  
**关键词**: 薛定谔桥, 奖励倾斜, 随机最优控制, 伴随匹配, 无配对图像翻译  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/](https://papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/)  

## 一句话总结
本文提出 Tilted Schrödinger Bridge Matching（TSBM），通过将预训练薛定谔桥作为相对参考测度并交替执行控制器匹配与校正器匹配，在保持源分布不变的前提下精确微调出目标边缘分布按 $p_1^r \propto p_1 e^r$ 倾斜的新薛定谔桥，在 Colored MNIST 和 CelebA 无配对图像翻译中以与原模型相同的推理开销取得最优的泛化奖励与视觉保真度。

## 研究背景与动机
薛定谔桥（Schrödinger Bridge, SB）通过最小化路径空间相对于参考扩散过程 $R$ 的 KL 散度，在源分布 $p_0$ 与目标分布 $p_1$ 之间学习最小能量传输，已成为无配对域翻译、轨迹推断与玻尔兹曼采样的原则性框架。在模型预训练完成后，实际应用往往需要根据人类偏好、物理约束或特定图像属性对输出进行后训练对齐，即令目标分布按可微奖励函数 $r(x)$ 指数倾斜为 $p_1^r(x) \propto p_1(x) e^{r(x)}$。尽管扩散模型与流匹配（flow matching）的奖励微调已得到广泛研究，预训练薛定谔桥的精确奖励倾斜却几乎处于空白。

直接把常规扩散模型的随机最优控制（SOC）或推理时引导套用到薛定谔桥上会遭遇根本障碍。标准从噪声到数据的扩散模型具有「无记忆性」，起点 $X_0$ 与终点 $X_1$ 相互独立，因此施加终端奖励 $r(X_1)$ 求解 SOC 自然能得到无偏的倾斜边缘分布 $p_1^r$。但在扩散桥与薛定谔桥中，为了忠实保留源域内容，$X_0$ 与 $X_1$ 存在强耦合依赖；此时直接做条件倾斜或朴素 SOC 会引入依赖 $X_0$ 的归一化偏差项 $\mathcal{B}_r(x_1)$，导致最终边缘分布偏离 $p_1^r$。现有的近似推理引导（如 CDDB/DPS）或粒子重采样方法（CondSMC、CondSNIS）要么在强引导下触发奖励作弊（reward hacking）并产生明显伪影，要么大幅增加推理时延与显存开销，且均无法保证在固定源分布 $p_0$ 的同时精确收敛到目标倾斜分布 $p_1^r$。

本文发现，在路径空间中将参考过程从基础扩散 $R$ 替换为已有的预训练桥 $P = \operatorname{SB}_R(p_0, p_1)$ 并不会改变目标倾斜桥的唯一最优解，而且能让隐式未知的原目标密度 $p_1(x)$ 在终端代价中完全消去。**核心 idea：将预训练薛定谔桥的奖励倾斜转化为以原桥为参考的相对随机最优控制问题，并设计控制器匹配与校正器匹配的交替迭代算法（TSBM），无需再访问原目标分布样本或密度即可收敛至精确的倾斜薛定谔桥。**

## 方法详解

### 整体框架
TSBM 的输入是冻结的预训练薛定谔桥 $P$（由前向漂移网络 $b$ 与旧终端校正器 $h_{\mathrm{old}}$ 组成）、基础参考扩散 $R$（实验中取常波动率维纳过程 $W^\epsilon$）以及可微终端奖励函数 $r(x)$，输出是适配后的倾斜薛定谔桥 $P^r = \operatorname{SB}_R(p_0, p_1^r)$。算法首先通过理论等价变换将原问题改写为以 $P$ 为参考的相对 SOC 问题以消去未知目标密度 $p_1$，随后在 $K$ 个阶段（stage）内交替执行两步：先固定当前校正器更新前向漂移/控制器以匹配伴随梯度，再固定新漂移采样端点对并更新校正器以消除桥耦合偏差，最终输出保持 $p_0$ 且终端对齐 $p_1^r$ 的单步网络漂移。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冻结预训练桥 P (漂移 b, 旧校正器 h_old)<br/>+ 可微奖励 r(x)"] --> B["相对参考测度与隐式密度消去<br/>参考从 R 换为 P，终端代价消去未知 p1"]
    B --> C["控制器匹配（前向半桥更新）<br/>采样轨迹 → 反向求解精简伴随 ODE → 更新漂移"]
    C --> D["校正器匹配（后向半桥更新）<br/>采样端点对 → 回归参考转移分数 → 更新校正器 h"]
    D -->|交替迭代 K 个阶段| C
    D -->|收敛输出| E["倾斜薛定谔桥 P^r<br/>保持源分布 p0，终端对齐 p1^r ∝ p1·exp(r)"]
```

### 关键设计

**1. 相对参考测度与隐式密度消去：避免访问未知目标分布 $p_1$**

在无配对域翻译等实际场景下，原目标分布 $p_1$ 只有经验样本或隐含在预训练桥 $P$ 中，无法直接评估其密度或分数 $\nabla \log p_1$。如果直接以基础过程 $R$ 为参考求解倾斜桥 $\operatorname{SB}_R(p_0, p_1^r)$，其 SOC 终端代价包含 $\log(\widehat{\varphi}_1^r / p_1^r)$，仍显式依赖未知的 $p_1$。

作者首先证明了参考测度替换不变性（Proposition 1）：在温和的可积与奖励有上界假设下，以预训练桥 $P = \operatorname{SB}_R(p_0, p_1)$ 作为参考求解的薛定谔桥与以 $R$ 为参考的解完全一致，即 $\operatorname{SB}_P(p_0, p_1^r) = \operatorname{SB}_R(p_0, p_1^r) = P^r$，因此只需在原漂移 $b_t$ 基础上学习增量控制 $u_t$。进一步利用新旧薛定谔势（Schrödinger potential）的端点分解关系（Proposition 2 & 3），相对 SOC 的终端代价及其梯度可以改写为：

$$\nabla f_{\mathrm{rel}}^r(x) = \nabla \log \widehat{\varphi}_1^r(x) - \nabla \log \widehat{\varphi}_1^{\mathrm{old}}(x) - \nabla r(x) = h^r(x) - h_{\mathrm{old}}(x) - \nabla r(x)$$

原目标密度 $p_1(x)$ 在化简中彻底消去，其分布信息完整保留在预训练桥的旧校正器 $h_{\mathrm{old}}$ 中。这使得整个后训练过程完全不需要原目标域的样本或显式密度。

**2. 控制器匹配（前向半桥更新）：通过精简伴随匹配学习增量漂移**

上述相对 SOC 公式虽然消去了 $p_1$，但目标校正器 $h^r$ 与最优控制器 $u^*$ 相互依赖、无法一步求得。TSBM 将两者解耦为交替迭代，在每个阶段 $k$ 首先固定上一轮的校正器 $h^{(k)}$，利用伴随匹配（Adjoint Matching）更新控制器，从而避免对长 SDE 采样轨迹做昂贵的反向传播。

具体而言，模型先用当前前向漂移沿 Euler-Maruyama 采样轨迹 $(X_t)_{t\in[0,1]}$，在终点处用当前校正器差值与奖励梯度构造精简伴随（lean adjoint）初值 $\tilde{a}_1^{(k)} = -\nabla r(X_1) + h^{(k)}(X_1) - h_{\mathrm{old}}(X_1)$，再反向积分线性伴随 ODE（$-\mathrm{d}\tilde{a}_t^{(k)}/\mathrm{d}t = \nabla_x b_t(X_t)^\top \tilde{a}_t^{(k)}$，其中雅可比矩阵仅对冻结的旧漂移 $b_t$ 计算）。随后通过最小化如下回归损失更新控制器 $u$：

$$\mathcal{L}_{\mathrm{ctrl}}(u, X, h^{(k)}) = \int_0^1 \left\| u(X_t, t) + \sigma_t \tilde{a}_t^{(k)}(X) \right\|^2 \mathrm{d}t$$

从路径空间看，该步骤精确求解前向半桥投影 $u^{(k+1)} \in \arg\min_u \mathrm{KL}(P^u \| Q^{v^{(k)}})$，强制保持源边缘分布为 $p_0$。实践上，作者并不单独维护增量网络 $u_\theta$，而是用从旧漂移初始化的完整前向网络 $b_\theta$ 隐式表示 $u_\theta = (b_\theta - b_\psi)/\sigma_t$，既稳定优化又使推理时只需单次网络前向评估，计算开销与预训练桥完全一致。

**3. 校正器匹配（后向半桥更新）：消除非无记忆桥耦合偏差并保证收敛**

如果像朴素 SOC 那样忽略校正器更新（即令 $h^{(k)} \equiv h_{\mathrm{old}}$），由于源和目标端点强相关，生成的终端分布会因 $\mathcal{B}_r(x_1)$ 偏差而无法对齐 $p_1^r$。因此，在控制器更新完成后，TSBM 固定新漂移 $b_\theta$ 采样端点对 $(X_0, X_1) \sim P^{u^{(k)}}$，通过最小化回归目标更新终端校正器 $h$：

$$\mathcal{L}_{\mathrm{corr}}(h, X_0, X_1) = \left\| h(X_1) - \nabla_{x_1}\log p^R(X_1 \mid X_0) \right\|^2$$

当参考过程为常波动率维纳过程 $W^\epsilon$ 时，参考转移分数有闭式解 $-(X_1 - X_0)/\epsilon^2$，无需任何额外密度估计。作者证明，校正器匹配精确刻画了后向半桥投影 $v^{(k+1)} \in \arg\min_v \mathrm{KL}(Q^v \| P^{u^{(k+1)}})$（Proposition 5），而交替执行前、后向半桥更新在端点分布上等价于以预训练耦合为初始化的 Sinkhorn / IPF 迭代，在二阶矩与正则性假设下严格收敛至目标倾斜桥：$\mathrm{KL}(P^{u^*} \| P^{u^{(k)}}) \to 0$（Theorem 1）。

### 损失函数 / 训练策略
所有实验的预训练桥均由 DSBM（20 阶段，维纳参考 $\epsilon=1$）提供，TSBM 从其前向漂移与后向校正器权重热启动，并冻结原网络 $b_\psi, h_{\mathrm{old},\psi}$。为了摊薄 SDE 采样与反向伴随 ODE 积分的计算成本，控制器更新引入轨迹回放缓冲区（replay buffer）：Colored MNIST（$32\times 32$，30 NFE，$\lambda=1000$）与 CelebA（$128\times 128$，100 NFE，$\lambda=30$）均训练 5 个阶段，每阶段 1,000 步控制器梯度更新与 1,000 步校正器更新，批量大小 32，使用 Adam 优化器（学习率 $10^{-5}\text{--}3\times 10^{-5}$）、EMA（0.99）与阻尼系数 0.9；回放区大小 512–1,024，每 50–100 步刷新一次。CelebA 上 5 阶段微调在 2 张 GPU 上耗时约 13 小时，Colored MNIST 约 1 小时。

## 实验关键数据

### 主实验
在 CelebA $128\times 128$ 男性到女性无配对图像翻译中，模型使用冻结的 ImageReward 作为训练奖励，并用独立偏好模型 PickScore 检验是否存在奖励作弊，同时用 CLIP-IQA 评估图像自然度（1,024 张固定源图，100 NFE，带 $*$ 表示存在明显视觉伪影）：

| 任务提示 | 方法 | ImageReward (训练) ↑ | PickScore (评测) ↑ | CLIP-IQA ↑ |
|---|---|---|---|---|
| Natural Toothy Smile | Pretrained DSBM | -1.2348 | 17.6109 | 0.5950 |
| Natural Toothy Smile | **TSBM (ours)** | 0.1398 | **18.2345** | **0.6595** |
| Natural Toothy Smile | DPS* ($\gamma=1$) | 0.0622 | 17.7347 | 0.6192 |
| Natural Toothy Smile | DPS* ($\gamma=4$) | **0.9783** | 17.4688 | 0.6164 |
| Natural Toothy Smile | CondSMC ($N=4$) | -0.5728 | 17.8375 | 0.6107 |
| Heavy Makeup | Pretrained DSBM | -1.4054 | 17.3777 | **0.5950** |
| Heavy Makeup | **TSBM (ours)** | 0.9146 | **18.0390** | 0.3508 |
| Heavy Makeup | DPS* ($\gamma=4$) | **1.5151** | 17.6236 | 0.3133 |
| Heavy Makeup | CondSMC ($N=4$) | -0.1525 | 17.5395 | 0.4805 |
| Elderly Woman | Pretrained DSBM | -1.4960 | 18.1592 | 0.5950 |
| Elderly Woman | **TSBM (ours)** | -0.0204 | **18.8200** | **0.6340** |
| Elderly Woman | DPS* ($\gamma=4$) | **0.2239** | 18.3346 | 0.4618 |
| Elderly Woman | CondSMC ($N=4$) | -1.2800 | 18.1762 | 0.5927 |

在二维 8 高斯→4 高斯混合分布的精确验证实验（目标权重由均等倾斜为 $(0, 0.2, 0.2, 0.6)$，10,000 个验证点）以及 CelebA 推理开销基准（单卡 A100-80GB，100 NFE）中，TSBM 同样展现显著优势：

| 方法 | 2D TV ↓ | 2D Sliced $W_1$ ↓ | 2D 传输代价（Sinkhorn 真值 2.300） | CelebA 单图耗时 (s) | 相对耗时 | 推理工作显存 (GiB) |
|---|---|---|---|---|---|---|
| Pretrained DSBM | 0.354 | 0.788 | 1.604 | 1.468 ± 0.010 | 1.00× | 0.180 |
| **TSBM (ours)** | **0.117** | **0.117** | **2.180** | **1.460 ± 0.005** | **1.00×** | **0.180** |
| DPS* ($\gamma=1$) | 0.281 | 0.493 | 1.858 | 7.116 ± 0.011 | 4.88× | 2.229 |
| DPS* ($\gamma=4$) | 0.234 | 0.402 | 1.933 | — | — | — |
| CondSNIS ($K=4$ / 2D $64$) | 0.298 | 0.536 | 1.788 | 2.089 ± 0.004 | 1.43× | 0.379 |
| CondSMC ($N=4$ / 2D $64$) | 0.287 | 0.511 | 1.828 | 4.282 ± 0.006 | 2.93× | 0.383 |

### 消融实验
在 Colored MNIST「数字 2→3」任务上，作者针对校正器更新的必要性以及阶段数 $K$ 的收敛动态做了系统分析（附录 G.3 与 G.4）：

| 配置 | 关键指标表现 | 说明 |
|---|---|---|
| Full TSBM（动态更新校正器 $h^{(k)}$） | 5 阶段内 Red Chroma 奖励与目标红度色相误差快速下降，大幅优于预训练 DSBM | 校正器持续消除耦合偏差，驱动终端分布对齐 $p_1^r$ |
| Static Corrector（冻结 $h^{(k)} = h_{\mathrm{old}}$） | 相同控制器优化预算下，奖励提升与色相误差收敛速度明显慢于完整 TSBM | 验证了忽略后向半桥校正器会导致显著的优化滞后与偏差 |
| 阶段数消融（Thick Stroke，20 阶段） | 前数个阶段即获得绝大部分奖励与笔画宽度（目标 7）提升；前景源色相误差全程稳定在 $13^\circ\text{--}16^\circ$ | 说明 TSBM 收敛迅速，且在强属性操控下仍能保持非目标属性忠实度 |

### 关键发现
- **抗奖励作弊与更优的帕累托前沿**：在 CelebA 上，DPS（$\gamma=4$）虽然把训练目标 ImageReward 刷到最高，但评测指标 PickScore 反而大幅落后于 TSBM 甚至低于预训练基线（如微笑任务 17.4688 vs TSBM 18.2345），并伴随严重视觉伪影；TSBM 在所有提示词及额外美学/眼镜奖励上的 PickScore 均位居第一，同时感知距离 LPIPS 低于所有 DPS 变体，且在 Colored MNIST 三个任务上全面推进了奖励-源图忠实度帕累托前沿。
- **零额外推理负担**：由于 TSBM 直接将增量控制吸收进单一前向漂移网络 $b_\theta$，推理时无需调用奖励模型或求梯度，单图速度比 DPS 快 $4.88\times$、显存节省超过 $12\times$（0.180 vs 2.229 GiB），比 4 粒子 CondSMC 快 $2.93\times$。
- **难编辑属性的边界**：在额外测试的「厚框眼镜」任务上，所有推理时基线几乎完全失效（ImageReward 停留在 -1.71 以下），TSBM 虽将 ImageReward 从 -1.8730 显著提升至 -0.0468、PickScore 提升至 18.1322，但仍未能完全干净地合成眼镜，且 CLIP-IQA 从 0.5446 降至 0.4754。

## 亮点与洞察
- **相对参考测度消除未知 $p_1$**：直接把参考测度从 $R$ 换成预训练桥 $P$，不仅保持倾斜桥解不变，还让 $\log(\widehat{\varphi}_1^r / p_1^r)$ 中不可得的原目标密度 $p_1$ 与旧势能精确抵消。这一推导极其干净，使无配对桥模型的后训练彻底摆脱对原始目标域数据分布的依赖。
- **吸收式参数化兼顾理论与部署效率**：理论上通过相对增量控制 $u_t$ 建立与伴随匹配和 Sinkhorn 迭代的等价性，工程上则用完整漂移网络 $b_\theta$ 隐式参数化 $u_\theta=(b_\theta-b_\psi)/\sigma_t$，在推理阶段实现了与原 DSBM 完全一致的架构和耗时。
- **向其他桥模型的迁移潜力**：这种「冻结旧漂移与旧校正器 + 交替伴随/校正器匹配」的范式不局限于图像翻译，只要基础参考过程具备可计算的端点转移分数 $\nabla_{x_1}\log p^R(X_1\mid X_0)$，即可直接迁移到物理约束场重构、分子构象变换或反事实解释等科学计算场景。

## 局限与展望
- **依赖可微奖励与已知参考转移分数**：精简伴随 ODE 的终端条件需要计算 $\nabla r(X_1)$，校正器匹配需要解析的 $\nabla_{x_1}\log p^R(X_1\mid X_0)$；面对不可微的人类偏好或离散状态空间任务，需要结合 REINFORCE 型伴随匹配或离散伴随匹配进行扩展。
- **后训练计算成本较高**：尽管推理零额外开销，但训练阶段每轮都需反复模拟 SDE 轨迹并反向积分伴随 ODE（CelebA 128×128 上 5 阶段在双卡需 13 小时）；引入逆桥匹配蒸馏（IBMD）或对数方差损失有望降低训练开销。
- **理论假设与实证覆盖范围**：收敛性证明依赖精确总体优化、次高斯矩与奖励有上界等假设，实践中的神经网络近似误差与局部最优尚未有有限样本界；此外实验目前停留在 32×32 与 128×128 图像，尚未在更高分辨率或更复杂语义结构变化（如眼镜合成）上彻底验证。

## 相关工作与启发
- **vs Adjoint Matching (Domingo-Enrich et al., 2025)**：Adjoint Matching 面向无记忆的噪声到数据扩散/流匹配模型，单次 SOC 求解即可获得无偏倾斜分布；TSBM 将其推广到起点与终点强耦合的非无记忆薛定谔桥，通过引入相对终端代价与迭代校正器匹配消除了耦合偏差。
- **vs ASBS (Liu et al., 2025a)**：ASBS 同样交替使用伴随匹配与校正器匹配，但用于从头求解已知未归一化目标能量函数的玻尔兹曼采样器；TSBM 则解决预训练桥的微调问题，目标分布 $p_1$ 是隐式未知的，通过更换参考测度为预训练桥消去 $p_1$，仅需奖励梯度与旧校正器。
- **vs CDDB / DPS (Chung et al., 2023b) 与 CondSMC**：这两类方法在推理时对冻结桥做条件引导或粒子重采样，仅近似倾斜条件分布 $p_{1|0}^P e^r$ 而非边缘分布 $p_1 e^r$，且推理慢、显存高、易出现伪影；TSBM 通过离线微调提供理论上的边缘倾斜保证与 1× 推理速度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次给出预训练薛定谔桥精确边缘奖励倾斜的理论等价刻画与可收敛微调算法，切入点清晰且推导扎实。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 2D 精确分布检验、Colored MNIST 帕累托分析、CelebA 多奖励防作弊评测、推理基准与校正器消融，但在高分辨率与复杂结构编辑上仍有拓展空间。
- 写作质量: ⭐⭐⭐⭐ 数学框架与算法动机交代清楚，附录证明和超参细节完备，正文部分存在少量笔误但不影响阅读。
- 价值: ⭐⭐⭐⭐ 为无配对域翻译及科学计算中的薛定谔桥模型提供了原则性、零推理开销的后训练对齐范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Branched Schrödinger Bridge Matching](../../ICLR2026/image_generation/branched_schrödinger_bridge_matching.md)
- [\[NeurIPS 2025\] Schrödinger Bridge Matching for Tree-Structured Costs and Entropic Wasserstein Barycentres](../../NeurIPS2025/image_generation/schrödinger_bridge_matching_for_tree-structured_costs_and_entropic_wasserstein_b.md)
- [\[NeurIPS 2025\] Dynamic Diffusion Schrödinger Bridge in Astrophysical Observational Inversions](../../NeurIPS2025/image_generation/dynamic_diffusion_schrödinger_bridge_in_astrophysical_observational_inversions.md)
- [\[ICLR 2026\] Diffusion & Adversarial Schrödinger Bridges via Iterative Proportional Markovian Fitting](../../ICLR2026/image_generation/diffusion_adversarial_schrödinger_bridges_via_iterative_proportional_markovian_f.md)
- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)

</div>

<!-- RELATED:END -->
