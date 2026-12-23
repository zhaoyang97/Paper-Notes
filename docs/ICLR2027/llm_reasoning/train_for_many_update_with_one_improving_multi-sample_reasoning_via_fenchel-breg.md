---
title: >-
  [论文解读] Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning
description: >-
  [ICLR 2027][Reasoning][多样本推理] 本文提出有限 $K$ 后验学习以直接优化多样本推理的候选覆盖率（Pass@$K$），并通过精确的 Fenchel 对偶重构与闭式 Bregman 权重追踪（实例化为 FBI），仅用单次后验采样即可完成参数分布更新，在递归推理与自回归数学推理任务上全面提升覆盖率，且单步训练耗时仅为直接 $K$ 次蒙特卡洛估计（Direct-10）的 12.3%。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "多样本推理"
  - "变分贝叶斯后验学习"
  - "Fenchel 对偶"
  - "Bregman 更新"
  - "IVON"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning

**会议**: ICLR 2027  
**arXiv**: [2610.17735](https://arxiv.org/abs/2610.17735)  
**OpenReview**: [https://openreview.net/forum?id=Z046iwD4c6](https://openreview.net/forum?id=Z046iwD4c6)  
**代码**: [https://github.com/team-approx-bayes/Fenchel-Bregman](https://github.com/team-approx-bayes/Fenchel-Bregman)  
**领域**: Reasoning  
**关键词**: 多样本推理, 变分贝叶斯后验学习, Fenchel 对偶, Bregman 更新, IVON  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/](https://papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/)  

## 一句话总结
本文提出有限 $K$ 后验学习以直接优化多样本推理的候选覆盖率（Pass@$K$），并通过精确的 Fenchel 对偶重构与闭式 Bregman 权重追踪（实例化为 FBI），仅用单次后验采样即可完成参数分布更新，在递归推理与自回归数学推理任务上全面提升覆盖率，且单步训练耗时仅为直接 $K$ 次蒙特卡洛估计（Direct-10）的 12.3%。

## 研究背景与动机
在复杂推理任务中，同一问题往往存在多条求解路径，单次尝试容易出错，因此多样本推理（为每个问题生成 $K$ 个候选解，并以至少一个正确的概率 Pass@$K$ 衡量候选覆盖率）已成为提升推理上限的标准范式。若从求解器参数层面构建候选生成分布，自然可以学习一个参数后验分布 $q_\phi(\theta)$，在推理时独立采样 $K$ 组参数生成候选池。然而，标准变分学习（如普通 IVON）最小化的是单次采样求解器的期望损失，将每次采样割裂对待；近期面向多样本推理的方法（如 Pass@$K$ Training、DMPO、MMPO 等）虽在训练中引入组级目标，但仍只训练单一确定性模型而非参数分布。

直接把推理时的 $K$ 候选覆盖率搬进参数后验训练，会立刻撞上一道计算墙：若要最小化 $K$ 个独立候选全部失败的概率 $\mathbb{E}_x[\bar{F}_\phi(x)^K]$，最直观的无偏蒙特卡洛估计（Direct-$K$）必须在每次梯度更新时独立采样 $K$ 组后验参数并保留 $K$ 份前向与反向计算图，时间、FLOPs 和显存开销均随 $K$ 线性暴涨；而简单复用单次采样则因二值失败指示符满足 $F(\theta,x)^K = F(\theta,x)$ 而退化回单样本目标，丢失多样本学习信号。

本文发现，有限 $K$ 目标的梯度本质上只是单样本期望失败概率梯度乘以一个与题目相关的标量权重 $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$，只要把该权重与后验参数解耦，就能在固定权重下仅凭单次采样得到无偏梯度。**核心 idea：利用 Fenchel 共轭将 $K$ 次全失败概率精确改写为鞍点问题以实现单次采样后验更新，再用共轭函数诱导的闭式 Bregman 追踪（等价于失败率的指数移动平均）复用同一次采样结果在线更新题目权重，并结合 IVON 实例化为 Fenchel-Bregman IVON（FBI）。**

## 方法详解

### 整体框架
FBI 旨在学习求解器参数的高斯后验分布 $q_\phi(\theta)$，使推理时独立抽取 $K$ 组参数所生成的候选池具有最高的 Pass@$K$ 覆盖率，同时将每次训练更新的后验采样次数从 $K$ 次压缩到 1 次。训练时，算法为每道训练题维护一个历史失败率估计，先根据该估计计算当前题目权重，再从当前后验中仅采样一组参数计算加权损失并由 IVON 更新后验均值与方差，最后直接复用这同一次前向评估得到的失败分数，以闭式 Bregman 规则刷新题目失败率估计。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练题 minibatch 与历史失败估计"] --> B["有限 K 后验学习目标<br/>由 K·f^(K-1) 生成题目权重"]
    B --> C["Fenchel 对偶重构与单次采样更新<br/>固定权重下采样一组参数算加权梯度"]
    C --> D["Bregman 闭式权重追踪与 IVON 实例化<br/>IVON 更新后验 + EMA 复用观测刷新失败估计"]
    D -->|下一轮迭代| A
    D -->|推理阶段独立采样 K 组参数| E["K 候选池输出与选择"]
```

### 关键设计

**1. 有限 $K$ 后验学习目标：把训练信号对齐到候选池全失败概率**

标准变分贝叶斯最小化单次采样的期望失败率，对已经容易被其他候选解出的题目和极难被覆盖的题目一视同仁，与 Pass@$K$ 的推理目标错位。为此，论文定义单次采样的失败指示符 $F(\theta,x)\in\{0,1\}$ 及其在后验下的平均失败概率 $\bar{F}_\phi(x) = \mathbb{E}_{\theta\sim q_\phi}[F(\theta,x)]$。当 $K$ 个候选参数独立采自 $q_\phi$ 时，全部失败的概率恰好为 $\bar{F}_\phi(x)^K$，最大化 Pass@$K$ 等价于最小化该全失败概率并辅以到固定先验 $p_0(\theta)$ 的 KL 正则（防止后验坍缩成单点估计）：

$$\min_\phi \;\mathbb{E}_x\!\left[\bar{F}_\phi(x)^K\right] + \tau_{\mathrm{KL}} D_{\mathrm{KL}}(q_\phi \,\|\, p_0)$$

对数据项求梯度可得 $\nabla_\phi \bar{F}_\phi(x)^K = K\bar{F}_\phi(x)^{K-1}\nabla_\phi \bar{F}_\phi(x)$。其中因子 $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$ 具有清晰的物理含义：$\bar{F}_\phi(x)^{K-1}$ 正是其余 $K-1$ 个候选全部失败的概率。因此当 $K \ge 2$ 时，其他候选几乎解不出的难题会自动获得更大的梯度权重，而已被高概率覆盖的简单题权重被压低；当 $K=1$ 时该加权自动退化为常数 1。

**2. Fenchel 对偶重构与单次采样更新：解耦题目权重以消除 $K$ 次采样开销**

直接用蒙特卡洛乘积 $\prod_{k=1}^K F(\theta_k, x)$ 估计全失败概率（Direct-$K$）虽无偏，但每步需要 $K$ 次独立采样；若只采一次再取 $K$ 次幂，对二值指标恒有 $F^K=F$，完全失效。论文利用凸函数 $r^K$（$K\ge 2, r\in[0,1]$）的精确 Fenchel 共轭表示，将原目标等价改写为极小极大鞍点问题：

$$\min_\phi \max_{\lambda_x \in [0,K]} \;\mathbb{E}_x\!\left[\mathbb{E}_{\theta \sim q_\phi}[\lambda_x F(\theta,x)] - \psi_K(\lambda_x)\right] + \tau_{\mathrm{KL}} D_{\mathrm{KL}}(q_\phi \,\|\, p_0)$$

其中共轭函数 $\psi_K(\lambda) = (K-1)(\lambda/K)^{K/(K-1)}$，其唯一极大值点恰好就是最优题目权重 $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$。这一重构的关键收益在于将对偶权重 $\lambda_x$ 与后验参数 $\phi$ 拆分为独立变量：只要先固定 $\lambda_x$，关于 $\phi$ 的数据项就变成普通的线性加权期望，此时**单次后验采样**即可给出固定权重梯度的无偏估计，并在 $\lambda_x = \lambda_x^\star$ 时精确还原有限 $K$ 梯度。

**3. Bregman 闭式权重追踪与 IVON 实例化：复用同一次采样在线刷新权重**

随着后验 $q_\phi$ 不断更新，每道题的最优权重 $\lambda_x^\star$ 也在漂移，若每步再额外多采几次来重估 $\bar{F}_\phi(x)$，单次采样的效率优势就会荡然无存。论文采用由共轭函数 $\psi_K$ 生成的 Bregman 散度做对偶近端更新（等价于以 $\psi_K$ 为镜像势函数的镜像上升）。由于 $\psi_K'(\lambda) = (\lambda/K)^{1/(K-1)}$ 存在显式逆映射，该近端优化问题有唯一的闭式解：

$$\widehat{F}_{x,t+1} = \beta \widehat{F}_{x,t} + (1-\beta) F_t, \qquad \lambda_{x,t+1} = K \widehat{F}_{x,t+1}^{K-1}$$

其中 $\beta = 1/(1+\eta)\in(0,1)$。这说明对历史失败观测做指数移动平均（EMA）并非拍脑袋的启发式，而是 Fenchel-Bregman 对偶更新的精确闭式解。实际训练中，算法用有界失败分数 $f(\theta,x)\in[0,1]$ 替代不可微的二值指示符，并结合学习对角高斯后验 $q_\phi(\theta)=\mathcal{N}(\mathbf{m}, \mathrm{diag}(\boldsymbol{\sigma}^2))$ 的变分优化器 IVON（也可无缝替换为结构化高斯后验 EVON 得到 FBE）：每次更新只采一组参数 $\theta_t\sim q_{\phi_t}$，前向得到的 $f(\theta_t,x)$ 既用于 IVON 更新后验，又直接送入上式刷新下一轮权重。

### 损失函数 / 训练策略
在每个训练步 $t$，先依据历史状态计算固定且截断梯度的题目权重 $\lambda_{x,t} = K_{\mathrm{train}}\widehat{f}_{x,t}^{K_{\mathrm{train}}-1}$，再采样单组参数 $\theta_t \sim q_{\phi_t}$ 计算小批量加权数据损失 $\mathcal{L}_t^{\mathrm{data}}(\theta_t) = \frac{1}{|\mathcal{B}_t|}\sum_{x\in\mathcal{B}_t}\lambda_{x,t} f(\theta_t, x)$（因固定 $\lambda$ 时 $\psi_K(\lambda)$ 为常数可略去）。在 IVON 参数化下，KL 正则系数满足 $\tau_{\mathrm{KL}} = 1/\mathrm{ESS}$，且有效样本量（ESS）与权重衰减的乘积共同决定零均值各向同性高斯先验的精度；实验在扫描 KL 强度时按反比例同步调整两者以固定先验。

不同求解器采用对应的失败分数与梯度估计：
- **递归推理模型（TRM / FPRM）**：由求解器每题非负训练损失 $\ell$ 构造可微替代失败分数 $f = 1 - \exp(-\ell/T)$（$T>0$ 为温度），并加上不乘以 $\lambda$ 的选择器辅助损失 $\alpha_q \mathcal{L}_q$（用于 $q_{\mathrm{halt}}$ 停止与候选选择）。对于数据增强样本（如 Sudoku 的源题变体），按源题 ID 共享同一个 $\widehat{f}_x$，同批多变体先平均失败分数再做一次 EMA 更新。曲率估计使用 Price 定理估计器，大部分步骤复用缩放后的有限 $K$ 梯度，每 20 步计算一次完整批曲率锚点。
- **自回归语言模型（Qwen3-4B-Base）**：对全部 actor 参数建立对角 IVON 后验，在 MATH7.5K 上训练 300 步（$K_{\mathrm{train}}=8$，学习率 0.5，ESS $10^9$，批大小 32）。每步采样一组参数供每个 prompt 的 8 条回复共享，采用 Math-Verify 给出二值奖励 $r_j$，以 RLOO（REINFORCE Leave-One-Out）估计策略梯度，并用观测失败率 $1 - \frac{1}{8}\sum_{j=1}^8 r_j$ 以 $\beta=0.5$ 更新 EMA（初值 $8^{-1/7}$）。推理时独立采样 16 组参数，每组生成 1 条回复（温度 0.6，top-$p$ 0.95）。

## 实验关键数据

### 主实验
在四个递归推理基准上，FBI（基于 TRM 骨干，三次独立训练均值）在所有指标列均达到或并列最高，同时提升了候选覆盖率（Pass@$K$）与选择器最终准确率（Acc.）：

| 方法 | Sudoku-Extreme Acc. | Sudoku-Extreme Pass@10 | Maze-Hard Acc. | Maze-Hard Pass@10 | ARC-AGI-1 Pass@1 / 2 / 100 | ARC-AGI-2 Pass@1 / 2 / 100 |
|------|---------------------|------------------------|----------------|-------------------|----------------------------|----------------------------|
| HRM | 55.00 | - | 74.50 | - | - / 40.30 / - | - / 5.00 / - |
| FPRM | 94.33 | - | 86.60 | - | - / 47.50 / - | - / 6.20 / - |
| TRM | 87.28 | - | 87.00 | - | 40.00 / 44.38 / 59.50 | 5.00 / 7.50 / 11.53 |
| PTRM | 97.36 | 97.38 | 87.70 | 88.40 | 40.50 / 44.88 / 60.25 | 5.00 / 7.50 / 11.94 |
| W-PTRM | 98.83 | 98.84 | 87.50 | 89.80 | 40.37 / 45.25 / 61.25 | 5.00 / 7.08 / 10.69 |
| **FBI (Ours)** | **99.53** | **99.55** | **88.00** | **91.30** | **40.63 / 47.50 / 64.25** | **5.42 / 8.19 / 12.78** |

在自回归语言模型（Qwen3-4B-Base，MATH7.5K 训练）的五个数学推理基准上，FBI 取得了最高的平均 Pass@8（60.44%），并在多样本预算扩大到 $K=16$ 时进一步拉开差距（Pass@16 达到 66.06%，比 Pass@$K$ Training 高 1.90 个百分点）：

| 方法 | MATH500 | OlymMATH | AMC23 | AIME24 | AIME25 | Avg. Pass@8 | Avg. Pass@1 / 4 / 16 |
|------|---------|----------|-------|--------|--------|-------------|----------------------|
| Base | 87.80 | 53.57 | 75.18 | 34.15 | 21.56 | 54.45 | 27.07 / 46.73 / 61.10 |
| GRPO | 90.17 | 61.96 | 79.07 | 27.96 | 24.95 | 56.82 | 41.89 / 52.23 / 61.41 |
| Pass@$K$ Training | **92.48** | 62.24 | 82.64 | 34.64 | 25.76 | 59.55 | 40.17 / 53.67 / 64.16 |
| DMPO | 91.37 | 61.45 | 84.68 | **34.65** | 25.84 | 59.60 | **43.01 / 55.03** / 63.28 |
| MaxRL | 91.23 | **62.26** | 83.07 | 28.08 | 30.21 | 58.97 | 42.43 / 54.38 / 62.71 |
| MMPO | 89.91 | 58.99 | 81.87 | 26.89 | 25.17 | 56.56 | 38.79 / 51.01 / 61.94 |
| **FBI (Ours)** | 91.64 | 60.68 | **85.20** | 31.00 | **33.70** | **60.44** | 40.22 / 54.52 / **66.06** |

### 消融实验
在 Maze-Hard（TRM 骨干，$K_{\mathrm{train}}=10$，单卡 RTX A6000 资源基准）上，论文从训练开销、题目加权、不同贝叶斯后验及隐空间噪声方案四个维度做了系统对比：

| 配置 / 方法 | 每步后验采样数 | 单步耗时 (s) | 单步 FLOPs ($10^{12}$) | 峰值显存 (GB) | Maze-Hard Pass@10 (%) | 说明 |
|-------------|----------------|--------------|------------------------|---------------|-----------------------|------|
| **FBI (Ours)** | 1 | **0.0692** | **0.427** | **0.611** | 91.3 | 完整方法（对角高斯 IVON） |
| Direct-10 | 10 | 0.5614 | 4.087 | 3.707 | ~91.0 | 直接 10 次采样无偏估计，耗时为 FBI 的 8.1 倍 |
| Latent-space Direct-10 | 10 (隐空间) | 0.1434 | 4.067 | 2.595 | 88.8 | 共享权重+隐空间噪声，比 FBI 低 2.5 pt |
| FBI w/ minibatch-mean 权重 | 1 | - | - | - | 90.7 | 去掉题间权重差异后 Pass@10 下降 0.6 pt |
| IVON ($K_{\mathrm{train}}=1$) | 1 | - | - | - | 90.8 | 单样本变分训练（Acc. 86.7% vs FBI 88.0%） |
| EVON ($K_{\mathrm{train}}=1$) | 1 | - | - | - | 91.1 | 结构化高斯后验单样本训练 |
| **FBE (FB + EVON)** | 1 | - | - | - | **92.7** | 将 FB 迁至结构化后验，覆盖率进一步提高 1.6 pt |

### 关键发现
- **训练目标与评测预算的对角匹配效应**：在 Maze-Hard 上扫描 $K_{\mathrm{train}}\in\{1,2,5,10\}$，在每个评测预算 $K$ 下取得最高 Pass@$K$ 的配置几乎都落在 $K_{\mathrm{train}}=K$ 的对角线上；将 $K_{\mathrm{train}}$ 从 1 增至 10 使 Pass@10 从 90.8% 升至 91.3%，而 Pass@1 几乎不变（87.8% → 87.7%）。
- **题目特异性权重在多样本下贡献放大**：将每题权重替换成同批均值（保持平均尺度不变但抹平题间差异）后，Pass@1 仅降 0.2 个百分点，但 Pass@5 和 Pass@10 均下降 0.6 个百分点，验证了向难题倾斜的梯度重加权是覆盖率增益的关键来源。
- **首候选失败后的条件恢复率显著更高**：在固定种子 Maze-Hard 测试中，当第 1 个候选失败时，FBI 在第 2-10 个候选中恢复出精确解的比例达到 32.5%（40/123），远高于 Direct-10（27.2%）、W-PTRM（22.1%）和 PTRM（11.5%），同时重复输出率降至 56.9%（基线为 64.0%-87.8%）。
- **跨骨干与跨后验家族泛化有效**：换用 FPRM 骨干时，FBI 在 Maze-Hard 上达到 94.80% Pass@10（对比 W-FPRM 的 88.70%）；换用结构化高斯后验 EVON（即 FBE）时，Pass@10 进一步升至 92.7%，且全面领先 LA 和 SWAG。
- **超参敏感性呈现清晰单峰**：在 Maze-Hard 上，EMA 系数 $\beta=0.9$（相对 $\beta=0$ 或 $0.99/0.999$）和相对 KL 强度 2（相对 0.25 或 4）同时取得最高选中准确率（88.1%）与 Pass@10（91.7%）。

## 亮点与洞察
- **把组合型多样本目标拆成单次采样 primal-dual 问题**：通过 $r^K$ 的精确 Fenchel 共轭与 $\psi_K$ 诱导的 Bregman 镜像上升，论文证明了“历史失败率 EMA + 幂次加权”不是经验 trick，而是有限 $K$ 目标的闭式对偶追踪，直接将 $K$ 次采样降为 1 次采样。
- **最让人“啊哈”的机制在于同一次采样的双重复用**：单次后验采样 $\theta_t \sim q_{\phi_t}$ 既用来在固定 $\lambda_{x,t}$ 下无偏估计后验梯度，又顺手把前向算出的失败分数喂给 Bregman 追踪器更新 $\lambda_{x,t+1}$，几乎以零额外算力保留了完整的有限 $K$ 梯度信号。
- **思路高度可迁移至任意组合期望目标与后验优化器**：只要目标函数是样本级期望失败率的凸复合（如 Pass@$K$、多阶矩或风险厌恶目标），都可用对应的 Fenchel 共轭与 Bregman 追踪消除嵌套蒙特卡洛开销；同时底层后验不绑定 IVON，论文已用 EVON（FBE）验证了对结构化协方差后验的无缝适配。

## 局限与展望
- **失败追踪受替代损失与后验漂移影响**：作者指出，递归任务中连续替代分数 $f=1-\exp(-\ell/T)$ 与真实二值失败之间存在校准偏差，且随机梯度噪声与快速后验漂移会削弱 EMA 追踪精度；未来可引入替代校准、预测式或方差缩减追踪器。
- **选择器与候选覆盖率之间仍有落差**：在 Maze-Hard 上 FBI 的 Pass@10 为 91.30%，但选中准确率仅 88.00%（FBE 更达 92.7% vs 87.3%），说明部分被后验覆盖的正确候选未被选择器挑出；在自回归数学任务上 FBI 的 Pass@1（40.22%）低于 DMPO（43.01%），更偏重多样本覆盖而非单次命中。
- **状态存储依赖固定训练集键**：当前每道训练题（或源题 ID）需维护一个标量 $\widehat{f}_x$，对于流式数据或从未见过的在线合成题目无法直接复用，作者建议未来探索摊销式（amortized）失败率预测器以及与选择器联合优化的相关候选池生成。

## 相关工作与启发
- **vs Pass@$K$ Training / DMPO / MaxRL / MMPO**：这些方法针对单一确定性语言模型设计组级 RL 优势或分布匹配损失，靠解码随机性产生多样性；本文改为在求解器**参数空间**学习后验分布 $q_\phi(\theta)$，推理时每次抽取独立参数再解码，在高预算（Pass@8、Pass@16）下展现出更强的候选覆盖扩展性，但在 Pass@1 上略逊于 DMPO。
- **vs PTRM / W-PTRM / GRAM**：PTRM 与 GRAM 在固定权重下向隐状态注入噪声，W-PTRM 则使用手工调参的各向同性固定高斯扰动；FBI 通过变分优化同时学习后验均值和逐参数采样尺度，使权重扰动方向与幅度自适应任务结构，在相同候选数下大幅提高失败后恢复率。
- **vs Direct-$K$ 与标准 IVON/EVON**：相比单样本 IVON/EVON，FBI/FBE 显式对齐了有限 $K$ 覆盖目标；相比无偏但昂贵的 Direct-$K$，FBI 以 12.3% 的时间、10.4% 的 FLOPs 和 16.5% 的峰值显存达到相当甚至略优的 Pass@10。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Fenchel 对偶与 Bregman 闭式追踪引入有限 $K$ 参数后验学习，数学推导干净且直击多样本训练开销痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨递归推理（4 个基准、2 种骨干）与自回归 LLM 数学推理（5 个基准、5 种强基线），并配有资源剖析、后验家族对比与细致消融。
- 写作质量: ⭐⭐⭐⭐⭐ 从有限 $K$ 目标的物理直觉到 Fenchel-Bregman 推导层层递进，正文精炼，附录证明与实验细节完整透明。
- 价值: ⭐⭐⭐⭐☆ 为测试时多样本扩展提供了高效的贝叶斯后验训练范式，且代码开源、易迁移至其他变分优化器，若能结合选择器联合优化与更大规模 LLM 验证将更具影响力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[NeurIPS 2025\] Many LLMs Are More Utilitarian Than One](../../NeurIPS2025/llm_reasoning/many_llms_are_more_utilitarian_than_one.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2026\] Stabilizing Policy Gradients for Sample-Efficient Reinforcement Learning in LLM Reasoning](../../ICLR2026/llm_reasoning/stabilizing_policy_gradients_for_sample-efficient_reinforcement_learning_in_llm_.md)

</div>

<!-- RELATED:END -->
