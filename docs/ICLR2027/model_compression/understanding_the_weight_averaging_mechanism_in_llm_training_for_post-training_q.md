---
title: >-
  [论文解读] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization
description: >-
  [ICLR 2027][模型压缩][权重平均] 本文将 LLM 预训练中的权重平均形式化为「时间滞后（保留训练进度）」与「空间噪声（抗量化扰动）」之间的帕累托权衡，推导出闭式核族 LNWA 与基于简化 GPTQ 的量化误差理论框架，揭示了固定精度下的噪声容忍阈值及随量化比特数反转的最优平均偏好。 大语言模型（LLM）通常在高…
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "权重平均"
  - "训练后量化"
  - "大语言模型"
  - "时间滞后与空间噪声权衡"
  - "LNWA"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization

**会议**: ICLR 2027  
**arXiv**: [2610.05329](https://arxiv.org/abs/2610.05329)  
**OpenReview**: [https://openreview.net/forum?id=GYZUysAiKG](https://openreview.net/forum?id=GYZUysAiKG)  
**代码**: [https://github.com/MOFA-LAB/weight-averaging-for-ptq](https://github.com/MOFA-LAB/weight-averaging-for-ptq)  
**领域**: 模型压缩  
**关键词**: 权重平均, 训练后量化, 大语言模型, 时间滞后与空间噪声权衡, LNWA  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/](https://papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/)  

## 一句话总结
本文将 LLM 预训练中的权重平均形式化为「时间滞后（保留训练进度）」与「空间噪声（抗量化扰动）」之间的帕累托权衡，推导出闭式核族 LNWA 与基于简化 GPTQ 的量化误差理论框架，揭示了固定精度下的噪声容忍阈值及随量化比特数反转的最优平均偏好。

## 研究背景与动机
大语言模型（LLM）通常在高精度下完成预训练，但部署时越来越依赖低比特训练后量化（PTQ，如 GPTQ、AWQ）以降低显存和推理成本。这种训练与部署精度的错配在「预训练到量化」的衔接阶段带来了棘手的问题：量化前验证损失更低的模型，量化后未必表现更好。尤其是预训练末期常用的学习率衰减（LR decay）虽然能进一步压低训练损失，却容易将参数带入更尖锐的局部极小值区域，放大量化扰动带来的性能退化。近期研究发现，在保持稳定学习率（Stable LR）的末期对最近若干个检查点做权重平均（如均匀平均 LAWA、线性加权 WMA、指数移动平均 EMA），既能获得接近学习率衰减的高精度表现，又能显著提升 PTQ 效果。

然而，现有关于权重平均改善 PTQ 的证据几乎完全停留在经验层面，缺乏统一的机理分析。这种理论空白直接导致实践中的策略选择十分脆弱：作者在 OPT-125M 上观察到，线性加权的 WMA 在 4-bit PTQ 上优于均匀加权的 LAWA，但在 2-bit PTQ 上两者的排名恰好反转。也就是说，不存在某个在所有量化比特数下都绝对占优的固定平均核，盲目套用经验策略不仅无法保证收益，还可能适得其反，迫使研究者在昂贵的预训练和量化评估之间反复试错。

为了打破这种纯经验试错的局面，本文从训练轨迹的随机分解切入：如果把任意一步的参数拆解为跨随机运行的「潜均值轨迹」和单次运行的「零均值随机波动」，权重平均对两者的作用恰好是一对相互竞争的目标——平均越充分、越偏向旧权重，随机波动（空间噪声）压得越低，但牺牲的最新优化进度（时间滞后）也越多。**核心 idea：将权重平均建模为时间滞后与空间噪声的双目标权衡，推导出刻画其帕累托前沿的单参数闭式核族 LNWA，并通过简化 GPTQ 重建误差模型建立固定精度的噪声容忍区间与随比特数反转的临界精度阈值 $b_{\mathrm{crit}}$。**

## 方法详解

### 整体框架
本文并非设计一种新的量化算法，而是建立了一套从「预训练轨迹分解 → 帕累托最优平均核设计 → PTQ 误差理论指导」的完整分析与选核框架。具体来说，在保持稳定学习率的预训练末期保留最近 $M$ 个检查点（按年龄 $d \in \{0, \dots, M-1\}$ 倒序编号），首先将其分解为潜均值和空间噪声，提取出标量化的时间滞后 $m(\bm{w})$ 与空间噪声因子 $R(\bm{w})$；接着求解带权二次规划得到帕累托前沿核族 LNWA；最后把平均后的参数送入简化 GPTQ 重建误差模型，分别推导固定精度下的噪声容忍阈值 $\tau_b$ 和决定偏好反转的临界比特数 $b_{\mathrm{crit}}$，从而针对具体目标比特数指导 $\lambda$ 的选取。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["稳定学习率末期<br/>保留最近 M 个权重"] --> B["滞后-噪声分解<br/>分离潜均值与随机波动"]
    B --> C["LNWA 帕累托前沿核<br/>调节 λ 权衡 m(w) 与 R(w)"]
    C --> D["简化 GPTQ 重建误差建模<br/>分解为量化前误差与量化误差"]
    D --> E["固定精度噪声容忍分析<br/>确定阈值 τ_b：容忍 vs 退化"]
    E -->|b <= b_crit| F["低比特偏好降噪<br/>选小 λ 贴近 LAWA"]
    E -->|b > b_crit| G["高比特偏好降滞后<br/>选适中 λ 贴近 WMA"]
```

### 关键设计

**1. 滞后-噪声分解：把权重平均的效果拆解为可量化的双目标冲突**

以往研究大多笼统地将权重平均的好处归结为「找到更平坦的极小值」，难以解释为何同一平均策略在不同量化精度下表现反转。本文将第 $t$ 步的训练权重拆分为共享配置下跨随机运行的期望（潜均值 $\bm{\mu}_t$）与单次运行因数据顺序、mini-batch 采样等产生的零均值波动（空间噪声 $\bm{\epsilon}_t$）。对最近 $M$ 个检查点施以凸组合平均核 $\bm{w}$ 后，平均模型相对理想无噪终点 $\bm{\mu}_T$ 的偏差自然分成两项：

$$\bm{\theta}_{T}^{\bm{w}} - \bm{\mu}_{T} = -\underbrace{\left(\bm{\mu}_{T} - \sum_{d=0}^{M-1} w_{d}\bm{\mu}_{T-d}\right)}_{\text{时间滞后}} + \underbrace{\sum_{d=0}^{M-1} w_{d}\bm{\epsilon}_{T-d}}_{\text{空间噪声}}$$

在稀疏保存检查点（相邻间隔足够大，空间噪声近乎不相关且同方差）以及窗口内优化进度变化有界的条件下，这两项可以直接浓缩为仅依赖平均核 $\bm{w}$ 的两个标量坐标：衡量时间滞后的平均年龄 $m(\bm{w}) = \sum_{d=0}^{M-1} d w_d$，以及决定残余噪声协方差缩放比例的核平方 $\ell_2$ 范数 $R(\bm{w}) = \sum_{d=0}^{M-1} w_d^2$。前者越小说明保留的最新训练进度越多，后者越小说明压制的随机噪声越多，二者天然处于竞争关系。

**2. LNWA 帕累托前沿核：用单参数闭式核族统一经典平均策略**

明确双目标后，任意偏离帕累托前沿的平均核都会在同等滞后下引入多余噪声，或在同等噪声下损失更多进度。为此，本文通过最小化目标 $R(\bm{w}) + \lambda m(\bm{w})^2$（其中 $\lambda \in [0, \infty]$ 为权衡系数）推导出 Lag-Noise Trade-off Weight Averaging（LNWA）核族。该凸优化问题具有唯一的闭式解，且支撑集总是落在最新的 $q$ 个检查点上（$2 \le q \le M$）：

$$(\bm{w}_{\lambda})_{d} = \begin{cases} q^{-1} + \lambda m_{q}(\lambda)(\bar{d}_{q} - d), & 0 \le d < q, \\ 0, & q \le d < M, \end{cases}$$

其中 $\bar{d}_q = (q-1)/2$，$D_q = q(q^2-1)/12$，$m_q(\lambda) = \bar{d}_q / (1 + \lambda D_q)$。当 $\lambda$ 从 $0$ 增大到 $\infty$ 时，$m(\bm{w}_\lambda)$ 严格单调递减而 $R(\bm{w}_\lambda)$ 严格单调递增，完整扫描整个滞后-噪声帕累托前沿。更重要的是，经典平均方法被直接纳入这一统一视角：$\lambda = 0$ 对应均匀平均 LAWA，$\lambda \to \infty$ 对应不平均的 Stable LR 终点，线性加权 WMA 是精确的内部点（$\lambda_{\mathrm{WMA}} = \frac{6}{M(M^2-1)}$，在 $M=10$ 时约 $0.006061$），而指数移动平均 EMA 在 $M=2$ 时精确重合、在 $M>2$ 时也可由 LNWA 以 $\mathcal{O}(\eta^2 M)$ 误差局部逼近（$\eta = -\log\beta$）。

**3. 简化 GPTQ 重建误差建模：打通预训练平均核与量化后误差的理论桥梁**

为了分析沿着 LNWA 前沿移动如何影响 PTQ 性能，本文构建了一个可解析的两阶段简化 GPTQ 模型：把每层每个输出通道的权重划分为两组，先对第一组执行 $b$-bit 量化，再利用第二组权重做最小二乘误差补偿以降低输出重建误差，最后对补偿后的第二组执行量化。以此为基础，量化后模型相对理想终点 $\bm{\mu}_T$ 的期望输出重建误差可分解为量化前误差 $\mathcal{P}_0(\bm{w})$ 与量化引入误差 $\gamma_b \mathcal{Q}(\bm{w})$ 之和：

$$\mathcal{E}_{b}(\bm{w}) = \mathcal{P}_{0}(\bm{w}) + \gamma_{b}\mathcal{Q}(\bm{w}), \quad \mathcal{Q}(\bm{w}) = \|\bm{\mu}_{T}^{\bm{w}}\|_{2}^{2} + P\sigma^{2}R(\bm{w}), \quad \gamma_{b} = \frac{c_{G}}{(2^{b}-1)^{2}}$$

这一分解清晰地揭示了量化精度 $b$ 介入权衡的方式：量化前误差 $\mathcal{P}_0(\bm{w})$ 包含时间滞后项和空间噪声项，适当减小滞后（增大 $\lambda$）可以降低它；但量化误差项 $\mathcal{Q}(\bm{w})$ 随最新权重占比增加而严格单调上升，且其权重系数 $\gamma_b$ 按 $(2^b - 1)^{-2}$ 随比特数降低急剧放大。

**4. 固定精度噪声容忍分析与临界精度阈值：刻画「容忍→退化」转折与精度反转**

令 $x = 1 - m(\bm{w}_\lambda) / m_0 \in [0, 1]$ 表示相对 LAWA 削减的时间滞后比例（$x=0$ 为 LAWA，$x=1$ 为 Stable LR）。利用 $\mathcal{E}_b(x)$ 在固定支撑段上的严格正曲率，定理 4.2 证明了在任意固定精度 $b \ge 2$ 下，存在唯一阈值 $\tau_b \in [0, 1)$：当 $0 < x \le \tau_b$ 时，找回近期优化进度的收益足以抵消额外噪声与量化误差的代价，PTQ 误差低于 LAWA；一旦越过 $\tau_b$，残余噪声主导误差，性能严格退化。

进一步比较 $\mathcal{P}_0$ 的初始下降速率与 $\gamma_b \mathcal{Q}$ 的初始上升速率，定理 4.3 给出了决定偏好反转的临界比特数阈值：

$$b_{\mathrm{crit}} := \log_{2}\!\left(1 + \sqrt{\frac{2c_{G}\bar{\bm{\mu}}^{\top}\bm{u}}{\bm{u}^{\top}\bm{G}(\bm{\mu}_{T} - \bar{\bm{\mu}})}}\right)$$

当目标精度 $b \le b_{\mathrm{crit}}$ 时，最优解退化到 $x_b = 0$（即 $\tau_b = 0$），任何向新权重偏移的尝试都会增加误差，此时必须选择强降噪策略（小 $\lambda$ / LAWA）；而当 $b > b_{\mathrm{crit}}$ 时，$x_b > 0$ 且随 $b$ 严格递增，更高精度更能承受少量空间噪声、从而偏好更小时间滞后的核（适中 $\lambda$ / WMA）。这就从理论上完整解释了引言中 4-bit 与 2-bit 下策略排名反转的现象。

### 损失函数 / 训练策略
本文不改动预训练损失函数或优化器。实验均采用标准自回归语言建模损失与 AdamW（$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$，权重衰减 0.1，梯度裁剪 0.5），前 1% 步数线性预热至峰值学习率 $1.0\times 10^{-3}$，随后 89% 保持恒定；最后 10% 阶段对比两条路线：一是继续保持峰值学习率（Stable LR），并在末期每隔 500 步保存最后 $M=10$ 个检查点用于权重平均；二是余弦衰减至 0 或峰值学习率的 1%（LR decay 基线）。

## 实验关键数据

### 主实验
作者在 FineWeb-Edu 上从头预训练 OPT-125M（2B tokens）、OPT-350M（4B tokens）和 OPT-1.3B（20B tokens），在 C4 校准集（128 条长度 512 序列，group size=128）上应用 GPTQ 与 AWQ 进行 4-bit（W4）、3-bit（W3）、2-bit（W2）量化，并在 RefinedWeb 验证集上评测困惑度（PPL，越低越好）。论文正文与附录以折线图/柱状图展示主对比（图 3–5、图 10–15），其中 OPT-125M 在 FineWeb-Edu 上的高精度验证 PPL 与 Hessian 迹（图 14–15）给出了精确数值，OPT-1.3B 量化对比（图 5）与跨规模趋势总结如下：

| 模型 / 设置 | 指标 | LNWA（本文） | Stable LR | LR Decay（1% / 0） | 核心观察 |
|---|---|---|---|---|---|
| OPT-125M（FP，FineWeb-Edu） | 验证 PPL ↓ | **31.79**（$\lambda=0.008$） | 35.58 | 31.31 / 31.38 | 接近 LR Decay 精度，显著优于 Stable LR |
| OPT-125M（FP，曲率） | Hessian 迹 ↓ | **1,385** | 1,605 | 1,835 / 1,859 | 局部曲率最低，远平坦于 LR Decay |
| OPT-1.3B（GPTQ W4/W3/W2） | 平均 PPL ↓ | **最优（低于两种 Decay）** | 劣于 LNWA | 较高（W2 退化明显） | 2-bit 下 LNWA 相对 LR Decay 优势最大（见原文图 5） |
| OPT-1.3B（AWQ W4/W3/W2） | 平均 PPL ↓ | **最优（低于两种 Decay）** | 劣于 LNWA | 较高（W2 退化明显） | 与 GPTQ 结论一致，跨量化方法稳健（见原文图 5） |

### 消融实验
本文的「消融与机理验证」主要围绕 LNWA 系数 $\lambda$ 扫描（覆盖 LAWA、WMA 及 $\lambda \in [0, 1]$）以及核心理论假设的实证检验展开：

| 验证维度 | 配置 / 范围 | 关键结果 | 说明 |
|---|---|---|---|
| 经典核统一对比（表 1） | LAWA / WMA / EMA / Stable | LAWA ($\lambda=0$)、Stable ($\lambda=\infty$) 为端点；WMA 精确对应 $\lambda_{\mathrm{WMA}} = \frac{6}{M(M^2-1)}$ | $M=10$ 时 WMA 等价 $\lambda \approx 0.006061$，落在 LNWA 帕累托前沿内部 |
| 噪声容忍→退化（图 3, 10, 11） | $\lambda \in [0, 1]$，OPT-125M/350M/1.3B | 小 $\lambda$ 时 $\Delta\mathrm{NLL} \le 0$，大 $\lambda$ 时显著上升超过 LAWA | 在 GPTQ 与 AWQ、W4/W3/W2/FP 下均复现定理 4.2 预测的 U 型/单调转折 |
| 精度反转相关性（图 4, 12, 13） | LAWA、WMA、LNWA ($\lambda \in \{0.002, 0.004, 0.006, 0.008\}$) | W4 下 PPL 与 $\lambda$ 呈负相关（$r < 0$）；W2 下呈正相关（$r > 0$） | 三个模型规模、GPTQ 与 AWQ 全部出现符号反转，印证定理 4.3 |
| 理论假设检验（附录 B.1，MNIST 16 分支） | 间隔 $h=500$ 步；650 维参数空间 | 噪声跨步相关性降至 0.101–0.117（大 batch 可至 0.015）；前 10 主方向仅解释 3.98%–6.24% 方差 | 支撑稀疏检查点弱相关、噪声高维分散及进度增量正对齐（36/36 对为正）假设 |

### 关键发现
- **固定精度下确实存在有限容忍区间**：在 125M、350M、1.3B 三个规模及 GPTQ/AWQ 两种方法下，轻微增大 $\lambda$ 往往能使 NLL 持平或低于 LAWA（找回最新优化进度），但一旦超过容忍阈值，残余空间噪声会导致 NLL 快速恶化。
- **最优平均核随量化比特数发生系统性反转**：在所有模型规模上，W4（以及全精度 FP）均呈现 PPL 随 $\lambda$ 增大而下降（偏好小滞后），而 W2 呈现 PPL 随 $\lambda$ 增大而上升（偏好强降噪）。这说明 W2 与 W4 不应共用同一权重平均核。
- **权重平均同时兼顾精度与平坦度**：在 OPT-125M 上，LNWA（$\lambda=0.008$）的验证 PPL（31.79）几乎追平余弦衰减（31.31/31.38），但 Hessian 迹从 1,835–1,859 大幅降至 1,385，甚至低于 Stable LR（1,605），从曲率层面解释了其量化鲁棒性来源。

## 亮点与洞察
- **滞后-噪声双坐标抽象极为干净**：将看似启发式的权重平均核（LAWA/WMA/EMA）映射到 $(m(\bm{w}), R(\bm{w}))$ 平面，不仅瞬间看清了各种核的优劣关系，还自然导出闭式单参数帕累托前沿 LNWA，免去了在多种核函数之间盲目试错。
- **理论精准解释反直觉的「精度反转」现象**：最让人眼前一亮的洞察是，量化误差项 $\gamma_b \mathcal{Q}(\bm{w})$ 的权重按 $(2^b-1)^{-2}$ 缩放——4-bit 与 2-bit 的系数相差约 25 倍，导致低比特下空间噪声的惩罚压倒了时间滞后的收益，从而直接给出临界比特数 $b_{\mathrm{crit}}$。
- **对下游多精度部署的直接迁移价值**：由于权重平均只作用于 Stable LR 末期保存的少量检查点（如 $M=10$），同一套预训练检查点可以在不重新训练的情况下，按目标部署精度分别合成最优平均权重——面向 2-bit 部署用 $\lambda \approx 0$，面向 4-bit/FP 部署用更大的 $\lambda$。

## 局限与展望
- **量化与噪声理论模型的理想化假设**：作者在附录 B.2 中坦承，理论分析采用了带随机抖动舍入（randomized dither rounding）、全局缩放因子（非 group-wise）以及两阶段补偿的简化 GPTQ 模型，并假设空间噪声各向同性且无时间相关，与真实分组量化管线存在一定差距。
- **缺少针对 $b_{\mathrm{crit}}$ 和最优 $\lambda$ 的免调参估计方法**：定理 4.3 给出的 $b_{\mathrm{crit}}$ 依赖于不可直接观测的潜均值 $\bm{\mu}_T$、进度方向 $\bm{u}$ 及二阶矩阵 $\bm{G}$，实践中仍需在小范围网格上做验证集选取，尚未给出在线自动估计 $\lambda^\star$ 的轻量算法。
- **实验规模与评测维度有限**：实验仅在 OPT 系列（125M–1.3B）上以困惑度（PPL）评测，尚未覆盖更大规模的现代架构（如 Llama/Qwen 7B+、MoE）以及下游零样本推理任务，也未涵盖 4-bit 激活量化（W4A4）或旋转类 PTQ（如 QuaRot、SpinQuant）。
- **改进方向**：结合单次运行的梯度/检查点差分构造 $b_{\mathrm{crit}}$ 与最优 $\lambda$ 的可计算代理指标；将理论扩展到分组量化、非对称激活量化及 WSD（Warmup-Stable-Decay）混合调度场景。

## 相关工作与启发
- **vs Catalan-Tatjer et al. (2026) / LAWA (Sanyal et al., 2023)**：前者首次系统展示 Stable LR 配合 LAWA 可以在 PTQ 后匹配或超越 LR decay，但仅停留在固定均匀平均核的经验观察；本文补齐了理论机制，并证明 LAWA 只是 LNWA 在低比特下的极值特例（$\lambda=0$），在较高比特（如 W4）下并非最优。
- **vs WMA (Li et al., 2026c) / EMA (Morales-Brotons et al., 2024)**：这些工作分别提出线性或指数加权平均以减少滞后，但缺少与量化精度联动的选核准则；本文证明 WMA 是 LNWA 前沿上的精确内点、EMA 是其局部近似，并指出它们适合高于 $b_{\mathrm{crit}}$ 的场景，而在极低比特下反而劣于 LAWA。
- **vs GPTQ (Frantar et al., 2022) / AWQ (Lin et al., 2024)**：传统 PTQ 方法把预训练权重视为既定输入，只做后处理误差补偿或通道缩放；本文从预训练末期权重合成入手，与 GPTQ/AWQ 完全正交，可无缝叠加提升低比特量化表现。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 滞后-噪声帕累托分解与量化临界比特数理论框架清晰自洽，直击权重平均在 PTQ 中「排名反转」的痛点。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖 125M–1.3B 三个规模及 GPTQ/AWQ，并辅以 MNIST 多分支假设检验，但模型家族单一且缺少更大规模与下游任务评测，正文数值表格偏少。
- 写作质量: ⭐⭐⭐⭐☆ 问题引入、定理递进与图表呼应非常流畅，附录证明与假设核验组织严谨。
- 价值: ⭐⭐⭐⭐☆ 对预训练团队构建「一套检查点适配多精度量化部署」提供了直接且零额外训练开销的理论指导。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Training Dynamics Impact Post-Training Quantization Robustness](../../ICLR2026/model_compression/training_dynamics_impact_post-training_quantization_robustness.md)
- [\[AAAI 2026\] Post Training Quantization for Efficient Dataset Condensation](../../AAAI2026/model_compression/post_training_quantization_for_efficient_dataset_condensation.md)
- [\[ECCV 2024\] MetaAug: Meta-Data Augmentation for Post-Training Quantization](../../ECCV2024/model_compression/metaaug_meta-data_augmentation_for_post-training_quantization.md)
- [\[ICCV 2025\] Scheduling Weight Transitions for Quantization-Aware Training](../../ICCV2025/model_compression/scheduling_weight_transitions_for_quantization-aware_training.md)
- [\[ICLR 2026\] Post-Training Quantization for Video Matting](../../ICLR2026/model_compression/post-training_quantization_for_video_matting.md)

</div>

<!-- RELATED:END -->
