---
title: >-
  [论文解读] CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting
description: >-
  [ICLR 2027][时间序列][长周期时间序列预测] 针对离散时间多变量预测模型在融合异构外生变量时依赖严格时间对齐且易在长周期下发生误差累积的问题，本文提出 CTIA-ODE，在 RK4 常微分方程积分轨迹中嵌入非对称连续时间跨变量注意力（CTIA）以动态查询静态外生上下文，并辅以线性残差增强（LRA）和抗离群点混合损失（ORHL）稳定连续潜动态，在 8 个基准数据集的 80 项指标中取得 44 项第一，且可在 4GB 显存下以 6.8 ms/样本的延迟推理。
tags:
  - "ICLR 2027"
  - "时间序列"
  - "长周期时间序列预测"
  - "连续时间注意力"
  - "神经常微分方程"
  - "外生变量融合"
  - "鲁棒混合损失"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting

**会议**: ICLR 2027  
**arXiv**: [2610.19831](https://arxiv.org/abs/2610.19831)  
**OpenReview**: [https://openreview.net/forum?id=qhxK4rCa5z](https://openreview.net/forum?id=qhxK4rCa5z)  
**代码**: [https://anonymous.4open.science/r/CTIA-ODE-15A6/](https://anonymous.4open.science/r/CTIA-ODE-15A6/)  
**领域**: 时间序列  
**关键词**: 长周期时间序列预测, 连续时间注意力, 神经常微分方程, 外生变量融合, 鲁棒混合损失  
**网页版**: [https://papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/](https://papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/)  

## 一句话总结
针对离散时间多变量预测模型在融合异构外生变量时依赖严格时间对齐且易在长周期下发生误差累积的问题，本文提出 CTIA-ODE，在 RK4 常微分方程积分轨迹中嵌入非对称连续时间跨变量注意力（CTIA）以动态查询静态外生上下文，并辅以线性残差增强（LRA）和抗离群点混合损失（ORHL）稳定连续潜动态，在 8 个基准数据集的 80 项指标中取得 44 项第一，且可在 4GB 显存下以 6.8 ms/样本的延迟推理。

## 研究背景与动机
在电网负荷、气象演变和金融汇率等现实复杂系统中，核心内生变量的剧烈波动往往由外部冲击驱动，忽略外生变量会直接限制预测上限。近年来主流深度学习方法以 RNN 和 Transformer 为代表（如 Autoformer、PatchTST、iTransformer、Crossformer），但它们在联合建模多变量相关性时往往参数过多，在样本有限、噪声显著的真实数据上容易过拟合，进而把高频动态特征过度平滑。更进一步，内生变量与外生变量具有不同的物理含义和采样特性，早期方法将二者一视同仁地做对称交互，既带来冗余计算，也容易引发反向因果干扰和负迁移。近期虽然出现了 TimeXer、CrossLinear 等非对称融合方法，但它们仍然建立在离散时间架构之上。

这种局限背后的核心矛盾在于：现实中的外生传感数据普遍存在缺失帧、相位延迟和频率失配，而离散时间架构却强迫异构变量按时间步或按 patch 严格对齐；一旦发生错位，对称或离散注意力计算出的相关性矩阵就会直接失真。与此同时，如果直接把传统 Neural ODE 引入多变量长周期预测，单个连续求解器又要同时拟合宏观趋势漂移与局部高频交互，在重尾离群点产生的巨大 MSE 梯度冲击下极易出现向量场振荡和长程表示坍塌。

本文的切入角度是将外生变量从逐时间步对齐的序列降维为时间不变的静态上下文场，让内生变量的隐藏状态作为连续演化的主体，在 ODE 积分过程中按需动态查询外部约束，同时把宏观趋势拟合与重尾梯度约束从连续动力学主干中解耦出来。**核心 idea：提出嵌入在 ODE 求解器内部的非对称连续时间跨变量注意力（CTIA），令连续演化的内生轨迹沿积分路径动态查询一次性预计算的静态外生键值场，并结合线性残差增强（LRA）与抗离群点混合损失（ORHL）的双重稳定策略，实现无需显式时间对齐、抗异常值且低显存的长周期多变量预测。**

## 方法详解

### 整体框架
给定长度为 $L$ 的 $M$ 维历史观测序列与已知未来时间特征，CTIA-ODE 的目标是同时预测未来 $T$ 步的全部 $M$ 维变量。模型采用“非对称连续动力学主路 + 线性残差增强旁路”的双路架构：输入序列先经 RevIN 归一化，随后并行送入连续主路（变量编码、初始非对称融合、基于 CTIA 的 RK4 连续积分、双循环稳定精炼与非线性预测头）以及 LRA 旁路（趋势-季节线性波动投影与未来时间先验注入），两条通路的输出按可学习标量权重加权叠加并经 RevIN 反归一化得到最终预测，全网络由 ORHL 端到端优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["历史序列 + 未来时间特征<br/>经 RevIN 归一化"] --> ENC["变量编码与主辅拆分<br/>生成内生状态与静态外生上下文"]
    IN --> LRA1["线性残差增强<br/>趋势-季节分解与线性波动投影"]
    ENC --> CTIA["连续时间跨变量注意力与 RK4 积分<br/>内生轨迹动态查询静态外生场"]
    CTIA --> SR["双循环稳定精炼<br/>权重共享 2 步跨变量自注意力"]
    SR --> HEAD["非线性预测头"]
    SR --> LRA2["未来时间先验注入<br/>精炼隐状态与未来时间特征双线性融合"]
    HEAD --> OUT["加权叠加 + RevIN 反归一化<br/>由抗离群点混合损失端到端优化"]
    LRA1 --> OUT
    LRA2 --> OUT
```

### 关键设计

**1. 连续时间跨变量注意力与 RK4 积分：免对齐的动态外生信息注入**

离散注意力要求内生和外生序列在时间步或 patch 维度上严格对应，一旦外生传感器出现缺失或相位漂移，跨变量注意力权重就会失效。为此，CTIA-ODE 先将归一化后的序列编码到紧凑隐空间（$D=128$），指定一个主变量作为参考索引，将其余 $M-1$ 个变量聚合为共享外生上下文；在进入 ODE 求解器之前，仅需一次线性投影即可把外生表示映射为时间不变的静态键 $K_{exo}$ 与值 $V_{exo}$（在积分步数上为 $O(1)$ 预计算开销），并经初始非对称融合构造初始状态 $H(0)$。

在积分区间 $t \in [0, 1]$ 内，全部 $M$ 条变量轨迹对应的隐藏状态 $H(t)$ 作为移动代理持续演化：在任意瞬间 $t$，状态生成动态查询 $Q(t) = H(t)W_Q$ 并对静态外生场计算缩放点积交叉注意力，得到瞬时外生驱动项 $\mathcal{C}(t)$，叠加到基础向量场 $f_\phi(H(t))$ 上共同驱动演化：

$$\frac{dH(t)}{dt} = f_\phi(H(t)) + \alpha \cdot \text{Softmax}\left(\frac{Q(t)K_{exo}^\top}{\sqrt{d_k}}\right)V_{exo}$$

其中 $f_\phi$ 为多层感知机，$\alpha$ 为可学习缩放系数（初始化为 $0.1$）。由于内生轨迹是在连续时间中按需读取全局静态外生场而非逐点对齐，传感器缺测或时间滞后只表现为向量场上的局部微扰而非硬对齐崩溃；同时，作者对 $f_\phi$ 的最后一层投影采用零初始化，使训练初期自主演化项从零起步、由受控的跨变量驱动项主导，避免随机初始化引发的早期求解器刚性与发散。积分采用固定 5 步的 4 阶 Runge-Kutta（RK4）方法。

**2. 双循环稳定精炼：轻量过滤积分噪声而不引发过平滑**

经过 RK4 数值积分得到的终端隐状态 $H(1)$ 不可避免地带有离散化与积分累积噪声，但若在后端堆叠深层跨变量 Transformer，又会像传统方法那样带来显存暴涨和变量表示过平滑。因此，本文设计了权重共享的双循环稳定精炼模块（Stable Refinement / Looped Stable Block），以 $H(1)$ 为初值，沿变量维度迭代执行“多头自注意力 + 残差层归一化 + GELU 前馈网络”，并将迭代次数严格固定为 $K=2$。

复用同一套参数跑两步相当于对终端潜流形做一次轻量的“二次复核”：第一步补足积分后的非线性跨变量交互，第二步抑制局部数值扰动。实验表明交互深度呈 U 型曲线，$K=1$ 时融合不足，$K \ge 3$ 则因过度平滑导致不同变量特征模糊，固定 $K=2$ 既守住了精度最优点，又将空间复杂度压在 $O(2M^2 D)$ 以内，避免高维数据集（如 862 维的 Traffic）爆显存。

**3. 线性残差增强与未来时间先验注入：锚定宏观趋势防长程坍塌**

单一 Neural ODE 在长达 720 步的预测区间内容易顾此失彼——既要拟合缓慢的全局趋势漂移，又要刻画局部非线性波动，最终导致长周期表示坍塌。线性残差增强（LRA）模块从架构层面把宏观规律剥离出来，由两条并行子机制组成：其一是波动投影（Fluctuation Projection），用移动平均把归一化历史序列拆成趋势项与季节项，分别通过线性层从回看窗口 $L$ 映射到预测步长 $T$ 后相加，提供稳健的宏观基线；其二是未来时间先验注入（Temporal Prior Injection），将已知未来时间特征编码后与双循环稳定精炼输出的终态隐流形做双线性交互，抽取节假日、日周期等显式时间效应。

两条旁路输出与连续主路的 MLP 非线性预测按可学习标量权重（$\beta_n, \beta_t, \beta_l$）加权相加。这样一来，连续 ODE 主路无需耗费容量去死记线性趋势，可以专心建模高阶局部动态和外生冲击响应，大幅降低了向量场幅值与长程误差增长率。

**4. 抗离群点混合损失（ORHL）：截断重尾梯度保护伴随反向传播**

真实物理传感器与金融数据常含重尾异常值，标准 MSE 损失的梯度随残差无界线性增长，在 Neural ODE 的伴随状态（adjoint state）反向积分中会把极大初值梯度灌回整个连续向量场，导致训练不稳定；而纯 MAE 虽对离群点鲁棒，却在零点附近缺乏二阶平滑曲率、收敛缓慢。为此，本文提出分段式的抗离群点混合损失 ORHL，对每个预测残差 $e_i = \hat{y}_i - y_i$ 施加如下惩罚：

$$\mathcal{L}_{\text{ORHL}}(e) = \frac{1}{N}\sum_{i=1}^{N} \begin{cases} \frac{1}{2}e_i^2 + \lambda |e_i|, & \text{if } |e_i| \le \delta \\ (\delta + \lambda)|e_i| - \frac{1}{2}\delta^2, & \text{otherwise} \end{cases}$$

在局部收敛区（$|e_i| \le \delta$），该目标兼具二次曲率的平滑收敛性与 $\ell_1$ 正则的残差稀疏性（类似 Elastic-Net）；一旦残差超过阈值 $\delta$，损失切换为线性增长，梯度幅值被严格钳制在常数 $\delta + \lambda$ 以内（默认 $\delta=1.0, \lambda=5.0$，最大梯度范数为 $6.0$）。这一硬上界有效阻止了极端传感器尖峰向 ODE 伴随方程注入爆炸梯度。

### 损失函数 / 训练策略
全模型采用单一 ORHL 目标端到端训练，默认 $\delta=1.0$、$\lambda=5.0$，隐藏维度统一设为紧凑的 $D=128$，Dropout 为 $0.05$。优化器采用 AdamW（权重衰减 $10^{-4}$，默认初始学习率 $5\times 10^{-4}$，Traffic 为 $10^{-4}$，Exchange 为 $10^{-3}$），配合 ReduceLROnPlateau（衰减因子 $0.5$，patience 为 3）与早停（patience 为 12）。ODE 求解器采用 `torchdiffeq` 的 RK4，积分步数固定为 5 步，全部实验可在单张 4GB 显存 GPU 上完成。

## 实验关键数据

### 主实验
在 8 个多变量基准数据集（回看窗口 $L=96$，预测步长 $T \in \{96, 192, 336, 720\}$，共 80 项评估指标）上与 9 个代表性基线对比，CTIA-ODE 在 44/80 项指标上排名第一（平均指标 11 项第一），显著领先次优的 TimeXer（15/80）与 PatchTST（12/80）。下表汇总各数据集 4 个预测步长的平均 MSE / MAE：

| 数据集 | 指标 | 本文 (CTIA-ODE) | TimeXer | iTransformer | PatchTST | WaveTS-B | S-Mamba |
|--------|------|-----------------|---------|--------------|----------|----------|---------|
| Electricity | MSE / MAE | **0.172 / 0.264** | 0.178 / 0.278 | 0.178 / 0.270 | 0.216 / 0.304 | 0.176 / 0.268 | 0.183 / 0.284 |
| Exchange | MSE / MAE | **0.348 / 0.402** | 0.359 / 0.411 | 0.459 / 0.463 | 0.367 / 0.404 | 0.415 / 0.431 | 0.372 / 0.413 |
| Traffic | MSE / MAE | 0.441 / **0.268** | 0.474 / 0.293 | **0.428** / 0.282 | 0.481 / 0.304 | 0.448 / 0.283 | 0.459 / 0.288 |
| Weather | MSE / MAE | **0.245 / 0.267** | 0.249 / 0.280 | 0.258 / 0.279 | 0.259 / 0.281 | 0.254 / 0.284 | 0.253 / 0.277 |
| ETTh1 | MSE / MAE | 0.469 / 0.450 | **0.445 / 0.444** | 0.454 / 0.447 | 0.469 / 0.454 | 0.476 / 0.458 | 0.455 / 0.450 |
| ETTh2 | MSE / MAE | 0.383 / **0.402** | **0.375** / 0.404 | 0.383 / 0.407 | 0.387 / 0.407 | 0.390 / 0.410 | 0.381 / 0.405 |
| ETTm1 | MSE / MAE | 0.396 / **0.390** | 0.390 / 0.405 | 0.407 / 0.410 | **0.387** / 0.400 | 0.403 / 0.397 | 0.398 / 0.405 |
| ETTm2 | MSE / MAE | **0.279 / 0.319** | 0.282 / 0.331 | 0.288 / 0.332 | 0.281 / 0.326 | 0.287 / 0.327 | 0.288 / 0.332 |

### 消融实验
在 Electricity、ETTm1、Traffic、Weather 上对架构旁路、跨变量注意力和损失函数进行系统消融（下表展示长周期 $T=720$ 下的 MSE / MAE，最能体现各组件对长程稳定性的影响）：

| 配置 | Electricity ($T=720$) | ETTm1 ($T=720$) | Traffic ($T=720$) | Weather ($T=720$) | 说明 |
|------|------------------------|-----------------|-------------------|-------------------|------|
| CTIA-ODE (完整模型) | **0.205 / 0.296** | **0.472 / 0.434** | **0.474 / 0.285** | **0.351 / 0.342** | 各项最优 |
| w/o Linear (Pure ODE) | 0.238 / 0.318 | 0.548 / 0.485 | 0.535 / 0.315 | 0.395 / 0.380 | 去掉 LRA 后长程坍塌最严重，ETTm1 MSE 激增约 16% |
| w/o ODE (Pure Linear) | 0.215 / 0.302 | 0.488 / 0.448 | 0.492 / 0.300 | 0.368 / 0.355 | 无法刻画高频非线性动态，全线退化 |
| w/o CTIA (Pure CI) | 0.212 / 0.301 | 0.486 / 0.445 | 0.505 / 0.304 | 0.370 / 0.362 | 通道独立在异构多变量集（Traffic/Weather）掉点明显 |
| w/o ORHL (Pure MSE) | 0.211 / 0.308 | 0.491 / 0.456 | 0.488 / 0.296 | 0.364 / 0.358 | 重尾离群点扭曲连续向量场，MAE 恶化显著 |
| w/o ORHL (Pure MAE) | 0.215 / 0.299 | 0.495 / 0.440 | 0.491 / 0.288 | 0.369 / 0.350 | 局部收敛变慢，MSE 明显高于完整模型 |

此外，在附录的外生扰动鲁棒性实验（ETTm2，$T=96$）中，对外生变量随机遮蔽 30%（Mask-30%）或整体后移 2 步（Shift+2）时，iTransformer 的 MSE 分别飙升 +15.1% 和 +23.0%，TimeXer 分别上升 +11.0% 和 +15.1%，而 CTIA-ODE 仅小幅上升 +3.0% 和 +4.2%。

### 关键发现
- **LRA 是防止长程坍塌的第一功臣**：对比 $T=96$ 与 $T=720$ 的消融结果，去掉 LRA 在短周期影响较小（ETTm1 仅从 0.326 增至 0.332），但在 $T=720$ 时 MSE 从 0.472 暴涨至 0.548（+16.1%），说明连续 ODE 主干必须配合宏观趋势锚点才能在长视野下保持向量场平滑。
- **外生缺测与相位错位下的强鲁棒性**：把外生变量编码为静态全局场后，模型不再受逐点时间对齐制约，在 Shift+2 错位测试中性能退化不足 TimeXer 的三分之一、不足 iTransformer 的五分之一。
- **超参数与求解器敏感性**：稳定精炼步数 $K$ 在 Weather 上呈 U 型曲线，$K=2$ 最优，增至 $K=5$ 时 MSE 从 0.154 恶化至 0.161（过平滑）；ODE 求解器中 4 阶 RK4 稳定优于 2 阶 Midpoint 与 1 阶 Euler（Weather $T=720$ MSE：0.351 vs 0.358 vs 0.366）；扩大回看窗口 $L$ 从 96 至 720 时，Autoformer 出现 OOM、DLinear 迅速饱和，而 CTIA-ODE 在 Weather 和 ETTh1 上保持单调误差下降。
- **精度-效率帕累托前沿**：凭借 $D=128$ 紧凑隐维与时间线性复杂度 $O(MLD)$，CTIA-ODE 在 Electricity ($T=720$) 上实现 6.8 ms/样本的推理延迟并在 4GB 显存内稳定运行。

## 亮点与洞察
- **“静态外生场 + 连续动态查询”的非对称解耦**：把外生键值 $K_{exo}, V_{exo}$ 在积分前一次性算好，既把 ODE 内部跨变量交互的额外编码成本降为 $O(1)$，又天然绕开了多源传感器的时间错位和缺失对齐难题。
- **面向连续动力学系统的双重稳态机制**：不是孤立地提一个新模块，而是从“架构端剥离宏观趋势（LRA + 零初始化软启动）”和“优化端截断伴随初值梯度（ORHL）”两个正交维度共同治愈 Neural ODE 在长周期时序上的数值刚性与表示坍塌。
- **可迁移的设计范式**：将静态上下文场与零初始化软启动引入 Neural ODE 积分器的做法，可直接迁移到多模态传感融合、神经状态空间模型（SSM）与物理信息时序建模中，用于在低显存预算下融合异步外部控制信号或先验条件。

## 局限与展望
- **规则采样输入假设（作者承认）**：虽然内部演化在连续时间进行，但前端编码器仍依赖固定步长的规则历史窗口，尚未直接支持医疗 EHR 等原生不规则采样序列；未来可结合 ODE-RNN 或 Neural CDE 编码器扩展。
- **单数据集从头训练与固定步长求解器（作者承认）**：当前模型需逐数据集从头训练，不具备 Chronos/MOIRAI 类时序基础模型的零样本泛化能力；同时固定 5 步 RK4 在高频金融 tick 等强混沌系统上可能精度受限，需探索自适应步长求解器与动态 ORHL 阈值的协同稳定机制。
- **主变量索引选择与高维空间瓶颈（观察到的局限）**：方法将 $M-1$ 个变量聚合为共享外生上下文并指定单一主变量索引，在所有变量地位对称的多变量基准（如 Traffic 的 862 个路段传感器）上，按默认末通道划分主辅略显启发式；此外，稳定精炼块仍包含 $O(KM^2 D)$ 的变量维自注意力，当变量数升至数千级时将成为新的计算瓶颈。另外论文在 ETTh1 上整体弱于 TimeXer，说明在强周期低维数据集上连续积分的优势不如高维或强异构场景明显。

## 相关工作与启发
- **vs TimeXer (NeurIPS 2024)**：TimeXer 同样强调内生与外生变量的非对称融合，通过全局内生 token 与外生变量 token 在离散 Transformer 层内交互；本文将其推进到连续时间域，用 ODE 积分轨迹动态查询静态外生场，从而在面对外生缺失与相位错位时显著更稳健，且隐维仅需 128（TimeXer 为 512）。但在低维小时级数据 ETTh1 上，TimeXer 的 patch 级离散注意力仍略占优势。
- **vs iTransformer (ICLR 2024)**：iTransformer 将整条序列编码为变量 token 并在变量维做对称自注意力，在 Traffic 的 MSE 上仍保持领先；但对称交互在异构数据上容易负迁移，且强依赖时间对齐，外生错位 2 步时误差激增 23%，而 CTIA-ODE 通过非对称静态外生场将退化控制在 4.2%。
- **vs Neural ODE / Augmented Neural ODE**：传统 Neural ODE 在多变量长周期预测中常因同时承担全局趋势和局部交互而发生向量场振荡与表示坍塌；CTIA-ODE 通过 LRA 宏观锚定、基础向量场零初始化以及 ORHL 梯度钳制，系统性解决了连续动力学模型在长程时序预测中难以稳定训练的工程痛点。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将非对称外生注意力自然嵌入 ODE 积分路径并配套 LRA+ORHL 双稳态设计，切入点清晰且机制自洽。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 8 大主流基准、9 类跨范式基线，并补充了外生缺失/错位扰动、求解器、回看窗口与梯度有界性理论分析；部分附录消融表格（如 Table 7 数值尺度与主表存在轻微差异，⚠️ 以原文为准）可进一步核对。
- 写作质量: ⭐⭐⭐⭐ 结构流畅，动机、架构、复杂度分析与伪代码交代清楚，图文对应明确。
- 价值: ⭐⭐⭐⭐ 4GB 显存即可运行且对外生错位高度鲁棒，对资源受限和传感器不同步的真实工业预测场景具有较高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] TimePro: Efficient Multivariate Long-term Time Series Forecasting with Variable- and Time-Aware Hyper-state](../../ICML2025/time_series/timepro_efficient_multivariate_long-term_time_series_forecasting_with_variable-_.md)
- [\[AAAI 2026\] CometNet: Contextual Motif-guided Long-term Time Series Forecasting](../../AAAI2026/time_series/cometnet_contextual_motif-guided_long-term_time_series_forecasting.md)
- [\[ICLR 2027\] Learning Continuous Patient Trajectories from Electronic Health Records](learning_continuous_patient_trajectories_from_electronic_health_records.md)
- [\[ICLR 2027\] Deep Time-series Forecasting Needs Kernelized Moment Balancing](deep_time-series_forecasting_needs_kernelized_moment_balancing.md)
- [\[ICLR 2027\] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)

</div>

<!-- RELATED:END -->
