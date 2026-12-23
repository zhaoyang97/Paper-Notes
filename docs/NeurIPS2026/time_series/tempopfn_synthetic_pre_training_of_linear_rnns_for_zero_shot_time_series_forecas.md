---
title: 'TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series
  Forecasting'
description: TempoPFN 提出基于 GatedDeltaProduct 线性循环神经网络的纯合成数据预训练零阶时间序列基础模型，引入状态编织机制实现跨层双向信息流，无需窗口截断即可实现全序列并行训练与常数时间全视界分位数预测。
keywords:
- 时间序列预测
- 线性RNN
- 纯合成数据预训练
- 状态编织
- 分位数预测
tags:
- NeurIPS 2026
- 时间序列
- 时间序列预测
- 线性RNN
- 纯合成数据预训练
- 状态编织
- 分位数预测
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting

**会议**: NeurIPS 2026  
**arXiv**: [2510.25502](https://arxiv.org/abs/2510.25502)  
**代码**: [https://github.com/automl/TempoPFN](https://github.com/automl/TempoPFN)  
**领域**: 时间序列  
**关键词**: 时间序列预测, 线性RNN, 纯合成数据预训练, 状态编织, 分位数预测  
**网页版**: [https://papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/](https://papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/)  

## 一句话总结

TempoPFN 提出首个基于 GatedDeltaProduct 线性循环神经网络的单变量时间序列基础模型，完全依赖统一了体制转换 Ornstein–Uhlenbeck SDE、因果 SCM 与音频合成的纯合成数据管线进行预训练，配合层间状态编织机制，在无需窗口切分或分块启发式策略下实现了全序列并行训练与长视界零样本预测，在 Gift-Eval 和 fev-bench 榜单上超越全部纯合成基线并比肩主流真实数据预训练大模型。

## 研究背景与动机

零样本时间序列预测（Zero-shot Time Series Forecasting）旨在利用跨领域预训练的基础模型，对未见分布的历史序列实现开箱即用的高精度预测，避免了传统统计方法和特定任务微调高昂的训练开销。当前时间序列基础模型主要依赖基于 Transformer 的自回归或 Patch 架构（如 Chronos、TimesFM、MOIRAI），但自注意力机制对超长上下文带来二次计算与显存瓶颈，且在长预测视界中容易累积自回归误差；而以 TiReX 为代表的非线性循环网络（sLSTM）虽然具备隐状态追踪能力，却受限于串行递归更新，被迫采用长达 32 步的时序窗口预压缩策略，这不仅损伤了局部高频信息分辨率，也限制了全序列维度的计算并行扩展。

与此同时，时间序列基础模型的训练数据范式面临严峻的复现性与数据泄露隐患。在真实公开数据集上预训练的模型往往难以彻底隔离下游评测基准，且受限于数据隐私与版权限制；虽然近来探索纯合成数据预训练的先验数据拟合网络（PFN）理念（如 ForecastPFN、CauKer、Mamba4Cast、TabPFN-TS）展现出完全避免数据泄露的潜力，但现有纯合成模型在具有挑战性的综合评测基准 Gift-Eval 上性能长期落后，抑或如 TabPFN-TS 将时序问题转化为表格回归却闭源其合成生成流程。这一困境的核心矛盾在于：现有合成数据生成器大多仅能覆盖光滑趋势与平稳周期，严重缺乏金融波动、体制突变、非对称周期等复杂动力学特征；同时对角状态空间模型（Diagonal SSM）缺乏有效的坐标混合与几何旋转追踪机制，导致隐状态随时间指数衰减坍缩。

为了打破“非线性循环网络难并行”与“纯合成数据泛化弱”的双重瓶颈，本文将通用贝叶斯推断框架 PFN 与具备矩阵级非对角转移的线性循环神经网络相融合。**核心 idea：以 GatedDeltaProduct 线性循环算子构建全序列并行且无窗口截断的时序主干，引入层间隐状态编织（State-Weaving）打通跨视界双向信息流动，并构建融合体制转换 OU 随机微分方程（SDE）、因果 DAG、音频合成与全阶段数据增强的纯合成先验分布，实现兼具高吞吐与严谨零样本泛化能力的时间序列基础模型。**

## 方法详解

### 整体框架

TempoPFN 将零样本时间序列预测建模为在合成动力学先验诱导下的贝叶斯后验预测分布逼近，全流程由统一输入表征、GatedDeltaProduct 编码器主干、状态编织双向通信机制与并行分位数预测头四大核心模块构成。

输入端打破传统模型的 Patch 截断机制，将观测历史步（时间戳特征与实测数值线性投影相加）与未来待预测步（仅包含时间戳特征线性投影）拼接为一条长度为 $T+H$ 的连续 Token 序列，使得未来时刻之间能够自发相互通信。模型主干堆叠 10 层 GatedDeltaProduct 编码层，每层融合短时卷积、基于广义 Householder 变换的矩阵隐状态线性递推、预归一化以及门控 MLP；在此基础上，浅层的最终时间步隐藏状态被显式传递并累加至下一层的初始隐藏状态，形成跨深度的状态编织。最终，模型从末层对应未来视界的隐向量中经线性头单次前向输出 9 个预设分位数（0.1 至 0.9），完全省去了自回归迭代展开。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["单变量时间序列与预测视界<br/>历史观测 (y, t) 与未来时间特征 t"] --> B["统一时间步表征<br/>逐点保留原始分辨率 + NaN 可学习嵌入"]
    B --> C["GatedDeltaProduct 主干层<br/>短卷积局部平滑 + Householder 正交状态追踪"]
    C --> D["状态编织机制 (State-Weaving)<br/>层末隐藏状态直通下层初始状态"]
    D --> E["多元分位数投影预测头<br/>单次前向输出多阶概率分位数 [0.1, ..., 0.9]"]
```

### 关键设计

**1. GatedDeltaProduct 线性状态追踪算子：突破对角 SSM 记忆衰减并实现全序列并行**

传统对角线性状态空间模型（如 Mamba、GLA、mLSTM）虽然具备快速并行扫描特性，但其状态转移矩阵受限于对角形式，各个隐藏维度间相互独立、无法跨坐标交互，隐状态在长序列下不可避免地随指数衰减而收敛至零，从而丧失了对时序基础趋势和均值水平的长期追踪能力。TempoPFN 采用 GatedDeltaProduct 架构，通过参数化为 $n_h$ 个广义 Householder 反射矩阵之积的形式构建非对角稠密状态转移矩阵：

$$\boldsymbol{H}_i = \boldsymbol{A}(\boldsymbol{x}_i)\boldsymbol{H}_{i-1} + \boldsymbol{B}(\boldsymbol{x}_i), \quad \boldsymbol{A}(\boldsymbol{x}_i) = g_i \prod_{j=1}^{n_h} \left( \boldsymbol{I} - \beta_{i,j}\boldsymbol{k}_{i,j}\boldsymbol{k}_{i,j}^\top \right)$$

其中 $g_i \in [0, 1]$ 为标量遗忘门，$\boldsymbol{k}_{i,j}$ 为归一化的 Key 向量，$\beta_{i,j}$ 为预测步长。该构造通过施加近正交几何变换引入负特征值，从数学上保证了状态变换在长时间跨度下范数不衰减，精准追踪时序基线偏移与周期相位。由于单步转移是 $n_h$ 个秩一更新的连乘，其矩阵向量运算复杂度严格保持在 $\mathcal{O}(d n_h)$，可以通过关联前缀扫描（Associative Prefix Scan）实现整序列的高效块状（Chunk-wise）并行化计算。递推计算完成后，主干特征与经过 SiLU 激活的门控分支逐元素相乘，既保留了线性循环的并行优势，又注入了非线性选择记忆能力。

**2. 跨层状态编织机制（State-Weaving）：零计算开销打通全时段非因果双向信息流**

在标准的单向前向循环神经网络中，处理全序列时通常使用严格因果掩码，导致未来待预测时刻的隐藏状态仅仅依赖历史和自身之前的预测步，无法反向感知未来视界的全局趋势，形成严重的信息单向瓶颈；而全双向循环或全局自注意力又会成倍增加计算复杂度与显存开销。TempoPFN 针对全视界预测任务无需因果屏蔽的特性，提出了状态编织机制。

在多层堆叠结构中，每一层第 $i$ 层的最终隐藏状态 $\boldsymbol{H}_T^i$ 在序列末尾充分整合了整个历史与未来序列的全局动态，算法将该终态直接累加到下一层（第 $i+1$ 层）的可学习初始隐藏状态 $\boldsymbol{H}_0^{i+1}$ 中：

$$\boldsymbol{H}_0^{i+1} \leftarrow \boldsymbol{H}_0^{i+1} + \boldsymbol{H}_T^i$$

由此，第 $i+1$ 层的线性递推过程从初始步即可直接继承浅层对全局时序（包括未来时间特征和历史演化）的压缩语义。信息不仅在时间维度上沿循环链传递，更沿着模型深度维度在首尾之间编织回环，以零额外参数量和零额外时间开销实现了等效的双向上下文感知，有效消除了预测阶段由于自回归单向性产生的边界震荡。

**3. 多动力学纯合成先验生成管线：以体制转换 SDE 与音频合成覆盖现实时序流形**

为了使 PFN 能够逼近真实世界时间序列的复杂后验分布，本文提出了涵盖平滑性、随机粗糙度、时间非对称性与不连续性四大维度的 10 类合成数据生成体系。管线不仅囊括了改进版 CauKer（基于随机 DAG 和非线性因果激活）、复合核高斯过程（KernelSynth 及多核 GP）与经典趋势周期发生器（ForecastPFN），更重点设计了一系列捕捉真实时序极端特性的新型生成器：
- **体制转换 Ornstein–Uhlenbeck SDE 生成器**：通过连续随机微分方程 $d y_t = \theta(t, r_t)(\mu(t, r_t) - y_t)dt + \sigma(t, r_t) dW_t$ 建模具有均值回归与聚集性波动的动态，均值回归速度 $\theta$、时变均值 $\mu$ 与波动率 $\sigma$ 由二元马尔可夫体制 $r_t \in \{0, 1\}$ 驱动突变，并叠加分形分数布朗运动以注入长记忆依赖；
- **音频启发合成器（Audio-Inspired Generators）**：基于数字信号处理库 Pyo，构建多层节奏事件（模拟脉冲网络流量）、布朗随机游走突发震荡（模拟金融市场流动性冲击）以及对数间隔带通滤波器组（模拟多尺度分形自相似模式）；
- **锯齿波与非平稳阶跃生成器**：Sawtooth 明确打破时序对称性，模拟缓慢耗尽与骤然恢复的物理不对称性；Step Function 与 Spike 引入非平滑断点与极端异常脉冲。

**4. 级联数据增强体系：多阶段 TS-Mixup 与随机卷积滤波构建鲁棒抗扰空间**

在底层生成器产出基准序列后，管线实施全自动离线数据增强级联。首先以 80% 概率进行随机尺度归一化，并在早阶段以 50% 概率执行基于狄利克雷分布权重的 TS-Mixup 凸组合；核心增强步骤以加权概率在六大变换类别中随机抽取 2–5 种进行串联，包括不变性（时序反转、符号翻转）、结构非平稳性（分段仿射形变、指数衰减冲击脉冲）、日历特征注入（周末下陷、月末峰值）、信号算子（高斯平滑、Sobel/Laplace 高阶有限差分算子及随机一维卷积滤波）、量化采样伪影（Sobol 准随机非均匀量化）以及分位数截断（Censoring）。训练期间配合动态长度重采样与随机 NaN 丢失注入，极大拓宽了模型的空间表征域与抗噪泛化下界。

### 损失函数 / 训练策略

TempoPFN 的训练目标是直接最小化全预测视界上的多级分位数回归损失（Quantile Regression Loss / Pinball Loss）。对于预测视界中每个时刻 $t \in \{1, \dots, h\}$，模型输出集合 $\mathcal{Q} = \{0.1, 0.2, \dots, 0.9\}$ 中的 9 个目标分位数预测值 $\hat{y}_t^{(q)}$，总损失函数定义为所有预测步和所有分位数的平均损失：

$$\mathcal{L} = \frac{1}{|\mathcal{Q}| h} \sum_{t=1}^{h} \sum_{q \in \mathcal{Q}} \max\left( q (y_t - \hat{y}_t^{(q)}), (1 - q)(\hat{y}_t^{(q)} - y_t) \right)$$

在训练策略上，模型使用包含 1000 万条合成时间序列的庞大语料，序列最大长度为 2048。采用 AdamW 优化器（$\beta_1=0.9, \beta_2=0.98$，权重衰减 0.01，梯度截断 100.0），单卡批大小为 40，梯度累积步数为 5（等效批大小 200）。学习率采用余弦退火策略（Cosine Annealing），最大学习率设为 $7.5 \times 10^{-3}$，Warmup 步数占比 0.3%，最小学习率比例 0.01，总训练步数达到 300 万次迭代（3M iterations）。训练期间动态采样上下文长度（加权偏向 1536 与 2048 的长上下文），并在输入中以 50% 概率启用尺度增强和模拟真实 Gift-Eval 统计分布的 NaN 掩码注入，全程在 8–16 块 NVIDIA A100/H100 GPU 上采用 bfloat16 混合精度完成分布式训练。

## 实验关键数据

### 主实验

论文在标准时间序列零样本基准 Gift-Eval（23 个真实世界跨领域数据集）以及更加严格、监控数据泄露的 fev-bench（100 个标准化预测任务）上开展了广泛评估。表 1 对比了 Gift-Eval 上的综合概率预测质量（CRPS）与点预测精度（MASE），表 2 展示了 fev-bench 的排位对决结果。

**表 1：Gift-Eval 零样本预测主结果对比（以 500k/3M 迭代及多模型排名为基准，CRPS 与 MASE 越低越好）**

| 模型 | 预训练数据源 | 模型类型 | Gift-Eval CRPS | Gift-Eval MASE | 零样本属性 |
|---|---|---|---|---|---|
| **TempoPFN (3M)** | **纯合成数据 (Pure Synthetic)** | **线性 RNN (40M)** | **0.533** | **0.788** | **✓ (无泄露)** |
| TabPFN-TS | 纯合成数据 (闭源) | Transformer (11M) | 0.544 | 0.771 | ✓ (无泄露) |
| TiReX | 真实数据 + 合成 | xLSTM (35M) | 0.530 | 0.760 | ✓ (部分子集) |
| TimesFM 2.0 | 真实数据 (Google) | Transformer (500M) | 0.550 | 0.758 | ✓ |
| Chronos Bolt Base | 真实数据 (AWS) | Transformer (205M) | 0.574 | 0.808 | ✓ |
| YingLong 50m | 真实数据 | Transformer (50M) | 0.567 | 0.822 | ✓ |
| Mamba4Cast | 纯合成数据 | SSM (Mamba) | 0.710 | 1.050 | ✓ |
| Seasonal Naive | 无需预训练 | 统计基线 | 1.000 | 1.000 | ✗ |

**表 2：fev-bench 标准基准榜单评估结果（按平均胜率 Win Rate 与相对误差削减 Skill Score 排名）**

| 排名 | 模型 | 平均胜率 Win Rate (%) | 技能得分 Skill Score (%) | 中位数推理延迟 (s) | 数据泄露率 (%) | 任务失败率 (%) |
|---|---|---|---|---|---|---|
| 1 | Chronos-2 | 88.0 | 35.5 | 3.57 | 0 | 0 |
| 2 | TiReX | 76.7 | 30.0 | 1.40 | 1 | 0 |
| 3 | TimesFM 2.5 | 74.9 | 30.2 | 10.89 | 10 | 0 |
| 4 | Toto 1.0 | 66.5 | 28.2 | 77.51 | 8 | 0 |
| 5 | Moirai 2.0 | 60.5 | 27.3 | 1.90 | 28 | 0 |
| **6** | **TempoPFN (Ours)** | **60.5** | **25.1** | **8.57** | **0** | **0** |
| 7 | Chronos-Bolt | 60.1 | 26.5 | 1.00 | 0 | 0 |
| 8 | TabPFN-TS | 58.2 | 27.6 | 300.57 | 0 | 2 |
| 9 | Sundial-Base | 52.4 | 24.7 | 33.99 | 1 | 0 |
| 11 | AutoARIMA | 35.6 | 11.2 | 120.16 | 0 | 10 |

### 消融实验

论文通过严格的留一法（Leave-one-out）与单发生器训练，量化了各类合成先验、数据增强以及关键架构机制的作用。

**表 3：合成数据生成器留一法消融分析（500k 迭代训练，在 Gift-Eval 上的表现）**

| 配置 / 排除的先验 | 先验来源 | 整体 CRPS | 整体 MASE | 短周期 CRPS | 中周期 CRPS | 长周期 CRPS | 说明与性能影响 |
|---|---|---|---|---|---|---|---|
| **Base Model (全先验)** | — | **0.577** | **0.842** | **0.563** | **0.566** | **0.631** | 包含所有 10 种生成器与增强 |
| - GP (高斯过程) | 适配开源 | 0.591 | 0.830 | 0.576 | 0.605 | 0.618 | 中度影响，平滑基线丧失 |
| - KernelSynth | 适配开源 | 0.611 | 0.885 | 0.589 | 0.637 | 0.648 | 中度影响，复合核特征丢失 |
| - ForecastPFN | 适配开源 | 0.617 | 0.885 | 0.588 | 0.643 | 0.674 | 经典乘性趋势周期缺失 |
| - Sawtooth (锯齿波) | 本文创新 | 0.628 | 0.900 | 0.597 | 0.661 | 0.684 | 非对称时间动力学缺失 |
| - Step (阶跃函数) | 本文创新 | 0.640 | 0.927 | 0.605 | 0.686 | 0.689 | 严重恶化突变点建模 |
| - CauKer (因果DAG) | 适配开源 | 0.656 | 0.928 | 0.605 | 0.728 | 0.729 | 复杂非高斯交互缺失 |
| **- SDE (OU 过程)** | **本文创新** | **0.729** | **1.031** | **0.684** | **0.799** | **0.789** | **最大负面冲击：CRPS 暴涨 26.3%** |
| w/o 数据增强管线 | — | 0.610 | 0.875 | 0.582 | 0.617 | 0.643 | CRPS 相对恶化 5.4%，MASE 恶化 3.8% |
| w/o 状态编织 (3M) | — | 0.537 | 0.790 | 0.532 | 0.533 | 0.553 | 相比完整模型 (0.533/0.788) 显著掉点 |

### 关键发现

- **SDE 是合成时序最核心的“动力学底座”**：在生成器消融实验中，剔除基于体制转换 Ornstein–Uhlenbeck 过程的 SDE 生成器会导致模型整体 CRPS 恶化高达 26.3%（0.578 跃升至 0.729），在中长预测周期上崩溃尤为剧烈。这证明引入状态依赖的异方差扩散项与均值回归机制，是合成数据能够外推至现实物理/金融系统的决定性先验。
- **状态编织与负特征值保证了深层状态交互**：在 300 万次充分迭代下，禁用层间状态编织使得整体 CRPS 从 0.533 劣化至 0.537，表明将序列末端隐藏状态直通下一层初始状态切实打破了单向因果信息瓶颈；同时 Householder 矩阵数取 $H=4$ 或 $H=6$ 相比于 DeltaNet 等价的 $H=1$（0.573）带来大幅增益，证实了高阶正交变换在长序列状态记忆中的有效性。
- **缺失值（NaN）极端工况鲁棒性碾压基线**：在模拟测试数据丢失的实验中，当序列包含高达 90% 的 NaN 缺失值时，TiReX 因窗口压缩机制受损导致中位数 CRPS 激增超过 11%，而 TempoPFN 得益于可学习 NaN 嵌入与逐点非窗口化处理，误差仅轻微上升约 4%，表现出极高的工业现场抗噪韧性。

## 亮点与洞察

- **证明了线性循环系统无需非线性递归即可统治时序追踪**：此前学界（如 TiReX）普遍认为非线性递归对于维持长程状态记忆是必不可少的，TempoPFN 借助 GatedDeltaProduct 的正交 Householder 变换从理论与实证上证明，纯线性 RNN 配合关联扫描不仅计算完全可并行化，且能实现无衰减的时序追踪。
- **首个完全开源端到端生成管线的纯合成强基线**：彻底扭转了过去纯合成时序模型（如 Mamba4Cast、ForecastPFN）性能疲软的局面，不仅性能达到第一梯队，更打破了以往模型预训练数据闭源或受版权/泄露争议的困局，建立了完全透明可复现的研究标杆。
- **巧妙的跨层状态编织（State-Weaving）拓扑**：利用时间序列全视界预测的任务特点，将上一层末端隐状态注入下一层初态，以 $\mathcal{O}(1)$ 的附加代价在因果循环结构中获得了等价全局双向注意力的感受野，该机制易于迁移到其他循环状态空间模型中。

## 局限与展望

- **当前仅聚焦单变量时间序列建模**：论文架构和生成管线目前均基于单变量（Univariate）序列设定，尚未直接支持高维多变量（Multivariate）之间错综复杂的跨通道空间协方差交互，在跨通道联合预测场景存在局限。
- **纯合成先验尚未与真实海量弱监督数据混合退火**：虽然纯合成数据避免了数据泄露和法律风险，但合成先验在极端长尾分布上依然无法穷尽现实世界的全部奇点，探索合成数据预训练加高质量真实数据微调（Fine-tuning/Annealing）的双阶段方案有望进一步推高泛化天花板。
- **超长预测视界的多步交互仍有优化空间**：尽管拼接时间戳特征实现了未来步间隐式通信，但在视界长达数千步的极端场景下，缺乏显式未来反思与迭代校准机制可能使不确定性置信区间略显保守。

## 相关工作与启发

- **vs TiReX (xLSTM)**：TiReX 坚持使用非线性的 sLSTM/mLSTM 结构，必须依赖大小为 32 的时序窗口进行压缩降采样并在最后上投影，导致长序列预测出现高频抖动伪影，且无法实现全序列并行；TempoPFN 采用无窗口逐点线性循环，以更低的计算深度实现了更平滑的概率预测分布和更强抗缺失值能力。
- **vs TabPFN-TS**：TabPFN-TS 采用表格基础模型跨模态迁移，对时序做特征工程并对未来时间步进行孤立独立预测，容易产生不连贯的预测边界且推理极其缓慢（fev-bench 中位数耗时达 300 秒）；TempoPFN 将未来步与历史端到端级联建模，推理速度快近 35 倍且完全开源了合成数据管线。
- **vs Chronos / TimesFM / MOIRAI**：传统的基于 Transformer 的主流时序大模型自注意力带来序列二次方复杂度，且自回归采样面临误差级联；TempoPFN 实现了全序列并行训练与单次前向输出完整分位数概率分布，训练吞吐与长程推理内存均达到常数/线性优势。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ [首创基于 GatedDeltaProduct 线性循环的 PFN 时序大模型，提出状态编织机制与涵盖体制转换 SDE 的完整先验管线]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 Gift-Eval、fev-bench 和 Chronos-ZS 三大基准，包含详尽的留一法先验消融、架构深度对比与抗缺失值应力测试]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑严谨清晰，数学公式推导与实验分析详实，代码与数据管线完全开源透明]
- 价值: ⭐⭐⭐⭐⭐ [为学术界与工业界提供了无数据泄露、可完全复现且高效并发的高性能时间序列基础模型典范]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Zero-shot Forecasting by Simulation Alone](../../ICLR2026/time_series/zero-shot_forecasting_by_simulation_alone.md)
- [\[ICLR 2026\] Relational Transformer: Toward Zero-Shot Foundation Models for Relational Data](../../ICLR2026/time_series/relational_transformer_toward_zero-shot_foundation_models_for_relational_data.md)
- [\[AAAI 2026\] Revitalizing Canonical Pre-Alignment for Irregular Multivariate Time Series Forecasting](../../AAAI2026/time_series/revitalizing_canonical_pre-alignment_for_irregular_multivariate_time_series_fore.md)
- [\[ICML 2025\] VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters](../../ICML2025/time_series/visionts_visual_masked_autoencoders_are_free-lunch_zero-shot_time_series_forecas.md)
- [\[ICLR 2026\] Characteristic Root Analysis and Regularization for Linear Time Series Forecasting](../../ICLR2026/time_series/characteristic_root_analysis_and_regularization_for_linear_time_series_forecasti.md)

</div>

<!-- RELATED:END -->
