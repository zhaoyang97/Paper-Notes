---
title: >-
  [论文解读] GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring
description: >-
  [NeurIPS 2026][时间序列][连续血糖监测 (CGM)] GlucoFM 是一个面向连续血糖监测 (CGM) 的轻量化自监督基础模型，通过保留观测掩码将不规则数据对齐至 24 小时昼夜网格，采用可学习因果高斯滤波将血糖动态解耦为状态（慢变化趋势）与事件（短程波动）双流，并基于联合嵌入预测架构（JEPA）进行掩码上下文隐空间预测与时序动力学预测，在代谢表型分类与餐后血糖响应预测上全面超越现有通用时序模型及专用 CGM 基线。
tags:
  - "NeurIPS 2026"
  - "时间序列"
  - "连续血糖监测 (CGM)"
  - "基础模型"
  - "双流架构"
  - "联合嵌入预测架构 (JEPA)"
  - "代谢表型分类"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring

**会议**: NeurIPS 2026  
**arXiv**: [2605.30865](https://arxiv.org/abs/2605.30865)  
**领域**: 时间序列  
**关键词**: 连续血糖监测 (CGM), 基础模型, 双流架构, 联合嵌入预测架构 (JEPA), 代谢表型分类  
**网页版**: [https://papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/](https://papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/)  

## 一句话总结
GlucoFM 是一个面向连续血糖监测 (CGM) 的轻量化自监督基础模型，通过保留观测掩码将不规则数据对齐至 24 小时昼夜网格，采用可学习因果高斯滤波将血糖动态解耦为状态（慢变化趋势）与事件（短程波动）双流，并基于联合嵌入预测架构（JEPA）进行掩码上下文隐空间预测与时序动力学预测，在代谢表型分类与餐后血糖响应预测上全面超越现有通用时序模型及专用 CGM 基线。

## 研究背景与动机
连续血糖监测（Continuous Glucose Monitoring, CGM）通过高密度的传感器连续测量，为捕捉人体的全天代谢生理变化提供了极其细致的窗口。从空腹基线、夜间血糖节律，到餐后血糖激增以及由生理应激、日常行为或传感器伪影引起的短期波动，CGM 蕴含着丰富的生理调控信息。然而，高质量的临床金标准标签（如口服葡萄糖耐量试验、高胰岛素正葡萄糖钳夹术等）在临床实践中往往获取成本高昂、流程极其繁琐，且存在强烈的队列特异性。这促使学术界探索自监督表示学习，期望利用无标注的海量 CGM 序列训练基础模型，提炼出可跨任务迁移的可复用生理特征。

然而，现有的通用时间序列基础模型（如 Chronos、MOMENT 等）与早期的 CGM 专用模型（如 GluFormer、CGM-LSM、CGMformer）通常将 CGM 序列直接展平为单流时序输入，或者强行进行数值插值和点级重构。这种设计面临两大内在局限：其一，未能显式建模 CGM 信号本质上的多尺度生理动态——平缓的基线代谢调控趋势（如昼夜基线节律）与由进食、运动或传感器受压产生的短期突发偏差混杂在一起，单一序列建模容易造成两类信息相互干扰；其二，真实世界中的 CGM 数据采样率多样（如 Dexcom 5 分钟与 Libre 15 分钟）且存在传感器脱落、校准间歇等结构性缺失，简单插值会破坏真实生理动态或引入虚假平滑。

针对上述矛盾，本文提出了一种符合生理节律与传感器物理特性的解耦建模思路：在网格对齐与保留观测掩码的前提下，将信号在输入阶段显式分离为慢变化趋势流和高频偏离流，并采用不依赖原始数值重建的联合嵌入预测机制进行表征学习。**核心 idea：通过保留观测掩码将非均匀 CGM 映射至 24 小时节律网格，利用可学习因果滤波将血糖解耦为状态（慢趋势）与事件（快偏差）双流，结合掩码上下文隐预测与时序动力学 JEPA 目标预训练，学出对代谢表型识别与餐后响应外推高度通用的生理表征。**

## 方法详解

### 整体框架
GlucoFM 针对 CGM 数据的生理多尺度特性与传感器采集不规则性，设计了一套包含信号网格化、因果状态-事件解耦、双流 Patch 词元化、圆形昼夜编码以及双目标 JEPA 预训练的完整架构。输入为任意采样率的非均匀原始 CGM 序列与时间戳，输出为具有丰富生理表征能力的 24 小时冻结特征嵌入。

整体流程包含三个核心阶段：首先是输入网格对齐与感知 CGM 特性的数据增强，将序列对齐到 24 小时、步长 5 分钟的 288 步规范网格上并保留二值观测掩码；其次是基于掩码自适应因果高斯滤波的慢趋势（状态流）与高频残差（事件流）解耦，配合小时级（12 步）Patch 划分与昼夜相位正余弦编码；最后是在特征空间内同时执行掩码上下文隐空间预测（MCR）与步进式时序动力学演化预测（TD），通过 EMA 目标分支引导模型学习平滑且具有时间外推能力的隐表征。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["非均匀原始 CGM 读数 + 时间戳"] --> B["时间轴规范化网格对齐<br/>对齐至 24h/288 步网格并保留物理观测掩码 M"]
    B --> C["CGM 感知数据增强<br/>基线漂移扰动 + 随机降采样与结构性缺失模拟"]
    C --> D["因果高斯滤波状态-事件解耦<br/>可学习带宽因果滤波分解为状态流与事件流"]
    D --> E["双流 Patch 词元化与昼夜相位编码<br/>每小时 12 步 Patch 级统计特征与正余弦循环时间编码"]
    E --> F["双目标 JEPA 隐预测预训练<br/>掩码上下文表征学习 (MCR) + 跨 Patch 时序动力学建模 (TD)"]
    F --> G["下游多任务冻结特征输出<br/>代谢表型线性分类探针 / 餐后血糖响应 (PPGR) 多层回归"]
```

### 关键设计

**1. 时间轴规范化网格对齐与 CGM 感知数据增强：消除插值伪影并模拟传感退化**

针对 CGM 传感器采样密度异构（5 分钟与 15 分钟混杂）及频繁出现的数据断流问题，传统方案往往使用线性或样条插值填充空缺，这极易引入非真实的伪动态。GlucoFM 采用固定的 24 小时时序网格，设置时间步长 $\Delta t = 5$ 分钟，全天共 $L=288$ 个离散网格点。根据序列的首个绝对时间戳 $t_1$，计算绝对昼夜起始索引 $s = \lfloor (60 \cdot \text{hour}(t_1) + \text{minute}(t_1)) / \Delta t \rfloor$。在此基础上构建对齐血糖序列 $\hat{X} \in \mathbb{R}^L$ 及物理观测二值掩码 $M \in \{0, 1\}^L$（仅在实际存在物理读数的格点上 $M_j = 1$）。缺失格点仅做张量维度的工程占位，掩码 $M$ 贯穿整个网络计算，杜绝虚假插值捷径。

在此基础上，模型在预训练时引入两类针对 CGM 物理机制的数据增强：第一类是**数值扰动**，通过注入低频正弦模拟传感器基线零点漂移，或注入短期负向凹陷模拟睡眠传感器受压导致的假性低血糖伪影（compression artifacts）；第二类是**结构稀疏化**，将 5 分钟采样随机抽稀为 15 分钟等效采样，并随机抹除局部连续块以模拟传感器脱落与断连。

**2. 可学习因果滤波的状态-事件双流解耦：显式分离代谢基线与瞬态生理扰动**

血糖浓度的波动由两种不同物理尺度的生理机制共同主导：慢变的内源性胰岛素-胰高血糖素调控基线（状态，State），以及由进食、突发运动、压力或传感器突刺引起的短程剧烈偏离（事件，Event）。GlucoFM 设计了一种掩码自适应的因果高斯平滑滤波器 $\text{Filter}(\hat{X}, M)$。滤波核的标准差带宽 $\sigma$ 设为可学习参数，初始化为 $\sigma = 6.0$，并在训练中严格限制于 $[2.0, 12.0]$ 网格步长范围内（对应 10 至 60 分钟的时延平滑窗）。因果性保证计算当前时刻趋势时仅依赖当前及历史观测，杜绝未来信息穿越；同时高斯加权仅归一化于有效掩码点上，避免边界畸变。

解耦得到的低频状态信号与高频事件残差定义为：
$$\hat{X}_{\mathrm{state}} = \mathrm{Filter}(\hat{X}, M), \qquad \hat{X}_{\mathrm{event}} = (\hat{X} - \hat{X}_{\mathrm{state}}) \odot M$$
随后将 288 步全天序列划分为 $P=24$ 个互不重叠的时序 Patch（每个 Patch 覆盖 12 步，即 1 小时）。状态流提取平滑趋势及其掩码感知统计量；事件流提取高频残差及其变动速率（Rate of Change）特征。两路特征通过轻量投影融合为单 Patch 统一词元，并拼接基于绝对时间索引 $i$ 的二维圆形昼夜相位编码：
$$\tau(i) = \left[\sin\left(\frac{2\pi i}{L}\right), \cos\left(\frac{2\pi i}{L}\right)\right]$$
从而赋予表征明确的昼夜节律认知。

**3. 双目标联合嵌入预测架构（JEPA）：避免表面重建失真并约束时序演化**

传统自监督时序模型偏爱自回归预测数值或自编码重建，但在噪声大、伪影多的 CGM 中，强制重构具体数值容易让网络过拟合传感器高频噪声。GlucoFM 全面采用联合嵌入预测架构（JEPA），由 Online 编码器和 EMA 目标编码器协同完成两个自监督任务。

第一个目标是**掩码上下文表征学习（Masked Contextual Representation Learning, MCR）**：以 50%~60% 的高比例随机遮蔽 Patch 词元，由在线分支输入掩码标记并经 3 层 Transformer 编码，EMA 分支处理完整未掩码序列提供稳态潜在特征目标 $Z_i^{\mathrm{tgt}}$，预测头映射在线隐向量后计算加权 Smooth L1 损失：
$$\mathcal{L}_{\mathrm{MCR}} = \frac{\sum_{i=1}^P w_i m_i^{\mathrm{mask}} \mathrm{SmoothL1}\left(Z_i^{\mathrm{pred}}, Z_i^{\mathrm{tgt}}\right)}{\sum_{i=1}^P w_i m_i^{\mathrm{mask}} + \epsilon}$$
其中 $w_i$ 为对应 Patch 内实际有效物理观测点的比例权重。

第二个目标是**时序动力学建模（Temporal Dynamics Modeling, TD）**：促使模型掌握血糖在时间轴上的演化规律。给定 Patch $i$ 的状态与事件隐变量 $(S_i, E_i)$，两个轻量转移头 $g_S$ 与 $g_E$ 结合时序位置与昼夜编码 $\tau_i$ 进行残差预测：
$$\hat{S}_{i+1} = S_i + g_S([S_i, E_i, \tau_i]), \qquad \hat{E}_{i+1} = E_i + g_E([E_i, S_i, \tau_i])$$
目标取自 EMA 编码器在做全局自注意力之前的单步隐表征 $(S_{i+1}^{\mathrm{tgt}}, E_{i+1}^{\mathrm{tgt}})$，防止跨步信息泄漏：
$$\mathcal{L}_{\mathrm{TD}} = \frac{1}{2}\left( \frac{\sum_{i=1}^{P-1} q_i \mathrm{SmoothL1}(\hat{S}_{i+1}, S_{i+1}^{\mathrm{tgt}})}{\sum_{i=1}^{P-1} q_i + \epsilon} + \frac{\sum_{i=1}^{P-1} q_i \mathrm{SmoothL1}(\hat{E}_{i+1}, E_{i+1}^{\mathrm{tgt}})}{\sum_{i=1}^{P-1} q_i + \epsilon} \right)$$
其中 $q_i$ 考虑相邻 Patch 的连续观测支撑度。总损失为两者等权相加 $\mathcal{L} = \mathcal{L}_{\mathrm{MCR}} + \mathcal{L}_{\mathrm{TD}}$。

### 损失函数 / 训练策略
GlucoFM 上线编码器和 EMA 目标编码器均为轻量化的 3 层 Transformer，隐藏层维度为 128，4 个自注意力头，FFN 维度为 256；隐空间预测器为轻量 1 层 Transformer。模型在预训练期间在线分支仅有 0.72M 可训练参数（总计 1.18M 参数含 EMA）。模型在单张 NVIDIA H100 GPU 上采用 AdamW 优化器进行 120 个 epoch 的预训练，批大小为 128，主学习率为 $10^{-4}$，权重衰减为 $10^{-2}$，滤波带宽 $\sigma$ 学习率单独设为 $10^{-3}$。目标网络 EMA 动量参数 $m$ 采用余弦退火策略从 0.997 逐渐增至 1.0。预训练完成后舍弃 EMA 目标分支与预测头，仅导出 0.72M 的在线特征提取器作为冻结骨干。

## 实验关键数据

### 主实验
预训练基于 5 个无标注数据集共 477 名受试者的 109,066 小时 CGM 记录。下游评测采用受试者严格互斥（Subject-Disjoint）的 5 折交叉验证（10 次重复），覆盖 CGMacros、ShanghaiT2DM、Stanford 和 Hall 四大队列共 7 种代谢表型任务。下表汇总了冻结编码器下的线性探针（Linear Probing）主实验对比（展示任务平均指标，基准包括通用时间序列大模型及专用 CGM 基线）。

| 模型类别 | 模型 | 参数量 | PR-AUC (均值) | ROC-AUC (均值) | Macro-F1 (均值) |
|---|---|---|---|---|---|
| 通用时序模型 | Chronos-2 (small) | 28M | 50.1 | 59.2 | 55.1 |
| 通用时序模型 | Chronos-2 (base) | 120M | 50.4 | 58.9 | 55.1 |
| 通用时序模型 | MOMENT (small) | 40M | 51.4 | 59.9 | 55.9 |
| 通用时序模型 | MOMENT (large) | 385M | 50.8 | 59.7 | 55.2 |
| 通用时序模型 | Mantis | 8M | 55.5 | 63.9 | 58.4 |
| 通用时序模型 | MantisV2 | 4.2M | 56.9 | 64.7 | 58.5 |
| 外部预训练专用模型 | CGMformer | 0.85M | 54.1 | 62.1 | 57.5 |
| 同源预训练专用模型 | GluFormer (tiny) | 0.65M | 53.0 | 61.9 | 56.7 |
| 同源预训练专用模型 | GluFormer (base) | 135M | 52.3 | 60.0 | 56.2 |
| 同源预训练专用模型 | CGM-JEPA | 0.52M | 54.7 | 62.4 | 57.3 |
| 同源预训练专用模型 | X-CGM-JEPA | 0.52M | 54.6 | 62.1 | 56.9 |
| 本文方法 | **GlucoFM** | **0.72M** | **58.8** (+4.1) | **66.7** (+4.3) | **59.9** (+2.6) |

在餐后血糖响应（PPGR）前向预测任务上（基于 CGMacros 严格餐前 24 小时 CGM 冻结表征，预测餐后 2 小时血糖轨迹及峰值），GlucoFM 在融合餐前 1 小时瞬时 CGM、餐食宏量营养素、空腹血糖及 BMI 等全维度临床上下文时，平均绝对误差（MAE）显著优于所有对比基线：

| 评估终点（MAE ↓） | GluFormer (tiny) | CGMformer | CGM-JEPA | **GlucoFM (本文)** | 相对降幅 |
|---|---|---|---|---|---|
| 轨迹误差 (Trajectory, mg/dL) | 24.23 | 24.15 | 22.90 | **21.88** | 4.5% |
| 增量曲线下面积 (Pos. iAUC, mg/dL·h) | 32.56 | 32.17 | 30.24 | **28.50** | 5.8% |
| 达峰上升高度 (Peak Rise, mg/dL) | 28.10 | 27.93 | 25.97 | **25.40** | 2.2% |
| 达峰时间 (Peak Time, min) | 31.81 | 32.06 | 31.38 | **30.31** | 3.4% |

### 消融实验
在相同的预训练和下游线性探针评测协议下，对双流解耦架构有效性及单流表征内容进行探测消融分析：

| 编码器变体 | PR-AUC (%) | ROC-AUC (%) | Macro-F1 (%) | 说明 |
|---|---|---|---|---|
| 原始序列输入 (Raw Input) | 55.3 | 63.7 | 58.3 | 无解耦，单流输入 |
| 仅状态流 (State Only) | 55.6 | 63.7 | 57.9 | 仅输入因果低频平滑趋势 |
| 仅事件流 (Event Only) | 51.8 | 60.1 | 55.6 | 仅输入高频短期残差波动 |
| **完整双流模型 (Dual Stream)** | **58.8** | **66.7** | **59.9** | **状态-事件解耦融合 (本文完整设计)** |

针对融合前（Pre-fusion）状态词元与事件词元的生理信息探测（$R^2$ 回归拟合度）：
- **小时平均血糖水平**：状态词元拟合优度达 $R^2 = 0.962$，显著高于事件词元的 $0.401$（差异达 $0.561$）；
- **5 分钟绝对瞬时变动幅度**：事件词元拟合优度达 $R^2 = 0.888$，反超状态词元的 $0.832$（差异达 $0.056$）。

### 关键发现
- **双流各司其职，互补增益显著**：探测分析严格证明，因果高斯滤波成功将低频基线与高频瞬变解耦——状态流精准锚定绝对血糖高低，事件流专精短程剧烈突变；强行融合单流编码会导致特征混杂，使得下游 PR-AUC 掉点 3.5% 以上。
- **动态演化损失至关重要**：当剥离时序动力学目标（即令 $\lambda_{\mathrm{TD}}=0$）时，模型任务平均性能显著下滑；实验表明将 $\lambda_{\mathrm{TD}}$ 设在 $0.6 \sim 1.0$ 区间可获得最优的稳态表征与动态演化约束平衡。
- **拒绝硬插值与密集重建**：相比传统 baseline 依赖全局线性插值填补缺失的做法，保留物理掩码使 GlucoFM 性能明显领先；使用插值反而破坏了传感器真实的缺失模式分布。
- **少样本与跨数据集鲁棒性极高**：在跨数据集直接迁移（如 Stanford $\rightarrow$ Hall）与极低标注比例（每类仅 1~2 个受试者）设定下，GlucoFM 的泛化优势最为突出，且支持通过多天表征简单均值/最值池化稳定提升下游诊断准度。

## 亮点与洞察
- **贴合生理与传感器特性的双流解耦**：不同于常规时序模型盲目增加参数量或直接搬用图像 Transformer，GlucoFM 将可学习因果滤波嵌入底层，使模型自适应分离慢调控节律与快事件干扰，结构紧凑且物理语义清晰。
- **纯隐空间 JEPA 规避数值重建的伪影陷阱**：CGM 信号充满传感器漂移与偶发压迫噪声，强制恢复具体数值极易引导模型过度关注无生理意义的高频噪声；转入 EMA 引导的隐空间做上下文与动力学预测，兼顾了表征抽象度与时间因果约束。
- **可复用的微型基座（0.72M 参数）**：仅需单张消费级或通用服务器 GPU 训练数小时，即可在 7 大临床代谢表型上击败 120M~385M 的庞大通用时序模型，为穿戴式设备与边缘端健康生理监测提供了极具实用价值的范式。

## 局限与展望
- **预训练数据规模与传感器多样性受限**：目前预训练语料规模（477 名受试者）仍显受限，尤其缺少更大规模的真实 15 分钟传感器（如雅培瞬感 Libre）真实序列，导致其在特定设备数据集上的优势略有收窄。
- **单日切片限制了长周期因果建模**：当前模型骨干针对独立的 24 小时窗口进行特征提取，跨多天的长期代谢表征仍依赖简单的后处理池化（如 mean/max pooling），未来需探索原生支持跨周、跨月纵向轨迹的长程序列架构。
- **缺乏自由生活状态下的复杂上下文联动**：餐后血糖响应预测目前依赖结构化记录（如已标注的餐食营养成分与准确进食时间点），在自由生活真实场景下，进食时间不确定、运动与压力事件难以精准对齐，仍需结合多模态穿戴感知进一步拓展。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] GlucoFM-Bench: Benchmarking Time-Series Foundation Models for Blood Glucose Forecasting](https://papernotes.org/NeurIPS2026/time_series/glucofm_bench_benchmarking_time_series_foundation_models_for_blood_glucose_forec/)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[AAAI 2026\] DeepBooTS: Dual-Stream Residual Boosting for Drift-Resilient Time-Series Forecasting](../../AAAI2026/time_series/deepboots_dual-stream_residual_boosting_for_drift-resilient_time-series_forecast.md)
- [\[NeurIPS 2026\] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling.md)
- [\[NeurIPS 2026\] dynamic dual-feedback conformal inference for time series forecasting](https://papernotes.org/NeurIPS2026/time_series/dynamic_dual_feedback_conformal_inference_for_time_series_forecasting/)

</div>

<!-- RELATED:END -->
