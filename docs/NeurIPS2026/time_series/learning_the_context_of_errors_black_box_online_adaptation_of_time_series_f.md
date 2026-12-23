---
title: >-
  [论文解读] Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models
description: >-
  [NeurIPS 2026][时间序列][时间序列基础模型] 针对时序基础模型（TSFM）走向商业化闭源API后无法访问模型参数与内部梯度的困境，本文提出仅依赖外部输入输出接口的黑盒在线自适应框架ORCA，通过学习以历史输入和基础预测为条件的误差上下文分布，并结合结构化偏置线性适配器、带衰减经验回放与玻尔兹曼路由机制，在5个最新SOTA基础模型与8个基准数据集上取得了稳健的残差修正效果。
tags:
  - "NeurIPS 2026"
  - "时间序列"
  - "时间序列基础模型"
  - "黑盒在线自适应"
  - "误差上下文"
  - "玻尔兹曼路由"
  - "贝叶斯更新"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models

**会议**: NeurIPS 2026  
**arXiv**: [2606.14222](https://arxiv.org/abs/2606.14222)  
**代码**: [https://github.com/Fifthky/ORCA](https://github.com/Fifthky/ORCA)  
**领域**: 时间序列  
**关键词**: 时间序列基础模型, 黑盒在线自适应, 误差上下文, 玻尔兹曼路由, 贝叶斯更新  
**网页版**: [https://papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/](https://papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/)  

## 一句话总结
针对时序基础模型（TSFM）走向商业化闭源API后无法访问模型参数与内部梯度的困境，本文提出仅依赖外部输入输出接口的黑盒在线自适应框架ORCA，通过学习以历史输入和基础预测为条件的误差上下文分布，并结合结构化偏置线性适配器、带衰减经验回放与玻尔兹曼路由机制，在5个最新SOTA基础模型与8个基准数据集上取得了稳健的残差修正效果。

## 研究背景与动机
时序预测在能源管理、交通调度和气象等实际业务中扮演着核心角色。近年来，随着大模型预训练范式从自然语言与计算机视觉拓展到时间序列领域，以Chronos、Moirai、TiRex、TimesFM和Sundial为代表的时间序列基础模型（TSFMs）迅速崛起，展现出强大的零样本跨领域预测能力。然而，现实世界流式时序数据普遍存在非平稳性与时变概念漂移，且预训练数据的通用分布与下游特定应用场景的物理动力学之间必然存在知识鸿沟，使得基础模型在持续流式部署时必须进行在线自适应。

受大语言模型商业化路径的启发，未来的时序基础模型大概率会以闭源商业云端API形式交付，用户仅拥有黑盒推理接口权限。但当前时序在线自适应方法几乎全部依赖白盒微调（如SOLID、DSOF需访问局部计算图并修改模型内部权重）或灰盒微调（如TAFAS、ADAPT-Z、$\delta$-Adapter需通过冻结的骨干网络反向传播梯度）。在纯黑盒API场景下，白盒与灰盒路径彻底失效。已有极少数黑盒探索也存在严重缺陷：并行弱模型集成方法（如ELF）受限于外挂小模型的绝对容量，在基础模型占优时提升边际微弱；而基于输出残差自回归的方法（如$\delta$-Adapter的Ada-Y变体）仅依赖基础模型输出，只关注“模型产生了什么误差”，却丢失了输入端状态，无法获知“误差在什么时机/背景下发生”。

在时序基础模型的纯黑盒在线自适应中，适配器到底应该学习什么？本文的核心洞察在于：预测误差绝非孤立的高斯白噪声，而是强条件化于基础模型的输入历史和输出预测本身。**核心 idea：将时序基础模型的在线自适应建模为条件误差分布 $P(\mathbf{E}_t \mid \mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}})$ 的期望回归问题，通过联合条件化输入上下文与基础预测，借助强归纳偏置的线性分解网络与玻尔兹曼能级路由机制，实现即插即用且带安全护栏的黑盒流式残差修正。**

## 方法详解

### 整体框架
ORCA（Online Residual Contextual Adaptation）由三个核心模块构成：输入端上下文构建模块、强结构化偏置的线性适配器（Linear Adapter）、以及基于统计力学能量状态的动态玻尔兹曼路由器（Boltzmann Router）。在连续推理时，流式历史序列 $\mathbf{X}_t \in \mathbb{R}^{D \times L}$ 馈入冻结的黑盒 TSFM 获得基础预测 $\mathbf{Y}_t^{\mathrm{base}} \in \mathbb{R}^{D \times H}$；线性适配器以拼接后的上下文 $\mathbf{C}_t = [\mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}]$ 为条件预测时序残差 $\Delta\hat{\mathbf{Y}}_t$ 生成初步适配结果 $\mathbf{Y}_t^{\mathrm{ada}}$；玻尔兹曼路由器根据近期滑动误差能量自适应分配置信度向量 $\mathbf{c}_t$，将基础预测与适配预测加权融合为最终输出 $\mathbf{Y}_t^{\mathrm{comb}}$。当真实未来观测在 $t+H$ 时刻完全可见后，构建数据快照存入带有历史指数衰减的 FIFO 经验回放池，定期触发基于预测空间贝叶斯先验的周期训练。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史观测序列 X_t"] --> B["黑盒基础模型 TSFM<br/>生成初始预测 Y_t^base"]
    A --> C["误差上下文构建<br/>拼接 C_t = [X_t, Y_t^base]"]
    B --> C
    C --> D["线性适配器<br/>滑动平均分解 + 趋势/季节/通道层"]
    D --> E["残差修正预测<br/>Y_t^ada = Y_t^base + ΔY_t"]
    B --> F["玻尔兹曼路由器<br/>追踪 EMA 误差能量并计算置信度 c_t"]
    E --> F
    F --> G["最终适配输出<br/>Y_t^comb = (1-c_t)⊙Y_t^base + c_t⊙Y_t^ada"]
    G --> H["未来真值落地评估<br/>构建快照并入库 FIFO 回放池"]
    H --> I["预测空间贝叶斯更新<br/>以指数衰减采样并对齐前序周期先验"]
    I -.->|更新适配器参数| D
```

### 关键设计

**1. 误差上下文条件化建模与数学等效性：解决“适配器该学什么”的根本问题**  
现有黑盒方法往往孤立地基于历史残差自回归，或者仅以基础模型输出为条件，割裂了产生误差的输入环境。ORCA 认为真实的预测误差 $\mathbf{E}_t = \mathbf{Y}_t^{\mathrm{GT}} - \mathbf{Y}_t^{\mathrm{base}}$ 与当前输入环境密切相关。在理论推导中，最小化 MSE 损失下的期望预测风险：
$$\mathcal{R}(f) = \mathbb{E}_{\mathbf{C}_t, \mathbf{E}_t}\left[\|\mathbf{E}_t - f(\mathbf{C}_t)\|_F^2\right] = \mathbb{E}_{\mathbf{C}_t}\left[\mathbb{E}_{\mathbf{E}_t \mid \mathbf{C}_t}\left[\|\mathbf{E}_t - f(\mathbf{C}_t)\|_F^2 \mid \mathbf{C}_t\right]\right]$$
对内层目标求偏导并置零，数学上直接证明了最优的确定性映射 $f^*(\mathbf{C}_t)$ 精确对应于条件期望：
$$f^*(\mathbf{C}_t) = \mathbb{E}[\mathbf{E}_t \mid \mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}]$$
该性质为残差回归提供了扎实的理论支点：无需构建复杂的生成式概率模型，只需将历史回看窗口 $\mathbf{X}_t$ 与基础预测 $\mathbf{Y}_t^{\mathrm{base}}$ 在时间维度拼接作为输入上下文 $\mathbf{C}_t \in \mathbb{R}^{D \times (L+H)}$，即可严谨地将残差条件分布的估计转化为确定性回归任务。

**2. 结构化偏置线性适配器：抑制流式残差高噪声下的严重过拟合**  
时序残差信号具有极高的瞬态随机噪声与低信噪比，若采用复杂的深层注意力网络极易陷入灾难性过拟合。ORCA 采用轻量化且具备强归纳偏置的分解线性结构。输入上下文 $\mathbf{C}_t$ 首先经过滑动平均分解模块（Moving Average Decomposition），将时间序列显式分离为平滑的低频趋势分量与高频周期性季节分量；随后趋势分量和季节分量分别进入专用的线性投影层进行未来残差映射；最后经过通道混合线性层（Channel Mixing）捕捉跨变量依赖关系，最终相加输出预测残差 $\Delta\hat{\mathbf{Y}}_t \in \mathbb{R}^{D \times H}$。分解核大小根据预测跨度动态调整（$H>30$ 时为 25，$H \le 30$ 时为 7），以极小的计算开销获得强大的正则化约束。

**3. 玻尔兹曼置信度路由机制：动态防止在线自适应跑输基础模型**  
在线自适应最忌讳在突发分布跳变或模型退化时产生负迁移。ORCA 引入统计物理中的玻尔兹曼分布概念，将模型平滑预测误差视为系统的“能量状态”：误差越低，系统能量越低，所对应的状态置信概率越高。路由器利用动量系数 $\alpha$ 分别维护基础模型与适配器的通道级指数移动平均误差（EMA）：
$$\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}} = \alpha \mathbf{e}_{t-1}^{\mathrm{ada}} + (1-\alpha)\hat{\boldsymbol{\varepsilon}}_{t-2}^{\mathrm{ada}}, \quad \hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{base}} = \alpha \mathbf{e}_{t-1}^{\mathrm{base}} + (1-\alpha)\hat{\boldsymbol{\varepsilon}}_{t-2}^{\mathrm{base}}$$
基于温度参数 $\tau$ 计算各通道的玻尔兹曼软路由置信度向量 $\mathbf{c}_t \in [0, 1]^D$：
$$\mathbf{c}_t = \frac{\exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}}/\tau)}{\exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{base}}/\tau) + \exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}}/\tau)}$$
最终输出由基础预测与适配预测按通道广播混合：$\mathbf{Y}_t^{\mathrm{comb}} = \mathbf{Y}_t^{\mathrm{base}} \odot (\mathbf{1}-\mathbf{c}_t) + \mathbf{Y}_t^{\mathrm{ada}} \odot \mathbf{c}_t$。该机制在理论上等价于带折扣指数权重算法（DEW），证明享有 $\mathcal{O}(\sqrt{T})$ 的亚线性悔标界（Sublinear Regret）。当适配器在新工况下失效（$\mathbf{e}_t^{\mathrm{ada}} \gg \mathbf{e}_t^{\mathrm{base}}$）时，$\mathbf{c}_t \to \mathbf{0}$ 自动无损回退到基础模型，从机制上锁死性能劣化下界。

**4. 预测空间贝叶斯更新与衰减经验回放：权衡在线塑性与历史稳定性**  
在线持续学习中传统参数空间的重正则化计算昂贵且难以应对时序非平稳漂移。ORCA 将优化直接转化为预测空间中的极大后验估计（MAP）。假定真值观测似然与历史先验模型 $\theta_{\mathrm{prior}}$ 生成的预测均服从高斯分布，负对数后验推导出的贝叶斯损失函数为：
$$\mathcal{L}(s_t, \theta) = \frac{1}{H \times D} \left( \|\mathbf{Y}_t^{\mathrm{GT}} - \mathbf{Y}_t^{\mathrm{ada}}\|_F^2 + \bar{c}_t \|\mathbf{Y}_t^{\mathrm{ada}} - \mathbf{Y}_t^{\mathrm{prior}}\|_F^2 \right)$$
其中 $\bar{c}_t = \mathrm{mean}(\mathbf{c}_t)$ 由玻尔兹曼路由置信均值动态充当精度比率代用指标，不仅数值严格有界在 $(0, 1)$ 内避免梯度爆炸，且在适配器表现优秀时自动提升历史先验锚定权重。配合容量为 3000 的 FIFO 回放池与指数衰减采样概率（优先抽取近期样本），既赋予网络极高的快速响应塑性，又通过冻结前序周期模型 $\theta_{\mathrm{prior}}$ 的软约束锁住了历史稳定性。

### 损失函数 / 训练策略
ORCA 采用步进推理与周期训练解耦的流式管线。每个时间步 $t$ 执行前向残差修正并输出；当未来真值跨度在 $t+H$ 揭晓时打包快照存入回放池；每隔 $H$ 步触发一次周期训练。在训练周期内，从回放池中按照时间越近概率越高的指数衰减律抽取批量大小为 256 的样本，采用 AdamW 优化器（学习率 $1\times 10^{-4}$，权重衰减 $1\times 10^{-5}$）固定执行 10 步梯度反向传播，对通道混合层施加 $1\times 10^{-3}$ 的 $L_1$ 稀疏正则。训练周期结束后，将当前适配器权重冻结并赋值给 $\theta_{\mathrm{prior}}$ 作为下个周期的参考先验。

## 实验关键数据

### 主实验
主实验在 8 个基准数据集和 5 个最新高水平开源基础模型（Chronos-2、Moirai 2.0、TiRex、TimesFM-2.5、Sundial）上展开，测试跨度涵盖 $H \in \{30, 96, 336\}$。下表展示了三跨度平均的归一化 MSE 误差及相对降低比例（负百分比表示性能提升）：

| 数据集 | 指标 | Chronos-2 (Base/Ref.) | Moirai-2 (Base/Ref.) | TiRex (Base/Ref.) | TimesFM-2.5 (Base/Ref.) | Sundial (Base/Ref.) | 跨模型平均提升 |
|--------|------|------------------------|----------------------|-------------------|-------------------------|---------------------|----------------|
| ETTh1  | MSE  | 0.2756 / 0.2605 (-5.5%) | 0.2653 / 0.2579 (-2.8%) | 0.2671 / 0.2579 (-3.5%) | 0.2771 / 0.2634 (-4.9%) | 0.2381 / 0.2460 (+3.3%) | -2.7% |
| ETTh2  | MSE  | 0.0373 / 0.0366 (-1.8%) | 0.0350 / 0.0355 (+1.3%) | 0.0357 / 0.0355 (-0.5%) | 0.0369 / 0.0366 (-0.9%) | 0.0358 / 0.0360 (+0.6%) | -0.3% |
| ETTm1  | MSE  | 0.2197 / 0.2038 (-7.2%) | 0.2538 / 0.2164 (-14.7%)| 0.2564 / 0.2149 (-16.2%)| 0.2229 / 0.2053 (-7.9%) | 0.2103 / 0.2014 (-4.2%) | -10.1% |
| ETTm2  | MSE  | 0.0245 / 0.0224 (-8.7%) | 0.0274 / 0.0232 (-15.3%)| 0.0263 / 0.0233 (-11.4%)| 0.0260 / 0.0231 (-10.9%)| 0.0248 / 0.0232 (-6.5%) | -10.6% |
| Exchange | MSE| 0.0031 / 0.0031 (-0.0%) | 0.0033 / 0.0034 (+2.0%) | 0.0035 / 0.0032 (-8.5%) | 0.0033 / 0.0032 (-3.1%) | 0.0042 / 0.0037 (-10.4%)| -4.0% |
| Weather| MSE  | 0.0477 / 0.0435 (-8.9%) | 0.0565 / 0.0446 (-21.2%)| 0.0542 / 0.0463 (-14.5%)| 0.0497 / 0.0441 (-11.3%)| 0.0415 / 0.0408 (-1.7%) | -11.5% |
| Electricity | MSE | 0.0571 / 0.0517 (-9.5%) | 0.0576 / 0.0522 (-9.5%) | 0.0549 / 0.0503 (-8.5%) | 0.0579 / 0.0525 (-9.4%) | 0.0484 / 0.0453 (-6.4%) | -8.7% |
| Traffic| MSE  | 0.2239 / 0.2202 (-1.7%) | 0.2246 / 0.2217 (-1.3%) | 0.2462 / 0.2367 (-3.8%) | 0.2219 / 0.2201 (-0.8%) | 0.2564 / 0.2425 (-5.4%) | -2.6% |
| **平均**| MSE | **-5.4%** | **-7.7%** | **-8.4%** | **-6.1%** | **-3.8%** | **-6.3%** |

### 消融实验
下表汇总了不同学习假设（输入上下文组合）以及模型结构组件的消融评测（在 6 个基准数据集与 5 个基础模型上取平均，覆盖 $H \in \{30, 96, 336\}$）：

| 配置 / 学习假设 | 平均相对 MSE 降低率 (%) | 说明 |
|-----------------|------------------------|------|
| **ORCA 完整模型** (输入 X + 基础预测 Y) | **+6.51%** | 最优配置，严谨验证误差上下文假说 |
| 仅以历史误差序列为输入 (Past Error Only) | -0.70% | 误差增加，证明仅靠历史残差自回归严重失效 |
| 仅以历史观测为输入 (Input X Only) | +4.90% | 无法获知模型当前预测趋势，信息不完整 |
| 仅以基础预测为输入 (Prediction Y Only) | +4.30% | 类似于 Ada-Y，缺失发生误差的历史背景 |
| 历史输入 + 基础预测 + 历史误差 (X + Y + Error) | +6.10% | 引入额外历史残差反而由于过拟合噪声导致表现微跌 |
| 移除玻尔兹曼路由 (w/o Boltzmann Router) | +5.23% | 下降 1.28 个百分点，失去动态安全回退能力 |
| 替换为硬二值路由器 (Hard Binary Router, H=96) | +3.80% | 刚性二选一切换对瞬态噪声极敏感，显著弱于软路由 |
| 移除通道混合层 (w/o Channel Mixing) | +5.95% | 缺失跨变量依赖修正能力 |
| 移除贝叶斯先验更新 (w/o Bayesian Prior Loss) | +6.02% | 缺少历史先验约束，在线抗遗忘稳定性减弱 |
| 替换为无衰减快清空缓存 (w/o Decay FIFO Buffer) | +5.80% | 缺乏指数近邻加权导致对近期漂移塑性迟钝 |

### 关键发现
- **“学习什么”比“如何微调”更为决定性**：仅学习历史误差序列会导致误差恶化（-0.70%），而结合输入和基础预测的完整误差上下文则获得了最高提升（+6.51%）。这表明残差不是自相关的平稳序列，而是基础模型表征缺陷在特定输入工况下的映射。
- **软性能护栏极为有效**：玻尔兹曼路由机制在 90% 的测试配置中实现正向优化；在极少数自适应效果不佳的孤立配置中（如 Sundial 在 ETTh1 上），最大性能劣化被牢牢约束在 3.3% 以内，而最大正向收益高达 21.2%。
- **硬件开销满足流式需求**：在单张 NVIDIA B200 GPU 上，ORCA 推理延迟仅 12~25 ms/步，每步平摊计算开销仅 34~62 ms，相较于分钟级流式时序轮转留足了吞吐余量。

## 亮点与洞察
- **将误差条件分布转化为确定性最小二乘估计**：论文推导证明了 MSE 优化目标与条件期望等价，为“黑盒输入输出拼接即误差上下文”提供了严密的数学合理性。
- **引入物理能量态解决时序自适应的安全回退**：将 EMA 误差映射为玻尔兹曼能级，实现了自适应的连续软路由与亚线性悔标界，构筑了黑盒模型在生产环境落地时不可或缺的安全兜底。
- **预测空间的轻量贝叶斯先验**：用玻尔兹曼路由置信度作为时变方差代用指标，在不碰模型内部参数的前提下，以解析形式完美调和了在线自适应的塑性-稳定性两难困境。

## 局限与展望
- **依赖基础模型的基本可用性**：ORCA 作为后置残差校正器，假定基础模型提供的基准趋势处于合理区间；若基础模型发生灾难性坍塌或严重发散，残差修正空间将被大幅压缩。
- **目前仅针对确定性点预测均值**：当前实验和推导基于 MSE 及分位数中位数点预测，未来可进一步拓展至连续概率分布、分位数区间或扩散生成式基础模型的分布参数修正。
- **局部突变平滑成本**：附录分析显示，全局贝叶斯先验对水平异常值（Level-anomaly）和剧烈跳变点存在轻微过度平滑现象，未来需设计基于事件触发的定向自适应机制。

## 相关工作与启发
- **vs ELF (ICML 2025)**: ELF 采用并行的轻量级通用时序小模型做在线集成，其能力上限受制于辅助小模型的绝对容量；而 ORCA 专注于建模基础模型自身的残差上下文，针对性解决大模型的系统性偏差。
- **vs $\delta$-Adapter Ada-Y (ICLR 2025)**: $\delta$-Adapter 灰盒版依赖梯度回传，其黑盒变体 Ada-Y 仅以基础模型预测 $Y$ 作为输入，属于纯粹的“知其错”；ORCA 同时吃进历史上下文 $X$ 与预测 $Y$，兼顾“知其错”与“知何时错”。
- **vs TAFAS / SOLID / DSOF**: 后三者依赖局部计算图微调、输入提示回传或双流师生网络反向传播，无法迁移至闭源 API；ORCA 纯粹基于外部输入输出，是真正兼容未来商业化 TSFM API 的黑盒范式。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次深入系统探讨商业化闭源 TSFM API 场景下的黑盒自适应问题，并提出误差上下文与玻尔兹曼路由机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 款最新主流 SOTA 基础模型、8 个代表性时序基准、3 种预测跨度及严谨的多随机种子与理论分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑主线极为清晰，从问题提出、数学推导到工程架构与消融实证环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为未来云端时序基础模型 API 服务的客户端低成本保真部署提供了关键技术支撑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] OATS: Online Data Augmentation for Time Series Foundation Models](https://papernotes.org/NeurIPS2026/time_series/oats_online_data_augmentation_for_time_series_foundation_models/)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[ICLR 2026\] UniCA: Unified Covariate Adaptation for Time Series Foundation Model](../../ICLR2026/time_series/unica_unified_covariate_adaptation_for_time_series_foundation_model.md)
- [\[NeurIPS 2026\] Why Do Time Series Models Need Long Context Windows?](https://papernotes.org/NeurIPS2026/time_series/why_do_time_series_models_need_long_context_windows/)
- [\[NeurIPS 2026\] STAR: boosting time series foundation models for anomaly detection through STate-aware AdapteR](star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_.md)

</div>

<!-- RELATED:END -->
