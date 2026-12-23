---
title: >-
  [论文解读] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling
description: >-
  [NeurIPS 2026][时间序列][时间序列基础模型] Falcon-X 提出将物理变量解耦并投影至统一的潜在原型空间，利用差分注意力显式建模正负语义亲和度与协同/拮抗动态，在 GIFT-Eval 与 fev-bench 基准上大幅刷新多变量零样本预测 SOTA。 时间序列预测是理解动态系统与支撑前瞻决策的核心技术…
tags:
  - "NeurIPS 2026"
  - "时间序列"
  - "时间序列基础模型"
  - "多变量时序预测"
  - "异构变量建模"
  - "差分原型注意力"
  - "零样本迁移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling

**会议**: NeurIPS 2026  
**arXiv**: [2605.27286](https://arxiv.org/abs/2605.27286)  
**OpenReview**: [https://openreview.net/forum?id=ekOExPyuZS](https://openreview.net/forum?id=ekOExPyuZS)  
**代码**: [https://github.com/ant-intl/Falcon-TST](https://github.com/ant-intl/Falcon-TST)  
**领域**: 时间序列  
**关键词**: 时间序列基础模型、多变量时序预测、异构变量建模、差分原型注意力、零样本迁移  
**网页版**: [https://papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/](https://papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/)  

## 一句话总结
Falcon-X 提出将物理变量解耦并投影至统一的潜在原型空间，利用差分注意力显式建模正负语义亲和度与协同/拮抗动态，在 GIFT-Eval 与 fev-bench 基准上大幅刷新多变量零样本预测 SOTA。

## 研究背景与动机
时间序列预测是理解动态系统与支撑前瞻决策的核心技术。近年来，时间序列基础模型（TSFM）通过跨域大规模预训练正在重塑预测范式，显著降低了针对单一数据集重复调优的开销。然而，现有主流时序大模型大多仍遵循单变量建模范式，将不同通道的序列完全割裂，仅依赖单一序列的历史观测进行自回归外推。这种通道独立性设定完全切断了现实复杂系统中普遍存在的协同演化与动态关联，严重限制了基础模型捕捉多变量交互规律的能力。

近期部分前沿工作尝试引入跨变量建模机制以突破单变量局限，例如直接展平序列进行时空联合注意力，或采用分组注意力（Group Attention）在数据子集内限制交互以降低计算复杂度。但这些方法的核心症结在于它们始终直接在原始物理变量空间内进行特征混合：一方面，不同数据集的物理通道代表着截然不同的量纲与动力学机制，在缺乏语义对齐空间的情况下，模型只能依靠参数共享隐式吸收这种高度异构性，使得通道间的注意力极易被高维噪声稀释；另一方面，标准 Transformer 的 Softmax 注意力天然受限于非负权重范围 $[0, 1]$，只能表达同向聚合效应，无法显式建模真实物理系统中普遍存在的此消彼长、反向抑制等拮抗（Antagonistic）动力学。

针对上述两大约束，本文主张将物理变量与跨变量交互空间彻底解耦，摒弃在原始变量空间硬编码混叠的做法，将异构变量投影至维度无关的紧凑共享原型空间。**核心 idea：将多变量时序投影到统一潜在原型空间，利用差分原型注意力显式捕捉协同与拮抗双向依赖，并通过动态重组路由器与门控残差将全局上下文保真映射回物理变量维度。**

## 方法详解

### 整体框架
Falcon-X 采用纯编码器（Encoder-only）主干架构，整体参数量为 5.91 亿（591M）。整个模型的数据流向清晰地分为四个连续阶段：输入预处理与词元化（Normalization & Tokenization）、时间注意力（Time Attention）、变量注意力（Variate Attention）以及分位数预测头（Forecasting Head）。

在预处理阶段，原始异构序列通过基于有效观测值的反正弦（arcsine）变换完成实例级归一化，并拼接归一化相对时间戳与观测掩码，经由残差 Patch 投影为嵌入序列。随后，时序注意力模块在各物理通道内独立提取各变量自身的时间演化特征。紧接着，核心的变量注意力模块接管计算：首先通过统一原型差分注意力（UPDA）将异构变量投影到紧凑的潜在原型空间；接着在原型空间内通过潜在实体注意力（LEA）执行跨域结构交互；随后由变量重组路由器（VRR）利用软路由机制将原型上下文精准分发并重构回原始物理变量维度，并辅以门控残差连接抑制弱相关噪声。最后，分位数预测头基于解码特征输出多档位预测分布并反归一化还原物理标度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["异构多变量输入 X<br/>维度 M × (L+T)"] --> B["预处理与残差Patch化<br/>反正弦归一化 + 时间戳 + 掩码"]
    B --> C["独立时间注意力<br/>n层Transformer提取时序演化特征"]
    C --> D["统一原型差分注意力 UPDA<br/>双向原型投影对齐至 C 维隐空间"]
    D --> E["潜在实体注意力 LEA<br/>l层全局跨变量交互与知识迁移"]
    E --> F["变量重组路由器 VRR<br/>请求-分发软路由重构物理维度"]
    F --> G["门控残差融合<br/>自适应过滤弱相关噪声"]
    G --> H["分位数预测头<br/>多档位概率预测 + 反正弦反归一化"]
```

### 关键设计

**1. 统一原型差分注意力（UPDA）：显式捕捉协同与拮抗双向依赖**
针对原始物理变量空间语义失真与维度动态变化的问题，Falcon-X 设立了一组全局可学习的潜空间原型矩阵，将异构变量的投影复杂度从二次方 $\mathcal{O}(M^2)$ 严格缩减至线性 $\mathcal{O}(M \cdot C)$（由于原型数 $C \ll M$）。更为关键的是，为突破标准 Softmax 注意力非负权重的数学局限，该模块引入差分注意力机制，分别定义正向协同原型键 $\mathbf{K}_{\text{pos}} \in \mathbb{R}^{C \times D}$ 与负向拮抗原型键 $\mathbf{K}_{\text{neg}} \in \mathbb{R}^{C \times D}$。对于各实体的时间嵌入特征，分别计算其与正负原型的亲和度矩阵并做差分聚合：

$$\mathbf{h}_{C}^{i} = \left[\text{softmax}\left(\frac{\mathbf{Q}^{i}\mathbf{K}_{\text{pos}}^{\top}}{\sqrt{D}}\right) - \lambda \cdot \text{softmax}\left(\frac{\mathbf{Q}^{i}\mathbf{K}_{\text{neg}}^{\top}}{\sqrt{D}}\right)\right]^{\top}\mathbf{V}^{i}$$

其中 $\lambda$ 为可学习缩放因子。这一差分结构使得注意力权重能够取负值，直接赋予模型表示物理反向制约（如库存消耗与订单增长、气压升降与风速突变）的能力。同时，训练中引入正交损失约束 $\mathcal{L}_{\text{orth}} = \text{Sim}(\mathbf{K}_{\text{pos}}, \mathbf{K}_{\text{neg}})$，惩罚正负原型之间的余弦相似度，迫使其捕获互补正交的动态模式。

**2. 潜在实体注意力（LEA）：维度无关的跨域结构交互**
经过原型差分投影后，来自任意实体或领域的异构多变量序列均被规范化到固定的 $C$ 维潜在语义空间中，彻底摆脱了物理通道维度的束缚。潜在实体注意力（LEA）由 $l$ 层标准多头注意力组成，将所有实体与原型构成的联合空间作为交互序列：

$$\mathbf{H}_{C}^{\prime} = \text{LayerNorm}\left(\mathbf{H}_{C} + \text{MHA}(\mathbf{H}_{C})\right)$$

由于潜在原型已经过滤了原始通道的局部噪声并提炼出通用的时间模式骨架，LEA 能够专注于全局跨变量动态的学习。这种设计天然支持零样本结构迁移，不同数据集之间的跨变量交互不再依赖脆弱的通道名称或物理含义重叠，而是直接在抽象的潜在流形上建立关联。

**3. 变量重组路由器（VRR）：基于请求-分发机制的保真逆投影**
在潜在空间完成深度交互后，全局上下文 $\mathbf{H}_{C}^{\prime}$ 必须重新映射回各实体原生的变量维度 $m_i$。Falcon-X 将这一逆过程构建为软路由检索：由原始时间特征 $\mathbf{h}_{T}^{i}$ 线性投射出携带原变量时序身份标记的路由请求向量 $\mathbf{R}_{\text{req}}^{i}$；由全局原型上下文线性映射出可寻址的原型索引 $\mathbf{P}_{\text{idx}}^{i}$ 与源语义载荷 $\mathbf{S}_{\text{ctx}}^{i}$。重组过程通过缩放点积注意力完成动态检索：

$$\mathbf{h}_{V}^{i} = \text{softmax}\left(\frac{\mathbf{R}_{\text{req}}^{i}(\mathbf{P}_{\text{idx}}^{i})^{\top}}{\sqrt{D}}\right)\mathbf{S}_{\text{ctx}}^{i}$$

为防止在通道弱相关或纯噪声多变量系统中强行注入全局上下文导致负迁移，重构后的跨变量特征 $\mathbf{H}_V$ 并不直接累加，而是经由一个以时间特征为输入的 Sigmoid 门控网络 $\mathcal{G}(\mathbf{H}_T)$ 进行调制：

$$\mathbf{\hat{H}} = \mathbf{H}_{T} + \mathcal{G}(\mathbf{H}_{T}) \odot \mathbf{H}_{V}$$

当系统各变量间缺乏实质依赖时，门控倾向于关闭，退化为鲁棒的独立单变量预测；而在强相关系统中则充分释放跨通道协同增益。

### 损失函数 / 训练策略
模型采用基于掩码重构的概率预测范式。对于重组后的特征，提取对应未来预测视界的部分，经线性投影直接输出一组预设分位数 $\mathcal{Q}$ 的预测值 $\mathbf{\hat{Y}}^{(q)}$。优化目标由分位数损失与原型正交损失共同构成：

$$\mathcal{L} = \frac{1}{|\mathcal{Q}|\cdot M\cdot T}\sum_{q\in\mathcal{Q}}\sum_{i=1}^{M}\sum_{t=1}^{T}\max\left(q(\mathbf{Y}_{i,t}-\mathbf{\hat{Y}}_{i,t}^{(q)}), (q-1)(\mathbf{Y}_{i,t}-\mathbf{\hat{Y}}_{i,t}^{(q)})\right) + \alpha \mathcal{L}_{\text{orth}}$$

预训练在 NVIDIA B200 集群上完成，采用 Megatron-LM 架构与 bf16 精度进行 100 万步迭代。输入上下文窗口长度支持至 $L=8192$，单次推理可直接预测 $T=480$ 步。训练期间辅以动态通道打乱（Channel Shuffling）策略，消除输入通道排列次序对模型造成的感官偏置。

## 实验关键数据

### 主实验
论文在通用的时序基础模型评估基准 GIFT-Eval 与真实的跨域评测基准 fev-bench 上进行了零样本预测性能测试，主要对比指标为点预测归一化绝对误差 MASE 与概率校准评分 CRPS（数值越低越优）：

| 基准评测 | 评测指标 | Falcon-X (本文) | 次优基准模型 (Prev. SOTA) | 提升幅度 |
|---|---|---|---|---|
| GIFT-Eval Overall | MASE | **0.687** | 0.693 (Timer-S1) / 0.698 (Chronos-2) | 0.9% / 1.6% |
| GIFT-Eval Overall | CRPS | **0.485** | 0.485 (Timer-S1 / Chronos-2) | 持平 / 优于其余模型 |
| GIFT-Eval (中周期) | MASE | **0.66** | 0.73 (Chronos-2) | 9.6% |
| GIFT-Eval (长周期) | MASE | **0.67** | 0.76 (Chronos-2) | 11.8% |
| fev-bench Overall | MASE | 0.689 | 0.645 (Chronos-2) | -6.8% (次优，超TiRex/Toto) |
| fev-bench Overall | CRPS | 0.513 | 0.485 (Chronos-2) | -5.8% (次优，超TiRex/Toto) |

在 GIFT-Eval 榜单上，Falcon-X 取得了综合第一的优异成绩；尤其随着预测视界延长，其中长周期 MASE 分别保持在 0.66 与 0.67，而 Chronos-2 等基线随视界递增误差迅速扩大（0.67 $\to$ 0.73 $\to$ 0.76），证明原型路由在抑制误差自回归累积上的巨大优势。

### 消融实验
论文在 GIFT-Eval 上对核心架构组件与关键训练策略进行了详尽的消融对比（以预测误差为评估准则）：

| 实验配置分类 | 实验配置 / 变体 | 核心表现与影响说明 |
|---|---|---|
| 完整模型 | Falcon-X (Full) | 取得最低预测误差基准 |
| 模块消融 | 仅保留正向原型 (Only $\mathbf{K}_{\text{pos}}$) | 性能下降最为剧烈，证实负向亲和度建模不可或缺 |
| 模块消融 | 移除门控残差 (w/o gated residual) | 性能显著劣化，无法自适应过滤弱相关序列的噪声干扰 |
| 模块消融 | 移除时间戳与掩码 (w/o timestamp & mask) | 对不规则采样与缺失值的鲁棒性显著降低 |
| 策略消融 | 移除通道随机打乱 (w/o sampling shuffle) | 预测精度下降，说明排列不变性训练促使模型关注语义而非固定序号 |
| 策略消融 | 移除动态预测长度采样 (w/o flexible horizon) | 固定长度训练削弱了对未见视界长度的泛化能力 |
| 策略消融 | 两阶段课程训练 (Two-stage training) | 弱于端到端联合训练，表明时序与跨变量在统一优化下能自然协同 |

### 关键发现
- **拮抗建模是破局关键**：在全部模块消融中，剔除负向原型矩阵 $\mathbf{K}_{\text{neg}}$ 导致的性能滑坡最为严重，直接证实了现实系统反向动态的普遍性以及非负注意力机制的表达瓶颈。
- **长周期预测稳定性出众**：在短周期任务中各基础模型差距较小，但随着预测时间跨度延伸，Falcon-X 凭借紧凑原型空间的鲁棒聚合展现出极强的平稳性，有效规避了传统自回归或密集通道交互中的误差指数爆炸。
- **多变量无损增强**：对比实验证明，开启多变量模式能够显著提升多变量数据集的精度，同时在单变量评测下不发生任何性能回退，打破了以往跨通道模型在单变量任务上往往不如通道独立模型的魔咒。

## 亮点与洞察
- **差分原型的正负语义对齐**：巧妙借助差分计算将注意力解耦为正向协同与负向拮抗两条支路，用微小的计算代价突破了 Softmax 的非负取值区间限制，为 Transformer 提供了表达负反馈的天然机制。
- **空间解耦与线性复杂度**：将输入变量维度映射至固定的 $C$ 维潜在原型空间（推荐 $C \in [6, 8]$），使跨通道计算复杂度从通道数的平方级 $\mathcal{O}(M^2)$ 骤降至 $\mathcal{O}(M \cdot C)$，从根本上解决了高维异构时序联合建模的可扩展性瓶颈。
- **门控残差自适应兜底**：通过时间特征自适应控制跨变量上下文的注入强度，使模型在面对弱相关数据集时平滑退化为单变量独立预测，保障了跨域零样本迁移下的抗噪底线。

## 局限与展望
- **依赖内生序列**：模型当前设计严格基于目标序列自身的内生多变量进行联合建模，尚未显式引入已知外部未来协变量（如未来假日标签、天气预报等外生变量）的接入接口，这在类似 fev-bench 部分依赖外生协变量的数据集上略逊于特定基线。
- **原型数量的固定性**：超参数 $C$ 目前在全局设定为静态固定值，未来可探索针对不同复杂度物理系统动态自适应调整原型容量的机制。
- **轻量化边缘适配**：当前主干基于 591M 参数与大规模集群训练，探索面向工业边缘控制设备的高效蒸馏版本具有极高的现实价值。

## 相关工作与启发
- **vs Chronos-2**: Chronos-2 通过分组注意力在局部组内混合通道，但仍局限于原始变量物理空间，容易出现注意力和语义退化；Falcon-X 将通道映射至抽象潜在空间，并具备双向差分建模能力。
- **vs Moirai 1.0**: Moirai 1.0 简单地将多变量展平为单一长序列进行全局注意力计算，计算复杂度极高且缺乏跨域异构通道的语义对齐；Falcon-X 采用两阶段解耦与软路由设计，计算量严格可控。
- **vs Timer-S1 / TiRex**: 现有基于单变量通道独立设定的 SOTA 模型无法感知跨通道动态；Falcon-X 通过时间注意力奠定时序基础，再通过潜在实体注意力补足跨通道交互，实现了单变量鲁棒性与多变量表达力的兼得。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙利用差分原型空间解耦异构变量，突破了传统非负注意力的表达瓶颈。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖百万步预训练、综合排行榜对比、长短视界拆解、详尽消融及定性案例。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，问题定义清晰，数学推导与架构图对应严谨。
- 价值: ⭐⭐⭐⭐⭐ 为多变量时间序列基础模型的跨域统一建模树立了极具启发性的通用新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] PHAT: Modeling Period Heterogeneity for Multivariate Time Series Forecasting](../../ICLR2026/time_series/phat_modeling_period_heterogeneity_for_multivariate_time_series_forecasting.md)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[ACL 2026\] A Unified Framework for Modeling Heterogeneous Financial Data via Dual-Granularity Prompting](../../ACL2026/time_series/a_unified_framework_for_modeling_heterogeneous_financial_data_via_dual-granulari.md)
- [\[ICLR 2026\] UniCA: Unified Covariate Adaptation for Time Series Foundation Model](../../ICLR2026/time_series/unica_unified_covariate_adaptation_for_time_series_foundation_model.md)
- [\[NeurIPS 2026\] GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring](glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring.md)

</div>

<!-- RELATED:END -->
