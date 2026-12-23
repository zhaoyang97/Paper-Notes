---
title: >-
  [论文解读] SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems
description: >-
  [ICLR 2027][计算生物][生成式分子动力学] 本文提出面向周期性超分子体系的可迁移生成式分子动力学框架 SupraTITO，通过分子一致的最小镜像位移目标与周期性几何感知的 Transformer 条件流匹配，在多肽自组装基准上实现对未见序列和训练外浓度的结构与动力学高保真泛化。 多肽自组装是典型的超分子集体过程：…
tags:
  - "ICLR 2027"
  - "计算生物"
  - "生成式分子动力学"
  - "隐式转移算子"
  - "超分子自组装"
  - "多肽自组装"
  - "条件流匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems

**会议**: ICLR 2027  
**arXiv**: [2610.01381](https://arxiv.org/abs/2610.01381)  
**OpenReview**: [https://openreview.net/forum?id=k8ijbuQ0VT](https://openreview.net/forum?id=k8ijbuQ0VT)  
**领域**: 计算生物  
**关键词**: 生成式分子动力学, 隐式转移算子, 超分子自组装, 多肽自组装, 条件流匹配  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/](https://papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/)  

## 一句话总结
本文提出面向周期性超分子体系的可迁移生成式分子动力学框架 SupraTITO，通过分子一致的最小镜像位移目标与周期性几何感知的 Transformer 条件流匹配，在多肽自组装基准上实现对未见序列和训练外浓度的结构与动力学高保真泛化。

## 研究背景与动机
多肽自组装是典型的超分子集体过程：氨基酸序列不仅决定单个分子的构象，还通过分子间相互作用驱动纳米纤维、纳米管、片层等宏观形貌的形成，同时浓度、溶剂和温度等环境条件也会改变组装路径与最终产物。分子动力学（MD）模拟虽然能够提供微观机制视角，但超分子组装涉及大量分子的慢速聚集与重排，即便采用 Martini 等粗粒化力场，每组序列与物化条件仍需独立开展微秒级长时间模拟，难以在庞大的序列空间与多维环境空间中系统探索。

生成式分子动力学（GenMD）试图用概率代理模型绕过逐步积分，其中隐式转移算子（ITO）学习有限时间步长（finite-lag）的条件转移密度，通过递归采样直接跨越远大于 MD 积分步长的物理时间。然而，现有动力学 GenMD 方法（如 Timewarp、EquiJump、TITO、PLaTITO）主要聚焦于单个生物分子的构象演化。一旦进入周期性多分子超分子体系，问题复杂度骤增：大量分子同时迁移与重排，分子间接触不断形成与断裂，跨周期性边界时若直接做逐位点位移预测极易撕裂共价键，且长程递归滚动（rollout）必须同时守恒分子内拓扑完整性和集体组装动力学。

面对单分子 GenMD 难以跨越到多分子周期性体系的瓶颈，本文提出将 ITO 范式推广到周期性边界条件下的多体自组装，用共享的残基与拓扑表征替代整序列标签，使模型能够将从训练集学到的分子间相互作用规律迁移至未见序列与不同盒子体积（即不同浓度）。**核心 idea：将有限时间步长的周期性多肽演化建模为「分子一致的最小镜像位移」的条件流匹配问题，由条件编码器与速度网络分别基于当前构象和流中间构象的周期性成对几何动态计算注意力偏置，在无需额外力监督或键长惩罚的情况下实现跨序列、跨浓度的长程自组装轨迹生成。**

## 方法详解

### 整体框架
SupraTITO 将超分子自组装的有限时间步长演化建模为条件概率转移 $p_\theta(\mathbf{d}_{t,\tau}\mid \mathbf{x}_t, \mathcal{S}, \mathcal{G}, \tau, \mathbf{L})$，输入当前周期盒子内的包裹坐标 $\mathbf{x}_t$、序列集合 $\mathcal{S}$、分子拓扑图 $\mathcal{G}$、物理时间步长 $\tau$ 和正交盒子边长 $\mathbf{L}$，输出经过时间 $\tau$ 后的分子一致周期性位移 $\widehat{\mathbf{d}}_{t,\tau}$，相加并重新包裹回周期盒子即可得到下一时刻构象 $\widehat{\mathbf{x}}_{t+\tau}=\operatorname{wrap}_{\mathbf{L}}(\mathbf{x}_t+\widehat{\mathbf{d}}_{t,\tau})$。整个架构由分离的条件网络（Condition Network）和速度网络（Velocity Network）组成：每次物理步长转移时，条件网络仅运行一次，将序列节点特征、物理步长与当前观测构象的最小镜像几何编码为逐位点上下文；随后速度网络在流时间 $u\in[0,1]$ 上执行 ODE 积分，并在每一步根据隐含的中间构象重新计算周期性成对距离，将高斯噪声映射为物理位移。反复调用并注入独立噪声，即可生成微秒级随机自组装轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前构象 x_t + 序列 S<br/>拓扑 G + 物理步长 τ + 盒子 L"] --> B["周期性几何与有向拓扑表征<br/>非均匀最小镜像分箱 + 有向键类别"]
    B --> C["条件编码器 f_cond<br/>仅运行一次，输出平移不变上下文 c_{t,τ}"]
    C --> D["流时间中间构象重算机制<br/>v_θ(z_u, u; c_{t,τ}) 实时更新 x_u^flow 几何"]
    D --> E["分子一致最小镜像位移目标<br/>Euler 积分得位移 d̂_{t,τ} 并 wrap 回盒子"]
    E -->|递归滚动下一物理步长| A
```

### 关键设计

**1. 分子一致的最小镜像位移目标：避免跨周期性边界时分子被撕裂**

在周期性边界条件（PBC）下，直接对每个粒子独立计算最小镜像位移会带来严重隐患：如果单个多肽的两个残基在步长 $\tau$ 内恰好跨越盒子边界的不同侧，各自取最短镜像可能导致分子被人为拉长半个盒子甚至断裂。SupraTITO 针对每条二肽（两个骨架位点 $2m-1$ 和 $2m$）先利用最小镜像约定（MIC）提取周期性键向量 $\mathbf{b}_t^{(m)}$ 与分子几何中心 $\mathbf{g}_t^{(m)}$，再把时间步长 $\tau$ 内的运动拆分为「整体分子中心的最小镜像平动」与「内部键向量的变化」两部分：

$$\Delta\mathbf{g}_{t,\tau}^{(m)}=\operatorname{MIC}_{\mathbf{L}}\left(\mathbf{g}_{t+\tau}^{(m)}-\mathbf{g}_{t}^{(m)}\right),\qquad \Delta\mathbf{b}_{t,\tau}^{(m)}=\mathbf{b}_{t+\tau}^{(m)}-\mathbf{b}_{t}^{(m)}$$

$$\mathbf{d}_{t,\tau,2m-1}=\Delta\mathbf{g}_{t,\tau}^{(m)}-\frac{1}{2}\Delta\mathbf{b}_{t,\tau}^{(m)},\qquad \mathbf{d}_{t,\tau,2m}=\Delta\mathbf{g}_{t,\tau}^{(m)}+\frac{1}{2}\Delta\mathbf{b}_{t,\tau}^{(m)}$$

这种构造让成键的两个位点严格共享同一个分子级平动分量，同时能精确还原包裹后的目标构象，并且不引入任何额外网络参数。训练中完全不需要辅助键长损失或力场监督，长程递归滚动后仍能保持分子内键长分布与参考 MD 高度一致。

**2. 周期性几何与有向拓扑表征：实现跨序列与跨浓度的共享物理归纳偏置**

为了不把模型锁死在训练集见过的序列上，SupraTITO 摒弃了整序列类别标签，而是将每个残基位点表示为氨基酸类型嵌入与分子内角色嵌入（二肽中区分 N 端与 C 端）的拼接。在成对交互层面，模型对每一对有序位点 $(i,j)$ 计算最小镜像相对向量、距离与单位方向，并将距离映射到 64 个非均匀区间（0.1–0.6 nm 采用 0.025 nm 精细步长，远距离逐步放宽至 10.5 nm），再拼接 3 类有向键标签（非键合、以及分子内键的两个方向）。

这一设计同时解决了两个泛化难题：一是组合泛化，未见过的二肽序列（乃至反向序列）被自然拆解为已学过的残基类型、端基角色和有向连接关系；二是浓度迁移，由于网络不接收显式浓度标量，盒子边长变化直接通过最小镜像距离分布和接触频次进入成对表征，使算子能响应局部微环境而非死记某个序列的固定聚集态。

**3. 条件编码器与流时间中间构象重算机制：兼顾推理效率与流路径物理一致性**

模型基于 Proteína Transformer 改造为独立的条件网络（4 层）和速度网络（6 层），整体约 300 万参数。条件网络只接收平移不变的成对几何与物理步长正弦嵌入，不输入绝对坐标，因此在单次物理转移中只需前向传播一次即可生成固定上下文 $\mathbf{c}_{t,\tau}$。成对表征在每个 Transformer 层中同时通过注意力偏置项和值向量加性消息调制位点交互，且省去了昂贵的三角注意力（triangle attention）和迭代成对更新。

速度网络则在流时间 $u\in[0,1]$ 的每一步 ODE 评估时，将当前中间位移 $\mathbf{z}_u$ 加回 $\mathbf{x}_t$ 并包裹回周期盒子，得到隐含的中间构象 $\mathbf{x}_u^{\mathrm{flow}}=\operatorname{wrap}_{\mathbf{L}}(\mathbf{x}_t+\mathbf{z}_u)$，并即时重算该中间构象的周期性成对几何，再用流时间嵌入通过自适应层归一化（AdaLN）调制该成对表征。这使得速度场在积分过程中能实时「看见」当前位移是否导致键长畸变或原子碰撞，从而在数百步递归滚动中保持稳定。

### 损失函数 / 训练策略
SupraTITO 采用带微小高斯扰动的线性路径条件流匹配（CFM）。对采样的 MD 转移对 $(\mathbf{x}_t, \mathbf{x}_{t+\tau})$，从标准正态分布采样噪声 $\mathbf{z}_0,\bm{\epsilon}$ 及流时间 $u\sim\mathcal{U}(0,1)$，构造插值位移 $\mathbf{z}_u=(1-u)\mathbf{z}_0+u\mathbf{d}_{t,\tau}+\sigma\bm{\epsilon}$（$\sigma=0.01$），最小化速度场回归均方误差：

$$\mathcal{L}_{\mathrm{SupraTITO}}=\mathbb{E}\!\left[\frac{1}{3\sum_{i}w_{i}}\sum_{i=1}^{N}w_{i}\left\|\mathbf{v}_{\theta,i}(\mathbf{z}_{u},u;\mathbf{c}_{t,\tau})-(\mathbf{d}_{t,\tau,i}-\mathbf{z}_{0,i})\right\|_{2}^{2}\right]$$

其中 $w_i$ 用于屏蔽填充位点。训练数据来自 320 条训练二肽的 $1.25\,\mu\mathrm{s}$ Martini 2.1 粗粒化 MD 轨迹（每条含 100 个多肽、200 个骨架位点，每 2.5 ps 存一帧），物理步长 $\tau$ 在 1–1000 帧（2.5 ps–2.5 ns）间均匀采样，训练对施加相同的随机周期平移增强。使用 AdamW（学习率 $10^{-4}$、无权重衰减、梯度裁剪 0.1）、全局批大小 768，在 32 张 H100 上以 bfloat16 训练 1000 个 epoch（约 1,300 GPU-hours）。推理时固定步长 $\tau=1000$ 帧（2.5 ns），每步用 100 步显式 Euler 积分，循环 500 次即可在约 2 分钟（单卡 H100）内生成 $1.25\,\mu\mathrm{s}$ 轨迹（参考 MD 在 CPU+GPU Max 1550 上需约 2 小时）。

## 实验关键数据

### 主实验
在包含全部 400 种有序二肽的基准上，按反向序列分组（确保 XY 与 YX 同属训练或测试集）划分 320 训练 / 80 测试序列。下表对比了 SupraTITO 与使用完全相同轨迹数据、相同分子与几何表征的直接系综预测基线（DEP，直接预测末期 125 ns 静态构象分布）在 80 个未见二肽序列上的结构与分布精度（括号内为 5 次独立随机生成末位有效数字的标准差）：

| 指标（末期 125 ns 均值 / 分布） | SupraTITO MAE/距离 ↓ | DEP MAE/距离 ↓ | SupraTITO Pearson $r$ ↑ | DEP Pearson $r$ ↑ |
|---|---|---|---|---|
| SASA ($\mathrm{nm}^2$) | **5.733(429)** | 15.167(125) | **0.990(1)** | 0.924(1) |
| Peptide Contacts | **7.720(606)** | 18.802(231) | **0.991(1)** | 0.921(1) |
| Largest-Cluster Fraction | **0.0343(27)** | 0.0779(10) | **0.982(1)** | 0.917(2) |
| Cluster $R_g$ (nm) | **0.0405(36)** | 0.1032(28) | **0.981(2)** | 0.897(5) |
| Nematic Order | **0.0132(11)** | 0.0311(10) | **0.989(2)** | 0.903(5) |
| Shape Anisotropy ($\kappa^2$) | **0.0231(3)** | 0.0404(6) | **0.983(2)** | 0.929(3) |
| SASA Wasserstein $W_1$ ($\mathrm{nm}^2$) | **6.03(32)** | 15.55(15) | – | – |
| SASA KS Distance | **0.340(14)** | 0.507(5) | – | – |

### 消融实验
论文通过训练序列覆盖度扫描、物理浓度迁移（固定 100 肽改变盒子体积）以及体系尺寸迁移（改变多肽数量）系统检验了模型的泛化边界与数据效率：

| 实验配置 / 迁移维度 | 关键现象与对比结果 | 说明 |
|---|---|---|
| 训练序列覆盖度（40 → 80 → 160 → 320 序列） | 6 项结构指标的归一化 MAE 随训练序列增加持续下降、Pearson $r$ 持续上升 | 即使在全部 20 种氨基酸均已覆盖后，增加残基组合多样性仍持续提升泛化；仅用 160 序列训练的 SupraTITO 已接近全量 320 序列 DEP 的表现 |
| 浓度迁移（50–150 mM，22 个固定肽数条件，6 条代表序列） | 准确复现分散型（AG/KR）、强聚集型（FF/FH）和浓度敏感型（IK/QI）的聚集度与 SASA 演化曲线 | 包括未见序列 QI 与低至 50 mM 的训练外稀释条件，证明算子真正响应周期几何变化 |
| 体系尺寸迁移（$M\in\{50, 150, 200\}$，6 个新尺寸条件） | 架构可无缝接收变长位点输入，但 FF 在 $M=50$ 过度分散、QI 在 $M=200$ 未复现部分聚集 | 仅靠架构支持变长输入不足以学会有限尺寸集体效应，需多尺寸训练数据 |
| 推理与模拟计算开销对比 | 单系统 $1.25\,\mu\mathrm{s}$ 轨迹：SupraTITO 约 2 min（1×H100），参考 MD 约 2 h；批量 80 系统单步 2.5 ns 仅 6.4 s | 相比单次 MD 加速约 60 倍，且支持大批量并行筛选 |

### 关键发现
- **有限步长动力学学习显著优于直接静态分布预测**：DEP 必须在没有任何当前状态上下文的情况下直接从序列猜测末期多体分布，而 SupraTITO 利用轨迹上大量重叠的有限步长转移对学习局部演化规律，结果在 6 项结构指标上的 MAE 仅为 DEP 的约 37%–57%，同时还能输出 DEP 缺失的时间演化、接触记忆和自相关函数。
- **误差主要集中在动力学未定型的中间态体系**：在 80 个未见序列上，完全分散（如 AT）和快速致密聚集（如 YP）的体系预测极准，较大偏差与多次 rollout 方差主要出现在反复缔合与解离的中间聚集序列（如 LQ），这与有限时长 MD 本身的亚稳态随机涨落一致。
- **动力学记忆与分子内完整性双保真**：在去除偶然接触基线后的 0–25 ns 肽对接触持续性积分（contact memory）上，SupraTITO 准确捕捉了跨序列的动力学差异（仅对极长寿命接触略有低估）；同时在 500 步递归滚动后，所有未见序列的分子内键长分布均与参考 MD 紧密重合，无断键或塌缩现象。

## 亮点与洞察
- **用分子中心平动 + 内部键向量变化重参数化周期位移**：将多原子分子的周期性边界处理直接融进流匹配目标（$\Delta\mathbf{g} \pm \tfrac{1}{2}\Delta\mathbf{b}$），零新增参数、无需手工调节键长惩罚权重，就能在数百步自回归滚动中根治跨边界撕裂问题。这一思路可直接迁移至其他多分子刚性/半刚性粗粒化体系（如脂质双分子层、表面活性剂胶束）。
- **不传浓度标量，靠最小镜像几何隐式感知热力学环境**：令人印象深刻的是，模型只在单一浓度（100 mM）下训练，却能泛化到 50 mM 稀释体系甚至未见序列 QI 的浓度响应曲线。这表明只要局部几何表征足够精细（非均匀距离分箱）且不引入绝对坐标或整序列硬编码，神经网络学到的转移算子就具备物理上的局部环境敏感性。
- **速度网络每步 ODE 评估动态重算流中间构象的成对几何**：相比只看固定起点构象的做法，在流时间 $u$ 上把 $\mathbf{x}_t+\mathbf{z}_u$ 包裹回盒子并实时更新成对距离，相当于在生成过程中持续提供「排斥与成键反馈」，这对避免多体体系中分子重叠和维持长程稳定性至关重要。

## 局限与展望
- **仅在单一肽长、单组分、单浓度和单体系尺寸下训练**：目前实验局限于同质二肽（每分子 2 个骨架位点、固定 100 肽），尚未验证向三肽/更长多肽、多组分共组装以及任意体系尺寸的迁移能力；体系尺寸实验已明确暴露单尺寸训练对有限尺寸效应的泛化不足。
- **单条参考 MD 轨迹与粗粒化力场天花板**：基准中每个条件仅包含 1 条 MD 轨迹，难以全面评估多路径组装中的多晶型/亚稳态分布；同时模型仅保留 Martini 2.1 的骨架珠子，受限于粗粒化精度，无法直接刻画氢键和侧链堆积等全原子细节。未来可结合全原子反映射（backmapping）或半潜空间全原子流模型（如 La-Proteina）做多尺度衔接。
- **欧氏位移插值与全局注意力的二次复杂度**：当前在欧氏空间对周期位移做线性插值后再包裹，未来可探索直接在周期环面（periodic torus）上做流匹配；此外全局自注意力随位点数呈 $O(N^2)$ 增长，扩展到更大超分子体系需引入局部几何消息传递与高效周期性长程交互机制（如 Ewald 消息传递或欧氏快速注意力）。

## 相关工作与启发
- **vs TITO / PLaTITO（Diez et al., 2026; Antoniadis et al., 2026）**：两者同样基于隐式转移算子实现跨分子系统的有限步长轨迹生成，但主要针对单个蛋白质的构象动力学；SupraTITO 通过分子一致最小镜像位移、有向分子内拓扑与周期性成对几何，将 TITO 范式首次系统拓展至周期性多分子集体自组装体系。
- **vs Direct Ensemble Prediction（如 Boltzmann Generators / BioEmu 等静态系综生成）**：直接系综模型专注于采样平衡或末期静态分布，缺乏时间顺序与动力学信息；本文在同源数据与同构网络下的受控对照表明，学习有限步长动力学转移不仅能还原组装过程与接触记忆，连末期静态结构分布的精度也显著高于直接预测。
- **vs 肽自组装监督/主动学习筛选（Batra et al., 2022; Shmilovich et al., 2020）**：现有机器学习方法多预测标量聚集倾向或静态形貌标签以指导筛选，而 SupraTITO 直接生成微观三维演化轨迹，能提供组装路径、集群形貌与接触动力学等互补物理信息。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将可迁移隐式转移算子系统扩展到周期性多分子超分子自组装，分子一致最小镜像位移与流中间构象重算设计扎实有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖全部 400 种二肽的反向分组严格划分，包含结构/分布/动力学记忆/键长保真、序列覆盖度、DEP 同源对照及浓度与尺寸迁移，评估体系非常严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、周期性数学表述、评估指标定义及局限讨论均清晰诚实，不回避体系尺寸迁移失败等负面结果。
- 价值: ⭐⭐⭐⭐☆ 为超分子与软物质体系的可迁移生成式分子动力学奠定了清晰的方法范式与基准，对材料与多肽筛选具有重要实用潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)
- [\[ICLR 2026\] MarS-FM: Generative Modeling of Molecular Dynamics via Markov State Models](../../ICLR2026/computational_biology/mars-fm_generative_modeling_of_molecular_dynamics_via_markov_state_models.md)
- [\[ICLR 2026\] BioMD: All-atom Generative Model for Biomolecular Dynamics Simulation](../../ICLR2026/computational_biology/biomd_all-atom_generative_model_for_biomolecular_dynamics_simulation.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[ICLR 2027\] SIGMA: Semantic Identifier Grouping for Molecular Autoregression](sigma_semantic_identifier_grouping_for_molecular_autoregression.md)

</div>

<!-- RELATED:END -->
