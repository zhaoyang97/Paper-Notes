---
title: >-
  [论文解读] Spherical Flows for Sampling Categorical Data
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][连续扩散模型] 针对离散序列生成中欧氏连续流存在的模长漂移与维度缩放问题，本文在单位球面 $\mathbb{S}^{d-1}$ 上构建以 von Mises-Fisher（vMF）分布为条件路径的流模型，利用径向对称性将连续性方程化简为一维标量 ODE 并推导解析分数，单模型统一了 ODE、SDE 与预测-校正采样。
tags:
  - "NeurIPS 2026"
  - "连续扩散模型"
  - "流匹配"
  - "von Mises-Fisher 分布"
  - "离散数据生成"
  - "预测-校正采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Spherical Flows for Sampling Categorical Data

**会议**: NeurIPS 2026  
**arXiv**: [2605.05629](https://arxiv.org/abs/2605.05629)  
**论文**: [https://arxiv.org/abs/2605.05629](https://arxiv.org/abs/2605.05629) [https://openreview.net/forum?id=uVMZotQcJ7](https://openreview.net/forum?id=uVMZotQcJ7)  
**代码**: [https://github.com/jannis-chemseddine/spherical-flows](https://github.com/jannis-chemseddine/spherical-flows)  
**领域**: 图像生成  
**关键词**: 连续扩散模型、流匹配、von Mises-Fisher 分布、离散数据生成、预测-校正采样  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/](https://papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/)  

## 一句话总结
针对离散序列生成中欧氏连续流存在的模长漂移与维度缩放问题，本文在单位球面 $\mathbb{S}^{d-1}$ 上构建以 von Mises-Fisher（vMF）分布为条件路径的流模型，利用径向对称性将连续性方程化简为一维标量 ODE 并推导解析分数，单模型统一了 ODE、SDE 与预测-校正采样。

## 研究背景与动机
自回归模型逐个生成 token；扩散与流模型则可以在每次网络调用时同时更新所有位置。一类方法直接在词表上做掩码或离散状态转移；另一类先将 token 映射到连续空间，再对嵌入加噪，例如 CDCD 在欧氏空间中使用高斯噪声。

即使词表嵌入已归一化，欧氏噪声路径上的状态仍可离开单位球面。球面测地线插值（Slerp）直接保持单位范数，但本文没有用它构造闭式黎曼分数，因此实验中只给它配 ODE 采样器。能否让状态始终留在球面上，同时保留确定性推进和随机校正两种选择？

**核心 idea：用只依赖余弦相似度的 vMF 条件路径构造切向速度与分数，再用同一个逐位 token 后验将它们汇总为整个序列的采样场。**

## 方法详解

### 整体框架
每个词表 token 对应一个可学习的单位向量 $w_k$，长度为 $L$ 的序列对应乘积球面 $(\mathbb{S}^{d-1})^L$ 上的点。训练用**球面条件路径**在给定干净序列后逐位置独立加噪，让 Transformer 从整条噪声序列学习**共享后验**。生成则从逐位独立的均匀球面噪声出发，沿浓度增加的方向做**球面采样**：可以只走流 ODE，也可以在预测步之间随机校正；终点通过后验 logits 取逐位最大值，解码为 token。

下图只画推理数据流；虚线表示可选的自条件反馈。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["球面条件路径<br/>给出候选速度与分数"]
    A["独立均匀球面噪声"] --> C["共享后验<br/>读入整个序列状态"]
    B --> D["球面采样<br/>后验加权并更新状态"]
    C --> D
    D -->|未到终点| C
    C -.->|自条件：上一轮均值嵌入| C
    D -->|有限终止浓度| E["终点后验取最大值"]
```

### 关键设计

**1. 球面条件路径：只需求沿余弦轴的通量**

vMF 在球面上的密度与 $\exp(\kappa_t\langle w,x\rangle)$ 成正比：浓度为零时均匀，随浓度增大向干净嵌入 $w$ 聚集，点质量只在 $t\to1$ 的极限出现。对于 $d>1$、固定轴 $w$，定理 3.2 假设密度和切速度都具有径向对称性，并在所需变量上满足一阶可微条件，而不是从密度对称性推出任意速度场都必须对称。令 $s=\langle w,x\rangle$，取切速度 $\psi_t(s)P_x(w)$，其中 $P_x(w)=w-sx$。沿该方向移动时 $\dot s=(1-s^2)\psi_t(s)$，因此球面上除两极以外的连续性方程等价于

$$
\partial_t f_t(s)+\partial_s\big[f_t(s)(1-s^2)\psi_t(s)\big]=0,\qquad -1<s<1,
$$

其中 $f_t$ 与 $(1-s^2)^{(d-3)/2}\exp(\kappa_t s)$ 成正比，幂因子来自同一余弦值对应的球面体积元。对连续可微、严格递增且从零趋向无穷的 vMF 浓度调度，引理 3.4 和定理 3.5 给出该标量 ODE 在闭区间上连续有界、在内部光滑的唯一解，进而构成满足连续性方程的切速度。$\psi_t=\dot\kappa_t\tilde\psi_t$ 中，$\tilde\psi_t$ 只依赖当前浓度、余弦和维度，可数值预计算。相比之下，分数直接由对数密度求梯度并投影，得到 $\kappa_t P_x(w)$。命题 3.7 比较的是期望余弦：固定维度、小浓度下 vMF 的一阶项为 $\kappa/d$；Slerp 在固定 $t$、$d\to\infty$ 时趋于 $\sin(\pi t/2)$。这是信号尺度的比较，不是高维生成质量保证。

**2. 共享后验：用全序列上下文为候选方向加权**

虽然给定干净序列时各位置独立加噪，干净 token 本身并不独立。第 $l$ 位的候选速度和分数只依赖该位状态 $x^l$ 与候选 $w_k$；把所有同样以 $w_k$ 为第 $l$ 位的序列归组后，权重恰好是基于整条噪声序列的逐位后验 $p_t^l(w_k\mid\mathbf{x})$（§2、§4.1）。所以网络不必枚举干净序列，也不必分别拟合速度与分数。两者用同一组后验乘上同一组切向投影：速度另乘候选相关的 $\dot\kappa_t\tilde\psi_t(\langle w_k,x^l\rangle)$，分数另乘公共的 $\kappa_t$。

可选的自条件（SC）把上一轮的逐位后验压缩成均值嵌入，再经线性层加回网络输入。训练时有 $25\%$ 的步骤用一次无梯度预前向生成这个输入，其余置零；推理复用上一步的后验，不为这条反馈另跑一次网络。

**3. 球面采样：推进浓度与固定浓度校正是两回事**

由低浓度走向高浓度时，论文在浓度坐标上做 Euler 预测步，时间导数 $\dot\kappa_t$ 在换元中消去。预测–校正（PC）在预测步之后固定当前浓度，用分数漂移和球面布朗噪声做朗之万校正。精确分数下的连续校正动力学以当时的边缘密度为不变分布；这不是说每条轨迹沿等密度面走，也不保证估计分数和有限步长下精确不变。球面回缩用于恢复数值步后的单位范数，校正的目标则是分布，不是范数。附录 B.2 还给出一次更新中结合速度、分数漂移和噪声的流 SDE。实际在有限浓度结束后，网络再按嵌入内积加偏置的 logits 解码，而不是数值积分至无穷浓度。

### 损失函数 / 训练策略
用标准的逐位交叉熵监督从噪声状态预测干净 token（式 27）。对给定的词表嵌入，命题 4.1 说明总体损失在预测分布层面由真实逐位后验最小化；它不是对联合训练的参数唯一性或有限网络拟合精度的保证。单位词表嵌入与网络一同优化，梯度来自条件加噪路径和分类 logits。理论目标均匀采样时间；实际训练为各路径使用同样的自适应时间采样方案，按拟合的单调交叉熵曲线抽样，把更多样本分给损失变化较快的区间。

## 实验关键数据

### 主实验

NFE 是网络评估次数，不是实测耗时。连续模型共享 DiT 风格骨干；PC 在固定预算内搜索预测步与校正步的分配（$\mathrm{NFE}=n(1+k)$）、时间网格及校正步长等，表中是选出的配置，不是网格均值（§5、附录 D.1）。文本用 GPT-2-large 对 1,024 条无条件生成样本打分，报告生成困惑度（PPL，越低越好）和逐样本熵的平均值 $H$；括号是实测熵，不是筛选下限。

| 任务（原文表号） | NFE | 配置与指标 | vMF | 欧氏 VP | 参考 |
|---|---:|---|---:|---:|---|
| Sudoku-Extreme（表 1） | 128 | PC，有效率 ↑ | 74.5% | 69.1% | MDM $p=0.5$ 重掩码：56.7% |
| LM1B（表 3） | 128 | PC + SC，PPL ↓，$H\ge4.34$ | 77.5 (4.34) | 88.9 (4.34) | AR：66.7，未报告熵 |
| LM1B（表 3） | 128 | PC + SC，PPL ↓，$H\ge4.15$ | 27.0 (4.17) | 83.1 (4.33) | DFM Diagonal：75.82 (4.19) |
| GSM8K，训练于 TinyGSM（表 4） | 1024 | PC + SC，准确率 ↑ | 43.5% | 28.5% | MDLM 与球面 FLM 均 18.0%；AR 采样 53.9%，贪心 63.3% |
| OpenWebText（表 5） | 1024 | ODE + SC，PPL ↓ | 36.0 (5.20) | 36.3 (5.22) | LangFlow：36.5 (5.25)；AR：35.9，未报告熵 |
| OpenWebText（表 21） | 1024 | PC + SC（含延迟选项），PPL ↓，$H\ge5.44$ | 55.5 (5.44) | 59.3 (5.44) | 该下限为数据熵 |

数独固定题面线索，在 1,000 道留出题上统计满足全部约束的比例。另一个不需重训、按置信度自适应停止的离散采样器达到 75.5%，实测 64 NFE（表 15），因此表 1 的优势不适用于所有离散采样器。GSM8K 使用完整测试集的 1,319 道题，每题生成一份 Python 解法，以程序运行得到的答案判分。该任务的 AR 参考执行 512 次串行解码，不能用 NFE 直接推出延迟的优劣。

### 消融实验

下表拆开路径、采样器与 SC；数独数字来自时间条件模型，表 1 没有单列对应的 SC 消融。GSM8K 数字来自表 4。两列比较均以百分比计，缺项不当作零。

| 路径 | 数独 ODE / PC（NFE=128） | GSM8K 无 SC：ODE / PC（NFE=1024） | GSM8K 有 SC：ODE / PC（NFE=1024） |
|---|---:|---:|---:|
| vMF | 65.8% / 74.5% | 6.4% / 33.0% | 23.7% / 43.5% |
| Slerp | 49.4% / — | 5.0% / — | 14.9% / — |
| VP | 53.4% / 69.1% | 7.7% / 12.7% | 18.3% / 28.5% |
| VE | 48.0% / 46.5% | 2.1% / 1.9% | 3.5% / 4.1% |

### 关键发现
- 数独切到 PC 后，vMF 提升 8.7 个百分点，VP 提升 15.7 个百分点；vMF 的 PC 结果仍高 5.4 个百分点。GSM8K 有 SC 时，PC 把 vMF 从 23.7% 提到 43.5%（19.8 个百分点），比同配置的 VP 高 15.0 个百分点；vMF 的 PC 样本加入 SC 后另见 10.5 个百分点差值。这些是各自调参后的对比，不证明收益由保范数单独造成。附录表 27 中，vMF + SC 的 SDE 在 512 NFE 达到 43.1%，不是表 4 的同预算对比。
- LM1B 的 27.0 来自放宽熵下限后的点，不能与数据熵下的结果直接比较；同为 $H=4.34$ 时 vMF 仍优于 VP（77.5 对 88.9）。纯 ODE 且不加 SC 时，VP 的 PPL 反而低于 vMF（140.4 对 171.8，表 2）。
- OpenWebText 的 36.0 是 ODE 结果且低于数据熵；延迟自条件启用在 1024 NFE 的 ODE 下将 vMF 的熵恢复到 5.46，但 PPL 升至 73.9（表 5）。PC 在数据熵下优于 VP；放宽到 $H\ge5.35$ 时，VP 的 PPL 反而更低（36.2 对 38.9，表 21）。

## 亮点与洞察
- **一维通量降低了求速度的成本**：词表很大，但条件速度的标量部分不依赖 token 身份，只需当前浓度、余弦相似度和维度，因而能跨候选复用同一数值表。
- **一个后验，两路复用**：确定性速度和随机采样所需的分数使用同一网络输出。这让对比不同采样器时可以保持检查点固定，而不是把训练差异与采样差异混在一起。

## 局限与展望
- **高浓度和高维的数值误差**：条件速度和余弦分布的累积分布函数仍需数值计算；附录 C.3 用通量形式和对数平移缓解密度下溢。
- **实验结论依赖预算和指标**：GSM8K 的最佳 PC 配置仍落后于两种 AR 参考；文本 PPL 则必须和熵一起读。附录 E 报告的是五个推理随机种子的波动，并非多次独立训练的方差。

## 相关工作与启发
- **vs. CDCD / LangFlow（欧氏连续方法）**：欧氏噪声路径并不要求中间状态有单位范数；vMF 把状态限制在球面内，并给出闭式条件分数。
- **vs. Slerp（球面测地线插值）**：两者都保范数；本文只对 Slerp 测试 ODE。两条路径随维度变化的期望余弦不同，这与是否能构造校正器是两件事。
- **vs. MDLM / SEDD（离散扩散）**：离散扩散直接在符号集合上定义转移；球面流则先在连续嵌入上演化，最后解码为符号。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用径向对称性求解球面 vMF 的条件速度，并给出闭式条件分数。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖离散数独、小/大语言模型及数学推理，并比较 ODE、PC 及附录中的流 SDE。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，几何图景自然，逻辑闭环极佳。
- 价值: ⭐⭐⭐⭐⭐ 为离散数据的连续扩散/流生成奠定了内禀几何新范式，具有很强的学术参考与拓展价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] ReSFlow: Rectifying Categorical Flows on Statistical Manifolds for One-Step Generation](https://papernotes.org/NeurIPS2026/generative_models/resflow_rectifying_categorical_flows_on_statistical_manifolds_for_one_s/)
- [\[NeurIPS 2026\] Wasserstein Residuals: Learning Gradient Flows from Population Dynamics](https://papernotes.org/NeurIPS2026/learning_theory/wasserstein_residuals_learning_gradient_flows_from_population_dynamics/)
- [\[NeurIPS 2026\] Spin-Weighted Spherical Harmonics Enable Complete and Scalable E(3)-Equivariant Networks](https://papernotes.org/NeurIPS2026/physics/spin-weighted_spherical_harmonics_enable_complete_and_scalable_e3-equivariant_ne/)
- [\[AAAI 2026\] Break the Tie: Learning Cluster-Customized Category Relationships for Categorical Data Clustering](../../AAAI2026/others/break_the_tie_learning_cluster-customized_category_relationships_for_categorical.md)
- [\[NeurIPS 2026\] Neural Galerkin Normalizing Flows for Bayesian Inference of Diffusions with Inaccessible Boundaries](https://papernotes.org/NeurIPS2026/others/neural_galerkin_normalizing_flows_for_bayesian_inference_of_diffusions_with_inac/)

</div>

<!-- RELATED:END -->
