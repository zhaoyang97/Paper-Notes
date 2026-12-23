---
title: >-
  [论文解读] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors
description: >-
  [ICLR 2027][优化/理论][贝叶斯优化] HapBO 通过先验规范语言（PSL）一次性将专家或 LLM 的自然语言先验确定性地编译为非高斯先验地形与信任度，再以有界正乘子注入采集函数，在循环内零 LLM 调用的条件下于 40 个 HPOBench 任务、高维合成函数与真实神经刺激/太阳能设计任务上实现领先的样本效率与抗误导鲁棒性。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "贝叶斯优化"
  - "自然语言先验"
  - "先验规范语言"
  - "采集函数塑形"
  - "鲁棒黑盒优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors

**会议**: ICLR 2027  
**arXiv**: [2611.25100](https://arxiv.org/abs/2611.25100)  
**OpenReview**: [https://openreview.net/forum?id=45k9l8zWbL](https://openreview.net/forum?id=45k9l8zWbL)  
**代码**: [https://github.com/mbonizzato/HapBO](https://github.com/mbonizzato/HapBO)  
**领域**: 优化/理论  
**关键词**: 贝叶斯优化, 自然语言先验, 先验规范语言, 采集函数塑形, 鲁棒黑盒优化  
**网页版**: [https://papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/](https://papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/)  

## 一句话总结
HapBO 通过先验规范语言（PSL）一次性将专家或 LLM 的自然语言先验确定性地编译为非高斯先验地形与信任度，再以有界正乘子注入采集函数，在循环内零 LLM 调用的条件下于 40 个 HPOBench 任务、高维合成函数与真实神经刺激/太阳能设计任务上实现领先的样本效率与抗误导鲁棒性。

## 研究背景与动机
贝叶斯优化（BO）广泛用于评估代价高昂的黑盒优化场景，例如超参数调优、神经刺激参数探索与工程仿真。在真实应用中，从业者几乎不会从零开始搜索：工程师了解超参数的合理区间，神经科学家知道电极阵列的高响应区域，热工专家熟悉约束与性能的折中。当评估预算非常有限（例如 8–30 次查询）、高斯过程（GP）代理模型尚未成熟时，这类先验知识能带来最大的样本效率提升。传统先验引导的 BO 方法（如 $\pi$-BO、BOPrO、ColaBO、$\alpha$-$\pi$BO）虽然能注入先验并设计了防误导机制，但它们都要求先验以显式概率分布或数值地形的形式给出，而人类专家和领域文档中的知识天然是以自然语言存在的。

为了打通语言知识与黑盒优化，近年来出现了大量 LLM 引导的 BO 方法，但它们普遍面临两类瓶颈。第一类将 LLM 放在优化循环内部（如 LLAMBO、LGBO、BORA），每轮都调用 LLM 替代代理模型、生成候选或修正采集值，不仅带来高昂的每步 token 成本与耗时，还面临不确定性未校准、输出波动和运行失败的风险；实际上经典的 GP-BO 骨架在中高维问题上已经非常稳健，并不需要被 LLM 替代。第二类虽在搜索前一次性向 LLM 征询知识，但用法过于受限：要么只用来热启动初始点，先验在最初几轮就被迅速遗忘；要么直接裁剪搜索空间，一旦先验有误就会永久排除真实最优点。

本文的切入角度是让 LLM 只在离线阶段充当“翻译官”，把自然语言直觉与文档结构化地编译为可审计、可复用的数值先验地形，而优化循环本身完全保留经典 GP-BO 的不确定性校准能力。**核心 idea：设计闭集类型化的先验规范语言（PSL），一次性将专家或 LLM 的自然语言信念确定性地编译为先验地形 $\pi(x)\in[0,1]$ 和信任度 $\alpha\in[0.1,0.9]$，再通过有界正乘子 $M(x)=(1-\alpha)+\alpha\pi(x)$ 对任意非负采集函数重排序，在保持循环内零 token 开销的同时提供最坏情况下的遗憾率保障。**

## 方法详解

### 整体框架
HapBO 将自然语言先验的利用拆分为“离线征询与编译”和“在线标准 BO 循环”两个解耦阶段。离线阶段，系统将包含领域背景、参数空间与可选专家经验的**任务卡（Task Card）**和固定的**词汇卡（Vocabulary Card）**一起送入 LLM，在单次调用中生成结构化的 PSL 信念文档；随后**确定性编译器**校验语法并将其编译为先验地形 $\pi:\mathcal{X}\to[0,1]$ 与标量信任度 $\alpha\in[0.1,0.9]$。在线阶段，经典 GP-BO 的代理模型拟合、候选集生成与观测更新保持原样，仅在采集函数最大化一步将原始非负采集值乘以有界乘子 $M(x)$，实现零循环内 LLM 调用的先验引导搜索。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：任务卡（领域/空间/专家文本）<br/>+ 固定 PSL 词汇卡"] --> B["单次信念征询与 PSL 表达<br/>LLM 输出结构化信念 JSON"]
    B --> C["确定性编译<br/>先验地形 π(x) 与信任度 α"]
    C --> D["有界采集函数塑形<br/>原始采集值 A_t(x) × M(x)"]
    D -->|评估最优点并更新 GP| E["输出：低预算最优配置"]
```

### 关键设计

**1. 单次信念征询与 PSL 表达：用闭集结构化语言承接非高斯自然语言先验**

直接让 LLM 给候选点打分或只输出高斯分布参数，要么在高维空间无法扩展，要么表达不出专家常说的“单调趋势、阈值拐点、两参数折中脊线、禁区或已知锚点”。为此，作者设计了先验规范语言 PSL（v1.0），由固定的词汇卡约束 LLM 只负责“翻译”而非数值计算。单次调用输入的任务卡包含三部分：去标识化的领域描述、带类型与尺度变换的搜索空间定义、优化目标与约束，并可直接嵌入人类专家的原始语句或历史数据摘要；LLM 据此输出一份包含 `schema`、`beliefs` 列表和 `trust` 块的 JSON 文档，且允许最多 4 轮校验报错反馈以保证语法合法。

PSL 的词表按层次组织：基础层（`baseline`）给出默认底噪与全局倾斜；单维边际形状包括单峰/单谷（`bump`，采用分裂高斯）、单调趋势（`trend`）、逻辑斯蒂阶跃阈值（`threshold`）、周期项（`periodic`）和无序类别偏好门控（`categorical`）；二维交互包括联合局部最优区（`joint_region`）、参数权衡脊线（`ridge`）和条件激活（`conditional`）；区域与精确知识包括平坦高原（`plateau`）、软惩罚避让区（`avoid`）以及精确锚点（`anchors`）。每条塑形信念都携带权重 $w\in[0,1]$ 和来源标签（`provenance`，共 5 级：从 `user_stated` 到 `llm_default`）。理论上，仅靠锚点原语就能在有限候选集上精确复现任意先验表，并在 $d_c$ 维连续空间上以 $O(K^{-1/d_c})$ 速率一致逼近任意连续地形（定理 1），因此该接口本身没有表达瓶颈。此外 PSL 还预留了描述目标函数性质的元词元（`smoothness`、`noise`、`modality`），不过本文所有实验均关闭该通道以保持 GP 代理不变。

**2. 确定性编译：将 PSL 文档无随机性地编译为先验地形 $\pi$ 与信任度 $\alpha$**

为了让先验可审计、可复现且不受 LLM 随机采样干扰，编译器完全脱离 LLM，按固定五步在归一化单位立方体 $[0,1]^d$ 上计算 $\pi(x)$：首先按尺度（对数、序数、类别秩）把输入编码到 $[0,1]^d$；接着把各词元翻译为预定义闭式形状函数，按权重加到基础层上（其中 `avoid` 和单谷做减法）并将负值截断为 0；随后乘上类别偏好与协同条件等 $[0,1]$ 门控函数；再在由 8,192 个 Halton 准随机点及所有声明模态、锚点、角点组成的固定参考集上做最小-最大归一化到 $[0,1]$，确保窄峰不会被漏掉；最后使用紧支集 Wendland 型权重（默认带宽 0.15）让锚点局部覆写地形，保证在锚点处精确等于给定值。

信任度 $\alpha$ 则综合了 LLM 自报的整体置信度 $c_{\text{overall}}\in\{0.20,0.35,0.50,0.70,0.90\}$ 与各条信念按权重加权的来源置信度 $\langle c_{\text{provenance}}\rangle_w$（其中 `user_stated` 为 1.00，`llm_domain` 为 0.65，`llm_default` 为 0.40）：

$$\alpha = \operatorname{clip}\!\left(c_{\text{overall}}\cdot\langle c_{\text{provenance}}\rangle_w,\; 0.1,\; 0.9\right)$$

这一规则使得纯 LLM 中等置信度文档通常编译到 $\alpha=0.325$，而引入人类专家陈述的高置信度文档会自动获得更高信任权重。把上界硬截断在 $0.9$ 至关重要，它直接保证了后续采集函数塑形的最坏情况退化因子不超过 10。

**3. 有界采集函数塑形：保留正支撑与经典遗憾率的无衰减注入机制**

已有先验注入方法往往陷入两难：$\pi$-BO 用随迭代衰减的幂次乘在采集函数上，没有下界保护，先验一旦给在反方向早期极易跑偏；硬裁剪搜索空间则会彻底失去找到最优点的机会。HapBO 借鉴 $\alpha$-$\pi$BO 的结构化有界思路，在每轮查询时直接对原始非负采集函数 $A_t(x)$（如 EI、PI 或截断后的 UCB 改进量）乘以有界正因子 $M(x)$：

$$x_t \in \arg\max_{x\in\mathcal{X}} A_t(x)\,M(x), \qquad M(x) = (1-\alpha) + \alpha\,\pi(x)$$

与原版 $\alpha$-$\pi$BO 先对采集函数做 min-max 归一化不同，HapBO 直接作用在原始 $A_t(x)$ 上，从而与理论分析严格对应。由于 $\alpha\le 0.9$ 且 $\pi(x)\in[0,1]$，乘子恒满足 $0.1\le M(x)\le 1$：任何具有正采集值的候选点都永远不会被清零，先验只能在不确定性高时把搜索重心拉向高置信区域，一旦观测数据反驳先验，GP 均值与方差仍会自然接管搜索，无需设计人为的衰减时间表。在理论层面，对于无噪声固定核 EI，定理 2 与推论 2 证明 HapBO 保持经典的 Bull 简单遗憾收敛率，仅相差一个与最优点处先验偏差 $\beta_\star=1-\pi(x^\star)$ 相关的有界常数 $\frac{1}{1-\alpha\beta_\star}\le 10$；若先验在最优点处准确（$\pi(x^\star)=1$），则无论其它区域多错，理论上界完全不恶化。对于带噪声的有限域 GP-UCB，定理 3 给出了累积遗憾上界，误信代价仅作为加性项取决于最优点处的乘子值（若保持静态 $\alpha$，命题 3 指出极端对抗下累积遗憾可能呈线性，但在低预算寻找最优配置的场景下仍能保证最终发现最优点）。

### 一个完整示例
以 HPOBench 中软件缺陷预测任务（`kc1`）的 XGBoost 4 维超参数调优为例。离线阶段，LLM 收到去标识化的任务卡（仅说明约 2,000 条样本、20 个数值特征、二分类极度不平衡，以及 `colsample_bytree`、`eta`、`max_depth`、`reg_lambda` 四个参数的离散网格），结合 PSL 词汇卡在单次调用中输出 JSON 信念：设基础层 `baseline=0.1`，在 `eta` 与 `max_depth` 上添加权重 1.0 的二维 `joint_region`（模态 0.021 与 8），在 `colsample_bytree`（模态 0.6，权重 0.8）与 `reg_lambda`（模态 0.46，权重 0.6）上各加一个单维 `bump`，来源均为 `llm_domain`（0.65），整体置信度为 `high`（0.70）。编译器将四个维度映射到 $[0,1]^4$，叠加各闭式形状并在 8,192 个 Halton 点加声明模态组成的参考集上归一化得到 $\pi(x)$，同时由公式算出 $\alpha=\operatorname{clip}(0.70\times 0.65, 0.1, 0.9)=0.455$。在线阶段，从与 Vanilla BO 相同的 1 个随机初始点出发，每轮拟合 Matérn-5/2 GP，用 $(1-0.455)+0.455\pi(x)$ 对所有候选网格点的原始 EI 值加权排序并选出下一个评估点，全程 16 轮查询每轮仅耗 0.20 秒、0 个额外 token。

## 实验关键数据

### 主实验
所有主实验统一使用本地部署的开源模型 `Qwen3.5-122B` 作为征询器，在相同去标识化任务卡与 10 个配对随机种子下评测：HPOBench 包含 5 个模型家族共 40 个任务（预算 16 轮，指标为验证误差简单遗憾，越低越好）；NeuroMOSAICS Cortical 为 40 组大鼠运动皮层电极刺激响应图（预算 12 轮，指标为归一化响应，越高越好）；SOLAR MAXEFF_RE 为带仿真崩溃与工程约束的太阳能热电站黑盒设计（指标为最佳可行效率，越高越好）。

| 方法 | HPO-lr ↓ | HPO-rf ↓ | HPO-xgb ↓ | HPO-nn ↓ | HPO-svm ↓ | HPO 均值 ↓ | Cortical ↑ | SOLAR ↑ | 失败率 (%) |
|------|----------|----------|-----------|----------|-----------|------------|------------|---------|------------|
| **HapBO (本文)** | 0.0022 | **0.0015** | **0.0020** | **0.0052** | **0.0021** | **0.0026** | 0.785 | **4881.2** | **0.0** |
| ColaBO | **0.0014** | 0.0031 | 0.0022 | 0.0102 | 0.0028 | 0.0039 | 0.735 | 3848.9 | 0.0 |
| LLAMBO | 0.0017 | 0.0201 | 0.0021 | 0.0090 | 0.0041 | 0.0074 | **0.819†** | 4874.9† | 1.9 |
| LGBO | 0.0023 | 0.0088 | **0.0020** | 0.0075 | 0.0060 | 0.0053 | 0.785 | 4789.6 | 0.0 |
| BORA | 0.0022 | 0.0074 | **0.0020** | 0.0081 | 0.0042 | 0.0048 | 0.737 | 4858.9 | 0.0 |
| Vanilla BO | 0.0020 | 0.0243 | **0.0020** | 0.0119 | 0.0059 | 0.0092 | 0.766 | 4877.9 | 0.0 |
| Random | 0.0029 | 0.0387 | 0.0023 | 0.0094 | 0.0191 | 0.0145 | 0.690 | 4687.3 | 0.0 |

注：`†` 表示 LLAMBO 仅在成功完成的运行上统计，未对 1.9% 的失败运行做折减。在计算开销上（HPOBench 五家族均值），HapBO 离线一次性消耗约 15,001 个初始化 token，在线阶段每查询仅需 **0.20 s** 且 **0 tokens/query**，与 Vanilla BO 持平；相比之下，LLAMBO 需 28.59 s 与 79,650 tokens/query，ColaBO 需 104.30 s/query，LGBO 需 12.44 s 与 566 tokens/query，BORA 需 4.08 s 与 266 tokens/query。

### 消融实验
作者从注入位置、先验表示语言、信任权重 $\alpha$、知识来源、BO 组件变体以及征询 LLM 能力六个维度做了受控消融。下表汇总了 HPOBench 信任权重消融（第 16 轮网格跨度归一化简单遗憾）与 6–15 维合成套件（$\rho\approx 0.9$）不同征询器对比的核心定量数据：

| 消融维度与配置 | 最终归一化简单遗憾 ↓ | 说明 |
|----------------|----------------------|------|
| **信任权重（HPOBench，好先验）** Vanilla BO ($\alpha=0$) | 0.133 | 无先验基线 |
| **信任权重（HPOBench，好先验）** HapBO ($\alpha=0.9$) | 0.063 | $\alpha\in[0.1,0.9]$ 均比 Vanilla EI 降约 55%，$\alpha\in[0.1,0.5]$ 与编译值无显著差异 |
| **征询器（合成套件 $\rho\approx 0.9$）** Vanilla BO | 0.228 ± 0.160 | 无先验对照 |
| **征询器（合成套件 $\rho\approx 0.9$）** Qwen3.5-122B | 0.048 ± 0.015 | 本地开源模型，无边际 API 费用 |
| **征询器（合成套件 $\rho\approx 0.9$）** Claude Haiku 5.5 | 0.048 ± 0.016 | 轻量商用模型 |
| **征询器（合成套件 $\rho\approx 0.9$）** Claude Sonnet 5.5 | **0.044 ± 0.012** | 更强模型拟合卡片更准，下游 BO 提升温和 |
| **征询器（合成套件 $\rho\approx 0.9$）** Claude Opus 5.5 | 0.045 ± 0.012 | 使用更丰富的交互/避让词元 |
| **征询器（合成套件 $\rho\approx 0.9$）** Fable 5.1 | **0.044 ± 0.014** | 与 Sonnet 5.5 并列最低 |

### 关键发现
- **对抗先验与不同保真度下的鲁棒性**：在 6–15 维合成函数（Hartmann-6、Styblinski–Tang-7、Levy-10、Ackley-15）上控制先验与真实目标的相关系数 $\rho\in\{0.9, 0.5, 0.1\}$，HapBO 在所有保真度下均保持最优；在 HPOBench 对抗实验（将先验刻意放在经验最差点）中，HapBO 初期受误导付出一定代价，但恢复速度优于除 BORA 之外的所有 SOTA 方法，且误导损失随 $\alpha$ 增大单调上升，印证了上界截断的意义。
- **注入位置与 PSL 表达能力缺一不可**：固定先验不变时，有界乘子在好先验下与 $\pi$-BO 终点持平、明显优于先验注入 GP 均值（prior-to-mean）与热启动，在中等/误导先验下显著比无下界的 $\pi$-BO 更稳健；固定注入位置时，完整 PSL 在高维合成套件上击败仅单点（point-only）与仅高斯（Gaussian-only）表示（直接 LLM 打分在 7–15 维因锚点退化而不可用）。
- **知识来源融合与 BO 骨架无关性**：在皮层神经刺激任务上，纯 LLM 先验因缺乏该小众生物领域知识无法超越 Vanilla BO，但只需在任务卡中加入人类专家的一句话经验（LLM+human），即可用不到一半的查询次数达到 Vanilla BO 的最终水平；此外，将采集函数换成 PI/UCB、将序贯查询改为 $q=3$ 的 Kriging-Believer 批量查询，或将核函数换成 RBF / Matérn-1/2，HapBO 在 HPOBench 上仍能稳定实现 2.5–12 倍的最终归一化遗憾降低。
- **数据防泄漏验证**：直接探针测试显示，所有征询器在去标识化任务卡下均未背诵出真实最优点（HPOBench 盲猜仅恢复 48–68% 提升空间，皮层网格为 -12%）；在作者自建的 750 配置未公开 CNN 基准上，HapBO 同样取得最低简单遗憾，排除了记忆污染的解释。

## 亮点与洞察
- **用“闭集 DSL + 确定性编译器”解耦 LLM 语义理解与数值优化**：让 LLM 只输出受校验的 PSL 结构化文档，把所有数学计算、归一化与边界保护交给确定性编译器，既杜绝了 LLM 数值幻觉和循环内延迟，又让人类专家的口头经验与 LLM 知识可以通过同一套 `provenance` 机制无缝融合并接受人工审计。
- **面向非负原始采集值的有界乘子设计及其简洁理论证明**：去掉原版 $\alpha$-$\pi$BO 对采集值的 min-max 归一化、直接对原始 EI 乘以 $M(x)\in[0.1,1]$，不仅在实证上对误导先验极度稳健，还让 Bull (2011) 的经典收敛率证明几乎无痛迁移，直接得出“最优点处先验正确则零惩罚、最坏情况最多退化 10 倍”的清晰刻画。
- **可迁移的离线知识编译范式**：这种“自然语言 → 类型化结构规范 → 确定性势能场/乘子 → 经典统计或控制算法”的架构可以直接迁移到主动学习、贝叶斯实验设计、多目标优化以及带安全约束的机器人参数调优中，尤其适合无法承受在线大模型延迟或需要可追溯决策依据的物理实验场景。

## 局限与展望
- **一次性征询无法随搜索反馈动态修正先验**：HapBO 在优化开始前编译完 $\pi$ 和 $\alpha$ 后全程保持静态，无法像在线方法那样在发现先验与观测严重冲突时让 LLM 重新解释现象或更新信念；作者也指出，未来可探索在关键节点低频触发 LLM 修订先验的混合范式。
- **对任务卡写法和静态信任权重规则较敏感**：编译出的先验质量高度依赖任务卡的描述方式，而当前 $\alpha$ 的计算只是一个启发式乘积规则，在极小预算下若遇到高置信度的错误先验仍会落后于 Vanilla BO；此外，PSL 中已定义的 `smoothness`/`noise`/`modality` 元词元在本文中被关闭，如何安全地用它们调节 GP 超参数而不破坏收敛保障仍是开放问题。
- **高维连续空间仍需将先验峰值显式加入候选集**：实验附录显示，在 7–15 维连续空间中 2,048 个 Sobol 候选点几乎踩不中窄先验模态，因此需要将 $\pi$ 的极大值点显式注入候选集（虽然对照实验证明仅给 Vanilla BO 这些点并无增益），这意味着在极高维复杂多峰先验上寻找 $\pi$ 的全部模态本身可能成为新的计算瓶颈。

## 相关工作与启发
- **vs $\alpha$-$\pi$BO (Guay-Hottin et al., 2025) & $\pi$-BO (Hvarfner et al., 2022)**：两者都需要用户手工提供显式数值先验分布；$\pi$-BO 依赖无下界的幂次衰减容易在早期被误导，而 $\alpha$-$\pi$BO 虽提出有界乘子但缺乏自然语言接口与理论遗憾率分析。HapBO 补齐了从自然语言到非高斯地形的 PSL 编译器，并改为作用于原始采集值从而建立起完整的 EI/GP-UCB 理论保证。
- **vs LLAMBO (Liu et al., 2024) & LGBO (Yuan et al., 2026) & BORA (Cissé et al., 2025)**：这些方法将 LLM 留在 BO 循环内充当代理模型、候选采样器或均值偏移器，每步需消耗数百至近八万 token 且存在未校准不确定性与 1.9% 的运行失败率；HapBO 保持经典 GP-BO 内核不变，仅在离线阶段调用一次 LLM，在低预算下同时做到更低遗憾、零循环内 token 成本和 0% 失败率。
- **vs ColaBO (Hvarfner et al., 2024b) & LLM-EI (Patel et al., 2026)**：ColaBO 将先验条件化进 GP 后验但每轮采样耗高达 104 秒且在复杂约束（SOLAR）上表现不佳；LLM-EI 同样采用离线征询，但需要 4,000–8,000 次成对偏好问答拟合效用模型并硬截断至前 15% 区域，容易误杀最优解。HapBO 单次调用即可编译全局地形且永不排除任何可行点。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将离线自然语言先验通过闭集 PSL 编译为非高斯地形并接入有界采集乘子的设计非常完整清晰，虽底层塑形机制承接自 $\alpha$-$\pi$BO，但语言编译接口与理论分析补齐了关键缺口。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 40 个 HPOBench 任务、6–15 维可控保真度合成函数、神经刺激与带约束太阳能设计两个真实应用，还配有对抗先验、多维消融与防数据泄漏自建基准。
- 写作质量: ⭐⭐⭐⭐☆ 结构严谨、动机明确，正文精炼且附录对 PSL 语法、编译器算法、基线实现细节与完整证明交代极为详尽。
- 价值: ⭐⭐⭐⭐⭐ 对实际工程与科学实验中的低预算黑盒优化极具实用价值，零循环内开销、支持人类与 LLM 混合先验且代码开源可复用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch](agentic_bayesian_optimization_through_surrogate-augmented_autoresearch.md)
- [\[ICLR 2026\] Incorporating Expert Priors into Bayesian Optimization via Dynamic Mean Decay](../../ICLR2026/optimization/incorporating_expert_priors_into_bayesian_optimization_via_dynamic_mean_decay.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Interacting Particle Guidance for Sampling Reward-tilted Generative Priors](interacting_particle_guidance_for_sampling_reward-tilted_generative_priors.md)
- [\[ICLR 2027\] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks](bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll.md)

</div>

<!-- RELATED:END -->
