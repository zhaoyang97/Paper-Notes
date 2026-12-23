---
title: >-
  [论文解读] Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex
description: >-
  [NeurIPS 2026][Reasoning][强化学习] 揭示主流基于组采样的 RLVR 算法本质上是在响应单纯形上隐式构建奖励加权目标分布并通过一阶逆向 KL 近似进行投影，提出列表策略优化（LPO）显式解耦目标构建与单调改进的发散度精确投影，在逻辑、数学、代码和多模态推理上显著提升训练稳定性和多样性。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "强化学习"
  - "验证性奖励"
  - "组相对策略优化"
  - "列表分布"
  - "目标投影"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex

**会议**: NeurIPS 2026  
**arXiv**: [2605.06139](https://arxiv.org/abs/2605.06139)  
**论文**: [https://arxiv.org/abs/2605.06139](https://arxiv.org/abs/2605.06139)  
**代码**: [https://github.com/CheemsWang/LPO](https://github.com/CheemsWang/LPO)  
**领域**: Reasoning  
**关键词**: 强化学习, 验证性奖励, 组相对策略优化, 列表分布, 目标投影  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/](https://papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/)  

## 一句话总结
揭示主流基于组采样的 RLVR 算法本质上是在响应单纯形上隐式构建奖励加权目标分布并通过一阶逆向 KL 近似进行投影，提出列表策略优化（LPO）显式解耦目标构建与单调改进的发散度精确投影，在逻辑、数学、代码和多模态推理上显著提升训练稳定性和多样性。

## 研究背景与动机
在大语言模型（LLM）后训练体系中，带可验证奖励的强化学习（RLVR）已成为激发复杂逻辑与科学推理能力的标准范式。在各类工程配方中，以组相对策略优化（GRPO）为代表的无 Critic、基于组采样的策略梯度方法占据主导地位：它们针对每个输入 Prompt 采样一组响应候选，通过基于规则的验证器对其评分，并在组内利用优势函数的居中与缩放统计量执行策略梯度更新。后续诸多变体（如 Dr.GRPO、MaxRL、DAPO 等）进一步对优势归一化方案和训练稳定性机制进行了工程演进，推动了开源推理模型的快速发展。

然而，单纯从“优势函数归一化技巧”的经验视角审视这些方法，掩盖了基于组采样的策略优化在几何层面的内在机理。实际上，组内采样的有限个响应天然构成了一个离散的概率单纯形（Response Simplex），而现有方法在数学上均隐式地定义了一个奖励加权的 Softmax 目标分布，并将标准策略梯度更新作为向该隐式目标进行逆向 KL 散度最小化的一阶局部近似。随着策略在多轮微调中发生离线漂移（Off-policy Drift），这种一阶近似误差会急剧放大，且将“目标分布形状”与“参数投影方式”机械绑定，使得经典强化学习中极具价值的其他统计散度（如具有模式覆盖特性的前向 KL）在此类范式中彻底无法使用。

本文的切入角度是将有限响应单纯形上的概率分布显式化，从而把“应该逼近什么目标”与“如何向该目标投影”在数学上彻底解耦。**核心 idea：将组采样 RLVR 重构为响应单纯形上的显式目标投影框架（LPO），通过限制在单纯形上的近端强化学习目标求解出具有可控温度的吉布斯目标分布，再通过精确的散度最小化直接计算严格满足有界、零和与自纠正特性的更新梯度，在保证列表奖励单调递增的同时从根源上防御多样性塌陷。**

## 方法详解

### 整体框架
列表策略优化（Listwise Policy Optimization, LPO）将每一次策略迭代明确解耦为两个独立且协同的数学步骤：(i) **目标构建阶段**（Target Step），在响应单纯形 $\Delta^{K-1}$ 上构建具有局部置信区间约束的显式吉布斯目标分布 $w^\ast$；(ii) **策略投影阶段**（Projection Step），通过最小化选定统计散度 $D(w^\ast \| P_\theta)$ 或 $D(P_\theta \| w^\ast)$，将参数化策略在该单纯形上诱导的列表分布 $P_\theta$ 显式投影到目标分布上。

对于输入提示词 $x$，行为策略 $\pi_b$ 采样生成 $K$ 个响应候选 $\{y_1, \ldots, y_K\}$ 并获得可验证奖励向量 $R = [R_1, \ldots, R_K]^\top$。策略 $\pi_\theta$ 在这组响应上定义的相对偏好表现为响应单纯形上的列表分布 $P_\theta = \text{softmax}(s_\theta)$，其中相对对数几率标量为 $s_{\theta,k} = \log [\pi_\theta(y_k|x) / \pi_b(y_k|x)]$。在目标构建阶段，通过在有限单纯形上求解受控近端目标导出显式目标 $w^\ast$；在投影阶段，选择前向 KL 或逆向 KL 散度计算解析梯度更新策略参数 $\theta$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入提示词与组采样<br/>Prompt x 与 K 个候选响应"] --> B["响应单纯形与列表偏好分布<br/>建立相对几率与 P_theta 归一化"]
    B --> C["单纯形显式吉布斯目标求解<br/>置信区间约束与自适应温度 tau"]
    C --> D["解耦散度精确投影更新<br/>前向KL或逆向KL解析梯度"]
    D --> E["策略参数梯度更新<br/>具备有界、零和与自纠正保障"]
```

### 关键设计

**1. 响应单纯形与列表偏好分布：揭示策略梯度的一阶逆向 KL 本质**

针对传统策略梯度视角割裂各响应之间相对竞争关系的缺陷，LPO 将策略在单提示词下的偏好建模为离散概率单纯形 $\Delta^{K-1} = \{p \in \mathbb{R}^K : p_k \ge 0, \sum_k p_k = 1\}$ 上的列表分布 $P_\theta$。每个分量定义为：
$$P_{\theta,k} = \frac{\exp(s_{\theta,k})}{\sum_{j=1}^K \exp(s_{\theta,j})}, \quad s_{\theta,k} = \log \frac{\pi_\theta(y_k|x)}{\pi_b(y_k|x)}$$
当处于严格在线策略点（$\pi_\theta = \pi_b$）时，所有相对对数几率 $s_{\theta,k} = 0$，列表分布退化为均匀分布 $1/K$。论文从理论上严格证明，对于任意零均值优势向量 $A$（$\sum_k A_k = 0$），标准策略梯度 $g_{\text{PG}} = \frac{1}{K}\sum_k A_k \nabla_\theta \log \pi_\theta(y_k|x)$ 在在线点处严格等价于向隐式目标 $w^\ast = \text{softmax}(A)$ 进行逆向 KL 散度最小化的负梯度：
$$g_{\text{PG}} = -\nabla_\theta D_{\text{KL}}(P_\theta \| w^\ast) \Big|_{\pi_\theta = \pi_b}$$
这表明主流组相对策略梯度本质上是对单纯形上逆向 KL 投影的一阶泰勒近似。在多步离线更新中，策略偏离采样分布产生漂移 $\bar{\delta} = \max_k |\frac{\pi_\theta(y_k|x)}{\pi_b(y_k|x)} - 1|$，两者之间的系数残差以 $\mathcal{O}(\bar{\delta}(1+\|A\|_\infty)/K)$ 线性发散，直接诱发训练不稳定。

**2. 单纯形显式吉布斯目标求解：解析形式与单调提升保证**

为了使隐式目标变为严谨的优化锚点，LPO 在响应单纯形上建立局部近端强化学习目标，最大化预期奖励并施加相对于当前策略 $P_t$ 的 KL 置信区域惩罚：
$$\max_{w \in \Delta^{K-1}} \hat{J}(w) = \sum_{k=1}^K w_k R_k - \tau D_{\text{KL}}(w \| P_t)$$
该受限凹优化问题在单纯形上存在唯一的闭式全局最优解，即列表吉布斯分布：
$$w_k^\ast = \text{softmax}(\phi)_k, \quad \phi_k = \frac{R_k}{\tau} + s_{t,k}$$
其中温度参数 $\tau > 0$ 显式控制目标锐度（$\tau \to 0$ 逼近组内最大奖励独热分布，$\tau \to \infty$ 退化为无信息均匀分布）。在实践中，$\tau$ 可无缝适配现有启发式统计量（例如 GRPO 对应的 $\tau = \sigma_G$，MaxRL 对应的 $\tau = \mu_G$），使其成为受控的置信区域半径。更为重要的是，论文给出了理论单调提升下界：若投影步的全变差距离满足 $\text{TV}(P_{t+1}, w^\ast) \le \epsilon_{\text{proj}}$，则列表奖励增益满足：
$$\hat{R}(P_{t+1}) \ge \hat{R}(P_t) + \tau \big[ D_{\text{KL}}(w^\ast \| P_t) + D_{\text{KL}}(P_t \| w^\ast) \big] - 2 R_{\max} \epsilon_{\text{proj}}$$
其中中括号项为非负的对称杰弗里斯散度（Jeffreys Divergence）。只要投影误差可控，每一次目标构建与投影均能实现列表期望奖励的严格单调上升。

**3. 解耦散度精确投影更新：零和自纠正前向与逆向 KL 机制**

在明确目标 $w^\ast$ 后，优化过程归结为在概率单纯形上最小化散度 $D(w^\ast, P_\theta)$。由于单纯形维数有限且归一化常数完全可知，散度投影可解析执行，摆脱了传统连续动作空间无法精确计算配分函数的局限。LPO 重点实现了两种互补的散度投影变体：
- **前向 KL 投影（$\text{LPO}_{\text{fwd}}$）**：最小化 $D_{\text{KL}}(w^\ast \| P_\theta)$，其参数梯度为：
$$\nabla_\theta \mathcal{L}_{\text{LPO}_{\text{fwd}}} = \sum_{k=1}^K (P_{\theta,k} - w_k^\ast) \nabla_\theta \log \pi_\theta(y_k|x)$$
梯度系数 $c_k^{\text{fwd}} = P_{\theta,k} - w_k^\ast$ 自然具备三大核心性质：(a) **严格有界**：$|c_k^{\text{fwd}}| \le 1$；(b) **严格零和**：$\sum_k c_k^{\text{fwd}} = 0$，充当内置控制变量极大降低方差；(c) **自纠正收敛**：当 $P_\theta \to w^\ast$ 时梯度系数自然衰减至 0。同时，前向 KL 具备模式覆盖（Mode-Coverage）特性：若 $w_k^\ast \ge \alpha$ 且 $D_{\text{KL}} \le D$，则 $P_{\theta,k} > \alpha \exp(-D/\alpha - 1)$，构筑了防止多样性崩塌的天然对数屏障。
- **逆向 KL 投影（$\text{LPO}_{\text{rev}}$）**：最小化 $D_{\text{KL}}(P_\theta \| w^\ast)$，利用相对对数几率差值 $d_k = s_{\theta,k} - \phi_k$ 及其加权期望 $\bar{d} = \sum_j P_{\theta,j} d_j$，其梯度形式为：
$$\nabla_\theta \mathcal{L}_{\text{LPO}_{\text{rev}}} = \sum_{k=1}^K P_{\theta,k} (d_k - \bar{d}) \nabla_\theta \log \pi_\theta(y_k|x)$$
该式内在具备最大熵正则项结构（等价于最大化 $\sum_k P_{\theta,k}\phi_k + H(P_\theta)$），在在线点严格重现策略梯度的基线减除效果，且同样满足零和与自纠正性。

### 损失函数 / 训练策略
训练过程采用标准两阶段循环迭代，不引入任何额外的 Critic 网络或模型前向开销：
1. 采样阶段：使用行为策略 $\pi_b = \pi_{\theta_{\text{old}}}$ 针对每道题采样 $K=8$ 个候选响应并计算可验证奖励 $R_k$。生成温度设为 1.0，关闭显式 KL 惩罚（$\beta = 0$）。
2. 目标构建：根据选定基线的温度方案（例如 $\tau = \sigma_G$ 对应 GRPO）计算目标向量 $w^\ast$。
3. 投影更新：在 $E$ 个内部迭代轮次中，计算前向或逆向 KL 的组内系数 $c_k$，结合 Token 级别的重要性比例截断（$\epsilon = 0.2$）执行反向传播。全局优化器选用 Adam，学习率固定为 $1 \times 10^{-6}$，权重衰减为 0.1。

## 实验关键数据

### 主实验
在数学竞赛基准评测中，针对 Qwen3-1.7B-Base 与 Qwen3-8B-Base 骨干网络，对比三类主流策略梯度基线（GRPO、Dr.GRPO、MaxRL）及其成对温度下的 LPO 变体：

| 模型骨干 | 优化算法 | MATH500 (Avg@1) | OlympiadBench (Avg@1) | Minerva (Avg@4) | AMC23 (Avg@32) | AIME24 (Avg@32) | AIME25 (Avg@32) | 综合 Pass@1 (↑) | 综合 Pass@k (↑) |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | 基模 (Zero-shot) | 52.8 | 21.2 | 21.2 | 30.0 | 3.4 | 3.3 | 22.0 | 40.2 |
| Qwen3-1.7B | GRPO 基线 | 71.4 | 33.5 | 29.8 | 45.4 | 10.8 | 4.2 | 32.5 | 42.1 |
| Qwen3-1.7B | **LPO_fwd (本文)** | 72.0 | **38.1** | 29.9 | **50.1** | 13.2 | **8.6** | **35.3** | **46.1** |
| Qwen3-1.7B | **LPO_rev (本文)** | **73.0** | 37.1 | 29.2 | 47.0 | **13.9** | 9.6 | 35.0 | 42.3 |
| Qwen3-1.7B | Dr.GRPO 基线 | 69.2 | 36.1 | 29.8 | 43.3 | 8.5 | 6.3 | 32.2 | 42.2 |
| Qwen3-1.7B | **LPO_fwd (本文)** | **73.8** | 36.5 | 28.3 | **46.2** | **10.3** | 5.3 | **33.4** | 42.5 |
| Qwen3-1.7B | MaxRL 基线 | 72.6 | 35.3 | 28.6 | 42.4 | 10.6 | 4.8 | 32.4 | 42.8 |
| Qwen3-1.7B | **LPO_fwd (本文)** | 71.8 | **37.5** | **30.5** | **49.9** | **11.8** | **8.5** | **35.0** | **45.6** |
| **Qwen3-8B** | 基模 (Zero-shot) | 68.0 | 33.7 | 31.7 | 46.5 | 12.1 | 7.9 | 33.3 | 50.0 |
| Qwen3-8B | GRPO 基线 | 86.2 | 51.9 | 40.4 | 63.8 | 24.0 | 19.5 | 47.6 | 54.5 |
| Qwen3-8B | **LPO_fwd (本文)** | **86.4** | **55.8** | **42.3** | **69.1** | **29.3** | 19.1 | **50.3** | **58.3** |
| Qwen3-8B | Dr.GRPO 基线 | 85.8 | 54.7 | 42.2 | 67.7 | 24.9 | 19.3 | 49.1 | 60.4 |
| Qwen3-8B | **LPO_fwd (本文)** | **87.4** | 51.6 | **42.6** | **70.2** | **25.6** | **19.8** | **49.5** | 59.4 |
| Qwen3-8B | MaxRL 基线 | 86.4 | 53.6 | 42.6 | 66.0 | 23.9 | 18.9 | 48.6 | 58.2 |
| Qwen3-8B | **LPO_fwd (本文)** | **89.4** | 54.5 | 44.8 | 69.0 | 23.9 | 21.3 | 50.5 | **63.1** |
| Qwen3-8B | **LPO_rev (本文)** | 87.6 | **55.8** | **45.3** | **70.1** | 22.5 | **22.5** | **50.6** | 60.3 |

### 消融实验
在 MATH 数据集（Qwen3-1.7B）上针对列表耦合机制、发散度选择与投影方式进行深入消融对比：

| 实验配置 | 投影机制 | 梯度系数约束特性 | 响应熵动态 | 综合 Pass@1 (Avg) | 综合 Pass@k (Avg) | 机制说明与现象 |
|---|---|---|---|---|---|---|
| **LPO_fwd (完整列表)** | 列表前向 KL 散度 | 零和、严格有界、自纠正 | 维持最高熵与长思维链 | **35.3** | **46.1** | **模式覆盖保障高多样性与鲁棒采样** |
| **LPO_rev (完整列表)** | 列表逆向 KL 散度 | 零和、基线减除、自纠正 | 内在最大熵正则支持 | 35.0 | 42.3 | 精准拟合高奖励模式，Pass@1 提升显著 |
| 点对点前向投影 (Pointwise) | 加权 NLL 交叉熵 | 单边负拉力、无零和控制 | 熵快速塌陷 | 29.8 | 36.4 | 剥离列表归一化导致方差爆炸与训练崩溃 |
| GRPO 原始基线 | 一阶逆向 KL 近似 | 局部零均值、离线漂移 | 熵中度下降 | 32.5 | 42.1 | 依赖截断启发，离线近似误差逐渐累积 |
| 严格单步全在线消融 | 在线逆向 KL 投影 | 单步无离线漂移 | 动态与 GRPO 重合 | 32.7 | 42.2 | 严格实证 Proposition 1 的在线等价性 |

### 关键发现
- **列表归一化是性能增益的绝对基石**：消融实验清晰证明，若保持相同的 Gibbs 目标 $w^\ast$ 但退化为经典强化学习（如 MPO、AWR）中常见的独立点对点（Pointwise）加权似然更新，模型性能剧烈下滑至低于基线。这表明 LPO 的成功并非仅仅源于软目标构造，而是源于单纯形列表归一化所赋予的天然零和控制变量和双边对抗拉力。
- **发散度解耦带来显著的多样性分化**：$\text{LPO}_{\text{fwd}}$ 凭借其模式覆盖（Mode-Coverage）特性，在 15 个评测场景中的 13 个取得了显著高于逆向 KL 的 Pass@k 指标，且在训练轨迹中始终维持更高的响应熵（Response Entropy）和更长的推理链长度，强力克服了 RLVR 过程中的熵崩溃难题；而 $\text{LPO}_{\text{rev}}$ 则展现出更为进取的单一模式挖掘能力。
- **卓越的小样本与极端规模扩展性**：在组大小 $K \in \{2, 4, 8, 16, 32\}$ 的扩展实验中，LPO 在极小组规模（如 $K=2, 4$）下的优势尤为剧烈；在 53k 规模的 Polaris 数据集和 14B 参数模型上，$\text{LPO}_{\text{fwd}}$ 仅用 70 步便追平了 GRPO 在 200 步达到的峰值性能，展现出大幅跃升的样本利用效率。

## 亮点与洞察
- **重构了组相对策略梯度的几何认知**：首次用统一的数学语言证明了 GRPO、Dr.GRPO、MaxRL 以及 DAPO 等算法在本质上均是对响应单纯形上逆向 KL 投影的一阶近似，并将纷繁复杂的优势函数归一化技巧还原为纯粹的“目标温度调度参数”。
- **完全解耦目标与投影的算法自由度**：打破了策略梯度与逆向 KL 的传统绑定枷锁，由于单纯形上配分函数有限且解析可知，使得前向 KL 这一此前难以在策略梯度中高效实现的高阶散度成为可能，并被实验证明在推理多样性保持上表现非凡。
- **零成本的工程即插即用性**：梯度公式极其简洁优雅，前向 KL 仅需计算单纯形概率差值 $P_{\theta,k} - w_k^\ast$ 并加权反向传播，不需要任何额外的神经网络前向或值网络更新，能无缝嵌入现有的开源强化学习框架（如 verl）。

## 局限与展望
- **序列级粒度的信用分配局限**：目前的 LPO 公式建立在完整的序列级（Sequence-level）响应偏好上，尚未将显式目标投影机制细化到过程级验证或逐步（Step-level / Token-level）推理树的节点探索上。
- **散度设计空间的探索尚处早期**：本文重点验证了前向与逆向 KL 散度，尚未系统发掘更广泛的 $f$-散度（如 Jensen-Shannon 散度、Rényi 散度或 Wasserstein 几何距离）在复杂长程多轮推理任务中的潜力。
- **非分布（OOD）迁移的方差仍待克服**：在仅于数学题目上训练后向通用推理（如 ARC-c、GPQA）进行迁移时，不同散度变体展现出了任务特异的波动性，表明未来仍需探索多领域混合或跨领域温度自适应机制。

## 相关工作与启发
- **vs GRPO / Dr.GRPO / MaxRL**: 传统组级方法通过手工设计不同的优势居中与方差缩放机制构造伪优势，其本质是一阶逆向 KL 近似；LPO 将其统一为单纯形上的显式温度设计 $\tau$，并通过解析列表发散度最小化直接消除离线近似漂移。
- **vs MPO / AWR**: 经典连续动作空间概率推断强化学习采用点对点加权极大似然更新，单向提升概率且缺乏响应间竞争；LPO 利用有限响应单纯形结构，导出具有双边拉力、零和有界的列表耦合梯度。
- **vs DPO / LiPO**: DPO 侧重于离线离散偏好对比，在 $K=2$ 时 LPO 的前向形式在数学上可特化为软标签成对交叉熵；相比基于 Plackett-Luce 排序假定的 LiPO，LPO 直接服务于在线验证性奖励（RLVR），无需人工偏好数据假设。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示组相对策略梯度的单纯形目标投影几何本质，并成功解耦目标构建与列表散度投影。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖数学、代码、逻辑及多模态几何，跨越 1.5B 到 14B 参数及 4 大模型家族，理论推导与动态监测严密闭环。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑推进严谨清晰，数学表达简洁优美，从几何直觉到定理推导层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为大模型后训练推理强化学习提供了极具说服力的统一理论框架与高实用性的无损替代方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Scaf-GRPO: Scaffolded Group Relative Policy Optimization for Enhancing LLM Reasoning](../../ICLR2026/llm_reasoning/scaf-grpo_scaffolded_group_relative_policy_optimization_for_enhancing_llm_reason.md)
- [\[ICLR 2026\] HiPO: Self-Hint Policy Optimization for RLVR](../../ICLR2026/llm_reasoning/hipo_self-hint_policy_optimization_for_rlvr.md)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://papernotes.org/NeurIPS2026/llm_reasoning/advancing_entropy_level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[NeurIPS 2026\] Rationale-Guided Policy Optimization: Learning to Reason with Adaptive Rationale Scaffolding](https://papernotes.org/NeurIPS2026/llm_reasoning/rationale_guided_policy_optimization_learning_to_reason_with_adaptive_r/)
- [\[NeurIPS 2026\] Parameter Exploration for RLVR via Variational Learning](https://papernotes.org/NeurIPS2026/llm_reasoning/parameter_exploration_for_rlvr_via_variational_learning/)

</div>

<!-- RELATED:END -->
