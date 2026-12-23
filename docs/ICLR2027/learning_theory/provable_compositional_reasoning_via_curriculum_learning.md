---
title: >-
  [论文解读] Provable Compositional Reasoning via Curriculum Learning
description: >-
  [ICLR 2027][学习理论][课程学习] 本文以半自动机（semiautomata）模拟为理论模型，提出基于多尺度 Boosting 与逆向采样（inverted sampling）的自生成组合课程算法 `AutoLearn` 及其强化学习版本 `AutoLearn.RL`，在交互式思维链监督（iSFT）中将监督查询复杂度从线性 $\Omega(T)$ 降至亚多项式 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$，并在可验证奖励强化学习（RLVR）中将参考模型的覆盖度需求从全长 $T$ 指数级放宽至短块长度 $B \ll T$。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "课程学习"
  - "组合泛化"
  - "半自动机"
  - "思维链推理"
  - "多尺度 Boosting"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Provable Compositional Reasoning via Curriculum Learning

**会议**: ICLR 2027  
**arXiv**: [2606.27721](https://arxiv.org/abs/2606.27721)  
**OpenReview**: [https://openreview.net/forum?id=bm3NOmiwlx](https://openreview.net/forum?id=bm3NOmiwlx)  
**领域**: 学习理论  
**关键词**: 课程学习, 组合泛化, 半自动机, 思维链推理, 多尺度 Boosting  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/](https://papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/)  

## 一句话总结
本文以半自动机（semiautomata）模拟为理论模型，提出基于多尺度 Boosting 与逆向采样（inverted sampling）的自生成组合课程算法 `AutoLearn` 及其强化学习版本 `AutoLearn.RL`，在交互式思维链监督（iSFT）中将监督查询复杂度从线性 $\Omega(T)$ 降至亚多项式 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$，并在可验证奖励强化学习（RLVR）中将参考模型的覆盖度需求从全长 $T$ 指数级放宽至短块长度 $B \ll T$。

## 研究背景与动机
思维链（chain-of-thought, CoT）推理大幅提升了大语言模型解决复杂问题的能力，其背后的关键机制之一是组合泛化——通过组合简单子问题的解来攻克更长的复杂任务。近年来大量经验工作表明，课程学习（尤其是模型依据自身表现动态构造子问题的自生成课程，autocurriculum）能够显著激发推理模型的组合泛化能力。然而，在学习理论层面，自生成课程究竟在何时、以何种机制以及能在多大程度上超越非课程基线，此前仍缺乏严谨的刻画。该系列第一篇工作（Rajaraman et al., 2026）证明了基于 Boosting 思想自适应挑选难题可以改善监督微调与强化学习的样本效率，但并未回答更具挑战性的问题：当目标任务远远超出模型基础能力时，学习者应如何主动拆解并构造更短的子问题来习得长程组合推理？

在直接学习长程序列推理时，无论采用哪种非课程方案都会遭遇严重瓶颈。以长度为 $T$ 的顺序计算为例，若采用完整思维链监督（Full-CoT SFT），每条样本都需标注全部 $T$ 个中间状态，导致总监督查询复杂度存在 $\Omega(dT)$ 下界；若改为只标注最终答案的端到端学习，虽然单条样本仅需 1 次查询，但缺乏中间状态锚定会使样本复杂度同样退化为 $\Omega(dT/\varepsilon)$，且在标准密码学假设下计算不可行。在可验证奖励强化学习（RLVR，如 GRPO 类方法）中，矛盾则体现为覆盖度（coverage）的指数崩塌：如果预训练参考模型 $\pi^{\mathrm{ref}}$ 仅能在短块长度 $B \ll T$ 上以常数概率生成正确解，那么直接将其外推到全长 $T$ 时，整条轨迹的成功概率会按 $(C_{\texttt{seq}}^{(B)})^{-T/B}$ 指数衰减，使朴素 RLVR 陷入极高的采样成本。

本文选取半自动机模拟（预测未知马尔可夫平稳转移函数 $\pi^\star: S \times \Sigma \to S$ 运行 $T$ 步后的终态，涵盖模运算、群乘积、有限域线性递推与正则语言识别）作为理论试金石，利用马尔可夫结构将长序列任意切分为自洽的短子问题。**核心 idea：将递归复合（composition）与多尺度 Boosting 结合，并引入逆向采样克服边际混合分布的采样瓶颈，使学习者能够自顶向下递归构造短程子问题课程、在底层用标准次状态预测或短块 RLVR 训练弱学习器，再自底向上逐级投票聚合与复合，从而在 iSFT 中突破 $\Omega(T)$ 监督壁垒并在 RLVR 中实现从短块 $B$ 到全长 $T$ 的覆盖度扩张（coverage expansion）。**

## 方法详解

### 整体框架
给定目标分布 $\rho$ 上的长度为 $T$ 的半自动机实例 $\bm{x} = (s_0, \bm{w}_{1:T})$，学习者需在假设类 $\Pi$（Natarajan 维数为 $d$）的基础上输出终态预测器 $\widehat{\pi}$。整个框架采用树状递归结构：自顶向下逐层把长序列按分解因子 $L_h$ 切分成短子实例，再借助逆向采样根据当前集成的错误情况筛选出最具信息量的“难子块”喂给下一层；抵达最底层后调用基础学习器训练弱模型，最后自底向上通过多数投票（plurality vote）降低误差并执行 $L_h$ 折复合恢复长序列预测。在 iSFT 设定下，算法 `AutoLearn` 递归 $H = \sqrt{\log_2 T}$ 层直达长度为 1 的单步转移，由标准次状态预测（ERM）求解；在 RLVR 设定下，算法 `AutoLearn.RL` 采用单层分解（$H=1, L_{1/2}=T/B$），以短块长度 $B$ 为底层，用“猜测-验证”（`GuessAndCheck`）模拟中间状态查询，并调用 `RLFineTune` 在长度 $B$ 上微调弱参考模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长度 T 实例 x ~ rho"] --> B["多尺度 Boosting 与递归复合<br/>自顶向下按 L_h 逐层分解"]
    B --> C["逆向采样 InvSampling<br/>切分 L_h 块并先独立过滤再随机择一"]
    C -->|iSFT: 递归至长度 1| D["底层次状态预测 Base<br/>单步 ERM 弱学习器"]
    C -->|RLVR: 分解至短块 B| E["猜测-验证与覆盖度扩张<br/>GuessAndCheck + 短块 RLFineTune"]
    D --> F["自底向上多数投票 + L_h 折复合"]
    E --> F
    F --> G["高准确率长度 T 终态预测器"]
```

### 关键设计

**1. 多尺度 Boosting 与递归复合：以树状递归打破长度-精度权衡**

单纯依赖复合无法打破 $\Omega(T)$ 壁垒：若将一个长度为 $\tau = T/L$ 的短程模型复合 $L$ 次以求解长度 $T$ 的实例，由联合界（union bound）可知，为保证最终误差不超过 $1/4$，短程模型在各分段均匀混合分布 $\overline{\rho}$ 上的误差必须压低至 $\varepsilon_0 = 1/(4L)$。若直接用完整思维链监督训练单步模型至 $1/(4T)$ 误差，样本与查询复杂度仍会退化回 $\Theta(dT)$。引入单层 Boosting 可以先把误差要求从多项式 $1/\varepsilon_0$ 降为对数级 $\log(1/\varepsilon_0)$ 个弱学习器，在取最优块长 $\tau = \sqrt{T}$ 时得到 $\widetilde{\mathcal{O}}(d\sqrt{T})$ 的亚线性复杂度，但依然是 $T$ 的多项式。

`AutoLearn`（Algorithm 1 & 2）将“Boosting + 复合”递归展开到 $2H+1$ 个半整数深度（$h = H+\frac{1}{2}, H, H-\frac{1}{2}, \dots, 0$），形成多尺度 Boosting 树。在每个整数层 $h$，算法同时执行分解与 Boosting，令分解因子 $L_h = L = 2^{\sqrt{\log_2 T}}$、分支数 $k_h = \Theta(\log L)$，把长度 $\tau_h$ 的任务拆为 $L$ 段长度 $\tau_h/L$ 的子任务，将训练出的 $k_h$ 个子模型做多数投票后再 $L$ 折复合；在半整数层 $h+\frac{1}{2}$ 则令 $L_h = 1$ 仅做纯 Boosting，用来在每层复合前吸收近似采样的误差或最终把误差压至目标 $\varepsilon$。当 $H = \sqrt{\log_2 T}$ 时，底层 $h=0$ 恰好降为长度为 1 的单步转移 $(s, w) \mapsto \pi^\star(s, w)$，直接交给任意满足泛化弱学习条件的 `Base`（例如 0-1 损失 ERM）完成，从而在查询复杂度 $LH \cdot d(\log L)^{\mathcal{O}(H)}$ 中平衡掉 $L$ 与 $(\log L)^{\mathcal{O}(H)}$ 两项，得到亚多项式级 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ 复杂度。

**2. 逆向采样（InvSampling）：绕开边际混合采样下界，消除递归样本爆炸**

多尺度递归能否成功，取决于单层递归的样本复杂度能否做到几乎与块数 $L$ 无关（即 $\widetilde{\mathcal{O}}(d)$ 而非 $\widetilde{\mathcal{O}}(dL)$）。在标准 Boosting 中，第 $j$ 轮弱学习器需要在重加权后的边际混合分布 $\overline{\rho}_j(\cdot) \propto \frac{1}{L}\sum_{i=0}^{L-1}\rho_{\tau i+1:\tau(i+1)}(\cdot) w_j(\cdot)$ 上采样，其中权重 $w_j(\bm{x}) = \alpha^{j,k}_{\mathrm{rank}_j(\bm{x})}$ 由前 $j-1$ 个模型在 $\bm{x}$ 上预测正确的个数 $\mathrm{rank}_j(\bm{x})$ 通过 Boosting 势函数递归决定。若按传统拒绝采样“先从 $L$ 个子块中随机挑 1 块，再以概率 $w_j(\bm{x}^i)/\|w_j\|_\infty$ 决定是否接受”，其余 $L-1$ 个子块会被白白丢弃，导致每层采样都需要 $\Omega(L)$ 倍样本；多层递归下顶层样本需求会膨胀至 $d/\varepsilon_0^H$，使总复杂度重新坍缩回 $\widetilde{\Theta}(d\sqrt{T})$。更棘手的是，当同一条长序列切出的 $L$ 个子块高度相关时，作者证明（Example 5.3 与 Lemma 5.2）任何试图在总变差距离（TV distance）内逼近真实重加权混合分布 $\nu$ 的算法，在最坏情况下都必然需要 $\Omega(\mathrm{poly}(L))$ 样本。

`InvSampling`（Algorithm 3）通过“颠倒顺序 + 放宽逼近准则”巧妙绕开了这一下界。对于每条输入实例，算法先调用 `Split` 标注全部 $L$ 个分界状态得到 $L$ 个子块，然后**先**对这 $L$ 个子块各自独立执行拒绝采样形成候选集 $\mathcal{I}$，**再**从非空的 $\mathcal{I}$ 中均匀随机抽取唯一 1 个子块输出（从而严格保持不同顶层样本输出的独立性，使底层仍可直接调用 i.i.d. 学习器）。虽然这样采出的分布 $\widehat{\nu}$ 在 TV 距离上可能远离原始目标 $\nu$，但作者证明存在一个高概率事件 $\mathcal{K}$（满足 $\Pr((X, \bm{\eta}) \in \mathcal{K}) \geqslant 1 - c$），使得以 $\mathcal{K}$ 为条件后的重加权边际混合分布 $\nu_{\mathcal{K}}$ 与 $\widehat{\nu}$ 之间满足对数级密度比上界：

$$\left\|\frac{\nu_{\mathcal{K}}(\cdot)}{\widehat{\nu}(\cdot)}\right\|_{\infty} \leqslant \mathcal{O}\big(c^{-1}\log(L)\big)$$

在 Boosting 的势函数分析中，将每轮补事件 $\mathcal{K}_j^c$ 的小概率质量统一计入总误差预算（令 $c \leqslant 1/(8k)$ 使并集概率不超过 $1/8$），即可证明在 $\widehat{\nu}$ 上训练弱学习器依然足以驱动集成误差下降。由此每层样本膨胀从 $\mathrm{poly}(L)$ 骤降至 $\mathrm{polylog}(L)$，真正打通了 $H = \sqrt{\log_2 T}$ 层的深度递归。

**3. 猜测-验证与覆盖度扩张（AutoLearn.RL）：用短块参考模型与结果验证器替代 iCoT**

在 RLVR 设定中，学习者没有能直接返回正确中间状态的 $\texttt{iCoT}$ 预言机，仅拥有在短块长度 $B \ll T$ 上具备结果覆盖度 $C_{\texttt{ans}}^{(B)}$ 与序列覆盖度 $C_{\texttt{seq}}^{(B)}$ 的弱参考模型 $\pi^{\mathrm{ref}}$，以及只返回 0/1 对错的结果验证器 $\mathcal{V}$。`AutoLearn.RL`（Algorithm 6）复用 `AutoLearn` 的外层课程框架但将深度固定为 $H=1$：顶层 $h=1$ 设 $L_1=1, k_1 = \Theta(\log(1/\varepsilon))$ 负责把长度 $T$ 的常数误差压至 $\varepsilon$；中层 $h=\frac{1}{2}$ 设 $L_{1/2}=T/B, k_{1/2} = \Theta(\log(T/B))$ 负责将长度为 $B$ 的弱模型投票并复合为长度 $T$ 的常数误差模型；底层 $h=0$ 直接用 `RLFineTune`（Algorithm 5）在长度 $B$ 的子问题上通过拒绝采样与过滤式 ERM 锐化 $\pi^{\mathrm{ref}}$。

为了让外层课程在没有 $\texttt{iCoT}$ 的情况下照常运行，算法引入 `GuessAndCheck` 过程来模拟分界状态查询与排名计算：给定长度为 $T$ 的输入，按顺序逐个处理 $T/B$ 个长度为 $B$ 的块，在当前块内重复从 $\pi^{\mathrm{ref}}$ 采样至多 $\mathcal{O}(C_{\texttt{ans}}^{(B)}\log(L/\delta'))$ 次并用 $\mathcal{V}$ 验证终态，一旦命中便将其作为下一块的起始状态。这一过程不需要块内所有中间步骤都正确（仅依赖更弱的结果覆盖度 $C_{\texttt{ans}}^{(B)}$），也不要求 $\pi^{\mathrm{ref}}$ 能一次走完长度 $T$，从而把参考模型的覆盖度从短块 $B$ 逐级扩张至全长 $T$，并将覆盖度依赖完全隔离在几乎与 $\varepsilon^{-1}$ 无关的预热项（burn-in cost）中。

**4. 在线错误界与随机转移扩展：刻画对数 $T$ 依赖的边界条件**

针对 `AutoLearn` 在 iSFT 中获得的 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ 是否能进一步收紧到 $\mathrm{polylog}(T)$，本文在讨论部分给出了一条清晰分界线。如果假设类 $\Pi$ 不仅满足 i.i.d. 可学习（有限 Natarajan 维数），还满足更强的有限错误界（finite mistake bound $M^\star$，等价于有限 Littlestone 维数），则可通过结合在线学习算法与二分定位首次出错位置的算法 `AutoLearn_on`（Algorithm 10），在 $\Theta(M^\star \varepsilon^{-1})$ 样本复杂度与 $\Theta(M^\star \varepsilon^{-1}\log T)$ 查询复杂度内学会半自动机（Theorem 6.4）。此外，作者通过 KL 散度链式法则证明（Proposition 6.1），对于随机马尔可夫转移函数，在正向 KL 目标下组合误差同样满足线性上界 $L \cdot \mathbb{E}_{\overline{\rho}}[D_{\mathrm{KL}}]$，指明了向随机生成模型推广的可能路径。

### 损失函数 / 训练策略
本工作为纯理论算法分析，核心训练原语与调度超参如下：

- **iSFT 底层目标（`NTP` / `Base`）**：在底层 $h=0$ 收集到的独立单步转移样本 $D = \{(s_i, w_i) \mapsto \pi^\star(s_i, w_i)\}_{i=1}^n$ 上最小化 0-1 次状态预测经验风险 $\frac{1}{n}\sum_{i=1}^n \mathbb{I}(\widehat{\pi}(s_i, w_i) \neq \pi^\star(s_i, w_i)) = 0$。分解与分支调度设为 $H = \sqrt{\log_2 T}$，整数层 $L_h = L = 2^{\sqrt{\log_2 T}}$、$k_h = C\log L$，中间半整数层 $L_{h+1/2} = 1$、$k_{h+1/2} = C\log\log T$，顶层 $k_{H+1/2} = C\log(1/\varepsilon)\log\log(1/\varepsilon)$，底层失败概率 $\delta_0 = \delta / h_\varepsilon(T)$。当 $\sqrt{\log_2 T} \notin \mathbb{N}$ 时，通过增广状态空间 $S' = S \times [T]$ 记录时间步即可将 $T$ 补齐至 $[T, 2T^2]$ 内的 $T' = 2^{m^2}$ 而不改变可学习性。
- **RLVR 底层目标（`RLFineTune`）**：对每条长度为 $B$ 的子实例采样 $m = C_{\texttt{seq}}^{(B)}\log(4nC_{\texttt{seq}}^{(B)}/\delta)$ 条轨迹并去重，保留通过验证器且参考概率不低于 $(C_{\texttt{seq}}^{(B)})^{-1}$ 的候选集 $\widetilde{D}_i$，在 $\Pi$ 中最小化集合一致性损失 $\mathcal{L}(\pi; D_{\mathrm{input}}) = \frac{1}{n}\sum_{i=1}^n \mathbb{I}(\pi_{1:B}(\bm{x}^i) \notin \widetilde{D}_i)$。外层调度为 $(L_{1/2}, L_1) = (T/B, 1)$ 与 $(k_{1/2}, k_1) = (C\log(T/B), C\log(1/\varepsilon))$。

## 实验关键数据
本文为一篇纯学习理论论文，未包含实证基准测试；下面用两张理论结果对照表分别汇总主定理与基线的复杂度对比，以及递归深度、采样策略和具体半自动机族上的结构分析。

### 主实验

| 设定与算法 | 样本复杂度 $n_{\texttt{sample}}$ | 查询复杂度 $n_{\texttt{query}}$ | 生成计算代价 $n_{\texttt{comp}}$ / 关键依赖 | 核心结论 |
|------------|----------------------------------|---------------------------------|----------------------------------------------|----------|
| iSFT：Full-CoT SFT（Prop. 3.7） | $\Omega(d)$ | $\Omega(dT)$（即使常数误差） | 需标注每条样本全部 $T$ 步 | 线性 $T$ 监督壁垒 |
| iSFT：Part I 自适应挑题 SFT | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}(d/\varepsilon + dT)$ | 将 $T$ 推入预热项 | 仍受线性 $\Omega(dT)$ 制约 |
| iSFT：端到端终态学习（Prop. 3.9） | $\Omega\big((dT + \log(1/\delta))/\varepsilon\big)$ | $\Omega\big((dT + \log(1/\delta))/\varepsilon\big)$ | 密码学假设下计算不可行 | 统计与计算双重瓶颈 |
| iSFT：**AutoLearn**（Thm. 2.7 / 3.4） | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d\log(\|S\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d\log(\|S\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | 高效归约至 `NTP` 预言机 | **亚多项式 $T$**，打破 $\Omega(T)$ 壁垒 |
| iSFT：在线错误界 `AutoLearn_on`（Thm. 6.4） | $\Theta(M^\star / \varepsilon)$ | $\Theta(M^\star \log(T) / \varepsilon)$ | 需 $\Pi$ 具有限错误界 $M^\star$ | 更强假设下达对数 $\log T$ |
| RLVR：朴素 `RLFineTune` / GRPO | $\widetilde{\mathcal{O}}(d C_{\texttt{seq}}^{(T)} / \varepsilon)$ | $\widetilde{\mathcal{O}}(d C_{\texttt{seq}}^{(T)} / \varepsilon)$ | 依赖全长覆盖 $C_{\texttt{seq}}^{(T)} \le (C_{\texttt{seq}}^{(B)})^{T/B}$ | 随块数 $T/B$ 指数爆炸 |
| RLVR：Part I 自适应挑题 RL | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}(d/\varepsilon + d C_{\texttt{seq}}^{(T)})$ | $\widetilde{\mathcal{O}}(dT/\varepsilon + dT C_{\texttt{seq}}^{(T)})$ | 仍依赖全长覆盖 $C_{\texttt{seq}}^{(T)}$ |
| RLVR：**AutoLearn.RL**（Thm. 2.12 / 4.2） | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}\!\left(\frac{d}{\varepsilon}\right) + \widetilde{\mathcal{O}}\!\left(\frac{T}{B} d C_{\texttt{ans}}^{(B)} + d C_{\texttt{seq}}^{(B)}\right)$ | $\widetilde{\mathcal{O}}\!\left(\frac{dT}{\varepsilon}\right) + \widetilde{\mathcal{O}}\!\left(dT C_{\texttt{ans}}^{(B)} + dB C_{\texttt{seq}}^{(B)}\right)$ | **短块 $B$ 覆盖度扩张至 $T$** |

### 消融实验

| 结构配置 / 任务实例化 | 样本复杂度（常数误差 / 目标 $\varepsilon$） | 查询复杂度 | 说明 |
|----------------------|---------------------------------------------|------------|------|
| 单层递归（$H=1$）+ 传统拒绝采样 | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | 最优块长 $\tau=\sqrt{T}$，已优于 $\Omega(dT)$ 但仍为多项式 |
| 多层递归（$H=\sqrt{\log_2 T}$）+ 传统拒绝采样 | $\widetilde{\mathcal{O}}(d/\varepsilon_0^H)$ | $\widetilde{\Theta}(d\sqrt{T})$ | 每层 $L$ 倍样本爆炸抵消递归收益，无法突破 $\sqrt{T}$ |
| 单层递归（$H=1$）+ 逆向采样 `InvSampling` | $\widetilde{\mathcal{O}}(d)$ | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | 消除样本侧的 $L$ 依赖，验证逆向采样的核心作用 |
| 多层递归（$H=\sqrt{\log_2 T}$）+ 逆向采样（**完整 AutoLearn**） | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot d$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot d$ | 平衡 $L=2^{\sqrt{\log_2 T}}$ 与 $(\log L)^{\mathcal{O}(H)}$ 达成亚多项式 |
| 实例化：正则语言 $\texttt{RE}_k(\Sigma)$（字母表长度 $k$） | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{k\log(\|\Sigma\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | 同左 | 状态数 $\|S\|=2^{\Theta(k)}$，复杂度仅随 $k$ 线性增长 |
| 实例化：有限域线性递推 $\mathbb{F}_q^d$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d^2\log(q)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | 同左 | 状态数 $\|S\|=q^d$，复杂度仅随 $d^2\log q$ 多项式增长 |

### 关键发现
- **逆向采样是深度递归得以生效的决定性组件**：从结构消融可见，仅靠多层递归而不改采样策略，传统拒绝采样会在每层引入 $\Omega(L)$ 的样本膨胀，最终最优调参仍停留在 $\widetilde{\Theta}(d\sqrt{T})$；引入 `InvSampling` 将单层样本开销压至 $\mathrm{polylog}(L)$ 后，深度递归才真正释放出 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ 的亚多项式优势。
- **RLVR 中的覆盖度与目标精度实现彻底解耦**：`AutoLearn.RL` 的查询与计算代价均裂解为与 $1/\varepsilon$ 成正比的主项（仅反映学习 $\Pi$ 到精度 $1-\varepsilon$ 的不可约成本）和承载全部覆盖度依赖的预热项，且预热项中较大的序列覆盖度 $C_{\texttt{seq}}^{(B)}$ 仅乘以短块长 $B$，乘以全长 $T$ 的只是较弱的结果覆盖度 $C_{\texttt{ans}}^{(B)}$。
- **iSFT 预言机在典型代数/语言任务中具有并行计算合理性**：对于模运算、群乘积、有限域线性递推和正则语言，利用分治并行计算可在 $\mathcal{O}(\log t)$ 并行时间内求出第 $t$ 步状态，远快于逐步模拟整条长度为 $t$ 的思维链，说明单状态查询作为单位代价具备实际意义。

## 亮点与洞察
- **“先全块过滤、再随机择一”的逆向采样及其条件密度比分析**：作者先通过反例严格证明在 TV 距离下逼近相关边际混合分布存在 $\Omega(\mathrm{poly}(L))$ 不可逾越的下界，再果断放弃 TV 逼近、转而证明存在高概率事件 $\mathcal{K}$ 使条件化后的密度比仅有 $\mathcal{O}(c^{-1}\log L)$，既保持了跨样本独立性又精准匹配 Boosting 势函数分析的容错空间。这一“采样重加权边际混合分布”抽象问题本身具有独立于课程学习的理论价值。
- **用自生成课程严格刻画“覆盖度扩张”现象**：RLVR 理论长期受限于参考模型在目标长序列上必须具备非平凡覆盖度的强假设；本文首次在可证明的意义上展示了如何通过分块组合与 `GuessAndCheck` 将短程能力逐级放大为长程能力，从理论上解释了推理模型训练中“短题练熟后向长题外推”的机制。
- **向实际长思维链训练的迁移思路**：虽然算法形式上依赖显式树状递归与多数投票，但核心启示可以直接迁移到实用 LLM 后训练——在具备可验证中间检查点（如代码单元测试、形式化证明子目标、多步数学子结论）的任务中，按模型当前失败位置动态切分并优先重采样出错片段，比全轨迹 SFT 或全长 RL rollout 能指数级节省探索与标注成本。

## 局限与展望
- **强马尔可夫与确定性假设**：本文要求底层转移 $\pi^\star$ 以及所学模型均满足马尔可夫平稳性且为确定性映射，排除了可关注全部历史上下文的 Transformer 以及随机语言模型。尽管把“状态”解释为定长注意力窗口（token block）可在一定程度上缓解马尔可夫限制，但如何推广到非马尔可夫模型与一般随机转移（如超越正向 KL 链式法则）仍是未解难题。
- **未涉及实证验证与实用神经网络实现**：论文完全聚焦于统计与计算复杂度上界，`AutoLearn` 生成的最终模型是一个深度为 $H$、分支数为 $k_h$ 的多层投票与复合树而非单一端到端神经网络；如何在参数共享的单个大模型中通过课程数据配比或蒸馏实现同等的组合泛化，有待后续实证与算法工作衔接。
- **iSFT 中 $T$ 依赖的最优性尚未封口**：在仅假设有限 Natarajan 维数时，本文达到的 $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ 介于 $\mathrm{polylog}(T)$ 与 $T^{o(1)}$ 之间，而有限错误界（Littlestone 维数）下可达 $\mathcal{O}(\log T)$；在一般 i.i.d. 可学习设定下是否存在超越 $\mathrm{polylog}(T)$ 的统计或计算下界，是极具吸引力的开放问题。

## 相关工作与启发
- **vs Part I（Rajaraman et al., 2026）**：Part I 在一般非马尔可夫自回归设定下，用基于 Boosting 的自适应挑题（只选难题、不拆短题）将 SFT 查询复杂度降为 $\widetilde{\mathcal{O}}(d/\varepsilon + dT)$、RLVR 代价降为 $\widetilde{\mathcal{O}}(dT/\varepsilon + dT C_{\texttt{seq}}^{(T)})$；本文在此基础上利用半自动机的马尔可夫组合结构引入长度分解与多尺度递归，将 iSFT 对 $T$ 的依赖从线性压至亚多项式，并将 RLVR 的覆盖度需求从全长 $T$ 放宽至短块 $B$（当 $B=T$ 时退化回 Part I）。
- **vs 思维链泛化理论（Joshi et al., 2025）**：Joshi et al. 系统刻画了完整 CoT 监督与端到端终态学习的统计与计算分离，给出端到端学习的 $\Omega(dT/\varepsilon)$ 下界与计算困难性；本文在此之上证明，只要允许交互式选择监督位置并结合组合课程，就能同时超越完整 CoT 监督（避免 $\Omega(T)$ 标注）与端到端学习（避免样本爆炸与计算不可行）。
- **vs 经典自动机学习（Angluin, 1987; Angluin et al., 2009; Giapitzakis et al., 2025）**：经典 $L^\star$ 及后续自动机学习大多关注仅观察接受/拒绝二元判定的有限状态表征（状态空间显式枚举），而本文在允许极大状态空间（如 $|S|=2^{\Theta(k)}$ 或 $q^d$）的函数逼近设定下，以 Natarajan 维数刻画 PAC 泛化并打通了现代 SFT/RLVR 推理范式。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在严格学习理论框架下证明自生成组合课程可实现亚多项式 $T$ 监督复杂度与短块到长序列的 RLVR 覆盖度扩张，逆向采样技术尤为精巧。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论论文，定理证明、下界对照、消融式层级分析与多类半自动机实例化非常完备，但缺少合成或真实任务的数值实验呼应。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、结构层层递进，Section 5 从单层预热到采样下界再到逆向采样与多层递归的讲解极易跟随。
- 价值: ⭐⭐⭐⭐⭐ 为当前大语言模型推理中的课程学习与 RLVR 长度外推提供了坚实的理论基石，且逆向采样引理具有广泛的潜在复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Compositional Generalization in Autoregressive Models via Logit Composition](compositional_generalization_in_autoregressive_models_via_logit_composition.md)
- [\[ICML 2026\] Formalizing Learning from Language Feedback with Provable Guarantees](../../ICML2026/learning_theory/formalizing_learning_from_language_feedback_with_provable_guarantees.md)
- [\[ICLR 2026\] Characterizing Pattern Matching and Its Limits on Compositional Task Structures](../../ICLR2026/learning_theory/characterizing_pattern_matching_and_its_limits_on_compositional_task_structures.md)
- [\[ICLR 2026\] Provable Separations between Memorization and Generalization in Diffusion Models](../../ICLR2026/learning_theory/provable_separations_between_memorization_and_generalization_in_diffusion_models.md)
- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)

</div>

<!-- RELATED:END -->
