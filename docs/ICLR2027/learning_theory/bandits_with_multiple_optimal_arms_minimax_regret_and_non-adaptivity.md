---
title: >-
  [论文解读] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity
description: >-
  [ICLR 2027][学习理论][多臂老虎机] 本文针对含 $A$ 个最优臂的 $K$ 臂多臂老虎机问题，通过精细化子采样分析与基于全等参考实例的乘性测度变换下界，在全区间 $1\le A\le K-1$ 内刻画了 $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ 的近极小极大遗憾，并证明了突破 $A+B\le K$ 限制的跨区间自适应性同样不可能。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "多臂老虎机"
  - "多最优臂"
  - "极小极大遗憾"
  - "非自适应性"
  - "乘性测度变换"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity

**会议**: ICLR 2027  
**arXiv**: [2609.38659](https://arxiv.org/abs/2609.38659)  
**OpenReview**: [https://openreview.net/forum?id=ImZpSvoiEO](https://openreview.net/forum?id=ImZpSvoiEO)  
**领域**: 学习理论  
**关键词**: 多臂老虎机, 多最优臂, 极小极大遗憾, 非自适应性, 乘性测度变换  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/](https://papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/)  

## 一句话总结
本文针对含 $A$ 个最优臂的 $K$ 臂多臂老虎机问题，通过精细化子采样分析与基于全等参考实例的乘性测度变换下界，在全区间 $1\le A\le K-1$ 内刻画了 $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ 的近极小极大遗憾，并证明了突破 $A+B\le K$ 限制的跨区间自适应性同样不可能。

## 研究背景与动机
在代码生成、数学求解、优质推荐等现实序贯决策任务中，往往存在多个等价或同样令人满意的最优解，这自然对应于含有多个最优臂的 $K$ 臂多臂老虎机（Multi-Armed Bandit, MAB）模型。经典单最优臂理论给出的最坏情况遗憾 $\Theta(\sqrt{KT})$（当 $T\ge K$ 时）完全无法刻画多个最优臂带来的样本效率红利。为利用最优臂的充裕性，先前工作（Zhu & Nowak, 2020; De Heide et al., 2021）提出了子采样框架（如 SMOSS）：先均匀无放回地抽取规模约为 $O(K/A)$ 的候选子集，再在子集上运行极小极大最优的老虎机算法（如 MOSS），从而将期望遗憾降至 $\widetilde{O}(\sqrt{KT/A})$。

然而，现有理论在「最优臂占绝大多数」（即 $K-A=o(K)$）这一区间存在明显缺口。从直觉上看，当 $A=K-1$ 时，只需随机抽取两个臂并在其上运行标准算法，仅以 $O(1/K)$ 的概率才会抽中唯一的次优臂，从而得到 $O(\sqrt{T}/K)$ 的期望遗憾——这比旧上界 $\widetilde{O}(\sqrt{T})$ 锐利了整整一个 $1/K$ 因子。更深层的技术障碍在于下界与非自适应性证明：当 $A>K/2$ 或在讨论跨类自适应性满足 $A+B>K$ 时，任意两个分别来自目标实例类的老虎机实例必定共享至少一个最优臂。传统的 Le Cam 两点法严重依赖「两个难例的最优臂集合互不相交」，一旦存在共享最优臂，算法只需死磕该共享臂即可在两个实例上同时取得零遗憾，导致两点法彻底失效。

本文的目标是在全区间 $1\le A\le K-1$ 上完整刻画多最优臂老虎机的极小极大遗憾，并彻底厘清「未知最优臂数量 $A$ 时能否自适应」这一根本问题。**核心 idea：上界侧在子采样分析中显式拆出「所抽子集全为最优臂」的零遗憾事件，将原本的 $\widetilde{O}(\sqrt{KT/A})$ 锐化为 $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$；下界与非自适应性侧则跳出两点法，构造大规模对称实例族并与「所有臂均值相等的辅助参考实例 $\theta$」对比，借助乘性测度变换与停时鞅不等式，刻画近最优算法在参考实例上的探索轮廓，从而在不相交最优臂不存在时依然确立匹配下界与非自适应性。**

## 方法详解

### 整体框架
本文是一篇纯学习理论工作，围绕「含 $A$ 个最优臂的 $K$ 臂随机老虎机实例类 $\Xi_{K,A}$」展开四层递进的理论刻画：首先通过三事件分解精细化分析子采样算法 SMOSS，确立覆盖全区间 $1\le A\le K-1$ 的期望遗憾上界；接着针对 $A>K/4$ 区域引入全等参考实例 $\theta$ 与乘性测度变换，补齐与上界对数因子内匹配的极小极大下界；随后同样借助参考实例上的探索轮廓约束，证明任意在 $\Xi_{K,A}$ 上近最优的算法必然无法在 $B=o(A)$ 的 $\Xi_{K,B}$ 上保持近最优（且覆盖此前无法处理的 $A+B>K$ 区间）；最后利用探索轮廓下界证明期望遗憾的改进无法无损推广至高概率遗憾。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["问题设定：含 A 个最优臂的 K 臂老虎机类 Ξ_{K,A}<br/>未知均值 r: A → [0,1]，1-亚高斯噪声，交互 T 轮"] --> B["三事件子采样上界分析<br/>SMOSS 抽样 L 个臂，拆出全最优零遗憾事件 E_opt"]
    B --> C["全等参考实例与乘性测度变换下界<br/>对比对称难例族 V_A 与全等实例 θ，突破两点法失效"]
    C --> D["基于探索轮廓的非自适应性证明<br/>停时约束刻画 θ 上采样尾概率，覆盖 A+B > K"]
    D --> E["高概率遗憾分离<br/>期望近最优算法必以 Ω((K-A)/K) 概率承受 Ω~(√T) 伪遗憾"]
    E --> F["全区间极小极大刻画：Θ~((K-A)/√(KA) · √T)<br/>且必须已知 A（至多差对数因子）"]
```

### 关键设计

**1. 三事件子采样上界分析：显式利用全最优子集的零遗憾红利**

既有 SMOSS 分析（Zhu & Nowak, 2020; De Heide et al., 2021）只把随机抽取的子集 $\mathcal{B}\subseteq\mathcal{A}$ 二分为「一个最优臂都没抽中」（$\mathcal{E}_{\mathrm{miss}}$）与「至少抽中一个最优臂」（$\mathcal{E}_{\mathrm{sub}}\cup\mathcal{E}_{\mathrm{opt}}$），在后者上统一套用 $L$ 臂极小极大算法 MOSS 的 $O(\sqrt{LT})$ 上界。当 $A$ 接近 $K$ 时，这种二分法极其宽松，因为它忽略了子集里根本没有次优臂的情形。本文保持算法本身不变——无放回均匀抽取规模为 $L$ 的子集 $\mathcal{B}$ 并运行 MOSS，其中当 $A\le K/2$ 时取 $L=\min\{K-A+1, \lceil\log(2T)/\log(K/(K-A))\rceil\}$，当 $A>K/2$ 时取 $L=\min\{K-A+1, \lceil\log_2 T+1\rceil\}$——但在分析中把样本空间细分为三个互斥事件：全次优 $\mathcal{E}_{\mathrm{miss}}$、混合 $\mathcal{E}_{\mathrm{sub}}$（同时含最优与次优臂）以及全最优 $\mathcal{E}_{\mathrm{opt}}$。

这一拆分直接带来关键改进：一方面，$L$ 的选取保证了漏掉所有最优臂的概率 $\mathbb{P}[\mathcal{E}_{\mathrm{miss}}]\le (2T)^{-1}$，其期望遗憾贡献仅为 $O(1)$；另一方面，在 $\mathcal{E}_{\mathrm{opt}}$ 上任何策略的遗憾严格为零，因此只需对混合事件 $\mathcal{E}_{\mathrm{sub}}$ 计入 $O(\sqrt{LT})$ 遗憾。由并集界可得子集包含至少一个次优臂的概率满足 $\mathbb{P}[\mathcal{E}_{\mathrm{sub}}\cup\mathcal{E}_{\mathrm{miss}}]\le \min\{1, L(K-A)/K\}$，从而将期望遗憾压缩为：

$$\mathrm{Regret}(T)\le C\sqrt{LT}\min\left\{1,\frac{L(K-A)}{K}\right\}+\frac{1}{2}=\widetilde{O}\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$$

在 $K-A=\Omega(K)$ 时该结果自然退化回经典 $\widetilde{O}(\sqrt{KT/A})$，而在 $K-A=o(K)$ 时额外削去了一整个 $(K-A)/K$ 因子，精准捕捉了高最优臂比例下的收益。

**2. 全等参考实例与乘性测度变换下界：破解共享最优臂时的两点法僵局**

当 $1\le A\le K/4$ 时，标准 Le Cam 两点法仍能找到两个互不相交的 $A$ 元最优臂集合并给出 $\widetilde{\Omega}(\sqrt{KT/A})$ 下界（Theorem 5.1）。但当 $A>K/2$ 时，由抽屉原理任意两个实例都必然共享最优臂，两点法无计可施。为此，本文构造了一个包含 $\binom{K}{K-A}$ 个对称难例的集合 $\mathcal{V}_A$：每个实例 $\mu\in\mathcal{V}_A$ 恰有 $A$ 个臂均值为 $1/2$，其余 $K-A$ 个次优臂均值为 $1/2-\Delta$（标准高斯噪声），并引入所有臂均值均为 $1/2$ 的辅助参考实例 $\theta$ 作为比较桥梁。

核心工具是乘性测度变换不等式（Proposition 5.3）：对任意满足 $\mathbb{P}\ll\mathbb{Q}$ 的测度、有界随机变量 $X\in[0,b]$ 及阈值 $\gamma\in\mathbb{R}$，设对数似然比 $L=\log(\mathrm{d}\mathbb{P}/\mathrm{d}\mathbb{Q})$，则有：

$$\mathbb{E}_{\mathbb{Q}}[X]\ge e^{-\gamma}\big(\mathbb{E}_{\mathbb{P}}[X]-b\mathbb{P}[L>\gamma]\big)$$

令 $\mathbb{P}=\mathbb{P}_\theta$、$\mathbb{Q}=\mathbb{P}_\mu$，并将 $X_\mu$ 取为算法在 $\mu$ 的次优臂集合 $\mathcal{A}^{\mathrm{sub}}(\mu)$ 上的总拉取次数。利用亚高斯超鞅尾界控制对数似然比尾部概率，取 $\Delta=(\sqrt{T\log K})^{-1}$ 与 $\beta=2\Delta\sqrt{T\log K}=2$，即可保证尾部误差不超过 $1/K^2$ 且乘性因子 $e^{-\gamma}=\Omega(1)$。将下界对全部 $\binom{K}{K-A}$ 个对称实例求平均：在全等参考实例 $\theta$ 下，每个臂被拉取次数的总和恒为 $T$，而每个臂恰好在 $\binom{K-1}{K-A-1}$ 个实例中充当次优臂，因此平均次优臂拉取次数至少为 $\frac{K-A}{K}T-\frac{T}{K^2}=\Omega\!\left(\frac{K-A}{K}T\right)$。再由最大值不小于平均值并乘以间隙 $\Delta$，立刻推出必存在某个难例 $\mu\in\mathcal{V}_A$ 使其遗憾达到 $\widetilde{\Omega}\!\left(\frac{K-A}{K}\sqrt{T}\right)$（Theorem 5.2）。与 Theorem 5.1 合流，完成了全区间 $1\le A\le K-1$ 的近极小极大刻画。

**3. 基于探索轮廓的非自适应性证明：通过参考实例尾部约束覆盖 $A+B>K$**

当 $A$ 未知时，SMOSS 在 $A\le K/2$ 区间依赖 $A$ 来设定子集大小 $L$。先前的非自适应性结果（De Heide et al., 2021）在 $B\le K-A$（即 $A+B\le K$）时通过两点法与总变差（TV）/Pinsker 不等式证明了同时近最优的不可能性（本文 Theorem 6.1 复现并推广至全区间速率形式）。但一旦进入 $A+B>K$（具体为 $K/2\le A\le K-1$ 且 $K-A\le B\le K/2$），$\Xi_{K,A}$ 与 $\Xi_{K,B}$ 中的实例必定共享最优臂，两点法再次失效。

本文的关键洞察在于：任何在 $\Xi_{K,A}$ 上近最优的算法，其在全等参考实例 $\theta$ 上的探索行为必然高度「非均匀且克制」——无法对任意固定臂子集投入过多拉取。为严格刻画这一探索轮廓，作者对任意大小为 $K-A$ 的集合 $\mathcal{S}$ 定义停时 $\tau_{\mathcal{S}}=\inf\{t\in[T]: N_{\mathcal{S}}(t)=m\}\wedge T$，并构造仅将 $\mathcal{S}$ 上均值压低 $\Delta=(4\sqrt{m\ell})^{-1}$ 的难例 $\nu_{\mathcal{S}}\in\Xi_{K,A}$。利用停时对数似然比的亚高斯超鞅集中界与乘性测度变换，得到 Lemma 6.4 / Lemma C.1 的探索轮廓上界：

$$\mathbb{P}_{\theta}\big[N_{\mathcal{S}}(T)\ge m\big]\le \exp(-\ell)+8\Gamma\frac{K-A}{K}\sqrt{\frac{T\ell}{m}}$$

随后将任意大小为 $B$ 的目标集合 $\mathcal{U}$ 划分为 $q=\lceil B/(K-A)\rceil$ 个大小不超过 $K-A$ 的块，利用平方根尾概率聚合引理（Lemma C.3），推出在 $\theta$ 下算法以至少 $1/2$ 的概率对 $\mathcal{U}$ 的拉取次数不超过 $m=\widetilde{O}(TB^2/K^2)$。而在 $\Xi_{K,B}$ 上近最优却要求算法以高概率对任意 $B$ 元集合至少探索 $\widetilde{\Omega}(TB/K)$ 次（Lemma C.2）；当 $B\ll K$ 时，$TB^2/K^2\ll TB/K$，两者在探索轮廓上发生根本冲突。最后把 $\mathcal{U}$ 上均值抬高 $\Delta=(4\sqrt{m+1})^{-1}$ 构造难例 $\nu\in\Xi_{K,B}$，在停时 $\tau$ 处用 Pinsker 不等式传递概率，即证得该算法在 $\nu$ 上必然承受 $\widetilde{\Omega}\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ 遗憾（Theorem 6.2），相对 $\Xi_{K,B}$ 的极小极大最优率产生 $\widetilde{\Omega}(\sqrt{A/B})$ 的乘性损失。

**4. 高概率遗憾分离：期望改进不可无损迁移至高概率界**

在经典老虎机中，UCB 类算法往往能在保持极小极大期望遗憾的同时给出带有 $\mathrm{polylog}(\delta^{-1})$ 因子的一致高概率界。本文在 Appendix D（Theorem D.1）证明，在多最优臂且 $A>K/2$ 场景下，期望与高概率之间存在本质鸿沟：利用 Lemma C.1 的探索轮廓下界，任何在 $\Xi_{K,A}$ 上达到 $\Gamma\frac{K-A}{K}\sqrt{T}$ 期望遗憾的算法，在全等参考实例 $\theta$ 上必存在某个 $K-A$ 元集合 $\mathcal{S}$，使得在尺度 $m=\Theta(T/(\Gamma^2\ell))$ 下满足 $\mathbb{P}_\theta[N_{\mathcal{S}}(T)\ge m]\ge \frac{K-A}{2K}$。将其再次通过停时乘性测度变换传递到压低 $\mathcal{S}$ 均值的难例 $\mu\in\Xi_{K,A}$，即得伪遗憾 $R(T)$ 以至少 $\frac{K-A}{32K}$ 的不可忽略概率达到 $\Omega\!\left(\frac{\sqrt{T}}{\Gamma\ell}\right)$。这意味着任何试图写出 $\widetilde{O}\!\left(\frac{K-A}{K}\sqrt{T}\cdot\mathrm{polylog}(\delta^{-1})\right)$ 高概率上界的尝试在 $A=K-o(K)$ 时均不可能成立。

### 一个完整示例
以 $K=1000$、$A=999$（仅 1 个次优臂）、$T=10^6$ 为例，可以直观看到本文上界分析与旧分析的差别。此时 $A>K/2$，SMOSS 设定的子集大小为 $L=\min\{K-A+1, \lceil\log_2 T+1\rceil\}=\min\{2, 21\}=2$，即仅无放回随机抽取 2 个臂并运行 MOSS。

- **事件 $\mathcal{E}_{\mathrm{miss}}$（2 个臂全是次优臂）**：因仅有 1 个次优臂，该事件概率严格为 $0$。
- **事件 $\mathcal{E}_{\mathrm{opt}}$（2 个臂全是最优臂）**：概率为 $998/1000=0.998$，此情形下任意交互均产生 $0$ 遗憾。
- **事件 $\mathcal{E}_{\mathrm{sub}}$（1 最优 + 1 次优）**：概率仅为 $2/1000=0.002$，运行 MOSS 产生 $O(\sqrt{2T})=O(\sqrt{T})$ 条件遗憾。

旧分析把 $\mathcal{E}_{\mathrm{opt}}$ 与 $\mathcal{E}_{\mathrm{sub}}$ 合并，给出 $O(\sqrt{T})$ 的粗糙上界；而本文三事件分解利用 $\mathcal{E}_{\mathrm{opt}}$ 零遗憾，立刻得到期望遗憾 $0.002\times O(\sqrt{T})=O(\sqrt{T}/K)$。与此同时，高概率分离现象也一目了然：一旦算法以 $0.002$ 的概率抽中次优臂（$\mathcal{E}_{\mathrm{sub}}$），其在单次运行中的伪遗憾仍高达 $\Omega(\sqrt{T})$，无法做到高概率下的 $O(\sqrt{T}/K)$。

## 实验关键数据

本文为纯理论学习论文，不包含数值仿真或经验数据集实验；以下汇总论文确立的核心理论定理体系与跨区间对比结论。

### 主实验
下表总结本文在多最优臂 $K$ 臂老虎机（$1\le A\le K-1$，$T\ge K$）中建立的极小极大遗憾上下界与先前工作的对比：

| 问题区间 / 理论结果 | 适用条件 | 本文 | 之前 SOTA (Zhu & Nowak 2020; De Heide et al. 2021) | 提升 |
|---|---|---|---|---|
| 期望遗憾上界（Theorem 4.1, SMOSS） | $1\le A\le K-1, T\ge K$ | $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ | $\widetilde{O}\!\left(\sqrt{\frac{KT}{A}}\right)$ | 当 $K-A=o(K)$ 时削去 $\frac{K-A}{K}$ 因子 |
| 极小极大下界（Theorem 5.1） | $1\le A\le K/4, T\ge (K-A)/A$ | $\widetilde{\Omega}\!\left(\sqrt{\frac{KT}{A}}\right)$ | $\Omega\!\left(\sqrt{\frac{KT}{A}}\right)$ | 完整覆盖小 $A$ 区间 |
| 极小极大下界（Theorem 5.2） | $A>K/4, T\ge 4/\log K$ | $\widetilde{\Omega}\!\left(\frac{K-A}{K}\sqrt{T}\right)$ | 缺失（两点法在 $A>K/2$ 失效） | 首次补齐大 $A$ 区间匹配下界 |
| 综合极小极大率 | $1\le A\le K-1, T\ge K$ | $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ | 仅在 $K-A=\Omega(K)$ 紧 | 首次实现全区间紧刻画（差对数因子） |
| 高概率下界（Theorem D.1） | $A>K/2$, 期望遗憾 $\le \Gamma\frac{K-A}{K}\sqrt{T}$ | $\mathbb{P}\!\left(R(T)\ge \frac{c_0}{8\sqrt{2}}\frac{\sqrt{T}}{\Gamma\ell}\right)\ge \frac{K-A}{32K}$ | 未刻画 | 首次揭示期望与高概率遗憾本质分离 |

### 消融实验
下表按参数区间对比本文在非自适应性（对最优臂数未知时的代价）与探索轮廓上的理论刻画，展示不同证明机制的适用边界与紧性：

| 配置 / 理论机制 | 关键指标 / 界 | 说明 |
|---|---|---|
| 非自适应性（Theorem 6.1, 两点法+TV） | $\mathrm{Regret}_{\nu}(T)\ge \Omega\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ | 适用 $B\le \min\{A/(8\Gamma_{K,T}), K-A\}$（即 $A+B\le K$），产生 $\widetilde{\Omega}(\sqrt{A/B})$ 乘性损失 |
| 非自适应性（Theorem 6.2, 参考实例+探索轮廓） | $\mathrm{Regret}_{\nu}(T)\ge \widetilde{\Omega}\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ | 适用 $K/2\le A\le K-1,\; K-A\le B\le K/2$（即 $A+B>K$），首次移除 $A+B\le K$ 限制 |
| 探索轮廓上下包络（Lemma C.1） | $\widetilde{\Omega}\!\left(\frac{K-A}{K}\right)\le q_{\mathtt{Alg}}(m)\le \widetilde{O}\!\left(\frac{K-A}{K}\sqrt{\frac{T}{m}}\right)$ | 刻画 $A\ge K/2$ 时期望近最优算法在全等实例 $\theta$ 上对任意 $K-A$ 元子集的最大尾概率 |
| 包络紧性验证（Appendix C.2, Algorithm 2） | 下包络由 SMOSS 达到；上包络由随机偏置探索 SMOSS（Alg. 2）达到 | 证明 Lemma C.1 双边探索轮廓在 $m\le T/2$ 处对数因子内不可改进 |

### 关键发现
- **全区间统一的极小极大缩放律**：最优臂数量 $A$ 对遗憾的改善由 $\frac{K-A}{\sqrt{KA}}$ 统一支配——当最优臂稀少（$A\ll K$）时表现为经典的 $\sqrt{K/A}$ 加速，而当次优臂稀少（$K-A\ll K$）时则转化为与次优臂比例 $(K-A)/K$ 成正比的线性缩减。
- **探索轮廓的内在不相容性是非自适应性的根源**：在全等参考实例 $\theta$ 上，对 $\Xi_{K,A}$（大 $A$）近最优强迫算法对任意 $B$ 元集合的探索上限仅为 $\widetilde{O}(TB^2/K^2)$，而对 $\Xi_{K,B}$（小 $B$）近最优则要求至少探索 $\widetilde{\Omega}(TB/K)$；当 $B\ll K$ 时两者相去甚远，因此任何不依赖 $A$（至多差对数因子）的算法都不可能同时在两个区间近最优。
- **子采样带来的方差代价不可避免**：Theorem D.1 表明，并非 SMOSS 算法本身设计粗糙导致高概率界变差，而是**任何**达到 $\widetilde{O}((K-A)\sqrt{T}/K)$ 期望遗憾的算法，都必然以 $\Omega((K-A)/K)$ 的概率承受 $\widetilde{\Omega}(\sqrt{T})$ 的单次伪遗憾。

## 亮点与洞察
- **极简却致命的三事件上界拆解**：作者没有发明复杂的新算法，而是在沿用 SMOSS 的前提下，仅通过把 $\mathcal{E}_{\mathrm{opt}}$（全最优子集，遗憾为 $0$）从「至少含一个最优臂」事件中剥离，就在大 $A$ 区间削去了一整个 $(K-A)/K$ 因子，直接触及极小极大下界。
- **以「全等参考实例 + 乘性测度变换」替代传统两点法**：当难例集合不可避免地共享最优臂时，两两对比会因公共最优臂而坍塌；转向将对称难例族统一锚定在全等参考实例 $\theta$ 上，并用停时超鞅控制对数似然比尾部，为处理重叠假设类（overlapping hypotheses）的在线决策下界提供了清晰可复用的模板。
- **探索轮廓（Exploration Profile）双边紧刻画**：Lemma C.1 不仅作为证明 Theorem 6.2 与 Theorem D.1 的统一引擎，作者还在 Appendix C.2 专门构造了 Algorithm 2 证明其上下包络均可被近最优算法达到，从侧面揭示了「近最优算法必须呈现类似子采样的非均匀探索行为」这一结构性洞察。

## 局限与展望
- **对数因子尚未完全消除**：论文的极小极大遗憾刻画 $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ 与非自适应性下界均隐藏了关于 $K, T$ 的多项式对数因子（例如 Theorem 5.2 中因需控制 $\binom{K}{K-A}$ 个实例的统一尾界而引入了 $\sqrt{\log K}$ 损失，SMOSS 子集大小 $L$ 引入了 $\log T$ 因子），收紧到精确 $\Theta(\cdot)$ 仍是开放问题。
- **Pareto 最优算法设计留待后续**：既然在未知 $A$ 时无法同时在所有 $\Xi_{K,A}$ 上达到极小极大最优（Remark 6.3），如何针对本文确立的新全区间速率 $\frac{K-A}{\sqrt{KA}}\sqrt{T}$ 设计逐点 Pareto 最优的自适应算法仍未解决。
- **缺乏数值验证与更广设定推广**：论文完全停留在标准无结构、1-亚高斯噪声、有限臂随机 MAB 的理论层面，未给出合成实验验证常数因子与实际收敛曲线，也未探讨上下文老虎机（contextual bandits）或线性老虎机中存在多个最优臂时的对应极小极大率。
- **「类子采样探索」的必要性有待精确刻画**：Remark 6.5 指出 Lemma 6.4 暗示近最优算法必须具有非均匀探索行为，但究竟子采样探索的哪些特征是达到极小极大最优的充要条件，仍值得进一步研究。

## 相关工作与启发
- **vs Zhu & Nowak (2020) / De Heide et al. (2021)**：这两篇代表性工作提出了 SMOSS 等子采样算法并建立了 $\widetilde{O}(\sqrt{KT/A})$ 上界，同时在 $K-A=\Omega(K)$ 处给出了匹配下界、在 $A+B\le K$ 处证明了非自适应性。本文沿用相同的 SMOSS 算法框架，但将上界锐化为 $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$，并补齐了 $A>K/4$ 的匹配下界与 $A+B>K$ 的非自适应性，实现了全区间收官。
- **vs Degenne & Koolen (2019) / Garivier & Kaufmann (2021) / Ji et al. (2026)**：前两者在纯探索多正确答案与重叠假设检验中引入了事件形式的乘性测度变换，Ji et al. (2026) 则将其结合组合论证用于均匀行为策略下的离线多最优臂 MAB 下界。本文将该技术成功推广至存在自适应采样依赖的**在线**老虎机设定，结合停时超鞅分析解决了在线探索轮廓与极小极大下界问题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙运用全等参考实例与停时乘性测度变换，彻底突破了共享最优臂导致 Le Cam 两点法失效的长期技术瓶颈。
- 实验充分度: ⭐⭐⭐☆☆ 纯理论论文无数值仿真，但理论证明体系极为完备，包含双边探索轮廓紧性构造（Algorithm 2）与高概率分离定理。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，每个核心定理均配有直觉充分的 Proof Overview，附录推导严密自洽。
- 价值: ⭐⭐⭐⭐☆ 完整解决了多最优臂 MAB 的全区间极小极大遗憾与非自适应性基本问题，证明工具对重叠假设类在线学习下界有较高迁移价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2026\] Minimax-Optimal Aggregation for Density Ratio Estimation](../../ICLR2026/learning_theory/minimax-optimal_aggregation_for_density_ratio_estimation.md)

</div>

<!-- RELATED:END -->
