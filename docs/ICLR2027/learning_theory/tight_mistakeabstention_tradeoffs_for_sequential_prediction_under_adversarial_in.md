---
title: >-
  [论文解读] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections
description: >-
  [ICLR 2027][学习理论][在线学习] 本文提出「加权打散势函数」（weighted shattering potential）及其多种变体，在对抗注入下的序贯弃权预测问题中，不仅在已知干净分布时将错误界改进至最优的 $O(d\log T)$，更在未知分布的盲对手场景下完整刻画了错误数与干净弃权数的紧致权衡（平衡速率 $\Theta(\sqrt{dT})$），并将该权衡拓展至删失反馈与自适应对手。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "在线学习"
  - "弃权预测"
  - "对抗注入"
  - "VC 维"
  - "加权打散势函数"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections

**会议**: ICLR 2027  
**arXiv**: [2611.28579](https://arxiv.org/abs/2611.28579)  
**OpenReview**: [https://openreview.net/forum?id=UhhpilrXLJ](https://openreview.net/forum?id=UhhpilrXLJ)  
**领域**: 学习理论  
**关键词**: 在线学习, 弃权预测, 对抗注入, VC 维, 加权打散势函数  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/](https://papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/)  

## 一句话总结
本文提出「加权打散势函数」（weighted shattering potential）及其多种变体，在对抗注入下的序贯弃权预测问题中，不仅在已知干净分布时将错误界改进至最优的 $O(d\log T)$，更在未知分布的盲对手场景下完整刻画了错误数与干净弃权数的紧致权衡（平衡速率 $\Theta(\sqrt{dT})$），并将该权衡拓展至删失反馈与自适应对手。

## 研究背景与动机
在可实现（realizable）设定的序贯预测中，样本来源假设决定了可学习性的复杂度边界：纯随机独立同分布（i.i.d.）样本流只需假设类具有有限 VC 维 $d$ 即可学习，而完全对抗的样本流则要求有限 Littlestone 维（连实数轴上的阈值函数类都无法满足）。Goel 等人提出的干净标签对抗注入（clean-label adversarial injection）模型处于两者之间：底层流由固定干净分布 $\mu$ 生成，对手可任意注入不服从 $\mu$ 的恶意样本，所有样本仍由同一真实目标 $f^\star \in \mathcal{F}$ 标注；学习器在每轮可选择预测或弃权（$\bot$），其损失由所有预测轮次的错误数 $\mathsf{MisErr}$ 与仅在干净轮次上的误弃权数 $\mathsf{AbsErr}$ 共同衡量。

尽管此前工作已证明有限 VC 维足以在该模型下学习，但错误与弃权之间的最优权衡远未闭合。在干净分布 $\mu$ 已知时，Goel 等人的算法按打散层级 $k$ 从 $d$ 逐级下降并分别设置进度预算，导致错误界为 $O(d^2\log T)$，且伴随 $O(d)$ 期望干净弃权，留下能否降至 $O(d\log T)$ 的公开问题。在 $\mu$ 未知且对手盲（oblivious）时，Yu 和 Blanchard 通过候选干净样本库与专家聚合给出了首个面向任意有限 VC 维类的算法，但仅达到 $O(T^{3/4})$ 错误与 $O(d^2(\log T)^{5/3}T^{3/4})$ 干净弃权，与 Edelman 和 Goel 在 $d=1$ 时给出的 $\Omega(\sqrt{T})$ 下界之间存在巨大的多项式鸿沟；而在自适应对手与弃权后隐藏标签的删失反馈（censored feedback）下，现有边界同样远未紧致。

本文发现，此前已知分布下的 $d^2$ 依赖源于对不同打散层级分别重启计费，而未知分布下的次优速率则源于试图从被污染历史中直接估计总体概率或过度依赖庞大的候选库。**核心 idea：用几何权重将所有打散层级合并为单一的「加权打散势函数」，在已知分布时消除层级重启以一次记账同时控制错误与弃权，在未知分布时则将其改造为带样本年龄权重的确定性历史势函数、周期重启的无标签势函数以及压缩见证专家直接聚合机制，从而在盲对手下彻底闭合上下界并在自适应对手下实现近最优权衡。**

## 方法详解

### 整体框架
本文围绕「加权打散势函数 + 3/4 分支收缩判据」这一统一决策骨架，针对四种信息与对抗强度递进的场景设计了对应算法。在每轮观测实例 $x_t$ 后，学习器分别计算将 $x_t$ 标记为 $0$ 或 $1$ 后的两个候选分支势值 $P_0, P_1$：若两分支势值均超过当前势值的 $3/4$，说明该点同时保留了大量未消解的假设歧义，学习器选择弃权；否则预测势值更大的分支，一旦出错，真实标签必然迫使版本空间或历史势函数落入较小分支，从而产生至少 $3/4$ 的常数因子收缩。从已知分布的总体势函数出发，论文依次去除了「分布已知」「全反馈」「盲对手」三项限制，构成四套层层递进的理论算法与紧致下界构造。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测实例 x_t 与历史信息"] --> B["总体加权打散势<br/>合并 0..d 打散层级"]
    B --> C["年龄加权历史势<br/>去归一化计数 + 年龄权重"]
    C --> D["无标签历史势与周期重启<br/>仅错后更新 + 控版本空间数"]
    D --> E["压缩见证专家与直接聚合<br/>短见证压缩 + 多阶段块库"]
    E --> F["3/4 分支收缩判据<br/>输出预测标签或弃权"]
```

### 关键设计

**1. 总体加权打散势：用几何权重消除层级重启**

当干净分布 $\mu$ 已知时，旧方法逐级追踪版本空间 $V$ 打散 $k$ 个独立干净样本的概率 $\rho_k(V)$，每降一级都要重新消耗 $O(k\log T)$ 的错误预算，累加造成 $O(d^2\log T)$ 依赖。本文将所有层级合并为单一势函数：

$$\Theta_\beta(V) := \sum_{k=0}^{d} \beta^k \rho_k(V)$$

其中 $\rho_0(V) = \mathbf{1}\{V \neq \varnothing\}$，超参 $\beta > 0$ 直接调节错误与弃权的权衡。该设计之所以一举两得，是因为几何权重 $\beta^k$ 恰好匹配「单点扩展分解」的层级移位关系：当把当前点 $x$ 并入一个被 $V$ 打散的 $k$-元组时，在干净分布下取期望恰好得到 $\rho_{k+1}(V)$，从而整条扩展项之和等于 $\frac{1}{\beta}\sum_{j=1}^{d}\beta^j\rho_j(V) \le \frac{1}{\beta}\Theta_\beta(V)$。由于弃权要求两分支势值之和大于 $\frac{3}{2}\Theta_\beta(V)$，马尔可夫不等式立即将每轮干净弃权概率压到 $2/\beta$；与此同时，势函数初值不超过 $(1+\beta)^d$ 且在可实现条件下始终不小于 $1$，每次预测错误至少带来 $3/4$ 收缩，故总错误数确定性受限于 $\frac{d\log(1+\beta)}{\log(4/3)}$。取 $\beta = T$ 即得 $O(d\log T)$ 错误与至多 $2$ 次期望干净弃权。

**2. 年龄加权历史势：抛弃概率估计并用样本年龄消除对数因子**

当 $\mu$ 未知且历史混入大量注入样本时，按组合数 $\binom{n}{k}$ 归一化的留-$k$-出频率会被对手的重复注入轻易稀释至零，不再反映干净分布的打散概率。为此，算法彻底放弃概率估计与归一化，直接对已观测带标签历史 $S$ 中「强制其余点标签后仍可被打散的坐标子集」$\operatorname{Sh}(S)$ 做确定性加权求和。若使用固定权重 $\beta^{|U|}$，每追加一个样本最多使势函数增长 $1+\beta$ 倍，结合错误时的 $3/4$ 收缩立即得到确定性 $O(\beta T)$ 错误界；再借置换不变性与盲对手下干净样本的可交换性，通过「坏位置重放」证明第 $i$ 个干净轮次的弃权概率为 $O(d/(\beta i))$，求和后已达 $O(\frac{d}{\beta}\log T)$。

为彻底消去多余的 $\log T$ 因子，论文进一步引入随样本年龄线性递增的权重 $\lambda_{u,t} := \beta\left(1 + (t-u)\frac{\beta}{d}\right)$，构造年龄加权历史势：

$$\widehat{\Theta}_\lambda(S) := \sum_{U \in \operatorname{Sh}(S)} \prod_{u \in U} \lambda_{u,t}$$

老样本获得更大权重会驱使学习器优先消解历史遗留的歧义，单步增长仍被控制在 $e^{2\beta}$ 内，从而保持 $O(\beta T)$ 错误界；而在随机重排干净样本到达顺序的交换分析中，第 $i$ 个干净轮次的弃权概率尾部衰减从 $O(\frac{d}{\beta i})$ 加速为 $O\!\left(\frac{d}{i} + \left(\frac{d}{\beta i}\right)^2\right)$，求和后直接收敛到 $O\!\left(\frac{d}{\beta} + d\log(1+\frac{\beta T}{d})\right)$，配合 $\beta = \sqrt{d/T}$ 即可达到常数因子最优的 $O(\sqrt{dT})$ 平衡速率。

**3. 无标签历史势与周期重启：打通删失反馈**

在删失反馈下，弃权轮次无法观测标签；若只保留预测轮次的带标签子序列，历史构成将依赖于学习器决策，破坏干净样本的可交换性。论文转而保留全部无标签实例序列 $U = (x_1,\dots,x_t)$，仅在预测出错时用真实标签收缩当前版本空间 $V$（正确预测与弃权均不改写 $V$），并用 $V$ 在无标签历史 $U$ 上打散的子集定义年龄加权无标签势 $\widehat{\Theta}^u_t(V;U) := \sum_{I \subseteq [t]} \mathbf{1}\{V \triangleright U_I\}\prod_{i\in I}\lambda_{i,t}$。

然而，$V$ 仍由先前错误样本决定，可能依赖干净样本的到达顺序。为对所有可能出现的版本空间做一致集中，必须限制其总数。算法因此每隔 $W_\beta := \lceil d\log(T+1)/\beta \rceil$ 轮将版本空间重置为 $\mathcal{F}$。每个周期内错误数受限于 $K_T = O(d\log T)$，由此产生的版本空间数量被压在 $T^{O(d\log T)}$ 量级，一致并集界仅增加 $O(d\log^3(2T))$ 的加性弃权开销；同时每次重启经 Sauer 引理至多带来 $O(d\log T)$ 次额外错误，跨全部 $T/W_\beta$ 个周期汇总仍仅为 $O(\beta T)$，从而在删失反馈下几乎无损地复现全反馈的最优权衡。

**4. 压缩见证专家与直接聚合：攻克自适应对手**

面对自适应对手，后续注入点可能依赖先前干净样本，因此无法在污染历史中重排干净样本，必须沿用候选干净样本库（clean-bank）思路将 i.i.d. 干净流隔离出来。针对每个干净库，参考专家将其划分为 $m$ 个大小为 $N$ 的块 $S_1,\dots,S_m$，在每块内用 $\beta=T$ 计算归一化势比并取均值 $a_b(x;V) := \frac{1}{m}\sum_{j=1}^{m}\frac{\Theta^{S_j}(V^{x\to b})}{\Theta^{S_j}(V)}$。若直接枚举全部 $Nm$ 个干净样本位置，候选专家总数会爆炸至 $T^{O(Nm)}$。论文的关键压缩技巧是将 $a_b(x;V)$ 改写为某个见证元组分布 $\nu_V$ 下打散指示函数的期望 $\mathbb{E}_{Z\sim\nu_V}\mathbf{1}[V^{x\to b}\triangleright Z]$，再借助假设类的 $\ell_T$-约简维（reduction dimension）$D_T$ 做一致收敛：只需抽取 $s = O(D_T\log(2dD_T))$ 个长度至多为 $d$ 的见证元组，即可在全局 $1/64$ 精度内近似 $a_b(x;V)$，使每个版本空间所需的样本索引数彻底与 $N, m$ 解耦。

为覆盖全区间权衡 $\alpha \in [0,1]$（而非仅 $\alpha \le 1/2$），参考专家采用倍增式多阶段策略，共分至多 $J = \lceil\log_2 T\rceil$ 个阶段，每阶段利用此前积累的干净样本作为更大块库并重启版本空间，消除等待单个大库导致的 $Nm$ 初始弃权项。在专家聚合端，论文弃用先前复杂的分层 Boosting，设计了单势直接乘权聚合（Algorithm 5）：统计不反对标签 $b$（预测 $b$ 或弃权）的专家总权重 $P_b$，当两分支均超过 $(1-\kappa)\Phi_t$ 时弃权并对作出预测的专家乘以 $1+\gamma$ 奖励，否则预测大权重分支并将出错专家权重减半。这一路径级比较将聚合错误代价从 $O((M+\log T)(\log L)^2/\varepsilon)$ 降至 $O((M+\log L)/\varepsilon)$；进一步地，只需让候选专家预先编码至多 $JM_T$ 次更新时刻与标签，即可在不观测弃权标签的删失反馈下直接模拟全部专家，且对数专家数仅增常数倍。

### 损失函数 / 训练策略
本工作属于在线理论学习框架，不涉及梯度训练或传统参数化损失函数；核心权衡由单一超参数（已知分布与盲对手下的势权重 $\beta$，或自适应对手下的聚合边际 $\kappa = \varepsilon/8$ 与奖励步长 $\gamma = R/(2\kappa T)$）控制。为验证盲对手上界的不可改进性，论文同时给出了直和树路径下界构造：取 $m = \min\{d, A\}$ 棵独立的深度 $L$、分支数 $b = \lceil 16A/m \rceil$ 的有根树并补足 $d-m$ 个孤立点使 VC 维精确等于 $d$，随机隐藏一层 $J \in [L]$ 作为唯一干净分布 $\mu = P_J$、其余层作为盲对手注入，从而在任意弃权预算 $A \le T/32$ 下强制产生至少 $\frac{1}{1024}\min\{dT/A, T\}$ 的期望错误数（平衡总代价 $\Omega(\sqrt{dT})$）。

## 实验关键数据
本文为纯理论学习论文，不含数值实验与代码实现；以下汇总论文在各设定下的核心理论上下界对比及关键组件理论消融分析。

### 主实验

| 场景设定 | 之前 SOTA 错误界 $\mathsf{MisErr}$ | 之前 SOTA 干净弃权界 $\mathbb{E}[\mathsf{AbsErr}]$ | 本文错误界 $\mathsf{MisErr}$ | 本文干净弃权界 $\mathbb{E}[\mathsf{AbsErr}]$ | 下界 / 紧致性 |
|------|------|------|------|------|------|
| 已知 $\mu$，自适应对手，全反馈 | $O(d^2\log T)$ [9] | $O(d)$ [9] | $\le \frac{d\log(1+\beta)}{\log(4/3)}$（$\beta=T$ 得 $O(d\log T)$） | $\le \frac{2T}{\beta}$（$\beta=T$ 得 $\le 2$） | 解决 [9] 猜想，最优 $O(d\log T)$ |
| 未知 $\mu$，盲对手，全反馈 | $O(T^{3/4})$ [25] | $O(d^2(\log T)^{5/3}T^{3/4})$ [25] | $O(T^\alpha)$（平衡 $O(\sqrt{dT})$） | $O(dT^{1-\alpha})$（平衡 $O(\sqrt{dT})$） | 匹配下界 $\Omega(T^\alpha)$ 或 $\Omega(\min\{dT^{1-\alpha},T\})$，全区间紧致 |
| 未知 $\mu$，盲对手，删失反馈 | 依赖 [25] 归约（次优） | 依赖 [25] 归约（次优） | $\le \frac{4\beta T}{\log(4/3)}$（平衡 $O(\sqrt{dT})$） | $O(\frac{d}{\beta} + d\log^3(2T))$（平衡 $O(\sqrt{dT})$） | 除加性 $d\log^3(2T)$ 外常数因子最优 |
| 未知 $\mu$，自适应对手，全/删失反馈 | $\lesssim T^{3\alpha}$ [25]（$\alpha \le 1/3$） | $\lesssim d^2(D\log D+\log T)^{2/3}\log(T)T^{1-\alpha}$ [25] | $O(T^\alpha + d^2 D_T \log^4 T)$ | $O(d^2 D_T T^{1-\alpha}\log^4 T)$ | 针对 $T$ 的权衡紧致至 $\operatorname{poly}(d,D_T,\log T)$ |
| 特例：$\mathbb{R}^p$ 线性分类器，自适应+删失 | — | — | $O(T^\alpha + p^5\log^5 T)$ | $O(p^5 T^{1-\alpha}\log^5 T)$ | 实例化 $d=p+1$ 及对应约简维 |

### 消融实验

| 配置 | 错误界 $\mathsf{MisErr}$ | 期望干净弃权界 $\mathbb{E}[\mathsf{AbsErr}]$ | 说明 |
|------|------|------|------|
| 盲对手·固定权重势 $\widehat{\Theta}_\beta$（Theorem A.1） | $\le \frac{\log(1+\beta)}{\log(4(1+\beta)/3)}T$ | $\le \frac{2d(1+2\beta)(1+\beta)}{\beta} H_T = O(\frac{d}{\beta}\log T)$ | 无需分布估计已达 $O(\sqrt{dT\log T})$，但多出一个 $\log T$ 因子 |
| 盲对手·年龄加权势 $\widehat{\Theta}_\lambda$（Theorem 4.1） | $\le \frac{2\beta}{\log(4/3)+2\beta}T$ | $O(\frac{d}{\beta} + d\log(1+\frac{\beta T}{d}))$ | 尾部衰减由 $1/i$ 改善至 $1/i^2$，彻底消除 $\log T$ 因子 |
| 删失反馈·周期 $W_\beta$ 重启（Theorem 5.1） | $O(\beta T)$ | $O(\frac{d}{\beta} + d\log^3(2T))$ | 无重启时版本空间数达 $T^{O(\beta T)}$ 致一致集中失效；重启将其压至 $T^{O(d\log T)}$ |
| 自适应·单阶段块库 + 直接聚合（Theorem 6.2） | $O(\frac{d^2 D_T \log(2TD_T)\log^2 T}{\varepsilon})$ | $\varepsilon T + O(\sqrt{d D_T T \log(2D_T T)})$ | 等待单个 $Nm$ 大库产生 $\sqrt{T}$ 项，仅在 $\alpha \le 1/2$ 区间紧致 |
| 自适应·多阶段倍增块库 + 直接聚合（Theorem 6.1） | $O(\frac{d^2 D_T \log^4(2T)}{\varepsilon})$ | $\varepsilon T + O(d D_T \log^2(2T))$ | 通过 $J=\lceil\log_2 T\rceil$ 阶段消除 $Nm$ 项，补齐 $\alpha \in [0,1]$ 全区间权衡 |

### 关键发现
- **几何加权单势函数同时解决两类核心瓶颈**：在已知分布下它把原本需要 $d$ 次重启的逐层分析坍缩为单次记账，同时去掉了错误界与弃权界各一个 $d$ 因子；在未知分布下，同样的组合结构去掉归一化后直接摆脱了重复注入攻击。
- **年龄加权在无额外统计假设下消除对数损失**：给旧样本分配更高权重不仅在直觉上促使学习器尽快解决旧歧义，在数学上将第 $i$ 轮干净弃权概率从调和级数 $O(1/i)$ 压至可和的 $O(1/i^2)$，从而做到与下界连对数因子都不差的精确匹配。
- **盲对手与自适应对手的本质分水岭在于可交换性**：盲对手固定注入位置与内容，使得干净样本在历史中的可交换性成立（甚至可推广至对手先选定干净样本池、仅随机打乱干净到达顺序的更强模型）；自适应对手破坏了该可交换性，因而必须借助约简维与候选干净库隔离出独立同分布子流。

## 亮点与洞察
- **从「估计概率」转向「组合计数」的范式转换**：传统思路试图用留-$k$-出频率去逼近总体打散概率 $\rho_k(V)$，却天然脆弱于重复注入稀释分母；本文保留组合见证集合本身并抛弃分母，改用置换不变性与重放论证直接控制弃权率，这一技巧对其他含对抗污染的统计学习问题极具启发。
- **用见证采样把候选专家描述长度与样本库规模解耦**：将归一化块势比改写为见证分布下的期望，再借助约简维压缩为长度仅依赖 $D_T$ 的短见证列表，避免了在 $T^{O(Nm)}$ 规模专家集上做聚合的组合爆炸，是自适应界获得近最优 $T$ 依赖的关键一步。
- **简洁的带弃权直接乘权聚合（Algorithm 5）**：不反对某标签的专家（含弃权者）共同计入该分支权重，同时在学习器弃权时奖励敢于预测的专家、在学习器预测时惩罚出错专家，以极简的势函数分析替代多层 Boosting，可直接迁移到其他带弃权选项的在线专家聚合问题。

## 局限与展望
- **自适应对手仍依赖有限约简维**：与 [25] 一样，本文对自适应对手的保证要求假设类具有有限的 $O(d\log T)$-约简维 $D_T$；对于仅有有限 VC 维的一般假设类，自适应对抗注入下是否存在类似权衡仍是开放问题。
- **算法均为信息论意义，缺乏计算高效性**：计算加权打散势（枚举所有至多 $d$ 大小的打散子集）及维护候选专家家族在维度 $d$ 上通常是指数级时间复杂度；如何基于 ERM 预言机（ERM-oracle）设计多项式时间算法是重要的后续方向。
- **删失与自适应场景下超越 i.i.d. 的扩展尚未完成**：盲对手全反馈结果仅需干净样本满足可交换性（无需严格 i.i.d.），但删失反馈的统一集中与自适应场景的块库构造仍强依赖 i.i.d. 假设，能否在纯可交换干净池下成立有待探索。
- **本文假设严格可实现性**：全篇假定所有干净与注入样本均由同一 $f^\star \in \mathcal{F}$ 无噪声标注，推广到不可实现（agnostic）或带标签噪声的设定尚未涉及。

## 相关工作与启发
- **vs Goel et al. (NeurIPS 2023) [9]**：该工作提出干净标签对抗注入模型，并在已知 $\mu$ 时给出逐层追踪打散概率的 $O(d^2\log T)$ 错误界算法。本文用单一几何加权势函数合并全部层级，将错误界改进至其猜想的最优 $O(d\log T)$ 且期望干净弃权不超过 $2$，同时在未知 $\mu$ 时突破了原工作仅限 $d=1$ 与轴对齐矩形的限制。
- **vs Yu & Blanchard (COLT 2026) [25]**：该工作给出首个面向任意有限 VC 维类的未知分布算法（盲对手 $O(T^{3/4})$ 错误、自适应 $T^{3\alpha}$ 错误）及候选库归约框架。本文在盲对手下完全摆脱候选库聚合，以确定性年龄加权历史势将速率从 $T^{3/4}$ 提升至紧致的 $\Theta(\sqrt{dT})$；在自适应下沿用其干净库与约简维思路，但通过见证压缩、多阶段块库和直接乘权聚合将错误-弃权权衡全面推进至近最优。
- **vs Edelman & Goel (2026) [7]**：该工作基于鲁棒见证提出类特定上界并在 $d=1$ 处建立 $\Omega(\sqrt{T})$ 隐藏干净块下界。本文不仅将其潜在算法模板实例化为加权打散势以覆盖所有有限 VC 类，还通过 $m=\min\{d,A\}$ 路直和树构造将下界完整推广至任意 VC 维 $d$ 与全区间预算 $A$。
- **vs Goldwasser et al. (2020) PQ 学习 / Klivans et al. (2024) TDS 学习**：此类工作研究离线直推式（transductive）分布偏移下的选择性预测或整批拒识，而本文聚焦逐轮在线交互且每次弃权仅在干净轮次计费的序贯设定，两者分别刻画了离线与在线对抗鲁棒弃权的信息论极限。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出加权打散势、年龄加权去对数技巧与压缩见证直接聚合，一举闭合多个核心理论鸿沟
- 实验充分度: ⭐⭐⭐⭐☆ 纯理论论文无数值实验，但上下界覆盖已知/未知分布、盲/自适应对手、全/删失反馈全谱系，证明完备严谨
- 写作质量: ⭐⭐⭐⭐⭐ 结构由浅入深、直观解释与技术证明衔接流畅，算法与定理陈述清晰
- 价值: ⭐⭐⭐⭐⭐ 彻底刻画了盲对手对抗注入弃权学习的统计极限，为后续计算高效算法与一般 VC 类自适应理论奠定基石

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Mistake-Bounded Language Generation](mistake-bounded_language_generation.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2027\] Martingalized U-statistics-based sequential inference: a blessing of degeneracy](martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy.md)
- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2026\] Online Conformal Prediction with Adversarial Semi-bandit Feedback via Regret Minimization](../../ICLR2026/learning_theory/online_conformal_prediction_with_adversarial_semi-bandit_feedback_via_regret_min.md)

</div>

<!-- RELATED:END -->
