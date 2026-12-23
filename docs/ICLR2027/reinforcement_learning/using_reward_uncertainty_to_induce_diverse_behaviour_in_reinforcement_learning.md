---
title: >-
  [论文解读] Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning
description: >-
  [ICLR 2027][强化学习][奖励不确定性] 本文将强化学习中的行为多样性重构为对奖励函数不确定性的理性响应，提出在奖励函数分布上优化非线性动作集合目标的 ROSA 框架，在无需牺牲期望奖励的前提下自然导出可控的随机最优策略，并在多偏好冲突、多正确解及噪声评判器的大语言模型推理后训练中显著优于标准策略梯度与多样性奖励方法。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "奖励不确定性"
  - "行为多样性"
  - "策略梯度"
  - "动作集合优化"
  - "大语言模型后训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2606.03962](https://arxiv.org/abs/2606.03962)  
**OpenReview**: [https://openreview.net/forum?id=HxeuXB34hg](https://openreview.net/forum?id=HxeuXB34hg)  
**领域**: 强化学习  
**关键词**: 奖励不确定性, 行为多样性, 策略梯度, 动作集合优化, 大语言模型后训练  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/](https://papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/)  

## 一句话总结
本文将强化学习中的行为多样性重构为对奖励函数不确定性的理性响应，提出在奖励函数分布上优化非线性动作集合目标的 ROSA 框架，在无需牺牲期望奖励的前提下自然导出可控的随机最优策略，并在多偏好冲突、多正确解及噪声评判器的大语言模型推理后训练中显著优于标准策略梯度与多样性奖励方法。

## 研究背景与动机
经典强化学习假设偏好可以用单个标量奖励函数的期望和来刻画，而这一假设直接导致最优策略可以是确定性的。然而在大语言模型后训练、科学发现以及存在不完美代理奖励模型的场景下，收敛到单一确定性行为会带来严重的模式坍缩（mode collapse），不仅损害创意生成与思维链推理时的测试时探索能力，也极易触发奖励过优化（reward over-optimization）。现有用来维持多样性的主流做法主要分为两类：熵正则化（entropy regularization）在所有动作上强行分配非零概率质量，即使某些动作奖励极差也不例外，被迫在随机性与期望回报之间做脆弱折中；多样性奖励加成（diversity bonus，如按批次内成对距离或聚类数对奖励加权）则依赖启发式距离度量，不仅会扭曲次优策略的排序——让“高多样性但低奖励”的策略得分反超“高奖励但低多样性”的策略，而且在乘性或加性形式下往往引入梯度偏差或对缩放系数极度敏感。

与此同时，多目标强化学习（MORL）虽然显式考虑了多个奖励函数，但常用的两种标量化范式同样存在根本局限：期望标量化回报（ESR）的全局最优解仍然是确定性策略，无法表达真正的多样性需求；标量化期望回报（SER）把非线性变换套在期望外部，难以通过直接采样得到无偏策略梯度估计，通常需要复杂的双时间尺度优化，且难以处理连续或无限维的奖励函数分布。另一方面，近期针对 best-of-$n$ / pass@$k$ 推理目标的动作集合策略梯度方法虽然在单奖励函数上优化了动作集合，但由于奖励函数本身仍是单一标量，其理论最优解依旧是确定性策略。

本文跳出“给单一奖励打补丁”的思路，指出多样性本质上源于对真实奖励函数的不确定性——可能是用户偏好本身存在歧义、任务天然有多个等价正确解，或是代理奖励模型存在认知不确定性（epistemic uncertainty）。**核心 idea：用奖励函数上的概率分布取代单一标量奖励，并在每次采样的独立同分布动作集合上施加非线性集合聚合函数（如 $\max$ 或 Softmax），构建 Randomized Objectives, Set Actions（ROSA）目标及其留一法无偏策略梯度估计器，使校准且可控的行为多样性作为最优解自然涌现。**

## 方法详解

### 整体框架
ROSA 面向语境赌博机（contextual bandit）设定（涵盖单轮大语言模型后训练），将原本对单个状态-动作对求标量奖励期望的策略梯度，改造为“奖励函数采样 + 动作集合并行采样 + 非线性集合聚合 + 留一法方差缩减梯度更新”的闭环流程。对每个给定状态（提示词）$X$，算法先从策略 $\pi_\theta(\cdot|X)$ 独立同分布采样 $n$ 个候选动作构成多重集，同时从奖励函数分布 $\rho$ 中采样（或按权重枚举）$m$ 个奖励函数；接着在每个奖励函数下用非线性集合函数 $f$ 评估这组动作的整体表现，再对所有奖励函数取期望，最后通过留一法（leave-one-out）控制变量计算每个动作的有效优势并更新策略参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入状态 X 与当前策略 π_θ"] --> B["动作集合并行采样<br/>独立同分布采样 n 个动作 Y_1...Y_n"]
    C["奖励函数分布 ρ<br/>采样或枚举 m 个奖励函数 R_k"] --> D["非线性集合聚合与优势计算<br/>在每个 R_k 下计算 f(R_k(Y)) 与留一法控制变量"]
    B --> D
    D --> E["跨奖励函数加权聚合<br/>对 m 个奖励函数的有效优势求期望"]
    E --> F["无偏策略梯度更新<br/>按总有效优势更新策略参数 θ"]
```

### 关键设计

**1. 随机奖励分布上的非线性集合聚合目标：让随机多样策略成为唯一最优解**

如果仅引入奖励函数分布 $\rho$ 却仍然沿用标准策略梯度（即对动作集合取线性平均），那么外层对奖励函数的期望就会直接把多个奖励坍缩成一个边缘平均奖励 $\bar{R}(X, Y) = \mathbb{E}_{R\sim\rho}[R(X, Y)]$：相互冲突的偏好会彼此抵消，而多个正确答案之间也没有动机均匀覆盖，最终依然退化为确定性最优策略。相反，如果只在单一奖励函数上使用 best-of-$n$ 集合最大值，最优解依然是把全部概率压在唯一最优动作上的确定性策略。ROSA 的关键在于把两者结合起来，先在每个具体奖励函数 $R \sim \rho$ 下对 $n$ 个并行采样动作的多重集 $\mathbf{Y} = (Y_1, \dots, Y_n)$ 施加非线性集合聚合函数 $f$，再对奖励函数分布取期望：

$$\mathcal{J}_{\text{ROSA}}(\pi_\theta) = \mathbb{E}_{X\sim\mu,\,\mathbf{Y}\overset{\text{i.i.d.}}{\sim}\pi_\theta(\cdot|X)}\Big[\mathbb{E}_{R\sim\rho}\big[f(R(X,\mathbf{Y}))\big]\Big]$$

当取 $f = \max$（即 ROSA +Max）时，每个奖励函数只要求 $n$ 个采样动作中“至少有一个”拿到高分。从分布强化学习的视角看（Lemma C.1），单奖励下的 $\max$-of-$n$ 等价于对输出引起的偶然随机性（aleatoric randomness）施加乐观的扭曲风险度量（distortion risk measure）$\int_0^1 F^{-1}(u^{1/n})\,\mathrm{d}u$；而外层再对奖励函数的认知不确定性（epistemic uncertainty）取期望，就迫使策略在所有被奖励分布支持的模式上分散概率质量，同时绝不会给任何奖励函数下都不优的差动作分配质量。论文进一步证明（Theorem 4.1）：在二值独热奖励设定下，只要集合函数对应的成功次数函数 $\tilde{f}(\sum_{i=1}^n R(X,Y_i))$ 严格递增且严格凹，全局最优策略就唯一地在所有正确答案上均匀分布；且在非均匀奖励权重 $(\alpha_1, \dots, \alpha_m)$ 下，ROSA +Max 的最优采样概率存在闭式解（Proposition 4.2），使行为多样性可以通过 $\rho$ 的权重精确预测与控制。

**2. 留一法无偏策略梯度估计与 Softmax 平滑聚合：兼顾无偏优化与稠密梯度信号**

与 SER 这类把非线性函数套在期望外部、从而无法直接采样求无偏梯度的多目标方法不同，ROSA 把动作集合 $\mathbf{Y}$ 视为联合“宏动作”，利用动作独立同分布性质 $\log \pi_\theta(\mathbf{Y}|X) = \sum_{i=1}^n \log \pi_\theta(Y_i|X)$ 与留一法控制变量 $b(R(X, \mathbf{Y}_{-i}))$，直接导出无偏且方差缩减的策略梯度估计器（Proposition A.1）。对 ROSA +Max 而言，令控制变量同样取剩余 $n-1$ 个动作的最大值，每个动作 $Y_i$ 在第 $k$ 个奖励函数下的有效优势为：

$$A_i^{(k)} = \max_{1\le j\le n} R_k(X, Y_j) - \max_{1\le j\le n,\, j\neq i} R_k(X, Y_j)$$

该式非常简洁：在每个奖励函数 $R_k$ 下，只有获得唯一最高分的那个动作会产生非零正优势（等于它与次高分的差值），其余动作优势为零；一旦采样集合中已经出现两个或以上满分动作，所有动作的有效优势都会归零，从而自然地对已饱和的模式减速，把更新动力留给尚未覆盖的奖励模式。不过，论文在梯度景观分析（Lemma 3.3 与 Appendix B.1）中也指出，ROSA +Max 的有效优势在策略变好后会迅速衰减，且当动作集合大小 $n \gg 2m$ 时最优点附近的 Hessian 曲率趋近于 0、优化变慢（理论建议 $2 \le n < 2m$）。为此，作者进一步提出满足 Theorem 4.1 条件的平滑替代方案 ROSA +Softmax：

$$f_{\text{Softmax}}\big((R(X, Y_i))_{i=1}^n\big) = \sum_{i=1}^n \frac{\exp(R(X, Y_i))}{\sum_{j=1}^n \exp(R(X, Y_j))} R(X, Y_i)$$

Softmax 集合函数在 $f_{\max}$ 与标准策略梯度 $f_{\text{mean}}$ 之间平滑插值，消除了 Max 梯度过于稀疏的问题，在保持全局最优解为最大多样性策略的同时，为更多采样动作提供非零且平滑的梯度信号。

**3. 跨奖励分布的统一加权更新与大语言模型后训练接入：无需改写提示词或引入外部多样性度量**

在实际算法实现（Algorithm 1）中，对每个状态采样出 $n$ 个动作并计算它们在 $m$ 个奖励函数下的 $n \times m$ 奖励矩阵后，所有留一法有效优势 $A_i^{(k)}$ 可直接通过矩阵运算并行求出，再按奖励分布权重 $\alpha_k$（或等权蒙特卡洛平均 $1/m$）汇总为每个动作的最终有效优势 $\sum_{k=1}^m \alpha_k A_i^{(k)}$，乘以 $\nabla_\theta \log \pi_\theta(Y_i|X)$ 完成更新。

这种设计天然兼容主流的大语言模型强化学习后训练管线（如 REINFORCE 或带裁剪代理目标和 KL 惩罚的 GRPO 流程）：与传统方法相比，训练代码几乎只需替换“每条回复的优势计算方式”，既不需要像序列多回复生成那样改造提示词格式，也不需要设计外部语义距离分类器或聚类器。同时，因为外层是对奖励函数分布取期望，即使奖励分布包含连续或无限多个奖励函数，也只需每步独立采样 $m$ 个奖励函数即可获得无偏梯度，计算复杂度与总奖励空间大小解耦。

### 损失函数 / 训练策略
论文在三类不同规模的实验中使用了对应的策略梯度优化配置，所有对比方法仅在“如何从采样动作集合计算每个动作的优势”上存在差异：
- **冲突偏好小 Transformer 实验**（Section 5.1 / Appendix D.2）：从零训练 3 层因果 Transformer（嵌入维度 64、单头注意力、词表大小 20），采用 on-policy REINFORCE 风格更新，Adam 学习率固定为 $2\times 10^{-4}$，每批 256 个提示词、每个提示词采样 $n=16$ 个动作（温度 1.0），共训练 2048 步。
- **一维连续状态-动作不确定奖励实验**（Section 5.3 / Appendix D.4）：策略为 2 层 ReLU MLP（每层 64 隐单元）输出 128 个均匀离散动作桶上的分类分布，6 个高斯衰减奖励函数的非均匀权重为 $(0.3, 0.2, 0.2, 0.1, 0.1, 0.1)$；Adam 学习率 $3\times 10^{-4}$，批大小 128，动作组大小 $n=8$，训练 100,000 步；ROSA +Max 仅使用极小熵系数 0.01，对比 PG 的低熵（0.1）与高熵（0.8）正则化。
- **MATH 数学推理大模型后训练实验**（Section 5.2 & 5.3 / Appendix D.3 & D.5）：基座为指令微调版 Gemma 2 2B，在 MATH 训练集（7500 题）上采用 GRPO 风格管线训练 10,000 步，最大序列长度 2048，bfloat16 精度，Adam（$\beta_1=0.9, \beta_2=0.95$）固定学习率 $10^{-7}$，每步 16 个提示词、每题采样 $n=8$ 条回复（温度 1.0），每批滚动数据做 4 次梯度步，PPO 裁剪系数 $\epsilon=0.2$，KL 惩罚系数 $0.001$，不做优势归一化且将绝对优势裁剪在 10 以内。

## 实验关键数据

### 主实验
论文的核心实验以曲线图与理论性质对照表呈现（正文未提供数值表格，具体趋势来自 Table 1 及 Figures 2、5、6、7、8）。下表先汇总论文 Table 1 给出的理论与优化性质对比：

| 目标方法 | 保持奖励最大化最优解 | 正确排序次优策略 | 最优解为随机多样策略 | 直接采样无偏梯度 | 支持任意奖励分布 |
|---|---|---|---|---|---|
| Entropy Regularization | ✗ | ✗ | ✓ | ✓ | N/A |
| Diversity Bonus | ✓ / ✗ | ✗ | ✓ | ✓ | N/A |
| MORL (ESR) | ✗ | ✗ | ✗ | ✓ | ✗ |
| MORL (SER) | ✗ | ✗ | ✓ | ✗ | ✗ |
| **ROSA（本文）** | **✓** | **✓** | **✓** | **✓** | **✓** |

下表整理了论文四大实证场景的核心对比结果（原论文以 pass@$k$ 曲线和二维概率密度图展示，关键观测均直接摘自正文与图注）：

| 实验场景 | 模型与数据 | 奖励分布设定 | 对比基线表现 | ROSA (+Max / +Softmax) 表现 |
|---|---|---|---|---|
| 冲突偏好序列生成（Sec. 5.1, Fig. 5） | 3 层小 Transformer，512 训练 / 512 评测整数序列 | $R_1$ 偏好同奇偶（+1/-1/0），$R_2 = -R_1$ 偏好反奇偶 | Vanilla PG 及带乘性多样性奖励的 PG 因奖励相互抵消完全无法学习，pass@$k$ 曲线与未训练 Base 模型重合 | 从 $k=1$ 约 50% 起步，随 $k$ 增大同时生成两种奇偶答案，成功平衡完全对立的偏好 |
| 多正确解：长度多样性推理（Sec. 5.2, Fig. 6） | Gemma 2 2B，MATH 训练，MATH500 评测 | $m=4$ 个等权奖励，要求 `\boxed{}` 答案正确且字符长度分别落在 $[0,400]$、$[400,1600]$、$[1600,4000]$、$[4000,40000]$ | Vanilla PG 坍缩到单一主流长度区间（主要集中在 400–1.6k 字符），其余长度区间覆盖极差 | 整体 pass@$k$ 正确率与 Vanilla PG 持平，同时能在全部 4 个目标长度区间内均匀采样正确答案 |
| 连续域不确定奖励（Sec. 5.3, Fig. 7 & 18） | 2 层 MLP，1D 状态-动作（128 桶） | 6 个非均匀加权高斯奖励，权重 $(0.3, 0.2, 0.2, 0.1, 0.1, 0.1)$ | 低熵 PG（0.1）坍缩到权重最高模式；高熵 PG（0.8）虽扩大覆盖但在无奖励区域也分配大量错误动作概率 | 按各奖励函数的权重比例精准覆盖全部 6 个奖励模式，且不向低奖励区域泄漏概率质量 |
| 噪声评判器集成与跨域泛化（Sec. 5.3, Fig. 8） | Gemma 2 2B，MATH 训练，MATH 域内与 AIME 2025 零样本评测 | 8 个评判器中仅 6 / 3 / 1 个正确（评判准确率 75% / 37.5% / 12.5%），学习器未知真伪 | Vanilla PG 与悲观集成基线（Ensemble min、Ensemble mean−stddev）在噪声升高时性能显著下滑 | 在不同噪声比例下域内性能均更稳健，且在未见过的 AIME 2025 上零样本 pass@$k$ 表现优于基线 |

### 消融实验
论文通过理论分析与受控对比对关键组件和超参数进行了系统剖析（对应 Sec. 3.2–4.2、Appendix B.1、Appendix C.3 及 Fig. 2–4、9–10、12–16）：

| 分析维度 / 配置 | 关键现象与结果 | 说明 |
|---|---|---|
| 集合函数选择：$f_{\text{mean}}$ vs $f_{\max}$ vs $f_{\text{Softmax}}$ | $f_{\text{mean}}$ 退化为确定性最优解；$f_{\max}$ 与 $f_{\text{Softmax}}$ 均收敛到最大多样性最优解，但 $f_{\max}$ 在高正确率时有效优势迅速归零，而 $f_{\text{Softmax}}$ 随逆温度 $\sigma$ 保持平滑非零梯度 | Softmax 在不改变最优解多样性的前提下缓解了 Max 留一法梯度的稀疏性（Fig. 10） |
| 动作集合大小 $n$（相对奖励数 $m$） | 均匀二值奖励下任意 $n \ge 2$ 理论最优解相同；但最优点处 Hessian 对角项为 $-n(n-1)(1-1/m)^{n-2}$，在 $n \approx 2m$ 处绝对值最大，$n \gg 2m$ 时迅速衰减趋近 0 | 过大的 $n$ 会使目标景观提前变平、拖慢优化，实践建议选择 $2 \le n < 2m$（Lemma 3.3, Fig. 9） |
| 奖励分布权重 $\alpha_i$（均匀 vs 非均匀） | 当 $\alpha_1 \ge \dots \ge \alpha_m$ 非均匀时，ROSA +Max 最优策略按闭式解 $p_i^* = 1 - \frac{(k-1)\alpha_i^{-1/(n-1)}}{\sum_{j=1}^k \alpha_j^{-1/(n-1)}}$ 仅激活前 $k$ 个奖励模式 | 可通过调节奖励分布权重与 $n$ 连续控制多样性与主模式集中度之间的权衡（Prop. 4.2, Fig. 4） |
| 多样性加成形式（乘性单样本 / 乘性集合级 / 加性） | 乘性多样性对应的成功次数函数 $\tilde{f}(k)=k(n-k)/(n-1)$ 非单调，在 $k \approx n/2$ 处最高，导致 50-50 选好坏动作反而优于几乎全选好动作；加性奖励则对系数 $\alpha \in \{0.1, 1, 2\}$ 高度敏感 | 揭示了现有多样性奖励扭曲次优策略排序的数学根源（Appendix C.3, Fig. 12–15） |

### 关键发现
- **“奖励不确定性 + 非线性集合函数”缺一不可**：单有奖励分布而用线性均值（标准 PG）会因期望线性性发生偏好抵消或模式坍缩；单有非线性集合最大值（best-of-$n$）而只有一个奖励函数时，最优解仍是确定性策略。只有两者结合，才能在不损害期望奖励的前提下保证随机策略成为唯一全局最优。
- **动作集合规模 $n$ 并非越大越好**：虽然理论最优点在均匀奖励下对所有 $n \ge 2$ 不变，但 $n$ 远大于 $2m$ 会让留一法有效优势过早归零、损失曲率变平，反而不利于梯度优化。
- **噪声评判器下的鲁棒性可直接转化为推理泛化收益**：在 8 个评判器中哪怕只有 1 个或 3 个正确（12.5% / 37.5% 准确率），ROSA 不会像标准 PG 或悲观集成那样过拟合错误共识或过度保守，从而在零样本 AIME 2025 上获得更高的 pass@$k$。

## 亮点与洞察
- **用“奖励不确定性”重新定义多样性**：把多样性从启发式的外部正则项提升为贝叶斯式的理性决策响应，使最优策略自然把概率质量严格限制在“至少在某个合理奖励函数下最优”的动作支撑集内，彻底避免了熵正则化给垃圾动作分概率的顽疾。
- **用成功次数函数统一解释多样性奖励的失败机理**：作者将乘性多样性奖励改写为 ROSA 框架下的成功次数函数 $\tilde{f}(k) = k(n-k)/(n-1)$，一眼看穿其违背 Theorem 4.1 单调性条件、在 $k \approx n/2$ 达到峰值从而惩罚高正确率策略的本质缺陷，非常具有理论洞察力。
- **极低改造成本的工程可迁移性**：ROSA 只需把现有 GRPO / REINFORCE 后训练中“标量奖励算优势”的步骤替换为对 $m$ 个奖励函数分别做留一法集合优势再平均，即可无缝迁移到代码多解法生成、药物分子多峰探索、主观写作多风格对齐以及基于奖励模型集成的抗过优化（reward over-optimization）训练中。

## 局限与展望
- **依赖先验给定的奖励函数分布 $\rho$**：作者在 Section 3.2 坦承，与不需额外信息的熵正则化相比，ROSA 需要显式构造或采样奖励函数分布 $\rho$（例如多规则奖励、不同风格/长度约束或奖励模型集成）；在难以显式定义多组奖励函数的开放域任务中，如何自动构造高质量的 $\rho$ 仍是开放问题。
- **理论分析与实验范围的局限**：核心最优解定理（Proposition 3.2、Theorem 4.1、Proposition 4.2）主要在单状态、二值独热且最优动作互不相交的奖励假设下给出；同时整篇工作聚焦在语境赌博机设定，尚未给出多步 MDP 序列决策中的完整扩展，且大模型实验主要在 2B 规模的 Gemma 2 模型与 MATH / AIME 2025 上完成，正文实验结果均以曲线图呈现而缺少精确汇总数值表。
- **改进方向**：未来可将 ROSA 推广到连续动作与非独热一般奖励的闭式最优性分析，探索更丰富的单调凹集合函数家族（如自适应温度的 Softmax 或排序加权函数），并与自动化的奖励模型集成/贝叶斯后验采样结合，用于更大规模推理模型与多轮智能体后训练。

## 相关工作与启发
- **vs Best-of-$n$ / Pass@$k$ 策略梯度（Tang et al., 2025; Walder & Karkhanis, 2026）**: 它们在单一标量奖励下对动作集合优化 $\max$ 或推理时目标，理论最优解仍是确定性策略；ROSA 将其推广到奖励函数分布 $\rho$ 上，使随机多样策略成为唯一最优解，且当 $\rho$ 退化为单点分布时严格还原为 best-of-$n$ 目标。
- **vs ReMax（Koyamada et al., 2022; Nishimori et al., 2026）**: ReMax 在赌博机设定下与 ROSA +Max 形式一致，但 ReMax 主要面向 MDP 探索且不显式维护奖励分布（而是借非平稳 Q 函数充当隐式分布），把随机性当作寻找更好确定性策略的过渡工具；ROSA 则面向生成式模型后训练，显式以奖励不确定性建模并直接把校准的随机策略作为最终目标。
- **vs 多样性奖励加成（Li et al., 2025; Hamid et al., 2026; Orney et al., 2026）**: 它们通过成对距离或聚类数乘以任务奖励来显式鼓励多样性，但会扭曲次优策略排序且可能引入梯度偏差；ROSA 无需人工设计语义距离度量，只要集合函数满足严格递增与凹性即可保证无偏梯度与正确的策略排序。
- **vs 向量策略优化 VPO（Bahlous-Boldi et al., 2026）**: 同期工作在单一序列 rollout 内顺序生成多条回复并用 Dirichlet 随机线性标量化做 Pareto 优化；本文指出其目标本质上是 ROSA +Max 在随机线性标量化奖励分布下的特例，而 ROSA 的并行采样无需改造提示词格式，且天然支持动作级留一法方差缩减。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将行为多样性重构为对奖励不确定性的理性响应，在理论与算法上统一了策略梯度、best-of-$n$ 与多目标标量化。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖理论景观模拟、冲突偏好、多长度正确解、连续域不确定奖励与噪声评判器跨域泛化，但大模型规模仅验证至 2B 且缺少精确数值汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰、动机直击痛点，定理推导、直观图示与和相关领域的对比讨论都非常扎实。
- 价值: ⭐⭐⭐⭐⭐ 为解决大模型 RL 后训练模式坍缩与奖励过优化提供了极简、无偏且可直接接入 GRPO 管线的通用基础框架。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Behaviour Policy Optimization: Provably Lower Variance Return Estimates for Off-Policy Reinforcement Learning](../../AAAI2026/reinforcement_learning/behaviour_policy_optimization_provably_lower_variance_return_estimates_for_off-p.md)
- [\[NeurIPS 2025\] Robust and Diverse Multi-Agent Learning via Rational Policy Gradient](../../NeurIPS2025/reinforcement_learning/robust_and_diverse_multi-agent_learning_via_rational_policy_gradient.md)
- [\[ICLR 2026\] EUBRL: Epistemic Uncertainty Directed Bayesian Reinforcement Learning](../../ICLR2026/reinforcement_learning/eubrl_epistemic_uncertainty_directed_bayesian_reinforcement_learning.md)
- [\[ICLR 2027\] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models](idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models.md)
- [\[ICLR 2026\] Selective Expert Guidance for Effective and Diverse Exploration in Reinforcement Learning of LLMs](../../ICLR2026/reinforcement_learning/selective_expert_guidance_for_effective_and_diverse_exploration_in_reinforcement.md)

</div>

<!-- RELATED:END -->
