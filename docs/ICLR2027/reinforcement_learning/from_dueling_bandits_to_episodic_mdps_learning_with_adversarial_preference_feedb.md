---
title: >-
  [论文解读] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback
description: >-
  [ICLR 2027][强化学习][偏好强化学习] 本文首次提出对抗性状态级偏好反馈的回合制 MDP 模型（state-wise PbMDPs），在 Borda 分数损失下分别设计了极小极大最优的全局占据测度优化算法与闭式更新的策略优化算法，并证明了动作依赖的状态转移会将 $T^{2/3}$ 遗憾界严格放大 $H^{1/3}$ 倍。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "偏好强化学习"
  - "对决老虎机"
  - "对抗性马尔可夫决策过程"
  - "Borda 分数"
  - "极小极大遗憾界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback

**会议**: ICLR 2027  
**arXiv**: [2507.11706](https://arxiv.org/abs/2507.11706)  
**OpenReview**: [https://openreview.net/forum?id=DTySOElXfw](https://openreview.net/forum?id=DTySOElXfw)  
**领域**: 强化学习  
**关键词**: 偏好强化学习, 对决老虎机, 对抗性马尔可夫决策过程, Borda 分数, 极小极大遗憾界  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/](https://papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/)  

## 一句话总结
本文首次提出对抗性状态级偏好反馈的回合制 MDP 模型（state-wise PbMDPs），在 Borda 分数损失下分别设计了极小极大最优的全局占据测度优化算法与闭式更新的策略优化算法，并证明了动作依赖的状态转移会将 $T^{2/3}$ 遗憾界严格放大 $H^{1/3}$ 倍。

## 研究背景与动机
从成对偏好反馈而非显式数值奖励中学习，是偏好强化学习（PbRL）与对决老虎机（dueling bandits）的核心议题。经典的对决老虎机通常假设存在 Condorcet 赢家或潜在效用函数，但在真实交互中人类偏好常出现非传递甚至循环现象；采用对任意偏好矩阵都有定义的 Borda 赢家虽能规避这一局限，却仍停留在无状态单步决策，无法刻画推荐界面或交互式排序中「向用户展示的候选对不仅产生点击偏好，还会改变用户下一时刻上下文状态」的动态耦合。另一方面，现有的 PbRL 理论大多围绕整条轨迹或轨迹片段的成对比较展开，与状态级成对比较在反馈粒度、决策单元和转移依赖上截然不同，彼此无法直接归约。

一旦将对决老虎机推广到带对抗性偏好的回合制表格型 MDP，核心矛盾立刻浮现：估计某个状态的 Borda 分数需要对有序臂对做均匀随机比较，但学习器访问该状态的概率可能极低，直接除以访问概率会导致估计器二阶矩爆炸；与此同时，由于状态转移依赖于所选的有序臂对，不能像无状态对抗性对决老虎机那样从两个边缘分布独立采样，否则会破坏下一步的状态分布。在计算层面，基于占据测度凸多面体的全局优化每回合都要解一次覆盖全状态空间的凸规划，难以扩展到更大规模或结构化 MDP。

本文针对这一空白提出了状态级偏好 MDP（state-wise PbMDPs）形式化框架，在 Borda 分数诱导的损失下系统刻画了已知与未知转移核的遗憾界，并给出了信息论下界。**核心 idea：一方面通过将均匀探索硬编码进占据测度约束多面体，使 FTRL 迭代直接抵消状态访问概率倒数从而拿到 $\widetilde{\Theta}((H^3SK)^{1/3}T^{2/3})$ 极小极大最优界；另一方面构造兼顾当前状态即时偏好与后续轨迹期望损失的混合 Q 函数估计器，结合扩张探索奖励实现闭式策略优化。**

## 方法详解

### 整体框架
在分层回合制表格型 MDP 中，每回合包含 $H$ 步，状态空间大小为 $S$，动作空间为 $K$ 个臂构成的有序对 $\mathcal{A}=[K]\times[K]$（记 $A=K^2$）。对手在回合开始前选定任意偏好矩阵 $\mathsf{P}_t(s,(i,j))$，学习器只观察所选臂对的伯努利胜负反馈 $o_t$，而真实损失由偏移 Borda 分数 $b_t(s,i)=\frac{1}{K}\sum_{j=1}^K(\mathsf{P}_t(s,(i,j))-1)$ 诱导为 $\ell_t(s,(a^{\mathrm{L}},a^{\mathrm{R}}))=-\frac{1}{2}(b_t(s,a^{\mathrm{L}})+b_t(s,a^{\mathrm{R}}))$。

围绕这一设定，论文并行设计了两条算法路线，并均推广至未知转移核：第一条是**全局优化路线**，在施加均匀探索下界的占据测度多面体上运行负香农熵 FTRL，执行由占据测度诱导的混合策略并用单次均匀比较无偏估计全臂 Borda 分数；第二条是**策略优化路线**，在每个状态独立维护臂对分布，借助性能差引理将问题分解为逐状态在线线性优化，利用新设计的偏好 Q 估计器与探索奖励做闭式指数权重更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["回合开始：状态转移核 P / 置信集"] --> B["约束多面体上的全局 FTRL<br/>在 Ω_ρ 上求占据测度与残差策略"]
    A --> C["逐状态闭式策略优化<br/>结合混合 Q 估计与扩张奖励更新"]
    B --> D["执行含均匀探索的策略<br/>采样 Z_t(s) 并观察成对偏好 o_t"]
    C --> D
    D --> E["单次均匀比较 Borda 估计<br/>由 o_t 构造全臂损失估计"]
    E -->|全局路线：除以 ρ q_t(s) 或 UCB| B
    E -->|策略路线：拆分为当前与后续轨迹| C
```

### 关键设计

**1. 单次均匀比较 Borda 估计：用一次随机对决同时估计当前状态全部臂对的损失**

在状态级偏好反馈下，学习器每步只看到一对臂的二元胜负结果，既看不到数值损失，也无法像无状态对决老虎机那样对两个臂做独立边缘采样（那样会改变依赖有序臂对的状态转移分布）。本文观察到偏移 Borda 分数本质上是与均匀随机对手比较的胜率，因此只要在访问到的状态 $s$ 以概率 $\rho$（或 $\gamma$）触发均匀随机采样 $a_{t,s}\sim\mathsf{Unif}([K]\times[K])$，就能仅凭这一条伯努利反馈同时为所有 $K$ 个臂构造无偏估计：

$$\widehat{b}_t(s,i)=K\mathbbm{1}\bigl[a_{t,s}^{\mathrm{L}}=i\bigr]\bigl(o_t(s,a_{t,s}^{\mathrm{L}},a_{t,s}^{\mathrm{R}})-1\bigr)$$

该估计器的条件二阶矩至多为 $K$，从而把臂对空间 $A=K^2$ 的方差维度压回到与臂数 $K$ 线性相关。由于所有臂的分数来自同一次均匀比较，后续无需在每个状态反复采样即可还原该状态全部 $K^2$ 个臂对的损失估计，为两条优化路线提供了统一的基础模块。

**2. 约束多面体上的全局 FTRL：内化均匀探索以抵消低访问概率状态的方差爆炸**

若直接套用标准占据测度 FTRL 并在执行阶段把策略与均匀分布混合，执行策略的真实占据测度就会偏离 FTRL 迭代点，导致重要性加权项中的 $1/q(s)$ 无法被 FTRL 稳定项里的权重 $q(s,a)$ 抵消，稀疏访问状态会让方差失控。本文直接把探索要求写进线性可行域，定义受限占据测度多面体 $\Omega_\rho=\{q\in\Omega:\forall(s,a),\ q(s,a)\ge \rho q(s)/A\}$，并在 $\Omega_\rho$ 上运行负香农熵正则化的 FTRL。

执行阶段不再额外混入噪声，而是把 FTRL 输出的策略 $\pi_t=\pi^{\widetilde{q}_t}$ 精确拆解为 $(1-\rho)\pi_t^{\mathrm{r}}+\rho/A$，在每个访问状态先掷概率为 $\rho$ 的硬币 $Z_t(s)$，命中时均匀选对、否则按残差策略 $\pi_t^{\mathrm{r}}$ 采样。这样执行策略的占据测度与 $\widetilde{q}_t$ 完全一致，构造无偏估计 $\widetilde{b}_t(s,i)=\mathbb{I}_t(s)Z_t(s)\widehat{b}_t(s,i)/(\rho\widetilde{q}_t(s))$ 后，FTRL 二阶稳定项中的 $\widetilde{q}_t(s,a)$ 与分母 $\widetilde{q}_t(s)$ 精确约去，把每回合方差压到 $SK/\rho$。将比较基线投影到 $\Omega_\rho$ 只付出 $\rho H^2 T$ 的探索代价，平衡学习率 $\eta$ 与探索率 $\rho$ 即得极小极大最优的 $O((H^3SK\log(SK))^{1/3}T^{2/3})$ 遗憾界。

**3. 逐状态闭式策略优化：混合 Q 函数估计器与扩张探索奖励**

全局 FTRL 每回合都需在 $O(SK^2)$ 维多面体上求解凸规划，计算开销大且不便拓展。为实现闭式更新，Algorithm 2 基于性能差引理在每个状态单独运行指数权重（负熵 FTRL）更新，但偏好反馈下标准轨迹累计损失的 Q 估计器不再适用：当前状态 $s$ 只要被访问到，一次均匀比较就能给出所有臂对 $a$ 的即时损失估计 $\widehat{\ell}_t(s,a)$；而未来步骤的累计损失 $\widehat{L}_{t,h(s)+1}$ 只能在确实执行了 $(s,a)$ 之后沿后续轨迹观测。论文据此构造了分段加权的混合 Q 估计器：

$$\widehat{Q}_t(s,a)=\frac{\mathbb{I}_t(s)\pi_t(a\mid s)\widehat{\ell}_t(s,a)+\mathbb{I}_t(s,a)\widehat{L}_{t,h(s)+1}}{q_t(s,a)+\delta}$$

其中后续步骤的每步损失采用对当前策略取期望的 $\sum_{a'}\pi_t(a'\mid s_{t,j})\widehat{\ell}_t(s_{t,j},a')$，避免直接代入实际执行臂对引入条件偏差（因为 $\widehat{b}_t$ 正是由该次执行的臂对算出）。同时，由于性能差引理中的权重是最优策略的访问概率 $q^{\pi^*}(s)$ 而估计误差随当前策略访问概率 $q_t(s)$ 变小而增大，算法引入基于动态规划计算的探索奖励 $M_t(s,a)=Q^{\pi_t}(s,a;m_t)$（其中 $m_t(s)=2\delta H\sum_a\widetilde{\pi}_t(a\mid s)/(q_t(s,a)+\delta)$），在指数更新 $\widetilde{\pi}_{t+1}(a\mid s)\propto\widetilde{\pi}_t(a\mid s)\exp(-\eta(\widehat{Q}_t(s,a)-M_t(s,a)))$ 中激励探索低访问状态，从而将遗憾界控制在 $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3})$。

**4. 未知转移核扩展与动作依赖下界构造**

当转移核 $P$ 未知时，两条路线均引入基于经验计数与 Bernstein 型置信区间的转移置信集 $\mathcal{P}_{k_t}$（或 $\mathcal{C}_{k_t}$），按倍增轮次更新：全局路线将优化域替换为三元组扩展占据测度多面体 $\mathcal{X}_\rho(\mathcal{P}_{k_t})$，并用动态规划求出的状态访问概率上置信界 $u_t(s)=\max_{P'\in\mathcal{P}_{k_t}}q^{P',\pi_t}(s)$ 替换估计器分母；策略优化路线则把分母中的 $q_t(s,a)$ 换为上置信界 $\bar{q}_t(s,a)$，并在扩张奖励的 $m_t(s)$ 中加入置信区间宽度 $\bar{q}_t(s,a)-\underline{q}_t(s,a)$ 且按 $(1+1/H)$ 因子反向传播。两者的转移估计代价均为 $O(\sqrt{T})$ 量级的低阶项，不改变主项阶数。

为刻画问题本质难度，论文还构造了 $M=\Theta(S/H)$ 条并行链的下界实例：在每条链前 $L=\Theta(H)$ 层的正常状态 $x_{c,h}$ 上，唯一能区分最优臂 $m\in\mathcal{K}_g$ 的比较恰好是涉及劣质臂集合 $\mathcal{K}_b$ 的臂对，而一旦选择这类臂对就会立即跳转至惩罚链 $z_{c,h+1}$，并在末尾 $R=\Theta(H)$ 层持续承受常数级额外损失。由此每次有效信息探测的代价从无状态时的 $O(1)$ 暴涨至 $\Omega(H)$，最终导出 $\Omega(\min\{HT,(H^3SK)^{1/3}T^{2/3}\})$ 下界；对比作者在附录 F 证明的动作无关转移下界 $\widetilde{\Theta}((H^2SK)^{1/3}T^{2/3})$，严格分离出了动作依赖转移带来的 $H^{1/3}$ 额外代价。

### 损失函数 / 训练策略
两条算法均无神经网络训练，核心超参数为学习率 $\eta$ 与探索率 $\rho$（或 $\gamma$）。在已知转移设定下，全局优化取 $\eta=(\log(SA)/(T\sqrt{SK}))^{2/3}$、$\rho=\min\{1/2,\sqrt{\eta SK}/H\}$；策略优化取 $\gamma=\min\{1/2,\Theta((SK^3\log A/(H^2T))^{1/3})\}$、$\delta=2\eta(K/\gamma+H)$，并保证 $\eta\le 1/(9H^2)$。未知转移版本在计数翻倍时切换 epoch，全局路线对置信集取历次交集以保持可行域单调收缩，策略优化则直接使用当期置信集 $\mathcal{C}_{k_t}$。

## 实验关键数据

### 主实验
本文以理论分析为主，在附录 G 中于下界构造的小规模已知转移实例上验证了两种算法的遗憾增长率、规模敏感性与运行时间。下表汇总了理论主结果（Table 1）与规模/时间实测结论（Appendix G.2–G.4）。

| 设定 | 算法 / 结果 | 遗憾界（省略 $\min\{HT,\cdot\}$） | 备注 |
|------|------|------|------|
| 极小极大下界 | Theorem 3 | $\Omega((H^3SK)^{1/3}T^{2/3})$ | 动作无关转移时为 $\widetilde{\Theta}((H^2SK)^{1/3}T^{2/3})$ |
| 已知转移 | 全局优化（Algorithm 1, Theorem 1） | $\widetilde{O}((H^3SK)^{1/3}T^{2/3})$ | 匹配下界（仅差对数因子） |
| 已知转移 | 策略优化（Algorithm 2, Theorem 2） | $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3})^\dagger$ | 闭式更新，比全局界大 $H^{1/3}K^{2/3}$ |
| 未知转移 | 全局优化（Algorithm 3, Theorem 8） | $\widetilde{O}((H^3SK)^{1/3}T^{2/3}+HSK\sqrt{T})^\dagger$ | 转移估计仅引入低阶项 |
| 未知转移 | 策略优化（Algorithm 4, Theorem 17） | $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3}+H^2SK\sqrt{T})^\dagger$ | 转移估计仅引入低阶项 |

$^\dagger$ 省略关于 $T$ 为多对数阶或低阶的附加项（未知转移中还含 $HS^4K^2$ / $H^2S^4K^2$ 项）。

### 消融实验
附录 G 通过固定问题实例检验了不同 $T$、规模参数 $(S,H,K)$ 与运行时间的对照表现（已知转移，在单线程 ARM64 macOS 环境下运行 20,000 回合测速）：

| 实验维度 | 配置细节 | 全局优化（Algorithm 1） | 策略优化（Algorithm 2） | 说明 |
|------|------|------|------|------|
| 遗憾 vs 回合数 $T$ | $H=3,S=6,K=6$；全局 $T\in[3\times10^5,3\times10^6]$，策略扩至 $3\times10^7$ | 对数回归斜率 `0.65` | 总斜率 `0.78`；相邻斜率由 `0.85` 降至 `0.72` | 均与理论 $T^{2/3}\approx0.67$ 趋势一致 |
| 问题规模敏感性 | $T=20{,}000$，单变量扫描 $S\in\{10,18,34,66\}$、$H\in\{3,5,9,17\}$（固定 $S=34$）、$K\in\{6,8,12,16\}$ | 随 $S,K$ 上升，随 $H$ 基本不变 | 随 $S,K$ 上升，随 $H$ 略微下降 | 反映 $H$ 增大时固定 $S$ 下链数 $M$ 减少 |
| 单线程运行时间 | 5 组 $(H,S,K)$ 配置，每组 $T=20{,}000$、5 次配对重复 | 需每回合求解凸规划 | 比全局优化快 `4.8x` 至 `17.1x`（中位数比值） | 闭式更新显著降低墙钟时间 |

### 关键发现
- 全局优化在对数坐标下的经验斜率为 `0.65`，非常贴合定理 1 的 $2/3$ 次方规律；策略优化在较小 $T$ 时受低阶项与探索率限制斜率偏高（`0.85`），随着 $T$ 增至 $3\times 10^7$ 逐步收敛至 `0.72`，逼近理论指数 `2/3`。
- 策略优化虽然在遗憾上界上比全局优化多出 $H^{1/3}K^{2/3}$ 因子（且在 $c_e=1$ 时有 9/10 的中小规模配置会触发 $\gamma=1/2$ 退化，需要调小探索系数 $c_e=0.14$），但省去每回合凸规划后运行速度快了 `4.8` 到 `17.1` 倍，在大状态/大动作空间下更具工程可用性。
- 理论对比表明，一旦状态转移依赖所选臂对，信息探测就会产生跨步惩罚，使极小极大遗憾严格从 $(H^2SK)^{1/3}T^{2/3}$ 升至 $(H^3SK)^{1/3}T^{2/3}$。

## 亮点与洞察
- **把均匀探索编进占据测度多面体而非事后混合**：直接约束 $\Omega_\rho$ 让 FTRL 输出的占据测度与实际执行策略完全重合，从而在分析中无缝消去 $1/\widetilde{q}_t(s)$ 权重。这一思路对任何需要显式探索且采用在线线性优化的受限反馈 MDP 都有参考价值。
- **混合 Q 估计器的方差与偏差拆分**：利用「单次均匀比较可得当前状态全臂损失，而后续轨迹只能反推已执行动作的未来回报」的结构差异，把即时项和未来项分别乘以 $\mathbb{I}_t(s)\pi_t(a\mid s)$ 与 $\mathbb{I}_t(s,a)$，并在未来步用策略期望替代实现动作，干净地绕开了偏好估计中的条件相关性偏差。
- **清晰分离「状态转移耦合」的信息论代价**：用并行链加惩罚态的下界证明，把「探测 Borda 赢家」与「跳入持续 $R=\Theta(H)$ 步的高损状态」绑定，精准刻画出 $H^{1/3}$ 倍的转移耦合代价，并与动作无关转移的 $\widetilde{\Theta}((H^2SK)^{1/3}T^{2/3})$ 形成完整闭环。

## 局限与展望
- **策略优化的遗憾界仍有 $H^{1/3}K^{2/3}$ 缺口**：Algorithm 2 的主项为 $(H^4SK^3)^{1/3}T^{2/3}$，距离极小极大下界 $(H^3SK)^{1/3}T^{2/3}$ 仍有差距，且在未知转移下两个算法都带有 $HS^4K^2$ / $H^2S^4K^2$ 等未优化的附加项。
- **强依赖 Borda 分数的线性可加结构**：估计器核心依赖于 Borda 分数是偏好概率的均匀线性平均，无法直接套用到 Condorcet 赢家或 von Neumann（Nash 均衡）赢家等非线性偏好目标。
- **仅覆盖表格型 MDP 与遗忘型对抗环境**：未给出随机环境下的对数遗憾或 best-of-both-worlds 保证（将 $T^{2/3}$ 极小极大问题与自适应学习率结合仍有挑战），也尚未扩展到线性 MDP、函数逼近以及对抗性轨迹比较反馈；此外实证部分仅限于极小规模已知转移合成实例，未测试未知转移版本。

## 相关工作与启发
- **vs Saha et al. (2021)（对抗性 Borda 对决老虎机）**：他们研究无状态设定（等价于本文 $H=1$），通过独立采样两臂并逆概率加权达到 $\widetilde{\Theta}(K^{1/3}T^{2/3})$；本文将其扩展到带动作依赖转移的回合制 MDP，证明独立边缘采样会破坏转移分布，转而用约束多面体与混合 Q 估计解决了多步信用分配问题。
- **vs Jin et al. (2020a) / Luo et al. (2021)（对抗性表格型 MDP）**：这两类工作分别奠定了占据测度 FTRL 与带扩张奖励的策略优化范式，但假设每步能观测数值损失反馈；本文将其迁移至二元偏好反馈，主要新增了均匀比较 Borda 估计器、内化探索多面体 $\Omega_\rho$ 以及分段无偏的混合 Q 估计器。
- **vs 轨迹比较型 PbRL（Christiano et al., 2017; Saha et al., 2023; Wu & Sun, 2024）**：轨迹比较类方法每回合比较两条完整轨迹并大多依赖随机环境或潜在奖励模型，而本文聚焦状态级有序臂对比较、允许非传递对抗偏好且允许转移依赖展示的臂对，更贴合交互式推荐/排序场景，两者无法直接归约。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立对抗性状态级偏好 MDP 模型并刻画其精确极小极大遗憾界，下界构造与内化探索多面体极具巧思。
- 实验充分度: ⭐⭐⭐☆☆ 属纯理论工作，附录仅在已知转移的小规模合成实例上验证了标度律与运行时间，缺少未知转移及更贴近实际场景的实验。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、算法动机、技术难点拆解和证明直觉都非常清晰，主文与附录组织严谨。
- 价值: ⭐⭐⭐⭐☆ 为状态级偏好强化学习建立了坚实的理论基准，但策略优化的 $H^{1/3}K^{2/3}$ 理论缺口及向函数逼近的扩展仍有待后续突破。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Video-Based Optimal Transport for Feedback-Efficient Offline Preference-Based Reinforcement Learning](../../ICML2026/reinforcement_learning/video-based_optimal_transport_for_feedback-efficient_offline_preference-based_re.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICLR 2026\] Causally Robust Reward Learning from Reason-Augmented Preference Feedback](../../ICLR2026/reinforcement_learning/causally_robust_reward_learning_from_reason-augmented_preference_feedback.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)

</div>

<!-- RELATED:END -->
