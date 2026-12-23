---
title: >-
  [论文解读] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness
description: >-
  [ICLR 2027][强化学习][奖励加权自训练] 本文对每 $S \ge 1$ 步梯度更新才同步一次采样策略的广义 REINFORCE 算法 RE($S$) 建立了统一收敛理论，证明在多臂赌博机与 Softmax 参数化下它对任意固定 $S$ 均全局收敛且渐近速率同为 $\Theta(1/T)$，并在弱初始化下可通过适度离线更新将收敛步数从 $\Omega(x^{-(K-1)})$ 加速至 $O(x^{-1}\log(1/x))$。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "奖励加权自训练"
  - "离线策略学习"
  - "REINFORCE"
  - "Softmax 策略梯度"
  - "收敛速率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness

**会议**: ICLR 2027  
**arXiv**: [2609.36945](https://arxiv.org/abs/2609.36945)  
**OpenReview**: [https://openreview.net/forum?id=9jX7SBDfMl](https://openreview.net/forum?id=9jX7SBDfMl)  
**领域**: 强化学习  
**关键词**: 奖励加权自训练, 离线策略学习, REINFORCE, Softmax 策略梯度, 收敛速率  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/](https://papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/)  

## 一句话总结
本文对每 $S \ge 1$ 步梯度更新才同步一次采样策略的广义 REINFORCE 算法 RE($S$) 建立了统一收敛理论，证明在多臂赌博机与 Softmax 参数化下它对任意固定 $S$ 均全局收敛且渐近速率同为 $\Theta(1/T)$，并在弱初始化下可通过适度离线更新将收敛步数从 $\Omega(x^{-(K-1)})$ 加速至 $O(x^{-1}\log(1/x))$。

## 研究背景与动机
在多臂赌博机、强化学习（RL）以及大语言模型（LLM）后训练中，许多主流方法都可以统一看作在模型自生成且按奖励加权的数据上进行微调。经典的策略梯度理论（如 REINFORCE 与 Softmax 策略梯度）通常依赖在线策略（on-policy）采样，一旦采样分布滞后于当前训练策略，传统方法往往需要引入信赖域约束或重要性采样比率裁剪（如 TRPO、PPO、IMPALA）来维持稳定性；在工程上，这也促使主流 RLHF 框架投入大量开销用于频繁同步推理与训练权重。

然而，在 LLM 推理与对齐实践中，STaR、RAFT、ReST、$\text{ReST}^{\text{EM}}$、Llama 2 拒绝采样微调以及 AsymRE 等奖励引导的自训练（reward-guided self-training）方法却走了一条截然不同的路线：推理引擎长期使用冻结的旧策略生成大批样本，训练侧直接用标准对数似然目标在奖励加权或筛选后的数据上执行多步梯度更新，几乎不做重要性采样修正，却依然表现出色。现有理论要么仅覆盖单步在线更新（$S=1$），要么假设每个阶段都将代理目标精确求解到收敛（对应 $S\to\infty$），对于「有限步离线更新如何影响收敛性、收敛速度以及离线程度究竟是拖累还是助力」缺乏系统解答。

本文聚焦于最简化的双层循环算法 RE($S$)——每执行 $S \ge 1$ 次梯度更新才刷新一次采样策略——将在线 REINFORCE（$S=1$）与离线奖励加权自训练（$S>1$）纳入同一分析框架。**核心 idea：把 RE($S$) 每一阶段的 $S$ 步更新解释为对冻结的奖励加权采样分布做前向 KL 散度最小化，从而在不做重要性采样修正的前提下建立任意 $S \ge 1$ 的全局收敛与双侧 $\Theta(1/T)$ 速率界，并揭示离线拟合在弱初始化下规避次优顶点陷阱的加速机制。**

## 方法详解

### 整体框架
本文研究动作空间为 $\mathcal{A}=[K]$、期望奖励非负且存在唯一最优动作（不妨设为动作 $1$，满足 $\mu_{\max}=\mu(1)>\mu(a)\ge\mu_{\min}>0$ 及奖励间隔 $\Delta=\mu_{\max}-\max_{a\ge 2}\mu(a)>0$）的多臂赌博机问题，策略采用 Softmax 参数化 $\pi_\theta(a)=e^{\theta(a)}/\sum_j e^{\theta(j)}$。整体框架由三部分层层递进：首先定义并重构阶段式离线更新算法 RE($S$) 及其无穷样本梯度动力学；其次构造内循环代理目标的双向进度界，推导出任意 $S \ge 1$ 下的全局收敛与双时间尺度收敛率；最后分析弱初始化（初始最优动作概率 $x \to 0$）时在线与离线轨迹的分岔机制，给出离线加速的严格复杂度分离。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始 Softmax 策略与非负奖励"] --> B["阶段式离线重加权算法 RE(S)<br/>冻结采样分布，内循环 S 步最小化前向 KL"]
    B --> C["有限步内循环进度刻画与双时间尺度收敛率<br/>代理目标进退界导出全局收敛与 Θ(1/T) 速率"]
    C -->|初始最优概率极小 x→0| D["离线步数驱动的次优顶点逃逸机制<br/>以 O(1/S) KL 误差保住对数几率增益"]
    D --> E["收敛至全局最优策略 e1"]
```

### 关键设计

**1. 阶段式离线重加权算法 RE($S$)：用前向 KL 拟合统一在线 REINFORCE 与离线自训练**

当采样分布滞后于当前策略（$S>1$）时，奖励加权对数似然梯度不再是策略目标 $J(\pi_\theta)=\mathbb{E}_{a\sim\pi_\theta}[\mu(a)]$ 的无偏梯度。为刻画这种偏置下的学习路径，作者将 RE($S$) 形式化为双层循环：第 $b$ 个外循环从冻结策略 $\pi_{\theta_{b,0}}$ 采样 $N \times S$ 条样本，内循环连续执行 $S$ 步奖励加权梯度上升，结束后才同步 $\theta_{b+1,0}\leftarrow\theta_{b,S}$。在期望意义下，每一步更新方向恰好等价于最小化当前策略到奖励加权采样分布 $\tilde{\pi}_b^\mu(a)=\pi_{\theta_{b,0}}(a)\mu(a)/Z_b$（其中 $Z_b=J(\pi_{\theta_{b,0}})$）的前向 KL 散度：

$$\mathbb{E}_{a\sim\pi_{\theta_{b,0}},\,r\sim P_R(a)}\big[r\nabla_\theta\log\pi_\theta(a)\big] = -Z_b\,\nabla_\theta \mathrm{D}_{\mathrm{KL}}\!\left(\tilde{\pi}_b^\mu\,\|\,\pi_\theta\right)$$

在 Softmax 参数化与无穷样本极限下，内循环每步梯度具有极其简洁的闭式形式 $g_{b,s}=\pi_{b,0}\odot\mu - J(\pi_{b,0})\pi_{b,s}$。这一视角说明，RE($S$) 并非沿着最陡策略梯度前进，而是不断向一个比当前策略期望奖励更高的固定目标分布 $\tilde{\pi}_b^\mu$ 靠拢；当 $S=1$ 时退化为标准在线 REINFORCE，当 $S>1$ 时则刻画了无重要性采样修正的离线自训练动力学。

**2. 有限步内循环进度刻画与双时间尺度收敛率：证明任意 $S$ 的全局收敛与 $\Theta(1/T)$ 渐近速率**

现有离线自训练理论（如 RWR、AsymRE）大多要求每个外循环精确求得目标分布 $\tilde{\pi}_b^\mu$，无法直接用于有限步 $S$；而在线 Softmax 策略梯度常用的非一致 Łojasiewicz 不等式又会因为离线梯度 $g_{b,s}$ 在内循环中趋近于零而失效。为此，作者直接以阶段内代理目标 $L(\pi_{b,s};\pi_{b,0})=\mathbb{E}_{a\sim\pi_{b,0}}[\mu(a)\log\pi_{b,s}(a)]$ 为桥梁：一方面利用 $\log x \le x-1$ 证明代理目标增量始终下界真实回报增量 $J(\pi_{b,s})-J(\pi_{b,0})$，在学习率满足 $\eta\mu_{\max}<4$ 时保证外循环回报单调不减并排除收敛到任意次优动作的可能（定理 3.1）；另一方面，通过控制内循环中 logit 的总偏移量，在引理 3.2 中建立双向进度界：

$$\lambda\big(\pi_{b,0}(1)\big)\min\{\eta s d_b^2,\,d_b\} \le L(\pi_{b,s};\pi_{b,0}) - L(\pi_{b,0};\pi_{b,0}) \le J(\pi_{b,s}) - J(\pi_{b,0}) \le A\min\{\eta s d_b^2,\,d_b\}$$

同时利用 Jensen 不等式证明单阶段内次优差距 $d_b=\mu_{\max}-J(\pi_{b,0})$ 最多按常数因子收缩，即 $D(\pi_{b,s}) \ge \rho d_b$。由此构造上下比较序列，定理 3.3 与定理 3.4 给出了紧致的双侧收敛界：当初始阶段满足 $\eta S d_0 > 1$ 时，算法先经历一段持续 $\bar{b}=\lceil\log(\eta S d_0)/\log(1+c)\rceil$ 个外循环的预热期（burn-in phase），按外循环次数呈几何衰减 $d_0(1+c)^{-b}$；一旦差距缩小到 $\eta S d_b \le 1$，无论 $S$ 取何值，算法都进入与总梯度步数 $t=bS+s$ 成反比的渐近 $\Theta(1/t)$ 收敛阶段，$S$ 只影响预热期长度而不改变渐近收敛阶。

**3. 离线步数驱动的次优顶点逃逸机制：弱初始化下用适度离线更新打破平台期**

尽管对任意固定 $S$ 渐近速率同为 $\Theta(1/t)$，但当初始策略很弱（最优动作概率 $\pi_{0,0}(1)=x \to 0$ 且 $K \ge 3$，满足 $\mu(1)>\mu(2)>\mu(a)$）时，在线 RE(1) 会表现出严重的瞬态停滞。作者利用概率比守恒与 logit 之和不变性证明，RE(1) 沿着局部最陡回报上升方向更新时，会迅速把几乎全部概率质量集中到次优动作 $2$ 上，使非动作 $2$ 的总概率质量压低至 $O(x^{K-1})$；落入单纯形次优顶点附近后，极小的最优动作概率反过来压制其自身梯度，导致逃逸并达到 $\epsilon$-最优（$0<\epsilon<\Delta/2$）至少需要 $T_\epsilon(1)=\Omega(x^{-(K-1)})$ 步。

相比之下，RE($S$) 在每个阶段冻结采样分布 $\pi_{b,0}$，奖励加权目标 $\tilde{\pi}_b^\mu$ 必然把最优动作的对数几率（log-odds）至少提升 $\Delta/\mu_{\max}$，且该目标与阶段初始 logits 之差仅为与 $x$ 无关的固定向量 $\log\mu$。借助凹光滑优化分析（引理 C.2），$S$ 步内循环后的前向 KL 误差被压制在 $O(1/S)$ 且常数与 $x$ 无关；再结合二元 KL 下界（引理 C.3），只需选取 $S_x=\Theta(x^{-1})$，就能保证每个阶段结束后至少保留一半的对数几率增益（即 $\operatorname{logit}(\pi_{b+1,0}(1))\ge\operatorname{logit}(\pi_{b,0}(1))+\Delta/(2\mu_{\max})$），从而防止最优动作概率被压垮。累计 $O(\log(1/x))$ 个阶段即可达到目标精度，总梯度步数仅为 $T_\epsilon(S_x)=O(x^{-1}\log(1/x))$，在 $x\to 0$ 时实现相对于在线 RE(1) 的渐近零比值加速（定理 3.6）。

### 损失函数 / 训练策略
- **双层循环训练规则（Algorithm 1 & 2）**：外循环 $b=0,\dots,B-1$ 从冻结策略 $\pi_{\theta_{b,0}}$ 采样 $N\times S$ 条样本；内循环 $s=0,\dots,S-1$ 执行梯度上升 $\theta_{b,s+1}\leftarrow\theta_{b,s}+\frac{\eta}{N}\sum_{i=1}^N r_{s,i}\nabla_\theta\log\pi_\theta(a_{s,i})|_{\theta=\theta_{b,s}}$，在 Softmax 无穷样本极限下化为 $\theta_{b,s+1}\leftarrow\theta_{b,s}+\eta(\pi_{b,0}\odot\mu - J(\pi_{b,0})\pi_{b,s})$。
- **稳定步长条件**：全部收敛定理均在 $\eta\mu_{\max}<4$ 下成立（由代理目标 Hessian 满足 $0\preceq -\nabla_\theta^2 L(\pi_\theta;\pi_{b,0}) \preceq (J(\pi_{b,0})/2)I$ 导出）；若进一步满足 $0<\eta\mu_{\max}\le 2$ 且初始最优动作概率不低于其他动作，则全程保持 $\pi_{b,s}(1)\ge 1/K$，使收敛常数可显式下界化为 $\lambda(1/K)$。
- **弱初始化离线步长选择**：定理 3.6 中选取固定每阶段步数 $S_x=\lceil c_S/x\rceil$，其中 $c_S = \frac{16\mu_{\max}^2\|\log\mu\|_2^2}{\eta\mu_{\min}(1-\eta\mu_{\max}/4)\Delta^2}$ 与 $x$ 无关。

## 实验关键数据

### 主实验
本文以理论推导为主、数值实验为辅。下表汇总了核心定理对在线 RE(1) 与离线 RE($S$) 学习动力学的理论对比（条件为 $\eta\mu_{\max}<4$，弱初始化复杂度针对 $K\ge 3$、$\pi_{0,0}(1)=x\to 0$、目标精度 $0<\epsilon<\Delta/2$）：

| 性质 / 指标 | 在线 RE(1) | 离线 RE($S$)（任意固定 $S>1$） | 理论结论与提升 |
|---|---|---|---|
| 全局收敛性（Theorem 3.1） | $\pi_{b,0}\to e_1$（$T\to\infty$） | $\pi_{b,s}\to e_1$（$B=\lfloor T/S\rfloor\to\infty$） | 无需重要性采样修正即可全局收敛 |
| 预热期外循环数（Theorems 3.3–3.4） | $\bar{b}=O(\log(\eta d_0))$ | $\bar{b}=O(\log(\eta S d_0))$ | $S$ 仅拉长几何衰减预热期 |
| 渐近收敛速率（Theorems 3.3–3.4） | $\Theta(1/t)$ | $\Theta(1/t)$（$t=bS+s$） | 双侧紧界，渐近速率与 $S$ 无关 |
| 弱初始化达 $\epsilon$-最优步数（Theorem 3.6） | $\Omega(x^{-(K-1)})$ | $O(x^{-1}\log(1/x))$（取 $S_x=\Theta(x^{-1})$） | 步数比 $T_\epsilon(S_x)/T_\epsilon(1)\to 0$ |

### 消融实验
作者在 Section 3.4 中通过 4 组多臂赌博机数值实验验证了上述双时间尺度收敛率与离线加速效应（对应原文 Figure 1 与 Figure 2）：

| 实验配置 | 环境与初始化设置 | 观测结果 | 说明 |
|---|---|---|---|
| Figure 1（左）：强初始化收敛率 | $K=100$，$\mu=[1,0.1,\dots,0.1]$，$\pi_{0,0}(1)=0.9$，$\eta=0.095$ | 不同 $S$ 下以总梯度步数 $t$ 为横轴的曲线几乎重合，呈 $\Theta(1/t)$ 衰减 | 预热期极短时，离线步数几乎不拖慢收敛 |
| Figure 1（右）：较弱初始化 + 大步长 | $K=100$，$\mu=[1,0.6,\dots,0.6]$，$\pi_{0,0}(1)=0.7$，$\eta=1$ | 大 $S$ 初期预热期更长、暂时落后于 RE(1)，但随后追平并保持 $\Theta(1/t)$ 速率 | 直接印证 Theorems 3.3–3.4 的两阶段切换 |
| Figure 2（左）：弱初始化逃逸对比 | $K\in\{10,100\}$，$\mu=[1,0.7,0.3,0.3,\dots]$，$\pi_{0,0}(1)=0.1/K$，$\pi_{0,0}(a)\propto e^{-2\mu(a)}$，$\eta=0.5$ | RE(1) 初期迅速下降后长期停滞在次优动作差距 $0.3$ 处；RE(512) 稳定推进并逼近 $0$ | 直观验证 Theorem 3.6 的离线加速优势 |
| Figure 2（右）：3 动作轨迹可视化 | $K=3$，$\mu=[1,0.9,0.89]$，$\pi_{0,0}=[0.0005,0.1,0.8995]$，$\eta=0.5$ | RE(1) 先绕道贴近动作 $2$ 顶点再艰难折返；大 $S$ 的 RE($S$) 避开陷阱直接走向最优顶点 | 揭示离线更新避免被局部最陡方向拉入次优角落 |

### 关键发现
- **渐近速率对离线步数不敏感**：在总梯度步数 $t=bS+s$ 的尺度下，只要 $\eta S d_b$ 降到常数以下，RE($S$) 与在线 RE(1) 拥有完全相同的 $\Theta(1/t)$ 收敛阶，离线滞后只会增加对数级外循环预热期。
- **离线拟合能天然抑制“近视”策略漂移**：当最优动作初始概率极小且存在回报接近的次优动作时，在线 RE(1) 会因追求短期期望回报最大化而把最优动作概率进一步压低到 $O(x^{K-1})$，引发漫长平台期；RE($S$) 通过对固定奖励加权目标做充分拟合，持续放大最优动作的对数几率，从而规避绕路。
- **步数 $S$ 并非越大越好，但存在明确甜点区间**：在强初始化下过大的 $S$ 会拉长预热期；在弱初始化下则需要 $S_x=\Theta(x^{-1})$ 来把单阶段 KL 拟合误差压低到 $O(x)$ 量级，以保住最优动作的对数几率净增益。

## 亮点与洞察
- **极简的 KL 代理目标统一视角**：无需修改算法本身，仅将 $S$ 步离线奖励加权更新改写为对固定分布 $\tilde{\pi}_b^\mu$ 的前向 KL 梯度下降，就自然连通了在线 REINFORCE（$S=1$）与工业界常见的异步自训练（STaR/RAFT/$\text{ReST}^{\text{EM}}$），分析工具非常干净。
- **反直觉的“离线反而更快”理论证明**：传统 RL 直觉通常认为离线滞后会损害收敛速度，本文首次在无任何裁剪或正则化的最简算法上严格证明，在弱初始化下适度离线更新可以将复杂度从 $\Omega(x^{-(K-1)})$ 降到 $O(x^{-1}\log(1/x))$，为异步/低频同步的 LLM 后训练架构提供了罕见的正面理论支撑。
- **有限步内循环的双侧比较序列技巧**：面对有限步未收敛的内循环与可能消失的离线梯度，作者没有硬套精确迭代映射或非一致 Łojasiewicz 不等式，而是通过 $1/D(\pi_{b,s}) - 1/d_b$ 的分段递增比较序列 $\mathcal{C}_{x,y}(t,S,d_0)$ 同时锁住几何预热期与 $\Theta(1/t)$ 渐近阶，这一分析范式可迁移至其他多步代理优化算法（如多步 PPO/GRPO 变体）的理论研究。

## 局限与展望
- **理论设定仍停留在表格型多臂赌博机与无穷样本极限**：全文核心定理均基于有限动作空间的非上下文多臂赌博机、Softmax 表格参数化、非负奖励以及精确期望梯度（无采样噪声），尚未覆盖带状态转移的 MDP、上下文赌博机、神经网络函数逼近及有限样本复杂度。
- **弱初始化加速依赖已知量级 $x$ 来设定 $S_x=\Theta(x^{-1})$**：定理 3.6 中的 $S_x$ 需要随初始最优动作概率 $x$ 反向缩放，但在真实 LLM 后训练中 $x$ 未知且随 prompt 变化，如何自适应调度同步频率 $S$ 仍待研究。
- **缺乏真实 LLM 后训练实验验证**：数值实验仅包含合成多臂赌博机（$K\in\{3,10,100\}$），未来有必要在真实推理微调任务上检验「低频同步能否缓解次优推理模式塌缩、以及预热期与逃逸加速的权衡是否成立」。

## 相关工作与启发
- **vs 奖励引导自训练理论（RWR / AsymRE / iw-SFT）**：Štrupl et al. (2022) 与 Arnal et al. (2026) 证明了阶段式奖励加权回归或零基线 AsymRE 在每阶段精确拟合到收敛时的全局收敛性，而本文覆盖了任意有限步 $S\ge 1$ 并给出以总梯度步数计量的紧致双侧速率界。
- **vs Softmax 策略梯度与角落逃逸（Mei et al., 2020a,b; Mei & Osband, 2026）**：前人已发现 Softmax 在线策略梯度在次优顶点处逃逸缓慢，并提出修改策略参数化或引入梯度门控（gradient gating）来加速；本文证明无需额外算法改造，仅靠提高离线步数 $S$ 即可显著缩短逃逸时间。
- **vs 专用离线 RL 理论（PPO-Clip / FMA-PG / SPMA）**：经典离线策略梯度分析大多依赖重要性采样修正、KL 正则化或受限内循环总步长（如 Dai et al., 2026），而本文直接针对无修正、无正则化的最简奖励加权更新建立全局收敛与加速保证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在最简无修正离线 REINFORCE 上建立全谱 $S\ge 1$ 双侧收敛界，并严格证明离线更新在弱初始化下的指数级/多项式级逃逸优势。
- 实验充分度: ⭐⭐⭐☆☆ 数值实验精准验证了所有核心定理（含两阶段收敛与 3 动作轨迹），但仅限于合成赌博机，缺少真实 LLM 或 MDP 实验。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰紧凑，从直觉解释、定理陈述到证明草图和附录推导一气呵成，可读性极高。
- 价值: ⭐⭐⭐⭐☆ 为 LLM 奖励引导自训练与异步推理-训练解耦架构提供了坚实的理论洞察，不过向函数逼近和有限样本的推广仍有待后续工作。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models](idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[ICLR 2026\] Proximal Supervised Fine-Tuning](../../ICLR2026/reinforcement_learning/proximal_supervised_fine-tuning.md)
- [\[ICLR 2026\] On-Policy RL Meets Off-Policy Experts: Harmonizing Supervised Fine-Tuning and Reinforcement Learning via Dynamic Weighting](../../ICLR2026/reinforcement_learning/on-policy_rl_meets_off-policy_experts_harmonizing_supervised_fine-tuning_and_rei.md)
- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)

</div>

<!-- RELATED:END -->
