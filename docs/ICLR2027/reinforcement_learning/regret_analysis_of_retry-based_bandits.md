---
title: >-
  [论文解读] Regret Analysis of Retry-Based Bandits
description: >-
  [ICLR 2027][强化学习][多臂老虎机] 本文首次对基于重试目标的多臂老虎机算法 ReMax 给出了频率学派后悔分析，通过期望改进平衡条件刻画了其最优采样分布，证明了任意固定重试预算 $M \ge 2$ 下 $O(\sqrt{(M-1)KT\log T})$ 的有限时间后悔界，并在各臂均值两两互异时证明了系数至多为 Lai–Robbins 最优常数 $M-1$ 倍的渐近对数界（在 $M=2$ 时严格达到渐近最优）。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "多臂老虎机"
  - "重试探索"
  - "ReMax"
  - "后悔分析"
  - "渐近最优性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Regret Analysis of Retry-Based Bandits

**会议**: ICLR 2027  
**arXiv**: [2605.20854](https://arxiv.org/abs/2605.20854)  
**OpenReview**: [https://openreview.net/forum?id=sj9rADnnRU](https://openreview.net/forum?id=sj9rADnnRU)  
**领域**: 强化学习  
**关键词**: 多臂老虎机, 重试探索, ReMax, 后悔分析, 渐近最优性  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/](https://papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/)  

## 一句话总结
本文首次对基于重试目标的多臂老虎机算法 ReMax 给出了频率学派后悔分析，通过期望改进平衡条件刻画了其最优采样分布，证明了任意固定重试预算 $M \ge 2$ 下 $O(\sqrt{(M-1)KT\log T})$ 的有限时间后悔界，并在各臂均值两两互异时证明了系数至多为 Lai–Robbins 最优常数 $M-1$ 倍的渐近对数界（在 $M=2$ 时严格达到渐近最优）。

## 研究背景与动机
在随机多臂老虎机问题中，经典算法大多围绕「单次拉臂的价值」来权衡探索与利用，例如基于乐观原则的 UCB 与 KL-UCB、经验散度方法以及汤普森采样（Thompson Sampling, TS）。近年来，另一类截然不同的探索机制在强化学习与大语言模型推理中受到广泛关注：基于多次尝试的「重试目标」（retry-based objectives），例如强化学习中的 ReMax 以及大模型推理中的 pass@$k$ 与 max@$k$。这类目标不再只关心单次抽样的期望回报，而是最大化多次独立尝试中「最好那一次」的期望回报，从而天然地鼓励策略把概率分配给存在高回报潜力的不确定动作。

尽管 ReMax 在强化学习和老虎机实验中已被观察到能够根据不确定性自适应地诱导探索，其理论基础却长期存在空白。已有工作仅在确定性奖励设定下证明了重试目标能够诱发探索，但对于带随机噪声、基于后验分布的 ReMax 老虎机算法，这种探索机制究竟能否转化为严格的后悔界、它与汤普森采样和 KL-UCB 相比处于什么水平、以及重试次数 $M$ 如何影响收敛速度，此前均缺乏理论刻画。

本文选择在可控的高斯多臂老虎机框架下切入，试图为这类 max@$k$ 风格的重试优化建立首个系统的后悔理论。**核心 idea：将 ReMax 目标对采样分布的凹性转化为单纯形 KKT 下的「期望改进平衡条件」，据此把累积后悔拆解为对数级的饱和项与起主导作用的低估恢复项，并证明在次优臂均值互异时 $M=2$ 的 ReMax 严格达到 Lai–Robbins 渐近最优下界。**

## 方法详解

### 整体框架
考虑 $K$ 臂高斯随机老虎机，各臂奖励服从独立正态分布 $\mathcal{N}(\mu_i, 1)$ 且唯一最优臂满足 $\mu_1 > \mu_2 \ge \cdots \ge \mu_K$，次优间隙记为 $\Delta_i := \mu_1 - \mu_i$。算法先对每个臂各拉一次完成初始化，并在第 $t$ 轮维护无信息先验下的高斯后验 $\Pi_{t-1} = \bigotimes_{i=1}^K \mathcal{N}(\hat{\mu}_i(t), 1/N_i(t))$。在给定固定重试预算 $M \ge 2$ 后，ReMax 在概率单纯形 $\Delta^{K-1}$ 上求解一个凹优化问题，找到最大化「$M$ 次虚拟抽样中的最大后验回报」的采样分布 $\pi_t$，再从 $\pi_t$ 中抽取一个实际动作 $I(t)$ 执行并更新后验。围绕这一采样规则，本文从结构刻画、方差自适应机理、实用求解算法到有限时间与渐近后悔理论完成了完整分析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前高斯后验 Π_{t-1}<br/>与重试预算 M ≥ 2"] --> B["期望改进平衡条件<br/>最大化 M 次虚拟抽样期望最大值"]
    B --> C["后验方差自适应机制<br/>边际 EI 兼顾均值差与上尾方差"]
    C --> D["ReMaxGrad 与 M=2 解析求解<br/>求解最优采样分布 π_t 并拉臂更新后验"]
    D -->|进入下一轮 t+1| A
    D -->|后悔理论分析| E["有限时间与渐近后悔分解<br/>饱和项 O(log T) + 低估恢复项"]
```

### 关键设计

**1. 期望改进平衡条件：用单纯形 KKT 精确刻画最优采样分布的结构**

ReMax 的核心优化目标是在后验 $\Pi_{t-1}$ 下，最大化从 $\pi$ 独立抽取 $M$ 个虚拟动作后所能获得的最高臂值期望：

$$J_{\mathrm{ReMax}}^{(M)}(\pi;\Pi_{t-1}) := \mathbb{E}_{\bm{\theta}\sim\Pi_{t-1}}\!\left[\mathbb{E}_{A_{1:M}\sim\pi}\!\left[\max_{m\in[M]}\theta_{A_m}\,\middle|\,\bm{\theta}\right]\right]$$

其中有一个关键约定：若同一臂在 $M$ 次虚拟抽样中重复出现，则复用**同一个**后验样本 $\theta_i$ 而非重新采样。这意味着重复抽取同一臂不会带来任何额外提升，从而从结构上迫使最优分布将概率分散给不同候选臂。作者利用顺序统计量展开证明了 $J_{\mathrm{ReMax}}^{(M)}(\pi;\Pi_{t-1})$ 在 $\Delta^{K-1}$ 上是关于 $\pi$ 的**凹函数**，因此单纯形上的 KKT 条件不仅是必要的，也是全局最优的充分条件。记其余 $M-1$ 次虚拟抽样的最大值为 $W_{M-1} := \max_{m\in[M-1]}\theta_{A_m}$，定义臂 $i$ 的后验平均边际期望改进（marginal EI）为 $\bar{s}_{t,i} := \mathbb{E}_{\bm{\theta}, A_{1:M-1}}[(\theta_i - W_{M-1})_+]$。Proposition 1 指出：在最优分布 $\pi_t$ 下，支集 $\mathrm{supp}(\pi_t)$ 中所有被赋予正概率的臂具有**完全相等的**边际期望改进，而支集之外的臂的边际期望改进均不超过该值。需要区分的是，这里的期望改进衡量的是**同一轮内**第 $M$ 次虚拟抽样相对于其余 $M-1$ 次虚拟抽样的边际增益，而非传统贝叶斯优化中跨轮次相对于历史最优值的 EI。

**2. 后验方差自适应机制：同时衡量胜出概率与上尾提升幅度**

当 $M=2$ 时，将另一虚拟抽样展开后，臂 $i$ 的边际 EI 简化为对所有其他臂的加权两两期望改进 $\bar{s}_{t,i} = \sum_{j=1}^K \pi_{t,j} G_{ij}(t)$，其中 $G_{ii}(t)=0$，而对 $i\neq j$ 的高斯后验有解析式：

$$G_{ij}(t) = \sigma_{ij}(t)\phi(\gamma_{ij}(t)) + \delta_{ij}(t)\Phi(\gamma_{ij}(t))$$

这里 $\delta_{ij}(t) = \hat{\mu}_i(t) - \hat{\mu}_j(t)$、$\sigma_{ij}^2(t) = 1/N_i(t) + 1/N_j(t)$、$\gamma_{ij}(t) = \delta_{ij}(t)/\sigma_{ij}(t)$，$\phi$ 和 $\Phi$ 分别为标准正态密度和分布函数。公式第一项正比于后验标准差 $\sigma_{ij}(t)$，说明即便某个臂的后验均值暂时落后，只要其采样次数少、后验方差大，其上尾仍能为「两次取最大」提供显著正增益，从而获得可观的采样概率。与汤普森采样仅依赖「成为最优臂的后验概率」不同，ReMax 显式计入了超越虚拟最大值的**幅度**，对高不确定性臂形成了更平滑的方差自适应探索。

**3. ReMaxGrad 与 $M=2$ 解析求解：连接理论最优分布与实用算法**

理论分析假定每轮精确求解 $\pi_t$，而在一般 $M \ge 2$ 下需要可落地的数值求解器。实用算法 ReMaxGrad 在 logit 空间参数化 $\pi = \operatorname{softmax}(\bm{z})$，每轮固定当前后验后执行至多 $L$ 步 Adam 随机梯度上升：每步抽取 $S$ 个独立后验样本，对每个样本**精确计算**虚拟动作 $A_{1:M}$ 期望的梯度（仅对后验期望做蒙特卡洛近似），并利用上一轮的 logit 热启动（同时重置 Adam 动量）加速收敛。算法以采样单纯形 KKT 间隙 $\widehat{\mathcal{G}}_{t,\ell}(\pi) = \max_i \widehat{g}_{t,\ell,i} - \langle \pi, \widehat{\bm{g}}_{t,\ell} \rangle \le \xi$ 作为早停判据。针对 $M=2$ 的特殊情况，目标退化为凹二次规划 $J_t^{(2)}(\pi) = \pi^\top Q_t \pi$（其中 $Q_{t,ij} = \mathbb{E}[\max\{\theta_i,\theta_j\}]$、$Q_{t,ii} = \hat{\mu}_i(t)$），作者在附录中给出了基于有效集（active-set）KKT 方程 $\pi_{t,\mathcal{A}}^\star = Q_{t,\mathcal{A}\mathcal{A}}^{-1}\mathbf{1} / (\mathbf{1}^\top Q_{t,\mathcal{A}\mathcal{A}}^{-1}\mathbf{1})$ 的解析求解器，用于受控恢复实验并精确量化 ReMaxGrad 的近似误差。

**4. 有限时间与渐近后悔分解：揭示次优臂竞争对低估恢复的决定性影响**

令 $r := M-1$。在有限时间分析（Theorem 1）中，作者按最优臂是否被明显低估（即 $\hat{\mu}_1(t) < \mu_1 - \varepsilon$）将后悔拆成两部分。在未低估轮次中，一旦最优臂和次优臂 $j$ 的采样次数都超过 $O(\log T)$ 阈值，EI 平衡会压低 $\pi_{t,j} \le 1/(2T)$，从而只产生对数级的**饱和项**。真正的瓶颈在于**低估恢复项**：当最优臂经验均值偏低时，若多个次优臂均值相近甚至相等（例如 $\mu_2 = \mu_3$），它们之间的相互 EI 只按 $t^{-1/2}$ 缓慢衰减，持续互相「托举」采样概率，拖慢最优臂重回支集的速度。作者构造了对数计数势函数 $\Psi_t := \sum_{i=1}^K \log N_i(t)$，证明在最优臂被固定在计数 $n$ 的轮次块内，势函数的条件期望增量至少为 $c e_n^2 / r$（$e_n$ 为最优臂超过 $\mu_1-\varepsilon$ 的后验 EI），再与总轮次 $T$ 取小得到 $\min\{T, B_T/e_n^2\} \le \sqrt{B_T T}/e_n$，最终推出 $O(\sqrt{(M-1)KT\log T})$ 的有限时间后悔界。

进一步地，当所有臂的真实均值**两两互异**（$\mu_1 > \mu_2 > \cdots > \mu_K$）时，Theorem 2 证明任意两个充分采样的次优臂之间的相互 EI 会转为**指数衰减**而非 $t^{-1/2}$，迫使 EI 平衡将概率更快地推回最优臂。通过对高斯下尾密度与 $1/\mathrm{EI}$ 的乘积积分，作者证明低估总轮次的期望有界且与 $T$ 无关（$\mathbb{E}[\sum_{t=K+1}^\infty \mathbf{1}\{\hat{\mu}_1(t)\le b\}] < \infty$）。再结合对 $N_1(t) \gg N_j(t)$ 轮次的精细控制，得出渐近上界：

$$\limsup_{T\to\infty}\frac{\mathbb{E}[N_j(T+1)]}{\log T} \le \frac{2(M-1)}{\Delta_j^2}, \qquad \limsup_{T\to\infty}\frac{\mathbb{E}[\mathrm{Reg}(T)]}{\log T} \le 2(M-1)\sum_{j=2}^K \frac{1}{\Delta_j}$$

对照 Lai–Robbins 渐近下界 $2/\Delta_j^2$，ReMax 的渐近系数至多是最优常数的 $M-1$ 倍；特别地，当 $M=2$ 时上界与下界完全重合，确立了 ReMax 在均值两两互异高斯老虎机上的**渐近最优性**。

### 损失函数 / 训练策略
ReMaxGrad 在主实验中采用的固定预算优化超参为：重试预算 $M \in \{2,3,4\}$，每步后验采样数 $S=50$，每轮最大 Adam 迭代步数 $L=50$，学习率 $\eta=0.02$，Adam 参数 $(\beta_1,\beta_2,\epsilon_{\mathrm{Adam}})=(0.9, 0.999, 10^{-8})$，采样 KKT 容忍度 $\xi=10^{-7}$。后验采样与梯度核采用 `float32` 加速，后验状态、logit、Adam 状态及后悔统计均保持 `float64` 精度。

## 实验关键数据

### 主实验
论文在固定频率学派实例（$K=16$，等距均值 $\mu_i = 1.5 - 0.1(i-1)$，Lai–Robbins 系数 $C_{\mathrm{LR}} \approx 66.36$，$\varepsilon=0.02$，100 条轨迹）与随机实例（1,000 个 $K=16$ 实例，$\mu_i \stackrel{\mathrm{iid}}{\sim} \mathcal{N}(0,1)$，$\varepsilon=\min\{1,\Delta_{\min}/5\}$）上将 ReMaxGrad（$M\in\{2,3,4\}$）与高斯汤普森采样（TS）及高斯 KL-UCB 进行了对比（主文以曲线图呈现，下表汇总论文报告的关键对比结论与精确数值）。

| 实验场景 | 轮次 / 设定 | ReMaxGrad ($M=2$) | ReMaxGrad ($M=3$) | ReMaxGrad ($M=4$) | TS / KL-UCB 对比 |
|---|---|---|---|---|---|
| 固定实例总后悔（Fig. 2a） | $K=16, t=20{,}000$ | 与 TS 接近 | 取得最低均值累积后悔 | 高于 $M=3$（总后悔非单调） | $M=2,3$ 与 TS 相当且具竞争力 |
| 固定实例渐近斜率（Fig. 2c） | $5\times 10^7 \le t \le 10^8$ | 对数斜率与 TS、KL-UCB 及 $C_{\mathrm{LR}}\log t$ 相当 | 斜率更陡（与 $M-1=2$ 一致） | 斜率最陡（与 $M-1=3$ 一致） | TS 与 $M=2$ 曲线高度重合 |
| 随机实例总后悔（Fig. 3a） | 1,000 实例, $t=20{,}000$ | 与 TS 相当，低于 KL-UCB | 与 TS 相当，低于 KL-UCB | 与 KL-UCB 表现接近 | $M=2,3$ 优于 KL-UCB |
| 固定/随机低估后悔（Fig. 2b, 3b） | $t=20{,}000$ | 低估后悔最高 | 低于 $M=2$ | 低估后悔最低（随 $M$ 单调下降） | 增大 $M$ 减少低估后悔但增加饱和探索 |
| 精确解 vs 近似解（Fig. 6） | 固定实例, 1,000 轨迹, $T=20{,}000$ | ReMaxGrad: **341.4**（中位 KKT 间隙 $\approx 1.4\times 10^{-3}$） | — | — | $M=2$ 解析解: **309.4**（精确 KKT 间隙 $< 10^{-8}$） |

### 消融实验
论文通过两组使用 $M=2$ 解析求解器的三臂受控实验，直接检验了理论中影响「低估恢复速度」的两个关键因素：次优臂均值分离度 $\delta$ 与初始低估严重程度 $q$。

| 受控实验 | 实验设定 | 核心观测 | 理论对应 |
|---|---|---|---|
| 次优臂分离度（§4.4, Fig. 4） | $\bm{\mu}(\delta)=(1.5,1,1-\delta)$，$\delta\in\{0,0.05,0.1,0.2\}$，初始 $N_i=16$、$\hat{\mu}_1=0.8$，各 10,000 条轨迹 | $\delta=0$（次优臂打平）恢复最慢；随 $\delta$ 增大，未返回臂 1 的概率单调更快衰减 | 验证次优臂竞争维持 $t^{-1/2}$ 级相互 EI，解释 Theorem 2 需均值互异 |
| 初始低估严重度（§4.5, Fig. 5） | $\bm{\mu}=(1.0,0.9,0.8)$，$\sigma=0.1$，臂 1 首观测设为 $x(q)=1+\sigma\Phi^{-1}(q)$，$q\in[10^{-7},10^{-2}]$（31 点，各 1,000 条轨迹） | 所有轨迹均在 $10^8$ 轮内返回；平均等待时间 $m(q)$ 从数十轮增至数百万轮，但增长慢于 $1/q$ | 经验支持 $\int_0^1 m(q)\,dq < \infty$（式 11–12）即低估期望轮次有限 |
| 优化器近似误差（App. D, Fig. 6） | 固定实例 $T=20{,}000$，$L=50, S=50, \xi=10^{-7}$ | ReMaxGrad 均值后悔 341.4 vs 解析解 309.4（差距 32.0）；中位精确 KKT 间隙随轮次降至 $1.4\times 10^{-3}$ | 固定预算 SGD 跟踪解析解趋势，但存在一定优化误差 |

### 关键发现
- **重试预算 $M$ 的双刃剑权衡**：增大 $M$ 会单调降低最优臂被低估期间的后悔 $\mathrm{Reg}_{\mathrm{under},\varepsilon}(t)$，但同时会按 $M-1$ 倍放大渐近对数探索系数（在 $10^8$ 轮长周期中体现为更陡的对数斜率），因此在有限时域下存在中等 $M$（如固定实例中 $M=3$）最优、而长时域下 $M=2$ 最优的权衡。
- **次优臂均值相等会显著拖慢恢复**：当次优臂均值相同（$\delta=0$）时，它们之间持续存在缓慢衰减的相互 EI，使得被低估的最优臂迟迟无法重新获得足够概率；一旦次优臂均值分开，恢复显著加速。
- **极端低估下的长尾延迟**：即使均值严格互异且期望等待时间有限，当最优臂首次观测落入极深下尾（如 $q=10^{-7}$）时，平均返回时间仍可从几十轮飙升至数百万轮，且在测试区间内近似贴近 $1/q$ 尺度增长。

## 亮点与洞察
- **用单纯形 KKT 将隐式重试目标显式化为「期望改进平衡」**：原本嵌套在 $M$ 次抽样最大值里的 ReMax 目标很难直接分析，作者通过证明其对 $\pi$ 的凹性，将最优采样规则化简为支集内各臂边际 EI 相等的简洁条件，这一刻画本身就能直接迁移到其他 best-of-$k$ 或 pass@$k$ 策略优化问题的理论分析中。
- **揭示「次优臂之间相互 EI」这一独特瓶颈**：与汤普森采样不同，ReMax 的低估恢复不仅取决于最优臂自身有多差，还取决于**次优臂彼此之间是否打平**——打平的次优臂会互相提供 $t^{-1/2}$ 级的边际改进从而「锁死」探索预算。这一洞见对理解多候选采样中的探索停滞极具启发。
- **首次给出 $M=2$ 重试探索的 Lai–Robbins 渐近最优性**：证明了一个并非为单次拉臂最优性而设计的「两次取最大」启发式目标，在 $M=2$ 时竟然能严格匹配单臂多臂老虎机的信息论渐近下界，为 RL 与 LLM 中 max@$k$ / pass@$k$ 训练为何能有效促进探索提供了坚实的理论背书。

## 局限与展望
- **有限时间界与渐近界的差距及均值互异假设**：Theorem 1 的有限时间界为分布相关的 $O(\sqrt{(M-1)KT\log T})$（含 $\varepsilon^{-3}$ 依赖，无法直接转为分布无关的 minimax 界），而对数级渐近界 Theorem 2 强依赖「所有臂均值两两互异」假设；当存在均值相同的次优臂时，ReMax 是否仍能达到 $O(\log T)$ 渐近后悔仍是开放问题。
- **理论分析假设精确求解且限于同方差高斯奖励**：定理均假设每轮精确求解 $\pi_t$ 且奖励为方差已知的 $\mathcal{N}(\mu_i, 1)$，而实际使用的 ReMaxGrad 是固定步数 $L=50$ 的近似算法（在 $T=20{,}000$ 时比解析解高出 32.0 后悔）。将后悔分析扩展到近似求解误差、次高斯/一般指数族分布以及非平稳或上下文老虎机是自然方向。
- **严重初始低估的实用缓解机制**：如实验 4.5 所示，即便渐近最优，极端初始低估仍会导致数百万轮延迟。作者贡献部分提到可通过后验方差膨胀（variance inflation）或动态调整 $M$（前期较大 $M$ 防低估、后期退火至 $M=2$ 保渐近最优）来进一步改进，值得系统验证。

## 相关工作与启发
- **vs Thompson Sampling (Kaufmann et al., 2012; Agrawal & Goyal, 2017)**：TS 按「某臂成为最优臂的后验概率」采样，在任意高斯实例上即可达到渐近最优且无需次优臂均值互异假设；ReMax 则最大化 $M$ 次虚拟抽样的期望最大值，兼顾了上尾改进幅度，但在 $M>2$ 时渐近常数放大至 $M-1$ 倍，且其分析因虚拟最大值耦合了多个臂的后验样本而明显更复杂。
- **vs Classical Expected Improvement (Ryzhov, 2016; Snoek et al., 2012)**：经典贝叶斯优化的 EI 衡量单次采样相对**历史已观测最大值**的跨轮次提升，虽然具有次线性后悔但理论界弱于主流老虎机算法；ReMax 的 EI 是**同轮内**第 $M$ 次虚拟抽样相对其余 $M-1$ 次虚拟抽样的边际提升，从而在 $M=2$ 时达到了 Lai–Robbins 渐近最优。
- **vs Pass@$k$ / Max@$k$ LLM 推理优化 (Tang et al., 2025; Chen et al., 2025; Walder & Karkhanis, 2025)**：这些工作实证发现直接优化多次生成的最好结果能提升推理探索，但缺乏收敛与后悔保障；本文在高斯老虎机这一可解析模型中解释了重试预算 $M$ 如何以「减少低估 vs 放大探索常数」的方式发挥作用。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次为重试型老虎机（ReMax）建立系统的有限时间与渐近后悔理论，并证明 $M=2$ 的 Lai–Robbins 渐近最优性。
- 实验充分度: ⭐⭐⭐⭐ 涵盖固定/随机实例、长时域 $10^8$ 渐近斜率、次优臂分离度、极端低估等待时间以及精确解与 ReMaxGrad 对比，若能补充非高斯分布与动态 $M$ 消融会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，直觉解释与证明草图非常易读，精准点出了次优臂竞争这一核心机理。
- 价值: ⭐⭐⭐⭐ 为 RL 与 LLM 中日益流行的 pass@$k$/max@$k$ 重试探索提供了扎实的理论基石与清晰的超参权衡指导。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)
- [\[NeurIPS 2025\] Generalized Linear Bandits: Almost Optimal Regret with One-Pass Update](../../NeurIPS2025/reinforcement_learning/generalized_linear_bandits_almost_optimal_regret_with_one-pass_update.md)
- [\[ICLR 2027\] Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)
- [\[ICLR 2027\] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)

</div>

<!-- RELATED:END -->
