---
title: >-
  [论文解读] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps
description: >-
  [ICLR 2027][优化/理论][Halpern 迭代] 针对单条连续马尔可夫轨迹上的非扩张算子不动点逼近问题，本文提出 Markovian PAGE-Halpern 算法及基于位移级 Halpern 界与泊松方程分解的有限样本理论，将直接分块基线的 $\tilde{O}(\epsilon^{-5})$ 样本复杂度降至希尔伯特空间的 $O(\epsilon^{-3})$ 与一般有限维巴拿赫空间的 $\tilde{O}(\epsilon^{-3})$，并在辅助光滑范数下给出同阶高概率保证。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Halpern 迭代"
  - "非扩张算子"
  - "马尔可夫随机逼近"
  - "巴拿赫空间"
  - "方差缩减"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps

**会议**: ICLR 2027  
**arXiv**: [2608.15966](https://arxiv.org/abs/2608.15966)  
**OpenReview**: [https://openreview.net/forum?id=yDXgQtI0tf](https://openreview.net/forum?id=yDXgQtI0tf)  
**领域**: 优化/理论  
**关键词**: Halpern 迭代, 非扩张算子, 马尔可夫随机逼近, 巴拿赫空间, 方差缩减  
**网页版**: [https://papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/](https://papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/)  

## 一句话总结
针对单条连续马尔可夫轨迹上的非扩张算子不动点逼近问题，本文提出 Markovian PAGE-Halpern 算法及基于位移级 Halpern 界与泊松方程分解的有限样本理论，将直接分块基线的 $\tilde{O}(\epsilon^{-5})$ 样本复杂度降至希尔伯特空间的 $O(\epsilon^{-3})$ 与一般有限维巴拿赫空间的 $\tilde{O}(\epsilon^{-3})$，并在辅助光滑范数下给出同阶高概率保证。

## 研究背景与动机
许多随机逼近（SA）算法都可以写成噪声观测下的不动点迭代。对于压缩算子，每次精确更新都会严格拉近到唯一不动点的距离，有限时间分析已经相当成熟；但对于平均奖励强化学习（average-reward RL）和分布强化学习（distributional RL）中广泛出现的非扩张算子 $T$，不动点未必唯一且缺乏严格压缩漂移，采样误差不会按几何速率衰减。确定性的 Halpern 迭代通过在每步引入锚点 $x_0$，能在希尔伯特空间中实现 $O(1/N)$ 的末次迭代残差收敛，并可通过锚点选择特定不动点，因此成为非扩张随机不动点问题的自然选择。

然而，当样本来自单条连续马尔可夫链而非独立同分布（i.i.d.）采样子 oracle 时，现有方法面临两重瓶颈。首先，每个采样块起点处的条件期望误差并不为零，相邻块通过边界状态相互依赖；若直接沿轨迹按分块小批量（block-minibatch）独立估计每步算子值，为把加权扰动和控制在 $O(\log N)$ 内，第 $n$ 步块长必须按 $k_n = n^4$ 增长，导致高达 $\tilde{O}(\epsilon^{-5})$ 的样本复杂度。其次，虽然借助 PAGE 等递归方差缩减可以在希尔伯特空间里利用 $F = I - T$ 的 $1/2$-余强制性（cocoercivity）与二次势函数把复杂度降到 $O(\epsilon^{-3})$，但强化学习中常见的上确界范数（sup norm）和分块上确界范数（block-sup norm）根本没有内积结构，余强制性恒等式彻底失效。

本文的切入角度是摆脱对内积几何和余强制性的依赖，把递归方差缩减的对象从残差算子 $F = I - T$ 迁回原非扩张算子 $T$ 本身，并用泊松方程在停时处统一控制连续轨迹上的条件偏差与二阶矩。**核心 idea：将单条马尔可夫链上的同状态差分递归估计（Markovian PAGE）与锚定位移级（displacement-level）Halpern 残差界相结合，直接在算子非扩张的原巴拿赫范数下实现 $\tilde{O}(\epsilon^{-3})$ 末次迭代复杂度，并通过辅助光滑范数导出同阶高概率保证。**

## 方法详解

### 整体框架
本文研究有限维赋范空间 $(\mathbb{R}^d, \|\cdot\|)$ 中非扩张算子 $Tx := \sum_{y\in\mathcal{Y}}\pi(y)H(x,y)$ 的随机不动点逼近，样本来自遍历的有限状态马尔可夫链 $(Y_t)_{t\ge 0}$ 的单条不间断轨迹。算法在每个迭代步依据 Halpern 锚定公式更新迭代点 $x_n$，随后抛一枚概率为 $p_n = \min\{1, 2/(n+1)\}$ 的硬币决定在接下来的连续轨迹段上执行「刷新块」还是「同状态差分块」，并据此递归维护算子估计量 $v_n$；理论侧则通过停时泊松方程分解、位移级 Halpern 界与辅助光滑范数集中不等式，依次打通希尔伯特空间期望界、巴拿赫空间期望界与巴拿赫空间高概率界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["连续马尔可夫轨迹 Y_t<br/>与初始锚点 x_0"] --> B["Halpern 锚定更新<br/>x_n = (1-β_n)x_0 + β_n v_{n-1}"]
    B -->|概率 p_n| C["Markovian PAGE 刷新块<br/>长 S_{1,n} 单点平均 H(x_n, Y)"]
    B -->|概率 1-p_n| D["Markovian PAGE 差分块<br/>长 S_{2,n} 同状态两点差分"]
    C --> E["停时泊松方程分解<br/>控制条件偏差与二阶矩"]
    D --> E
    E --> F["位移级 Halpern 残差界<br/>直接在原巴拿赫范数收敛"]
    F -->|高概率分析| G["辅助光滑范数集中<br/>导出 1-η 置信保证"]
```

### 关键设计

**1. Markovian PAGE 刷新块与同状态差分块：把单步 $O(n^4)$ 采样成本压缩到随位移衰减**

直接分块基线在每步丢弃历史信息、从零估计 $Tx_{n-1}$，由于平均只能按 $k_n^{-1/2}$ 降低标准差，要维持 $O(n^{-2})$ 的单步误差就不得不取 $k_n = n^4$，总样本量迅速膨胀到 $\tilde{O}(\epsilon^{-5})$。为此，本文利用单次马尔可夫状态转移可在两个查询点同时求值的多点访问结构（例如强化学习中拿到一条转移 $(s,a,s')$ 后可同时对 $Q_n$ 和 $Q_{n-1}$ 计算 Bellman 备份），交替使用两类连续轨迹块：以概率 $p_n = \min\{1, 2/(n+1)\}$ 采样长度为 $S_{1,n}$ 的刷新块直接平均 $H(x_n, Y_{\tau+i})$，以概率 $1-p_n$ 采样长度为 $S_{2,n}$ 的差分块计算 $v_{n-1} + \frac{1}{S_{2,n}}\sum_{i=1}^{S_{2,n}}[H(x_n, Y_{\tau+i}) - H(x_{n-1}, Y_{\tau+i})]$。

在希尔伯特空间中，该递归估计器作用于残差算子 $F = I - T$，借由 $F$ 的 $1/2$-余强制性直接进入已有二次势函数，将复杂度从 $\tilde{O}(\epsilon^{-5})$ 降至 $O(\epsilon^{-3})$。更重要的是，差分块长度 $S_{2,n}$ 与相邻迭代位移平方 $\|x_n - x_{n-1}\|^2$ 成正比；随着 Halpern 迭代推进，位移以 $O(1/n)$ 收缩，绝大多数步只需极短的差分块即可维持递归估计精度 $\mathbb{E}[\|v_n - Tx_n\|_2^2] \le 100\delta^2/(n+1)$。

**2. 停时泊松方程分解：无需丢弃 burn-in 段即可处理连续轨迹依赖与边界偏差**

由于每一块都直接接续上一块结束时的马尔可夫状态，块内样本既不服从平稳分布，也与此前所有 PAGE 抛币及迭代历史强相关；此外，块长 $S_{1,n}, S_{2,n}$ 依赖当前停时 $\tau$ 之前的随机量（如位移 $\|x_n - x_{n-1}\|$）。传统的混合时间（mixing-time）分析通常在块首丢弃一段 burn-in 样本以压低条件偏差，这不仅浪费轨迹样本，还会破坏块边界与随机块长的耦合分析。

本文针对零平稳均值函数在可预测停时 $\tau$ 处建立泊松方程分解，把长度为 $S$ 的块和拆成「鞅差分和」与「仅涉及首尾两个状态的边界项」。鞅项保证条件二阶矩按 $C_{\mathrm{V}}\|g\|_{2,\pi}^2 / S$ 衰减，边界项保证条件偏差按 $C_{\mathrm{B}}\|g\|_{2,\pi} / S$ 衰减。因此在块长调度中，差分块只需同时满足二阶矩项与边界偏差项的下界即可直接从当前状态开跑，无需 burn-in；最终时间依赖性只体现为低阶的 $O(\epsilon^{-5/2})$ 边界项和与链混合相关的常数，不改变 $\epsilon^{-3}$ 的主导阶数。

**3. 位移级 Halpern 残差界：在无内积的巴拿赫空间替代余强制性势函数**

从希尔伯特空间走向强化学习常用的上确界范数（$\|\cdot\|_\infty$）或分块上确界范数时，最棘手的障碍在于 $F = I - T$ 不再满足余强制性，无法沿用二次势函数吸收估计误差。为此，本文把递归估计量 $v_n$ 改回直接估计原算子 $Tx_n$，执行标准形式的不精确 Halpern 更新 $x_n = (1-\beta_n)x_0 + \beta_n v_{n-1}$（其中 $\beta_n = n/(n+1)$），并证明了仅依赖非扩张性与迭代稳定性、适用于任意有限维巴拿赫空间的位移级误差界（Theorem 2.5）：

$$
\mathbb{E}\bigl[\|x_N - Tx_N\|\bigr] \le \frac{\kappa_1(1 + \log(N+1))}{N+1} + \frac{1}{N+1}\sum_{n=1}^{N} n\sqrt{q_n} + r
$$

其中 $\Delta_n := \beta_n U_n - \beta_{n-1}U_{n-1}$ 是缩放估计误差的相邻增量，$\mathbb{E}[\|\Delta_n\|^2] \le q_n$，$r \ge \mathbb{E}[\|U_N\|]$。与需要逐点控制 $\sum_{n=1}^N n\mathbb{E}[\|U_n\|]$ 的扰动级界不同，该界只要求控制「误差的变化量」$\Delta_n$，恰好与 PAGE 递归差分估计的结构严丝合缝。同时，欧氏估计误差转换到工作范数仅引入范数比常数 $\mu_{\|\cdot\|} := \sup_{z\neq 0}\|z\|/\|z\|_2$，对于上确界范数和分块上确界范数有 $\mu_{\|\cdot\|} \le 1$，完全不产生随维度恶化的范数换算损失；最终在原巴拿赫范数下达到 $\tilde{O}(\epsilon^{-3})$ 的样本复杂度（仅多出确定性 Halpern 调和项带来的对数因子）。

**4. 辅助光滑范数集中：在非光滑巴拿赫几何中建立同阶高概率保证**

上述期望界只控制二阶矩，而要得到以至少 $1-\eta$ 概率成立的末次迭代保证，必须在巴拿赫空间中做向量值鞅集中，这要求度量范数具备 $\kappa_s$-光滑性；像 $\|\cdot\|_\infty$ 这样的非光滑范数无法直接套用。本文不修改不动点问题的原工作范数，而是引入满足 $\|z\| \le \alpha_s \|z\|_s$ 的辅助 $\kappa_s$-光滑范数 $\|\cdot\|_s$ 来度量递归估计器误差，在光滑范数下应用泊松分解与高概率块尾界，最后再通过 $\alpha_s$ 换算回原范数并代入确定性路径级位移界。

具体到上确界范数 $\|\cdot\|_\infty$，取 $\|\cdot\|_s = \|\cdot\|_q$（$q = \max\{2, \lceil \log(\max\{e, d\}) \rceil\}$）即可做到 $\alpha_s = 1$、$\|z\|_q \le e\|z\|_\infty$ 且光滑常数 $\kappa_s = q - 1 = O(\log d)$，只引入关于维度 $d$ 和置信度 $1/\eta$ 的对数开销。由此在路径稳定性条件下，算法以至少 $1-\eta$ 概率在 $\tilde{O}(\epsilon^{-3})$ 个马尔可夫样本内实现 $\|x_N - Tx_N\| \le \epsilon$。

### 损失函数 / 训练策略
在巴拿赫空间 Markovian PAGE-Halpern 中，锚定权重固定为 $\beta_n = n/(n+1)$，刷新概率固定为 $p_n = \min\{1, 2/(n+1)\}$。给定目标估计精度 $\delta > 0$，刷新块长与差分块长按如下调度选取：

$$
S_{1,n} \ge \frac{C_{\mathrm{V}}\sigma_T^2}{p_n \delta^2}, \qquad S_{2,n} \ge \max\left\{\frac{C_{\mathrm{V}} L_T^2 \|x_n - x_{n-1}\|^2}{p_n^2 \delta^2},\; \frac{C_{\mathrm{B}} L_T \|x_n - x_{n-1}\|}{p_n^{3/2}\delta},\; 1\right\}
$$

为达到期望残差 $\epsilon$，希尔伯特空间取 $\delta = \epsilon/(20 C_1)$、$N = \lceil 2 C_0 L^* R / \epsilon \rceil$，得到 $O(\epsilon^{-3})$ 样本复杂度；巴拿赫空间取 $\delta = \epsilon/(2 C \mu_{\|\cdot\|})$、$N = \Theta((\kappa/\epsilon)\log(\kappa/\epsilon))$，得到 $\tilde{O}(\epsilon^{-3})$ 样本复杂度。高概率版本则将块长放大至包含对数因子 $\Lambda_{N,\eta} = \kappa_s + \log(32(N+1)/\eta)$ 与 $\ell_N = 1 + \log(N+1)$，并在最后一步对所有 $0 \le n \le N$ 同时取联合界。

## 实验关键数据

### 主实验
作者在两个 8 状态环形随机游走驱动的平均奖励强化学习问题上验证理论：（1）策略评估（线性 Bellman 算子 $Bh = \bar{r} + Ph$，在欧氏范数下非扩张，对应希尔伯特理论）；（2）二动作控制（非线性最优 Bellman 算子 $\mathcal{T}Q = \bar{r} + P\max_a Q(\cdot,a)$，仅在上确界范数下非扩张，对应巴拿赫理论）。每种设定分别测试快混合（$q = 0.24$，第二大特征值模 $0.859$）与慢混合（$q = 0.04$，第二大特征值模 $0.977$）两条连续轨迹，均从确定状态 $S_0 = 0$ 出发，共 20 次重复，单次最大预算 $B_{12} = 2{,}048{,}000$ 步转移。下表汇报达到指定归一化残差目标所需的中位数环境转移步数（括号内为 20 次中达标次数，未标注表示 20/20 全部达标）：

| 问题与范数 | 混合速度 | 方法 | $\epsilon = 0.20$ | $\epsilon = 0.10$ | $\epsilon = 0.05$ |
|------------|----------|------|-------------------|-------------------|-------------------|
| 策略评估（$\|\cdot\|_2$） | 快混合 ($q=0.24$) | Block Halpern | 585 | 1,238 | 8,839 |
| 策略评估（$\|\cdot\|_2$） | 快混合 ($q=0.24$) | Hilbert PAGE-Halpern | 4,567 | 9,001 | 14,684 |
| 策略评估（$\|\cdot\|_2$） | 慢混合 ($q=0.04$) | Block Halpern | 68,885 | 1,923,959 | >2,048,000 (0/20) |
| 策略评估（$\|\cdot\|_2$） | 慢混合 ($q=0.04$) | Hilbert PAGE-Halpern | **25,705** | **62,611** | **107,374** |
| 平均奖励控制（$\|\cdot\|_\infty$） | 快混合 ($q=0.24$) | Block Halpern | 6,205 | 21,021 | 63,081 |
| 平均奖励控制（$\|\cdot\|_\infty$） | 快混合 ($q=0.24$) | Banach PAGE-Halpern | **3,302** | **8,606** | **20,749** |
| 平均奖励控制（$\|\cdot\|_\infty$） | 慢混合 ($q=0.04$) | Block Halpern | 51,481 (19/20) | 289,018 (17/20) | >2,048,000 (8/20) |
| 平均奖励控制（$\|\cdot\|_\infty$） | 慢混合 ($q=0.04$) | Banach PAGE-Halpern | **13,430** | **46,415** | **80,000** |

### 消融实验
论文为理论导向工作，未设置传统模块化消融表；以下整理原文理论复杂度对照与固定预算下的典型残差对照，展示「方差缩减」「几何空间」与「高概率要求」三个维度的精确影响：

| 算法 / 理论设置 | 适用几何 | 保证类型 | 迭代步数 $N$ | 样本复杂度 | 备注 |
|-----------------|----------|----------|--------------|------------|------|
| Block Halpern（基线） | 有限维巴拿赫空间 | 期望 | $O(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-5})$ | 每步块长 $k_n=n^4$，无多点复用 |
| Hilbert PAGE-Halpern | 希尔伯特空间 ($\|\cdot\|_2$) | 期望 | $O(\epsilon^{-1})$ | $O(\epsilon^{-3})$ | 利用 $I-T$ 余强制性，无对数因子；快混合 128k 步中位残差 0.00515 vs 基线 0.0290 |
| Banach PAGE-Halpern | 有限维巴拿赫空间 | 期望 | $\Theta(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-3})$ | 位移级界替代余强制性，sup 范数下 $\mu_{\|\cdot\|}\le 1$ |
| High-Prob Banach PAGE-Halpern | 有限维巴拿赫空间 | 高概率 ($1-\eta$) | $\Theta(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-3})$ | 辅助光滑范数仅引入 $\log(d)$ 与 $\log(1/\eta)$ 因子 |

### 关键发现
- 在快混合策略评估的早期阶段，Block Halpern 凭借初始极短的块长（$k_n = \lceil 0.01 n^4 \rceil$）更快跨过宽松阈值（$\epsilon = 0.20, 0.10, 0.05$）；但当预算增加、初始化刷新块成本被摊销后，PAGE-Halpern 的高阶收敛优势全面显现——在 128,000 步转移预算下，Hilbert PAGE-Halpern 的中位残差降至 0.00515，远低于 Block Halpern 的 0.0290（约 5.6 倍优势）。
- 当马尔可夫链混合变慢（$q = 0.04$）或目标精度收紧时，同状态方差缩减的价值急剧放大：在慢混合策略评估中，Hilbert PAGE-Halpern 仅用中位数 107,374 步就全部达成 $\epsilon = 0.05$，而 Block Halpern 在 20 次运行中无一在 2,048,000 步内达标（0/20）；在慢混合平均奖励控制中，Banach PAGE-Halpern 以 80,000 步 20/20 全达标，而 Block Halpern 仅有 8/20 达标。
- 在非线性且非内积的 $\|\cdot\|_\infty$ 控制问题上，Banach PAGE-Halpern 在快慢两种混合速度、全部三个精度阈值上均稳定优于 Block Halpern，实证验证了摆脱余强制性后的理论界并非纸面宽松。

## 亮点与洞察
- **用位移级 Halpern 界替换余强制性势函数**：以往希尔伯特空间方差缩减高度依赖 $I - T$ 的 $1/2$-余强制性，而本文把递归估计对象拉回 $T$ 本身，直接用误差增量 $\Delta_n = \beta_n U_n - \beta_{n-1}U_{n-1}$ 构造一般巴拿赫空间的残差上界。这种思路把「锚定收缩位移」与「递归差分方差随位移缩小」天然耦合在一起，无需借助 Moreau 包络去光滑化原算子。
- **停时泊松方程分解消除 burn-in 浪费**：在随机块长依赖历史迭代位移的自适应调度下，泊松分解仍把非平稳马尔可夫偏差精准隔离为 $O(1/S)$ 边界项、把相关性方差控制在 $O(1/S)$ 鞅项，使连续轨迹可以无缝切块执行。
- **范数分离策略**：期望界全程留在原非扩张范数，只在需要向量鞅集中做高概率分析时才临时引入辅助光滑范数 $\|\cdot\|_s$，既保留了原问题的几何结构，又让 $\|\cdot\|_\infty$ 与分块上确界范数只付出 $O(\log d)$ 维度代价。这一技巧可直接迁移到分布强化学习（如 Cramér / Wasserstein 度量下的非扩张 Bellman 算子）和一般变分不等式的单轨迹高概率分析中。

## 局限与展望
- **需要多点同状态访问（multi-point oracle）**：PAGE 差分块要求在观测到同一马尔可夫状态转移后，能够在两个查询点 $x_n, x_{n-1}$ 同时计算随机算子。在表格或模型已知的 Bellman 备份中这很容易实现，但对于只能观测单点黑盒反馈（bandit / 单点评估）的在线场景并不适用。
- **依赖迭代稳定性与有限状态遍历链假设**：期望结果依赖 Assumption 2.4（迭代有界性），高概率结果进一步依赖路径有界性（Condition 5.2），且马尔可夫链限定为有限状态空间上的遍历链；在连续状态空间、函数逼近或无界状态空间下仍需额外投影或稳定化机制。
- **实验规模偏小且缺少超参鲁棒性分析**：数值实验仅在 8 状态合成环形 MDP 上完成，并且为了实操用单一常数 $c = 0.15$ 替代了理论调度中的链混合常数 $C_{\mathrm{V}}, C_{\mathrm{B}}$；在更大规模平均奖励 MDP 或分布 RL 任务上验证自适应常数估计是自然的后续方向。

## 相关工作与启发
- **vs Cai et al. (2022)（i.i.d. 希尔伯特空间方差缩减 Halpern）**：他们同样把递归方差缩减与 Halpern 迭代结合，但假设独立同分布采样且依赖希尔伯特空间中单调算子的余强制性；本文将其同时推进到单条连续马尔可夫轨迹和一般有限维巴拿赫空间，并补充了高概率界。
- **vs Bravo & Contreras (2026)（i.i.d. 赋范空间随机 Halpern）**：他们在一般赋范空间下建立了单点 i.i.d. 小批量 Halpern 的 $O(\epsilon^{-5})$ 上界与单点线性扩张类算法的 $\Omega(\epsilon^{-3})$ 下界；本文在更强的马尔可夫轨迹设定下，借助多点同状态差分突破了 $O(\epsilon^{-5})$ 瓶颈并达到 $\tilde{O}(\epsilon^{-3})$，不过作者也诚实指出由于多点访问强于单点 oracle，该 $\Omega(\epsilon^{-3})$ 下界只是重要参照而非严格匹配的极小极大下界。
- **vs Blaser & Zhang (2026)（马尔可夫噪声下的 Krasnosel'skiĭ–Mann 迭代）**：他们用泊松方程分析非扩张算子的马尔可夫 KM 迭代；本文同样沿用单条连续轨迹与泊松分解，但改用 Halpern 锚定与 PAGE 递归差分，获得了更快的末次迭代收敛与 $\tilde{O}(\epsilon^{-3})$ 复杂度。
- **vs Lee et al. (2026)（平均奖励 MDP 单轨迹锚定值迭代）**：同期工作针对有限弱连通平均奖励 MDP，利用返回时间（return times）抽取条件独立样本并结合 Bellman 特定结构获得了 $\tilde{O}(\epsilon^{-2})$ 的策略寻找复杂度；相比之下，本文不依赖具体 MDP 结构或返回时间切分，适用于任意有限维巴拿赫空间的一般非扩张算子。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 位移级 Halpern 界与停时泊松分解的结合非常干净，成功将单轨迹方差缩减推广到无内积巴拿赫空间。
- 实验充分度: ⭐⭐⭐☆☆ 两个合成 8 状态平均奖励实验精准对应希尔伯特与上确界巴拿赫理论，但规模较小且缺少大规模 RL 基准测试。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、结构紧凑、主文直觉与附录完整证明衔接顺畅，对信息模型和下界关系的边界交代诚实。
- 价值: ⭐⭐⭐⭐☆ 为平均奖励 RL、分布 RL 等非压缩且非欧氏几何下的单轨迹随机逼近提供了坚实的有限样本与高概率理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[ICLR 2027\] Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression](transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga.md)
- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning](learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)

</div>

<!-- RELATED:END -->
