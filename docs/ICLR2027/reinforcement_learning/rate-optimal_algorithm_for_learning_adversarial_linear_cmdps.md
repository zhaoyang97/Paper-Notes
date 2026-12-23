---
title: >-
  [论文解读] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs
description: >-
  [ICLR 2027][强化学习][对抗线性 CMDP] 本文针对转移核未知、损失与约束函数均逐回合对抗变化的线性约束马尔可夫决策过程（CMDP），提出一种免 Slater 条件的计算高效原对偶算法，通过自适应 FTRL、带自适应正则项的指数 Lyapunov 对偶更新与多项式截断机制摆脱策略混合瓶颈，首次在后悔度、累积约束违背及硬约束违背上均达到速率最优的 $\widetilde{\mathcal{O}}(\sqrt{K})$ 保证。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "对抗线性 CMDP"
  - "安全强化学习"
  - "原对偶算法"
  - "自适应 FTRL"
  - "硬约束违背"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs

**会议**: ICLR 2027  
**arXiv**: [2610.00927](https://arxiv.org/abs/2610.00927)  
**OpenReview**: [https://openreview.net/forum?id=EBhtPdtKOL](https://openreview.net/forum?id=EBhtPdtKOL)  
**领域**: 强化学习  
**关键词**: 对抗线性 CMDP、安全强化学习、原对偶算法、自适应 FTRL、硬约束违背  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/](https://papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/)  

## 一句话总结
本文针对转移核未知、损失与约束函数均逐回合对抗变化的线性约束马尔可夫决策过程（CMDP），提出一种免 Slater 条件的计算高效原对偶算法，通过自适应 FTRL、带自适应正则项的指数 Lyapunov 对偶更新与多项式截断机制摆脱策略混合瓶颈，首次在后悔度、累积约束违背及硬约束违背上均达到速率最优的 $\widetilde{\mathcal{O}}(\sqrt{K})$ 保证。

## 研究背景与动机
安全强化学习通常以约束马尔可夫决策过程（CMDP）建模，要求智能体在未知环境中最小化累积期望损失的同时满足安全约束。现有 CMDP 理论研究主要沿两条线推进：一条引入线性函数逼近（Linear CMDP）以应对大规模状态空间，但大多局限在损失与约束分布固定的随机环境（如 Ghosh et al., 2022/2024; Peng et al., 2026）；另一条面向损失和约束随回合任意变化的对抗环境，却主要停留在表格型设定（如 Stradi et al., 2024; Zhu et al., 2025; Roy and Das, 2026），计算与样本复杂度直接依赖状态空间大小 $|\mathcal{S}|$。当尝试同时兼顾线性函数逼近与对抗环境时，既有工作陷入了两难：Yu et al. (2026a) 在线性混合 CMDP 上拿到了 $\widetilde{\mathcal{O}}(\sqrt{K})$ 最优速率，但计算复杂度依赖 $|\mathcal{S}|$ 而在大状态空间不可行；Yu et al. (2026b) 在线性 CMDP 上给出了计算高效的无模型原对偶算法，却只能达到次优的 $\widetilde{\mathcal{O}}(K^{3/4})$，且同时依赖 Slater 条件（要求存在严格可行策略及正裕度 $\xi$）并只支持随机约束。

这种次优性的根源在于约束在线学习经典技巧与线性 MDP 集中性分析之间的结构性冲突。线性 CMDP 的一致集中不等式高度依赖值函数与策略函数类的覆盖数（covering number）控制；然而，Yu et al. (2026b) 等传统原对偶分析在 Lyapunov 漂移上界中会出现策略间的 KL 散度项，为了防止对偶变量发散，算法不得不周期性执行「策略混合」（policy mixing，向均匀策略扰动）。策略混合虽然压住了 KL 散度，却把策略参数结构弄得极其复杂，导致覆盖数膨胀、集中界变松，最终在探索效率与对偶稳定性之间被迫折中成 $K^{3/4}$ 速率。

本文的目标是在保持无模型、计算复杂度完全独立于 $|\mathcal{S}|$ 的前提下，彻底消除策略混合与 Slater 条件依赖，同时将约束推广到全信息对抗设定并支持更强的硬约束违背。作者从约束在线凸优化的指数 Lyapunov 漂移分析（Yu et al., 2026d）切入，发现只要在对偶更新中引入自适应正则项，就能导出完全不含 KL 散度项和 Slater 常数的漂移上界，从而免除策略混合；但直接迁移到线性 CMDP 会撞上两个新障碍——概率单纯形上的 KL 直径无界，以及指数 Lyapunov 导数带来的对偶变量朴素指数上界会撑爆覆盖数。**核心 idea：用自适应 FTRL 替代依赖直径界限的镜像下降、用自适应正则化指数 Lyapunov 对偶更新取代策略混合、并对对偶变量施加高概率不触发的多项式截断，在保持策略类低覆盖数的前提下实现 $\widetilde{\mathcal{O}}(\sqrt{K})$ 速率最优的对抗线性 CMDP 学习，再通过指示函数门控扩展至硬约束违背。**

## 方法详解

### 整体框架
本文提出两个计算复杂度均为 $\mathcal{O}(d^3 H K + d^2 |\mathcal{A}| H K^2)$（完全独立于状态数 $|\mathcal{S}|$）的原对偶算法：面向标准累积约束违背的 **Algorithm 1**，以及面向不可跨回合抵消的硬约束违背的 **Algorithm 3**。算法按分阶段（epoch）运行，每当任意步长 $h$ 的特征协方差矩阵行列式翻倍（$\det(\bm{\Lambda}_h^k) \ge 2\det(\bm{\Lambda}_h^{k(m)})$）时开启新阶段、重置策略为均匀分布并更新收缩特征；每个回合执行当前策略并观测轨迹与全信息线性参数 $\{\bm{\theta}_{f,h}^k, \bm{\theta}_{g,h}^k\}$ 后，反向动态规划估计损失与约束的乐观 $Q$/$V$ 函数，随后分别通过自适应 FTRL 更新原策略、通过带自适应正则项的指数 Lyapunov 动力学与多项式截断更新对偶权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["回合 k：执行策略 π^k<br/>观测轨迹与 θ_f, θ_g"] --> B{"行列式是否翻倍？"}
    B -->|是：新 epoch| C["收缩特征值估计<br/>重置均匀策略并更新收缩特征"]
    B -->|否| D["收缩特征值估计<br/>反向岭回归估计 Q̂_f, Q̂_g, V̂_f, V̂_g"]
    C --> D
    D --> E["自适应 FTRL 策略更新<br/>闭式 softmax 优化加权 Q̂"]
    D --> F["自适应正则指数对偶更新<br/>减去 R_k 更新代理对偶 Z_{k+1}"]
    F --> G["对偶多项式截断<br/>Y_{k+1} = min(Φ'(Z_{k+1}), K^8)"]
    E --> H["硬约束指示门控（Alg. 3）<br/>用 Ȳ_k 与 [V̂_g - b]_+ 替代"]
    G --> H
    H --> I["进入回合 k+1"]
```

### 关键设计

**1. 收缩特征值估计：免显式截断的值函数有界化与低覆盖数**

在线性 CMDP 中，为了对损失 $f^k$ 和约束 $g^k$ 的值函数估计建立关于所有可能策略的一致集中界，必须保证估计值有界且参数化形式足够简洁。如果像传统线性 MDP 那样直接用 $\max\{\cdot, 0\}$ 或阈值裁剪 $Q$ 函数，会破坏策略与值函数的光滑参数化结构，不利于覆盖数控制。算法沿用并适配了无热身线性 MDP 中的特征收缩（feature contraction）机制：每当协方差矩阵 $\bm{\Lambda}_h^k$ 行列式翻倍进入新阶段 $m$，就利用 Sigmoid 权重构造收缩特征 $\bar{\bm{\phi}}_h^m(s,a) = \bm{\phi}(s,a)\,\sigma(-\beta_\phi\|\bm{\phi}(s,a)\|_{(\bm{\Lambda}_h^{k(m)})^{-1}} + \log K)$，随后在每回合反向递归计算岭回归转移估计 $\hat{\bm{\mu}}_h^k \hat{V}_{\ell,h+1}^k$ 与带乐观探索奖励的 $Q$ 估计：

$$\hat{Q}_{\ell,h}^k(s,a) = \bar{\bm{\phi}}_h^m(s,a)^\top \left[\bm{\theta}_{\ell,h}^k + \hat{\bm{\mu}}_h^k \hat{V}_{\ell,h+1}^k\right] - \beta_p \|\bar{\bm{\phi}}_h^m(s,a)\|_{(\bm{\Lambda}_h^{k(m)})^{-1}}, \quad \ell \in \{f, g\}$$

由于 Sigmoid 收缩因子在不确定性高的特征方向上自动衰减，算法无需对 $\hat{Q}$ 做硬截断即可自然证明 $|\hat{Q}_{\ell,h}^k| \le 2H$ 且满足乐观性 $\hat{V}_{g,1}^k(s_1) \le V_{g^k,1}^{\pi^k}(s_1)$。同时，阶段总数被限制在 $\mathcal{O}(dH\log K)$ 内，使得每个阶段内所有 $\hat{Q}$ 和策略共享同一组收缩特征参数，为后续的覆盖数界定打下基础。

**2. 自适应 FTRL 策略更新：绕过概率单纯形无界 KL 直径**

若直接将约束在线凸优化的自适应梯度下降推广到策略空间，最自然的做法是自适应在线镜像下降（AdaOMD），但其后悔界正比于可行域的 KL 散度直径 $\sup_{\mathbf{x},\mathbf{y}\in\Delta(\mathcal{A})} D_{\mathrm{KL}}(\mathbf{x}\|\mathbf{y})$。概率单纯形边界上的 KL 直径是无穷大的，这正是此前方法必须引入策略混合来人为限制策略远离边界的原因。为此，Algorithm 1 在每个阶段内改用带负熵正则的自适应 FTRL（Follow-the-Regularized-Leader）更新策略，目标为最小化阶段内累积加权 $Q$ 值与自适应正则项 $\psi_k(\pi) = \alpha_k \sum_a \pi(a|s)\log\pi(a|s)$ 之和，其中步长系数 $\alpha_k = \frac{\beta_Q}{4}\sqrt{\sum_{\tau=k(m)}^k (1+Y_\tau)^2}$ 随对偶权重自动缩放：

$$\pi_h^{k+1}(\cdot|s) \propto \exp\left(-\frac{1}{\alpha_k}\sum_{\tau=k(m)}^k \left(\hat{Q}_{f,h}^\tau(s,\cdot) + Y_\tau \hat{Q}_{g,h}^\tau(s,\cdot)\right)\right)$$

该更新既具有闭式 softmax 解（无需额外求解凸优化），又把后悔界中的无界 KL 直径替换为 $\log|\mathcal{A}|$，直接导出 $\widetilde{\mathcal{O}}(\sqrt{K} + \sqrt{\sum_{k=1}^K Y_k^2})$ 的原对偶组合后悔上界（Lemma 6）。更重要的是，因为没有策略混合步骤，策略类保持纯指数线性形式，且分母 $\alpha_k$ 的归一化效应使策略参数复杂度完全受控，彻底消除了策略混合导致的覆盖数灾难。

**3. 自适应正则指数对偶更新：免策略混合与免 Slater 条件的稳定性**

传统原对偶算法依赖二次 Lyapunov 函数 $Y_{k+1}^2 - Y_k^2$，其漂移分析既需要 Slater 常数 $\xi$ 提供负漂移 $-\xi Y_k$，又会冒出依赖策略的 KL 散度项。本文引入指数 Lyapunov 函数 $\Phi(x) = e^{\gamma x} - 1$，并维护代理对偶变量 $Z_k$（初值 $Z_1 = 0$），在每回合更新中显式减去自适应正则项 $R_k$：

$$R_k = 108\gamma H^2 + \beta_R \frac{Y_k}{\sqrt{\sum_{\tau=1}^k Y_\tau^2}}, \qquad Z_{k+1} = Z_k + \hat{V}_{g,1}^k(s_1) - b - R_k$$

这一设计的精妙之处在于精确抵消：一方面，由指数函数性质可得漂移上界 $\Phi(Z_{k+1}) - \Phi(Z_k) \le \Phi'(Z_k)(\hat{V}_{g,1}^k(s_1) - b - R_k/2)$，其中完全不出现 KL 散度项，也不依赖任何 Slater 常数 $\xi$；另一方面，将漂移对回合求和后产生的 $-\sum_k Y_k R_k$ 恰好与自适应 FTRL 后悔界右侧的 $+\sqrt{\sum_k Y_k^2}$ 相互抵消，直接得到核心势能不等式 $\mathrm{Regret}(K) + \Phi(Z_{K+1}) \lesssim \sqrt{K}$。由此不仅立刻得出 $\mathrm{Regret}(K) = \widetilde{\mathcal{O}}(\sqrt{K})$，还能结合 $\sum_k R_k = \widetilde{\mathcal{O}}(\sqrt{K})$（Lemma 5）与对数反演推出 $Z_{K+1}$ 和累积约束违背均为 $\widetilde{\mathcal{O}}(\sqrt{K})$。

**4. 对偶多项式截断：兼顾覆盖数控制与原动力学无损**

采用指数 Lyapunov 函数在线性 CMDP 中会引发一个独特隐患：对偶变量 $Y_k = \Phi'(Z_k) = \gamma e^{\gamma Z_k}$ 的朴素上界可能随 $K$ 呈指数增长。由于 $Y_k$ 进入策略参数范围，对数覆盖数 $\log\mathcal{N}_\epsilon \lesssim d^2\log(C_Y)$ 会随之退化为 $d^2 K$，直接摧毁集中不等式。算法在 Line 19 对对偶变量施加多项式上限截断：

$$Y_{k+1} = \min\left\{\Phi'(Z_{k+1}),\, K^8\right\}$$

这一步先将朴素上界 $C_Y$ 锁死在 $K^8$，使对数覆盖数降回 $d^2 \log K$，从而顺利建立高概率好事件 $\mathcal{E}_g$；但截断也会带来新风险——若截断实际发生，则 $Y_k \ne \Phi'(Z_k)$，会导致上述漂移分析失效。作者通过反证法（Lemma 8）证明：只要 $K \ge c d H (\log|\mathcal{A}|+20)\log(2H/\delta)$，在好事件 $\mathcal{E}_g$ 下，假设首次触发截断的回合为 $k_{\text{hit}}$，则此前未截断的动力学足以推导出 $\Phi'(Z_{k_{\text{hit}}}) < K^8$，产生矛盾。因此高概率下截断在全部 $K$ 个回合中**从未真正激活**，既保护了覆盖数，又完整保留了原对偶动力学。

**5. 硬约束指示门控（Algorithm 3）：消除跨回合约束抵消**

标准约束违背 $\sum_k (V_{g^k,1}^{\pi^k}(s_1)-b)$ 允许某些回合的负违背（安全裕度）抵消另一些回合的正违背，而硬约束违背 $\sum_k [V_{g^k,1}^{\pi^k}(s_1)-b]_+$ 禁止这种抵消。若直接将 $[\hat{V}_{g,1}^k(s_1)-b]_+$ 放进目标，非线性正部算子会阻碍值差引理（Value Difference Lemma）的应用。Algorithm 3 引入二值指示门控变量 $\bar{Y}_k = Y_k \cdot \mathbb{1}\{\hat{V}_{g,1}^k(s_1) \ge b\}$，利用恒等式 $Y_k[\hat{V}_{g,1}^k(s_1)-b]_+ = \bar{Y}_k(\hat{V}_{g,1}^k(s_1)-b)$ 将非线性正部还原为线性形式：策略更新和步长 $\alpha_k$ 中的 $Y_\tau$ 全部替换为 $\bar{Y}_\tau$，同时代理对偶更新改为只累积正违背 $Z_{k+1} = Z_k + [\hat{V}_{g,1}^k(s_1)-b]_+ - R_k$。由于 $\bar{Y}_k \le Y_k \le K^8$，原有覆盖数界与无截断引理无缝沿用，再结合乐观性 $V_{g^k,1}^{\pi^k}(s_1) \ge \hat{V}_{g,1}^k(s_1)$（Lemma 33），即可在后悔度与硬约束违背上同时获得相同的 $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K} + d^3 H^4)$ 最优速率。

### 损失函数 / 训练策略
本算法为在线无模型原对偶强化学习算法，无需神经网络训练。关键理论超参数设定为：探索奖励系数 $\beta_p = 187 d H \sqrt{\log(2HK/\delta)}$，特征收缩系数 $\beta_\phi = 4\beta_p \log K$，值函数上界 $\beta_Q = 2H$，对偶正则系数 $\beta_R = 2H^2(\log|\mathcal{A}|+20)\sqrt{dH\log(2K)}$，指数 Lyapunov 系数 $\gamma = \min\{1/(36H\sqrt{K}),\, 1/(6\beta_R)\}$。在 Appendix I 的数值仿真中，为加速有限回合内的实际收敛，作者将探索与正则常数调小（如 $\beta_p = 0.01$、$\beta_R = 0.1$、$R_k$ 常数项改为 $0.1$），同时保留与 $K$ 的阶数依赖关系。

## 实验关键数据

### 主实验
作为一篇以理论突破为主的论文，其核心比较体现在与现有 CMDP 代表性算法在速率、计算效率、假设条件与约束强度上的系统对比（正文 Table 1）：

| 算法 | MDP 类型 | 损失 | 约束 | 速率（$K$） | 免 $|\mathcal{S}|$ 计算 | 免 Slater 条件 | 硬约束违背 |
|------|---------|------|------|------------|------------------------|----------------|------------|
| Roy and Das (2026) | 表格型 | 对抗 | 对抗 | $\sqrt{K}$ | ✗ | ✓ | ✓ |
| Peng et al. (2026) | 线性 | 随机 | 随机 | $\sqrt{K}$ | ✓ | ✗ | ✓ |
| Peng et al. (2026) | 线性 | 随机 | 随机 | $K^{3/4}$ | ✓ | ✓ | ✓ |
| Yu et al. (2026a) | 线性混合 | 对抗 | 随机 | $\sqrt{K}$ | ✗ | ✗ | ✗ |
| Yu et al. (2026b) | 线性 | 对抗 | 随机 | $K^{3/4}$ | ✓ | ✗ | ✗ |
| **本文 Algorithm 1** | **线性** | **对抗** | **对抗** | **$\sqrt{K}$** | **✓** | **✓** | **✗** |
| **本文 Algorithm 3** | **线性** | **对抗** | **对抗** | **$\sqrt{K}$** | **✓** | **✓** | **✓** |

在具体依赖阶数上，Algorithm 1（Theorem 4）与 Algorithm 3（Theorem 9）在至少 $1-\delta$ 概率下均达到 $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K} + d^3 H^4)$ 的后悔度与对应约束违背界，且计算复杂度为 $\mathcal{O}(d^3 H K + d^2 |\mathcal{A}| H K^2)$。

### 消融实验
本文在 Appendix I 提供了链式线性 CMDP（Chain CMDP，改编自 Yu et al., 2026a）上的数值验证，用于对比 Algorithm 1 与此前最优线性 CMDP 基线 Yu et al. (2026b) 的经验表现（论文未包含传统模块级消融表，下表汇总数值实验配置与关键观测）：

| 配置项 / 对比对象 | 设定与参数 | 观测结果（$K=5{,}000$，5 组随机种子均值与 95% CI） |
|------------------|------------|--------------------------------------------------|
| 环境规格 | $H=10$，$|\mathcal{S}|=12$，$|\mathcal{A}|=16$（$\{-1,1\}^4$），线性特征维数 $d=22$，预算 $b=4$ | 周期性交替对抗损失（每 10 回合翻转）+ 固定已知约束，转移核未知 |
| Yu et al. (2026b) 基线 | $\beta_b = 0.01 K^{1/4}$，$\beta_w = 4\beta_b\log K$，含策略混合 | 累积后悔与正部累积约束违背均呈近似线性增长，显著高于本文方法 |
| **本文 Algorithm 1** | $\beta_p = 0.01$，$\beta_\phi = 4\beta_p\log K$，$\beta_R = 0.1$，$\gamma = \min\{0.1/\sqrt{K}, 1/(6\beta_R)\}$ | 在中后期回合中累积后悔与约束违背均明显低于基线，验证次线性增长趋势 |

### 关键发现
- **理论阶数全面闭合 $K$ 依赖**：无论是否允许跨回合违背抵消，Algorithm 1 和 Algorithm 3 都将对抗线性 CMDP 的速率从 $\widetilde{\mathcal{O}}(K^{3/4})$ 推进到最优的 $\widetilde{\mathcal{O}}(\sqrt{K})$，且在 $d, H, K$ 阶数上与无约束对抗线性 MDP 的现有最佳无方差缩减结果（Cassel and Rosenberg, 2024）持平。
- **摆脱 Slater 条件不以速率为代价**：此前在线性 CMDP 中，即便在更简单的随机设定下，Peng et al. (2026) 去掉 Slater 条件也会导致速率从 $\sqrt{K}$ 退化到 $K^{3/4}$；本文在更难的全对抗设定下同时实现免 Slater 条件与 $\sqrt{K}$ 速率。
- **实验趋势与理论一致但依赖实用缩放**：在链式 CMDP 仿真中，基线由于 $K^{1/4}$ 级别的探索奖励与策略混合扰动表现出近线性增长，而 Algorithm 1 在后悔和约束违背上均更低；作者也坦诚仿真采用了比 Theorem 4 更小的实用探索常数。

## 亮点与洞察
- **用「高概率不触发的截断」解耦统计覆盖数与动力学分析**：将 $Y_{k+1}$ 截断在 $K^8$ 看似改变了算法，实则只为把朴素上界压成多项式以通过覆盖数关，随后再用反证法证明它在高概率好事件下永远不会被触及。这一「先锁界、后证不激活」的技巧非常巧妙，几乎可直接迁移到任何结合指数 Lyapunov 函数与函数逼近（如核 MDP、广义线性 MDP）的受约束在线学习问题中。
- **直击核心矛盾的「去策略混合」范式**：本文最具启发性的地方在于没有在策略混合的调参折中上打转，而是先剖析出策略混合与覆盖数之间的本质冲突，再用「自适应 FTRL（去 KL 直径依赖）+ 自适应正则指数对偶（去 KL 漂移与 Slater 依赖）」的组合拳把策略混合连根拔起。
- **一行指示门控实现硬约束扩展**：Algorithm 3 仅通过定义 $\bar{Y}_k = Y_k \mathbb{1}\{\hat{V}_{g,1}^k(s_1)\ge b\}$，就把非光滑正部 $[\hat{V}_{g,1}^k(s_1)-b]_+$ 改写为可套用值差引理的线性项，同时不增加任何覆盖数开销，设计极为干净。

## 局限与展望
- **反馈模型局限在全信息设定**：作者明确指出，本文要求每回合结束后观测到完整的线性损失与约束参数（full-information feedback），尚未解决对抗损失与对抗约束下的老虎机反馈（bandit feedback）问题；仅在脚注中说明随机约束下可小改支持老虎机反馈。
- **特征维数 $d$ 与步长 $H$ 依赖尚未达到极小极大最优**：当前上界为 $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K})$，距离无约束线性 MDP 的近最优阶数 $\widetilde{\mathcal{O}}(d\sqrt{H^3 K})$（He et al., 2023）仍有差距，结合方差感知（variance-aware）技术缩紧 $d, H$ 依赖是明确的后续方向。
- **实验规模与代码公开度偏弱**：数值实验仅在单个 12 状态链式合成环境上验证了 Algorithm 1（未测 Algorithm 3 或对抗约束场景），且采用了缩小后的实用超参；论文未提供公开代码仓库链接，实际工程复用门槛仍较高。

## 相关工作与启发
- **vs Yu et al. (2026b)**：两者均研究无模型线性 CMDP 的原对偶策略优化，但 Yu et al. (2026b) 仅支持随机约束、依赖 Slater 条件且因策略混合导致覆盖数膨胀而停留在 $\widetilde{\mathcal{O}}(K^{3/4})$；本文通过自适应 FTRL、自适应正则指数对偶与多项式截断全面摆脱上述限制，将速率提升至 $\widetilde{\mathcal{O}}(\sqrt{K})$ 并支持对抗约束与硬约束违背。
- **vs Yu et al. (2026a)**：Yu et al. (2026a) 在线性混合 CMDP 中达到了 $\widetilde{\mathcal{O}}(\sqrt{K})$ 速率，但其计算复杂度依赖状态空间大小 $|\mathcal{S}|$ 且需 Slater 条件与固定已知约束；本文在线性 CMDP 中实现完全独立于 $|\mathcal{S}|$ 的计算复杂度，并放宽至全对抗约束与免 Slater 条件。
- **vs Peng et al. (2026) & Ghosh et al. (2024)**：这两项工作聚焦随机线性 CMDP 的无 Slater 条件学习，其中 Ghosh et al. (2024) 虽拿到 $\widetilde{\mathcal{O}}(\sqrt{K})$ 却计算低效，Peng et al. (2026) 计算高效但去 Slater 条件后退化为 $\widetilde{\mathcal{O}}(K^{3/4})$；本文在更强的对抗环境中同时实现了计算高效、免 Slater 条件与 $\widetilde{\mathcal{O}}(\sqrt{K})$ 硬约束违背。
- **vs Yu et al. (2026d) & Cassel and Rosenberg (2024)**：本文在技术上巧妙融合了 Yu et al. (2026d) 的无 Slater 条件指数 Lyapunov 漂移思想与 Cassel and Rosenberg (2024) 的无热身收缩特征线性 MDP 框架，并专门克服了迁移过程中出现的 KL 直径无界与指数对偶覆盖数爆炸两大障碍。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准定位策略混合与覆盖数的根本矛盾，将自适应 FTRL、无 Slater 指数 Lyapunov 更新与高概率不触发截断有机结合，技术突破扎实。
- 实验充分度: ⭐⭐⭐☆☆ 作为理论论文证明严谨完备，但数值实验仅在单个小型链式合成环境上验证了 Algorithm 1 且未开源代码。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机、核心障碍剖析与引理证明脉络极为清晰，读者能顺畅把握每一步设计的必要性。
- 价值: ⭐⭐⭐⭐⭐ 首次在对抗线性 CMDP 中同时实现计算高效、免 Slater 条件与 $\widetilde{\mathcal{O}}(\sqrt{K})$ 硬约束违背，为安全强化学习理论确立了新的基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)
- [\[ICML 2025\] Optimal and Practical Batched Linear Bandit Algorithm](../../ICML2025/reinforcement_learning/optimal_and_practical_batched_linear_bandit_algorithm.md)
- [\[ICLR 2026\] Primal-Dual Policy Optimization for Linear CMDPs with Adversarial Losses](../../ICLR2026/reinforcement_learning/primal-dual_policy_optimization_for_linear_cmdps_with_adversarial_losses.md)
- [\[ICML 2026\] Practical and Optimal Algorithm for Linear Contextual Bandits with Rare Parameter Updates](../../ICML2026/reinforcement_learning/practical_and_optimal_algorithm_for_linear_contextual_bandits_with_rare_paramete.md)
- [\[ICLR 2027\] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead](near-optimal_reinforcement_learning_with_multi-step_transition_lookahead.md)

</div>

<!-- RELATED:END -->
