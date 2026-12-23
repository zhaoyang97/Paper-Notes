---
title: >-
  [论文解读] Steering Diffusion Models to Rare Events with Sequential Monte Carlo
description: >-
  [ICLR 2027][优化/理论][扩散模型] 本文提出 DireSMC，利用预训练扩散模型自带的去噪退火链构造序贯蒙特卡洛采样器，结合高斯 CDF 平滑奖励与 Tweedie 闭式前瞻引导，在单次去噪过程中同时生成稀有事件样本并给出无偏概率估计，在气候仿真器上的 $10^{-3}$ 至 $10^{-5}$ 级极端复合事件中相对朴素蒙特卡洛取得 $9\times$ 至 $1413\times$ 的净加速。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "扩散模型"
  - "稀有事件采样"
  - "序贯蒙特卡洛"
  - "推理时引导"
  - "概率估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Steering Diffusion Models to Rare Events with Sequential Monte Carlo

**会议**: ICLR 2027  
**arXiv**: [2610.08652](https://arxiv.org/abs/2610.08652)  
**OpenReview**: [https://openreview.net/forum?id=8k8TDJiXMj](https://openreview.net/forum?id=8k8TDJiXMj)  
**领域**: 优化/理论  
**关键词**: 扩散模型, 稀有事件采样, 序贯蒙特卡洛, 推理时引导, 概率估计  
**网页版**: [https://papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/](https://papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/)  

## 一句话总结
本文提出 DireSMC，利用预训练扩散模型自带的去噪退火链构造序贯蒙特卡洛采样器，结合高斯 CDF 平滑奖励与 Tweedie 闭式前瞻引导，在单次去噪过程中同时生成稀有事件样本并给出无偏概率估计，在气候仿真器上的 $10^{-3}$ 至 $10^{-5}$ 级极端复合事件中相对朴素蒙特卡洛取得 $9\times$ 至 $1413\times$ 的净加速。

## 研究背景与动机
分数扩散模型已广泛用作数值天气预报、分子动力学与材料设计中昂贵物理仿真器的廉价代理模型。在科学应用与风险评估中，研究者往往最关心落在数据分布尾部、概率极低的稀有事件 $E$（如极端复合热浪、罕见亚稳态或工程失效模式），且同时需要两类输出：用于刻画失效机制的代表性条件样本，以及用于规划与风险量化的校准概率估计 $p_0[E]$。若直接用朴素蒙特卡洛（MC）从扩散模型独立采样，相对误差为 $1/\sqrt{N p_0[E]}$，稳定方差所需样本数与 $1/p_0[E]$ 成正比，当事件稀有度达到 $10^{-4}$ 至 $10^{-5}$ 时计算代价迅速不可承受。

这一难题背后的核心矛盾在于采样效率与无偏概率校准难以兼得。推理时奖励引导（如 DPS、$\Pi$GDM 等）虽能把预训练扩散模型拉向目标事件，但理想条件目标对应的示性函数奖励 $e^{r_0}\equiv \mathbf{1}_E$ 在事件外梯度为零，根本无法引导粒子；而使用近似奖励或近似前瞻梯度又会引入分布偏移，既不能保证样本服从精确条件分布，也无法直接给出校准的事件概率。已有结合扩散模型做稀有事件概率估计的方案同样代价高昂：分子模拟中的多窗重加权方法（如结合 MBAR）需要为一系列嵌套事件分别采样再拼装概率，而基于概率流 ODE（PF-ODE）的重要性采样方案（Manshausen et al., 2026）需要在生成后额外跑两遍引导与无引导 ODE 轨迹来算雅可比迹与权重，不仅单粒子算力达到数倍，还无法在去噪途中做粒子重采样，且因显式 ODE 积分器不可逆而带有显著的离散化偏差。

本文的切入角度是注意到扩散模型的去噪过程本身就是一条从高斯先验到数据分布的现成退火桥，不必再手工构造多级分裂或退火路径。**核心 idea：将预训练扩散模型的每一步去噪边际用平滑奖励倾斜为序贯目标分布，在单次去噪过程中以序贯蒙特卡洛（SMC）实时累积无偏重要性权重、自适应重采样并配合 MCMC 再生，同时用高斯 CDF 构造平滑事件奖励并通过 Tweedie 高斯后验得到闭式前瞻引导，从而兼得高质量稀有事件样本与低方差无偏概率估计。**

## 方法详解

### 整体框架
DireSMC 接收一个预训练分数扩散模型、用户定义的稀有事件集合 $E$（如阈值超越 $E=\{x:\phi(x)\ge \tau\}$）及离散步数 $K$，输出事件概率的无偏估计 $\hat{p}_0[E]$ 与加权条件样本 $\hat{p}_0[\mathrm{d}x\mid E]$。算法从高斯参考分布初始化 $N$ 个等权粒子，沿 $k=K,\dots,1$ 执行单遍去噪：每一步先用闭式前瞻奖励梯度倾斜分数以推进粒子，再利用可解析计算的转移核密度比增量更新粒子权重；当有效样本量（ESS）跌破阈值时触发系统重采样，并视需要施加目标不变的 MADM 再生步恢复多样性；到达 $k=0$ 后对落入 $E$ 的粒子按去倾斜权重求和，直接读出概率估计与条件分布近似。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：预训练扩散模型<br/>与稀有事件 E、N 个先验粒子"] --> B["平滑事件奖励与闭式前瞻引导<br/>高斯 CDF + Tweedie 卷积得 ∇r_k"]
    B --> C["单遍去噪推进与无偏权重更新<br/>倾斜分数步进 + Cameron-Martin 权重"]
    C -->|ESS/N < η| D["自适应重采样与 MADM 再生<br/>系统重采样 + 门控 MCMC 恢复多样性"]
    D -->|下一步 k-1| B
    C -->|ESS/N >= η 且 k > 1| B
    C -->|到达 k = 0| E["输出：无偏概率估计 p_0[E]<br/>与条件稀有事件样本"]
```

### 关键设计

**1. 平滑事件奖励与闭式前瞻引导：把不可微的稀有事件指示函数变成可解析求导的序贯引导路径**

理论方差界（Theorem 2）表明，在无重采样时估计器相对方差由两部分决定：终点奖励对指示函数的覆盖效率，以及引导轨迹分布与最优 Doob $h$-变换轨迹之间的 Pearson $\chi^2$ 散度。然而理想的指示函数奖励 $e^{r_0}=\mathbf{1}_E$ 在事件外梯度为零，无法驱动粒子跨越边界；而真正的 Doob 价值函数又需要对未知的去噪后验求积分，无法直接计算。

针对阈值超越事件 $E=\{x:\phi(x)\ge \tau\}$，作者引入带宽为 $\delta>0$ 的标准高斯 CDF 构造终点平滑奖励 $r_{0,\delta}(x)=\log\Phi((\phi(x)-\tau)/\delta)$。它在事件集 $E$ 内有界下界 $e^{r_{0,\delta}}\ge 1/2$（确保方差界中的覆盖因子受控），在事件外处处光滑且梯度非零，可把粒子持续推向目标区域。更重要的是，对于线性观测量 $\phi(x)=a^\top x+b$，利用 Tweedie 公式与对角 $\Pi$GDM 协方差代理将去噪后验近似为高斯分布 $\mathcal{N}(\hat{x}_{0\mid k}(x_k),\Sigma_k)$ 后，高斯 CDF 与高斯的卷积具有闭式解析解。为处理高噪声段前瞻预测不可靠以及 $k=K$ 处需满足 $r_K=0$ 的边界条件，作者再乘上随去噪进程渐增的引导强度调度 $\lambda_k$（$\lambda_K=0,\lambda_0=1$）与可选的阶段阈值调度 $\tau_k$：

$$
r_k(x_k) = \lambda_k \log \Phi\!\left(\frac{\phi(\hat{x}_{0\mid k}(x_k)) - \tau_k}{\sqrt{\delta^2 + a^\top \Sigma_k a}}\right)
$$

这一闭式设计不仅无需额外训练价值网络，还可自然推广到区间约束与多变量联合稀有事件（例如在热干复合气候事件中用二元高斯 CDF $\Phi_2$ 替代独立边际乘积，直接刻画温度与湿度的强相关性）。

**2. 单遍去噪推进与无偏权重更新：消去不可计算的边际密度比并实现零额外网络调用计权**

在离散去噪链上做 SMC 时，一般增量权重包含相邻两步基础扩散边际的比值 $p_{k-1}(x_{k-1})/p_k(x_k)$，而扩散模型的边际密度本身是不可计算的。DireSMC 通过将辅助前向核 $\vec{F}_{k\mid k-1}$ 选为基础去噪核 $\overleftarrow{P}_{k-1\mid k}$ 的精确时间反转，使不可计算的边际比精确对消，增量权重化简为奖励倾斜比乘以基础转移核与引导提议核的密度比。

进一步地，对于均值关于分数仿射的一步显式随机积分器（如 Euler-Maruyama、SEEDS-1 指数积分器），在分数上叠加奖励梯度 $\nabla_x r_k$ 只平移高斯转移核的均值而不改变协方差。由此（Lemma 1）两高斯转移核的对数密度比可写成离散 Cameron-Martin 修正形式：

$$
\log g_{k-1\mid k}(x_{k-1},x_k) = r_{k-1}(x_{k-1}) - r_k(x_k) - \frac{\zeta_k^2}{2}\|\nabla_x r_k(x_k)\|^2 - \zeta_k \langle \nabla_x r_k(x_k), \epsilon_k \rangle
$$

其中 $\zeta_k = c_k/\sqrt{v_k}$ 仅由积分器系数决定，$\epsilon_k$ 是当前步采样所用的标准高斯噪声。由于 $\nabla_x r_k$ 与 $\epsilon_k$ 在粒子步进时已经算出，权重更新不需要任何额外的神经网络前向或反向调用。Theorem 1 证明，只要满足绝对连续性与边界条件 $r_K=0$，无论近似奖励多粗糙，最终的去倾斜估计 $\hat{p}_0[E] = \frac{1}{N}\sum_{n=1}^N w_0^n e^{-r_0(X_0^n)}\mathbf{1}_E(X_0^n)$ 对离散扩散链的真实事件概率 $p_0[E]$ 严格无偏，奖励质量只影响方差而不破坏无偏性。

**3. 自适应重采样与 MADM 再生：在去噪途中剪枝低权轨迹并防范低噪段非保守分数偏差**

即便有了前瞻引导，近似后验误差仍会在长去噪轨迹上累积，导致少数粒子垄断绝大部分权重（重尾权重甚至失去有限二阶矩）。算法实时监控有效样本量 $\mathrm{ESS}(w_{k-1}) = \|w_{k-1}\|_1^2 / \|w_{k-1}\|_2^2$，一旦跌破 $\eta N$（实验中取 $\eta=0.5$）便执行系统重采样，将低权轨迹剪枝并把粒子权重统一重置为祖先权重的均值，从而在不中断归一化常数累积的前提下把算力集中到真正能跨入稀有区域的轨迹上。

为缓解重采样复制高权粒子带来的多样性退化，算法在重采样后可选地执行基于 Metropolis-Adjusted Diffusion Model（MADM）的 MCMC 再生步，仅用已有的分数网络和 $r_k$ 近似构造 $\pi_{k-1}$ 不变的 Metropolis-Hastings 转移。作者同时通过消融揭示了一个关键工程现象：学习到的分数网络在接近 $t\to 0$ 的低噪区域往往不满足严格保守场假设，直接在该阶段做 MADM 会引入偏差。因此算法对再生步施加噪声门控（例如在 GMM 中仅对 $t\ge 0.30$ 启用），而在高维气候模型上还权衡了再生步带来的约 $1.1$–$1.25\times$ 额外耗时与直接增大粒子数 $N$ 的收益。

### 损失函数 / 训练策略
DireSMC 是完全免训练的推理时采样与估计算法，直接复用预训练分数扩散模型，不引入额外训练损失。实际运行时仅需配置极少数推理超参：平滑宽度 $\delta$、引导强度调度 $\lambda_k$（如 GMM 中取 $\lambda(t)=1-(t/0.9)^2$ 且 $t>0.9$ 为 0）、可选阶段阈值 $\tau_k$、ESS 重采样阈值 $\eta=0.5$ 及可选的 MADM 门控时间阈值。在气候仿真器实验中，作者仅在边际热/干事件的 $\tau_1$ 上做过一次小规模预调，便将同一套超参直接复用于所有更稀有阈值、复合事件及气候变暖扫描实验。

## 实验关键数据

### 主实验
作者在 7 模态二维相关高斯混合模型（GMM，可同时测试解析分数与学习分数）和基于 CMIP6 MPI-ESM1-2-LR 训练的全局月均气候扩散仿真器（Bouabid et al., 2026）上验证 DireSMC。在太平洋西北地区（PNW，2021 年极端热浪区域）7 月全球增温 $\Delta T=+1.5\text{ K}$ 的设定下，算法用 $N=1024$ 粒子、$K=200$ 步指数积分器估计高温（`tas`）与低湿（`hurs`）的联合复合极端事件概率及其依赖比 $d = p_0[\text{hot},\text{dry}] / (p_0[\text{hot}]p_0[\text{dry}])$，参考真值 $p^\star$ 来自 $\sim 10^7$ 次 MC 采样：

| 事件类型 / 稀有度 ($p^\star$) | 概率比 $\hat{p}/p^\star$ | 相对标准差 CV $\downarrow$ | 真值依赖比 $d^\star$ | 估计依赖比 $\hat{d}/d^\star$ | 相对朴素 MC 净加速 $\uparrow$ |
|--------|------|------|----------|------|------|
| 复合热干 ($3.14\times 10^{-3}$) | $0.97 \pm 0.02$ | 0.07 | 31 | $1.04 \pm 0.02$ | $9\times$ |
| 复合热干 ($2.12\times 10^{-4}$) | $0.99 \pm 0.03$ | 0.11 | 212 | $1.02 \pm 0.03$ | $47\times$ |
| 复合热干 ($1.39\times 10^{-5}$) | $1.04 \pm 0.02$ | 0.08 | 1384 | $1.06 \pm 0.06$ | $1413\times$ |
| 边际高温 $\tau_3$ ($1.01\times 10^{-5}$) | $1.05 \pm 0.13$ | 0.12 | — | — | 同算力方差比 $2722\times$ |
| 边际干旱 $\tau_3$ ($1.01\times 10^{-5}$) | $1.06 \pm 0.12$ | 0.11 | — | — | 同算力方差比 $3567\times$ |

注：复合事件为 16 个随机种子均值 $\pm$ 标准误（Table 1）；边际高温/干旱为同算力预算下对比 4813 个无引导 MC 样本的 16 种子均值 $\pm$ 标准差（Table 15），在 $\tau_3$ 处无引导 MC 有 14/16 个种子零命中。

### 消融实验
下表汇总两类核心消融：一是在 PNW 复合热干事件上对比独立边际乘积奖励与联合二元高斯 CDF 奖励 $\Phi_2$（Table 18）；二是在 GMM（$\tau=10$，解析分数 + 精确 Doob 引导）上对比不同离散步数 $K$ 下本文与 PF-ODE 重要性采样方法 Manshausen et al. (2026) 的离散化偏差（Table 23）：

| 消融维度 / 配置 | 关键指标 | 说明 |
|---------|---------|------|
| 复合事件 $10^{-4}$ 边际：因子化乘积奖励 | $\hat{p}/p^\star = 1.124\pm 0.087$, CV = 0.310 | 忽略温湿强相关（$\rho\approx 0.72$），尾部高权粒子拉高方差 |
| 复合事件 $10^{-4}$ 边际：联合 $\Phi_2$ 奖励 | $\hat{p}/p^\star = 1.044\pm 0.021$, CV = 0.080 | CV 降低近 $4\times$（方差比 $14.8$），依赖比误差减半 |
| 气候边际高温 $10^{-4}$：无重采样 | CV = 0.191, 净加速 $56\times$ | 权重 Pareto 形状参数 $\hat{k}=0.57>0.5$，呈重尾特征 |
| 气候边际高温 $10^{-4}$：自适应重采样 | CV = 0.082, 净加速 $311\times$ | 重采样大幅压低方差并把净加速提升超 $5\times$ |
| GMM 离散偏差 $K=50$：Manshausen et al. (2026) | 相对偏差 $+155.7\% \pm 0.3\%$ | 显式 PF-ODE 积分器不可逆导致严重过估，且单粒子需 $3.5\times$ 评估 |
| GMM 离散偏差 $K=50$：DireSMC（本文） | 相对偏差 $-2.2\% \pm 0.7\%$ | 偏差低两个数量级；$K=500$ 时降至 $-1.0\%$（对方仍为 $+14.7\%$） |

### 关键发现
- **重采样是高维稀有事件方差骤降的最大功臣**：在气候仿真器上，关闭重采样后 9 个测试单元中有 7 个的权重尾部指数 $\hat{k}>0.5$（无有限二阶矩），开启自适应重采样后 8/9 单元的 CV 明显下降；而 MADM 再生步在低维 GMM 上稳定给出最低 CV，在高维气候模型中虽然能防止个别种子的谱系坍塌（如干旱 $10^{-4}$），但因引入 $1.1$–$1.25\times$ 墙钟时间开销，在有限算力下常不如把预算直接分配给更大粒子数 $N$。
- **联合奖励对强相关复合事件至关重要**：在 PNW 区域高温与低湿存在强相关（$\rho\approx 0.72$），其联合极端概率比边际乘积高出 3 个数量级（$d^\star=1384$）；采用非因子化的 $\Phi_2$ 奖励能在最稀有档位将 CV 从 $0.310$ 压到 $0.080$。
- **跨 6 个数量级气候归因的零改动泛化**：固定热浪阈值 $\tau_{\texttt{tas}}\ge 5.81\text{ K}$ 并扫描全球增温 $\Delta T\in[0,4]\text{ K}$ 时，事件概率从工业化前的 $\sim 10^{-6}$ 攀升至 $+4\text{ K}$ 时的近乎必然，DireSMC 无需调整算法即可平滑跟踪全部 6 个数量级，而同算力 MC 在 $\Delta T\le 1.0\text{ K}$ 时几乎完全失效。

## 亮点与洞察
- **把扩散去噪链直接视作稀有事件退火桥**：传统稀有事件采样（如多级分裂、退火重要性采样）最难的是手工构造从先验到尾部的中间分布序列，本文指出预训练扩散模型自带的时间去噪链恰好免费提供了这条桥，只需在其上叠加平滑奖励倾斜即可跑 SMC。
- **零额外网络调用的 Cameron-Martin 权重更新**：针对一步显式高斯随机积分器推导出的解析对数密度比（Lemma 1）完全复用引导步已算出的奖励梯度与采样噪声，使单遍去噪同时完成采样与无偏归一化常数累积，算力显著低于需要三遍 ODE 轨迹与雅可比迹估计的 PF-ODE 重要性采样。
- **高斯 CDF 奖励与 Tweedie 后验的闭式共轭性**：用标准正态 CDF 软化阈值指示函数，既满足 Theorem 2 所需的事件内有界下界与事件外非零梯度，又与高斯近似后验在卷积下闭合，且可无缝扩展至多变量联合 CDF $\Phi_2$。这一思路可直接迁移到任意基于扩散/流匹配的科学代理模型（分子构象稀有态、材料失效边界、自动驾驶罕见碰撞场景）的风险量化任务中。

## 局限与展望
- **目标为离散近似分布而非精确真值**：DireSMC 对离散化扩散链的端点分布 $p_0$ 无偏，但仍受限于数值积分器的 $O(1/K)$ 离散化偏差以及预训练分数网络的近似误差；在极端稀有区域，微小的分数误差会被放大。
- **MADM 再生核的两重失配假设**：作者指出 MADM 假设学习到的分数是严格保守场（低噪区 $t\to 0$ 常不成立，需启发式门控）且其接收率针对连续时间边际而非离散积分器诱导的 $\gamma_k$；未来可将分数网络蒸馏为能量模型或替换为更匹配的 MCMC 核。
- **适用范围受限于显式高斯积分器与线性/可线性化观测量**：Lemma 1 的简洁权重公式不适用于需在中间噪点二次求分数的二阶随机积分器（如 stochastic Heun），且闭式卷积奖励主要针对线性观测量（如区域平均）；对于高度非线性的极端事件指标，需要结合局部线性化或学习到的价值函数（Doob $h$-变换近似）来维持低方差。

## 相关工作与启发
- **vs Manshausen et al. (2026)（PF-ODE 重要性采样）**：后者用引导 ODE 生成极端天气样本后，再运行两遍引导与无引导 PF-ODE 并借助 Hutchinson 迹估计计算似然比权重；本文仅需单遍 SDE 去噪即可在途中累积权重并执行自适应重采样，单粒子网络评估次数仅为对方的约 $1/3.5$，且避免了显式 ODE 不可逆带来的大幅离散化偏差。
- **vs Xie et al. (2026)（扩散分子模拟中的多窗重加权）**：后者借鉴伞状采样与 MBAR，通过构造一系列收敛到目标事件的嵌套事件 $E_i$ 分别采样再拼装稀有态占据概率；本文直接沿扩散时间轴一次估计 $p_0[E]$，无需维护多组重叠窗口采样。
- **vs 通用扩散 SMC 引导方法（Wu et al., 2023; Singhal et al., 2025; He et al., 2026）**：这些工作主要面向图像/偏好对齐等条件生成场景，未解决稀有事件概率估计问题；本文将该权重框架严格化为针对尾部概率 $p_0[E]$ 的无偏估计器，并给出以 Doob $h$-变换 $\chi^2$ 散度刻画的方差上界与专用高斯 CDF 闭式平滑奖励设计。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将扩散模型去噪链、SMC 无偏归一化常数估计与高斯 CDF-Tweedie 闭式前瞻引导有机结合，切中科学扩散代理模型中稀有事件概率量化的核心痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 既有解析解可控的 7 模态 GMM（分离离散误差、分数误差与再生误差），又有真实的 CMIP6 全局气候仿真器热浪、复合热干事件与 6 个数量级气候归因扫描。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导（Theorem 1/2、Lemma 1）与工程权衡（MADM 门控、粒子数与再生步的算力折中）层次清晰，直觉与严谨性兼备。
- 价值: ⭐⭐⭐⭐⭐ 免训练、可即插即用于现有预训练科学扩散模型，在 $10^{-5}$ 级稀有事件上带来上千倍净加速，对气候归因与极端风险评估极具实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Diffusion Path Samplers via Sequential Monte Carlo](../../NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICML 2026\] Efficient Stochastic Optimisation via Sequential Monte Carlo](../../ICML2026/optimization/efficient_stochastic_optimisation_via_sequential_monte_carlo.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)

</div>

<!-- RELATED:END -->
