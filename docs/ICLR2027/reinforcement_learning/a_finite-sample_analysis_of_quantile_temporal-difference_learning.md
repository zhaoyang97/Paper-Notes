---
title: >-
  [论文解读] A Finite-Sample Analysis of Quantile Temporal-Difference Learning
description: >-
  [ICLR 2027][强化学习][分布式强化学习] 本文为生成模型下的同步表格型分位数时序差分学习（QTD）建立了全局高概率末次迭代有限样本收敛界，证明了多项式衰减步长 $t^{-a}$ 的收敛速率为 $\tilde{O}(T^{-a/2})$、调和步长可恢复 $\tilde{O}(\sqrt{m/T})$ 的 $W_\infty$ 统计速率，在分位数分辨率 $m$ 与样本量 $T$ 的主阶依赖上追平了基于模型的估计器。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "分布式强化学习"
  - "分位数时序差分学习"
  - "有限样本分析"
  - "随机逼近"
  - "末次迭代收敛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/a_finite-sample_analysis_of_quantile_temporal-difference_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/a_finite-sample_analysis_of_quantile_temporal-difference_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Finite-Sample Analysis of Quantile Temporal-Difference Learning

**会议**: ICLR 2027  
**arXiv**: [2608.27313](https://arxiv.org/abs/2608.27313)  
**OpenReview**: [https://openreview.net/forum?id=jHeJyv15lH](https://openreview.net/forum?id=jHeJyv15lH)  
**领域**: 强化学习  
**关键词**: 分布式强化学习, 分位数时序差分学习, 有限样本分析, 随机逼近, 末次迭代收敛  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/a_finite-sample_analysis_of_quantile_temporal-difference_learning/](https://papernotes.org/ICLR2027/reinforcement_learning/a_finite-sample_analysis_of_quantile_temporal-difference_learning/)  

## 一句话总结
本文为生成模型下的同步表格型分位数时序差分学习（QTD）建立了全局高概率末次迭代有限样本收敛界，证明了多项式衰减步长 $t^{-a}$ 的收敛速率为 $\tilde{O}(T^{-a/2})$、调和步长可恢复 $\tilde{O}(\sqrt{m/T})$ 的 $W_\infty$ 统计速率，在分位数分辨率 $m$ 与样本量 $T$ 的主阶依赖上追平了基于模型的估计器。

## 研究背景与动机
分布式强化学习（Distributional Reinforcement Learning, DRL）通过估计回报的完整分布而非仅估计期望回报，能够更精细地刻画环境与策略带来的随机性，已在游戏、机器人操作和自主导航等任务中展现出显著优势。在众多分布式时序差分（TD）方法中，分位数时序差分学习（Quantile Temporal-Difference Learning, QTD）利用固定的一组中点分位数 $\tau_i = (2i-1)/(2m)$ 近似回报分布，并通过分位数回归更新各分位点位置，在实践中被广泛采用。然而，与已建立极小极大最优 $1$-Wasserstein 有限样本界的非参数与类别型分布式 TD 方法相比，QTD 的有限时间理论仍处于空白：既有研究仅证明了其几乎必然的渐近收敛性（Rowland et al., 2024）与渐近正态性（Cheng et al., 2026），未能回答 QTD 在有限步数内究竟以多快速度逼近目标不动点。

为 QTD 建立全局有限样本收敛界的核心障碍在于其更新规则兼具非线性、非光滑与强耦合特性。不同于固定目标分布下的非光滑分位数回归或随机梯度下降（SGD），QTD 在每次更新当前状态的分位点时，用于构造目标分布的 Bellman 目标本身也依赖于当前全部后继状态的分位点数组，从而形成半梯度反馈回路。更棘手的是，能够给出紧致收敛速率的局部线性收缩性质仅在目标不动点 $\boldsymbol{\theta}_m$ 的一个小邻域内成立，而算法可能从自然参数范围 $[0, (1-\gamma)^{-1}]^{\mathcal{S}\times[m]}$ 中的任意位置初始化；纯局部理论无法解释迭代序列为何能从远处进入该邻域并高概率留在其中，而若在局部区域套用最坏情况有界噪声分析，又会因极端分位数处密度过小、恢复漂移偏弱而损失关于 $m$ 的紧致阶。

本文的切入角度是将全局定位与局部精细波动控制显式解耦，并抓住分位数更新中漂移与噪声的同源结构：在远离目标时，Bellman 收缩性与累积分布函数（CDF）单调性足以提供一致的向内漂移；进入邻域后，极端分位数处虽然向目标拉回的漂移较弱，但其示性函数得分的条件方差也同步缩小。**核心 idea：构建「全局进入—局部捕获」两阶段分析框架，先借助平滑最大值势函数证明任意初始化下的高概率局部进入，再在局部线性化中引入「方差-漂移匹配」机制将累积噪声方差转化为传播权重的伸缩和，从而在一般单调非增步长下得到紧致的末次迭代有限样本界。**

## 方法详解

### 整体框架
本文研究折扣马尔可夫决策过程 $\mathcal{M}=\langle\mathcal{S},\mathcal{A},\mathcal{P}_R,P,\gamma\rangle$ 下的同步表格型 QTD 策略评估。记 $m$ 个中点分位点对应的分位数投影 Bellman 不动点为 $\boldsymbol{\theta}_m$（满足 $\overline{W}_\infty(\boldsymbol{\eta}_{\boldsymbol{\theta}}, \boldsymbol{\eta}_m) \le \|\boldsymbol{\theta} - \boldsymbol{\theta}_m\|_\infty$），第 $t+1$ 步同步 QTD 为每个状态独立采样转移 $(a, r, s')$ 并更新分位点 $\theta^{(t+1)}(s,i) = \theta^{(t)}(s,i) + \alpha_t\{\tau_i - \widehat{F}_{s,\boldsymbol{\theta}^{(t)}}^{(t+1)}(\theta^{(t)}(s,i))\}$，可写成均值场与鞅差噪声分离的向量形式 $\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \alpha_t\{\boldsymbol{h}(\boldsymbol{\theta}^{(t)}) + \boldsymbol{\xi}^{(t+1)}\}$。在奖励密度满足 Lipschitz 连续性且目标分位点不落在支持集边界 $\{0,1\}$ 的正则性假设下，整个证明将时间轴划分为预热、进入与局部收缩窗口（纯分析工具，算法本身不重启），通过两阶段链路推出高概率 $\ell_\infty$ 末次迭代界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任意初始化与同步 QTD 迭代<br/>θ^(0) ∈ [0, (1-γ)^(-1)]^(S×m)"] --> B["平滑最大值势函数与全局进入<br/>Φ_β(e) 单调向内漂移 + Azuma-Hoeffding"]
    B -->|满足进入条件，高概率落入 r_out/2 球| C["局部线性化与非负收缩传播<br/>G_m = D_m - γB_m，传播矩阵 Φ_(r,k) ≥ 0"]
    C --> D["方差-漂移匹配与局部捕获<br/>公共密度因子伸缩和 + Freedman 界防逃逸"]
    D -->|分块推广与二进分块| E["一般步长与调和步长收敛界<br/>常步长 / 多项式 / 调和步长末次迭代界"]
```

### 关键设计

**1. 平滑最大值势函数与全局进入：在远离目标的非光滑区域建立一致向内漂移**

当误差向量 $\boldsymbol{e}^{(t)} = \boldsymbol{\theta}^{(t)} - \boldsymbol{\theta}_m$ 仍处于局部邻域之外（$\|\boldsymbol{e}\|_\infty \ge r_{\mathrm{out}}/2$）时，一阶泰勒展开不再准确，且达到无穷范数最大值的坐标 $(s,i)$ 可能随迭代不断切换，无法追踪单一坐标。作者观察到，只要某坐标带符号误差达到最大值 $\varsigma e_{s,i} = \|\boldsymbol{e}\|_\infty$，折扣因子 $\gamma$ 带来的 Bellman 收缩就会保证跨状态差值满足 $\varsigma(e_{s,i} - \gamma e_{s',j}) \ge (1-\gamma)\|\boldsymbol{e}\|_\infty$，进而通过奖励 CDF 的单调性产生指向目标的漂移。为此，论文构造了 $\ell_\infty$ 范数的平滑代理势函数：

$$\Phi_\beta(\boldsymbol{e}) = \beta^{-1} \log \sum_{s \in \mathcal{S},\, i \in [m]} \left( e^{\beta e_{s,i}} + e^{-\beta e_{s,i}} \right)$$

该函数满足 $\|\boldsymbol{e}\|_\infty \le \Phi_\beta(\boldsymbol{e}) \le \|\boldsymbol{e}\|_\infty + \beta^{-1}\log(2|\mathcal{S}|m)$、梯度 $\ell_1$ 范数不超过 $1$ 且 Hessian 受 $\beta\|\cdot\|_\infty^2$ 控制。将接近最大误差的坐标集合赋予主导 softmax 权重后，作者证明在 $r_{\mathrm{out}}/2$ 球外存在一致正漂移 $\langle \nabla \Phi_\beta(\boldsymbol{e}), \boldsymbol{h}(\boldsymbol{\theta}) \rangle \ge c_{\mathrm{g}} > 0$。对进入窗口 $[u, v)$ 上的停时鞅和套用 Azuma–Hoeffding 不等式，只要累积步长 $A_{u,v} = \sum_{t=u}^{v-1}\alpha_t$ 足以覆盖初始势能与二阶项 $V_{u,v} = \sum_{t=u}^{v-1}\alpha_t^2$，迭代就会以至少 $1-\delta$ 的概率在时刻 $v$ 前进入半径为 $r_{\mathrm{out}}/2$ 的局部球，且全程无需步长平方可和假设。

**2. 局部线性化与非负收缩传播：刻画耦合分位点误差的指数衰减**

一旦迭代进入半径为 $r_{\mathrm{out}}$ 的邻域，均值场 $\boldsymbol{h}$ 在 $\boldsymbol{\theta}_m$ 附近连续可微，可展开为 $\boldsymbol{h}(\boldsymbol{\theta}_m + \boldsymbol{e}) = \boldsymbol{G}_m \boldsymbol{e} + \boldsymbol{R}(\boldsymbol{e})$。其中雅可比矩阵 $\boldsymbol{G}_m = \boldsymbol{D}_m - \gamma \boldsymbol{B}_m$，对角阵 $\boldsymbol{D}_m$ 的对角元 $d_{s,i}$ 为目标分位点处的 Bellman 目标密度，非负矩阵 $\boldsymbol{B}_m$ 描述后继状态分位点扰动对当前更新的耦合影响，并满足行和平衡关系 $\boldsymbol{B}_m \mathbf{1} = \boldsymbol{D}_m \mathbf{1}$；非线性余项满足二次界 $\|\boldsymbol{R}(\boldsymbol{e})\|_\infty \le L_h \|\boldsymbol{e}\|_\infty^2$（$L_h = L(1+\gamma)^2/2$）。

当初始步长满足 $\alpha_0 C_0 \le 1$ 时，单步线性算子 $\boldsymbol{I} - \alpha_t \boldsymbol{G}_m$ 同时具备**逐元素非负性**与**无穷范数收缩性** $\|\boldsymbol{I} - \alpha_t \boldsymbol{G}_m\|_\infty \le 1 - \alpha_t \mu$，其中局部收缩率 $\mu = c_{\mathcal{M}}(1-\gamma)/(4m)$ 由 MDP 灵敏度常数 $c_{\mathcal{M}}$ 决定。由此定义的线性传播矩阵 $\boldsymbol{\Phi}_{r,k} = \prod_{j=r}^{k-1}(\boldsymbol{I} - \alpha_j \boldsymbol{G}_m)$ 保持逐元素非负且按 $\exp(-\mu \sum_{j=r}^{k-1}\alpha_j)$ 指数衰减，从而将阶段二的误差清晰拆分为「指数衰减的进入误差」「线性传播的采样噪声」与「高阶二次非线性余项」三部分。

**3. 方差-漂移匹配与局部捕获：利用公共密度因子消去最坏情况噪声损失并防止逃逸**

如何精细控制线性传播噪声 $\sum_{t=r}^{k-1}\alpha_t \boldsymbol{\Phi}_{t+1,k}\boldsymbol{\xi}^{(t+1)}$ 是本文最核心的技术突破。若直接按最坏情况将噪声方差界定为常数 $O(1)$，极端分位数（$\tau_i$ 靠近 $0$ 或 $1$）因目标密度 $d_{s,i}$ 很小、收缩慢，累积方差会严重膨胀。作者发现，对任意非负传播权重向量 $\boldsymbol{v} \ge \mathbf{0}$，单步总权重衰减量与条件噪声方差共享完全相同的密度加权因子 $\boldsymbol{v}^\top \boldsymbol{D}_m \mathbf{1}$：

$$\boldsymbol{v}^\top \mathbf{1} - \boldsymbol{v}^\top (\boldsymbol{I} - \alpha_t \boldsymbol{G}_m)\mathbf{1} = (1-\gamma)\alpha_t \boldsymbol{v}^\top \boldsymbol{D}_m \mathbf{1}, \qquad \mathbb{E}\big[(\boldsymbol{v}^\top \boldsymbol{\xi}^{(t+1)})^2 \mid \mathcal{F}_t\big] \le 2 c_{\mathcal{M}}^{-1}(\boldsymbol{v}^\top \mathbf{1})(\boldsymbol{v}^\top \boldsymbol{D}_m \mathbf{1})$$

直观而言，极端分位数处恢复漂移虽弱，但其伯努利示性函数的波动方差 $\tau_i(1-\tau_i)$ 也同阶变小。将 $\boldsymbol{v}_t^\top = \boldsymbol{e}_{(s,i)}^\top \boldsymbol{\Phi}_{t+1,k}$ 代入并利用步长非增性，整个时间区间上的累积条件方差可以直接用传播权重总质量 $u_t = \boldsymbol{v}_t^\top \mathbf{1}$ 的伸缩和 $\sum (u_t - u_{t-1}) \le 1$ 封顶为 $2\alpha_r / [c_{\mathcal{M}}(1-\gamma)]$，彻底摆脱了对最坏局部收缩率 $\mu^{-1} \propto m$ 的多余依赖。结合停时 Freedman 不等式与反证法（首次逃逸论证）：由于进入球半径 $r_{\mathrm{out}}/2$ 严格小于局部有效半径 $r_{\mathrm{out}}$，只要噪声包络 $b_T(\delta) \le \min\{r_{\mathrm{out}}/16,\, \mu/(64 L_h)\}$，二次余项就会被线性收缩吸收，任何首次逃逸假设都会导出 $\|\boldsymbol{e}^{(\sigma)}\|_\infty < r_{\mathrm{out}}$ 的矛盾，从而高概率保证迭代全程留在局部区域内并维持尖锐速率。

**4. 一般步长与调和步长的分块收敛刻画：统一覆盖三类经典调度并恢复最优统计速率**

对于一般正非增步长，定理 3.1 取 $u_T = \lfloor T/4 \rfloor$、$v_T = \lfloor T/2 \rfloor$，将前四分之一作为预热、第二四分之一作为进入窗口、后一半作为局部收缩窗口，由此直接推出常步长 $\alpha_t = \eta$（几何遗忘初值并落入 $\tilde{O}(\sqrt{\eta})$ 噪声平台）和多项式步长 $\alpha_t = c(t+1)^{-a},\, a\in(0,1)$（收敛速率 $\tilde{O}(T^{-a/2})$，包含 $a \le 1/2$ 的非平方可和情形）的显式高概率界。

对于边界情形的调和步长 $\alpha_t = c/(t+t_0)$，单次划分窗口不足以同时平衡早期漂移与末期噪声。作者转而采用二进分块（dyadic blocks，$[N, 2N), [2N, 4N), \dots$）：在每个倍增块内，单步步长不断缩小，但块内步长总和保持常数阶；只要增益满足 $c \ge C_{\mathrm{harm}} \mu^{-1}$ 且偏移 $t_0 \ge c C_0$，每个二进块都能将上一块遗留的误差按固定比例压低，同时使新注入的采样噪声按 $T^{-1/2}$ 衰减。选取 $c \asymp \mu^{-1} \propto m$ 时，最终 $W_\infty$ 误差达到 $\tilde{O}(\sqrt{m/T})$，在 $m$ 与 $T$ 的主阶依赖上与 Cheng et al. (2026) 的基于模型估计器完全一致。

## 实验关键数据

### 主实验
本文为理论主导工作，主结果一方面体现在三类经典步长调度下的高概率有限样本收敛界（及与基于模型估计器的对比），另一方面通过单状态单动作 MDP（均匀奖励 $\mathrm{Unif}[0,1]$，$\gamma=0.5$，$m=7$，200 条独立轨迹，$T=10^5$）进行了数值验证。

| 步长调度 / 方法 | 步长设定 | 末次迭代 $\ell_\infty$ / $\overline{W}_\infty$ 主阶界 | 依赖条件 / 备注 |
|---|---|---|---|
| 常步长 QTD | $\alpha_t = \eta$ | $O\!\left(e^{-\Omega(\mu \eta T)} + \sqrt{\frac{\eta \ell_T(\delta)}{c_{\mathcal{M}}(1-\gamma)}}\right)$ | 几何遗忘初值，最终稳定在 $\tilde{O}(\sqrt{\eta})$ 噪声平台 |
| 多项式衰减 QTD | $\alpha_t = c(t+1)^{-a},\, a\in(0,1)$ | $\tilde{O}\!\left(T^{-a/2}\right)$ | 无需步长平方可和（涵盖 $a \le 1/2$） |
| 调和步长 QTD（本文最优） | $\alpha_t = c/(t+t_0),\, c \asymp \mu^{-1}$ | $\tilde{O}\!\left(\sqrt{m / T}\right)$ | 需满足 $c \ge C_{\mathrm{harm}}\mu^{-1},\, t_0 \ge c C_0$，二进分块证明 |
| Model-based 估计器（Cheng et al., 2026） | $n$ 样本/状态-动作对 | $\tilde{O}\!\left(\sqrt{m / n}\right)$ | 同步 QTD 在 $m$ 与样本量主阶依赖上与之匹配 |

### 消融实验
论文在正文图 1 与附录 E（图 2）中针对不同多项式衰减指数、步长类别对比以及阶段一进入时间上界进行了细粒度数值诊断（均基于 200 条独立轨迹，$T=10^5$；阶段一进入时间检验使用 $\gamma=0.01,\, m=1,\, \alpha=3.116\times 10^{-5}$ 下的 5,000 条轨迹，基准 $\boldsymbol{\theta}_m$ 由二分法算至 CDF 残差 $3.4\times 10^{-16}$）。

| 诊断实验配置 | 理论预测 / 设定参数 | 数值观测结果 | 说明 |
|---|---|---|---|
| 多项式指数 $a=0.6$ | 均方 $\ell_\infty$ 误差斜率 $-0.6$ | $t\in[5\times 10^3, 10^5]$ 内与 $-0.6$ 参考线近乎平行 | 验证 $T^{-a/2}$ 原始误差速率 |
| 多项式指数 $a=0.75$（$\alpha_t = 4/(t+20)^{0.75}$） | 均方 $\ell_\infty$ 误差斜率 $-0.75$ | 10%–90% 分位带紧密贴合 $-0.75$ 参考线 | 图 1(a) 与图 2 核心验证 |
| 多项式指数 $a=0.9$ | 均方 $\ell_\infty$ 误差斜率 $-0.9$ | 预热后曲线与 $-0.9$ 参考线近乎平行 | 验证大指数下的更快收敛 |
| 步长对比（$0.05$ vs $4/(t+20)^{0.75}$ vs $20/(t+100)$） | 常步长平台；调和步长长时域最优 | 常步长早早进入平台，调和步长在 $T=10^5$ 时误差最低 | 印证 $T^{-1/2}$ 优于 $T^{-a/2}$ 与 $\sqrt{\eta}$ |
| 阶段一非进入概率诊断（Lemma 4.2） | $r_{\mathrm{out}}=0.123762,\, c_{\mathrm{g}}=0.007581,\, \beta=182.503$ | 5,000 条轨迹全部在 $2\times 10^5$ 步内进入：中位 22,429，90% 分位 23,577，最大 25,945 | 经验未进入概率全程低于理论条件上界，验证了界之有效性并揭示常数保守性 |

### 关键发现
- **理论斜率高度吻合**：在 $a \in \{0.6, 0.75, 0.9\}$ 三个不同衰减指数下，预热期后的经验均方无穷范数误差曲线与理论斜率 $-a$ 几乎完全平行，说明 $\tilde{O}(T^{-a/2})$ 不仅是上界，而且准确刻画了实际衰减规律。
- **三类步长权衡清晰**：常步长初期下降最快但迅速触及噪声平台；多项式步长无需对未知收缩率 $\mu$ 精调即可持续收敛；调和步长在足够长的时间范围内取得最低误差，与 $T^{-1/2}$ 速率一致。
- **阶段一上界有效但偏保守**：在单分位点进入时间实验中，5,000 条轨迹在约 2.6 万步内全部进入 $r_{\mathrm{out}}/2$ 球，经验生存函数显著低于 Lemma 4.2 的条件指数上界，反映出全局最坏漂移常数 $c_{\mathrm{g}}$ 与平滑参数 $\beta$ 在最坏情况放缩中存在一定保守性。

## 亮点与洞察
- **方差-漂移匹配机制极为精妙**：传统局部随机逼近分析往往将噪声方差与收缩率分开上界化，导致极端分位数处的弱密度 $d_{s,i} \propto 1/m$ 直接放大误差界；本文证明传播权重的一步损耗与条件方差共享同一因子 $\boldsymbol{v}^\top \boldsymbol{D}_m \mathbf{1}$，从而通过伸缩和直接消去该因子，将 $W_\infty$ 速率压到与基于模型方法同阶的 $\tilde{O}(\sqrt{m/T})$。
- **以「分析分块」替代「算法重启」实现全局到局部桥接**：借助平滑最大值势函数 $\Phi_\beta(\boldsymbol{e})$ 与移动进入窗口 $[u_T, v_T)$，分析过程既无需修改原始同步 QTD 算法，也无需步长平方可和假设，对所有 $a \in (0,1)$ 给出了统一的高概率末次迭代界。
- **分析范式具备广泛迁移价值**：这种「全局单调性 + log-sum-exp 势函数定位 → 局部非负线性化 + 方差-漂移匹配防逃逸」的证明框架，可直接启发异步 QTD、带函数逼近的分位数 TD 以及其他非光滑、带自举目标的耦合随机逼近算法的有限样本分析。

## 局限与展望
- **依赖生成模型与同步表格型设定**：当前分析假设每步可为全部状态独立采样新转移（同步采样）且状态空间有限；真实强化学习中更常见的单轨迹马尔可夫异步采样（带混合时间）以及线性/神经网络函数逼近尚未覆盖。
- **调和步长对未知问题常数敏感**：恢复 $\tilde{O}(\sqrt{m/T})$ 速率要求调和步长增益满足 $c \ge C_{\mathrm{harm}} \mu^{-1} \propto m / [c_{\mathcal{M}}(1-\gamma)]$，这依赖于未知的 MDP 密度灵敏度 $c_{\mathcal{M}}$；实践中若 $c$ 选得过小会退化速率，选得过大则放大常数与预热时间。
- **奖励分布正则性假设较强且进入界偏保守**：假设 1 与假设 2 要求奖励分布具有 Lipschitz 连续密度且目标分位点避开支持集端点 $\{0,1\}$，排除了离散奖励或点质量奖励等常见 RL 场景；此外，如数值实验图 1(c) 所示，阶段一进入时间界与实际进入时间仍有明显常数差距，未来可结合 Polyak–Ruppert 平均、自适应步长或放宽至离散奖励与异步采样的设定加以改进。

## 相关工作与启发
- **vs Rowland et al. (2024, JMLR)**：前者通过随机逼近与微分包含理论证明了表格型 QTD 的几乎必然渐近收敛，且同样不要求步长平方可和；本文将其推进到有限时间高概率末次迭代界，明确给出了常步长、多项式与调和步长的显式收敛速率与预热要求。
- **vs Cheng et al. (2026, arXiv:2607.08444 & arXiv:2608.12973)**：前两篇同期工作分别建立了基于模型分位数估计器的 $\tilde{O}(\sqrt{m/n})$ 统计界以及 QTD 的渐近正态性与在线统计推断；本文证明无模型随机逼近算法同步 QTD 在调和步长下即可达到同样的 $\tilde{O}(\sqrt{m/T})$ 主阶速率，补齐了有限样本收敛保证。
- **vs Peng et al. (2024, 2025, NeurIPS)**：前者针对非参数与类别型分布式 TD（含线性函数逼近）建立了 $1$-Wasserstein 距离下的极小极大最优有限样本界；但类别型方法更新线性光滑，无法直接套用到非光滑且强耦合的分位数回归递归，本文专门为 QTD 发展了平滑势函数与方差-漂移匹配工具。
- **vs 经典非光滑 SGD 分析（Shamir & Zhang, 2013; Harvey et al., 2019）**：固定凸目标下的非光滑 SGD 理论已有紧致末次迭代界，但 QTD 的 Bellman 目标随当前分位点数组实时演化，属于半梯度耦合递归而非固定目标 SGD，本文的全局定位与局部捕获机制有效处理了这一反馈耦合。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立同步表格型 QTD 的全局高概率末次迭代有限样本界，提出的方差-漂移匹配机制构思精巧。
- 实验充分度: ⭐⭐⭐⭐☆ 作为理论论文，数值实验清晰验证了三类步长、多组多项式指数及阶段一进入上界，若能补充多状态 MDP 或更接近实际场景的实验会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 结构严谨清晰，两阶段证明直觉与技术细节衔接流畅，常数定义与附录推导完备。
- 价值: ⭐⭐⭐⭐⭐ 填补了分位数分布式强化学习有限样本理论的关键空白，为后续异步采样与函数逼近 QTD 理论奠定了坚实基础。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Finite-Sample Analysis of Policy Evaluation for Robust Average Reward Reinforcement Learning](../../NeurIPS2025/reinforcement_learning/finite-sample_analysis_of_policy_evaluation_for_robust_average_reward_reinforcem.md)
- [\[NeurIPS 2025\] Temporal-Difference Variational Continual Learning](../../NeurIPS2025/reinforcement_learning/temporal-difference_variational_continual_learning.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[AAAI 2026\] Language Model Distillation: A Temporal Difference Imitation Learning Perspective](../../AAAI2026/reinforcement_learning/language_model_distillation_a_temporal_difference_imitation_learning_perspective.md)
- [\[ICLR 2027\] An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)

</div>

<!-- RELATED:END -->
