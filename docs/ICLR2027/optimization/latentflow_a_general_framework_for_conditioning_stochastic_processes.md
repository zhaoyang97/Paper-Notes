---
title: >-
  [论文解读] LatentFlow: A General Framework for Conditioning Stochastic Processes
description: >-
  [ICLR 2027][优化/理论][随机过程条件采样] 本文提出无需训练神经网络的通用随机过程条件采样框架 LatentFlow，通过将任意随机过程表示为标准高斯潜创新变量的确定性前向映射，把复杂条件似然拉回潜空间并用蒙特卡洛引导的逆时 SDE 采样，实现单机 CPU 秒级、误差可显式控制的条件采样与参数估计。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "随机过程条件采样"
  - "潜空间引导扩散"
  - "无训练后验推理"
  - "蒙特卡洛引导场"
  - "经验贝叶斯参数估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/latentflow_a_general_framework_for_conditioning_stochastic_processes/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/latentflow_a_general_framework_for_conditioning_stochastic_processes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LatentFlow: A General Framework for Conditioning Stochastic Processes

**会议**: ICLR 2027  
**arXiv**: [2607.12922](https://arxiv.org/abs/2607.12922)  
**OpenReview**: [https://openreview.net/forum?id=5f4catzyzC](https://openreview.net/forum?id=5f4catzyzC)  
**领域**: 优化/理论  
**关键词**: 随机过程条件采样, 潜空间引导扩散, 无训练后验推理, 蒙特卡洛引导场, 经验贝叶斯参数估计  
**网页版**: [https://papernotes.org/ICLR2027/optimization/latentflow_a_general_framework_for_conditioning_stochastic_processes/](https://papernotes.org/ICLR2027/optimization/latentflow_a_general_framework_for_conditioning_stochastic_processes/)  

## 一句话总结
本文提出无需训练神经网络的通用随机过程条件采样框架 LatentFlow，通过将任意随机过程表示为标准高斯潜创新变量的确定性前向映射，把复杂条件似然拉回潜空间并用蒙特卡洛引导的逆时 SDE 采样，实现单机 CPU 秒级、误差可显式控制的条件采样与参数估计。

## 研究背景与动机
随机过程模型的正向模拟通常非常容易，但一旦施加条件信息进行后验采样，问题就会迅速变得棘手。无论是固定端点的扩散桥、满足物理或单调性约束的函数先验，还是基于间接观测、区域极值、删失数据或稀有事件约束的动力学仿真器，其条件分布几乎都无法解析求解。传统做法不得不为每一类模型与条件量身定制专门的采样器——例如路径空间 MCMC、序贯蒙特卡洛（SMC）、变分推断或拉普拉斯近似——不仅实现复杂，而且在高维、多模态或稀有事件场景下计算代价极高或保真度不足。

近期 Moss 等人提出的 FlowGP 通过将高斯过程（GP）的条件采样改写为带似然引导项的闭式高斯微分方程，实现了无需训练网络的通用点值似然条件采样。然而，FlowGP 的推导紧绑在 GP 先验的线性高斯结构上，难以直接覆盖重尾过程（如 Student-$t$ 过程、Cauchy 卷积场）、离散场（Potts 模型）、非线性 SDE 以及时空 SPDE 等大量非高斯与机理仿真先验。这背后真正的瓶颈并不在于过程本身是否高斯，而在于现有方法习惯在原始过程空间中构造条件动力学，一旦先验丧失共轭性或可微密度，过程空间里的得分函数与桥漂移项便难以刻画。

本文的关键洞察在于剥离“先验高斯性”这一表象，抓住 FlowGP 得以成立的本质条件：只要离散化后的随机过程可以写成标准高斯潜创新变量的确定性变换，就可以彻底绕开过程空间的复杂结构。**核心 idea：将任意随机过程写成标准高斯创新向量经由已知生成器映射得到的确定性像，把原始条件似然拉回潜空间，在潜空间中用基于方差保持加噪桥和蒙特卡洛引导场的无训练逆时 SDE 采样后再前推回过程空间，并复用同一批桥样本实现引导感知的超参数估计。**

## 方法详解

### 整体框架
LatentFlow 的核心思路是将“过程空间的条件采样”转化为“标准高斯潜空间的重加权采样”。给定离散化随机过程 $f_0 \in E_m$ 及其由超参数 $\vartheta$ 决定的先验，框架首先将过程写成 $f_0 = T_\vartheta(\xi_0)$，其中 $\xi_0 \sim \mathcal{N}(0, I_{m_\xi})$ 是标准高斯潜创新变量，$T_\vartheta$ 是已知的确定性生成器（如 Cholesky 变换、数值 SDE/SPDE 求解器或逆变换采样映射）。条件信息 $\mathcal{C}$ 由似然 $L_\mathcal{C}(f_0)$ 编码，拉回潜空间后得到 $\Lambda_{\vartheta,\mathcal{C}}(\xi_0) = L_\mathcal{C}(T_\vartheta(\xi_0))$，随后在潜空间上沿逆时 SDE 积分得到后验潜样本 $\xi_0$，最后经 $T_\vartheta$ 前推即得目标条件过程样本；若需估计超参数 $\vartheta$，则在同一批蒙特卡洛桥样本上计算边际似然梯度并外循环更新 $\vartheta$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["随机过程先验 p_θ 与条件似然 L_C"] --> B["潜创新表示与似然拉回<br/>f_0 = T_θ(ξ_0), Λ = L_C ∘ T_θ"]
    B --> C["潜空间加噪桥与精确逆时 SDE<br/>定义条件势 ψ(t,u) 与引导场 g(t,u)"]
    C --> D["自归一化蒙特卡洛引导估计<br/>从 r_{0|t} 采样 S 个候选并反向传播"]
    D -->|逆时数值积分 t_1→0| E["潜后验样本 ξ_0 ~ ρ_θ(·|C)"]
    E -->|前推 T_θ(ξ_0)| F["条件过程样本 f_0 ~ π_θ(·|C)"]
    D -.->|复用桥样本与权重 w̄_s| G["引导感知参数估计<br/>更新 θ ← θ + η ∇_θ log Z_θ"]
    G -.->|外循环迭代| B
```

### 关键设计

**1. 潜创新表示与似然拉回：将任意非高斯过程统一到标准高斯潜空间**

直接在过程空间构造条件采样器会受到先验非高斯性、奇异支撑或离散状态的阻碍，因为不同过程几乎没有通用的得分表达。LatentFlow 依托一个非常温和的假设（Assumption 2.1）：离散化后的任意过程都能通过已知确定性映射 $T_\vartheta$ 由标准高斯参考分布 $r(\xi_0) = \mathcal{N}(0, I_{m_\xi})$ 生成。对于高斯过程，$T_\vartheta$ 是均值加 Cholesky 因子乘积；对于 Student-$t$ 过程，额外引入一维高斯变量经由正态 CDF 与 Gamma 逆 CDF 映射生成随机尺度；对于 SDE/SPDE，潜变量直接是初值噪声与所有时间步的布朗增量，生成器 $T_\vartheta$ 就是 Euler–Maruyama 或时空数值求解器本身。即使是 Cauchy 卷积场、最大稳定过程或 Potts 模型，也能借由逆分布变换把原生非高斯创新高斯化。

在此表示下，条件似然被拉回潜空间形成 $\Lambda_{\vartheta,\mathcal{C}}(\xi_0) = (L_\mathcal{C} \circ T_\vartheta)(\xi_0)$，潜后验密度为 $\rho_\vartheta(\xi_0 \mid \mathcal{C}) \propto \Lambda_{\vartheta,\mathcal{C}}(\xi_0) r(\xi_0)$。命题 2.2 证明：只要 $\xi_0$ 服从该潜后验，其前推像 $f_0 = T_\vartheta(\xi_0)$ 的分布就与目标条件过程 $\pi_\vartheta(\cdot \mid \mathcal{C})$ 在分布意义上完全一致。这一步把千差万别的随机过程先验全部吸收进前向映射 $T_\vartheta$，让后续采样动力学完全与具体先验家族解耦。

**2. 潜空间加噪桥与精确逆时 SDE：无需训练得分网络即可获得精确后验动力学**

传统扩散引导模型需要预先训练神经网络去拟合无条件数据得分，且在非标准过程上泛化困难。由于潜先验固定为各向同性标准高斯，LatentFlow 在潜空间上直接施加方差保持（VP）加噪桥 $\xi_t = \alpha(t)\xi_0 + \sigma(t)\varepsilon$，其解析条件分布为 $r_{0|t}(\xi_0 \mid \xi_t = u) = \mathcal{N}(\alpha(t)u, \sigma(t)^2 I_{m_\xi})$。由此可以定义平滑后的潜条件势 $\psi(t,u) = \mathbb{E}_{\varepsilon \sim r}[\Lambda_{\vartheta,\mathcal{C}}(\alpha(t)u + \sigma(t)\varepsilon)]$，它恰好满足密度比关系 $\psi(t,u) = Z_\vartheta \rho_t(u) / r(u)$。

利用 Anderson 逆时扩散定理，对应于前向 VP-SDE 边缘分布族 $\rho_t$ 的精确逆时动力学无需任何无条件得分网络，完全由潜引导场 $g(t,u) = \nabla_u \log \psi(t,u)$ 驱动：

$$\mathrm{d}\xi_t = \beta(t)\left[\frac{1}{2}\xi_t - g(t,\xi_t)\right]\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}\overline{w}_t$$

当末端时间 $t_1 \uparrow 1$ 时，$\rho_{t_1}$ 弱收敛到 $\mathcal{N}(0, I_{m_\xi})$，因此从标准高斯初始化并从 $t_1$ 逆时积分至 $0$ 即可渐近精确地采集 $\rho_0$ 的独立样本。与概率流 ODE 相比，作者指出在实践中逆时 SDE 往往表现更佳；整个过程零训练、无需预训练权重，彻底避免了神经得分近似误差。

**3. 自归一化蒙特卡洛引导估计：通过自动微分实现可系统缩减的数值引导**

在一般非线性生成器与非共轭似然下，条件势 $\psi(t,u)$ 与引导场 $g(t,u)$ 均无闭式解。LatentFlow 在每个逆时步 $(t,u)$ 处从标准高斯抽取 $S$ 个噪声样本生成桥候选点 $\xi_{0|t}^{(s)} = \alpha(t)u + \sigma(t)\varepsilon^{(s)}$，利用 $\Lambda_{\vartheta,\mathcal{C}}$ 的点值评估和自动微分（通过链式法则对生成器 $T_\vartheta$ 反向传播）构造自归一化重要性加权估计器：

$$\widehat{g}_S(t,u) = \alpha(t)\sum_{s=1}^S \bar{w}_s \nabla_\xi \log \Lambda_{\vartheta,\mathcal{C}}(\xi_{0|t}^{(s)}), \qquad \bar{w}_s = \frac{\Lambda_{\vartheta,\mathcal{C}}(\xi_{0|t}^{(s)})}{\sum_{\ell=1}^S \Lambda_{\vartheta,\mathcal{C}}(\xi_{0|t}^{(\ell)})}$$

这一估计器直接利用已知前向映射 $T_\vartheta$ 的雅可比转置将过程空间的似然梯度传回潜空间；对于硬约束、离散场（如 Potts）或不可微仿真器，则采用平滑松弛、可微代理或无导数引导替代。更重要的是，全流程的近似误差被清晰地分解为三项：有限末端加噪时间、蒙特卡洛引导估计误差以及 SDE 时间离散误差。在统一耦合下，若蒙特卡洛引导场具 $\mathcal{O}(S^{-1/2})$ 一致性且 SDE 求解器具有强阶 $q_{\mathrm{sde}}$，潜网格误差满足 $\mathcal{O}_{\mathbb{P}}(S^{-1/2} + h^{q_{\mathrm{sde}}})$；当 $T_\vartheta$ 满足 Lipschitz 连续性时，该收敛率直接传递到过程空间。

**4. 引导感知参数估计：复用桥样本的经验贝叶斯外循环优化**

当过程超参数 $\vartheta$（如核长度尺度或动力学反应速率）未知时，摊销神经采样器通常需要重新训练或预先在参数空间上大范围覆盖。在 LatentFlow 中，$\vartheta$ 直接通过拉回似然 $\Lambda_{\vartheta,\mathcal{C}}$ 显式进入模型，而归一化常数 $Z_\vartheta$ 天然对应条件信息 $\mathcal{C}$ 下的边际似然（证据）。最大化 $\mathcal{J}(\vartheta) = \log Z_\vartheta$ 不仅鼓励样本满足条件，还在动力学意义上等价于最小化将先验推向后验的相对熵（引导能量）。

作者证明，证据梯度 $\nabla_\vartheta \log Z_\vartheta$ 既可在终端后验下求期望，也可在任意中间加噪时刻 $t$ 的边缘分布 $\rho_{\vartheta,t}$ 下表示为 $\mathbb{E}[\nabla_\vartheta \log \psi_\vartheta(t,u)]$。因此无需额外模拟，只需直接复用逆时采样中已经算好的桥候选点与自归一化权重 $\bar{w}_r$，把对 $\xi$ 的微分换成对 $\vartheta$ 的微分，即可得到参数梯度估计 $\widehat{a}_{\vartheta,S}(t,u) = \sum_{r=1}^S \bar{w}_r \nabla_\vartheta \log \Lambda_{\vartheta,\mathcal{C}}(\xi_{0|t}^{(r)})$，再在 $M$ 个粒子和若干时刻 $t_j$ 上平均并执行梯度上升外循环，同步完成条件采样与超参数校准。

### 损失函数 / 训练策略
LatentFlow 的条件采样本身完全**无训练（training-free）**，不涉及任何神经网络拟合或得分匹配损失。仅在需要估计过程超参数 $\vartheta$ 时，才使用基于经验贝叶斯边际对数似然 $\mathcal{J}(\vartheta) = \log Z_\vartheta$ 的梯度上升外循环：固定 $\vartheta_k$ 运行 LatentFlow 收集 $M$ 个粒子在 $J$ 个中间时刻 $t_j$ 上的蒙特卡洛桥估计，按 $\vartheta_{k+1} = \vartheta_k + \eta_k \frac{1}{MJ}\sum_{i=1}^M \sum_{j=1}^J \widehat{a}_{\vartheta,S}(t_j, u_j^{(i)})$ 更新参数。

## 实验关键数据

### 主实验
论文正文在 13th Gen Intel i9-13900K 单机 CPU 上横跨空间过程、时序 SDE/扩散桥以及高维时空 SPDE 三大类随机过程验证了 LatentFlow 的通用性与实时采样效率（此外作者提及在三个标准采样基准上获得了与 NUTS 相当或更优的 $\mathrm{MMD}^2$ 分数，完整基准表位于补充附录中，当前缓存版本仅包含正文与 Appendix A）。下表汇总正文各实验场景的潜空间维度、条件设定与实测单样本耗时：

| 实验类别 | 随机过程模型 | 潜空间维度 / 设置 | 条件信息类型 | 单样本 CPU 耗时 |
|---|---|---|---|---|
| 空间过程 | GP (Matérn-3/2)、Student-$t$ ($\nu=4$)、Cauchy 卷积场、Potts ($q=3$) | 二维空间网格 | 30 个点观测 / 8 区极值 / 20 区均值 / 60 个删失观测 ($+/-$) | 3–4 s |
| 扩散桥 | Ornstein–Uhlenbeck、二维细胞分化、FitzHugh–Nagumo | 时间离散路径噪声 | 窄宽度有限方差似然近似固定终点（含 100,000 次无条件模拟 0 命中的稀有跃迁） | 实时（秒级） |
| 时序轨迹 | Lotka–Volterra 捕食-被捕食、随机 SIR 传染病 | SDE 路径布朗增量 | 离散轨迹观测 / 稀有事件（猎物爆发、快涨快退疫情） | < 1 s |
| 时序轨迹 | Heston 随机波动率模型 | SDE 路径布朗增量 | 轨迹观测 / 压力事件（市场崩盘叠加波动率飙升） | ~3 s |
| 时空 SPDE | 对流-扩散羽流模型（Advection–Diffusion） | 160 维潜空间 | 触发下游检测器区域 | 1 s |
| 时空 SPDE | 随机 FitzHugh–Nagumo 兴奋介质 | 40K 维潜空间 | 顺序起搏点激发（左下后右上） | 5 s |
| 时空 SPDE | 随机 Allen–Cahn 相场模型 | 122K 维潜空间 | 终态指定相界（左负右正） | 2 s |

### 参数估计与对比分析
论文正文未提供传统组件剔除式消融表，而是通过 Section 6.4 的引导感知参数估计实验与扩散桥参考对比（解析解 / 拒绝采样 / NUTS 基准定性总结）验证框架的精度与外循环适应能力：

| 实验任务 | 模型与条件设置 | 初始误设 / 基线对比 | LatentFlow 结果 |
|---|---|---|---|
| 空间参数估计 | Cauchy 卷积场，仅观测 $K=32$ 个不规则区域内的最大值 | 误设长度尺度 $\ell = 0.7$（后验样本失真） | 外循环收敛至真实值 $\ell = 0.1$，后验样本显著更贴合区域极值约束 |
| 动力学参数估计 | 随机 Lotka–Volterra 过程，早期窗口稠密观测 | 四个反应速率均误设 | 联合优化四个速率，可辨识速率稳定收敛至真实值，预测轨迹恢复真实动力学 |
| 扩散桥验证 | OU 过程、细胞分化、FitzHugh–Nagumo 稀有跃迁 | 解析 OU 桥、拒绝采样参考、神经引导桥（Yang et al., 2025b） | 精确复现解析 OU 桥与拒绝采样分布；在 $10^5$ 次前向采样无一命中的极稀有跃迁上与已有方法定性一致 |
| 标准采样基准 | 三个标准采样基准（具体细节见补充附录） | NUTS（No-U-Turn Sampler） | 全部三个基准上 $\mathrm{MMD}^2$ 与 NUTS 相当或更优，且生成独立样本不易陷入模态坍缩 |

### 关键发现
- **高维扩展性与极快推理速度**：即便面对 40K 维的 FitzHugh–Nagumo 时空 SPDE 和 122K 维的 Allen–Cahn 相场，LatentFlow 在单颗桌面 CPU（i9-13900K）上仍分别只需 5 秒和 2 秒即可生成独立条件样本，说明在标准高斯潜空间执行蒙特卡洛引导避免了对高维协方差求逆或长链 MCMC 预热的依赖。
- **极稀有事件与非共轭条件的强适应性**：在 100,000 次无条件前向模拟都无法产生一个有效样本的 FitzHugh–Nagumo 亚稳态跃迁任务，以及区域最大值、删失观测、市场崩盘叠加波动率飙升等高度非线性全局约束下，LatentFlow 均能保持先验特有形态（如重尾跳跃、波动率聚集、行波传播）的同时满足条件约束。
- **同源样本复用支撑参数自校准**：引导感知参数估计无需重新训练或额外采样，利用同一批蒙特卡洛桥候选即可有效辨识非高斯空间场的长度尺度（$\ell: 0.7 \to 0.1$）及动力学系统的可辨识速率参数。

## 亮点与洞察
- **把先验复杂度全部“推回”生成器 $T_\vartheta$**：论文最巧妙的视角转换是意识到 FlowGP 的核心并非高斯过程本身，而是“标准高斯潜创新 + 确定性映射”。这一抽象把空间核矩阵分解、逆 CDF 变换、SDE/SPDE 数值求解器乃至预训练神经生成器全部纳入同一数学接口，只需写一遍逆时 SDE 采样器即可通吃几乎所有可模拟的随机过程。
- **一石二鸟的桥样本复用机制**：在中间加噪时刻 $t$，用于估计潜状态引导场 $g(t,u)$ 的自归一化权重 $\bar{w}_s$ 与桥候选点，只需把自动微分的求导对象从 $\xi$ 切换为 $\vartheta$，就能无痛得到边际似然梯度 $\nabla_\vartheta \log Z_\vartheta$。这使经验贝叶斯参数估计与条件采样共享同一套计算图，避免了双层嵌套采样开销。
- **可直接迁移到科学计算与黑盒仿真反问题**：任何能够写成“随机种子/白噪声 $\to$ 可微数值仿真器 $\to$ 观测量”的科学计算模型（如天气数据同化、分子动力学过渡态采样、金融压力测试），都可以直接套用 LatentFlow 的潜空间引导框架，将传统耗时数小时的轨迹空间 MCMC 替换为秒级独立采样。

## 局限与展望
- **依赖可微与几何良好的潜创新表示**：作者明确指出，LatentFlow 要求离散化先验具备易于处理的潜创新表示，且采样性能受潜空间维度、光滑度与参数化几何影响；当面对不连续仿真器、离散过程（如精确 Potts 场）、硬约束或极尖锐似然时，基于梯度的引导会失效或方差剧增，必须依赖平滑松弛、可微代理、无导数引导或大幅增加蒙特卡洛预算 $S$。
- **定量评测与消融细节在正文偏薄**：正文实验以跨领域定性可视化与单样本运行时间为主，缺乏不同 $S$（蒙特卡洛样本数）、时间步长 $h$、加噪调度 $\beta(t)$ 与 SDE vs. ODE 的系统定量消融，且与 NUTS、SMC、神经扩散桥的定量对比表被放在了未包含在当前缓存中的补充附录里，限制了从正文直接判断其在极多模态或极窄似然下的数值误差界。
- **改进方向**：结合重要性重采样（如 SMC/Feynman–Kac 校正器）缓解稀有事件下自归一化权重退化问题；引入自适应步长与方差缩减技术（如对偶变量、控制变量）以在极低预算 $S$ 下稳定高维 SPDE 的引导梯度；针对不可微或离散仿真器探索更低方差的零阶引导估计。

## 相关工作与启发
- **vs FlowGP (Moss et al., 2026)**：FlowGP 首次将无训练引导微分方程用于高斯过程在任意似然下的条件采样，但受限于线性高斯先验；LatentFlow 揭示了“潜创新表示”才是本质机制，将 FlowGP 作为线性映射特例包含其中，并推广到重尾场、离散场、非线性 SDE 与高维 SPDE，同时新增了引导感知的超参数估计。
- **vs 潜空间生成模型反问题采样（如 Holden et al., 2022; Patel et al., 2022; Achituve et al., 2025; Xia et al., 2026）**：这些工作同样通过重加权输入噪声分布来条件化生成器，但主要局限于已训练好的神经网络生成器，且后端多采用 Langevin、HMC、pCN 或 SMC 等较昂贵的采样器；LatentFlow 不仅把生成器拓展到广义随机过程与机理数值求解器，还改用无训练的潜空间引导逆时扩散，显著提升了独立采样速度。
- **vs 神经扩散桥与函数空间扩散模型（如 Baker et al., 2024; Heng et al., 2025; Yang et al., 2025b; Yao et al., 2025）**：后者通常需要针对特定先验或观测分布预先训练得分网络或桥漂移网络，一旦先验超参数 $\vartheta$ 或条件形式变化就需重训；LatentFlow 完全零训练，直接对已知物理/统计生成器求导，具备即插即用与在线调参的显著优势，但在前向仿真器本身极慢或不可微时，摊销神经代理仍有速度优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 FlowGP 抽象为“潜创新映射 + 潜空间无训练引导逆时 SDE + 桥样本复用参数估计”，概念极简却统一了几乎所有可模拟随机过程的通用条件采样。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨空间非高斯场、扩散桥、非线性 SDE、122K 维时空 SPDE 与参数估计，广度惊人，但正文定量对比表与超参消融相对偏少。
- 写作质量: ⭐⭐⭐⭐⭐ 数学脉络清晰克制，从 Assumption 2.1 到逆时 SDE、误差分解与经验贝叶斯梯度层层递进，Appendix A 的十余类过程映射表极具参考价值。
- 价值: ⭐⭐⭐⭐⭐ 无需训练即可在桌面 CPU 上秒级求解高维非线性与稀有事件条件采样，对贝叶斯推断、数据同化与科学计算具有极高的实用与方法论价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] A General Framework for Dynamic Consistent Submodular Maximization](../../ICML2026/optimization/a_general_framework_for_dynamic_consistent_submodular_maximization.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)

</div>

<!-- RELATED:END -->
