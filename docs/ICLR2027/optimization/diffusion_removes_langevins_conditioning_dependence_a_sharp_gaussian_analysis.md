---
title: >-
  [论文解读] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis
description: >-
  [ICLR 2027][优化/理论][扩散模型] 本文在高斯目标分布下建立了扩散采样器、无调整 Langevin 算法（ULA）和欠阻尼 Langevin 动力学（ULD）在最优超参数下的紧致 2-Wasserstein 非渐近界与精确一阶渐近等价，严格证明扩散模型的时变分数轨迹彻底消除了 Langevin 采样的 $\sqrt{\kappa}$ 速率惩罚与 $\Theta(\kappa \log \kappa)$ 预热期，同时证明在分数学习阶段加噪与不加噪的梯度下降隐式偏差本质一致，从而将加噪的收益精准定位到采样阶段。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "扩散模型"
  - "Langevin 动力学"
  - "条件数"
  - "2-Wasserstein 收敛率"
  - "隐式偏差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis

**会议**: ICLR 2027  
**arXiv**: [2610.12052](https://arxiv.org/abs/2610.12052)  
**OpenReview**: [https://openreview.net/forum?id=RXeO3Tz7GR](https://openreview.net/forum?id=RXeO3Tz7GR)  
**代码**: [https://github.com/aperbost/diffusion-vs-Langevin](https://github.com/aperbost/diffusion-vs-Langevin)  
**领域**: 优化/理论  
**关键词**: 扩散模型, Langevin 动力学, 条件数, 2-Wasserstein 收敛率, 隐式偏差  
**网页版**: [https://papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/](https://papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/)  

## 一句话总结
本文在高斯目标分布下建立了扩散采样器、无调整 Langevin 算法（ULA）和欠阻尼 Langevin 动力学（ULD）在最优超参数下的紧致 2-Wasserstein 非渐近界与精确一阶渐近等价，严格证明扩散模型的时变分数轨迹彻底消除了 Langevin 采样的 $\sqrt{\kappa}$ 速率惩罚与 $\Theta(\kappa \log \kappa)$ 预热期，同时证明在分数学习阶段加噪与不加噪的梯度下降隐式偏差本质一致，从而将加噪的收益精准定位到采样阶段。

## 研究背景与动机
扩散模型在自然图像、音频与分子生成等任务中取得了压倒性成功，其基本范式是先估计目标分布在不同加噪水平下的分数函数（score），再通过反向迭代去噪生成样本。然而，基于分数迭代采样的思想远早于现代扩散模型，以无调整 Langevin 算法（ULA）和引入动量/速度变量的欠阻尼 Langevin 动力学（ULD）为代表的经典方法长期被用于高维采样。一个根本的理论问题始终悬而未决：相比经典 Langevin 采样器，扩散模型引入的前向加噪与时变分数机制究竟在哪个环节发挥了决定性作用——是改善了采样动力学，还是帮助了训练阶段的分数估计？

现有理论分析在这一问题上存在两处明显瓶颈。一方面，在一般的对数凹（log-concave）分布假设下，Euler-Maruyama 离散化产生的步长偏差使 ULA 与 ULD 的条件数依赖界普遍偏松（例如 ULD 的复杂度界常出现 $\kappa^{3/2}$），很难据此给出扩散模型与 Langevin 方法之间的严格速率分离；另一方面，已有的高斯扩散误差分析要么仅停留在数值层面而未解析优化超参数与条件数依赖（Pierret & Galerne, 2025），要么仅在小步长渐近意义下成立（Hurault et al., 2025; 2026），未能完整刻画步长、时间视界与早停阈值之间的非渐近耦合关系，也缺乏对学习阶段加噪效应的对照分析。

本文选择中心高斯分布 $\mathbb{P}=\mathcal{N}(0,\Sigma)$ 作为精确可解的分析实验室，分别在采样阶段（假设已知精确分数）与学习阶段（有限样本线性分数匹配）展开对照。**核心 idea：利用高斯分布协方差在共同特征基下的对角化闭式解，推导出 ULA、ULD 与几何时间网格扩散采样器的最优超参数与渐近精确 2-Wasserstein 误差，证明加噪仅通过构造条件数渐近趋于 1 的时变分数轨迹在采样阶段消除 $\kappa$ 依赖，而在分数学习阶段加噪目标仅等价于各向同性岭正则，与早停梯度下降的隐式偏差基本一致。**

## 方法详解

### 整体框架
本文的分析框架围绕中心高斯目标 $\mathbb{P}=\mathcal{N}(0,\Sigma)$ 展开，将扩散模型相对于 Langevin 采样器的优势拆解为“采样阶段”和“学习阶段”两条主线。在采样阶段，所有三种离散化方案（ULA、ULD、反向扩散 SDE）均被统一纳入同一线性高斯递推框架，借助目标协方差 $\Sigma$ 的正交特征基将 $d$ 维采样误差解耦为 $d$ 条独立标量方差递推，进而直接写出第 $N$ 步协方差特征值的闭式解、2-Wasserstein 误差分解界、最优超参数配置以及 $N \to \infty$ 时的精确渐近等价。在学习阶段，论文在过参数化有限样本（$m<d$）下对比无噪分数匹配损失 $L$ 与加噪去噪分数匹配损失 $L_\sigma$ 上从零初始化的梯度下降轨线，以闭式逆矩阵刻画两者的隐式与显式正则化差异。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["中心高斯目标 N(0, Σ)<br/>条件数 κ = λ_max / λ_min"] --> B["统一特征基解耦与闭式特征值"]
    B -->|时齐目标分数 s(x)=-Σ⁻¹x| C["Langevin 采样误差分解<br/>与预热/速率双重 κ 惩罚"]
    B -->|时变加噪分数 s_t(x)=-(Σ+tI)⁻¹x| D["扩散采样三项误差权衡<br/>与几何网格无 κ 速率"]
    A --> E["学习阶段对比<br/>无噪 GD 隐式偏差 vs 加噪岭正则"]
    C --> F["匹配一阶渐近与 ε-复杂度分离"]
    D --> F
    E --> G["结论：加噪收益仅源于采样阶段"]
```

### 关键设计

**1. 统一特征基解耦与闭式特征值：将三种高维采样器化归为独立标量递推**

在一般非高斯目标上，离散化偏差与混合时间难以同时得到紧致估计，导致不同采样器之间的条件数依赖无法精确对比。本文首先证明一个通用引理（Lemma A.1）：只要初始协方差与每步更新矩阵都在 $\Sigma=P\Lambda P^\top$ 的正交特征基下对角（记作类 $\mathcal{A}(\Sigma)$），那么整个位置-速度联合迭代过程 $(X_k, V_k)$ 的边缘分布始终是中心高斯分布，且各特征方向上的标量坐标对 $(x_k^{(i)}, v_k^{(i)})$ 相互独立。

ULA、ULD 与扩散采样器（初始化在 $\mathcal{N}(0, T I)$）全部满足这一条件。由此，第 $N$ 步采样分布 $\mathbb{P}_N$ 的协方差特征值 $\lambda_i^{(N)}$ 就是标量变量的方差，且 2-Wasserstein 距离通过 Gelbrich 公式直接化简为特征值平方根的欧氏距离：

$$W_2(\mathbb{P}_N, \mathbb{P}) = \left(\sum_{i=1}^{d} \left(\sqrt{\lambda_i^{(N)}} - \sqrt{\lambda_i}\right)^2\right)^{1/2}$$

这一化归使作者无需依赖粗糙的功能不等式（如 log-Sobolev 或 Poincaré 不等式），能够直接对每个特征方向写出 $\lambda_i^{(N)}$ 的精确解析表达式，从而同时得到非渐近上界与匹配的一阶渐近等价。

**2. Langevin 采样误差分解与预热/速率双重 $\kappa$ 惩罚：揭示时齐分数在各向异性几何下的根本瓶颈**

ULA 与 ULD 始终沿用目标分布的固定分数 $s(x)=-\Sigma^{-1}x$，在每一步都面对条件数 $\kappa=\lambda_{\max}/\lambda_{\min}$ 的固定几何。论文利用三角不等式将采样误差拆成两项：链未收敛到离散平稳分布 $\mathbb{P}_\infty$ 的早停误差 $W_2(\mathbb{P}_N, \mathbb{P}_\infty)$，以及 Euler-Maruyama 离散化导致的平稳分布偏差 $W_2(\mathbb{P}_\infty, \mathbb{P})$。在稳定步长范围内，早停误差按 $\exp(-c\eta N/\lambda_{\max})$ 指数衰减，而离散化偏差随有效步长线性增长，形如 $\sqrt{\mathrm{Tr}(\Sigma^{-1})}\,\eta$。

对两项误差做凸优化平衡后，ULA 的最优步长为 $\eta = \frac{1}{2}\lambda_{\max}\frac{\log N}{N}$，ULD 在大摩擦区（$\gamma=\sqrt{8/\lambda_{\min}}$）的有效步长 $\phi=\eta/\gamma$ 恰好等于 ULA 步长（小摩擦区得到完全相同的速率，表明 Euler-Maruyama 离散下的 ULD 并未获得预期的条件数加速）。关键在于，稳定性要求 $\eta \le \lambda_{\min}$（ULA）或 $\eta\gamma \le 1$（ULD），这迫使迭代预算必须先跨过 $N_\star = \Theta(\kappa \log \kappa)$ 的预热期（burn-in），最优步长才合法；而在跨过预热期后，由于最陡方向限制步长、最平坦方向拖慢混合，误差速率仍带有 $\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N} = \Theta(\sqrt{d\kappa\lambda_{\max}}\log N / N)$ 的 $\sqrt{\kappa}$ 惩罚。

**3. 扩散采样三项误差权衡与几何网格无 $\kappa$ 速率：用时变各向同性化消除条件数依赖**

本文采用前向纯布朗加噪 $\mathrm{d}X_t=\mathrm{d}W_t$ 与反向 SDE $\mathrm{d}Y_t = s_{T-t}(Y_t)\mathrm{d}t + \mathrm{d}W_t$（在 $[\delta, T]$ 上运行）。这一约定的关键好处是每步收缩因子 $(1 - \eta_{k+1}/(\lambda+\tau_k))^2 = (\frac{\lambda+\tau_{k+1}}{\lambda+\tau_k})^2$ 发生望远镜相消，使扩散采样器的第 $N$ 步方差特征值具有极为简洁的闭式解：

$$\lambda_i^{(N)} = \left(\frac{\lambda_i+\delta}{\lambda_i+T}\right)^2 T + (\lambda_i+\delta)^2 \sum_{j=1}^{N} \frac{\eta_j}{(\lambda_i+\tau_j)^2}$$

几何上，时刻 $t$ 的加噪分数 $s_t(x)=-(\Sigma+tI)^{-1}x$ 的条件数 $\kappa_t=(t+\lambda_{\max})/(t+\lambda_{\min})$ 在大 $t$ 时趋近于 1，仅在 $t\to 0$ 时才逐步恢复目标分布的各向异性。配合几何时间网格 $\tau_k = T(\delta/T)^{k/N}$（远处粗步、近处细步），作者将总误差分解为三项：用 $\mathcal{N}(0, TI)$ 近似真实边缘 $\mathcal{N}(0, \Sigma+TI)$ 的初始化误差（$O(T^{-2})$）、数值积分 $\int_\delta^T (\lambda+\tau)^{-2}\mathrm{d}\tau$ 的离散化求积误差（$O(\frac{\sqrt{\mathrm{Tr}\Sigma}}{N}\log(T/\delta))$），以及在 $\delta$ 处截断的早停误差（$O(\sqrt{d\delta})$）。

取 $T \propto \sqrt{N}$、$\delta \propto N^{-2}$ 使初始化与早停误差压到 $O(1/N)$，离散化项主导并给出对所有 $N\ge 1$ 成立、完全不含 $\kappa$ 和 $\lambda_{\min}$ 的上界与渐近精确解 $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$。而且，无论采用谱自适应超参数（Theorem 3）还是仅依赖 $\lambda_{\max}$ 的谱无关超参数（Proposition 4），只要满足 $T\propto\sqrt{N}$ 且 $\delta\propto N^{-2}$，一阶渐近等价完全相同，说明该无条件数速率对调度常数高度鲁棒。

**4. 学习阶段对比：证明无噪梯度下降隐式偏差与加噪岭正则本质等价**

为检验前向加噪是否在分数学习阶段同样带来独特收益，论文在 $m$ 个独立样本构成经验协方差 $\hat{\Sigma}$ 的设定下，使用线性分数模型 $s_A(x)=-Ax$，对比从 $A_0=0$ 出发的梯度下降分别优化原始分数匹配损失 $L(A)$ 与噪声水平 $\sigma$ 的去噪分数匹配损失 $L_\sigma(A)$。直接计算表明 $L_\sigma(A) = L(A) + \frac{\sigma^2}{2}\|A\|_F^2$，即加噪精确等价于对参数矩阵加 Frobenius 范数岭正则。

在过参数化情形（$m<d$，$\hat{\Sigma}$ 奇异）下，Theorem 7 给出第 $K$ 步迭代逆矩阵的闭式展开：无噪梯度下降得到 $A_K^{-1} = \hat{\Sigma} + \frac{1}{K\alpha}\Pi_{\mathrm{Ker}\hat{\Sigma}} + O(\rho_1^K)$，而加噪梯度下降得到 $(A_K^\sigma)^{-1} = \hat{\Sigma} + \sigma^2 I + O(\rho_2^K)$。两者在数据张成的子空间上都以指数速度恢复 $\hat{\Sigma}$，仅在正则化方式上略有差异——无噪梯度下降的隐式偏差只正则化数据未覆盖的零空间 $\mathrm{Ker}\hat{\Sigma}$，而加噪对所有方向施加均匀的 $\sigma^2 I$ 偏移。在需要还原真实协方差特征值的小正则区（$\sigma^2, (K\alpha)^{-1} \ll \hat{\lambda}_{\min}^+$），两者几乎没有差别，从而表明在高斯设定下加噪的优势并非来自学习阶段，而是专属于采样阶段。

## 实验关键数据

本文属于纯理论分析论文，数值实验通过附录中推导的协方差特征值闭式公式直接精确计算 $W_2(\mathbb{P}_N, \mathbb{P})$（无随机模拟噪声），重点验证理论界、渐近等价常数与 $\varepsilon$-复杂度标度律的紧致性。

### 主实验

下表汇总三种采样器在中心高斯目标 $\mathcal{N}(0,\Sigma)$ 下的核心理论结果（对应原文 Table 1、Theorem 1、Theorem 3 与 Corollary 5），其中 $\kappa = \lambda_{\max}/\lambda_{\min}$。

| 算法 | 非渐近上界主项 | 精确一阶渐近等价 ($N \to \infty$) | $\varepsilon$-复杂度 ($\tilde{O}$) | 预热期要求 $N_\star$ |
|------|----------------|----------------------------------|------------------------------------|----------------------|
| ULA | $\frac{1}{4}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\frac{1}{8}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\tilde{O}\!\left(\kappa + \frac{\sqrt{d\kappa\lambda_{\max}}}{\varepsilon}\right)$ | $\Theta(\kappa\log\kappa)$ |
| ULD (EM) | $\frac{3}{7}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\frac{1}{4}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\tilde{O}\!\left(\kappa + \frac{\sqrt{d\kappa\lambda_{\max}}}{\varepsilon}\right)$ | $\Theta(\kappa\log\kappa)$ |
| Diffusion (Theorem 3) | $\frac{5}{8}a_N\rho^{1/N}\sqrt{\mathrm{Tr}\Sigma}\frac{\log(\rho^{2/5}N)}{N}$ | $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$ | $\tilde{O}\!\left(\frac{\sqrt{d\lambda_{\max}}}{\varepsilon}\right)$ | 无 ($N \ge 1$) |

### 消融实验

论文在 $d=1000$ 维度下对比了四类不同特征值谱族（$\lambda_{\max}=1$，$\kappa \in \{10, 10^2, \dots, 10^8\}$）以及谱自适应与谱无关扩散调度，以验证有效条件数 $\kappa_{\mathrm{eff}} := \lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})/\mathrm{Tr}\Sigma}$ 与理论常数比值的普适性（对应原文 Figure 1 与 Figure 2）。

| 实验配置 / 谱族设置 | 观测行为与数值精度 | 说明 |
|---------------------|--------------------|------|
| 对数均匀谱 ($\lambda_i=\kappa^{-(i-1)/(d-1)}$，$d=1000$，$\kappa=10^6$) | 扩散自 $N\approx 10^2$ 起即贴合渐近线；ULA/ULD 在 $N<N_\star$ 停滞于初始误差 $\sqrt{\mathrm{Tr}\Sigma}$ | 验证 Langevin 在预热期受限于最大允许步长 $\eta=\lambda_{\min}$，仅在 $N \gtrsim \kappa\log\kappa$ 后进入 $\log N/N$ 区间 |
| 四种谱族（对数均匀 / 幂律 / 两块 $1/2$ / 两块 $1/d$）于 $N=10^{12}$ | 误差比 $W_2^{\mathrm{Langevin}}/W_2^{\mathrm{diffusion}}$ 全部坍缩到 $\frac{1}{5}\kappa_{\mathrm{eff}}$ (ULA) 与 $\frac{2}{5}\kappa_{\mathrm{eff}}$ (ULD)，偏差均在 3.4% 以内 | 无任何拟合常数；3.4% 偏差与有限 $N$ 修正阶 $1/\log N \approx 3.6\%$ 一致 |
| 目标精度 $\varepsilon = 10^{-3}\sqrt{\mathrm{Tr}\Sigma}$ 下的 $\varepsilon$-复杂度曲线 | 扩散所需步数 $N_\varepsilon$ 完全不随 $\kappa$ 变化；Corollary 5 充分预算与观测值相差在 3 倍以内 | Langevin 先按 $\sqrt{\kappa}$ 增长，当 $\varepsilon \gtrsim \lambda_{\min}\sqrt{\mathrm{Tr}(\Sigma^{-1})}$ 后转为线性 $\kappa$ 预热主导 |
| 扩散谱自适应调度 (Theorem 3) vs 谱无关调度 (Proposition 4, $T=\sqrt{N}, \delta=1/N^2$) | 有限 $N$ 界相差因子 $\sqrt{\rho} \in [1, \sqrt{d}]$，但大 $N$ 渐近等价完全一致 | 证明谱无关调度只需知道 $\lambda_{\max}$ 即可达到相同渐近常数 $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$ |

### 关键发现
- **双重条件数惩罚与双段标度律**：病态条件数对 ULA/ULD 的打击是双重的——既带来速率上的 $\sqrt{\kappa}$ 放大，又强制要求 $\Theta(\kappa\log\kappa)$ 的预热步数。在固定相对精度 $\varepsilon$ 下，随着 $\kappa$ 增大，Langevin 所需步数会从 $\sqrt{\kappa}$ 标度进一步恶化为线性 $\kappa$ 标度，而扩散采样器的步数始终保持常数。
- **Euler-Maruyama 离散化下 ULD 无条件数加速**：无论在大摩擦区还是小摩擦区，采用 Euler-Maruyama 离散的 ULD 在高斯目标上的精确渐近速率都与 ULA 同阶（甚至常数略大，为 $\frac{1}{4}$ 对比 ULA 的 $\frac{1}{8}$），打破了“仅引入动量即可改善条件数依赖”的直觉。
- **扩散上界的渐近精确性**：Theorem 3 给出的非渐近上界与真实误差的比值在 $N\to\infty$ 时严格趋近于 1，且该渐近行为对 $T=A\sqrt{N}$、$\delta=B/N^2$ 中的常数 $A, B$ 完全不敏感。

## 亮点与洞察
- **望远镜相消的前向加噪选型**：作者特意选用无漂移的纯布朗前向过程 $\mathrm{d}X_t=\mathrm{d}W_t$，使得反向离散化中的每步方差收缩因子恰好两两相消，把复杂的多步连乘化成一个可直接夹逼的黎曼求和。这种选型极大降低了非渐近分析的技术噪音，让三项误差（初始化、离散化、早停）的权衡一目了然。
- **采样与学习解耦的对照设计**：论文最让人“啊哈”的地方在于没有止步于证明扩散采样更快，而是追问“加噪在训练分数时是否同样有魔力”，并给出否定回答（Theorem 7）：线性高斯下加噪只是把隐式零空间正则换成了显式各向同性岭正则，这清晰地把多尺度加噪的核心价值锚定在采样轨迹的几何退火上。
- **谱无关调度的鲁棒性洞察**：Proposition 4 与 Proposition C.7 说明，在几何时间网格下，只要保持 $T\propto\sqrt{N}$ 与 $\delta\propto N^{-2}$ 的标度关系，即使不知道目标协方差谱的细节，也能获得与最优谱自适应调度完全相同的渐近误差。这一思路可迁移到设计更通用的无调参扩散采样时间表。

## 局限与展望
- **仅限于中心高斯目标**：作者明确指出，全部分析高度依赖高斯分布协方差在固定正交基下同时对角化的特性；对于多峰分布或一般对数凹分布，特征方向随噪声水平旋转，如何在更一般分布下建立同样紧致的条件数分离仍是开放问题。
- **采样阶段假设精确分数，未与学习误差联合分析**：Section 2 假设已知真实分数 $s_t$，Section 3 独立分析单噪声水平 $\sigma$ 的线性分数学习，尚未把有限样本分数估计误差（尤其是小 $t$ 处发散的估计方差）代回扩散采样误差界中，考察总样本-计算复杂度。
- **ULD 仅考虑标准 Euler-Maruyama 离散化**：在随机中点法、分裂积分器（splitting）或随机步长等高阶数值格式下，ULD 在高斯目标上的条件数依赖可进一步改善（如 Apers et al., 2024），未来有必要将扩散的高阶 ODE/SDE 求解器与高阶动量采样器放在同一基准下对比。

## 相关工作与启发
- **vs Pedregosa (2023) / Durmus et al. (2019)**：前人已对高斯或对数凹目标上的 ULA 做过两项误差分解，本文在此基础上完成了显式超参数优化并给出匹配的一阶渐近等价，同时补齐了 ULD 在 Euler-Maruyama 格式下的首个紧致偏差分析。
- **vs Hurault et al. (2025; 2026) / Pierret & Galerne (2025)**：同为高斯设定下的扩散 Wasserstein 误差研究，Pierret & Galerne 侧重数值分析而未推导最优超参数与 $\kappa$ 依赖，Hurault 等人的结论基于小步长渐近；本文则给出全非渐近界、渐近比值为 1 的精确等价，以及与 ULA/ULD 和学习阶段隐式偏差的直接对照。
- **vs Ali et al. (2020)**：在最小二乘问题中已有“梯度流路径紧跟岭正则路径”的经典结论，本文在分数匹配目标 $L$ 与加噪去噪目标 $L_\sigma$ 之间揭示了同构现象，为理解扩散训练中的早停与噪声注入提供了简洁的线性模型参照。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在高斯设定下以匹配一阶渐近严格分离扩散与 ULA/ULD 的条件数依赖，并清晰对照了学习阶段加噪的隐式偏差。
- 实验充分度: ⭐⭐⭐⭐☆ 作为理论论文，闭式数值验证覆盖了四类谱族与 $10^8$ 跨度条件数，精确检验了理论常数与双段标度律，但未包含非高斯合成实验。
- 写作质量: ⭐⭐⭐⭐⭐ 动机直击核心，定理陈述与附录证明层层递进，直观解释（如 $\kappa_t\to 1$ 与预热期机制）非常清晰。
- 价值: ⭐⭐⭐⭐⭐ 为“扩散模型为何在病态高维分布上击败经典 Langevin 采样”提供了教科书级的精确理论基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LatentFlow: A General Framework for Conditioning Stochastic Processes](latentflow_a_general_framework_for_conditioning_stochastic_processes.md)
- [\[ICLR 2027\] Steering Diffusion Models to Rare Events with Sequential Monte Carlo](steering_diffusion_models_to_rare_events_with_sequential_monte_carlo.md)
- [\[ICML 2026\] Improved Convergence Analysis of Topology Dependence in Decentralized SGD](../../ICML2026/optimization/improved_convergence_analysis_of_topology_dependence_in_decentralized_sgd.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)

</div>

<!-- RELATED:END -->
