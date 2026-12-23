---
title: >-
  [论文解读] Benign Overfitting Does Not Occur in Diffusion Models
description: >-
  [ICLR 2027][学习理论][扩散模型] 本文从一般性统计下界、线性随机特征网络渐近分析以及高维图像生成实验三个层面证明，扩散模型中不存在良性过拟合与双下降现象，测试误差随模型复杂度呈经典 U 形曲线，且实际训练依赖得分函数的时间平滑性与早停提供的隐式正则化来避免过拟合与训练样本记忆。 在标准监督深度学习中…
tags:
  - "ICLR 2027"
  - "学习理论"
  - "扩散模型"
  - "良性过拟合"
  - "双下降"
  - "得分匹配"
  - "隐式正则化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Benign Overfitting Does Not Occur in Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2607.02671](https://arxiv.org/abs/2607.02671)  
**OpenReview**: [https://openreview.net/forum?id=CogAa0mqHD](https://openreview.net/forum?id=CogAa0mqHD)  
**领域**: 学习理论  
**关键词**: 扩散模型, 良性过拟合, 双下降, 得分匹配, 隐式正则化  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/](https://papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/)  

## 一句话总结
本文从一般性统计下界、线性随机特征网络渐近分析以及高维图像生成实验三个层面证明，扩散模型中不存在良性过拟合与双下降现象，测试误差随模型复杂度呈经典 U 形曲线，且实际训练依赖得分函数的时间平滑性与早停提供的隐式正则化来避免过拟合与训练样本记忆。

## 研究背景与动机
在标准监督深度学习中，良性过拟合（benign overfitting）与双下降（double descent）已重塑人们对泛化的认知：高度过参数化的神经网络即使完全插值带噪训练数据，也能借助隐式最小范数偏置在测试集上取得优异泛化，其测试误差随模型复杂度先降后升，在插值阈值附近见顶后再次下降。扩散模型（DDPM、Score SDE 等）复用了深度学习的标准基础设施——采用 U-Net 等主流网络、使用 Adam 等优化器，并最小化形式上类似回归的去噪得分匹配（DSM）目标，因此学界很自然地假设良性过拟合与双下降同样适用于扩散模型。

然而，这一迁移假设面临尖锐的现实与理论矛盾。在实践中，过度训练的大容量扩散模型会从低质量生成过渡到泛化，最终退化为对训练图像的精确记忆，进而引发严峻的数据隐私风险（如 Carlini et al., 2023）。尽管近期已有若干工作（如 Pidstrigach, 2022；Bonnaire et al., 2025；Dupuis et al., 2025；Merger & Goldt, 2025）暗示扩散模型可能难以发生良性过拟合或指出过训练与记忆有关，但“扩散模型是否根本不存在良性过拟合与双下降、背后机理与回归有何本质差异、实际训练又为何仍能泛化”尚未获得系统而严格的理论与实证刻画。

本文从得分匹配框架自身的分布逼近几何与经验协方差零空间结构切入，打通架构无关的不可能性定理、可精确求解的高维渐近模型与高维图像实验。**核心 idea：证明经验与总体得分匹配损失不可能在实用样本量下同时很小，揭示得分匹配因缺乏回归中的目标-协方差对齐及最小范数投影而使过拟合在零空间内不可逆地爆炸，并论证时间平滑性与训练早停是扩散模型实现泛化的关键隐式正则化机制。**

## 方法详解

### 整体框架
本文并非提出新的生成采样算法，而是构建了一套由一般到具体、从“不可能性”到“成因”再到“缓解机制”的三段式理论分析与实证验证框架。首先在完全不依赖具体网络架构的前提下，针对任意可测或随机得分估计器，通过相对 Fisher 信息与 Girsanov 定理建立经验与总体显式得分匹配（ESM）损失同时很小的样本量指数下界；其次在两层线性随机特征网络（RFNN）与各向同性高斯数据设定下，利用 Marchenko-Pastur 随机矩阵理论推导出经验 DSM 损失与总体 ESM 损失的精确比例渐近极限，并与同架构多输出回归逐项对比以定位机制差异；最后将时间整合损失（时间平滑性）与梯度流早停引入同一线性 RFNN 框架导出显式正则化定量结论，并在 2 层 ReLU 随机特征网络及 CIFAR-10 连续时间 VP-DDPM U-Net 上完成实证检验。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ornstein-Uhlenbeck 加噪过程与<br/>DSM / ESM 目标定义"] --> B["架构无关的统计不可能性下界<br/>相对 Fisher 信息与 Girsanov-TV 样本量下界"]
    B --> C["线性随机特征网络的精确渐近分析<br/>Marchenko-Pastur 极限导出 U 形风险曲线"]
    C --> D["得分匹配与经典回归的机理对比<br/>唯一解与零空间对齐缺失导致 σ_t^-4 爆炸"]
    D -->|实践如何避免过拟合| E["时间平滑性与梯度流早停的隐式正则化<br/>跨时间共享等价岭回归 + 梯度流时间界"]
    E --> F["高维实证验证<br/>ReLU RFNN 与 CIFAR-10 VP-DDPM U-Net"]
```

### 关键设计

**1. 架构无关的统计不可能性下界：证明任意得分网络都无法在实用样本量下兼得低训练与测试损失**

为了排除“只是特定网络结构导致不能良性过拟合”的质疑，作者直接从得分匹配目标本身出发建立架构无关的负结果。首先作为热身（Lemma 3.1），对任意可测得分函数 $s$ 与任意时刻 $t \in (0,T]$，利用三角不等式和边际分布一致性证明经验与总体 ESM 损失之和下界于加噪经验分布 $\hat{p}_t$ 与总体分布 $p_t$ 之间的相对 Fisher 信息期望：

$$\mathbb{E}\big[\widehat{\mathscr{L}}_{\mathrm{ESM}}(s,t)+\mathscr{L}_{\mathrm{ESM}}(s,t)\big]\ge \frac{1}{2}\mathbb{E}\big[\mathscr{J}(\hat{p}_t \| p_t)\big]$$

由于 $\hat{p}_t$ 由离散经验测度 $n^{-1}\sum_{i=1}^n \delta_{Z_i}$ 经 Ornstein-Uhlenbeck 过程演化而来，只要数据分布满足 $\mathscr{J}(\nu) < +\infty$，当 $t \to 0^+$ 时该下界发散至 $+\infty$。随后在 Theorem 3.1 中，作者将结论推广到带非降时间权重密度 $w:[\epsilon,T]\to\mathbb{R}_+$ 的完整时间积分损失 $\varpi$：借助 Girsanov 定理将时间积分 ESM 损失转化为边际 KL 散度，再结合 Pinsker 不等式、高斯集中测度与测试集构造，把 $\mathrm{TV}(p_\delta,\hat{p}_\delta)$ 与数据分布的下 Rényi 维数 $d'$（若数据支撑在光滑紧流形上则恰好等于流形维数）关联起来。只要任意随机得分估计器 $\hat{s}$ 满足 $\mathbb{E}_S[\widehat{\mathscr{L}}_{\mathrm{ESM}}(\hat{s},\varpi)] \le \varepsilon$，且总体损失或生成 KL 散度满足 $\mathbb{E}_S[\mathscr{L}_{\mathrm{ESM}}(\hat{s},\varpi)] \le \varepsilon$、$\mathbb{E}_S[\mathscr{L}_{\mathrm{ESM}}(\hat{s},\varpi_{\mathrm{ELBO}}^\epsilon)] \le 1/32$ 或 $\mathrm{KL}(p_\delta \| q_{T-\delta}) \le 1/32$ 之一（其中 $\delta := w^-(32\varepsilon)$ 足够小），则训练样本数必须满足指数级下界：

$$n \ge \big(8\sqrt{d}\,\sigma_\delta\big)^{-d'/2}$$

在常见的 ELBO 权重（$\varpi_{\mathrm{ELBO}}^\epsilon$）下，下界化为 $n \ge (8\sigma_\epsilon\sqrt{d})^{-d'/2}$；在方差权重 $w(t)=\sigma_t^2$ 下化为 $n \ge (2(32\varepsilon \vee \sigma_\epsilon)\sqrt{d})^{-d'/2}$；而当截断时刻 $\epsilon=0$ 时，甚至不存在任何有限样本量能实现良性过拟合。鉴于实际扩散模型常取 $\epsilon \in \{10^{-3}, 10^{-5}\}$，要求样本量按 $\epsilon^{-d'/2}$ 指数增长在绝大多数实用场景下完全不可行，从而从根本上否定了良性过拟合。

**2. 线性随机特征网络的精确渐近分析：刻画模型复杂度、维度与噪声尺度如何共同塑造 U 形曲线**

一般性下界虽然否定了良性过拟合，却无法解释测试误差随模型宽度变化的完整形态。为此，作者在 Section 4 研究两层线性随机特征得分网络 $s_{W,A}(x)=AWx$（固定满秩高斯随机特征 $W \in \mathbb{R}^{p\times d}$，训练线性层 $A \in \mathbb{R}^{d\times p}$，数据 $\nu=\mathrm{N}(0,\beta \mathrm{I}_d)$）。Lemma 4.1 给出固定时刻 $t$ 最小化经验 DSM 损失的闭式解：令 $\widehat{\mathbf{\Sigma}}_t = \alpha_t^2 \widehat{\mathbf{\Sigma}} + \sigma_t^2 \mathrm{I}_d$，在欠参数化（$p<d$）时 $\widehat{A}W = -W^T(W\widehat{\mathbf{\Sigma}}_t W^T)^{-1}W$，而在过参数化（$p \ge d$）时无论网络多宽，所有经验风险极小点都给出唯一且与 $p$ 无关的有效线性算子 $\widehat{A}W = -\widehat{\mathbf{\Sigma}}_t^{-1}$。

进一步在比例渐近极限 $d,n,p \to \infty$、$p/n \to \psi_p$、$d/n \to \psi_d$（且 $\psi_d,\psi_p>1$）下，利用 Marchenko-Pastur 定理导出总体 ESM 与经验 DSM 损失的几乎必然极限（Proposition 4.1）：

$$\frac{1}{d}\mathscr{L}_{\mathrm{ESM}}(s_{W,\widehat{A}},t) \to \frac{1}{\alpha_t^2\beta+\sigma_t^2}\left(\frac{\psi_p \wedge \psi_d - 1}{\psi_d}\frac{\alpha_t^4\beta^2}{\sigma_t^4}+\left(1-\frac{\psi_p}{\psi_d}\right)_+\right)+\mathcal{O}\left(\frac{1}{\psi_d}\right)$$

同时经验风险收敛至 $\frac{1}{\psi_d} + (1-\psi_p/\psi_d)_+ + \mathcal{O}(\frac{1}{\psi_d(\psi_p\wedge\psi_d)})$。该闭式极限清晰地揭示出 U 形曲线而非双下降：当 $\psi_p$ 较小时，增大宽度降低了第二项欠拟合误差；但当 $\psi_p$ 跨过 $\psi_d$ 进入过参数化区后，经验风险虽降至 $\mathcal{O}(\psi_d^{-1})$ 近似插值，总体 ESM 损失却由第一项主导并按 $\sigma_t^{-4}$ 在 $t \to 0^+$ 时剧烈爆炸，且继续增大宽度 $p$ 不会带来第二次下降，而是收敛到高误差平台。

**3. 得分匹配与经典回归的机理对比：缺乏最小范数投影且不存在目标-协方差对齐**

为什么同样的线性随机特征模型在传统回归中出现双下降与良性过拟合，在扩散模型里却彻底失效？作者构造了相同数据与架构的无噪多输出回归 $Y_i = B_\star Z_i$（$p>d>n$）进行逐项对照。在回归中，经验协方差 $\widehat{\mathbf{\Sigma}}$ 秩仅为 $n<d$，经验极小化 $(AW-B_\star)\widehat{\mathbf{\Sigma}}=0$ 留下一个 $d(d-n)$ 维仿射解空间；在无岭极限 $\lambda \to 0^+$ 下，最小范数隐式偏置将 $AW$ 投影到 $\ker(\widehat{\mathbf{\Sigma}})$ 的正交补上，使超额风险退化为 $\|B_\star \Pi_{\ker(\widehat{\mathbf{\Sigma}})}\mathbf{\Sigma}^{1/2}\|_{\mathrm{F}}^2$，只要真实目标 $B_\star$ 在零空间内与 $\mathbf{\Sigma}^{1/2}$ 具备良好对齐，就能形成自诱导正则化。

得分匹配彻底打破了这两条前提。第一，由于前向加噪向经验协方差加入了 $\sigma_t^2 \mathrm{I}_d$，矩阵 $\widehat{\mathbf{\Sigma}}_t$ 对任意 $t>0$ 恒可逆，经验风险极小化直接唯一锁定了 $AW = -\widehat{\mathbf{\Sigma}}_t^{-1}$，根本没有欠定解空间可供最小范数偏置将估计器正交投影出 $\ker(\widehat{\mathbf{\Sigma}})$；相反，在经验协方差的零空间方向上，估计器输出 $-\sigma_t^{-2}$，在小噪声时刻极度放大。第二，得分匹配的真实目标算子是 $-\mathbf{\Sigma}_t^{-1}$，它与权重 $\mathbf{\Sigma}_t^{1/2}$ 无法在零空间产生抵消对齐（若 $\mathbf{\Sigma}$ 不满秩，即便人为投影也有 $\|\mathbf{\Sigma}_t^{-1}\Pi_{\ker(\widehat{\mathbf{\Sigma}})}\mathbf{\Sigma}_t^{1/2}\|_{\mathrm{F}}^2 \ge (d-n)\sigma_t^{-2} \to \infty$）。这一对比精准定位了扩散模型中过拟合不可挽回的数学根源。

**4. 时间平滑性与梯度流早停的隐式正则化：解释实际扩散模型为何仍能泛化**

既然过拟合有害无益，实际中的大型过参数化扩散模型为何仍能生成高质量新样本？作者在 Section 5 揭示了得分匹配训练框架自带的两类隐式正则化。第一类来自**时间平滑性**：实际中单个网络跨多个噪声时刻共享权重。在极端时间无关线性网络设定下，针对时间分布 $\varpi$（及加权测度 $\pi(\mathrm{d}t)\propto \sigma_t^{-2}\varpi(\mathrm{d}t)$）最小化时间积分 DSM 损失，Lemma 5.1 与 Remark 5.1 证明其唯一解 $\widehat{A}W = -\widehat{\mathbf{\Sigma}}_\varpi^{-1}$ 对所有小时间 $t < t_\varpi$ 严格等价于在单时刻损失上施加显式岭正则化 $\lambda_{t,\varpi}\|AW\|^2$（其中 $2\lambda_{t,\varpi}=\eta_{t,\varpi}(\sigma_\varpi^2-\sigma_t^2)>0$）。Proposition 5.1 进一步证明，在 $\psi_p>\psi_d>1$ 渐近区，经验风险被强制抬升至 $\sigma_\pi^{-2}-\sigma_\varpi^{-2} > 0$（只要 $\varpi$ 非 Dirac 测度就无法插值），同时总体 ESM 损失收敛到有限常数 $\mathrm{L}_\pi$，彻底消除了 $t \to 0^+$ 时的发散爆炸。

第二类来自**训练早停**。在固定时刻 $t$ 下考察梯度流 $\frac{\mathrm{d}}{\mathrm{d}\tau}A(\tau) = -p^{-1}\nabla_A(\sigma_t^2\widehat{\mathscr{L}}_{\mathrm{DSM}}(s_{W,A(\tau)},t))$（$A(0)=0$），在无限宽极限 $p \to \infty$ 下有效权重按指数滤波收敛：$A(\tau)W \to -\widehat{\mathbf{\Sigma}}_t^{-1}(\mathrm{I}_d - e^{-2\tau\sigma_t^2\widehat{\mathbf{\Sigma}}_t})$。Proposition 5.2 在 $d/n \to \psi_d > 1$ 下给出任意训练时刻 $\tau$ 的渐近总体风险：

$$\frac{1}{d}\overline{\mathcal{E}}_t(\tau,n,d) \to \left(1-\frac{1}{\psi_d}\right)\frac{\big((\alpha_t^2\beta+\sigma_t^2)\sigma_t^{-2}(1-e^{-2\tau\sigma_t^4})-1\big)^2}{\alpha_t^2\beta+\sigma_t^2}+\mathcal{O}\left(\frac{1}{\psi_d}\right)$$

可见当 $\tau \to \infty$ 时恢复 Proposition 4.1 的 $\sigma_t^{-4}$ 爆炸；而只要早停时间满足 $\tau = \mathcal{O}(\sigma_t^{-2})$，零空间方向的过拟合尚未形成，测试损失在 $t \to 0^+$ 时保持一致有界。

## 实验关键数据

### 主实验
由于本文核心实验以连续曲线与生成样本图呈现（未提供汇总数值表），下表整理了论文四大核心实验的配置参数与观测结论：

| 实验名称 | 模型与数据配置 | 关键超参数 | 观测到的核心现象 |
|----------|----------------|------------|------------------|
| RFNN 回归 vs. 扩散对比（Fig. 1） | 2 层 ReLU 随机特征网络；回归：$n=10^2, d=20$；扩散：$\nu=\mathrm{N}(0,d^{-1}\mathrm{I}_d), n=2\times 10^4, d=3$ | $N_g=10, \lambda=10^{-4}$；扩散 $t=0.1, \kappa=1, p \in [2, 10^4]$；回归 $p \in [5, 400]$ | 回归呈现经典双下降曲线；扩散模型测试误差呈 U 形并在高宽区趋于平台，无第二次下降与良性过拟合 |
| 线性 RFNN 精确渐近验证（Fig. 3） | 2 层线性 RFNN（Assumption 4.1）；$\pi$ 为 $[0,T]$ 均匀分布 | 固定 $t=0.1$ 变 $\psi_p$；或固定 $\psi_d=10^2$ 变 $t$ | 固定 $t$ 下测试 ESM 损失呈 U 形；$t \to 0^+$ 时过参数化区损失按 $\sigma_t^{-4}$ 爆炸；跨时间共享显著降低测试误差并抬高训练误差 |
| 高维 DDPM 复杂度扫描（Fig. 2） | 连续时间 VP-DDPM U-Net（4 分辨率 $32\to 4$，16×16 自注意力），CIFAR-10 前 1,000 训练 / 10,000 测试 | $\text{NF} \in \{2,4,8,16,32,64,128\}$，Adam + 10% dropout，EMA 0.9999，训练 1,000,000 步（取最低训练损失点） | 随 NF 增大，测试损失与总体 NLL（bpd）均呈 U 形；生成样本从低质量（小 NF）→ 泛化 → 精确记忆最近邻训练图像（大 NF） |
| 高维隐式正则化验证（Fig. 4 & Fig. 5） | 同上 VP-DDPM U-Net；Fig. 4 为时间无关 U-Net，Fig. 5 为标准时间条件 U-Net | Fig. 4：$t=0.1$，训练区间 $[t,t+r]$，$r \in [10^{-4}, 0.5]$；Fig. 5：跟踪全训练步数曲线 | Fig. 4：增大 $r$ 单调抬高 $t$ 处训练误差，测试误差先降后升存在最优折中；Fig. 5：存在唯一最优早停步数，早停后的测试误差不再随 NF 增大而恶化 |

### 消融实验
本文以理论机制变量扫描替代传统模块消融，下表总结控制不同正则化机制与模型复杂度因素时的行为对照：

| 配置 / 变量控制 | 经验（训练）误差行为 | 总体（测试）ESM / NLL 行为 | 说明 |
|-----------------|----------------------|----------------------------|------|
| 无时间平滑（各时刻独立权重，固定 $t$） | 过参数化区降至 $\mathcal{O}(\psi_d^{-1})$，近似插值 | 随 $t \to 0^+$ 按 $\sigma_t^{-4}$ 发散，随复杂度呈 U 形 | 对应 Proposition 4.1 与 Fig. 3 紫线，过拟合不可逆地破坏泛化 |
| 引入时间平滑（跨 $[t,t+r]$ 共享权重） | 强制保持正下界 $\sigma_\pi^{-2}-\sigma_\varpi^{-2}$，随 $r$ 单调上升 | 在 $t \to 0^+$ 保持有界常数 $\mathrm{L}_\pi$；CIFAR-10 上随 $r$ 先降后升 | 对应 Proposition 5.1 与 Fig. 4，等价于小时间岭正则化但 $r$ 过大会引入偏差 |
| 训练至收敛（$\tau \to \infty$，取最低训练损失） | 持续下降至插值水平 | 随 NF 增大先降后升，大 NF 出现训练图精确记忆 | 对应 Fig. 2，验证高维深度 U-Net 同样遵循经典偏差-方差 U 形权衡 |
| 梯度流早停（$\tau = \mathcal{O}(\sigma_t^{-2})$ / 最优步数） | 未完全插值训练集 | $t \to 0^+$ 一致有界；CIFAR-10 上测试误差不随 NF 增长而恶化 | 对应 Proposition 5.2 与 Fig. 5，过拟合与记忆出现在训练后期，可被早停拦截 |

### 关键发现
- **不存在双下降的第二次下降**：无论是 2 层 ReLU 随机特征扩散网络（Fig. 1 右）还是在 CIFAR-10 上训练至收敛的 VP-DDPM U-Net（Fig. 2），随着模型宽度/特征数 NF 增大，测试损失与负对数似然（bpd）均表现为经典的 U 形曲线，在过参数化后趋于高误差平台或持续恶化，直观对应“欠拟合→泛化→精确记忆训练集”的三阶段相变。
- **时间平滑性存在显式偏差-方差折中**：在时间无关 DDPM U-Net 实验（Fig. 4）中，扩大训练时间窗 $r$ 从 $10^{-4}$ 增至 $0.5$ 会稳定推高 $t=0.1$ 处的训练误差（有效抑制过拟合），而测试误差先显著下降、在 $r$ 过大时重新回升，说明跨时间共享参数提供了类似岭正则化的益处，但过度平滑会损伤局部时刻的得分表达精度。
- **早停可消除模型规模带来的过拟合恶化**：追踪不同 NF 的 VP-DDPM 在 1,000,000 步训练中的测试误差轨迹（Fig. 5）表明，过拟合与记忆系统性地滞后于泛化阶段出现；若在各自的最优早停步数截断训练，大容量模型不再出现测试误差随 NF 增长而上升的现象。

## 亮点与洞察
- **用零空间唯一解与目标失配一针见血地区分得分匹配与回归**：作者没有停留在“扩散模型是生成任务所以不同”的笼统说法上，而是把同架构线性 RFNN 的多输出回归与得分匹配并置，精准指出加噪项 $\sigma_t^2\mathrm{I}_d$ 消除了最小范数投影空间、且 $-\mathbf{\Sigma}_t^{-1}$ 与 $\mathbf{\Sigma}_t^{1/2}$ 在经验协方差零空间内无法对齐。这一洞察将原本模糊的直觉转化为清晰可检验的代数事实。
- **揭示跨时间权重共享的隐式岭正则化本质**：在工程实践中，用一个网络拟合全时间段得分最初主要是为了参数与计算效率；本文证明这种设计在小噪声时刻形式上严格等价于给单时刻得分估计加上了与 $\sigma_\varpi^2-\sigma_t^2$ 成正比的岭正则化，从理论上合理解释了“为何单网络联合训练能缓解小时间发散与记忆”。
- **从隐私与流形维度视角的实践启发**：Theorem 3.1 的样本量下界 $(8\sqrt{d}\sigma_\delta)^{-d'/2}$ 不仅说明为何数据低维流形结构（小 $d'$）与逆过程早停截断（较大 $\epsilon$）对扩散泛化至关重要，也直接提示任何依赖高容量模型在有限数据上训练至极低训练损失的流程都会面临记忆风险，工程上应显式配合早停监测与合理时间采样/平滑设计。

## 局限与展望
- **精细渐近分析局限于线性网络与各向同性高斯数据**：Section 4 与 Section 5 的闭式渐近结果依赖 Assumption 4.1（两层线性随机特征 + $\nu=\mathrm{N}(0,\beta\mathrm{I}_d)$），虽然通过 ReLU RFNN 和 CIFAR-10 U-Net 实验验证了现象的普适性，但非线性激活、深度特征学习以及各向异性/多模态流形数据下的精确渐近行为仍有待拓展。
- **时间平滑性理论仅覆盖“完全时间无关”的极端情形**：Section 5.1 用完全不含时间输入的得分网络作为时间平滑性的理论代理，虽清晰展示了其等价岭正则化的机制，但未能直接刻画带正弦时间嵌入（sinusoidal embedding）和自适应归一化（AdaGN）的现代 U-Net/DiT 中时间平滑强度（如 Lipschitz 常数）与最优窗口 $r$ 之间的定量关系。
- **高维实验规模受限且缺少汇总量化指标表**：高维验证集中于 CIFAR-10 的 1,000 张子集（为便于复现过拟合），且正文未报告 FID 或各 NF 下具体数值表，未来在更大规模数据集、潜在扩散模型（LDM）及流匹配（Flow Matching）目标上验证同样的 U 形规律与早停窗口将是很有价值的跟进方向。

## 相关工作与启发
- **vs Bartlett et al. (2020) / Belkin et al. (2019) / Mei & Montanari (2022)（回归中的良性过拟合与双下降）**：这一经典谱系证明了过参数化线性与随机特征回归在隐式最小范数偏置和目标-协方差对齐下能够实现良性过拟合与双下降；本文在相同线性随机特征框架下证明得分匹配彻底破坏了这两项条件，表明监督学习泛化理论不能直接套用到扩散模型。
- **vs Merger & Goldt (2025) / George et al. (2025, 2026)（线性与随机特征扩散模型分析）**：前人分别研究了正则化线性扩散模型的零空间过拟合与随机特征得分匹配的学习曲线；本文不仅将两层线性 RFNN 的精确渐近推导统一其中，还进一步引入了跨时间积分损失（时间平滑性）与梯度流早停动力学，补齐了“为何实践能泛化”的机制拼图。
- **vs Bonnaire et al. (2025) / Ye et al. (2026) / Farghly et al. (2026b)（扩散模型的记忆下界与动态隐式正则化）**：Ye et al. (2026) 在混合数据设定下给出相对 Fisher 信息与 DSM 差值的关系，Bonnaire et al. (2025) 讨论了训练动态隐式正则化；本文的 Theorem 3.1 不依赖 log-Sobolev 或特定混合分布假设，借助下 Rényi 维数 $d'$ 在高度通用的数据分布与时间积分损失下建立了指数样本量下界，并与早停和时间平滑性形成互补。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统而严格地证伪“良性过拟合与双下降适用于扩散模型”的流行直觉，并精准揭示了回归与得分匹配在零空间对齐上的本质分歧。
- 实验充分度: ⭐⭐⭐⭐☆ 从 2 层 ReLU RFNN、线性渐近数值验证到 CIFAR-10 连续时间 VP-DDPM U-Net 形成了完整闭环，但高维实验仅在 1,000 样本子集上进行且缺少多数据集/FID 数值汇总。
- 写作质量: ⭐⭐⭐⭐⭐ 脉络极其清晰，从一般性负结果到可解模型再到隐式正则化机制层层递进，数学证明与直观解释衔接流畅。
- 价值: ⭐⭐⭐⭐⭐ 对理解扩散模型的泛化-记忆权衡、数据隐私风险以及为何早停与跨时间共享在工程中至关重要具有奠基性的理论指导价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)
- [\[NeurIPS 2025\] Transfer Learning for Benign Overfitting in High-Dimensional Linear Regression](../../NeurIPS2025/learning_theory/transfer_learning_for_benign_overfitting_in_high-dimensional_linear_regression.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)
- [\[ICLR 2026\] Risk Phase Transitions in Spiked Regression: Alignment Driven Benign and Catastrophic Overfitting](../../ICLR2026/learning_theory/risk_phase_transitions_in_spiked_regression_alignment_driven_benign_and_catastro.md)
- [\[ICLR 2026\] Implicit Regularisation in Diffusion Models: An Algorithm-Dependent Generalisation Analysis](../../ICLR2026/learning_theory/implicit_regularisation_in_diffusion_models_an_algorithm-dependent_generalisatio.md)

</div>

<!-- RELATED:END -->
