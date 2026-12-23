---
title: >-
  [论文解读] One-Step Generative Modeling via Wasserstein Gradient Flows
description: >-
  [ICLR 2027][图像生成][单步生成] 本文提出 W-Flow，通过 Sinkhorn 散度诱导的 Wasserstein 梯度流在训练期定义全局协调的粒子传输速度场，并用静态神经网络压缩该演化过程以实现单步生成，在 ImageNet 256×256 上取得 1.29 FID 的 1-NFE 新 SOTA，同时比同画质多步扩散模型快约 100 倍。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "单步生成"
  - "Wasserstein 梯度流"
  - "Sinkhorn 散度"
  - "最优传输"
  - "无分类器引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One-Step Generative Modeling via Wasserstein Gradient Flows

**会议**: ICLR 2027  
**arXiv**: [2605.11755](https://arxiv.org/abs/2605.11755)  
**OpenReview**: [https://openreview.net/forum?id=8OOcB31XYc](https://openreview.net/forum?id=8OOcB31XYc)  
**论文**: [Project Page](https://hanjq17.github.io/W-Flow/)  
**领域**: 图像生成  
**关键词**: 单步生成、Wasserstein 梯度流、Sinkhorn 散度、最优传输、无分类器引导  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/)  

## 一句话总结
本文提出 W-Flow，通过 Sinkhorn 散度诱导的 Wasserstein 梯度流在训练期定义全局协调的粒子传输速度场，并用静态神经网络压缩该演化过程以实现单步生成，在 ImageNet 256×256 上取得 1.29 FID 的 1-NFE 新 SOTA，同时比同画质多步扩散模型快约 100 倍。

## 研究背景与动机
扩散模型与流匹配模型在图像生成上已达到极高保真度，但它们在推理时需要沿反向去噪路径或速度场迭代数十至数百步，带来高昂的延迟与算力开销。将多步教师蒸馏为少步或单步模型，或基于轨迹自一致性从头训练单步模型（如 Consistency Models、MeanFlow、iMeanFlow），本质上仍受限于最初为迭代采样设计的预设扩散路径；而直接学习静态单步映射的传统方案——如 GAN 或近期依靠经验性吸引/排斥核场推动粒子的 Drifting Model——要么受困于极小极大对抗训练的不稳定性，要么缺乏严谨的分布动力学解释，容易在不均衡分布上出现伪驻点与模式坍塌。

这一现状背后的核心矛盾在于：训练阶段需要一个能全局感知分布差异、且保证唯一平衡点就是目标分布的迭代演化过程，但推理阶段又必须把整段分布演化压缩成一次前向传播的静态映射。如果直接套用经典 Wasserstein 梯度流（WGF）的 JKO 隐式离散化，每一步都要解复杂的内层对抗对偶优化，极难扩展到大规模高维图像生成；如果改用 MMD 或 KL 散度作为能量泛函，则分别面临分布相距较远时梯度消失，以及需要近似不可解得分函数 $\nabla \log q_t$ 的偏差与不稳定问题。

本文的切入角度是将「训练期分布演化设计」与「生成器参数化」解耦：在分布空间用最优传输（OT）驱动的显式梯度流给出每一步的粒子位移方向，再用单步生成器配合 stop-gradient 拟合该局部更新，从而免去内层对偶优化和反向穿透 OT 求解器。**核心 idea：以去偏 Sinkhorn 散度作为能量泛函构建 Wasserstein 梯度流，通过「生成-真实」与「生成-生成（双批次无偏估计）」两个熵最优传输重心投影之差定义全局协调的速度场，并结合速度级无分类器引导，将多步分布演化压缩为单步静态生成器。**

## 方法详解

### 整体框架
W-Flow 的目标是学习一个静态单步映射 $f_\theta$，把简单参考分布（如高斯噪声，或在域迁移任务中直接取源域数据）一次前向推前至目标数据分布。训练时并不把多步更新堆叠成更深的网络，而是每次迭代先让当前生成器采样出两批独立生成粒子并取出真实数据粒子（含可选无条件样本），经特征编码器映射到特征空间后，用 Sinkhorn-Knopp 算法分别计算生成到真实、生成到自身的重心投影，合成 Sinkhorn 速度场及速度级 CFG 修正项；随后沿该速度场做一步显式 Euler 位移得到固定回归目标（施加 stop-gradient），最小化生成器输出与该目标的均方误差，把分布空间中的连续梯度流逐步吸收进单步网络参数中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["参考分布采样 + 真实数据<br/>(条件 / 无条件批次)"] --> B["单步生成器前向 + 特征映射<br/>得到两批独立生成粒子与目标粒子"]
    B --> C["Sinkhorn 散度 Wasserstein 梯度流<br/>分别求解生成-真实与生成-生成 EOT"]
    C --> D["双批次无偏自传输估计<br/>计算重心投影之差得到速度场"]
    D --> E["速度级无分类器引导<br/>叠加条件与无条件投影差项"]
    E --> F["Stop-Gradient 局部压缩回归<br/>更新单步生成器参数"]
```

### 关键设计

**1. Sinkhorn 散度 Wasserstein 梯度流：用全局最优传输替代局部启发式漂移**

Drifting Model 等启发式粒子方法只能保证目标分布是速度场的驻点（$q=p \Rightarrow V=0$），却无法排除伪驻点（$V=0$ 时 $q \neq p$），且核相互作用局限于邻域；MMD 在分布距离远时梯度容易消失，KL 散度则依赖高方差的 KDE 得分估计。W-Flow 在连续时间分布空间中直接用去偏 Sinkhorn 散度 $S_\varepsilon(q, p) = \mathrm{OT}_\varepsilon(q, p) - \frac{1}{2}\mathrm{OT}_\varepsilon(q, q) - \frac{1}{2}\mathrm{OT}_\varepsilon(p, p)$（采用二次代价 $c(x,y)=\frac{1}{2}\|x-y\|^2$）作为能量泛函，其 Wasserstein 梯度流对应连续性方程 $\partial_t q_t + \nabla \cdot (q_t V_t) = 0$。

由熵最优传输对偶势的包络定理可得，Sinkhorn 散度的一阶变分负梯度具有极简的闭式表达，即两个重心投影（barycentric projection）之差：

$$V_{q,p}^{\varepsilon}(x) = -\nabla \frac{\delta S_{\varepsilon}(\cdot, p)}{\delta q}(q)(x) = T_{q,p}^{\varepsilon}(x) - T_{q,q}^{\varepsilon}(x)$$

其中 $T_{q,p}^{\varepsilon}(x) = \int y\,\pi_{q,p}^{\varepsilon}(dy \mid x)$ 将生成粒子拉向全局质量守恒耦合下的目标重心，而 $T_{q,q}^{\varepsilon}(x)$ 构成自交互排斥修正，用于消除熵正则带来的收缩偏差。由于 Sinkhorn 散度满足 $V_{q,p}^{\varepsilon} \equiv 0 \iff q = p$，动力学不存在伪平衡点；同时因为每个粒子的目标重心都由整批样本的全局边际约束决定，少数模式不会被多数簇吞噬，从而在理论上兼顾收敛方向与模式覆盖。

**2. 双批次无偏自传输估计：消除单批次自匹配与对角掩码偏差**

在有限小批量上计算速度场时，如果直接拿同一批生成样本 $\{x_i\}_{i=1}^N$ 自己和自己做熵最优传输，每个粒子都能以零代价匹配到自身，导致耦合矩阵过度集中在对角线上，严重低估自传输项并破坏分布尾部拟合（图 3 中 2D 高斯实验尾部坍塌）。先前工作（如 Drifting Model）常用的补丁是对代价矩阵加对角掩码（置 $C_{ii}=\infty$），但这相当于强迫粒子 $x_i$ 向剔除自身后的经验分布 $\hat{q}_{-i}$ 传输质量，即使粒子已处于真实高密度峰也会被推离，引入随批量大小按 $\mathcal{O}(1/B)$ 放大的结构性偏差。

W-Flow 改用双批次估计策略：在同一步训练中从参考分布额外采样一批独立噪声，经当前生成器（带 stop-gradient）得到第二批独立生成粒子 $\{x'_l\}_{l=1}^N$，用 Sinkhorn-Knopp 迭代分别计算生成批次到真实批次的投影 $T_{\hat{q}_\theta,\hat{p}}^\varepsilon(x_i)$，以及生成批次到第二独立生成批次的自传输投影 $T_{\hat{q}_\theta,\hat{q}'_\theta}^\varepsilon(x_i)$。由于两批粒子独立，粒子可以自由匹配到无限接近的样本而无需人为对角无穷惩罚，既在极小批量下保持一致估计，又使作者得以证明有限粒子、离散步长 Euler 动力学在 $N, M \to \infty$、$\eta \to 0$ 时以 $\mathcal{W}_2$ 距离一致收敛到连续时间 Wasserstein 梯度流（Theorem 3.1）。

**3. 速度级无分类器引导：把指数倾斜式 CFG 烘焙进单步映射**

为了让单步生成器在推理时无需额外跑无条件分支即可享有 CFG 增益，Drifting Model 采用「分布引导」，将无条件数据以权重 $w$ 混入排斥分布，但这隐式对应的学习目标是线性外推分布 $p(x|c) + w(p(x|c) - p(x|\varnothing))$，偏离了标准扩散 CFG 的指数倾斜分布 $p(x|c)\big(p(x|c)/p(x|\varnothing)\big)^w$。

W-Flow 改为在速度场层面直接注入引导项，额外计算当前条件生成批次到无条件真实批次的 Sinkhorn 重心投影，将条件与无条件投影之差按引导尺度 $w$ 叠加到基础速度场上：

$$\tilde{V}_{q_\theta,p}^{\varepsilon,w}(x_i) = \left(T_{q_\theta(\cdot|c),p(\cdot|c)}^{\varepsilon}(x_i) - T_{q_\theta(\cdot|c),q_\theta(\cdot|c)}^{\varepsilon}(x_i)\right) + w\left(T_{q_\theta(\cdot|c),p(\cdot|c)}^{\varepsilon}(x_i) - T_{q_\theta(\cdot|c),p(\cdot|\varnothing)}^{\varepsilon}(x_i)\right)$$

作者在 Proposition A.1 中证明，当能量泛函取 KL 散度时，这一速度级引导恰好精确对应标准指数倾斜目标分布的 Wasserstein 梯度流；迁移到 Sinkhorn 散度后，既保留了清晰的几何重心解释，又在实验上显著改善了 FID 与 Inception Score 的权衡曲线。

**4. Stop-Gradient 局部压缩回归与特征空间提升：无需穿透 OT 求解器的稳定训练**

若直接将 $K$ 步局部映射 $g^{(k)}(x) = x + \eta V^{(k)}(x)$ 复合，推理成本会随 $K$ 线性增长；若直接对 Sinkhorn 损失反向传播，又必须对迭代 OT 求解器求导，显存与数值稳定性均受限。W-Flow 在每一步仅将生成器当前输出沿速度场推进一小步得到目标 $\tilde{x}_i = \mathrm{sg}(x_i + \eta V^\varepsilon(x_i))$，再用均方误差回归拟合该固定目标。这一 stop-gradient 设计精确匹配显式 Euler 离散化的局部推前语义，避免了梯度穿透 Sinkhorn-Knopp 迭代，且当且仅当速度场为零时损失归零。在 ImageNet 等高维图像任务中，粒子先通过预训练冻结的特征编码器 $\phi$（多尺度 latent-MAE ResNet 特征）映射到语义特征空间计算 Sinkhorn 速度场与损失，梯度仅经 $\phi$ 回传至生成器，从而在语义流形上高效完成最优传输。

### 损失函数 / 训练策略
单步训练目标为特征空间（或数据/潜空间）中的粒子位移回归损失：

$$\mathcal{L}_{\text{W-Flow}}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\left\|x_i - \mathrm{sg}\!\left(x_i + \eta\,\tilde{V}_{\widehat{q}_\theta,\widehat{p}}^{\varepsilon,w}(x_i)\right)\right\|^2,\quad x_i = f_\theta(z_i)$$

在 ImageNet 256×256 主实验中，生成器沿用 SD-VAE 潜空间（$32\times 32\times 4$）上的 DiT 架构（B/2、L/2、XL/2，含 16 个 register tokens 与 32 个 style embedding tokens），特征提取器为预训练 latent-MAE ResNet（base width 640，经 3k 步分类微调），按多特征层损失求和。优化器为 AdamW（$\beta_1=0.9,\beta_2=0.95$，EMA 衰减 0.999，梯度裁剪 2.0），有效批量 8192（128 类 × 每类 64 个生成样本），步长 $\eta=1.0$，训练 1280 epochs（200k 步，8×H100 上 L/2 约需 3 天）；训练期按幂律分布随机采样 CFG 尺度 $w \in [0, 3]$ 并附带 32 个无条件样本，推理期在 $[0.0, 2.5]$ 内搜索最优 $w$。值得注意的是，大规模主实验中 B/2 使用 $L=10, \varepsilon=0.05$，而 L/2 与 XL/2 仅需 $L=1$ 次 Sinkhorn 迭代（XL/2 取 $\varepsilon=0.01$）即可达到最佳效果。

## 实验关键数据

### 主实验
在 ImageNet 256×256 条件生成基准上（50K 图像计算 FID，所有生成器均从头训练、无教师蒸馏），W-Flow 刷新了单步生成 SOTA，并在吞吐量上较同画质多步扩散模型提速近百倍：

| 模型 | 类型 | 参数量（生成器+解码器） | NFE | FID ↓ | IS ↑ | H100 吞吐量（img/s） |
|------|------|-------------------------|-----|-------|------|----------------------|
| DiT-XL/2 | 多步扩散 | 675M+49M | 250×2 | 2.27 | 278.2 | - |
| SiT-XL/2 | 多步流模型 | 675M+49M | 250×2 | 2.06 | 270.3 | 0.93（1×） |
| LightningDiT-XL/2 | 多步扩散 | 675M+70M | 250×2 | 1.35 | 295.3 | 1.14（1.22×） |
| StyleGAN-XL | GAN | 166M | 1 | 2.30 | 265.1 | - |
| MeanFlow-XL/2 | 单步流模型 | 676M+49M | 1 | 3.43 | - | - |
| iMeanFlow-XL/2 | 单步流模型 | 610M+49M | 1 | 1.72 | 282.0 | - |
| Drifting Model, B/2 | 漂移模型 | 133M+49M | 1 | 1.75 | 263.2 | - |
| Drifting Model, L/2 | 漂移模型 | 463M+49M | 1 | 1.54 | 258.9 | - |
| **W-Flow, B/2** | **WGF 单步** | **133M+49M** | **1** | **1.52** | **271.8** | **107.76（115.87×）** |
| **W-Flow, L/2** | **WGF 单步** | **463M+49M** | **1** | **1.35** | **272.5** | **84.88（91.27×）** |
| **W-Flow, XL/2** | **WGF 单步** | **679M+49M** | **1** | **1.29** | **265.4** | **77.88（83.74×）** |

收敛速度对比（ImageNet 256×256，FID ↓）：W-Flow 仅训练 384 epochs 时，B/2（1.75）与 L/2（1.55）就已基本追平训练 1280 epochs 的 Drifting Model（1.75 / 1.54）；继续训练至 640 与 1280 epochs 后分别进一步降至 1.63 / 1.46 与 1.52 / 1.35，训练效率提升超过 3 倍。

### 消融实验
所有消融均在 ImageNet 256×256 SD-VAE 潜空间上使用 DiT-B/2 从头训练 100 epochs（默认 $\varepsilon=0.05$，50K 图像计算 1-NFE FID）：

| 消融维度 | 配置 | FID (1-NFE) ↓ | 说明 |
|----------|------|---------------|------|
| 能量泛函（dist. CFG） | Drifting Model | 8.46 | 启发式核漂移基线 |
| 能量泛函（dist. CFG） | Squared MMD | 10.40 | 分布远时核梯度易衰减 |
| 能量泛函（dist. CFG） | KL Divergence | 10.17 | KDE 得分估计有偏差（改用 velo. CFG 可降至 7.68） |
| 能量泛函（dist. CFG） | **Sinkhorn Divergence** | **7.29** | OT 驱动动力学较 Drifting 降 1.17 FID |
| CFG 与 $\varepsilon$ | $\varepsilon=0.05$, dist. CFG | 7.29 | 分布级线性外推引导 |
| CFG 与 $\varepsilon$ | **$\varepsilon=0.05$, velo. CFG** | **7.08** | 速度级 CFG 默认最优 |
| CFG 与 $\varepsilon$ | $\varepsilon=0.025$ / $0.075$, velo. CFG | 7.11 / 7.26 | 对熵正则 $\varepsilon$ 较稳健 |
| 代价与自传输估计 | $\ell_2$ 代价 $\|\cdot\|$, 2-batch | 7.16 | 弱于二次代价 $\frac{1}{2}\|\cdot\|^2$（7.08） |
| 代价与自传输估计 | 二次代价，单批次（无掩码） | 17.57 | 自匹配偏差导致严重崩溃 |
| 代价与自传输估计 | 二次代价，单批次 + 对角掩码 | 7.45 | 缓解崩溃但仍存在 $\mathcal{O}(1/B)$ 偏移 |
| 代价与自传输估计 | **二次代价，双批次无偏估计** | **7.08** | 无掩码偏差且有理论一致性 |
| Sinkhorn 迭代数（dist. CFG） | $L = 1 / 5 / 10 / 20$ | 7.92 / 7.45 / 7.29 / 7.33 | 约 10 步趋于饱和 |

### 关键发现
- **自传输去偏是成败关键**：从单批次无掩码（17.57 FID）切换到双批次估计（7.08 FID）带来 10.49 的巨幅改善，且比对角掩码启发式（7.45 FID）再优 0.37；这直接印证了消除自匹配与 $\mathcal{O}(1/B)$ 掩码偏差的必要性。
- **Sinkhorn 散度与速度级 CFG 协同增效**：即便在相同分布引导下，Sinkhorn WGF（7.29）也大幅领先 Drifting（8.46）、KL（10.17）与 MMD（10.40）；叠加速度级 CFG 后不仅把 Sinkhorn 推到 7.08，还把 KL 散度从 10.17 拉到 7.68，甚至反超 Drifting 基线，证明速度级 CFG 对不同 WGF 泛函具有普适收益。
- **参数效率与尺度扩展性突出**：仅 133M 参数的 W-Flow B/2（1.52 FID）即可超过 463M 参数的 Drifting Model L/2（1.54 FID）；规模扩展至 L/2（1.35）和 XL/2（1.29）后持续稳定下降，且在单卡 H100 上达到 77.88–107.76 img/s，比 250 步 SiT-XL/2 快 83.74×–115.87×，比同为 1.35 FID 的 LightningDiT-XL/2（1.14 img/s）快约 74×。
- **域迁移与不均衡模式覆盖优势显著**：在 FFHQ 512 维 ALAE 潜空间的「老年→青年」单步年龄迁移中，残差参数化 $f_\theta(z)=z+\mathcal{N}_\theta(z)$ 的 W-Flow 获得了更短的潜空间 $\ell_2$ 传输距离与更好的身份保持；在 95% 老年 + 5% 儿童人脸的极端不均衡 FFHQ 训练分布下，Drifting Model 随机采样的 100 张图中 0 张为儿童（少数模式完全坍塌），而 W-Flow 生成了 4 张儿童人脸，与真实 5% 占比高度吻合。

## 亮点与洞察
- **用显式 Euler + Stop-Gradient 绕开 JKO 内层优化**：传统 WGF 生成模型受困于 JKO 隐式步的极小极大双层求解，本文直接取 Sinkhorn 散度的显式一阶变分速度场，再用 stop-gradient 回归将多步粒子演化压缩进静态网络，既避开了对 OT 求解器反向传播，又保留了严格的最陡下降动力学解释。
- **把「排斥项」重塑为双批次独立自传输耦合**：看似微小的双批次采样改动，不仅优雅消除了单批次零代价自匹配和对角掩码的 $\mathcal{O}(1/B)$ 偏移，更打通了有限样本粒子系统向连续偏微分方程收敛的理论桥梁（Theorem 3.1）。
- **速度级 CFG 的跨散度统一视角**：通过 KL 散度下的 Proposition A.1 揭示「速度场差分 = 指数倾斜目标分布」，为非得分函数形式的 OT 速度场提供了严谨的 CFG 构造范式，思路可直接迁移至其他基于粒子或能量泛函的生成框架。
- **天然适配任意源分布的单步域迁移**：由于 WGF 不要求参考分布必须是高斯噪声，只需将源域数据设为 $p_{\mathrm{ref}}$ 并用零初始化残差网络参数化，就能自然得到接近最优传输短路径的单步图像翻译模型，在风格迁移、编辑和策略学习等任务上均有直接迁移价值。

## 局限与展望
- **任务与模态覆盖尚有限**：实验主要集中在 ImageNet 256×256 条件生成与 FFHQ 潜空间实验，尚未验证更高分辨率、开放词表文本到图像（T2I）或视频等多模态生成场景下的扩展性。
- **依赖预训练特征编码器**：大规模 ImageNet 训练仍高度依赖预训练 latent-MAE ResNet 特征编码器来定义语义传输空间，且特征编码器的选择与多层加权策略仍偏经验性，尚未做到端到端无外部特征器的像素/潜空间直接缩放。
- **理论分析与神经网络优化之间仍有鸿沟**：Theorem 3.1 证明的是有界支撑、正则条件下有限粒子 Euler 动力学的渐近收敛，并未刻画有限容量神经网络拟合误差、有限批量以及特征空间非线性映射带来的非凸优化动态。
- **大规模训练中的 Sinkhorn 迭代数细节待深入解释**：主实验表 5 显示 L/2 与 XL/2 实际仅用 $L=1$ 次 Sinkhorn 迭代（而消融实验 B/2 上 $L=10$ 明显优于 $L=1$），论文未详细剖析为何更大模型配合更大批量/更长训练时 $L=1$ 反而足够或更优，后续值得从计算-精度权衡与隐式正则化角度进一步探究。

## 相关工作与启发
- **vs Drifting Model (Deng et al., 2026)**：两者都用交互粒子速度场配合 stop-gradient 训练单步 DiT 生成器，但 Drifting Model 依赖启发式核吸引/排斥场、对角掩码与分布级线性 CFG，容易产生伪驻点和少数模式坍塌；W-Flow 用 Sinkhorn 散度 WGF 统一了动力学，改用双批次无偏自传输与速度级 CFG，在 ImageNet 上以不到三分之一训练 epoch 追平其最终 FID，最终将单步 SOTA 推进至 1.29。
- **vs 单步扩散/流匹配模型（MeanFlow / iMeanFlow / iCT / Shortcut）**：后者要么蒸馏多步教师，要么沿预设高斯扩散/直线插值路径强制轨迹自一致性，训练信号仍受限于迭代采样路径设计；W-Flow 彻底脱离预设加噪路径，直接在分布空间按能量泛函最陡下降演化，且可直接处理非高斯源分布的域迁移任务。
- **vs 传统 WGF / Sinkhorn GAN（JKO-Flow / Sinkhorn GAN）**：JKO 类方法每步需解内层对抗对偶问题难以扩展，Sinkhorn GAN 则需反向穿透迭代 Sinkhorn 求解器求梯度；W-Flow 通过重心投影闭式速度场与 stop-gradient 局部回归，首次将 WGF 范式无对抗、稳定地扩展到大规模 ImageNet 256×256 生成并达到领先画质。
- **vs 同期工作 Sinkhorn-Drifting (He et al., 2026)**：同期工作也探索了 Drifting Model 与 Sinkhorn 散度 WGF 的联系并分析统计近似误差；本文进一步给出了连续时间动力学收敛性证明，提出了双批次无偏估计与速度级 CFG，并完成了大规模 ImageNet 256×256 工程化验证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将去偏 Sinkhorn 散度 Wasserstein 梯度流、双批次无偏自传输与速度级 CFG 结合，为单步生成建立了清晰且摆脱预设扩散路径的新范式。
- 实验充分度: ⭐⭐⭐⭐☆ ImageNet 256×256 主实验、多维度消融、吞吐量实测及 FFHQ 域迁移/模式覆盖均很扎实，若补充 T2I 或像素空间无预训练编码器实验会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 从连续时间变分原理到离散粒子算法、理论收敛证明与工程实现层层递进，数学推导与直觉解释衔接自然。
- 价值: ⭐⭐⭐⭐⭐ 以 1-NFE 取得 1.29 FID 和近百倍推理加速，同时在模式覆盖与域迁移上展现本质优势，对高速生成模型与最优传输应用均有很高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)
- [\[NeurIPS 2026\] Beckmann Transport Models: From Autonomous Flows to One-Step Maps](../../NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)
- [\[ICML 2025\] Revisiting Diffusion Models: From Generative Pre-training to One-Step Generation](../../ICML2025/image_generation/revisiting_diffusion_models_from_generative_pre-training_to_one-step_generation.md)
- [\[ICLR 2026\] TwinFlow: Realizing One-step Generation on Large Models with Self-adversarial Flows](../../ICLR2026/image_generation/twinflow_realizing_one-step_generation_on_large_models_with_self-adversarial_flo.md)
- [\[ICLR 2027\] FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows](flowbender_feedback-aware_training_for_self-correcting_conditional_flows.md)

</div>

<!-- RELATED:END -->
