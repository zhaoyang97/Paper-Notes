---
title: >-
  [论文解读] Improved Training of Strong Stochastic Flow Maps
description: >-
  [ICLR 2027][图像生成][强随机流映射] 本文提出改进的强随机流映射（iSSFM），通过移位勒让德多项式表示布朗路径、基于 Wong–Zakai 近似的导数型 Eulerian 蒸馏目标（iMF）以及指数提升微调参数化，将预训练流模型转化为强随机流映射，在 ImageNet-256 的 4 NFE 采样上将 $\text{FD}_{\text{DINOv2}}$ 相对基线 SSFM 降低了约 3 倍（475.1 → 143.0）。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "强随机流映射"
  - "流匹配"
  - "移位勒让德多项式"
  - "Wong-Zakai 目标"
  - "指数积分器"
  - "少步采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Improved Training of Strong Stochastic Flow Maps

**会议**: ICLR 2027  
**arXiv**: [2610.29605](https://arxiv.org/abs/2610.29605)  
**OpenReview**: [https://openreview.net/forum?id=e972ELXH6t](https://openreview.net/forum?id=e972ELXH6t)  
**代码**: [https://github.com/zblasingame/improved-strong-stochastic-flow-maps](https://github.com/zblasingame/improved-strong-stochastic-flow-maps)  
**领域**: 图像生成  
**关键词**: 强随机流映射, 流匹配, 移位勒让德多项式, Wong-Zakai 目标, 指数积分器, 少步采样  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/](https://papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/)  

## 一句话总结
本文提出改进的强随机流映射（iSSFM），通过移位勒让德多项式表示布朗路径、基于 Wong–Zakai 近似的导数型 Eulerian 蒸馏目标（iMF）以及指数提升微调参数化，将预训练流模型转化为强随机流映射，在 ImageNet-256 的 4 NFE 采样上将 $\text{FD}_{\text{DINOv2}}$ 相对基线 SSFM 降低了约 3 倍（475.1 → 143.0）。

## 研究背景与动机
扩散模型与流匹配将生成过程刻画为神经 ODE 或神经 SDE，但标准数值积分往往需要数十至数百次函数评估（NFE）。确定性流映射（如 Consistency Models、MeanFlow、Decoupled MeanFlow）通过在训练期摊销 ODE 积分，实现了极少步高质量采样，其中表现最强的训练范式依赖流映射的时间导数（如 Eulerian / iMF 损失）。然而，在许多需要真实随机轨迹的任务（如轨迹级引导、费曼-卡茨校正器 FKC 或玻尔兹曼采样）中，仅匹配边缘分布的确定性映射或弱随机流映射是不够的，模型必须学习 SDE 的强解（Itô map），即给定同一条布朗运动实现时在路径层面保持一致。

现有强随机流映射（如 SSFM 与 Itô maps）在规模化训练上面临三重障碍。首先，布朗路径是无限维且处处不可微的粗糙对象，直接套用确定性流映射中高效的导数型 Eulerian 损失会遇到对布朗路径求时间导数的理论与实现死结，因此 SSFM 被迫退回到性能较弱的半群（semigroup）损失；而即使通过 Doss–Sussmann 变换规避路径求导，朴素 Eulerian 损失也会因为缺少路径级约束导致网络忽略高阶噪声系数。其次，不同布朗路径的有限维编码在局部高阶信息与区间复合律（Chen 关系）上差异巨大，全局 Karhunen–Loève 展开在任意子区间上缺乏闭式复合律且端点不对齐。最后，若想直接把大型预训练流匹配模型（如 DMF-XL/2+）微调为强随机流映射，等价 SDE 漂移项 $2u_t(x) - \frac{\dot\alpha_t}{\alpha_t}x$ 中多出的线性项不仅使方程刚性化、在 $t \to 0$ 时发散，也破坏了学生模型在对角线 $s=t$ 处与预训练教师的精确边界对齐。

本文针对上述障碍提炼出三条设计原则：选择具备高阶局部信息与闭式复合律的光滑路径基、设计迫使网络充分利用全部路径系数的导数型目标，以及构造消除线性刚性项并精确对齐预训练漂移的参数化。**核心 idea：用移位勒让德多项式构造布朗路径的光滑近似，把原本不可微的 SDE 转化为路径收敛的 Wong–Zakai 随机 ODE 从而解锁 Eulerian/iMF 导数损失，并借助指数积分器提升与闭式鞅参数化，低成本地将大型预训练流模型微调为强随机流映射（iSSFM）。**

## 方法详解

### 整体框架
iSSFM 的目标是将一个大型预训练确定性流模型（具体为从 SiT-XL/2+REPA 蒸馏得到的 DMF-XL/2+）微调为求解等价流匹配 SDE 的强随机流映射 $\Psi^\theta_{s,t}(x; \mathcal{I}_{s,t})$，使其能在极少步内沿给定布朗路径直接从时刻 $s$ 跳变至时刻 $t$。整个框架分为三个环环相扣的环节：首先用指数积分器将原始 SDE 提升到无线性项空间并构造闭式时间变换鞅；接着在任意区间 $[s,t]$ 上以移位勒让德多项式编码该鞅的高阶系数，通过 $(t-s)$ 门控残差注入解耦时间条件的 DiT 主干；最后利用该多项式近似构成的 Wong–Zakai 随机 ODE 驱动单次前向 JVP 的改进 MeanFlow（iMF）导数损失与对角漂移匹配损失联合微调 LoRA 适配器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入状态 x_s、时间 (s, t)<br/>与随机布朗实现 W"] --> B["指数提升与闭式鞅参数化<br/>消去线性刚性项并构造 M_alpha"]
    B --> C["移位勒让德路径表示<br/>提取 N 阶光滑系数并门控注入主干"]
    C --> D["解耦时间 DiT + LoRA<br/>预测区间平均漂移 u_{s,t}"]
    D --> E["Wong-Zakai iMF 导数目标<br/>固定路径前向 JVP 蒸馏全阶路径信息"]
    E --> F["强随机流映射输出 Psi_{s,t}<br/>支持少步采样与 FKC 增广采样"]
```

### 关键设计

**1. 指数提升与闭式鞅参数化：消除刚性线性项并精确对齐预训练流模型**

流匹配 ODE 对应的等价边缘 SDE 漂移为 $2u_t(X_t) - \frac{\dot\alpha_t}{\alpha_t}X_t$，其中的线性项 $\frac{\dot\alpha_t}{\alpha_t}X_t$ 在 $t \to 0$ 时发散且使 SDE 呈现刚性，导致预训练流模型 $u^\theta_t$ 无法在对角线 $s=t$ 处自然满足漂移边界条件。为此，本文引入积分因子 $\alpha_t$ 对 SDE 做指数提升，得到无线性项的动力学 $d[\alpha_t X_t] = 2\alpha_t u_t(X_t)\,dt + \alpha_t \nu_t\,dW_t$，并据此构造指数加权 Euler–Maruyama 形式的流映射：

$$\Psi^\theta_{s,t}(x; \mathcal{I}_{s,t}) = \frac{\alpha_s}{\alpha_t} x + \frac{2 \mathcal{A}_{s,t}}{\alpha_t} u^\theta_{s,t}(x; \mathcal{I}_{s,t}) + \frac{1}{\alpha_t}\left(W_{\langle M^\alpha\rangle_t} - W_{\langle M^\alpha\rangle_s}\right)$$

其中 $\mathcal{A}_{s,t} = \int_s^t \alpha_r\,dr$，而随机积分项 $M^\alpha_t = \int_{t_0}^t \alpha_r \nu_r\,dW_r$ 作为时间变换布朗运动，其二次变差 $\langle M^\alpha\rangle_t$ 对线性与保方差噪声调度均存在闭式解。这一设计带来三重收益：一是在对角线 $s=t$ 上，只要 $u^\theta_{t,t}(x;0)=u^\theta_t(x)$ 即可精确复原教师 SDE 漂移，配合 DMF 的解耦时间层（前 20 层输入 $s$、后 8 层输入 $t$）与秩 16 LoRA，初始化即严格对齐教师；二是直接针对时间变换鞅 $M^\alpha_t$ 构建路径系数，免去了 SSFM 额外学习扩散头或做数值求积的误差，也避免了不做指数提升直接用闭式鞅时因方差发散导致的训练崩溃；三是扩散项闭式已知，使对角线约束可直接采用瞬时漂移匹配损失，而非 SSFM 的小步 Euler–Maruyama 回归。

**2. 移位勒让德路径表示：兼顾高阶局部信息、闭式求导与任意区间复合**

要让神经网络感知区间 $[s,t]$ 上的完整随机路径，有限维表示需要同时具备高阶局部精度、闭式区间复合律以及光滑可微性。朴素布朗增量只含一阶信息；全局 Karhunen–Loève（KL）展开虽可正交分解路径，但系数依赖全局区间 $[0,1]$、缺乏局部 Chen 复合关系且截断后端点偏离真实 $W_t$。本文采用区间 $[s,t]$ 上的 $N$ 阶移位勒让德多项式展开 $W^{(N,s,t)}_{u,v}$ 来编码时间变换鞅（默认 $N=3$），其系数 $I^{(n)}_{s,t} \sim \mathcal{N}(0, \frac{t-s}{2n+1}I)$ 与加性噪声 SDE 随机泰勒展开中的时空 Lévy 面积一一对应，承载了二阶及以上的局部路径几何信息。

在此基础上，作者推导出移位勒让德系数在任意分割点 $u \in (s,t)$ 处的扩展 Chen 关系（推广了以往仅限中点的复合公式），以及路径对时间端点的闭式导数。在网络架构上，将 $N$ 个路径系数经共享的 PatchEmbed 编码后与输入 token 拼接，通过一个零初始化的轻量残差网络 $f_\theta$ 并乘以门控因子 $(t-s)$ 加回主干。该 $(t-s)$ 门控保证了 $s=t$ 时噪声注入严格归零，从而完全保留预训练模型的对角线表征。

**3. Wong–Zakai iMF 导数目标：解锁高效 Eulerian 蒸馏并强制利用全阶路径系数**

直接对粗糙布朗路径应用确定性流映射中最强的 Eulerian / iMF 导数损失会因 $\dot W_t$ 不存在而失效；若改用 Doss–Sussmann 变换转成 $Z$-空间随机 ODE，实验与理论均表明其 1-NFE 误差几乎不随系数阶数 $N$ 下降，说明该目标并未教会网络利用高阶路径信息。本文借助 Wong–Zakai 逼近思想，用光滑的 $N$ 阶移位勒让德多项式替代原始布朗路径，得到一族几乎必然路径收敛到原 SDE 的随机 ODE：$\dot X^{(N)}_r = b_r(X^{(N)}_r) + \nu_r \dot W^{(N,s,t)}_r$。

由于近似路径光滑可微，标准 Eulerian 残差得以直接成立，但需注意移位勒让德基依赖区间端点 $(s,t)$，移动端点会改变同一条固定曲线的系数表达。为此，作者引入固定路径导数 $\mathfrak{D}_s$，通过链式法则同时对显式时间与区间限制系数求导，在提升状态 $y = \alpha x$ 下将 iMF 损失写为回归目标 $2\alpha_s \text{sg}[u^{\text{teacher}}_s]$ 与预测复合量 $2\alpha_s u^\theta_{s,t} - 2\mathcal{A}_{s,t}\text{sg}[D_s u^\theta_{s,t}]$ 之间的误差，其中物质导数 $D_s u^\theta_{s,t}$ 沿提升光滑向量场 $2\alpha_s u^{\text{teacher}}_s + \dot M^{\alpha,(N)}_s$ 仅需单次前向模式 JVP 即可计算。因为 $\dot M^{\alpha,(N)}_s$ 显式依赖全部 $N$ 阶系数，该目标强制网络充分利用完整的路径表示。此外，该方法还能自然推广到增广状态 $(X_t, w_t) \in \mathbb{R}^d \oplus \mathbb{R}$，同步蒸馏粒子状态与费曼-卡茨校正器（FKC）的对数重要性权重增量，实现少步可校正采样。

### 损失函数 / 训练策略
ImageNet-256 实验从预训练的 DMF-XL/2+（SD-VAE $4\times 32\times 32$ 潜空间，线性调度 $\alpha_t=t, \sigma_t=1-t$）出发，冻结主干并在注意力、MLP 与 adaLN 层加入秩 16 的 LoRA 适配器。每个训练批次按 $p=0.75$ 与 $1-p=0.25$ 固定拆分给非对角蒸馏损失（Wong–Zakai iMF）与对角锚定损失（瞬时漂移匹配，教师为冻结 DMF-XL/2+ 的单次前向输出，已内置模型引导），总损失为 $p\mathcal{L}_{\text{distill}} + (1-p)\mathcal{L}_{\text{anchor}}$，并仿照 DMF 用基于 $(s,t)$ 随机傅里叶特征预测的学习对数方差 $l_{s,t}$ 进行逐样本自适应加权。区间采样满足 $t \sim \mathcal{U}[\epsilon+\delta, 1]$、$t-s \sim \mathcal{U}[\delta, t-\epsilon]$（$\epsilon=0.01, \delta=0.05$），类别标签以 0.1 概率置空。优化采用 AdamW（学习率 $10^{-4}$，无权重衰减，$\beta_1=0.9, \beta_2=0.95$，梯度裁剪 1.0，bf16 混合精度，等效 batch size 128），在单张 H100 NVL (94 GB) 上训练 100k 步，EMA 衰减率为 0.9999，并采用支持前向模式 JVP 的 Triton 注意力核加速计算。

## 实验关键数据

### 主实验
在 ImageNet-256（50k 样本，类别均衡）上，将本文的 iSSFM 与基线 SSFM、仅加改进参数化的 SSFM（半群损失）以及预训练教师 SiT-XL/2+REPA 的 SDE 采样进行对比（表 3 与表 5）：

| 模型 | NFE | FID (↓) | $\text{FD}_{\text{DINOv2}}$ (↓) | ImageReward (↑) | PickScore (↑) | HPSv2.1 (↑) |
|------|-----|---------|---------------------------------|-----------------|---------------|-------------|
| SSFM (McCallum et al. 2026) | 4 | 31.00 | 475.1 | -0.872 | 19.33 | 0.2031 |
| SSFM + 改进参数化 | 4 | 14.67 | 288.1 | -0.683 | 19.75 | 0.2060 |
| **iSSFM (本文)** | **4** | **5.96** | **143.0** | **-0.453** | **19.99** | **0.2143** |
| SSFM (McCallum et al. 2026) | 8 | 11.09 | 229.1 | -0.493 | 19.78 | 0.2177 |
| SSFM + 改进参数化 | 8 | 4.15 | 128.2 | -0.366 | 20.15 | 0.2218 |
| **iSSFM (本文)** | **8** | **2.37** | **75.2** | **-0.219** | **20.35** | **0.2282** |
| SSFM (McCallum et al. 2026) | 16 | 4.82 | 135.6 | -0.312 | 20.04 | 0.2253 |
| SSFM + 改进参数化 | 16 | 2.03 | 70.8 | -0.189 | 20.40 | 0.2317 |
| **iSSFM (本文)** | **16** | **2.07** | **55.1** | **-0.127** | **20.49** | **0.2346** |
| SiT-XL/2+REPA 教师 (SDE) | 85 | 3.65 | 88.5 | -0.193 | 20.205 | 0.2316 |
| SiT-XL/2+REPA 教师 (SDE) | 170 | 1.77 | 60.1 | -0.126 | 20.388 | 0.2342 |

在 4 NFE 下，iSSFM 的 $\text{FD}_{\text{DINOv2}}$ 达到 143.0，相对 SSFM（475.1）降低约 3.3 倍，基本追平 16-NFE SSFM（135.6）；在 16 NFE 下，iSSFM 的 $\text{FD}_{\text{DINOv2}}$ 降至 55.1，优于 170-NFE 的原始教师 SDE 采样（60.1），实现了约 10 倍以上的采样加速。

### 消融实验
参数化逐步消融（ImageNet-256，均使用半群损失与 $N=3$ 移位勒让德系数，表 1）：

| 配置 | 4-NFE FID (↓) | 16-NFE FID (↓) | 4-NFE $\text{FD}_{\text{DINOv2}}$ (↓) | 16-NFE $\text{FD}_{\text{DINOv2}}$ (↓) | 说明 |
|------|---------------|----------------|---------------------------------------|----------------------------------------|------|
| SSFM 基线 | 31.00 | 4.82 | 475.1 | 135.6 | 非提升 SDE + 学习扩散头 |
| + 指数提升 | 28.15 | 3.16 | 447.4 | 104.0 | 消去刚性线性项，高 NFE 改善明显 |
| + 闭式鞅 | 18.33 | 2.98 | 301.6 | 72.6 | 免去扩散头与数值求积，带来最大单步增益 |
| + 瞬时漂移匹配 | 14.67 | 2.03 | 288.1 | 70.8 | 替换小步 EM 回归，进一步压低 FID |

蒸馏目标与路径表示预筛选（ImageNet-256，4 NFE 最佳活检点 FID-50k，表 2）：

| 损失目标 | 路径表示 | 4-NFE FID (↓) | 说明 |
|----------|----------|---------------|------|
| Semigroup | Shifted Legendre | 14.68 | 强路径自洽但分布质量受限 |
| Semigroup | Global KL + inc. | 24.92 | 全局 KL 表示明显劣于移位勒让德 |
| dESD (离散 Eulerian) | Shifted Legendre | 15.95 | 大规模场景下略逊于半群损失 |
| dLSD (离散 Lagrangian) | Shifted Legendre | 23.81 | 拉格朗日方向误差更大 |
| WZ-LMD (拉格朗日) | Shifted Legendre | 214.91 | 训练极不稳定，坍缩为模糊均值图 |
| **WZ-iMF (本文)** | **Shifted Legendre** | **6.75** | 显著领先其余所有目标 |

### 关键发现
- **改进参数化与 Wong–Zakai iMF 损失各自贡献约 1.5× 与 2× 的质量提升**：在 4 NFE 以上，仅替换参数化即可将 $\text{FD}_{\text{DINOv2}}$ 相对 SSFM 压低约 1.5 倍，再将半群损失换为 Wong–Zakai iMF 又进一步压低约 2 倍，叠加得到约 3 倍的总提升。
- **指数提升是闭式鞅得以稳定训练的前提**：若不做指数提升而直接使用闭式鞅，原始 SDE 的随机积分方差发散，导致数值精度崩溃并迅速发散为纯噪声；先做指数提升后才能稳定引入闭式鞅与瞬时漂移匹配。
- **损失函数决定网络是否真正利用高阶路径系数**：在 1D 非线性 SDE 玩具实验中，Doss–Sussmann 目标在 $N$ 从 1 增至 4 时 1-NFE 强误差几乎不变（比值约 1.00×），说明网络忽略了高阶系数；而 Wong–Zakai iMF 的误差随 $N$ 增大显著下降（8.5× 改善），对路径信息最为敏感。
- **分布质量与强路径自洽存在权衡**：在 ImageNet-256 强自洽检验（与自身 32 步解的潜空间 MSE）中，iSSFM 与半群版均随步数增加收敛至 0（弱随机基线则不收敛），证明两者都满足强解性质；不过半群损失在强路径自洽误差上略优于 iSSFM，代价是生成质量大幅落后。
- **少步 FKC 增广采样可行性**：在 2D 40-Gaussian 退火（$\beta=3$）任务中，传统扩散 SDE 在 4–12 NFE 直接发散，而增广 iSSFM 在 4 NFE 即可稳定采样，结合 25% 截断的 FKC 后在 TV、W1、W2、MMD 上均取得改进（能量距离因重尾权重方差略有上升）。

## 亮点与洞察
- **用光滑多项式把不可微 SDE 桥接回成熟 ODE 蒸馏生态**：与其绕开导数型损失，不如通过移位勒让德展开将 SDE 转化为路径收敛的 Wong–Zakai 随机 ODE，从而直接复用确定性流映射领域最强的 iMF 目标，同时靠固定路径导数保证梯度严格作用在全阶系数上。
- **指数提升一举打通“微调对齐”与“闭式鞅数值稳定”两个瓶颈**：传统观点往往只把指数积分器当作加速数值求解的技巧，本文发现它同时消除了预训练流模型在对角线处无法匹配 SDE 漂移的结构性障碍，并让时间变换鞅的二次变差在常见调度下免于发散。
- **强流映射使轨迹级统计量（如 FKC 权重）可被联合蒸馏**：将粒子状态与路径积分权重拼进同一个增广强随机流映射中，为玻尔兹曼采样、模型退火、专家乘积与测试时引导提供了一条少步无偏采样的通用思路，可直接迁移到分子构象或蛋白质设计等随机采样场景。

## 局限与展望
- **与顶尖确定性少步流映射仍有差距**：作者坦承尽管 iSSFM 相对既有强随机流映射提升巨大，但其在极少步（尤其是 1–2 NFE，如 1-NFE FID 111.61、2-NFE FID 53.11）上的绝对图像质量仍落后于纯确定性少步模型，说明在单步内同时吸收随机路径分布与图像细节依然极具挑战。
- **布朗系数注入方式尚较朴素**：目前仅通过共享 PatchEmbed 拼接加零初始化残差把 $N$ 个路径系数注入网络首层，作者未发现更高效的多尺度或跨层调制架构；探索更适合高阶噪声系数的条件注入机制（如时间-路径联合注意力或分层注入）是值得推进的方向。
- **高维场景下的 FKC 权重方差与可扩展性未充分验证**：FKC 增广实验目前仅在 2D 40-Gaussian 合成分布上验证，且无截断时重尾重要性权重会拉高能量距离方差；将其扩展到高维图像或分子空间仍需结合更稳健的权重正则化或自适应重采样策略。

## 相关工作与启发
- **vs SSFM (McCallum et al., 2026)**：SSFM 首次提出用移位勒让德多项式与半群损失训练强随机流映射，但从头训练、需额外学习扩散头且受限于半群损失的表达效率；本文保留移位勒让德基，补齐任意分割点 Chen 关系与固定路径导数，通过指数提升、闭式鞅与 Wong–Zakai iMF 将 ImageNet-256 4-NFE $\text{FD}_{\text{DINOv2}}$ 降低约 3 倍。
- **vs Itô Maps (Pan et al., 2026)**：Itô Maps 使用全局 Karhunen–Loève 系数加局部增量编码布朗路径，并用数值求积处理随机积分，同时指出朴素 Eulerian 损失缺乏路径约束；本文证明全局 KL 在多步下显著弱于移位勒让德基，并用 Wong–Zakai 随机 ODE 解决了 Eulerian 损失的病态性。
- **vs Decoupled MeanFlow (Lee et al., 2026)**：DMF 通过解耦时间条件把预训练确定性流模型微调为确定性流映射，但只适用于无随机项的 ODE；本文通过指数提升消去 SDE 线性刚性项并加 $(t-s)$ 门控噪声注入，成功将 DMF 微调范式推广到强随机流映射。
- **vs 弱随机流映射（Diamond Maps / Meta Flow Maps）**：弱随机流映射仅学习条件转移分布的弱等价，难以支撑依赖单条轨迹积分的算法；本文的强随机流映射在路径层面保持自洽，从而能够直接耦合 FKC 等轨迹级重要性重加权方法。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将移位勒让德展开、Wong–Zakai 导数目标与指数提升微调有机结合，系统性解决了强随机流映射难以规模化训练的核心难题。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖 2D/1D 玩具机制验证、ImageNet-256 完整参数化与损失消融及 40-Gaussian FKC 应用，但 1–2 NFE 表现及高维 FKC 实验仍有拓展空间。
- 写作质量: ⭐⭐⭐⭐⭐ 三条设计原则层层递进，正文直觉清晰，附录对扩展 Chen 关系、Wong–Zakai 收敛界与指数提升推导严谨完备。
- 价值: ⭐⭐⭐⭐⭐ 首次展示了将大型预训练流模型高效微调为强随机流映射的实用配方，为少步随机采样与轨迹级推理时校正打开了大门。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Decoupled MeanFlow: Turning Flow Models into Flow Maps for Accelerated Sampling](../../ICLR2026/image_generation/decoupled_meanflow_turning_flow_models_into_flow_maps_for_accelerated_sampling.md)
- [\[ICCV 2025\] Improved Noise Schedule for Diffusion Training](../../ICCV2025/image_generation/improved_noise_schedule_for_diffusion_training.md)
- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)
- [\[NeurIPS 2025\] Improved Training Technique for Shortcut Models (iSM)](../../NeurIPS2025/image_generation/improved_training_technique_for_shortcut_models.md)
- [\[ICLR 2026\] Generalised Flow Maps for Few-Step Generative Modelling on Riemannian Manifolds](../../ICLR2026/image_generation/generalised_flow_maps_for_few-step_generative_modelling_on_riemannian_manifolds.md)

</div>

<!-- RELATED:END -->
