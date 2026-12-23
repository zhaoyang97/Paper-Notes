---
title: >-
  [论文解读] Are we really tilting? The mechanics of reward guidance in flow and diffusion models
description: >-
  [NeurIPS 2026][图像生成][扩散模型] 针对流匹配与扩散模型在测试阶段做奖励引导（Reward Guidance）时频发的“奖励黑客攻击”（Reward Hacking）现象，本文首次从理论上证明其根本根源在于实践中广泛采用的有限粒子插件式（Plug-in）估计器偏差，由此提出计算开销为零的闭式奖励阻尼调度（Reward Damping Schedule）修正单模内方差崩塌与均值过冲，并阐明最佳N采样（Best-of-N）在跨模态选择中的互补机制。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型"
  - "流匹配"
  - "奖励引导"
  - "奖励黑客攻击"
  - "最佳N采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Are we really tilting? The mechanics of reward guidance in flow and diffusion models

**会议**: NeurIPS 2026  
**arXiv**: [2606.02884](https://arxiv.org/abs/2606.02884)  
**代码**: [https://github.com/sanjitdp/reward-guidance](https://github.com/sanjitdp/reward-guidance)  
**领域**: 图像生成  
**关键词**: 扩散模型, 流匹配, 奖励引导, 奖励黑客攻击, 最佳N采样  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/)  

## 一句话总结
针对流匹配与扩散模型在测试阶段做奖励引导（Reward Guidance）时频发的“奖励黑客攻击”（Reward Hacking）现象，本文首次从理论上证明其根本根源在于实践中广泛采用的有限粒子插件式（Plug-in）估计器偏差，由此提出计算开销为零的闭式奖励阻尼调度（Reward Damping Schedule）修正单模内方差崩塌与均值过冲，并阐明最佳N采样（Best-of-N）在跨模态选择中的互补机制。

## 研究背景与动机
流匹配与扩散生成模型已经成为高保真图像生成、分子对接与蛋白质结构设计等前沿领域的核心范式。然而在众多下游场景中，直接从预训练模型学到的无偏数据分布中采样往往难以满足特定优化目标；研究者通常希望在测试阶段（无需重新微调模型）施加外部奖励信号（如文本图像对齐分数、分子结合亲和力或人类偏好打分），从奖励倾斜测度（Reward-Tilted Measure）中抽取高分样本。理论上，基于随机插值与 Doob $h$-变换（Doob $h$-transform）的值函数引导为该问题提供了严格的最优控制与统计力学保障。

然而在实际部署中，现有奖励引导算法极易遭遇严重的“奖励黑客攻击”（Reward Hacking）：随着引导尺度放大，生成轨迹过度拟合奖励函数而严重牺牲真实数据分布的保真度，导致图像过度饱和、结构畸变或关键语义元素被强行抹除。以往文献往往凭经验将此类现象归咎于神经网络奖励模型本身的脆弱性、过拟合或生成模型训练时的归纳偏差，却忽视了引导算法本身的数学近似误差。另一方面，工业界与学术界常经验性地引入最佳N采样（Best-of-$N$）来挽救生成质量，但缺乏严密的理论机制解释其为何有效。

这种理论与经验脱节的核心矛盾在于：由于真实的 Doob $h$-函数包含高维后验期望而无法解析求解，几乎所有实用的引导算法（如 GLASS、Diamond maps、FMRG）都不得不采用基于有限个粒子（甚至单粒子 $k=1$）的插件式（Plug-in）估计器。**本文的核心 idea 是：即便在最基础的高斯目标与二次奖励设定下，有限粒子插件估计器也会在闭式解下不可避免地诱发两大失效机理——单模态内的过激引导（均值过冲与方差指数级坍缩）以及跨模态间长程吸引力完全丧失；通过理论推导出的零额外计算闭式奖励阻尼调度（Reward Damping）可精确消除单模态偏差，而最佳N采样则在机制上对偶补偿了跨模态选择能力的缺失。**

## 方法详解

### 整体框架
在基于随机插值（Stochastic Interpolants）与流匹配的概率流框架中，数据样本通过积分流模型速度场 $\dot{x}_t = b_t(x_t)$ 生成。针对目标奖励倾斜分布 $\tilde{\rho}_1(x) \propto \rho_1(x) e^{\lambda r(x)}$，精确的 Doob $h$-变换要求在漂移项中加入引导梯度 $\frac{1}{2}(\sigma_t \sigma_t^\top) \nabla \log h_t(x)$，其中值函数 $h_t(x) = \mathbb{E}[e^{\lambda r(X_1)} \mid X_t=x]$。实际方法采用 $k$ 个粒子的经验平均 $\hat{h}_t^{(k)}(x) = \frac{1}{k}\sum_{i=1}^k e^{\lambda r(X_1^{(i)})}$ 来近似。本文首先通过鞅大数定律证明当步长趋近于 0 时连续欧拉轨迹收敛至确定性的插件流（Plug-in Flow）；接着建立单模态与多模态的解析动力学，并构建闭式阻尼修正与采样策略。

整个分析与修正方案的系统流程如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：预训练流模型速度场与奖励函数"] --> B["插件流估计偏差分析<br/>单模态均值过冲与方差指数级坍缩"]
    B --> C["跨模态长程吸引缺失证明<br/>插件流梯度局域化导致模态选择失效"]
    C --> D["单模态修正：闭式奖励阻尼调度<br/>时变缩放因子修正单粒子方差坍缩"]
    D --> E["跨模态补偿：最佳N种子采样<br/>独立多次轨迹重采高奖励模态"]
    E --> F["输出：逼近真实奖励倾斜测度的生成样本"]
```

### 关键设计

**1. 插件流偏差理论：解析刻画单模态内的过激引导与指数收缩**

针对高斯目标分布 $\rho_1 = \mathcal{N}(\mu, \Sigma)$ 与二次奖励 $r(x) = -\|x-a\|_2^2$，在无记忆噪声调度（Memoryless Noise Schedule $\sigma_t = \sqrt{2(1-t)/t} I_d$）下，真实解析倾斜测度应为平滑收缩的高斯分布 $\tilde{x}_1 \sim \mathcal{N}(\mu - 2\lambda\Sigma(I_d+2\lambda\Sigma)^{-1}(\mu-a), \Sigma(I_d+2\lambda\Sigma)^{-1})$。然而，当步长趋于 0 时，由有限粒子插件估计器驱动的连续轨迹收敛至确定性的插件流漂移 $u_t^{(1)}(x) = -2\lambda t \Sigma \Sigma_t^{-1}(\mu_{1|t}(x) - a)$。本文在闭式解下证明，单粒子插件流最终生成的终端分布协方差并非有理衰减，而是呈现灾难性的指数级塌缩：

$$\Sigma^{(1)} = \Sigma \exp(-2\lambda\Sigma)$$

而在拉力均值算子方面，其特征值沿特征方向呈现为 $\lambda_v(T_{\mathrm{pull}}^{(1)}) = \sqrt{\pi x} e^{-x} \operatorname{erfi}(\sqrt{x})$（其中 $x=\lambda\sigma$），在 $x \approx 0.854$ 处甚至会异常突破 1，诱发严重的“均值过冲”（Mean Overshoot）。更关键的是，定理 3 证明了在无穷维 Wasserstein 距离下，$W_\infty(\tilde{\rho}_1^{(k)}, \tilde{\rho}_1^{(1)}) \lesssim \sqrt{\log k}$，这意味着若想单纯依赖增加粒子数 $k$ 来解决单模态内的过冲和塌缩，所需的粒子计算量随精度呈指数级爆炸，在实践中不可承受。

**2. 闭式奖励阻尼调度：零额外计算消除单模态过度拟合**

为在实际 $k=1$ 插件流下消除上述单模态偏差，本文直接反解使得插件流协方差与均值精确匹配真实解析倾斜的高斯动力学。针对各向同性高斯假设 $\rho_1 = \mathcal{N}(\mu, \sigma^2 I_d)$，提出将固定的奖励比例系数 $\lambda$ 替换为显式依赖时间步 $t$ 与尺度参数 $\sigma_{\mathrm{damp}}$ 的闭式时变调度函数 $\lambda_t$。该调度使引导项在扩散前中期保持适度推力，而在后期抑制过度收紧，使终端协方差与均值完美复原解析倾斜分布。在非各向同性或复杂生成模型（如高维 Text-to-Image）中，$\sigma_{\mathrm{damp}}$ 被作为无需重训的单标量超参数（$\sigma_{\mathrm{damp}}=0$ 退化为朴素恒定 $\lambda$），彻底摆脱多粒子 lookahead 的高昂算力成本。

$$\lambda_t = \frac{\lambda}{(1 + 2\lambda \sigma_{\mathrm{damp}}^2 (1-t))^2}$$

**3. 模态选择失效证明与最佳N采样的互补机制**

在拓展至多模态高斯混合分布 $\sum_{i=1}^m \pi_i \mathcal{N}(\mu_i, \Sigma_i)$ 时，精确的 Doob $h$-变换通过非局域分量权重 $w_{it} \propto \pi_i \rho_{it}(x) h_{it}(x)$ 施加强大的长程指数吸引力，能自发将轨迹从低奖励模态“拉动”至遥远的高奖励模态。相反，插件估计器的引导项直接由经验采样点 $\bar{X}_1(x)$ 处的梯度确定：$u_t^{(1)}(x) = -2\lambda \mathbb{E}[\nabla\bar{X}_1(x)^\top (\bar{X}_1(x)-a)]$。由于流积分后验样本 $\bar{X}_1(x)$ 几乎全部局限于初始点所在的当前模态内部，导致对远端高奖励模态的梯度信号完全衰减为零，插件流完全丧失了远距离跳模选择的能力。对此，定理 6 证明在对称双峰与阶梯奖励下，无论引导尺度多大，插件流选中正确模态的概率恒为 $1/2$；而运行 $n$ 次独立初始种子的轨迹并挑选最高奖励的 Best-of-$N$ 策略，其正确模态选择概率严格以 $1 - 2^{-n}$ 指数级收敛至 1。由此明确了机制分工：时变阻尼负责校正“模态内部”的方差与均值几何形状，而最佳N采样则在宏观上决定“落入哪个高奖励模态”。

## 实验关键数据

### 主实验
论文在二维棋盘格（Checkerboard，18个离散模态分布，高斯凸包奖励）以及最先进的 120 亿参数文本生成图像模型 FLUX.1-dev 上进行了系统验证。对于 FLUX.1，涵盖像素级掩码亮度奖励、纯度偏色奖励（Blueness）、人类偏好打分（ImageReward），以及基于 Qwen2.5-VL-3B 的视觉语言模型（VLM）条件判别奖励。

在 2D 棋盘格实验中，对比不同方法在固定引导尺度 $\lambda=10$ 下与真实拒绝采样获得的解析倾斜（Analytic Tilt）的吻合程度：

| 方法 | 平均奖励（Mean Reward $\uparrow$） | 协方差迹（Cov. Trace $\approx 0.457$） | 模态选择与保真度评估 |
|---|---|---|---|
| 解析倾斜（Analytic Tilt 基准） | $0.914 \pm 0.003$ | $0.457 \pm 0.021$ | 理想目标分布，平衡奖励与真实多样性 |
| 插件估计（Plug-in, $k=1$） | $0.764 \pm 0.004$ | $1.930 \pm 0.048$ | 模态选择失效，样本散落在低奖励模态 |
| 插件估计（Plug-in, $k=8$） | $0.804 \pm 0.007$ | $1.397 \pm 0.068$ | 耗费 $8\times$ 计算量，模态选择提升微弱 |
| Best-of-2 ($k=1$) | $0.914 \pm 0.003$ | $0.520 \pm 0.026$ | 奖励与解析基准一致，协方差分布非常接近 |
| Best-of-4 ($k=1$, 无阻尼) | $0.978 \pm 0.002$ | $0.107 \pm 0.010$ | 出现单模内过度浓缩与方差崩塌（奖励黑客） |
| **Best-of-4 + 奖励阻尼 ($\sigma_{\mathrm{damp}}=0.2$)** | $\mathbf{0.920 \pm 0.004}$ | $\mathbf{0.429 \pm 0.022}$ | **同时克服模态选择失效与方差塌缩，完美复现真实倾斜** |

在 FLUX.1-dev（512×512 分辨率，28步生成，采用 Diamond map 做后验 lookahead）结合 Qwen2.5-VL 判别“ECLIPSE DINER”霓虹招牌清晰度的实验中，量化 VLM 识别置信度随 Best-of-$N$ 的变化：

| 采样机制 | $n=1$ | $n=2$ | $n=4$ | $n=8$ | $n=16$ |
|---|---|---|---|---|---|
| 无引导基线（Unguided） | $0.781 \pm 0.074$ | $0.857 \pm 0.032$ | $0.885 \pm 0.021$ | $0.899 \pm 0.014$ | $0.904 \pm 0.008$ |
| 朴素插件引导（Guided, $k=1$） | $0.626 \pm 0.104$ | $0.761 \pm 0.081$ | $0.840 \pm 0.054$ | $0.879 \pm 0.041$ | $0.901 \pm 0.037$ |
| 多粒子插件引导（Guided, $k=8$） | $0.776 \pm 0.070$ | $0.851 \pm 0.033$ | $0.881 \pm 0.022$ | $0.897 \pm 0.020$ | $0.910 \pm 0.024$ |
| **本文阻尼引导（Guided Damped）** | $\mathbf{0.826 \pm 0.029}$ | $\mathbf{0.863 \pm 0.024}$ | $\mathbf{0.887 \pm 0.022}$ | $\mathbf{0.904 \pm 0.020}$ | $\mathbf{0.914 \pm 0.018}$ |

### 消融实验
针对阶梯函数奖励（$r(x)=\mathbf{1}_{x\ge 0}$）驱动的对称 1D 双峰高斯混合分布，检验定理 6 预测的模态命中概率与理论 $1-(1/2)^n$ 的契合度：

| 候选数 $n$ | 理论选择概率 $1-(1/2)^n$ | 插件流实际经验概率 $\tilde{p}_n^{(1)}$ | 说明 |
|---|---|---|---|
| $n=1$ | 0.500 | $0.506 \pm 0.032$ | 插件引导在几乎处处零梯度下完全退化为随机各半 |
| $n=2$ | 0.750 | $0.740 \pm 0.028$ | Best-of-2 快速消除一半错误模态 |
| $n=4$ | 0.938 | $0.931 \pm 0.016$ | 显著抑制负模态采样 |
| $n=8$ | 0.996 | $0.996 \pm 0.004$ | 经验值与理论值精确契合到千分位 |
| $n=16$ | 1.000 | $1.000 \pm 0.000$ | 彻底实现确定性高奖励模态锁定 |

### 关键发现
- **纯粹放大粒子数收益递减严重**：定理 3 阐明的 $\sqrt{\log k}$ 收敛上界在实验中完全兑现。在 FLUX.1 生成中，$k=8$ 耗费了 $3.5\times$ 至 $8\times$ 的生成延迟，但对 ImageReward 与像素偏色攻击的缓解效果甚至不及零算力开销的单参数奖励阻尼调度。
- **视觉定性评测中的黑客攻击修复**：在 FLUX.1 真实生成中，针对局部高亮奖励，朴素引导选择直接擦除画中的“焊接工”以强行使背景泛白，而阻尼调度成功保留了复杂的焊接工主体；针对 ImageReward，“考古学家”提示词下朴素引导生成畸变无刷的怪诞人物，而阻尼引导生成自然写实的持刷考古场景。
- **流图奖励引导（FMRG）的等价性**：附录深入对比了确定性 FMRG 与随机插件流，证明两者本质均属于单端点代理，由于同样受制于未引导雅可比矩阵，FMRG 在高斯目标下同样表现出协方差指数级衰缩（虽然没有均值过冲），且完全不具备长程跨模态选择能力。

## 亮点与洞察
- 首次从严密的随机分析与常微分方程动力学角度，确立了“奖励黑客攻击”不仅仅源于经验奖励模型的缺陷，即使面对完美定义的二次奖励，连续扩散插件估计器内部的离散化与经验平均本身也会诱发指数级收缩。
- 提出的奖励阻尼公式具有极简的闭式形式，不引入任何梯度反传或粒子模拟开销，只需给引导尺度套上一层单参数时变衰减，便直接切中病灶。
- 清晰厘清了“阻尼调度”与“Best-of-$N$”的分工界限——前者修模态内部几何形状（避免方差过密），后者修多模态空间选择（跨越低概率势垒），两者结合形成了测试期扩散模型奖励对齐的低成本闭环基石。

## 局限与展望
- 核心闭式推导依赖于高斯/高斯混合分布、二次奖励函数以及无记忆（Memoryless）噪声调度的数学假设；对于非高斯、非凸的复杂高度病态流形，阻尼调度依赖于单标量 $\sigma_{\mathrm{damp}}$ 的经验网格搜索。
- 尽管最佳N采样弥补了模态选择缺陷，但其本质是拒绝采样变体，当高奖励模态的数据先验概率极度微弱时，所需候选数 $N$ 仍将成倍增加。
- 未来有望将这一插件偏差修正理论推广至强化学习中的策略迭代引导、基于能量约束的蛋白质/药物分子定向进化生成中。

## 相关工作与启发
- **vs GLASS / Diamond maps (Holderrieth et al., 2026)**：GLASS 和 Diamond maps 引入粒子模拟或随机流图来逼近 Doob $h$-函数，但均未意识到有限粒子在数学机制上必然导致协方差坍塌和均值过冲；本文提出的阻尼调度可直接作为此类方法即插即用的轻量修正层。
- **vs FMRG (Huang et al., 2026)**：FMRG 采用反向传播确定性 ODE 端点梯度，本文在附录证明其在跨模态选择上与插件流具有相同的退化机理，并证明了其在不同方差尺度下的黑客攻击交错现象。
- **vs 分类器自由引导调度（Wang et al., 2024）**：以往调度工作多凭经验尝试单调衰减曲线；本文从消除高斯目标插件偏差的第一性原理出发，严格给出了平方反比形式的闭式阻尼衰减律。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从严密解析角度剥离出引导扩散中插件估计器的理论缺陷，推导优雅深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 从1D解析玩具、2D棋盘格覆盖到12B参数的 FLUX.1 与多模态判别大模型，定性定量均高度自洽。
- 写作质量: ⭐⭐⭐⭐⭐ 数学表达极为精炼，逻辑层次分明，理论与实证环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为解决图像/多模态生成模型在测试期偏好对齐中的崩溃问题提供了理论基石与极具实用价值的零成本修正方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[NeurIPS 2026\] Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)
- [\[NeurIPS 2026\] Hierarchical Variational Policies for Reward-Guided Diffusion](https://papernotes.org/NeurIPS2026/image_generation/hierarchical_variational_policies_for_reward_guided_diffusion/)
- [\[NeurIPS 2026\] Align & Invert: Solving Inverse Problems with Diffusion and Flow-based Models via Representation Alignment](https://papernotes.org/NeurIPS2026/image_generation/align_invert_solving_inverse_problems_with_diffusion_and_flow-based_models_via_r/)
- [\[NeurIPS 2026\] Preconditioned Flow Matching](preconditioned_flow_matching.md)

</div>

<!-- RELATED:END -->
