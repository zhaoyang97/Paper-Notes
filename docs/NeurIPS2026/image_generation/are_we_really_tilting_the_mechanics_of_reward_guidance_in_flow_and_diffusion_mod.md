---
title: >-
  [论文解读] Are we really tilting? The mechanics of reward guidance in flow and diffusion models
description: >-
  [NeurIPS 2026][图像生成][奖励引导] 本文在理论上揭示了扩散与流模型奖励引导中“奖励黑客（reward hacking）”与模态选择失效的根本原因在于有限粒子插件（plug-in）对 Doob $h$-函数的有偏近似，进而提出零额外开销的闭式奖励阻尼调度消除模态内坍缩，并阐明 Best-of-$n$ 采样在跨模态选择中的补偿作用。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "奖励引导"
  - "流匹配与扩散模型"
  - "奖励黑客"
  - "Doob h-变换"
  - "奖励阻尼调度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Are we really tilting? The mechanics of reward guidance in flow and diffusion models

**会议**: NeurIPS 2026  
**arXiv**: [2606.02884](https://arxiv.org/abs/2606.02884)  
**代码**: [https://github.com/sanjitdp/reward-guidance](https://github.com/sanjitdp/reward-guidance)  
**领域**: 图像生成  
**关键词**: 奖励引导, 流匹配与扩散模型, 奖励黑客, Doob h-变换, 奖励阻尼调度  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/](https://papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/)  

## 一句话总结
本文在理论上揭示了扩散与流模型奖励引导中“奖励黑客（reward hacking）”与模态选择失效的根本原因在于有限粒子插件（plug-in）对 Doob $h$-函数的有偏近似，进而提出零额外开销的闭式奖励阻尼调度消除模态内坍缩，并阐明 Best-of-$n$ 采样在跨模态选择中的补偿作用。

## 研究背景与动机
流匹配与扩散模型在文生图、分子构象与蛋白质设计中已经成为主流生成范式。在实际应用中，我们往往不满足于仅从预训练分布 $\rho_1(x)$ 采样，而是希望在推理阶段利用奖励函数 $r(x)$ 将分布引导至奖励倾斜测度（reward-tilted measure）$\tilde{\rho}_1(x) \propto \rho_1(x) e^{\lambda r(x)}$。理论上，随机插值框架下的 Doob $h$-变换可以通过在引导 ODE 中引入价值函数梯度 $\nabla \log h_t(x)$（其中 $h_t(x) = \mathbb{E}[e^{\lambda r(X_1)} \mid X_t = x]$）实现精确采样。然而在实践中，随着引导强度 $\lambda$ 增大，生成样本极易出现“奖励黑客（reward hacking）”现象——过度迎合奖励指标而严重背离基础分布的真实度，同时经验上常见的 Best-of-$n$ 采样为何能显著改善引导效果也缺乏严格解释。

此前工作大多将奖励黑客归咎于神经网络奖励模型的脆弱性或扩散模型训练的隐式偏置。但这无法解释一个核心矛盾：即便在分布完全已知、奖励函数极其平滑理想（如高斯或高斯混合分布配二次奖励）的设定下，现有的实用奖励引导算法依然会严重偏离真实的奖励倾斜分布。问题的根源究竟出在哪里？

本文切入的视角是剖析理想 Doob $h$-变换与实际推理算法之间的近似鸿沟：由于真实条件期望 $h_t(x)$ 无法精确求解，GLASS flow 或 Diamond map 等实用方法普遍采用 $k$ 个条件采样粒子构造插件估计器 $\hat{h}_t^{(k)}(x) = \frac{1}{k}\sum_{i=1}^k e^{\lambda r(X_1^{(i)})}$，并在对数变换后求导。**核心 idea：证明有限粒子插件估计的对数非线性变换会系统性引入“模态内均值过冲与方差指数坍缩”以及“跨模态远距吸引力缺失”两大机理缺陷，进而推导零额外计算成本的闭式时变奖励阻尼调度（reward damping schedule）精确修正模态内偏差，并联合 Best-of-$n$ 采样补齐跨模态选择能力。**

## 方法详解

### 整体框架
本文围绕基于随机插值（stochastic interpolants）与 Doob $h$-变换的推理期奖励引导管线展开分析与修正。给定预训练速度场 $b_t(x)$ 与无记忆噪声调度 $\sigma_t = \sqrt{2(1-t)/t}\,I_d$，常规算法在每个推理时间步从条件后验 $p_{1|t}(\cdot \mid x)$ 采样 $k$ 个前瞻（lookahead）粒子构造插件引导流，但这会引发模态内过度集中与模态间失明。本文通过解析对比精确 Doob $h$-变换与有限粒子插件流，构建了“时变奖励阻尼 + 多轨迹 Best-of-$n$ 筛选”的双层修正框架：在单条轨迹内部用时变阻尼系数 $\lambda_t$ 替代常数 $\lambda$ 消除方差坍缩，在外部通过 $n$ 条独立初始化的阻尼引导轨迹进行終端奖励优选以恢复高奖励模态权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始高斯噪声 x_0 与奖励函数 r(x)"] --> B["有限粒子插件流偏差剖析<br/>条件后验采样 k 个前瞻粒子"]
    B --> C["跨模态选择失效与Best-of-n补偿<br/>独立演化 n 条种子轨迹抵抗零梯度陷阱"]
    C --> D["闭式时变奖励阻尼调度<br/>按时间步缩放引导强度修正协方差坍缩"]
    D --> E["逼近真实奖励倾斜分布的生成样本 x_1"]
```

### 关键设计

**1. 有限粒子插件流偏差剖析：揭示模态内均值过冲与协方差指数坍缩**

现有方法通常认为有限粒子插件估计 $\hat{h}_t^{(k)}(x)$ 的问题仅在于蒙特卡洛方差，但本文证明当 ODE 求解器步长趋于零时，离散欧拉轨迹会依概率一致收敛到确定性的“插件流（plug-in flow）”，其引导漂移项等于条件期望 $u_t^{(k)}(x) = \mathbb{E}[\nabla \log \hat{h}_t^{(k)}(X_t) \mid X_t = x]$。在单模态高斯分布 $\mathcal{N}(\mu, \Sigma)$ 与二次奖励 $r(x) = -\lVert x - a \rVert_2^2$ 下，精确 Doob $h$-变换的引导项包含条件协方差矩阵求逆因子 $(I_d + 2\lambda \Sigma_{1|t})^{-1}$；然而当 $k=1$ 时，对数与指数在求导前直接抵消，$\nabla \log \hat{h}_t^{(1)}(x)$ 退化为对单粒子采样终点直接求梯度，完全丢失了条件协方差惩罚项。

这一缺失导致终端分布在特征方向（特征值 $\sigma > 0$，记 $x = \lambda \sigma$）上产生严重畸变：精确倾斜分布的均值拉拽系数为有理递增的 $\frac{2x}{1+2x}$、终端方差为多项式衰减的 $\frac{\sigma}{1+2x}$；而 $k=1$ 插件流的均值拉拽系数变为 $\sqrt{\pi x}e^{-x}\operatorname{erfi}(\sqrt{x})$（在 $x \approx 0.854$ 处超过 1 产生均值过冲），且终端协方差按 $\sigma e^{-2x}$ 发生指数级坍缩。更关键的是，本文证明在 $\infty$-Wasserstein 距离下，$k$ 粒子插件流与单粒子插件流的终端分布差距满足：

$$W_{\infty}(\tilde{\rho}_1^{(k)}, \tilde{\rho}_1^{(1)}) \lesssim \sqrt{\log k}$$

这意味着单纯增加粒子数 $k$ 只能以对数速率缓解奖励黑客，要消除模态内坍缩需要指数级数量的粒子，在计算上完全不可行。

**2. 跨模态选择失效与Best-of-n补偿：利用多初始种子跨越远距模态梯度盲区**

在多模态高斯混合分布 $\sum_{i=1}^m \pi_i \mathcal{N}(\mu_i, \Sigma_i)$ 下，精确 Doob $h$-变换的引导项是各模态引导向量的加权和，其中第 $i$ 个模态的权重正比于 $\pi_i \rho_{it}(x) h_{it}(x)$。因为 $h_{it}(x)$ 含有对奖励的指数积分，即便某个高奖励模态距离当前状态 $x$ 很远，只要其奖励足够高，就能产生指数级放大的远距吸引力将轨迹拉向该模态。相反，在 $k=1$ 插件流中，引导项变为 $u_t^{(1)}(x) = -2\lambda \mathbb{E}[\nabla \bar{X}_1(x)^{\top}(\bar{X}_1(x) - a)]$，奖励信号仅通过条件采样终点与目标的线性位移进入梯度；由于从当前点出发的条件采样粒子大概率留在当前模态内，远处高奖励模态对雅可比期望的贡献几乎为零。

当面对对称双模态分布 $\frac{1}{2}\mathcal{N}(\mu, \sigma^2) + \frac{1}{2}\mathcal{N}(-\mu, \sigma^2)$ 与阶跃指示奖励 $r(x) = -R\mathbf{1}_{x<0}$ 时，因为奖励梯度几乎处处为零，任何有限 $k$ 的插件流都会退化为无引导流，命中最优正模态的概率恒为 $1/2$（而真实倾斜分布以 $(1+e^{-\lambda R})^{-1}$ 指数趋近于 1）。在此机制下，跨模态重加权实际上只能依赖初始噪声种子的落点：独立运行 $n$ 条有限 $k$ 插件轨迹并取终端奖励最高者（Best-of-$n$），能将命中高奖励模态的概率提升至 $1 - 2^{-n}$，从理论上阐明了 Best-of-$n$ 采样弥补插件估计模态选择盲区的核心作用。

**3. 闭式时变奖励阻尼调度：零额外算力精确对齐单模态解析倾斜分布**

既然增加粒子数 $k$ 代价高昂且收敛极慢，而减小常数 $\lambda$ 或改用非无记忆噪声调度（non-memoryless schedule，存在初始价值函数偏差 $\Psi \succ 0$）又被证明在数学上无法同时对齐真实倾斜分布的均值与方差，本文直接从单模态各向同性高斯分布 $\mathcal{N}(\mu, \sigma^2 I_d)$ 的精确引导项与 $k=1$ 插件引导项之比入手，推导出闭式时变奖励阻尼调度（reward damping schedule）。具体而言，在时间步 $t \in [0, 1]$，精确引导项相较于 $k=1$ 插件流多出了缩放因子 $(1 + 2\lambda \Sigma_{1|t})^{-1}$，其中条件方差为 $\Sigma_{1|t} = \frac{(1-t)^2 \sigma^2}{(1-t)^2 + t^2 \sigma^2} I_d$。因此只需将固定引导强度 $\lambda$ 替换为如下随时间单调递增的阻尼调度：

$$\lambda_t = \frac{\lambda}{1 + 2\lambda \sigma_{\mathrm{damp}}^2 \frac{(1-t)^2}{(1-t)^2 + t^2 \sigma_{\mathrm{damp}}^2}}$$

在采样早期（$t \to 0$），后验不确定性大，插件估计器的激进偏差最严重，$\lambda_t$ 自动压低引导强度以防止均值过冲和早期方差坍缩；随着 $t \to 1$ 样本逐渐清晰，$\lambda_t$ 平滑恢复至目标 $\lambda$。在图像生成等协方差未知的复杂场景中，将 $\sigma_{\mathrm{damp}} > 0$ 作为单一可调超参数（$\sigma_{\mathrm{damp}} = 0$ 退化为常数 $\lambda$），即可在不增加任何前瞻粒子计算开销（相比 $k=8$ 节省 8 倍算力）的前提下消除模态内奖励黑客。

### 损失函数 / 训练策略
本文属于推理期（inference-time）引导机制研究，无需对生成模型进行微调。对于合成实验中的 2D 棋盘格基准，基础速度场 $b_t$ 使用 4 层 256 维隐藏层的 MLP（GELU 激活），通过标准线性插值流匹配目标 $I_t = (1-t)\epsilon + t X_1$ 训练 $5 \times 10^5$ 步（Adam 优化器，学习率 $10^{-3}$ 余弦退火，batch size 4096，EMA 衰减率 0.9999）。在文生图实验中，直接使用预训练的 12B 参数 `FLUX.1-dev` 模型（分辨率 $512 \times 512$，28 步推理），利用 5 步内部迭代的 Diamond map 采样条件后验 $(X_1 \mid X_t = x)$，并在前 5 个满足 $\sigma_t \le 0.9$ 的外部步上施加归一化后的插件引导梯度与奖励阻尼调度 $\lambda_t$。

## 实验关键数据

### 主实验
本文在 2D 棋盘格分布（18 个均匀填充方格，高斯凸起奖励 $r(x) = \exp(-\lVert x - c \rVert_2^2 / (2\sigma_r^2))$，$\lambda=10$，每种设置采样 5000 个点）以及 `FLUX.1-dev` 文生图模态选择任务（使用 `Qwen2.5-VL-3B` 评估霓虹灯文字“ECLIPSE”是否清晰可读，报告 VLM 判定概率 $\mathrm{sigmoid}(\log p(\text{Yes}) - \log p(\text{No}))$）上进行了定量评估：

| 数据集 / 任务 | 方法配置 | 关键指标 1 | 关键指标 2 | 结果说明 |
|---|---|---|---|---|
| 2D Checkerboard ($\lambda=10$) | Analytic tilt（精确倾斜真值） | 平均奖励: $0.914 \pm 0.003$ | 协方差迹: $0.457 \pm 0.021$ | 拒绝采样获得的理想目标分布基准 |
| 2D Checkerboard ($\lambda=10$) | Plug-in ($k=1$) | 平均奖励: $0.764 \pm 0.004$ | 协方差迹: $1.930 \pm 0.048$ | 无法吸引远端模态，样本散落低奖励区 |
| 2D Checkerboard ($\lambda=10$) | Plug-in ($k=8$) | 平均奖励: $0.804 \pm 0.007$ | 协方差迹: $1.397 \pm 0.068$ | 8 倍算力仅带来微弱奖励提升 |
| 2D Checkerboard ($\lambda=10$) | Best-of-$4$ ($k=1$, 无阻尼) | 平均奖励: $0.978 \pm 0.002$ | 协方差迹: $0.107 \pm 0.010$ | 跨模态选择成功，但模态内方差严重坍缩 |
| 2D Checkerboard ($\lambda=10$) | **Best-of-$4$, $\sigma_{\mathrm{damp}}=0.2$（本文）** | **平均奖励: $0.920 \pm 0.004$** | **协方差迹: $0.429 \pm 0.022$** | **同时对齐真实倾斜分布的均值与协方差迹** |
| FLUX.1 (ECLIPSE DINER) | Unguided（无引导基线） | $n=1$ 概率: $0.781 \pm 0.074$ | $n=16$ 概率: $0.904 \pm 0.008$ | 无引导基础模型生成文字质量 |
| FLUX.1 (ECLIPSE DINER) | Naive Guided ($k=1, \lambda=100$) | $n=1$ 概率: $0.626 \pm 0.104$ | $n=16$ 概率: $0.901 \pm 0.037$ | 严重奖励黑客导致 $n=1$ 性能低于无引导 |
| FLUX.1 (ECLIPSE DINER) | Guided ($k=8, \lambda=50$) | $n=1$ 概率: $0.776 \pm 0.070$ | $n=16$ 概率: $0.910 \pm 0.024$ | 单张耗时 37–76 秒（$k=1$ 仅 11–23 秒） |
| FLUX.1 (ECLIPSE DINER) | **Guided Damped ($\sigma_{\mathrm{damp}}=0.1$, 本文)** | **$n=1$ 概率: $0.826 \pm 0.029$** | **$n=16$ 概率: $0.914 \pm 0.018$** | **以 1/8 粒子开销在所有 $n$ 下全面领先** |

### 消融实验
针对 1D 对称高斯混合分布 $\frac{1}{2}\mathcal{N}(5, 1) + \frac{1}{2}\mathcal{N}(-5, 1)$ 在阶跃奖励 $r(x) = \mathbf{1}_{x \ge 0}$（$\lambda=5.0$，$M=1000$ 组）下的跨模态选择概率 $\tilde{p}_n^{(1)}$ 验证，以及 `FLUX.1-dev` 在不同奖励函数下的定性/定量消融对比如下：

| 实验设置 / 采样规模 | $n=1$ | $n=2$ | $n=4$ | $n=8$ | $n=16$ | 说明 |
|---|---|---|---|---|---|---|
| 1D GMM 阶跃奖励：理论预测 $1 - (1/2)^n$ | $0.500$ | $0.750$ | $0.938$ | $0.996$ | $1.000$ | 定理 6 给出的闭式理论曲线 |
| 1D GMM 阶跃奖励：实测插件流 $\tilde{p}_n^{(1)}$ | $0.506 \pm 0.032$ | $0.740 \pm 0.028$ | $0.931 \pm 0.016$ | $0.996 \pm 0.004$ | $1.000 \pm 0.000$ | 实验与理论吻合，证实单轨迹无模态选择能力 |
| FLUX.1 ECLIPSE：Unguided | $0.781 \pm 0.074$ | $0.857 \pm 0.032$ | $0.885 \pm 0.021$ | $0.899 \pm 0.014$ | $0.904 \pm 0.008$ | 随 Best-of-$n$ 增大稳步提升 |
| FLUX.1 ECLIPSE：Naive Guided ($k=1$) | $0.626 \pm 0.104$ | $0.761 \pm 0.081$ | $0.840 \pm 0.054$ | $0.879 \pm 0.041$ | $0.901 \pm 0.037$ | 未加阻尼时模态内黑客拖累整体得分 |
| FLUX.1 ECLIPSE：Guided ($k=8$) | $0.776 \pm 0.070$ | $0.851 \pm 0.033$ | $0.881 \pm 0.022$ | $0.897 \pm 0.020$ | $0.910 \pm 0.024$ | 增加粒子数仅能部分恢复至 Unguided 水平 |
| **FLUX.1 ECLIPSE：Guided Damped（本文）** | **$0.826 \pm 0.029$** | **$0.863 \pm 0.024$** | **$0.887 \pm 0.022$** | **$0.904 \pm 0.020$** | **$0.914 \pm 0.018$** | **阻尼抑制模态内畸变，配合 Best-of-$n$ 最优** |

### 关键发现
- **插件偏差与奖励复杂度无关，多粒子扩展存在对数瓶颈**：无论是在双阱非二次奖励、非各向同性高斯混合，还是在 FLUX.1 的区域亮度、蓝色通道、ImageReward 人类偏好奖励下，朴素 $k=1$ 引导都会抹除画面主体（如为提高右上角亮度抹掉焊工、为提高蓝色抹掉狐狸橙色毛发和画家蜡烛、无视立体模型分割约束）。将粒子数增至 $k=8$ 生成耗时翻了约 3.3 倍，但缓解效果远不如零额外开销的奖励阻尼调度（$\sigma_{\mathrm{damp}} \in [0.05, 0.15]$）。
- **阻尼调度与 Best-of-$n$ 各司其职、互不可替**：在 2D 棋盘格实验中，单纯使用 Best-of-$4$ 虽然能把平均奖励从 $0.764$ 拉高到 $0.978$，但协方差迹暴跌至 $0.107$（远低于真值 $0.457$），说明样本在被选中的模态内发生了坍缩；加上 $\sigma_{\mathrm{damp}}=0.2$ 的奖励阻尼后，平均奖励（$0.920$）与协方差迹（$0.429$）同时逼近解析真值（$0.914$ 与 $0.457$）。
- **确定性流图引导（FMRG）存在同源缺陷与 $\sigma=\pi^2$ 相变**：附录证明直接对概率流 ODE 终点反传梯度的 FMRG 同样是单终点代理，虽然不会产生均值过冲，但终端协方差以 $\sigma e^{-2\pi\lambda\sqrt{\sigma}}$ 指数收缩，且当 $\sigma < \pi^2$ 时比 $k=1$ 插件流坍缩得更加剧烈，同时由于系数失配无法通过标量阻尼调度修复。

## 亮点与洞察
- **颠覆性的归因视角**：打破了“奖励黑客源于神经网络奖励模型漏洞”的传统认知，证明即便在最理想的高斯先验与二次奖励下，对 Doob $h$-函数先做有限样本平均再取 $\nabla \log$ 的插件近似本身就会制造指数级的方差坍缩与均值过冲。
- **$\sqrt{\log k}$ 极值集中不等式的巧妙运用**：在证明 $W_\infty$ 距离上界时，作者将多粒子插件梯度的 softmax 加权残差转化为标准高斯投影的极值期望 $\mathbb{E}[\max_{1\le i\le k}\langle v, \epsilon^{(i)}\rangle] \le \sqrt{2\log k}$，干净利落地解释了为什么暴力增加粒子数 $k$ 救不了奖励引导。
- **即插即用的零成本阻尼公式**：推导出的时变调度 $\lambda_t$ 只依赖单一阻尼超参 $\sigma_{\mathrm{damp}}$，无需修改采样器内循环或增加网络前向次数，可直接迁移到任何基于 Tweedie 公式、GLASS flow 或流图前瞻的扩散/流模型对齐管线中。

## 局限与展望
- **理论假设的边界**：闭式偏差公式与阻尼调度 $\lambda_t$ 是在高斯/高斯混合分布、二次奖励函数以及无记忆噪声调度（memoryless schedule）下严格推导的；对于高度非高斯流形和高度非线性的语义奖励，标量 $\sigma_{\mathrm{damp}}$ 只能提供各向同性的近似校正。
- **FMRG 无法直接套用标量阻尼**：如作者在附录 E 所证，确定性流图奖励引导（FMRG）在 $(x - t\mu)$ 与 $(\mu - a)$ 两项上的偏差系数不一致，任何标量时间调度 $\lambda_t$ 都无法同时对齐均值与方差，需要设计矩阵级或状态依赖的校正项。
- **未来方向**：可将插件偏差分析推广至非二次奖励与一般强化学习 KL 正则化采样问题，并将奖励阻尼调度应用于偏好微调（如基于价值的 RL 微调）、受控分子生成及蛋白质结构优化等下游任务。

## 相关工作与启发
- **vs 渐近一致性理论（Potaptchik et al.）**: 后者证明了当粒子数 $k \to \infty$ 时 Doob $h$-变换的插件估计器收敛于精确引导；本文则补齐了最关键的非渐近有限样本拼图，证明有限 $k$ 下存在系统性激进偏差且按 $\sqrt{\log k}$ 极慢收敛，从而解释了实践中 $k$ 较小时的崩溃现象。
- **vs 流图奖励引导（FMRG, Huang et al.）**: FMRG 绕过随机扩散，直接沿确定性概率流 ODE 将终端奖励梯度反传至当前步；本文证明 FMRG 与 $k=1$ 插件流在代数结构上同属“单终点代理”，同样丧失了远距模态选择能力且在 $\sigma < \pi^2$ 时产生更剧烈的模态内方差坍缩。
- **vs 经验性 CFG 权重调度（Wang et al.）**: 以往工作通过大量实验发现单调递增的引导权重在无分类器引导（CFG）中表现优异；本文从 Doob $h$-变换的后验方差演化出发，为这类早弱晚强的单调递增调度提供了严格的闭式数学解释。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从有限粒子插件近似的数学机理层面严格导出奖励黑客与模态失明，并给出 $\sqrt{\log k}$ 水stein距离界与闭式阻尼解。
- 实验充分度: ⭐⭐⭐⭐ 涵盖高斯混合、2D 棋盘格精确分布对标以及 12B 参数 FLUX.1-dev 在多种解析/神经网络/VLM 奖励下的验证，理论与实证闭环紧密。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进极其清晰，从现象提问到单模态定理、多模态定理再到零成本修正方案，数学推导严谨且直觉解释透彻。
- 价值: ⭐⭐⭐⭐⭐ 揭示了推理期奖励引导的核心痛点，所提阻尼调度无需额外算力即可大幅改善生成质量，对扩散与流模型对齐具有广泛指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[NeurIPS 2026\] Hierarchical Variational Policies for Reward-Guided Diffusion](https://papernotes.org/NeurIPS2026/image_generation/hierarchical_variational_policies_for_reward_guided_diffusion/)
- [\[ICLR 2026\] Sample Reward Soups: Query-efficient Multi-Reward Guidance for Text-to-Image Diffusion Models](../../ICLR2026/image_generation/sample_reward_soups_query-efficient_multi-reward_guidance_for_text-to-image_diff.md)
- [\[NeurIPS 2026\] Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)
- [\[ECCV 2026\] Momentum Guidance: Plug-and-Play Guidance for Flow Models](https://papernotes.org/ECCV2026/image_generation/momentum_guidance_plug-and-play_guidance_for_flow_models/)

</div>

<!-- RELATED:END -->
