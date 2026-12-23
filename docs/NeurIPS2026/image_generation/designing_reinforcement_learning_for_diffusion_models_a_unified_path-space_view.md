---
title: >-
  [论文解读] Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View
description: >-
  [NeurIPS 2026][图像生成][扩散模型强化学习] 本文从连续时间路径空间重要性采样与价值梯度方差缩减出发，将扩散模型逆向轨迹策略梯度（如 Flow-GRPO）与前向加噪匹配（如 AWM、DiffusionNFT）统一到单一五参数设计空间中，并提出复用组内轨迹的多样本 KDE 价值梯度估计器与尺度有界权重准则，在 SD3.5-Medium 与 Qwen-Image 上实现了显著更快的 RL 收敛速度与更高奖励。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型强化学习"
  - "流匹配后训练"
  - "路径空间重要性采样"
  - "价值梯度方差缩减"
  - "核密度估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View

**会议**: NeurIPS 2026  
**arXiv**: [2608.14430](https://arxiv.org/abs/2608.14430)  
**领域**: 图像生成  
**关键词**: 扩散模型强化学习, 流匹配后训练, 路径空间重要性采样, 价值梯度方差缩减, 核密度估计  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view/](https://papernotes.org/NeurIPS2026/image_generation/designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view/)  

## 一句话总结
本文从连续时间路径空间重要性采样与价值梯度方差缩减出发，将扩散模型逆向轨迹策略梯度（如 Flow-GRPO）与前向加噪匹配（如 AWM、DiffusionNFT）统一到单一五参数设计空间中，并提出复用组内轨迹的多样本 KDE 价值梯度估计器与尺度有界权重准则，在 SD3.5-Medium 与 Qwen-Image 上实现了显著更快的 RL 收敛速度与更高奖励。

## 研究背景与动机
强化学习（RL）后训练是将预训练扩散与流匹配（Flow Matching, FM）视觉生成模型对齐到人类美学偏好、图文组合准确性或 OCR 文字渲染等不可微/黑盒奖励的主流手段。然而，当前扩散模型 RL 算法高度碎片化，演化出了两条表面上截然不同的技术路线：一类是以 Flow-GRPO、Dance-GRPO、GRPO-Guard 和 TempFlow-GRPO 为代表的逆向轨迹方法，它们将逆向采样随机微分方程（SDE）做 Euler-Maruyama 离散化，把每个去噪步视为高斯转移并计算逐步似然比来执行 PPO/GRPO 更新；另一类是以 AWM 和 DiffusionNFT 为代表的前向匹配方法，完全绕开逆向采样似然，直接对采样出的干净图像评估奖励后沿前向加噪路径构造带优势权重的流匹配回归损失。

这两类方法写出的损失函数在代数结构上毫无相似之处，且前向匹配方法在实证训练效率上往往大幅领先于逆向轨迹方法，但学界始终缺乏统一的理论视角来回答一个根本问题：为什么绕开逆向轨迹似然的前向加噪回归能等价于策略梯度优化？两者之间的巨大收敛差距究竟源于底层 RL 原理的不同，还是仅仅源于梯度估计方差与时间步权重的差异？由于缺乏统一框架，现有改进大多停留在启发式地拼接裁剪规则、分支采样或特制正则项上。

本文从连续时间随机微分方程的测度论视角直接攻克这一障碍：尽管单条扩散路径测度没有封闭密度，但共享相同扩散系数的两个采样 SDE 路径测度之间存在由 Girsanov 定理给出的显式似然比。作者证明，逆向轨迹方法中的随机 Itô 积分探索项可以通过鞅的交叉变差恒等式等价转化为确定性的价值函数梯度内积，从而桥接了逆向策略梯度与前向流匹配目标。**核心 idea：通过路径空间重要性采样与鞅方差缩减定理将现有扩散 RL 算法统一为“离策略二次正则 + 在策略价值梯度内积”的通用模板，揭示逆向与前向方法的性能鸿沟本质上是价值梯度估计的方差缩减效应，并在此统一设计空间下提出零额外采样开销的多样本核密度估计（KDE）价值梯度估计器与尺度有界时间步权重族。**

## 方法详解

### 整体框架
本文方法围绕连续时间流匹配采样 SDE 展开：给定提示词 $c$，基线采样策略（提议分布 $q$，漂移场为 $\mathbf{v}_{\text{old}}$）生成一组共 $G$ 条逆向去噪轨迹 $\{\mathbf{x}_{[0:1]}^i\}_{i=1}^G$，在干净端点 $\mathbf{x}_0^i$ 上评估黑盒奖励并计算组内归一化优势 $A(\mathbf{x}_0^i, c)$。随后，方法无需额外调用去噪网络做重加噪前向传播，而是直接在这组轨迹上依次通过路径空间重要性采样与价值梯度方差缩减、组内多样本 KDE 价值梯度估计，以及尺度有界在策略与离策略权重分配三个核心模块构造统一目标函数，反向传播更新可训练速度场 $\mathbf{v}_\theta$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词 c 与旧策略 Flow-SDE<br/>采样 G 条轨迹并计算组优势 A"] --> B["路径空间重要性采样与价值梯度方差缩减<br/>Girsanov 似然比 + Itô 积分转确定性内积"]
    B --> C["组内多样本 KDE 价值梯度估计<br/>复用 G 个端点做流匹配高斯核加权"]
    C --> D["尺度有界在策略与离策略权重分配<br/>消除 t→0 奇异性并施加单指数权重族"]
    D --> E["统一路径空间损失反向传播<br/>更新扩散速度场参数 θ"]
```

### 关键设计

**1. 路径空间重要性采样与价值梯度方差缩减：用确定性价值梯度等价替换高方差随机 Itô 积分**

扩散模型直接应用策略梯度的核心障碍在于边缘分布 $p_\theta(\mathbf{x}_0 \mid c)$ 与单条连续轨迹测度均无显式密度。本文观察到，只要当前策略 $p_\theta$、参考策略 $p_{\text{ref}}$ 与提议分布 $q$ 采用具有相同噪声调度 $\eta_t$ 的逆向采样 SDE，就可以利用 Girsanov 定理写出 $p_\theta$ 相对于 $q$ 的对数路径似然比 $M_1(\theta) = \log \frac{p_\theta(\mathbf{x}_{[0:1]}, c)}{q(\mathbf{x}_{[0:1]}, c)}$。在 PPO 小步长或裁剪信任域假设 $\exp(M_1(\theta^-)) \approx 1$ 下，策略梯度目标可分解为两项：一项是优势加权的布朗运动增量随机 Itô 积分（对应 Flow-GRPO 的噪声探索信号），另一项是速度场残差 $\Delta \mathbf{v}_\theta := \mathbf{v}_\theta - \mathbf{v}_{\text{base}}$ 的二次正则项。然而，随机 Itô 积分项的方差极大（实测其方差是确定性估计的 $13.8$ 倍），严重拖慢收敛。为此，作者定义中间状态价值函数 $V_t(\mathbf{x}, c) := \mathbb{E}_q[A(\mathbf{x}_0, c) \mid \mathbf{x}_t = \mathbf{x}]$，结合 Kolmogorov 后向方程与 Itô 乘积法则计算价值鞅与随机积分鞅的交叉变差，证明随机积分项在期望意义下严格等价于速度场残差与价值梯度 $\nabla_{\mathbf{x}_t} V_t$ 的确定性内积（定理 2）：

$$-\mathcal{L}^{\text{policy}}(\theta, c) =_\theta \mathbb{E}_q \left[ \int_0^1 \left( (1+\eta_t) \Delta \mathbf{v}_\theta(\mathbf{x}_t, t) \cdot \nabla_{\mathbf{x}_t} V_t(\mathbf{x}_t, c) + A(\mathbf{x}_0, c) \tilde{w}_t \|\Delta \mathbf{v}_\theta(\mathbf{x}_t, t)\|^2 \right) \mathrm{d}t \right]$$

进一步利用贝叶斯公式展开 $\nabla_{\mathbf{x}_t} V_t$，在逆向过程恰好为前向加噪时间反转（$\eta_t \equiv 1$）时，单样本确定性价值梯度估计器简化为 $\widehat{\nabla V}_t^{\text{det}}(\mathbf{x}_t, c) = -\frac{1-t}{t} A(\mathbf{x}_0, c)(\mathbf{v}(\mathbf{x}_t, \mathbf{x}_0) - \mathbf{v}_{\text{old}}(\mathbf{x}_t, t))$，其中 $\mathbf{v}(\mathbf{x}_t, \mathbf{x}_0) = (\mathbf{x}_t - \mathbf{x}_0)/t$ 为流匹配条件速度。将其与离策略权重 $\hat{w}_1(A, t)$、在策略权重 $\hat{w}_2(t)$ 抽象为自由旋钮后，即得到统一的五旋钮设计空间模板（公式 18）：

$$-\mathcal{L}^{\text{unified}}(\theta, c) = \mathbb{E}_q \left[ \int_0^1 \left( \hat{w}_1(A, t) \|\Delta \mathbf{v}_\theta(\mathbf{x}_t, t)\|^2 + \hat{w}_2(t) \Delta \mathbf{v}_\theta(\mathbf{x}_t, t) \cdot \widehat{\nabla V}_t(\mathbf{x}_t, c) \right) \mathrm{d}t \right]$$

在这一模板下，Flow-GRPO、GRPO-Guard、TempFlow-GRPO 对应选用布朗增量单样本随机估计器 $\widehat{\nabla V}_t^{\text{sto}}$，而 AWM 与 DiffusionNFT 则精确对应选用上述单样本确定性估计器 $\widehat{\nabla V}_t^{\text{det}}$ 并配以特定权重。这从数学上证明了前向匹配与逆向轨迹策略梯度遵循完全相同的 RL 原理，前者的优势首先来自从随机积分到确定性价值梯度的方差缩减。

**2. 组内多样本 KDE 价值梯度估计：零额外模型前向开销的 Rao-Blackwell 方差缩减**

梳理统一设计空间可以发现，无论是 GRPO 系列的随机估计器还是 AWM/DiffusionNFT 的确定性估计器，在每个轨迹点 $\mathbf{x}_t$ 上都只用了单样本蒙特卡洛估计（仅依赖当前单条轨迹自身的端点 $\mathbf{x}_0$），因此各自承受了完整的单样本条件方差；单纯增大 GRPO 组大小 $G$ 只能平均不同轨迹间的梯度，无法降低每个 $\mathbf{x}_t$ 处价值梯度目标的条件方差。若从条件分布 $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ 额外独立采样 $K$ 个终点又会带来 $K$ 倍采样开销。本文巧妙地复用了计算组相对优势时已经收集好的同组 $G$ 条轨迹端点 $\{(\mathbf{x}_0^i, \mathbf{x}_t^i)\}_{i=1}^G$：对于查询状态 $\mathbf{x}_t$，利用与流匹配前向转移似然 $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; (1-t)\mathbf{x}_0, t^2 \mathbf{I})$ 匹配的高斯核对组内全部 $G$ 个干净端点做 Nadaraya-Watson 核密度加权平均，构造出多样本 KDE 价值梯度估计器：

$$\widehat{\nabla V}_t^{\text{KDE}}(\mathbf{x}_t, c) := -\frac{1-t}{t} \cdot \frac{\sum_{i=1}^G K(\mathbf{x}_t, \mathbf{x}_0^i) A(\mathbf{x}_0^i, c) \big(\mathbf{v}(\mathbf{x}_t, \mathbf{x}_0^i) - \mathbf{v}_{\text{old}}(\mathbf{x}_t, t)\big)}{\sum_{i=1}^G K(\mathbf{x}_t, \mathbf{x}_0^i)}$$

其中核函数定义为 $K(\mathbf{x}_t, \mathbf{x}_0) := \exp\left(-\frac{\|\mathbf{x}_t - (1-t)\mathbf{x}_0\|^2}{2 h t^2}\right)$，$h$ 为核带宽超参数。由于查询状态 $\mathbf{x}_t^j$ 自身对应的锚点终点 $\mathbf{x}_0^j$ 严格服从真实后验 $q(\mathbf{x}_0 \mid \mathbf{x}_t^j)$，其余 $G-1$ 个端点独立服从先验边缘分布，作者在命题 4 中利用对称重标号与 Rao-Blackwell 定理严格证明：当 $h=1$ 时，$\widehat{\nabla V}_t^{\text{KDE}}$ 是真实价值梯度的无偏估计，且其条件方差严格小于单样本确定性估计器 $\widehat{\nabla V}_t^{\text{det}}$（实测进一步降低 $67.5\%$ 方差）。在实际高维潜空间（如 $d=65,536$）中，$h=1$ 会使核权重在相邻去噪步间剧烈跳变；适度调大带宽（设为 $h = d/2000 = 32.768$）能够以极小的偏差代价（平方偏差占 MSE 比例低于 $2\%$）换取沿轨迹平滑变化的价值梯度目标，同时完全省去了 DiffusionNFT 对重加噪状态做旧策略前向评估的额外网络开销。

**3. 尺度有界在策略与离策略权重分配：消除时间步奇异性并分离噪声端探索与干净端锚定**

实证表明，仅将随机估计器替换为确定性估计器但保留原始推导继承的权重（公式 17），训练依然会崩溃（图 1a 蓝线）。本文通过检查统一模板中在策略更新步长 $\hat{w}_2(t)\widehat{\nabla V}_t \Delta t$ 与离策略二次正则项 $\hat{w}_1(A, t)\|\Delta \mathbf{v}_\theta\|^2 \Delta t$ 随时间 $t \in [0, 1]$ 的尺度行为，提炼出“尺度有界准则（Scale-Bounded Principle）”：两项的有效逐步系数在整个时间区间 $t \in [0, 1]$ 及离散化尺度下必须保持一致有界，既不能在特定时间步发散放大梯度方差，也不能在需要信号处消失。按此准则审视现有方法，Flow-GRPO 的在策略有效项正比于 $\sqrt{(1-t)\Delta t / (2\eta_t t)}$，离策略项正比于 $A(1-t)\Delta t/t$，两者在接近干净图像的 $t \to 0$ 处均发生奇异发散，这直接解释了其在离策略更新下的不稳定性；而表现优异的 GRPO-Guard、AWM 与 DiffusionNFT 均恰好使有效乘积抵消了估计器自带的缩放因子 $s(t)$，从而在 $t \in [0, 1]$ 上有界。基于此，本文令 $s(t) = (1-t)/t$ 为确定性/KDE 估计器的固有尺度因子，将有效在策略权重 $w_2(t) := \hat{w}_2(t) s(t) \Delta t$ 参数化为最小单指数有界族 $w_2(t) = t^{\alpha_2}$（即 $\hat{w}_2(t) = \frac{t^{\alpha_2}}{s(t)\Delta t}$），将离策略有效权重 $w_1(A, t) := \hat{w}_1(A, t)\Delta t$ 限制在候选集 $\{t^{\alpha_1}, (1-t)^{\alpha_1}, A t^{\alpha_1}, A(1-t)^{\alpha_1}\}$ 中。系统消融揭示了估计器与最优权重的清晰映射：与优势 $A$ 耦合的离策略权重会因负优势翻转正则号而破坏稳定性；对于 KDE 估计器，在策略取较大指数的 $w_2(t) = t^{\alpha_2}$ 能将策略梯度更新集中在高噪声区域（$t$ 接近 $1$，决定全局构图与早期采样轨迹），而离策略正则取 $w_1(t) = (1-t)^{\alpha_1}$（即 $\hat{w}_1(t) = (1-t)^{\alpha_1}/\Delta t$）则在低噪声区域（$t$ 接近 $0$）收紧信任域锚定，防止高频视觉细节过优化，两者配合无需学习率衰减或 EMA-KL 即可稳定快速收敛。

### 损失函数 / 训练策略
综合上述三项设计，本文最终训练配方（Table 1 `Ours` 行）在每个训练步使用逆向 Flow-SDE（KDE 与确定性估计器取噪声调度 $\eta_t = 0.005$，随机估计器取 $\eta_t = 0.225$）采样 $G$ 条长度为 $T=10$ 的轨迹，缓存所有中间状态 $\mathbf{x}_t^i$、旧策略速度 $\mathbf{v}_{\text{old}}(\mathbf{x}_t^i, t)$ 与干净端点奖励。对于离散时间步（宽度 $\Delta t$），连同系数为 $\beta = 10^{-4}$ 的参考策略路径 KL 正则，单步优化的总损失函数为：

$$\mathcal{L}_{\text{total}}(\theta) = \mathbb{E}_{c, q} \left[ \sum_{j=1}^T \left( (1-t_j)^{\alpha_1} \|\Delta \mathbf{v}_\theta(\mathbf{x}_{t_j}, t_j)\|^2 + \frac{t_j^{\alpha_2}}{s(t_j)} \Delta \mathbf{v}_\theta(\mathbf{x}_{t_j}, t_j) \cdot \widehat{\nabla V}_{t_j}^{\text{KDE}}(\mathbf{x}_{t_j}, c) \right) + \beta \mathrm{KL}(p_\theta \| p_{\text{ref}}) \right]$$

其中 $\Delta \mathbf{v}_\theta(\mathbf{x}_t, t) = \mathbf{v}_\theta(\mathbf{x}_t, t, c) - \mathbf{v}_{\text{old}}(\mathbf{x}_t, t, c)$，$s(t) = (1-t)/t$，KDE 核带宽固定为 $h = d/2000$（对于 $512 \times 512$ 分辨率下潜空间维度 $d=65,536$，对应 $h=32.768$）。模型采用 LoRA 微调，优化器为 AdamW（学习率 $3 \times 10^{-4}$，$\beta_1=0.9, \beta_2=0.999$），训练与推理全程关闭分类器自由引导（CFG）以保证公平对比（正文 4.3 节文字将最优权重简记为 $w_1=t^\alpha, w_2=(1-t)^\alpha$，而全文理论推导 3.3 节、实验分析 4.2 节及汇总表 Table 1 均一致明确离策略正则权重为 $\hat{w}_1 = (1-t)^{\alpha_1}/\Delta t$、在策略权重为 $\hat{w}_2 = t^{\alpha_2}/(s(t)\Delta t)$，此处以 Table 1 与 4.2 节为准）。

## 实验关键数据

### 主实验
实验在 **SD-3.5 Medium**（$512 \times 512$，训练 $G=24, T=10$，推理 $T=40$）和大规模模型 **Qwen-Image**（$512 \times 512$，训练 $G=16, T=10$，推理 $T=50$）上进行，评测奖励涵盖人类偏好 **PickScore**、视觉文字渲染准确率 **OCR**、目标组合对齐 **GenEval** 以及宽谱人类偏好 **HPSv3**。以下汇总多随机种子固定训练时长对比、收敛加速比、人工盲测偏好率及单轮运行时间数据（表 3、表 4、图 3 及附录 G）：

| 模型 / 评测维度 | 任务与指标 | 基线方法 (DiffusionNFT / AWM / GRPO-Guard) | 本文方法 (Ours: KDE + 尺度有界权重) | 核心提升与对比结论 |
|---|---|---|---|---|
| SD3.5-Medium | PickScore @ 18.58 GPUh | 22.85 ± 0.0289 (DiffusionNFT) | **22.95 ± 0.0524** | 早期训练阶段即建立稳定优势 |
| SD3.5-Medium | PickScore @ 36.44 GPUh | 23.06 ± 0.0162 (DiffusionNFT) | **23.28 ± 0.0224** | 36.4h 即超越基线 72.1h 的最终得分 (23.22) |
| SD3.5-Medium | PickScore @ 54.28 GPUh | 23.16 ± 0.0215 (DiffusionNFT) | **23.48 ± 0.0055** | 跨 3 个随机种子标准差极小，鲁棒性高 |
| SD3.5-Medium | PickScore @ 72.12 GPUh | 23.22 ± 0.0127 (DiffusionNFT) | **23.56 ± 0.0146** | **+0.34** 绝对提升（相对标准差仅 0.062%） |
| SD3.5-Medium | OCR 奖励收敛速度 | AWM / DiffusionNFT | **Ours** | 比 AWM **快 2×**，比 DiffusionNFT **快 3×** |
| Qwen-Image | HPSv3 奖励收敛速度 | DiffusionNFT（相同训练配置） | **Ours** | 收敛速度达到 DiffusionNFT 的 **4×** |
| SD3.5-Medium | 人工盲测偏好率 (30 prompts, 8 评审) | GRPO-Guard: 29.4% / DiffusionNFT: 19.2% | **51.4%** | 人类主观胜率过半，排除数值奖励欺骗 |
| SD3.5-Medium | 单 Epoch 实际训练耗时 | 115 秒 (DiffusionNFT，需 3 次网络前向) | **97 秒**（仅需 2 次网络前向） | 每轮节省 18 秒，端到端提速 **15.7%** |

### 消融实验
下表汇总了本文在 SD3.5-Medium（PickScore 奖励）上针对**价值梯度估计器偏差-方差直接测量**（图 1b-c，128 条轨迹做参考真值，$G=24$ 评估）与**最终配方各组件逐步消融**（图 4，从去除 EMA-KL 的 DiffusionNFT 基线出发训练 60 GPU 小时）的两组关键定量结果：

| 消融组别 | 实验配置 | 关键指标结果 | 机制验证与说明 |
|---|---|---|---|
| **估计器方差对比** | 随机单样本估计器 $\widehat{\nabla V}_t^{\text{sto}}$ (Flow-GRPO 类) | 方差为 $\widehat{\nabla V}_t^{\text{det}}$ 的 **13.8×** | 随机 Itô 积分噪声主导了误差，验证定理 2 方差缩减必要性 |
| **估计器方差对比** | 确定性单样本估计器 $\widehat{\nabla V}_t^{\text{det}}$ (AWM / NFT 类) | $1.0\times$ 基准方差（偏差占比 $<2\%$） | 消除布朗增量随机性，但仍受限于单样本后验采样方差 |
| **估计器方差对比** | 多样本 KDE 估计器 $\widehat{\nabla V}_t^{\text{KDE}}$ ($h=1$，精确匹配) | 相对 $\widehat{\nabla V}_t^{\text{det}}$ 方差再降 **67.5%** | 复用组内 $G=24$ 轨迹做 Rao-Blackwell 平均，偏差占比仍 $<2\%$ |
| **配方组件消融** | DiffusionNFT (w/o EMA-KL) 裸基线 | 60 GPUh 后训练崩溃失败 | 原始单样本确定性估计器脱离专门的 EMA-KL 稳定器后极易失稳 |
| **配方组件消融** | 仅替换为 $\widehat{\nabla V}_t^{\text{KDE}}$（保留旧权重） | 60 GPUh 训练稳定但性能受限 | 仅靠估计器方差缩减不足以加速收敛，必须配合适配的时间步权重 |
| **配方组件消融** | $\widehat{\nabla V}_t^{\text{KDE}}$ + 在策略权重 $w_2(t)$ | 稳定训练并显著推高奖励曲线 | 高噪声端（大 $t$）分配更高策略梯度权重有效改善全局生成质量 |
| **配方组件消融** | **完整配方** ($\widehat{\nabla V}_t^{\text{KDE}}$ + 最优 $w_2$ + 离策略权重 $w_1$) | **23.52** (@ 60 GPUh) | 对比完整原版 DiffusionNFT (含 EMA-KL，160 GPUh 达 23.382) **快约 3×** |

### 关键发现
- **方差缩减与尺度有界重加权缺一不可**：图 1(a) 与图 4 共同证明，单靠把随机积分换成确定性价值梯度（或 KDE 估计器）但沿用含 $t \to 0$ 奇异性的原始权重，训练必然发散；反过来，固定有界权重后，将随机估计器升级为确定性及多样本 KDE 估计器能将梯度方差先后压缩 $13.8$ 倍与 $67.5\%$，两者协同才是前向匹配类方法大幅快于传统 GRPO 的真正原因。
- **在策略与离策略权重的最优时间分布呈互补结构**：消融显示，在策略权重 $w_2(t) = t^{\alpha_2}$ 取较大指数（向 $t \to 1$ 的高噪声段倾斜）有助于在去噪早期塑形高奖励全局结构；而离策略二次正则权重 $w_1(t) = (1-t)^{\alpha_1}$ 向 $t \to 0$ 的低噪声段倾斜则能约束模型在生成末期不偏离旧策略，避免纹理过饱和与奖励投机。
- **KDE 估计器不仅不慢，反而比前向重加噪更快**：虽然 KDE 需要计算 $O(G^2 d)$ 的组内两两距离（$G=24, d=65,536$ 时约 $10^7$ 次浮点运算，GPU 并行耗时可忽略），但它直接复用逆向采样已缓存的 $\mathbf{x}_t$ 和 $\mathbf{v}_{\text{old}}$；相比之下，DiffusionNFT 对干净样本重新前向加噪后必须额外再跑一次 $\mathbf{v}_{\text{old}}$ 前向传播（约 $10^{12}$ FLOPs），因此本文每轮反而节省 $15.7\%$ 的墙钟时间。

## 亮点与洞察
- **用连续时间随机分析一举打通两大对立流派**：本文最令人赞叹的“啊哈时刻”是利用 Itô 乘积法则与 Kolmogorov 后向方程，将逆向轨迹上的布朗运动随机积分 $\int \Delta \mathbf{v}_\theta \cdot \mathrm{d}\mathbf{w}_r$ 严格转化为确定性价值梯度积分 $\int \Delta \mathbf{v}_\theta \cdot \nabla_{\mathbf{x}_t} V_t \mathrm{d}t$。这一恒等式让看似在做监督回归的 AWM 和 DiffusionNFT 自然浮现为路径空间策略梯度的低方差特例，彻底终结了“逆向 RL 与前向匹配孰优孰劣”的经验争论。
- **“免费午餐”式的组内多样本 KDE 复用机制**：作者敏锐地意识到 GRPO 训练本来就要对同一提示词采样一组 $G$ 条轨迹来算相对优势，这些现成的终点天然构成了后验分布 $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ 的重要样本池。用流匹配高斯核做一次自归一化加权，就能在不增加任何去噪网络评估次数的前提下实现 Rao-Blackwell 方差缩减。
- **尺度有界准则的强可迁移性**：通过检查有效更新量 $\hat{w}_2(t)\widehat{\nabla V}_t \Delta t$ 在 $t \to 0$ 和 $t \to 1$ 处的渐近有界性来诊断 RL 损失稳定性的方法非常通用，可直接迁移到视频扩散模型、3D 流匹配生成以及连续控制扩散策略的 RL 微调中，用来排查时间步权重设计不当引发的梯度爆炸。

## 局限与展望
- **实验模型与奖励类型的覆盖范围有限**：作者在附录 H 中承认，当前验证集中在图像生成领域的 SD3.5-Medium 与 Qwen-Image 模型、固定组大小（$G=24/16$）以及 PickScore、OCR、GenEval 和 HPSv3 四类奖励上，尚未在计算开销更高、时序依赖更强的视频扩散模型或复杂可验证推理奖励上做系统评估。
- **高维空间核带宽 $h$ 依赖经验缩放且牺牲了理论无偏性**：虽然命题 4 证明了 $h=1$ 时 KDE 估计器严格无偏且降方差，但在 $d=65,536$ 的高维潜空间中 $h=1$ 会造成核权重退化与时序跳变，实际训练不得不采用启发式的 $h = d/2000 = 32.768$。这意味着高维场景下欧氏距离高斯核存在“维数灾难”，引入了非零有偏性。
- **未来改进方向**：可以在语义特征空间（如预训练视觉编码器或扩散模型中间层低维投影空间）而非原始高维潜空间中计算 KDE 核权重，从而在保持时序平滑性的同时更逼近 $h=1$ 的无偏后验匹配；此外可将单指数权重族 $t^\alpha$ 推广为根据各时间步实时梯度方差自适应调节的动态权重调度。

## 相关工作与启发
- **vs Flow-GRPO / Dance-GRPO / GRPO-Guard**: 这些方法对逆向采样 SDE 做离散化并使用单步高斯似然比更新，等价于在本文框架下使用高方差的布朗增量单样本随机估计器 $\widehat{\nabla V}_t^{\text{sto}}$；其中 Flow-GRPO 的权重在 $t \to 0$ 处奇异发散，GRPO-Guard 虽通过丢弃二次项与重缩放修复了有界性，但仍受限于随机估计器比确定性估计器高 $13.8$ 倍的方差。
- **vs AWM / DiffusionNFT**: 这两者对采样出的干净图像做前向加噪并构造奖励加权流匹配损失，等价于在本文框架下选用 $\eta_t=1$ 的确定性单样本价值梯度估计器 $\widehat{\nabla V}_t^{\text{det}}$ 与有界权重；本文不仅为它们提供了缺失的连续时间策略梯度理论解释，还通过多样本 KDE 估计器将条件方差进一步降低 $67.5\%$，并省去了 DiffusionNFT 所需的 EMA-KL 稳定器与每步额外一次旧模型前向计算，实现 $2\times \sim 4\times$ 加速。
- **vs Adjoint Matching / Reinforce Adjoint Matching (RAM)**: 伴随匹配类工作从随机最优控制（SOC）视角切入，将价值梯度视为最优伴随状态（Adjoint），其中经典 Adjoint Matching 需要可微奖励与沿轨迹反向伴随传播，同期工作 RAM 结合 REINFORCE 恒等式导出前向匹配损失；本文则从路径空间重要性采样与鞅交叉变差方差缩减直接导出统一框架，同时额外建立了估计器到最优权重的映射以及多样本 KDE 估计器。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将碎片化的逆向轨迹 GRPO 与前向加噪匹配统一到连续时间路径空间测度与鞅方差缩减框架下，理论洞察深刻且多样本 KDE 设计极其巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖直接偏差-方差数值测量、估计器×权重网格消融、多随机种子显著性检验、计算耗时拆解以及 SD3.5-M 与 Qwen-Image 多奖励基准对比。
- 写作质量: ⭐⭐⭐⭐⭐ 从核心障碍到 Girsanov 变换、从定理推导到五旋钮设计空间表格層层递进，数学证明严密，图文对应清晰。
- 价值: ⭐⭐⭐⭐⭐ 为扩散与流匹配模型的 RL 后训练提供了坚实的理论基石和即插即用的高效训练配方，对视觉生成对齐社区具有很高的参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Learning to Sample From Diffusion Models via Inverse Reinforcement Learning](https://papernotes.org/NeurIPS2026/image_generation/learning_to_sample_from_diffusion_models_via_inverse_reinforcement_learning/)
- [\[ICML 2026\] Path-Coupled Bellman Flows for Distributional Reinforcement Learning](../../ICML2026/image_generation/path-coupled_bellman_flows_for_distributional_reinforcement_learning.md)
- [\[NeurIPS 2026\] DrawingsDreamer: A Unified Multi-View Engineering Drawings Generation Model](https://papernotes.org/NeurIPS2026/image_generation/drawingsdreamer_a_unified_multi_view_engineering_drawings_generation_model/)
- [\[NeurIPS 2026\] Steering Away from Memorization: Reachability-Constrained Reinforcement Learning for Text-to-Image Diffusion](https://papernotes.org/NeurIPS2026/image_generation/steering_away_from_memorization_reachability-constrained_reinforcement_learning_/)
- [\[ICLR 2026\] Consolidating Reinforcement Learning for Multimodal Discrete Diffusion Models](../../ICLR2026/image_generation/consolidating_reinforcement_learning_for_multimodal_discrete_diffusion_models.md)

</div>

<!-- RELATED:END -->
