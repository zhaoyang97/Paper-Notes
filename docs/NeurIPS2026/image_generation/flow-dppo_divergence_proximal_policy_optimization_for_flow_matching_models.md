---
title: >-
  [论文解读] Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][图像生成][流匹配模型] Flow-DPPO 用无需额外模型前向的闭式高斯 KL 度量去噪策略偏移，以非对称掩码替代 PPO 比率截断，并在图像实验中改善了样本复用。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "流匹配模型"
  - "强化学习微调"
  - "置信域策略优化"
  - "KL散度掩码"
  - "灾难性遗忘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models

**会议**: NeurIPS 2026  
**arXiv**: [2606.11025](https://arxiv.org/abs/2606.11025)  
**OpenReview**: [https://openreview.net/forum?id=drpFiVnG8v](https://openreview.net/forum?id=drpFiVnG8v)  
**领域**: 图像生成  
**关键词**: 流匹配模型, 强化学习微调, 置信域策略优化, KL散度掩码, 灾难性遗忘  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/)  

## 一句话总结
Flow-DPPO 用无需额外模型前向的闭式高斯 KL 度量去噪策略偏移，以非对称掩码替代 PPO 比率截断，并在图像实验中改善了样本复用。

## 研究背景与动机
流匹配模型（Flow Matching）已成为高质量图像与视频生成的核心生成范式。为了使预训练的连续时间速度场模型与下游人类偏好或复杂组合指令对齐，近期研究（如 Flow-GRPO 与 DanceGRPO）将确定性概率流 ODE 转化为具有相同边缘分布的随机微分方程（SDE），在离散去噪步上构建高斯策略并引入强化学习（RL）。为了抑制多步梯度更新时的离策略（off-policy）漂移，现有方法直接继承了强化学习中 PPO 的重要性比率截断机制（ratio clipping）。

论文的有限时域改进下界（定理 2）用各状态最大总变差（TV）的平方惩罚代理目标与真实收益之间的误差。传统截断却只看一次采样：固定状态下，$|r-1|/2$ 是 TV 的单样本估计。对同方差高斯，若真实 KL 为 $D$，则旧策略下的对数比率均值为 $-D$、方差为 $2D$。典型比率因此更容易落到 1 左侧，但精确密度比的条件期望仍为 1；不能把经验比率的左偏解读为总体均值低于 1。这个偏斜会使正、负优势样本的实际截断不均衡。GRPO-Guard 重调经验比率的中心，不能消除单样本噪声。

在随机去噪步，新旧策略是同方差高斯，均值由速度网络决定。两者的 KL 散度可从已有前向结果解析求得。**核心 idea：用闭式 KL 作为距离门槛，用优势与采样比率判断动作概率的更新方向；比率仍保留在代理目标中。**

## 方法详解

### 整体框架
训练先用旧策略和 Flow-SDE 或保持系数采样（CPS）为每条提示词生成一组轨迹，记录随机步的条件均值与动作对数概率。终端评分后，用同组奖励的均值与标准差归一化，得到整条轨迹共享的优势。优化时，闭式高斯 KL 度量已采样状态上的新旧策略距离，非对称散度掩码则按动作概率的更新方向筛选代理梯度；更新后的策略用于后续采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["条件提示词 c 与高斯初始隐变量 x_T"] --> B["随机去噪轨迹生成与均值记录<br/>Flow-SDE / CPS 采样 + 记录 μ_old"]
    B --> C["终端奖励与组内优势<br/>单奖励或 GDPO 多奖励"]
    C --> D["闭式高斯 KL<br/>比较当前与旧策略均值"]
    D --> E["非对称散度掩码<br/>结合优势与比率方向"]
    E --> F["更新策略<br/>保留参考 KL 正则"]
```

### 关键设计

**1. 闭式高斯 KL：把距离与单次动作噪声分开**

传统方法假设重要性比率 $r_t^i(\theta) = \frac{p_\theta(x_{t-\Delta t}^i \mid x_t^i, c)}{p_{\theta_{\text{old}}}(x_{t-\Delta t}^i \mid x_t^i, c)}$ 能够忠实反映策略变动的幅度。然而，在以均值 $\mu_{\theta_{\text{old}}}$、固定方差 $\sigma^2(t)\mathbf{I}$ 构建的高斯反向去噪步中，采样动作可写为 $x_{t-\Delta t}^i = \mu_{\theta_{\text{old}}} + \sigma \epsilon$（其中 $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$）。定义均值位移差向量为 $d = \mu_\theta - \mu_{\theta_{\text{old}}}$，对数比率严格展开为：

$$\log r_t^i(\theta) = \frac{\|\sigma\epsilon\|^2 - \|\sigma\epsilon - d\|^2}{2\sigma^2} = \frac{\epsilon^\top d}{\sigma} - \frac{\|d\|^2}{2\sigma^2}$$

该式清晰揭示出：对数比率由信号项 $-\frac{\|d\|^2}{2\sigma^2} = -D_{\text{KL}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta)$ 与随机噪声项 $\frac{\epsilon^\top d}{\sigma}$ 组成。噪声项服从均值为 0、方差为 $\frac{\|d\|^2}{\sigma^2} = 2 D_{\text{KL}}$ 的高斯分布。其标准差为 $\sqrt{2 D_{\text{KL}}}$，与信号绝对值 $D_{\text{KL}}$ 的相对大小取决于散度。当真实 KL 散度仅为 0.5 时，对数比率的标准差已达 1.0，在附录 D 用作说明的 PPO 阈值 0.2 下，对数截断区间只有约 $[-0.22,0.18]$；即使策略固定，动作噪声也能让比率跨过截断边界。0.2 不是论文实验使用的截断阈值。

既然连续状态高斯分布的单样本蒙特卡洛估计噪声过大，Flow-DPPO 转而利用两同方差各向同性高斯分布之间的解析 KL 散度。两高斯分布 $p = \mathcal{N}(\mu_1, \sigma^2 \mathbf{I})$ 与 $q = \mathcal{N}(\mu_2, \sigma^2 \mathbf{I})$ 之间的 KL 散度精确等于均值欧氏距离的平方除以两倍方差：

$$D_{\text{KL}}(p \parallel q) = \frac{\|\mu_1 - \mu_2\|^2}{2\sigma^2}$$

在具体采样调度器中，该散度均可由网络输出的速度向量差解析求得。对于 Flow-SDE 方案，方差为 $\sigma^2 = \sigma_t^2 \Delta t$，其步级 KL 散度为：

$$D_{\text{KL}}^{\text{SDE}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) = \frac{\Delta t}{2}\left(\frac{\sigma_t(1-t)}{2t} + \frac{1}{\sigma_t}\right)^2 \|v_\theta(x_t, t) - v_{\theta_{\text{old}}}(x_t, t)\|^2$$

对于保持系数采样（CPS），以下闭式解限于方差非零的随机步（不适用于确定性末步）。均值位移系数记为 $c(t) = -(1-(t-\Delta t))t + (t-\Delta t)(1-t)\cos(\frac{\eta\pi}{2})$，对应步级 KL 散度严格保留末期缩小的方差归一化因子：

$$D_{\text{KL}}^{\text{CPS}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) = \frac{c(t)^2 \|v_\theta(x_t, t) - v_{\theta_{\text{old}}}(x_t, t)\|^2}{2(t-\Delta t)^2 \sin^2(\eta\pi/2)}$$

由于计算策略梯度本身就需要在训练步前向传递 $v_\theta(x_t, t, c)$，均值位移 $\|v_\theta - v_{\theta_{\text{old}}}\|^2$ 仅是对已有前向特征做向量差，不引入任何额外的反向或前向推理开销。

**2. 非对称散度掩码：偏移超限时按动作概率方向筛选**

有限时域改进下界用最大 TV 控制代理误差；同方差高斯的 TV 和 KL 随标准化均值距离一同增大。实际算法没有求解全状态约束，而是在已采样状态上用非对称散度掩码替代 PPO 截断：

$$M_t^i = \begin{cases} 0, & \text{if } \left(\hat{A}^i > 0 \land r_t^i > 1 \land D_t > \delta\right) \lor \left(\hat{A}^i < 0 \land r_t^i < 1 \land D_t > \delta\right) \\ 1, & \text{otherwise} \end{cases}$$

$D_t$ 是在当前采样状态上计算的旧策略到当前策略的 KL，$\delta$ 是散度阈值。例如，若正优势动作在当前策略下已比旧策略更可能，且 $D_t>\delta$，掩码屏蔽其奖励梯度；反之，若该动作仍低于旧策略的概率，则保留提高它的梯度。这个方向判断针对采样动作的比率，并不保证整体 KL 会下降（附录 E），也不保证全状态散度受限或每次参数更新都能提高收益。

### 损失函数 / 训练策略
Flow-DPPO 的最终优化目标整合了掩码加权的重要性采样替代目标与预训练参考模型的正则化项：

$$\mathcal{L}^{\text{Flow-DPPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{T}\sum_{t=0}^{T-1} \left(M_t^i \cdot r_t^i(\theta) \cdot \hat{A}^i - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})\right)\right]$$

Flow-SDE 与 CPS 主配置的掩码 KL 阈值分别为 $10^{-7}$ 和 $10^{-6}$。参考 KL 比较当前策略与固定的预训练模型，不是掩码衡量的新旧策略 KL；$\beta=10^{-3}$ 是附录 G.3.2 的 FLUX2-9B 多奖励 CPS 消融中表现良好的设置。各方法采用 MixGRPO，在前半程随机选 3 个随机去噪步，其余走 ODE。主配置为 64 组、一次内循环（G64-I1）；两次内循环是额外实验，不等同于总算力减半。

## 实验关键数据

### 主实验
论文在 Stable Diffusion 3.5 Medium (SD3.5)、FLUX2-klein-base-9B (FLUX2-9B) 和 FLUX.1-dev 等多种代表性模型上进行了评估。GenEval2 提供 20k 条合成训练提示词和 800 条官方测试提示词，域外提示词来自 PickScore，只用于评估。下表为表 1 的多奖励设置，以 GDPO 等权聚合 GenEval2、CLIP、PickScore 和 HPSv2 的优势。SD3.5 的 CPS 版本 GenEval2 为 51.6，但域外 PickScore（22.51）略低于 Diffusion-NFT（22.52）；FLUX2-9B 上非 CPS 版本 GenEval2 为 57.7，高于 CPS 版本的 55.2。

| 模型与算法配置 | GenEval2 (In-Domain) | CLIP (In-Domain) | PickScore (In-Domain) | HPSv2 (In-Domain) | CLIP (Out-Domain) | PickScore (Out-Domain) | HPSv2 (Out-Domain) |
|---|---|---|---|---|---|---|---|
| **SD3.5 预训练无微调** | 12.4 | 0.250 | 21.00 | 0.213 | 0.244 | 19.99 | 0.210 |
| SD3.5 + Flow-GRPO | 39.9 | 0.358 | 25.09 | 0.399 | 0.273 | 22.07 | 0.349 |
| SD3.5 + Flow-CPS | 44.6 | 0.359 | 25.51 | 0.407 | 0.265 | 22.08 | 0.343 |
| SD3.5 + GRPO-Guard | 47.8 | 0.353 | 25.64 | 0.409 | 0.272 | 22.32 | 0.354 |
| SD3.5 + Diffusion-NFT | 42.5 | 0.334 | 25.30 | 0.394 | 0.269 | 22.52 | 0.355 |
| **SD3.5 + Flow-DPPO (Ours)** | **48.1** | 0.345 | 25.63 | 0.409 | **0.273** | **22.58** | **0.360** |
| **SD3.5 + Flow-DPPO+CPS (Ours)** | **51.6** | **0.369** | **25.72** | **0.415** | **0.279** | 22.51 | **0.361** |
| **FLUX2-9B 预训练无微调** | 25.4 | 0.281 | 20.92 | 0.228 | 0.254 | 20.05 | 0.230 |
| FLUX2-9B + Flow-GRPO | 46.8 | 0.371 | 25.61 | 0.412 | 0.277 | 22.62 | 0.357 |
| FLUX2-9B + Flow-CPS | 47.1 | 0.361 | 25.70 | 0.416 | 0.276 | 22.85 | 0.364 |
| FLUX2-9B + GRPO-Guard | 49.0 | 0.375 | 25.27 | 0.411 | 0.269 | 21.99 | 0.349 |
| FLUX2-9B + Diffusion-NFT | 47.3 | 0.336 | 24.87 | 0.389 | 0.274 | 22.47 | 0.351 |
| **FLUX2-9B + Flow-DPPO (Ours)** | **57.7** | 0.364 | 25.76 | 0.418 | **0.282** | **22.90** | **0.368** |
| **FLUX2-9B + Flow-DPPO+CPS (Ours)** | **55.2** | **0.386** | **26.15** | **0.427** | **0.287** | **22.97** | **0.370** |

### 消融实验
下表摘自表 2，KL 数值以 $10^{-3}$ 为单位，越低表示越接近预训练参考策略，并不直接衡量遗忘程度。掩码与阈值的消融另见图 3。

| 算法与配置 | FLUX2-9B 单奖励 KL 偏移 ($\times 10^{-3}$) | FLUX2-9B 多奖励 KL 偏移 ($\times 10^{-3}$) | SD3.5 单奖励 KL 偏移 ($\times 10^{-3}$) | SD3.5 多奖励 KL 偏移 ($\times 10^{-3}$) |
|---|---|---|---|---|
| Flow-GRPO (基线) | 0.77 | 0.79 | 2.34 | 3.81 |
| GRPO-Guard (比率归一化) | 1.07 | 1.01 | 2.05 | 3.33 |
| Flow-CPS (保持系数采样) | 0.24 | 1.66 (崩塌) | 2.41 | 3.18 |
| **Flow-DPPO (Ours)** | **0.17** | **0.49** | **1.16** | **2.49** |
| **Flow-DPPO + CPS (Ours)** | 0.68 | **0.70** | **1.60** | **2.52** |

SD3.5 的 CPS 单奖励消融（图 3）显示，移除非对称方向判定后训练崩溃；$10^{-5}$ 的阈值稳定性较差，$10^{-7}$ 初期较慢、后期更稳。表 3 的 84.1% 是 SD3.5 + Flow-DPPO+CPS 单奖励主配置的 GenEval2 Soft TIFA$_{\mathrm{GM}}$，不是 $10^{-7}$ 消融结果；SD3.5 单奖励的 GRPO-Guard 为 85.8%。

### 关键发现
- **对分布坍塌与灾难性遗忘的抵抗力**：在训练中后期，基线模型为了片面拉高 GenEval2 域内奖励，域外 PickScore 与 HPSv2 均出现急剧下滑，且相对预训练参考策略的 KL 漂移往往上升（Flow-CPS 在 FLUX2-9B 多目标场景下甚至于第 480 个 epoch 发生彻底坍塌）；Flow-DPPO 的参考 KL 在多数设置更低，域外指标通常更稳，但 FLUX2-9B 单奖励下 CPS 版本为 $0.68\times 10^{-3}$，高于 Flow-CPS 的 $0.24\times 10^{-3}$（表 2）。
- **高样本效率多轮微调（Multi-epoch Training）**：在重度依赖 Rollout 开销的设定中，将批次采样复用 2 轮内循环梯度更新（G32-I2 与 G64-I2）时，传统 Flow-GRPO 迅速发生性能停滞或退化；而 Flow-DPPO 在 SD3.5 上取得更持久的增益（图 5）。与 G64-I1 相比，G32-I2 将每轮采样组数减半并复用两次；G64-I2 保持采样规模但增加优化开销。

## 亮点与洞察
- **抓住高维连续空间中概率比率的本质噪声**：将大模型对齐中对比率截断的质疑推进到流匹配扩散模型中，严格证明高斯策略下对数比率具有尺度可观的噪声分量，用第一性原理讲清了 PPO 剪切在连续控制/生成中的失效应机制。
- **无需额外模型前向的局部 KL**：不设计复杂的判别器或高维采样近似，巧妙借助高斯流去噪的解析结构，仅用前向已得均值之差便把原本极其昂贵的置信域约束变成了一次平方范数归约（计算量随潜变量维度增长）。
- **保留纠偏信号的非对称掩码**：偏移超限时，掩码仍允许把采样动作比率推向 1 的奖励梯度通过；即使某个状态越界，也不必一刀切地丢弃该状态的所有奖励信号。

## 局限与展望
- **采样随机性引入的依赖**：Flow-DPPO 目前依然依赖 SDE 或 CPS 等随机化离散求解器构建局部高斯策略，MixGRPO 保留部分随机步，并非纯 ODE 微调的解法。
- **局部均值位移假设与网络权重的非线性耦合**：理论预测掩码将均值 $\mu_\theta$ 视作独立决策变量，但实际中网络权重在各去噪时间步具有全局参数共享，未来可进一步探索结合参数曲率（如 Fisher 信息矩阵局部近似）的全局置信域改进。

## 相关工作与启发
- **vs Flow-GRPO / DanceGRPO**: 均采用组相对优势度与 SDE 离散化去噪，但后二者机械照搬了 PPO 比率截断，受到单样本高斯随机扰动的严重干扰；Flow-DPPO 用闭式 KL 取代截断的距离代理，但方向判断和重要性加权仍依赖采样比率。
- **vs GRPO-Guard**: 后者意识到比率均值漂移并做经验性的比率中心化归一化，治标不治本；Flow-DPPO 直接摒弃比率作为距离代理，从根源上消除方差。
- **vs LLM DPPO (Qi et al., 2026)**: LLM 中的 DPPO 需面对巨大离散词表做近似 Top-K 或二值散度投影；Flow-DPPO 证明流模型的高斯属性能够实现闭式、无损、无额外计算代价的真实 KL 散度计算，使置信域方法在连续生成模型中甚至比在离散文本模型中更自洽。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从高斯策略解析性角度推导出流模型闭式 KL 散度，并设计针对连续流生成的确定性非对称置信域掩码。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 SD3.5、FLUX2-9B、FLUX.1-dev 等多个最新顶尖基座，覆盖单奖励与多奖励强化学习，并完成了 14 万 GPU 小时的详尽验证与消融。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰完备，从性能差恒等式到高斯方差分析层层递进，实验图表信息极其详实。
- 价值: ⭐⭐⭐⭐⭐ 为流匹配扩散模型的强化学习微调提供了极具实用价值且理论严格的基础设施级优化器，极具落地普及潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Training-Free Refinement of Flow Matching with Divergence-based Sampling](https://papernotes.org/ECCV2026/image_generation/training-free_refinement_of_flow_matching_with_divergence-based_sampling/)
- [\[NeurIPS 2026\] Improved Techniques for Fine-Tuning Flow Models via Adjoint Matching: A Deterministic Framework](https://papernotes.org/NeurIPS2026/image_generation/improved_techniques_for_fine_tuning_flow_models_via_adjoint_matching_a_determini/)
- [\[NeurIPS 2026\] Preconditioned Flow Matching](preconditioned_flow_matching.md)
- [\[NeurIPS 2026\] Drift Flow Matching](https://papernotes.org/NeurIPS2026/image_generation/drift_flow_matching/)
- [\[ICML 2026\] Principled RL for Flow Matching Emerges from the Chunk-level Policy Optimization](../../ICML2026/image_generation/principled_rl_for_flow_matching_emerges_from_the_chunk-level_policy_optimization.md)

</div>

<!-- RELATED:END -->
