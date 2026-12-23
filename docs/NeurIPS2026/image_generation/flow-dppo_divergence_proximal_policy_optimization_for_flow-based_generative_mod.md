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
  - "置信域优化"
  - "KL散度掩码"
  - "PPO比率截断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models

**会议**: NeurIPS 2026  
**arXiv**: [2606.11025](https://arxiv.org/abs/2606.11025)  
**领域**: 图像生成  
**关键词**: 流匹配模型、强化学习微调、置信域优化、KL散度掩码、PPO比率截断  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/](https://papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/)  

## 一句话总结
Flow-DPPO 用无需额外模型前向的闭式高斯 KL 度量去噪策略偏移，以非对称掩码替代 PPO 比率截断，并在图像实验中改善了样本复用。

## 研究背景与动机
近年来强化学习已成为将生成模型与下游人类偏好或多目标对齐的核心范式。在文本生成领域，PPO、DPO 与 GRPO 等方法取得了巨大成功；随着图像生成领域流匹配（Flow Matching / Rectified Flow）取代传统扩散模型成为主流骨干，Flow-GRPO、DanceGRPO 等工作通过将确定性概率流 ODE 转化为等价的随机 SDE 采样轨迹，将 GRPO 与 PPO 式的概率比率截断（Ratio Clipping）机制引入到流模型微调中。

置信域策略优化（TRPO）用分布距离控制代理目标的误差，而 PPO 截断只看一次采样：固定状态下 $|r-1|/2$ 是总变差（TV）的单样本估计。对同方差高斯，若真实 KL 为 $D$，旧策略下的对数比率均值为 $-D$、方差为 $2D$。典型比率向 1 左侧偏斜，但精确密度比的条件期望仍等于 1；左偏不能解读成总体均值下降。样本噪声使正负优势的实际截断不均衡，GRPO-Guard 的经验归一化不能消除它。

随机去噪步的条件策略是同方差高斯，均值由速度网络决定，因而能复用已有前向结果求精确 KL。**核心 idea：用闭式高斯 KL 取代截断的比率门槛，保留比率作为代理目标权重和非对称掩码的方向信号。**

## 方法详解

### 整体框架
Flow-DPPO 将反向去噪建模为有限时域马尔可夫决策过程（MDP）：状态包含提示词、时间和当前潜变量，动作是下一步潜变量。旧策略用 Flow-SDE 或保持系数采样（CPS）为每条提示词生成一组图像，缓存随机步的条件均值和动作对数似然，终端评分后计算组内相对优势。优化时，闭式高斯 KL 度量已采样状态上的新旧策略距离，非对称散度掩码按动作概率的方向筛选代理梯度；更新后的策略用于后续采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词与初始噪声"] --> B["旧策略采样<br/>每条提示词 G 条轨迹"]
    B --> C["终端奖励与组内优势"]
    C --> D["闭式高斯 KL<br/>比较新旧策略均值"]
    D --> E["非对称散度掩码<br/>结合优势与比率方向"]
    E --> F["更新策略<br/>保留参考 KL 正则"]
```

### 关键设计

**1. 闭式高斯 KL：度量固定状态上的新旧策略距离**

传统基于比率截断的方法由于依赖采样样本 $\bm{x}_{t-\Delta t} = \bm{\mu}_{\theta_{\text{old}}} + \sigma \bm{\epsilon}$，其单步对数重要性比率为 $\log r_t(\theta) = \frac{\bm{\epsilon}^\top \bm{d}}{\sigma} - \frac{\|\bm{d}\|^2}{2\sigma^2}$（其中 $\bm{d} = \bm{\mu}_\theta - \bm{\mu}_{\theta_{\text{old}}}$）。首项噪声项 $\frac{\bm{\epsilon}^\top \bm{d}}{\sigma}$ 均值为 0，方差为 $\frac{\|\bm{d}\|^2}{\sigma^2} = 2 D_{\text{KL}}$，导致即使真实策略漂移很小，单样本比率也会在很大范围内剧烈震荡而触发虚假截断。Flow-DPPO 发现，流模型的反向去噪步骤条件分布是同方差高斯分布 $p_\theta(\bm{x}_{t-\Delta t} \mid \bm{x}_t) = \mathcal{N}(\bm{\mu}_\theta(\bm{x}_t, t), \sigma^2(t)\mathbf{I})$，两个同方差高斯分布之间的 KL 散度具有精确的欧氏距离形式，与采样噪声完全解耦：
$$D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid \bm{x}_t) \,\|\, \pi_\theta(\cdot \mid \bm{x}_t)\big) = \frac{\|\bm{\mu}_{\theta_{\text{old}}}(\bm{x}_t, t) - \bm{\mu}_\theta(\bm{x}_t, t)\|^2}{2\sigma^2(t)}$$
针对 Flow-SDE 调度，该散度直接归结为速度场预测误差的加权平方模长；针对 CPS 调度，公式完整保留了随去噪步长缩小的方差归一化因子 $\sigma_{\text{CPS}}^{-2}$，因此同等均值位移在噪声较小的随机步对应更大的 KL；方差为零的确定性末步不适用此式。更重要的是，计算均值差所需的两次前向预测在常规训练中本就需要用于计算重要性比率，因而不需要额外模型前向，仍需计算均值差与平方范数。

**2. 非对称散度掩码：超限时筛掉进一步推远动作比率的梯度**

在理论上，论文证明了有限步长流模型 MDP 的策略性能差下界受控于各步总体变差散度的平方（$J(\pi_\theta) - J(\pi_{\theta_{\text{old}}}) \ge L'_{\theta_{\text{old}}}(\pi_\theta) - 2\xi(K-1)(K-2)(D_{\text{TV}}^{\max})^2$）。若简单地在散度超标时将所有样本梯度归零，会连同可能的纠偏奖励梯度一起屏蔽；图 3 在 SD3.5 的 CPS 单奖励设置观察到了训练崩溃。为此，Flow-DPPO 引入了精巧的非对称掩码 $M_t^i$，联合判断梯度方向与散度阈值：
$$M_t^i = \begin{cases} 0, & \text{if } \big(\hat{A}^i > 0 \text{ and } r_t^i > 1 \text{ and } D_t > \delta\big) \text{ or } \big(\hat{A}^i < 0 \text{ and } r_t^i < 1 \text{ and } D_t > \delta\big) \\ 1, & \text{otherwise} \end{cases}$$
正优势且比率大于 1，或负优势且比率小于 1 时，代理梯度会把该动作的比率进一步推离 1；当前 KL 超阈值时，只屏蔽这一项的奖励梯度。反向信号可通过掩码，但这只表示动作比率有回归趋势，并不保证分布 KL 下降。定理 2 约束的是全状态最大 TV，并不是对实际采样掩码的单调改进证明。

附录 E 另外提出预测性变体，未纳入主实验。把单个状态的策略均值当作自由变量，对单样本 $r_t\hat A$ 做一步梯度上升，可精确展开这个局部模型的更新后 KL；这不是对共享网络参数更新的精确预测：
$$D_t^{\text{new}} = D_t + \frac{\eta \hat{A} r_t}{\sigma^2}(\log r_t - D_t) + \frac{\eta^2 \hat{A}^2 r_t^2}{2\sigma^6}\|\sigma\bm{\epsilon}-\bm{d}\|^2$$
一阶项的符号直接取决于 $\operatorname{sgn}\big(\hat{A}\cdot(\log r_t - D_t)\big)$。当策略已发生微小偏移时，$D_t$ 项构成了关键的偏移校准，避免了对临界样本的错误放行；而二阶项则体现了学习率与梯度幅度对置信域边界的侵蚀。启发式符号判断、一阶预测掩码和完整前瞻掩码并不等价；完整变体判断更新后的 KL 是否超阈值，因而也可能挡住虽有回落但仍超限的更新。

### 损失函数 / 训练策略
Flow-DPPO 的最终优化目标整合了组内相对优势、非对称散度掩码与参考策略正规化项：
$$\mathcal{L}^{\text{Flow-DPPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T}\sum_{t=0}^{T-1}\left(M_t^i \cdot r_t^i(\theta)\cdot \hat{A}^i - \beta D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right)\right]$$
其中每个 prompt 生成 $G=16$ 条轨迹，每轮包含 64 个 groups。模型通过 LoRA（SD3.5 采用 $r=32, \alpha=64$；FLUX 采用 $r=64, \alpha=128$）在 NVIDIA H20 96GB GPU 集群上训练。散度阈值 $\delta$ 针对 Flow-SDE 设为 $1\times 10^{-7}$，针对 CPS 设为 $1\times 10^{-6}$。同时采用 MixGRPO 策略混合 ODE 与 SDE，仅在去噪前期的随机选择 3 步注入噪声，从而在保障探索性的同时极大加速收敛。

## 实验关键数据

### 主实验
论文在 Stable Diffusion 3.5 Medium（SD3.5）与 FLUX2-klein-base-9B 两大主流骨干上进行了全面的多目标强化学习微调评估。域内训练目标采用 GenEval2，同时在 PickScore、CLIP Score 与 HPSv2 上监控域内与域外（OOD）泛化性能及灾难性遗忘情况。

| 基础模型与算法 | GenEval2 (In-Domain) | CLIP (In-Domain) | PickScore (In-Domain) | CLIP (Out-of-Domain) | PickScore (Out-of-Domain) | HPSv2 (Out-of-Domain) |
|---|---|---|---|---|---|---|
| **SD3.5-medium (Pretrained)** | 12.4 | 0.250 | 21.00 | 0.244 | 19.99 | 0.210 |
| SD3.5 + Flow-GRPO | 39.9 | 0.358 | 25.09 | 0.273 | 22.07 | 0.349 |
| SD3.5 + Flow-CPS | 44.6 | 0.359 | 25.51 | 0.265 | 22.08 | 0.343 |
| SD3.5 + GRPO-Guard | 47.8 | 0.353 | 25.64 | 0.272 | 22.32 | 0.354 |
| SD3.5 + Diffusion-NFT | 42.5 | 0.334 | 25.30 | 0.269 | 22.52 | 0.355 |
| **SD3.5 + Flow-DPPO (Ours)** | 48.1 | 0.345 | 25.63 | 0.273 | 22.58 | 0.360 |
| **SD3.5 + Flow-DPPO+CPS (Ours)** | **51.6** | **0.369** | **25.72** | **0.279** | **22.51** | **0.361** |
| **FLUX2-9B (Pretrained)** | 25.4 | 0.281 | 20.92 | 0.254 | 20.05 | 0.230 |
| FLUX2-9B + Flow-GRPO | 46.8 | 0.371 | 25.61 | 0.277 | 22.62 | 0.357 |
| FLUX2-9B + Flow-CPS | 47.1 | 0.361 | 25.70 | 0.276 | 22.85 | 0.364 |
| FLUX2-9B + GRPO-Guard | 49.0 | 0.375 | 25.27 | 0.269 | 21.99 | 0.349 |
| FLUX2-9B + Diffusion-NFT | 47.3 | 0.336 | 24.87 | 0.274 | 22.47 | 0.351 |
| **FLUX2-9B + Flow-DPPO (Ours)** | **57.7** | 0.364 | 25.76 | 0.282 | 22.90 | 0.368 |
| **FLUX2-9B + Flow-DPPO+CPS (Ours)** | 55.2 | **0.386** | **26.15** | **0.287** | **22.97** | **0.370** |

在 GenEval2 单奖励设置下（测试指标为 Soft TIFA$_{\mathrm{GM}}$），FLUX2-9B 的 Flow-DPPO+CPS 达到 **92.6%**，Flow-GRPO 和 Flow-CPS 分别为 84.5% 和 82.7%（表 3）。这与上表的多奖励设置不同；同一单奖励设置下，CPS 版本的域外 PickScore 为 20.79，低于 Flow-CPS 的 21.15（表 4）。

### 消融实验与分析
下表摘自表 2，KL 数值以 $10^{-3}$ 为单位，衡量微调模型相对预训练参考的策略漂移；它不是对遗忘或奖励投机的直接测量。掩码距离则是当前策略与生成这批轨迹的旧策略之间的 KL，二者不可混用。

| 实验配置 | FLUX2-9B (Single KL) | FLUX2-9B (Multi KL) | SD3.5 (Single KL) | SD3.5 (Multi KL) | 表现特性说明 |
|---|---|---|---|---|---|
| Flow-GRPO (基线) | 0.77 | 0.79 | 2.34 | 3.81 | 噪声导致比率过度截断或过冲，漂移较大 |
| GRPO-Guard (归一化比率) | 1.07 | 1.01 | 2.05 | 3.33 | 缓解中心偏移但未消除采样方差 |
| Flow-CPS (基线) | 0.24 | 1.66 | 2.41 | 3.18 | 多目标设置下后期发生训练崩溃（epoch 480） |
| **Flow-DPPO (Ours)** | **0.17** | **0.49** | **1.16** | **2.49** | 精确散度约束使漂移降至基线的数分之一 |
| **Flow-DPPO + CPS (Ours)** | 0.68 | **0.70** | **1.60** | **2.52** | 保持高画质与低遗忘率的同时显著提升奖励 |

图 3 只在 SD3.5 + CPS 的 GenEval2 单奖励设置做掩码消融：移除方向判定后训练崩溃；$10^{-5}$ 较不稳定，$10^{-7}$ 初期较慢但后期较稳、最终表现略好。它不提供上表多奖励或单奖励的参考 KL 数值。

### 关键发现
- **样本复用与多 Epoch 训练的飞跃**：传统 Flow-GRPO 与 Flow-CPS 在将 rollout 样本复用 2 个 inner loop（如 G32-I2）时，由于第二次梯度步时离线策略严重漂移，性能迅速进入平台期甚至直接退化崩溃；而 Flow-DPPO 在 G32-I2 和 G64-I2 下展现出持续长效的指标增长，其中 G32-I2 相对 G64-I1 的每轮采样组数减半，G64-I2 则不减少采样组数；这些图像实验未测量视频训练的节省。
- **灾难性遗忘的大幅缓解**：在仅优化 GenEval2 构图奖励的设置下，基线模型的域外指标（PickScore、HPSv2）在训练中后期出现剧烈滑坡；论文报告 Flow-DPPO 在多组实验中缓解了域外指标下降，但这不等同于对预训练分布距离的硬约束。
- **多奖励结果存在权衡**：表 1 使用 GDPO 等权聚合 GenEval2、CLIP、PickScore 和 HPSv2 的优势；CPS 版本在 SD3.5 的 GenEval2 上达到 51.6，但域外 PickScore 22.51 低于非 CPS 版本的 22.58，也略低于 Diffusion-NFT 的 22.52。FLUX2-9B 的最高 GenEval2 是非 CPS 版本的 57.7，而 CPS 版本是 55.2，不能概括为普遍帕累托改进。表 2 也有例外：FLUX2-9B 单奖励下 CPS 版本的参考 KL 为 $0.68\times 10^{-3}$，高于 Flow-CPS 的 $0.24\times 10^{-3}$。

## 亮点与洞察
- **抓住高斯策略的闭式解红利**：在 LLM 中，由于离散词表通常大于 100K，计算精确 TV 或 KL 散度在显存上无法承受，DPPO 被迫退化为 Top-K 或二值化近似；而流匹配模型的高斯单步去噪天生具有严格闭式解，仅需复用已有的速度前向差值，是置信域强化学习落地于连续扩散/流模型的绝佳结合点。
- **非对称筛选保留纠偏信号**：KL 超限也不必丢弃该状态的全部奖励梯度；掩码仍保留把采样动作比率推向 1 的方向。
- **高维连续空间中噪声代理的深刻反思**：深入分析并从数学上推导了单样本重要性比率中不可忽视的高斯噪声项，揭示了对称比率截断失效的数学本质，为扩散模型与物理仿真等连续控制任务的 RL 微调提供了重要理论范式。

## 局限与展望
- **计算架构依赖前向均值**：在轨迹缓冲区缓存旧策略随机步的条件均值会增加存储量。论文没有量化这项开销，它也不同于反向传播保留的激活。
- **局部近端近似的假设局限**：预测性掩码推导中将神经网络输出 $\bm{\mu}$ 视作自由参数独立更新，未显式建模参数共享导致的 Jacobian 耦合，未来可结合微型自然梯度或神经切切空间（NTK）进一步收紧界限。
- **推广至大模型视频生成**：多 Epoch 样本复用特性高度契合高算力消耗的视频流匹配模型，未来值得在视频 Sora/HunyuanVideo 类架构上深入探索。

## 相关工作与启发
- **vs Flow-GRPO**: Flow-GRPO 将 PPO 的比率截断粗暴套用到连续流匹配模型中，受制于高斯噪声引发的比率分布左移和虚假截断；Flow-DPPO 用确定的闭式 KL 散度彻底取代了比率截断中的外层阈值，性能与训练稳定性全面胜出。
- **vs GRPO-Guard**: GRPO-Guard 意识到了比率分布偏离均值 1 的现象并通过批次统计量强行归一化；但这只是“治标不治本”，单样本方差依然存在；Flow-DPPO 从根本机制上直达真实分布散度，无需经验统计量修正。
- **vs Flow-CPS**: Flow-CPS 优化了 SDE 采样的扰动方差，在单步策略表现上更平滑；Flow-DPPO 与 CPS 机制完全正交兼容，组合在多个设置中有增益，但并非每项指标都领先。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 敏锐洞察到流匹配连续高斯策略能以零成本解析闭式 KL，彻底推翻有偏高方差的比率截断机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 SD3.5、FLUX.1-dev、FLUX2-9B 等顶级模型，从单目标、多目标、CFG 到多 epoch 样本复用进行了全面验证（耗费 140K GPU 时）。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严密自洽，从定理证明到方差分解、再到前瞻掩码推演，逻辑层次分明。
- 价值: ⭐⭐⭐⭐⭐ 解决了连续生成模型在线强化学习对齐中最关键的置信域失效痛点，代码简洁无额外开销，具有极高的工业界普及价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Improved Techniques for Fine-Tuning Flow Models via Adjoint Matching: A Deterministic Framework](https://papernotes.org/NeurIPS2026/image_generation/improved_techniques_for_fine_tuning_flow_models_via_adjoint_matching_a_determini/)
- [\[NeurIPS 2026\] Learning Domain Trajectories with Flow Matching for Gradual Domain Adaptation](https://papernotes.org/NeurIPS2026/image_generation/learning_domain_trajectories_with_flow_matching_for_gradual_domain_adaptation/)
- [\[NeurIPS 2026\] Generative Control as Optimization: Time Unconditional Flow Matching for Trajectory Optimization](https://papernotes.org/NeurIPS2026/image_generation/generative_control_as_optimization_time_unconditional_flow_matching_for_traject/)
- [\[NeurIPS 2026\] Contextual Flow Matching: Adaptive Step Selection in Flow Models](https://papernotes.org/NeurIPS2026/image_generation/contextual_flow_matching_adaptive_step_selection_in_flow_models/)
- [\[NeurIPS 2026\] LAFP: Preserving Latent Action Structure in Latent Policy Learning via Flow Matching](https://papernotes.org/NeurIPS2026/image_generation/lafp_preserving_latent_action_structure_in_latent_policy_learning/)

</div>

<!-- RELATED:END -->
