---
title: >-
  [论文解读] One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms
description: >-
  [NeurIPS 2026][自动驾驶][自动驾驶车队] 针对自动驾驶网约车订单派发中价值网络估计偏差大的难题，本文证明了同质车队在快速混合下的价值同质性，提出无需 Critic 的单轨迹 GRPO（ST-GRPO）与仅需即时群体归一化奖励的单步策略优化（OSPO），在曼哈顿与皇后区实测中以极低显存实现 SOTA 服务率与接驾效率。
tags:
  - "NeurIPS 2026"
  - "自动驾驶"
  - "自动驾驶车队"
  - "订单派发"
  - "多智能体强化学习"
  - "策略优化"
  - "单步奖励"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms

**会议**: NeurIPS 2026  
**arXiv**: [2507.15351](https://arxiv.org/abs/2507.15351)  
**代码**: [https://github.com/RS2002/OSPO](https://github.com/RS2002/OSPO)  
**领域**: 自动驾驶  
**关键词**: 自动驾驶车队, 订单派发, 多智能体强化学习, 策略优化, 单步奖励  
**网页版**: [https://papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/](https://papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/)  

## 一句话总结
针对自动驾驶网约车订单派发中价值网络估计偏差大的难题，本文证明了同质车队在快速混合下的价值同质性，提出无需 Critic 的单轨迹 GRPO（ST-GRPO）与仅需即时群体归一化奖励的单步策略优化（OSPO），在曼哈顿与皇后区实测中以极低显存实现 SOTA 服务率与接驾效率。

## 研究背景与动机
基于自动驾驶车辆（AV / Robotaxi）的网约车出行平台（如百度、滴滴、Zoox）展现出降低运营成本、减少城市拥堵与碳排放的巨大潜力。然而，这类平台的动态订单派发面临极其严苛的实时调度与组合优化挑战：乘客订单在空间与时间上高度随机到达，平台必须在秒级延迟内为新订单打包并匹配到最合适的车辆，同时兼顾车辆当前行车路径、已在车乘客的绕行容忍度与未来供需不确定性。传统的集中式单智能体强化学习受限于数以亿计的状态-动作组合而遭遇严重的维度灾难；现有的多智能体强化学习（MARL）则大多退化为独立去中心化训练（DTDE）或借助图网络、值分解的中心化训练架构。

然而，现有 MARL 派单算法的核心瓶颈在于它们无一例外地重度依赖于精准的价值函数估计（即 Critic 网络估计 Q 值或 V 值）。在非平稳、高随机的大规模城市交通流中，多智能体环境的环境非平稳性与局部观测使得神经 Critic 网络的逼近误差与估计方差急剧发酵，导致 Q/V 值严重偏移，进而引发策略更新震荡、协作效率低下以及沉重的训练显存开销。若直接迁移大语言模型后训练中去除 Critic 的 GRPO 算法，又会面临仿真器无法针对相同全城初始状态重复采样多条轨迹的现实障碍。

本文的切入点在于深入挖掘自动驾驶车队特有的物理先验：车辆硬件规格与容量完全同质，且城市路网的随机转移具有短记忆快速混合（Rapid Mixing）特性，使得任意车辆的长期期望收益在不同初始状态下迅速收敛。**核心 idea：基于车队同质性与路网快速混合建立价值同质性定理，提出用单轨迹跨智能体平均回报替代 Critic 的 ST-GRPO，并进一步推导出长期优势函数向即时单步相对奖励坍缩的 OSPO，实现完全摆脱 Critic 与长时序自举的轻量级策略优化。**

## 方法详解

### 整体框架
本文将自动驾驶网约车平台的订单派发建模为全合作多智能体马尔可夫决策过程（MAMDP）。平台包含 $n$ 辆同质自动驾驶车辆（容量均为 $c=3$），在时步 $t$ 面临 $w_t$ 个新到达订单。所有车辆共享一个轻量级策略网络 $\pi_\theta$，输入车辆-订单对的联合特征计算匹配得分，并通过二分图匹配算法全局求解满足独占性约束的最优派单动作。在策略更新阶段，算法完全摒弃价值网络，直接借助车队在单条轨迹或单个时步内的即时群体统计量计算优势函数，并引入历史方差惩罚与动态最优参考策略实现稳定裁剪更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环境状态<br/>未分配订单池 + 车队状态"] --> B["共享策略网络打分<br/>4层 MLP 计算车辆-订单匹配概率"]
    B --> C["带约束二分图匹配<br/>求解单车至多一单/单单一车动作分配"]
    C --> D["单轨迹群体相对优势估计 ST-GRPO<br/>单轨迹车队时序回报均值替代 Critic Baseline"]
    C --> E["单步贝尔曼优势坍缩 OSPO<br/>即时群体奖励标准化替代长时序自举"]
    D --> F["历史方差惩罚与参考策略约束<br/>方差增量惩罚 + 历史最佳 Checkpoint KL 散度"]
    E --> F
    F --> G["策略梯度更新<br/>非对称 PPO-Clip 优化共享 Actor"]
```

### 关键设计

**1. 单轨迹群体相对优势估计（ST-GRPO）：跨智能体统计替代多轨迹采样，彻底剥离 Critic 网络**
针对经典 GRPO 依赖同一起点多次 rollout 导致网约车高维仿真重置开销过大的问题，ST-GRPO 利用同质车队的对称性，将跨轨迹平均转化为单条系统轨迹上的跨智能体平均。对于单条包含所有车辆的转移轨迹，每辆车从时步 $t$ 开始的时序累积回报 $G(\mathcal{T}_{i,t}^\pi) = \sum_{\tau=t}^T \gamma^{\tau-t} r_{i,\tau}$ 作为局部动作价值 $Q_\pi(s_{i,t}, u_{i,t})$ 的无偏样本。基于车队价值同质性，全局平均值 $\hat{V}_t = \frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} G_{i,t}$ 即可作为全车队统一的时间基线，从而无偏估计优势函数：
$$\hat{A}_{\pi}^{\text{GRPO}}(s_{i,t}, u_{i,t}) = \frac{G_{i,t} - \hat{V}_t}{\sigma_{t:}}, \quad \sigma_{t:} = \sqrt{\frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} (G_{i,t} - \hat{V}_t)^2}$$
此设计完全避免了训练高方差的价值网络，同时将经验收集开销限制在单次环境交互内。

**2. 单步贝尔曼优势坍缩（OSPO）：依据混合时间尺度分离，实现单步即时相对奖励优化**
在 ST-GRPO 消除 Critic 的基础上，OSPO 进一步打破了强化学习长时程自举回报的固有范式。作者证明在路网均匀 $\beta$-混合条件下（车辆在几分钟内因随机订单转移忘却初始状态，而背景需求在数十分钟尺度变化），各智能体价值函数偏离车队平均值的残差满足 $|\epsilon_{i,t}| \le 2\delta \bar{V}_t$。当折扣因子 $\gamma \to 1$ 且混合时滞 $\kappa \ll T$ 时，单步贝尔曼展开中的未来价值期望项与基准值精确对消，残差项可忽略不计，优势函数直接坍缩为当前步即时奖励的群体归一化：
$$\hat{A}_{\pi}^{\text{OSPO}}(s_{i,t}, u_{i,t}) = \frac{r(s_{i,t}, u_{i,t}) - \mu_t}{\sigma_t}, \quad \mu_t = \frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} r(s_{i,t}, u_{i,t}), \quad \sigma_t = \sqrt{\frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} (r(s_{i,t}, u_{i,t}) - \mu_t)^2}$$
OSPO 彻底免除了时序反向累积，仅需单步 Transition 即可完成高效更新。由于它从长期收益目标严格推导而来且保留了群体归一化协作驱动，它在机理上绝非短视的贪心算法，不仅具备严格理论保障，而且有效避免了仿真终止阶段偶发派单带来的长周期累积方差扰动。

**3. 历史方差惩罚与动态最优参考约束：平抑探索期同质性波动，保证策略稳健收敛**
在策略训练初期，探索噪声可能导致各车辆累计收益分布离散，使得价值同质性假设面临短期偏差。为了在不牺牲 OSPO 单步样本效率的前提下纠正探索漂移，算法设计了基于历史累积收益标准差增量的启发式惩罚项：
$$\hat{A}_{\pi}'(s_{i,t}, u_{i,t}) = \hat{A}_{\pi}(s_{i,t}, u_{i,t}) - \alpha (\zeta_t - \zeta_{t-1}), \quad \zeta_t = \operatorname{Std}\left(\left\{\sum_{\tau=0}^t r(s_{i,\tau}, u_{i,\tau}) \;\middle|\; i \in \mathcal{I}\right\}\right)$$
同时，由于多智能体环境缺少大模型预训练的固定参考策略，算法引入动态最优检查点机制：持续跟踪训练性能并在评估提升时将最佳模型存为 $\pi_{\text{ref}}$，在策略梯度目标中施加自适应 KL 散度约束，有效防止策略过度更新导致模型崩溃。

### 一个完整示例
以曼哈顿晚高峰时段 1,000 辆自动驾驶车辆派发场景为例：
1. **状态输入与打分**：系统检测到当前时步有 120 个未完成订单池，每辆空闲或有余量（车载人数 $<3$）的车辆结合当前车载乘客下车点、剩余里程与候选订单起终点，生成输入特征向量并输入 4 层共享 MLP，输出车辆-订单对的匹配分数矩阵（对不可行匹配赋 $-\infty$）。
2. **全局二分匹配**：通过求解最大权匹配，算法在单个时步内锁定 115 对最优分配动作，未匹配车辆继续巡游，多余订单留存至下一决策步。
3. **即时奖励计算**：系统执行派单后，根据综合奖励函数计算各车即时收益 $r(s_{i,t}, u_{i,t}) = \eta_1 + \eta_2 p_i^{in} - \eta_3 p_i^{out} - \eta_4 \chi_i - \eta_5 \rho_i$。成功接单车辆因高额里程收益获正向大奖励，绕行与超时则产生扣分，未接单车辆获 0 奖励。
4. **单步群体标准化与梯度更新**：在 OSPO 模式下，系统计算 1,000 辆车在当前时步的即时奖励均值 $\mu_t$ 与标准差 $\sigma_t$。高于车队均值的分配动作被赋予正优势，低于均值甚至加剧车队收益离散的低效分配受到惩罚，Actor 网络直接通过 Clipped PPO 目标完成一轮梯度反向传播，全程无需回溯多步历史或调用 Critic。

### 损失函数 / 训练策略
共享策略网络 $\pi_\theta$ 的总体训练目标结合了非对称截断 PPO 损失、KL 散度正则化与方差调节项：
$$J(\theta) = \mathbb{E}\left[\min\left(\frac{\pi_\theta(u|s)}{\pi_{\theta^-}(u|s)} \hat{A}'(s,u), \text{CLIP}\left(\frac{\pi_\theta(u|s)}{\pi_{\theta^-}(u|s)}, 1-\epsilon, 1+\epsilon'\right) \hat{A}'(s,u)\right)\right] - \iota \text{KL}(\pi_\theta \parallel \pi_{\text{ref}})$$
超参数配置：采用非对称截断区间 $\epsilon = 0.2, \epsilon' = 0.28$ 以鼓励有效探索；KL 散度权重 $\iota = 0.5$；方差惩罚权重 $\alpha = 1$。网络架构采用 4 层全连接 MLP（隐藏层维度 128，LeakyReLU 激活），参数总量仅 20K。优化器采用 Adam，初始学习率 $10^{-4}$，衰减率 0.99，批次大小 256。折扣因子 $\gamma = 0.99$，训练上限 1,000 episodes，每 10 episodes 评估一次并动态更新参考检查点 $\pi_{\text{ref}}$。

## 实验关键数据

### 主实验
主实验在纽约曼哈顿真实网约车数据集（1,000 辆车，3,726 笔订单训练，全天 24 个独立时段测试）上与主流 DTDE、CTDE、CTCE 算法进行公平对比。各方法对比结果如下表所示：

| 方法 | 强化学习算法 | 模型参数量 | 显存占用 (GB) | 每轮耗时 (s) | 累计奖励 ($\times 10^3$) | 服务率 | 配送时间 (min) | 绕行时间 (min) | 接驾等待 (min) | 确认延迟 (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| **OSPO (本文)** | **OSPO** | **20K** | **3.82** | **30.22** | **11.00 ± 2.63** | **1.00 ± 0.00** | 12.32 ± 0.71 | 1.26 ± 0.41 | **6.71 ± 0.64** | **0.00 ± 0.00** |
| **ST-GRPO (本文)** | **ST-GRPO** | **20K** | 5.17 | 33.75 | 10.90 ± 2.61 | **1.00 ± 0.00** | 12.40 ± 0.73 | 1.42 ± 0.52 | 7.33 ± 0.60 | **0.00 ± 0.00** |
| DeepPool | IDDQN | 20K | 3.97 | 35.36 | 10.41 ± 2.34 | 0.99 ± 0.02 | 12.20 ± 1.43 | 1.24 ± 0.90 | 8.67 ± 1.23 | 0.01 ± 0.03 |
| BMG-Q | IDDQN+GAT | 117K | 4.28 | 62.76 | 10.88 ± 2.35 | 1.00 ± 0.01 | 10.61 ± 0.70 | 0.59 ± 0.59 | 7.62 ± 0.23 | 0.00 ± 0.02 |
| HIVES | QMIX+GRU | 16M | 6.01 | 69.17 | 10.70 ± 2.32 | 0.99 ± 0.02 | 10.81 ± 0.51 | 0.84 ± 0.79 | 8.13 ± 0.31 | 0.00 ± 0.01 |
| Enders et al. | MASAC | 118K | 8.19 | 91.82 | 9.77 ± 2.41 | 0.99 ± 0.02 | 12.65 ± 0.52 | 2.72 ± 0.33 | 8.05 ± 0.18 | 0.06 ± 0.20 |
| CEVD | VD (CTCE) | 23K | 21.45 | 80.44 | 10.71 ± 2.36 | 1.00 ± 0.01 | 11.95 ± 0.79 | 1.12 ± 0.85 | 8.02 ± 0.88 | 0.00 ± 0.01 |
| Hoppe et al. | COMA | 167K | 9.78 | 192.70 | 9.93 ± 2.43 | 0.99 ± 0.02 | 12.54 ± 0.61 | 2.54 ± 0.43 | 8.10 ± 0.58 | 0.02 ± 0.08 |

### 泛化与扩展实验（纽约皇后区稀疏大场景）
为了检验算法在低订单密度、更大地理跨度复杂场景下的泛化能力，论文在纽约皇后区（Queens）数据集（500 辆车，2,024 笔订单，拼车难度显著增加）上开展了评测：

| 方法 | 累计奖励 | 服务率 | 配送时间 (min) | 绕行时间 (min) | 接驾等待 (min) | 确认延迟 (min) |
|---|---|---|---|---|---|---|
| DeepPool | 5222.85 | 0.64 | 11.24 | 1.84 | 12.30 | 0.21 |
| BMG-Q | 5362.00 | 0.66 | 9.63 | 1.08 | 12.98 | 0.27 |
| HIVES | 3560.80 | 0.60 | 8.30 | 0.36 | 14.67 | 0.41 |
| Enders et al. | 4543.68 | 0.61 | 10.41 | 0.85 | 13.39 | 2.25 |
| CEVD | 4388.83 | 0.62 | 11.61 | 1.33 | 13.74 | 0.29 |
| Hoppe et al. | 4728.93 | 0.63 | 9.78 | 0.53 | 13.45 | 2.18 |
| **ST-GRPO (本文)** | 5365.89 | 0.64 | 10.56 | 1.86 | 12.21 | **0.12** |
| **OSPO (本文)** | **5521.74** | **0.67** | 11.37 | 2.21 | **11.88** | 0.21 |

### 关键发现
- **接驾等待与确认耗时大幅缩减**：在曼哈顿测试中，OSPO 将乘客接驾等待时间压减至 6.71 分钟（对比 DeepPool 的 8.67 分钟降低 22.6%，对比次优 BMG-Q 的 7.62 分钟降低 11.9%），订单确认耗时基本降为 0，从而在晚高峰极端拥堵场景下实现了 100% 的订单履约服务率。
- **极致的计算与内存轻量化**：相较于采用图注意力网络（BMG-Q）或复杂混合网络（HIVES 16M 参数、CEVD 21.45GB 显存），OSPO 参数量仅 20K，显存占用仅 3.82GB，单轮训练耗时仅 30.22 秒，显存消耗比 CEVD 减少 82%，训练速度比 COMA 提升 6.3 倍。
- **OSPO 优于 ST-GRPO 的内在机理**：在皇后区大范围稀疏场景中，OSPO（奖励 5521.74，服务率 0.67）显著超越 ST-GRPO（奖励 5365.89，服务率 0.64）。这是由于在有限仿真周期（30 分钟）内，部分车辆在最后几步接单导致长期累积回报存在截断边界扰动，而 OSPO 仅依据单步即时归一化奖励更新，对有限时间步的边界方差具有天然免疫力。
- **消融模块的必要性**：消融实验表明，去除奖励归一化后 OSPO 性能出现断崖式下跌，退化为短视贪心策略；去除历史方差惩罚与 KL 散度约束则会导致训练震荡与策略漂移，证明两项正则化项对于维护价值同质性至关重要。

## 亮点与洞察
- **将 LLM 策略优化先验成功迁移至大规模物理系统**：巧妙识破了同质 Robotaxi 车队与多 token 生成的数学同构性，利用跨智能体统计打破了传统 GRPO 多轨迹采样的算力枷锁。
- **颠覆了 MARL 依赖多步自举的直觉**：通过严格的 $\beta$-混合时间尺度分离定理证明了"一步足矣"（One Step is Enough），为受困于 Critic 偏差的同质多智能体系统提供了极简且严密的理论下界。
- **对自动驾驶网约车落地具有极高工程价值**：仅需 4 层 MLP 与 3.8GB 消费级显卡即可调度千车规模的高并发派单系统，彻底摆脱了大模型或重型图网络难以在车载/边缘端高效微调的掣肘。

## 局限与展望
- **强依赖车队同质性假设**：当前理论建立在相同车型、速度与容量的前提下，难以直接推广至混合有人驾驶（网约车）、车型混合（4座/6座/SUV）或异构电量约束的混合调度场景。
- **依赖路网快速混合条件**：在存在极端物理隔离（如跨海大桥严重拥堵、偏远郊区孤立孤岛）的城市拓扑中，路网混合时间若显著拉长，残差项 $\epsilon_{i,t}$ 将难以忽略，可能需要分区域局部建模。
- **未来方向**：探索异构智能体下的聚类相对策略优化，以及将 OSPO 推广至多式联运和无人配送机器人物流网络。

## 相关工作与启发
- **vs DeepPool / BMG-Q (DTDE)**: DeepPool 与 BMG-Q 依赖 IDDQN 及图神经网络逼近局部 Q 值，智能体间非平稳性导致 Q 值高估且训练较慢；本文直接剔除 Q 网络，通过车队全局归一化优势引导隐式协作。
- **vs HIVES / CEVD (CTDE / CTCE)**: HIVES 与 CEVD 尝试通过值分解与超网络解决信用分配，但网络参数随智能体数量激增导致维度灾难和巨大显存开销；本文证明同质多智能体在快速混合下价值同质，无需值分解网络即可实现精准信用分配。
- **vs PPO / MAPPO**: MAPPO 在千车规模下由于中心化 Critic 输入维度爆炸而完全无法收敛；本文 ST-GRPO 与 OSPO 则完全绕过 Critic，训练极其平稳。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从理论上严格证明多智能体价值同质性并推导出单步相对策略优化，构思极为惊艳。
- 实验充分度: ⭐⭐⭐⭐⭐ 基于曼哈顿与皇后区大规模真实数据，评测指标涵盖服务率、接驾、绕行等全维度，包含详细消融。
- 写作质量: ⭐⭐⭐⭐⭐ 数学证明严谨，从 LLM 思考到网约车特性的脉络清晰易懂。
- 价值: ⭐⭐⭐⭐⭐ 为大规模交通与机器人系统 MARL 开辟了摆脱 Critic 估值偏差的全新轻量范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MeanFuser: Fast One-Step Multi-Modal Trajectory Generation and Adaptive Reconstruction via MeanFlow for End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/meanfuser_fast_one-step_multi-modal_trajectory_generation_and_adaptive_reconstru.md)
- [\[ICLR 2026\] SMART-R1: Advancing Multi-agent Traffic Simulation via R1-Style Reinforcement Fine-Tuning](../../ICLR2026/autonomous_driving/advancing_multi-agent_traffic_simulation_via_r1-style_reinforcement_fine-tuning.md)
- [\[CVPR 2026\] RLFTSim: Realistic and Controllable Multi-Agent Traffic Simulation via Reinforcement Learning Fine-Tuning](../../CVPR2026/autonomous_driving/rlftsim_realistic_and_controllable_multi-agent_traffic_simulation_via_reinforcem.md)
- [\[ICML 2025\] R3DM: Enabling Role Discovery and Diversity Through Dynamics Models in Multi-agent Reinforcement Learning](../../ICML2025/autonomous_driving/r3dm_enabling_role_discovery_and_diversity_through_dynamics_models_in_multi-agen.md)
- [\[ICCV 2025\] Beyond One Shot, Beyond One Perspective: Cross-View and Long-Horizon Distillation for Better LiDAR Representations](../../ICCV2025/autonomous_driving/beyond_one_shot_beyond_one_perspective_cross-view_and_long-horizon_distillation_.md)

</div>

<!-- RELATED:END -->
