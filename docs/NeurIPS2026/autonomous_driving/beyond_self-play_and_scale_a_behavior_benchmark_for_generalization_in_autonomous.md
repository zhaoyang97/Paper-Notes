---
title: >-
  [论文解读] Beyond Self-Play and Scale: A Behavior Benchmark for Generalization in Autonomous Driving
description: >-
  [NeurIPS 2026][自动驾驶][规划评测基准] 针对大规模强化学习自动驾驶策略缺乏标准化评测、基准场景交互度严重匮乏以及评估交通流单一等断层问题，本文提出了 BehaviorBench 评测套件，通过跨模拟器接口连接 nuPlan、基于 WOMD 构建 1k 高交互筛选切分、并引入覆盖多驾驶风格与行为克隆的异构交通智能体，揭示了纯自博弈 RL 策略在跨行为场景下的严重过拟合缺陷，并提出了融合规则安全性与强化学习博弈能力的 PDM+PPO 强基线。
tags:
  - "NeurIPS 2026"
  - "自动驾驶"
  - "规划评测基准"
  - "强化学习泛化"
  - "交互多样性"
  - "混合规划器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/autonomous_driving/beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/autonomous_driving/beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Self-Play and Scale: A Behavior Benchmark for Generalization in Autonomous Driving

**会议**: NeurIPS 2026  
**arXiv**: [2605.10034](https://arxiv.org/abs/2605.10034)  
**OpenReview**: [https://openreview.net/forum?id=Z1EcOqde6o](https://openreview.net/forum?id=Z1EcOqde6o)  
**代码**: [https://github.com/boschresearch/behavior-bench/](https://github.com/boschresearch/behavior-bench/)  
**领域**: 自动驾驶  
**关键词**: 自动驾驶、规划评测基准、强化学习泛化、交互多样性、混合规划器  
**网页版**: [https://papernotes.org/NeurIPS2026/autonomous_driving/beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous/](https://papernotes.org/NeurIPS2026/autonomous_driving/beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous/)  

## 一句话总结
针对大规模强化学习自动驾驶策略缺乏标准化评测、基准场景交互度严重匮乏以及评估交通流单一等断层问题，本文提出了 BehaviorBench 评测套件，通过跨模拟器接口连接 nuPlan、基于 WOMD 构建 1k 高交互筛选切分、并引入覆盖多驾驶风格与行为克隆的异构交通智能体，揭示了纯自博弈 RL 策略在跨行为场景下的严重过拟合缺陷，并提出了融合规则安全性与强化学习博弈能力的 PDM+PPO 强基线。

## 研究背景与动机
近年来，高吞吐并行模拟环境（如 PufferDrive 和 GigaFlow）的突破打破了自动驾驶强化的算力瓶颈，使在数亿步乃至千亿步仿真中通过强化学习（RL）端到端训练驾驶策略成为可能。然而，这种在大规模自博弈中训练出的策略始终与学术界和工业界成熟的标准化评测基准相互割裂。由于训练环境与评估测试集之间缺乏兼容接口，大规模 RL 策略在权威闭环评测集上的真实能力与鲁棒性长期处于未知状态。

这一困境背后潜藏着当前自动驾驶评测体系的两大核心矛盾。首先是基准测试的复杂度与交互性严重虚标：以广泛使用的 nuPlan Val14 为例，测试场景绝大多数为常规简单工况，只需基于智能驾驶员模型（IDM）配合碰撞检测进行简单的直线跟车与巡航，即可取得接近满分的表现，甚至大幅超越前沿学习型规划器。这意味着现有基准几乎无法衡量多智能体博弈、拥堵协商与意图预判能力。其次是环境交互对象的极端单一性：绝大多数基准完全依赖规则化的 IDM 作为唯一的反应式背景车模型，但 IDM 行为模式高度规则且具备强避让倾向。大规模自博弈 RL 策略在训练和测试中反复对抗相同或单一的行为范式，极易陷入策略过拟合，学会利用特定物理与响应规则钻空子，而在面对激进变道、保守犹豫或人类真实意图时发生灾难性失效。即使将训练规模扩展至 $10^{11}$ 个 agent steps，这种跨行为的泛化鸿沟依然无法弥合。

针对这一系列痛点，本文的切入角度是打破「单一模拟器、简单场景集、单一背景车」的评测封闭环，从评估兼容性、场景博弈深度和交互多样性三个维度重新构建标准化基准。**核心 idea：构建包含模拟器双向评测桥接、基于 WOMD 提取的高交互场景集（Interactive1k）以及覆盖多驾驶风格的异构交通智能体套件的 BehaviorBench，系统揭示自博弈规模化训练的跨行为泛化瓶颈，并提出结合规则安全回退与强化学习博弈动作的 PDM+PPO 混合规划基准。**

## 方法详解

### 整体框架
BehaviorBench 是首个连接高吞吐量强化学习模拟器 PufferDrive 与标准化基准（nuPlan、interPlan）的综合评测框架。系统端到端包含三层支撑架构：底层为基于 PufferDrive 的高性能闭环仿真与 nuPlan AbstractPlanner 双向桥接层；中层为从 Waymo 开放运动数据集（WOMD）中依据交互度评分 $S_{\text{int}}$ 精准提取的 Interactive1k 与对照组 Random1k 场景集；顶层则为集成规则型（IDM）、自回归生成型（SMART）、多风格条件化自博弈策略（PPO Aggressive / Normal / Cautious）以及日志回放（Expert）的异构交通智能体矩阵。

在规划决策侧，针对纯规则规划器过于保守而在复杂交互场景死锁、纯 RL 策略缺乏行为舒适度与跨智能体泛化能力的矛盾，本文提出了 PDM+PPO 混合规划器。该规划器在常规驾驶状态下优先采用具有严格安全约束的 PDM 生成轨迹，当所有规则候选轨迹均因阻挡或无可行进展而失效时，无缝切换至 PPO 策略，并在滚动预测下通过多目标综合评分函数筛选最优安全动作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入场景状态<br/>自车状态 + 邻近31目标 + 128车道段"] --> B["评测接口桥接与标准化指标计算<br/>PufferDrive-nuPlan 接口 + 综合评分"]
    B --> C["高交互场景提取与双基准划分<br/>WOMD 交互度指标 Sint 筛选 1k 场景"]
    C --> D["异构交通智能体矩阵驱动<br/>IDM / 奖励条件化 PPO / SMART / Expert"]
    D --> E["规则与强化学习混合决策<br/>PDM 主导 + PPO Top-K 滚动筛选回退"]
    E --> F["输出闭环控制量<br/>纵向加速度与前轮转向角"]
```

### 关键设计

**1. 评测接口桥接与标准化综合评分：解决高吞吐训练环境与权威基准割裂问题**

针对 PufferDrive 原生仅作为单向训练后端、无法在 nuPlan 等标准闭环套件下公平评测的历史局限，设计了双向适配层，完整实现了 nuPlan 的 AbstractPlanner 接口，使大规模 PPO 策略能够无缝导入 nuPlan Val14 和 interPlan 的官方验证管线。在此基础上，提出兼顾硬性安全与连续行车品质的标准化场景得分函数。评测指标将任务级终局判定与精细化驾驶行为解耦，采用乘积项对致命失误实行一票否决：

$$\text{Score}_{\text{scenario}} = \bigl(1-\mathbb{I}[\text{AF-Col}]\bigr)\,\bigl(1-\mathbb{I}[\text{Off-Road}]\bigr)\,\mathbb{I}[\text{Goal}] \cdot \bigl(w_{\text{cmf}} S_{\text{cmf}} + w_{\text{align}} S_{\text{align}} + w_{\text{ctr}} S_{\text{ctr}}\bigr)$$

其中，$\mathbb{I}[\text{AF-Col}]$ 为责权归属本车的主责碰撞指示函数（基于速度矢量、碰撞相对角度及车道漂移判定，避免将后车追尾或被动静止受撞误判为自车过错），$\mathbb{I}[\text{Off-Road}]$ 为驶出可行驶区域指示函数，$\mathbb{I}[\text{Goal}]$ 为在时限与阈值内抵达目标点。行为分量权重分别设为舒适度 $w_{\text{cmf}}=0.2$、车道对齐度 $w_{\text{align}}=0.5$ 与车道居中度 $w_{\text{ctr}}=0.3$。乘法结构确保任何发生主责碰撞、冲出路界或未能完成目标的规划器得分直接清零，而成功到达的轨迹则进一步按动力学平顺性与居中质量打分。

**2. 交互度评分驱动的高复杂度场景提取：打破简单跟车即可刷榜的虚假繁荣**

为剔除当前基准中大量「仅靠直线巡航即可通关」的平凡用例，本文基于 WOMD 真实交通日志建立了多维交互度评分公式 $S_{\text{int}}$，从近万个片段中系统抽取出最富博弈深度的 1,000 个场景构成 Interactive1k，并同步均匀抽取 1,000 个场景作为 Random1k 基准对照：

$$S_{\text{int}} = \lambda_{\text{lane}} \sum_{i} w_{i} \cdot \min\left(\frac{c_{i}}{\tau_{i}},\, 1\right)$$

该评分由 6 项关键要素加权组成，并由换道乘数 $\lambda_{\text{lane}}$ 进行调节（到达目标需转向或变道时为 1.0，仅直线行驶时降为 0.5）。6 个物理特征分量包含：真值轨迹相交的智能体数量 $c_{\text{cross}}$（权重 0.30，阈值 4）、近邻加权纵向加速度突变量 $c_{\text{accel}}$（权重 0.15，阈值 60）、近邻加权转向突变量 $c_{\text{steer}}$（权重 0.15，阈值 0.1）、碰撞时间低于 3 秒的时步总数 $c_{\text{ttc}}$（权重 0.20，阈值 60）、40 米范围内的初始邻近车密度 $c_{\text{agents}}$（权重 0.10，阈值 10）以及终点规划距离 $c_{\text{goal}}$（权重 0.10，阈值 100）。由此构建的 Interactive1k 密集覆盖合流区抢行、无保护左转与强行插队等极端交互工况，从源头上杜绝了简单规则跟车策略的投机通过。

**3. 跨行为范式的异构交通智能体矩阵：全面检验跨分布泛化与防过拟合能力**

为解决现有基准仅依赖单一 IDM 导致规划器过度拟合特定合作式动态的问题，构建了横跨规则、学习与人类分布的异构交通智能体套件。套件包含四大类别：其一是经典跟车规则 IDM；其二是多模式奖励条件化策略（Conditioned PPO），在网络输入端直接拼接由 10 维连续参数构成的奖励权重向量 $c \sim p(c)$，使单套参数在训练后即可根据条件向量分别具现为激进（Aggressive，高目标车速、低碰撞惩罚）、标准（Normal）与谨慎（Cautious，低速、高碰撞惩罚及强横向约束）三种截然不同的反应范式，以及同屏混杂的 Mix 模式；其三是基于 WOMD 大规模离线人类数据通过行为克隆训练的 100 万参数自回归密集生成模型 SMART，以每步 0.5 秒的动作标记自回归预测全场景动态；其四是完全不具备闭环反应能力的专家轨迹重放（Expert）。该套件使规划器不仅要面对规则避让车，还必须应对激进抢行、异常犹豫和完全无视自车的非反应交通流。

**4. 结合规则安全先验与强化学习博弈动作的混合规划器：突破保守死锁与鲁棒泛化瓶颈**

针对基于规则的 PDM 无法执行主动变道、遇复杂阻挡即停滞不前，以及纯 PPO 策略行为生硬、缺乏可解释舒适度约束的问题，提出了 PDM+PPO 级联混合规划算法。在每个控制步，首先运行 PDM 生成 15 条不同目标车速的 IDM 候选轨迹，并在周围目标匀速预测下计算交通合规、前向进展与安全评分。若所有 15 条候选轨迹的合规得分均为零（表明处于严重阻塞、无路可走或变道死锁状态），系统立刻触发强化学习避障机制。

在触发后，并不直接执行单一策略输出，而是从 PPO 的动作分布中提取概率最高的 Top-$K$（$K=8$）个离散动作，在底层仿真器中将每个动作展开前向滚动 $H_2=1.0\,\text{s}$（10 个仿真步），结合匀速预测轨迹进行碰撞、越界、进度和舒适度综合打分，挑选最优候选执行。这一机制以近乎零的调优成本，将规则规划的日常高可靠性与强化学习在复杂边界工况下的强穿透推进能力深度融合。

### 一个完整示例
在一个位于多车道汇流的无保护左转阻塞场景中，自车右前方受慢速直行车流遮挡，目标车道前方被故障停驶车辆占据。此时 PDM 规划器在前向 4 秒时域内生成 15 条 IDM 速度候选，检测到在原车道减速仍无法消除与静态障碍物的干涉距离，且规则上无法生成变道机动，15 条候选得分全部归零。混合规划器判定规则失效并接管控制权，从 PPO 策略网络的前向概率分布中提取前 8 个最高概率动作，分别模拟 1 秒内的不同转向与加速组合。前向模拟评估发现，直接大角度左打的动作因越界和对向车辆潜在冲突被扣分，而适度微降速并借道绕行的动作在综合评分函数下获得最高正收益，系统遂输出该动作轨迹成功绕过死锁点，随后一旦环境恢复常规车道跟随，控制权再次无缝交还给 PDM 维持平稳舒适巡航。

## 实验关键数据

### 主实验
在 Interactive1k 和 Random1k 两个评测集上，对比各规划器在面对不同背景交通智能体时的场景综合得分（Eq. 1，满分 100），以及在 nuPlan Val14 和 interPlan 官方基准上的表现。

| 场景划分 / 基准 | 规划器方案 | 对阵 IDM | 对阵 PPO (Aggr) | 对阵 PPO (Norm) | 对阵 PPO (Caut) | 对阵 Mix | 对阵 SMART | 对阵 Expert | 交通智能体平均 |
|---|---|---|---|---|---|---|---|---|---|
| **Interactive1k** | IDM | 15.05 | 20.52 | 15.70 | 12.13 | 19.62 | 19.24 | 12.44 | 16.37 |
| | PDM-Closed | 23.99 | 29.06 | 30.43 | 20.60 | 33.98 | 29.55 | 16.54 | 24.55 |
| | PPO (Self-Play) | 46.69 | **59.53** | 48.50 | 38.81 | 58.44 | 54.05 | 44.34 | 51.46 |
| | SMART | 27.72 | 33.29 | 36.20 | 37.65 | 34.86 | 33.20 | 21.49 | 29.51 |
| | **PDM+PPO (本文)** | **48.49** | 59.37 | **54.09** | **41.66** | **63.97** | **61.07** | **47.60** | **56.71** |
| **Random1k** | IDM | 55.22 | 58.91 | 52.77 | 50.65 | 57.30 | 55.16 | 53.61 | 55.58 |
| | PDM-Closed | 63.67 | 66.79 | 60.86 | 56.67 | 66.01 | 62.35 | 57.68 | 61.13 |
| | PPO (Self-Play) | 58.77 | 64.03 | 56.46 | 53.09 | 63.02 | 60.50 | 56.84 | 59.88 |
| | SMART | 47.71 | 48.01 | 46.13 | 49.59 | 47.52 | 47.10 | 42.79 | 45.63 |
| | **PDM+PPO (本文)** | **65.82** | **71.21** | **64.42** | **61.32** | **72.04** | **68.25** | **65.39** | **68.46** |

在既有标准化基准 nuPlan Val14 与 interPlan 上的对齐验证结果如下表所示：

| 基准测试 | 方法 | 综合得分 $\uparrow$ | 无主责碰撞率 $\uparrow$ | 碰撞时间得分 $\uparrow$ | 沿路径进展率 $\uparrow$ | 舒适度评分 $\uparrow$ | 可行驶区域 $\uparrow$ |
|---|---|---|---|---|---|---|---|
| **nuPlan Val14** | PDM-Closed | 92.13 | 97.90 | 93.83 | 90.26 | 94.72 | 99.46 |
| | DiffusionPlanner | 82.80 | – | – | – | – | – |
| | PPO | 67.24 | 91.46 | 62.52 | 92.26 | 39.18 | 99.19 |
| | **PDM+PPO (本文)** | **92.49** | **98.39** | 93.11 | 91.12 | 91.95 | **99.55** |
| **interPlan** | PDM-Closed | 41.68 | 91.25 | 90.00 | 44.91 | 93.75 | 100.0 |
| | DiffusionPlanner | 25.76 | – | – | – | – | – |
| | PPO | 42.10 | 90.00 | 65.00 | **69.62** | 11.25 | 93.75 |
| | **PDM+PPO (本文)** | **43.24** | **97.50** | **91.25** | 44.14 | 88.75 | 100.0 |

### 消融实验
针对 PDM+PPO 混合规划器中 PPO 备选动作分支的候选数 $K$ 与滚动前向预测时域 $H_2$ 进行关键参数敏感性消融（以 Interactive1k 和 Random1k 平均表现为准）：

| 配置项 | 参数设定 | Interactive1k 得分 | Random1k 得分 | 单步平均耗时 (ms) | 结果与特性说明 |
|---|---|---|---|---|---|
| **候选动作数 $K$** | $K=1$ | 47.8 | 61.2 | 12.4 | 退化为直接贪婪选择 PPO 动作，缺乏轨迹安全验证 |
| | $K=4$ | 53.6 | 65.5 | 18.7 | 多动作覆盖明显缓解了极端盲动碰撞 |
| | **$K=8$ (基准)** | **56.7** | **68.5** | **24.3** | 性能与算力拐点，收益趋于饱和，充分满足 10Hz 实时性 |
| | $K=16$ | 57.1 | 68.8 | 38.6 | 得分微增，但密集场景搜索开销接近翻倍 |
| **滚动时域 $H_2$** | $H_2=0$ 步 (0s) | 48.1 | 62.0 | 11.8 | 无前向积分，无法识别即将发生的动力学越界 |
| | **$H_2=10$ 步 (1.0s)**| **56.7** | 68.5 | **24.3** | 短时预测避免背景车恒速假设失效，博弈效果最佳 |
| | $H_2=20$ 步 (2.0s) | 54.3 | 68.9 | 36.1 | 交互场景下恒速预测误差放大，引发过度保守抑制 |
| | $H_2=40$ 步 (4.0s) | 51.2 | **69.1** | 58.7 | 交互集明显掉点；而简单集工况稳定，长时域收益略升 |

### 关键发现
- **基准复杂度决定排名反转**：在常规低交互的 Random1k 和 nuPlan Val14 上，以安全巡航见长的规则规划器 PDM 全面碾压 PPO；然而在强交互的 Interactive1k 与 interPlan 上，PPO 凭借激进博弈突破死锁，得分全面反超 PDM（例如 Interactive1k 平均得分 51.46 vs 24.55）。
- **纯自博弈在大规模训练下发生严重过拟合**：PPO 在面对与其自身同源的 PPO 智能体时主责碰撞率低至 0.5%，但一旦切换为不退让的日志回放 Expert 智能体，碰撞率暴增至 21.2%；针对 IDM 智能体的碰撞率也是自对弈的近 10 倍。更重要的是，将自博弈训练步数从 $10^9$ 推进至 $10^{11}$ 时，对 IDM 的碰撞率完全没有单调下降趋势，证明单靠规模扩展自博弈无法解决行为分布泛化问题。
- **混合规划兼顾安全与穿透能力**：PDM+PPO 在保留 PDM 高舒适度与零越界优势的同时，借助 PPO 突破了规则变道死锁，在所有背景车设定下均稳定保持最高总分，并将 interPlan 上的无碰撞率推升至 97.50%。

## 亮点与洞察
- **多维度闭环评测基准设计**：BehaviorBench 通过交互度量化抽样、跨平台双向兼容以及多风格交通智能体注入，彻底终结了单纯依靠 IDM 跟车即可在 nuPlan 等基准上获得虚高得分的现象，为规划界提供了货真价实的试金石。
- **自博弈强化学习的「虚假繁荣」实锤证据**：实验无可辩驳地揭示了仅靠自博弈进行规模化强化学习训练会陷入「自适应自强化」盲区，策略过拟合于合作对手的动态规律，凸显了引入多样化人类对齐或行为条件化机制的必要性。
- **轻量级规则-学习混合互补架构**：无需对 PPO 进行极其痛苦的复杂奖励超参微调，仅靠极简奖励训练高层探索动作，并在推断期借由规则评分器与短时滚动前向滤波，便能以极低算力消耗打磨出兼具安全性与博弈能力的高性能驾驶策略。

## 局限与展望
- **作者承认的局限**：当前 BehaviorBench 尚未在仿真物理层显式集成交通信号灯（Traffic Lights）与停车标志（Stop Signs）的细粒度交互逻辑，目前通过终点到达即移出场景进行折衷规避，未来需补充全要素信控支持。
- **自身分析的局限**：在 PDM+PPO 的应急动作滚动评估中，背景交通流依然沿用了固定的匀速预测（Constant-Velocity Prediction）假设。在极端多车博弈中，忽略自车候选动作对周围车辆产生的即时反馈诱导，可能导致评估在长时域下趋于保守。
- **后续改进方向**：可进一步将基于条件扩散或自回归生成模型（如 SMART）的交互预测网络引入滚动评分回路，并在强化学习训练阶段采用自适应对抗对手采样，进一步压缩策略对非合作交通参与者的鲁棒性缺口。

## 相关工作与启发
- **vs PufferDrive / GPUDrive**: 后者聚焦于通过 C 后端或 GPU 并行提供数百万 FPS 的超高速训练吞吐量，但缺乏标准化的评估协议与基准连接；本文在此基础上补齐了完整的评估生态、双向 nuPlan 接口与多智能体评测基准。
- **vs nuPlan (Val14) / interPlan**: nuPlan Val14 场景大多为简单巡航，且背景车仅依赖单调的 IDM；interPlan 虽引入了 80 个手工设计长尾场景，但规模极小且仅通过调整 IDM 参数变体。本文基于真实 WOMD 自动提取了 1,000 个高交互场景，并提供了涵盖人类行为克隆模型与条件强化学习在内的多类背景车。
- **vs GigaFlow**: GigaFlow 依赖极端庞大的算力预算（10天，16亿公里虚拟里程）在训练期遍历庞大的连续奖励权重分布以获取泛化能力；本文则证明了在常规训练预算下，利用轻量级规则与强化学习混合架构（PDM+PPO）同样能达成甚至超越单一策略的泛化表现。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统攻克自动驾驶大规模强化学习与成熟规划评测基准割裂的问题，提出了完整的异构交通评估体系。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 WOMD 千级双场景切分、nuPlan 与 interPlan 官方套件对齐、五种主流规划器及八种交通智能体组合的全面交叉评测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题剖析深刻透彻，评测指标定义精准严密，消融与对比实验详实且具有强大的启发性。
- 价值: ⭐⭐⭐⭐⭐ 为自动驾驶规划领域指出了「自博弈规模化不等于跨行为泛化」的关键认知盲区，并贡献了高质量的开源基准与强基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://papernotes.org/NeurIPS2026/autonomous_driving/maple_latent_multi-agent_play_for_end-to-end_autonomous_driving/)
- [\[NeurIPS 2026\] DriveSpatial: A Benchmark for Spatiotemporal Intelligence in VLMs for Autonomous Driving](https://papernotes.org/NeurIPS2026/autonomous_driving/drivespatial_a_benchmark_for_spatiotemporal_intelligence_in_vlms_for_autonomous_/)
- [\[NeurIPS 2026\] nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving](nureasoning_a_reasoning-centric_dataset_and_benchmark_for_long-tail_autonomous_d.md)
- [\[ICLR 2026\] SPACeR: Self-Play Anchoring with Centralized Reference Models](../../ICLR2026/autonomous_driving/spacer_self-play_anchoring_with_centralized_reference_models.md)
- [\[ECCV 2026\] SkyLume: A Large-Scale Multi-Illumination Aerial Benchmark for Urban Scene Reconstruction and Beyond](https://papernotes.org/ECCV2026/autonomous_driving/skylume_a_large-scale_multi-illumination_aerial_benchmark_for_urban_scene_recons/)

</div>

<!-- RELATED:END -->
