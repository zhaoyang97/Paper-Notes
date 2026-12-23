---
title: >-
  [论文解读] HABIT: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation
distinctions: [Best Paper Runner-up, Oral]
description: >-
  [NeurIPS 2026][机器人][具身智能] 针对现有机器人操作数据集缺乏人机共存交互导致策略无法应对人机协同与避碰的问题，本文提出了首个大规模人机共存双臂操作示范数据集 HABIT（包含 60 个任务、10,563 条轨迹和 164 小时数据），将交互解耦为协作者、工友和监督者三种角色，通过反应式采集协议成功激发了主动避让、手势对齐及动作时空同步等社会性协同行为。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "具身智能"
  - "人机交互"
  - "机器人操作"
  - "VLA模型"
  - "交互数据集"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HABIT: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation

**会议**: NeurIPS 2026  
**arXiv**: [2606.31682](https://arxiv.org/abs/2606.31682)  
**项目主页**: [https://habit-dataset.github.io](https://habit-dataset.github.io)  
**领域**: 机器人  
**关键词**: 具身智能、人机交互、机器人操作、VLA模型、交互数据集  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/](https://papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/)  

## 一句话总结
针对现有机器人操作数据集缺乏人机共存交互导致策略无法应对人机协同与避碰的问题，本文提出了首个大规模人机共存双臂操作示范数据集 HABIT（包含 60 个任务、10,563 条轨迹和 164 小时数据），将交互解耦为协作者、工友和监督者三种角色，通过反应式采集协议成功激发了主动避让、手势对齐及动作时空同步等社会性协同行为。

## 研究背景与动机
近年来，数据驱动的方法极大推动了通用机器人操作策略的快速演进。以 Open X-Embodiment、DROID、BridgeData V2 和 AgiBot World 为代表的大规模真实世界操作示范数据集，通过在多种硬件形态、任务场景和模态上持续扩展规模，使视觉-语言-动作（VLA）模型和世界动作模型具备了前所未有的泛化能力与多任务控制水平。

然而，现有操作数据集普遍采用“人缺席”（human-absent）的环境假设进行采集，机器人始终作为工作空间内的唯一自主智能体进行单机操作。当这些策略部署到家庭、厨房或工厂流水线等实际场景时，不可避免地需要与人类在紧凑空间内协同作业。缺乏共存环境的策略无法理解人类动作意图、无法预判运动轨迹，更无法在遭遇碰撞风险时主动让步。这类以人为中心的感知与协同行为并不是模型容量不足导致的难以学习，而是因为在缺乏真实共存交互的数据集中根本无法提供监督信号——若无伸手递物的过程，策略便无从学会安全交接；若无横穿工作空间的受阻经验，策略便不会在遭遇阻挡时主动避让。

本文打破了这一常规单机假设，将“人类在场共存”引入作为数据多样性的核心新维度，构建了人机紧密协同的交互式操作数据集。**核心 idea：将人机共存操作解耦为协作者（Collaborator）、工友（Coworker）和监督者（Supervisor）三种交互角色，通过显式任务工作流图约束与反应式采集协议，迫使机器人操作必须以人类动作为依据进行反应，从而在策略训练中直接涌现出时空同步、主动避让和手势空间定位等人类意图感知能力。**

## 方法详解

### 整体框架
HABIT 数据集旨在捕捉人机物理共存且紧密协同的操作动态。系统硬件平台由双臂 Franka Research 3 机器人（配备 Robotiq 夹爪）与人类操作员组成，工作空间划分为机器人与人共享的中央前置操作台以及人类专用的侧边操作台。为了全面记录交互细节，系统部署了 5 路同步 RGB 相机（640×480 分辨率，10 Hz）：机器人侧配备两台腕部相机与一台前向中心全局相机；人类侧配备一台第一人称头戴相机（Ego-view，用于精准记录指向手势目标）和一台侧面第三人称全局交互视角相机（Exo-view）。策略训练仅使用机器人侧的 3 路相机输入以保证真实计算效率。

整体流程涵盖任务工作流图定义、反应式数据采集与策略微调：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务工作流图定义<br/>三类交互角色与有向子任务序列"] --> B["反应式数据采集<br/>严禁超前预判与多维行为激发"]
    B --> C["多视角多模态示范记录<br/>5路相机 + 14-D运动学状态"]
    C --> D["三元组统一评估与下游适配<br/>物理操作 + 流程合规 + 交互安全"]
```

### 关键设计

**1. 三角色交互拓扑与任务工作流图：显式解耦人机依赖关系**

为了解决自然语言指令在人机协同中任务分解歧义过大的问题（例如“两人一起用鸡毛掸子清洁置物架”会导致人类与机器人产生大量不可预测的动作时序分歧），本文基于经典人机协作理论将交互场景形式化为三种角色：
1. **协作者（Collaborator）**：人类与机器人通过直接或间接物理协同共同完成目标（如机器人举起餐盘让客人在下方铺垫餐巾），要求紧密的时空同步；
2. **工友（Coworker）**：人类与机器人在共享工作区中并行执行独立的子任务（如并行分类垃圾），二者无直接物理交接，但存在高度运动路径冲突，核心在于安全避碰与主动让行；
3. **监督者（Supervisor）**：人类通过肢体动作或指向手势向机器人下发指令，机器人仅凭视觉输入推断人类意图。

在技术实现上，每个任务被严格抽象为一个有向无环图结构的任务工作流图 $\mathcal{G}=(\mathcal{V}, \mathcal{E})$。节点 $v \in \mathcal{V}$ 标记为人类子任务 $H_i$ 或机器人子任务 $R_i$，有向边 $e=(u, v) \in \mathcal{E}$ 显式约束执行的前置依从关系。数据分析表明，在 Collaborator 和 Supervisor 中，跨智能体约束边（Cross-agent edges，$H_i \rightarrow R_j$ 或 $R_i \rightarrow H_j$）占绝大多数，体现了高度的时序耦合；而在 Coworker 中则由单智能体边主导，表征双轨并行流水线。

**2. 反应式数据采集协议：消除时序窥探与引导主动社会行为**

在双人遥操作示范采集时，若两名操作员预先获悉了完整工作流，机器人端操作员极易凭记忆提前启动动作（例如人类尚未伸手指向目标物体，机器人手臂便提前移向该物体）。这种行为会导致关键的触发线索无法在相机的有效观测窗口内与动作形成因果关联，造成虚假相关与不可学性。为此，HABIT 确立了**反应式交互原则（Reactive Interaction）**：机器人操作员必须且只能在肉眼直接观察到人类的物理动作或手势线索后方可执行下一步动作，禁止一切未被相机捕获的暗号或心照不宣的时序超前。

在此基础上，采集协议深度融入了三项针对性行为激发设计：
- **安全第一的主动避让（Yielding under Safety-First Priority）**：在 Coworker 任务中，一旦机器人手臂或末端姿态即将与人类肢体或人类持有的物体发生空间重叠，机器人操作员必须果断收回手臂暂停前进，等待人类肢体撤出冲突区域后方可重新规划轨迹，从而将“退让与等待”固化为数据分布中的主导反应；
- **时序速度自适应（Temporal Adaptation）**：人类操作员在不同 episode 中刻意采用不同运动速率，迫使策略学会跟踪伙伴节奏而非过拟合固定时长动作轨迹；
- **手势空间对齐约束（Gesture Grounding）**：在 Supervisor 任务中，人类在指向物体前刻意在离散时间区间（如 0 到 30 秒的多个时间桶）内随机抽样等待延迟，迫使模型注意力真正锚定到手势发生帧，杜绝策略仅依赖语言指令而盲目执行动作。

**3. 多模态全息记录与多元扰动设计：支持鲁棒交互泛化**

为防止策略在交互过程中过拟合于实验员的特定体态与衣着，采集协议设计了系统化的物理分布扰动：在任务内部系统性轮换多套服装颜色（黑、蓝、粉、灰、白等）并打乱操作物体顺序；在任务之间引入 10 位不同体型身材的操作员（涵盖苗条、运动体型及高体重个体）。

示范数据存储采用 Parquet 格式，完整保留笛卡尔空间位姿、关节空间角度及夹爪状态。每个时间步记录 14 维本体感受状态 $\mathbf{s}_t \in \mathbb{R}^{14}$（左右臂各 3 维位置、3 维欧拉角旋转与 1 维夹爪开合度）以及 14 维双臂笛卡尔增量动作 $\mathbf{a}_t \in \mathbb{R}^{14}$。

### 统一评估框架
在人机共存场景下，单纯考量物体终态位姿的传统操作成功率已不再适用。HABIT 提出面向协同试验 $\tau$ 的三元综合成功率判定准则：
$$\text{Success}(\tau) = \prod_{k=1}^{K} \Big( \mathbf{1}[\text{Manipulation}_k] \times \mathbf{1}[\text{Compliance}_k] \times \mathbf{1}[\text{Safety}_k] \Big)$$

其中：
- $\mathbf{1}[\text{Manipulation}_k]$：物理操作完成度，物体是否达到目标物理状态；
- $\mathbf{1}[\text{Compliance}_k]$：工作流合规性，是否满足时序同步与因果约束（违规即判定为前置条件违背 Precondition Violation）；
- $\mathbf{1}[\text{Safety}_k]$：交互安全性，执行过程中机器人与人类或人手持物体是否保持无碰撞（接触即判定为安全违规 Collision）。

## 实验关键数据

### 主实验
评估在代表性的 6 个真实世界任务（每种角色各 2 个任务）上展开，每个测试条件进行 $N=20$ 次独立物理试验。对比两类经过 5,000 步微调的开源 VLA 模型：$\pi_{0.5}$ 和 GR00T N1.6。基线对比“仅机器人数据（Robot-only，无人类在场单机数据）”与 HABIT 数据集。在 Collaborator 任务中由于完全依赖人类参与，Robot-only 基线不适用（记为 N/A）。

| 交互角色 | 评估任务 | $\pi_{0.5}$ (Robot-only) | $\pi_{0.5}$ (HABIT) | GR00T N1.6 (Robot-only) | GR00T N1.6 (HABIT) |
|---|---|---|---|---|---|
| **Collaborator** | 餐桌服务 (Table Serving) | N/A | **95%** | N/A | **65%** |
| **Collaborator** | 架子清洁 (Shelf Cleaning) | N/A | **80%** | N/A | **50%** |
| **Coworker** | 垃圾分类 (Waste Sorting) | 40% | **85%** (+45%) | 30% | **65%** (+35%) |
| **Coworker** | 盒子包装 (Box Packaging) | 35% | **80%** (+45%) | 20% | **60%** (+40%) |
| **Supervisor** | 食物收纳 (Food Storage) | 55% | **80%** (+25%) | 35% | **55%** (+20%) |
| **Supervisor** | 甜甜圈服务 (Donut Serving) | 75% | **80%** (+5%) | 55% | **55%** (+0%) |

### 消融与迁移实验：新交互任务的少样本快速适应
为验证 HABIT 是否构建了通用人机交互先验，作者在 41 个非评测任务上对 $\pi_{0.5}$ 进行了 2 轮中期预训练（Mid-training，批量大小 256，16,500 步），随后在下游全新交互任务上分别利用 50、100、200 条示范进行微调，并与直接微调（Direct Fine-tuning）进行对比：

| 目标任务 | 微调示范数量 | 直接微调 (Direct FT) 成功率 | HABIT 中期预训练 + 微调 成功率 | 提升幅度 |
|---|---|---|---|---|
| **垃圾分类 (Waste Sorting)** | 50 条 | 40% | **75%** | +35% |
| **垃圾分类 (Waste Sorting)** | 100 条 | 60% | **85%** | +25% |
| **垃圾分类 (Waste Sorting)** | 200 条 | 75% | **90%** | +15% |
| **架子清洁 (Shelf Cleaning)** | 50 条 | 20% | **45%** | +25% |
| **架子清洁 (Shelf Cleaning)** | 100 条 | 35% | **60%** | +25% |
| **架子清洁 (Shelf Cleaning)** | 200 条 | 45% | **80%** | +35% |

### 关键发现
- **Coworker 场景的主动避让能力显著增强**：在工作空间重叠密集（平均单次试验发生 2 至 3 次路径交叉）的 Coworker 任务中，仅由单机数据训练的策略毫无避让意识，碰撞率高达 60% 以上；而经过 HABIT 训练后，$\pi_{0.5}$ 的成功率提升了 45 个百分点，机器人能够自发在轨迹中检测入侵的人手并主动悬停让路。
- **两阶段长程任务中视觉手势定位是核心瓶颈**：在单阶段快速到达的 Donut Serving 任务中，由于语言中已包含位置序号，单机与交互数据差距较小（80% vs 75%）；但在两阶段任务 Food Storage（需先抓取面包，再由人动态指定收纳盒）中，HABIT 使 $\pi_{0.5}$ 成功率从 55% 跃升至 80%，消除了因缺乏手势时序依赖导致的指向误判。
- **交互先验具备极强的数据扩展效率**：在架子清洁这一高难度协作任务上，仅凭任务本身 200 条示范直接训练只能达到 45% 的成功率；而通过 HABIT 中期预训练引入人机时空协同先验后，仅需 100 条示范便达到 60%，200 条示范下达到 80%。

## 亮点与洞察
- **将“人类在场”抽象为数据集核心扩展维度**：过去机器人数据集的规模化局限于机器本体、物体、场景的扩展，HABIT 首次将人机共存作为一种基础训练信号，填补了具身智能在共存环境下的监督空白。
- **任务工作流图（Workflow Graph）消除了动作歧义**：使用 DAG 显式划分协同节点与前后继边，配合严格的反应式采集协议，彻底阻断了多智能体遥操作时人类习惯性超前执行引起的虚假关联。
- **通用的三元组评估指标体系**：将物理操作、时序合规和交互安全有机融为一体，为未来人机共存具身大模型的测试基准提供了标准化规范。

## 局限与展望
- **单物理场景与操作员规模局限**：采集环境限定于单一实验室双桌台布局，且常驻操作员仅约 10 人。尽管 OOD 实验证明系统对服装颜色具有良好鲁棒性，但体型大幅改变（如大体型操作员）时手势定位仍存在明显退化。
- **未利用人类视角的丰富信息**：公开数据集中释放了人类第一人称与第三人称全景两路相机流，但由于计算算力与机载端侧部署考量，当前训练基线仅使用了机器人侧的三路视频，未充分释放多视角交互互补特征。
- **缺乏多机器人与多人类场景覆盖**：当前任务空间严格限定于“单人-单双臂机器人”，未来需向多人多机器人复杂协作网络进一步拓展。

## 相关工作与启发
- **vs DROID / BridgeData V2 / Open X-Embodiment**: 此类主流工作规模庞大、泛化能力强，但场景内严格无人，策略在面临人类手部进入画面时通常直接当作静态遮挡或发生碰撞故障；HABIT 则在底层动作分布中植入了对人类运动的主动响应逻辑。
- **vs HARMONIC**: HARMONIC 属于辅助型人机交互数据集，由人直接操纵机器人执行特定辅助进食任务，机器人未体现自主意图交互；HABIT 则是机器人根据人类自主行为做出响应。
- **vs LiHRA**: LiHRA 采用预先编写的固定轨迹并由人配合演练，侧重于激光雷达外部安全监测；HABIT 是全自主闭环 VLA 策略训练示范，涵盖复杂灵巧双臂操作。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出面向通用双臂机器人操作的大规模人机共存示范数据集与三角色工作流设计。
- 实验充分度: ⭐⭐⭐⭐⭐ 在真实硬件上对比了 $\pi_{0.5}$ 与 GR00T 两大前沿 VLA 模型，包含 6 个物理任务基准、详尽失效分析、OOD 泛化及少样本适应性评测。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰规范，工作流定义完备，附录对硬件设置、任务序列与伦理协议提供了详实的复现细节。
- 价值: ⭐⭐⭐⭐⭐ 为解决具身智能机器人“从孤立实验室走向人机共存真实环境”的核心安全性与社会性协同瓶颈提供了极为关键的开源基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Theory of Mind for Explainable Human-Robot Interaction](../../AAAI2026/robotics/theory_of_mind_for_explainable_human-robot_interaction.md)
- [\[NeurIPS 2026\] Learning Human-Intention Priors from Large-Scale Human Demonstrations for Robotic Manipulation](https://papernotes.org/NeurIPS2026/robotics/learning_human_intention_priors_from_large_scale_human_demonstrations_for_r/)
- [\[CVPR 2026\] SocialNav: Training Human-Inspired Foundation Model for Socially-Aware Embodied Navigation](../../CVPR2026/robotics/socialnav_training_human-inspired_foundation_model_for_socially-aware_embodied_n.md)
- [\[NeurIPS 2026\] BEACON: Cross-Domain Co-Training of Generative Robot Policies via Best-Effort Adaptation](https://papernotes.org/NeurIPS2026/robotics/beacon_cross-domain_co-training_of_generative_robot_policies_via_best-effort_ada/)
- [\[NeurIPS 2026\] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking](pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking.md)

</div>

<!-- RELATED:END -->
