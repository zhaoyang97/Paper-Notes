---
title: >-
  [论文解读] Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring
description: >-
  [NeurIPS 2026][机器人][视觉语言动作模型 (VLA)] Hide-and-Seek 将视觉语言动作模型（VLA）的运行时故障检测形式化为粗粒度弱监督学习问题，仅凭轨迹级成功/失败标签，联合跨轨迹极值对比与轨迹内时序突变对比目标自适应搜寻潜在故障信号，并结合泛函共形预测实现高准确率、低延迟的实时安全监控与策略引导。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "视觉语言动作模型 (VLA)"
  - "运行时故障监测"
  - "弱监督学习"
  - "对比学习"
  - "共形预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring

**会议**: NeurIPS 2026  
**arXiv**: [2605.30834](https://arxiv.org/abs/2605.30834)  
**代码**: [https://github.com/wisc-sharonli-lab/hide-and-seek](https://github.com/wisc-sharonli-lab/hide-and-seek)  
**领域**: 机器人  
**关键词**: 视觉语言动作模型 (VLA), 运行时故障监测, 弱监督学习, 对比学习, 共形预测  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/](https://papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/)  

## 一句话总结
Hide-and-Seek 将视觉语言动作模型（VLA）的运行时故障检测形式化为粗粒度弱监督学习问题，仅凭轨迹级成功/失败标签，联合跨轨迹极值对比与轨迹内时序突变对比目标自适应搜寻潜在故障信号，并结合泛函共形预测实现高准确率、低延迟的实时安全监控与策略引导。

## 研究背景与动机
视觉语言动作模型（VLA）能够直接接收自然语言指令与视觉多模态输入，实现跨环境与多样化任务的灵活泛化。然而，在真实机器人长时程操作或具身部署中，VLA 策略极易发生各类执行故障——例如在抓放物品时发生轻微滑脱、机械臂卡死在障碍物边缘或错误识别放置位置等。这些局部细微失误若未被及时察觉并制止，往往会级联演变为严重的不可逆碰撞或损坏。因此，构建一个能够在机器人执行过程中实时识别异常的运行时故障监测系统，对于保障具身智能系统的可靠性至关重要。

然而，现存的故障检测范式面临两大严峻瓶颈：一是监督信号的标注代价过高，由于机器人在长时程随机轨迹中的错误往往只发生在某个特定时间步，人工标注精确的步级（step-level）故障时间戳成本极其昂贵；近期方法（如 SAFE）退而求其次，将整条轨迹的“失败”标签机械地均匀赋给该轨迹内的每一个时间步，这导致大量在故障发生前的正常动作被错误地当作失败样本，引入了严重的标签噪声与表征混叠。二是计算复杂度与实时性冲突，基于动作重采样或测试时多次采样的不确定性估计方法（如 ACE、STAC）以及基于大型 VLM 的事后视觉评判方法（如 AHA、Qwen-VL 监视器），前向推理延迟通常高达数百毫秒甚至数秒，根本无法匹配高频控制（10-50Hz）的实时监控需求。

针对粗粒度轨迹监督与细粒度步级检测之间的粒度失配矛盾，本文提出一种“捉迷藏”（Hide-and-Seek）的全新视角：故障信号往往潜藏于失败轨迹中占大多数的正常行为序列中，监测器的任务是仅凭轨迹级最终结果这一线索，将潜藏的故障信号自适应“寻找”出来。**核心 idea：将 VLA 故障检测重构为粗监督对比学习，通过跨轨迹（inter-trajectory）对比拉开失败轨迹最危险步与成功轨迹最硬假阳性步的距离，再通过轨迹内（intra-trajectory）对比自适应锚定分数跃升突变点（故障起始点），促使故障发生前后的时序得分形成明显台阶式分离，无需任何人工时间戳标注即可获得结构化、高灵敏度的实时预警能力。**

## 方法详解

### 整体框架
Hide-and-Seek 的目标是在 VLA 策略执行过程中，仅依靠提取的紧凑潜在动作嵌入序列 $\tau_{\leq t} = (h_1, h_2, \dots, h_t)$，实时输出标量故障评分 $s_t = f_\phi(\tau_{\leq t}) \in [0, 1]$。系统整体工作流程分为动作表征提取、轻量时序检测器、双重粒度对比优化以及基于共形预测的动态报警四个阶段：首先从 VLA（如 OpenVLA、$\pi_0$、$\pi_{0.5}$）的内部动作头提取动作嵌入，经局部滑动窗口聚合平滑瞬时抖动；接着输入单层轻量级 LSTM 检测器输出每步分数；训练阶段联合 inter-trajectory 边界对比损失与 intra-trajectory 突变边界对比损失进行优化；推理阶段利用在成功校准集上建立的泛函共形预测带设定动态阈值 $\zeta_t$，在 $s_t \geq \zeta_t$ 时即刻触发故障停机或策略转向。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Obs["环境观测序列 (图像/文本/位姿)"] --> VLA["VLA 策略网络<br/>(OpenVLA / π0 / π0.5)"]
    VLA --> Emb["潜在动作嵌入提取与窗口聚合<br/>h_t ∈ R^d, 聚合窗口 w"]
    Emb --> Det["轻量序列检测器 (LSTM f_ϕ)<br/>输出每步故障标量 s_t ∈ [0, 1]"]
    Det --> Inter["跨轨迹极值对比 (L_inter)<br/>对齐失败最高分与成功最硬假阳性"]
    Det --> Intra["轨迹内时序跃升对比 (L_intra)<br/>自适应突变点 t_onset 前后得分分离"]
    Inter --> Train["联合粗监督训练"]
    Intra --> Train
    Det --> CP["泛函共形预测阈值 (ζ_t = μ_t + b_t)<br/>基于校准集成功轨迹构造动态安全带"]
    CP --> Alarm{"当前步得分 s_t ≥ ζ_t ?"}
    Alarm -->|是| Stop["触发故障警报 / 动作转向干预"]
    Alarm -->|否| Cont["允许策略继续平稳执行"]
```

### 关键设计

**1. 跨轨迹极值对比：自适应挖掘最显著的故障特征**
针对均匀标签分配（uniform labeling）将失败轨迹中早期正常动作误标为故障的标签噪声痛点，跨轨迹对比损失不再对每个时间步孤立分类，而是基于全局极值对比的思想：一条失败轨迹 $\tau_f \in \mathcal{D}_f$ 中至少包含一个能够揭示失败的决定性动作步（即最大得分步 $\max_{t} s_t$），而这一最高分应当显著高于一条成功轨迹 $\tau_s \in \mathcal{D}_s$ 中最形似失败的扰动动作（最硬假阳性，如机械臂抓取前的短暂停顿或避障微调）。为此设计带有间隔 $m_r > 0$ 的铰链对比损失：
$$\mathcal{L}_{\mathrm{inter}} = \frac{1}{|\mathcal{D}_f||\mathcal{D}_s|} \sum_{\tau_f \in \mathcal{D}_f} \sum_{\tau_s \in \mathcal{D}_s} \Big[ \max \Big( 0,\; m_r - \max_{1 \le t \le N_{\tau_f}} s_t + \max_{1 \le t \le N_{\tau_s}} s_t \Big) \Big]$$
该损失无需预先假定故障发生在哪一步，在训练反向传播中自适应将注意力集中在最显著的故障信号上，天然过滤掉了早期正常动作的干扰。

**2. 轨迹内时序跃升对比：无监督锚定故障起始点并拉开前后分布**
仅使用跨轨迹对比只能约束整条轨迹的单一最大值，无法对故障发生前后的整体时序演化进行结构化规整。针对这一缺陷，设计利用机器人在故障发生后不可逆偏离目标轨迹的特性，定义故障起始代理时间戳 $t_{\mathrm{onset}} = \arg\max_t (s_t - s_{t-1})$，即故障评分导数最大的突变点。随后对失败轨迹内部 $t_{\mathrm{onset}}$ 之前（正常阶段）与之后（故障阶段）的平均得分强行拉开间隔 $m_o > 0$：
$$\mathcal{L}_{\mathrm{intra}} = \frac{1}{|\mathcal{D}_f|} \sum_{\tau_f \in \mathcal{D}_f} \left[ \max \left( 0,\; m_o - \frac{1}{N_{\tau_f} - t_{\mathrm{onset}} + 1} \sum_{t \ge t_{\mathrm{onset}}} s_t + \frac{1}{t_{\mathrm{onset}} - 1} \sum_{t < t_{\mathrm{onset}}} s_t \right) \right]$$
在工程实现中，对 $t_{\mathrm{onset}}$ 索引计算执行截断梯度（stop-gradient），梯度仅流经被均值化的分数本身。通过先经跨轨迹预热再引入轨迹内时序对比，模型在无人工标注的情况下，自动学得了在正常动作区间保持低平、在故障点急剧上升并在后续区间保持高位的时序动力学结构。

**3. 泛函共形预测动态阈值：兼顾误报率理论保证与灵敏度**
固定常数阈值（如 $0.5$）无法适应不同任务和时间节点的动作表征固有方差（例如刚启动和复杂交接阶段的自然波动差异较大）。为此采用泛函共形预测（Functional Conformal Prediction），利用保留的成功校准轨迹集 $\mathcal{D}_{\mathrm{cal}}$ 计算各时间步经验均值 $\mu_t$ 与调制离散函数 $\sigma(t)$，推导出具备统计上界保证的时变动态安全阈值 $\zeta_t = \mu_t + h \cdot \sigma(t)$。它保证在新遭遇的成功轨迹上，轨迹级假阳性误报率受限于给定的显著性水平 $\alpha$（如 $0.15 \sim 0.25$），使系统在保证极低误报的前提下最大化故障捕获的及时性。

### 损失函数 / 训练策略
模型的总体优化目标为双重对比损失的加权和：
$$\mathcal{L} = \mathcal{L}_{\mathrm{inter}} + \lambda \, \mathcal{L}_{\mathrm{intra}}$$
训练过程采用两阶段预热机制：在前 $N_{\mathrm{warm}}$ 个 epoch（默认 50-100 轮）内仅激活 $\mathcal{L}_{\mathrm{inter}}$，促使检测器初步建立区分成功与失败极值的能力，待得分跃升点 $t_{\mathrm{onset}}$ 稳定后，再开启 $\mathcal{L}_{\mathrm{intra}}$ 规整局部时序分布。特征层面采用滑动窗口聚合（OpenVLA 取 $w=4$，$\pi_0$ 取 $w=8$，对应其动作分块 replanning 步长），单卡 A6000 仅需约 5 分钟即可完成全量训练。

## 实验关键数据

### 主实验
在 LIBERO-10（OpenVLA 与 $\pi_0$）、VLABench（$\pi_{0.5}$）以及真实世界 xArm 6 机械臂（CUBE 与 KITCHEN 任务）上与 12 种涵盖 OOD 检测、多样本采样不确定性、分类器（SAFE）及 VLM 监视器的方法展开评测。下表展示 LIBERO-10（OpenVLA）与真实机器人任务下的关键主实验对比（报告平衡准确率 bACC、时间加权准确率 TWA）：

| 数据集 / 策略 | 评测设置 | 指标 | 本文 (Hide-and-Seek) | 最优分类基线 (SAFE-MLP) | 提升 |
|---|---|---|---|---|---|
| LIBERO-10 (OpenVLA) | Seen 任务 | bACC ↑ | **0.852 ± 0.051** | 0.823 ± 0.036 | +2.9% |
| LIBERO-10 (OpenVLA) | Seen 任务 | TWA ↑ | **0.660 ± 0.035** | 0.630 ± 0.056 | +3.0% |
| LIBERO-10 (OpenVLA) | Unseen 任务 | bACC ↑ | **0.834 ± 0.036** | 0.775 ± 0.062 | +5.9% |
| LIBERO-10 (OpenVLA) | Unseen 任务 | TWA ↑ | **0.663 ± 0.010** | 0.590 ± 0.039 | +7.3% |
| LIBERO-10 ($\pi_0$) | Unseen 任务 | bACC ↑ | **0.892 ± 0.011** | 0.801 ± 0.083 | +9.1% |
| Real-World (xArm 6 CUBE) | Unseen 任务 | bACC ↑ | **0.914** | 0.797 | +11.7% |
| Real-World (xArm 6 CUBE) | Unseen 任务 | TWA ↑ | **0.800** | 0.650 | +15.0% |
| Real-World (xArm 6 KITCHEN) | Unseen 任务 | bACC ↑ | **0.972** | 0.878 | +9.4% |
| Real-World (xArm 6 KITCHEN) | Unseen 任务 | TWA ↑ | **0.876** | 0.768 | +10.8% |

### 消融实验
针对训练损失组件、检测器骨干网络以及与通用 VLM 监视器的延迟和精度对比，整理消融数据如下：

| 配置 / 对比维度 | 评测策略 / 模型 | 核心指标 (bACC ↑) | 推理延迟 / 状态说明 |
|---|---|---|---|
| 仅 $\mathcal{L}_{\mathrm{inter}}$ (无时序对比) | OpenVLA / $\pi_0$ | 0.825 / 0.856 | 缺少时序规整，时序警报延迟增加 |
| 仅 $\mathcal{L}_{\mathrm{intra}}$ (无跨轨迹对比) | OpenVLA / $\pi_0$ | 0.579 / 0.601 | 突变点崩溃，无法区分成功与失败轨迹 |
| 完整模型 ($\mathcal{L}_{\mathrm{inter}} + \mathcal{L}_{\mathrm{intra}}$) | OpenVLA / $\pi_0$ | **0.843 / 0.888** | 双重粒度协同，达到最优检测精度与时效 |
| 检测器架构：MLP | OpenVLA / $\pi_0$ | 0.765 / 0.743 | 仅利用单步特征，无法建模序列时序依赖 |
| 检测器架构：Transformer (单层) | OpenVLA / $\pi_0$ | 0.804 / 0.824 | 样本量受限下归纳偏置较弱，逊于循环网络 |
| 检测器架构：LSTM (默认) | OpenVLA / $\pi_0$ | **0.843 / 0.888** | 最佳序列归纳偏置与稳定性 |
| 对比 VLM 监视器 (Qwen3-VL-8B) | OpenVLA (LIBERO) | 0.712 (低 13.1%) | 延迟 2.343s（无法实现在线闭环部署） |
| 本文检测器 (Hide-and-Seek) | OpenVLA (LIBERO) | **0.843** | **延迟 0.001s（提速 2343 倍，支持 1000Hz）** |

### 关键发现
- **弱监督有效消除标签噪声**：直接在步级应用均匀轨迹标签（Uniform Labeling）训练会导致 bACC 大幅骤降（在 OpenVLA 上从 84.3% 暴跌至 64.9%，跌幅达 19.4%），证明机械传播标签会使大量正常前置动作严重污染故障判别边界。
- **无监督起始点逼近真实故障点**：模型通过得分导数最大处计算的代理起始点 $t_{\mathrm{onset}}$（平均在归一化时间戳 $0.417$），与人类及 GPT-5.2 视频精准标注的实际故障发生点（$0.401$）高度吻合，平均检测时延超前于真实发生点约 $+0.042$，使得系统能在机器人彻底卡死前提前数步实施安全干预。
- **支持闭环策略引导（Policy Steering）**：将 Hide-and-Seek 用作测试时验证器（Verifier），在每步采样多个动作候选并选择故障评分最低者执行，无需微调任何策略参数即可直接将 $\pi_0$ 在 LIBERO 上的任务成功率从 83.4% 提升至 87.4%（绝对提升 4.0%）。

## 亮点与洞察
- **粗粒度弱监督与具身安全监测的巧妙桥接**：将多示例学习（MIL）中的弱监督定位思想引入连续机器人轨迹故障诊断，仅用轨迹级别的成败标量标签，便自发诱导出高信噪比的时间步级故障信号，彻底摆脱了昂贵的微观时序数据标注。
- **极值对比与突变平滑双重驱动**：设计通过 inter-loss 捕捉峰值、intra-loss 规范阶跃的组合拳，不仅让极值在反向传播中自适应游走覆盖困难负样本，还利用导数最大点实现了零人工干预的故障发生时序分割。
- **极端轻量可实装**：推理只需输入动作隐状态过单层 LSTM，耗时仅 1ms，相比百亿参数多模态大模型的视觉问答监视器提速 2000 倍以上，且在 unseen 新任务上表现出卓越的零样本迁移泛化能力。

## 局限与展望
- **依赖 VLA 内部动作表征的隐式感知质量**：检测器直接依赖 VLA 提取的内部 token/头嵌入。若基础策略本身存在严重视觉幻觉（即从输入特征上根本没有表征出环境里的错误），基于隐状态的检测器将难以察觉此类感知盲区。
- **无法直接给出细粒度语义故障原因**：虽然能够高灵敏度指示“发生故障”以及“故障时间步”，但无法像大型 VLM 监视器那样输出“抓取夹爪偏移左侧 2 厘米”等自然语言可解释性诊断，需进一步结合轻量多模态解释头。
- **未来方向**：探索检测器反向对齐强化学习奖励（RLHF / RLAIF）以加速策略自愈，以及在双臂甚至人形高自由度整机控制平台上的连续部署。

## 相关工作与启发
- **vs SAFE (Gu et al., NeurIPS 2025)**：SAFE 同样从冻结 VLA 提取特征训练分类器，但假设整条失败轨迹的所有时间步全为 1（或简单线性权重递增），导致强行拟合大量正常前置动作；Hide-and-Seek 采用极值与时序突变双对比，从根本上消除了早期动作的标签污染。
- **vs 外部 VLM 判别器 (AHA / Qwen3-VL / Yuan et al.)**：外部 VLM 依赖高延迟的视觉帧问答推理，单次判定消耗数秒算力且无法捕获内部动作动力学；Hide-and-Seek 直接复用前向传播产出的动作隐向量，将延迟缩减至 1ms，同时保持对未见任务更稳健的泛化表现。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将弱监督对比学习引入具身 VLA 的无时间戳故障定位，思路极其巧妙自洽。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 OpenVLA、$\pi_0$、$\pi_{0.5}$ 三大基座，包含仿真及真实世界机械臂，对照了 12 个强基线。
- 写作质量: ⭐⭐⭐⭐⭐ 叙述逻辑严密，图文对照精确，数学表达简洁规范。
- 价值: ⭐⭐⭐⭐⭐ 解决了 VLA 真实世界落地不可回避的高频安全监控瓶颈，兼具理论保障与实操落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction](molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction.md)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)
- [\[ECCV 2026\] ObjectForesight: Predicting 3D Object Trajectories from Human Videos](https://papernotes.org/ECCV2026/robotics/objectforesight_predicting_3d_object_trajectories_from_human_videos/)
- [\[AAAI 2026\] Towards Reinforcement Learning from Neural Feedback: Mapping fNIRS Signals to Agent Performance](../../AAAI2026/robotics/towards_reinforcement_learning_from_neural_feedback_mapping_.md)
- [\[NeurIPS 2026\] Grasp-Then-Plan with Failure Attribution: A Closed Two-Stage Framework for Precise and Generalizable Robotic Manipulation](https://papernotes.org/NeurIPS2026/robotics/grasp_then_plan_with_failure_attribution_a_closed_two_stage_framework_for_precis/)

</div>

<!-- RELATED:END -->
