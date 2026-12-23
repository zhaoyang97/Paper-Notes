---
title: >-
  [论文解读] ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds
description: >-
  [ICLR 2027][机器人][具身导航] 本文提出面向大规模动态世界的开源具身仿真平台 ForagerSim，通过独立调节尺度、拓扑、动力学、传感与任务复杂度，并用 8 个跨学科场景对比了强化学习基线、经典 ROS 2 自主探索栈与人类表现，揭示了现有学习策略在复杂拓扑与无位置提示的返巢觅食任务中因缺乏地图推理能力而严重受挫。
tags:
  - "ICLR 2027"
  - "机器人"
  - "具身导航"
  - "认知地图"
  - "仿真基准"
  - "强化学习"
  - "自主探索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds

**会议**: ICLR 2027  
**arXiv**: [2610.26395](https://arxiv.org/abs/2610.26395)  
**OpenReview**: [https://openreview.net/forum?id=KH9izZNOKI](https://openreview.net/forum?id=KH9izZNOKI)  
**代码**: [https://github.com/MrTomzor/foragersim](https://github.com/MrTomzor/foragersim)  
**领域**: 机器人/具身智能  
**关键词**: 具身导航, 认知地图, 仿真基准, 强化学习, 自主探索  
**网页版**: [https://papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/](https://papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/)  

## 一句话总结
本文提出面向大规模动态世界的开源具身仿真平台 ForagerSim，通过独立调节尺度、拓扑、动力学、传感与任务复杂度，并用 8 个跨学科场景对比了强化学习基线、经典 ROS 2 自主探索栈与人类表现，揭示了现有学习策略在复杂拓扑与无位置提示的返巢觅食任务中因缺乏地图推理能力而严重受挫。

## 研究背景与动机
动物在大范围、持续变化的自然环境中觅食与返巢时，并不会只靠即时反射行动，而是会构建可扩展的认知地图（cognitive maps）来规划路径并应对环境变化；例如蝙蝠可在数十公里尺度内导航，搜救犬也能仅靠强化训练学会穿越废墟并系统搜寻目标。反观当前的具身智能系统，两条主流路线各自存在明显短板：经典移动机器人自主栈（autonomy stack）通过分层建图与规划能够覆盖公里级未知环境，但对未建模的动态变化极为脆弱，烟雾、可移动碎石、行人或传感器故障都必须靠人工硬编码规则修补；而端到端深度学习和强化学习策略虽然能够适应复杂动力学，却很少自发形成可复用的地图表征，大语言模型在长时程具身空间推理上也依然脆弱。

之所以长期难以研发出像动物一样“可学习的地图推理架构”，一个关键原因在于三个相关社区各自为战，缺乏统一的评测基准。机器人仿真器（如 Habitat、ProcTHOR、Explore-Bench）大多局限于单栋静态室内建筑，而 AirSim、UnrealZoo、MetaUrban 等室外大尺度平台又因渲染开销过高（如 UnrealZoo 在 RTX 4090 上仅 83 FPS）难以支撑千万步级别的强化学习训练；强化学习长时程记忆基准（如 MemoryMaze、MemoryGym、POPGym、Craftax）要么停留在抽象网格世界，要么规模和拓扑过于简单，甚至靠无记忆的沿墙走或随机游走就能拿到高分；认知科学启发环境（如 Animal-AI、Avalon）则受限于小场地或简单开阔地形，无法检验大尺度空间建图与规划。

针对这一空白，本文希望搭建一个同时服务机器人学、强化学习与认知科学的实验平台，把“感知难度”与“地图推理难度”解耦，并在同一套环境定义下公平对比学习型策略、工程化机器人栈与人类玩家。**核心 idea：基于 Unity 构建支持流式无限扩展的模块化仿真器 ForagerSim，提供每秒超 3000 步的 2D 语义深度抽象传感与完整 3D RGB/LiDAR 模式，并通过 Gymnasium 与 ROS 2 双接口在多目标搜索和“井交替”觅食任务上系统暴露地图推理瓶颈。**

## 方法详解

### 整体框架
ForagerSim 的核心仿真与程序化生成逻辑采用 C# 在 Unity 引擎中从零实现，并通过轻量的 Python TCP 封装层对外同时暴露 Gymnasium（面向强化学习）与 ROS 2（面向经典机器人栈）以及人类交互界面。任意测试场景均由世界、智能体与任务三份 JSON 配置文件完整定义，且由独立的奖励与终止追踪器统一计分，确保学习型策略、经典自主探索栈与人类玩家在完全一致的物理世界与随机种子下接受评测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["三份 JSON 场景配置<br/>世界 / 智能体 / 任务"] --> B["模块化配置与流式大世界生成<br/>依赖图生成器 + 分块加载"]
    B --> C["2D 语义深度抽象与多模态传感<br/>2DSDS 高速射线 / 3D RGB-LiDAR"]
    C --> D["跨学科统一接口与公平评测协议<br/>Python TCP 同步步进"]
    D -->|Gym / ROS 2 / Human UI| E["动作执行与动力学演化<br/>碎石 / 烟雾 / 行人"]
    E --> F["统一奖励与井交替觅食任务<br/>覆盖率 + 目标收集 / 返巢调度"]
    F -->|下一步状态| B
```

### 关键设计

**1. 模块化配置与流式大世界生成：解耦多维难度并支持公里级乃至无限空间**

传统机器人与强化学习仿真器往往把场景几何、传感器与任务逻辑硬编码在一起，且整张地图一次加载导致内存与步进开销随尺度线性膨胀。ForagerSim 将世界生成拆解为一组可插拔的 Generator 模块，每个模块声明自身提供与依赖的数据类型，系统据此自动解析依赖图决定生成顺序；同时借鉴 Minecraft 的分块流式思想，仅在智能体感知半径附近动态生成并加载区块（chunk），离开后卸载，并引入带朝向的层级结构（structure，例如由城市或迷宫等高层结构在接近时触发房屋或房间的细节生成），从而在恒定计算开销下支持数十公里乃至理论无限的开放世界（如无限森林与 Hula 山谷蝙蝠觅食场景）。

每个场景由世界、智能体、任务三份 JSON 独立配置，拓扑、动力学与任务各自派生确定性随机种子。研究者只需修改几行配置即可独立调节尺度、迷宫复杂度、动态干扰或任务形态，还能用单一标量难度参数平滑插值走廊长度与房间数量，直接支持自适应课程学习。

**2. 2D 语义深度抽象与多模态传感：剥离视觉感知瓶颈并实现千步级 CPU 吞吐**

在三维高保真渲染环境中直接训练长时程强化学习往往把算力耗在视觉表征上，掩盖了地图记忆与规划本身的能力缺陷。虽然 ForagerSim 的底层世界完全是三维的，支持 RGB/RGB-D 相机、2D/3D LiDAR、GPS、罗盘与带噪声的 IMU/里程计，但作者专门设计了 2D 语义深度传感器（2D Semantic Depth Sensor, 2DSDS）作为默认抽象观测：在水平面发射 $N$ 条射线（实验中 $N=19$，最大量程 30 米），输出形状为 $N \times (D+1)$ 的张量，每条射线返回归一化深度以及 $D$ 维 one-hot 语义类别（如障碍物、奖励物、可动碎石、烟雾、行人或井）。

这一抽象既可由真实机器人上的深度传感器配合现代语义分割模型落地，又让仿真器在普通无 GPU 笔记本上达到每秒超过 3,000 步的运行速度，使数千万步的强化学习实验成为可能。动作空间方面，默认采用离散化的速度控制器（3 档线速度与 5 档角速度），智能体被建模为直径 1 单位的球体，能够物理推动场景中的可动碎石，同时支持配置烟雾粒子导致的随机深度噪声、镜头遮挡、里程计漂移以及单侧转向失灵等野外机器人常见故障。

**3. 统一奖励与井交替觅食任务：用无引导返巢逼出真正的空间地图推理**

在单纯的多目标搜索（Multi-Object Search）中，作者发现即便在大型 MemoryMaze 迷宫里，无记忆策略也常能靠随机游走或沿墙走拿到高分，无法有效区分“真建图”与“盲目遍历”。为此，ForagerSim 在所有场景下保持统一的奖励结构（触碰奖励物体得 $+50$，碰撞障碍物扣 $-0.1$，每新观测到 1 平方米区域按真实位姿维护的 2D 占据栅格给予 $+0.01$ 的覆盖率引导奖励），但在任务层引入了改编自大鼠海马体神经科学实验的井交替觅食任务（Foraging / Well Alternation）。

在该任务中，地图里散布若干外观与语义类别完全相同的“井”（wells），其中一口为“家井”（home well），智能体初始位于家井旁。任意时刻仅有一口井处于激活状态，且激活状态从远处不可见；智能体需停留在激活井 3 米范围内连续 10 步，才会触发井旁刷出 3 个奖励物体，全部拾取后自动切换下一口激活井，并在“随机井 $\leftrightarrow$ 家井”之间无限交替。关键在于，系统会为随机井提供一个 8 扇区（每扇区 $45^\circ$）的自我中心方向与距离提示信号，但一旦轮到返回家井，该提示信号全部归零，且实验中关闭绝对位置观测——智能体必须记住并利用环境拓扑与地标才能高效返巢，极大削弱了随机游走策略的收益。

**4. 跨学科统一接口与公平评测协议：让 RL、ROS 2 自主栈与人类同台竞技**

为了让不同社区的方法真正可比，ForagerSim 采用同步锁步（lockstep）机制：Unity 引擎本身不自由推进物理时钟，而是由 Python TCP 连接器发送动作后推进单步物理并返回全部传感器消息，再由上层适配器分别映射为 Gymnasium 步进、ROS 2 话题与服务，或面向人类玩家的可视化操作界面（WASD/空格控制，同屏展示 2DSDS 深度、语义与罗盘信息）。由于奖励追踪器独立于接口之外且经典 ROS 2 探索栈同样在锁步下等待规划输出，三类主体在观测、步长预算和计分规则上完全对齐；无头模式还支持在多端口并行拉起多个 Unity 进程加速 RL 采样。

### 损失函数 / 训练策略
本文本身不提出新的学习算法，而是构建标准化评测协议并对比两类代表性强化学习基线、一个经典机器人探索栈与人类参考基线：
- **PPO（无记忆无模型基线）**：使用 Stable-Baselines3 v2.7.1 默认 `MultiInputPolicy`（拼接展平观测，双层 $2 \times 64$ tanh MLP 演员与评论家），无帧堆叠与循环状态，在 16 线程 CPU 上运行。
- **DreamerV3（带隐状态记忆的模型基线）**：采用官方 JAX 实现的 `size12m` 预设（RSSM 确定性状态 2048 维，隐藏层 256，16 类，MLP 单元 256），因输入为 2DSDS 向量仅启用 MLP 编解码分支；批量大小 8，序列长度 48，回放上下文 16，回放缓冲区 $10^6$ 步，使用 `float32` 精度在 A100 GPU 上训练。
- **训练与评测协议**：所有 RL 运行均并行使用 4 个仿真实例、每个方法跑 3 个训练随机种子；不同场景训练步数按收敛速度调整（从 `memorymaze15x15` 的 150 万步到 `forest-foraging` 的 6000 万步），单回合长度 1000 至 5000 步不等；训练完成后在 5 个未见随机种子生成的世界上评估均值与标准差。
- **ROS 2 Frontier Explorer（经典机器人栈）**：基于 2DSDS 与位姿维护 0.5 米分辨率的 2D 占据栅格，过滤小于 5 格的前沿簇，利用 Dijkstra 泛洪选取最近前沿、以 0.4 米障碍膨胀半径做 A* 路径规划并采用胡萝卜追踪（carrot-on-a-stick）跟踪速度；看到奖励物时切换至直奔拾取模式，到达或丢失目标 10 步后切回探索。
- **自适应难度课程与记忆增强变体**：在最难的 `4arm-submazes-foraging` 上引入 $[0, 1]$ 连续难度标量控制主通道长度与子迷宫房间数，单回合拾取 $\ge 8$ 个目标（即完成“随机井 $\to$ 家井 $\to$ 第二个随机井”）判为成功并将全局难度 $+0.025$，否则 $-0.025$；同时测试了 DreamerV3 的三种长时记忆变体：`bl256`（反传序列拉长至 256 步）、`consec4`（连续 4 段 48 步窗口并传递循环状态）以及 `TBTT`（跨回合传递状态的顺序截断反传）。

## 实验关键数据

### 主实验
下表汇总了 8 个代表性场景（涵盖静态多目标搜索、动态多目标搜索与无位置观测的井交替觅食）上的单回合平均回报与标准差（5 个未见测试世界、跨 3 个训练种子平均）；由于 Frontier Explorer 在无位置输入下需重做 SLAM 与任务状态机，未在觅食任务中评测。

| 场景（步数 / 尺度 / 目标数） | 任务轴 | PPO | DreamerV3 | Frontier-Explorer | Human |
|---|---|---|---|---|---|
| `memorymaze15x15` (1000 / 75×75m / 6) | 静态简单拓扑 | $309 \pm 39$ | $320 \pm 26$ | $\mathbf{339} \pm 1$ | $\mathbf{339} \pm 1$ |
| `10houses-fenced` (4000 / 298×220m / 60) | 静态大尺度瓶颈 | $366 \pm 303$ | $2292 \pm 481$ | $1947 \pm 389$ | $\mathbf{3452} \pm 134$ |
| `4arm-submazes` (5000 / 200×200m / 36) | 静态复杂拓扑 | $504 \pm 210$ | $777 \pm 160$ | $1868 \pm 44$ | $\mathbf{1895} \pm 3$ |
| `5houses-dynamic` (2000 / 130×130m / 20) | 简单动态（可推碎石） | $377 \pm 282$ | $984 \pm 120$ | $152 \pm 0$ | $\mathbf{1114} \pm 100$ |
| `5houses-sar` (2000 / 130×130m / 20) | 复杂动态（重石+烟雾+行人） | $142 \pm 45$ | $864 \pm 196$ | $118 \pm 49$ | $\mathbf{957} \pm 99$ |
| `ratmaze-foraging` (2000 / 42×42m / $\infty$) | 小尺度有界觅食 | $470 \pm 525$ | $2883 \pm 256$ | – | $\mathbf{3827} \pm 515$ |
| `forest-foraging` (4000 / 130×130m+无限 / $\infty$) | 无边界开放觅食 | $335 \pm 269$ | $1619 \pm 1370$ | – | $\mathbf{4220} \pm 639$ |
| `4arm-submazes-foraging` (2000 / 200×200m / $\infty$) | 复杂拓扑觅食 | $94 \pm 79$ | $272 \pm 131$ | – | $\mathbf{1133} \pm 119$ |

### 消融实验
下表从两个维度拆解了各因素的影响：上半部分通过对比代表场景的拾取目标数（OBJ）与探索面积（Coverage，单位 $10^2\,\text{m}^2$）隔离拓扑、动力学与任务类型对不同方法的作用；下半部分展示了在 `4arm-submazes-foraging` 上对 DreamerV3 施加自适应难度课程及长时记忆变体后的收敛难度上限（满难度为 1.0）。

| 分析维度 / 配置 | 关键指标 | 数值表现 | 说明 |
|---|---|---|---|
| `4arm-submazes`：DreamerV3 vs Frontier | OBJ / Coverage | $14.9 \pm 3.1$ / $43.3 \pm 8.9$ vs $35.4 \pm 0.9$ / $98.5 \pm 1.5$ | 复杂多分支迷宫中 RL 反复滞留子迷宫，经典建图栈近乎全覆盖 |
| `10houses-fenced`：DreamerV3 vs Frontier vs Human | OBJ / Coverage | $37.9 \pm 8.4$ / $401.0$ vs $30.2 \pm 8.5$ / $436.9$ vs $58.8 \pm 2.7$ / $512.6$ | 奖励仅分布于屋内，Frontier 均匀覆盖效率不及利用语义先验的 Dreamer 与人类 |
| `5houses-sar`：DreamerV3 vs Frontier | OBJ / Coverage | $14.8 \pm 3.7$ / $135.0$ vs $0.0 \pm 0.0$ / $118.0$ | 静态地图假设遇碎石与烟雾彻底失效，Frontier 无法进屋且零拾取 |
| `4arm-submazes-foraging`：DreamerV3 vs Human | OBJ / Coverage | $4.5 \pm 2.5$ / $49.2 \pm 19.5$ vs $21.6 \pm 2.5$ / $55.3 \pm 5.7$ | 去除位置输入后 RL 几乎无法完成返巢循环，人类可稳定完成 3 轮以上交替 |
| 课程学习 + DreamerV3 `baseline` | 收敛难度（0–1） | 约 $0.4$–$0.6$ | 难度升至中等即停滞，无法达到完整 1.0 难度 |
| 课程学习 + DreamerV3 `bl256` | 收敛难度（0–1） | 约 $0.4$–$0.6$ | 将反传窗口从 48 延至 256 步，收敛速度接近基线但上限无突破 |
| 课程学习 + DreamerV3 `consec4` | 收敛难度（0–1） | 约 $0.4$–$0.6$ | 4 段 48 步连续传递循环状态，收敛更慢且同样无法通关 |
| 课程学习 + DreamerV3 `TBTT` | 收敛难度（0–1） | 约 $0.4$–$0.6$ | 沿用 MemoryMaze 的跨回合截断反传，收敛最慢且未突破难度瓶颈 |

### 关键发现
- **拓扑复杂度而非单纯尺度是 RL 策略的核心杀手**：在无序多目标搜索下，即便是最大号 `memorymaze15x15`，无记忆的 PPO 也能拿到 $309 \pm 39$（满分 339），说明高连通的小尺度室内环境并不真正考验建图；一旦换成存在强烈死胡同与瓶颈的 `4arm-submazes`，PPO（504）和 DreamerV3（777）便大幅落后于具备显式占据栅格的 Frontier-Explorer（1868）与人类（1895）。
- **学习型策略与经典自主栈呈现清晰的互补短板**：在 `5houses-dynamic` 和 `5houses-sar` 中，只需用可推动碎石封住房屋入口并叠加烟雾与行人，经典 Frontier-Explorer 就会因静态障碍假设彻底被挡在屋外（拾取目标数均为 $0.0$），而 DreamerV3 能自然学会推开碎石并顶着噪声进屋拿分（984 与 864，接近人类的 1114 与 957）；相反，在 `10houses-fenced` 中，奖励仅出现在房屋内部，Frontier-Explorer 机械执行均匀覆盖反而落后于学到“优先进屋”先验的 DreamerV3（1947 vs 2292）。
- **无位置提示的井交替觅食是检验认知地图的强试金石**：当实验初期提供相对出生点坐标时，DreamerV3 会迅速钻空子学出“无提示就直奔 $(0,0)$ 并沿途避障”的捷径；一旦移除位置观测，在 `ratmaze-foraging` 这种小而连通的场地里 Dreamer 仍能靠高频盲扫拿到人类的 75%（2883 vs 3827），但在无边界的 `forest-foraging`（方差高达 $\pm 1370$，PPO 甚至在全部测试世界中走失进无限森林）和 `4arm-submazes-foraging`（272 vs 1133）上全面崩盘。
- **课程学习与拉长循环记忆窗口无法根治表征缺陷**：即便把迷宫规模平滑拆解为 0 到 1 的自适应课程，再叠加 `bl256`、`consec4` 与 `TBTT` 等长程记忆技巧，DreamerV3 依然全部卡死在 0.4–0.6 的中等难度区间，说明问题不在优化冷启动或梯度截断长度，而在现有循环隐状态架构本身难以形成可扩展的地图式空间表征。

## 亮点与洞察
- **用 2DSDS 精准剥离感知负担与空间推理难题**：作者没有盲目堆砌高画质 3D 渲染，而是将 3D 物理世界压成每秒 3,000+ 步的 2D 语义深度射线观测，同时保留无缝切回 3D RGB/LiDAR 的能力。这使得研究者可以用极低算力反复迭代空间记忆与规划算法，并在算法过关后直接迁移到更逼真的三维场景。
- **同一套仿真底座打通 Gymnasium 与 ROS 2**：借助与引擎解耦的 Python TCP 锁步封装和独立计分器，论文首次在完全相同的动态大世界中让 RL 策略、ROS 2 自主探索栈和人类玩家正面对决，直观画出了学习法与工程法各自的能力边界。
- **揭穿“有坐标时的伪地图能力”与小迷宫的评估幻觉**：文中两个反直觉发现极具启发——一是 MemoryMaze 最大拓扑在无序搜索下连无记忆 PPO 都能近乎通关，二是给井交替任务加上相对坐标会让 Dreamer 退化为回原点反射。这提醒后续具身导航基准在设计任务时，必须刻意防范捷径并利用“有引导探索 + 无引导返巢”的不对称结构检验真·空间记忆。

## 局限与展望
- **主实验局限于 2DSDS 抽象观测且缺乏最新空间记忆架构基线**：虽然平台已实现 3D 郊区搜救与 Hula 山谷等高保真场景，但所有定量评测仅在 19 射线 2D 抽象模式下进行；此外，实验只对比了 PPO、DreamerV3 及其循环窗口变体，尚未纳入 Transformer 记忆策略、显式神经地图（如空间增强循环记忆或神经 SLAM）以及 VLM/LLM 高层规划基线。
- **人类参考基线样本量极小且缺乏多智能体与长程故障评测**：人类上界仅由 1 名志愿者采集，难以反映人类群体的分布与方差；尽管系统支持多智能体协同、传感器/执行器失效以及数十公里流式场景，但这些特性在本文实验中尚未形成系统的基准子集。
- **未来改进方向**：可在 ForagerSim 上引入结合显式拓扑/度量可微地图的端到端学习架构，评估其在复杂迷宫与强动态耦合场景（如 `4arm-submazes` 叠加碎石、烟雾与井交替）中能否同时超越纯 RL 与经典自主栈；同时将现有 2D 获胜方法逐步迁移至平台内置的 3D RGB/LiDAR 场景并检验仿真到现实（Sim-to-Real）的可行性。

## 相关工作与启发
- **vs Habitat / ProcTHOR / Explore-Bench**: 这些主流具身与探索仿真器主要聚焦单栋静态室内房屋的逼真视觉交互；ForagerSim 则通过分块流式生成把尺度推向数百米至无限开放空间，并内建碎石、烟雾、行人等搜救级动态元素，且以 2DSDS 模式换取远高于 3D 渲染器的 RL 训练吞吐。
- **vs MemoryMaze / MemoryGym / POPGym**: 既有强化学习记忆基准多限于小尺寸迷宫或离散网格世界，容易被沿墙走或随机游走策略投机取巧；ForagerSim 在连续物理空间中复现并扩展了这些拓扑，并用无位置提示的井交替觅食任务证明了复杂多分支拓扑叠加返巢需求才是真正的地图推理试金石。
- **vs AirSim / UnrealZoo / MetaUrban**: 这些室外机器人仿真器虽然视觉保真度高、支持复杂城市与多模态传感，但渲染帧率低（如 UnrealZoo 仅 83 FPS）导致大规模 RL 难以负担；ForagerSim 采取“先 2D 语义深度抽象攻克长程规划、再平滑切换同底座 3D RGB/LiDAR”的渐进路线，更适合探索新型可学习地图架构。
- **vs Animal-AI / Avalon**: 两类动物启发基准分别受限于 40×40 的小场地或视野开阔的简单岛屿地形，缺乏复杂瓶颈与大尺度返巢挑战；ForagerSim 直接在可无限延展的连续环境中复现了海马体大鼠觅食与蝙蝠山谷导航范式，并补齐了 ROS 2 经典机器人栈作为强参照。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将机器人搜救动力学、动物认知地图范式与流式无限世界融于统一平台，用 2DSDS 与双接口精准切中“可学习地图推理”的评测空白。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 8 个场景、3 个难度轴及课程学习/记忆变体消融，清晰呈现了 RL、ROS 2 栈与人类的能力分界；若能补充神经地图/VLM 基线及 3D 传感评测会更完备。
- 写作质量: ⭐⭐⭐⭐ 动机阐述清晰，问题拆解克制诚实（包括主动曝光坐标捷径与 AI 辅助开发细节），附录对场景、实现与超参交代详尽。
- 价值: ⭐⭐⭐⭐⭐ 为机器人学、强化学习与认知科学提供了高吞吐、开源且可扩展的共同试验场，对推动端到端可学习建图与规划研究具有很高的基础设施价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds](beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev.md)
- [\[ICLR 2026\] ExoPredicator: Learning Abstract Models of Dynamic Worlds for Robot Planning](../../ICLR2026/robotics/exopredicator_learning_abstract_models_of_dynamic_worlds_for_robot_planning.md)
- [\[ICLR 2026\] Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning](../../ICLR2026/robotics/emergent_dexterity_via_diverse_resets_and_large-scale_reinforcement_learning.md)
- [\[ICLR 2026\] ENACT: Evaluating Embodied Cognition with World Modeling of Egocentric Interaction](../../ICLR2026/robotics/enact_evaluating_embodied_cognition_with_world_modeling_of_egocentric_interactio.md)
- [\[ICLR 2026\] RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots](../../ICLR2026/robotics/robocasa365_a_large-scale_simulation_framework_for_training_and_benchmarking_gen.md)

</div>

<!-- RELATED:END -->
