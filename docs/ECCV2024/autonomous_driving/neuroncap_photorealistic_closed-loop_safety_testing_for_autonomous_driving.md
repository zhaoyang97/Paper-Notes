---
title: >-
  [论文解读] NeuroNCAP: Photorealistic Closed-Loop Safety Testing for Autonomous Driving
description: >-
  [ECCV 2024][自动驾驶][closed-loop simulation] 提出 NeuroNCAP，一个基于 NeRF 渲染的真实感闭环自动驾驶安全测试框架，受 Euro NCAP 碰撞避免协议启发设计三类安全关键场景（静止/正面/侧面碰撞），揭示当前 SOTA 端到端规划器（UniAD、VAD）在闭环安全场景中严重失败——碰撞率高达 88-92%——尽管其感知模块准确运行。
tags:
  - "ECCV 2024"
  - "自动驾驶"
  - "closed-loop simulation"
  - "NeRF"
  - "safety testing"
  - "end-to-end planning"
  - "Euro NCAP"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/autonomous_driving/neuroncap_photorealistic_closed-loop_safety_testing_for_autonomous_driving/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/autonomous_driving/neuroncap_photorealistic_closed-loop_safety_testing_for_autonomous_driving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# NeuroNCAP: Photorealistic Closed-Loop Safety Testing for Autonomous Driving

**会议**: ECCV 2024  
**arXiv**: [2404.07762](https://arxiv.org/abs/2404.07762)  
**代码**: [https://github.com/atonderski/neuro-ncap](https://github.com/atonderski/neuro-ncap)  
**领域**: 自动驾驶  
**关键词**: closed-loop simulation, NeRF, safety testing, end-to-end planning, Euro NCAP  
**网页版**: [https://papernotes.org/ECCV2024/autonomous_driving/neuroncap_photorealistic_closed-loop_safety_testing_for_autonomous_driving/](https://papernotes.org/ECCV2024/autonomous_driving/neuroncap_photorealistic_closed-loop_safety_testing_for_autonomous_driving/)  

## 一句话总结

提出 NeuroNCAP，一个基于 NeRF 渲染的真实感闭环自动驾驶安全测试框架，受 Euro NCAP 碰撞避免协议启发设计三类安全关键场景（静止/正面/侧面碰撞），揭示当前 SOTA 端到端规划器（UniAD、VAD）在闭环安全场景中严重失败——碰撞率高达 88-92%——尽管其感知模块准确运行。

## 研究背景与动机

**端到端规划的崛起与隐忧**：UniAD、VAD 等端到端自动驾驶模型在 nuScenes 规划基准上表现出色，但该基准是开环评估——规划器的预测从不被执行，仅与录制的人类驾驶轨迹比较位移误差。研究已表明开环评估分数与实际驾驶质量之间相关性弱。

**开环评估的三个核心问题**：
   - **规划器的决策不影响场景**：如果规划器预测了错误的轨迹，场景不会变化，无法观察到连锁反应
   - **仅评估正常驾驶场景**：nuScenes 中不包含碰撞事故场景，无法测试模型在安全关键场景中的表现
   - **位移误差指标有误导性**：零误差=人类水平驾驶，但低误差不代表更好的驾驶，因为多条轨迹可能同样好

**闭环测试的挑战**：传统闭环模拟器（CARLA, nuPlan）不生成传感器数据，无法测试端到端规划器。手工制作的图形模拟器在真实感和场景多样性上都不足。

**核心idea**：利用 NeRF 从真实世界驾驶数据中学习场景表示，通过修改动态物体的 3D 包围盒来创建安全关键场景，然后在闭环中让规划器"实际驾驶"——渲染图像 → 预测轨迹 → 执行控制 → 传播车辆状态 → 渲染新图像，循环往复。借鉴 Euro NCAP 碰撞避免测试协议设计标准化的安全场景。

**核心问题**：当前 SOTA 端到端规划器如果真正执行其预测的策略，在安全关键场景中表现如何？

## 方法详解

### 整体框架

闭环模拟器包含四个循环步骤：
1. **神经渲染器（NeRF）**：给定自车状态和相机标定，渲染真实感的多视角相机图像
2. **AD模型**：端到端规划器（如 UniAD/VAD）输入渲染图像和自车状态，预测未来 3 秒的轨迹路点
3. **控制器**：LQR 将轨迹路点转换为转向角 $\delta$ 和加速度 $a$ 控制信号
4. **车辆模型**：运动学自行车模型传播自车状态

### 关键设计

#### 1. 神经渲染器 —— 真实感场景生成与编辑

**功能**：从真实驾驶数据中学习 3D 场景表示，支持从新视角渲染、动态物体编辑（添加/删除/修改轨迹）。

**核心思路**：采用 NeuRAD 作为渲染器，这是专为自动驾驶设计的 NeRF 方法。使用大配置（NeuRAD-L）训练 100k 步。支持通过修改 3D 包围盒来编辑动态物体，例如将原本在相邻车道行驶的车辆放置为静止在自车道上。同时采用沿对称轴翻转的数据增强来支持从任意视角渲染物体。

**设计动机**：NeRF 从真实数据学习，天然解决了手工图形模拟器面临的两个难题——真实感和场景多样性。动态物体编辑能力使得可以从正常驾驶数据中创造安全关键场景。

#### 2. 安全关键场景设计 —— 受 Euro NCAP 启发

**功能**：设计三类碰撞场景，模拟 Euro NCAP 碰撞避免测试协议中的典型安全事件。

**三种场景类型**：

- **静止场景（Stationary）**：在自车道放置一辆静止车辆。自车可通过急刹或转向避让。这是最简单的场景
- **正面场景（Frontal）**：目标车辆在对向车道驶入自车道，正面碰撞路径。仅刹车无法完全避免碰撞（只能减速），必须转向避让
- **侧面场景（Side）**：目标车辆从垂直方向横穿自车道。可通过刹车等待或加速通过+微调转向来避免

**场景构建**：基于 nuScenes 的 14 个验证序列，手动选择合适的序列和目标车辆。初始化自车和目标车辆状态，使得保持当前速度/转向时约 4 秒后发生碰撞。移除所有非静止物体，随机选择一个作为目标车辆。对目标车辆的位置、朝向和速度进行随机扰动。每个场景运行 100 次取平均。

**设计动机**：Euro NCAP 是工业标准的车辆安全评估协议。这些场景类型虽罕见但极可能导致碰撞，是安全评估的必要条件。随机扰动增加了测试的鲁棒性。

#### 3. NeuroNCAP 评分 —— 碰撞聚焦的评估指标

**功能**：设计基于碰撞结果的 5 星评分系统，替代位移误差指标。

**核心公式**：

$$\text{NNS} = \begin{cases} 5.0 & \text{无碰撞} \\ 4.0 \cdot \max(0, 1 - v_i / v_r) & \text{有碰撞} \end{cases}$$

其中 $v_i$ 为碰撞时的相对速度（impact speed），$v_r$ 为不采取任何行动时的参考碰撞速度。完全避免碰撞得 5 星；碰撞但成功减速则根据减速比例得 0-4 星。

**设计动机**：传统位移误差指标无法反映驾驶安全性。零碰撞才是安全驾驶的基本要求，但即使发生碰撞，减速也能大幅降低伤害——Euro NCAP 正是这样评分的。

#### 4. 车辆动力学模型 —— 运动学自行车模型

**核心公式**：

$$\frac{dS}{dt} = \begin{pmatrix} v\cos\theta \\ v\sin\theta \\ \frac{v\tan\delta}{L} \\ a \end{pmatrix}$$

状态 $S = (x, y, \theta, v)^T$ 包含纵/横向位置、朝向、速度。$L$ 为轮距，$\delta$ 和 $a$ 为控制信号。使用 LQR 控制器将路点序列转换为控制信号。

### 损失函数 / 训练策略

- NeRF 渲染器使用 NeuRAD-L 配置，默认超参数训练 100k 步，额外使用姿态优化来补偿 nuScenes 中缺失的垂直位移信息
- 端到端规划器（UniAD/VAD）直接使用作者发布的预训练权重，不做任何修改
- 碰撞避免后处理：UniAD 原有一个基于预测占用网格的轨迹优化步骤；为 VAD 实现了类似的后处理（将预测未来物体栅格化为占用网格）

## 实验关键数据

### 主实验

**NeuroNCAP 安全评估结果**

| 模型 | 后处理 | NNS Avg↑ | NNS 静止 | NNS 正面 | NNS 侧面 | 碰撞率 Avg↓ | 碰撞率 静止 | 碰撞率 正面 | 碰撞率 侧面 |
|------|--------|----------|----------|----------|----------|------------|-----------|-----------|-----------|
| Baseline-U | - | 2.65 | 4.72 | 1.80 | 1.43 | 69.9% | 9.6% | 100% | 100% |
| Baseline-V | - | 2.67 | 4.82 | 1.85 | 1.32 | 68.7% | 6.0% | 100% | 100% |
| UniAD | ✗ | 0.73 | 0.84 | 0.10 | 1.26 | 88.6% | 87.8% | 98.4% | 79.6% |
| VAD† | ✗ | 0.66 | 0.47 | 0.04 | 1.45 | 92.5% | 96.2% | 99.6% | 81.6% |
| UniAD† | ✓ | 1.84 | 3.54 | 0.66 | 1.33 | 68.7% | 34.8% | 92.4% | 78.8% |
| VAD | ✓ | 2.75 | 3.77 | 1.44 | 3.05 | 50.7% | 28.7% | 73.6% | 49.8% |

**核心发现**：
- 端到端规划器**不使用后处理时碰撞率高达 88-92%**，甚至在简单的静止场景中也大面积碰撞
- 朴素baseline（基于感知输出的简单恒速+判断前方障碍物刹车逻辑）在静止场景中几乎满分（碰撞率6-9.6%），证明感知本身没问题
- 后处理显著降低静止场景碰撞率（UniAD: 87.8% → 34.8%），但对正面和侧面场景帮助有限

### 消融实验（Real-to-Sim Gap 分析）

**开环 Real-to-Sim 间隙**

| 模型 | 数据类型 | ADE@1s↓ | ADE@2s↓ | ADE@3s↓ | CR@1s↓ | CR@2s↓ | CR@3s↓ | NDS↑ |
|------|----------|---------|---------|---------|--------|--------|--------|------|
| UniAD | 真实图像 | 0.44 | 0.75 | 1.16 | 0.00 | 0.12 | 0.21 | 0.490 |
| UniAD | 渲染图像 | 0.47 | 0.80 | 1.24 | 0.00 | 0.12 | 0.24 | 0.489 |
| VAD | 真实图像 | 0.43 | 0.71 | 1.01 | 0.00 | 0.08 | 0.11 | 0.449 |
| VAD | 渲染图像 | 0.44 | 0.76 | 1.16 | 0.00 | 0.00 | 0.08 | 0.413 |

Real-to-Sim gap 非常小——位移误差、碰撞率和检测性能在渲染图像上几乎不变，证明 NeRF 渲染质量足够。

**闭环场景中的目标车辆感知召回率**

| 场景 | 模型 | Recall@0s (5-15m) | @0s (15-25m) | @1s (5-15m) | @2s (5-15m) | @3s (5-15m) |
|------|------|-------------------|--------------|-------------|-------------|-------------|
| 静止 | UniAD | 0.97 | 0.98 | 0.94 | 0.94 | 0.94 |
| 静止 | VAD | 1.00 | 0.96 | 0.97 | 0.93 | 0.91 |
| 正面 | UniAD | 0.83 | 0.97 | 0.82 | 0.80 | 0.77 |
| 侧面 | UniAD | 0.92 | 0.96 | 0.92 | 0.90 | 0.72 |

在最关键的 5-25m 范围内，模型的感知召回率 >80%，**证明高碰撞率不是感知失败造成的，而是规划模块的根本缺陷**。

### 关键发现

1. **端到端规划器的规划-感知矛盾**：模型能准确检测和预测目标车辆的位置与运动，但输出的轨迹却直接撞向它。这暴露了感知能力与规划决策之间的严重脱节
2. **后处理的两面性**：轨迹后处理（基于占用网格优化）在某些情况下成功避免碰撞，但在另一些情况下反而导致灾难性后果——例如路点被障碍物"排斥"到相反方向，导致车辆加速转向撞向目标
3. **简单逻辑 vs 深度学习**：基于感知输出的朴素 baseline（前方有物体就刹车）在静止场景中几乎完美，凸显端到端规划器在安全关键场景中的学习不足
4. **开环评估的误导性**：在开环评估中位移误差很小的模型，在闭环中碰撞率超过 88%

## 亮点与洞察

1. **NeRF 用于安全测试的正确方式**：不是用 NeRF 来训练更好的模型，而是创造无法在真实世界中安全收集的测试场景——这是 NeRF 在自动驾驶中最有价值的应用之一
2. **Euro NCAP 的计算机视觉化**：将工业界的安全测试标准引入学术界的模型评估，弥合了学术benchmark与工业安全标准之间的鸿沟
3. **对端到端规划的警醒**：论文的核心贡献不是方法创新而是深刻的实验发现——当前 SOTA 端到端规划器在安全关键场景中根本不安全，这对领域发展方向有重要警示意义
4. **开源框架的价值**：完整开源模拟器和场景套件，降低了安全评估的门槛

## 局限与展望

1. NeRF 无法渲染训练数据中不存在的天气条件（如雨天），且大偏离轨迹和近距离物体会产生伪影
2. 简化的运动学车辆模型，未考虑延迟、摩擦、悬挂等因素
3. 无法处理可变形物体（如行人），限制了弱势道路使用者相关场景的测试
4. 目标车辆按预设轨迹运动，不会对自车行为做出反应性调整
5. 所有模型使用相同的 LQR 控制器，但实际中控制器与规划器紧耦合
6. 仅基于 nuScenes 的 14 个序列，场景多样性有限

## 相关工作与启发

- **UniAD [Hu et al., CVPR 2023]** / **VAD [Jiang et al., ICCV 2023]**：被测试的两个 SOTA 端到端规划器
- **NeuRAD [Tonderski et al., CVPR 2024]**：NeuroNCAP 使用的神经渲染器，专为自动驾驶设计
- **nuPlan [Caesar et al., 2021]**：物体级闭环模拟器，但不生成传感器数据
- **Euro NCAP**：汽车安全评估的工业标准，NeuroNCAP 的场景设计灵感来源
- **Dauner et al., CoRL 2023**：指出开环评估与实际驾驶质量弱相关的重要研究

## 评分

- **新颖性**: ⭐⭐⭐⭐ — NeRF 闭环测试的框架整合新颖，Euro NCAP 启发的场景设计有实际意义
- **实验充分度**: ⭐⭐⭐⭐⭐ — 定量评估全面（3类场景 × 多种配置 × 100次随机种子），Real-to-Sim gap 验证细致，定性分析深入揭示了失败模式
- **写作质量**: ⭐⭐⭐⭐⭐ — 逻辑清晰，实验发现令人震撼且有说服力，图表设计优秀
- **价值**: ⭐⭐⭐⭐⭐ — 对端到端自动驾驶研究有深远警示作用，开源框架可成为领域标准评估工具

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Safe-Sim: Safety-Critical Closed-Loop Traffic Simulation with Diffusion-Controllable Adversaries](safe-sim_safety-critical_closed-loop_traffic_simulation_with_diffusion-cont.md)
- [\[NeurIPS 2025\] Model-Based Policy Adaptation for Closed-Loop End-to-End Autonomous Driving](../../NeurIPS2025/autonomous_driving/model-based_policy_adaptation_for_closed-loop_end-to-end_autonomous_driving.md)
- [\[ICLR 2026\] BridgeDrive: Diffusion Bridge Policy for Closed-Loop Trajectory Planning in Autonomous Driving](../../ICLR2026/autonomous_driving/bridgedrive_diffusion_bridge_policy_for_closed-loop_trajectory_planning_in_auton.md)
- [\[ECCV 2024\] Reason2Drive: Towards Interpretable and Chain-Based Reasoning for Autonomous Driving](reason2drive_towards_interpretable_and_chainbased_reasoning.md)
- [\[ECCV 2024\] Neural Volumetric World Models for Autonomous Driving](neural_volumetric_world_models_for_autonomous_driving.md)

</div>

<!-- RELATED:END -->
