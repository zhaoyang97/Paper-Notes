---
title: >-
  [论文解读] OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][机器人][机器人操作] OASIS 预测相机坐标系下的末端执行器 SE(3) 轨迹，将位姿监督的隐状态交给动作解码器，在 LIBERO、CALVIN 和真机桌面操作中评估这种几何对齐方式。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "机器人操作"
  - "视觉运动策略"
  - "观测-动作空间对齐"
  - "SE(3)轨迹预测"
  - "3D空间推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation

**会议**: NeurIPS 2026  
**arXiv**: [2605.25829](https://arxiv.org/abs/2605.25829)  
**OpenReview**: [https://openreview.net/forum?id=PGq5jFALJa](https://openreview.net/forum?id=PGq5jFALJa)  
**项目页**: [OASIS](https://npuhandsome.github.io/OASIS_web)  
**领域**: 机器人  
**关键词**: 机器人操作, 视觉运动策略, 观测-动作空间对齐, SE(3)轨迹预测, 3D空间推理  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/](https://papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/)  

## 一句话总结
OASIS 用相机坐标系下的末端执行器 $SE(3)$ 轨迹监督解码器所用的隐状态，在 LIBERO 四套件和真机三套件上分别取得 97.6% 和 89.2% 的平均成功率。

## 研究背景与动机
看到杯子和挂架，还不等于知道该以什么角度把杯柄挂上去。标准视觉-语言-动作（VLA）模型把多模态特征直接交给动作解码器；增强型 VLA 可以补上深度或图像平面轨迹，世界动作模型（WAM）则预测未来图像或视觉特征。这些信息有助于定位目标或描述未来场景，却不一定能逐步读出末端执行器应到达的三维位置和朝向。

关键区别在于预测表征是否能直接读出位姿，而不是它有没有时间维度。**核心 idea：用相机坐标系下的末端执行器 $SE(3)$ 轨迹监督中间隐状态，再把这些隐状态交给动作解码器，由后者处理相对动作与夹爪时序。**

## 方法详解

### 整体框架
三维感知特征编码器从第三人称与手腕 RGB 图像及语言指令提取语义和度量深度特征。$SE(3)$ 轨迹预测器为未来 8 步生成隐状态，线性位姿头从中读出第三人称相机坐标系下的目标轨迹。动作解码器读取的是位姿监督的隐状态，而不是位姿头输出的六维向量；它再结合当前机器人状态，输出同样长度的六自由度相对动作块和夹爪指令。图中虚线表示训练监督。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["双视角 RGB 与指令"] --> Enc["三维感知特征编码器"]
    Enc --> Pred["SE(3) 轨迹预测器"]
    Pred -->|位姿监督的隐状态| Dec["动作解码器"]
    Pred --> Pose["线性位姿头<br/>相机系轨迹读出"]
    Demo["演示：相机系目标位姿"] -.-> Pose
    State["当前机器人状态"] --> Dec
    Dec --> Out["8 步相对动作<br/>与夹爪指令"]
    Act["演示：动作标签"] -.-> Out
```

### 关键设计

**1. 三维感知特征编码器：让语言指向的目标具有物理距离线索**

以 Qwen2.5-0.5B 为骨干的视觉语言模型（视觉编码器为 DINOv2 和 SigLIP）输出视觉与语言 token；冻结的 DA3METRIC-LARGE 从 RGB 提取多尺度度量深度特征。各路投影到同一隐空间后，沿 token 维拼接为 $\mathbf h_t^{3D}=[\mathbf h_t^l,\mathbf h_t^v,\mathbf h_t^d]$。这里的深度是模型从 RGB 估计的，不是额外的深度传感器读数。它补充的是距离尺度：即使目标在图像上的位置相近，末端要走的距离也可能不同。

**2. SE(3) 轨迹预测器：让未来每一步都能读出位置与姿态**

8 个可学习轨迹查询经过 4 层 Transformer，以带旋转位置编码（RoPE）的自注意力交换时序信息，再交叉注意编码器的 token。每步的隐状态 $\mathbf h_{\mathrm{traj}}$ 经线性头读出三维位置和轴角向量 $\boldsymbol\theta$。指数映射 $\mathbf R=\exp([\boldsymbol\theta]_\times)$ 总能生成合法的 $SO(3)$ 旋转，但不是全局一一对应。论文在桌面操作中假设目标与预测姿态留在 $\|\boldsymbol\theta\|<\pi$ 的规范坐标图内；坐标中的 $\ell_1$ 不是旋转测地距离，线性头也不会自动强制这个范围。

§3.2 的「对齐」指每步都能读出目标位姿，允许相差一个固定左乘刚体变换。若真实位姿 $T_i$ 的读出为 $T_i^c=G T_i$，且相邻时刻（含第一步所需的当前位姿）都用同一 $G$ 表示，则

$$
(T_i^c)^{-1}T_{i+1}^c=(G T_i)^{-1}(G T_{i+1})=T_i^{-1}T_{i+1}.
$$

这说明在精确位姿和同一参考系的理想条件下，同一个变换会在相对位姿中抵消；不是策略成功的充分性定理，也不是相机移动时的鲁棒性保证。训练时用第三人称相机外参把演示中的世界坐标系位姿转成监督标签；部署时不把外参作为策略输入。选择相机系只是不让预测器直接拟合到世界坐标，不能消除实际解码中的参考系差异。

**3. 动作解码器：用位姿监督的隐状态生成可执行动作**

2 层 Transformer 的 8 个动作查询交叉注意轨迹隐状态与当前机器人状态的投影。输入状态是 7 维（位置、旋转和夹爪状态）；输出是逐步相对平移、旋转和独立的夹爪指令。解码器可利用隐状态中未被线性位姿头读出的任务信息，学习处理预测误差、接触与夹爪时序。比如挂杯时，预测轨迹给出了杯柄靠近挂架的方向，但夹爪何时释放不能由相邻刚体位姿相除得到。附录 B.3 只表明论文测试的几何转换器不够用，并没有证明所有解析或混合控制器都不行。

### 损失函数 / 训练策略
用演示对轨迹和动作分别做逐步平均的 $\ell_1$ 监督：轨迹项比较相机系位置与轴角坐标，动作项比较六维相对动作及夹爪指令。

$$
\mathcal L_{\mathrm{total}}=0.1\mathcal L_{\mathrm{traj}}+\mathcal L_{\mathrm{act}}.
$$

模型共 1.73B 参数，0.18B 可训练；视觉语言模型用 LoRA 微调，深度模型保持冻结，预测器、解码器及投影层从头训练。仿真训练每套件 50,000 步，使用 4 张 NVIDIA A800、全局批量 64 和 AdamW，学习率 $2\times10^{-4}$，预热 5,000 步后采用余弦调度。「无大规模机器人预训练」不等于视觉语言或深度骨干没有预训练。

## 实验关键数据

### 主实验
LIBERO 每套件 10 项任务，每项 50 次评估回合。CALVIN 在 A、B、C 环境训练，在未见的 D 环境测试 1,000 条指令链；每条最多连续完成 5 项，中途不重置。论文对 OASIS 取 3 个随机种子平均；基线数字取自原论文，不是统一重训对照。OASIS 的视觉输入是 RGB；CALVIN 表中的 3D Diffuser Actor 另用标定的多视角 RGB-D。

| 数据集 / 套件 | 指标 | OASIS | 最强对照（原文表 1–2） | 差值（OASIS − 对照） |
|---|---|---|---|---|
| LIBERO-Spatial | 成功率 (%) | **99.0** | 97.6 (QDepth-VLA) | +1.4 个百分点 |
| LIBERO-Object | 成功率 (%) | **98.8** | 98.8 (π0 / Unified-VLA) | 持平 |
| LIBERO-Goal | 成功率 (%) | **97.4** | 95.8 (π0) | +1.6 个百分点 |
| LIBERO-Long | 成功率 (%) | **95.2** | 94.0 (Unified-VLA) | +1.2 个百分点 |
| **LIBERO 平均** | **平均成功率 (%)** | **97.6** | 95.5 (Unified-VLA) | **+2.1 个百分点** |
| CALVIN (ABC→D) | 首项成功率 (%) | 98.1 | 98.9 (Unified-VLA) | −0.8 个百分点 |
| CALVIN (ABC→D) | 平均连续完成任务数 | **4.57** | 4.44 (DreamVLA) | +0.13 项 |
| CALVIN (ABC→D) | 连续 5 项成功率 (%) | **83.3** | 78.1 (DreamVLA) | **+5.2 个百分点** |

真机使用 Franka Research 3 与 Kinova Gen3，按论文协议每任务 50 条遥操作演示、3 轮各 20 次评估（每任务 60 次，而非每套件 60 次）。Goal 与 Spatial 各汇总六项子任务，Long 是一个多阶段任务。下表为原文表 4；Long 对 π0.5 的领先是数值差异，附录 C.3 的 Wilson 95% 区间重叠，不据此声称统计显著。

| 真机套件 | 指标 | OASIS | π0.5 | RDT | Seer-Large | ACT |
|---|---|---|---|---|---|---|
| Goal（按指令放入容器） | 成功率 (%) | **98.6** | 95.0 | 81.7 | 73.3 | 58.3 |
| Spatial（堆叠、挂杯、架锅等） | 成功率 (%) | **85.8** | 78.3 | 66.7 | 55.2 | 45.0 |
| Long（开抽屉、取香蕉、放入碗） | 成功率 (%) | **83.3** | 71.6 | 60.0 | 46.7 | 18.3 |
| **真机套件平均** | **平均成功率 (%)** | **89.2** | 81.6 | 69.5 | 58.4 | 40.5 |

### 消融实验
表 3、10、11 与图 4 的成功率如下。轨迹目标比较沿用同一骨干与训练预算，但无轨迹版本移除了预测器，不能视为严格等参数；旁路版本保留该预测器，更能检验「把位姿监督的隐状态送到解码器」的作用。破折号表示对应结果未报告。

| 变体配置 | LIBERO-Long 成功率 (%) | LIBERO-Spatial 成功率 (%) | 改动 |
|---|---|---|---|
| **完整模型** | **95.2** | **99.0** | 相机系 $SE(3)$，轴角参数化 |
| 四元数 | 91.6 | — | 更换旋转参数化 |
| 欧拉角 | 92.2 | — | 更换旋转参数化 |
| 世界系 $SE(3)$ | 93.2 | 96.5 | 更换位姿参考系 |
| 3D 位置 | 92.3 | 95.4 | 仅监督位置，不监督旋转 |
| 2D 轨迹 | 90.7 | 93.3 | 监督图像平面位置 |
| 旁路轨迹监督 | 89.7 | 91.9 | 解码器不读取轨迹隐状态 |
| 移除轨迹预测器 | 89.5 | 91.6 | 直接从编码器表征解码 |
| 去掉度量深度分支 | 91.8 | 93.4 | 不送入深度特征 |
| 相对深度 | 92.0 | — | 换成 Depth Anything 2，模型与尺度均变动 |
| 硬编码几何转换 | 0.0 | 12.4 | 同一预测轨迹，已知外参和特权模拟器夹爪信息 |

### 关键发现
- 完整模型比旁路轨迹监督高 5.5（Long）和 7.1（Spatial）个百分点，比世界系位姿监督高 2.0 和 2.5 个百分点。这支持两个套件上对隐状态路由和参考系的选择；无轨迹与 2D 在 Long 上的差距则在原文所述的种子波动范围内。
- 真机 Goal 的未见背景、相机平移、人为移动目标三种扰动下，OASIS 分别为 94.8%、91.2%、86.5%，π0.5 为 88.6%、76.4%、81.5%（图 6）。相机测试仅平移第三人称相机约 15 cm，手腕相机不变，没有重标定或测试时适配；这不等同于对任意六自由度外参变化不敏感。
- 几何转换器即使使用已知外参和特权夹爪信息，也远低于学习式解码器。比较说明预测轨迹不是现成的动作脚本，不能单独量化接触、夹爪时序或预测误差各造成了多少失败。

## 亮点与洞察
- 线性位姿头提供了可检查的几何读出，但不会把解码器的输入压缩成六维位姿向量。图 3 展示了预测轨迹与实际执行的定性对照，没有给出总体位姿误差。
- 真机 Long 上，OASIS 用 10 条演示达到 35.0%，与 π0.5 用 25 条演示的结果相同。这个数据效率结论限于单项任务和这一成功率水平（表 14）。

## 局限与展望
- 实验证据限于单臂桌面操作；移动底座与机械臂的联合轨迹、依赖接触的灵巧手控制均未验证。
- 挂杯（76.6%）和架锅（83.3%）仍受细小姿态或位置误差影响；长程任务中，开抽屉的偏差还可能传递到下一阶段的抓取（附录 C.2）。

## 相关工作与启发
- **vs ThinkAct [Huang et al., 2025]**: ThinkAct 用图像平面轨迹，在 LIBERO-Long 上为 70.9%；OASIS 为 95.2%（+24.3 个百分点）。这是跨方法结果，不能单独归因于从 2D 换到 $SE(3)$。
- **vs WorldVLA / Seer / Unified-VLA [WAM 系列]**: WAM 预测未来图像或隐视觉状态；OASIS 则直接从时序隐状态读出显式末端位姿。
- **vs 3D Diffuser Actor / RVT-2 [结构化位姿策略]**: 这类工作以结构化位姿作为动作输出；OASIS 将其作为中间监督，最终仍由解码器输出相对动作块。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 以 SE(3) 刚体轨迹预测实现观测-动作空间对齐的设计立意清晰。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 LIBERO 与 CALVIN 两大基准、消融与硬编码几何转换对比、双真机平台及 OOD 扰动测试。
- 写作质量: ⭐⭐⭐⭐⭐ 数学建模严谨，问题提炼精准透彻，从理论分析到实现细节层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为无大规模机器人预训练的操作策略提供了有启发性的架构。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CSO: Refining Robotic Policies via Skill Distribution Alignment and Skill-Grained Optimization](https://papernotes.org/NeurIPS2026/robotics/cso_refining_robotic_policies_via_skill_distribution_alignment_and_skill_gr/)
- [\[ECCV 2026\] Trajectory-Level Continuous Action Representation for Robotic Manipulation](https://papernotes.org/ECCV2026/robotics/trajectory-level_continuous_action_representation_for_robotic_manipulation/)
- [\[AAAI 2026\] H-GAR: A Hierarchical Interaction Framework via Goal-Driven Observation-Action Refinement for Robotic Manipulation](../../AAAI2026/robotics/h-gar_a_hierarchical_interaction_framework_via_goal-driven_observation-action_re.md)
- [\[ICLR 2026\] EquAct: An SE(3)-Equivariant Multi-Task Transformer for 3D Robotic Manipulation](../../ICLR2026/robotics/equact_an_se3-equivariant_multi-task_transformer_for_3d_robotic_manipulation.md)
- [\[NeurIPS 2026\] Trajectory Planning without Trajectory Data: A Manifold-Guided Approach](https://papernotes.org/NeurIPS2026/robotics/trajectory_planning_without_trajectory_data_a_manifold-guided_approach/)

</div>

<!-- RELATED:END -->
