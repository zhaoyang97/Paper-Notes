---
title: >-
  [论文解读] P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning
description: >-
  [ICLR 2027][机器人][人形机器人控制] P-BFM 基于前向-后向（FB）无监督强化学习将人形机器人控制解耦为地形无关的行为意图与深度感知驱动的执行策略，并引入显式根节点指令（ERI），无需地形配对示范即可用单个冻结策略在复杂地形上零样本完成动作跟踪、目标到达、奖励推理、遥操作与抗扰恢复，且已零样本部署至 Unitree G1 实体机器人。
tags:
  - "ICLR 2027"
  - "机器人"
  - "人形机器人控制"
  - "行为基础模型"
  - "无监督强化学习"
  - "地形自适应"
  - "前向-后向表示"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2610.15833](https://arxiv.org/abs/2610.15833)  
**OpenReview**: [https://openreview.net/forum?id=mWownvQcph](https://openreview.net/forum?id=mWownvQcph)  
**论文**: [Project Page](https://roboparty.github.io/P-BFM/)  
**领域**: 机器人  
**关键词**: 人形机器人控制, 行为基础模型, 无监督强化学习, 地形自适应, 前向-后向表示  
**网页版**: [https://papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/](https://papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/)  

## 一句话总结
P-BFM 基于前向-后向（FB）无监督强化学习将人形机器人控制解耦为地形无关的行为意图与深度感知驱动的执行策略，并引入显式根节点指令（ERI），无需地形配对示范即可用单个冻结策略在复杂地形上零样本完成动作跟踪、目标到达、奖励推理、遥操作与抗扰恢复，且已零样本部署至 Unitree G1 实体机器人。

## 研究背景与动机
近年来，行为基础模型（Behavioral Foundation Models, BFMs）为人形机器人提供了可复用的全身技能空间，使单个控制器能够覆盖丰富的人类动作。其中，以 BeyondMimic 和 SONIC 为代表的动作跟踪类方法高度依赖大规模动作捕捉（Mocap）示范，而以 Meta Motivo、BFM-Zero 和 UFO 为代表的无监督强化学习（RL）方法虽然能通过前向-后向（Forward-Backward, FB）表示在共享隐空间中实现零样本任务指定，但缺乏对周围环境的感知能力，只能在平坦地面上运行。

一旦将人形机器人推向包含楼梯、斜坡、离散平台和障碍物的真实场景，同一个行为意图（例如“向前行走”或“起身”）在不同地形几何约束下需要截然不同的步高、步幅、落脚点与身体接触方式。如果沿用示范驱动范式，就需要为“行为×地形”的组合空间准备海量配对数据，这在实践中几乎无法穷举；现有工作如 PMT 尝试用离线地形感知参考动作优化来缓解数据瓶颈，但将参考合成与策略训练割裂开来容易产生次优轨迹，且难以扩展到起身、攀爬等接触丰富的动作。与此同时，即便直接用无监督 RL 在复杂地形中自主探索，仅靠身体状态特征推断出的隐变量对全局根节点运动约束过弱，机器人在障碍物前容易出现航向漂移或原地踏步。

为此，作者将人形机器人感知控制拆分为“做什么（意图）”与“怎么做（地形执行）”两个正交维度，并补齐全局推进的显式监督。**核心 idea：用不含地形输入的后向表示构建地形无关的共享意图空间，用融合机载深度视觉与显式根节点指令（ERI）的感知策略在复杂地形上自主探索出地形自适应的全身执行方式。**

## 方法详解

### 整体框架
P-BFM 的核心思路是在预训练阶段联合学习一个地形无关的意图隐空间（由后向网络 $B_\phi$ 定义）和一个地形感知的执行策略（Actor $\pi_\theta$）。输入端由三部分组成：本体感知及其 4 帧历史 $o_t^p$、经 CNN+GRU 时序聚合的深度视觉特征 $h_t^v$（以及由此估计的根节点速度 $\hat{\mathbf{v}}_t^{\mathrm{yaw}}$）、以及代表任务目标的意图隐变量 $z_t$ 与显式根节点指令 $(c_{h,t}, c_{v,t})$；输出端为 29 自由度关节目标位置 $a_t \in \mathbb{R}^{29}$，交由 50 Hz 底层 PD 控制器执行。预训练时 Critic 与前向网络 $F_\psi$ 可利用特权地形和真实速度信息，部署时完全不依赖特权状态，且冻结全部参数即可通过统一的 $B_\phi$ 接口零样本支持多种下游任务。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN1["任务输入<br/>参考动作 / 目标姿态 / 奖励函数"] --> D4["统一零样本意图推理接口<br/>冻结 B_phi 编码并归一化为 z_t"]
    IN2["机载传感器<br/>本体感知 o_t^p + 8帧深度缓冲"] --> D2["深度感知与速度估计集成<br/>CNN+GRU 提 h_t^v 与速度估计"]
    IN3["全局参考<br/>目标航向与平面速度"] --> D3["显式根节点指令（ERI）<br/>编码 c_h,t 与 c_v,t 及掩码"]
    D4 --> D1["地形无关意图空间（FB 表示解耦）<br/>B_phi 仅看身体状态，F_psi 结合地形"]
    D1 --> ACT["感知策略 Actor pi_theta<br/>融合 o_t^p, h_t^v, sg(v_hat), z_t, ERI"]
    D2 --> ACT
    D3 --> ACT
    ACT --> OUT["29 维关节目标动作 a_t<br/>地形自适应全身控制（Unitree G1）"]
```

### 关键设计

**1. 地形无关意图空间（FB 表示解耦）：让同一行为意图跨地形保持一致**

传统感知控制把地形与动作绑定在一起，导致同一任务在不同地形下需要不同的示范或重新优化。P-BFM 沿用前向-后向（FB）表示将折扣后继状态测度低秩分解为 $M^{\pi_z}(ds'\mid s,a)\approx F(s,a,z)^\top B(s')\rho(ds')$，并刻意对两个网络的输入做信息隔离：后向网络 $B_\phi(x)$ 仅接收 527 维身体状态特征（64 维本体感知与 463 维特权身体状态），完全不输入深度图、地形高度场或全局指令，并将输出 $L_2$ 归一化到固定范数 $\sqrt{d}=16$（$d=256$）；而前向网络 $F_\psi(\xi, a, z)$ 接收包含特权地形、历史和指令在内的 1209 维完整观测 $\xi$。

由于 $Q_{\mathrm{FB}}(\xi, a, z) = F_\psi(\xi, a, z)^\top z$，平地定义的奖励函数或参考动作通过 $B_\phi$ 映射后，在楼梯、斜坡、乱石等任意地形上都会得到完全相同的意图隐变量 $z$。策略无需地形配对示范，而是在 7 类程序化复杂地形中通过在线交互自主探索，学会根据地形几何把同一个 $z$ 落实为抬腿高度、步幅、落脚点和身体接触完全不同的动作。

**2. 深度感知与速度估计集成：构建可真机部署的时序视觉与速度反馈**

为了在实体机器人上仅凭机载深度相机完成地形预判，P-BFM 维护一个 50 Hz 下的 37 帧深度缓冲，每隔 5 帧采样 $K=8$ 帧（时间跨度 0.7 s，并叠加 0–1 帧随机延迟与相机外参随机化以模拟真实传感延迟与安装误差）。每帧 $36\times 64$ 深度图裁剪为 $18\times 32$、经 $3\times 3$ 高斯滤波（$\sigma=1$）并截断至 $[0, 2.5]$ m 后，由共享的 3 层 CNN 编码为 256 维帧特征，再送入单层单向 GRU 聚合为当前视觉特征 $h_t^v \in \mathbb{R}^{256}$。

同时，机器人在复杂地形上无法直接获取准确的全局线速度，而无特权部署又不能使用仿真器真值。作者引入一个独立的速度估计器 $\hat{\mathbf{v}}_t^{\mathrm{yaw}} = E_\eta(o_t^p, h_t^v)$，仅凭本体感知历史与视觉特征预测偏航对齐坐标系下的三维根节点线速度，不输入意图隐变量或全局指令，保证推理期可直接部署。输入 Actor 时对估计速度施加梯度截断 $\operatorname{sg}(\hat{\mathbf{v}}_t^{\mathrm{yaw}})$，防止策略梯度破坏速度回归精度，同时保留策略梯度通过 $h_t^v$ 直接更新视觉编码器的通路。

**3. 显式根节点指令（ERI）：解决无监督 RL 中的航向漂移与原地踏步**

即便身体状态特征包含根节点信息，无监督 RL 对精确全局位移的约束依然偏弱，导致策略在面对台阶或障碍物时只保留了局部迈步姿态，却发生航向偏离或在障碍前停滞不前。P-BFM 引入显式根节点指令（Explicit Root Instructions, ERI），将目标航向 $\psi_t^\star$ 与世界系目标平面速度 $\mathbf{v}_{t,xy}^\star$ 编码为局部指令并附带有效性掩码 $m_{h,t}, m_{v,t} \in \{0,1\}$：

$$c_{h,t} = m_{h,t}\begin{bmatrix}1-\cos(\Delta\psi_t)\\ \sin(\Delta\psi_t)\end{bmatrix}, \qquad c_{v,t} = \begin{bmatrix}m_{v,t} R(-\psi_t)\mathbf{v}_{t,xy}^\star\\ m_{v,t}\end{bmatrix}$$

其中 $\Delta\psi_t = \psi_t^\star - \psi_t$，$R(-\psi_t)$ 将目标速度旋转至当前航向坐标系；零速度被视为有效的停止指令，而随机采样或目标到达隐变量不会自动附带速度指令。训练时新增两个独立 Critic $Q_H$ 和 $Q_V$，分别由下一步航向余弦误差 $r_{H,t}=-m_{h,t}[1-\cos(\psi_{t+1}^\star-\psi_{t+1})]$ 与水平速度误差向量的 Huber 损失 $r_{V,t}=-m_{v,t}\ell_{\mathrm{Huber}}(\|\mathbf{v}_{t+1,xy}^{\mathrm{sim}}-\mathbf{v}_{t,xy}^\star\|_2/\sigma_v)$（$\sigma_v=0.5$ m/s）监督。关键在于 $Q_V$ 仅约束水平平面速度而不限制垂直运动，因此机器人在严格保持前进方向和推进速度的同时，依然可以自由调整重心高度和抬脚轨迹以跨越台阶或斜坡。

**4. 统一零样本意图推理接口：单策略无缝切换四类下游任务**

预训练完成后所有网络参数全部冻结，任意任务需求只需通过 $B_\phi$ 映射到范数为 $\sqrt{d}$ 的统一意图球面（$\mathcal{P}$ 表示向 $\sqrt{d}$ 归一化）：

$$z = \begin{cases} \mathcal{P}\!\left(\frac{1}{L_t}\sum_{k=0}^{L_t-1} B_\phi(x_{t+k}^{\mathrm{ref}})\right), & \text{动作跟踪 / 遥操作（} L_t=\min(8, T-t) \text{）} \\ \mathcal{P}(B_\phi(x^\star)), & \text{目标到达（任意目标姿态 } x^\star \text{）} \\ \mathcal{P}\!\left(\frac{1}{N}\sum_{i=1}^{N} r(x_i) B_\phi(x_i)\right), & \text{奖励推理（基于回放状态 } x_i\sim\mu \text{）} \end{cases}$$

对于动作跟踪和在线重定向的遥操作，系统同时从参考序列中提取有效 ERI 航向与平面速度指令；对于目标到达与奖励推理，则直接由 $z$ 驱动感知策略在当前地形下完成从任意初始状态到目标姿态的过渡或持续执行奖励指定的行为（如特定速度与骨盆高度的爬楼），无需任何测试时规划、后训练或离线轨迹优化。

### 损失函数 / 训练策略
预训练在 MJLab 仿真器中基于 Unitree G1 进行（物理频率 200 Hz，控制频率 50 Hz），在 8 张 NVIDIA H200 GPU 上以有效批大小 8,192 训练 1.92 亿环境步（约 10 小时），仅使用 40 条平地 LaFAN 动作序列作为行为提示和条件判别器正样本，在 7 类地形×10 级难度的 $50\times 35\text{ m}$ 网格中在线交互。

$F_\psi$ 与 $B_\phi$ 采用 FB 后继测度 Bellman 损失及后向正交正则（系数 100）训练；条件判别器 $D_\omega(x,z)$ 用二元交叉熵加梯度惩罚（系数 10）提供动作自然度奖励 $Q_D$；物理辅助 Critic $Q_A$ 汇总动作变化率、关节软限位、躯干撞击、足底切向打滑、踝关节翻滚与绊脚 6 项物理惩罚，并用指数滑动标准差动态归一化。Actor 与速度估计器联合最小化：

$$\mathcal{L}_{\mathrm{total}} = -\langle Q_{\mathrm{FB}}^- \rangle - \alpha \Big[ 0.01\langle Q_D^- \rangle + 0.02\langle Q_A^- \rangle + 0.002\langle Q_H^- \rangle_{m_H} + 0.002\langle Q_V^- \rangle_{m_V} \Big] + \mathcal{L}_{\mathrm{est}}$$

其中 $Q_X^-$ 为双网络集成的保守最小值，尺度因子 $\alpha = \operatorname{sg}(\langle |Q_{\mathrm{FB}}^-| \rangle)$ 用于自动平衡辅助 Critic 与 FB 价值的量级，$\mathcal{L}_{\mathrm{est}}$ 为三维偏航系速度的均方误差损失。

## 实验关键数据

### 主实验
在 7 类地形×10 级难度上，将 P-BFM 与无感知无监督 RL 基线 UFO、以及基于离线参考优化的感知跟踪基线 PMT 进行对比。已见动作（Seen）方面，UFO 与 P-BFM 在 40 条 LaFAN 序列（902 连续段 / 862 恢复段）上评测，PMT 因完整训练集未开源，在其唯一发布的参考轨迹（297 段）上评测；未见动作（Unseen）方面，三者在 994 条 SOMA 动作（及 281 个 10 秒恢复窗口）上进行严格同条件对比。扰动恢复率（RR）要求在 2.0–2.2 s 施加 50–200 N 骨盆水平推力后 5 s 内恢复航向误差 $<30^\circ$ 且水平速度误差 $\le 0.5\text{ m/s}$，并持续维持至少 1 s 直至 10 s 结束。

| 方法 | 已见 $E_{\mathrm{jpos}}$ (rad)↓ | 已见 $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | 已见 $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | 已见 FS (cm)↓ | 已见 RR (%)↑ | 未见 $E_{\mathrm{jpos}}$ (rad)↓ | 未见 $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | 未见 $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | 未见 FS (cm)↓ | 未见 RR (%)↑ |
|------|------|------|------|------|------|------|------|------|------|------|
| UFO | 0.15±0.06 | 0.65±0.46 | 49.6±29.3 | 0.092±0.050 | 3.4 | 0.16±0.06 | 0.37±0.27 | 28.9±23.9 | 0.066±0.047 | 16.6 |
| PMT* | 0.21±0.04 | **0.20±0.08** | 8.8±7.7 | 0.078±0.029 | 2.4 | 0.46±0.09 | 0.86±0.27 | 84.4±22.5 | 0.205±0.103 | 0.5 |
| **P-BFM** | **0.11±0.04** | 0.25±0.12 | **6.9±5.4** | **0.043±0.026** | **41.2** | **0.13±0.06** | **0.21±0.12** | **6.7±4.7** | **0.026±0.016** | **61.4** |

*注：已见动作中 PMT 仅在单条公开参考轨迹上评测，而 UFO 与 P-BFM 覆盖 40 条 LaFAN 序列。

### 消融实验
在已见动作（862 个完整 LaFAN 片段）与未见动作（SOMA）上分别移除 ERI 的航向指令（w/o head）与水平速度指令（w/o vel），并在附录的 6 类均衡 SOMA 恢复子集（180 条动作、255 片段）中额外对比了移除视觉感知（w/o Perception）的影响。

| 配置 | 已见 $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | 已见 $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | 已见 FS (cm)↓ | 已见 RR (%)↑ | 未见 $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | 未见 $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | 未见 RR (%)↑ | 均衡 SOMA RR@5s (%)↑ |
|------|------|------|------|------|------|------|------|------|
| w/o head | 0.28±0.14 | 19.3±14.2 | 0.045±0.026 | 20.7 | 0.22±0.12 | 14.6±14.3 | 39.5 | 45.44 |
| w/o vel | 0.41±0.26 | 7.7±6.9 | **0.032±0.018** | 22.4 | 0.32±0.19 | **6.3±4.9** | 42.9 | 52.31 |
| w/o Perception | — | — | — | — | — | — | — | 66.04 |
| **P-BFM (完整)** | **0.25±0.12** | **6.9±5.4** | 0.043±0.026 | **41.2** | **0.21±0.12** | 6.7±4.7 | **61.4** | **69.56** |

### 关键发现
- **未见动作泛化与抗扰恢复优势悬殊**：在 994 条未见 SOMA 动作上，PMT 出现严重退化（关节误差 0.46 rad、航向误差 84.4°、RR 仅 0.5%，且均衡子集推力前违约率高达 98.98%），而 P-BFM 将关节误差降至 0.13 rad、航向误差降至 6.7°、足滑降至 0.026 cm，恢复率达到 61.4%（均衡子集 RR@5s 达 69.50%，远超 UFO 的 28.38%）。
- **ERI 两个分量缺一不可且分工明确**：去掉航向指令后，已见/未见航向误差分别飙升至 19.3° 和 14.6°，RR 几乎腰斩（41.2% → 20.7%、61.4% → 39.5%）；去掉速度指令后，机器人往往在障碍前原地迈步，已见/未见速度误差恶化至 0.41 和 0.32 m/s，RR 跌至 22.4% 和 42.9%（足滑略低正是因为机器人前进位移减少）。
- **单一平地意图涌现多种地形步态**：仅用一个平地前向行走奖励推断出的固定隐变量 $z$，策略即可在上下楼梯、斜坡、离散落脚点和崎岖地面上自主改变抬脚高度、步幅、躯干姿态和接触方式。
- **真实 Unitree G1 零样本部署成功**：仅搭载 Intel RealSense D435i 深度相机（CPU 50 Hz 编码），单个冻结策略成功在实体机器人上演示了楼梯/斜坡遥操作与跌倒起身、高台侧手翻与舞蹈跟踪、多地形任意姿态目标到达（坐/躺/站/举手）、奖励推理爬楼，以及受外力踢推时主动抬腿跨障或踩上台阶恢复平衡。

## 亮点与洞察
- **意图与执行的非对称信息隔离**：让 $B_\phi$ 对地形“失明”、让 $F_\psi$ 和 Actor 对地形“可见”，用极简的架构约束就实现了“同一奖励/动作跨地形共享隐空间”，彻底绕开了“动作×地形”组合示范的数据爆炸问题。
- **“只锁水平、放开垂直”的 ERI 设计**：在无监督 RL 基础上引入极小权重（0.002）的航向与水平速度 Critic，既精准消除了无监督策略的航向漂移和停滞，又不干涉垂直方向的抬腿与重心调节，实现了全局进度控制与局部地形自适应的优雅共存。
- **梯度截断保护可部署速度估计器**：速度估计器与策略共享 CNN+GRU 视觉主干，但通过 `stop-gradient` 阻止策略梯度回传至估计器本身，这一轻量级工程 trick 非常适合迁移到各类需要隐式状态估计的 sim-to-real 视觉运动控制任务中。

## 局限与展望
- **动作先验与复杂全身接触的覆盖边界**：作者在结论中明确指出，模型的行为泛化仍受限于训练期仅 40 条平地 LaFAN 动作先验及 7 类地形的多样性，面对需要复杂全身多点接触（如攀爬高墙、窄缝钻越）的场景仍需扩展动作库与地形分布。
- **实验对比与消融的局部不对称**：已见动作对比中 PMT 仅评测了单条公开轨迹，无法做严格同分布比较；此外主表消融聚焦于 ERI，对视觉感知（w/o Perception）仅在附录的均衡 SOMA 恢复子集（66.04% vs 69.56%）中给出数据，缺少连续跟踪指标和按地形分层的定量拆解（例如在楼梯与高障碍上视觉感知的具体收益幅度）。
- **恢复率指标的语义边界**：正如附录 A.9 所述，RR 仅衡量航向与水平速度跟踪的恢复，不要求回到原轨迹或恢复直立全身姿态，未来可补充完整的跌倒-起身成功率与接触安全性定量基准。
- **改进方向**：引入更大规模多源人类动作先验、结合本体触觉/力矩反馈处理遮挡或深度失效地形，以及将高层次视觉语言规划器接入该统一意图空间。

## 相关工作与启发
- **vs UFO / BFM-Zero / Meta Motivo**：它们同样基于 FB 表示在无监督 RL 中学习共享行为隐空间并支持零样本任务推理，但均为盲视（无环境感知）控制器；P-BFM 将深度视觉与速度估计融入 Actor 与前向网络，并用 ERI 补齐全局根节点控制，将 FB 范式从平地推进到复杂三维地形与真机部署。
- **vs PMT**：PMT 通过离线地形感知轨迹优化合成参考动作，再用师生蒸馏训练感知跟踪策略，但离线优化与策略学习解耦易导致参考次优且在未见 SOMA 动作上泛化崩塌（RR 0.5%）；P-BFM 无需离线参考合成，靠在线地形交互端到端习得自适应能力，在未见动作和接触丰富任务（如跌倒恢复）上显著占优。
- **vs Hiking in the Wild / Deep Whole-body Parkour**：这两类工作专注于高性能视觉跑酷与复杂地形穿越，但高度依赖特定技能或地形匹配的示范数据；P-BFM 复用前者成熟的时序深度预处理与编码管线，但以通用行为基础模型为目标，用单一冻结策略统一了遥操作、动作跟踪、目标到达与奖励推理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 FB 无监督表示解耦为地形无关意图与感知执行，并用 ERI 精准修补无监督 RL 的全局跟踪短板，构思清晰且极具原创性。
- 实验充分度: ⭐⭐⭐⭐☆ 仿真评测规模宏大（涵盖 994 条未见 SOMA 动作与数十万条 rollout）且在 Unitree G1 实体机上验证了五类能力，但缺少按地形分层的视觉消融定量表。
- 写作质量: ⭐⭐⭐⭐⭐ 结构紧凑、动机与方法逻辑一气呵成，附录对网络结构、指标定义、聚合方式及真机相机参数披露极为诚实透明。
- 价值: ⭐⭐⭐⭐⭐ 为通用人形机器人从“平地技能库”迈向“真实复杂地形的通用感知基础模型”提供了一条不依赖地形配对示范的清晰技术路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised Reinforcement Learning](../../ICLR2026/robotics/bfm-zero_a_promptable_behavioral_foundation_model_for_humanoid_control_using_uns.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)

</div>

<!-- RELATED:END -->
