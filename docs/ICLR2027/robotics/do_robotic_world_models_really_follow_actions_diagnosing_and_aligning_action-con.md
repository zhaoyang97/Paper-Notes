---
title: >-
  [论文解读] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning
description: >-
  [ICLR 2027][机器人][机器人世界模型] 本文提出面向非专家动作分布的动作遵循评测基准 WorldEcho 与动作对齐训练框架 WorldSync，系统诊断了现有机器人世界模型在非专家轨迹上的视觉崩塌与动作漂移问题，并在 RoboTwin 仿真及三类真机平台上显著提升了生成保真度与下游策略迭代成功率。
tags:
  - "ICLR 2027"
  - "机器人"
  - "机器人世界模型"
  - "动作条件视频生成"
  - "动作遵循评测"
  - "策略后训练"
  - "具身智能"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning

**会议**: ICLR 2027  
**arXiv**: [2608.24885](https://arxiv.org/abs/2608.24885)  
**OpenReview**: [https://openreview.net/forum?id=7J91hd103b](https://openreview.net/forum?id=7J91hd103b)  
**领域**: 机器人/具身智能  
**关键词**: 机器人世界模型, 动作条件视频生成, 动作遵循评测, 策略后训练, 具身智能  
**网页版**: [https://papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/](https://papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/)  

## 一句话总结
本文提出面向非专家动作分布的动作遵循评测基准 WorldEcho 与动作对齐训练框架 WorldSync，系统诊断了现有机器人世界模型在非专家轨迹上的视觉崩塌与动作漂移问题，并在 RoboTwin 仿真及三类真机平台上显著提升了生成保真度与下游策略迭代成功率。

## 研究背景与动机
动作条件世界模型（Action-Conditioned World Models, AC-WMs）正被广泛用作视觉-语言-动作（VLA）策略评测与在线后训练的神经仿真器，例如 VLAW、WM-DAgger 和 WoVR 等工作通过世界模型生成的合成轨迹来替代昂贵的真机交互。然而，下游策略成功率的提升并不能直接证明世界模型忠实执行了输入的数值动作——哪怕模型忽略具体动作指令、只是盲目生成偏向成功的专家画面，合成视频仍可能凭借视觉数据增强效应带来表面收益。一旦策略在探索或迭代中发出偏离专家分布的动作，现有评测基准（如 EWMBench、WorldArena、RoboWM-Bench、MiraBench）大多只关注画质、语义一致性或任务级成败判断，缺乏在宽动作分布下与仿真器真值轨迹的逐指令物理比对。

这一盲区背后存在核心矛盾：世界模型在真实策略优化中必须准确响应任意合法的非专家动作（包括失败轨迹与探索动作），但主流 AC-WM 仅在专家演示上微调，导致其在分布外查询上同时面临两类失效——要么出现机械臂畸变、末端消失等视觉崩塌，要么生成画面流畅却违背指令的“乐观幻觉”（例如策略未抓起物体，模型却强行渲染出成功抓取与倾倒）。作者在六款代表性专家训练世界模型上的实证诊断表明，切换到非专家动作查询后，各模型的完整性门控误差普遍上升 0.022–0.048 m，原始轨迹误差与视觉失效率同步恶化。

为打通“诊断—对齐—验证”的闭环，本文先构建能与仿真器真值直接对齐的评测协议，再从数据分布、特征表征与反事实干预三个层面约束视频扩散骨干对动作的因果响应。**核心 idea：利用多类别非专家动作与视觉完整性门控下的 $\mathrm{SE}(3)$ 末端轨迹对齐来诊断世界模型（WorldEcho），并通过扩展动作覆盖、训练期动作强制专家（AFE）特征接地与同初态异动作的干预效应（IE）监督来对齐动作条件生成（WorldSync）。**

## 方法详解

### 整体框架
本文遵循“诊断—改进—验证”三段式管线：首先在 WorldEcho 中构造覆盖专家与四类非专家分布的动作查询，在 RoboTwin 中重放获取真实未来视频，再通过视觉完整性门控与 $\mathrm{SE}(3)$ 末端轨迹动态时间规整误差量化动作遵循能力；随后提出 WorldSync，在 Wan2.2-TI2V-5B 视频流匹配骨干上，结合扩展动作数据覆盖与 Action AdaLN 注入，并在训练期并行引入动作强制专家（AFE）与干预效应（IE）两项零推理开销的辅助监督；最后将对齐后的世界模型接入改进的 VLAW 迭代策略优化闭环，在仿真和真机上验证合成经验对策略学习的实际增益。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角观测 + 指令 + 数值动作序列"] --> B["WorldEcho 评测协议<br/>五类查询 + 视觉门控 + SE(3) NDTW"]
    B -->|暴露非专家动作失效| C["动作覆盖扩展与 Action AdaLN<br/>专家/非专家混合 + 逐块低秩调制"]
    C --> D["动作强制专家（AFE）<br/>中间层时序对齐预测累积状态变化"]
    D --> E["干预效应（IE）监督<br/>同初态同噪声对齐异动作速度差"]
    E -->|推理时移除辅助分支| F["对齐后的世界模型与策略迭代优化"]
```

### 关键设计

**1. WorldEcho 评测协议：区分视觉失效与动作漂移的门控轨迹评测**

为了克服专家集评测掩盖分布外失效的问题，WorldEcho 在 50 个 RoboTwin 任务上构建了 1,750 条查询，除作为分布内基线的演示动作（Demonstrated Action）外，还加入四类经可行性过滤的非专家查询：跨状态重放（Cross-State Replay，测试上下文相关的失败后果）、局部扰动（Local Perturbation，测试邻域动作敏感度）、策略采样（Policy Rollout，贴合策略优化真实查询分布）以及可行空间采样（Feasible-Space Sampling，测试全局可控性）。每条查询均在 RoboTwin 仿真器中从相同初始状态重放，得到包含失败结果在内的动作级真值视频。

评测采用“视觉完整性门控 + $\mathrm{SE}(3)$ 轨迹对齐”的双层机制。视觉门控 $G_{\mathrm{vis}} = G_{\mathrm{quality}} \land G_{\mathrm{motion}} \land G_{\mathrm{EEF}} \land G_{\mathrm{arm}}$ 联合检查图像质量（MUSIQ，$\tau_q=0.33$）、运动平滑度（VFIMamba 插帧一致性，$\tau_m=0.45$）、末端执行器可见性（SAM 3 跟踪或文本检测）以及机械臂结构完整性（Qwen3-VL 判别畸变与断裂）。对通过门控的视频，使用逆动力学模型 AnyPos 从生成视频与真值视频中提取双臂末端位姿（在 1,750 条参考视频上平均误差仅 3.28 mm 和 $1.42^\circ$），计算融合平移与 $\mathrm{SO}(3)$ 测地旋转距离的归一化动态时间规整误差 $D_{\mathrm{NDTW}}$（仅按规整路径长度归一化，不按空间跨度归一化，以保留绝对位姿误差）；未通过视觉门控的样本则赋予固定惩罚 $\kappa = 0.3$：

$$
S_n = \begin{cases} D_n^{\mathrm{NDTW}}, & G_n = 1, \\ \kappa, & G_n = 0. \end{cases}
$$

最终先按任务内求均值再跨任务宏平均，避免查询数不均主导排名。人工评测（11 名标注员、100 段视频）显示，原始 NDTW 与人类动作遵循评分的 Spearman 相关系数高达 $\rho = -0.826$，验证了该指标的诊断有效性。

**2. 动作覆盖扩展与 Action AdaLN：统一动作空间下的高效条件注入**

仅靠架构微调无法弥补训练数据动作支撑不足，因此 WorldSync 将多任务仿真专家轨迹与上述四类非专家轨迹混合训练，同时混入少量目标任务的真机演示以维持目标域视觉保真度。仿真与真机统一采用机器人基坐标系下的 20 维相对笛卡尔末端增量动作表示（每臂含 3 维平移增量、6 维相对旋转 $\Delta R_t = R_{t+1}R_t^\top$ 的前两列以及 1 维夹爪开合度；灵巧手平台则扩展为 22 维关节目标），从而实现跨平台与跨虚实的动力学迁移。可选的机器人预训练阶段先在 AgiBot-World-Alpha（511.62 h）与 DROID（499.25 h）共计约 1,011 小时数据上以标准流匹配优化骨干。

在动作注入方式上，作者在同一 Wan2.2-TI2V-5B 骨干上系统对比了 9 种主流方案（6 种数值注入与 3 种 RGB 轨迹投影图注入），发现看似具备显式空间对应的投影图方案（如 Channel Concatenation、ControlNet 式残差注入、Sequence Concatenation）反而未能超越简洁的逐块调制。最终选用的 **Action AdaLN** 在每个 DiT 块内通过低秩投影生成注意力层与前馈层的移位、缩放与门控偏置，在 40k 步评测中取得了 9 种方案里最低的原始 NDTW（0.0137）和门控误差（0.0176），且仅增加 0.09 TFLOPs 推理计算量（远低于 Latent Frame 的 69.39 TFLOPs 与 Sequence Concatenation 的 520.90 TFLOPs）。

**3. 动作强制专家（AFE）：无推理开销的中间层动力学表征接地**

即便扩大了动作数据覆盖，纯视频流匹配损失仍容易让骨干依赖外观捷径，导致中间层视频特征未真正编码动作引发的机器人运动学变化。为此，WorldSync 引入仅在训练阶段生效的动作强制专家（Action-Forcing Expert, AFE）：它维护与 32 个未来时间步一一对应的可学习查询向量，通过 8 个堆叠块依次读取视频骨干中间层（第 $\ell_i = 8 + 2i$ 层，$0 \le i < 8$）的三视角空间特征，每个块内执行全局查询自注意力、视频特征交叉注意力与前馈网络。

两个细节决定了 AFE 的有效性：一是**时序对齐交叉注意力**，将第 $h$ 步查询限制在对应的未来潜变量时间片 $j = \lceil h/4 \rceil$ 上，避免无关帧干扰；二是预测**相对初始状态的标准化累积变化** $y_h = (\rho(s_h) - \rho(s_0))/\sigma_\Delta$（而非绝对状态或单步增量），并用有效状态掩码均方误差 $\mathcal{L}_{\mathrm{AFE}}$ 监督。AFE 既不直接读取输入动作，也不向视频流回写特征，梯度仅通过中间层视频 token 反传回骨干，推理时完整移除，零额外延迟。

**4. 干预效应（IE）监督：同初态异动作的反事实因果对齐**

AFE 约束了单条轨迹内部表征与状态的对应关系，却没有显式规定“当同一状态下输入不同动作时，生成视频应该如何变化”。干预效应（Intervention-Effect, IE）监督为此构造共享初始观测 $o_0$ 与语言指令 $c$、但执行不同动作序列 $a^A, a^B$ 的配对轨迹。为了彻底隔离动作干预本身对输出的影响，两个分支在流匹配纯噪声端点 $t=1$ 处共享同一高斯噪声输入 $x_1^A = x_1^B = \epsilon$，使得输入潜变量、观测与指令完全一致，唯一差异来自条件动作。

在该端点处，两分支真实目标速度 $(\epsilon - x_0^A)$ 与 $(\epsilon - x_0^B)$ 中的共享噪声 $\epsilon$ 恰好抵消，真实干预效应简化为未来干净视频潜变量之差 $\Delta^* = x_0^B - x_0^A$。通过最小化模型预测速度差 $\Delta_\theta = v_\theta^A - v_\theta^B$ 与 $\Delta^*$ 之间的均方误差：

$$
\mathcal{L}_{\mathrm{IE}} = \left\lVert \Delta_\theta - \Delta^* \right\rVert_2^2,
$$

模型被迫对动作差异产生与真实物理世界一致的潜空间响应，从而抑制“无视动作、复读专家轨迹”的乐观偏置。

### 损失函数 / 训练策略
WorldSync 的总训练目标结合视频流匹配损失与两项辅助监督：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \lambda_{\mathrm{AFE}}\mathcal{L}_{\mathrm{AFE}} + \lambda_{\mathrm{IE}}\mathcal{L}_{\mathrm{IE}}.
$$

骨干基于 Wan2.2-TI2V-5B 初始化，冻结 VAE 与文本编码器；主实验所有基线与 WorldSync 变体均在相同任务划分下微调 40k 步，每个 clip 包含 1 帧当前观测、32 帧未来三视角图像（$320 \times 256$）与 32 步动作。在下游策略优化中，作者复现原始 VLAW 时发现未过滤的想象轨迹会导致策略崩塌（`rotate_qrcode` 任务成功率从 59% 跌至 46% 再跌至 14%），因此改用两阶段序贯过滤：先由 Robo-Dopamine 进度奖励模型筛选 $s_{\mathcal{R}} > 0.8$ 的轨迹，再用 AnyPos 提取视觉位姿，结合旋转一致性误差与夹爪闭合位置代理指标过滤动作不一致的幻觉轨迹，随后以 1:1:1 比例混合累计在线成功轨迹、保留的想象轨迹与专家演示做 L1 行为克隆更新。

## 实验关键数据

### 主实验
在 50 个 RoboTwin 任务、1,750 条 WorldEcho 查询（40k 微调步）上，WorldSync 无论是否使用额外机器人预训练，均取得全部配置中最低的两个完整性门控误差，并拿下最高视觉通过率（表 1）；接入改进 VLAW 策略迭代闭环后，在仿真与四个真机任务上全面超越专家训练的 CtrlWorld（表 2）。

| 模型 | 具身预训练 | 训练数据 | 门控误差 ↓ | 原始 NDTW ↓ | 视觉通过率 (%) ↑ | PSNR ↑ | FVD ↓ |
|------|------------|----------|------------|-------------|------------------|--------|-------|
| CtrlWorld | ✓ | Expert / Expanded | 0.0379 / 0.0293 | 0.0266 / 0.0210 | 95.83 / 96.97 | 19.41 / 20.83 | 113.58 / 69.58 |
| Cosmos-Predict2.5 | ✓ | Expert / Expanded | 0.0551 / 0.0445 | 0.0190 / **0.0127** | 87.09 / 88.80 | 21.10 / **22.95** | 95.69 / 51.89 |
| Cosmos3 | ✓ | Expert / Expanded | 0.0989 / 0.0799 | 0.0572 / 0.0419 | 82.51 / 85.09 | 14.45 / 15.10 | 122.58 / 86.36 |
| DreamDojo | ✓ | Expert / Expanded | 0.0313 / 0.0237 | 0.0210 / 0.0151 | 96.29 / 96.97 | 20.49 / 21.17 | 81.83 / **30.77** |
| Motus | ✓ | Expert / Expanded | 0.0708 / 0.0371 | 0.0548 / 0.0292 | 91.94 / 97.14 | 17.21 / 19.22 | 106.76 / 68.78 |
| LingBotVA | ✓ | Expert / Expanded | 0.0572 / 0.0446 | 0.0473 / 0.0340 | 95.60 / 96.06 | 16.54 / 17.60 | 128.21 / 81.16 |
| WorldSync (无预训练) | – | Expanded | 0.0234 | 0.0176 | 97.94 | 21.42 | 46.97 |
| WorldSync (含预训练) | ✓ | Expanded | **0.0228** | 0.0180 | **98.23** | 21.36 | 45.61 |

| 任务（平台 / 轮次） | 初始策略 | CtrlWorld 提升后 | WorldSync 提升后 | 相对 CtrlWorld 增益 |
|---------------------|----------|------------------|------------------|---------------------|
| Bin Dumping（RoboTwin 仿真，100 种子 / 2 轮） | 52% | 57% | **65%** | +8 pp |
| Cup Stacking（双臂天机 + Sharpa 灵巧手，25 次 / 2 轮） | 48% | 56% | **68%** | +12 pp |
| Box Packing（双臂 Simplexity i7 Pro，25 次 / 1 轮） | 40% | 40% | **60%** | +20 pp |
| Bread Placement（单臂 Franka FR3，25 次 / 1 轮） | 76% | 84% | **96%** | +12 pp |
| Pen Collection（单臂 Franka FR3，25 次 / 1 轮） | 72% | 64% | **88%** | +24 pp |

### 消融实验
在 10 个 RoboTwin 任务（40k 步）上的组件消融表明，扩展动作覆盖、IE 与 AFE 均能独立降低误差，三者叠加后在门控误差、原始轨迹误差与全部视频画质指标上同时达到最优。

| 配置 | 门控误差 ↓ | 原始 NDTW ↓ | 视觉通过率 (%) ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ |
|------|------------|-------------|------------------|--------|--------|---------|-------|
| Expert Base（仅专家数据） | 0.0352 | 0.0314 | **98.57** | 21.23 | 0.8585 | 0.1154 | 175.09 |
| Expanded Base（扩展数据） | 0.0264 | 0.0204 | 97.86 | 20.66 | 0.8591 | 0.1087 | 141.10 |
| + IE | 0.0214 | 0.0176 | **98.57** | 21.05 | 0.8665 | 0.0963 | 125.92 |
| + AFE | 0.0232 | 0.0172 | 97.86 | 21.30 | 0.8683 | 0.0962 | 118.81 |
| **IE + AFE（完整 WorldSync）** | **0.0193** | **0.0138** | 97.86 | **22.33** | **0.8821** | **0.0830** | **105.83** |

### 关键发现
- **数据覆盖是第一杠杆，但单独使用会轻微牺牲画质**：将专家数据扩展为五类混合数据后，全部 6 个基线的门控误差、原始 NDTW 与视觉通过率均同步改善；在 10 任务消融中，Expanded Base 使门控误差降 25.0%、原始 NDTW 降 35.0%，其中增量数据消融显示 Policy Rollout 数据带来的边际降幅最大，但 PSNR 略有回落（21.23 → 20.66），需要后续辅助监督拉回并反超（22.33）。
- **AFE 与 IE 互补且叠加收益显著**：单加 IE 更擅长稳定视觉通过率（98.57%）并压低门控误差（0.0214），单加 AFE 在原始轨迹误差（0.0172）与 FVD（118.81）上更占优；二者联合后相对单加 IE 再将门控误差降 9.57%、原始 NDTW 降 21.68%。在 AFE 设计消融中，中层特征 + 时序对齐 + 累积相对状态变化（$s_h - s_0$）比绝对状态或单步增量显著更优。
- **动作对齐直接转化为更高的有效想象轨迹产出**：在仿真 Bin Dumping 每轮 3,000 条想象 rollout 中，WorldSync 通过进度与动作一致性双重过滤的可用轨迹比 CtrlWorld 多出 22.3%（R1：553 vs 452）和 13.0%（R2：365 vs 323），在真机 Box Packing 与 Pen Collection 上甚至避免了 CtrlWorld 的零提升与性能倒退。
- **原始轨迹精度与视觉完整性存在权衡**：Cosmos-Predict2.5（Expanded）拿到了全场最低的原始 NDTW（0.0127）和最高 PSNR（22.95），但因视觉通过率仅 88.80%（大量末端消失或畸变），其门控误差高达 0.0445，说明单看轨迹或画质都会遗漏关键失效模式。

## 亮点与洞察
- **在流匹配噪声端点 $t=1$ 构造零噪声残差的干预效应监督**：由于 $x_1^A = x_1^B = \epsilon$ 完全相同，目标速度差中的随机噪声天然抵消为干净视频潜变量差 $x_0^B - x_0^A$，无需反演或近似即可实现精确的反事实动作差异监督，非常干净。
- **训练期接地、推理期零开销的 AFE 范式**：AFE 不接触输入动作也不写回视频流，纯粹作为可丢弃的特征探测器逼迫中间层 DiT 表征保留 3D 运动学状态；这种“时序对齐 + 累积变化预测”的辅助监督思路可直接迁移到自动驾驶、相机可控视频生成等所有条件生成任务中。
- **系统控制变量对比 9 种动作注入机制的工程实证**：论文没有拍脑袋选架构，而是在同一 5B 视频骨干上拆解了参数量、TFLOPs 与动作遵循精度的帕累托前沿，给出了“简洁的 Action AdaLN 胜过重型轨迹图与序列拼接”这一高复用度结论。
- **对 VLAW 闭环失效的诚实复现与修复**：作者没有回避直接复现 VLAW 掉点到 14% 的现象，而是定位出“进度高但动作不符”的乐观幻觉，并给出可落地的两阶段过滤方案，让评测指标的改进真正闭环到策略增益。

## 局限与展望
- **评测仍受限于短视距与单仿真器分布**：作者承认 WorldEcho 目前聚焦于 32 帧短块动作与 RoboTwin 桌面双臂仿真，尚未全面覆盖长时序多阶段接触、多样本体形态与开放世界环境。
- **真机策略对比的基线配置不完全对称**：真机与仿真策略优化实验仅将 WorldSync 与“专家训练的 CtrlWorld”对比，未将同样使用 Expanded 数据训练的 CtrlWorld 或 DreamDojo 纳入下游策略闭环，因此真机增益中数据覆盖与 AFE/IE 各自的贡献占比尚难精确拆分。
- **视觉门控存在漏检且依赖上游模型精度**：人工一致性测试表明，四项视觉检查对人工判定失败样本的召回率为 50%–80%，且轨迹提取依赖 AnyPos（均值误差 3.28 mm）与固定惩罚 $\kappa=0.3$；未来可引入物体交互状态与接触物理一致性检查，并将 WorldEcho 扩展到多轮自回归长视距 rollout。

## 相关工作与启发
- **vs MiraBench / WorldArena / EWMBench**: 这些评测基准侧重画质、语义、可恢复动作可执行性或任务级成败判别；WorldEcho 进一步在宽数值动作分布下重放仿真真值，将视觉完整性门控与 $\mathrm{SE}(3)$ 末端位姿 NDTW 结合，更细粒度地拆解“画崩了”与“画得好但没听话”。
- **vs CtrlWorld / DreamDojo / Cosmos-Predict2.5**: 它们侧重更大规模的视频/人类交互预训练或不同动作注入架构；本文证明单靠换注入机制或堆专家数据无法消除非专家动作漂移，必须辅以非专家覆盖、中间层运动学接地（AFE）和反事实干预对齐（IE）。
- **vs VLAW / WoVR / WM-DAgger**: 这些工作证明了世界模型可用于 VLA 策略后训练；本文补齐了“世界模型本身是否听从动作”这一上游诊断与对齐环节，并揭示了缺乏动作一致性过滤时闭环自举反而会放大幻觉、导致策略崩溃。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题切入非常精准，AFE 时序累积接地与 $t=1$ 噪声抵消的 IE 反事实监督设计简洁且有说服力
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 大世界模型基线、9 种动作注入机制对比、完整数据/组件消融、人类一致性校验及三类真机平台闭环验证
- 写作质量: ⭐⭐⭐⭐⭐ “诊断—改进—验证”主线清晰，数据披露透明诚实（包括复现 VLAW 掉点与门控召回率局限）
- 价值: ⭐⭐⭐⭐⭐ 为机器人世界模型从“视觉逼真”走向“可信物理仿真器”提供了可直接复用的评测协议与对齐工具箱

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] When Do Discrete Actions Make Good Continuous Controllers?](when_do_discrete_actions_make_good_continuous_controllers.md)
- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2027\] Brain-Conditioned Action Policies for Neural Motor Decoding](brain-conditioned_action_policies_for_neural_motor_decoding.md)

</div>

<!-- RELATED:END -->
