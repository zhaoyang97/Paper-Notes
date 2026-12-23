---
title: >-
  [论文解读] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL
description: >-
  [ICLR 2027][机器人][人形机器人全身控制] 本文提出面向人形机器人的目标条件行为世界模型 BeJEPA，通过将一步物理动力学预测与长期后继特征预测解耦并在共享潜空间中联合训练，在无下游任务奖励与长视野想象展开的条件下实现全身姿态、世界坐标位置与朝向的协同控制，在 AMASS 20 秒长程跟踪中将全局身体位置误差相比世界坐标版 BFM-Zero 降低 61.7%、相比 SONIC 降低 58.7%，并在 Unitree G1 真机上验证了抗扰回位与倒地起身。
tags:
  - "ICLR 2027"
  - "机器人"
  - "人形机器人全身控制"
  - "行为世界模型"
  - "无监督强化学习"
  - "JEPA"
  - "后继特征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL

**会议**: ICLR 2027  
**arXiv**: [2610.23127](https://arxiv.org/abs/2610.23127)  
**OpenReview**: [https://openreview.net/forum?id=0Krw9xEhhn](https://openreview.net/forum?id=0Krw9xEhhn)  
**项目页**: [https://ylyem9x.github.io/BeJEPA-project/](https://ylyem9x.github.io/BeJEPA-project/)  
**领域**: 机器人  
**关键词**: 人形机器人全身控制, 行为世界模型, 无监督强化学习, JEPA, 后继特征  
**网页版**: [https://papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/](https://papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/)  

## 一句话总结
本文提出面向人形机器人的目标条件行为世界模型 BeJEPA，通过将一步物理动力学预测与长期后继特征预测解耦并在共享潜空间中联合训练，在无下游任务奖励与长视野想象展开的条件下实现全身姿态、世界坐标位置与朝向的协同控制，在 AMASS 20 秒长程跟踪中将全局身体位置误差相比世界坐标版 BFM-Zero 降低 61.7%、相比 SONIC 降低 58.7%，并在 Unitree G1 真机上验证了抗扰回位与倒地起身。

## 研究背景与动机
人形机器人的全身控制（whole-body control, WBC）需要在世界坐标系下同时达成目标姿态、根部位置和朝向。当前主流方案（如 DeepMimic、ASAP、SONIC、Humanoid-GPT）主要以根部坐标系下的参考轨迹模仿为核心，虽然能高精度复现局部姿态，但一旦机身受到外力扰动或发生位置漂移，控制器往往只顾着在原地摆出目标姿态，难以主动迈步回到正确的世界坐标。另一方面，Meta Motivo 和 BFM-Zero 等无监督强化学习方法能通过学习状态特征实现零样本目标切换，但 BFM-Zero 采用机身相对特征，将世界位置和朝向排除在学习目标之外；即便强行拼入世界位姿输入，在缺乏物理过渡约束的在线训练中也很难从噪声巨大的长期目标里学出稳定的全局对齐能力。

这一困境的核心矛盾在于：要在世界坐标系下协同控制姿态与位姿，机器人必须按「长期目标达成度」评估当下动作——例如纠正位置偏移时，必须先暂时破坏目标站姿、迈出脚步，才能在正确地点重新站定。但在在线无监督强化学习中，早期策略尚未学会到达远处目标，直接用长期时间差分（TD）目标训练单一世界模型或策略时，引导信号既稀疏又充满噪声；而如果改用传统动力学世界模型（如 Dreamer、DINO-WM、LeWorldModel）做多步潜空间展开规划，又会因为单步预测误差随视野累积而在长距离位移任务中迅速漂移。

本文的切入点是把「动作立刻造成什么物理变化」与「当前策略此后能走到哪里」拆成两个不同时间尺度的预测任务，并让它们在同一个联合嵌入预测架构（JEPA）的潜空间中协同塑造表征。**核心 idea：构建由目标无关的 Dynamic 一步物理预测器与目标条件的 Successor 长期后继特征预测器组成的行为世界模型 BeJEPA，早期由 Dynamic 用真实物理转移稳住共享表征，中后期由 Successor 按长期行为组织潜空间，两者一步组合即可直接回传梯度优化策略，无需长程想象展开，同时 Dynamic 还能在推理期支持在线潜空间 MPC 动作精修。**

## 方法详解

### 整体框架
BeJEPA 针对 29 自由度的 Unitree G1 人形机器人，在共享的 256 维球面潜空间中同时编码全身运动学状态与锚定世界坐标的根部位姿 $\rho_t=(x_t,y_t,\sin\psi_t,\cos\psi_t)$。训练阶段，离线人类动作先验数据集 $\mathcal{D}_{\text{ref}}$ 提供目标状态与条件动作先验，机器人在线交互收集转移写入回放池 $\mathcal{B}$；共享编码器 $E_\phi$ 由一步物理预测器 Dynamic 和长期行为预测器 Successor 联合更新，观测历史编码器 $E_\eta^{\text{obs}}$ 将特权状态表征蒸馏到可部署观测上，而策略网络 $\pi_\theta$ 则通过「一次 Dynamic 预测 + 一次 Successor 评估」的组合值函数直接反向传播更新。部署与运动跟踪时，冻结全部权重，可直接使用策略网络闭环控制，也可调用 Dynamic 集成模型做短视野梯度潜空间 MPC，按任务优先级在线精修动作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["状态 s_t、动作 a_t 与目标 s_g<br/>（含机身姿态与世界位姿 ρ_t）"] --> ENC["共享潜空间与后继特征目标值<br/>E_φ 球面编码 + 线性目标奖励"]
    ENC --> SPLIT["Dynamic–Successor 双预测器分解<br/>D_ν(z_t, a_t) 预测 z_{t+1} | S_ξ(z_t, z_g) 汇总未来特征"]
    SPLIT --> TRAIN["分阶段联合表征学习与观测蒸馏<br/>衰减 λ_D 联合更新 E_φ + 历史编码器蒸馏 E_η^obs"]
    TRAIN --> ACT["策略网络 π_θ(z̃_t, h_t, z_g)<br/>经 S_ξ(D_ν(z_t, a), z_g) 回传梯度 + CPR/AUX 约束"]
    ACT -->|目标到达：直接闭环执行| OUT["29 维关节目标指令 a_t"]
    ACT -->|时间索引跟踪：在线精修| MPC["基于 Dynamic 的在线潜空间 MPC 动作精修<br/>短视野优化动作残差 δ_k 最小化潜空间与几何误差"]
    MPC --> OUT
```

### 关键设计

**1. 共享潜空间与后继特征目标值：把全局位姿与全身姿态统一进可微的长期对齐度量**

要让单一控制器同时完成固定目标到达（goal reaching）和时间索引动作跟踪（motion tracking），必须先让目标奖励既包含全身姿态又包含世界坐标下的位置和朝向。BeJEPA 用共享编码器 $E_\phi$ 将完整状态与目标状态分别映射到半径为 $\sqrt{d}$ 的超球面潜向量 $z_t$ 和 $z_g$，并将瞬时目标奖励定义为两者内积 $r_g(s)=\langle E_\phi(s), z_g \rangle = d - \frac{1}{2}\|E_\phi(s)-z_g\|_2^2$。这样一来，最大化奖励等价于最小化潜空间中的欧氏距离，且奖励对状态特征严格线性。

为了克服瞬时相似度无法指导「先迈步破坏当前站姿、再在目标点恢复站姿」的短视问题，作者引入归一化后继特征（successor features）将策略 $\pi_g$ 在几何折扣分布下的期望未来状态特征压缩为单个向量：

$$
S^{\pi_g}(s) = (1-\gamma)\,\mathbb{E}_{\pi_g}\!\left[\sum_{k=0}^{\infty}\gamma^k z_{t+k}\,\middle|\,s_t=s\right], \qquad V_g(s) = \langle S^{\pi_g}(s), z_g \rangle
$$

由于奖励对特征线性，策略的长期目标价值直接等于后继特征与目标嵌入的内积。这种设计将「行为预测」与「目标评估」解耦：同一个后继特征向量概括了策略后续将访问的状态分布，哪怕下一帧姿态暂时远离目标，只要后续轨迹能带机器人走近目标位置和朝向，内积价值依然更高。

**2. Dynamic–Successor 双预测器分解：用「一步物理 + 一步行为汇总」替代长程想象展开**

现有无监督 RL（如合并式 TD-JEPA 或 FB）通常用单个网络直接拟合 $(z,a,z_g)$ 到长期未来特征的映射，但在人形机器人在线学习中，每个动作都要在噪声很大的长期 TD 目标下重复学习其影响，样本效率极低。BeJEPA 将这一映射显式拆分为两个互补的预测器：目标无关的 Dynamic 预测器 $D_\nu(z_t, a_t) \approx z_{t+1}$ 专门学习一步物理转移，目标条件的 Successor 预测器 $S_\xi(z_t, z_g) \approx S^{\pi_g}(s_t)$ 专门学习从某状态出发的长期策略延续。

这种拆分带来两重结构性收益：一方面，物理规律与目标无关，任何目标下采集的交互数据都能复用给 Dynamic 提供直接的一步监督；另一方面，所有通向同一潜状态的前驱状态-动作对都能共享同一个 Successor 预测，且 Successor 的向量 Bellman 目标 $y_t^S = \operatorname{sg}[(1-\gamma_t)z_t + \gamma_t S_{\bar{\xi}}(z_{t+1}, z_b)]$ 直接用真实观测到的下一状态计算，无需在自举时查询策略网络。训练策略时，作者将两者按 Bellman 恒等式组合出动作价值：

$$
\widehat{Q}_g(z_t, a_t) = \big\langle (1-\gamma)z_t + \gamma S_\xi\!\big(D_\nu(z_t, a_t), z_g\big),\, z_g \big\rangle
$$

策略梯度沿着固定权重的 Successor 和 Dynamic 依次反向传播到当前动作——Successor 指明「下一状态往哪个潜空间方向变更好」，Dynamic 则把该潜空间方向翻译成具体的关节动作调整，全程只需一次一步物理预测和一次长期行为汇总，彻底避免了多步递归展开的误差累积。

**3. 分阶段联合表征学习与观测蒸馏：先立物理坐标、再塑行为几何，并桥接真机部署**

如果只靠 Successor 更新共享编码器 $E_\phi$，训练初期的笨拙策略会产生高度不稳定的长期目标，导致世界位置等关键特征塌缩或难以对齐；反过来，如果只靠 Dynamic 更新编码器，表征虽然局部物理可预测，却缺乏面向远距离目标的全局组织结构。BeJEPA 让两个预测器共同更新 $E_\phi$，并随训练进度对 Dynamic 损失权重 $\lambda_D$ 做余弦衰减（前 30M 转移保持 0.1，至 100M 转移衰减到 0.001），同时将编码器学习率从 $10^{-5}$ 衰减至 $10^{-7}$。实测梯度分析表明，早期 Dynamic 提供主导梯度（$G_D/G_S=2.63$）迅速建立可靠的物理坐标系，中期两者的编码器梯度余弦相似度持续上升至 0.226、共同塑造长期行为结构，后期则由 Successor 主导精细行为收敛。

为防止球面表征维度冗余并保留精细操作信息，表征损失额外加入了正交正则项 $\mathcal{L}_{\text{orth}}$ 与轻量级手腕读出头 $H_\zeta^w$（重建根部相对手腕位姿与速度）。此外，因为训练编码器使用了仿真器提供的特权全身运动学信息，作者引入独立的历史观测编码器 $E_\eta^{\text{obs}}(o_t)$，通过均方误差蒸馏拟合停止梯度后的 $E_\phi(s_t)$，使部署时的策略网络与在线 MPC 仅依赖本体感知、LiDAR/FAST-LIO 估计的根部位姿与近期历史即可运行。

**4. 基于 Dynamic 的在线潜空间 MPC 动作精修：消除时间滞后并支持推理期优先级切换**

后继特征优化的是未来折扣平均相似度，这在固定目标到达中非常合适，但在时间索引的动作跟踪中容易留下空间偏移与时间滞后（lag）。为此，BeJEPA 在推理期复用冻结的 Dynamic 集成模型作为局部物理模拟器，从历史观测嵌入 $\hat{z}_0 = \tilde{z}_t$ 出发，在策略输出的标称动作 $\bar{a}_k$ 上叠加有界残差 $\delta_k$（$\|\delta_k\|_\infty \le \epsilon$），在短视野 $H$ 内做基于梯度的潜空间模型预测控制：

$$
\mathcal{J}_t(\delta) = \sum_{k=0}^{H-1}\gamma^k\!\left[c_k(\hat{z}_{k+1}) + \lambda_a\|a_k - \bar{a}_k\|_2^2 + \lambda_\Delta\|a_k - a_{k-1}\|_2^2\right]
$$

其中每步代价 $c_k$ 同时衡量潜空间特征距离与几何读出误差（借助在分离潜向量上拟合的根部位姿读出头 $H_\zeta^\rho$ 与手腕读出头 $H_\zeta^w$ 显式计算位置、朝向与手腕误差），平滑项则保证精修动作与标称策略连续。针对根部世界坐标这类易过冲的低频分量，Root $xy$ 模式还引入了因果预测偏差滤波 $b_t$，用历史观测与预测残差的指数滑动平均按 $\beta^k$ 衰减补偿展开轨迹。只需在推理时调整代价权重、预测视野和允许调整的关节集合（全身或仅手臂手腕），同一套冻结权重即可在 Balanced、Root $xy$ 与 Wrist rotation 等不同执行优先级间自由切换。

### 损失函数 / 训练策略
- **世界模型联合损失**：$\mathcal{L}_{\text{world}} = \lambda_D \mathcal{L}_D + \mathcal{L}_S + \mathcal{L}_{\text{repr}}$，其中 $\mathcal{L}_D$ 为一步潜预测 MSE，$\mathcal{L}_S$ 为使用 EMA 目标网络 $S_{\bar{\xi}}$（$\tau=0.005$）的向量 TD 损失，$\mathcal{L}_{\text{repr}}$ 包含球面正交正则（权重 $10^{-4}$）与手腕位姿速度重建（权重 0.05）。
- **策略目标与先验正则**：Dynamic 与 Successor 各采用 2 成员集成，组合成 4 个价值估计后按悲观聚合 $\operatorname{Pess}_\kappa$（$\kappa=0.25$）取值；完整策略损失结合了条件动作先验判别器对应的 CPR Critic $C$（源自 2,000 条、约 4.78 小时的 LAFAN 与 SONIC/Bones 动作库）和物理执行惩罚对应的 AUX Critic $A$（力矩、平滑度、关节限位、足端打滑等），两者系数各为 0.005 并按目标价值幅度自适应缩放。
- **数据采集与目标重标注**：在 Isaac Sim 中以 4,096 个并行环境采集（回放池容量 $5.12\times 10^6$，batch size 4,096，$\gamma=0.98$）；一半环境跟踪 250 步移动参考轨迹，一半执行最长 3 m 位移与 $\pi$ 朝向变化的固定目标到达（30% 概率倒地初始化以学习起身）。Successor TD 训练保留采集目标 $z_b$；策略与 Critic 更新则以 80% 概率重标注目标，形成 $p_g = 0.20 p_{\text{behavior}} + 0.32 p_{\text{replay}} + 0.48 p_{\text{reference}}$ 的混合分布。核心部署模块（策略 + 历史编码器）仅 33.08M 参数，包含预测器与读出头的核心模型共 121.54M 参数。

## 实验关键数据

### 主实验
在 MuJoCo（50 Hz）中对 29 自由度 Unitree G1 进行 20 秒长程全身动作跟踪评测（保留所有大偏移轨迹以公平衡量世界坐标误差，不按传统协议剔除失败轨迹）：

| 方法 | AMASS $\text{MPJPE}_G\downarrow$ (mm) | AMASS $\text{MPJPE}_L\downarrow$ (mm) | AMASS Root err.$\downarrow$ | AMASS Wrist err.$\downarrow$ | LAFAN $\text{MPJPE}_G\downarrow$ (mm) | LAFAN $\text{MPJPE}_L\downarrow$ (mm) | LAFAN Root err.$\downarrow$ | LAFAN Wrist err.$\downarrow$ |
|------|------|------|------|------|------|------|------|------|
| BFM-Zero (world) | 573.4 | 97.1 | 0.801 | 32.4 | 797.1 | 89.3 | 1.020 | 25.8 |
| SONIC | 531.5 | **49.7** | 0.571 | **15.3** | 887.5 | 77.8 | 0.971 | 23.6 |
| Humanoid-GPT | 832.4 | 115.7 | 1.107 | 27.5 | 1433.1 | 127.9 | 1.720 | 29.7 |
| BeJEPA | 278.0 | 82.3 | 0.377 | 25.9 | 584.5 | 81.9 | 0.716 | 24.3 |
| BeJEPA-MPC (Balanced) | **219.5** | 63.9 | **0.255** | 16.3 | **543.8** | **75.3** | **0.639** | **20.1** |

注：Root err. 定义为 $e_{xy}+0.01 e_{\text{yaw}}$（米、度）；Wrist err. 定义为 $e_{\text{pos},L}+0.5 e_{\text{rot},L}$（厘米、度）。相比 BFM-Zero (world) 和 SONIC，BeJEPA-MPC (Balanced) 在 AMASS 上分别将全局 $\text{MPJPE}_G$ 降低 **61.7%** 与 **58.7%**，在 LAFAN 上分别降低 **31.8%** 与 **38.7%**；同时将平均有符号跟踪时间滞后在 AMASS 上从 94.8 ms 降至 **21.2 ms**，在 LAFAN 上从 97.2 ms 降至 **51.0 ms**。

### 消融实验
在固定世界目标到达任务上对比双预测器拆分及各预测器对编码器梯度的贡献：

| 配置 | Root $xy$ Min. (m)$\downarrow$ | Root $xy$ Mean (m)$\downarrow$ | Root yaw Min. ($^\circ$)$\downarrow$ | Root yaw Mean ($^\circ$)$\downarrow$ | 说明 |
|------|------|------|------|------|------|
| BFM-Zero (world) | 0.450 | 0.984 | 8.28 | 46.26 | 引入世界位姿输入的无监督 RL 基线 |
| Merged predictor | 0.666 | 1.348 | 6.41 | 35.81 | 等容量单一预测器直接拟合长期目标，误差最大 |
| Split, no Dynamic encoder gradient | 0.645 | 1.231 | 4.76 | 34.10 | 仅保留结构拆分，停止 Dynamic 更新编码器 |
| Split, no Successor encoder gradient | 0.221 | 0.885 | 3.19 | 25.41 | 仅由 Dynamic 更新编码器，长期收敛仍次于联合训练 |
| Dynamic-only MPC | 0.675 | 1.004 | 11.30 | 82.23 | 无策略网络、纯潜空间 MPC，远距离目标严重漂移 |
| BeJEPA (Full) | **0.159** | **0.642** | **2.47** | **24.02** | 联合更新编码器，位置与朝向误差全面最低 |

### 关键发现
- **Dynamic 奠基、Successor 塑形的双时间尺度机制成立**：停止 Dynamic 对编码器的梯度会使最小位置误差从 0.159 m 飙升至 0.645 m，说明早期物理监督是防止世界坐标特征丢失的关键；而仅靠 Dynamic 更新编码器时，均值位置误差仍高于完整版（0.885 m vs 0.642 m），证明 Successor 梯度对长期行为组织不可或缺。
- **Dynamic 仅适合作为局部物理模型**：无观测闭环下的开环展开测试（Appendix E.2）显示，Dynamic 的根部位姿读出在前约 8 步（160 ms）内保持局部准确，随后误差显著发散。这直接解释了为何 Dynamic-only MPC 在远目标上朝向均误差高达 $82.23^\circ$，也印证了「Dynamic 管局部 + Successor 管长期」分工的必要性。
- **潜空间同时解耦并保留了世界几何与全身姿态流形**：扣除各身体状态均值后的 PCA 显示，世界坐标 $x,y$ 主要沿前两主成分规则变化，第三主成分部分分离朝向；固定根部位姿后的 t-SNE 将爬行、跪姿、直立步态和表现性动作自然聚成邻域；线性探针显示 BeJEPA 在身体速度与根部高度上的线性可读性明显优于世界输入版 BFM-Zero。
- **真机与多姿态同步到达验证**：在站立、双臂平举、浅蹲三类位移+转向固定目标下，5 秒内同时满足位置 $\le 0.2$ m、朝向 $\le 15^\circ$、关节 RMS $\le 10^\circ$ 且保持 0.5 s 的达成率均达到 **100%**，且在环形目标测试中可独立控制行进方向与到达朝向。部署于搭载机载 LiDAR + FAST-LIO 的物理 Unitree G1 后，机器人成功展示了被踢扰动后两步回位、倒地自主起身以及跨姿态连续切换目标后准确返回地面初始标记。

## 亮点与洞察
- **用「一步物理 + 一步行为汇总」绕开世界模型的长视野误差魔咒**：传统世界模型要么靠长程 rollout 规划（误差累积），要么靠任务相关价值函数截断（无法零样本迁移）。BeJEPA 用目标无关的 Dynamic 承接当前动作，用目标条件的 Successor 直接给出无限视野期望特征，把长期规划压缩成两次前向传播，兼顾了可微策略优化与零样本目标泛化。
- **同一物理预测器在训练与推理期承担双重角色**：训练期 Dynamic 作为表征锚点解决无监督 RL 早期目标噪声大的痛点，并把 Successor 的潜空间梯度翻译成动作更新；推理期在不改任何参数的前提下，它又直接化身短视野潜空间 MPC 的动力学模型，一举消除后继特征优化带来的时间滞后，并支持按需切换根部或手腕精度优先级。
- **可迁移的设计思路**：这种「局部目标无关 Dynamics + 长期目标条件 Successor 共同塑造 JEPA 编码器、并对 Dynamics 权重做退火」的范式，可以直接迁移到灵巧手操作、四足/人形导航操作一体化等需要同时兼顾短时接触物理与长时空间目标的连续控制任务。

## 局限与展望
- **MPC 在高速运动段受限且带来额外计算开销**：Balanced 与 Root $xy$ 模式的在线 MPC 仅对平均平面速度 $\le 0.8$ m/s 的参考片段启用，高速段仍回退到基础策略网络；同时 MPC 需要在每步做 6–8 次短视野梯度更新，在真机高频率实时部署时仍需进一步压缩延迟或做蒸馏加速。
- **局部姿态精度与固定目标静止收敛仍有提升空间**：在 AMASS 上，纯策略 BeJEPA 的局部 $\text{MPJPE}_L$（82.3 mm）甚至 BeJEPA-MPC（63.9 mm）仍逊于专精轨迹模仿的 SONIC（49.7 mm），反映出世界位姿纠偏与局部姿态保真之间存在权衡；此外固定目标到达后的保持阶段仍存在轻微残余晃动（尤其在双臂平举姿态下），尚未做到完全静止锁定。
- **依赖外部定位与无显式环境感知**：当前真机部署依赖机载 LiDAR + FAST-LIO 提供世界坐标估计，且状态编码未纳入地形高度图或视觉障碍物感知，后续结合视觉/点云地形编码与交互物体状态，有望从平地世界锚定控制扩展到复杂非结构化场景的全身 loco-manipulation。

## 相关工作与启发
- **vs BFM-Zero / Meta Motivo**: 两者同样基于无监督强化学习与后继特征/FB 框架实现零样本人形控制，但 BFM-Zero 采用机身相对特征、忽略世界坐标，即便强行加入世界位姿输入也因单一长期预测目标噪声大而对齐较差；BeJEPA 通过 Dynamic–Successor 拆分与联合 JEPA 表征学习，将 AMASS 全局跟踪误差降低了 61.7%。
- **vs SONIC / Humanoid-GPT**: 这些大规模动作模仿基座模型在根部坐标系下的局部姿态跟踪精度极高（如 SONIC 的 AMASS $\text{MPJPE}_L$ 仅 49.7 mm），但强依赖连续参考序列接口，在长程跟踪发生漂移或面对孤立/突变目标时难以自主规划过渡步态；BeJEPA 原生支持孤立世界目标与突变指令，全局对齐优势明显，但局部高频动作细节仍有差距。
- **vs TD-JEPA / LeWorldModel / Dreamer**: TD-JEPA 在离线数据上用单一动作条件预测器学习潜空间后继特征，而 BeJEPA 面向在线人形控制将动作物理后果与状态延续解耦以应对非平稳早期策略；与依赖多步潜展开规划的 LeWorldModel 或任务奖励耦合的 Dreamer/TD-MPC2 相比，BeJEPA 既避免了长程展开漂移，又保持了无奖励预训练后的零样本目标迁移能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 JEPA 一步物理预测与后继特征长期汇总解耦并联合塑造表征，同时打通训练期无展开策略优化与推理期在线 MPC，构思非常完整。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20 秒长程双基准跟踪、详尽的梯度与架构消融、训练期梯度对齐动力学分析、潜空间几何探针以及 Unitree G1 真机闭环测试。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、数学推导严谨、附录实现与超参透明，主文与附录的实证链条环环相扣。
- 价值: ⭐⭐⭐⭐☆ 有效打通了人形机器人「局部姿态模仿」与「世界坐标目标控制」之间的长期断层，对通用具身行为基础模型有很强借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning](p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2026\] BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised Reinforcement Learning](../../ICLR2026/robotics/bfm-zero_a_promptable_behavioral_foundation_model_for_humanoid_control_using_uns.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[AAAI 2027\] CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation](../../AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon.md)

</div>

<!-- RELATED:END -->
