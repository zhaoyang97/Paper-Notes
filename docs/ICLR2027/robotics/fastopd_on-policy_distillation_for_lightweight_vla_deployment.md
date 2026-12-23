---
title: >-
  [论文解读] FastOPD: On-Policy Distillation for Lightweight VLA Deployment
description: >-
  [ICLR 2027][机器人][视觉-语言-动作模型] FastOPD 将单状态在线策略速度场蒸馏与任意区间自一致性约束结合，把 3B–6B 参数的大型 VLA/WAM 教师高效蒸馏到 451M 参数的少步流映射学生模型中，在 LIBERO 上仅用 2 步推理即可保留 $\pi_{0.5}$ 84% 的成功率并降低 78.1% 延迟，同时训练速度较常规在线策略蒸馏提升 5.7 倍。
tags:
  - "ICLR 2027"
  - "机器人"
  - "视觉-语言-动作模型"
  - "在线策略蒸馏"
  - "流映射"
  - "少步生成"
  - "机器人操作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/fastopd_on-policy_distillation_for_lightweight_vla_deployment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/fastopd_on-policy_distillation_for_lightweight_vla_deployment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FastOPD: On-Policy Distillation for Lightweight VLA Deployment

**会议**: ICLR 2027  
**arXiv**: [2610.02832](https://arxiv.org/abs/2610.02832)  
**OpenReview**: [https://openreview.net/forum?id=ccYdNI4WnD](https://openreview.net/forum?id=ccYdNI4WnD)  
**领域**: 机器人  
**关键词**: 视觉-语言-动作模型、在线策略蒸馏、流映射、少步生成、机器人操作  
**网页版**: [https://papernotes.org/ICLR2027/robotics/fastopd_on-policy_distillation_for_lightweight_vla_deployment/](https://papernotes.org/ICLR2027/robotics/fastopd_on-policy_distillation_for_lightweight_vla_deployment/)  

## 一句话总结
FastOPD 将单状态在线策略速度场蒸馏与任意区间自一致性约束结合，把 3B–6B 参数的大型 VLA/WAM 教师高效蒸馏到 451M 参数的少步流映射学生模型中，在 LIBERO 上仅用 2 步推理即可保留 $\pi_{0.5}$ 84% 的成功率并降低 78.1% 延迟，同时训练速度较常规在线策略蒸馏提升 5.7 倍。

## 研究背景与动机
近年来，机器人操控策略正向大规模基础模型演进，无论是 $\pi_{0.5}$、LingBot-VLA 等视觉-语言-动作模型（VLA），还是基于视频生成先验的世界动作模型（WAM，如 Fast-WAM、Cosmos Policy），都凭借 3B–6B 级参数量与海量多具身数据获得了出色的多任务泛化能力。然而，庞大的骨干网络与基于流匹配（flow matching）的多步迭代去噪（通常 10 步左右）带来了高昂的推理延迟，使这类基础策略难以在算力受限的真实机器人平台上实时部署。SmolVLA 等轻量化 VLA 虽然将参数压缩至 450M 左右，但仍需多步采样，且无法继承大型基础策略的操控先验。

通过知识蒸馏将大型教师策略迁移到紧凑学生模型是一条极具潜力的路径，其中在线策略蒸馏（On-Policy Distillation, OPD）在学生自身生成的轨迹上获取教师的稠密监督，能有效缓解离线蒸馏的分布偏移与误差累积。然而，将常规 OPD 直接套用到流模型或扩散策略时，存在严重的核心矛盾：为了监督学生轨迹，训练期间必须在每个去噪时间步上反复调用数十亿参数的教师模型，导致单次训练成本极高（如每千步耗时 9.51 小时）；与此同时，常规 OPD 仍沿用固定步数的多步离散化，无法同步压缩推理采样步数，也不能灵活支持 1–2 步极速控制。

本文的切入角度是透过在线策略蒸馏的视角重新审视少步流映射（flow map）模型：既然流映射在对角线上的瞬时速度与底层概率流 ODE 的速度场一致，教师监督就无需铺满整条去噪轨迹，只需锚定在单次跳跃采样的在线状态上，再借助区间自一致性将局部速度知识传播到任意有限跨度的少步转移。**核心 idea：提出 FastOPD，通过单状态在线策略流映射蒸馏（OPFD）与任意区间中点自一致性（SC）联合优化，在无需对抗训练或高阶导数的前提下，同时实现基础 VLA/WAM 策略的参数轻量化与 1–2 步快速采样，并在理论上证明学生可隐式恢复理想少步教师分布。**

## 方法详解

### 整体框架
FastOPD 以冻结的轻量级视觉-语言骨干（SmolVLA）搭配可微调的轻量动作专家为基础，引入双时间投影层构建任意步流映射学生，将大型预训练教师（VLA 或 WAM）的速度场知识蒸馏到紧凑学生模型中。在每次训练迭代中，输入观测与指令条件及随机噪声后，系统并行执行两条监督分支：一条通过单次流映射跳跃采样一个在线策略状态，仅在该单一时间步上查询冻结教师的速度场；另一条在随机采样的有限时间区间上构造中点两步转移目标，用自一致性将对角线上的局部教师速度传播到任意跨度的少步跳跃。推理阶段，学生模型可按均匀时间表以任意指定步数（1、2、4 或 10 步）直接从高斯噪声积分生成动作块。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测与指令条件 + 初始噪声"] --> B["双时间流映射动作专家<br/>独立编码 s 与 t 并经投影融合"]
    B --> C["单状态在线策略流映射蒸馏<br/>单跳采样状态并对齐教师瞬时速度"]
    B --> D["任意区间中点自一致性<br/>两段对角线速度监督直接跨步转移"]
    C --> E["联合目标优化学生参数"]
    D --> E
    E --> F["任意少步实时推理<br/>1–2 步输出机器人动作块"]
```

### 关键设计

**1. 双时间流映射动作专家：在轻量 VLA 中参数化任意跨度状态转移**

基础轻量策略（如 SmolVLA）只学习单时间步的瞬时速度场，推理时必须依赖多步欧拉积分才能保证动作精度。FastOPD 将学生动作专家改造为两时间变量的流映射模型，直接参数化从源时间 $s$ 到目标时间 $t$ 的状态转移 $\bm{f}_\theta(\bm{x}, s, t) = \bm{x} + (t - s)\bm{u}_\theta(\bm{x}, s, t)$。该形式天然满足边界条件 $\bm{f}_\theta(\bm{x}, s, s) = \bm{x}$，且当起止时间重合时，对角线输出 $\bm{v}_\theta(\bm{x}, t) := \bm{u}_\theta(\bm{x}, t, t)$ 严格对应底层概率流 ODE 的瞬时速度场。

在具体架构上，FastOPD 冻结 SmolVLA 的视觉-语言骨干以保留高效的多模态编码，仅微调动作专家及其投影头；对于新增的双时间条件，分别对 $s$ 和 $t$ 使用固定正弦位置编码，再通过一个随机初始化的轻量级时间投影层 $\psi(\cdot)$ 融合后注入动作专家（仅增加约 1M 参数，总量 451M）。这一设计使同一套轻量网络同时具备「对角线瞬时速度估计」与「非对角线大跨度跳跃」两种能力，为后续单状态蒸馏与任意步推理奠定结构基础。

**2. 单状态在线策略流映射蒸馏（OPFD）：将教师评估开销从全轨迹压缩至单步**

常规扩散/流模型的在线策略蒸馏（如 DiffusionOPD）必须完整展开学生的多步去噪轨迹，并在沿途每个时间步上都用大型教师计算一次速度场，面对 3B–6B 级 VLA/WAM 教师时训练极其缓慢。FastOPD 利用流映射的大跨度跳跃能力，直接从高斯噪声出发做一次带梯度截断（stop-gradient）的前向跳跃 $\tilde{\bm{x}}_\tau = \mathrm{sg}[\bm{f}_\theta(\bm{x}_1, 1, \tau)]$，一步抵达学生自身策略诱导的在线边际状态，并只在这个单一采样时间步 $\tau$ 上查询教师速度场。

作者在 Proposition 1 中证明，当学生对角线速度与教师速度分别驱动共享扩散系数的反向 SDE 单步 Euler–Maruyama 转移核时，两者一步转移分布的逆向 KL 散度等价于加权速度回归误差。由此得到实用化的单状态在线策略流映射蒸馏损失（实践中参考 DiffusionOPD 将权重置 1）：

$$\mathcal{L}_{\text{OPFD}}(\theta) = \mathbb{E}_{c, \tau \sim p(\tau)} \mathbb{E}_{\tilde{\bm{x}}_\tau \sim p_\theta} \Big[ \big\| \bm{v}_\theta(\tilde{\bm{x}}_\tau, \tau \mid c) - \bm{v}_\phi(\tilde{\bm{x}}_\tau, \tau \mid c) \big\|_2^2 \Big]$$

由于每条轨迹仅需评估一次教师前向传播，且监督完全发生在学生当前策略访问的状态分布上，该方法既消除了离线蒸馏的分布偏移，又把训练速度提升了 5.7 倍；同时它只依赖教师的速度场接口，因此可无缝适配不同架构与预训练范式的 VLA 及 WAM 教师。

**3. 任意区间中点自一致性（SC）：把局部速度监督传播为全局少步流映射**

仅靠 OPFD 只能对齐学生在对角线（$s=t$）上的瞬时速度，无法教会模型在非对角线区间 $(s, t)$ 上一步跨越长距离，因而 1–2 步推理性能会严重退化。FastOPD 引入改进的有限区间自一致性约束：对随机采样的区间 $s > t$ 及其中点 $m = (s+t)/2$，从数据插值状态 $\bm{x}_s$ 出发，先用学生对角线速度前推至中点 $\hat{\bm{x}}_m = \bm{x}_s + (m-s)\,\mathrm{sg}[\bm{v}_\theta(\bm{x}_s, s)]$，再要求直接从 $s$ 跳到 $t$ 的平均速度 $\bm{u}_\theta(\bm{x}_s, s, t)$ 与两段子区间对角线速度的均值保持一致：

$$\mathcal{L}_{\text{SC}}(\theta) = \mathbb{E}_{c, s, t, \bm{x}} \left[ \left\| \bm{u}_\theta(\bm{x}_s, s, t \mid c) - \frac{1}{2}\Big(\mathrm{sg}\big[\bm{v}_\theta(\bm{x}_s, s \mid c)\big] + \mathrm{sg}\big[\bm{v}_\theta(\hat{\bm{x}}_m, m \mid c)\big]\Big) \right\|_2^2 \right]$$

与原始 Shortcut Models 用两个短区间流映射拼接不同，FastOPD 刻意用两段对角线瞬时速度构造自举目标，使自一致性目标在每一个区间上都直接锚定到受 OPFD 教师监督的对角线量上。相比 iMF 需要计算昂贵的 Jacobian–Vector Product（JVP），或 DMD 需要维护对抗式假分数评论网络，该机制只需普通一阶前向传播即可稳定收敛。作者在 Proposition 2 与 Theorem 1 中进一步证明：在教师速度场满足 Lipschitz 连续及密度比有界条件下，学生终端采样分布与理想少步教师快捷模型分布之间的 Wasserstein-2 距离受总损失平方根上界控制，即 $W_2(p_\theta, p_\phi) \le C\sqrt{\mathcal{L}_{\text{FastOPD}}}$，从理论上保证了无需显式构造教师流映射即可恢复其少步分布。

### 损失函数 / 训练策略
总训练目标为自一致性损失与单状态在线策略蒸馏损失的加权和：

$$\mathcal{L}_{\text{FastOPD}}(\theta) = \mathcal{L}_{\text{SC}}(\theta) + \lambda \mathcal{L}_{\text{OPFD}}(\theta)$$

超参数仅引入单个权重 $\lambda$（LIBERO 与 RoboTwin 2.0 设为 $0.1$，真实机器人设为 $1.0$）。优化器采用 AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减 $10^{-10}$，梯度裁剪 $10.0$）配合余弦学习率调度（仿真 $1\times 10^{-4}$，真机 $2\times 10^{-5}$）。时间采样分布 $p$ 在 LIBERO、LingBot-VLA 与真机上采用 $\text{Beta}(1.5, 1)$，在 Fast-WAM 蒸馏时沿用其 shifted uniform 变换（$s=5$）。训练全程冻结学生 VLM 骨干，在 LIBERO（10K 步，batch 64）与 RoboTwin 2.0（50K 步，batch 128）上从行为克隆或常规 OPD 预热检查点出发即可高效收敛。

## 实验关键数据

### 主实验
在 LIBERO（40 个单臂操控任务，每任务 50 次试验）和 RoboTwin 2.0（50 个双臂操控任务，涵盖 unseen clean 与重度随机化场景，每设定 2,500 回合）上，FastOPD 与基础学生 SmolVLA 及代表性少步蒸馏基线（DMD、CTM、iMF）的对比结果如下。

| 基准与方法 | 参数量 | 推理步数 (NFE) | 平均成功率 (%) | 推理延迟 (ms) | 说明 |
|------------|--------|----------------|----------------|---------------|------|
| **LIBERO** — $\pi_{0.5}$ (Teacher) | 3.3B | 10 | 97.5 | 301 | 7.3× 更大教师 |
| **LIBERO** — SmolVLA (Base) | 450M | 1 / 2 / 10 | 69.1 / 71.4 / 71.6 | 49 / 65 / 193 | 原始轻量化学生 |
| **LIBERO** — DMD | 450M | 1 | 73.1 | – | 单步分布匹配蒸馏 |
| **LIBERO** — CTM | 451M | 1 / 2 | 69.2 / 68.4 | – | 一致性轨迹蒸馏 |
| **LIBERO** — iMF | 451M | 1 / 2 | 63.9 / 72.2 | – | 改进平均流蒸馏 |
| **LIBERO** — **FastOPD (Ours)** | **451M** | **1 / 2 / 4 / 10** | **77.3 / 81.8 / 80.3 / 79.0** | **50 / 66 / 98 / 193** | **2 步保留教师 84% 性能，延迟降 78.1%** |
| **RoboTwin 2.0** — LingBot-VLA (Teacher) | 4.2B | 10 | 85.8 | 571 | VLA 教师（Clean 86.8 / Rand 84.9） |
| **RoboTwin 2.0** — Fast-WAM (Teacher) | 6.0B | 10 | 91.9 | 503 | 视频生成底座 WAM 教师 |
| **RoboTwin 2.0** — SmolVLA (Base) | 450M | 1 / 2 / 10 | 35.3 / 55.6 / 60.4 | 56 / 72 / 199 | 单步严重退化 |
| **RoboTwin 2.0** — DMD / CTM / iMF | 450–451M | 1 | 32.3 / 15.6 / 42.8 | – | 少步基线在双臂场景较弱 |
| **RoboTwin 2.0** — **FastOPD (LingBot)** | **451M** | **1 / 2 / 4 / 10** | **51.2 / 57.7 / 59.9 / 58.2** | **57 / 74 / 106 / 202** | **1 步 +15.9 pp，较教师提速 10.0×** |
| **RoboTwin 2.0** — **FastOPD (Fast-WAM)** | **451M** | **1 / 2 / 4 / 10** | **50.5 / 56.3 / 58.8 / 58.9** | **57 / 74 / 106 / 202** | **1 步 +15.2 pp，验证跨模态 WAM 蒸馏** |

在真实机器人（YAM 双臂机械臂右臂，pnp-plate 抓取放球任务，50 回合严格对齐初始物体位姿）中，以 5B 参数的 MolmoAct2 为教师，4 步 FastOPD 取得 **50%** 成功率，不仅高出同步数 SmolVLA（42%）8 个百分点，也超过 10 步 SmolVLA（44%），同时将任务平均完成时间从 19.32 s 缩短至 17.38 s（真机端含 HTTP 通信的推理延迟仅 120 ms，教师为 300–450 ms）。

### 消融实验
在 LIBERO 上对损失项、初始化方式与超参数 $\lambda$ 的系统消融结果如下：

| 消融维度与配置 | 1-step (%) | 2-step (%) | 4-step (%) | 10-step (%) | 说明 |
|----------------|------------|------------|------------|-------------|------|
| **损失项** — Base (FM init.) | 69.1 | 71.4 | 72.8 | 71.6 | 行为克隆基线 |
| **损失项** — SC only | 14.5 | 15.7 | 17.8 | 16.8 | 缺少教师锚定直接坍塌 |
| **损失项** — OPFD only | 25.0 | 52.6 | 64.0 | 74.7 | 仅对齐对角线，少步严重退化 |
| **损失项** — FastOPD (SC + OPFD) | 77.3 | 81.8 | 80.3 | 79.0 | 两项互补，少步与多步全面提升 |
| **初始化** — OPD init. (5K 步) | 72.7 | 78.2 | 44.2 | 78.6 | 固定 10 步离散化致 4 步掉点 |
| **初始化** — OPD init. + FastOPD | 80.5 | 83.0 | 82.2 | 81.7 | 修复离散化断层并刷新最佳成绩 |
| **权重 $\lambda$** — $\lambda = 1.0$ | 77.9 | 82.0 | 83.6 | 82.1 | 偏重教师对齐，多步略优 |
| **权重 $\lambda$** — $\lambda = 0.5$ | 79.3 | 82.9 | 84.2 | 84.1 | 综合表现均衡，4 步达 84.2% |
| **权重 $\lambda$** — $\lambda = 0.1$ | 80.5 | 83.0 | 82.2 | 81.7 | 少步（1–2 步）表现最佳 |
| **权重 $\lambda$** — $\lambda = 0.01$ | 53.0 | 52.6 | 52.9 | 52.0 | 锚定过弱导致明显退化 |

### 关键发现
- **OPFD 与 SC 缺一不可**：仅用 SC 会因为无外部锚点在 18% 以下全面崩溃；仅用 OPFD 虽然在 10 步能超过基线（74.7% vs 71.6%），但 1 步成功率跌至 25.0%，证明必须靠 SC 将对角线监督外推至有限区间。
- **训练效率大幅领先常规 OPD**：常规逐布 OPD（DiffusionOPD）每千步需 9.51 小时，而 FastOPD 仅需 1.43 小时；在 LIBERO 上达到约 78%–79% 的 1 步成功率，FastOPD 仅需 10 小时，常规 OPD 约需 57 小时，实现 **5.7×** 加速。
- **初始化兼容且可修复离散化缺陷**：在传统 OPD 预热学生上叠加 FastOPD 不仅可将 2 步成功率推至 83.0%，还彻底修复了 OPD 学生在 4 步处的异常掉点（44.2% → 82.2%）。
- **超参敏感区间明确且继承重规划习惯**：$\lambda \in [0.1, 0.5]$ 区间内表现稳健，过小（$0.01$）会失锚；在动作执行步数 $K$ 的消融中，学生与教师 $\pi_{0.5}$ 均在 $K=10$ 时最优，说明学生自然继承了教师的重规划频率偏好。

## 亮点与洞察
- **单状态跳跃 + 对角线锚定的巧妙组合**：利用流映射自身一步从噪声跳到任意时间步的能力构造在线状态，并刻意用对角线瞬时速度而非短区间流映射构造中点自一致性目标，让教师监督与自举目标在数学上严丝合缝，同时省去全轨迹教师推理开销。
- **兼顾模型容量与采样步数的双重压缩**：现有轻量化 VLA 与少步蒸馏往往各自为战，本文首次在 VLA 场景下通过单一简洁的一阶目标（无需 JVP、无需对抗评论网络、无 EMA 复杂调度）同时打通「大模型→小模型」与「多步→1–2 步」。
- **架构无关的跨范式蒸馏潜力**：由于 OPFD 仅查询教师在动作空间的速度场，FastOPD 可以把基于视频生成底座的 6B 世界动作模型（Fast-WAM）蒸馏进 451M 的纯 VLA 学生中；这一「单状态在线锚定 + 中点自一致性」思路可直接迁移到任意条件流匹配任务（如语音、视频或科学仿真中的大模型压缩）。

## 局限与展望
- **多步上限与复杂双臂任务的容量瓶颈**：在 50 任务的 RoboTwin 2.0 上，FastOPD 虽然在 1–2 步大幅领先基线，但在 4 步与 10 步略低于基础 SmolVLA（58.2% vs 60.4%），且与教师（85.8% / 91.9%）仍有较大差距，表明当任务极度复杂时，冻结的 450M VLM 骨干本身构成表达瓶颈。
- **真机评估任务覆盖较窄**：尽管真机数据集包含 4 类任务共 424 条演示，但最终物理部署评测仅在单一固定物体和指令的 `pnp-plate` 上进行，且实验只报告单随机种子结果，在长时域多阶段或跨物体泛化真机场景上的鲁棒性仍有待验证。
- **改进方向**：未来可探索联合微调学生视觉-语言骨干（或加入中间层表征对齐）以突破轻量主干的容量天花板，并结合异步动作块混合（async chunk blending）进一步释放少步流映射在高频闭环真机控制中的延迟优势。

## 相关工作与启发
- **vs DiffusionOPD / Flow-OPD**：它们在完整去噪轨迹的每一步查询教师速度场，虽然提供稠密在线监督，但面对 3B–6B VLA 教师时训练成本过高；FastOPD 将教师查询压缩至单次流映射跳跃状态，并靠自一致性补全跨步动力学，训练提速 5.7× 且原生支持 1–2 步采样。
- **vs SnapFlow / Shortcut Models**：SnapFlow 同样用两步欧拉中点构造目标，但它是仅锚定真实数据流匹配、且只约束 $1 \to 0$ 固定区间的自蒸馏方法；FastOPD 改由大型教师通过 OPFD 锚定，并将一致性推广到任意区间 $(s, t)$，因而既能跨模型迁移基础策略能力，又能任意步推理。
- **vs CTM / DMD / iMF**：CTM 依赖 EMA 目标网络与教师 ODE 积分，DMD 需要交替训练假分数评论网络且限于单步，iMF 依赖高开销的 JVP 计算；FastOPD 仅需标准一阶反向传播，在 LIBERO 与 RoboTwin 2.0 的几乎所有步数下都显著更稳定、成功率更高。
- **vs VLA-OPD**：同期工作 VLA-OPD 侧重用专家在线策略蒸馏提升同规模策略性能，而 FastOPD 聚焦于将大型基础策略压缩为可实时部署的轻量少步学生。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将单状态在线策略蒸馏与对角线锚定的区间自一致性结合，在 VLA/WAM 轻量化与少步生成上给出优雅且有理论支撑的统一方案。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 LIBERO、RoboTwin 2.0（含 VLA 与 WAM 教师）及真实机械臂部署，消融扎实，但真机评测任务单一且仿真为单种子运行。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰，方法推导与定理证明完备，图表与附录复现细节详尽。
- 价值: ⭐⭐⭐⭐⭐ 直接击中大型基础 VLA/WAM 难以实时上机的核心痛点，训练与推理双重提速，工程落地价值高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] SwiftVLA: Unlocking Spatiotemporal Dynamics for Lightweight VLA Models at Minimal Overhead](../../CVPR2026/robotics/swiftvla_unlocking_spatiotemporal_dynamics_for_lightweight_vla_models_at_minimal.md)
- [\[ICLR 2027\] Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning](residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] Video Prediction Policy 2: Predict Better, Act Better](video_prediction_policy_2_predict_better_act_better.md)
- [\[ICLR 2027\] Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining](beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai.md)

</div>

<!-- RELATED:END -->
