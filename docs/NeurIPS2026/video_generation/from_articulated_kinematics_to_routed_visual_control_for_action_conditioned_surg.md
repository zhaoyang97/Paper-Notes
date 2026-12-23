---
title: "From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation"
date: 2026-10-30
description: "NeurIPS 2026 论文 KVLR 笔记：提出运动学到视觉提升与分层路由范式，将手术机器人低维关节运动学转化为像平面动作场，并自适应分配模态与运动尺度计算，实现高保真度、强动作忠实度与高效的手术视频生成。"
tags:
  - 视频生成
  - 手术机器人
  - 动作条件生成
  - 扩散模型
  - 混合专家系统
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation

**会议**: NeurIPS 2026  
**arXiv**: [2605.08712](https://arxiv.org/abs/2605.08712)  
**项目**: [https://arlo0o.github.io/KVLR-project/](https://arlo0o.github.io/KVLR-project/)  
**领域**: 视频生成  
**关键词**: 手术视频生成、关节运动学、像平面动作场、分层路由、动作自适应高效生成  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/](https://papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/)  

## 一句话总结
针对手术机器人动作条件视频生成中低维关节控制与高维图像空间演化失配的难题，KVLR 提出将低维关节运动学升维为五模态像素对齐的运动学到视觉动作场（KVA-Field），并通过物理模态与运动尺度双层路由动态分配条件计算，结合运动学先验正则化与稀疏蒸馏，在显著降低延迟的同时大幅提升了动作忠实度与视觉保真度。

## 研究背景与动机
在机器人辅助微创手术中，动作条件手术视频生成正在成为手术技能模拟培训、离线策略学习验证与反事实“What-if”情景演练的核心赋能工具。给定初始参考图像、手术指令文本与预定的机械臂控制轨迹，模型需要合成具有严格物理因果一致性且视觉高度逼真的连续手术器械与软组织形变视频。然而，当前主流视频生成扩散模型通常依赖文本提示词或粗粒度轨迹，难以精准约束复杂的多关节器械开合、腕部俯仰与高频穿刺接触；而依赖深度图、全景分割或光流图等稠密视觉引导的方法，在真实手术场景中获取代价极高且在推理部署时无法实时获得。

这背后的核心矛盾在于：机器人端输入的是极其稀疏、低维度的关节运动学控制向量（仅由末端平移、旋转与关节开合角构成），而生成网络必须精准驱动具有高维异构动力学特性的像素空间演化。传统方案若直接将运动学向量平铺注入扩散网络，生成模型必须在同一个参数分支中同时隐式拟合空间反投影对齐与复杂物理映射，导致器械发生严重的形变伪影、轨迹漂移或动作滞后；且在整个时空图像中无差别施加均一的条件计算，忽视了静态背景与高动态器械尖端在物理需求上的巨大方差。

本文的切入角度是：解耦空间几何对齐与条件特征建模两个过程，借助相机投影显式将离散运动学提升至像平面动作场，并在网络内部根据异构物理要素与运动剧烈程度自适应调度专家计算。**核心 idea：将低维关节运动学提升为像素对齐的五模态物理动作场（KVA-Field），采用“物理模态-运动尺度”双层分层路由机制动态分配条件容量，并以运动学先验正则化约束专家负载平衡与时序一致性，同时利用路由稀疏性构建动作感知的高效生成路径。**

## 方法详解

### 整体框架
KVLR 的整体架构以预训练 DiT 扩散骨干为基础，采用两阶段渐进式条件注入流程。系统接收参考帧图像 $I^{\mathrm{ref}}$、文本描述 $y$ 以及手术机器人关节控制序列 $\mathbf{a}_{1:T}$。整个处理流线分为四个串行协同阶段：首先，通过几何反投影将稀疏关节状态升维为 9 通道的像平面运动学到视觉动作场（KVA-Field）；其次，基于共享动作编码特征，执行物理模态（Tier-1）与局部运动尺度（Tier-2）的双层分层路由；接着，在运动学自适应负载平衡（KP-ALB）、时空路由一致性（SRC）及容量预测器（CP）的正则化约束下，将路由融合后的动作特征零初始化注入 DiT 骨干；最后，基于路由计算派生的显著性得分，支持学生模型的动作感知蒸馏与稀疏缓存加速推理。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: 参考图像 / 文本提示 / 关节动作 a1:T"] --> B["KVA-Field 动作场构建<br/>9通道像平面语义/深度/旋转/速度/加速度"]
    B --> C["双层分层路由<br/>Tier-1 模态选择 + Tier-2 尺度专家匹配"]
    C --> D["运动学先验正则化<br/>KP-ALB物理能量平衡 + SRC时空一致性"]
    D --> E["零初始化残差注入<br/>条件特征注入DiT视频生成主干"]
    E --> F["动作自适应高效生成<br/>动作感知蒸馏 + 显著性驱动稀疏缓存"]
    F --> G["输出: 动作对齐的高保真手术视频"]
```

### 关键设计

**1. KVA-Field 动作场构建：显式解耦空间几何对齐与物理表征**

针对低维关节运动学与密集像素演化之间的表征断层，KVLR 避免让扩散骨干隐式拟合复杂的逆投影与空间绑定，而是构建了一个像素级对齐的 9 通道运动学到视觉动作场 $K_t \in \mathbb{R}^{H \times W \times 9}$。手术器械被建模为由轴柄（Shaft）、腕部（Wrist）及左/右夹爪（Grippers）构成的多刚体结构，在时刻 $t$ 的控制状态定义为 $a_t = [p_t, r_t, q_t^{\mathrm{sw}}, q_t^{\mathrm{lg}}, q_t^{\mathrm{rg}}] \in \mathbb{R}^9$。模型结合内参投影将该几何状态光栅化，在每个像平面坐标 $(h, w)$ 上精确分解为五个解耦的物理模态：
$$K_t(h, w) = [s_t(h, w), d_t(h, w), \rho_t(h, w), v_t(h, w), \alpha_t(h, w)]$$
其中 $s_t \in \mathbb{R}^3$ 表示三个器械部件的语义通道，$d_t \in \mathbb{R}$ 为渲染视差深度，$\rho_t \in \mathbb{R}$ 为局部旋转方向描述符，$v_t \in \mathbb{R}^3$ 为相邻状态在像平面的投影速度，$\alpha_t \in \mathbb{R}$ 为加速度模长。将动力学变量 $v_t$ 与 $\alpha_t$ 显式纳入通道，使生成网络在每一点都直接获知器械“在何处、朝何方、如何动”，从根本上将扩散网络的学习负担从“几何空间寻址”降维为纯粹的“条件纹理与形变渲染”。

**2. 双层分层路由：模态特化与运动尺度自适应计算分配**

在构建了统一的物理动作场后，若直接施加稠密卷积或均一的全模态网络，不仅参数开销大，且容易导致不同模态间梯度的相互干扰。为此，KVLR 提出了两级层次化混合专家（MoE）结构：
- **Tier-1 跨模态路由**：外层包含 5 个模态专属专家 $\mathcal{E}_{\mathrm{mod}} = \{E_i\}_{i=1}^5$，每个专家被结构性约束仅处理其对应的通道切片。外层门控网络 $G_{\mathrm{outer}}$ 融合全图池化后的全局动作特征与扩散时间步嵌入 $\tau(t)$，通过 Softmax 输出 5 个模态的概率分布，采用 Top-$k$（默认 $k=2$）稀疏选路。
- **Tier-2 模态内运动尺度路由**：在每个激活的模态专家内部，针对手术器械微观精细操作与宏观大范围平移并存的特性，设计了 3 类具有不同感受野特性的子专家，由内层门控 $G_{\mathrm{inner}}$ 实施逐 token 的 Top-1 选择：
  1. *精细微操子专家*（Fine Manipulation）：由 $1\times 1$ 与空洞 $3\times 3$ 卷积组成，专门捕获打结、微血管钳夹等局部高频形变；
  2. *大范围传输子专家*（Transport Motion）：利用 $7\times 7$ 深度可分离大核卷积与全局上下文池化，建模器械快速摆动与大幅度位移；
  3. *恒等跳跃子专家*（Skip）：提供零计算开销的恒等映射通道，专供静止背景及未发生器械交互的无形变区域。

**3. 运动学先验正则化：物理引导的负载均衡与时序平滑**

传统 MoE 采用的均一均匀负载平衡损失会严重破坏手术动作的物理本质，因为手术视频在时空上具有极强的物理异构性（器械静止时语义占优，腕部旋转时姿态占优，穿刺进针时速度与加速度占优）。KVLR 创新性地引入物理能量先验，指导路由权重的合理分配：
首先，在每个空间 token $u$ 上提取各物理通道的幅值能量，并在整图上归一化得到第 $i$ 模态的物理信号强度 $\pi_i(K_t)$。定义实际路由负载为选中频率与平均软权重的乘积 $\ell_i = f_i P_i$，建立运动学自适应负载平衡损失（KP-ALB）：
$$\mathcal{L}_{\mathrm{KP\text{-}ALB}} = \sum_{i \in \mathcal{M}} \left(\ell_i - \pi_i(K_t)\right)^2$$
此外，为防止不同帧间专家切换导致画面闪烁，提出局部于器械区域的时空路由一致性损失（SRC）：
$$\mathcal{L}_{\mathrm{SRC}} = \frac{1}{T-1} \sum_{t=1}^{T-1} \sum_{h, w} M_{\mathrm{tool}}^{(t)}(h, w) \, \left\|R_t(h, w) - R_{t-1}(h, w)\right\|_2^2$$
其中 $M_{\mathrm{tool}}^{(t)}$ 为器械二值掩码，$R_t$ 为连续路由分布。结合一个轻量级的 1x1 卷积容量预测器损失 $\mathcal{L}_{\mathrm{CP}}$（采用 BCE 监督），避免推理时必须前向完整路由网络的开销，使动态选路达到 $\mathcal{O}(1)$ 复杂度。

**4. 动作自适应高效生成：蒸馏与显著性稀疏计算协同**

分层路由天然揭示了条件计算的空间与时间稀疏性。为了将这一特性转化为端到端推理加速，KVLR 设计了兼顾质量与吞吐的高效变体 KVLR-fast：
- *动作感知蒸馏*：将 50 步全量教师模型蒸馏为仅需 4 步采样的轻量学生模型。除了常规预测均方误差 $\mathcal{L}_{\mathrm{pred}}$，还施加路由 KL 散度 $\mathcal{L}_{\mathrm{route}}$ 与中间控制特征对齐 $\mathcal{L}_{\mathrm{ctrl}}$，确保少步采样下动作控制策略不漂移。
- *显著性驱动执行与时序缓存*：为每个 token 计算显著性评分：
  $$s(u) = w_m e_{\mathrm{motion}}(u) + w_t m_{\mathrm{tool}}(u) + w_r c_{\mathrm{route}}(u) + w_f q_{\mathrm{fine}}(u) - w_s p_{\mathrm{skip}}(u)$$
  依据预算阈值将 tokens 划分为三个模式：Top 20% 高显著性 tokens 执行全量条件更新；随后 30% 中显著性 tokens 复用路由结构仅重算残差适配；其余 50% 低显著性区域直接复用上一帧缓存的控制残差。配合帧级动态刷新周期，在几乎无损精度的前提下将端到端计算开销大幅削减。

### 损失函数 / 训练策略
模型总优化目标结合了基于流匹配（Flow Matching）的生成损失与三项运动学先验损失：
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Flow}} + \lambda_1 \mathcal{L}_{\mathrm{KP\text{-}ALB}} + \lambda_2 \mathcal{L}_{\mathrm{SRC}} + \lambda_3 \mathcal{L}_{\mathrm{CP}} + \lambda_{\mathrm{sub}} \mathcal{L}_{\mathrm{sub}}$$
超参数设置为 $\lambda_1 = 0.01$、$\lambda_2 = 0.005$、$\lambda_3 = 0.01$、$\lambda_{\mathrm{sub}} = 0.005$。训练采用两阶段递进机制：第一阶段以文本条件预热适应手术视觉分布；第二阶段加入关节动作与先验正则化共同微调。外层门控采用三阶段退火容量调度（前 40% 步数全软融合，40%~75% 线性退火过渡，最后 25% 切换为完全稀疏 Top-2 路由）。对于蒸馏变体，引入预算惩罚 $\mathcal{L}_{\mathrm{budget}}$ 与跨帧平滑 $\mathcal{L}_{\mathrm{temp}}$，在 24 张 NVIDIA H20 GPU 上完成联合收敛。

## 实验关键数据

### 主实验
实验在全新构建的 KASA 基准（1,047 场景，105,175 帧）上评估。动作忠实度采用独立的 Grounded SAM 提取生成器械掩码，计算倒角距离（CD ↓）、时序交并比（TI ↑）与面积闪烁率（AF ↓）；视觉保真度汇报 PSNR、SSIM、FID 与 FVD。下表汇总了代表性基线与本文方法的评测对比：

| 方法 | 类别 | 打结 (Knotting) CD ↓ / FID ↓ | 针握持 (NeedleGrasping) CD ↓ / FID ↓ | 穿刺 (NeedlePuncture) CD ↓ / FID ↓ | 平均延迟 (576×1024) |
|---|---|---|---|---|---|
| Wan-2.2 | 纯文本条件 | 169.35 / 45.30 | 135.80 / 48.20 | 98.15 / 40.10 | 11.85 s |
| OpenSora-2.0 | 纯文本条件 | 173.42 / 47.50 | 140.56 / 50.40 | 102.67 / 42.30 | - |
| Cosmos-H-Surgical* | 原始动作矢量注入 | 120.21 / 24.46 | 95.51 / 25.87 | 68.24 / 19.72 | 4.32 s |
| SurgSora† | 密集视觉条件 (深度/流) | 119.50 / 24.15 | 94.80 / 25.40 | 67.50 / 19.35 | 18.25 s |
| OpenSora-2.0† | 密集视觉条件 (深度/流) | 113.80 / 16.80 | 91.10 / 18.95 | 61.40 / 12.90 | 25.60 s |
| **KVLR (Ours)** | 动作场升维 + 分层路由 | **110.57** / **14.78** | **89.22** / **16.60** | **60.90** / **11.75** | 23.39 s |
| **KVLR-fast (Ours)** | 蒸馏 + 显著性稀疏缓存 | **114.32** / **18.25** | **91.85** / **20.15** | **63.45** / **14.60** | **1.88 s** |

*(注：* 表示 ControlNet 式原始运动学向量注入；† 表示依赖推理时难以获取的密集深度/语义/光流图输入)*

### 消融实验
在等参数量（~12.06B）条件下对架构模块的逐步拆解消融实验，以及运动学先验损失有效性验证如下：

| 配置 | 参数量 | CD ↓ | TI ↑ | FID ↓ | PSNR ↑ | 延迟 (s) ↓ | 说明 |
|---|---|---|---|---|---|---|---|
| Text-only 基线 | 11.00B | 138.88 | 0.57 | 93.31 | 12.80 | 4.59 | 缺乏动作显式对齐 |
| + 原始动作矢量直连注入 | 12.06B | 111.11 | 0.69 | 79.56 | 15.08 | 4.61 | 改善有限，存在空间失配 |
| + KVA-Field 动作场提升 | 12.06B | 96.45 | 0.78 | 45.20 | 17.65 | 4.68 | 空间对齐使性能大幅跃迁 |
| + Tier-1 跨模态路由 | 12.05B | 91.30 | 0.84 | 26.85 | 19.34 | 4.66 | 解耦物理模态计算 |
| + Tier-1 + Tier-2 分层路由 (完整) | 12.06B | **86.89** | **0.89** | **14.37** | **20.82** | 4.64 | 动静态尺度特化带来极致性能 |
| 完整模型 w/o KP-ALB (用均匀平衡) | 12.06B | 94.30 | 0.85 | 21.65 | - | - | 机械均衡破坏物理动作异构分配 |
| 完整模型 w/o SRC (去掉时空一致性) | 12.06B | 90.12 | 0.81 | 17.50 | - | - | 帧间专家切换导致器械闪烁 (AF升至8.75) |
| 完整模型 w/o CP (去掉容量预测器) | 12.06B | 89.45 | 0.87 | 16.20 | - | - | 选路抖动破坏控制连续性 |

### 关键发现
- **升维动作场是动作对齐的最大瓶颈破除者**：在严格参数匹配下，仅将 1D 动作矢量替换为像素对齐的 KVA-Field，CD 误差直接从 111.11 骤降至 96.45，FID 从 79.56 骤降至 45.20，证实将“空间几何投影”显式外化是解决多关节器械漂移的关键。
- **物理先验比纯数据驱动路由更稳定**：用传统的均匀负载均衡替换 KP-ALB 后，CD 退化了 7.41，FID 退化了 7.28；而去掉针对器械区域的 SRC 约束，Area Flicker 剧增近一倍（4.48 恶化至 8.75），表明强行平均专家使用率会抑制高动态运动模态的表达。
- **计算加速与控制保真度完全可以兼得**：通用蒸馏方法（DMD2 4 步）虽然能提速，但会将 CD 恶化至 98.45（损失动作精度）；而 KVLR-fast 依靠动作感知蒸馏与显著性时空缓存，在达到 1.88s（端到端延迟降低 92%）的同时，仍将 CD 维持在 89.87 的顶尖水准。

## 亮点与洞察
- **将低维机器人关节状态提升为像平面物理动作场**：巧妙地将离散的机器人正向运动学与相机外参在输入端显式光栅化为 5 个解耦的物理动力学通道，使视频生成模型天然具备了空间几何先验，无需在网络深层花费容量盲目猜测器械位置。
- **模态与尺度的双层解耦 MoE 路由架构**：精准契合微创手术中“背景完全静止、轴柄大范围平移、夹爪微小接触形变”的极端异构物理规律，使得网络可以自适应将参数容量倾斜给高动态形变区，同时对大面积静止组织激活零开销的 Skip 专家。
- **以显著性驱动的时空缓存打破生成延迟壁垒**：从分层路由与运动学物理能量中自然析出 token 显著性，打破了传统视频扩散模型在全图各像素执行无差别反向去噪的范式，为具身智能手术世界模型在端侧的实时交互演练提供了极具潜力的工程落地范本。

## 局限与展望
- **器械-组织接触力学与极端形变建模仍有欠缺**：当前模型能够精确控制刚体器械的运动轨迹，但组织撕裂、出血流体以及剧烈牵拉后的非线性大变形依然主要由扩散主干的视觉先验插值生成，缺乏显式的接触力学与生物软组织本构约束。
- **跨手术类型与罕见器械的泛化瓶颈**：实验主要覆盖了针持类器械的前列腺切除术式（SAR-RARP），对于带有超声刀雾气、电凝烟雾或多臂协同碰撞的复杂开腹/腔镜术式，DPT 姿态追踪管线的噪声与伪影仍可能对动作场生成造成干扰。
- **未来方向**：探索将触觉传感器信号与器械受力反馈联合编码进 KVA-Field，并在世界模型框架下形成闭环动作预测与“视觉-触觉”协同手术模拟器。

## 相关工作与启发
- **vs SurgSora (MICCAI 2025)**：SurgSora 依赖测试时极难实时获取的真实深度图、全景分割掩码与密集光流作为控制源；而 KVLR 仅以机器人控制端自然存在的 sparse articulated kinematics 为输入，通过 KVA-Field 自主生成对齐特征，具有显著更高的临床与工程实用性。
- **vs Cosmos-H-Surgical (2026)**：Cosmos-H-Surgical 直接向扩散网络注入未对齐的动作轨迹向量，缺乏空间显式绑定，在遇到打结与细微夹持时容易出现器械形变断裂；KVLR 引入像平面动作场与分层路由，在打结任务上 CD 误差相对其降低了 8.0%，且生成的器械边缘更加稳定。
- **vs 通用视频生成模型 (Wan-2.2 / OpenSora)**：纯文本条件不仅无法准确传达微米级的手术器械开合操作，且极易产生解剖结构幻觉；KVLR 的即插即用动作适配分支为通用 DiT 架构扩展物理控制提供了通用范本。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出运动学到像平面动作场的升维与双层物理路由生成范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 KASA 全面基准评估、跨数据集 GraSP 泛化验证、真实轨迹骨架追踪检验及多层级消融分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，物理与数学形式化表达规范，从理论动机到工程实现链路清晰。
- 价值: ⭐⭐⭐⭐⭐ 极大推进了手术机器人仿真、策略世界模型及反事实动作演练的实际落地可行性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SPIRAL: Self-Evolving Action-Conditioned Video Generation via Reflective Planning](https://papernotes.org/NeurIPS2026/video_generation/spiral_self-evolving_action-conditioned_video_generation_via_reflective_planning/)
- [\[CVPR 2025\] Articulated Kinematics Distillation from Video Diffusion Models](../../CVPR2025/video_generation/articulated_kinematics_distillation_from_video_diffusion_models.md)
- [\[CVPR 2025\] SAW: Toward a Surgical Action World Model via Controllable and Scalable Video Generation](../../CVPR2025/video_generation/saw_toward_a_surgical_action_world_model_via_controllable_and_scalable_video_gen.md)
- [\[ECCV 2026\] WildWorld: A Large-Scale Dataset for Action-Conditioned World Modeling with Explicit State Annotations](https://papernotes.org/ECCV2026/video_generation/wildworld_a_large-scale_dataset_for_action-conditioned_world_modeling_with_expli/)
- [\[CVPR 2026\] StoryTailor: A Zero-Shot Pipeline for Action-Rich Multi-Subject Visual Narratives](../../CVPR2026/video_generation/storytailora_zero-shot_pipeline_for_action-rich_multi-subject_visual_narratives.md)

</div>

<!-- RELATED:END -->
