---
title: >-
  [论文解读] DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning
description: >-
  [NeurIPS 2026][自动驾驶][世界动作模型] DriveDreamer-Policy 将大语言模型与轻量级生成专家统一集成，通过引入显式单目深度生成构建 3D 几何脚手架，以因果式「深度→视频→动作」信息流实现了高质量环境想象与鲁棒端到端运动规划。 自动驾驶系统正经历从规则驱动的模块化架构向端到端学习以及视觉-语…
tags:
  - "NeurIPS 2026"
  - "自动驾驶"
  - "世界动作模型"
  - "深度生成"
  - "视频扩散"
  - "端到端规划"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning

**会议**: NeurIPS 2026  
**arXiv**: [2604.01765](https://arxiv.org/abs/2604.01765)  
**代码**: [https://drivedreamer-policy.github.io/](https://drivedreamer-policy.github.io/)  
**领域**: 自动驾驶  
**关键词**: 自动驾驶, 世界动作模型, 深度生成, 视频扩散, 端到端规划  
**网页版**: [https://papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/](https://papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/)  

## 一句话总结
DriveDreamer-Policy 将大语言模型与轻量级生成专家统一集成，通过引入显式单目深度生成构建 3D 几何脚手架，以因果式「深度→视频→动作」信息流实现了高质量环境想象与鲁棒端到端运动规划。

## 研究背景与动机
自动驾驶系统正经历从规则驱动的模块化架构向端到端学习以及视觉-语言-动作（VLA）大模型的范式转移。基于大型语言模型的 VLA 智能体凭借强大的常识推理、指令遵循与长程语义理解能力，显著改善了复杂交通场景下的决策灵活性。然而，多数现有 VLA 规划器仅优化即时动作输出，缺乏对自车行为所诱发未来世界演变的前向模拟机制，导致系统在面对视线遮挡、罕见长尾工况及突发安全威胁时缺乏可解释的物理推演能力。与此并行，自动驾驶世界模型通过自监督生成未来视频或特征隐空间表征交通动态，虽然推动了端到端仿真，但多数世界-动作模型（World-Action Models, WAM）仅在 2D 像素或潜在表征空间展开预测，严重忽视了物理世界的 4D 几何本质。

这种纯 2D 或纯隐式建模导致了关键表征失配：视觉外观逼真的生成画面往往缺乏准确的度量几何结构与自由空间约束，无法为下游运动规划提供可靠的避障距离和边界信息。同时，若将高维视频生成过程与即时动作规划紧密耦合，极易带来沉重的计算延时与不可控的模块依赖。自动驾驶本质上是 3D 几何随时间演化的高维物理过程，显式几何线索（如物体边界、表面深度与可行驶区域）是实现严谨空间遮挡推理与碰撞避免不可或缺的底层支撑。

针对以上瓶颈，DriveDreamer-Policy 的切入角度是将显式 3D 深度生成作为底层几何脚手架，与动作条件化的未来视频生成及轨迹规划深度融合。**核心 idea：通过大语言模型统一感知并组织因果式「深度→视频→动作」查询注意力链路，利用显式 3D 几何特征直接约束未来 2D 视频推演与 1D 轨迹规划，实现模块化解耦与几何扎根的双重收益。**

## 方法详解

### 整体框架
DriveDreamer-Policy 整体架构包含多模态感知理解模块与三个专用的轻量化生成专家。系统输入包含自然语言驾驶指令、同步多视角 RGB 图像序列以及自车当前动作。多模态输入首先由视觉编码器与文本分词器转化为 Token 序列，连同当前自车动作嵌入一同送入通用多模态大语言模型（Qwen3-VL-2B）。在输入端，模型同时附加三组固定长度的显式可学习查询 Token：深度查询、视频查询与动作查询。

在骨干 LLM 的注意力机制内部，模型设计了严格的因果掩码：深度查询首先聚合场景语义与几何线索，视频查询可以单向交叉注意力访问深度上下文，动作查询则可同时双向/因果访问深度与视频的世界表征。随后，LLM 抽取的紧凑世界嵌入与动作嵌入分别作为条件，输入三个轻量级扩散专家（Diffusion Transformer / Flow Matching）：直接在像素空间合成稠密深度的深度生成器、在隐空间预测多帧前向 RGB 的视频生成器，以及直接输出平滑运动轨迹的动作生成器。这种设计支持按需解耦调用，推理规划时可单独运行轻量动作头，或联同世界生成提供可解释的高保真推演。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角图像 + 语言指令 + 当前动作"] --> B["LLM 多模态理解与查询组织<br/>Qwen3-VL-2B 统一感知编码"]
    B --> C["因果注意力流交互<br/>深度查询 → 视频查询 → 动作查询"]
    C --> D["显式几何脚手架深度生成<br/>像素级 Flow Matching 扩散专家"]
    C --> E["动作条件化未来视频推演<br/>Wan2.1 隐空间扩散 Transformer"]
    C --> F["几何与时序增强动作规划<br/>轻量轨迹扩散规划专家"]
    D -.->|几何约束传导| E
    D -.->|空间几何先验| F
    E -.->|动态演变先验| F
    F --> G["多模式决策与闭环仿真输出<br/>平滑轨迹 / 4D 世界表征"]
```

### 关键设计

**1. 因果式查询流机制：消除模态间循环冗余的单向时空交互**

传统多模态世界模型在联合建模图像、几何与轨迹时，常面临高维视觉与低维控制之间的特征失配与循环依赖问题。DriveDreamer-Policy 在骨干网络内部引入固定维度的可学习查询槽位，并施加结构化因果注意力约束：
$$\text{Query}_{\text{depth}} \longrightarrow \text{Query}_{\text{video}} \longrightarrow \text{Query}_{\text{action}}$$
深度查询处于因果链最顶层，仅关注视觉与场景语义以凝结紧凑的空间几何信息；视频查询在生成未来帧时能够交叉感知深度上下文，从而保证跨帧移动中的刚性物象与遮挡关系；动作规划查询位于因果链末端，能够单向无障碍吸收来自几何深度与动态视频的联合先验。该机制不仅构建了干净的单向计算流，避免了多分支之间的迭代同步开销，且允许规划头在轻量部署时直接从动作查询嵌入中获益，无需实时渲染高维视频帧。

**2. 显式像素级深度生成器：构建紧凑可靠的 3D 物理几何脚手架**

纯 2D 外观预测难以度量可行驶区域和车辆防撞边界。本文设计了独立的像素级深度扩散专家，直接建模单目深度分布的不确定性与视差断续。生成器采用连续时间条件流匹配（Conditional Flow Matching）范式，定义从标准噪声分布 $x_1 \sim \mathcal{N}(0, I)$ 到真实规范化对数深度 $x_0 \sim p_{\text{data}}$ 的线性插值轨迹：
$$x_t = (1 - t)x_0 + t x_1, \quad t \in [0, 1]$$
网络以当前 RGB 帧与加噪深度级联输入，利用预训练深度网络（PPD）初始化，并由 LLM 深度查询输出的紧凑嵌入作为 Cross-Attention 条件向量。像素级无编解码器直接预测保留了清晰的障碍物边缘与自由空间分界线，为后续的多视角视频合成与轨迹决策提供了精确的公制空间基准。

**3. 隐空间动态视频生成器：融合几何先验与动作意图的连续推演**

为了实现兼具外观保真度与物理连贯性的长程时空模拟，视频生成器采用轻量化 Video DiT（基于 Wan-2.1-T2V-1.3B 改编），在 VAE 隐空间中生成未来 9 帧观测画面。该模块摒弃了传统以文本提示为主的扩散引导，改由 LLM 的视频查询嵌入直接驱动。视频查询嵌入由于已在骨干中吸收了自车动作意图与深度几何特征，能够驱动 DiT 生成严格遵从自车转向、加速意愿的动态视野。此外，网络引入当前帧的轻量级 CLIP 视觉特征作为全局身份与光照一致性先验，克服了长程外推中的累积漂移与重影问题。

**4. 连续流匹配动作规划专家：平滑且防跳跃的轨迹解码**

动作生成器被设计为纯扩散规划 Transformer，将标准高斯噪声逐步去噪至合规的未来自车运动轨迹。为了彻底规避角度周期性跳变（Wrap-around）带来的优化奇异点，轨迹状态被连续参数化为坐标与方向的四维数组：
$$s_\tau = (x_\tau, y_\tau, \cos \theta_\tau, \sin \theta_\tau)$$
该生成头仅接收动作查询嵌入作为 Cross-Attention 条件，不直接依赖显式生成的密集深度图或视频像素，实现了推演与决策的计算解耦。在闭环测试中，动作生成器单步前推即可输出极度平滑、贴合人类专家驾驶分布的安全路径。

### 损失函数 / 训练策略
DriveDreamer-Policy 采用单阶段多任务联合优化方案。整体目标函数由深度流匹配损失 $\mathcal{L}_d$、视频流匹配损失 $\mathcal{L}_v$ 以及轨迹扩散损失 $\mathcal{L}_a$ 线性加权构成：
$$\mathcal{L} = \lambda_d \mathcal{L}_d + \lambda_v \mathcal{L}_v + \lambda_a \mathcal{L}_a$$
各模态损失均遵循流匹配回归形式：
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{x_0, x_1, t} \left[ \| v_\theta(x_t, t \mid c) - (x_1 - x_0) \|_2^2 \right]$$
其中默认超参数设置为 $\lambda_d = 0.1$，$\lambda_v = 1.0$，$\lambda_a = 1.0$。深度训练标签由离线运行的单目深度基座模型 Depth Anything 3（DA3）自动标注，深度图预先经过自然对数变换并截断归一化至 $[-0.5, 0.5]$ 区间。模型在 8 块 NVIDIA H20 GPU 上端到端训练 100k 步，批大小为 32，优化器采用 AdamW，初始学习率为 $1 \times 10^{-5}$。查询槽位默认配置为 64 个深度 Token、64 个视频 Token 和 8 个动作 Token。

## 实验关键数据

### 主实验
模型在公认的 Navsim 自动驾驶端到端闭环评测基准（navtest 集）上进行了系统验证。主要评测指标包括闭环驾驶评分 PDMS（v1）与拓展评分 EPDMS（v2），以及安全与舒适性子项（无过错碰撞 NC、可行驶区域依从性 DAC、碰撞时距 TTC、自车进度 EP、车道保持 LK、交通灯依从性 TLC）。

| 方法 | 类别 / 传感器 | NC (%) ↑ | DAC (%) ↑ | TTC (%) ↑ | EP (%) ↑ | PDMS / EPDMS ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **人类专家 (Navsim v1)** | – | 100.0 | 100.0 | 100.0 | 87.5 | 94.8 |
| TransFuser (TPAMI'23) | 经典 E2E (3C+L) | 97.7 | 92.8 | 92.8 | 79.2 | 84.0 |
| UniAD (CVPR'23) | 经典 E2E (6C) | 97.8 | 91.9 | 92.9 | 78.8 | 83.4 |
| DiffusionDrive (CVPR'25) | 经典 E2E (3C+L) | 98.2 | 96.2 | 94.7 | 82.2 | 88.1 |
| AutoVLA (NeurIPS'25) | VLA 规划 (3C) | 98.4 | 95.6 | 98.0 | 81.9 | 89.1 |
| DriveVLA-W0 (ICLR'26) | VLA 规划 (1C) | 98.7 | 96.2 | 95.5 | 82.2 | 88.4 |
| WoTE (ICCV'25) | 世界模型 (3C+L) | 98.5 | 96.8 | 94.4 | 81.9 | 88.3 |
| Epona (ICCV'25) | 世界模型 (3C) | 97.9 | 95.1 | 93.8 | 80.4 | 86.2 |
| PWM (NeurIPS'25) | 世界模型 (1C) | 98.6 | 95.9 | 95.4 | 81.8 | 88.1 |
| **DriveDreamer-Policy (本文)** | **WAM 联合架构 (3C)** | **98.4** | **97.1** | **95.1** | **83.5** | **89.2** |
| **DriveDreamer-Policy (v2)** | **WAM 联合架构 (3C)** | **98.4** | **97.1** | **97.7** | **87.9** | **88.7 (EPDMS)** |

在 Navsim v2 基准上，DriveDreamer-Policy 达到 88.7 EPDMS，相较于此前先进的 VLA 基线 DriveVLA-W0（86.1）提升了 2.6 分，在车道保持（LK: 97.6 vs 93.2）和驾驶方向依从性（DDC: 99.5 vs 98.0）上表现出压倒性优势。同时，在未来视频生成质量对比中，DriveDreamer-Policy 取得了 53.59 的 FVD，大幅优于此前世界模型 PWM 的 85.95（FVD 降低了 32.36，LPIPS 优化至 0.20）。

### 消融实验
针对世界表征联合训练方式及显式几何模块贡献的消融实验（表 4 与表 5）清晰揭示了各模块的互补增益：

| 配置 / 世界表征模式 | 深度生成 (Depth) | 视频生成 (Video) | NC (%) ↑ | DAC (%) ↑ | EP (%) ↑ | PDMS (v1) ↑ |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| 纯动作基线 (无世界表征) | ✗ | ✗ | 98.0 | 96.3 | 82.5 | 88.0 |
| 仅几何增强 (Depth-Action) | ✔ | ✗ | 98.1 | 96.7 | 82.8 | 88.5 |
| 仅动态增强 (Video-Action) | ✗ | ✔ | 98.1 | 97.0 | 83.1 | 88.9 |
| **完整多模态 WAM (Ours)** | **✔** | **✔** | **98.4** | **97.1** | **83.5** | **89.2** |

在视频生成质量的专用消融中，引入显式深度几何先验直接将 FVD 从 65.82 显著压缩至 53.59，PSNR 从 19.89 提升至 21.05，LPIPS 从 0.22 改善至 0.20。此外，查询容量消融（32 深度 + 32 视频 + 4 动作对比 64 + 64 + 8）显示，扩充查询槽位使得 PDMS 从 88.9 升至 89.2，深度误差 AbsRel 从 9.7% 压降至 8.1%。

### 关键发现
- **3D 几何与 2D 动态时空高度互补**：单独引入深度可将规划 PDMS 提升 0.5（88.0 → 88.5），单独引入视频生成可提升 0.9（88.0 → 88.9），而两者协同联合训练则达到 89.2。这表明空间结构与未来外推在世界模型学习中具有正交增益。
- **几何脚手架对视频一致性起关键锚定作用**：因果式深度引导使未来生成视频的 FVD 相对下降 18.6%，显著减少了车辆前行时远景建筑与动态物体的几何扭曲。
- **解耦推理的效率优势**：虽然端到端训练联合计算了三种模态的流匹配损失，但在实际在线规划部署时，无需实时求解昂贵的视频生成 ODE，仅需提取动作嵌入并启动轻量轨迹去噪头即可获得完整性能提升。

## 亮点与洞察
- **3D→2D→1D 因果信息流设计**：巧妙利用注意力因果掩码构建层级降维信息交互，使几何结构先验与时空演化自然流入决策头，同时保证了单向单次前向传递的高效性。
- **以离线 Foundation Model 赋能免标注几何监督**：规避了自动驾驶对激光雷达点云硬件及稠密手工标注的高昂依赖，通过 Depth Anything 3 伪真值直接在统一模型中孵化出可靠的公制几何感知能力。
- **可复用的模块化生成专家范式**：将通用 LLM 用作感知与推理中枢，而将高维生成与轨迹解码交给外置流匹配 DiT 专家，为具身智能与机器人操作中的 World-Action 联合架构提供了通用参考。

## 局限与展望
- **作者指出的局限性**：当前视频与深度生成在训练时采用固定的单视角或固定分辨率（144×256）以降低计算开销，尚无法覆盖超高分辨率多环视全景的联合视频展开。
- **独立发现的局限性**：轨迹规划依然高度依赖单步前向策略扩散，未来世界模型的想象成果尚未在测试期直接用于 MCTS（蒙特卡洛树搜索）或密集奖励反推，未能完全释放前向闭环推演在罕见长尾碰撞博弈中的潜力。
- **改进思路**：可将生成的未来多视角视频送入基于判别式视觉-语言模型的 Critic 模块，利用生成的物理结果计算在线安全奖励，构建测试时计算（Test-Time Compute）自适应闭环轨迹重规划。

## 相关工作与启发
- **vs PWM (Policy World Model)**: PWM 侧重于自回归 Transformer 预测未来潜空间视觉 Token，视觉保真度与几何约束有限（FVD 达 85.95）；本文引入流匹配视频扩散 DiT 与显式深度脚手架，FVD 显著提升且闭环 PDMS 提升 1.1。
- **vs DriveVLA-W0**: DriveVLA-W0 依赖未来单张图片预测和轻量 MoE 控制，缺乏对 3D 物理深度的度量建模；本文通过显式 3D 深度扩散解耦并强化了空间几何边界，在 Navsim v2 的综合评分 EPDMS 上大幅超出 2.6 分。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在驾驶世界-动作模型中确立因果式深度-视频-动作联合分层生成范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 Navsim v1 与 v2 双基准，兼具闭环驾驶得分与多模态生成质量指标。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰紧凑，动机阐述严密，图文对应逻辑完备。
- 价值: ⭐⭐⭐⭐⭐ 对打破端到端自动驾驶黑盒并融合世界物理模拟具有重要的标杆参考意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Bridging Scene Generation and Planning: Driving with World Model via Unifying Visual Geometry](https://papernotes.org/NeurIPS2026/autonomous_driving/bridging_scene_generation_and_planning_driving_with_world_model_via_unifying_vis/)
- [\[NeurIPS 2026\] UNIVERSE: Unified Video Action Models for Autonomous Driving with Flexible Mask-Modulated Modality Generation](universe_unified_video_action_models_for_autonomous_driving_with_flexible_mask-m.md)
- [\[ECCV 2026\] UniDrive-WM: Unified Understanding, Planning and Generation World Model for Autonomous Driving](../../ECCV2026/autonomous_driving/unidrive-wm_unified_understanding_planning_and_generation_world_model_for_autono.md)
- [\[CVPR 2026\] GaussianDWM: 3D Gaussian Driving World Model for Unified Scene Understanding and Multi-Modal Generation](../../CVPR2026/autonomous_driving/gaussiandwm_3d_gaussian_driving_world_model_for_unified_scene_understanding_and_.md)
- [\[NeurIPS 2026\] Drift-Resistant Navigation World Model with Anchored Epipolar Guidance](https://papernotes.org/NeurIPS2026/autonomous_driving/drift_resistant_navigation_world_model_with_anchored_epipolar_guidance/)

</div>

<!-- RELATED:END -->
