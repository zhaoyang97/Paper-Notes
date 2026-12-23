---
title: '[论文解读] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed
  Multi-View Videos'
description: '[NeurIPS 2026][重建与渲染][4D高斯泼溅] 针对无已知相机位姿、多视角动态视频的 4D 重建空白，NoPo4D 首次提出完全前馈的
  4D 高斯泼溅架构，通过将高斯运动解耦为图像平面位移与深度变化并利用光流监督，实现了秒级高质量动态新视角合成。 从少量时间同步的多视角视频流中恢复动态 3D 场景…'
tags:
- NeurIPS 2026
- 重建与渲染
- 4D高斯泼溅
- 前向重建
- 无位姿估计
- 多视角动态视频
- 运动解耦分解
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos

**会议**: NeurIPS 2026  
**arXiv**: [2605.22190](https://arxiv.org/abs/2605.22190)  
**代码**: [https://github.com/bralani/nopo4d_html](https://bralani.github.io/nopo4d_html/)  
**领域**: 重建与渲染  
**关键词**: 4D高斯泼溅, 前向重建, 无位姿估计, 多视角动态视频, 运动解耦分解  
**网页版**: [https://papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/](https://papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/)  

## 一句话总结
针对无已知相机位姿、多视角动态视频的 4D 重建空白，NoPo4D 首次提出完全前馈的 4D 高斯泼溅架构，通过将高斯运动解耦为图像平面位移与深度变化并利用光流监督，实现了秒级高质量动态新视角合成。

## 研究背景与动机
从少量时间同步的多视角视频流中恢复动态 3D 场景，对于虚拟现实（AR）、具身机器人、第一人称视角理解以及日常体育活动捕捉具有极其重要的应用价值。然而在非受控的开放场景下，若想摆脱耗时数分钟乃至数小时的逐场景优化（per-scene optimization），并摆脱对精准外参标定（camera poses）的依赖，系统必须在单次前向推理（feed-forward pass）中同时兼顾动态形变建模、跨视角几何对齐与未知位姿估计三大严苛挑战。

现有的前向高斯泼溅与神经辐射场方案通常只能满足上述维度的局部子集：DUSt3R、NoPoSplat、FLARE 等无位姿多视角前向模型仅能处理静态场景；4DGT、NeoVerse 等前向 4D 方法主要局限于单目输入且在监督运动时要么依赖可微渲染与已知位姿强耦合，要么苛求难以大规模获取的真实 3D 运动真值；针对多视角动态场景的 DGGT 则深度绑定于自动驾驶车载轨迹领域，泛化能力受限；而 MonoFusion 等通用多视角动态方法则重度依赖昂贵的逐场景渐进式优化。

导致这一技术空白的核心矛盾在于：在缺乏相机真实位姿与密集 3D 运动真值的前提下，如何为时空高斯基元提供稳定且无累积误差的动态运动监督。若直接沿用传统可微光流渲染，未对齐的未知位姿误差会被渲染过程急剧放大；若强行监督 3D 速度，现实数据集中又根本不存在高精度的稠密 3D 流场。本文切入角度是将 3D 运动解耦到已知物理先验的相机投影几何中。**核心 idea：将 4D 高斯的时序速度显式解耦为二维像平面像素位移与一维深度变化，直接利用现成且高质量的 2D 伪光流监督像平面位移，绕过对可微渲染与 3D 运动真值的依赖，辅以双向时空运动编码器与视线依赖不透明度，构建首个通用无位姿多视角动态前向重建系统。**

## 方法详解

### 整体框架
NoPo4D 的输入为 $C$ 路无标定、时间同步的多视角视频流 $\mathcal{I} = \{(\mathbf{I}^c_t)_{t=1}^T\}_{c=1}^C$，假设相机阵列相对刚性固定。系统端到端输出各相机的内参 $\hat{\mathbf{K}}^c$、外参 $(\hat{\mathbf{R}}^c, \hat{\mathbf{t}}^c)$ 以及包含静态与动态属性的密集 4D 高斯集合。整个 pipeline 分为三个主要阶段：首先利用 Depth Anything 3（DA3）骨干网络提取多视角特征并解耦解算出逐帧深度图与相机参数；接着通过逆投影在每个像素处实例化高斯中心，并利用 DPT 静态头预测高斯协方差、颜色以及基于球谐函数（SH）的视线相关不透明度；最后，双向运动编码器处理相邻帧特征，解耦预测二维像平面偏移与深度变化并反求 3D 速度矢量，最终组合所有 4D 高斯基元进行可微光栅化渲染。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角同步视频帧<br/>C 路相机 × T 帧"] --> B["DA3 特征骨干与几何头<br/>时序编码 + 交替自注意力"]
    B --> C["静态属性与几何反投影<br/>逆投影得高斯中心 μ + DPT 预测 R, s, c"]
    B --> D["视线相关不透明度<br/>球谐函数 SH 阶数 k 编码 α"]
    B --> E["双向时空运动编码器<br/>拼接 2CN 标记进行联合自注意力"]
    E --> F["运动解耦参数化与 3D 速度重构<br/>解耦 (Δx, Δy, Δd) 并结合光流监督"]
    C & D & F --> G["4D 高斯表征与可微光栅化<br/>新视角与未来/中间帧渲染"]
```

### 关键设计

**1. 运动解耦参数化与光流直接监督：规避 3D 真值依赖与位姿渲染耦合**

以往的前向动态高斯方法通常直接回归三维速度矢量 $\mathbf{v}_g$，这迫使训练必须依赖昂贵的 3D 运动真值或通过可微渲染投影到 2D 比较。在无已知位姿场景下，位姿估计微小的偏差都会经由可微渲染放大，导致运动梯度极不稳定甚至完全发散。为了打破这种恶性耦合，本文将三维运动显式解耦为像平面内的 2D 像素位移 $(\Delta x, \Delta y)$ 以及沿光轴方向的深度变化量 $\Delta d$。由于高斯基元与输入图像像素一一对应，网络预测的像素偏移无需经过任何高斯渲染，即可直接利用预训练 SOTA 光流模型（SEA-RAFT）生成的伪真值光流 $\mathbf{f}^*$ 施加 $\mathcal{L}_1$ 监督。在获得像素位移与深度变化后，通过相机内参逆投影转换至相机坐标系三维差分：
$$\Delta \mathbf{X}_{\text{cam}} = \begin{pmatrix} \frac{(x + \Delta x - c_x)\hat{\mathbf{D}}^c_{t+1} - (x - c_x)\hat{\mathbf{D}}^c_t}{f_x} \\[4pt] \frac{(y + \Delta y - c_y)\hat{\mathbf{D}}^c_{t+1} - (y - c_y)\hat{\mathbf{D}}^c_t}{f_y} \\[4pt] \hat{\mathbf{D}}^c_{t+1} - \hat{\mathbf{D}}^c_t \end{pmatrix}$$
再经由外参旋转矩阵 $\hat{\mathbf{R}}^c$ 投影到世界坐标系并按时间间隔 $\Delta t$ 归一化为前向线性速度 $\mathbf{v}_g^+ = \hat{\mathbf{R}}^c \Delta \mathbf{X}_{\text{cam}} / \Delta t$。这种设计让 2D 运动学先验在无位姿多视角设定下提供了极为纯净平滑的监督信号。

**2. 双向时空运动编码器：联合聚合跨视角与跨帧上下文**

单纯逐视角独立估计运动会破坏不同摄像机在同一物理实体上的动态一致性。本文设计了双向运动编码器 $\mathcal{M}$，针对任意相邻帧对 $(t, t+1)$，将来自全部 $C$ 个相机的输入图像 token 在空间与时间维度直接拼接，并注入区分源帧与邻域帧的可学习时间嵌入。由 $2CN$ 个 token 组成的序列输入联合自注意力层，使得网络能够同时捕捉跨视角的立体视差线索与跨时间步的运动光流场特征。编码后的 token 被分为前向与后向两组，送入共享的 DPT 头，同时解码出像平面位移、深度位移、角速度 $\boldsymbol{\omega}_g^\pm$、用于抑制静态背景区域扰动的逐像素运动门控系数 $\rho_g \in (0, 1)$ 以及时间协方差 $\sigma_g$。

**3. 视线相关不透明度：自适应掩蔽多视角几何冲突基元**

在无位姿多视角重建中，预测深度误差与跨视角尺度不一致必然会导致部分高斯基元在三维空间中发生空间交叠错位，若采用各向同性的标量不透明度，这些漂移高斯会在非源视角渲染时产生严重的伪影（如幽灵雾化或几何割裂）。本文抛弃了标准 3DGS 的标量不透明度，改用 $k$ 阶球谐函数（SH）系数 $\alpha_g \in \mathbb{R}^{(k+1)^2}$ 来参数化不透明度。球谐不透明度实际上充当了连续视线方向上的可学习置信度掩码：当高斯从其自身相机的参考视角观测时保持高不透明度，而当从几何发生错位的偏置视角观测时，球谐函数将其自适应衰减为透明，从而显著缓解了跨视角与跨时步的高斯未对准现象。

### 损失函数 / 训练策略
模型总损失函数包含重构损失、运动损失、深度一致性损失与教师蒸馏损失：
$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \lambda_{\text{motion}}\mathcal{L}_{\text{motion}} + \lambda_{\text{consis}}\mathcal{L}_{\text{consis}} + \mathcal{L}_{\text{distill}}$$
其中重构损失 $\mathcal{L}_{\text{recon}} = \lambda_{\text{MSE}}\mathcal{L}_{\text{MSE}} + \lambda_{\text{SSIM}}\mathcal{L}_{\text{SSIM}} + \lambda_{\text{LPIPS}}\mathcal{L}_{\text{LPIPS}}$ 仅在目标视角渲染图上计算；针对无位姿设定，采用双阶段前向传递结合闭式 Sim(3) Umeyama 对齐将预测位姿对齐至同一基准。运动损失仅对位移大于 2 像素的动态区域像素集 $\Omega'$ 进行监督：
$$\mathcal{L}_{\text{motion}} = \frac{\lambda_{\text{flow}}}{|\Omega'|} \sum_{p \in \Omega'} \|(\Delta x, \Delta y)(p) - \mathbf{f}^*(p)\|_1$$
蒸馏损失 $\mathcal{L}_{\text{distill}}$ 采用 DA3 Giant 教师模型的位姿 Huber 损失及深度、表面法向平方损失。训练采用两阶段渐进式策略：第一阶段在单相机序列上优化静态几何与初始化运动头（20,000 步）；第二阶段扩展至 1-4 台相机的多视角时空批次（20,000 步），且帧间隔从 4 逐步热身退火至 8。此外，测试期提供可选的极快后优化阶段（post-optimization），在剔除低不透明度高斯后仅需 100 步光度微调（耗时小于 5 秒）。

## 实验关键数据

### 主实验
在分布式多视角基准 ExoRecon（分布内）以及三个分布外（OOD）基准 Immersive Light Field、Kubric、N3DV 上进行了系统对比。在 ExoRecon 上，NoPo4D 前向推理相比之前最佳的前向多视角动态基准 DGGT 领先近 9 dB PSNR，甚至配合 5 秒后优化能超越耗时数十分钟的已知位姿优化 SOTA MonoFusion；在分布外数据集上也展现出压倒性优势。

| 数据集 | 方法类型 | 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ExoRecon** | 逐场景优化（需位姿） | MonoFusion | 30.43 | **0.930** | **0.060** |
| ExoRecon | 前向推理（无位姿） | DGGT (EgoExo4D) | 20.44 | 0.704 | 0.418 |
| ExoRecon | 前向推理（无位姿） | NeoVerse | 20.03 | 0.714 | 0.354 |
| ExoRecon | 前向推理（无位姿） | **NoPo4D (本文)** | **29.15** | 0.886 | 0.125 |
| ExoRecon | 后优化 100 步 | **NoPo4D (post-opt.)** | **31.95** | 0.928 | 0.075 |
| **Kubric** | 前向推理（无位姿） | DGGT | 20.14 | 0.530 | 0.430 |
| Kubric | 前向推理（无位姿） | NeoVerse (训练同源) | 16.86 | 0.500 | 0.520 |
| Kubric | 前向推理（无位姿） | **NoPo4D (本文)** | **23.61** | **0.739** | **0.256** |
| Kubric | 后优化 100 步 | **NoPo4D (post-opt.)** | **28.17** | **0.838** | **0.159** |
| **N3DV (输入视角)** | 前向推理（无位姿） | DGGT | 23.08 | 0.749 | 0.268 |
| N3DV (输入视角) | 前向推理（无位姿） | NeoVerse | 24.50 | 0.789 | 0.313 |
| N3DV (输入视角) | 前向推理（无位姿） | **NoPo4D (本文)** | **28.43** | **0.905** | **0.144** |
| N3DV (输入视角) | 后优化 100 步 | **NoPo4D (post-opt.)** | **31.79** | **0.956** | **0.089** |

### 消融实验
消融实验在 ExoRecon 数据集上对架构组件和辅助损失进行了细致验证。

| 配置 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **NoPo4D 完整模型** | **29.15** | **0.886** | **0.125** | 包含全部核心组件与四项损失 |
| 去掉球谐不透明度 (No opacity SH) | 21.61 | 0.758 | 0.247 | 退化为标量不透明度，无法掩蔽几何对齐冲突，掉点 7.54 dB |
| 去掉双向运动分支 (No motion branch) | 22.97 | 0.856 | 0.161 | 缺少跨视角时空特征聚合，掉点 6.18 dB |
| 去掉解耦运动参数化 (No decomposition) | 27.67 | 0.865 | 0.129 | 直接回归 3D 速度改走渲染光流，掉点 1.48 dB |
| 去掉时序编码 (No temporal encoding) | 27.69 | 0.861 | 0.125 | 缺少显式正弦时序标记输入，掉点 1.46 dB |
| 无蒸馏损失 (w/o Distillation) | 25.91 | 0.815 | 0.159 | 偏离预训练几何基座，掉点 3.24 dB |
| 无深度一致性损失 (w/o Consistency) | 28.02 | 0.867 | 0.122 | 跨视角几何对齐变弱，掉点 1.13 dB |
| 无光流运动损失 (w/o Flow Loss) | 28.19 | 0.869 | 0.125 | 动态感知丧失，速度易塌缩为零，掉点 0.96 dB |
| 仅重构+一致性 (Recon + Consis only) | 3.51 | 0.238 | 0.803 | 缺乏锚定先验，几何发生退化塌缩 |

### 关键发现
- **球谐不透明度与双向运动分支贡献最大**：去除球谐不透明度导致 PSNR 暴跌 7.54 dB，去除双向运动分支暴跌 6.18 dB，证明多视角未对齐高斯的视角感知透明化与跨时空特征交互是无位姿 4D 系统的立足之本。
- **解耦参数化与光流损失缺一不可**：若同时去掉运动解耦与光流损失，直接预测 3D 速度在前几千步训练内梯度就会剧烈发散；解耦设计直接为网络提供了数值稳定的梯度锚点。
- **测试期扩展性优异**：即便训练仅在 1-4 个视角下进行，推理时扩展到 12 个密集相机时性能仅微跌 4.7 dB，显存开销仅线性增加至 27 GB，显著优于 DGGT 的超线性爆炸（50 GB / 15 秒）。

## 亮点与洞察
- **将 3D 动态巧妙解耦为 2D 光流 + 1D 深度变化**：通过将三维速度向量拆解为像平面 2D 偏移与轴向深度差，成功摆脱了对不可导 3D 真值或易放大位姿噪声的可微渲染光流的依赖，实现了稳定高效的前向端到端学习。
- **球谐不透明度化解几何位姿未对齐缺陷**：将通常用于建模视线依赖颜色的球谐函数迁移至不透明度参数化，使其充当端到端自学习的“视角置信度掩码”，巧妙解决了跨视角高斯穿帮与伪影问题。
- **冻结几何头以平衡可塑性与稳定性**：微调 DA3 骨干中的 16 层交替注意力层，但严格冻结预训练的深度与相机回归头；该策略防止了动态噪声梯度破坏静态几何先验，相比全量微调高出 4 dB 以上。

## 局限与展望
- **假设相机阵列为静态刚性机架（Static Rig）**：算法依赖于跨时间步平均各相机的位姿预测，若相机自身处于移动状态（如手持拍摄或动态车载），位姿平均会使得不同视点塌缩失效。
- **监督质量受制于教师模型上限**：依赖 SEA-RAFT 伪光流与 DA3 Giant 伪深度真值，在极度复杂的遮挡、快速运动或低纹理反光区域，教师模型的误差会直接传递给前向网络。
- **一阶匀速假设的局限**：目前的运动解耦假定相邻帧间为一阶匀速运动（first-order velocity），难以高保真模拟高阶加速度或复杂非线性形变。

## 相关工作与启发
- **vs NoPoSplat / FLARE / AnySplat**: 它们同样探讨无已知位姿的前向高斯泼溅重建，但全部假设场景静态；NoPo4D 引入双向运动时空编码与解耦参数化，成功拓展到了 4D 动态时空。
- **vs 4DGT / NeoVerse**: 4DGT 需要已知位姿且为单目，NeoVerse 为无位姿单目且需 3D 运动监督；NoPo4D 克服了单目局限性，在多视角下通过像平面 2D 解耦实现了无需 3D 真值的运动建模。
- **vs DGGT**: DGGT 虽支持前向多视角无位姿动态建模，但专用于自动驾驶场景的车载约束；NoPo4D 针对通用日常场景，且在计算复杂度和跨视角稠密扩展性上显著占优。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打通无已知位姿、多视角动态视频、通用场景的前向 4D 高斯泼溅，运动解耦与球谐不透明度设计极具创新。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个主流多视角动态基准、输入与大角度新视角评测、详尽的架构与损失消融，并对骨干微调策略进行了深入探究。
- 写作质量: ⭐⭐⭐⭐⭐ 叙述逻辑严谨清晰，问题定义与四象限对比极为鲜明，数学表述直观自洽。
- 价值: ⭐⭐⭐⭐⭐ 填补了前向 4D 重建领域的关键技术空白，为秒级动态场景捕捉与沉浸式自由视角视频渲染提供了实用工程基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] No Calibration, No Depth, No Problem: Cross-Sensor View Synthesis with 3D Consistency](https://papernotes.org/CVPR2026/image_generation/no_calibration_no_depth_no_problem_cross-sensor_view_synthesis_with_3d_consisten/)
- [\[NeurIPS 2026\] PhyMo: Learning Physical Dynamics with Accurate and Continuous Motion from Multi-View Videos](https://papernotes.org/NeurIPS2026/3d_reconstruction/phymo_learning_physical_dynamics_with_accurate_and_continuous_motion_from_multi-/)
- [\[NeurIPS 2026\] CodecSplat: Ultra-Compact Latent Coding for Feed-Forward 3D Gaussian Splatting](https://papernotes.org/NeurIPS2026/3d_reconstruction/codecsplat_ultra-compact_latent_coding_for_feed-forward_3d_gaussian_splatting/)
- [\[ECCV 2026\] Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos](https://papernotes.org/ECCV2026/localization_slam/dense_dynamic_scene_reconstruction_and_camera_pose_estimation_from_multi-view_vi/)
- [\[ICLR 2026\] UFO-4D: Unposed Feedforward 4D Reconstruction from Two Images](https://papernotes.org/ICLR2026/3d_reconstruction/ufo-4d_unposed_feedforward_4d_reconstruction_from_two_images/)

</div>

<!-- RELATED:END -->
