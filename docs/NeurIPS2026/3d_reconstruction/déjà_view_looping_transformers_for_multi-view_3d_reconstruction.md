---
title: >-
  [论文解读] Déjà View: Looping Transformers for Multi-View 3D Reconstruction
distinctions: [Oral]
description: >-
  [NeurIPS 2026][重建与渲染][多视角三维重建] 提出显式循环多视角三维重建架构 DéjàView，仅使用单一共享 Transformer 块循环迭代精炼多视角特征，参数量仅 117M，支持按需选择推理步数，并在五个基准的平均 IR 与 AUC@30 上超过所列大型模型。 从多张未标定图像中恢复场景三维几何与相机位姿…
tags:
  - "NeurIPS 2026"
  - "重建与渲染"
  - "多视角三维重建"
  - "Transformer"
  - "权重共享"
  - "推理计算自适应"
  - "姿态与深度估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Déjà View: Looping Transformers for Multi-View 3D Reconstruction

**会议**: NeurIPS 2026  
**arXiv**: [2605.30215](https://arxiv.org/abs/2605.30215)  
**OpenReview**: [https://openreview.net/forum?id=Eidz3t6qmk](https://openreview.net/forum?id=Eidz3t6qmk)  
**代码**: [https://research.nvidia.com/labs/dvl/projects/dvlt/](https://research.nvidia.com/labs/dvl/projects/dvlt/)  
**领域**: 重建与渲染  
**关键词**: 多视角三维重建, 循环Transformer, 权重共享, 推理计算自适应, 姿态与深度估计  
**网页版**: [https://papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/](https://papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/)  

## 一句话总结
提出显式循环多视角三维重建架构 DéjàView，仅使用单一共享 Transformer 块循环迭代精炼多视角特征，参数量仅 117M，支持按需选择推理步数，并在五个基准的平均 IR 与 AUC@30 上超过所列大型模型。

## 研究背景与动机
从多张未标定图像中恢复场景三维几何与相机位姿，传统上依赖运动恢复结构（SfM）流程。SfM 通过特征匹配、位姿估计、三角化与光束法平差（BA）交替注册与调整，具有天生的迭代优化属性；但传统流程在弱纹理、大视角差及野外复杂场景下极易失效。近期以 DUSt3R、VGGT、Pi3 和 Depth Anything 3 为代表的前馈重建网络将整个流程替换为端到端 Transformer，直接从图像单次前向回归三维结构，重建精度随模型深度与宽度显著扩展，参数量迅速膨胀至十亿（1B+）级别。

然而，网络深度的扩展并没有消除迭代计算，而是将迭代隐式吸收进了层叠参数中。近期机制分析（如 RAPTOR 和 DUSt3R 逐层探测研究）表明，深层视觉 Transformer 的连续网络层在表征空间上往往执行高度相似的变换，且多视角解码器逐层输出的点云在深度方向上呈现出明确的递进精炼轨迹。这种依赖堆叠独立参数层来实现渐进优化的做法不仅带来了严重的参数冗余，且导致推理计算预算在部署时完全固化，无法按需调整。

本文切入的角度是：既然深层模型的几何提升本质来源于多次迭代，就应当将循环迭代直接显式化为网络架构，而非用海量独立权重去低效模拟迭代。**核心 idea：使用单个在时间区间上连续调制的共享 Transformer 块对多视角特征执行循环迭代精炼，在训练期随机采样迭代步数，仅凭单一检查点提供推理时计算旋钮，以 117M 参数在五个基准的平均 IR 和 AUC@30 上超过所列大型模型，但并非每个数据集和指标都领先。**

## 方法详解

### 整体框架
DéjàView 从多张未标定 RGB 图像恢复第一视角坐标系下的场景几何。DINOv2 先把每张图像编码成独立的标记序列，变步数策略再为本次运行设置时间网格，时间调制共享循环块沿网格反复更新同一组多视角标记。双分支几何解码只读取终态：深度与射线共同确定三维点，默认从射线图恢复相机内外参。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角 RGB 图像"] --> B["DINOv2 补丁编码<br/>拼入寄存器与相机标记"]
    B --> C["时间调制共享循环块<br/>帧注意力 → 全局注意力"]
    K["变步数策略<br/>训练按批采样<br/>推理指定步数"] -->|均匀时间网格| C
    C -->|未到终点：反馈更新后的状态| C
    C -->|终态| D["双分支几何解码<br/>深度与置信度 / 射线"]
    D --> E["首视角坐标系下的<br/>三维点云与相机内外参"]
    D -.->|仅训练| L["末步几何监督"]
```

### 关键设计

**1. 变步数策略：用同一个检查点覆盖多档推理预算**

模型不必为每档计算预算重新训练。每个训练批次先从 $\operatorname{Beta}(2,1)$ 采样，再缩放、取整为 $[8,16]$ 内的整数步数 $K$，因此训练较常见到步数较多的运行。无论选多少步，都以 $t_k=k/K$ 均匀走完同一个单位时间区间。推理时只需指定 $K_{\text{inf}}$ 并重新划分网格；主实验使用 16 步，消融用同一检查点比较 12 步与 16 步。这是训练范围内的计算与精度权衡，不保证超出范围仍能获益。

**2. 时间调制共享循环块：在同一组标记上反复交换跨视角信息**

预训练 DINOv2 ViT-B 先提取各视角的补丁标记，每个视角再拼入四个共享参数的寄存器标记和一个相机标记；第一视角使用独有的相机标记参数，其余视角共用另一套。帧注意力用二维旋转位置编码（2D RoPE）在单视角内处理标记，特殊标记用补丁网格外的位置；随后的全局自注意力让所有视角的标记直接交换信息。每一步都按这个顺序执行两个带预归一化和 LayerScale 的注意力与 MLP 子块，输出状态再送回同一块，而不是反馈已解码的点云。

共享参数并不意味着每步的更新完全相同。更新 $\mathbf{z}_{k+1}=f_\theta(\mathbf{z}_k,t_k,t_{k+1})$ 同时读取区间两端：模型拼接两端的正弦编码，由零初始化的 MLP 生成偏移并加一，得到广播到标记序列的三个通道级尺度。$\mathbf{s}_{\text{attn}}$ 和 $\mathbf{s}_{\text{mlp}}$ 分别缩放经过 LayerScale 的注意力和 MLP 残差分支，$\mathbf{s}_{\text{out}}$ 则缩放残差相加后的整个状态。相较于输入离散步号，这让同一组权重能在不同网格上区分所处阶段和步长。

**3. 双分支几何解码：用深度和射线在同一坐标系内合成点图**

最终状态并行送入两个浅层预归一化 Transformer 解码器，二者均不使用 LayerScale。射线分支用线性 Pixel Shuffle 预测每个像素的三维原点和未归一化方向；深度分支用卷积头预测深度和置信度，以减轻补丁边界的块状伪影。两路输出按 $\mathbf{X}_\theta = \mathbf{R}_\theta^o + \mathbf{D}_\theta \cdot \mathbf{R}_\theta^d$ 合成第一视角坐标系下的三维点。默认从射线图恢复相机旋转、平移和内参；另有一个 MLP 读取射线分支末端的相机标记，直接输出平移、单位旋转四元数和视场角，作为较快的替代方案。

### 一个完整示例

同一组图像以 16 步运行时，常规推理只解码第 16 步。图 3 则把同一次运行的中间状态逐步解码作探测，观察到点图和位姿指标在五个基准的平均结果上逐步改善。作者将这一现象称为定向精炼（directional refinement）：状态模长仍在增长，但与第 16 步状态的余弦相似度趋近 1，相对更新幅度 $\|\Delta \mathbf{z}_k\|/\|\mathbf{z}_k\|$ 从约 0.5 降到约 0.1。解码器入口的 LayerNorm 减弱了沿状态方向的模长增长对输出的影响；这不是特征收敛到不动点，也不同于重新用网格间距 $1/12$ 运行 12 步。

### 损失函数 / 训练策略

训练只在最终步解码并计算损失，比逐步解码的序列监督省去 $K-1$ 次解码器前向与反向计算，但循环本身仍参与反向传播。第一阶段使用线性 Pixel Shuffle 深度头，端到端训练 200K 步（DINOv2 的学习率乘数为 0.1）。预测与真值各自用有效三维点到原点的平均距离的倒数归一化，分别记为 $\hat{s}$ 和 $\bar{s}$。五项损失包括深度和点图的 $\ell_2$ 回归、射线的 $\ell_1$ 回归、相机参数的 $\ell_1$ 回归，以及只用于合成数据的多尺度深度梯度 $\ell_1$ 损失。点图项通过解析合成的三维点联合约束深度和射线。相机项内，平移、旋转四元数和视场角的权重为 $(1,1,0.5)$。

第二阶段换用卷积深度头，冻结深度解码器之外的所有参数，仅微调 40K 步。关闭射线和相机损失，点图项仍用普通 $\ell_2$ 回归，深度项改用置信度加权 $\mathcal{L}_{\text{unc}}(c, \mathbf{a}, \mathbf{b}) = c\|\mathbf{a}-\mathbf{b}\|_2 - \lambda_c \log c$，其中 $\lambda_c=0.2$。

## 实验关键数据

### 主实验
论文比较了 DTU、ETH3D、7-Scenes、ScanNet++ 和 nuScenes。点图先与真值做 Sim(3) 对齐，Rel. L2 是有效点的平均相对误差，IR 是相对误差小于 3% 的点所占比例。位姿 AUC 以每对相机的旋转、平移两个角度误差中的较大者为准。表中 FLOPs 与显存来自单张 A100、24 张输入图像的前向测试，不是端到端延迟。

| 数据集 | 指标 | 本文 (DéjàView) | Pi3 (2025) | VGGT-Ω-1B (2026) | DA3-G (2025) | 优势/说明 |
|---|---|---|---|---|---|---|
| **DTU** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | **0.009**<br/>97.1<br/>83.2<br/>**98.8** | **0.009**<br/>**97.3**<br/>70.2<br/>97.3 | **0.009**<br/>97.2<br/>77.4<br/>98.1 | 0.010<br/>97.1<br/>74.9<br/>97.9 | Rel. L2 并列最低；AUC@30 为 98.8%，低于原表中 VGGT 的 99.8% |
| **ETH3D** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.026<br/>78.3<br/>**66.0**<br/>**95.4** | 0.034<br/>66.8<br/>43.2<br/>84.9 | **0.024**<br/>**78.6**<br/>64.1<br/>**95.4** | 0.129<br/>64.7<br/>55.4<br/>82.4 | 室外复杂场景下位姿精确度超越所有基线，AUC@3 达 66.0% |
| **7-Scenes** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.035<br/>74.2<br/>13.9<br/>81.7 | **0.032**<br/>**77.8**<br/>11.3<br/>81.3 | 0.039<br/>65.3<br/>**21.3**<br/>**87.0** | 0.037<br/>71.1<br/>12.0<br/>80.9 | 点图内点率为 74.2%，比 VGGT-Ω-1B 高 8.9 个百分点 |
| **ScanNet++** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.015<br/>93.3<br/>**79.4**<br/>**98.0** | **0.014**<br/>**94.3**<br/>76.5<br/>97.3 | 0.032<br/>70.6<br/>29.9<br/>87.3 | 0.041<br/>57.8<br/>26.4<br/>80.2 | 密集室内位姿 AUC@3 达 79.4%，超越 Pi3 并领先 VGGT-Ω 49.5 点 |
| **nuScenes** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.067<br/>58.5<br/>**43.4**<br/>85.3 | 0.078<br/>51.0<br/>24.8<br/>82.4 | **0.055**<br/>**62.3**<br/>42.4<br/>**85.5** | 0.080<br/>42.0<br/>37.7<br/>82.0 | 自动驾驶全环视视角下位姿 AUC@3 斩获 43.4% 最佳表现 |
| **五基准平均综合效率** | 参数量 (M) ↓<br/>计算量 (TFLOPs) ↓<br/>显存峰值 (GiB) ↓<br/>平均 IR (%) ↑<br/>平均 AUC@30 ↑ | **117**<br/>**75.9**<br/>**4.9**<br/>**80.3**<br/>**91.8** | 959<br/>153.8<br/>6.6<br/>77.4<br/>88.6 | 1144<br/>99.8<br/>7.9<br/>74.8<br/>90.7 | 1201<br/>178.7<br/>13.0<br/>66.5<br/>84.7 | 以仅 117M 参数（约为竞品 1/10）取得全场最高的 80.3% IR 与 91.8% AUC |

### 消融实验

**1. 循环块架构各组件消融（5个基准平均）：**

| 配置 | 权重共享 | 残差门控 (s_attn, s_mlp) | 状态门控 (s_out) | Rel. L2 ↓ | IR (%) ↑ | AUC@3° (%) ↑ | AUC@30° (%) ↑ | 说明 |
|---|---|---|---|---|---|---|---|---|
| **Decoupled (独立参数)** | ✗ | ✗ | ✗ | 0.056 | 61.1 | 23.0 | 82.0 | 16层完全解耦独立参数基线 |
| **Shared (权重共享)** | ✓ | ✗ | ✗ | 0.045 | 66.4 | 30.2 | 84.8 | Rel. L2 约降 20%；循环块独立权重为原来的 1/16 |
| **Shared + residual gates** | ✓ | ✓ | ✗ | 0.042 | 67.0 | 31.5 | 85.9 | 引入注意力与 MLP 连续时间残差缩放 |
| **Shared + state gate (完整模型)** | ✓ | ✓ | ✓ | **0.040** | **69.2** | **33.3** | **86.9** | 完整时间调制架构，指标全线显著最优 |

**2. 步数训练策略与推理算力旋钮评估：**

| 方案 | 训练步数采样 | 推理步数 $K_{\text{inf}}$ | Rel. L2 ↓ | IR (%) ↑ | AUC@3° (%) ↑ | AUC@30° (%) ↑ | 观察结论 |
|---|---|---|---|---|---|---|---|
| **Fixed $K=12$** | 固定 12 步 | 12 | 0.044 | 67.6 | 30.4 | 85.5 | 专为 12 步固化训练的模型 |
| **Ours (弹性步数)** | Beta(2,1) on [8,16] | 12 | 0.043 | 66.7 | 29.6 | 85.4 | 相对固定 12 步模型，各指标差异约在 3% 以内 |
| **Fixed $K=16$** | 固定 16 步 | 16 | 0.041 | 69.6 | 33.8 | 86.8 | 专为 16 步固化训练的高配模型 |
| **Ours (弹性步数)** | Beta(2,1) on [8,16] | 16 | 0.040 | 69.2 | 33.3 | 86.9 | 相对固定 16 步模型，各指标差异约在 2% 以内 |

### 关键发现
- **权重共享改善了本组对照的结果**：表 4 的两个变体使用相同数据训练 100K 次，均执行 16 次块运算。把 16 个独立块换成一个共享块后，Rel. L2 从 0.056 降到 0.045，AUC@3 从 23.0% 升到 30.2%。循环块部分的独立权重缩为原来的 1/16，不是整个模型的参数量或训练耗时缩为 1/16。
- **固定 16 步运行中，平均指标逐步改善**：图 3 解码同一次运行的中间状态，五个基准的平均点图和位姿指标随步数改善。这不是每个场景都单调改善的保证，也不能推出残差流收敛到精确解。
- **同一检查点可少跑四步**：表 5 中，从 16 步减到 12 步，循环块调用次数减少 25%，AUC@3 从 33.3% 降至 29.6%，AUC@30 从 86.9% 降至 85.4%。这不是端到端延迟的实测降幅，也不同于在相同步数下与固定步数模型比较。

## 亮点与洞察
- **循环权重作为架构归纳偏置**：摆脱了“更强三维模型必须依赖十亿参数骨干”的军备竞赛思维，证明利用单一循环块将注意力重复作用于多视角表征，能够以 117M 超紧凑体积匹敌 1.2B 庞大网络，为移动端与边缘端高保真三维重建指明了路径。
- **连续时间区间的门控调制技巧**：采用包含始末时间正弦编码的轻量 MLP 生成通道级缩放门控 $(\mathbf{s}_{\text{attn}}, \mathbf{s}_{\text{mlp}}, \mathbf{s}_{\text{out}})$，既打破了循环网络跨步数同质化问题，又保持了时间步长的无限分辨率插值能力。
- **免解码器中间监督训练**：避开了传统 RAFT 等循环流方法对每一个子步骤强行调用解码头计算损失的冗余开销，仅在最终步对残差流计算损失，极大地解放了端到端前向与反向梯度的训练效率。

## 局限与展望
- **超出训练区间后，不同指标退化的时点不同**：附录 D 中，位姿 AUC@3 在训练上限附近达到峰值后开始下降；AUC@30 和点图 Rel. L2 到约 30 步仍较稳定，再继续迭代才明显退化。作者观察到少数特征通道持续增长，并用这一现象解释最终退化；结果不表示第 17 步就全面失效。
- **动态物体与时变场景缺失建模**：当前模型基于刚性静态多视角几何假设构建，面对输入视角中存在行人、车辆位移等动态干扰时容易产生拖影与伪影。
- **与固定步数模型各有得失**：在相同步数下，弹性模型的 AUC@3 在 12 步和 16 步分别低 0.8 和 0.5 个百分点，但两档的 Rel. L2 都更低。不能把位姿指标的差距概括为所有指标都退化。

## 相关工作与启发
- **vs VGGT / Pi3 / Depth Anything 3**: 现有 SOTA 模型普遍依赖数十层独立参数的超深 Transformer 堆叠（参数量 900M~1.2B），推理延迟与显存开销巨大且不可动态调节；DéjàView 采用单一循环块设计，以 117M 参数取得更优的综合几何与位姿精度，并将推理计算量转变为连续可控旋钮。
- **vs RAFT / FlowFormer 等光流循环架构**: 传统方法依赖轻量级 GRU 循环更新器在固定特征提取器构造的代价体上迭代，特征推理与几何更新严格分离，且每一步均需解码计算密集损失；DéjàView 将跨视角全局注意力直接嵌入循环块内部，实现了特征表征与几何推演的端到端深度交织。
- **vs RAPTOR / ALBERT 等权重共享模型**: ALBERT 探索了语言建模中的参数共享，RAPTOR 依赖预训练 ViT 教师网络的蒸馏收缩；DéjàView 首次在端到端三维几何重建任务中证实了直接任务监督下权重共享循环块的优越性，且通过连续时间调制消除了蒸馏依赖。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将连续时间调制的循环 Transformer 成功引入端到端多视角三维几何重建，突破了参数堆叠的思维定势。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 大基准、全景对比 8 种前馈基线、细致探测残差流动态与严密消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述深刻，残差流定向收敛的数理与实验分析逻辑极为严谨清晰。
- 价值: ⭐⭐⭐⭐⭐ 为轻量化、边缘端实时 3D 重建与可调节推理计算（Test-Time Compute）提供了全新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[NeurIPS 2026\] ControlFlow3D: Distilling Multi-View Knowledge into Latent Flow Matching for Point Cloud Upsampling](https://papernotes.org/NeurIPS2026/3d_reconstruction/controlflow3d_distilling_multi-view_knowledge_into_latent_flow_matching_for_poin/)
- [\[NeurIPS 2026\] 3D Point Splatting for mmWave Radar Novel View Synthesis](https://papernotes.org/NeurIPS2026/3d_reconstruction/3d_point_splatting_for_mmwave_radar_novel_view_synthesis/)
- [\[NeurIPS 2026\] Feedforward Novel View Synthesis for Heterogeneous Cameras](https://papernotes.org/NeurIPS2026/3d_reconstruction/feedforward_novel_view_synthesis_for_heterogeneous_cameras/)
- [\[NeurIPS 2026\] Enhancing Novel View Synthesis via Geometry Grounded Set Diffusion](https://papernotes.org/NeurIPS2026/3d_reconstruction/enhancing_novel_view_synthesis_via_geometry_grounded_set_diffusion/)

</div>

<!-- RELATED:END -->
