---
title: >-
  [论文解读] MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation
description: >-
  [ICLR 2027][视频生成][相机控制视频生成] 本文提出了一种严格保范的相对相机位置编码 MeRoPE，通过按查询相机分组、将射线局部旋转、原始度量平移与球面极线视差锚点解耦为正交旋转块，在保留真实物理尺度的同时彻底消除大基线场景下的注意力对数与特征范数爆炸，在 nuScenes 和 PanShot 基准上均取得了最佳的旋转-平移联合一致性。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "相机控制视频生成"
  - "旋转位置编码"
  - "度量位姿"
  - "极线视差"
  - "视频扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation

**会议**: ICLR 2027  
**arXiv**: [2609.01252](https://arxiv.org/abs/2609.01252)  
**OpenReview**: [https://openreview.net/forum?id=RAEvAORlmQ](https://openreview.net/forum?id=RAEvAORlmQ)  
**论文**: [Project Page](https://qiaozhijian.github.io/merope)  
**领域**: 视频生成  
**关键词**: 相机控制视频生成, 旋转位置编码, 度量位姿, 极线视差, 视频扩散模型  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/](https://papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/)  

## 一句话总结
本文提出了一种严格保范的相对相机位置编码 MeRoPE，通过按查询相机分组、将射线局部旋转、原始度量平移与球面极线视差锚点解耦为正交旋转块，在保留真实物理尺度的同时彻底消除大基线场景下的注意力对数与特征范数爆炸，在 nuScenes 和 PanShot 基准上均取得了最佳的旋转-平移联合一致性。

## 研究背景与动机
在自动驾驶仿真、机器人场景模拟等相机可控视频生成任务中，几何感知位置编码（Geometry-aware PE）能让注意力机制直接感知相机外参与每个视觉 token 的观测射线，而无需在推理时依赖易出错的显式 3D 点云渲染或深度估计代理。然而，现有方法在面对真实世界的**度量级（metric）**相机轨迹时面临严重瓶颈：以 CaPE、GTA、PRoPE 和 UCPE 为代表的齐次射影编码将旋转和平移打包进非正交矩阵，使物理平移以未归一化的线性内积形式进入注意力计算；当基线长度拉大时，平移项会导致 pre-softmax 注意力对数和对齐后的 value 特征范数随基线无界增长，数值上压制旋转几何与视觉语义，甚至使末帧查询把越来越多注意力错分给遥远的早期帧。而若强行对平移归一化或转到像素平面重投影（如 URoPE、RayRoPE），又会引入单目尺度模糊或丢失真实物理尺度，且依赖数据集特定的深度区间或深度预测。

这一困境折射出相机位置编码的三项核心诉求之间的结构性冲突：（A）不依赖场景深度假设、保留完整度量相对位姿 $T_i^{-1}T_j$；（B）严格的逐 token 因式分解（即每个 query 和 key 仅用自身位姿独立变换，无缝兼容标准注意力）；（C）严格保范（酉/正交）的注意力作用算子，防止随基线长度放大特征与分数。作者在附录 Theorem 1 中严格证明了这三者构成一个**不可能三角**：在有限维连续映射下，任何同时满足（A）（B）（C）的编码在平移子群上必然退化为单位阵（即对所有非零度量平移完全盲视），因为 $SE(3)$ 半直积共轭要求有限平移频率谱在所有 $SO(3)$ 旋转下保持不变，从而被迫坍缩为零向量。

既然自动驾驶与多镜头相机控制同时离不开度量保真度（A）与跨基线数值稳定性（C），合理的突破口便是放宽逐 token 分解（B），改以查询相机为参考系分组构造相对几何算子。**核心 idea：通过按查询相机分组打破不可能三角，将相对射线朝向、原始度量平移与沿球面极线弧采样的视差锚点全部编码为分块对角的正交旋转算子（MeRoPE），并通过轻量级并行相机注意力分支注入预训练视频 DiT。**

## 方法详解

### 整体框架
MeRoPE 面向预训练视频扩散 Transformer（DiT），通过一个与主干自注意力并行的轻量级相机自注意力分支（CamSA）注入几何控制，输出经零初始化线性层残差加回主干，确保初始化时不破坏预训练表征。对于来自查询相机 $i$ 的 patch $a=(i,p)$ 与键相机 $j$ 的 patch $b=(j,q)$，框架先将每个像素 patch 映射为标定好的单位观测射线，再按查询相机 $i$ 分组，在注意力头内部拼接四个相互正交的子块构成完整的相对变换算子 $\mathcal{U}_{ab}$：射线局部最小旋转块、查询系度量平移 RoPE 块、球面视差锚点块以及主干原有的时空 RoPE 块，使注意力分数与 value 聚合在任意物理基线下都严格保范且对全局刚体坐标变换不变。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入：视频 latent +<br/>标定相机位姿与像素射线"] --> B["查询相机分组<br/>以查询相机 i 为参考系"]
    subgraph S1["正交分块相对位姿与视差编码"]
        direction TB
        C1["射线局部 MinRot 旋转块<br/>Rodrigues 最小旋转构造局部坐标系"]
        C2["查询系度量平移 RoPE<br/>多频对数波长映射原始物理位移"]
        C3["球面极线视差锚点编码<br/>沿大圆弧采样角视差旋转节点"]
        C4["主干原生时空 RoPE<br/>保留时间与像面 (x, y) 频段"]
    end
    B --> S1
    S1 --> D["分块对角正交算子拼接<br/>U_ab = disp ⊕ rot ⊕ trans ⊕ native"]
    D --> E["并行相机注意力分支注入<br/>零初始化投影残差接入 DiT 主干"]
    E --> F["输出：相机可控生成视频"]
```

### 关键设计

**1. 射线局部 MinRot 旋转块：无奇异点地编码异构镜头间的相对射线朝向**

为了摆脱固定针孔内参限制、支持广角和鱼眼等异构镜头，同时避免 UCPE 的叉积局部坐标系在垂直视场角接近 $180^\circ$（射线俯仰角达 $\pm 90^\circ$）时退化的缺陷，MeRoPE 为每个标定单位观测射线构造 Rodrigues 最小旋转（MinRot）局部坐标系，直接将光轴 $\mathbf{e}_z$ 沿最短测地线旋转到相机系射线 $\mathbf{d}_{i,p}^c$：

$$A_{i,p} = I + [\mathbf{v}_{i,p}]_\times + \frac{[\mathbf{v}_{i,p}]_\times^2}{1 + c_{i,p}}, \quad \mathbf{v}_{i,p} = \mathbf{e}_z \times \mathbf{d}_{i,p}^c,\; c_{i,p} = \mathbf{e}_z^\top \mathbf{d}_{i,p}^c$$

该构造仅在完全背向的 $-180^\circ$ 处存在奇异点，覆盖所有前向广角与鱼眼视场。将局部坐标系变换到世界系后，查询射线与键射线之间的相对旋转 $A_{i,p}^\top R_i^\top R_j A_{j,q}$ 被重复 $m$ 次以直和形式构成正交子块 $\mathcal{U}_{ab}^{\mathrm{rot}}$，既细粒度刻画了像素级视线夹角，又严格保持特征范数不变。

**2. 查询系度量平移 RoPE：保留原始物理尺度并彻底消除大基线对数爆炸**

齐次矩阵编码（如 GTA、UCPE）的根源问题是平移以非正交块进入注意力，导致得分随 $\|\mathbf{o}_j - \mathbf{o}_i\|_2$ 线性膨胀。MeRoPE 将相对位移先投影到查询相机坐标系 $\Delta\mathbf{o}_{j|i} = R_i^\top(\mathbf{o}_j - \mathbf{o}_i)$，从而严格保证全局刚体坐标变换不变性；随后在预设波长区间 $[\lambda_{\min}, \lambda_{\max}]$（主实验中取 $[0.5, 200]\,\text{m}$）内按对数均匀构造 $K$ 组角频率 $\omega_k = 2\pi/\lambda_k$，将 $x, y, z$ 三个坐标轴的原始物理位移映射为二维旋转相位：

$$\mathcal{U}_{ij}^{\mathrm{trans}} = \bigoplus_{c \in \{x,y,z\}} \bigoplus_{k=0}^{K-1} \operatorname{Rot}\!\big(\omega_k [\Delta\mathbf{o}_{j|i}]_c\big)$$

因为每个二维块都是严格正交的平面旋转矩阵，无论相机移动几米还是上百米，平移编码都不会放大任何特征范数或 pre-softmax 分数，同时多频波长兼顾了近距离精细位姿感知与长距离无混叠表达。

**3. 球面极线视差锚点编码：无需深度预测或数据集特定区间的跨视角对应先验**

上述旋转与平移算子是场景无关的，无法直接提示网络静态场景中的潜在跨视角对应关系；而现有做法要么像 CamCo 那样硬限制注意力只在 2D 极线上交互，要么像 URoPE/RayRoPE 那样依赖像素平面重投影与启发式深度区间或预测深度。MeRoPE 利用球面几何性质指出：当 3D 点深度从 $\infty$ 变化到 $0$ 时，键射线在查询相机单位球面上的投影会扫过一条从变换后键射线方向 $\mathbf{u}_\infty = R_i^\top R_j \mathbf{d}_{j,q}^c$ 到极点单位向量 $\mathbf{e} = \Delta\mathbf{o}_{j|i}/\|\Delta\mathbf{o}_{j|i}\|_2$ 的有界大圆弧。

据此，MeRoPE 沿该大圆弧按 $L$ 个固定角视差比例 $\rho_\ell \in [0, 1]$（主实验中取 6 个非均匀比例 $\{0, 0.05, 0.15, 0.4, 0.7, 1\}$）采样候选方向 $\mathbf{u}_{i,\beta_\ell}$，并用 MinRot 旋转矩阵构造查询射线到各候选方向的相对旋转，组成正交视差块：

$$\mathbf{u}_{i,\beta_\ell} = \cos(\rho_\ell \beta_{\max})\,\mathbf{u}_\infty + \sin(\rho_\ell \beta_{\max})\,\hat{\mathbf{t}}, \qquad \mathcal{U}_{(i,p),(j,q)}^{\mathrm{disp}} = \bigoplus_{\ell=1}^{L} \bigoplus_{k=1}^{n} \big(A_{i,p}^\top A_{i,\beta_\ell}\big)$$

其中 $\beta_{\max} = \arccos(\mathbf{e}^\top \mathbf{u}_\infty)$，$\hat{\mathbf{t}}$ 是极点方向垂直于 $\mathbf{u}_\infty$ 的单位切向量；当相机重合或极点与射线共线等退化情形出现时，所有锚点平滑坍缩至 $\mathbf{u}_\infty$ 避免除零。这些锚点不强行裁切注意力连接，而是作为固定几何节点，由网络结合视觉内容自行判断真实对应。

**4. 分块对角拼接与并行相机注意力分支注入：兼顾保范特性与预训练表征保护**

四个子块通过直和拼成完整正交算子 $\mathcal{U}_{ab} = \mathcal{U}^{\mathrm{disp}} \oplus \mathcal{U}^{\mathrm{rot}} \oplus \mathcal{U}^{\mathrm{trans}} \oplus \mathcal{U}^{\mathrm{native}}$，满足 $\mathcal{U}_{ab}^\top \mathcal{U}_{ab} = I$。在 Wan2.2 TI2V-5B（单头维度 $d=128$）主实验中，通道划分为 $36 + 36 + 24 + 32$（对应 6 个视差锚点各 2 组三元组、12 组射线旋转三元组、3 轴 × 4 频平移、以及 16D 时间 + 8D $x$ + 8D $y$ 原生 RoPE）。该算子部署在压缩比为 $C=4$ 的并行相机自注意力分支（CamSA）中，每隔一层交替注入 15 个 DiT 块，并通过零初始化线性层残差融合回主干，既保护预训练生成质量，又将查询分组带来的局部开销摊薄到全模型级别。

### 损失函数 / 训练策略
驾驶场景主实验基于 Wan2.2 TI2V-5B 主干，联合 nuScenes 真实训练集（103.6k 片段）与 World Engine 在 3D Gaussian 环境中渲染的宽横向/转弯合成轨迹（244.1k 片段），共 347.7k 条序列。为缓解自动驾驶数据前向直行占主导的分布偏置，作者对轨迹做 $k$-means 聚类并以 $1\,\text{m}$ Fréchet 距离阈值进行 NMS 筛选代表性运动原型，训练时按轨迹簇类别均衡采样。模型分辨率为 $288\times 512$、49 帧（前 9 帧作为图像条件），使用 AdamW（常数学习率 $1\times 10^{-5}$、无 warmup、权重衰减 0.01、bfloat16），在 64 张 H20 上以全局 batch size 64 训练 20k 步。PanShot 多镜头实验则基于 Wan2.1-T2V-1.3B，在 8 张 H20 上按匹配协议训练 10k 步。

## 实验关键数据

### 主实验
驾驶基准在 nuScenes 验证/测试集抽取的 128 条序列及其左/右转增强共 384 条轨迹上评测（用 VGGT-$\Omega$ 恢复生成视频的相机位姿），视觉质量在 512 条片段上统计 FID 与 FVD；所有基线均在同一 Wan2.2 TI2V-5B 主干与 15 块交替注入配置下重训：

| 方法 | $\text{rot}^\circ \downarrow$ | $\text{tr}\% \downarrow$ | $\text{AUC}@3 \uparrow$ | $\text{AUC}@10 \uparrow$ | $\text{CamMC} \downarrow$ | $\text{FID} \downarrow$ | $\text{FVD} \downarrow$ |
|------|------|------|------|------|------|------|------|
| No camera PE | 5.57 | 5.94 | 17.21 | 52.05 | 7.96 | 21.06 | 153.31 |
| RayRoPE | 1.83 | 2.97 | 36.56 | 76.62 | 2.78 | 21.21 | 150.26 |
| PRoPE | 1.53 | 3.10 | 42.11 | 78.58 | 2.67 | 20.40 | 142.16 |
| RayNova | 1.56 | 3.02 | 41.19 | 78.42 | 2.66 | 20.15 | 144.91 |
| CameraCtrl-style | 1.54 | 3.07 | 42.57 | 78.90 | 2.63 | 20.13 | 142.23 |
| URoPE | 1.66 | **2.67** | **44.41** | **79.92** | 2.53 | 19.98 | 135.63 |
| GTA | 1.44 | 3.03 | 40.53 | 77.72 | 2.49 | 20.00 | 141.84 |
| UCPE | 1.39 | 2.95 | 41.21 | 78.38 | 2.45 | 20.20 | 136.40 |
| **MeRoPE (本文)** | **1.37** | 2.84 | 42.11 | 79.47 | **2.32** | **19.82** | **134.15** |

在涵盖针孔、广角到鱼眼镜头（$\text{FoV}$ 高达 $173^\circ$）的 PanShot 基准（272 条测试片段，Wan2.1-T2V-1.3B 主干）上，分别测试开启与关闭条件位姿近深度归一化（near-depth normalization）的表现：

| 方法 | Norm On: $\text{RotErr} \downarrow$ | Norm On: $\text{TransErr} \downarrow$ | Norm On: $\text{CamMC} \downarrow$ | Norm Off: $\text{RotErr} \downarrow$ | Norm Off: $\text{TransErr} \downarrow$ | Norm Off: $\text{CamMC} \downarrow$ |
|------|------|------|------|------|------|------|
| GTA | 5.14 | 19.85 | 22.59 | 5.30 | 22.70 | 25.34 |
| PRoPE | 5.10 | 20.38 | 23.02 | 5.11 | 23.04 | 25.58 |
| UCPE | **4.22** | 15.15 | 17.50 | **4.40** | 17.91 | 20.13 |
| **MeRoPE (本文)** | 4.57 | **10.99** | **13.88** | 4.82 | **12.66** | **15.56** |

### 消融实验
在 nuScenes 上固定头维度 $d=128$（去掉的子块以单位阵填充）对三个核心几何子块做消融：

| 配置 | $\text{rot}^\circ \downarrow$ | $\text{tr}\% \downarrow$ | $\text{AUC}@3 \uparrow$ | $\text{AUC}@10 \uparrow$ | $\text{CamMC} \downarrow$ | 说明 |
|------|------|------|------|------|------|------|
| Full MeRoPE (rot + trans + disp) | 1.37 | **2.84** | 42.11 | 79.47 | **2.32** | 完整模型，tr% 与 CamMC 最佳 |
| Rot. + trans. | **1.36** | 3.09 | 38.82 | 77.50 | 2.40 | 去掉视差锚点，AUC 与 tr% 均下降 |
| Disparity + trans. | 1.66 | 2.88 | 40.60 | 78.82 | 2.56 | 去掉射线旋转，旋转误差明显增大 |
| Disparity + rot. | 1.48 | 4.31 | **44.42** | **79.78** | 3.66 | 去掉度量平移，tr% 与 CamMC 严重恶化 |
| Disparity only | 1.59 | 4.01 | 43.19 | 79.53 | 3.56 | 仅保留视差锚点，缺尺度约束 |
| Rotation only | 1.41 | 4.01 | 42.52 | 78.33 | 3.35 | 仅保留射线旋转，平移误差高 |
| Translation only | 2.59 | 3.09 | 30.64 | 73.50 | 3.50 | 仅保留度量平移，朝向控制最差 |

### 关键发现
- **三个子块职责高度互补**：去掉度量平移后 $\text{tr}\%$ 从 2.84 飙升至 4.31、$\text{CamMC}$ 从 2.32 恶化到 3.66（尽管仅评估平移方向的 AUC 反而略高，印证 AUC 对平移幅值不敏感）；射线旋转主导朝向精度（加回后 $\text{rot}^\circ$ 从 1.66 降至 1.37）；视差锚点在不损旋转精度的前提下显著改善跨视角追踪（将 $\text{AUC}@3$ 从 38.82 提升至 42.11）。
- **多频波长与中层集中效应**：附录 C.1 表明，单频平移（Single-ff）会让 $\text{CamMC}$ 从 2.32 恶化到 3.01；各层残差幅值高度集中在中层，仅在峰值两层（Blocks 11, 13）注入相机分支就能减少 87% 的分支计算量，而 $\text{CamMC}$ 仅微升至 2.43。并行 CamSA 在旋转和综合指标上优于直接改写原生注意力的 ReRoPE。
- **系统开销被主干有效摊薄**：附录 C.2 测得单个 CamSA 块因按查询相机展开 K/V，延迟约为 UCPE 的 2.5×（12.47 ms vs 5.03 ms）、峰值显存约 3×（1.21 GiB vs 0.40 GiB）；但在 5.14B 全模型（4×H20）下，训练吞吐仅降 3.3%（4.70 vs 4.86 clips/s），去噪推理吞吐降 5.9%，显存增幅不超过 2.7%。
- **关闭归一化后的鲁棒性与历史记忆扩展**：在 PanShot 上关闭近深度归一化、直接输入原始物理位移时，所有方法误差均上升，但 MeRoPE 涨幅最小且保持最低 $\text{TransErr}$（12.66 vs UCPE 17.91）。此外附录 C.3 展示了 MeRoPE 与检索历史帧结合的能力，采用自注意力融合（History SA）配合当前帧 dropout 和侧向冲突训练，可将 nuScenes 的 FVD 从 134.15 大幅降至 104.41。

## 亮点与洞察
- **形式化相机位置编码的不可能三角**：作者没有停留在经验调参，而是通过群表示论（Theorem 1）严格证明了「完整度量相对位姿 + 逐 token 分解 + 酉保范」三者不可兼得，为整个几何位置编码领域的取舍建立了清晰的理论坐标。
- **球面大圆弧上的有界角视差锚点**：把无界且依赖数据集先验的度量深度区间转化为单位球面上 $[0, 1]$ 的有界角视差比例，既保持了跨针孔/广角/鱼眼镜头的射线统一接口，又省去了额外的深度预测网络。
- **可迁移的查询分组与中层稀疏注入思路**：任何需要在注意力中嵌入非交换李群（如 $SE(3)$）度量相对关系的多视角生成或世界模型任务，都可借鉴「查询分组 + 正交多频相位」范式；而相机调制集中在中层（Blocks 11, 13 贡献超一半残差）的现象，也为后续视频 DiT 控制器的轻量化部署提供了直接切入点。

## 局限与展望
- **查询相机分组带来的局部计算与显存开销**：作者坦言按查询相机构造独立的 K/V 张量使单块 CamSA 延迟和峰值显存增至逐 token 方法的 2.5×–3×；若帧数或视图数进一步拉长，这一开销会更显著。
- **超长基线混叠与 PanShot 旋转微弱落后**：多频平移 RoPE 依赖预设波长上限 $\lambda_{\max}=200\,\text{m}$，在超长程轨迹上仍可能出现周期性相位混叠；此外在 PanShot 上 MeRoPE 的平移误差大幅领先，但旋转误差（4.57/4.82）略逊于 UCPE（4.22/4.40），说明头维度在视差、旋转与平移间的通道分配仍有权衡空间。
- **工程与算法改进方向**：开发融合的分组注意力核函数（fused grouped-attention kernel）或分批处理查询相机组，可避免显式展开 K/V 带来的显存峰值；同时可结合中层稀疏注入策略（仅在关键中间层启用完整分组编码）进一步压缩推理成本。

## 相关工作与启发
- **vs GTA / PRoPE / UCPE**: 这些齐次射影编码同时满足（A）和（B），但非正交平移块导致大基线下注意力对数和特征范数无界增长；MeRoPE 放宽（B）换取严格保范（C），在 nuScenes 上以 2.32 CamMC 领先 UCPE（2.45），在 PanShot 上将 TransErr 从 15.15 压低至 10.99。
- **vs URoPE / RayRoPE / CRePE**: 这些方法通过像素平面重投影和深度锚点/预测深度引入几何对应，但受限于单目尺度模糊（不满足 A）或非严格保范；MeRoPE 在球面射线空间直接用有界角视差编码对应先验，同时保留原始度量平移，在 CamMC、FID、FVD 上均优于 URoPE 与 RayRoPE。
- **vs RayNova / ViewRope**: 二者保持逐 token 分解与保范（B+C），但 RayNova 依赖固定世界坐标系、ViewRope 丢弃度量平移，均牺牲了（A）；MeRoPE 通过查询系相对编码保持全局刚体不变性与完整度量控制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从群表示论角度给出相机相对位置编码的不可能三角定理，并据此设计出保范度量旋转编码与球面极线视差锚点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖大基线自动驾驶（nuScenes）与多镜头畸变（PanShot）两大互补基准，同主干对比 8 种基线，并配有组件、架构、系统开销与历史检索消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定位精准，理论推导、几何构造与实验分析层层递进，图表清晰直观。
- 价值: ⭐⭐⭐⭐⭐ 直接解决了真实度量轨迹下视频生成相机控制失稳的共性痛点，对自动驾驶世界模型与通用多镜头视频生成均有很强的实用与启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)
- [\[CVPR 2026\] Rethinking Position Embedding as a Context Controller for Multi-Reference and Multi-Shot Video Generation](../../CVPR2026/video_generation/rethinking_position_embedding_as_a_context_controller_for_multi-reference_and_mu.md)
- [\[CVPR 2026\] ReDirector: Creating Any-Length Video Retakes with Rotary Camera Encoding](../../CVPR2026/video_generation/redirector_creating_any-length_video_retakes_with_rotary_camera_encoding.md)
- [\[CVPR 2026\] Unified Camera Positional Encoding for Controlled Video Generation](../../CVPR2026/video_generation/unified_camera_positional_encoding_for_controlled_video_generation.md)
- [\[ICCV 2025\] ReCamMaster: Camera-Controlled Generative Rendering from A Single Video](../../ICCV2025/video_generation/recammaster_camera-controlled_generative_rendering_from_a_single_video.md)

</div>

<!-- RELATED:END -->
