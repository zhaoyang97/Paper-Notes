---
title: >-
  [论文解读] SCOPE-4D: Endoscopic 4D Geometry Foundation Models
description: >-
  [ICLR 2027][医学图像][内窥镜 4D 重建] SCOPE-4D 是首个面向单目内窥镜视频的前馈 4D 几何基础模型，通过构建包含约 5,000 个片段的 SCOPE-5K 数据集并提出公共-残差运动（CRM）分解，在单次前向传播中联合预测相机参数、稠密 3D 几何与 3D 组织轨迹，在域内和跨域内窥镜基准上均显著刷新几何重建与跟踪精度。
tags:
  - "ICLR 2027"
  - "医学图像"
  - "内窥镜 4D 重建"
  - "几何基础模型"
  - "组织形变跟踪"
  - "公共-残差运动"
  - "相机位姿估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SCOPE-4D: Endoscopic 4D Geometry Foundation Models

**会议**: ICLR 2027  
**arXiv**: [2610.02343](https://arxiv.org/abs/2610.02343)  
**OpenReview**: [https://openreview.net/forum?id=Y0HJnuGgus](https://openreview.net/forum?id=Y0HJnuGgus)  
**论文**: [Project Page](https://chaoyizh.github.io/SCOPE-4D-page/)  
**领域**: 医学图像  
**关键词**: 内窥镜 4D 重建, 几何基础模型, 组织形变跟踪, 公共-残差运动, 相机位姿估计  
**网页版**: [https://papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/](https://papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/)  

## 一句话总结
SCOPE-4D 是首个面向单目内窥镜视频的前馈 4D 几何基础模型，通过构建包含约 5,000 个片段的 SCOPE-5K 数据集并提出公共-残差运动（CRM）分解，在单次前向传播中联合预测相机参数、稠密 3D 几何与 3D 组织轨迹，在域内和跨域内窥镜基准上均显著刷新几何重建与跟踪精度。

## 研究背景与动机
内窥镜导航、手术规划和机器人辅助操作高度依赖狭小腔道与受限视野内的空间几何理解。通用视觉领域近年涌现出 DUSt3R、VGGT、VGGT-$\Omega$ 与 D4RT 等前馈几何基础模型，摆脱了传统 SfM/MVS 以及 EndoNeRF、EndoGaussian 等逐序列优化方法的耗时拟合。但把这类模型直接搬到内窥镜场景时，效果仍远不如自然场景；现有内窥镜前馈方法如 AF-SfMLearner 依赖自监督光度重建，在弱纹理和组织形变下极易产生歧义，而 Endo3R、Endo-FASt3R 等适配通用先验的方法也因缺乏足够的内窥镜几何监督而泛化受限。

打造真正可靠的内窥镜 4D 几何基础模型面临两道硬骨头。其一是大规模高质量几何标注稀缺：SCARED 和 C3VD 等现有基准多来自猪尸体或物理体模，临床外观与形变覆盖极窄；而在真实临床视频上直接跑 SfM/MVS，会因弱纹理、镜面反光、液体、出血与剧烈光照变化导致局部特征匹配大面积失效。其二是相机运动与组织形变的固有耦合：内窥镜画面同时混杂了镜体移动、呼吸等整体一致性组织运动，以及器械牵拉引起的局部非刚性形变，仅靠相机与深度监督无法约束组织点随时间的演化方式，模型甚至会在相机完全静止时把组织形变误判为相机移动，进而引发轨迹漂移与重建表面重影。

本文同时从数据供给与运动结构建模两头破局：一方面设计了一套结合 VLM 筛选、跟踪辅助 SfM 与相机条件稠密重建的半自动标注流水线，把真实临床视频与立体微创视频补全为大规模多源数据集 SCOPE-5K；另一方面把组织运动显式分解为整体共享的刚体运动与受零残差锚点约束的局部残差形变。**核心 idea：在 VGGT-$\Omega$ 几何主干上联合进行 SCOPE-5K 几何监督微调与公共-残差运动（CRM）轨迹监督，使单次前向传播即可解耦相机运动、整体组织平移与局部器械形变，同时提升相机位姿、稠密深度与 3D 组织跟踪精度。**

## 方法详解

### 整体框架
SCOPE-4D 接收一段未标定的单目 RGB 内窥镜视频 $\mathcal{I}=(I_0,\dots,I_{T-1})$，以首帧 $t=0$ 为参考坐标系，在单次前向传播中同步输出每帧的相机内参 $\mathbf{K}_t$、相机位姿 $C_t\in\mathrm{SE}(3)$、稠密深度图 $D_t$、参考系下的稠密点图 $P_t$ 以及参考帧各像素随时间演化的 3D 组织轨迹 $\widehat{X}_t$。整个工作由数据与模型两部分闭环支撑：离线阶段通过 SCOPE-5K 数据筛选与几何标注流水线构建覆盖胃肠镜与腹腔镜的大规模监督；在线前馈阶段以预训练 VGGT-$\Omega$ 提取跨视角几何特征，一路经相机与深度头解码 3D 几何，另一路将 4 个中间层特征投影至运动 Transformer，通过公共-残差运动（CRM）头解码公共运动、残差基与锚点权重，作用于参考点云得到稠密 3D 组织轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始临床/立体内窥镜视频"] --> B["SCOPE-5K 筛选与几何标注<br/>VLM筛选→MFT-SfM/SAV→MapAnything+QC"]
    B -->|几何与轨迹监督| C["几何监督微调<br/>VGGT-Ω主干提取跨视角特征"]
    D["单目 RGB 视频输入"] --> C
    C --> E["相机与深度解码头<br/>内参 K、位姿 C、深度 D、点图 P"]
    C -->|4层中间特征投影| F["公共-残差运动（CRM）<br/>运动Transformer→公共扭转+残差基+锚点权重"]
    E -->|参考帧点图 P0| G["联合几何与运动预测<br/>SE(3)复合变换输出稠密 3D 轨迹"]
    F --> G
```

### 关键设计

**1. SCOPE-5K 筛选与几何标注：用 VLM、像素跟踪与先验补全解决临床视频无标注难题**

真实临床内窥镜视频充斥着贴壁红屏、气泡、冲洗、剧烈运动模糊和纯旋转片段，直接跑传统 SfM/MVS 极易崩溃。针对单目临床数据集 EndoMapper-Real，流水线先用 Gemini 3.5 Flash 作为 VLM 评审，按结构可见度（区分真正肠腔皱襞与高亮反光）、相机平移视差、无遮挡程度和清晰度四个独立维度对整段视频打分切章，再叠加模糊、曝光和纹理等帧级过滤，切出 50–300 帧的连贯片段。在几何重建阶段，作者弃用易在弱纹理黏膜上断连的局部特征匹配，改用长时像素跟踪器 MFT 生成帧间对应关系送入增量式 SfM 恢复相机轨迹，并用 LoMa 与 SIFT+LightGlue 两个独立匹配源做跨源轨迹一致性校验；随后将恢复的位姿和内参作为条件输入 MapAnything，借助其几何先验生成稠密深度与点云，规避传统 MVS 光度匹配在反光与变光照下的失效。

对于自带机器人运动学相机位姿的立体视频 StereoMIS，流水线直接用 Stereo Any Video（SAV）从校正双目图像估计视差并按 $d=f_x b/\text{disparity}$ 转为稠密深度。所有生成片段都必须经过严格的多维度几何质控（包括 $\ge 90\%$ 帧注册率、点云最大连通分量 $\ge 90\%$、稀疏-稠密深度一致性以及跨源位姿残差硬阈值），最终从 93 段 EndoMapper-Real 原始录像中筛选保留 2,379 个高质量片段，与既有数据集及新建的体模/临床评测集汇集成 4,910 个片段（约 57.9 万帧）的 SCOPE-5K，经人工抽检核验不合格率仅 1.18%。

**2. 几何监督微调：面向内窥镜域的统一前馈 3D 先验学习**

通用几何基础模型虽然在自然场景预训练充分，但面对管状肠腔、近距离透视畸变和镜面反射组织时仍存在明显的域偏移。作者以预训练 VGGT-$\Omega$ 作为共享图像编码器与跨视角注意力主干，利用 SCOPE-5K 的相机与深度标注执行几何监督微调（记为 $\text{SCOPE-4D}_{\text{SFT}}$），将第一帧设为共享参考坐标系，由相机头与深度头分别解码每帧内参、外参位姿和深度图，再反投影构建参考系稠密点图。训练采用与 MapAnything 一致的尺度归一化与鲁棒损失，并对真实临床图像的像素损失施加 5% 截断均值（trimmed mean），有效吸收伪标签边缘噪声，为后续动态运动建模打下稳定的静态几何基底。

**3. 公共-残差运动（CRM）：用公共刚体与零残差锚点解耦整体呼吸与局部器械形变**

通用 4D 模型 SM4RT 采用的 Structure-of-Motion（SoM）用一组共享运动基加权混合每个点的运动，但在内窥镜里，呼吸或蠕动引起整片组织协同移动，而器械接触只导致局部形变——单一混合机制要么把局部形变泄漏到周边组织，要么在压制局部形变时把整体组织运动也一并冻住。CRM 将任意参考像素 $x$ 在时刻 $t$ 的 3D 变换拆成两步：先施加逐点相关的局部残差刚体变换 $T_r(x,t)$，再左乘整帧共享的公共刚体变换 $T_c(t)$。每类变换均用六维李代数扭转（twist）$\xi=(v,\omega)$ 经 $\mathrm{SE}(3)$ 指数映射参数化，模型每帧预测 1 个公共扭转 $\xi_c(t)$ 与 $K-1$ 个残差基扭转 $\{\Delta\xi_k(t)\}_{k=1}^{K-1}$（实验取 $K=10$），并固定第 0 个基为零残差锚点 $\Delta\xi_0(t)\equiv 0$；参考帧每个像素预测时不变的 softmax 权重 $q_k(x)$ 来线性组合残差基，最终位置为：

$$\widehat{X}(x,t)=T_c(t)T_r(x,t)X(x,0),\qquad T_c(t)=\operatorname{Exp}(\xi_c(t)),\quad T_r(x,t)=\operatorname{Exp}\!\Bigl(\sum_{k=1}^{K-1}q_k(x)\Delta\xi_k(t)\Bigr)$$

这一构造带来明确的理论上界：对参考点 $p=X(x,0)$，其偏离公共刚体运动的距离满足 $\|\widehat{X}(x,t)-T_c(t)p\|_2\le (1-q_0(x))B(p,t)$，其中 $B(p,t)$ 仅取决于残差基幅值与 $p$。当未受器械扰动的组织点将锚点权重 $q_0(x)$ 拉向 1 时，局部残差自动坍缩为零，而该点依然顺畅地跟随 $T_c(t)p$ 做整体运动，不会像 SoM 那样在零混合扭转下丧失共享运动能力。

**4. 联合几何与运动预测：共享主干反向塑形以消除相机-形变歧义**

如果运动分支与几何主干割裂，轨迹预测就无法反过来帮相机位姿“看清”画面变化究竟来自镜体移动还是组织形变。SCOPE-4D 从几何主干的第 4、11、17、23 层抽取 2,048 维中间特征，经线性适配器投影到 1,536 维送入运动 Transformer（初始化自 SM4RT），同时输出逐帧公共扭转、残差基扭转和参考帧锚点/基分配 logits；并将首帧扭转从序列中减去以保证 $t=0$ 时变换严格为单位阵。所有组织轨迹均定义在首帧参考相机坐标系中，与相机外参 $C_t$ 显式分离；联合训练时运动损失的梯度回传至共享图像编码器与注意力主干（同时冻结几何解码头），迫使底层表征显式区分刚性视角变化与非刚性组织位移，从而在静止相机+形变组织的极端场景下大幅压制虚假相机运动。

### 损失函数 / 训练策略
总训练目标为几何监督与跟踪监督之和 $\mathcal{L}=\mathcal{L}_{\mathrm{geo}}+\lambda_{\mathrm{tr}}\mathcal{L}_{\mathrm{tr}}+\lambda_c\mathcal{L}_c+\lambda_q\mathcal{L}_q$，其中超参数设为 $\lambda_{\mathrm{tr}}=2000$、$\lambda_c=1$、$\lambda_q=0.5$，并按输入视图数 $T$ 乘以 $2/T$ 缩放：
- **几何损失 $\mathcal{L}_{\mathrm{geo}}=\mathcal{L}_{\mathrm{pts}}+\mathcal{L}_{\mathrm{cam}}+\mathcal{L}_{\mathrm{depth}}$**：沿用 MapAnything 框架，包含置信度加权的参考系/局部系对数压缩点图误差、平移/四元数/光线方向相机误差以及对数深度误差，对真实图像剔除最大的 5% 有效像素损失。
- **轨迹与 CRM 损失**：跟踪标签来自合成数据集 Sano（光流+深度融合）与真实数据集 StereoMIS（MFT 对应点经双目深度与位姿反投影至 3D，排除遮挡与器械）。首先对内点轨迹鲁棒拟合真值公共刚体变换 $T_c^\star(t)$，计算每个点相对 $T_c^\star(t)$ 的 90 分位残差幅值 $r_i$（扣除噪声底噪 $\epsilon$：Sano 为 0.03 mm，StereoMIS 为 1.32 mm），据此划分大/小残差组并构造平滑锚点目标 $q_{0,i}^\star = 1 - r_i'/(r_i'+2\epsilon)$。位移损失 $\mathcal{L}_{\mathrm{tr}}$ 对小残差组赋予 2.5 倍权重以防周边组织漂移；公共运动损失 $\mathcal{L}_c$ 对齐预测与拟合的 $T_c(t)X_i(0)$；分配损失 $\mathcal{L}_q$ 用二元 KL 散度监督 $q_0(x_i)$ 逼近 $q_{0,i}^\star$。
- **优化配置**：$\text{SCOPE-4D}_{\text{SFT}}$ 与完整模型均从 VGGT-$\Omega$ 初始化，在 8 张 B200 GPU 上用 AdamW 训练 29,000 步（每卡每步 24 帧，512 分辨率，采样 2–24 视图；完整模型在 Sano/StereoMIS 上按 64 帧跨度做有序时序采样，主干学习率 $10^{-5}$、运动分支 $2\times 10^{-5}$）。

## 实验关键数据

### 主实验
作者在 7 个域内（ID）数据集、2 个零样本域外（OOD）基准（腹腔镜 Hamlyn 与新建电磁追踪结肠体模 SCOPE-colon-phantom）、2 个 3D 组织跟踪数据集（Sano 与 StereoMIS），以及长序列 RealSynCol 和真实临床视频盲测上与 8 个通用 3D/4D 模型和 4 个内窥镜专用模型进行了系统对比。

| 方法 | ID Pose AUC@5°↑ | ID Pose AUC@30°↑ | ID Depth AbsRel↓ | ID Depth $\delta_{1.25}$↑ | Hamlyn(OOD) ATE↓ | Hamlyn(OOD) Depth $\delta_{1.25}$↑ | Phantom(OOD) ATE↓ | Phantom(OOD) ARE*↓ |
|------|-----------------|------------------|------------------|--------------------------|------------------|-----------------------------------|-------------------|--------------------|
| VGGT-$\Omega$（预训练基座） | 7.81 | 48.07 | 0.093 | 91.07 | 4.496 | 80.82 | 8.54 | 8.22 |
| 4RC（通用 4D） | 6.12 | 41.85 | 0.138 | 79.71 | 3.639 | 84.26 | 13.98 | 9.13 |
| SM4RT（通用 4D） | 4.86 | 38.72 | 0.147 | 77.78 | 3.517 | 83.94 | 14.46 | 9.17 |
| Endo3R（内窥镜） | 0.26 | 11.14 | 0.185 | 70.06 | 20.982 | 62.77 | 16.42 | 16.13 |
| Endo-FASt3R（内窥镜） | 4.13 | 35.02 | 0.230 | 60.39 | 9.152 | 64.75 | 8.70 | 9.22 |
| $\text{SCOPE-4D}_{\text{SFT}}$（仅几何） | 29.44 | 67.33 | 0.042 | 98.52 | **2.927** | 83.77 | 8.41 | 7.37 |
| **SCOPE-4D（完整模型）** | **29.86** | **67.41** | **0.040** | **98.68** | 2.976 | **85.23** | **8.29** | **7.21** |
| 相对最优竞品提升 | +282.2% | +40.2% | +56.8% | +8.4% | +16.8% | +1.2% | +2.9% | +12.3% |

在 3D 组织跟踪与联合几何评测（Table 2）中，SCOPE-4D 在真实手术视频 StereoMIS 上将跟踪端点误差 EPE 降至 5.022（优于次优 4RC 的 6.266，提升 19.8%）、平均阈值内点率 APD 提升至 53.08（提升 19.9%），同时将相机 ATE 压低 59.4%（0.010 vs. 0.025）、深度 AbsRel 压低 53.3%（0.050 vs. 0.107）；在合成 Sano 上 APD 达 96.11、深度 $\delta_{1.25}$ 达 99.75%。在 RealSynCol 长序列分块 Sim(3) 拼接重建中，SCOPE-4D 将 ATE 降至 71.17（较最优竞品 Endo3R 的 77.87 降低 8.6%，RTE 降低 25.9%）。在 10 段 SCOPE-colon-real 真实临床视频的 6 位专家盲评中（1 最好、4 最差），SCOPE-4D 在相机、点云、深度三项均位列第一，平均排名分别为 1.33、1.32、1.32（显著优于 VGGT-$\Omega$ 的 1.93/1.95/1.98，在三项上均有 70% 的评价排第一）。

### 消融实验
下表汇总了 StereoMIS 上的运动表示消融（8,000 步）以及 SCOPE-5K 数据源组合消融（仅几何 SFT）：

| 实验维度 | 配置 | 关键指标 1 | 关键指标 2 | 关键指标 3 | 说明 |
|----------|------|------------|------------|------------|------|
| 运动表示（StereoMIS） | SoM（基线） | EPE 5.94↓ | APD 46.58↑ | Pose AUC@5° 5.67↑ | 无零运动锚点，局部形变易外溢 |
| 运动表示（StereoMIS） | + 零运动锚点 | EPE 5.30↓ | APD 50.11↑ | Pose AUC@5° 6.09↑ | 锚点+静态/动态监督显著降误差 |
| 运动表示（StereoMIS） | **完整 CRM** | **EPE 5.27↓** | **APD 52.63↑** | **Pose AUC@5° 6.96↑** | 相对 SoM，APD +13.0%、AUC@5° +22.8% |
| 数据源（OOD 泛化） | 预训练 VGGT-$\Omega$ | Hamlyn AbsRel 0.135↓ | Hamlyn $\delta_{1.25}$ 80.82↑ | Phantom ARE* 8.22↓ | 未经内窥镜微调 |
| 数据源（OOD 泛化） | 5 源基础集 | Hamlyn AbsRel 0.143↓ | Hamlyn $\delta_{1.25}$ 80.93↑ | Phantom ARE* 7.12↓ | 仅用已有标注集，Hamlyn 深度反降 |
| 数据源（OOD 泛化） | + StereoMIS | Hamlyn AbsRel 0.142↓ | Hamlyn $\delta_{1.25}$ 81.40↑ | Phantom ARE* **6.83↓** | 补充真实腹腔镜立体深度，改善体模朝向 |
| 数据源（OOD 泛化） | + EndoMapper-Real | Hamlyn AbsRel **0.128↓** | Hamlyn $\delta_{1.25}$ 83.04↑ | Phantom ARE* 7.37↓ | 补充真实单目临床几何，显著拉升跨域深度 |
| 数据源（OOD 泛化） | **完整 SCOPE-5K** | Hamlyn AbsRel 0.129↓ | Hamlyn $\delta_{1.25}$ **83.77↑** | Phantom ARE* 7.37↓ | 两类新标注互补，综合深度与域内最优 |

### 关键发现
- **数据多样性决定跨域泛化上限**：仅用 5 个传统自带标注的数据集做 SFT，虽然域内指标暴涨，但在未见过的 Hamlyn 上深度 AbsRel 反而从 0.135 退化到 0.143；只有加入流水线新标注的 EndoMapper-Real（真实临床胃肠镜）和 StereoMIS（真实腹腔镜）后，跨域深度 $\delta_{1.25}$ 才跃升至 83.77%。
- **CRM 的收益不只在跟踪，更在相机与深度解耦**：在 StereoMIS 消融中，把 SoM 升级为完整 CRM 不仅让跟踪 APD 提高 13.0%（细粒度 APD@1mm 从 11.22% 升至 19.02%），更把相机位姿 AUC@5° 推高 22.8%；全量模型在 Hamlyn 静止相机序列与 OOD 深度 $\delta_{1.25}$（85.23 vs. 83.77）上也持续优于纯几何微调的 $\text{SCOPE-4D}_{\text{SFT}}$。
- **Sano 合成数据上的小幅权衡**：在 Sano 上 SCOPE-4D 的 EPE（0.442）略逊于 SM4RT（0.411），但 APD（96.11 vs. 95.64）和相机/深度误差（ATE 0.001 vs. 0.007、AbsRel 0.033 vs. 0.182）全面大幅领先，说明模型在多源联合训练中优先保住了真实内窥镜的几何一致性和高阈值内点精度。

## 亮点与洞察
- **面向真实临床视频的“弱纹理友好”几何标注管线**：用 VLM 语义筛选（明确教模型忽略随镜头移动的镜面反光，只看肠腔皱襞与平移视差）+ MFT 稠密跟踪替代局部特征做 SfM + 多匹配器交叉验证 + MapAnything 先验补全深度，这套组合拳把原本无法跑通传统 COLMAP 的临床视频转化成了大规模可用监督，完全可以迁移到水下、工业管道等弱纹理反光场景。
- **零残差锚点与公共刚体复合的物理直觉**：CRM 的“啊哈”之处在于把零锚点定义在**残差空间**而非全局运动空间。通过左乘公共变换 $T_c(t)$，模型得以用严格的数学上界 $(1-q_0(x))B(p,t)$ 压制非接触区域的虚假形变，同时完整保留呼吸/蠕动带来的整体运动，这一思路同样适用于自然视频中“背景整体移动+前景局部形变”或人体/动物非刚体跟踪。
- **“几何主干共享+运动梯度反哺”的协同设计**：冻结几何解码头、仅让运动监督更新共享编码器与注意力主干，既避免了仅靠 2 个跟踪数据集微调时破坏 7 源几何解码器的标定精度，又把动态形变感知能力注入了底层特征。

## 局限与展望
- **临床盲测样本量与统计显著性有限**：作者在附录中坦承，真实临床视频评测仅包含 6 位专家与 10 段视频，探索性符号检验在 Holm 校正后未达到 0.05 显著性水平，目前只能作为样本内视觉偏好证据而非群体级临床结论。
- **真实临床动态跟踪真值仍缺位**：训练 3D 组织跟踪仅依赖合成 Sano 与立体腹腔镜 StereoMIS，胃肠镜真实临床片段（EndoMapper-Real）目前只提供静态/准静态几何伪标签而无 3D 跟踪监督，面对剧烈肠蠕动时的泛化仍有提升空间。
- **长序列重建仍依赖后处理分块拼接**：单次前向推理受显存与训练窗口（2–24 视图）限制，长结肠重建仍需借用 VGGT-Long 式重叠分块与 Sim(3) 序列对齐（且未引入回环检测），未来可结合在线记忆机制或流式状态更新实现端到端长程低漂移重建。

## 相关工作与启发
- **vs SM4RT / 4RC（通用 4D 基础模型）**：SM4RT 用固定权重的共享运动基（SoM）混合全局运动，在呼吸等整体组织运动与器械局部形变并存时难以兼顾；SCOPE-4D 通过公共-残差分解与零残差锚点显式隔离两类运动，并结合内窥镜域大规模 SFT，在相机稳定性与组织跟踪上全面胜出。
- **vs Endo3R / Endo-FASt3R / EndoDAC（内窥镜专用重建模型）**：现有内窥镜前馈方法受限于小规模数据集或自监督光度歧义，且不输出稠密 3D 组织轨迹；SCOPE-4D 借助 SCOPE-5K 的广覆盖几何监督与统一 4D 预测头，在跨域深度与位姿上大幅拉开差距。
- **vs EndoNeRF / EndoGaussian（逐序列优化方法）**：基于神经场或 3DGS 的动态重建虽然能拟合单段视频形变，但每段均需耗时优化且依赖外部位姿/深度引导；SCOPE-4D 单次前向即可同时给出相机、深度与 3D 轨迹，既可直接用于实时导航，也能为精细神经渲染提供高质量初始化。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 VLM 筛选+多源交叉校验几何标注与公共-残差运动（CRM）分解结合，直击内窥镜 4D 重建的数据与形变两大痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 个域内基准、多个零样本域外数据集、体模电磁追踪评测、长序列拼接以及临床专家盲测，消融与附录细节极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式与理论上界严谨、质控阈值与失败案例透明公开，可复现性文档非常完善。
- 价值: ⭐⭐⭐⭐⭐ SCOPE-5K 数据构建范式与 CRM 运动分解对手术机器人视觉、内窥镜导航及通用非刚体 4D 重建都具有很强的工程与研究借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Scalable Diffusion Transformer for Conditional 4D fMRI Synthesis](../../NeurIPS2025/medical_imaging/scalable_diffusion_transformer_for_conditional_4d_fmri_synthesis.md)
- [\[ICLR 2026\] CRONOS: Continuous time reconstruction for 4D medical longitudinal series](../../ICLR2026/medical_imaging/cronos_continuous_time_reconstruction_for_4d_medical_longitudinal_series.md)
- [\[NeurIPS 2026\] BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics](../../NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm.md)
- [\[AAAI 2026\] PINGS-X: Physics-Informed Normalized Gaussian Splatting with Axes Alignment for Efficient Super-Resolution of 4D Flow MRI](../../AAAI2026/medical_imaging/pings-x_physics-informed_normalized_gaussian_splatting_with_axes_alignment_for_e.md)
- [\[ICLR 2026\] CardioComposer: Leveraging Differentiable Geometry for Compositional Control of Anatomical Diffusion Models](../../ICLR2026/medical_imaging/cardiocomposer_leveraging_differentiable_geometry_for_compositional_control_of_a.md)

</div>

<!-- RELATED:END -->
