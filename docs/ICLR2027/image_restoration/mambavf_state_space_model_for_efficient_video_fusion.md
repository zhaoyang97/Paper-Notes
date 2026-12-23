---
title: >-
  [论文解读] MambaVF: State Space Model for Efficient Video Fusion
description: >-
  [ICLR 2027][图像恢复][视频融合] 本文提出首个基于状态空间模型（SSM）的无光流统一视频融合框架 MambaVF，通过互状态融合编码器与八向时空双向扫描替代光流估计与特征扭曲，在 VF-Bench 四大任务上达到或超越 UniVF 的融合质量，同时仅需 5.7% 参数量与 13.4% FLOPs，推理提速 2.1 倍。
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "视频融合"
  - "状态空间模型"
  - "Mamba"
  - "时空建模"
  - "无光流对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MambaVF: State Space Model for Efficient Video Fusion

**会议**: ICLR 2027  
**arXiv**: [2602.06017](https://arxiv.org/abs/2602.06017)  
**OpenReview**: [https://openreview.net/forum?id=QXTxI3zaeQ](https://openreview.net/forum?id=QXTxI3zaeQ)  
**论文**: [Project Page](https://mambavf.github.io)  
**领域**: 图像恢复  
**关键词**: 视频融合, 状态空间模型, Mamba, 时空建模, 无光流对齐  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/](https://papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/)  

## 一句话总结
本文提出首个基于状态空间模型（SSM）的无光流统一视频融合框架 MambaVF，通过互状态融合编码器与八向时空双向扫描替代光流估计与特征扭曲，在 VF-Bench 四大任务上达到或超越 UniVF 的融合质量，同时仅需 5.7% 参数量与 13.4% FLOPs，推理提速 2.1 倍。

## 研究背景与动机
视频融合旨在将来自不同传感器（如红外与可见光、CT 与 MRI）或不同采集条件（如多曝光、多聚焦）的同步多源视频整合为一条信息更完整、时序更连贯的视频序列，广泛应用于计算成像、自动驾驶、机器人感知与临床诊断。与静态图像融合不同，视频融合必须同时做好两件事：跨源提取互补的空间结构与纹理，以及在时间维度上抑制帧间闪烁与运动伪影。

现有视频融合方法（以统一框架 UniVF 为代表）普遍遵循「显式光流估计 + 特征扭曲（warping）」的对齐范式，这带来了两道难以绕开的瓶颈。一方面是极高的计算开销：在 UniVF 中，光流与扭曲模块占用了约 92% 的参数量以及约 80% 的 FLOPs 和运行时间，严重阻碍了边缘端与近实时部署；另一方面是误差传导：融合质量受光流估计精度上限约束，一旦遇到遮挡、快速运动或剧烈光照变化，错误的光流会直接导致模糊与重影。若改用 Transformer 做全局时空自注意力来规避光流，其平方级计算复杂度反而带来更沉重的开销。

与此同时，以 Mamba 为代表的选择性状态空间模型（SSM）能够以线性复杂度捕获长程依赖，其隐状态递推机制天然契合高时序冗余的视频序列。本文顺着这一观察跳出「先估计运动再对齐」的传统思路，**核心 idea：将多源视频融合建模为双路序列的隐状态协同更新过程——用八向时空双向扫描（STB Scanning）同时覆盖帧内空间邻域与跨帧时序演化，并在每个选择性扫描步内通过互状态融合（MuFuse）实现两路隐状态的双向交互，从而在不计算光流的情况下高效完成统一视频融合。**

## 方法详解

### 整体框架
给定两路同步输入视频窗口 $S_1, S_2 \in \mathbb{R}^{B \times T \times C \times H \times W}$，MambaVF 以无光流的多尺度 Mamba 编解码结构输出窗口中心帧的融合结果。整体流程分为三个阶段：首先由共享的 Patch Embedding 将两路原始视频映射到潜在特征空间；随后双流 MuFuse Mamba 编码器通过多层视觉状态空间块（VSS Block）与 $2\times$ 空间平均池化，在保持时间分辨率不变的前提下逐步压缩空间序列长度，并借助 STB 扫描与 MuFuse 模块同步完成单源时空上下文提取与跨源状态交互；最后将两路编码特征沿通道拼接，送入带有三级 $2\times$ PixelShuffle 上采样与四向空间 Mamba 精修的解码器，以及 2D 残差块还原细节并投影回像素空间。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["同步双源视频窗口 S1, S2<br/>B × T × C × H × W"] --> B["共享 Patch Embedding<br/>映射至潜在时空特征"]
    B --> C["八向时空双向扫描 (STB Scanning)<br/>4 种空间/时间优先序 × 正反向"]
    C --> D["互状态融合编码器 (MuFuse)<br/>双流独立递推 + 2×2 块投影互读<br/>3 层 VSS Block + 2× 空间池化"]
    D --> E["通道拼接 + Mamba 空间解码器<br/>3 级 PixelShuffle + 四向空间扫描 + 2D ResBlock"]
    E --> F["融合中心帧输出"]
```

### 关键设计

**1. 八向时空双向扫描（STB Scanning）：无光流捕捉空间结构与跨帧演化**

把 3D 时空特征体积 $x^m \in \mathbb{R}^{d \times T \times H_\ell \times W_\ell}$ 展平为 1D 序列供 Mamba 扫描时，单纯按空间扫描会让同一坐标相邻帧在序列中相隔 $H_\ell W_\ell$ 步，难以有效建模时序连续性；而单纯按时间扫描又会割裂帧内二维邻域结构。为此，STB Scanning 设计了四条互补的前向扫描路径，并对每条路径配以完整的反向遍历，共形成八个扫描方向。

具体而言，轴序按「变化最快到最慢」排列，分为两类优先策略：空间优先路径 $(W, H, T)$ 与 $(H, W, T)$ 先逐行或逐列扫完单帧再推进时间，保证水平与垂直像素在序列中紧邻，利于聚合帧内纹理与边缘；时间优先路径 $(T, W, H)$ 与 $(T, H, W)$ 则先在固定空间位置扫完所有帧，把相邻帧同坐标的序列距离从 $H_\ell W_\ell$ 压缩到 1 步，无需显式追踪运动轨迹就能捕捉局部亮度变化与运动上下文。两路源视频严格沿相同的八条路径配对扫描，使每一步的隐状态总结对应的时空历史，最后将八路扫描结果还原并聚合为增强特征。

**2. 互状态融合编码器（MuFuse Mamba Encoder）：独立状态演化与双向隐状态交互**

视频融合既要保留各源模态的独有信号（例如红外热辐射与可见光纹理），又要充分交换互补上下文。如果过早把两路特征拼接成单流，容易互相干扰；如果各自独立编码到末尾才融合，又缺乏深层时空交互。MuFuse 在每个 VSS Block 内部采用双流架构：两路特征先投影出扫描分支与 SiLU 门控分支，沿匹配的 STB 路径各自独立维护选择性状态空间的隐状态更新 $h_t^m = \bar{A}_t^m h_{t-1}^m + \bar{B}_t^m x_t^m$（$m \in \{1, 2\}$），保留源内动力学。

在每个扫描位置 $t$ 的输出阶段，MuFuse 通过一个输入相关的 $2 \times 2$ 块投影矩阵 $\mathcal{C}_t$ 实现双向互读：

$$
\begin{bmatrix} y_t^1 \\ y_t^2 \end{bmatrix} = \begin{bmatrix} C_{1,t} & C_{2,t} \\ C_{3,t} & C_{4,t} \end{bmatrix} \begin{bmatrix} h_t^1 \\ h_t^2 \end{bmatrix} + \begin{bmatrix} D_1 x_t^1 \\ D_2 x_t^2 \end{bmatrix}
$$

其中对角块 $C_{1,t}, C_{4,t}$ 负责本源状态读出，非对角块 $C_{2,t}, C_{3,t}$ 负责跨源状态互读；四个投影分别由对应的输入 token 动态生成（$C_{1,t}, C_{3,t}$ 来自 $x_t^1$，$C_{2,t}, C_{4,t}$ 来自 $x_t^2$）。由于矩阵同一列作用于同一个源隐状态，作者进一步扩展了 Mamba 底层的 C++ 接口与 CUDA 前反向核函数，让每次状态递推在自输出和跨源输出之间复用，将原本需要 4 次 selective scan 调用的朴素实现压缩为数学等价的 2 次调用（并通过 FP32 前反向数值验证）。每个 VSS Block 后接 $2\times$ 空间平均池化，保持帧数 $T$ 不变而将空间 token 数逐级缩减为 $1/4$，大幅降低后续计算量。

**3. 面向中心帧的 Mamba 空间解码器：精简重建与纹理还原**

编码器输出的两路特征 $F_1, F_2$ 经通道拼接得到 $F_{\text{fused}}$ 后，如何高效重建目标中心帧是影响推理延迟的关键。若在解码阶段继续使用重型 3D 卷积或时空全扫描，不仅参数和 FLOPs 激增，还会引入不必要的计算冗余。

MambaVF 的解码器采用三级 $2\times$ PixelShuffle 上采样，并在每一级配合四向空间 Mamba 扫描（而非 3D 时空扫描）对融合特征做帧内结构精修，把状态空间建模集中在中心帧的高保真空间重建上。最后用轻量 2D 残差块恢复细粒度纹理并将高维特征投影回像素域。消融实验证实，将 2D 残差块换成 3D 残差块反而略微拉低融合指标并增加显著开销，验证了「编码器做时空交互、解码器专注空间精修」分工的合理性。

### 损失函数 / 训练策略
沿用 UniVF 的统一训练协议，总损失由空间相似性、梯度保持与时序一致性三项加权组成：

$$
\mathcal{L} = \mathcal{L}_{\text{spatial}} + \alpha_1 \mathcal{L}_{\text{grad}} + \alpha_2 \mathcal{L}_{\text{temp}}
$$

其中 $\mathcal{L}_{\text{spatial}}$ 针对不同任务自适应定义：红外-可见光（IVF）与医学融合（MVF）采用强度显著性 $L_1$ 损失 $\frac{1}{HW}\|I_t^F - \max(I_t^1, I_t^2)\|_1$；多聚焦（MFF）采用均值强度 $L_1$ 损失 $\frac{1}{HW}\|I_t^F - \text{mean}(I_t^1, I_t^2)\|_1$；多曝光（MEF）则在均值强度损失之外叠加 MEF-SSIM 损失。$\mathcal{L}_{\text{grad}} = \frac{1}{HW}\||\nabla I_t^F| - \max(|\nabla I_t^1|, |\nabla I_t^2|)\|_1$ 借助 Sobel 梯度保留双源高频边缘，$\mathcal{L}_{\text{temp}}$ 惩罚帧间亮度突变以维持时序平滑。

模型基于 PyTorch 在 4 张 NVIDIA GH200 GPU 上训练，使用 Adam 优化器、初始学习率 $1\times 10^{-4}$ 配指数衰减共训练 20k 步，通过梯度累积实现 32 的等效批大小。编码器默认配置为 3 个 VSS Block、每路 32 维通道。

## 实验关键数据

### 主实验
在 VF-Bench 的四个视频融合分支——多曝光（MEF，540p）、多聚焦（MFF，480p）、红外-可见光（IVF）与医学视频融合（MVF，MRI 与 CT/PET/SPECT）上，分别用空间指标（VIF、SSIM、MI、$Q^{AB/F}$，越高越好）和时序指标（BiSWE、MS2R，越低越好）对比各领域 SOTA 及统一基线 UniVF：

| 任务分支 | 方法 | VIF ↑ | SSIM ↑ | MI ↑ | $Q^{AB/F}$ ↑ | BiSWE ↓ | MS2R ↓ |
|---|---|---|---|---|---|---|---|
| MEF (540p) | FILM | 0.77 | 0.99 | 4.35 | 0.72 | 8.28 | 0.17 |
| MEF (540p) | UniVF | 0.79 | 0.99 | 4.38 | 0.73 | **6.96** | 0.16 |
| MEF (540p) | **MambaVF** | **0.82** | **0.99** | **4.45** | **0.75** | 7.47 | **0.15** |
| MFF (480p) | RFL / EPT | 0.77 / 0.76 | 0.90 / 0.90 | 6.31 / 6.33 | 0.78 / 0.78 | 8.46 / 8.50 | 0.28 / 0.29 |
| MFF (480p) | UniVF | **0.77** | 0.90 | **6.34** | 0.79 | 8.29 | 0.27 |
| MFF (480p) | **MambaVF** | 0.75 | **0.92** | 5.37 | **0.80** | **7.57** | **0.26** |
| IVF | DCEvo / SDMFusion | 0.43 / 0.43 | 0.64 / 0.61 | 2.44 / 1.94 | 0.66 / 0.65 | 4.57 / 4.49 | 0.37 / 0.37 |
| IVF | UniVF | 0.44 | 0.64 | 2.47 | 0.68 | 3.94 | 0.35 |
| IVF | **MambaVF** | **0.45** | **0.65** | **2.51** | **0.68** | **3.89** | **0.35** |
| MVF | C2RF / EMMA | 0.30 / 0.29 | 0.73 / 0.68 | 1.75 / 1.73 | 0.59 / 0.60 | 32.67 / 30.00 | 2.06 / 1.98 |
| MVF | UniVF | 0.35 | 0.76 | 2.00 | 0.68 | 29.61 | 1.30 |
| MVF | **MambaVF** | **0.37** | **0.78** | **2.00** | **0.69** | **29.51** | **1.26** |

与所有视频融合方法的计算效率对比（Table 5）凸显了无光流架构的压倒性优势：

| 方法 | 支持任务 | Params (M) ↓ | FLOPs (G) ↓ | Latency (ms) ↓ |
|---|---|---|---|---|
| TemCoCo | IVF | 19.18 | 158.54 | **12.70** |
| VideoFusion | IVF | 6.74 | 85.69 | 18.93 |
| SDMFusion | IVF | 835.86 | 244.99 | 94.35 |
| DRFusion | IVF | 86.62 | 35299.93 | 1236.15 |
| UniVF | Unified (4 tasks) | 9.15 | 81.48 | 26.72 |
| **MambaVF** | **Unified (4 tasks)** | **0.52** | **10.92** | 12.91 |

### 消融实验
在 MEF 任务上对扫描策略、互状态交互、多帧上下文与解码器残差块进行消融（Table 4）：

| 配置 | 扫描类型 | 3D 解码器 | 多帧输入 | VIF ↑ | SSIM ↑ | MI ↑ | $Q^{AB/F}$ ↑ | BiSWE ↓ | MS2R ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Exp. I: 2D spatial scan | 2D | ✗ | ✓ | 0.74 | 0.98 | 3.83 | 0.70 | 8.02 | 0.20 |
| Exp. II: 1D temporal scan | 1D | ✗ | ✓ | 0.62 | 0.95 | 2.97 | 0.58 | 8.35 | 0.17 |
| Exp. III: w/o state interaction | 3D (STB) | ✗ | ✓ | 0.79 | 0.99 | 4.16 | 0.73 | 7.87 | 0.16 |
| Exp. IV: Single-frame input | 2D | ✗ | ✗ | 0.68 | 0.98 | 3.49 | 0.70 | 7.94 | 0.18 |
| Exp. V: 3D Decoder ResBlocks | 3D (STB) | ✓ | ✓ | 0.79 | 0.99 | 3.86 | 0.73 | 7.68 | 0.16 |
| **MambaVF (Ours)** | **3D (STB)** | **✗** | **✓** | **0.82** | **0.99** | **4.45** | **0.75** | **7.47** | **0.15** |

### 关键发现
- **时空扫描缺一不可**：仅用 1D 时间扫描（Exp. II）导致 VIF 暴跌 0.20、MI 下降 1.48，因为丢失了帧内二维空间邻域；仅用 2D 空间扫描（Exp. I）则使 BiSWE 恶化到 8.02、MS2R 升至 0.20，出现明显帧间闪烁；八向 STB 扫描同时兼顾两者，所有指标全面领先。
- **互状态交互与多帧上下文均带来实质增益**：去掉非对角项 $C_{2,t} h_t^2$ 与 $C_{3,t} h_t^1$（Exp. III）后，VIF 由 0.82 降至 0.79、BiSWE 由 7.47 恶化至 7.87，证明扫描过程中实时交换隐状态优于独立编码后再融合；退化为单帧输入（Exp. IV）时 VIF 跌至 0.68，验证了邻帧上下文对视频融合的必要性。
- **紧凑配置达到性价比拐点**：超参数敏感性分析（Fig. 8）表明，VSS Block 超过 3 层或通道维度超过 32 时性能增益趋于饱和而延迟明显上升，3 层 × 32 维恰好是精度与实时性的甜点；同时解码器保留 2D 残差块比换成 3D 残差块（Exp. V）效果更好且更轻。
- **多聚焦任务的细微权衡**：在 MFF 上 MambaVF 的 SSIM（0.92）、$Q^{AB/F}$（0.80）及两项时序指标均创最佳，但 VIF（0.75）与 MI（5.37）低于 UniVF（0.77 / 6.34），说明在焦点边界信息量指标上仍有一定权衡空间。

## 亮点与洞察
- **用线性复杂度 SSM 彻底摆脱光流瓶颈**：UniVF 中光流估计与特征扭曲吞噬了 92% 参数量与 80% 计算量，MambaVF 将其替换为 0.52M 参数的隐状态协同更新，实现了 5.7% 参数量、13.4% FLOPs 和 2.1× 加速，为边缘设备实时多源视频融合开辟了可行路径。
- **数学等价的 CUDA 核融合优化**：利用 $2 \times 2$ 块投影 $\mathcal{C}_t$ 同列共享同一源隐状态的结构性质，修改底层 C++/CUDA selective-scan 核函数将 4 次扫描复用为 2 次，把跨模态状态交互的理论优雅落到了真实的端到端延迟收益上。
- **可迁移的多流视频交互范式**：将「共享八向 STB 路径 + 隐状态 $2 \times 2$ 块投影互读」的设计直接迁移到双目视频超分、RGB-Depth/RGB-Event 视频增强或音视频同步表征等双流时空任务中，有望同样替代昂贵的跨流交叉注意力或光流对齐。

## 局限与展望
- **假设输入源在空间与时间上严格同步**：方法以「已配准且帧同步」的双源视频窗口 $S_1, S_2$ 为前提，文中未验证在跨传感器空间错位（misalignment）或帧率不同步场景下的鲁棒性，而现实红外-可见光或医学扫描常存在配准误差。
- **超长序列与剧烈大位移运动考验不足**：虽然 SSM 具备线性复杂度，但实验主要在 VF-Bench 标准分辨率（如 480p/540p）与固定窗口设置下展开，未报告 1080p/4K 高分辨率或极端大幅度相机抖动下的性能与显存伸缩曲线。
- **两源以上的扩展尚未实证**：引言提到框架可推广至两路以上源视频，但正文的 $2 \times 2$ 互状态投影与全部实验均仅覆盖双源输入；当源数 $M > 2$ 时，成对互读矩阵呈 $O(M^2)$ 增长，未来可结合共享路由或低秩状态聚合实现高效多源扩展。

## 相关工作与启发
- **vs UniVF（Zhao et al., 2025）**：同团队提出的统一视频融合基线，依赖显式光流估计与特征扭曲对齐帧间特征；MambaVF 在相同 VF-Bench 协议与损失体系下以无光流 SSM 编码器取代运动对齐，精度持平甚至略优，同时参数量压缩 94.3%、FLOPs 压缩 86.6%、速度提升 2.1 倍。
- **vs TemCoCo / VideoFusion / SDMFusion / DRFusion**：这些近期视频融合方法仅针对红外-可见光（IVF）单任务设计，其中扩散类方法（SDMFusion、DRFusion）参数量高达 86M–835M、延迟达 94ms–1236ms；MambaVF 在单模型统一覆盖 MEF/MFF/IVF/MVF 四类任务的前提下，延迟（12.91ms）与最快的专有方法 TemCoCo（12.70ms）几乎持平，而参数量与 FLOPs 仅为后者的约 1/37 和 1/14。
- **vs Vim / VMamba / VideoMamba**：现有视觉 Mamba 工作多面向单流分类、分割或单源视频理解；MambaVF 将选择性扫描拓展到双源同步时空交互，核心增量在于让两路序列严格对齐八向 STB 路径并在隐状态输出层引入动态 $2 \times 2$ 互读矩阵。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将选择性状态空间模型引入无光流统一视频融合，MuFuse 双向状态互读与八向 STB 扫描结合自然且有底层 CUDA 复用落地。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 VF-Bench 四大融合任务、效率对比与系统消融，但缺少空间未对齐鲁棒性及高分辨率长序列压力测试。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、动机数据扎实、方法公式与模块对应紧凑，个别表格引用（如正文中对 Tab. 2/3 与 Fig. 1 的交叉引用）略有笔误。
- 价值: ⭐⭐⭐⭐⭐ 将统一视频融合压到 0.52M 参数与 12.91ms 延迟且不损精度，对移动端与边缘端实时多传感器融合具有极强实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Efficient Visual State Space Model for Image Deblurring](../../CVPR2025/image_restoration/efficient_visual_state_space_model_for_image_deblurring.md)
- [\[ICCV 2025\] PRE-Mamba: A 4D State Space Model for Ultra-High-Frequent Event Camera Deraining](../../ICCV2025/image_restoration/pre-mamba_a_4d_state_space_model_for_ultra-high-frequent_event_camera_deraining.md)
- [\[ECCV 2024\] MambaIR: A Simple Baseline for Image Restoration with State-Space Model](../../ECCV2024/image_restoration/mambair_a_simple_baseline_for_image_restoration_with_state-space_model.md)
- [\[ICLR 2026\] Trajectory-aware Shifted State Space Models for Online Video Super-Resolution](../../ICLR2026/image_restoration/trajectory-aware_shifted_state_space_models_for_online_video_super-resolution.md)
- [\[ICLR 2027\] RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution](relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re.md)

</div>

<!-- RELATED:END -->
