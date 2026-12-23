---
title: >-
  [论文解读] RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction
description: >-
  [ICLR 2027][重建与渲染][4D 动态重建] RayCo4D 将 2D 长程轨迹视为射线约束的视觉观测量而非运动状态本身，通过多对多局部关联约束带 WNOA 过程先验的稀疏连续时间 $\mathrm{SE}(3)$ 位姿-速度节点，并辅以参考帧锚定的逐高斯局部残差，在 DyCheck 与 NVIDIA 上刷新单目 4D 重建的新视角合成、运动对应与中间时刻插值效果。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "4D 动态重建"
  - "3D 高斯泼溅"
  - "连续时间状态估计"
  - "WNOA 先验"
  - "射线约束测量"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction

**会议**: ICLR 2027  
**arXiv**: [2610.28351](https://arxiv.org/abs/2610.28351)  
**OpenReview**: [https://openreview.net/forum?id=4GHQGXqnsa](https://openreview.net/forum?id=4GHQGXqnsa)  
**领域**: 重建与渲染  
**关键词**: 4D 动态重建, 3D 高斯泼溅, 连续时间状态估计, WNOA 先验, 射线约束测量  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/](https://papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/)  

## 一句话总结
RayCo4D 将 2D 长程轨迹视为射线约束的视觉观测量而非运动状态本身，通过多对多局部关联约束带 WNOA 过程先验的稀疏连续时间 $\mathrm{SE}(3)$ 位姿-速度节点，并辅以参考帧锚定的逐高斯局部残差，在 DyCheck 与 NVIDIA 上刷新单目 4D 重建的新视角合成、运动对应与中间时刻插值效果。

## 研究背景与动机
单目动态 3D 重建在每个时刻只能观测到单一视角，场景几何、相机运动与非刚体形变高度欠约束，而遮挡、运动模糊与跟踪断裂进一步把跨帧线索切得支离破碎。近期基于 3D Gaussian Splatting (3DGS) 的方法普遍引入长程 2D 点轨迹与单目深度先验来稳定运动估计，例如 MoSca 直接把抬升到 3D 的轨迹初始化为稀疏运动支架节点，SE(3) B-splineGS 用抬升的轨迹段初始化连续样条控制位姿，Shape of Motion 则用轨迹监督共享的 $\mathrm{SE}(3)$ 运动基。

现有轨迹驱动范式的核心矛盾在于「观测身份」与「运动状态身份」的强耦合，以及离散或局部样条对跨可见性空窗的弱约束。当每条轨迹被一对一绑定到专属运动节点或样条控制点时，一旦该轨迹因遮挡中断、缺失深度或只在部分帧可见，单条轨迹就难以单独支撑完整且连贯的 3D 运动；与此同时，缺乏显式动力学先验的连续轨迹在无直接观测的时间区间内很容易发生漂移或形态撕裂，导致快速运动与不完整轨迹下的结构失真与时序闪烁。

本文的切入角度来自连续时间机器人状态估计：2D 轨迹本质上是潜在 3D 运动场的带噪视觉测量，而不是运动状态本身。**核心 idea：用参考帧相机射线约束每条轨迹的 3D 查询点，通过局部多对多关联把跨可见区间的轨迹观测汇聚到共享的稀疏 $\mathrm{SE}(3)$ 位姿-速度潜节点上，以加速度白噪声 (WNOA) 过程先验耦合相邻状态并导出连续时间插值，再将共享运动通过双四元数混合传递到高斯图元并叠加参考帧锚定的局部 $\mathrm{SE}(3)$ 残差以补足细粒度非刚体形变。**

## 方法详解

### 整体框架
给定单目视频序列，RayCo4D 先用 Depth Anything 3 (DA3) 估计相机位姿与深度、BootsTAPIR 提取带可见性与置信度的长程 2D 轨迹、RAFT 提取光流与对极线索。模型显式分离「测量几何」与「潜在运动状态」：每条轨迹在可靠参考帧上构造沿相机射线优化的 3D 查询点，并通过 $K$ 近邻多对多关联约束一组共享的潜在运动节点；每个节点在稀疏支撑时刻维护 $\mathrm{SE}(3)$ 位姿与体坐标系速度，由 WNOA 先验耦合并解析插值到任意连续时刻；最后通过双四元数混合将连续节点运动传播给动态高斯，再叠加每个高斯在自身参考坐标系下的锚定局部 $\mathrm{SE}(3)$ 残差，与静态高斯共同可微光栅化渲染并端到端优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入单目视频<br/>DA3 相机深度 + BootsTAPIR 轨迹 + RAFT 光流"] --> B["射线约束查询与测量-状态解耦<br/>每条轨迹沿参考帧射线优化 3D 查询点<br/>K 近邻多对多关联共享节点并算重投影/深度误差"]
    B --> C["稀疏 SE(3) 位姿-速度节点与 WNOA 先验<br/>每隔两帧设支撑状态并由过程协方差耦合<br/>条件均值导出局部切空间三次 Hermite 连续插值"]
    C --> D["双四元数共享运动传播<br/>几何权重 + 可学习偏置混合近邻节点相对变换"]
    D --> E["参考帧锚定局部残差<br/>逐高斯 6D Hermite 曲线在参考时刻严格为单位阵"]
    E --> F["动静态 3DGS 联合渲染<br/>任意连续时刻新视角合成与分阶段优化"]
```

### 关键设计

**1. 射线约束查询与测量-状态解耦：把碎片化 2D 轨迹转化为共享运动场的几何约束**

若直接把每条 2D 轨迹抬升为独立 3D 节点，单目深度噪声与轨迹遮挡会直接污染运动状态。RayCo4D 为每条轨迹 $i$ 挑选观测最可靠的可见参考帧 $r_i$，将其参考时刻的 3D 查询点 $\mathbf{q}_i$ 严格约束在对应的相机射线上，只优化一个标量深度偏移参数 $\eta_i$（而非在 $\mathbb{R}^3$ 中自由漂移）：

$$z_i = z_{\min} + (d_i^0 - z_{\min})\exp(\eta_i), \qquad \mathbf{q}_i = \mathbf{c}_{r_i} + z_i \mathbf{R}_{r_i}^c \mathbf{K}_{r_i}^{-1}\widetilde{\mathbf{u}}_{i, r_i}$$

其中 $d_i^0$ 来自可靠深度观测（无有效深度时借用投影临近的前向节点初始化），$\eta_i$ 只校正参考几何、不承载时变运动。在测量-状态解耦 (MSD) 中，每个查询点不与单个节点绑定，而是按参考时刻距离寻找 $K=16$ 个最近潜节点并计算归一化高斯径向权重，再用双四元数混合 (DQB) 合成相对变换 $\mathbf{T}_j(t)\mathbf{T}_j(r_i)^{-1}$ 来预测查询点在任意帧的 3D 位置，随后与原始 2D 像素坐标及有效深度计算置信度加权的平滑 $\ell_1$ 重投影损失 $\mathcal{L}_{\mathrm{2D}}$ 和相对深度损失 $\mathcal{L}_{\mathrm{depth}}$。这种多对多关联让同一运动区域内不同可见区间的轨迹共同塑造局部潜节点，即便某条轨迹只可见几帧或缺少深度，也能通过 2D 投影稳定贡献约束。

**2. 稀疏 $\mathrm{SE}(3)$ 位姿-速度节点与 WNOA 先验：统一连续时间动力学约束与任意时刻插值**

视觉测量只在离散可见帧出现，而在遮挡空窗或非整数子帧时刻需要物理连贯的连续位姿。RayCo4D 按固定帧步长（每 2 帧，含首尾帧）为每个共享节点 $j$ 维护支撑时刻 $\tau_k$ 上的位姿 $\mathbf{T}_{jk}\in\mathrm{SE}(3)$ 与 6 维体坐标系速度 $\bm{\nu}_{jk}\in\mathbb{R}^6$，并在局部李代数切空间中引入加速度白噪声 (WNOA) 过程先验。设相邻支撑间隔为 $\Delta_k=\tau_{k+1}-\tau_k$，将右端点位姿和速度分别映射到左端点切空间得 $\bm{\xi}_{jk}^+=\operatorname{Log}(\mathbf{T}_{jk}^{-1}\mathbf{T}_{j,k+1})^\vee$ 与 $\widetilde{\bm{\nu}}_{j,k+1}=\mathbf{J}_r(\bm{\xi}_{jk}^+)^{-1}\bm{\nu}_{j,k+1}$，则相邻状态残差与 WNOA 损失为：

$$\mathbf{e}_{jk} = \begin{bmatrix}\bm{\xi}_{jk}^+ - \Delta_k \bm{\nu}_{jk} \\ \widetilde{\bm{\nu}}_{j,k+1} - \bm{\nu}_{jk}\end{bmatrix}, \qquad \mathcal{L}_{\mathrm{WNOA}} = \frac{1}{3M(S-1)}\sum_{j=1}^M \sum_{k=0}^{S-2} \mathbf{e}_{jk}^\top \mathbf{Q}_k^{-1} \mathbf{e}_{jk}$$

过程协方差 $\mathbf{Q}_k$ 的位置、速度与交叉项解析地按 $\Delta_k^3/3$、$\Delta_k$ 与 $\Delta_k^2/2$ 缩放，并对平移与旋转分别设定加速度谱密度（平移按运动支架尺度 $\ell=0.02$ 归一化），在长间隔允许更大运动变化、短间隔保持紧密耦合。更巧妙的是，该线性 WNOA 过程在区间 $[\tau_k, \tau_{k+1}]$ 内的条件均值直接退化为局部切空间上的三次 Hermite 插值：

$$\overline{\bm{\xi}}_{jk}(t) = h_{10}(s)\Delta_k \bm{\nu}_{jk} + h_{01}(s)\bm{\xi}_{jk}^+ + h_{11}(s)\Delta_k \widetilde{\bm{\nu}}_{j,k+1}, \qquad \mathbf{T}_j(t) = \mathbf{T}_{jk}\operatorname{Exp}(\overline{\bm{\xi}}_{jk}(t)^\wedge)$$

其中 $s=(t-\tau_k)/\Delta_k$。同一套位姿-速度状态模型同时定义了时间正则项、测量评估与子帧渲染查询，使跨可见区间的稀疏观测能协同优化一整条连续轨迹。

**3. 双四元数共享运动传播：带可学习微调的空间连贯高斯绑定**

要将稀疏节点的连续运动平滑传递到数万个动态高斯上，每个高斯 $g$ 存储参考时刻 $r_g$ 的参考位姿 $\mathbf{P}_g^{\mathrm{ref}}$，按参考中心距离绑定 $K$ 个近邻节点并得到初始几何权重 $a_{gj}^{\mathrm{geo}}$。在光度拟合中后期，模型激活逐高斯的 logit 偏置 $b_{gj}$（初始化为 0），通过 $\overline{a}_{gj}=\operatorname{softmax}_j(\log a_{gj}^{\mathrm{geo}} + b_{gj})$ 微调绑定权重，并用 DQB 混合近邻节点的相对变换 $\mathbf{T}_j(t)\mathbf{T}_j(r_g)^{-1}$ 得到共享变换 $\mathbf{A}_g(t)$。由于绑定始终基于参考几何且相邻高斯共享重叠节点支撑，动态表面能保持空间连贯，同时允许运动边界处的高斯自适应调整归属。

**4. 参考帧锚定局部残差 (ARM)：在保持参考几何不变的前提下补足细粒度非刚体形变**

稀疏共享支架擅长刻画主体刚性与大尺度连续运动，但难以覆盖肢体边缘、衣物褶皱等局部精细形变；若直接放开逐高斯自由变形，又会和共享支架抢夺解释权导致过拟合。RayCo4D 为每个动态高斯配备一条由 $L=8$ 个 6D 控制点（首控制点固定为零）构成的三次 Hermite 局部曲线 $\mathbf{h}_g(\bar{t})$，并将其锚定在自身参考时刻 $r_g$，定义局部残差增量 $\bm{\delta}_g(t)=\mathbf{h}_g(\bar{t})-\mathbf{h}_g(\bar{r}_g)$ 与对应变换 $\mathbf{E}_g(t)=\operatorname{Exp}([\operatorname{diag}(\ell\mathbf{I}_3, \mathbf{I}_3)\bm{\delta}_g(t)]^\wedge)$。合成位姿采用先局部微调、再放回参考场景、最后由共享运动搬运的顺序：

$$\mathbf{P}_g(t) = \mathbf{A}_g(t)\,\mathbf{P}_g^{\mathrm{ref}}\,\mathbf{E}_g(t)$$

由于 $\mathbf{E}_g(r_g)=\mathbf{I}$ 且 $\mathbf{A}_g(r_g)=\mathbf{I}$，参考时刻严格满足 $\mathbf{P}_g(r_g)=\mathbf{P}_g^{\mathrm{ref}}$，不会引入几何漂移。配合对控制点幅值 $\mathcal{L}_{\mathrm{mag}}$、二阶差分曲率 $\mathcal{L}_{\mathrm{curv}}$ 以及公共中间时刻 $t_\star=\lfloor F/2 \rfloor$ 近邻一致性 $\mathcal{L}_{\mathrm{nbr}}$ 的正则化，ARM 被严格限制为共享支架的局部精细补充，而非替代品。

### 损失函数 / 训练策略
总优化目标为：

$$\mathcal{L} = \mathcal{L}_{\mathrm{scene}} + \lambda_u\mathcal{L}_{\mathrm{2D}} + \lambda_d\mathcal{L}_{\mathrm{depth}} + \lambda_W\mathcal{L}_{\mathrm{WNOA}} + \lambda_A\mathcal{L}_{\mathrm{ARAP}} + \mathcal{L}_{\mathrm{local}} + \mathcal{L}_{\mathrm{cal}} + \lambda_{\mathrm{warp}}\mathcal{L}_{\mathrm{warp}}$$

其中 $\mathcal{L}_{\mathrm{scene}}$ 汇总 RGB 重建（$\ell_1 + 0.1(1-\mathrm{SSIM})$）、渲染深度、表面对应、覆盖率、动静归属分类与绑定偏置正则；$\mathcal{L}_{\mathrm{ARAP}}$ 保持支架局部空间刚性；$\mathcal{L}_{\mathrm{cal}}$ 在开启相机与逐帧对数深度校准时约束位姿微调与静态地标重投影；$\mathcal{L}_{\mathrm{warp}}$ 利用预测高斯运动做相邻帧外观传输一致性监督。权重取 $(\lambda_u,\lambda_d,\lambda_W,\lambda_A)=(1,1,0.1,0.1)$，局部残差权重 $(\lambda_m,\lambda_c,\lambda_n)=(0.001,0.01,0.01)$，$\lambda_{\mathrm{warp}}=0.05$。

训练采用四阶段渐进调度（单卡 RTX PRO 6000 Blackwell，Adam 优化器）：先进行 4,000 步运动支架预热（仅优化节点状态与射线查询深度），再进行 8,000 步场景拟合——包括 1,000 步高斯预热（冻结支架）、6,000 步联合拟合（分别在 1,000 / 2,000 / 2,500 / 3,000 步依次开启绑定偏置、相机-深度校准、ARM 局部曲线与相邻帧外观传输）以及 1,000 步固定结构的最终精调。200 帧 DyCheck 序列总耗时约 86 分钟（预处理 36 分钟 + 训练 50 分钟）。

## 实验关键数据

### 主实验
在 DyCheck（共可见区域 mPSNR / mSSIM / mLPIPS）与 NVIDIA（标准留出视角 PSNR / SSIM / LPIPS）上，RayCo4D 在全部指标上超越 6 个代表性基线：

| 方法 | DyCheck mPSNR↑ | DyCheck mSSIM↑ | DyCheck mLPIPS↓ | NVIDIA PSNR↑ | NVIDIA SSIM↑ | NVIDIA LPIPS↓ |
|------|----------------|----------------|-----------------|--------------|--------------|---------------|
| MoSca | 19.86 | 0.702 | 0.298 | 25.89 | 0.839 | 0.079 |
| Shape of Motion | 18.63 | 0.674 | 0.321 | 24.89 | 0.732 | 0.113 |
| OriGS | 19.97 | 0.707 | 0.307 | 26.53 | 0.850 | 0.068 |
| RiGS | 18.89 | 0.689 | 0.354 | 25.24 | 0.793 | 0.098 |
| SE(3) B-splineGS | 20.53 | 0.713 | 0.276 | 26.78 | 0.848 | 0.063 |
| USPLAT4D | 20.64 | 0.721 | 0.263 | 26.99 | 0.853 | 0.059 |
| **RayCo4D (Full)** | **20.97** | **0.743** | **0.241** | **27.94** | **0.872** | **0.045** |

运动对应（DyCheck PCK-T↑）与连续时间中间帧重建（NVIDIA 留出时间戳）进一步验证了运动场精度与子帧插值能力：

| 任务 / 基准 | 对比方法 | 指标结果 | RayCo4D | 提升 |
|-------------|----------|----------|---------|------|
| DyCheck 运动对应 (PCK-T↑) | MoSca / OriGS / SE(3) B-splineGS | 0.822 / 0.826 / 0.832 | **0.840** | +1.0% vs 最强基线 |
| NVIDIA 中间时刻 PSNR↑ | SE(3) B-splineGS | 25.76 | **26.87** | +1.11 dB |
| NVIDIA 中间时刻 SSIM↑ | SE(3) B-splineGS | 0.835 | **0.851** | +0.016 (+1.9%) |
| NVIDIA 中间时刻 LPIPS↓ | SE(3) B-splineGS | 0.081 | **0.060** | -0.021 (-25.9%) |

### 消融实验
在相同输入、初始化与训练预算下逐一移除四个核心设计：

| 配置 | DyCheck mPSNR↑ | DyCheck mSSIM↑ | DyCheck mLPIPS↓ | NVIDIA PSNR↑ | NVIDIA SSIM↑ | NVIDIA LPIPS↓ | 说明 |
|------|----------------|----------------|-----------------|--------------|--------------|---------------|------|
| **RayCo4D (Full)** | **20.97** | **0.743** | **0.241** | **27.94** | **0.872** | **0.045** | 完整模型 |
| w/o MSD | 19.62 | 0.691 | 0.313 | 26.61 | 0.845 | 0.062 | 改回轨迹专属节点，掉点最大（-1.35/-1.33 dB，NVIDIA LPIPS +37.8%） |
| w/o RCQ | 19.78 | 0.699 | 0.299 | 26.72 | 0.851 | 0.057 | 查询点在 $\mathbb{R}^3$ 自由优化，-1.19/-1.22 dB，NVIDIA LPIPS +26.7% |
| w/o WNOA factor | 19.94 | 0.703 | 0.283 | 26.77 | 0.854 | 0.055 | 去掉相邻状态过程耦合，-1.03/-1.17 dB，NVIDIA LPIPS +22.2% |
| w/o ARM | 20.79 | 0.738 | 0.247 | 27.77 | 0.868 | 0.049 | 去掉局部残差，整体掉点小（-0.18/-0.17 dB）但 NVIDIA LPIPS +8.9% |

### 关键发现
- **测量-状态解耦 (MSD) 是最大增益来源**：去掉 MSD 后双基准 PSNR 均暴跌超过 1.3 dB、NVIDIA LPIPS 恶化 37.8%，定性图上马腿等快速运动部位轮廓模糊，证明把多条短轨迹跨时段汇聚到共享潜节点比一对一绑定关键得多。
- **射线约束 (RCQ) 与 WNOA 先验形成空间-时间互补**：单独移除任一项都会让两个数据集 PSNR 下降超过 1 dB；视觉上，去掉 RCQ 会让舞者伸展的四肢发虚（参考几何沿像素切向漂移），去掉 WNOA 则让旋转雨伞的伞面色块边界模糊（跨帧动力学失连贯）。
- **局部残差 (ARM) 主攻感知锐度而非全局像素**：去掉 ARM 仅掉 0.17–0.18 dB PSNR，但 NVIDIA LPIPS 仍恶化 8.9%，且在跳跃人物四肢边缘能明显看到更锐利的非刚体轮廓。
- **运行开销与主流基线持平**：200 帧 DyCheck 总计 86 分钟（训练 50 分钟），少于 Shape of Motion (98 分钟)、OriGS (107 分钟)、RiGS (93 分钟) 和 SE(3) B-splineGS (88 分钟)，略慢于 MoSca (60 分钟) 和依赖 MoSca 先验的 USPLAT4D (80 分钟)。

## 亮点与洞察
- **将机器人连续时间状态估计 (WNOA on $\mathrm{SE}(3)$) 引入动态 3DGS**：以往连续动态高斯多直接套用几何样条，缺乏物理协方差结构；RayCo4D 把时间正则与连续插值统一到同一个位姿-速度状态空间模型下，区间越长方差自然放大，既符合运动学直觉又可直接解析求值。
- **参考帧射线参数化把 3D 查询点自由度压缩到 1 维**：单目重投影下 3D 点沿图像平面切向移动容易与运动场互相抵消，锁定相机射线后 $\eta_i$ 只负责校正单目深度尺度误差，把全部时变自由度留给共享潜节点，极大缓解了几何-运动歧义。
- **参考帧恒等锚定的分层残差设计可迁移到任意形变场**：通过 $\bm{\delta}_g(t)=\mathbf{h}_g(\bar{t})-\mathbf{h}_g(\bar{r}_g)$ 在结构上强制参考时刻残差恒为零，并延迟到支架收敛后再激活，这一范式可直接迁移到人体、机器人或物理仿真中的「粗骨架 + 细表面残差」建模。

## 局限与展望
- **长观测空窗内的突变运动难以准确恢复**：作者在附录 E.2 明确指出，当目标长时间被遮挡且期间发生急转、碰撞等突变运动时，局部平滑的 WNOA 恒速均值先验会低估突变，导致中间帧伪影。
- **仍依赖前置几何与跟踪估计的质量**：尽管 MSD 缓解了单条轨迹断裂问题，但当 DA3 相机位姿/深度或 BootsTAPIR 轨迹存在大范围系统性误差时，潜节点状态仍会被带偏，模型目前尚未显式建模测量不确定度。
- **固定等距时间支撑与离线下游耗时**：当前每隔 2 帧均匀布置支撑节点、单场景需约 86 分钟离线优化；未来可结合运动速度自适应分配稀疏支撑时刻、引入显式观测不确定度加权，并探索与强场景级生成先验结合来补全长遮挡区间。

## 相关工作与启发
- **vs MoSca**：MoSca 直接把抬升轨迹作为运动支架节点，轨迹身份与状态身份绑定；RayCo4D 将轨迹降格为射线约束的外部观测量，通过多对多关联汇聚到共享潜节点，在 DyCheck (+1.11 dB mPSNR) 与 NVIDIA (+2.05 dB PSNR) 上均大幅领先，但预处理加训练耗时略长（86 vs 60 分钟）。
- **vs SE(3) B-splineGS**：两者都支持连续时间渲染，但 SE(3) B-splineGS 用抬升轨迹段初始化累计 $\mathrm{SE}(3)$ B 样条控制点，而 RayCo4D 联合估计稀疏位姿-速度状态并用 WNOA 协方差耦合相邻支撑；在未见中间时刻插值上 RayCo4D 领先 1.11 dB PSNR 并降低 25.9% LPIPS。
- **vs USPLAT4D**：USPLAT4D 基于 MoSca 先验构造不确定度引导的时空运动图向弱观测区域传播运动，在现有基线中最强；RayCo4D 无需依赖 MoSca 生成高斯先验，依靠 MSD + WNOA + ARM 的统一连续状态空间框架在 DyCheck (+0.33 dB) 和 NVIDIA (+0.95 dB, LPIPS -23.7%) 上进一步全面超越。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将机器人连续时间 WNOA 状态估计与射线约束测量-状态解耦系统地引入单目 4DGS，视角清晰且数学统一
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 DyCheck、NVIDIA 与 DAVIS，主对比、四项核心消融、运动对应、中间帧插值与耗时拆分齐全，但缺少对长遮挡突变与支撑步长敏感性的定量分析
- 写作质量: ⭐⭐⭐⭐⭐ 动机到公式推导再到附录实现细节条理极清晰，主文与补充材料符号完全自洽
- 价值: ⭐⭐⭐⭐☆ 为单目 4D 动态重建提供了优雅的测量-状态解耦与连续时间动力学范式，对动态 3DGS 与具身场景建模有直接借鉴意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Point4D: Long-Range 4D Motion Reconstruction](../../NeurIPS2026/3d_reconstruction/point4d_long-range_4d_motion_reconstruction.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](../../NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)

</div>

<!-- RELATED:END -->
