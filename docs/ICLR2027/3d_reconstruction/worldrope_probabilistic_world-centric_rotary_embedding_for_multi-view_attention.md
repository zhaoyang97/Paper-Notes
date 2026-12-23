---
title: >-
  [论文解读] WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention
description: >-
  [ICLR 2027][重建与渲染][多视角注意力] 本文提出 WorldRoPE，在多视角 Transformer 的每一层将图像 patch token 反投影为共享世界坐标系下的体素化高斯混合原语，并在投影至查询视角后对旋转位置编码求闭式期望，在不做特征光栅化或重采样的前提下，在新视角合成（RE10K 上 PSNR 较最强基线提升 0.49 dB）、立体深度估计和前馈 3D 重建上均取得全面领先。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "多视角注意力"
  - "旋转位置编码"
  - "3D 高斯原语"
  - "新视角合成"
  - "前馈 3D 重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention

**会议**: ICLR 2027  
**arXiv**: [2610.16337](https://arxiv.org/abs/2610.16337)  
**OpenReview**: [https://openreview.net/forum?id=lDfs80UfAL](https://openreview.net/forum?id=lDfs80UfAL)  
**论文**: [Project Page](https://mjmjeong.github.io/WorldRoPE)  
**领域**: 重建与渲染  
**关键词**: 多视角注意力、旋转位置编码、3D 高斯原语、新视角合成、前馈 3D 重建  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/](https://papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/)  

## 一句话总结
本文提出 WorldRoPE，在多视角 Transformer 的每一层将图像 patch token 反投影为共享世界坐标系下的体素化高斯混合原语，并在投影至查询视角后对旋转位置编码求闭式期望，在不做特征光栅化或重采样的前提下，在新视角合成（RE10K 上 PSNR 较最强基线提升 0.49 dB）、立体深度估计和前馈 3D 重建上均取得全面领先。

## 研究背景与动机
多视角 Transformer 通过跨视角注意力聚合不同相机观测，是新视角合成、深度估计与前馈 3D 重建的核心骨干。标准 2D 图像空间 RoPE 仅依据单幅图像内部的局部像素坐标编码相对位移，导致同一 3D 场景点在不同视角下拥有完全不同的坐标，而图像上相邻的像素在三维空间里可能相距甚远，单靠图像坐标无法建立可靠的跨视角几何对应。

为了把成像几何引入注意力，早期方案将 Plücker 射线图拼接到特征中，GTA 和 PRoPE 则直接利用相机外参或投影矩阵变换 token 特征，最近的 URoPE 和 RayRoPE 进一步借助预设深度锚点或预测深度将 token 定位在相机射线上并投影到查询视角。但这些基于射线的编码忽略了一个基本事实：一个有限大小的图像 patch 观测的是整个视锥体而非一条无宽度的中心射线，像窗框与窗外背景交界处的 patch 往往同时包含多个不同深度的物体，且早期网络层预测的深度本身带有显著不确定性。若强行把 patch 坍缩到单一射线点上，深度误差和前景背景混叠就会直接扭曲旋转相位，干扰跨视角注意力匹配。

针对这一局限，本文从三维体素化概率支撑的角度切入：不再把 token 绑定在确定性的点或射线锚点上，而是让每一层用多组高斯原语同时表达多深度假设、深度不确定性以及 patch 视锥体的空间足迹，再把这种不确定性直接解析地融入 RoPE 旋转算子。**核心 idea：在每层注意力中从 token 特征预测多假设深度及其不确定性，将 key token 反投影为共享世界坐标系下的体积高斯混合原语，投影至查询视角后对 RoPE 求闭式期望，生成带协方差衰减与等效单旋转形式的概率旋转算子，使几何预测与特征更新跨层协同演进。**

## 方法详解

### 整体框架
WorldRoPE 作为即插即用的多视角位置编码模块嵌入 Transformer 的每一层注意力中：输入各视角的 patch token 特征及相机内外参，首先由每层独立的轻量线性头预测每个 key token 的多假设深度分布，并将其反投影为共享世界坐标系下的体积高斯混合原语；随后将这些 3D 高斯原语通过局部仿射近似投影到查询视角成像平面，得到 key token 在查询视角下的 2D 混合高斯位置分布；接着对该分布求 RoPE 算子的闭式期望，得到兼具中心旋转与协方差衰减的期望旋转算子；最后将确定性 RoPE 施加于 query、将期望旋转算子施加于 key 与 value，完成多视角注意力计算，更新后的 token 特征继续送入下一层迭代精炼 3D 几何预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：多视角 patch 特征与相机内外参"] --> B["多假设世界空间高斯支撑<br/>预测多深度与方差，反投影为 3D 高斯混合"]
    B --> C["查询视角投影与闭式旋转积分<br/>仿射投影至查询视角，解析求期望得衰减旋转"]
    C --> D["多视角概率注意力与跨层几何精炼<br/>Q/K/V/O 旋转交互，特征反馈驱动下层几何更新"]
    D --> E["输出：融合跨视角几何的更新特征"]
```

### 关键设计

**1. 多假设世界空间高斯支撑：同时刻画多深度、不确定性与 patch 视锥体足迹**

针对单个 patch 可能跨越前景与背景、且有限像素面积对应三维视锥体的问题，WorldRoPE 在每一层都用轻量线性头从 key token 特征预测 $M$ 组高斯混合参数（混合权重、沿中心射线的深度均值与标准差），无需额外深度监督，完全随主任务端到端学习。为了不丢弃 patch 的空间尺度，作者将像素平面内矩形足迹的均匀偏移（方差由 patch 宽高 $\Delta_u \times \Delta_v$ 决定）与沿射线的深度随机偏移视为独立变量，对反投影过程做一阶线性化，在 key 相机坐标系下构造每个假设对应的 3D 高斯均值与协方差：

$$\bm{\mu}_{k,i}^{m} = \mu_{k,i}^{m}\mathbf{r}_{k,i}, \quad \bm{\Sigma}_{k,i}^{m} \approx (\mu_{k,i}^{m})^{2}\mathbf{B}_{k}\mathbf{C}\mathbf{B}_{k}^{\top} + (\sigma_{k,i}^{m})^{2}\mathbf{r}_{k,i}\mathbf{r}_{k,i}^{\top}$$

其中第一项刻画 patch 视锥体在给定深度处的横向截面积，第二项刻画沿相机射线 $\mathbf{r}_{k,i}$ 方向的深度不确定性，$\mathbf{B}_k$ 为内参逆矩阵 $\mathbf{K}_k^{-1}$ 的前两列，$\mathbf{C}=\operatorname{diag}(\Delta_u^2/12,\Delta_v^2/12)$。随后利用 key 相机的外参将所有原语变换至共享世界坐标系，得到该 token 的世界空间高斯混合密度。与 RayRoPE 仅沿射线取线段、URoPE 使用固定深度锚点不同，这种体素化表示同时保留了多物体深度分叉、估计置信度和透视尺度变化，并且整个过程无需将特征显式光栅化或重采样到目标视角。

**2. 查询视角投影与闭式旋转积分：以协方差衰减抑制不确定位置的错误匹配**

为了在查询视角统一的图像坐标系下对齐 query 与 key，WorldRoPE 借鉴 3D Gaussian Splatting 的局部仿射近似，利用透视投影雅可比矩阵将世界空间高斯混合原语投影到查询视角，得到 key token 在查询图像上的 2D 混合高斯分布 $p_{k,i\to q}(\tilde{\mathbf{u}})$。由于投影位置是随机分布而非确定点，直接套用标准 RoPE 无法反映不确定性；作者利用高斯分布的特征函数，对每个 $2\times 2$ 旋转频率块 $\bm{\omega}$ 解析求出旋转矩阵的期望：

$$\overline{R}_{k,i\to q} = \sum_{m=1}^{M}\alpha_{k,i}^{m}\exp\!\left(-\frac{1}{2}\bm{\omega}^{\top}\bm{\Sigma}_{k,i\to q}^{m}\bm{\omega}\right) R(\bm{\omega}^{\top}\bm{\mu}_{k,i\to q}^{m}) = \bar{a}_{k,i\to q} R(\bar{\theta}_{k,i\to q})$$

每个高斯分量贡献一个位于投影均值处的旋转矩阵，并乘以由投影协方差决定的指数衰减系数 $a_{k,i\to q}^{m}$；所有分量的加权和在每个频率块上可严格等价地合并为单一缩放旋转（有效衰减 $\bar{a}_{k,i\to q}$ 与有效相位 $\bar{\theta}_{k,i\to q}$）。从性质上看，有效衰减的倒数 $\tau_{k,i\to q}=1/\bar{a}_{k,i\to q}$ 充当了按频率与 token 自适应调节的注意力温度——位置越不确定、协方差越大，衰减越强，高频旋转对注意力打分的影响越小，同时投影中心误差 $\bm{\delta}$ 带来的算子扰动上界也被压缩为 $a|\bm{\omega}^{\top}\bm{\delta}|$。当单一假设权重趋于 1 且协方差趋于零时，算子无缝退化为标准确定性 RoPE；此外，与 RayRoPE 均匀区间积分产生的 $\operatorname{sinc}$ 符号振荡不同，高斯积分的衰减恒为正且在 Lie 群推广下无需矩阵求逆，数值更稳定。若搭配混合频率（Mixed）旋转算子，指数项中的交叉项 $2\omega_u\omega_v\Sigma_{uv}$ 还能直接利用投影椭圆的朝向（非对角协方差）。

**3. 多视角概率注意力与跨层几何精炼：几何与特征逐层协同演进**

得到期望旋转算子 $\overline{\mathcal{R}}_{k,i\to q}$ 后，注意力在查询视角坐标系下对确定性坐标的 query 施加标准 RoPE，对来自任意视角的 key 施加期望旋转算子计算内积得分。借鉴 GTA 的做法，WorldRoPE 同时将 $\overline{\mathcal{R}}_{k,i\to q}$ 应用于 value 向量，并在注意力加权聚合后用 query 旋转的转置 $\mathcal{R}(\mathbf{u}_{q,j})^{\top}$ 将输出旋回局部特征空间，消融实验表明这一 V/O 旋转可额外带来 0.36 dB 的 PSNR 增益。更重要的是，由于每层都有独立的轻量线性预测头，浅层较粗糙的高斯原语先引导跨视角特征聚合，更新后语义和几何信息更丰富的特征又在下一层生成更收敛、不确定性更低的高斯原语，形成由粗到细的跨层几何精炼闭环。

### 损失函数 / 训练策略
WorldRoPE 不引入任何辅助深度或几何监督损失，所有高斯混合参数（混合权重经 softmax 归一化、深度标准差经指数参数化、深度均值截断非负）均由各下游主任务损失端到端反向传播学习。在三个任务上的具体配置如下：新视角合成基于 25M 参数的 6 层 LVSM（输入分辨率 $256\times 256$、patch 大小 $8\times 8$、2 个参考视角 + 1 个目标视角、$M=4$），仅新增 55K 参数（+0.23%），使用 $\mathcal{L}_{\mathrm{MSE}} + 0.5\mathcal{L}_{\mathrm{VGG}}$ 训练 80K 步；立体深度估计将其插入 6 层 UniMatch 的全局交叉注意力层（$M=3$），在 Scenes11、SUN3D 与 RGBD 上用 $20\mathcal{L}_{\mathrm{inv}} + 20\mathcal{L}_{\nabla\mathrm{inv}}$ 从头训练 50K 步；前馈 3D 重建则基于预训练 VGGT-1B，每隔 3 个全局注意力块插入 1 个共 8 个几何注意力块（$M=4$），全量训练新增块及相机/深度头，并对对应的 8 个预训练全局注意力块施加 rank-8 LoRA，在 ScanNet++ 896 个场景上用置信度加权的鲁棒对数深度与世界点回归损失训练 50K 步。

## 实验关键数据

### 主实验
新视角合成主实验基于 LVSM 骨干在真实场景数据集 RE10K 与物体中心数据集 Objaverse 上进行，WorldRoPE 在全部指标上均超越 Plücker Ray、GTA、PRoPE、RayRoPE 和 URoPE，其中在含复杂前后景结构的 RE10K 上 PSNR 较最强基线 URoPE 提升 0.49 dB；若将轴向（Axial）旋转替换为混合（Mixed）旋转算子，RE10K 和 Objaverse 的 PSNR 进一步升至 26.84 dB 和 22.71 dB。

| 方法 | RE10K PSNR ↑ | RE10K SSIM ↑ | RE10K LPIPS ↓ | Objaverse PSNR ↑ | Objaverse SSIM ↑ | Objaverse LPIPS ↓ |
|------|--------------|--------------|---------------|------------------|------------------|-------------------|
| Plücker Ray | 24.62 | 0.790 | 0.108 | 15.15 | 0.838 | 0.355 |
| GTA | 25.05 | 0.799 | 0.102 | 22.22 | 0.892 | 0.123 |
| PRoPE | 25.44 | 0.811 | 0.095 | 22.41 | 0.894 | 0.117 |
| RayRoPE | 26.17 | 0.833 | 0.081 | 22.25 | 0.892 | 0.121 |
| URoPE | 26.26 | 0.834 | 0.078 | 21.99 | 0.890 | 0.128 |
| **WorldRoPE (Axial)** | **26.75** | **0.846** | **0.073** | **22.52** | **0.896** | **0.113** |
| **WorldRoPE (Mixed)** | **26.84** | **0.848** | **0.072** | **22.71** | **0.898** | **0.108** |

在跨任务即插即用验证中，WorldRoPE 同样全面领先：在 UniMatch 立体深度估计上，于 Scenes11、SUN3D、RGBD 及零样本未见数据集 ScanNet++ 均取得最低 RMSE（ScanNet++ AbsRel/RMSE 降至 0.224 / 0.386，优于 URoPE 的 0.234 / 0.398）；在 VGGT-1B 微调的前馈 3D 重建任务（ScanNet++ 30 个测试场景）上，深度 AbsRel（0.0567）、归一化 RMSE（0.0619）、相机空间点云 AbsRel（0.0565）和相机旋转误差（0.98）四项指标全部优于 RayRoPE 与 URoPE。

| 任务与骨干 | 评测基准与指标 | RayRoPE | URoPE | **WorldRoPE (ours)** |
|------------|----------------|---------|-------|----------------------|
| 深度估计（UniMatch） | Scenes11 AbsRel ↓ / RMSE ↓ | 0.101 / 0.743 | 0.093 / 0.686 | **0.079 / 0.661** |
| 深度估计（UniMatch） | SUN3D AbsRel ↓ / RMSE ↓ | 0.125 / 0.370 | 0.123 / 0.374 | **0.116 / 0.356** |
| 深度估计（UniMatch） | RGBD AbsRel ↓ / RMSE ↓ | 0.128 / 0.677 | 0.119 / 0.637 | **0.119 / 0.630** |
| 深度估计（UniMatch） | ScanNet++ (unseen) AbsRel ↓ / RMSE ↓ | 0.257 / 0.426 | 0.234 / 0.398 | **0.224 / 0.386** |
| 3D 重建（VGGT-1B） | ScanNet++ Depth AbsRel ↓ / Norm. RMSE ↓ | 0.0579 / 0.0624 | 0.0581 / 0.0626 | **0.0567 / 0.0619** |
| 3D 重建（VGGT-1B） | ScanNet++ Cam.-pts AbsRel ↓ / Rot. Err. ↓ | 0.0575 / 1.04 | 0.0576 / 1.02 | **0.0565 / 0.98** |

### 消融实验
在 RE10K 上对核心组件、假设数量 $M$、温度机制及 V/O 旋转进行消融：

| 配置 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 说明 |
|------|--------|--------|---------|------|
| **WorldRoPE (Full, $M=4$)** | **26.75** | **0.846** | **0.073** | 完整模型（轴向旋转） |
| w/o Probabilistic modeling | 26.30 | 0.835 | 0.082 | 去掉不确定性衰减，掉点最大（-0.45 dB） |
| w/ Learned Temperature | 26.33 | 0.836 | 0.082 | 用学习标量温度替代协方差衰减，仅微增 0.03 dB |
| w/o V/O rotation | 26.39 | 0.838 | 0.079 | 仅旋转 Q/K 不旋转 V/O，下降 0.36 dB |
| w/o Multi-hypothesis ($M=1$) | 26.50 | 0.839 | 0.077 | 退化为单深度假设，下降 0.25 dB |
| $M=2$ hypotheses | 26.61 | 0.842 | 0.075 | 双深度假设较单假设明显提升 |
| $M=8$ hypotheses | 26.73 | 0.846 | 0.073 | 增至 8 个无额外收益，故默认选 $M=4$ |
| w/o Patch footprint | 26.68 | 0.845 | 0.074 | 去掉视锥体横向足迹项，稳定下降 0.07 dB |

### 关键发现
- **概率不确定性建模贡献最大**：去掉概率建模（即取消协方差衰减）导致 PSNR 骤降 0.45 dB，且用网络直接学习共享标量温度（26.33 dB）几乎无法弥补这一差距，说明按频率块从几何协方差解析导出的温度调节才是核心收益来源。
- **多深度假设在物体边界处自发涌现**：可视化表明，预测出双峰或多峰深度分布的 token 集中在物体边缘与遮挡交界处（例如同时覆盖植被与天空的 patch 出现两个清晰深度峰，而纯植被内部仅呈单峰），$M$ 从 1 增至 4 持续提点，到 8 趋于饱和；这也解释了为何定性结果中楼梯扶手、自行车辐条等细长结构保留更锐利。
- **Mixed RoPE 充分释放非对角协方差信息**：在 Objaverse 上，将轴向算子换为混合算子为 WorldRoPE 带来 +0.19 dB 的显著提升，远高于 RayRoPE（+0.08 dB）与 URoPE（+0.04 dB），在 RE10K 上也仅 WorldRoPE 稳定提升 +0.09 dB，验证了投影 2D 高斯的方向相关性被混合频率有效利用。
- **对视角变化与初始化高度鲁棒**：尽管仅用 2 个参考视角训练，推理时增加参考视角数、施加图像缩放（zoom-in）、加入参考相机旋转噪声或将初始深度偏置在 $0.1\times$ 至 $10\times$ 间大幅扰动，WorldRoPE 的性能衰减均明显小于 PRoPE、RayRoPE 与 URoPE。

## 亮点与洞察
- **用解析期望替代显式 3D 特征光栅化**：通过高斯特征函数在频域直接对 RoPE 求闭式期望，把 3D 体积原语的投影不确定性转化为每个频率块的标量衰减与相位偏移，完全避免特征 warp 或 splatting 带来的离散化误差与显存开销。
- **协方差衰减到自适应温度的统一解释**：将多高斯混合的期望旋转精确折叠为单一缩放旋转，并证明有效衰减的倒数等价于按频率自适应的注意力温度，为「几何不确定时自动平滑高频位置匹配」提供了简洁的数学机制。
- **零辅助监督的跨层几何自精炼**：仅靠 0.23% 的额外线性头参数和主任务损失，网络就能在中间层自发学出连贯的 3D 场景几何并逐层收窄不确定性，这一即插即用设计可直接迁移到多视角视频生成、世界模型及具身空间推理 Transformer 中。

## 局限与展望
- **视图对投影带来的 $\mathcal{O}(N^2)$ 几何计算开销**：为兼容现有图像 token 注意力，每层需将 key 视角的 3D 高斯原语分别投影到每个 query 视角，在参考视角数 $N$ 增大时，训练和推理耗时增长快于 2D-Axial 和 PRoPE（作者在附录 A.8 中指出，未来若直接在共享 3D 空间内定义 3D 高斯期望旋转，有望消除成对视角投影）。
- **依赖已知相机内外参**：当前反投影与查询视角投影均假设输入视角提供相机内参和外参，在无标定（unposed）多视角重建或位姿噪声极端严重的场景下，需要结合在线位姿估计或端到端可微相机预测器。
- **一阶线性化与非遮挡假设的局限**：反投影与透视投影均采用局部一阶线性化近似，且高斯混合未显式建模跨视角可见性/遮挡关系，大视场角畸变或严重自遮挡区域仍可能产生冗余的非可见深度假设激活。

## 相关工作与启发
- **vs GTA / PRoPE**：GTA 和 PRoPE 利用相机外参或投影矩阵变换 token 特征以注入相对视角几何，但不显式建模场景深度与空间不确定性；WorldRoPE 进一步预测世界空间多深度高斯原语，在前后景分层复杂的真实场景（如 RE10K）上优势显著（+1.31 dB vs PRoPE）。
- **vs RayRoPE / URoPE**：RayRoPE 沿相机射线预测深度区间做均匀积分，URoPE 在不同注意力头上使用固定深度锚点，二者均将 token 局限于无宽度射线且难以处理单 patch 多深度或初始深度尺度错配；WorldRoPE 以体积高斯混合统一建模多假设深度、不确定性和 patch 足迹，不仅避免均匀积分的 $\operatorname{sinc}$ 符号振荡，还对深度初始化尺度与相机扰动表现出更强鲁棒性。
- **vs 3D Gaussian Splatting / Mip-NeRF**：本文借鉴了 Mip-NeRF 用高斯矩近似视锥体以及 3DGS 局部仿射投影的思想，但将高斯原语用于指导注意力位置编码的闭式期望积分而非渲染像素颜色，开辟了「几何原语驱动 Transformer 隐式跨视角融合」的新路径。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将世界空间体积高斯混合与 RoPE 闭式期望积分结合，动机扎实且数学推导优雅自然。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖新视角合成、深度估计与 3D 重建三大任务，消融、鲁棒性、算子兼容性与计算开销分析非常完整。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、公式与直觉结合紧密，附录中的推导、可视化和实现细节详尽透明。
- 价值: ⭐⭐⭐⭐⭐ 作为低参数开销的即插即用多视角位置编码，对 3D 重建、渲染及世界模型等方向具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Light Field Primitive for Novel View Synthesis](light_field_primitive_for_novel_view_synthesis.md)
- [\[NeurIPS 2026\] Déjà View: Looping Transformers for Multi-View 3D Reconstruction](../../NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](../../NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](../../NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)

</div>

<!-- RELATED:END -->
