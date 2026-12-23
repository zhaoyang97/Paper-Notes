---
title: >-
  [论文解读] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning
description: >-
  [ICLR 2027][重建与渲染][3D 高斯泼溅] LoCoSplat 用无参数的双尺度网格局部平均和仅 0.14M 参数的逐点 MLP 替代前馈 3DGS 中沉重的稀疏 3D U-Net，使整个编码器得以作为单个 fp16 CUDA 图以 30.3 FPS 实时运行，在 RealEstate10K、ACID 和 ScanNet 上全面超越 VolSplat，并在 24 视角下取得 +3.3 PSNR 的领先优势。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "3D 高斯泼溅"
  - "前馈 3D 重建"
  - "新视角合成"
  - "局部上下文聚合"
  - "实时重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning

**会议**: ICLR 2027  
**arXiv**: [2610.04351](https://arxiv.org/abs/2610.04351)  
**OpenReview**: [https://openreview.net/forum?id=3nIgOGSdxt](https://openreview.net/forum?id=3nIgOGSdxt)  
**领域**: 重建与渲染  
**关键词**: 3D 高斯泼溅, 前馈 3D 重建, 新视角合成, 局部上下文聚合, 实时重建  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/](https://papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/)  

## 一句话总结
LoCoSplat 用无参数的双尺度网格局部平均和仅 0.14M 参数的逐点 MLP 替代前馈 3DGS 中沉重的稀疏 3D U-Net，使整个编码器得以作为单个 fp16 CUDA 图以 30.3 FPS 实时运行，在 RealEstate10K、ACID 和 ScanNet 上全面超越 VolSplat，并在 24 视角下取得 +3.3 PSNR 的领先优势。

## 研究背景与动机
前馈 3D 高斯泼溅（feed-forward 3DGS）试图在单次前向传播中从少量带位姿图像直接预测 3D 高斯原语，免去 NeRF 或传统 3DGS 的逐场景优化。主流的像素对齐方法（如 pixelSplat、MVSplat、DepthSplat）容易出现多视角几何错位，且高斯数量被输入分辨率锁死。为解决这一问题，近期研究普遍把推理重心搬到 3D 空间，引入越来越重的可学习 3D 网络，例如 VolSplat 在深度反投影并体素化生成锚点后，使用一个 17M 参数的稀疏 3D U-Net 对稀疏体素特征进行精修，再解码出高斯参数。

然而，这种重型稀疏 3D 网络成了整个管线最大的系统与优化瓶颈。稀疏 3D U-Net 依赖动态形状的稀疏张量计算，不仅拖慢推理（6 视角仅约 7.3 FPS），还无法被 CUDA 图捕获、几乎吃不到混合精度红利（整套系统优化对 VolSplat 仅提速 1.4%）；当视角增至 24 个时，其训练显存暴涨，即便开启激活重计算也要训练 159 小时。更深层的矛盾在于，整个领域默认「3D 阶段的多视角聚合需要强表达能力的可学习 3D 网络」，却没有检验过在深度已经预测的前提下，单个高斯原语究竟需要怎样的 3D 上下文。

从几何结构上看，3D 高斯本质上是局部原语：一旦深度预测完成，每个锚点的位置和基础颜色已经由对应像素决定，3D 阶段真正需要补充的只有尺度、旋转和不透明度所刻画的局部表面布局。同时，在工作体素尺寸 $v=0.001$ 下，锚点极度孤立（6 视角时 99.6% 的锚点在 $3^3$ 邻域内没有任何相邻占用体素），细粒度上的稀疏卷积几乎退化为逐点映射，有效上下文必然来自更粗的空间尺度。**核心 idea：彻底移除可学习 3D 网络，将锚点特征线性投影后在细/粗双尺度网格上做无参数的固定局部平均，再通过极轻量的逐点 MLP 融合并解码高斯参数，从而在超越重型 3D U-Net 质量的同时实现静态形状的整编码器 CUDA 图实时重建。**

## 方法详解

### 整体框架
LoCoSplat 沿用深度引导、体素对齐的前馈 3DGS 管线，从 $V$ 张带内外参的输入图像在单次前向中输出场景的 3D 高斯集合。前段 2D 分支联合单目深度先验与多视角平面扫描代价体预测每视角全分辨率深度与逐像素特征，并将像素反投影体素化为 3D 锚点；后段 3D 阶段摒弃稀疏 3D U-Net，仅用无参数的双尺度网格局部平均聚合上下文，再经逐点 MLP 融合与逐点解码头输出每个锚点的高斯参数，全流程无动态稀疏计算，可整体捕获为单个 fp16 CUDA 图。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["V 张带位姿图像"] --> B["轻量混合深度与特征预测<br/>单目 ViT-B + 64 候选代价体"]
    B --> C["反投影与细体素化<br/>v=0.001 生成 3D 锚点"]
    C --> D["双尺度网格局部平均<br/>细网格直取 + 粗网格无参均值 + 逐点 MLP"]
    D --> E["逐点高斯解码头<br/>两层逐点 MLP 输出 38 维参数"]
    E --> F["静态形状整编码器 CUDA 图<br/>排序分组填充 + fp16 实时推理"]
    F --> G["3D 高斯集合与可微光栅化"]
```

### 关键设计

**1. 轻量混合深度与特征预测：用窄接口、深度可分离回归器与适中候选数兼顾精度、速度与密集视角稳定性**

为了压缩 2D 阶段计算量而不损失强单目几何先验，LoCoSplat 保留冻结的 DepthAnythingV2 ViT-B 主干（86.6M 参数），仅用四个可训练的 $768 \to 384$ 线性投影将其接入 ViT-S 宽度的下游解码器，这一窄接口找回了直接换成 ViT-S 所损失的约 88% 质量。多视角分支在最近邻两视角上通过 CNN 与局部窗口跨视角 Transformer 提取匹配特征，构建 $D=64$ 个逆深度候选的平面扫描代价体（减半自 VolSplat 的 128），并用半宽深度可分离卷积的 UniMatch 风格回归器估计匹配概率与粗逆深度；随后两个 DPT 头分别输出精细全分辨率深度与 132 维逐像素特征（拼接了原图、深度与峰值匹配概率）。

将候选数设为 $D=64$ 不仅提速，还意外揭示并消除了深度引导方法在 24 视角下的性能崩塌。论文给出了相邻候选视差的解析关系：

$$\Delta u = f \, B \, \frac{i_{\max} - i_{\min}}{D - 1}$$

在官方测试索引中，更多视角被塞进约 48 帧的固定跨度，导致相邻视角基线 $B$ 从 6 视角的 9.5 帧骤降至 24 视角的 2.1 帧。当 $D=128$ 时，24 视角的相对 $\Delta u$ 跌至 0.22（仅为健康配置的一半），多视角深度头在优化初期便塌缩为与输入无关的常数 one-hot 分布（所有像素都选同一个候选 bin，深度完全由单目分支硬扛）；而 $D=64$ 将 24 视角的相对 $\Delta u$ 维持在 0.45，使多视角匹配分支保持尖锐且依赖输入的分布。

**2. 双尺度网格局部平均：以无参数的箱式核局部均值替代 17M 稀疏 3D U-Net**

每个像素沿预测深度反投影后，按细体素尺寸 $v=0.001$ 四舍五入体素化为锚点集合，每个占用体素承载其内部点的平均位置与平均 132 维特征。作者将 3D 阶段的上下文聚合建模为分箱形式的 Nadaraya-Watson 局部均值估计，并在两个尺度上各用一个 16 维线性投影（总共仅 4.3k 参数）提取待聚合特征。

细尺度（$h_0 = v = 0.001$）不需要任何额外泼溅操作：由于线性投影与均值运算可交换，且体素均值点落在本体素内，细尺度特征直接取基础体素化后的锚点均值投影即可。粗尺度（$h_1 = H = 0.128$）采用箱式核最近格点泼溅，将所有点的 16 维投影累加到粗格点并除以该格点内的点数 $n_H(c)$ 得到无参数局部均值，再在每个锚点位置回读粗格点特征，最后由一个 0.14M 参数的逐点 MLP $g$（$164 \to 256 \to 256 \to 132$）做残差融合：

$$\mathbf{u}_1(c) = \frac{1}{n_H(c)} \sum_{i:\, c_H(\mathbf{x}_i)=c} \mathbf{W}_1 \mathbf{f}_i, \qquad \mathbf{f}'_a = \mathbf{f}_a + g\big([\mathbf{u}_0(a);\,\mathbf{u}_1(a);\,\mathbf{f}_a]\big)$$

这一设计之所以在参数量减少两个数量级的同时反而超越 VolSplat 的 3D U-Net，有两重原因：一方面，VolSplat 稀疏 U-Net 的有效感受野仅为 93 个细体素（约 $\pm 0.046$），只有粗网格单元（至少 $\pm 0.064$）的约三分之一，且只能靠步长卷积近似按点数归一化；另一方面，消融实验表明粗尺度上下文甚至不需要学习也不需要外观信息，固定低通滤波或纯几何矩统计就能打平，说明 3D 阶段只需轻量低阶局部几何摘要，重型 3D 网络反而在固定训练预算下更早陷入平台期。

**3. 逐点高斯解码头：利用锚点孤立性彻底消除稀疏卷积**

VolSplat 在解码高斯参数时保留了两层 $3^3$ 稀疏卷积（0.21M 参数），但论文通过统计指出，在 $v=0.001$、6 视角条件下仅有 0.42% 的锚点在 $3^3$ 邻域内存在其他占用体素。对 99.6% 的孤立锚点而言，$3^3$ 稀疏卷积严格退化为中心权重的逐点线性变换。因此，LoCoSplat 直接将其替换为两层逐点 MLP（$132 \to 38 \to 38$，仅 6.5k 参数），输出原始偏移、不透明度、尺度、四元数旋转和二阶球谐高阶项。

解码时，高斯中心偏移被 sigmoid 约束在锚点周围 $\pm 1.5v$ 以内，尺度经截断的 $\text{softplus}(\bar{\mathbf{s}}_a - 4)$ 生成，球谐直流项直接固定为锚点像素的平均 RGB，仅由解码头预测高阶视角相关项。去掉最后两层稀疏卷积在完整训练预算下几乎无损画质，同时彻底清除了管线中残余的稀疏张量依赖。

**4. 静态形状整编码器 CUDA 图：将全流程转化为固定张量形状的实时推理栈**

移除所有稀疏卷积与动态形状算子后，LoCoSplat 用精确的排序分组（sort-based voxel group-by）实现体素聚合，并将输出静态填充至固定的 $B \cdot V \cdot H \cdot W$ 行数（无效行赋予零不透明度并移出视野）。这消除了全部依赖数据的张量形状变化与 CPU-GPU 同步，使整个编码器可以被一次性捕获为单个 CUDA 图。

部署栈进一步对 2D 图像侧启用 fp16 自动混合精度，同时将深度值、位姿变换与 3D 阶段固定在 fp32（与纯 fp32 渲染一致性达 68.8 dB，指标四位小数完全一致），并叠加带缓存掩码的 SDPA、融合代价体采样、去除运行时类型检查，以及单目分支与多视角分支的 CUDA 流并行，最终将 6 视角重建延迟压低至 33.0 ms（30.3 FPS）。

### 损失函数 / 训练策略
LoCoSplat 沿用 DepthSplat 与 VolSplat 的纯 RGB 端到端监督范式，不使用任何深度真值。对于 $M=8$ 个目标视角，通过可微 3DGS 光栅化器同时渲染由精细深度 $\mathbf{D}$ 与粗深度 $\tilde{\mathbf{D}}$ 构建的两套高斯集合（共享锚点、3D 阶段与解码头权重），优化 MSE 与 LPIPS 的加权组合：

$$\mathcal{L} = \sum_{m=1}^{M} \Big[ \ell\big(\hat{\mathbf{I}}^{(m)}_{\mathcal{G}(\mathbf{D})}, \mathbf{I}^{(m)}\big) + \beta \, \ell\big(\hat{\mathbf{I}}^{(m)}_{\mathcal{G}(\tilde{\mathbf{D}})}, \mathbf{I}^{(m)}\big) \Big], \qquad \ell(\hat{\mathbf{I}}, \mathbf{I}) = \|\hat{\mathbf{I}} - \mathbf{I}\|_2^2 + \lambda \, \mathrm{LPIPS}(\hat{\mathbf{I}}, \mathbf{I})$$

其中 $\lambda=0.05$，$\beta=0.9$。所有模型（包括复现的 VolSplat 基线）均在 4 张 NVIDIA RTX PRO 6000 上按相同协议训练 150k 步，每卡 batch size 为 1，采用 AdamW 优化器与 one-cycle 学习率调度，主学习率 $2 \times 10^{-4}$（主干 $2 \times 10^{-6}$），12/24 视角训练开启精确激活重计算。

## 实验关键数据

### 主实验
在 RealEstate10K（256×256，约 700 个测试场景）上，LoCoSplat 在 6、12、24 视角的所有三项画质指标上均为最优，同时在单卡 RTX PRO 6000 上拥有最快的重建速度与最低的推理显存：

| 方法 | 6v PSNR↑ / SSIM↑ / LPIPS↓ | 12v PSNR↑ / SSIM↑ / LPIPS↓ | 24v PSNR↑ / SSIM↑ / LPIPS↓ | 6v 推理 (ms)↓ | 6v FPS↑ | 6v 峰值显存 (MB)↓ | 6v 训练耗时↓ |
|------|---------------------------|----------------------------|----------------------------|---------------|---------|-------------------|--------------|
| pixelSplat | 28.95 / 0.900 / 0.163 | OOM | OOM | 238.5 | 4.2 | 31,869 | ~39.6 h |
| MVSplat | 29.13 / 0.924 / 0.091 | 26.97 / 0.912 / 0.101 | 26.23 / 0.903 / 0.108 | 93.8 | 10.7 | 3,528 | ~14.3 h |
| DepthSplat | 30.52 / 0.931 / 0.079 | 28.54 / 0.919 / 0.088 | 26.26 / 0.880 / 0.115 | 81.2 | 12.3 | 7,204 | ~17.1 h |
| WorldMirror‡ | 29.20 / 0.914 / 0.106 | 29.56 / 0.921 / 0.101 | 29.37 / 0.920 / 0.103 | 90.8 | 11.0 | 5,673 | — |
| VolSplat (reported) | 31.30 / 0.941 / 0.075 | 29.40 / 0.928 / 0.085 | 27.21 / 0.896 / 0.111 | — | — | — | — |
| VolSplat (retrained, fp32) | 30.93 / 0.938 / 0.078 | 30.86 / 0.939 / 0.077 | 27.24 / 0.881 / 0.127 | 137.0 | 7.3 | 7,271 | ~35.4 h |
| LoCoSplat (fp32 eager) | 31.51 / 0.942 / 0.074 | 31.47 / 0.942 / 0.073 | 30.57 / 0.934 / 0.082 | 56.9 | 17.6 | 3,873 | ~13.2 h |
| **LoCoSplat (deployed)** | **31.51 / 0.942 / 0.074** | **31.47 / 0.942 / 0.073** | **30.57 / 0.934 / 0.082** | **33.0** | **30.3** | **1,081** | **~13.2 h** |

在跨域泛化评测（6 视角）中，LoCoSplat 对 VolSplat 的领先幅度进一步扩大：在零样本迁移到 ACID（173 个自然场景）时，LoCoSplat 达到 33.16 PSNR / 0.931 SSIM / 0.091 LPIPS，配对领先重训 VolSplat（32.29 / 0.924 / 0.097）+0.87 PSNR（77% 场景占优）；在 ScanNet（72 个室内序列）按相同协议微调 150k 步后，LoCoSplat 达到 29.16 PSNR / 0.911 SSIM / 0.115 LPIPS，配对领先微调后的 VolSplat（28.24 / 0.905 / 0.122）+0.92 PSNR，大幅超越 FreeSplat（27.45 PSNR）。在 24 视角下，LoCoSplat 的编码器耗时 137.4 ms、峰值推理显存 2.9 GB、训练耗时 27 h，而 VolSplat 分别为 548.5 ms、27.3 GB 和 159 h。

### 消融实验
下表汇总了从 VolSplat 逐步演进到 LoCoSplat 的架构消融（RealEstate10K 6 视角，709 场景）以及 12/24 视角平面扫描候选数 $D$ 的机理验证（配对差异在 0.03 PSNR 以内视为打平）：

| 实验组与配置 | 关键参数 / 尺度 | PSNR↑ | LPIPS↓ | 编码器耗时 (ms) | 说明 |
|--------------|-----------------|-------|--------|-----------------|------|
| 演进：VolSplat (稀疏 3D U-Net, 17M) | 6v, $D=128$ | 30.93 | 0.078 | 137.0 | 基线，80k 步后测试集停滞 |
| 演进：→ 8 层网格 + MLP | 6v, 0.001–0.128 | 31.64 | 0.073 | 118.0 | 去 U-Net 反涨 +0.71 PSNR |
| 演进：→ 2 层网格 (Two-grid 模型) | 6v, {0.001, 0.128} | 31.63 | 0.072 | 94.4 | 砍至 2 层画质不变，提速 20% |
| 演进：→ 逐点解码头 + $D=64$ | 6v, $D=64$ | 31.60 | 0.073 | 58.9 | 去稀疏卷积头，近乎无损 |
| 演进：→ 窄接口 + DWConv + CUDA 图 (= LoCoSplat) | 6v, $D=64$ | 31.51 | 0.074 | 33.0 | 完整部署栈，提速 4.2× |
| 尺度消融：仅细网格 (1 层) | 6v, 0.001 | 31.38 | 0.075 | — | 去掉粗尺度掉 0.13 PSNR |
| 尺度消融：12 层更宽窗口 | 6v, 0.001–2.048 | 31.62 | 0.073 | — | 扩大最粗尺度再涨 +0.12 PSNR |
| 候选数验证：12v LoCoSplat ($D=64$) | 相对 $\Delta u=0.92$ | 31.49 | 0.073 | — | 健康基准（Table 5 重评） |
| 候选数验证：12v LoCoSplat ($D=256$, 预注册) | 相对 $\Delta u=0.23$ | 28.39 | 0.109 | — | 预测崩塌成立（-3.10 PSNR，99% 场景） |
| 候选数验证：24v LoCoSplat ($D=64$) | 相对 $\Delta u=0.45$ | 30.56 | 0.082 | — | 健康运行 |
| 候选数验证：24v LoCoSplat ($D=128$) | 相对 $\Delta u=0.22$ | 28.08 | 0.114 | — | 复现 VolSplat 崩塌（-2.49 PSNR，98% 场景） |
| 候选数验证：24v LoCoSplat ($D=32$, 预注册) | 相对 $\Delta u=0.91$ | 30.39 | 0.083 | — | 预测健康成立（仅 -0.18 PSNR） |

### 关键发现
- **去掉 3D U-Net 本身就能带来最大增益**：在完全一致的 150k 步训练协议下，仅用固定网格均值 + 0.16M 逐点 MLP 替换 17M 稀疏 3D U-Net 就提升 +0.70 PSNR，同时可训练参数减少 33%、训练吞吐提高 1.67×；VolSplat 的 U-Net 在约 80k 步后测试 PSNR 停滞，而网格模型持续提升。
- **粗尺度上下文既不需要学习，也不需要外观特征**：在 Two-grid 模型的粗源消融（Table 11）中，将可学习粗尺度重泼溅替换为无训练的硬盒池化（31.58）、高斯低通（31.59），或完全剥离外观信息的 10 维几何统计量（点数密度、质心偏移、各轴标准差、对数深度均值与标准差，31.63 PSNR），全部在复现噪声（$\le 0.03$ PSNR）内打平；只有彻底移除粗尺度才会掉 0.13 PSNR。
- **24 视角崩塌是深度分支候选间距的优化失败，而非 3D 阶段缺陷**：崩塌模型的归一化匹配熵跌至 0.000、众数 bin 占比达 100%、多视角深度相对最终深度的误差高达 36%–48%；反过来，把原始 VolSplat 在 24 视角下仅将 $D$ 改为 64 重新训练，其训练损失曲线立即回到 LoCoSplat 的健康轨迹。
- **架构改动贡献了大部分加速，并解锁了系统级优化**：从 137.0 ms 到 33.0 ms 的 4.2× 提速中，仅纯 fp32 eager 模式下的架构简化就已降至 56.9 ms（2.4×）；而静态形状消除稀疏算子后，CUDA 图与 fp16 才得以生效（VolSplat 无法享受这些优化，仅快 1.4%）。

## 亮点与洞察
- **对 3D 阶段必要性的「证伪式」受控实验**：作者没有停留在「我的轻量模块更快」，而是通过无训练低通滤波、纯几何矩描述符以及锚点 99.6% 孤立率分析，实证拆解了深度引导体素 3DGS 中 3D 阶段到底在算什么，挑战了「3D 聚合必须堆重型 3D 网络」的惯性假设。
- **用预注册实验验证 24 视角崩塌机理**：论文发现 24 视角掉点来自平面扫描视差间距 $\Delta u \propto B/(D-1)$ 过小导致的深度头塌缩后，专门在训练前预注册了「12 视角 $D=256$ 必崩塌」和「24 视角 $D=32$ 必健康」两个预测并全部命中，这种先建模预测再验证的科学分析在工程论文中非常扎实。
- **可迁移的静态排序体素聚合范式**：用固定长度填充的排序分组（sort-based group-by）加无参网格平均替代动态稀疏张量，使整个 3D 管线具备静态形状并可整图捕获为 CUDA Graph，这一思路可直接迁移到其他基于深度反投影的实时点云/体素前馈重建与渲染系统。

## 局限与展望
- **实验覆盖面仍受限**：作者明确指出，3D 阶段消融仅在 6 视角下与 VolSplat 的稀疏 U-Net 对比，未与更小的 3D CNN 或局部注意力网络对照；且所有评测局限在带真值位姿的 $256 \times 256$ 设置下，尚未在 $512^2$ 高分辨率（$H=0.128$ 可能不再适配）、更宽基线数据集（如 DL3DV）或存在位姿/深度噪声的条件下验证。
- **强依赖前端深度质量与锚点孤立假设**：解码头将高斯中心偏移限制在 $\pm 1.5v$ 内，整体几何几乎完全由 2D 深度分支主导；当输入视角更密集或分辨率更高时，锚点孤立率会下降，逐点解码头可能不再等价于稀疏卷积。
- **简单箱式均值在遮挡边界存在模糊风险**：粗尺度直接对格点内所有点取等权平均，在平滑表面加同方差噪声假设下最优，但在深度跳变的遮挡边界处会混叠前后景特征；未来可探索结合深度不连续感知的轻量自适应加权，或根据场景尺度与分辨率自适应调整粗网格带宽 $H$。

## 相关工作与启发
- **vs VolSplat**：VolSplat 采用深度引导体素化 + 17M 稀疏 3D U-Net + 稀疏卷积解码头，动态稀疏算子导致推理慢、显存高且无法做 CUDA 图捕获；LoCoSplat 保留其 2D 到锚点的体素对齐框架，用无参双尺度网格均值 + 0.14M 逐点 MLP 与逐点解码头替代全部稀疏 3D 计算，实现 4.2× 加速、85% 显存下降并在 6/12/24 视角上全面反超，但同样依赖精确相机位姿。
- **vs DepthSplat / MVSplat**：这类像素对齐前馈 3DGS 直接为每个像素预测高斯，避免了稀疏 3D 体素开销，但在多视角下易产生几何重影和薄结构模糊，且 24 视角下显存超过 24 GB；LoCoSplat 通过体素锚点与粗尺度局部平均兼顾了多视角一致性与极低显存（24 视角仅 2.9 GB），速度还比 DepthSplat 快 2.5×。
- **vs WorldMirror / AnySplat**：这类无位姿大模型基于十亿参数级几何 Transformer 在大规模多数据集上预训练，随视角增多性能平稳（WorldMirror 在 24 视角仍达 29.37 PSNR），但模型庞大、推理延迟高（85–91 ms）且细碎纹理易模糊；LoCoSplat 参数小一个数量级、仅在单数据集训练，在带位姿设定下兼具更高细节保真度与 3× 速度优势，不过不具备无位姿重建能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 反直觉地用无参数双尺度网格均值击败 17M 稀疏 3D U-Net，并以预注册实验精准揭示密集视角崩塌的视差间距机理。
- 实验充分度: ⭐⭐⭐⭐☆ 在 RealEstate10K 多视角、零样本 ACID、微调 ScanNet 及统一硬件测速协议下对比详实，若补齐高分辨率与宽基线数据会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、直击要害，受控消融与局限性分析坦诚清晰。
- 价值: ⭐⭐⭐⭐⭐ 为实时前馈 3DGS 提供了可直接落地的 30 FPS 架构与系统的工程/优化洞察。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)
- [\[AAAI 2027\] Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data](../../AAAI2027/3d_reconstruction/robust3r_feed-forward_3d_reconstruction_from_unreliable_multimodal_data.md)

</div>

<!-- RELATED:END -->
