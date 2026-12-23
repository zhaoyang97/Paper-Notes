---
title: >-
  [论文解读] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering
description: >-
  [ICLR 2027][重建与渲染][高斯泼溅] VolS-GS 直接以 3D 高斯云的占据场为计算域构建可微有限体积扩散求解器，首次在 3D 高斯泼溅框架内显式模拟穿过物体内部的次表面光传输，在三个 OLAT 重光照基准上全面刷新 SOTA 并实现 64.5 FPS 实时渲染。 基于单光源逐次采集（OLAT）的可重光照重建…
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "高斯泼溅"
  - "重光照"
  - "次表面散射"
  - "有限体积法"
  - "逆渲染"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering

**会议**: ICLR 2027  
**arXiv**: [2610.04007](https://arxiv.org/abs/2610.04007)  
**OpenReview**: [https://openreview.net/forum?id=RWcRiQ45vV](https://openreview.net/forum?id=RWcRiQ45vV)  
**论文**: [Project Page](https://justin4ai.github.io/VolS-GS)  
**领域**: 重建与渲染  
**关键词**: 高斯泼溅, 重光照, 次表面散射, 有限体积法, 逆渲染  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/](https://papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/)  

## 一句话总结
VolS-GS 直接以 3D 高斯云的占据场为计算域构建可微有限体积扩散求解器，首次在 3D 高斯泼溅框架内显式模拟穿过物体内部的次表面光传输，在三个 OLAT 重光照基准上全面刷新 SOTA 并实现 64.5 FPS 实时渲染。

## 研究背景与动机
基于单光源逐次采集（OLAT）的可重光照重建旨在从已知点光源图像中恢复物体外观，并在未见视角与新光照下真实渲染。3D 高斯泼溅（3DGS）凭借显式空间基元带来了实时渲染速度，催生了 GS3、SSS-GS、SSD-GS 等重光照方案。然而，现有方法大多在每个高斯基元上独立计算外观，即使针对次表面散射（SSS），SSS-GS 也只是将散射残差条件化在光源方向上，而 SSD-GS 则在单个基元处套用闭式偶极子（dipole）扩散核——这类局部核依赖欧氏距离与均匀半无限介质假设，缺乏真正穿过物体内部的传播路径，遇到 C 形空腔或薄壁结构时甚至会错误跨越空气间隙。

近期已有工作（如 Radiosity-GS、Ref-Gaussian）在高斯基元间引入了非局部光传输，但它们追踪的是物体外部空间中的表面互反射，而次表面散射要求光线从表面一点射入、在物体内部介质中经历吸收与多重散射后再从另一位置出射。如果在传统逆渲染管线中先提取封闭网格再做体积网格求解，不仅会破坏 3DGS 的轻量表达，还会阻断几何与介质参数的端到端反传；而若将次表面通道交给自由神经网络去拟合，又极易与同样可学习的阴影衰减和高光分支相互吞噬，导致物理分解失效。

本文发现 3D 高斯本身的空间支撑就可以直接充当体传输的计算域，无需额外网格化或新增体素参数。**核心 idea：将高斯云光栅化为粗网格上的分数占据场并填充内部，在其上求解可微有限体积扩散方程与近表面单次散射来显式传播次表面光能，同时让阴影分支共享传输场透射线索并用防泄漏正则约束高光分支，从而端到端学到既高保真又可解释的材质分解。**

## 方法详解

### 整体框架
VolS-GS 沿用 3DGS 的光栅化渲染管线，仅改变每个高斯基元的着色计算：将基元出射辐射分解为受阴影衰减的直接漫反射、各向异性球面高斯高光，以及独立传播的次表面散射三部分。渲染前，系统把高斯云映射到 64³ 网格形成体传输域，预测逐基元介质系数并运行一次有限体积扩散求解与视图弦长单次散射积分，随后将解出的辐射场插值回各基元，并与传输感知阴影分支配合合成最终图像。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D高斯基元 + 光源/视角"] --> B["基于高斯支撑的体传输域构建<br/>64³分数占据场 + 内部填充 + 光源步进"]
    B --> C["可微有限体积扩散求解与伴随反传<br/>对称线性系统 Fφ=b + 伴随单次求解"]
    C --> D["双路径出射辐射组合<br/>多重扩散采样 + 32步单次散射积分"]
    B --> E["传输感知阴影与高光防泄漏正则<br/>可见性+透射线索预测衰减 + 抑制阴影区高光"]
    D --> F["叠加漫反射/高光与SSS<br/>3DGS光栅化输出"]
    E --> F
```

### 关键设计

**1. 基于高斯支撑的体传输域构建：无网格建立内部散射空间**

高斯基元天然贴合在物体表面，直接体素化只会得到空心薄壳，内部没有介质可供光线穿行；而若将占据网格二值化，又会在阶梯状边界上高估界面面积，扭曲有限体积边界项。VolS-GS 在场景包围盒上铺设 $64^3$ 网格，将高斯的连续空间支撑光栅化为分数占据场 $O(\mathbf{x})\in[0,1]$，再利用高斯子集上的广义绕数（generalized winding number）在不构造水密网格的情况下区分内外、填实物体内部。体素网格本身不携带可学习参数，每次高斯致密化改变数量或每隔 300 步即从当前高斯云重建。

在介质属性建模上，一个轻量 MLP 根据高斯位置编码、逐基元隐向量以及光源和视角方向编码预测三通道散射系数 $\bm{\sigma}_s$ 与吸收系数 $\bm{\sigma}_a$（消光系数 $\sigma_t = \sigma_s + \sigma_a$，扩散系数 $\kappa = 1/(3\sigma_t)$）。这些系数被泼溅到网格并由最近表面体素向内部延拓。随后，对每个活跃体素沿光源方向做 32 步射线步进，累积按占据度加权的光程 $\tau(\mathbf{c}) = \int O\,ds$（使物体不连通部分之间的空气不产生错误消光），由此组装首次散射源项：

$$E(\mathbf{c}) = \frac{e^{-\sigma_t(\mathbf{c})\,\tau(\mathbf{c})}}{d(\mathbf{c})^2}, \qquad b(\mathbf{c}) = \sigma_s(\mathbf{c})\,E(\mathbf{c})\,O(\mathbf{c})$$

这一分解把光程 $\tau$ 固定为随网格更新的纯几何量，而消光系数 $\sigma_t$ 在每步迭代实时更新，避免了每次迭代对每个体素重新积分非均匀介质的高昂开销。

**2. 可微有限体积扩散求解与伴随反传：实现跨基元内部光传输**

与偶极子核按欧氏距离局部评估不同，VolS-GS 在活跃占据域 $\Omega$ 上直接求解带 Robin 边界条件的 P1 扩散方程，以有限体积法离散为每个体素与六个邻域之间的通量平衡：

$$\underbrace{\frac{1}{h^2}\sum_{d\in\mathcal{N}(c)}\kappa_{cd}\,\alpha_{cd}\,(\phi_c - \phi_d)}_{D} + \underbrace{\sigma_a(c)\,O(c)\,\phi_c}_{M} + \underbrace{\frac{|\nabla O|_c}{2A(\eta)\,h}\,\phi_c}_{S} = b(c)$$

其中 $D$ 项通过调和平均面电导 $\kappa_{cd}$ 与开口比例 $\alpha_{cd}=\min(O_c, O_d)$ 在相邻体素间传输注量（fluence）$\phi$，$M$ 项刻画介质吸收，$S$ 项按外界面积 $|\nabla O|_c$ 控制光线逸出。作者对 $|\nabla O|_c$ 做 $3^3$ 盒式平滑并重归一化，彻底解决了阶梯网格上的不收敛问题——在 $64^3$ 与 $96^3$ 分辨率间，解出的 $\phi$ 相关性从 0.08 跃升至 0.97。由于单次散射反照率有上界且吸收恒正，系统矩阵 $F = D + M + S$ 严格对称正定，保证解唯一且可用三级几何 V-cycle 预条件共轭梯度（CG）稳定求解（训练 20 步；推理时用预计算的 Fibonacci 球壳传输基热启动，仅需 8 步，PSNR 误差在 $-0.009$ 至 $0.000$ dB 之间）。

为了不展开 CG 迭代就实现端到端反传，作者采用伴随状态法：由于 $F$ 对称，反向传播只需用同一算子再解一次 $F\lambda = \partial\mathcal{L}/\partial\phi$ 即可得到源项 $b$ 与对角项 $M+S$ 的梯度，显存占用不随迭代次数增长。面电导 $\kappa_{cd}$ 施加 stop-gradient，使介质参数只通过直接参与源项与吸收的通路稳定优化；且方程关于源项线性，推理时可无重训练直接叠加多方向光源完成环境贴图重光照。

**3. 双路径出射辐射组合：融合多重扩散与近表面单次散射**

角度平均的扩散方程擅长描述内部多重散射，却无法刻画靠近表面、仍具方向性的首次散射，因此 VolS-GS 按经典双路分解将两者相加。多重散射出射 $L_{\mathrm{ms}}(g_i)$ 在每个基元沿法线向内偏移一个体素（$\mathbf{x}_i - h\mathbf{n}_i$）处三线性采样 $\phi$，避免直接落在体素化边界上混入外部零值；单次散射 $L_1(g_i)$ 则沿视角射线在介质内部弦长 $U_i$ 上做 32 点数值积分，复用同一占据场与源项 $Q=\sigma_s E$ 而无需新增状态。两路之和经逐基元三通道幅度 $\mathbf{k}^{\mathrm{sss}}_i$ 与场景全局标量 $g_{\mathrm{cal}}$ 校准后输出 $L^{\mathrm{sss}}_i$，直接与受阴影衰减的漫反射和高光项相加：

$$c_i = \frac{D_i}{d_i^2}\mathbf{a}_i\langle\mathbf{n}_i, \bm{\omega}_l\rangle + \frac{D_i}{d_i^2}f^{\mathrm{s}}_i(\bm{\omega}_l, \bm{\omega}_o) + L^{\mathrm{sss}}_i$$

这里刻意不对 $L^{\mathrm{sss}}_i$ 再乘阴影衰减 $D_i$，因为光线在进入介质前的步进衰减与内部吸收已在求解器内完成，重复相乘会造成双重衰减并破坏阴影通道物理含义。此外，当物体不透明、学得的 $\sigma_s \to 0$ 时，源项线性归零而算子仍保持正定，次表面通道会平滑自动关闭而不干扰局部表面着色。

**4. 传输感知阴影与高光防泄漏正则：消除阴影与镜面反射耦合**

当高光基（8 个各向异性球面高斯）和阴影衰减 $D_i\in[0,1]$ 同时可学习时，二者存在严重歧义：如果阴影压暗了直接光，自由的高光分支就能在背光区“画”出平滑辉光来替代次表面散射。为此，阴影分支采用两阶段预测：先从光源视角光栅化高斯云得到几何可见性 $V_i$，再将其与来自传输场的梯度截断线索 $\mathbf{h}_i = [V_i, e^{-\bar{\sigma}_{t,i}\tau_i}, e^{-\bar{\sigma}_{t,i}U_i}, r_i, \chi_i]$（含光源路径透射率、视线弦长透射率以及次表面相对直接光的能量占比与红通道色度比）送入三层 32 维 MLP 预测 $D_i$。对 $\mathbf{h}_i$ 做 stop-gradient 是为了防止阴影分支反向篡改消光场去迎合阴影残差。

进一步地，作者在渲染像素级引入阴影感知高光防泄漏正则项：

$$\mathcal{L}_{\mathrm{leak}} = \frac{1}{|\mathcal{P}|}\sum_{\mathbf{p}\in\mathcal{P}}\tilde{S}(\mathbf{p})\big(1 - \mathrm{sg}[\tilde{D}(\mathbf{p})]\big)$$

其中 $\tilde{S}$ 和 $\tilde{D}$ 分别为像素上 alpha 合成后的高光辐射与阴影衰减。由于对 $\tilde{D}$ 截断梯度，该损失只能通过压低背光区高光能量来降低，无法靠提亮阴影来作弊，从而迫使背光辉光归位到次表面散射通道中。

### 损失函数 / 训练策略
所有模块从零联合训练，总损失为 $\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{photo}} + \lambda_\alpha \mathcal{L}_\alpha + \lambda_{\mathrm{leak}}\mathcal{L}_{\mathrm{leak}} + \lambda_{\mathrm{med}}\mathcal{L}_{\mathrm{med}}$，其中 $\mathcal{L}_{\mathrm{photo}}$ 为 3DGS 的 $\ell_1$ 与 D-SSIM 组合，$\mathcal{L}_\alpha$ 监督累积不透明度（$\lambda_\alpha=0.2$），$\lambda_{\mathrm{leak}}=\lambda_{\mathrm{med}}=0.05$。介质正则 $\mathcal{L}_{\mathrm{med}}$ 一方面在相邻高斯间平滑 $(\log\sigma_t, \text{albedo})$，另一方面约束单个高斯基元的尺度不远超传输网格单元尺寸，防止大基元横跨差异悬殊的注量区域。训练采用渐进策略：前 9k 步热身阶段关闭体传输、仅拟合几何与表面着色；此后每步执行前向与伴随求解，并在 20k 步后冻结校准标量 $g_{\mathrm{cal}}$。单张 A6000 上每个场景训练耗时低于 3.5 小时、显存低于 8 GiB，推理时结合 CUDA Graph 在 SSS-GS 合成集（$256^2$）上可达 64.5 FPS。

## 实验关键数据

### 主实验
实验在三个 OLAT 数据集上展开：专注次表面散射的 SSS-GS（5 合成 + 3 真实场景，60k 迭代），以及材质更丰富的真实集 NRHints（7 场景，100k 迭代）与合成集 GS3（6 场景，100k 迭代）。所有对比基线均在统一分辨率、划分和步数下重训。下表汇总了 SSS-GS 全部 8 个场景以及 NRHints 与 GS3 的数据集均值（PSNR↑ / SSIM↑ / LPIPS↓）：

| 场景 / 数据集 | 指标 | VolS-GS (本文) | SSD-GS | GS3 | RNG | SSS-GS | 相对最强基线提升 |
|---|---|---|---|---|---|---|---|
| Bunny (SSS-GS) | PSNR / SSIM / LPIPS | **40.15** / **0.9920** / **0.0112** | 38.91 / 0.9907 / 0.0129 | 34.71 / 0.9811 / 0.0239 | 35.33 / 0.9859 / 0.0177 | 36.00 / 0.9797 / 0.0323 | +1.23 dB |
| Dragon (SSS-GS) | PSNR / SSIM / LPIPS | **38.06** / **0.9835** / **0.0188** | 37.78 / 0.9828 / 0.0199 | 36.18 / 0.9769 / 0.0251 | 34.61 / 0.9715 / 0.0312 | 34.74 / 0.9596 / 0.0539 | +0.27 dB |
| Candle (SSS-GS) | PSNR / SSIM / LPIPS | **43.64** / **0.9960** / **0.0060** | 41.92 / 0.9942 / 0.0077 | 38.37 / 0.9882 / 0.0167 | 40.34 / 0.9940 / 0.0080 | 38.34 / 0.9864 / 0.0222 | +1.72 dB |
| Soap (SSS-GS) | PSNR / SSIM / LPIPS | **41.01** / **0.9935** / **0.0077** | 38.30 / 0.9884 / 0.0186 | 38.37 / 0.9852 / 0.0243 | 38.50 / 0.9896 / 0.0116 | 36.40 / 0.9762 / 0.0286 | +2.51 dB |
| Statue (SSS-GS) | PSNR / SSIM / LPIPS | **38.35** / **0.9899** / **0.0130** | 35.90 / 0.9845 / 0.0185 | 35.33 / 0.9815 / 0.0207 | 29.21 / 0.9647 / 0.0371 | 35.55 / 0.9765 / 0.0368 | +2.45 dB |
| Crystal (SSS-GS) | PSNR / SSIM / LPIPS | **35.63** / **0.9820** / **0.0189** | 35.21 / 0.9808 / 0.0205 | 35.28 / 0.9813 / 0.0196 | 33.68 / 0.9743 / 0.0291 | 34.62 / 0.9776 / 0.0231 | +0.35 dB |
| JoyfulYell (SSS-GS) | PSNR / SSIM / LPIPS | **32.19** / **0.9690** / **0.0385** | 31.89 / 0.9676 / 0.0411 | 31.55 / 0.9665 / 0.0419 | 30.10 / 0.9582 / 0.0492 | 31.50 / 0.9603 / 0.0468 | +0.29 dB |
| Physalis (SSS-GS) | PSNR / SSIM / LPIPS | **30.22** / **0.9590** / **0.0444** | 29.55 / 0.9585 / 0.0470 | 28.92 / 0.9535 / 0.0479 | 28.65 / 0.9483 / 0.0551 | 28.93 / 0.9461 / 0.0542 | +0.67 dB |
| NRHints (7 场景均值) | PSNR / SSIM / LPIPS | **32.37** / **0.9513** / **0.0779** | 32.05 / 0.9504 / 0.0802 | 31.94 / 0.9500 / 0.0795 | 30.74 / 0.9272 / 0.0998 | 25.16 / 0.8499 / 0.1589 | +0.32 dB |
| GS3 (6 场景均值) | PSNR / SSIM / LPIPS | **31.59** / **0.9702** / **0.0330** | 31.01 / 0.9672 / 0.0362 | 31.11 / 0.9676 / 0.0364 | 28.64 / 0.9560 / 0.0465 | 28.23 / 0.9452 / 0.0649 | +0.48 dB |

### 消融实验
下表给出在次表面散射与阴影均显著的 Bunny 与 Statue 场景上的单因素消融结果（每个变体均从头重训）：

| 配置 | Bunny PSNR↑ | Bunny SSIM↑ | Bunny LPIPS↓ | Statue PSNR↑ | Statue SSIM↑ | Statue LPIPS↓ | 说明 |
|---|---|---|---|---|---|---|---|
| 完整模型 (VolS-GS) | **40.15** | **0.9920** | **0.0112** | **38.35** | **0.9899** | **0.0130** | 各项指标均最优 |
| 去掉体次表面散射 | 34.67 | 0.9812 | 0.0283 | 36.19 | 0.9852 | 0.0173 | Bunny 暴跌 5.48 dB，体传输贡献最大 |
| 去掉阴影分支的传输线索 | 39.17 | 0.9910 | 0.0126 | 35.09 | 0.9818 | 0.0211 | Statue 下降 3.26 dB，阴影衰减失真 |
| 阴影项额外乘到 SSS 上 | 39.02 | 0.9901 | 0.0132 | 37.66 | 0.9885 | 0.0144 | 双重衰减导致新光照泛化下降并扭曲阴影通道 |
| 去掉阴影项 | 36.30 | 0.9859 | 0.0179 | 34.41 | 0.9794 | 0.0230 | 整体着色扁平化，Statue 下降 3.94 dB |

### 关键发现
- **体求解器 vs 局部偶极子核**：在保持其余所有组件完全不变的前提下，仅把体扩散求解替换为 SSD-GS 的逐基元偶极子核（附录 Table 7），7 个扩展测试场景中有 6 个掉点，其中 CupFabric（37.02 → 34.61 dB）和 Pikachu（32.96 → 30.73 dB）跌幅均超过 2 dB；在 Statue 上 SSD-GS 原生次表面通道输出占比甚至为 0.00（本文为 0.52），说明缺乏介质路径的局部核无法稳定承载透射光。
- **对不透明场景的自然退化**：在半透明成分很弱的 Drums 场景上，去掉体 SSS 仅损失 0.10 dB（33.21 → 33.11 dB），印证了当 $\sigma_s \to 0$ 时散射通道平滑退化、不干扰常规不透明物体的理论性质。
- **高光防泄漏正则的价值在于可辨识性而非刷分**：在 7 个场景上开关 $\mathcal{L}_{\mathrm{leak}}$ 对 PSNR 的平均影响仅为 $-0.08$ dB，但它将 Bunny 上高光分支占据的物体像素面积从 68% 压缩至 23%，彻底消除了背光区高光伪影。
- **实时性瓶颈与分辨率解耦**：体传输求解固定在 $64^3$ 网格上，占单帧耗时约 50%–55%（Bunny 82k 基元耗时 14.81 ms / 67 FPS，Drums 550k 基元耗时 47.07 ms），帧时间主要随基元数而非图像像素数增长。

## 亮点与洞察
- **用高斯占据场直接做无网格有限体积求解**：把 3DGS 的连续空间支撑与广义绕数内部填充结合成 $64^3$ 分数占据域，既省去了易出拓扑问题的网格提取，又保留了可微反传与严格对称正定算子，为在离散点/高斯表征上求解偏微分方程提供了干净范式。
- **界面面积平滑实现跨分辨率网格收敛**：在离散 Robin 边界项中对 $|\nabla O|$ 做 $3^3$ 盒式平滑并重归一化，将 $64^3$ 与 $96^3$ 网格求解的相关性从 0.08 拉升到 0.97；这是一个极具工程复用价值的数值细节，可迁移至任何基于粗体素嵌入边界的可微物理求解器。
- **全链路梯度截断纪律与防泄漏解耦**：面电导、阴影分支的传输线索、以及防泄漏正则中的阴影项全部采用 stop-gradient，从机制上阻断了辅助分支通过“扭曲物理场”来走捷径的退化路径，保证材质分解的物理可解释性。

## 局限与展望
- **薄几何边缘的强方向性散射仍不足**：扩散近似本质上是角度平均的 P1 截断，尽管加入了单次散射积分，在 Bunny 耳尖这类仅宽数个平均自由程且侧视的极薄区域仍偏暗，且将网格加密至 $96^3$ 仅改善 0.01 dB，未来需引入面向离散体素的定向散射模型。
- **缺乏凹面间的外部互反射建模**：当前求解器只刻画穿过物体内部介质的传输，不涵盖凹面外部空间中的多次表面反弹（如 Hotdog 中面包下方盘子的柔和互反射偏暗），统一内部体传输与外部表面互反射是自然的延伸方向。
- **介质系数并非真实物理测量值**：由于 $\bm{\sigma}_s, \bm{\sigma}_a$ 由图像监督拟合且条件化在光源与视角方向上，它们本质上是在物理传输结构约束下的外观拟合参数，不能直接当作可跨物体迁移的真实光学常数；同时框架依赖已知点光源的 OLAT 采集设定，推广到未知环境光逆渲染仍需额外光照估计。

## 相关工作与启发
- **vs SSD-GS (ICLR 2026)**：两者都面向 OLAT 可重光照 3DGS 并显式建模阴影与次表面散射，但 SSD-GS 在每个基元独立评估闭式偶极子核，无法沿物体内部几何传播且常出现次表面通道坍缩为空；VolS-GS 改用高斯占据域上的有限体积扩散求解，在所有次表面场景上大幅领先并保持清晰的材质分解。
- **vs Radiosity-GS (SIGGRAPH Asia 2025) / Ref-Gaussian (ICLR 2025)**：这两类方法同样打破了 3DGS 的局部独立着色假设，但它们在物体外部空间追踪表面间的辐射度交换或镜面互反射；VolS-GS 补齐了“穿过物体内部介质”的非局部光传输拼图，两者在物理路径上正交互补。
- **vs SSS-GS (NeurIPS 2024)**：SSS-GS 将显式着色与条件在光照方向的神经残差网络结合，但残差网络容易吞噬全部能量（在 Statue 上残差能量甚至超过最终渲染的 1.5 倍）且在部分真实场景上优化不稳定；VolS-GS 用受偏微分方程约束的体求解器替代黑盒残差，在稳定性与分解纯度上显著胜出。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将可微有限体积扩散求解器与伴随反传无缝嵌入 3D 高斯占据域，打通了无网格的跨基元内部次表面光传输。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大 OLAT 基准共 21 个合成与真实场景，统一重训所有主流基线，并配有细致的单因素消融、偶极子替换对照、分解可视化及失败案例剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 物理动机与数值细节交代极为清晰，坦诚说明拟合介质系数并非真实光学常数以及防泄漏正则不涨分只保分解，行文克制严谨。
- 价值: ⭐⭐⭐⭐⭐ 兼顾实时推理（64.5 FPS）、多光源线性叠加（支持无重训练环境贴图重光照）与清晰材质分解，对可微物理渲染与神经表征结合极具启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[AAAI 2027\] Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam](../../AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i.md)

</div>

<!-- RELATED:END -->
