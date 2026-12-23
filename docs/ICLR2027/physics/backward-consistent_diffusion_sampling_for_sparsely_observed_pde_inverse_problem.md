---
title: >-
  [论文解读] Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems
description: >-
  [ICLR 2027][物理/科学计算][偏微分方程] 针对稀疏观测 PDE 逆问题中输出空间扩散求解器无法修正观测零空间误差的缺陷，本文提出函数空间后向一致采样方法 FunBCS，将观测一致性优化前移至去噪器输入空间并配以基于选择窗口的步数调度器，在四个 PDE 基准上将重建误差降低 27%–69% 同时实现 1.4–2.1 倍加速。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "偏微分方程"
  - "函数空间扩散模型"
  - "输入空间优化"
  - "后向一致采样"
  - "步数调度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems

**会议**: ICLR 2027  
**arXiv**: [2610.04624](https://arxiv.org/abs/2610.04624)  
**OpenReview**: [https://openreview.net/forum?id=L6tx0YqWOk](https://openreview.net/forum?id=L6tx0YqWOk)  
**领域**: 物理/科学计算  
**关键词**: PDE 逆问题, 函数空间扩散模型, 输入空间优化, 后向一致采样, 步数调度  
**网页版**: [https://papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/](https://papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/)  

## 一句话总结
针对稀疏观测 PDE 逆问题中输出空间扩散求解器无法修正观测零空间误差的缺陷，本文提出函数空间后向一致采样方法 FunBCS，将观测一致性优化前移至去噪器输入空间并配以基于选择窗口的步数调度器，在四个 PDE 基准上将重建误差降低 27%–69% 同时实现 1.4–2.1 倍加速。

## 研究背景与动机
在地球物理、流体力学、材料科学与生物医学成像等领域，偏微分方程（PDE）逆问题要求从稀疏且往往高度不完备的解场观测中反推未知的物理系数场。由于正向算子通常是非单射且高度病态的，同一组稀疏观测可能对应多个截然不同的物理系数场，因此主流研究采用贝叶斯后验采样框架。近年来，函数空间扩散模型凭借对高维多模态先验的强大表达力，成为求解此类逆问题的新范式。包括 DiffusionPDE、FunDPS 和当前最优的 DDIS 在内，现有扩散 PDE 逆问题求解器在每个采样时间步都将流程拆分为两步：先由去噪器输出干净系数场估计，再固定去噪器输入、在去噪器输出空间单独调整重建结果以满足观测一致性。

这种输出空间优化在稀疏观测场景下存在根本性瓶颈。由于正向观测算子的零空间非平凡，观测一致性损失的梯度在不可观测方向上恒为零，因此输出空间更新无法改变去噪器预测中的零空间分量。当物理系数场包含间断（如 Darcy 流的分段常数渗透率）时，先验分布天然呈现多模态结构，不同间断位置对应的模态在不可观测方向上存在显著差异。一旦去噪器在采样中后期偏向了错误模态，输出空间优化既无法纠正零空间偏差，也难以帮采样器逃离错误模态，只能被动依赖下一步重加噪后去噪器“自行纠错”。

本文从去噪器本身的结构出发寻找突破口：在多模态先验下，去噪器输出的零空间分量由后验模态权重决定，而该权重是去噪器输入的函数。**核心 idea：将扩散去噪与观测一致性约束耦合为去噪器输入空间优化（函数空间后向一致采样 FunBCS），在每个噪声层级通过反传穿透神经算子代理与去噪器来直接更新输入状态，从而联动修正零空间分量，并依据理论推导的“选择窗口”动态分配各噪声层级的优化步数。**

## 方法详解

### 整体框架
FunBCS 沿用解耦的函数空间扩散框架：系数场先验由预训练的函数空间方差爆炸（VE）扩散去噪器建模，PDE 正向解算子由可微神经算子代理近似，从而无需针对不同观测算子重新训练。采样从高斯随机场（GRF）初始化的高噪声状态出发，仅需 $N=10$ 个离散噪声层级（远少于 DDIS 的 100 层）；在每个层级，调度器先按噪声水平分配优化步数，随后以当前噪声状态热启动，在输入空间迭代执行观测一致性优化，最后将优化后的去噪器输出重加噪进入下一层级，直至得到最终重构的系数场。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["稀疏解场观测与 GRF 初始噪声"] --> B["选择窗口步数调度<br/>按噪声水平分配步数 F(t_k)"]
    B --> C["输入空间后向一致优化<br/>反传穿透神经算子与去噪器更新输入"]
    C --> D["固定去噪输出并重加噪<br/>进入下一噪声层级"]
    D -->|未到最终层级| B
    D -->|到达 t_0| E["重建的物理系数场"]
```

### 关键设计

**1. 输入空间后向一致优化：联动修正观测零空间误差并逃离错误先验模态**

在 DDIS 等输出空间优化方法中，观测一致性损失直接对重建场求导，其梯度落在正向算子行空间内、在零空间分量为零，因此无论做多少步输出空间迭代，期望意义上的零空间误差都与去噪器初始预测完全相同（论文 Proposition 1 与 Corollary 1）。在间断系数场下，如果去噪器偏向了错误的间断位置模态，这一零空间偏差会一直残留到采样结束。

FunBCS 将去噪与观测约束合并为单个输入空间优化问题：在固定噪声层级 $t_k$ 下，直接优化去噪器输入 $\bm{v}$，使经过去噪器 $D_{\bm{\theta}}$ 与可微正向代理 $\mathcal{O}_h \circ \mathcal{G}_{h,\bm{\phi}}$ 后的预测观测贴合真实观测 $\bm{u}_{\mathrm{obs}}$：

$$\arg\min_{\bm{v}} \left\| \mathcal{O}_h \circ \mathcal{G}_{h,\bm{\phi}} \circ D_{\bm{\theta}}(\bm{v}, t_k) - \bm{u}_{\mathrm{obs}} \right\|_2^2$$

实际执行中，算法以当前噪声状态 $\bm{a}_{t_k}^{(B)}$ 热启动，用 Adam 迭代更新输入 $\bm{v}$ 共 $F(t_k)$ 步，随后直接取 $D_{\bm{\theta}}(\bm{v}_{F(t_k)}, t_k)$ 作为干净重构并叠加函数空间协方差为 $\bm{K}$ 的高斯噪声进入下一层级。由于重构结果严格落在去噪器值域内，该方法在函数空间实现了后向一致采样（backward-consistent sampling）。

从理论视角看，输入空间梯度流等价于以去噪器雅可比半正定矩阵 $\nabla_{\bm{v}} D^*(\bm{v}, t_k)\nabla_{\bm{v}} D^*(\bm{v}, t_k)^\top$ 为预处理器的输出空间优化（Proposition 7）。这一隐式预处理器把可观测方向上的观测残差耦合到了不可观测的零空间方向上，从而单调提高正确先验模态的后验概率、严格收缩零空间误差（Proposition 3），并在足够步数下保证恢复真实模态（Theorem 1）。相比 FAPS 等显式估计各向异性协方差的方法，该预处理器直接由已训练好的去噪器诱导出，无需额外数据估计。

**2. 选择窗口步数调度：在关键中间噪声区间集中算力并保留全局保底步数**

输入空间优化每步都需要同时对正向代理和去噪器反向传播，单步开销高于仅穿透代理的 DDIS。若在所有噪声层级均匀分配步数，算力会被大量浪费在低效区间。作者通过连续时间梯度流分析揭示了两条关键规律：第一，若某个高层级未分配优化步数而保留了偏向错误模态的趋势，后续低噪声层级逃离错误模态所需的步数会随 $\sigma_{t_k}\to 0$ 呈指数爆炸（Proposition 4）；第二，在极高噪声下，去噪器输出对输入变化不敏感导致梯度流极慢，而在极低噪声下，去噪器已锁定错误模态，因此切换模态代价最低的区间位于中间噪声范围 $[\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}}]$，即“选择窗口”（Proposition 5）。

基于这两条理论约束，论文设计了平滑多项式窗口权重：

$$\omega(\sigma) = \left[1 + (\sigma/\sigma_{\mathrm{high}})^\beta\right]^{-1}\left[1 + (\sigma_{\mathrm{low}}/\sigma)^\beta\right]^{-1}$$

给定总步数预算 $M$，调度器先在每个噪声层级保留保底步数 $k_{\min}$ 以防止错误模态锁死，再将剩余步数 $M - N k_{\min}$ 按 $\omega(\sigma_{t_k})$ 比例分配。由此衍生出两种模式：精度模式（FunBCS-AC）保持总步数 $M=NK=800$ 不变，将步数向选择窗口集中以提升精度；效率模式（FunBCS-EF）根据窗口权重自动计算缩减预算 $M^\star$，在窗口内保留不低于均匀分配的步数、仅裁减窗口外冗余步数，无需重新调参即可在精度与速度间连续权衡。

### 损失函数 / 训练策略
FunBCS 属于推理期采样算法，无需重新训练扩散模型或正向算子。实验中直接复用 DDIS 公开的预训练函数空间扩散先验（神经算子参数化得分网络）、神经算子正向代理与 VE 噪声调度。输入空间优化采用 Adam 优化器，学习率为 0.03，默认设置 $N=10$ 个噪声层级、基础单层步数 $K=80$（精度模式总预算 $M=800$），共享调度常数固定为 $\beta=2$、$k_{\min}=10$、$\tau=0.7$。仅窗口边界 $(\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}})$ 针对每个 PDE 在 20 个验证样本上做粗粒度网格搜索（最多 9 次运行，单张 A100 约 50 分钟）：Poisson 为 $(0, 0.711)$，Helmholtz 为 $(0, 0.335)$，Navier–Stokes 为 $(0, 0.144)$，多模态的 Darcy 流为双边窗口 $(0.335, 2.6)$。

## 实验关键数据

### 主实验
实验在 $128\times 128$ 网格的四个 2D PDE 逆问题上进行，每个样本随机观测 500 个无噪声解场点（占网格 3%），统计 100 个测试样本的均值与标准差。Poisson、Helmholtz、Navier–Stokes 报告相对 $\ell_2$ 误差（%），Darcy 报告以中值 7.5 阈值化后的像素误分率（%）；$E_s$ 为径向平均功率谱能量误差，耗时为单张 NVIDIA A100 上的单样本推理秒数（越低越好）。

| 方法 | Poisson rel. $\ell_2$ / $E_s$ | Helmholtz rel. $\ell_2$ / $E_s$ | Navier–Stokes rel. $\ell_2$ / $E_s$ | Darcy err. rate / $E_s$ | 单样本耗时 (s) |
|------|-------------------------------|---------------------------------|-------------------------------------|-------------------------|----------------|
| DiffusionPDE | 21.20 ± 6.86 / 0.150 | 18.93 ± 5.04 / 0.133 | 9.49 ± 1.65 / 0.230 | 7.49 ± 4.60 / 0.311 | 274.5 |
| FunDPS | 22.05 ± 7.11 / 0.169 | 16.25 ± 4.09 / 0.156 | 8.18 ± 1.53 / 0.381 | 5.04 ± 2.71 / 0.152 | 14.5 |
| DDIS | 15.76 ± 5.08 / 0.071 | 15.47 ± 4.34 / 0.070 | 8.36 ± 1.55 / 0.158 | 7.48 ± 3.89 / 0.165 | 18.0 |
| FunBCS (uniform) | 10.51 ± 3.38 / 0.050 | 9.90 ± 2.71 / 0.056 | 6.23 ± 1.13 / 0.300 | 2.82 ± 1.56 / 0.113 | 16.5 |
| FunBCS-EF | 10.22 ± 3.33 / 0.056 | 10.04 ± 2.95 / 0.085 | 6.14 ± 1.11 / 0.280 | 2.69 ± 1.50 / 0.086 | 10.4 |
| **FunBCS-AC** | **9.60 ± 3.08 / 0.047** | **9.06 ± 2.51 / 0.069** | **5.89 ± 1.04 / 0.288** | **2.32 ± 1.27 / 0.080** | **16.5** |

### 消融实验
下表汇总步数调度器在 FunBCS 与 DDIS 上的消融与泛化结果（均在 100 个测试样本上评估；FunBCS-EF 在四项任务上动态确定的总步数 $M^\star$ 分别为 607、506、406、488，平均削减 37% 步数）。

| 配置 | Poisson rel. $\ell_2$ | Helmholtz rel. $\ell_2$ | Navier–Stokes rel. $\ell_2$ | Darcy err. rate | 平均耗时 (s/sample) | 说明 |
|------|-----------------------|-------------------------|-----------------------------|-----------------|---------------------|------|
| FunBCS (uniform, $M=800$) | 10.51 | 9.90 | 6.23 | 2.82 | 16.5 | 无调度，10 层每层 80 步 |
| FunBCS-AC ($M=800$) | 9.60 | 9.06 | 5.89 | 2.32 | 16.5 | 同预算向窗口集中，误差平均再降 10% |
| FunBCS-EF (动态 $M^\star$) | 10.22 | 10.04 | 6.14 | 2.69 | 10.4 | 裁减 24%–49% 步数，较均匀快 1.6x 且平均更准 |
| DDIS (uniform, $M=2000$) | 15.76 | 15.47 | 8.36 | 7.48 | 18.0 | 100 层每层 20 步 Langevin |
| DDIS + 调度器 (AC) | 14.68 | 13.95 | 8.08 | 6.64 | 18.0 | 调度器迁移至输出空间方法，误差平均降 8% |
| DDIS + 调度器 (EF) | 15.56 | 16.66 | 8.28 | 6.64 | 13.9 | 平均提速 1.3x（Darcy 窗口宽故退化为满预算） |

### 关键发现
- **间断多模态问题增益最大**：相比 DDIS，FunBCS-AC 在 Poisson、Helmholtz、Navier–Stokes、Darcy 上分别将重建误差降低 39%、41%、30% 和 69%（Darcy 误分率由 7.48% 降至 2.32%，降幅达 3.2 倍），直接印证了输入空间优化解决多模态零空间失配的理论预测。
- **极强的错误模态逃逸能力**：在 Darcy 流的受控逃逸实验中，作者将真实场所有间断界面平移 5 个像素构造 11% 误差的错误场 $\bm{a}_-$ 并从 $\sigma=0.5$ 开始采样；FunBCS 在 50 个测试样本中有 94% 成功逃逸回真实模态，而 DDIS 逃逸率为 0%，即使把 DDIS 推理预算翻倍也仅达到 18%。
- **算力扩展曲线全面占优**：在所有推理时间预算下 FunBCS 均优于基线；例如在 Poisson 上，FunBCS 仅用 8 秒/样本即可达到 11.8% 相对 $\ell_2$ 误差，而 DDIS 即使耗时 72 秒/样本最好也只能达到 13.7%。
- **Navier–Stokes 频谱误差指标的相位盲区**：FunBCS 在 Navier–Stokes 上 $\ell_2$ 误差明显更低，但 $E_s$ 高于 DDIS（0.288 vs 0.158）。作者通过傅里叶相干系数 $\mathcal{K}(k)$ 诊断发现，在波数 $k > 8$ 后两种方法的相干度均接近零，说明高频模态根本无法从 3% 稀疏观测中恢复；DDIS 只是生成了与真实相位无关的高频纹理，从而讨巧地拉低了相位盲的 $E_s$，却增大了平方误差。
- **窗口形状重于精确边界**：在 Darcy 流的边界敏感性分析中，将选定双边窗口的上下界各偏移一个网格步（约 2 倍 $\sigma$）时，误分率仍稳定在 2.34%–2.60%（均优于均匀分配的 2.88%），但若误用适用于平滑 PDE 的单边低噪声窗口，误差会飙升至 4.67%，表明窗口形态（双边 vs 单边）对应先验的平滑/间断物理结构。

## 亮点与洞察
- **理论分析直击扩散逆问题求解器的核心分水岭**：将现有方法统一归纳为“输出空间优化 vs 输入空间优化”，并用一个简洁的一维间断 Poisson 模型严格证明了输出空间零空间不变性与输入空间隐式雅可比预处理机制，把看似启发式的 SITCOM/后向一致采样提升到了清晰的 PDE 数学框架。
- **把推理算力分配转化为有理论依据的“选择窗口”调度**：不同于常见方法只调引导步长或权重，本文证明了“零步数会导致指数逃逸时间”和“中间噪声存在最优切换窗口”，由此导出的 3 常数共享调度器不仅服务于 FunBCS，还能直接迁移并加速 DDIS。
- **用傅里叶相干系数揭示 $E_s$ 的评测陷阱**：在 Navier–Stokes 上没有回避不利指标，而是通过频谱相干度拆穿了“能量匹配但相位错误”的幻觉纹理现象，为后续科学计算生成模型评测提供了极具价值的诊断工具。

## 局限与展望
- **依赖预训练先验与神经算子代理的精度**：FunBCS 直接对去噪器与神经算子代理求导，若正向代理在非分布内输入上出现误差（如 concurrent 工作 DiLO 所指出的问题）或扩散先验本身建模不足，输入空间优化可能放大代理偏差。
- **选择窗口仍需按任务离线校准**：尽管粗网格搜索只需约 50 分钟且对边界不敏感，但每个新 PDE 仍需单独准备少量验证样本搜索 $(\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}})$，尚未实现完全无校准的在线自适应调度。
- **实验仅覆盖无噪声固定比例观测**：主实验沿用 DDIS 设置，仅验证了 3% 无噪声点观测，缺乏对不同观测噪声水平、更极端稀疏度以及后验不确定性校准质量（如覆盖率、多样本多样性）的系统评估。
- **后续方向**：作者建议结合间断基函数（如水平集先验）进一步强化非连续系数场重建，并将输入空间后向一致优化推广到序列 PDE 数据同化（data assimilation）场景。

## 相关工作与启发
- **vs DDIS (ICLR Workshop 2026)**：两者共享完全相同的解耦架构（仅对系数场建函数空间扩散先验，用神经算子近似正向解算子），但 DDIS 在去噪器输出空间用退火 Langevin 采样施加观测一致性（100 层×20 步），无法直接更新零空间分量；FunBCS 将优化移至输入空间并压缩至 10 个噪声层级，在误差和速度上实现双重超越。
- **vs DiffusionPDE (NeurIPS 2024) / FunDPS (NeurIPS 2025)**：这两类方法学习系数场与解场的联合扩散先验，并在固定去噪输入下按 DPS 方式施加梯度引导，同样属于输出空间优化；FunBCS 通过解耦先验与输入空间反传，避免了联合分布建模瓶颈与 DPS 似然近似误差，速度较 DiffusionPDE 快逾 20 倍。
- **vs SITCOM (ICML 2025)**：SITCOM 在有限维图像逆问题中提出了后向一致采样的思想；本文将其推广至无限维函数空间与非线性 PDE 场景，补齐了针对多模态间断先验的零空间理论，并原创性地提出选择窗口步数调度机制。
- **vs DDNM (ICLR 2023) / Posterior-DDIM (2026)**：计算机视觉中的零空间扩散方法依赖线性正向算子或其 SVD 分解，难以直接处理 Darcy、Navier–Stokes 等强非线性 PDE 算子，且 DDNM 依然保留去噪器的零空间分量；FunBCS 无需线性算子假设即可通过神经算子代理与去噪器雅可比联动更新不可观测分量。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将输入空间后向一致采样系统引入函数空间 PDE 逆问题，并给出了清晰的零空间与选择窗口理论刻画。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖四个经典线性/非线性与平滑/间断 PDE、算力扩展曲线、错误模态逃逸实验及频谱相干度诊断，但缺少含噪观测与后验校准指标。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到理论再到算法与实验的逻辑闭环非常严密，附录对指标分歧的频谱分析尤为扎实。
- 价值: ⭐⭐⭐⭐☆ 推理期即插即用、无需重训先验，对科学计算扩散逆问题求解器和通用后验采样调度都有直接借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Guided Diffusion Sampling on Function Spaces with Applications to PDEs](../../NeurIPS2025/physics/guided_diffusion_sampling_on_function_spaces_with_applications_to_pdes.md)
- [\[ICLR 2026\] Physics-Constrained Fine-Tuning of Flow-Matching Models for Generation and Inverse Problems](../../ICLR2026/physics/physics-constrained_fine-tuning_of_flow-matching_models_for_generation_and_inver.md)
- [\[NeurIPS 2025\] Adaptive Stochastic Coefficients for Accelerating Diffusion Sampling](../../NeurIPS2025/physics/adaptive_stochastic_coefficients_for_accelerating_diffusion_sampling.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)
- [\[NeurIPS 2025\] Integration Matters for Learning PDEs with Backward SDEs](../../NeurIPS2025/physics/integration_matters_for_learning_pdes_with_backward_sdes.md)

</div>

<!-- RELATED:END -->
