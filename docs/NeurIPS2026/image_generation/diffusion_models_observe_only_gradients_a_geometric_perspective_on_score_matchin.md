---
title: >-
  [论文解读] Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors
description: >-
  [NeurIPS 2026][图像生成][扩散模型] 本文通过加权 Helmholtz-Hodge 几何分解揭示了扩散模型分数匹配误差中仅有梯度分量会影响反向边缘分布演化（螺线管分量在结构上不可观测），进而推导出更紧致的 KL 散度上界，并基于对偶 Sobolev 恒等式构建了与图像生成质量（FID）高度相关的可计算诊断器。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型"
  - "分数匹配误差"
  - "Helmholtz-Hodge 分解"
  - "Fokker-Planck 方程"
  - "KL 散度上界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors

**会议**: NeurIPS 2026  
**arXiv**: [2606.06179](https://arxiv.org/abs/2606.06179)  
**OpenReview**: [https://openreview.net/forum?id=ZfRxNzTSSZ](https://openreview.net/forum?id=ZfRxNzTSSZ)  
**领域**: 图像生成  
**关键词**: 扩散模型、分数匹配误差、Helmholtz-Hodge 分解、Fokker-Planck 方程、KL 散度上界  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/](https://papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/)  

## 一句话总结
本文通过加权 Helmholtz-Hodge 几何分解揭示了扩散模型分数匹配误差中仅有梯度分量会影响反向边缘分布演化（螺线管分量在结构上不可观测），进而推导出更紧致的 KL 散度上界，并基于对偶 Sobolev 恒等式构建了与图像生成质量（FID）高度相关的可计算诊断器。

## 研究背景与动机
去噪分数匹配（DSM）是现代分数扩散模型的核心训练范式，它通过最小化模型预测分数与真实边缘分布分数之间的时间积分 $L^2$ 误差来学习反向生成过程。现有的主流扩散模型收敛性理论、极小极大最优性分析以及训练目标重加权方案，几乎都建立在基于 Girsanov 定理的经典上界之上——即生成分布与目标分布之间的 KL 散度被完整 $L^2$ 分数误差所控制。因此，学界普遍默认完整 $L^2$ 分数误差是衡量生成分布质量的内在指标，并围绕是否应当在网络架构或损失函数中强制施加保守场（梯度场）约束展开了长期争论。

然而，这一传统认知存在根本性的几何盲区：在无约束神经网络（如主流 U-Net 和 Transformer）所表示的向量场空间中，一个学到的扩散模型完全可以在承受任意大 $L^2$ 分数误差的同时，分毫不差地恢复出目标数据分布。其核心矛盾在于，经典的 Girsanov 分析是在路径空间（path-space）上度量随机过程的分布差异，而生成模型的采样质量仅取决于反向过程的边缘分布（marginal-space）。当我们考察控制边缘密度演化的反向 Fokker-Planck 方程时，分数估计误差仅以加权散度的形式进入方程，这意味着任何满足加权无散条件的误差扰动都会被偏微分算子自动滤除。

为了解开这一矛盾并精确定位真正控制采样质量的误差成分，本文从微分几何与偏微分方程视角切入，对分数估计误差场进行正交分解。**核心 idea：利用加权 Helmholtz-Hodge 分解将分数匹配误差拆分为驱动质量传输的可观测梯度分量与保持局部质量的不可观测螺线管分量，证明仅梯度分量决定边缘分布收敛性并导出更紧的 KL 上界，同时通过 $H^{-1}$ 对偶变分恒等式训练标量判别器来无偏估计该可观测误差。**

## 方法详解

### 整体框架
本文构建了一套从分数误差几何分解、紧凑分布散度界推导到可计算诊断估计的完整分析与评估框架。给定预训练或训练中的扩散分数网络，首先在加权 $L^2(p_s^\star)$ 空间中通过加权 Helmholtz-Hodge 分解将分数估计误差场正交拆解为可观测梯度分量与不可观测螺线管分量；随后利用反向 Fokker-Planck 方程对无散场的滤波性质，证明完整 $L^2$ 误差下界的不可能性定理，并剔除路径空间冗余以建立仅依赖梯度分量的端点 KL 散度上界；最后利用对偶 Sobolev（$H^{-1}$）变分恒等式结合去噪分数匹配残差，在无需显式求解高维椭圆偏微分方程或进行反向采样的前提下，通过轻量级标量势网络估计可观测梯度误差能量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冻结分数网络与加噪样本<br/>计算分数误差场"] --> B["加权 Helmholtz-Hodge 分解<br/>分离梯度分量与螺线管分量"]
    B -->|滤除无散螺线管场| C["可观测梯度 KL 散度上界<br/>基于边缘 Fokker-Planck 动力学"]
    C --> D["对偶 Sobolev 变分估计器<br/>结合 DSM 残差优化标量判别器"]
    D --> E["输出可观测梯度误差能量<br/>诊断生成分布采样质量"]
```

### 关键设计

**1. 加权 Helmholtz-Hodge 分解：分离驱动边缘演化的梯度分量与隐形的螺线管分量**

在反向扩散时间 $s \in [t_0, T]$ 上，记分数估计误差为 $\mathbf{e}_s(\mathbf{x}) = \mathbf{s}_\theta(\mathbf{x}, s) - \nabla_{\mathbf{x}} \log p_s^\star(\mathbf{x})$。真实边缘密度 $p_s^\star$ 与模型生成边缘密度 $\hat{p}_s$ 的反向 Fokker-Planck 方程表明，$\mathbf{e}_s$ 仅通过加权散度项 $\nabla \cdot (p_s^\star \mathbf{e}_s)$ 影响边缘密度的演化。为了刻画这种不变性，本文在加权 Hilbert 空间 $L^2(p_s^\star; \mathbb{R}^d)$ 中引入正交分解：定义光滑紧支测试函数梯度张成的闭子空间为梯度子空间 $\mathcal{G}_s := \mathrm{cl}(\{\nabla \varphi : \varphi \in C_c^\infty(\mathbb{R}^d)\})$，其正交补空间 $\mathcal{G}_s^\perp$ 由分布分部积分公式恰好对应所有满足 $\nabla \cdot (p_s^\star \mathbf{w}_s) = 0$ 的加权无散向量场（即螺线管场）。由此，任意分数误差场可唯一正交分解为：

$$\mathbf{e}_s = \Pi_{\mathcal{G}_s}\mathbf{e}_s + \Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s \in \mathcal{G}_s \oplus \mathcal{G}_s^\perp$$

其中可观测梯度分量 $\mathbf{e}_{\mathrm{obs},s} := \Pi_{\mathcal{G}_s}\mathbf{e}_s$ 负责跨空间搬运概率质量并直接改变边缘密度；而不可观测螺线管分量 $\mathbf{e}_{\mathrm{inv},s} := \Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s$ 仅在等概率密度面上产生类似旋转的局部质量保持运动，使得 $\nabla \cdot (p_s^\star \mathbf{e}_s) = \nabla \cdot (p_s^\star \Pi_{\mathcal{G}_s}\mathbf{e}_s)$。这一分解直接导出了可观测分数误差原理（Theorem 3.1）：若误差为纯螺线管场（$\Pi_{\mathcal{G}_s}\mathbf{e}_s \equiv 0$ 但 $\Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s \not\equiv 0$），则无论总 $L^2$ 误差积分有多大，模型生成边缘分布都与真实分布完全一致（$\hat{p}_s = p_s^\star$）；反之，不存在任何严格递增且在零点为零的函数能够仅用完整 $L^2$ 误差统一地为任何合法分布散度提供下界。

**2. 可观测梯度 KL 散度上界：消除路径空间 Girsanov 分析中的螺线管松弛间隙**

既然螺线管误差对边缘分布完全隐形，经典的完整 $L^2$ 散度界在处理非保守神经网络时必然存在结构性松弛。本文直接从反向边缘演化的相对熵（KL 散度）时间导数出发，利用 Lemma A.1 给出的相对熵耗散恒等式：反向时间下 $\mathrm{KL}(p_s^\star \| \hat{p}_s)$ 的变化率由相对 Fisher 信息耗散项与误差内积项 $\int (\mathbf{e}_s \cdot \nabla \log r_s) p_s^\star \mathrm{d}\mathbf{x}$（其中 $r_s = p_s^\star / \hat{p}_s$）共同决定。由于对数密度比梯度 $\nabla \log r_s$ 天然属于梯度子空间 $\mathcal{G}_s$，它与正交补空间中的螺线管分量 $\Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s$ 的加权内积恒为零。结合 Cauchy-Schwarz 不等式与 Young 不等式抵消相对 Fisher 信息项并沿反向时间积分，即可得到严格更紧的端点 KL 散度上界（Theorem 3.2）：

$$\mathrm{KL}(p_{t_0}^\star \,\|\, \hat{p}_{t_0}) \leq \frac{1}{2}\int_{t_0}^{T}\sigma_{s}^{2}\,\|\Pi_{\mathcal{G}_{s}}\mathbf{e}_{s}\|_{L^{2}(p^{\star}_{s})}^{2}\,\mathrm{d}s$$

此外，本文在 Appendix B 中搭起了边缘 Fokker-Planck 视角与传统路径空间 Girsanov 视角的桥梁：通过构造一个仅保留可观测漂移误差 $\sigma_s^2 \Pi_{\mathcal{G}_s}\mathbf{e}_s$ 的边缘等价代表过程（其全部时间步边缘分布与真实反向过程完全相同），再在该代表过程与学习过程之间应用 Girsanov 定理与数据处理不等式，可完全重现上述紧凑上界。这从本质上证明了传统 Girsanov 界的松弛正是直接在路径空间而非边缘等价代表上度量差异所付出的代价。此外，在最优传输视角下（Appendix C），$\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_{L^2(p_s^\star)}^2$ 恰好等于误差场在 Otto 流形切空间中诱导的无穷小质量移动的最小动能（Wasserstein-2 切范数平方）。

**3. 对偶 Sobolev 变分估计器：利用 $H^{-1}$ 对偶与 DSM 残差实现免采样可观测误差计算**

要在高维图像空间中直接计算正交投影 $\Pi_{\mathcal{G}_s}\mathbf{e}_s$，传统方法需要求解高维加权椭圆型 Poisson 方程 $\nabla \cdot (p_s^\star \mathbf{v}_s) = \nabla \cdot (p_s^\star \mathbf{e}_s)$，计算上完全不可行。为此，本文将梯度投影能量转化为最小能量可容许场问题（Proposition 4.1），指出 $\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_{L^2(p_s^\star)}^2$ 恒等于加权散度 $\nabla \cdot (p_s^\star \mathbf{e}_s)$ 的对偶 Sobolev 范数平方 $\|\nabla \cdot (p_s^\star \mathbf{e}_s)\|_{H^{-1}(p_s^\star)}^2$。借助 $H^{-1}(p_s^\star)$ 范数的 Legendre-Fenchel 对偶变分表征与分部积分，该投影范数可改写为在光滑标量测试函数 $\varphi$ 上的无约束极大化问题 $\sup_\varphi \{2\mathbb{E}_{p_s^\star}[\nabla\varphi \cdot \mathbf{e}_s] - \mathbb{E}_{p_s^\star}[\|\nabla\varphi\|_2^2]\}$。为了消去未知的真实分数 $\nabla \log p_s^\star$，本文进一步结合方差保持（VP）扩散的去噪分数匹配条件期望恒等式，用可计算的瞬时去噪残差 $\mathbf{r}_\theta(\mathbf{X}_s, s) = \mathbf{s}_\theta(\mathbf{X}_s, s) + (\mathbf{X}_s - \alpha(s)\mathbf{X}_0)/\sigma(s)^2$ 无偏替换 $\mathbf{e}_s$，从而通过训练一个标量判别器（critic）势网络 $\varphi_\psi(\mathbf{x}, s)$ 来极大化如下经验目标：

$$\widehat{\mathcal{J}}(\psi) := \mathbb{E}_{s\sim\nu}\,\mathbb{E}_{\mathbf{X}_{0},\boldsymbol{\varepsilon}}\Big[2\,\nabla_{\mathbf{x}}\varphi_{\psi}(\mathbf{X}_{s},s)\cdot\mathbf{r}_{\theta}(\mathbf{X}_{s},s)-\|\nabla_{\mathbf{x}}\varphi_{\psi}(\mathbf{X}_{s},s)\|_{2}^{2}\Big]$$

其中 $\mathbf{X}_s = \alpha(s)\mathbf{X}_0 + \sigma(s)\boldsymbol{\varepsilon}$。在人口水平与判别器收敛时，最优目标值 $\widehat{\mathcal{L}}_{\mathrm{obs}} = \sup_\psi \widehat{\mathcal{J}}(\psi)$ 即可准确还原可观测梯度误差能量，而不可观测螺线管分量能量则由正交勾股定理通过 $\max(\|\mathbf{e}_s\|^2 - \|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|^2, 0)$ 直接获得。该估计器仅需前向加噪样本，完全无需耗时的反向 SDE 采样或外部特征提取器。

### 损失函数 / 训练策略
本文提出的 $\widehat{\mathcal{L}}_{\mathrm{obs}}$ 作为事后（post-hoc）或训练期周期性挂载的**诊断器（diagnostic）**运行，与主分数网络 $\mathbf{s}_\theta$ 的 DSM 训练完全解耦。在诊断阶段，主分数网络参数 $\theta$ 全程冻结，标量判别器网络 $\varphi_\psi$ 采用与主 U-Net 对称但通道宽度缩减的编码器-解码器架构（标量输出），利用自动微分计算空间梯度 $\nabla_{\mathbf{x}}\varphi_\psi(\mathbf{X}_s, s)$，并通过 Adam 优化器对 $\widehat{\mathcal{J}}(\psi)$ 执行梯度上升（Fashion-MNIST 每次评估迭代 1,500 步、学习率 $10^{-3}$ 余弦退火至 $10^{-5}$；CIFAR-10 每次评估迭代 4,000 步并取 3 次独立重启动均值）。最后在独立验证批上计算 $\widehat{\mathcal{J}}_{\mathrm{val}}(\psi)$ 作为可观测误差的无偏估计，单次评估在单张 GPU 上仅耗时数分钟（总体增加约 5%–10% 训练开销）。

## 实验关键数据

### 主实验
本文在 Fashion-MNIST 与 CIFAR-10 数据集上跨多种 U-Net 模型容量（通过基础通道乘子 $c$ 与残差深度控制）训练标准 VP-SDE 扩散模型，并在训练轨迹的 20 个检查点（5 个随机种子）上对比了完整分数误差 $\mathcal{E}_{\mathrm{full}} = \mathbb{E}[\|\mathbf{e}_s\|_2^2]$ 与本文估计的可观测梯度分量 $\mathcal{E}_{\mathrm{grad}} = \mathbb{E}[\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_2^2]$ 与生成图像采样质量（FID）之间的 Spearman 秩相关系数 $\rho$。

**表 1：Fashion-MNIST 与 CIFAR-10 上不同模型容量下误差分量与 FID 的 Spearman 秩相关性对比（Mean ± Std，5 seeds）**

| 数据集 | 模型容量配置 | 参数量 | $\rho(\mathrm{FID}, \mathcal{E}_{\mathrm{full}})$ (传统完整 $L^2$) | $\rho(\mathrm{FID}, \mathcal{E}_{\mathrm{grad}})$ (本文梯度分量) | 相关性提升 |
|--------|--------------|--------|----------------------------------------------------|---------------------------------------------------|------------|
| Fashion-MNIST | Tiny ($c=32, n_{\mathrm{res}}=1$) | 0.7M | $0.76 \pm 0.11$ | **$0.97 \pm 0.03$** | $+0.21$ |
| Fashion-MNIST | Small ($c=48, n_{\mathrm{res}}=2$) | 2.0M | $0.89 \pm 0.01$ | **$0.96 \pm 0.01$** | $+0.07$ |
| Fashion-MNIST | Full ($c=64, n_{\mathrm{res}}=2$) | 3.6M | $0.94 \pm 0.03$ | **$0.97 \pm 0.01$** | $+0.03$ |
| CIFAR-10 | $\mathrm{ch}=32$ | 2.0M | $0.77 \pm 0.13$ | **$0.95 \pm 0.04$** | $+0.18$ |
| CIFAR-10 | $\mathrm{ch}=64$ | 6.0M | $0.79 \pm 0.06$ | **$0.96 \pm 0.01$** | $+0.17$ |
| CIFAR-10 | $\mathrm{ch}=96$ | 12.6M | $0.85 \pm 0.03$ | **$0.98 \pm 0.02$** | $+0.13$ |
| CIFAR-10 | $\mathrm{ch}=128$ | 21.5M | $0.78 \pm 0.03$ | **$0.98 \pm 0.01$** | $+0.20$ |

### 消融实验
本文从三个维度开展了机制验证与消融分析：（1）合成二维分布上构造相同 $L^2$ 能量但几何属性不同的误差场验证 Theorem 3.1；（2）追踪训练过程中梯度分量、螺线管分量以及对应 KL 上界的动态演化曲线（Figure 3–5）；（3）对偶判别器（critic）容量与优化步数次优性控制消融（Appendix D.1 & D.3）。

**表 2：误差几何结构、训练动态演化与判别器容量控制消融汇总**

| 实验维度 / 配置 | 对比项 / 观测指标 | 实验结果与定量表现 | 核心结论与说明 |
|-----------------|-------------------|--------------------|----------------|
| 合成场等能量扰动 (Fig. 1) | 纯螺线管误差 ($\|\mathbf{e}\|_{L^2}^2 \approx 51, \Pi_{\mathcal{G}}\mathbf{e}=0$) | 生成分布与无误差真值完全重合，全部模式精确命中 | 验证螺线管分量对边缘动力学结构性隐形 |
| 合成场等能量扰动 (Fig. 1) | 纯梯度型误差 ($\|\mathbf{e}\|_{L^2}^2 \approx 51, \Pi_{\mathcal{G}^\perp}\mathbf{e}=0$) | 生成分布严重偏移，明显丢失多个目标分布模式 | 相同 $L^2$ 能量下仅梯度误差破坏采样质量 |
| CIFAR-10 训练动态 (Fig. 3) | 可观测梯度分量 vs 螺线管分量 | 梯度分量下降约 **2 个数量级**；螺线管分量早期上升后长期持平并主导残差 | DSM 训练仅有效压低梯度误差，无法消除无散残差 |
| Fashion-MNIST 训练动态 (Fig. 4–5) | 传统 Girsanov 界 vs 本文 Theorem 3.2 界 | Girsanov 界卡在螺线管误差平台；本文上界随训练持续下降 **>3 个数量级** | 传统界因惩罚隐形误差产生巨大的不可观测间隙 |
| 判别器次优性控制 (Fashion-MNIST) | 3× 步数 (4,500步) + 2× 宽度 ($c=48$) | 梯度误差曲线完全落在标准配置（1,500步, $c=24$）四分位距带内 | 证明螺线管误差平台是分数网络固有属性而非判别器欠拟合 |
| 判别器次优性控制 (CIFAR-10) | 3× 步数 (12,000步) + 2× 宽度 ($c=192$) | 梯度误差曲线与标准配置（4,000步, $c=96$）高度一致，平台在对数尺度下不变 | 验证对偶变分估计器在常规预算下已充分收敛 |

### 关键发现
- **DSM 训练中存在显著的“不可观测间隙（Inobservability Gap）”**：在 CIFAR-10 和 Fashion-MNIST 的全部模型容量下，标准 DSM 训练会将可观测梯度误差降低 2 到 3 个数量级以上，但不可观测的螺线管误差在训练初期小幅上升后便进入平坦高原，最终占据了残余总 $L^2$ 误差的绝大部分。这导致传统 Girsanov 上界迅速饱和失效，而本文的梯度投影界能持续反映生成质量的真实改善。
- **小容量与大模型下梯度诊断器的优势尤为突出**：在 Fashion-MNIST 的全部 9 个（容量, 种子）组合中，$\mathcal{E}_{\mathrm{grad}}$ 与 FID 的 Spearman 相关性稳定在 $[0.93, 0.99]$ 区间，而完整误差 $\mathcal{E}_{\mathrm{full}}$ 最低跌至 $0.65$；在 CIFAR-10 上，即便对于 $21.5\mathrm{M}$ 参数的大模型（$\mathrm{ch}=128$），完整误差相关性也回落至 $0.78$，而梯度分量相关性依然高达 $0.98$。
- **厘清了“分数网络是否需要保守场约束”的长期争议**：无约束网络确实会产生大量非保守（螺线管）残差，但由于该分量在反向 Fokker-Planck 方程中被完全滤除，强行通过架构约束或 Jacobian 对称化正则项去惩罚螺线管分量，并不会直接改善边缘生成分布——真正决定生成质量的是模型容量是否被有效用于降低梯度分量。

## 亮点与洞察
- **一针见血的几何洞见（路径空间 vs 边缘空间）**：本文最令人拍案叫绝的“啊哈”时刻在于指出：Girsanov 定理度量的是整条随机轨迹在路径空间上的分布偏离（旋转扰动会改变粒子轨迹从而增大路径 KL 散度），但生成模型只关心最终时刻的边缘分布（粒子在同一等密度面内打转并不改变宏观密度）。用加权 Helmholtz-Hodge 分解捅破这层窗户纸后，不可能定理与紧凑上界都变得水到渠成。
- **巧妙绕开高维 PDE 求解的对偶变分技巧**：直接算向量场向梯度子空间的正交投影需要解高维椭圆型 Poisson 方程，在图像维度下根本无法计算；作者敏锐地利用最小能量可容许场与 $H^{-1}(p_s^\star)$ 负 Sobolev 范数的等价性，通过 Legendre-Fenchel 对偶将其转化为标量势函数的无约束极大化，再嫁接 DSM 条件分数恒等式，做到了“既不用算真实分数、也不用跑反向采样、更不用解高维网格 PDE”。
- **可迁移性与复用价值**：这种“先通过控制方程（如连续性方程或 Fokker-Planck 方程）识别算子零空间中的隐形误差，再用 $H^{-1}$ 对偶判别器度量有效切空间分量”的范式，可直接迁移至流匹配（Flow Matching）、随机插值（Stochastic Interpolants）以及薛定谔桥（Schrödinger Bridge）等一切基于速度场或漂移场回归的连续时间生成模型质量诊断中。

## 局限与展望
- **路径积分梯度误差与端点累积效应尚未完全解耦**：本文的 Theorem 3.2 虽然剔除了每个时间步上的瞬时螺线管分量，但仍是对路径上瞬时梯度误差能量的积分（$\int_{t_0}^T \sigma_s^2 \|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|^2 \mathrm{d}s$）。实际上，反向 SDE 中的布朗扩散项具有平滑效应，某些在时间 $s$ 注入的梯度误差可能在到达端点 $t_0$ 前就已被耗散，而另一些则可能被放大；如何精确刻画“端点可观测（endpoint-observable）”的梯度分量仍是开放问题。
- **对偶估计器在有限容量下属于下界估计**：由于 $\widehat{\mathcal{L}}_{\mathrm{obs}}$ 是通过对判别器参数 $\psi$ 求上确界得到的，当判别器表达能力或优化步数不足时，得到的是真实梯度分量能量的下界（而非严格保证的上界），且每次评估需要额外训练一个轻量级 U-Net 判别器（数千步迭代），在超大模型在线监控中仍有一定计算开销。
- **从纯诊断器迈向训练目标的 Min-Max 优化挑战**：目前该方法仅在冻结分数网络时作为评估诊断工具使用；若直接将梯度分量估计器作为训练损失来引导分数网络学习，则会引入类似 GAN 的极小极大（min-max）博弈动态，判别器的估计偏差可能会污染分数网络的训练信号，未来需结合双时间尺度优化或谱归一化等技术加以稳定。

## 相关工作与启发
- **vs 经典路径空间 Girsanov 收敛性分析（Chen et al., ICLR 2023; Benton et al., ICLR 2024）**: 经典工作直接在原始学习逆过程与真实逆过程之间应用 Girsanov 定理，导致 KL 上界受完整 $L^2$ 分数误差控制；本文通过引入边缘等价代表过程滤除螺线管漂移，证明在存在非零螺线管误差时本文上界严格更紧，并从反方向证明了完整 $L^2$ 误差不可能给出任何分布散度的下界。
- **vs 分数场的 Helmholtz 分解与规范自由度研究（Horvat & Pfister, ICLR 2024; Vuong et al., TMLR 2025）**: 这些前置工作将正交分解应用于“真实分数场本身”以讨论精确采样下的规范自由度与保守性需求；本文则首次将加权 Helmholtz-Hodge 分解应用于“近似训练状态下的分数估计误差场 $\mathbf{e}_s$”，不仅定量给出了近似误差对采样质量的 KL 散度上界，还开发了可实际运行的 $H^{-1}$ 对偶神经估计器。
- **vs 保守分数网络与 Jacobian 对称化正则（Salimans & Ho, 2021; Chao et al., ICML 2023）**: 既往工作围绕是否应强迫分数网络输出保守梯度场（如能量模型参数化或施加反对称 Jacobian 惩罚）得出过相互矛盾的实验结论；本文从几何上给出了统一解释——螺线管误差本身对边缘 Fokker-Planck 演化隐形，因此单纯消除螺线管分量并不会直接提升边缘分布质量，除非该约束间接地改变了梯度分量的学习动态。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将加权 Helmholtz-Hodge 分解与 $H^{-1}$ 对偶变分引入扩散分数误差分析，深刻揭示了路径空间与边缘空间的几何鸿沟，理论视角极具原创性。
- 实验充分度: ⭐⭐⭐⭐ 在合成分布、Fashion-MNIST 与 CIFAR-10 多容量配置上完整验证了误差分解动态与 FID 秩相关性，并包含严谨的判别器次优性控制消融，若能扩展至更高分辨率数据集则更完美。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严密清晰，从直观物理图景（Figure 1）到 Fokker-Planck 方程、Girsanov 桥接及最优传输 Otto 流形解释层层递进，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 动摇了以完整 $L^2$ 分数误差作为扩散模型内在质量度量的传统教条，所提出的免采样对偶诊断器与理论框架对生成模型理论与评估具有长远启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[CVPR 2026\] Visual Diffusion Models are Geometric Solvers](../../CVPR2026/image_generation/visual_diffusion_models_are_geometric_solvers.md)
- [\[ICML 2026\] Alignment-Guided Score Matching for Text-to-Image Alignment in Diffusion Models](../../ICML2026/image_generation/alignment-guided_score_matching_for_text-to-image_alignment_in_diffusion_models.md)
- [\[ICML 2025\] Tree-Sliced Wasserstein Distance: A Geometric Perspective](../../ICML2025/image_generation/tree-sliced_wasserstein_distance_a_geometric_perspective.md)
- [\[ICLR 2026\] Condition Errors Refinement in Autoregressive Image Generation with Diffusion Loss](../../ICLR2026/image_generation/condition_errors_refinement_in_autoregressive_image_generation_with_diffusion_lo.md)

</div>

<!-- RELATED:END -->
