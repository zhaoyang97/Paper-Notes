---
title: >-
  [论文解读] Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification
description: >-
  [ICLR 2027][计算生物][基于模拟的推断] 本文提出了一套统一的扩散式基于模拟的推断（SBI）框架，通过观测数量自适应的连续时间组合采样（F-NPSE-SDE）、采样时分层块更新（HBDS）以及路径正则化似然微调与 Girsanov 路径散度定位，在单一预训练条件扩散模型上同时实现多观测组合、分层潜变量推断与模拟器失配校正，并成功应用于包含 940 条跨细胞系观测的 BMP 信号通路模型。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "基于模拟的推断"
  - "扩散模型"
  - "组合采样"
  - "分层贝叶斯推断"
  - "模拟器失配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification

**会议**: ICLR 2027  
**arXiv**: [2609.36950](https://arxiv.org/abs/2609.36950)  
**OpenReview**: [https://openreview.net/forum?id=MU3zPRfKjc](https://openreview.net/forum?id=MU3zPRfKjc)  
**领域**: 计算生物  
**关键词**: 基于模拟的推断, 扩散模型, 组合采样, 分层贝叶斯推断, 模拟器失配  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/](https://papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/)  

## 一句话总结
本文提出了一套统一的扩散式基于模拟的推断（SBI）框架，通过观测数量自适应的连续时间组合采样（F-NPSE-SDE）、采样时分层块更新（HBDS）以及路径正则化似然微调与 Girsanov 路径散度定位，在单一预训练条件扩散模型上同时实现多观测组合、分层潜变量推断与模拟器失配校正，并成功应用于包含 940 条跨细胞系观测的 BMP 信号通路模型。

## 研究背景与动机
机理模拟器将物理或生物学先验编码为可解释的潜参数模型，而基于模拟的推断（Simulation-Based Inference, SBI）能够在似然函数不可解析计算时实现摊销贝叶斯推断。然而，真实科学实验中的推断远非“单条观测 + 完美模拟器”的理想设定：数据通常包含大量异质实验条件 $\xi$ 下的观测，模型中既有跨组共享的全局参数、又有组内特有的局部潜状态（如不同细胞系的受体表达量），而且机理模拟器与真实数据生成过程之间往往存在系统性失配（misspecification）。现有 SBI 工作虽然分别推进了多观测组合采样（如 F-NPSE 以及基于雅可比或协方差修正的 JAC / GAUSS）、分层摊销推断和模拟器失配校正，但它们通常作为彼此割裂的模块设计：要么需要为特定观测数或分层结构重新训练估计器，要么在多观测组合时引入昂贵的分数雅可比或辅助协方差计算，难以扩展到高维科学模型。

这种割裂在真实大规模系统生物学任务中暴露出核心矛盾：一方面，我们希望预训练好的联合条件扩散模型（如 Simformer）能够像通用推断引擎一样，在不重新训练的前提下灵活应对任意观测子集和采样时才指定的分层结构；另一方面，当模拟器存在失配时，仅在似然端针对真实观测进行微调，必须能把学到的校正无损迁移到后验查询中，同时还要能诊断微调究竟是在修复失配区域还是在破坏原本准确的区域。传统的纯似然或纯后验微调难以在保持原始机理参数化可解释性的同时兼顾上述三项需求。

本文的切入点是将掩码条件联合扩散模型（Simformer）视为可复用的统一推断引擎，在采样机制与表示迁移两层同时打通这三大问题。**核心 idea：推导随观测数 $n$ 自适应收缩的连续时间扩散系数实现无雅可比组合采样（F-NPSE-SDE），在其上构建仅在采样期指定分层结构的块级交替更新（HBDS），并通过共享 Token-aware FiLM 嵌入与路径空间 KL 正则化的隐式扩散微调，把似然端失配校正迁移至后验推断并用 Girsanov 路径散度定位失配区域。**

## 方法详解

### 整体框架
整个框架建立在单一预训练的掩码条件联合扩散模型（Simformer）之上，该模型以实验设计 $\xi$、共享机理参数 $\theta$、组特有潜状态 $R^k$ 与观测响应 $y$ 作为条件/潜变量 Token，可在同一网络内同时提供后验分数与代理似然分数。针对真实观测数据，流程分为两条协同主线：一是面向失配校正的「路径正则化似然微调与迁移」阶段，在固定参考参数下通过反向 SDE 采样求导微调代理似然，并借由共享 FiLM 嵌入把校正传递到后验表示，同时用 Girsanov 路径散度诊断设计空间上的失配与过拟合；二是在推断阶段，直接复用微调后的单一扩散模型，通过「观测数自适应组合采样（F-NPSE-SDE）」聚合任意数量的观测，并在存在分组结构时运行「分层块级扩散采样（HBDS）」交替更新局部与全局潜变量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练联合扩散模型<br/>Simformer p(y,θ,R|ξ)"] --> B["路径正则化似然微调与<br/>Token-aware FiLM 迁移"]
    B --> C["Girsanov 路径散度<br/>失配定位诊断"]
    B --> D["观测数自适应组合采样<br/>F-NPSE-SDE"]
    D --> E["分层块级扩散采样<br/>HBDS 交替更新 R^k 与 θ"]
    E --> F["全局参数 θ 与各组<br/>局部潜状态 R^(1:K) 后验"]
```

### 关键设计

**1. 路径正则化似然微调与 Token-aware FiLM 迁移：在不坍缩后验的前提下将似然失配校正迁移到后验推断**

预训练代理似然 $p_{\phi_0}(y \mid \theta, \xi)$ 继承了机理模拟器与真实数据之间的系统性偏差（可视为模拟器输出空间到观测空间的未知映射 $T$）。由于真实机理参数未知，作者在微调阶段将代理似然固定在模拟器对齐的参考参数 $\theta^{\mathrm{ref}}$（例如 BMP 应用中的最小二乘拟合 $\theta^{\mathrm{LSR}}$）上，按实验设计 $\xi$ 采样生成响应 $y \sim p_\phi(y \mid \theta^{\mathrm{ref}}, \xi)$，并以观测负均方误差作为奖励、叠加与预训练反向 SDE 路径测度之间的路径空间 KL 惩罚作为目标函数，采用隐式扩散（Implicit Diffusion）的检查点离散伴随反传直接穿透采样轨迹优化网络参数。

为了确保仅在似然查询上进行的微调能够自动惠及后验查询，作者改进了原版 Simformer 对潜变量 Token 条件输入置零的做法，在 Transformer 之前引入了 Token-aware FiLM（Feature-wise Linear Modulation）。具体而言，每个 Token 的身份嵌入与“潜变量/已条件化”状态嵌入共同线性映射出有界的缩放系数 $\gamma_i = 1 + \varepsilon \tanh(\tilde{\gamma}_i)$ 与偏移系数 $\beta_i = \varepsilon \tanh(\tilde{\beta}_i)$，用来调制值-身份联合表示 $[e_i^{\mathrm{val}}, e_i^{\mathrm{id}}]$，再拼接状态嵌入送入 Transformer。参数 $\varepsilon$ 限制了潜变量表示与条件表示之间的偏离幅度，使似然与后验查询共享耦合表示；即便微调锚定在单一参考点 $\theta^{\mathrm{ref}}$，后验边际分布也只是向参考点合理移动并保留充分的不确定性展宽，而不会坍缩成点估计。

**2. Girsanov 路径散度失配定位：在设计空间上区分有效失配校正与过度适应**

微调不仅改变扩散终点的响应分布，也改变整条反向 SDE 采样轨迹的概率测度。受数据处理不等式启发，路径空间 KL 散度是终点分布 KL 散度的上界，能捕捉仅看终点样本难以察觉的动力学偏移。在固定参考参数 $\theta$ 与实验设计 $\xi$ 下，利用 Girsanov 定理，微调后路径测度 $\mathbb{P}_\phi^{\theta,\xi}$ 相对预训练路径测度 $\mathbb{P}_{\phi_0}^{\theta,\xi}$ 的 KL 散度可写为分数差异的加权时间积分：

$$\mathcal{A}(\theta, \xi) = \mathrm{KL}\!\left(\mathbb{P}_{\phi}^{\theta,\xi}\,\middle\|\,\mathbb{P}_{\phi_0}^{\theta,\xi}\right) = \frac{1}{2}\,\mathbb{E}_{\mathbb{P}_{\phi}^{\theta,\xi}}\!\left[\int_{0}^{T} g(t)^2 \left\| s_{\phi}^{y}(Y_t, t; \theta, \xi) - s_{\phi_0}^{y}(Y_t, t; \theta, \xi) \right\|_2^2 \, dt\right]$$

将 $\mathcal{A}(\theta^{\mathrm{ref}}, \xi)$ 作为实验设计空间上的标量场，与各设计点的预测误差变化量联合解读，即可形成清晰的四象限诊断：高路径散度伴随预测误差下降对应“成功校正的模拟器失配”；高路径散度却未带来误差改善则提示“过度适应或遗忘”；低散度且误差持续偏高意味着“校正不足”；低散度且误差本就低说明原模拟器在该区域已足够准确。这一机制为后续采样期分数混合（如 autoguidance）或设计相关正则化提供了直接信号。

**3. 观测数自适应组合采样（F-NPSE-SDE）：用解析扩散系数免去昂贵的雅可比与协方差计算**

当需要将单一预训练模型扩展到 $n$ 条观测 $\mathcal{D}_n = \{(y_j, \xi_j)\}_{j=1}^n$ 时，条件独立性给出因子化后验 $p(\theta \mid \mathcal{D}_n) \propto p(\theta)^{1-n}\prod_{j=1}^n p(\theta \mid y_j, \xi_j)$。直接沿用单观测 VP-SDE 扩散系数会在 $n$ 较大时因组合后验高度集中、分数刚性极强而产生步长过冲；而已有改进方法 JAC 和 GAUSS 分别需要计算 $d \times d$ 分数雅可比或运行大量辅助 DDIM 采样估计协方差，在大规模分层场景下时间与显存迅速爆炸。

作者从离散 F-NPSE 反向转移方差随 $n$ 按 $\kappa_k^{(n)} = 1 + (n-1)(1-\alpha_k)$ 收缩的现象出发，构造连续时间高斯代理过程：保留标准 VP-SDE 的均值衰减与漂移项，但将累计噪声方差设为 $V_n(t) = (1 - \alpha(t)) / \kappa^{(n)}(t)$，其中 $\kappa^{(n)}(t) = 1 + (n-1)(1-\alpha(t))$。由方差演化方程 $\dot{V}_n(t) = 2 f(t) V_n(t) + g_n(t)^2$ 直接解出观测数自适应扩散系数：

$$g_n(t)^2 = \beta(t)\,\frac{1 + (n-1)(1-\alpha(t))^2}{\left[\kappa^{(n)}(t)\right]^2}, \qquad \beta(t) = -\frac{\dot{\alpha}(t)}{\alpha(t)}$$

该系数满足 $g_1(t)^2 = \beta(t)$，且当 $\alpha(t) \to 0$ 时 $g_n(t)^2 / \beta(t) \to 1/n$，在预测步与可选的 $L$ 步无调整朗之万校正步（ULA）中同步抑制高刚性组合分数的漂移与噪声幅度。由于仅依赖时间 $t$ 和观测数 $n$，F-NPSE-SDE 只需纯分数前向评估，工作状态显存保持 $\mathcal{O}(Pd)$，彻底规避了 JAC 的 $\mathcal{O}(Pnd^2)$ 雅可比存储与 GAUSS 的嵌套协方差估计开销。

**4. 分层块级扩散采样（HBDS）：仅在采样阶段引入分组层次结构**

朴素的“池化（pooled）”组合采样把所有实验观测强行绑定到同一个后验潜状态，无法处理跨组存在差异的场景（例如 BMP 数据中 4 种细胞系各有独立的 5 维受体状态 $R^k$，但共享 60 维生化反应参数 $\theta$）。以往分层 SBI 方法通常需要专门设计分层网络结构或按固定分组重新训练。

HBDS 直接复用同一张单观测联合扩散模型，在反向扩散的每个离散时间区间 $(t \to s)$ 内执行块级交替更新：先固定当前全局参数 $\theta_t$，对每个分组 $k=1,\dots,K$ 独立调用 F-NPSE-SDE 预测-校正更新（条件化于该组观测 $(y^k, \xi^k)$ 与组内观测数 $n_k$），得到各组更新后的局部状态 $R_s^k$；随后收集所有分组的 $(R_s^k, \xi^k, y^k)$，按总观测数 $n$ 执行全局参数 $\theta_s$ 的预测-校正更新。若配置了多轮块精炼（$M > 1$），则在区间内对 $(\theta_s, R_s^{1:K})$ 重新加噪回时间 $t$ 并重复上述块更新。由此无需重训分层估计器、也无需把全部数据拼进同一个 Transformer 上下文，就能输出全局一致的 $\theta$ 与各自独立的 $R^{1:K}$ 联合后验样本。

### 损失函数 / 训练策略
预训练阶段在 1,000 组先验参数采样与 940 个实验设计构成的约 94 万条模拟样本上训练 4 层（宽度倍率 4，嵌入维 32，3 注意力头）Simformer，共 100 个 epoch、batch size 为 2,048。训练同时使用边掩码（边缘分布、完整联合、专家因果图各占 $1/3$）与条件掩码（联合、后验、似然各 20%，随机 30% Token 条件化占 40%），避免模型在固定条件模式下过拟合或过度自信。

微调阶段最小化的路径正则化目标为：

$$\mathcal{L}_{\mathrm{FT}}(\phi) = \mathbb{E}_{\mathbb{P}_{\phi}^{\theta^{\mathrm{ref}},\xi}}\!\left[\|Y_0 - y^o\|_2^2 + \frac{\lambda}{2}\int_0^T g(t)^2 \left\|s_\phi^y(Y_t, t) - s_{\phi_0}^y(Y_t, t)\right\|_2^2 dt\right]$$

通过检查点离散伴随反传计算关于 $\phi$ 的梯度；BMP 实验中默认在 $\lambda = 5 \times 10^{-4}$ 下微调，并在推理期结合 qPCR 测得的受体相对表达量构建对数空间先验引导局部受体块采样。

## 实验关键数据

### 主实验
表 1 汇总了组合采样器在 10 维精确分数高斯基准（$\rho=0.8, n=100, T=400$）与多模态 SLCP 基准（$n=30$）上的对比；表 2 汇总了在包含 940 条跨 4 细胞系真实观测的 BMP 信号通路模型上，与外部校准基线 FMCPE-LSR 及预训练/微调 Simformer 的全数据预测误差对比（通过原机理模拟器评估 250 次后验采样的最优 RMSE 与中位欧氏距离）。

| 基准与方法 | max-sW ↓ (Gaussian) | sW ↓ (SLCP) | MMD ↓ (SLCP) | C2ST → 0.5 (SLCP) |
|---|---|---|---|---|
| GAUSS | $0.24 \pm 0.23$ | $0.45 \pm 0.18$ | $0.05 \pm 0.16$ | $0.97 \pm 0.04$ |
| JAC | $0.26 \pm 0.22$ | $0.53 \pm 0.19$ | $0.05 \pm 0.14$ | $0.95 \pm 0.05$ |
| Langevin | $0.52 \pm 0.50$ | $0.81 \pm 0.28$ | $0.13 \pm 0.22$ | $0.97 \pm 0.03$ |
| F-NPSE | $0.29 \pm 0.24$ | $0.83 \pm 0.29$ | $0.11 \pm 0.13$ | $0.98 \pm 0.03$ |
| **F-NPSE-SDE (L=1)** | $0.29 \pm 0.25$ | $0.74 \pm 0.31$ | $0.10 \pm 0.15$ | $0.98 \pm 0.03$ |
| **F-NPSE-SDE (L=5)** | $0.31 \pm 0.27$ | $0.73 \pm 0.28$ | $0.10 \pm 0.15$ | $0.98 \pm 0.03$ |

| BMP 全数据方法 (940 观测) | LSR 校准拟合数 | $\mathrm{RMSE}_{\min}$ ↓ | 中位距离 $d_{\mathrm{med}}$ ↓ | $\ell$-C2ST ↓ |
|---|---|---|---|---|
| FMCPE-LSR (235 观测) | 4,816 | $0.168 \pm 0.011$ | $136.460 \pm 77.855$ | $0.157 \pm 0.049$ |
| FMCPE-LSR (940 观测) | 4,816 | $\mathbf{0.175 \pm 0.005}$ | $31.051 \pm 8.460$ | $0.086 \pm 0.017$ |
| PT BMP Simformer (HBDS) | 0 | $0.252 \pm 0.003$ | $11.111 \pm 0.116$ | $0.157 \pm 0.010$ |
| **FT BMP Simformer (HBDS)** | 1 | $0.245 \pm 0.003$ | $\mathbf{10.376 \pm 0.058}$ | $0.189 \pm 0.019$ |

### 消融实验
下表展示了 BMP 任务（4 层 Simformer、250 次采样、100 扩散步、$\lambda = 5 \times 10^{-4}$）中采样方式（Pooled vs. HBDS）、微调（PT vs. FT）以及 Token-aware FiLM 模块（$\neg$FiLM 为单独预训练并微调的无 FiLM 架构）的消融结果，同时列出解析设计失配玩具模型上的定量评估：

| 配置（BMP 940 观测） | RMSE ↓ | 中位距离 ↓ | $\ell$-C2ST ($\theta$) ↓ | $\ell$-C2ST ($R$) ↓ | 说明 |
|---|---|---|---|---|---|
| PT Pooled | 0.58 | 1,594.55 | 0.22 | 0.06 | 预训练 + 池化采样，跨细胞系受体制约严重失配 |
| FT Pooled | 0.36 | 66.77 | 0.18 | 0.02 | 似然微调大幅改善预测，但仍受限于单一共享受体 |
| $\neg$FiLM Pooled | 12.30 | 4,538.82 | 0.13 | 0.03 | 去掉 FiLM 后似然微调无法有效迁移至后验 |
| PT HBDS | 0.78 | 194.01 | 0.05 | 0.04 | 分层采样显著降低中位距离与参数校准误差 |
| **FT HBDS (Full)** | **0.34** | **14.94** | **0.02** | 0.07 | 完整方法，RMSE 与中位距离均达最优 |
| $\neg$FiLM HBDS | 0.91 | 274.61 | 0.09 | 0.01 | 无 FiLM 即使配合 HBDS 仍显著劣于完整模型 |

在解析设计失配玩具模型（线性高斯模拟器缺失局部高斯凸起 $h(\xi)$）上，微调使后验 Wasserstein-2 距离从 0.09 降至 0.07（$1.35\times$ 提升）、后验均值误差从 0.08 降至 0.03（$2.88\times$ 提升），失配区域似然 RMSE 从 0.45 降至 0.30（$1.49\times$ 提升），但正确区域似然 RMSE 从 0.05 升至 0.26（$0.18\times$）；失配区平均路径散度 $\mathcal{A}(\theta^{\mathrm{LSR}}, \xi)$ 为正确区的 4.73 倍，与真实失配 $h(\xi)$ 的 Pearson 相关系数达 0.75。采样期用 autoguidance 按 $w=0.5$ 混合 PT 与 FT 分数后，全网格 MAE 可进一步降至 0.12（优于 PT 的 0.14 与 FT 的 0.15）。

### 关键发现
- **FiLM 迁移与 HBDS 分层缺一不可**：去掉 FiLM 后，Pooled 与 HBDS 的中位距离分别暴涨至 4,538.82 和 274.61，说明仅靠 Transformer 自身注意力不足以把似然微调稳定迁移到后验查询；而将 Pooled 换为 HBDS 后，FT 模型中位距离从 66.77 降至 14.94（约 4.5 倍改善）。
- **可扩展性优势决定高维科学任务可用性**：在 BMP 的 HBDS 采样（$n=940, d=65$）中，JAC 使采样耗时从约 1 小时暴增至 10 小时以上，GAUSS 在计算 940 个设计的协方差时直接 OOM，唯有纯分数评估的 F-NPSE-SDE 能顺畅完成。
- **正则化与朗之万步数呈现非平凡权衡**：BMP 超参扫描（表 5）显示，$\lambda=5\times 10^{-4}$ 在正正则项中取得最低中位距离（$L=5$ 时 14.94）；在固定 100 步离散化下，不加朗之万校正（$L=0$）反而对每个 $\lambda$ 都给出更低误差（$\lambda=5\times 10^{-4}$ 时 RMSE 0.28、中位距离 14.30），说明增加校正步数并非无条件有益。
- **典型预测拟合 vs. 最优单样本拟合的差异**：FMCPE-LSR 借助 4,816 组 LSR 伪校准拟合和子集专用网络（0.87M–1.28M 参数）取得了更低的最优单样本 RMSE（0.175），但 FT Simformer 仅用 1 组 LSR 参考和约 0.48M 共享参数就在中位距离上大幅领先（10.38 vs. 31.05），说明后验整体预测质量更稳健。

## 亮点与洞察
- **用解析高斯代理推导观测数自适应扩散系数**：F-NPSE-SDE 将离散组合转移的 $1/\kappa^{(n)}(t)$ 方差收缩平滑推广到连续时间 VP-SDE，在无需雅可比矩阵或辅助 DDIM 采样的前提下显著缓解了多观测刚性分数的过冲问题，是极其干净且易复用的采样期技巧。
- **以 Token-aware FiLM 打通联合扩散模型的似然-后验迁移**：通过有界 $\tanh$ 调制的 FiLM 层约束潜变量与条件 Token 表示的距离，既让观测空间的似然微调自动传递到参数空间的后验推断，又避免了后验坍缩到单一微调锚点 $\theta^{\mathrm{ref}}$，可直接迁移至其他多任务掩码扩散模型。
- **将 Girsanov 路径散度与预测误差联立作为失配诊断工具**：把路径空间 KL 不仅当成微调正则项，还转译为实验设计空间 $\xi$ 上的热力图并与误差变化量做四象限对照，直观揭示了“哪里真正在修失配、哪里在过拟合遗忘”，并自然引出采样期 PT–FT 分数混合（autoguidance）这一零重训折中方案。

## 局限与展望
- **依赖固定参考参数与全局标量正则化**：微调阶段固定在单一参考点 $\theta^{\mathrm{ref}}$（如 $\theta^{\mathrm{LSR}}$）并使用全局统一的 $\lambda$，在解析玩具和 BMP 的部分 NMuMG 竞争条件下都会出现“修好失配区、损伤原本准确区”的跷跷板效应；作者指出未来可结合设计相关惩罚 $\lambda(\xi)$、自适应课程学习以及基于 Fisher–Rao 几何交替更新 $\theta^{\mathrm{ref}}$ 来缓解。
- **中间时间后验与块更新仍为近似**：F-NPSE-SDE 的高斯代理与 HBDS 的条件块更新都只是对不可得中间时间联合后验的近似，在强多模态基准（如 SLCP）上精度仍略逊于显式协方差方法 JAC / GAUSS；结合流图（flow maps）或更精确的中间目标有望进一步提升精度与速度。
- **部分消融与评估的统计覆盖有限**：BMP 消融实验（表 4、表 5）及失配玩具局部诊断为单随机种子运行，且 BMP 预测指标仍需通过可能失配的原机理模拟器前向评估，无法完全脱离模拟器误差单独检验真实参数恢复精度。

## 相关工作与启发
- **vs F-NPSE (Geffner et al., 2023) 与 JAC / GAUSS (Linhart et al., 2026)**：F-NPSE 提出离散反向组合分数采样，JAC 与 GAUSS 通过分数雅可比或 DDIM 协方差估计提升多观测精度但计算与显存开销随 $n, d$ 剧增；本文的 F-NPSE-SDE 以解析 $g_n(t)$ 扩展到连续 SDE，在 SLCP 上优于 F-NPSE 和 Langevin，虽在低维基准略逊于 JAC/GAUSS，但凭借 $\mathcal{O}(Pd)$ 状态显存成为大规模分层模型中唯一可实际运行的方案。
- **vs Simformer (Gloeckler et al., 2024)**：Simformer 奠定了掩码条件联合扩散 SBI 的架构基础，但未解决大规模多观测组合、采样期动态分层与模拟器失配微调；本文在其上加入 Token-aware FiLM、F-NPSE-SDE、HBDS 与路径正则化微调，将其升级为可适应真实实验失配的通用推断引擎。
- **vs FMCPE (Ruhlmann et al., 2026)**：FMCPE 在预训练 NPE 上用流匹配基于大量校准对修正后验，需要为每个观测子集单独训练后验估计器且不适配似然；本文仅需单个参考参数微调联合模型，即可同时支持灵活子集组合、分层采样与似然失配诊断，在 BMP 上获得更低的中位预测距离（10.38 vs. 31.05）。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将组合扩散采样、采样期分层块更新、FiLM 似然-后验迁移与 Girsanov 失配定位有机统一于单一扩散 SBI 框架，设计环环相扣。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖精确高斯、SLCP、分层玩具、解析失配玩具及 940 观测高维 BMP 系统生物学模型，唯部分消融为单随机种子。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导（方差演化、Girsanov 路径散度、SOC 视角）与实验诊断清晰克制，坦诚呈现微调在正确区域的退化权衡。
- 价值: ⭐⭐⭐⭐⭐ 为高维、多组、存在失配的真实科学模拟器提供了一条切实可落地的扩散 SBI 工程与理论路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity](few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity.md)
- [\[NeurIPS 2025\] KLASS: KL-Guided Fast Inference in Masked Diffusion Models](../../NeurIPS2025/computational_biology/klass_kl-guided_fast_inference_in_masked_diffusion_models.md)
- [\[NeurIPS 2025\] Remasking Discrete Diffusion Models with Inference-Time Scaling](../../NeurIPS2025/computational_biology/remasking_discrete_diffusion_models_with_inference-time_scaling.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[ICLR 2026\] Scalable Spatio-Temporal SE(3) Diffusion for Long-Horizon Protein Dynamics](../../ICLR2026/computational_biology/scalable_spatio-temporal_se3_diffusion_for_long-horizon_protein_dynamics.md)

</div>

<!-- RELATED:END -->
