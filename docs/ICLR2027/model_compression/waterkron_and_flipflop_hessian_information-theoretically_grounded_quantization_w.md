---
title: >-
  [论文解读] WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians
description: >-
  [ICLR 2027][模型压缩][后训练量化] 本文将信息论注水精度分配推广至双侧 GPTQ（提出 WaterKron），通过刻画全 Hessian 几何下的高码率失真推导出 Kronecker-Hessian 失配因子 $\Phi$，并据此提出基于高斯协方差拟合的 FlipFlop Hessian 近似，在 2-bit LLM 后训练量化上持续优于输入侧、边缘及 Frobenius 近似方案。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "后训练量化"
  - "Kronecker 因子化 Hessian"
  - "注水速率分配"
  - "FlipFlop Hessian"
  - "率失真理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians

**会议**: ICLR 2027  
**arXiv**: [2609.14706](https://arxiv.org/abs/2609.14706)  
**OpenReview**: [https://openreview.net/forum?id=khyAiOYkPl](https://openreview.net/forum?id=khyAiOYkPl)  
**领域**: 模型压缩  
**关键词**: 后训练量化, Kronecker 因子化 Hessian, 注水速率分配, FlipFlop Hessian, 率失真理论  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/](https://papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/)  

## 一句话总结
本文将信息论注水精度分配推广至双侧 GPTQ（提出 WaterKron），通过刻画全 Hessian 几何下的高码率失真推导出 Kronecker-Hessian 失配因子 $\Phi$，并据此提出基于高斯协方差拟合的 FlipFlop Hessian 近似，在 2-bit LLM 后训练量化上持续优于输入侧、边缘及 Frobenius 近似方案。

## 研究背景与动机
在仅权重的后训练量化（PTQ）中，以 GPTQ 为代表的自适应舍入算法通过最小化输出重构误差 $\mathbb{E}\|Vx - Wx\|_2^2$ 来利用输入通道间的线性相关性。然而标准 GPTQ 对应的目标函数 Hessian 具有 $\mathbb{E}[xx^T] \otimes I_m$ 的形式，这意味着它仅利用了输入几何，而将所有输出通道视为独立且同权重的。近期两条独立的研究脉络分别推进了这一框架：一方面，双侧 GPTQ（如 BoA、YAQA、FastKron）将 Hessian 推广为一般 Kronecker 积 $A \otimes B$，从而同时纳入输出端曲率；另一方面，WaterSIC 等工作从信息论率失真视角出发，将标量整数网格与熵编码结合，并证明按逆 Cholesky 对角元分配列缩放因子（注水规则）即可在输入侧失真下逼近信息论下界至约 $0.255$ bit。

尽管两条路线各自有效，但结合后的核心问题仍悬而未决：在真实神经网络中，Kronecker 积 $A \otimes B$ 只是完整 Hessian $H \in \mathbb{R}^{mn \times mn}$（例如 Fisher 信息矩阵 $\mathbb{E}[xx^T \otimes gg^T]$）的近似，究竟应当按什么准则来选择 $A$ 和 $B$？现有方法要么假设输入与梯度独立（Marginal 近似），要么直接用幂迭代最小化 Frobenius 范数误差 $\|H - A \otimes B\|_F$（Frobenius 近似，如 YAQA 所用）。这些启发式选择缺乏率失真理论依据，且在 8B 等较大模型上，Frobenius 近似迭代越多反而性能越差，甚至不如只用输入侧信息的 WaterSIC。

本文从信息论率失真理论切入，先将高码率注水分配扩展到双侧几何，再直接计算其在真实全 Hessian $H$ 下的渐近失真，从而让「近似 Hessian 到底带来多少失真代价」变得可量化。**核心 idea：提出带行列注水缩放的双侧量化算法 WaterKron，导出衡量 Kronecker 近似代价的失配因子 $\Phi(H, A \otimes B)$，并通过最小化 $\Phi$ 自然导出等价于矩阵正态最大似然估计的 FlipFlop Hessian 交替迭代算法。**

## 方法详解

### 整体框架
给定待量化的线性层权重 $W \in \mathbb{R}^{m \times n}$ 以及在校准集上采集的输入 $x \in \mathbb{R}^n$ 与输出梯度 $g \in \mathbb{R}^m$，本文首先基于完整 Fisher 信息矩阵 $H = \mathbb{E}[xx^T \otimes gg^T]$ 的失配因子准则，通过交替迭代求解出最优的 Kronecker 因子 $A \in \mathbb{R}^{n \times n}$ 与 $B \in \mathbb{R}^{m \times m}$（FlipFlop Hessian）；随后对 $A$ 和 $B$ 分别做逆 Cholesky 分解，按 WaterKron 注水公式设定每列的输入缩放因子 $\alpha$ 与每行的输出缩放因子 $\beta$；最后将 $(W, A, B, \alpha, \beta)$ 送入双侧 GPTQ 逐元素执行自适应舍入得到无界整数矩阵 $Z$，配合熵编码存储，解码时通过 $V = \beta \alpha^T \odot Z$ 还原量化权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["权重 W + 校准样本 (x, g)"] --> B["FlipFlop Hessian 交替近似<br/>迭代求解最优因子 A, B"]
    B --> C["Kronecker-Hessian 失配因子 Φ<br/>指导最小化全 Hessian 失真"]
    C --> D["WaterKron 双侧注水精度分配<br/>逆 Cholesky 定标 α, β"]
    D --> E["双侧 GPTQ 舍入 + 熵编码<br/>输出 V = β αᵀ ⊙ Z"]
```

### 关键设计

**1. FlipFlop Hessian 交替近似：用矩阵正态最大似然迭代替代 Frobenius 近似**

真实线性层的完整 Fisher 信息矩阵 $H = \mathbb{E}[xx^T \otimes gg^T]$ 维度高达 $mn \times mn$，无法直接存储和分解，而此前用于双侧 GPTQ 的 Frobenius 近似（最小化 $\|H - A \otimes B\|_F$）在理论上与量化失真脱节，实证中甚至随迭代次数增加而恶化。本文在导出全 Hessian 失真准则 $\Phi(H, A \otimes B)$ 后，将其直接作为优化 $A, B$ 的目标函数。虽然最小化 $\Phi$ 没有闭式解，但利用矩阵迹与 Kronecker 积恒等式，固定其中一个因子时，另一个因子的最优解可由算术-几何平均不等式唯一给出，从而得到如下交替不动点迭代：

$$A_{k+1} \propto \mathbb{E}\big[(g^T B_k^{-1} g)\, xx^T\big], \qquad B_{k+1} \propto \mathbb{E}\big[(x^T A_{k+1}^{-1} x)\, gg^T\big]$$

这一更新恰好对应统计学中矩阵正态分布最大似然估计的经典「flip-flop 算法」：当 $H$ 正定时，迭代保证收敛到（相差常数倍意义下）唯一的不动点。值得注意的是，若将上述加权系数中的逆矩阵 $B_k^{-1}, A_{k+1}^{-1}$ 换成原矩阵 $B_k, A_{k+1}$，恰好退化为最小化 Frobenius 范数的幂迭代。换言之，Frobenius 近似给出的是「加性」最优近似，容易被大特征值主导；而 FlipFlop 近似给出的是「乘性」最优近似，通过逆协方差加权平衡不同方向的曲率，因而更契合量化误差在所有方向上共同累积的率失真特性。

**2. Kronecker-Hessian 失配因子 $\Phi$：量化近似 Hessian 在全曲率下的渐近代价**

仅仅在近似失真 $D_{A,B}$ 上达到最优并不能保证在真实全 Hessian 失真 $D_H = \frac{1}{mn}\mathbb{E}_W[\|(\mathrm{vec}(V) - \mathrm{vec}(W))^T H^{1/2}\|_F^2]$ 上表现良好。本文在独立同分布高斯权重假设与高码率极限下，利用 WaterKron 将格点基本区域变成超立方体、从而使变换后量化误差渐近均匀分布的性质，严格推导出采用 $A \otimes B$ 执行双侧量化时的真实全 Hessian 失真 $D_H$，进而分离出衡量近似质量的失配因子：

$$\Phi(H, A \otimes B) := \frac{\mathrm{tr}(H(A \otimes B)^{-1}) / (mn)}{|H|^{1/(mn)} \cdot |A|^{-1/n} |B|^{-1/m}}$$

在该定义下，真实失真满足 $D_H \asymp \frac{2\pi e}{12} \sigma_W^2 |H|^{1/(mn)} \Phi(H, A \otimes B) 2^{-2R}$，也就是说 $\Phi$ 直接决定了由 Kronecker 近似带来的乘性失真惩罚。它同时拥有两个清晰的几何与统计解释：其一，$\Phi$ 是矩阵对 $(H, A \otimes B)$ 全部广义特征值的算术平均与几何平均之比，因此恒满足 $\Phi \ge 1$，且仅当 $H \propto A \otimes B$ 时取等号；其二，$\log \Phi$ 严格正比于两个零均值高斯分布 $\mathcal{N}(0, H)$ 与 $\mathcal{N}(0, s \cdot A \otimes B)$ 在最优尺度 $s>0$ 下的 KL 散度。正是这一 KL 散度等价性，将最优 Hessian 近似问题无缝转化为高斯协方差拟合问题。

**3. WaterKron 双侧注水精度分配：行列联动定标并保持 0.255 bit 率失真间隙**

标准 WaterSIC 仅针对输入侧 Hessian $\mathbb{E}[xx^T]$ 分配列缩放因子 $\alpha$，行缩放因子 $\beta$ 恒为全 1，无法利用输出通道曲率差异来重新分配比特。本文将双侧 GPTQ 等价视作在向量化权重 $\mathrm{vec}(W)^T$ 与大矩阵 $A \otimes B$ 上运行单侧 GPTQ，利用 Kronecker 积与逆 Cholesky 分解的可分配性 $L^{(A \otimes B)} = L^{(A)} \otimes L^{(B)}$，证明了双侧设置下的最优缩放因子满足 $\alpha_j = \sqrt{\gamma} |A|^{1/(2n)} / L_{j,j}^{(A)}$ 与 $\beta_i = \sqrt{\gamma} |B|^{1/(2m)} / L_{i,i}^{(B)}$。

从格点几何（Babai 最近平面算法）视角来看，固定码率对应固定误差基本区域的体积，而上述行列注水定标恰好把原本各边长短不一的超长方体基本区域拉成等边超立方体，从而在给定体积下最小化均方误差。在高码率与理想熵编码假设下，WaterKron 达到的双侧率失真权衡为 $D_{A,B} = \frac{2\pi e}{12} \sigma_W^2 |A|^{1/n} |B|^{1/m} 2^{-2R} (1+o(1))$，与信息论下界之间依然只差 $\frac{1}{2}\log(2\pi e / 12) \approx 0.255$ bit。由于每个元素 $(i,j)$ 如今拥有独立的复合缩放因子 $\alpha_j \beta_i$，按列分组的 Huffman 编码不再足够高效，实际实现可采用算术编码等变体；同时该方法也自然涵盖并改进了仅用对角输出曲率近似的 SoftWater。

## 实验关键数据

### 主实验
实验在 Llama-3（1B/3B/8B）与 Qwen3（1.7B/4B/8B）共 6 个模型上仅量化 Transformer 块内的线性层，目标码率为 2 bits/weight；校准采用 Pile10k 的 256 条 2048-token 序列，输入 $x$ 取自未量化模型，梯度采用经验 Fisher，所有 Hessian 因子均施加 $0.1\times$ 平均对角元阻尼，且刻意不叠加旋转、漂移校正或格点码本等正交技巧，以纯粹隔离 Hessian 近似与注水分配的贡献。下表汇总各模型在 WikiText-2 测试集上的 KL 散度（相对未量化模型）与困惑度（PPL）：

| 模型 | 未量化 PPL | Input (WaterSIC) KL / PPL | Marginal KL / PPL | Frobenius-1 KL / PPL | FlipFlop-2 KL / PPL | FlipFlop-3 KL / PPL |
|------|------------|---------------------------|-------------------|----------------------|---------------------|---------------------|
| Llama-3.2-1B | 9.8 | 1.60 / 49.3 | 0.98 / 26.3 | 0.91 / 24.4 | **0.76** / **21.0** | **0.76** / 21.1 |
| Llama-3.2-3B | 7.8 | 0.72 / 15.8 | 0.71 / 15.6 | 0.68 / 15.2 | **0.57** / **13.7** | 0.58 / 13.8 |
| Llama-3.1-8B | 6.2 | 0.62 / 11.6 | 0.64 / 11.9 | 0.67 / 12.2 | 0.55 / 10.9 | **0.54** / **10.8** |
| Qwen3-1.7B | 16.7 | 1.11 / 37.2 | 1.09 / 36.1 | 0.90 / 28.8 | **0.68** / 24.0 | 0.69 / **23.8** |
| Qwen3-4B | 13.7 | 0.61 / 19.7 | 0.58 / 19.2 | 0.61 / 18.9 | 0.53 / 18.6 | **0.52** / **18.3** |
| Qwen3-8B | 9.7 | 0.45 / 13.0 | 0.47 / 13.1 | 0.49 / 13.6 | **0.42** / **12.7** | **0.42** / **12.7** |

### 消融实验
为检验交替迭代次数对不同目标函数（Frobenius vs. FlipFlop）的影响，下表列出 Llama-3.2-1B 与 Llama-3.1-8B 在 1–3 次迭代下的 Pile10k 与 WikiText-2 完整对比（从 $A_0 = I_n$ 初始化，每次迭代依次更新 $B$ 和 $A$）：

| 配置 | Llama-3.2-1B (Pile10k KL / PPL) | Llama-3.2-1B (WT2 KL / PPL) | Llama-3.1-8B (Pile10k KL / PPL) | Llama-3.1-8B (WT2 KL / PPL) | 说明 |
|------|---------------------------------|-----------------------------|---------------------------------|-----------------------------|------|
| Input (WaterSIC) | 1.14 / 22.5 | 1.60 / 49.3 | 0.41 / 7.9 | 0.62 / 11.6 | 仅输入侧 Hessian |
| Marginal | 0.70 / 14.6 | 0.98 / 26.3 | 0.40 / 7.9 | 0.64 / 11.9 | 假设 $x, g$ 独立 |
| Frobenius-1 | 0.62 / 13.5 | 0.91 / 24.4 | 0.42 / 8.0 | 0.67 / 12.2 | 第 1 轮在 1B 有效、8B 已劣于输入侧 |
| Frobenius-2 | 0.74 / 15.2 | 1.09 / 29.4 | 0.47 / 8.4 | 0.69 / 12.5 | 迭代加深反而显著恶化 |
| Frobenius-3 | 0.75 / 15.2 | 1.06 / 28.6 | 0.47 / 8.4 | 0.68 / 12.3 | 持续劣于 FlipFlop 与单轮 Frobenius |
| FlipFlop-1 | 0.57 / 12.7 | 0.83 / 22.6 | 0.35 / 7.5 | 0.60 / 11.4 | 单轮即全面超越所有基线 |
| FlipFlop-2 | **0.53** / **12.3** | **0.76** / **21.0** | **0.34** / **7.3** | 0.55 / 10.9 | 第 2 轮带来明显二次提升 |
| FlipFlop-3 | **0.53** / **12.3** | **0.76** / 21.1 | **0.34** / **7.3** | **0.54** / **10.8** | 2–3 轮基本收敛 |

### 关键发现
- **Frobenius 近似的反向退化**：在全部 6 个模型上，Frobenius 近似从第 1 轮迭代到第 2、3 轮几乎都出现明显性能下降；在 Llama-3.1-8B 和 Qwen3-8B 上，即便只做 1 轮 Frobenius 近似（WikiText-2 PPL 12.2 与 13.6），结果也弱于仅用输入侧的 WaterSIC（11.6 与 13.0）。这直接印证了最小化 $\|H - A \otimes B\|_F$ 并非面向率失真的合适目标。
- **FlipFlop 的快速收敛与全尺度优势**：FlipFlop 仅需 1 轮就能全面压过 Input、Marginal 与 Frobenius；第 2 轮继续稳定降低 KL 与 PPL（例如 Llama-3.2-1B 的 WikiText-2 PPL 从 49.3 降至 21.0，Qwen3-1.7B 从 37.2 降至 24.0），第 3 轮基本趋于收敛，说明实践开销可控。
- **多码率一致性**：在 Llama-3.2-1B 的不同码率扫描曲线上，FlipFlop 在宽码率区间内始终占据最优帕累托前沿，且低码率（2 bit 附近）与高码率下均保持相对优势。

## 亮点与洞察
- **用乘性失配因子替代加性 Frobenius 误差**：论文发现衡量 Kronecker Hessian 近似优劣的关键不是 $\|H - A \otimes B\|_F$，而是广义特征值的 AM/GM 比值 $\Phi(H, A \otimes B)$。这一转变把双侧量化与高斯 KL 散度、矩阵正态 MLE 联系起来，给出了极其干净的理论解释。
- **对偶视角看穿 Frobenius 与 FlipFlop 的本质差异**：两种交替迭代在形式上几乎完全对称，区别仅仅在于权重因子里用的是 $B, A$ 还是 $B^{-1}, A^{-1}$。正是这一个求逆操作把优化目标从容易被极端特征值绑架的加性逼近变成了均衡各向曲率的乘性逼近，从而解决了 8B 大模型上双侧近似反而不如单侧的反直觉现象。
- **可迁移的二阶近似评估准则**：失配因子 $\Phi$ 本身并不局限于 WaterKron，凡是依赖 Kronecker 因子化曲率矩阵做压缩、剪枝或二阶优化（如 K-FAC 类方法）的场景，都可以参考这种以 KL / AM-GM 比值衡量因子化失真的思路来设计曲率估计器。

## 局限与展望
- **熵编码的硬件解码瓶颈**：作者明确指出，WaterKron 继承了 Huffman-GPTQ 与 WaterSIC 依赖熵编码的落地难题；由于行列双侧缩放使每个权重元素具有不同的复合尺度 $\alpha_j \beta_i$，传统按列 Huffman 编码效率下降，需要算术编码等方案，而高效 GPU 解码核实现难度较高。未来可探索硬件原生压缩格式或「定点数稠密矩阵 + 稀疏离群值」拆分。
- **高码率理论与低码率实践的鸿沟**：所有率失真定理均建立在 $\gamma \to 0$ 的高码率极限与独立同分布高斯权重假设之上，而实际 LLM 量化与本文实验主要集中在 2 bit 低码率区间；虽然实验趋势与理论高度吻合，但低码率下的误差分布非均匀性与相关性仍有待更精细的理论刻画。
- **未与主流正交量化技巧联调**：本文为了隔离变量，特意去掉了随机/学习旋转（QuaRot/SpinQuant）、输入漂移校正（Qronos）以及格点码本等常用增强组件，且未报告下游推理/问答任务精度与实际端到端推理延迟。将 FlipFlop Hessian 与这些组件结合并测试全套 benchmark 是自然的后续方向。

## 相关工作与启发
- **vs WaterSIC (Lifar et al., 2026; Ordentlich & Polyanskiy, 2026)**：WaterSIC 针对输入侧 Hessian $\mathbb{E}[xx^T]$ 提出注水列缩放与熵编码，逼近单侧率失真下界至 0.255 bit；本文将其无缝推广到双侧 Kronecker 几何并进一步解决「如何选 $A \otimes B$」的根本问题，在 6 个 LLM 上全面优于 WaterSIC。
- **vs YAQA / FastKron / GPTQ-2D (Tseng et al., 2026; Birnick & Saab, 2026; Chen et al., 2026a)**：这些工作构建了双侧 GPTQ 的算法框架与高效实现，但多采用 Marginal 或最小化 Frobenius 范数的幂迭代来近似 Fisher 矩阵；本文通过失配因子 $\Phi$ 证明 Frobenius 近似在率失真意义下并不合理，并以同样轻量的 FlipFlop 迭代显著超越之。
- **vs SoftWater (Cavalcanti & Wilson, 2026)**：SoftWater 面向 softmax 模块提出了行列相关的网格精度分配，但对输出曲率 $B$ 仅采用对角近似；WaterKron 不仅覆盖任意正定 $B$，还将 SoftWater 作为特例统一进更一般的双侧率失真框架。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将率失真理论、广义特征值失配因子与矩阵正态 flip-flop 算法精准打通，直击双侧量化的核心痛点
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Llama-3 与 Qwen3 共 6 个 1B–8B 模型及多轮迭代/多码率消融，但缺少下游任务评测与端到端吞吐测试
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导紧凑清晰，格点几何直觉与理论结论相互呼应，问题界定与实验控制非常干净
- 价值: ⭐⭐⭐⭐⭐ 为 Kronecker 因子化 Hessian 在量化中的选取提供了坚实的信息论判据，FlipFlop 近似简单易复现且收益稳定

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation](../../CVPR2025/model_compression/fima-q_post-training_quantization_for_vision_transformers_by_fisher_information_.md)
- [\[ICLR 2027\] JARQ: Joint Alternating Refinement for Quantization](jarq_joint_alternating_refinement_for_quantization.md)
- [\[ICLR 2026\] HEAPr: Hessian-based Efficient Atomic Expert Pruning in Output Space](../../ICLR2026/model_compression/heapr_hessian-based_efficient_atomic_expert_pruning_in_output_space.md)
- [\[NeurIPS 2026\] LARK: Learnability-Grounded Trajectory Selection for Efficient Reasoning Distillation](../../NeurIPS2026/model_compression/lark_learnability_grounded_trajectory_selection_for_efficient_reasoning_dis.md)
- [\[ICLR 2026\] OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework](../../ICLR2026/model_compression/orderdp_a_theoretically_guaranteed_lossless_dynamic_data_pruning_framework.md)

</div>

<!-- RELATED:END -->
