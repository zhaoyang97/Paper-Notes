---
title: >-
  [论文解读] When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds
description: >-
  [NeurIPS 2026][优化/理论][SignSGD] 论文打破了传统 $\ell_2$ 欧氏几何下 SGD 极小化极大最优的理论壁垒，建立了契合符号更新特性的 $\ell_\infty$ 平滑与可分噪声理论框架，首次从理论上证明 SignSGD 相比 SGD 能在稀疏噪声下取得高达 $d$ 倍的维度复杂度加速，并将该框架通过 SVD 动态同构完美推广至矩阵优化器 Muon。
tags:
  - "NeurIPS 2026"
  - "优化/理论"
  - "SignSGD"
  - "随机优化"
  - "复杂度下界"
  - "$\\ell_1$ 范数平稳性"
  - "稀疏噪声"
  - "Muon 优化器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds

**会议**: NeurIPS 2026  
**arXiv**: [2605.06615](https://arxiv.org/abs/2605.06615)  
**OpenReview**: [https://openreview.net/forum?id=Up1I1hhYE6](https://openreview.net/forum?id=Up1I1hhYE6)  
**代码**: [https://github.com/Dingzhen230/SignSGD_Outperforms_SGD](https://github.com/Dingzhen230/SignSGD_Outperforms_SGD)  
**领域**: 优化/理论  
**关键词**: SignSGD, 随机优化, 复杂度下界, $\ell_1$ 范数平稳性, 稀疏噪声, Muon 优化器  
**网页版**: [https://papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/](https://papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/)  

## 一句话总结
论文打破了传统 $\ell_2$ 欧氏几何下 SGD 极小化极大最优的理论壁垒，建立了契合符号更新特性的 $\ell_\infty$ 平滑与可分噪声理论框架，首次从理论上证明 SignSGD 相比 SGD 能在稀疏噪声下取得高达 $d$ 倍的维度复杂度加速，并将该框架通过 SVD 动态同构完美推广至矩阵优化器 Muon。

## 研究背景与动机
在大语言模型与基础模型预训练中，基于梯度的符号优化器（如 SignSGD 以及利用矩阵符号算子的 Muon）展现出显著超越经典随机梯度下降（SGD）乃至 AdamW 的收敛速度与稳定性。然而，这种强劲的经验优势长期缺乏坚实的理论解释。理论界的核心阻碍在于经典分析牢牢锚定在 $\ell_2$ 欧氏几何上：在目标函数满足 $\ell_2$ 平滑且随机梯度方差有界的标准设定下，经典理论已证明寻找 $\ell_2$ 范数 $\epsilon$-平稳点需要至少 $\Omega(\epsilon^{-4})$ 次随机梯度查询，而标准 SGD 恰好紧致地达到了该下界。换言之，在传统的理论语境下 SGD 已经是极小化极大最优算法，任何试图在传统框架中证明 SignSGD 优于 SGD 的努力在数学上都是注定不可能的。

然而，符号优化器本质上是逐坐标（coordinate-wise）截断更新步长，其在各个维度上的位移被严格约束在超立方体边界上，这天然与 $\ell_\infty$ 几何以及非均匀、各向异性的梯度噪声高度契合，而非处处各项同性的 $\ell_2$ 球形几何。现代大模型的训练动力学表明，其随机梯度噪声表现出极端的非对称性与稀疏性，少数坐标主导方差，而传统标量方差模型无法刻画这种精细结构。

为了突破这一理论瓶颈，本文从根本上重塑了几何视角与性能度量准则，将分析切入点由传统的 $\ell_2$ 几何转向由 $\ell_\infty$ 平滑度、逐坐标可分方差向量以及 $\ell_1$ 范数梯度平稳性所定义的非欧空间。**核心 idea：通过构建与符号更新天然契合的 $\ell_\infty$ 几何与可分噪声分析框架，证明 SignSGD 具有与上界紧致匹配的 $\ell_1$ 范数最优收敛下界，并在极值对抗噪声下严格证明其相比 SGD 能够取得高达 $d$ 倍的维度复杂度优势，进而通过正交不变性将该结论拓展至矩阵优化器 Muon。**

## 方法详解

### 整体框架
本文构建了一套完整的理论分析范式，旨在厘清符号优化器究竟在何种问题类上能够严格击败 SGD。该分析体系包含四个层次：首先建立适配符号下降几何的假设体系（$\ell_\infty$ 平滑、独立坐标方差 $\bm{\sigma}$ 以及 $\ell_1$ 范数度量）；其次推导 SignSGD 的紧致收敛上界与匹配的极小化极大下界；随后通过对比 SGD 在相同几何下的最坏情况表现，以噪声稀疏度函数 $\phi(\bm{\sigma})$ 定量刻画两者的复杂度分离；最后通过奇异值分解（SVD）建立矩阵空间与向量空间之间的动态同构，将向量结论无损迁移至矩阵优化器 Muon。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["问题定义与几何重塑<br/>ℓ∞ 平滑度 + 可分噪声向量 σ + ℓ1 范数平稳性"] --> B["SignSGD 紧致收敛性分析<br/>推导匹配的上界与下界 Θ(·)"]
    B --> C["SGD 对应几何下界推导<br/>揭示维度惩罚项 d 与噪声密度 ϕ(σ)"]
    C --> D["复杂度分离与理论优越性<br/>确定 SignSGD 取得 d 倍维度加速的充分条件"]
    D --> E["SVD 动态同构与矩阵拓展<br/>将理论结果推广至矩阵优化器 Muon"]
```

### 关键设计

**1. 几何空间重构：从 $\ell_2$ 欧氏范数转向 $\ell_\infty$ 坐标平滑与 $\ell_1$ 平稳性**

传统优化理论假设函数 $f$ 满足 $\ell_2$ 平滑：$|f(\mathbf{y}) - (f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y}-\mathbf{x} \rangle)| \le \frac{L_2}{2}\|\mathbf{y}-\mathbf{x}\|_2^2$，这一假定默认曲率在所有方向均匀展开，与 SignSGD 沿坐标轴固定跨步 $\eta \text{sign}(\mathbf{g}_t)$ 的行为相冲突。本文改用 $\ell_\infty$ 平滑度条件：
$$|f(\mathbf{y}) - (f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y}-\mathbf{x} \rangle)| \le \frac{L_\infty}{2}\|\mathbf{y}-\mathbf{x}\|_\infty^2$$
当函数具备坐标可分平滑性（$|D_f(\mathbf{x}, \mathbf{y})| \le \frac{1}{2}\|\mathbf{y}-\mathbf{x}\|_\mathbf{L}^2$）时，$L_\infty = \|\mathbf{L}\|_1$。同时，采用细粒度的可分噪声模型，对每个坐标的条件方差独立建模为 $\mathbb{E}[|\mathbf{g}_{t,i}^b - \nabla_i f(\mathbf{x}_t)|^2 \mid \mathcal{F}_{t-1}] \le \sigma_i^2$。在该设定下，SignSGD 沿最陡下降方向前进时自然对应对偶范数 $\ell_1$，以 $\min_{t} \|\nabla f(\mathbf{x}_t)\|_1 \le \epsilon$ 作为平稳性判定指标。在此框架下，作者证明 SignSGD 在总查询次数 $N = BT$ 下满足上界：
$$\mathbb{E}\left[\frac{1}{T}\sum_{t=1}^T \|\nabla f(\mathbf{x}_t)\|_1\right] = \mathcal{O}\left(\sqrt{\frac{L_\infty \Delta}{N}} + \left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{N}\right)^{\frac{1}{4}}\right)$$

**2. 紧致下界构造：一维对抗停滞预言机与高维张量提升**

为了确认上述上界的紧致性，必须克服离散符号算子在非凸随机优化中下界构造难以追踪的困难。作者提出分层递进的证明策略：首先在单维度上设计对抗性“抵抗预言机（resisting oracle）”，构造具有常数斜率 $-2\epsilon$ 的困难函数；随后引入双模态对抗随机噪声预言机：
$$\mathbb{P}\left(g_t^b = 0 \mid x_t\right) = \frac{\sigma_i^2}{\sigma_i^2 + 4\epsilon^2}, \quad \mathbb{P}\left(g_t^b = \frac{\sigma_i^2 + 4\epsilon^2}{4\epsilon^2} p'(x_t) \mid x_t\right) = \frac{4\epsilon^2}{\sigma_i^2 + 4\epsilon^2}$$
该噪声在保持无偏和方差严格等于 $\sigma_i^2$ 的前提下，以极高概率生成数值为 0 的梯度采样，迫使 $\text{sign}(g_t) = 0$，从而使 SignSGD 陷入“步进停滞（stall）”，极大地拖延优化器逃离高梯度区域的时间。最后，通过高维坐标分解与极值对抗分配，将全局曲率 $L_i \propto \sigma_i$ 与初始误差 $\Delta_i$ 联合优化，严格导出了 SignSGD 的 $\Omega\left(\sqrt{\frac{L_\infty \Delta}{N}} + \left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{N}\right)^{1/4}\right)$ 紧致下界，确立了其理论收敛阶数的锐度。

**3. 维度优势分离：噪声密度函数 $\phi(\bm{\sigma})$ 下的阶数优势与稀疏加速**

为了回答“SignSGD 相比 SGD 何时且为何更优”，作者进一步证明了 SGD 在同一 $\ell_\infty$ 几何与可分噪声约束下的 $\ell_1$ 范数收敛下界为 $\Omega\left(\sqrt{\frac{d L_\infty \Delta}{T}} + \left(\frac{d \|\bm{\sigma}\|_2^2 L_\infty \Delta}{T}\right)^{1/4}\right)$。通过引入表征噪声向量分布密度的评价函数：
$$\phi(\bm{\sigma}) = \frac{\|\bm{\sigma}\|_1^2}{d \|\bm{\sigma}\|_2^2} \in \left[\frac{1}{d}, 1\right]$$
将达到 $\ell_1$ 范数 $\epsilon$-平稳点所需的梯度查询复杂度进行对比：SignSGD 的复杂度为 $\Theta\left(\frac{L_\infty \Delta}{\epsilon^2} + \frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$，而 SGD 的复杂度下界为 $\Omega\left(\frac{d L_\infty \Delta}{\epsilon^2} + \frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\phi(\bm{\sigma}) \epsilon^4}\right)$。在确定性项上，SignSGD 严格抹去了 SGD 必须承受的维度系数 $d$；在随机噪声项上，当噪声极度稀疏（即仅少数关键神经元或层产生高梯度方差，$\phi(\bm{\sigma}) \to 1/d$）时，$\frac{1}{\phi(\bm{\sigma})}$ 带来额外的 $d$ 倍复杂度放大，使得 SignSGD 相比 SGD 获得高达 $d$ 倍的整体计算复杂度优势。

**4. 矩阵空间等价映射：基于 SVD 动态同构的 Muon 紧致界拓展**

现代大模型广泛依赖二维权重矩阵的乘法，由此诞生的 Muon 优化器将向量符号更新拓展为通过奇异值分解正交化的矩阵符号算子：$\text{msgn}(\mathbf{G}) = \mathbf{U}\mathbf{V}^\top$。作者将向量理论优雅地推演至矩阵领域，考虑谱范数平稳性（$L_*$ 平滑）和核范数平稳度量 $\|\nabla F(\mathbf{W})\|_*$。通过构造带有正交基旋转的矩阵困难问题 $F(\mathbf{W}) = \sum_{i=1}^m f_i((\mathbf{Q}\mathbf{W}\mathbf{P}^\top)_{ii})$ 以及对应的块对角随机矩阵预言机 $\mathbf{G}_t = \mathbf{Q}^\top \text{diag}(\mathbf{g}_t) \mathbf{P}$，证明由于正交矩阵 $\mathbf{Q}^\top$ 与 $\mathbf{P}$ 天然充当左右奇异向量，薄 SVD 算子在内部直接退化为标量符号算子：
$$\mathbf{W}_{t+1} = \mathbf{W}_t - \eta \mathbf{Q}^\top \text{diag}(\text{sign}(\mathbf{g}_t)) \mathbf{P} \implies \mathbf{x}_{t+1} = \mathbf{x}_t - \eta \text{sign}(\mathbf{g}_t)$$
由于正交变换保奇异值，矩阵梯度核范数严格等于对角向量的 $\ell_1$ 范数，且矩阵协方差的核范数严格等于向量方差的 $\ell_1$ 范数，从而在无任何维度依赖惩罚的情况下，导出了 Muon 首个与上界完全匹配的紧致理论下界 $\Theta\left(\sqrt{\frac{L_* \Delta}{N}} + \left(\frac{\|\bm{\Sigma}\|_*^2 L_* \Delta}{N}\right)^{1/4}\right)$。

## 实验关键数据

### 主实验
为了验证理论预测，对比 SignSGD 与 SGD 在 $\ell_\infty$ 几何下的理论复杂度上界与下界，以及两种算法在寻找 $\epsilon$-平稳点时的理论与经验对照：

| 算法 / 指标 | 平稳性度量 | 确定性查询复杂度 ($\sigma=0$) | 随机噪声查询复杂度 | 依赖维度 $d$ 的系数 |
|---|---|---|---|---|
| **SignSGD (本文上界)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\mathcal{O}\left(\frac{L_\infty \Delta}{\epsilon^2}\right)$ | $\mathcal{O}\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$ | **无显式 $d$ 膨胀项** |
| **SignSGD (本文下界)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\Omega\left(\frac{L_\infty \Delta}{\epsilon^2}\right)$ | $\Omega\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$ | **紧致匹配（无 $d$ 损失）** |
| **SGD (本文推导下界)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\Omega\left(\frac{d L_\infty \Delta}{\epsilon^2}\right)$ | $\Omega\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\phi(\bm{\sigma})\epsilon^4}\right)$ | **确定性劣势 $d$ 倍；稀疏噪声劣势 $d$ 倍** |
| **Muon (矩阵算子拓展)** | $\mathbb{E}[\|\nabla F(\mathbf{W})\|_*] \le \epsilon$ | $\Theta\left(\frac{L_* \Delta}{\epsilon^2}\right)$ | $\Theta\left(\frac{\|\bm{\Sigma}\|_*^2 L_* \Delta}{\epsilon^4}\right)$ | **无显式矩阵尺寸 $\min\{m,n\}$ 依赖** |

### 消融实验
实验分析了曲率非均衡性、噪声稀疏度以及不同模态神经网络（CNN 对比 LLM）预训练轨迹中的噪声演化特征与收敛表现：

| 实验场景 / 模型 | 噪声特征与参数设置 | 噪声密度 $\phi(\bm{\sigma})$ | SGD 表现与瓶颈 | SignSGD 表现与优势 |
|---|---|---|---|---|
| **确定性极值曲率二次型** | $d=5000, L_1=1000, L_{i>1}=1$ | 不适用 (无噪声) | 受第一维大曲率制约，学习率被迫极小，收敛停滞 | 逐坐标归一化，各坐标均步长前进，迅速收敛 |
| **单坐标极端稀疏噪声二次型** | $d=100$，仅第 1 维加 $\mathcal{N}(0, 100^2)$ | 极端稀疏 $\phi \approx \frac{1}{100} = 0.01$ | 噪声维度大幅扰乱更新步长，震荡严重无法收敛 | 符号算子对噪声绝对幅值鲁棒，稳定极速逼近最优点 |
| **ResNet-20 (CIFAR-10)** | 160 epochs, 4x Pro 6000 DDP | 快速均质化稳定至 $\phi \approx 0.70$ | 与 SignSGD 表现接近，平稳收敛 | 与 SGD 性能相当（各向同性高斯噪声无额外优势） |
| **nanoGPT-124M (C4)** | 10k steps, batch 512, seq 512 | 早期 $\phi \approx 0.3$，后期跌至 $\phi \to 0.03$ | 早期稍有下降后迅速陷入平台期，无法继续优化 | 保持持续快速收敛，最终困惑度与验证损失显著占优 |

### 关键发现
- **大模型与卷积网络的噪声结构存在根本差异**：在 ResNet 等传统视觉 CNN 中，梯度噪声密度 $\phi(\bm{\sigma})$ 在初始短暂波动后迅速升高并稳定在 $0.70$ 附近，逼近各向同性高斯噪声的理论极限 $2/\pi \approx 0.637$，因而在 CNN 上 SignSGD 相较 SGD 并无显著理论代差；而在 nanoGPT 预训练中，梯度噪声从早期的 $0.3$ 持续恶化并断崖式下跌至 $0.03$ 甚至更低，表明 LLM 梯度方差高度集中在极少数神经元或注意力权重上。
- **符号算子具备对梯度幅值扰动的天然免疫力**：面对 LLM 极低密度 $\phi \to 1/d$ 的恶劣噪声环境，SGD 更新量受方差巨大的离群坐标破坏而陷入瘫痪，而 SignSGD 仅读取梯度的符号方向，将方差的负面冲击降到最低，完美解释了其实际预训练效果断层领先的经验现象。

## 亮点与洞察
- **重构了几何基准与评估度量**：跳出了数十年来优化理论死守 $\ell_2$ 范数与球形平滑导致 SGD 极小化极大最优的教条，指出符号类优化器必须在超立方体边界的 $\ell_\infty$ 几何与 $\ell_1$ 平稳性视角下才能揭示其真实威力。
- **精妙的双模态对抗停滞机制**：在下界证明中构造了概率为 $1 - \mathcal{O}(\epsilon^2/\sigma^2)$ 输出 0 梯度的对抗随机变量，精准利用了 $\text{sign}(0)=0$ 的停滞特性，突破了非平滑符号映射难以做下界构造的数学难点。
- **SVD 动态同构打通向量与矩阵优化的壁垒**：利用正交变换保持奇异值与核范数的代数特性，证明了薄 SVD 矩阵符号算子对角化后在动力学上与标量符号更新完全等价，无需引入矩阵维度的松弛因子即可给出 Muon 首个最优下界。

## 局限与展望
- **理论假设依赖精确的 $\text{sign}(0)=0$ 约定**：下界构造中使用了梯度为 0 时更新步为 0 的性质，如果实际实现中强制将 0 随机映射为 $\pm 1$ 或引入动量缓冲（如 Lion、MuonLight），停滞态的严格概率需要进一步平滑扩展。
- **缺乏自适应学习率与动量机制的显式建模**：实际工程中多采用带有动量的 Signum 或带有 Nesterov 动量的 Muon，本文主要分析了常数学习率无动量基线，未来可拓展至具有动量方差缩减（VR）的高阶版本。

## 相关工作与启发
- **vs SGD (Arjevani et al., 2023 / Robbins & Monro, 1951)**：在经典 $\ell_2$ 框架下 SGD 理论上不可被超越；本文转向 $\ell_\infty$ 框架与 $\ell_1$ 范数度量，证明在稀疏噪声和非均匀曲率下 SignSGD 的收敛复杂度能够严格优越 $d$ 倍。
- **vs 向量符号优化器 (Bernstein et al., 2018; 2019 / Yu et al., 2026b)**：既有工作主要侧重于 SignSGD 的通信压缩性或特定重尾噪声上界，未能建立与其紧致匹配的极小化极大下界；本文给出了首个紧致匹配的闭式界。
- **vs 矩阵优化器 Muon (Jordan et al., 2024 / Shen et al., 2025)**：以往对 Muon 的分析均不同程度地承受矩阵尺寸 $\min\{m, n\}$ 的维度膨胀惩罚；本文通过正交变换动力学同构，给出了首个完全无显式矩阵维度惩罚的最优收敛界。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 颠覆传统 $\ell_2$ 范式认知，开创性地利用 $\ell_\infty$ 几何与可分噪声证明 SignSGD 优于 SGD 的紧致分离。
- 实验充分度: ⭐⭐⭐⭐ 包含合成二次型解析验证、全流程分布式梯度方差密度跟踪以及 124M GPT-2 实际预训练。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严丝合缝，动机到定理再到实验逻辑清晰连贯，具有极高的理论美感。
- 价值: ⭐⭐⭐⭐⭐ 为当前大模型工业界全面倒向 Muon/Sign 优化器提供了迫切需要的理论奠基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Phases of Muon: When Muon Eclipses SignSGD](phases_of_muon_when_muon_eclipses_signsgd.md)
- [\[NeurIPS 2026\] Query Lower Bounds for Diffusion Sampling](https://papernotes.org/NeurIPS2026/optimization/query_lower_bounds_for_diffusion_sampling/)
- [\[ICLR 2026\] Scaling Laws of SignSGD in Linear Regression: When Does It Outperform SGD?](../../ICLR2026/optimization/scaling_laws_of_signsgd_in_linear_regression_when_does_it_outperform_sgd.md)
- [\[NeurIPS 2026\] Curvature-Dependent Lower Bounds for Frank-Wolfe](https://papernotes.org/NeurIPS2026/optimization/curvature_dependent_lower_bounds_for_frank_wolfe/)
- [\[NeurIPS 2026\] Annealing in Variational Inference Mitigates Mode Collapse: A Theoretical Study of Gaussian Mixture Models](https://papernotes.org/NeurIPS2026/optimization/annealing_in_variational_inference_mitigates_mode_collapse_a_theoretical_study_o/)

</div>

<!-- RELATED:END -->
