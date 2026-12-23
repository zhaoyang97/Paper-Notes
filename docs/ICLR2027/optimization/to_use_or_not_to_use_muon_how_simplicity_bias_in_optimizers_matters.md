---
title: >-
  [论文解读] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters
description: >-
  [ICLR 2027][优化/理论][Muon 优化器] 本文从理论与实验两方面揭示了 Muon 优化器加速收敛的隐性代价：梯度正交化虽然绕过了梯度下降的鞍点，但也抹平了逐主成分、逐注意力头的简单性偏置，导致模型在伪特征、跨模态路由与循环序列外推任务中更容易死记硬背而难以学出可泛化的共享结构。 在深度学习实践中…
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Muon 优化器"
  - "简单性偏置"
  - "谱梯度下降"
  - "线性注意力动力学"
  - "泛化性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters

**会议**: ICLR 2027  
**arXiv**: [2603.00742](https://arxiv.org/abs/2603.00742)  
**OpenReview**: [https://openreview.net/forum?id=e0JZEibtrY](https://openreview.net/forum?id=e0JZEibtrY)  
**领域**: 优化/理论  
**关键词**: Muon 优化器, 简单性偏置, 谱梯度下降, 线性注意力动力学, 泛化性  
**网页版**: [https://papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/](https://papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/)  

## 一句话总结
本文从理论与实验两方面揭示了 Muon 优化器加速收敛的隐性代价：梯度正交化虽然绕过了梯度下降的鞍点，但也抹平了逐主成分、逐注意力头的简单性偏置，导致模型在伪特征、跨模态路由与循环序列外推任务中更容易死记硬背而难以学出可泛化的共享结构。

## 研究背景与动机
在深度学习实践中，研究者往往在架构设计和数据工程上投入大量精力，却把优化器当作固定默认项——过去是 Adam，近期则是凭借 NanoGPT Speedrun 等榜单迅速走红、并被用于 NanoChat 与 DeepSeek-V4 的 Muon（MomentUm Orthogonalized by Newton-Schulz）。现有关于 Muon 的研究几乎一边倒地聚焦于其极快的墙钟收敛速度，以及在类别或模态严重不平衡时能够更均衡地学出所有特征的优势；然而，不同优化器在损失地形中走出的是截然不同的优化轨迹，这些轨迹携带的归纳偏置会直接重塑最终学得函数的泛化性质，而学界对 Muon 的轨迹偏置与潜在代价仍缺乏系统认识。

这一盲区背后潜藏着一个核心矛盾：梯度下降（GD/SGD）之所以在早期训练中显得缓慢，是因为它从极小初始化出发后会经历典型的鞍点到鞍点（saddle-to-saddle）动力学，被迫按信号强度从大到小逐个学习主成分或注意力头；这种看似低效的渐进过程其实充当了隐式课程（implicit curriculum），促使网络优先发现低秩、共享的底层结构，即动态简单性偏置（dynamical simplicity bias）。Muon 通过对更新矩阵做正交化来强行拉平所有非零奇异值，从而直接跨过鞍点换取速度，但这种“全方向齐头并进”的贪心更新究竟会如何改写特征学习与注意力头分工、又会在什么条件下反噬泛化，此前尚无清晰的理论与实证刻画。

本文沿着“先可解理论、再对照实验”的路线切入：将 Muon 简化为精确 SVD 正交化且无动量的 Spectral GD，在两层深线性网络与多头线性注意力上推导出闭式或可解的训练动力学，再把理论预测投射到非线性的 MNIST 伪像素分类、多源路由任务以及两层 Softmax Transformer 的循环序列外推任务中，直接对比 SGD、Muon（及 Adam）的解结构。**核心 idea：证明 Muon 的梯度正交化以丧失动态简单性偏置为代价换取加速，使网络同时且等速地学习所有特征与注意力头，从而在需要借助低秩共享结构进行分布外泛化、或主导特征为真实信号而次要特征为伪相关时，反而逊于具备简单性偏置的 SGD。**

## 方法详解

### 整体框架
本文并非提出一个新的优化器，而是构建了一套连接“理论动力学分析”与“可控诊断实验”的研究框架，用于定位 Muon 正交化机制如何改变模型的归纳偏置。在理论端，作者以 Spectral GD 作为 Muon 的数学代理，分别剖析两层深线性网络（特征/主成分学习）与单层多头线性注意力（注意力头分化）在梯度流与谱梯度流下的奇异值演化规律；在实证端，作者将这两类动力学预测转化为三个递进的诊断任务——非线性 CNN 的双特征竞争实验（检验伪特征与数据强度的交互）、线性多源路由任务（检验共享表示与低秩结构）、以及两层因果 Softmax Transformer 的循环跳步任务（检验注意力头分工与未见规律外推），由此形成从理论机制到实用架构的完整证据链。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Muon 更新规则<br/>Newton-Schulz 近似正交化"] --> B["Spectral GD 理论抽象<br/>精确 SVD 且无动量"]
    B --> C["深线性网络动力学分析<br/>全主成分等速平方增长"]
    B --> D["多头线性注意力动力学分析<br/>所有注意力头同步激活"]
    C --> E["特征竞争与共享表示诊断<br/>MNIST 伪像素 CNN 与多源路由"]
    D --> F["Transformer 循环外推诊断<br/>两层因果 Softmax 跳步预测"]
    E --> G["归纳偏置权衡结论<br/>加速以丧失简单性偏置为代价"]
    F --> G
```

### 关键设计

**1. Spectral GD 理论抽象：把 Muon 剥离为可解析的正交化梯度流**

Muon 对二维权重矩阵的动量梯度做近似正交化，目标是把更新矩阵的所有非零奇异值统一置为 $1$，并在实现上用 Newton-Schulz 迭代替代昂贵的精确 SVD。直接分析带离散动量与近似迭代的 Muon 极难得到解析轨迹，因此作者采用 Spectral GD 作为理论代理：去掉动量并对原始梯度做精确紧致 SVD 正交化，即把权重更新写成 $\boldsymbol{W}^{(t+1)} = \boldsymbol{W}^{(t)} - \eta \boldsymbol{U}^{(t)} \boldsymbol{V}^{(t)\top}$（其中 $\nabla_{\boldsymbol{W}}\mathcal{L} = \boldsymbol{U}^{(t)}\boldsymbol{S}^{(t)}\boldsymbol{V}^{(t)\top}$）。这一抽象保留了 Muon 最关键的谱归一化机制，使后续连续时间下的谱梯度流（Spectral GF）能够与经典梯度流（GF）在相同初始化与假设下逐项对照，而所有实验部分（除路由任务外）均切回完整的 Muon 优化器以验证结论不依赖简化。

**2. 深线性网络动力学分析：揭示“逐主成分逃离鞍点”向“全方向同步饱和”的转变**

在输入协方差为单位阵、且权重与输入-输出互相关矩阵 $\Sigma_{yx}$ 联合可对角化的两层深线性网络（$\hat{y} = \boldsymbol{V}\boldsymbol{U}x$，MSE 损失，极小初始化）上，经典梯度流会按 $\Sigma_{yx}$ 的奇异值 $s_1 \ge \dots \ge s_D$ 从大到小依次学习，每个主成分都以 S 型曲线收敛，耗时 $\propto s_k^{-1}$，并在每次秩增加前后滞留于鞍点平台。相比之下，谱梯度流把残差梯度的所有活跃奇异值一律归一为 $1$，导致网络乘积矩阵 $\boldsymbol{W}=\boldsymbol{V}\boldsymbol{U}$ 的每个奇异值遵循完全一致的二次增长轨迹：

$$\sigma_k(t) = \min\left(t^2, s_k\right)$$

这意味着所有主成分在训练初期以完全相同的速率同步推进，较小的奇异值反而以耗时 $\propto \sqrt{s_k}$ 率先饱和，整个轨迹直接绕开了鞍点平台。虽然这带来了显著加速，但它彻底消除了 GD“先学强主导信号、再逐步提高解复杂度”的简单性偏置；同时在离散步长下，一旦小奇异值接近饱和，正交化还会把微小残差噪声放大为量级为 $1$ 的步长，诱发明显的奇异值振荡。

**3. 多头线性注意力动力学分析：从“逐头激活”退化为“全头并行生长”**

为了检验这种偏置丧失是否延续到现代 Transformer 架构，作者在上下文线性回归（in-context linear regression）任务上分析了单层 $H$ 头、每头秩为 $1$ 的线性自注意力模型，并将各头的标量值权重与键/查询向量组装成矩阵 $\boldsymbol{V}, \boldsymbol{K}, \boldsymbol{Q}$。在输入协方差 $\boldsymbol{\Lambda}$ 与初始化联合可对角化、且 $H=D$ 的条件下，梯度流下有效权重 $\boldsymbol{Q}^\top \boldsymbol{V} \boldsymbol{K}$ 的第 $j$ 个特征方向在极小初始化 $\epsilon_j$ 下需经历时长约 $T_j \approx 1/(\lambda_j^2 \epsilon_j)$ 的平台期才会爆发，因此注意力头按特征值或初始化差异呈现明显的分阶段逐头激活；而在 Spectral GF 下，正交化使所有头的 $\boldsymbol{V}, \boldsymbol{K}, \boldsymbol{Q}$ 分量同时以常速 $1$ 线性增长，有效权重演化为：

$$\boldsymbol{Q}^\top \boldsymbol{V} \boldsymbol{K} = \sum_{j=1}^{D} \min\left[t^3, \frac{\lambda_j}{\hat{\lambda}_j}\right] \boldsymbol{g}_j \boldsymbol{g}_j^\top$$

其中 $\hat{\lambda}_j = \lambda_j^2\left(1 + \frac{1 + \mathrm{tr}(\boldsymbol{\Lambda})/\lambda_j}{N}\right)$，在上下文长度 $N \to \infty$ 时第 $j$ 个头的收敛时间仅与 $\lambda_j^{-1/3}$ 成正比且不再依赖初始化 $\epsilon_j$。此外，即使放宽联合可对角化假设、在 $H > D$（如 $H=20, D=2$）或直接对未重参数化的完整权重矩阵 $\boldsymbol{W}_K, \boldsymbol{W}_Q, \boldsymbol{W}_V$ 上仿真，GD 仍只激活任务所需的少量头，而 Spectral GD 则会同时激活全部冗余头，表明 Transformer 下同样存在“逐头简单性偏置”的流失。

**4. 特征竞争与共享表示诊断：把主成分同步学习映射到伪特征与路由记忆**

为了让深线性网络理论在非理想设置中可观测，作者设计了两个针对性测试床。首先在非线性 CNN 的 MNIST 分类中加入与标签一一对应的单像素伪特征，通过对比一致测试集（Test）、纯数字集（Digit only）以及数字与像素标签冲突的错位评估集（Misaligned; label=digit / label=pixel），并定义从假设特征强度 $s_i(t)$ 到竞争性特征占比 $p_i(t) = s_i(t)\min\left(\frac{1}{\max_t s_i(t)}, \frac{1}{s_1(t)+s_2(t)}\right)$ 的映射，直观刻画 SGD 长期优先依赖主导特征而 Muon 过早同时吸收伪像素的差异，并进一步扫描伪像素强度以揭示“赢家取决于优化器与数据强度的交互”。

其次，在多源“路由”任务中（$M=7$ 个输入/输出域，共享 $64\times 64$ 线性隐层，训练时仅见相邻域配对 $(j, j)$ 与 $(j, j+1)$），GD 因“通路计数”机制（梯度前因子正比于经过共享单元的通路数 $P$）在神经竞赛中指数级偏向低秩共享解，而 Spectral GD 的正交化消除了对 $P$ 的依赖，使网络直接按训练配对分别记忆。

**5. Transformer 循环外推诊断：检验全头同步激活对跨概念泛化的破坏**

对应多头线性注意力的理论预测，作者在两层无 MLP 的因果 Softmax Transformer（含 RoPE，每层 2 头）上构造了 $N=8$ 的循环跳步预测任务：序列以固定跳步 $s$ 模 $N$ 循环递增，训练仅给跳步集合 $\{1, 2, 3, -1, -3\}$，测试未见跳步 $-2$ 能否借由 $(1,-1)$ 与 $(3,-3)$ 的正反对称性以及跳步 $2$ 实现外推。该设定直接检验模型究竟是通过低秩单头抽象出统一的循环结构，还是将不同跳步分散记忆在多个同步激活的注意力头中。

### 损失函数 / 训练策略
论文涵盖四个实验设定，均采用单张 L40 GPU（显存不超过 8GB）在分钟级完成小规模可控训练：深线性网络与多源路由任务使用 MSE 损失及小高斯初始化（如方差 $0.01$）；MNIST 双特征 CNN（2 层卷积 + 2 层全连接，权重初始化 $\mathcal{N}(0, 0.01^2)$）使用交叉熵损失与 batch size 64 训练 10 个 epoch（长程验证 100 epoch），SGD 与 Muon 动量均为 $0.95$，Muon 配合辅助 Adam（`SingleDeviceMuonWithAuxAdam`）且 Muon 参数学习率为基础学习率的 $80\times$、权重衰减 $0.1$；两层因果 Softmax Transformer 使用 one-hot 输入、序列长度 $80$、MSE 下一步预测损失与 batch size 512 训练 $40{,}000$ 步（SGD 第二层学习率 $0.2$、第一层 $5\times$、动量 $0.9$；Muon 学习率 $0.0003$、动量 $0.95$、默认无权重衰减）。

## 实验关键数据

### 主实验
由于论文以动力学曲线、权重可视化与分布外行为对比为主（原文未提供汇总数值表，以下据正文与附录实验结果整理核心对比）：

| 任务与模型 | 评估维度 / 分布外设定 | SGD / GD | Muon / Spectral GD | Adam / AdamW | 核心差异 |
|---|---|---|---|---|---|
| 深线性网络（两层，MSE） | 奇异值演化与收敛时间 | 逐主成分 S 型学习，耗时 $\propto s_k^{-1}$，经鞍点平台 | 全主成分等速二次增长，耗时 $\propto \sqrt{s_k}$，无鞍点但离散步长易振荡 | SignGD 在对角线性网络下与 Spectral GD 同动力学，同样绕过鞍点 | Muon/Spectral GD 提速但丧失逐秩简单性偏置 |
| MNIST + 伪像素（4 层 CNN，交叉熵） | 低强度伪像素（默认强度 1）下 Digit only 与 `L=D` 峰值及终态 | 长时间仅靠数字特征，终态数字主导（`L=D` 高于 `L=P`），Digit 峰值更高 | 早期即分流依赖伪像素，终态像素主导（`L=P` 高于 `L=D`） | 同样在低强度下弱于 SGD；高强度下优于 SGD | 伪特征胜负由优化器与特征强度共同决定，非 Muon 恒优 |
| 多源路由任务（$M=7$ 域，共享 $64\times 64$ 线性层） | 未见输入-输出域配对泛化与隐层有效秩 | 正确泛化至全部未见域配对，隐层收敛到近低秩（$\mathrm{rank}=4$） | 仅拟合训练所见配对，未见配对泛化失败，隐层呈重尾高有效秩 | 未在该任务主图单列 | 二者训练损失均完美收敛，但 Spectral GD 走向死记硬背 |
| 多头线性注意力（上下文线性回归，$D=2, H=2/20$） | 注意力头激活顺序与冗余头使用 | 逐头激活（耗时 $\propto 1/(\lambda_j^2\epsilon_j)$），$H=20$ 时仅激活任务所需头 | 全头同步激活（$N\to\infty$ 时耗时 $\propto \lambda_j^{-1/3}$），$H=20$ 时全部 20 头均被激活 | 未在该节单列 | Spectral GD 丧失“逐头简单性偏置”与静默对齐（silent alignment） |
| 循环跳步预测（两层因果 Softmax Transformer，$N=8$） | 训练跳步 $\{1,2,3,-1,-3\}$，外推未见跳步 $-2$ | 成功外推至跳步 $-2$（损失接近跳步 $2$），解呈低秩、主要由单头贡献 | 无法外推至跳步 $-2$，两头权重分布更均匀、分别记忆各跳步 | Adam 与 AdamW 同样未能泛化到未见跳步 $-2$ | Muon 均匀动用多头破坏了共享循环结构的抽象 |

### 消融实验
作者在附录 D 与附录 E 中围绕伪像素相关性、Transformer 架构组件、正则化与课程学习做了系统消融：

| 实验与配置变体 | 关键观测结果 | 说明 |
|---|---|---|
| MNIST 伪像素强度扫描（低 $\to$ 高） | 低强度时 SGD 胜出，高强度时发生反转由 Muon/Adam 胜出 | 低强度时真实数字占主导，SGD 简单性偏置有利；高强度时伪像素占主导，SGD 反而被锁死在伪特征上 |
| MNIST 伪像素非完全相关（$\alpha=0.95, 0.90$）与 100 epoch 长训 | 强度反转规律不变；100 epoch 后 SGD 仍稳定维持数字主导；线性探针在两模型末层均达完美精度 | 说明 `L=D` 下降源于伪像素特征增强引发的竞争，而非数字特征遗忘或亚稳态漂移 |
| Transformer 更换跳步（测 $-1$）或增头数（3 头 / 4 头） | SGD 仍稳定外推未见跳步，Muon 在所有配置下均失败 | 证明循环外推差距不依赖特定跳步或 2 头特例 |
| Transformer 加大 Muon 权重衰减（$0.1, 0.2$）或改为单头 | 权重衰减与单头均无法让 Muon 泛化至跳步 $-2$ | 均匀权重衰减同时约束所有头，无法重建头间先后顺序 |
| Transformer 改用交叉熵损失 / 加入 LayerNorm / 加入 MLP / 降低头秩（$R=8, 4$） | 交叉熵、LayerNorm、MLP 及小秩（$R=8,4$）下，SGD 亦失去外推能力或出现不稳定 | 说明 SGD 的外推依赖较干净的鞍点动力学，现代标准组件会削弱其显式平台阶段 |
| Transformer 引入课程学习（4 种数据课程 vs 动态权重激活课程） | 4 种按跳步分阶段的数据课程对 Muon 均无效；对 AdamW 施加“逐头+逐行”动态权重激活课程可恢复对跳步 $-2$ 的泛化（但对学习率敏感） | 验证关键瓶颈在“权重/头的同步激活”而非数据呈现顺序；Muon 因正交化无法直接套用该权重掩码课程 |

### 关键发现
- **伪特征并非简单性偏置的天然死敌**：与以往认为“SGD 简单性偏置必输给 Adam/Muon”的普遍叙事不同，当真实特征比伪特征更强时，SGD 的简单性偏置反而抑制了伪特征的过早进入；只有当伪特征强度超过临界值成为主导信号时，Muon 的等速学习才转为优势。
- **共享结构与低秩解高度依赖“通路计数”和“逐头激活”**：在多源路由和循环跳步任务中，SGD 与 Muon/Spectral GD 都能将训练损失降到极低，但前者因指数级偏向高通路共享表示和单头低秩解而实现分布外泛化，后者因正交化抹平了速率差而走向高秩、多头均摊的记忆解。
- **数据课程救不了 Muon，权重激活顺序才是症结**：给 Muon 分阶段喂入不同跳步的数据仍无法诱导共享表示，因为所有头从一开始就被同步激活；只有显式模拟 GD 的“逐头、逐神经元”权重激活课程（在 AdamW 上验证）才能重现外推能力。

## 亮点与洞察
- **把“优化速度”与“归纳偏置”放进同一套谱动力学框架**：作者指出 Muon 跳过鞍点与丧失简单性偏置是同一枚硬币的两面，而非两个独立现象。这一视角直接打破了“更快收敛 = 更好优化器”的默认假设，为后续优化器评测提供了超越训练损失曲线的功能性标准。
- **首次给出线性注意力在谱梯度流下的解析动力学**：将 Zhang et al. (2025) 的多头线性注意力动力学推广到 Spectral GF，清晰区分了“深线性网络的逐主成分简单性偏置”与“注意力的逐头简单性偏置”，并证明正交化会同时消除两者。
- **用“特征强度 $\to$ 竞争性存在度”把线性理论自然桥接到非线性 CNN**：通过构造 `Misaligned; label=digit / label=pixel` 冲突评估器与简单的归一化竞争公式，作者在不直接读取黑盒特征奇异值的前提下，直观复现了理论预测的双特征演化曲线。
- **对大模型工程实践的直接启发**：论文呼应了 GLM-5 等工作对“拼接全头做 Muon vs 按头分别做 Muon”的经验选择，并提示在数学推理等强调规则抽象而非死记硬背的任务中，单纯追求等向谱分布（isotropic spectrum）可能适得其反；动态权重/头课程或分头正则化是值得迁移探索的方向。

## 局限与展望
- **仅限小规模可控实验，尚未在大规模预训练上验证**：所有实验均在单张 L40 GPU 上完成，模型为 4 层 CNN、线性路由网络与 2 层无 MLP 的微型 Transformer，Muon 在百亿参数 LLM 预训练与真实下游推理基准上的泛化得失仍有待直接检验。
- **Transformer 外推现象对架构细节较为脆弱**：附录 E.2 坦诚显示，一旦为两层 Transformer 加入标准组件（交叉熵损失、LayerNorm、MLP）或减小头秩，连 SGD 本身也会失去对未见跳步 $-2$ 的外推能力，这意味着该实验对“真实大模型中 SGD vs Muon 的差距”外推力度有限。
- **理论分析依赖联合可对角化与重参数化假设**：线性注意力的定理假设了初始化时的联合可对角化及 $H=D$，且 Spectral GD 对重参数化敏感（尽管附录用仿真表明放宽后现象依然存在）；此外，全文主要报告曲线与定性图而缺少汇总量化表格与多种子统计方差。
- **可行的改进方向**：正如作者在讨论中指出的，如何在保留大规模训练稳定性和逃离鞍点速度的同时，通过非均匀权重衰减、分头正交化、或可微的“渐进秩/渐进头激活”调度来恢复受控的简单性偏置，是下一代谱优化器极具潜力的研究方向。

## 相关工作与启发
- **vs Vasudeva et al. (ICLR 2026) / Wang et al. (ICLR 2026)**: 两者侧重证明 Muon 的谱设计在不平衡类别、长尾联想记忆和特定强伪相关（99% 样本含强伪特征）设定下因均衡学习所有特征而胜出；本文沿用其深线性网络谱分析工具，却揭示出同一机制的另一面——在真实特征占优或需要低秩共享抽象的任务中，过度均衡的“丰富表示”反而导致记忆与泛化退化。
- **vs Zhang et al. (ICML 2025 / ICLR 2026) & Saxe et al. (ICLR 2014 / ICML 2022)**: 这些工作系统建立了 GD 在深线性网络、多源路由与线性注意力中的鞍点到鞍点动力学与共享表示偏置；本文将其从 GD 推进到 Spectral GD/Muon，补齐了非欧几里得谱优化器在注意力架构上的动力学版图。
- **vs Liu et al. (2026)（同期工作）**: 同期实证研究发现 Muon 预训练与微调的 GPT-2 比 Adam/SGD 更容易记忆训练数据；本文从简单性偏置流失与全头同步激活的角度，为这一大模型实证现象提供了清晰的机理解释。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 在全行业热捧 Muon 加速的背景下精准切入其简单性偏置流失的代价，并首次推导多头线性注意力的 Spectral GF 动力学，视角鲜明。
- 实验充分度: ⭐⭐⭐⭐☆ 理论与三类递进诊断任务严密呼应，附录消融坦诚详尽，但均为小规模玩具模型且缺少大规模验证与量化汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 从直觉、定理到对照实验与 Q&A 附录层层递进，逻辑清晰克制，读完极易抓住核心洞见。
- 价值: ⭐⭐⭐⭐⭐ 提醒社区“优化加速没有免费午餐”，为谱优化器的归纳偏置分析与分头/渐进式改进奠定了清晰的概念与理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[NeurIPS 2026\] Muon Does Not Converge on Convex Lipschitz Functions](../../NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] The Road Taken: The Role of Optimizers at the Edge of Stability](the_road_taken_the_role_of_optimizers_at_the_edge_of_stability.md)
- [\[ICLR 2026\] Saddle-to-Saddle Dynamics Explains A Simplicity Bias Across Neural Network Architectures](../../ICLR2026/optimization/saddle-to-saddle_dynamics_explains_a_simplicity_bias_across_neural_network_archi.md)

</div>

<!-- RELATED:END -->
