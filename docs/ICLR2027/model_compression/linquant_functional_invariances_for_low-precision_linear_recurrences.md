---
title: >-
  [论文解读] LinQuant: Functional Invariances for Low-Precision Linear Recurrences
description: >-
  [ICLR 2027][模型压缩][线性递推] 提出 LinQuant 框架，系统刻画了适用于线性、门控与 Delta-rule 递推架构的七种全精度功能不变性（四类基变换与三类衰减/写入因子吸收），并在 INT8/INT4 分块并行核函数中落地，在 Nemotron-H、Qwen3.5 和 Kimi Linear 等模型上恢复 65%–86% 的朴素 INT8 困惑度损失，同时实现最高 2.0× 的递推预填充加速。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "线性递推"
  - "训练后量化"
  - "功能不变性"
  - "INT8/INT4 核函数"
  - "状态空间模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LinQuant: Functional Invariances for Low-Precision Linear Recurrences

**会议**: ICLR 2027  
**arXiv**: [2610.39418](https://arxiv.org/abs/2610.39418)  
**OpenReview**: [https://openreview.net/forum?id=6egpMpGwZE](https://openreview.net/forum?id=6egpMpGwZE)  
**代码**: [https://github.com/ntumm120/LinQuant](https://github.com/ntumm120/LinQuant)  
**领域**: 模型压缩  
**关键词**: 线性递推, 训练后量化, 功能不变性, INT8/INT4 核函数, 状态空间模型  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/](https://papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/)  

## 一句话总结
提出 LinQuant 框架，系统刻画了适用于线性、门控与 Delta-rule 递推架构的七种全精度功能不变性（四类基变换与三类衰减/写入因子吸收），并在 INT8/INT4 分块并行核函数中落地，在 Nemotron-H、Qwen3.5 和 Kimi Linear 等模型上恢复 65%–86% 的朴素 INT8 困惑度损失，同时实现最高 2.0× 的递推预填充加速。

## 研究背景与动机
线性递推架构（如 Mamba-2、Gated Linear Attention、Gated DeltaNet 与 Kimi Delta Attention）凭借固定大小隐状态与次二次复杂度，已成为独立或混合大语言模型中替代 Softmax 注意力的主流序列混合器。在预填充阶段，这些模型普遍采用分块并行（chunkwise-parallel）算法，将递推拆解为块内稠密矩阵乘法与块间状态传递，天然具备低比特整数加速的潜力。然而，与 Softmax 注意力已有成熟的 SageAttention、FlashAttention-3 等低精度算子生态不同，线性递推内部的低精度计算仍高度不成熟：此前的 MambaQuant、Quamba2 主要关注外围投影与读出，仅有 SSDi8 针对 Mamba-2 实现了特定的 INT8 分块核函数，缺乏覆盖现代线性递推设计空间的通用低精度理论与实现。

直接对原生形式的分块递推做量化往往非常脆弱，而 Transformer 量化中常用的功能不变性（如 QuaRot、SpinQuant、SmoothQuant）又无法照搬到线性递推中。原因在于线性递推的代数结构截然不同：任何变换都必须与跨块传递和更新的隐状态保持兼容，且通道级对角衰减会破坏一般正交旋转的交换性，Delta-rule 的擦除项也会打破键轴对角缩放的等价性。但与此同时，递推独有的衰减门与写入门机制也引入了 Softmax 注意力所没有的新自由度——同一全精度递推在分块矩阵乘法两侧分配衰减与写入因子的方式并不唯一，而量化算子与这些等价形式并不交换。

本文从这一代数结构差异出发，系统梳理了哪些注意力启发的不变性在线性递推中成立、受哪些递推结构约束，以及递推本身催生了哪些独有不变性。**核心 idea：利用七种保持全精度计算等价但改变低精度操作数分布的功能不变性（核外键值基变换与核内衰减/写入因子吸收），结合算子融合与旋转状态存储策略，在不增加核函数开销的前提下大幅降低线性递推的 INT8/INT4 量化误差并加速预填充。**

## 方法详解

### 整体框架
LinQuant 将主流线性递推（Linear Attention、Mamba-2、GLA、DeltaNet、Gated DeltaNet、KDA）统一到带衰减矩阵 $\bm{\Lambda}_t$、写入门 $\beta_t$ 与 Delta 擦除开关 $\delta \in \{0,1\}$ 的递推形式下，并把分块并行预填充组织为四个低精度矩阵收缩边界（状态写入、状态读取、局部注意力分数、块内输出）加一次跨块状态传递（FP32 传递、INT8 读出副本）。在此基础上，LinQuant 在进入递推核函数前后施加核外基变换（键轴与值轴的旋转和缩放），并在核函数内部灵活分配衰减因子与写入因子，同时将输入量化和旋转融合进前序卷积、激活与归一化算子中，实现零额外访存的低精度预填充。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["投影输出 Q, K, V<br/>卷积与激活"] --> B["键轴基变换与融合量化<br/>R_QK 旋转 / D_QK 缩放"]
    A --> C["值轴基变换与状态存储<br/>D_V 均衡 + R_V 旋转"]
    B --> D["核内因子吸收与分块收缩<br/>标量/对角衰减与写入门分配"]
    C --> D
    D --> E["状态传递 FP32 / 读出 INT8<br/>块内与块间输出汇总"]
    E --> F["逆变换融合进输出归一化<br/>还原原始表示空间"]
```

### 关键设计

**1. 键轴基变换：面向递推结构的正交旋转与对角缩放**

键轴与查询轴的异常值分布不均是低精度局部打分与状态读写的主要误差源，但线性递推的状态更新对键轴变换施加了严格代数约束。对于正交旋转 $\bm{R}_{QK}$，只要它与衰减矩阵可交换，就可以将查询、键同步旋转并隐式旋转隐状态的键轴，全精度输出完全不变。这在无衰减和标量衰减（LA、Mamba-2、DN、GDN）中全局成立；但在对角衰减（GLA、KDA）下，一般旋转会破坏衰减的对角结构，只能退化为施加衰减后在局部打分收缩内做局部旋转，隐状态保持原基。实际实现中，LinQuant 采用带随机符号的 Hadamard 变换，并将其在线融合在因果卷积与非线性激活之后。

与旋转互补，键轴对角缩放 $\bm{D}_{QK}$ 通过反向缩放查询与键来搬移两者间的动态范围，其通道系数按校准集上的键值幅度比幂次构造，$d_n = (\max_t |k_{t,n}| / \max_t |q_{t,n}|)^\kappa$（默认 $\kappa = 1/2$ 均衡两者幅度）。对角缩放天然与对角衰减可交换，因此覆盖所有线性写入递推（LA、Mamba-2、GLA）；但在 Delta-rule 中，由于状态擦除项含 $\bm{k}_t \bm{k}_t^\top$ 的二次形式，任意非平凡对角缩放都会改变擦除投影，因而对 DN、GDN、KDA 不适用。

**2. 值轴基变换与状态存储基选择：先缩放后旋转消除通道不均衡**

由于线性递推沿值轴独立作用，值轴正交旋转 $\bm{R}_V$ 与对角缩放 $\bm{D}_V$ 对全部六类递推均严格等变，且只需在下游归一化或输出投影前做逆变换。其中 $\bm{D}_V$ 将各值通道的最大幅度向头内几何均值靠拢，在 $\kappa=1$ 时使所有值通道范围完全一致。当采用逐通道（per-channel）值量化尺时，单独使用 $\bm{D}_V$ 会被量化尺直接吸收而无效；而单独使用 $\bm{R}_V$ 在少数大通道主导能量时，反而会把大通道的量化噪声均匀摊入原本幅度很小的通道，导致小通道相对均方误差剧增，甚至在 Nemotron-H 上引发发散。

LinQuant 的关键发现是两者的组合 $\bm{R}_V \bm{D}_V$：先用 $\bm{D}_V$ 压平通道间范围差异，再用 $\bm{R}_V$ 混合分散异常值，从而在逐通道量化下实现所有通道的相对误差全面下降。此外，递推架构独有「状态存储基」选择：在旋转值轴后，块间状态既可以直接以旋转基存储 $\mathcal{Q}(\bm{R}_V \bm{S}_t)$，也可以在每块写入时先逆旋转回原始规范基存储 $\mathcal{Q}(\bm{S}_t)$。尽管规范基在无衰减的 Linear Attention 上精度略优，但每块都会引入额外逆变换，带来 1.3×–2.9× 的核函数延迟开销；而配合 $\bm{R}_V \bm{D}_V$ 后，旋转基存储即可达到最优精度，并将前后变换完全融合进卷积与输出归一化，避免任何额外内存读写。

**3. 核内因子吸收：标量衰减、对角衰减与写入门的操作数再分配**

除了核外基变换，分块并行的状态写入矩阵乘积还允许将逐 token 的衰减与写入因子在值侧与键侧之间连续分配，且在全精度下严格等价。对于标量衰减（Mamba-2、GDN），块尾累积衰减 $\bm{\Gamma}^{\rightarrow}_{[i]}$ 可以按指数 $\eta \in [0,1]$ 拆分到值与键两侧：

$$\bm{H}_{[i]} = \bigl((\bm{\Gamma}^{\rightarrow}_{[i]})^{\eta} \odot (\bm{B}_{[i]}\bm{V}_{[i]})\bigr)^{\top}\bigl((\bm{\Gamma}^{\rightarrow}_{[i]})^{1-\eta} \odot \bm{K}_{[i]}\bigr)$$

其中 $\eta=0$ 对应键侧吸收，$\eta=1$ 对应 SSDi8 采用的值侧吸收。对于对角衰减（GLA、KDA），由于衰减随通道变化无法整体移到值侧，LinQuant 提取每 token 的通道最大衰减作为标量因子 $\bm{E}_{[i]}$ 进行拆分，保留相对通道衰减在键侧；不过实验发现最慢通道衰减接近 1，可搬移幅度仅占 0.6%–2%，因此该不变性实际收益微弱。对于写入门 $\bm{B}_{[i]}$，线性写入可直接按 $\xi \in [0,1]$ 拆分；而在 Delta-rule 写入中，写入门同时进入构造伪值的下三角 WY 求解系统，LinQuant 引入双参数 $(\sigma, \tau) \in [0,1]^2$，用 $\sigma$ 控制 Gram 矩阵两侧键因子的门控分配，用 $\tau$ 控制剩余补偿在伪值与键之间的分配。相比 FLA 默认的 $(\sigma,\tau)=(1,1)$，将更多写入门移至键侧（如 $\sigma=0, \tau=1$）在粗粒度量化尺下能显著降低状态写入的 Frobenius 误差。

**4. 低精度核函数实现与算子融合**

为了将上述不变性转化为真实预填充加速，LinQuant 为全部六类递推编写了 INT8 Triton 核函数（并在 RTX A5000/A100 上提供双元素打包的 INT4 核函数）。所有状态写入、状态读取与局部打分收缩均在整数 Tensor Core 上以 INT32 累加执行，跨块状态以 FP32 传递、以每通道静态尺量化为 INT8 供读取；Delta-rule 的 Gram 矩阵与下三角求解保持浮点以防串行回代拖慢速度。工程上，缩放与因子吸收直接折叠进已有量化尺与操作数，值轴旋转融合进前序卷积与后续 RMSNorm，输入量化融合进卷积/激活/归一化内核，且在分组共享键（如 Mamba-2）下于寄存器内完成头特定衰减加权，避免物化膨胀的浮点张量。对于 SSDi8 流水线，LinQuant 将 $\bm{R}_{QK}$ 与 $\bm{D}_{QK}$ 直接融合进其操作数准备阶段，实现了零延迟增加的精度提升。

### 损失函数 / 训练策略
LinQuant 属于纯训练后量化（PTQ）方法，无需重新训练或微调模型权重。量化采用对称静态缩放，尺度与对角缩放参数在少量无标签校准窗口上通过激活最大绝对值统计得到（受控实验用 8 条 2048-token 的 WikiText-2 训练窗口，生产混合模型用 8 条 Pile 验证窗口，SSDi8 管线用 512 条 Pile 序列并配合 128 条 WikiText-2 样本做 GPTQ 权重对齐）。各不变性组合与超参（$\kappa \in \{1/4, 1/2, 3/4, 1\}$、$\eta \in \{0, 1/4, 1/2, 3/4, 1\}$ 等）在独立的留出校准集上按最小交叉熵自动筛选，并在生产部署中排除含核内逆旋转的规范基存储以确保无额外延迟。

## 实验关键数据

### 主实验
在生产级混合模型（仅量化递推部分，静态逐头键/逐通道值尺，INT8 核函数）与 Mamba-2/Nemotron-H 的 W4A8 SSDi8 完整流水线上，LinQuant 在 WikiText-2 测试集（序列长度 2048）上的困惑度对比如下：

| 模型 | 递推架构 | 量化场景 | FP16 / BF16 | W4A16 参考 | 基线（Naive INT8 / SSDi8） | LinQuant | 误差恢复率 | 选中不变性 |
|------|----------|----------|-------------|------------|----------------------------|----------|------------|------------|
| Nemotron-H Base | Mamba-2 | 仅递推 INT8 | 6.035 | - | 6.162 | **6.054** | 85% | 1–4 |
| Nemotron-H Reasoning | Mamba-2 | 仅递推 INT8 | 8.429 | - | 8.723 | **8.471** | 86% | 1, 5 |
| Qwen3.5-4B | Gated DeltaNet | 仅递推 INT8 | 8.056 | - | 8.114 | **8.066** | 82% | 3, 4 |
| Qwen3.5-9B | Gated DeltaNet | 仅递推 INT8 | 6.983 | - | 7.029 | **6.990** | 84% | 3, 4 |
| Kimi Linear 48B | KDA | 仅递推 INT8 | 5.519 | - | 5.551 | **5.530** | 65% | 3, 4 |
| Mamba-2 1.3B | Mamba-2 | W4A8 (SSDi8) | 10.420 | 10.717 | 10.928 | **10.849** | 37% | 1, 2 |
| Mamba-2 2.7B | Mamba-2 | W4A8 (SSDi8) | 9.060 | 9.286 | 9.441 | **9.383** | 37% | 1, 2 |
| Mamba-2 8B | Mamba-2 | W4A8 (SSDi8) | 7.250 | 7.380 | 7.620 | **7.435** | 77% | 1, 2 |
| Nemotron-H Base | Mamba-2 | W4A8 (SSDi8) | 6.030 | 6.089 | 6.338 | **6.178** | 64% | 1, 2 |
| Nemotron-H Reasoning | Mamba-2 | W4A8 (SSDi8) | 8.423 | 8.511 | 8.921 | **8.650** | 66% | 1, 2 |

在 RTX A5000（$T=2048$）上从投影输出到递推结束的端到端混合器段测速中，LinQuant INT8 核函数相比 FLA BF16 分别在 Nemotron-H（Mamba-2）、Qwen3.5（GDN）和 Kimi Linear（KDA）形状下取得最高 **2.03×**、**1.59×** 和 **1.34×** 的加速；打包 INT4 核函数进一步提升至 2.08×、1.61× 和 1.37×。在 Nemotron-H Base 的长上下文 RULER 检索任务中，集成 LinQuant 的 SSDi8 在 4k 上下文下将平均准确率从 93.0% 提升至 **98.0%**，在 8k 上下文下从 71.0% 大幅恢复至 **91.2%**（接近 FP16 的 98.1%）。

### 消融实验
下表汇总了五款预训练混合模型上各单项不变性与关键组合对朴素 INT8 困惑度差距的恢复比例（%），清晰揭示了不同递推结构与通道分布下的交互效应：

| 变换配置 | Nemotron-H Base | Nemotron-H Reas. | Qwen3.5-4B | Qwen3.5-9B | Kimi 48B | 说明 |
|----------|-----------------|------------------|------------|------------|----------|------|
| (1) $\bm{R}_{QK}$ | 36% | 79% | -18% | -26% | - | Mamba-2 收益最大；带 QK 归一化的 GDN 单独旋转反而变差 |
| (2) $\bm{D}_{QK}$ ($\kappa=1/2$) | -22% | -15% | - | - | - | 单独使用受损，仅在与 $\bm{R}_{QK}$ 配合时有效 |
| (3) $\bm{R}_V$（旋转基存储） | 发散 | 发散 | 57% | -1% | 64% | 值通道极度不均时（NH）直接旋转会放大噪声导致发散 |
| (4) $\bm{D}_V$ | 0% | 0% | -1% | 1% | -4% | 逐通道值尺下单独对角缩放会被量化尺吸收 |
| (7) 写入门移至键侧 ($\sigma=0$) | - | - | 23% | 24% | - | 在 Qwen3.5 上单独生效，但叠加值轴组合后无额外增益 |
| $\bm{R}_V \bm{D}_V$（旋转基，$\kappa=1/2$） | 24% | 52% | 84% | **84%** | **65%** | 先缩放均衡再旋转，彻底消除发散并在 GDN/KDA 上拿满收益 |
| $\bm{R}_{QK} + \bm{D}_{QK} + \bm{R}_V \bm{D}_V$ | **85%** | 95% | - | - | - | Mamba-2 上键轴与值轴组合协同恢复大部分损失 |
| $\bm{R}_{QK} + \eta=0$（键侧衰减） | 31% | **86%** | - | - | - | 留出集上 Nemotron-H Reasoning 选中的无额外开销配置 |

### 关键发现
- **组合效应大于单项叠加，且存在强协同**：在逐通道值量化下，$\bm{D}_V$ 单独完全无效，$\bm{R}_V$ 在通道极度失衡的模型（如 Nemotron-H 的 Top-4 通道占 75% 能量）上甚至直接发散；但先 $\bm{D}_V$ 再 $\bm{R}_V$ 却能在 Qwen3.5 上恢复 82%–84% 的损失，并在 Nemotron-H 上与键轴变换协同达到 85%–99% 的恢复率。
- **粗粒度量化与低比特下不变性价值剧增**：在 340M/1.3B 受控实验中，当值尺从逐通道粗化到逐张量 $\langle T, T \rangle$ 时，朴素 INT6/INT4 量化在 DeltaNet 与线性注意力上严重崩溃（如 1.3B `LA+β` INT4 困惑度飙升至 4185.7），而 LinQuant 组合能将其拉回 44.9；在预训练 Nemotron-H 上，朴素 INT4 困惑度崩溃至 6184 / 56297，键轴变换 $\bm{R}_{QK} + \bm{D}_{QK}$ 能稳健恢复至 7.367 / 9.785。
- **算子融合决定实际加速上限**：将值轴旋转拆成独立内核会彻底抵消 GDN 在大 batch 下的 INT8 加速（降至 0.92×），而融合进卷积与 RMSNorm 后可保持 1.06×–1.22× 的净加速；同时，Delta-rule 块准备阶段的浮点 Gram 与三角求解占去 FLA 约 1/3（GDN）至 1/2（KDA）耗时，且强行量化该阶段反而因串行回代和重定量化变慢（1.04×–1.86×），因此保留浮点块准备是精度与速度的最优折中。

## 亮点与洞察
- **对线性递推不变性设计空间的完整代数刻画**：本文不是针对单一模型的经验修补，而是从统一递推方程出发，用一张清晰的适用性表厘清了标量衰减、对角衰减、Delta-rule 分别允许和禁止哪些基变换与因子吸收，为后续低精度 RNN/SSM 算子设计提供了系统坐标系。
- **「先缩放后旋转」解决逐通道量化下的噪声反灌**：作者用简洁的均匀舍入噪声模型证明了通道范围不均衡指标 $I = \overline{p^2}\cdot\overline{p^{-2}}$ 越大，直接旋转越会把大通道误差灌进小通道，而 $\bm{D}_V$ 预处理能将 $I$ 压平至 1，这一机理完全适用于其他带逐通道激活量化与旋转的架构。
- **硬件感知的核内优化与零拷贝吸收**：在 Mamba-2 分组共享键的场景下，通过寄存器内动态施加头特定衰减避免物化膨胀张量；同时结合算子融合，把理论上的等价变换变成不增延迟的生产级 Triton 内核，并顺利即插即用到已有 SSDi8 管线中。

## 局限与展望
- **INT4 精度仍未追平 INT8**：尽管打包 INT4 核函数带来了进一步提速与一半的操作数显存节省，但在预训练混合模型上（如 Qwen3.5-4B INT4 困惑度 9.907 vs INT8 8.066、Kimi Linear 48B 8.033 vs 5.530），INT4 仍存在明显精度落差，且 H100 上缺乏原生 4-bit 整数乘加指令支持。
- **对角衰减吸收几乎无收益且 KDA 收益偏低**：由于对角衰减中最慢通道接近 1，提取标量因子几乎搬移不了衰减量，而选用更小分位数又会导致剩余因子大于 1 引发数值爆炸；同时对角衰减限制了全局键轴旋转，导致 Kimi Linear（KDA）在 INT4 下的恢复率仅为 9%。
- **未覆盖 FP8/FP4 与端到端解码阶段**：本文核函数聚焦于整数预填充与静态校准，尚未将七种不变性拓展至 Hopper/Blackwell 架构上的原生 FP8/FP4 浮点格式，也未在生产混合模型上做全模型（投影 + 递推 + 注意力）联合低精度评测与自回归缓存解码测试。

## 相关工作与启发
- **vs QuaRot / SpinQuant / SmoothQuant**：这些方法面向 Softmax Transformer，主要在残差流与注意力 QKV 上做旋转或缩放；LinQuant 将基变换拓展至带跨块状态的线性递推，揭示了衰减交换性与 Delta-rule 擦除项带来的新约束，并新增了核内衰减/写入因子吸收这一独有维度。
- **vs MambaQuant / Quamba2**：二者主要聚焦 Mamba 系列的线性投影层与扫描读出，借助与混合器无关的旋转和方差对齐降低误差；LinQuant 则深入分块并行递推核内部，系统覆盖 Mamba-2、GLA、DeltaNet、GDN 与 KDA 六大递推家族，并可与投影层旋转互补结合。
- **vs SSDi8**：SSDi8 针对 Mamba-2 设计了固定采用值侧衰减吸收的 INT8 分块流水线；LinQuant 指出 SSDi8 只是标量衰减吸收族的 $\eta=1$ 端点，并通过向其操作数准备阶段无痛注入 $\bm{R}_{QK}$ 与 $\bm{D}_{QK}$，在同等预填充延迟下进一步将 Mamba-2 8B 和 Nemotron-H 的困惑度差距缩减 64%–77%，并大幅改善长上下文检索能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统梳理线性递推的七种功能不变性及其代数适用边界，精准切中后 Transformer 时代低精度递推的空白。
- 实验充分度: ⭐⭐⭐⭐⭐ 兼顾 340M/1.3B 受控混合器家族与 Nemotron-H、Qwen3.5、Kimi Linear 三大生产级混合模型，涵盖精度、长上下文检索与真实 GPU 核函数测速。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨、机理分析透彻（尤其是 $\bm{R}_V\bm{D}_V$ 噪声模型与衰减吸收分析），图表与附录消融极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 开源 Triton INT8/INT4 核函数并可直接增强现有 SSDi8 管线，对混合大语言模型的高效推理部署具有极高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[ICLR 2027\] On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)
- [\[ICLR 2026\] STaMP: Sequence Transformation and Mixed Precision for Low-Precision Activation Quantization](../../ICLR2026/model_compression/stamp_sequence_transformation_and_mixed_precision_for_low-precision_activation_q.md)
- [\[ICLR 2026\] LLM DNA: Tracing Model Evolution via Functional Representations](../../ICLR2026/model_compression/llm_dna_tracing_model_evolution_via_functional_representations.md)
- [\[ICLR 2026\] WSVD: Weighted Low-Rank Approximation for Fast and Efficient Execution of Low-Precision Vision-Language Models](../../ICLR2026/model_compression/wsvd_weighted_low-rank_approximation_for_fast_and_efficient_execution_of_low-pre.md)

</div>

<!-- RELATED:END -->
