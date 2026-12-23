---
title: >-
  [论文解读] XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization
description: >-
  [ICLR 2027][模型压缩][模型量化] 本文面向大语言模型极低比特权重量化，提出硬件友好的 XOR-Trellis FP4 反量化器与基于 LDL 分解对角曲率的无 Hadamard 旋转 Viterbi 路径优化，在约 2.25 bit 下实现了极简并行反量化并超越带旋转的 QTIP/YAQA/LLVQ 基线。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "模型量化"
  - "网格编码量化"
  - "无旋转量化"
  - "二阶曲率感知"
  - "FP4 反量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization

**会议**: ICLR 2027  
**arXiv**: [2610.00432](https://arxiv.org/abs/2610.00432)  
**OpenReview**: [https://openreview.net/forum?id=bITW1JwxpG](https://openreview.net/forum?id=bITW1JwxpG)  
**领域**: 模型压缩  
**关键词**: 模型量化, 网格编码量化, 无旋转量化, 二阶曲率感知, FP4 反量化  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/](https://papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/)  

## 一句话总结
本文面向大语言模型极低比特权重量化，提出硬件友好的 XOR-Trellis FP4 反量化器与基于 LDL 分解对角曲率的无 Hadamard 旋转 Viterbi 路径优化，在约 2.25 bit 下实现了极简并行反量化并超越带旋转的 QTIP/YAQA/LLVQ 基线。

## 研究背景与动机
大语言模型（LLM）自回归解码高度受限于显存带宽，仅权重的训练后量化（PTQ）是核心加速手段。在 2 bit 左右的极低位宽下，传统标量量化精度崩塌，矢量量化（VQ）虽能联合编码多维权重，但其码本随维度呈指数爆炸。网格编码量化（TCQ）借助有限状态机将相邻权重的量化决策耦合起来，只需存储低比特状态转移即可获得高维整形收益；代表性方法 QTIP 已经将 TCQ 成功引入 LLM 压缩。

然而，高维网格量化落地时面临两重硬伤。一方面，推理阶段必须把压缩转移实时还原为数值权重，若反量化速度跟不上现代 GPU/NPU 的并行权重吞吐，计算开销反而会抵消带宽红利——例如 QTIP 的 3INST 计算式解码器每个权重都需要多条 32 位加减、位运算与 FP16 加法，等效约 3.3 万至 5.5 万个逻辑门，难以大规模并行复制。另一方面，QTIP、QuaRot、SpinQuant 等主流方案高度依赖随机 Hadamard 变换（RHT）或学习旋转来打散异常值、均匀化敏感度，一旦无法吸收到相邻算子中，就会带来额外的在线旋转延迟。

作者敏锐地发现，网格量化对 RHT 的依赖并非表示本身的固有缺陷，而是源于外层二阶量化与内层离散搜索之间的**目标失配**：LDLQ 利用近似 Hessian 的 $H=LDL^\top$ 分解来衡量不同维度的误差代价，但传统 Viterbi 路径搜索却用各向同性的欧氏距离来打分；RHT 只是通过混洗坐标把敏感度拉平，从而掩盖了这一失配。**核心 idea：离线阶段直接把 LDL 分解暴露的残差对角曲率 $D$ 注入 Viterbi 分支代价并结合块能量排序，在原始坐标系下实现无需 Hadamard 旋转的曲率感知搜索；在线阶段则用浅层掩码奇偶校验（约 14 个 XOR2 门）配合 4 个最优交错 FP4 局部调色板完成超低复杂度并行反量化。**

## 方法详解

### 整体框架
XOR-Trellis 是一套算法与硬件协同设计的极低比特仅权重量化管线，将「离线模型感知优化」与「在线极简反量化」彻底解耦。离线压缩时，系统先按 Hessian 块能量对特征维度重排并做 LDLQ 误差反馈，再在原始坐标系下用对角曲率加权的 Viterbi 搜索确定 2-bit 网格转移序列，输出约 2.25 bit/权重的压缩表示（2-bit 转移加每 32 权重一个 E5M3 分组缩放因子）；在线推理时，硬件仅需通过极浅的 XOR 组合逻辑与固定 $4\times 4$ FP4 查表即可高并行度重构权重，无需存储任何 Hessian 信息或执行在线 Hadamard 旋转。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始权重 W 与激活 Hessian H"] --> B["能量排序 LDLQ<br/>按块能量降序重排与 LDL 分解"]
    B --> C["曲率感知 Viterbi 路径搜索<br/>以 D 对角加权搜索最优 2-bit 路径"]
    C --> D["离线压缩产出<br/>2-bit 网格序列 + 组内 E5M3 缩放"]
    D --> E["XOR-Trellis FP4 反量化器<br/>掩码奇偶校验 + 分支置换 + 4×4 查表"]
    E --> F["并行重构 FP4 权重"]
```

### 关键设计

**1. 能量排序 LDLQ：按曲率敏感度优先量化并留出补偿空间**

在无旋转的原始坐标系中，不同特征块的激活曲率差异极大。如果按默认列序依次做 LDLQ 量化，低敏感块先累积的误差可能污染高敏感块，或者高敏感块排在末尾导致没有后续维度通过三角因子 $L$ 来补偿其量化残差。

本文直接利用 Hessian 对角信息，对每个特征块 $\mathcal{B}_b$ 定义块能量为该块对应子矩阵的迹：

$$E_b = \operatorname{tr}(H_{\mathcal{B}_b, \mathcal{B}_b}) = \sum_{i \in \mathcal{B}_b} H_{ii}$$

量化前按 $E_b$ 降序对权重列与 Hessian 做一致置换，使最敏感的特征块最先进入 LDLQ 递归，随后再由后续较不敏感的块借助 $L$ 的顺序误差反馈吸收其残差；量化完成后再恢复原始列顺序。这一步完全离线执行，不增加额外存储位宽，也不改动推理端解码逻辑。

**2. 曲率感知 Viterbi 路径搜索：在原始坐标系下消除二阶目标与离散搜索的失配**

外层二阶 PTQ 最小化的局部代理目标为 $e^\top H e$，经 $H = LDL^\top$ 分解后等价于 $(L^\top e)^\top D (L^\top e)$：三角矩阵 $L$ 负责刻画跨维度误差耦合（已由 LDLQ 顺序反馈利用），而对角矩阵 $D$ 度量耦合消除后各维度的残差敏感度。传统网格量化却用无权欧氏距离 $\sum_i (z_i - \hat{z}_i(\pi))^2$ 做 Viterbi 路径选择，相当于把 $D$ 近似为单位阵。作者从理论上证明，欧氏最优路径在对角曲率目标下的次优上界受对角各向异性 $\kappa_D = d_{\max}/d_{\min}$ 控制；当去掉 RHT 后，$D$ 的各向异性显著放大，各向同性搜索会严重错排候选路径。

为此，本文保留 LDLQ 调整后的目标值 $z_i$、网格拓扑与解码映射，仅将 Viterbi 分支代价替换为对角曲率加权形式：

$$\pi_D \in \arg\min_{\pi} \sum_i D_{ii}\bigl(z_i - \hat{z}_i(\pi)\bigr)^2$$

由于该目标仍沿网格步长保持可加性，标准 Viterbi 动态规划递推、状态空间规模与渐近复杂度均不变，且 $D_{ii}$ 仅在离线搜索时乘到平方残差上，完全不写入模型比特流。需要指出的是，当启用 RHT 时，旋转已使残差曲率近似各向同性且改变了块内耦合结构，此时无权欧氏度量反而更优；因此曲率加权专为无旋转场景设计。

**3. XOR-Trellis FP4 反量化器：用浅层异或逻辑与局部最优调色板实现超低复杂度并行重构**

在 $K=2$ 的 16 位移位网格中，当前状态由 14 位滑动历史 $h$ 与当前 2 位分支 $b \in \{0,1,2,3\}$ 构成，名义上对应 $2^{16}=65{,}536$ 种状态。若直接存大查表会带来存储开销，若用 QTIP-3INST 这类算术哈希又会在推理期形成算力瓶颈。此外，随机映射常导致同一历史下的 4 条分支落入重复或过近的数值，白白浪费 Viterbi 的局部搜索自由度。

本文面向原生硬件支持的 FP4（E2M1）格式，先将 16 个有序 FP4 载荷按排序秩模 4 交错划分为 4 个互不相交的局部调色板：$P_0=[-6,-1.5,0,2]$、$P_1=[-4,-1,0.5,3]$、$P_2=[-3,-0.5,1,4]$、$P_3=[-2,0,1.5,6]$。作者证明在均匀调色板与标量平方误差假设下，这种秩交错划分对任意实数目标均达到单步逐点最优，且取得所有划分中可能的最大组内最小间距 1.5，确保每个历史都暴露 4 个跨越正负与零点的显著不同候选值。随后，对 14 位历史 $h$ 用 4 个固定二进制掩码 `{0x1089, 0x2112, 0x0A24, 0x2441}` 做奇偶异或规约得到 $p_0,p_1,q_0,q_1$，前两位选择调色板，后两位对当前分支做异或置换：

$$p = p_0 \mid (p_1 \ll 1), \qquad b' = b \oplus (q_0 \mid (q_1 \ll 1)), \qquad \hat{w} = P_p[b']$$

论文还基于 $\mathbb{F}_2$ 上的二元秩条件筛选掩码以排除短窗口退化约束。穷举全部 65,536 个状态表明，全部 16 个状态位均有效参与映射，相邻转移的有符号相关性与绝对值相关性均严格为 0.000000。硬件上，查表前的奇偶校验与置换仅需约 14 个二输入异或门（XOR2）外加极小的固定 $4\times 4$ 查表，极易在计算单元旁大规模复制以匹配高吞吐权重消费速率。

### 一个完整示例
以一步网格搜索与解码为例：离线搜索时，若相邻两个候选残差幅度相同（$|e_i|=|e_j|=0.1$），但维度 $i$ 的对角曲率满足 $D_{ii}=8 D_{jj}$，传统欧氏 Viterbi 会给出相同代价值，而曲率感知 Viterbi 会把维度 $i$ 的分支代价放大 8 倍，迫使路径优先消耗离散表示能力去保护更敏感的维度。

在线反量化时，假设当前 16 位状态拆出 14 位历史 $h$ 与 2 位分支 $b=2$（二进制 `10`）。硬件并行对 $h$ 与 4 个掩码按位与后做异或奇偶规约：若得到 $(p_0,p_1)=(1,0)$、$(q_0,q_1)=(1,1)$，则选中调色板 $P_1=[-4,-1,0.5,3]$，分支索引经异或置换变为 $b'=2 \oplus 3 = 1$，最终直接查固定 $4\times 4$ 表输出 FP4 数值 $-1.0$，再乘以该 32 权重分组共享的 E5M3 缩放因子即可送入矩阵乘单元。

## 实验关键数据

### 主实验
实验统一在约 2.25 bit/权重（$L/K/V=16/2/1$，32 权重共享一个 E5M3 缩放因子，384 条 RedPajama 校准序列，无任何微调）下评测 WikiText-2（WT2）、C4 困惑度（PPL）及 5 项零样本任务平均准确率（ArcC、ArcE、BoolQ、HSwag、PiQA）。

| 模型 | 方法 | 旋转 | WT2 PPL ↓ | C4 PPL ↓ | 0-Shot Avg. (%) ↑ |
|------|------|------|-----------|----------|-------------------|
| Llama-3.1-8B | BF16 | – | 5.84 | 8.43 | 71.03 |
| Llama-3.1-8B | QTIP-3INST | Hadamard | 8.48 | 11.93 | 63.82 |
| Llama-3.1-8B | XOR-Trellis | Hadamard | 8.10 | 11.45 | 63.74 |
| Llama-3.1-8B | XOR-Trellis | None | 8.69 | 12.23 | 61.82 |
| Llama-3.1-8B | XOR-Trellis + D-weighted | None | 8.06 | 11.40 | 64.12 |
| Llama-3.1-8B | XOR-Trellis + D-weighted + 能量排序 | None | **8.00** | **11.34** | **64.90** |
| Llama-3.1-8B-Instruct | BF16 | – | 7.22 | 10.44 | 71.32 |
| Llama-3.1-8B-Instruct | QTIP-3INST | Hadamard | 10.57 | 14.92 | 66.17 |
| Llama-3.1-8B-Instruct | XOR-Trellis + D-weighted | None | **9.64** | **13.66** | 65.99 |
| Llama-3.1-8B-Instruct | XOR-Trellis + D-weighted + 能量排序 | None | 9.73 | 13.70 | **66.76** |
| Llama-3.1-70B-Instruct | BF16 | – | 3.52 | 6.46 | 80.63 |
| Llama-3.1-70B-Instruct | QTIP-3INST | Hadamard | 6.31 | 8.02 | 77.96 |
| Llama-3.1-70B-Instruct | XOR-Trellis + D-weighted | None | 5.62 | 7.58 | **78.43** |
| Llama-3.1-70B-Instruct | XOR-Trellis + D-weighted + 能量排序 | None | **5.52** | **7.41** | 77.94 |

在与其他前沿低比特方法的对比中（YAQA 采用相同双侧 YAQA-2S Hessian，LLVQ 在 Llama-2-7B 上对比），无旋转的 XOR-Trellis + D-weighted 同样全面领先：

| 基准场景 | 方法 | 旋转 | WT2 PPL ↓ | C4 PPL ↓ | 0-Shot Avg. (%) ↑ |
|----------|------|------|-----------|----------|-------------------|
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST | Hadamard | 9.57 | 13.75 | 66.85 |
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST | None | 15511.81 | 8986.10 | 32.93 |
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST + D-weighted | None | 6500.82 | 3745.74 | 32.75 |
| Llama-3.1-8B-Instruct (YAQA-2S) | XOR-Trellis | None | 9.61 | 13.63 | 66.48 |
| Llama-3.1-8B-Instruct (YAQA-2S) | XOR-Trellis + D-weighted | None | **8.96** | 12.90 | **67.98** |
| Llama-2-7B | QTIP-3INST | Hadamard | 6.95 | – | 59.73 |
| Llama-2-7B | LLVQ (shape-gain, 2-bit gain) | None | 7.27 | – | – |
| Llama-2-7B | LLVQ (shape-gain, 2-bit gain) | Input+Output | 6.83 | – | 60.64 |
| Llama-2-7B | LLVQ (shape-gain, 0-bit gain) | Input+Output | 6.48 | – | – |
| Llama-2-7B | XOR-Trellis + D-weighted | None | **6.41** | – | **61.75** |

### 消融实验
下表汇总了 Llama-3.1-8B 上旋转与曲率加权的交互消融、硬件复杂度对比以及全模型 224 个投影矩阵的各向异性机制验证：

| 配置 / 对比维度 | 关键指标 | 说明 |
|-----------------|----------|------|
| XOR-Trellis (无旋转，无 D 加权) | WT2 PPL 8.69 / Avg. 61.82% | 直接移除 Hadamard 后退化明显 |
| XOR-Trellis (无旋转 + D 加权) | WT2 PPL 8.06 / Avg. 64.12% | 相比无加权降 0.63 PPL，已超越带旋转版本 |
| XOR-Trellis (无旋转 + D 加权 + 能量排序) | WT2 PPL 8.00 / Avg. 64.90% | 进一步降 0.06 PPL、涨 0.78% 准确率 |
| XOR-Trellis (Hadamard，无 D 加权) | WT2 PPL 8.10 / Avg. 63.74% | 带旋转时无权欧氏度量表现良好 |
| XOR-Trellis (Hadamard + D 加权) | WT2 PPL 8.20 | 旋转后叠加 D 加权反而变差，印证二者定位不同 |
| QTIP-3INST 反量化硬件代价 | ~33–55k 逻辑门等效 / 权重 | 含约 12 次 32 位加减 + 1 次 FP16 加法 |
| XOR-Trellis 反量化硬件代价 | ~14 个 XOR2 门 + 4×4 LUT | N3P 工艺下 512 权重/周期仅占 $1{,}917\,\mu\mathrm{m}^2$ |

### 关键发现
- **对角曲率加权是无旋转恢复的核心贡献**：在 Llama-3.1、Llama-3.2、Llama-2、Qwen3-8B 和 Mistral-7B 上，直接移除 RHT 会导致明显掉点（例如 Llama-3.2-1B-Instruct 上 WT2 PPL 从 22.89 飙升至 30.04），但加入 D 加权后几乎全部拉回并超越带旋转的 QTIP-3INST。
- **解码器与曲率加权高度互补**：在 YAQA-2S 实验中，去掉旋转后 YAQA-3INST 直接崩塌（PPL 达 15511.81），即使加上 D 加权仍高达 6500.82；而 XOR-Trellis 凭借局部多样的 FP4 调色板在无旋转下就保持稳定（9.61），叠加 D 加权后进一步降到 8.96。
- **各向异性统计验证了作用机理**：对 Llama-3.1-8B 全部 224 个投影矩阵统计稳健对角各向异性 $A_D = P_{95}(D_{ii})/P_5(D_{ii})$，发现 $\log A_D$ 与无旋转 D 加权收益（Spearman $\rho=0.545$）及传统 RHT 收益（$\rho=0.629$）均呈显著正相关；但 D 加权在全部 224 个矩阵上均优于无旋转基线的同时，与传统 RHT 的直接胜负呈负相关（$\rho=-0.291$），说明对角近似无法完全替代 RHT 对非对角耦合的重分布。
- **能量排序多数正向但并非处处单调**：能量排序在 Llama-3.1-8B、70B、Llama-3.2-1B、Qwen3-8B 和 Mistral-7B 上带来进一步收益，但在 Llama-3.1-8B-Instruct（PPL 9.64 → 9.73，但平均准确率从 65.99% 升至 66.76%）和 Llama-3.2-3B-Instruct 上略有 PPL 回升。

## 亮点与洞察
- **局部调色板几何优先于全局直方图**：传统思路常只关注码本整体的符号分布，本文指出 2-bit 网格每步只暴露 4 个局部候选，若局部出现重复或过近值就会浪费一半分支自由度。通过秩模 4 交错构造 FP4 调色板并证明其单步逐点最优性，把有限比特的局部搜索效率压榨到极致。
- **重新诠释 Hadamard 旋转的隐性作用**：多数工作把 RHT 仅仅理解为「压制权重异常值」，本文揭示了它在网格量化中的另一重角色——拉平 Hessian 对角敏感度，从而掩盖二阶量化与欧氏 Viterbi 之间的度量失配。由此自然导出零在线开销的 $D_{ii}$ 加权替代方案，洞察非常深刻。
- **极致的软硬件解耦与可迁移性**：把所有曲率感知计算留在离线阶段，让在线解码退化为 14 个异或门加微型查表，不仅适用于 FP4（E2M1），作者在脚注中也展示了扩展到 FP8（E4M3，16 调色板）的初步正向结果，该范式可直接迁移至其他块缩放低精度格式（如 MXFP4/NVFP4）及硬件加速器。

## 局限与展望
- **仅建模对角曲率，忽略块内非对角耦合**：作者在附录 E 中坦承，对角加权无法捕捉残余的非对角相关性；例如 Llama-3.1-8B 的第 0 层 O 投影虽有极高各向异性（$\log A_D=4.96$），但带 RHT 的传统方案仍明显优于无旋转对角加权。未来可探索轻量块对角或低秩修正。
- **组内异常值导致的缩放压缩问题仍在**：无旋转域下，每 32 权重的共享 E5M3 缩放仍易被个别异常值主导，把大量小权重挤向零附近；结合少量异常值通道保护或自适应分组缩放有望进一步缩小与 BF16 的差距。
- **缺少端到端实际硬件推理吞吐基准与微调后结果**：论文给出了 N3P 标准单元综合面积（$1{,}917\,\mu\mathrm{m}^2$）与门级估算，但尚未报告真实 GPU/NPU 上的端到端 token/s 加速比，也未测试与 PV-Tuning 等微调手段结合的上限。

## 相关工作与启发
- **vs QTIP**：QTIP 将移位网格编码量化引入 LLM，但依赖在线/离线 RHT 消相干处理，且 3INST 计算式解码器门数庞大；XOR-Trellis 改用约 14 门异或加 $4\times 4$ FP4 调色板大幅削减解码复杂度，并用曲率感知 Viterbi 去除 RHT 依赖，在更低硬件代价下反超其精度。
- **vs YAQA**：YAQA 通过构造更贴近端到端误差的 Kronecker 因子化双侧 Hessian 与自适应舍入来提升量化精度，但在无旋转网格搜索下依然崩塌；本文保持原有 Hessian 与 LDLQ 反馈规则不变，专注修正离散路径搜索的度量与解码映射，二者正交且可直接叠加（实验中叠加 YAQA-2S 后取得 8.96 PPL 的最佳表现）。
- **vs LLVQ**：LLVQ 基于 24 维 Leech 格与球面 GPTQ 推进无旋转低比特量化，但仍需输入/输出旋转才能发挥最佳水平；XOR-Trellis 在完全无旋转设定下于 Llama-2-7B 上取得比 LLVQ 最优旋转配置更低的困惑度与更高的下游准确率。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准定位二阶量化与欧氏 Viterbi 的目标失配，并将秩交错 FP4 调色板、$\mathbb{F}_2$ 秩检验与超浅异或门硬件解码优雅结合。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Llama-2/3.1/3.2、Qwen3、Mistral 多个模型族及 QTIP/YAQA/LLVQ 基线，并配有 224 矩阵的机制统计分析与 N3P 综合面积，但缺少真实芯片端到端推理延迟评测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰、理论推导与直觉并重，附录对局限与反例的讨论诚实克制。
- 价值: ⭐⭐⭐⭐⭐ 为下一代原生支持块缩放 FP4（如 Blackwell/Rubin）的加速器提供了极低成本、免旋转的 ~2 bit 权重量化落地路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Disaggregated Quantization: Specializing LLM Prefill and Decode](disaggregated_quantization_specializing_llm_prefill_and_decode.md)
- [\[ICLR 2026\] Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs](../../ICLR2026/model_compression/towards_quantization-aware_training_for_ultra-low-bit_reasoning_llms.md)
- [\[NeurIPS 2025\] LittleBit: Ultra Low-Bit Quantization via Latent Factorization](../../NeurIPS2025/model_compression/littlebit_ultra_low-bit_quantization_via_latent_factorization.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ICLR 2026\] SERQ: Saliency-Aware Low-Rank Error Reconstruction for LLM Quantization](../../ICLR2026/model_compression/serq_saliency-aware_low-rank_error_reconstruction_for_llm_quantization.md)

</div>

<!-- RELATED:END -->
