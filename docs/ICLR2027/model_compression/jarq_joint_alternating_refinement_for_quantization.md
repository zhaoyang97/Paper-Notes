---
title: >-
  [论文解读] JARQ: Joint Alternating Refinement for Quantization
description: >-
  [ICLR 2027][模型压缩][后训练量化] JARQ 是一种无需反向传播的即插即用后训练量化精修器，它在保持宿主量化器位宽、分组、零点与推理开销完全不变的前提下，交替执行跨组联合缩放因子最小二乘拟合与有界 Babai 多码块更新，在 96 组主实验对比中降低了 90 组困惑度，并将 3-bit RTN 困惑度最高压低 36.2%。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "后训练量化"
  - "分组量化"
  - "混合整数最小二乘"
  - "交替优化"
  - "大语言模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# JARQ: Joint Alternating Refinement for Quantization

**会议**: ICLR 2027  
**arXiv**: [2609.38599](https://arxiv.org/abs/2609.38599)  
**代码**: [https://github.com/Euphoria040201/JARQ](https://github.com/Euphoria040201/JARQ)  
**领域**: 模型压缩  
**关键词**: 后训练量化, 分组量化, 混合整数最小二乘, 交替优化, 大语言模型  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/](https://papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/)  

## 一句话总结
JARQ 是一种无需反向传播的即插即用后训练量化精修器，它在保持宿主量化器位宽、分组、零点与推理开销完全不变的前提下，交替执行跨组联合缩放因子最小二乘拟合与有界 Babai 多码块更新，在 96 组主实验对比中降低了 90 组困惑度，并将 3-bit RTN 困惑度最高压低 36.2%。

## 研究背景与动机
分组后训练量化（PTQ）是降低大语言模型部署成本的主流手段：在 3-bit 或 4-bit 设定下，每个权重被表示为分组缩放因子（scale）所定义均匀网格上的整数码（code）。无论是直接四舍五入的 RTN、沿固定网格做逐维误差补偿的 GPTQ、通过激活感知缩放后取整的 AWQ，还是用梯度下降学习截断阈值再取整的 OmniQuant，这些主流方法都有一个共同的盲区——最终生成的量化网格从未针对落地后的整数码重新拟合，而这些整数码也不会在更新后的网格上被重新审视。

作者指出，把网格锁死会同时触发三个相互缠绕的误差来源：其一是**网格陈旧（grid staleness）**，最优网格本身依赖于整数码，一旦整数码变动，原先的缩放因子就不再最优，而在新网格上原本最优的整数码也会随之改变；其二是**跨组耦合（cross-group coupling）**，同一输出通道内不同分组的权重会乘以高度相关的输入激活，彼此的输出误差在线性层叠加，因此逐组独立拟合缩放因子会漏掉跨组交互项；其三是**单码驻点（single-code stationarity）**，由于组内输入坐标存在相关性，往往需要同时改动多个整数码才能抵消彼此的舍入误差，任何单码局部搜索都会卡在次优驻点上。即便如 OJBKQ 这类基于格点解码的方法捕捉了多码协同，它仍是在预先算好的固定网格上搜索。

**核心 idea：将任意分组量化器的精修建模为双线性箱约束混合整数最小二乘（BBMILS）问题，交替执行“跨组联合最小二乘重拟合所有分组缩放因子”与“在当前移动网格上用有界 Babai 最近平面法成块提案组内整数码”，让网格与整数码彼此解锁下降空间。**

## 方法详解

### 整体框架
JARQ 作为即插即用的逐层精修模块，接收任意分组均匀量化器（称为宿主 host）给出的初始状态（缩放因子、整数码与零点）以及前序量化层传播来的校准激活，在不改变位宽、分组划分与零点整数表征的前提下，输出重构误差更低的缩放因子与整数码。整个流程先将带权重正则的层重构目标通过薄 QR 分解压缩为紧致三角系统并缓存各组 QR 因子，随后对每个输出通道独立运行不超过 $K$ 轮的交替迭代：每轮先联合求解该通道全部 $G$ 个分组的缩放因子，再逐组在最新网格上执行有界 Babai 回代提案并仅在严格降低目标时接收，直至达到早停阈值或预算上限后写回精修权重，并将其输出传播给下一层。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["宿主量化层 (S0, Q0, Z)<br/>与量化前缀校准输入"] --> B["BBMILS 重构与 QR 约简<br/>增广矩阵 QR 压缩与分组缓存"]
    B --> C["跨组联合缩放因子拟合<br/>Cholesky 联合求解 G 个组缩放"]
    C --> D["有界 Babai 多码块更新<br/>逐组回代提案与严格降误接收"]
    D --> E["交替精修与单调早停<br/>检查目标降幅 ≤ 1e-5 或达 K 轮"]
    E -->|未收敛且未达上限| C
    E -->|收敛或达预算上限| F["写回精修权重并传播至下一层"]
```

### 关键设计

**1. BBMILS 重构与 QR 约简：统一连续网格与离散编码的压缩求解框架**

现有层重构方法要么只优化连续缩放参数、要么在固定网格上搜索离散码，难以同时利用两者的耦合。JARQ 将单层线性权重 $\mathbf{W}$ 的量化精修直接写为保输出且带权重正则的联合目标：以量化前缀传来的校准输入 $\widetilde{\mathbf{X}}$ 驱动原始权重生成参考输出 $\mathbf{Y}^{\star} = \widetilde{\mathbf{X}}\mathbf{W}$（无需保存全精度激活），同时加入权重偏离惩罚项以约束校准集覆盖不足的方向：

$$\min_{\mathbf{S}\in\mathbb{R}^{G\times d_{\mathrm{out}}},\ \mathbf{Q}\in\mathbb{B}^{d_{\mathrm{in}}\times d_{\mathrm{out}}}} \mathcal{F}(\mathbf{S},\mathbf{Q}) = \|\widetilde{\mathbf{X}}\widehat{\mathbf{W}} - \widetilde{\mathbf{X}}\mathbf{W}\|_F^2 + \nu^2\|\widehat{\mathbf{W}} - \mathbf{W}\|_F^2$$

其中 $\widehat{\mathbf{w}}_j = \mathbf{D}_{\mathbf{s}_j}(\mathbf{q}_j - \mathbf{z}_j)$ 是由连续缩放因子 $\mathbf{s}_j$ 与有界整数码 $\mathbf{q}_j \in \{0,\dots,2^b-1\}^{d_{\mathrm{in}}}$ 相乘得到的双线性箱约束混合整数最小二乘（BBMILS）形式。由于该目标按输出列完全可分，各输出通道可独立精修。为了避免在每轮迭代和每个通道上反复操作庞大的 $(n + d_{\mathrm{in}}) \times d_{\mathrm{in}}$ 增广设计矩阵 $\mathbf{A} = [\widetilde{\mathbf{X}}^\mathsf{T}, \nu\mathbf{I}]^\mathsf{T}$，算法在层预处理阶段先做一次薄 QR 分解 $\mathbf{A} = \mathbf{U}\mathbf{R}$ 并将目标投影为 $\overline{\mathbf{Y}} = \mathbf{U}^\mathsf{T}\mathbf{Y}$（对主目标更可直接取 $\overline{\mathbf{Y}} = \mathbf{R}\mathbf{W}$ 省去投影开销），再对每个分组对应的子矩阵预先做薄 QR 分解 $\mathbf{A}_i = \mathbf{U}_i\mathbf{R}_i$。因为 $\nu > 0$ 保证了 $\mathbf{A}$ 列满秩，所有上三角因子 $\mathbf{R}_i$ 均可逆且可在全部输出通道和全部迭代轮次间复用，把后续求解压缩到维度仅为 $d_{\mathrm{in}}$ 的小矩阵上。

**2. 跨组联合缩放因子拟合：通过联合法方程消除激活相关性导致的跨组误差**

当整数码固定时，分组量化在存储上彼此独立，但在前向输出中各组权重会通过相关输入彼此叠加，目标展开后包含不可忽略的跨组交叉项。如果各组各自为政地独立拟合缩放因子，会在目标上留下与分组子空间相干性平方成正比的误差鸿沟（实测达初始目标的 21%–25%）。

JARQ 在第 $k$ 轮固定上一轮的整数码，将第 $j$ 个输出通道的预测输出改写为 $\mathbf{A}\widehat{\mathbf{w}}_j = \mathbf{B}_j^{(k-1)}\mathbf{s}_j$，其中矩阵 $\mathbf{B}_j^{(k-1)}$ 的第 $i$ 列正是第 $i$ 组去零点后的整数码经过 $\mathbf{A}_i$ 映射得到的向量。此时求解最优的 $G$ 个组缩放因子退化为一个规模极小的实数最小二乘问题，直接用 Cholesky 分解求解 $G \times G$ 法方程：

$$(\mathbf{B}_j^{(k-1)})^\mathsf{T}\mathbf{B}_j^{(k-1)}\mathbf{s}_j^{(k)} = (\mathbf{B}_j^{(k-1)})^\mathsf{T}\mathbf{y}_j$$

对于 4,096 维输入、组大小 128 的常见线性层，$G$ 仅为 32，求解 $32 \times 32$ 线性系统的耗时远低于构造矩阵本身，却能一次性把所有分组之间的激活相关性纳入考量。当 Gram 矩阵接近奇异时，仅在必要时追加 $\lambda_j = 10^{-4}$ 的岭正则稳定分解，常规情况下 $\lambda_j = 0$ 以保持精确最小二乘解。

**3. 有界 Babai 多码块更新：在移动后的新网格上利用上三角回代跳出单码驻点**

缩放因子更新后，量化网格发生移动，原先的整数码往往不再最优。如果只做逐坐标单码翻转，面对强相关的组内输入很容易陷入单码局部最优（Proposition 3.2 证明即使每次翻转后都重拟合最优缩放因子，所有单码邻域仍可能严格变差）。

JARQ 固定最新缩放因子，依次扫描各组 $i = 1,\dots,G$：先从通道目标中减去其余所有组（前序组取本轮新码、后续组取上轮旧码）的最新贡献，得到当前组的条件残差目标 $\mathbf{y}_j^{(i,k)}$；再借用预缓存的组 QR 因子，计算缩放后投影向量 $\mathbf{v} = \mathbf{U}_i^\mathsf{T}\mathbf{y}_j^{(i,k)} / s_{i,j}^{(k)}$，并从高维到低维（$\ell = d_i, \dots, 1$）执行一次有界 Babai 最近平面回代，一次性提出整组整数码：

$$q_\ell^{\mathrm{cand}} = \operatorname{clip}_{\mathbb{B}}\!\left(\operatorname{round}\!\left[z_{i,j} + \frac{v_\ell - \sum_{h=\ell+1}^{d_i} (\mathbf{R}_i)_{\ell h}(q_h^{\mathrm{cand}} - z_{i,j})}{(\mathbf{R}_i)_{\ell\ell}}\right]\right)$$

每一步都将已确定的高维整数码误差即时补偿给尚未舍入的低维坐标，从而在单次三角回代内实现多码协同联动。与 GPTQ 无条件接受每步舍入不同，JARQ 会检验整组提案的条件残差，仅当提案有限且严格小于旧码误差时才予以接受，否则保留原码。

**4. 交替精修与单调早停：确保不劣于宿主的有限步收敛机制**

单靠缩放拟合无法解锁新网格上的更好离散组合，而单靠固定网格上的码搜索不仅收益受限，在强宿主（如 GPTQ）上甚至会因校准过拟合或误差传播抬高困惑度。JARQ 在外层将上述两步交替执行最多 $K$ 轮（主实验统一取 $K=3$），并在每轮缩放更新后监测包含 QR 常数项在内的完整重构目标 $L_j^{(k)}$：从第 2 轮起，一旦相邻两轮缩放更新后的目标相对或绝对降幅不超过 $\tau = 10^{-5}$，该通道即刻早停。

作者在理论上证明了该交替过程的稳健性（Theorem 1 与 Corollary 1）：在精确最小二乘求解（$\lambda_j = 0$）与精确算术下，每次缩放更新和每次码更新都不会增大层重构目标，任何接受码改动的轮次都会使投影目标严格下降；由于整数码空间有限，无预算限制时算法必在有限步内终止于一个“缩放最优且 Babai 稳定”的不动点，且无论预算 $K$ 和早停规则如何，返回的层目标保证不劣于宿主初始状态。此外，优化过程允许缩放因子取负值以扩大搜索自由度，若部署格式要求正缩放因子，可在精修结束后通过 $s'_{i,j} = -s_{i,j}$、$\mathbf{q}'_{i,j} = q_{\max}\mathbf{1} - \mathbf{q}_{i,j}$、$z'_{i,j} = q_{\max} - z_{i,j}$ 做完全等价的无损转换。

### 一个完整示例
以论文 Figure 1 与 Appendix G.3 给出的 2 权重相关分组为例（2-bit 码 $\mathbb{B}=\{0,1,2,3\}$，零点 $z=0$，输入相关系数 $\rho = 0.72$，参考权重 $\mathbf{w}=(0.42, 1.55)^\mathsf{T}$）：

1. **宿主初始状态**：宿主给出缩放因子 $s_0 = 1.2$ 和整数码 $\mathbf{q}_0 = (1, 1)^\mathsf{T}$，重构误差为 $0.338$。穷举 $s_0$ 网格上全部 16 个格点后可知 $(1, 1)^\mathsf{T}$ 已是该固定网格上的全局最优解（次优格点 $(0, 2)^\mathsf{T}$ 误差为 $0.385$），任何固定网格搜索在此都无法寸进。
2. **第 1 轮缩放重拟合**：固定 $\mathbf{q}_0 = (1, 1)^\mathsf{T}$ 求解最小二乘，得到新缩放因子 $s_1 = 0.985$，网格整体收缩，误差直接从 $0.338$ 降至 $0.179$。
3. **第 1 轮 Babai 多码更新**：在新网格 $s_1$ 上做回代，先得 $w_2/s_1 \approx 1.574 \to q_2^+ = 2$，再将第 2 维舍入误差按 $\rho$ 补偿给第 1 维得 $0.119 \to q_1^+ = 0$。提案 $\mathbf{q}^+ = (0, 2)^\mathsf{T}$ 同时改动两个码，误差进一步降到 $0.099 < 0.179$，被严格接收。
4. **第 2 轮收敛**：针对 $(0, 2)^\mathsf{T}$ 再次重拟合缩放因子得 $s_2 = 0.9262$，误差降至 $0.085$（较宿主累计降低 75%）；随后在 $s_2$ 上运行 Babai 提案仍返回 $(0, 2)^\mathsf{T}$，达到缩放最优且 Babai 稳定的不动点并终止。

### 损失函数 / 训练策略
JARQ 完全无需反向传播与梯度优化，核心超参数在全部主实验中保持统一：权重正则强度 $\nu = 0.6$（即目标中权重惩罚系数 $\nu^2 = 0.36$）、最大交替轮次 $K = 3$、早停阈值 $\tau = 10^{-5}$。缩放法方程在 FP32 下进行 Cholesky 求解，仅当 Gram 矩阵最小特征值低于 $r_{\mathrm{cond}} = 10^{-10}$ 倍最大特征值或分解失败时才启用 $\lambda_j = 10^{-4}$ 稳定项；组缩放绝对值低于 FP32 机器精度时跳过该组码更新。论文亦指出，若将参考输出替换为 $\mathbf{Y}^\star(\mu) = (1-\mu)\mathbf{X}\mathbf{W} + \mu\widetilde{\mathbf{X}}\mathbf{W}$（$\mu \in [0, 1]$），可无缝等价于 QEP 的误差传播校正目标，且全部理论保证照常成立（本文实验统一采用 $\mu = 1$ 以隔离精修本身的净增益）。

## 实验关键数据

### 主实验
在 6 个主流模型（Llama-2-7B/13B、Llama-3-8B、Qwen2.5-7B、Qwen3-4B/8B）、4 种宿主量化器（RTN、GPTQ、OmniQuant 仅权重截断、AWQ）和 2 种位宽（W3A16 / W4A16，组大小 $g=128$，128 条 2,048-token WT2 校准样本）共 96 组语言建模对比中，JARQ 降低了 90 组困惑度（WT2 占 46/48，C4 占 44/48）。下表摘录 4 个代表性模型在 W3A16 下的核心结果（Base / +JARQ，越低越好）：

| 模型 | 宿主 | WT2 (Base → +JARQ) | WT2 降幅 | C4 (Base → +JARQ) | C4 降幅 |
|------|------|--------------------|----------|-------------------|---------|
| Llama-2-7B (FP16: 5.47 / 6.97) | RTN | 6.663 → **6.204** | -6.88% | 8.405 → **8.217** | -2.24% |
| Llama-2-7B | GPTQ | 6.083 → **6.014** | -1.13% | 7.990 → **7.979** | -0.14% |
| Llama-2-7B | AWQ | 6.152 → **5.924** | -3.70% | 7.771 → **7.741** | -0.38% |
| Llama-3-8B (FP16: 6.14 / 8.88) | RTN | 12.048 → **8.219** | -31.8% | 16.444 → **12.667** | -23.0% |
| Llama-3-8B | OmniQuant | 8.768 → **7.662** | -12.6% | 12.476 → **11.989** | -3.91% |
| Llama-3-8B | AWQ | 8.039 → **7.491** | -6.82% | 11.539 → 11.591 | +0.45% |
| Qwen2.5-7B (FP16: 6.85 / 10.44) | RTN | 11.954 → **7.625** | -36.2% | 16.054 → **11.916** | -25.8% |
| Qwen2.5-7B | GPTQ | 7.665 → **7.524** | -1.85% | 11.677 → **11.670** | -0.05% |
| Qwen3-8B (FP16: 9.72 / 13.29) | RTN | 13.456 → **10.712** | -20.4% | 17.582 → **15.103** | -14.1% |
| Qwen3-8B | OmniQuant | 11.465 → **10.546** | -8.02% | 15.454 → **14.963** | -3.18% |

在下游五项多选任务（ARC-E、ARC-C、MMLU、WinoGrande、BoolQ）均值上，JARQ 在 24 组配置中提升了 23 组（W3A16 平均 +1.95 分，W4A16 平均 +0.52 分），且在 GSM8K 17 组对比中提升 14 组（最高 +8.56 分）；在 Qwen2.5-32B 与 Qwen3-32B 上同样降低 11/12 组困惑度。此外，JARQ 可直接叠加到 QEP、QuaRot 和 OJBKQ 等前沿量化方法之后，全部设置均取得进一步下降：

| 评测维度 / 兼容宿主 | 模型与位宽 | Base | +JARQ | 变化 |
|---------------------|-----------|------|-------|------|
| 五项多选均值 (%) | Llama-3-8B / RTN W3A16 | 57.07 | **62.41** | +5.34 |
| 五项多选均值 (%) | Qwen3-8B / RTN W3A16 | 64.60 | **70.17** | +5.57 |
| 五项多选均值 (%) | Qwen3-8B / GPTQ W3A16 | 67.83 | **69.99** | +2.16 |
| GSM8K 准确率 (%) | Qwen2.5-7B / OmniQuant W3A16 | 60.05 | **68.61** | +8.56 |
| 兼容 QEP (WT2 PPL) | Qwen3-8B / W3A16 | 11.00 | **10.52** | -4.36% |
| 兼容 QuaRot (WT2 / C4 PPL) | Llama-2-7B / W3A16 | 6.38 / 8.59 | **6.34 / 8.46** | -0.63% / -1.51% |
| 兼容 OJBKQ (WT2 PPL) | Llama-3-8B / W3A16 | 7.96 | **7.65** | -3.89% |

### 消融实验
下表汇总整模型组件消融（WT2 / C4 困惑度，越低越好），对比宿主原样、仅在宿主网格做码更新（Codes only）、仅做一次联合缩放拟合（Scales only）与完整交替精修（Full JARQ）：

| 模型 / 宿主 / 位宽 | Host | Codes only | Scales only | Full JARQ |
|-------------------|------|------------|-------------|-----------|
| Llama-3-8B / RTN / W3A16 | 12.05 / 16.44 | 8.69 / 14.17 | 8.58 / 13.31 | **8.22 / 12.67** |
| Llama-3-8B / GPTQ / W3A16 | **7.62** / 13.24 | 7.71 / 12.32 | 7.78 / 12.63 | 7.65 / **12.01** |
| Qwen3-4B / RTN / W3A16 | 22.45 / 27.01 | 21.20 / 27.08 | 17.97 / 22.32 | **16.19 / 21.62** |
| Qwen3-4B / GPTQ / W3A16 | 15.15 / **18.62** | 15.90 / 18.95 | 15.09 / 18.86 | **15.09** / 18.79 |
| Qwen3-4B / GPTQ / W4A16 | 13.68 / 16.98 | 13.66 / 16.93 | 13.57 / 16.92 | **13.55 / 16.92** |

### 关键发现
- **三个核心机制缺一不可**：层内消融（16 层中位数）显示，逐组独立拟合缩放因子比联合求解留下 20.98%（RTN）和 25.29%（GPTQ）的误差鸿沟；单码搜索收敛后，一次 Babai 提案仍能在 40.14%（RTN）和 13.53%（GPTQ）的组上继续降误（中位改动 30 个与 6 个码）；同等求解时间内，交替移动网格在 16/16 层上完胜固定网格码搜索（留出集误差中位多降 12.32% 与 5.47%）。
- **仅更新码反而可能有害，交替才能稳定受益**：整模型消融中，Full JARQ 在全部 16 组对比中均优于 Scales only，而固定网格上的 Codes only 在 5/16 组对比中抬高了困惑度（尤其在 GPTQ 这类本身已在近似格点上解码的宿主上）。
- **更粗粒度的网格收益越大，且可反超细粒度未精修模型**：在 W3A16 RTN 下，随组大小从 64 增至 128、256，Llama-2-7B 困惑度降幅从 6.0% 增至 6.9%、11.4%，Qwen3-8B 从 15.8% 增至 20.4%、29.5%；$g=256$ 经 JARQ 精修后 WT2 困惑度甚至优于未精修的 $g=64$，同时缩放因子存储量缩减为 1/4。
- **开销温和且与宿主无关**：$K=3$ 在单张 A100 上每块额外增加 53–57 秒（Llama-2-7B）或 36–38 秒（Qwen3-4B），完整精修 32 层的 Llama-2-7B 约需 32 分钟；留出集上 92.9%（7,072/7,616）的线性模块局部误差下降，且不同正则强度 $\nu \in [0, 1]$ 下均稳定优于 RTN 基线。

## 亮点与洞察
- **精准拆解“网格-编码”耦合的三重病灶**：论文没有停留在启发式调参，而是把分组量化遗留的精度损失清晰归因于网格陈旧、跨组耦合和单码驻点，并用构造性反例（Proposition 3.1/3.2）和实测误差鸿沟一一坐实，问题定义极为透彻。
- **经典数值线性代数与格点解码的优雅结合**：先用薄 QR 分解把大样本校准问题压缩到 $d_{\mathrm{in}} \times d_{\mathrm{in}}$，再用 $G \times G$ Cholesky 联合解缩放因子、用预缓存组 QR 因子做有界 Babai 回代，整个求解器零反向传播、低显存（单块约 2.5 GiB），且自带单调下降与不劣于宿主的理论背书。
- **强通用性与零推理代价**：只要宿主输出分组均匀表示（缩放因子、整数码、零点），无论它属于取整、误差补偿、截断优化、Hadamard 旋转还是 Babai–Klein 格点搜索，JARQ 都能作为后处理插件直接提点，且完全不改变推理内核与存储格式，这一思路也容易迁移到视觉 Transformer 或扩散模型的分组权重量化中。

## 局限与展望
- **单调性保证限于逐层目标，无法直接约束跨层误差放大**：Theorem 1 仅保证在当前层校准输入 $\widetilde{\mathbf{X}}$ 上不劣于宿主；层间误差剖析（Appendix D）发现，对已直接优化整块输出的 OmniQuant 宿主，逐层精修有时会抵消其原有的块级补偿（最终块输出误差仅 2/8 改善），且个别早期 `down_proj` 层（如 Llama-2-7B 第 2 块、Qwen3-8B 第 7 块）会放大前序层的微小输入漂移。
- **高比特强宿主上边际收益收窄**：在 W4A16 下面对 GPTQ、AWQ 等强宿主时，困惑度与下游精度提升通常在 0.1%–1% 左右，个别组合（如 Llama-3-8B GPTQ W3A16 的 WT2、Qwen3-8B OmniQuant W3A16 的 ARC-E）出现轻微回退。
- **零点固定与单层目标可进一步扩展**：当前为保持整数零点格式而将 $\mathbf{Z}$ 锁死，且默认未启用前序误差校正；作者指出未来可将 QEP 风格的传播校正目标（$\mu < 1$）直接融入 JARQ 迭代，并探索在整数约束下协同精修零点，或扩展至权重-激活联合量化场景。

## 相关工作与启发
- **vs GPTQ / OJBKQ**：GPTQ 等价于在固定网格上执行单遍无回退的 Babai 最近平面舍入，OJBKQ 在固定预计算网格上引入 Babai–Klein 多码解码；JARQ 的核心突破在于每轮交替重拟合跨组联合缩放因子以移动网格，并采用严格降误接收准则，因此在 OJBKQ 之后叠加 JARQ 仍能继续降低困惑度。
- **vs QuantEase / ADMM-Q**：QuantEase 在固定网格上对整数码做坐标下降，容易受限于单码驻点与网格陈旧；ADMM-Q 虽注意到网格陈旧但仅允许单次网格刷新；JARQ 通过每轮精确联合缩放求解配合整组 Babai 提案，同时解决了跨组耦合与多码协同问题。
- **vs QEP / QuaRot / OmniQuant**：这些方法侧重于重构目标校正（QEP）、激活/权重旋转去离群值（QuaRot）或梯度学习截断范围（OmniQuant），与 JARQ 正交互补——它们负责决定表示空间或初始解，JARQ 则在最终分组网格上联合打磨缩放因子与整数码。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将分组量化精修清晰抽象为 BBMILS 问题，并通过“跨组联合缩放拟合 + 移动网格有界 Babai 提案”的交替框架从理论和实验上打通了三个核心瓶颈。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 个主流模型、32B 大规模验证、4 类基础宿主与 3 类前沿插件兼容、多选与数学生成任务，以及详尽的组件消融和 7,616 组逐层误差剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入极其精准，几何直觉、数学证明、复杂度分析与实验验证环环相扣，几乎没有冗余废话。
- 价值: ⭐⭐⭐⭐⭐ 零反向传播、零推理增量开销、可即插即用提升绝大多数分组量化器（尤其是 3-bit 粗粒度场景），工程实用性与启发意义都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs](../../ICLR2026/model_compression/optimal_brain_restoration_for_joint_quantization_and_sparsification_of_llms.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ICLR 2027\] WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians](waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w.md)
- [\[NeurIPS 2025\] Robust Federated Finetuning of LLMs via Alternating Optimization of LoRA](../../NeurIPS2025/model_compression/robust_federated_finetuning_of_llms_via_alternating_optimization_of_lora.md)
- [\[ICML 2026\] Critique-Guided Distillation for Robust Reasoning via Refinement](../../ICML2026/model_compression/critique-guided_distillation_for_robust_reasoning_via_refinement.md)

</div>

<!-- RELATED:END -->
