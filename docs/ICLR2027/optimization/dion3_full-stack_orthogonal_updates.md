---
title: >-
  [论文解读] Dion3: Full-Stack Orthogonal Updates
description: >-
  [ICLR 2027][优化/理论][正交化优化器] Dion3 通过算法层的 Gram Newton-Schulz 重构、算子层的 CuteDSL 对称 GEMM 核函数、优化器层的分数行子采样与误差反馈、以及系统层的 Megabatch 通信聚合四层协同优化，将大规模模型上 Muon 的优化器步耗时降低最高 6 倍以上，并在 1B–14B 预训练中保持甚至略微优于充分调优的 NorMuon 验证损失。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "正交化优化器"
  - "Muon"
  - "Gram Newton-Schulz"
  - "对称矩阵乘核函数"
  - "分布式训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dion3: Full-Stack Orthogonal Updates

**会议**: ICLR 2027  
**arXiv**: [2608.11612](https://arxiv.org/abs/2608.11612)  
**代码**: [https://github.com/microsoft/dion](https://github.com/microsoft/dion), [https://github.com/Dao-AILab/gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz)  
**领域**: 优化/理论  
**关键词**: 正交化优化器, Muon, Gram Newton-Schulz, 对称矩阵乘核函数, 分布式训练  
**网页版**: [https://papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/](https://papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/)  

## 一句话总结
Dion3 通过算法层的 Gram Newton-Schulz 重构、算子层的 CuteDSL 对称 GEMM 核函数、优化器层的分数行子采样与误差反馈、以及系统层的 Megabatch 通信聚合四层协同优化，将大规模模型上 Muon 的优化器步耗时降低最高 6 倍以上，并在 1B–14B 预训练中保持甚至略微优于充分调优的 NorMuon 验证损失。

## 研究背景与动机
Muon 及其行归一化变体 NorMuon 正迅速成为前沿大语言模型（如 Kimi K2、GLM-5）的优选优化器。与逐元素更新的 AdamW 相比，Muon 通过极分解（polar decomposition）对动量矩阵做谱均衡，能用更少的训练步数达到相同损失。但代价在于每一步都必须执行立方复杂度的 Newton-Schulz 迭代，随着模型隐藏维度增大，单步开销急剧膨胀；在 FSDP 等权重分片场景下，还必须跨卡聚合完整矩阵再做正交化，通信延迟与带宽瓶颈进一步吞噬了收敛步数上的优势。即便在稀疏 MoE 架构中，前反向计算量下降反而抬高了优化器步的相对时间占比，而在 Llama3-70B SFT 等小批量稠密训练场景下，标准 Newton-Schulz 甚至可占去总训练时间的 17%。

现有对 Muon 的扩展方案存在明显局限：Moonshot AI 在 Kimi K2 上的成功高度依赖旧版扁平缓冲区 DP 分片、几乎全稀疏的细粒度 MoE 架构以及流水线与专家并行的精准掩盖，难以作为通用方案推广；而从数学上缩减正交化输入尺寸的 Dion 与 Trion 虽引入了低秩近似与误差反馈，但幂迭代或离散余弦变换子空间构造在分布式分片下实现复杂且通信仍不够精简。与此同时，标准 Newton-Schulz 在计算上存在两大结构性浪费：一是反复在 $n \times m$ 大矩形矩阵上做矩阵乘（5 次迭代需 10 次矩形 GEMM），对现代 Transformer（MLP 纵横比 $\alpha = m/n \ge 4$、细粒度 MoE 或 GQA 更大）极不友好；二是完全无视中间矩阵 $\bm{X}\bm{X}^\top$ 与 $\bm{A}^2$ 的对称性，白白多算了一倍浮点运算。

作者认为，要让正交化优化器像 AdamW 一样在任意架构、规模与并行策略下开箱即用，不能只修补单一环节，而需要打通数学算法、GPU 核函数、优化器更新规则与分布式通信全栈。**核心 idea：将高纵横比矩阵的 Newton-Schulz 迭代转移至小尺寸对称 Gram 矩阵并配以重启稳定与 CuteDSL 对称 GEMM 加速，同时在优化器侧仅抽取部分行做正交化并用误差反馈补偿其余行，最后通过按形状聚合的 Megabatch 通信将分布式同步轮次压至常数级。**

## 方法详解

### 整体框架
Dion3 面向二维权重矩阵 $\bm{W} \in \mathbb{R}^{n \times m}$（不妨设 $n \le m$，纵横比 $\alpha = m/n \ge 1$），以自顶向下、四层协同的流水线替代标准 Muon/NorMuon 的每步更新。在每个优化器步中，首先按张量形状将同尺寸分片打成大包执行 Megabatch 通信；每张卡本地仅按 $\ell_1$ 范数抽取前 $f$ 比例的动量行参与跨卡聚合，大幅削减通信量与正交化输入尺寸；随后调用带重启机制的 Gram Newton-Schulz 在 $k \times k$（$k = \lceil fn \rceil$）小对称矩阵上迭代，并由底层 CuteDSL 对称 GEMM 核函数只计算下三角完成加速；最后将正交化结果（可选经 NorMuon 行二阶矩归一化）写回选中行，并对动量矩阵仅衰减选中行以实现误差反馈，全步通过 CUDA Graph 捕获消除主机端发射开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["本地分片动量 M + 梯度 G"] --> B["分数行子采样更新规则与误差反馈<br/>按 L1 范数选取前 f 比例行"]
    B --> C["Megabatch 通信聚合与 CUDA Graph 捕获<br/>按张量形状打包一次 all-to-all 聚合"]
    C --> D["Gram Newton-Schulz 与重启稳定化<br/>在 k×k 对称 Gram 矩阵上迭代并在 t=3 重启"]
    D --> E["CuteDSL 对称 GEMM 核函数<br/>三角调度只算下三角并转置写回上三角"]
    E --> F["回传分片并更新选中权重行<br/>仅衰减选中动量行保留残差"]
```

### 关键设计

**1. Gram Newton-Schulz 与重启稳定化：把大矩形迭代压缩为小对称矩阵迭代**

标准 5 步 Newton-Schulz 每次迭代都直接操作 $n \times m$ 矩阵，即便利用对称性仍需 $T(3\alpha+1)n^3$ 次浮点运算，对宽矩形权重（如 MLP 与细粒度 MoE）开销随纵横比 $\alpha$ 与迭代次数 $T$ 乘积线性放大。利用极分解恒等式 $\operatorname{polar}(\bm{X}) = (\bm{X}\bm{X}^\top)^{-1/2}\bm{X}$，作者将奇数多项式 $p_t(x) = x h_t(x^2)$ 拆解到 $n \times n$ 对称 Gram 矩阵 $\bm{R}_0 = \bm{X}\bm{X}^\top$ 上，推导出与标准 Newton-Schulz 在精确算术下完全等价的迭代：

$$\bm{Z}_t = h_t(\bm{R}_{t-1}), \qquad \bm{Q}_t = \bm{Q}_{t-1}\bm{Z}_t, \qquad \bm{R}_t = \bm{Z}_t\bm{R}_{t-1}\bm{Z}_t$$

整个循环仅首尾各做一次矩形乘法（$\bm{X}\bm{X}^\top$ 与 $\bm{Q}_T\bm{X}$），中间全部为 $n \times n$ 对称矩阵乘，总计算量降至 $(4T + 3\alpha - 3)n^3$（当 $T=5,\alpha=4$ 时比标准实现节省 68% FLOPs，比带对称核的标准实现节省 55%）。但直接按此在半精度运行会发散：半精度构造 $\bm{X}\bm{X}^\top$ 时会在接近零的奇异值处引入约 $-4 \times 10^{-4}$ 的虚假负特征值，而逆平方根迭代对负数呈指数级放大，同时伴随特征向量漂移。为此，Dion3 在第 2 次迭代后插入一次「重启」——显式计算 $\bm{X} \leftarrow \bm{Q}_2\bm{X}$ 并重建 $\bm{R}_2 = \bm{X}\bm{X}^\top$、重置 $\bm{Q}_2 = \bm{I}$，以仅 $3(\alpha-1)n^3$ FLOPs 的代价将负特征值归零并恢复正交性；配合将一次项 $a_t\bm{I}$ 拆入后续乘法（避免低精度提前舍入）及改用尾数精度更高的 `float16`，在 5 步 Polar Express 系数下实现了与标准 Newton-Schulz 几乎一致的数值稳定性。当 $\alpha=1$（方阵）时则自动回退到带对称核的标准 Newton-Schulz。

**2. CuteDSL 对称 GEMM 核函数：用三角调度与转置写回将对称乘法算力减半**

Gram Newton-Schulz 的每一步循环包含多达 4 次输出对称的矩阵乘（包括 $\bm{A}\bm{B}$ 与 $\alpha\bm{A}\bm{B} + \beta\bm{C}$），但常规 cuBLAS GEMM 无法利用输出对称性，白白重复计算上三角。作者在 CuteDSL 中针对 NVIDIA Hopper 与 Blackwell 架构定制了对称 GEMM 核函数，且仅用约 160 行代码封装在标准带激活 GEMM 抽象之上：在调度器层，用「三角调度器」替换默认网格调度，仅分配下三角及主对角线的 $256 \times 256$ 簇工作块（cluster work tile），保证各线程块簇负载均衡且零冗余计算；在尾声（epilogue）写回阶段，将下三角块的反激活张量定义为原输出张量的原地转置，在写入 HBM 的同时同步写出对称的上三角位置，并对主对角块特殊跳过二次写入以防竞态与 NaN。针对 Hopper 架构还额外提供了支持 Ping-Pong 调度的融合 `GEMM + Add` 核函数，在大矩阵上相对 cuBLAS 实现了接近 $2\times$ 的实测加速。

**3. 分数行子采样更新规则与误差反馈：在压缩正交化规模的同时意外改善收敛**

为了突破 $O(n^3)$ 复杂度并在分布式下削减通信量，Dion3 将 Dion 与 Trion 的低秩投影进一步简化到极致：每步直接按 $\ell_1$ 范数从动量矩阵 $\bm{M}$ 中选取前 $k = \lceil fn \rceil$ 行（分布式下在各分片内独立选前 $f$ 比例以避免额外同步与不规则通信，推荐 $f = 1/4$ 或 $1/8$），仅对该 $k \times m$ 子矩阵做正交化并更新对应权重行。这一步不仅使正交化 FLOPs 至少下降 $1/f^2$ 倍、通信量下降 $1/f$ 倍，还把矩阵纵横比人为放大了 $1/f$ 倍，与擅长高纵横比的 Gram Newton-Schulz 形成强协同。为了防止小梯度行长期得不到更新，Dion3 沿用误差反馈机制：动量累积 $\bm{M} \leftarrow \bm{M} + \bm{G}$ 后，仅对被选中的行施加衰减 $\bm{M}_{i,:} \leftarrow \mu \bm{M}_{i,:}$（$i \in \mathcal{S}$），未选中行保持原值继续累加梯度，直到范数足够大而被后续步骤选中；当 $f=1$ 时精确退化为 Muon/NorMuon。

**4. Megabatch 通信聚合与 CUDA Graph 捕获：消除分布式同步轮次与主机发射开销**

在 FSDP2 下，即便分数子采样压缩了单次传输字节数，传统按 `world_size` 个矩阵分批的做法仍需要 $O(N/\text{world\_size})$ 轮 all-to-all 通信。作者的微基准测试表明，NVLink 上单次 all-to-all 存在约 $25\,\mu\text{s}$ 固定延迟底，且单链路载荷小于 16–32 MiB 时远无法打满带宽。Dion3 利用 Transformer 权重形状高度重复的特点，将所有同形状参数的本地动量分片打包成单个 Megabatch，通过一次 all-to-all 聚合、批量正交化并一次散射回传，把整个优化器步的通信轮次降至与模型深度无关的 $O(1)$，且不改变检查点格式与数学语义。同时，由于行选择、误差反馈与 Gram Newton-Schulz 引入了大量细碎小算子，作者用 CUDA Graph 捕获整步优化器执行图，将每步 CPU 调度开销恒定压在约 $0.1\text{ ms}$。在跨 Pod 低带宽数据中心网络下，若改用随机行索引还可进一步实现无需预先同步全量梯度的压缩数据并行。

### 损失函数 / 训练策略
Dion3 可直接适配 Muon 与 NorMuon 两种风格（主实验采用效果略优的 NorMuon 风格）。由于每步仅更新 $f$ 比例的行，单步更新的 Frobenius 范数从 $\eta\sqrt{n}$ 缩为 $\eta'\sqrt{fn}$，作者据此推导出简洁的学习率迁移规律：

$$\eta' = \frac{\eta}{\sqrt{f}}$$

实验验证在固定动量 $\mu = 0.9$ 时，不同 $f \in \{1, 1/2, 1/4, 1/8, 1/16\}$ 的最优学习率严格落在 $\eta\sqrt{f} \approx 0.01$ 曲线上，免去了繁琐的超参重搜。工程实现上，作者发现引入行索引会破坏编译器对权重衰减与参数更新的自动融合，导致 `bfloat16` 与 `float32` 间多次往返舍入并劣化最终损失，因此专门编写了 Triton 融合更新核函数，并强制在 `float32` 下执行 NorMuon 的行二阶矩归一化。此外，在 SwiGLU MLP 与注意力投影中将 $\bm{W}_{\text{MLP,UP}}$ 与 $\bm{W}_{\text{MLP,GATE}}$、以及 $\bm{W}_Q/\bm{W}_K/\bm{W}_V$ 拆分后分别正交化，既改善了困惑度（Llama-430M 降低约 0.2），又进一步提高了 Gram Newton-Schulz 的速度优势。

## 实验关键数据

### 主实验
作者在 ClimbMix 数据集上训练 3B 至 14B 稠密 Transformer（MXFP8 权重，8×B200 FSDP，10B tokens，warmup–stable–cooldown 调度），对比充分调优的 NorMuon（$\eta=0.01$）与 Dion3（$f=1/4, \eta=0.02$），并在 12 个标准下游评测集（ARC-E/C、BoolQ、COPA、HellaSwag、LAMBADA、MMLU、OpenBookQA、PIQA、RTE、TruthfulQA、WinoGrande）上报告宏平均准确率：

| 模型规模 | 指标 | NorMuon | Dion3 ($f=1/4$) | 提升 ($\Delta$) |
|----------|------|---------|-----------------|-----------------|
| 3B | 验证损失 (CE ↓) | 2.269 | **2.257** | -0.012 |
| 3B | 下游准确率 (% ↑) | 53.9 | **54.9** | +1.0 |
| 4B | 验证损失 (CE ↓) | 2.243 | **2.232** | -0.011 |
| 4B | 下游准确率 (% ↑) | **55.2** | 54.9 | -0.3 |
| 7B | 验证损失 (CE ↓) | 2.220 | **2.206** | -0.014 |
| 7B | 下游准确率 (% ↑) | 56.0 | **56.1** | +0.1 |
| 14B | 验证损失 (CE ↓) | 2.189 | **2.162** | -0.027 |
| 14B | 下游准确率 (% ↑) | 57.4 | **58.1** | +0.7 |

在 1B 模型 100B tokens 长程训练中，Dion3 在 $f=1/2, 1/8, 1/16$ 下全程低于调优后的 NorMuon（2.194），最终验证损失低约 0.01，其中 $f=1/8$ 取得最低损失；而 $f=1$ 对照实验与 NorMuon 最终仅差 0.0005（2.2141 vs 2.2146），验证了实现等价性。

### 消融实验
在 14B 模型、8×B200 FSDP 环境下逐层叠加各项优化的细粒度单步指标（固定启用 Megabatch 与 CUDA Graph）：

| 配置 | 核函数 | 算法 | 选择比例 $f$ | Muon GPU (ms) | NorMuon GPU (ms) | CPU (ms) | 通信量 (MB) |
|------|--------|------|--------------|---------------|------------------|----------|-------------|
| 标准 Newton-Schulz | PyTorch | Standard | 1 | 153.8 | 174.1 | 0.1 | 5479 |
| + 对称核函数 | CuteDSL | Standard | 1 | 132.7 | 153.4 | 0.1 | 5479 |
| + Gram NS | PyTorch | Gram | 1 | 137.6 | 158.5 | 0.1 | 5479 |
| + 核函数 + Gram NS | CuteDSL | Gram | 1 | 106.8 | 127.0 | 0.1 | 5479 |
| + 行子采样 ($f=1/2$) | CuteDSL | Gram | 1/2 | 66.4 | 73.8 | 0.1 | 2740 |
| + 行子采样 ($f=1/4$) | CuteDSL | Gram | 1/4 | **34.8** | **38.1** | 0.1 | **1370** |

在 7B / 4×GH200 上，Muon 单步时间同样从 360.6 ms 降至 59.6 ms（6.05× 加速），相对 AdamW 的开销倍数从 $26\times$ 压至 $4\times$；Megabatch 独立消融显示，在通信受限的 1B / 8-shard FSDP 场景下可将 Muon 单步时间从 80.7 ms 降至 52.1 ms（-35%）。

### 关键发现
- **四层优化高度互补且无免费午餐之外的损失**：仅靠数学等价的 Gram Newton-Schulz + CuteDSL 对称核函数即可在稠密模型上带来 1.5× 加速、在高纵横比模型（如 Gemma-1B $\alpha=8$ 与 Kimi K2 暴露权重）上带来 2× 加速，且验证困惑度与标准实现偏差在 0.01 以内。
- **分数子采样是大模型加速的最大杠杆，并带来意外的质量增益**：在 14B 规模下，$f=1/4$ 在已有加速基础上再提速约 3.1×（总体 4.4×，在大模型上最高达 6.5×）并将通信量线性削减 4×；同时验证损失在 3B–14B 全规模上均优于 NorMuon，且规模越大优势越显著（14B 达 -0.027）。
- **数值细节对训练质量至关重要**：未重启的朴素 Gram NS 会因半精度虚假负特征值直接产生 `Inf` 崩盘；而缺少 Triton 融合更新核或未用 `float32` 做 NorMuon 归一化会导致 Dion3 损失落后于基线。
- **Megabatch 的收益高度依赖计算/通信瓶颈位置**：在权重小、单卡持有矩阵多的 1B/8 卡场景收益高达 35%，而在计算主导的 14B 场景下仅为 2%–6%。

## 亮点与洞察
- **跨层协同放大收益（Synergy across the stack）**：行子采样把矩阵纵横比 $\alpha$ 扩大 $1/f$ 倍，恰好撞在 Gram Newton-Schulz 最具优势的区间；而 Gram Newton-Schulz 把矩形乘转化为对称方阵乘，又恰好放大了 CuteDSL 对称 GEMM 核的收益，四项技术不是简单叠加而是相互成就。
- **用 160 行抽象实现 SOTA 对称 GEMM**：将对称矩阵乘的「上三角转置写回」巧妙伪装成「带恒等激活的双输出 GEMM 的后激活张量」，无需重写底层 MMA 流水线即可同时支持 Hopper 与 Blackwell 并达到 ~2× cuBLAS 加速，这种软件工程抽象极易迁移到其他结构化矩阵算子。
- **极简稀疏更新配合误差反馈反而优于稠密正交化**：无需像 Dion 那样维护幂迭代子空间或像 Trion 那样做 DCT 变换，仅靠按 $\ell_1$ 范数选行 + 误差反馈就能稳定超越全矩阵 NorMuon，且满足简洁的 $\eta' = \eta / \sqrt{f}$ 迁移律，为理解稀疏/掩码更新对二阶/正交优化器轨迹的隐式正则化作用提供了新线索。

## 局限与展望
- **质量提升的理论机制与普适性尚待检验**：作者坦承 Dion3 最初只为低成本近似 Muon，最终在预训练损失上反超 NorMuon 属于意外发现；3B–14B 实验仅训练了 10B tokens（远低于 Chinchilla 最优），该优势在万亿 token 满训、MoE 架构以及后训练/RL 阶段是否持续仍需验证。
- **高精度极分解场景不适用**：由于构造 Gram 矩阵 $\bm{X}\bm{X}^\top$ 会使条件数平方，Gram Newton-Schulz 虽足够满足 Muon 的低精度正交化需求，但不适合需要高精度极分解的科学计算任务。
- **跨 Pod 压缩数据并行未充分实测**：论文在概念上提出结合随机行选择可减少跨 Pod DCN 梯度同步，但主实验全部基于单机或少节点高带宽 NVLink/FSDP，真正的大规模多 Pod 混合并行实测留待未来工作。
- **改进方向**：进一步探索动态调整选择比例 $f$（如训练前期大 $f$、后期小 $f$），或将块正交化（如 MuonBP）与 Gram Newton-Schulz 结合，以在极端大隐藏维度下进一步降低单卡显存峰值。

## 相关工作与启发
- **vs Dion [Ahn et al., 2025]**：Dion 通过单步热启动幂迭代构造低秩近似 $\bm{M}\widehat{\bm{V}}\widehat{\bm{V}}^\top$ 并配误差反馈来缩小正交化尺寸；Dion3 用极简的按 $\ell_1$ 范数行子采样取代了幂迭代与投影矩阵维护，分布式实现更简单，且结合 Gram NS、对称核与 Megabatch 在速度与最终损失上全面占优。
- **vs Trion [Modoranu et al., 2026]**：Trion 用离散余弦变换（DCT）列替代 Dion 的幂迭代，证明了有误差反馈时不必追求精确低秩近似；Dion3 沿此洞察再进一步，连固定正交基变换也省去，直接操作原矩阵子行，彻底消除额外投影开销。
- **vs Polar Express [Amsel et al., 2026]**：Polar Express 优化了 Newton-Schulz 的多项式系数并曾在附录讨论过 Gram 迭代雏形；Dion3 给出更稳定的重排公式、系统的虚假负特征值分析与重启策略，并补齐了对称 GPU 核与分布式全栈实现，且直接兼容 Polar Express 系数。
- **vs Kimi K2 分布式 Muon [Liu et al., 2025]**：Kimi 依靠细粒度 MoE、扁平缓冲区与流水线掩盖来消化标准 Newton-Schulz 开销；Dion3 不再依赖特定模型结构或并行拓扑，即便是对 Kimi K2 自身暴露的权重也能通过 Gram NS + 对称核直接提速 2×。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 罕见地打通了数值线性代数、GPU 底层核函数、优化器算法与分布式通信四个层面，且层间协同紧密。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 1B–14B 预训练、多代 GPU（H100/GH200/B200/B300）及细粒度算子/通信剖析，美中不足是 3B–14B 仅跑了 10B tokens 且未在多机低带宽 DCN 上实测压缩 DP。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，数值不稳定性的病理解剖（虚假负特征值、特征向量漂移、融合舍入）与工程踩坑交代得非常坦诚透明。
- 价值: ⭐⭐⭐⭐⭐ 直接开源 `dion` 与 `gram-newton-schulz` 两个即插即用的生产级工具包，大幅降低了全社区采用 Muon/NorMuon 的系统门槛。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] MT-DAO: Multi-Timescale Distributed Adaptive Optimizers with Local Updates](../../ICLR2026/optimization/mt-dao_multi-timescale_distributed_adaptive_optimizers_with_local_updates.md)
- [\[ICLR 2026\] Learning to Recall with Transformers Beyond Orthogonal Embeddings](../../ICLR2026/optimization/learning_to_recall_with_transformers_beyond_orthogonal_embeddings.md)
- [\[ICML 2025\] Can Transformers Learn Full Bayesian Inference In Context?](../../ICML2025/optimization/can_transformers_learn_full_bayesian_inference_in_context.md)
- [\[NeurIPS 2026\] Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation](../../NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation.md)
- [\[ICLR 2026\] The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton](../../ICLR2026/optimization/the_potential_of_second-order_optimization_for_llms_a_study_with_full_gauss-newt.md)

</div>

<!-- RELATED:END -->
