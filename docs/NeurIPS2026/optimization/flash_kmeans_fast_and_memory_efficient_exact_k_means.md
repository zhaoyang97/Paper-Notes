---
title: "Flash-KMeans: Fast and Memory-Efficient Exact K-Means"
date: 2026-10-30
description: "NeurIPS 2026 论文 Flash-KMeans 提出面向现代 GPU 的硬件感知精确 k-means 算法。通过 FlashAssign 融合距离计算与在线 argmin 消除距离矩阵的 HBM 显式具象化，并利用 Sort-Inverse Update 将原子写冲突转化为有序分段局部规约，在保持完全精确的同时获得最高 17.9x 端到端加速。"
tags:
  - k-means
  - GPU Optimization
  - Hardware-Aware
  - FlashAttention
  - Online Clustering
  - Out-of-Core
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Flash-KMeans: Fast and Memory-Efficient Exact K-Means

**会议**: NeurIPS 2026  
**arXiv**: [2603.09229](https://arxiv.org/abs/2603.09229)  
**代码**: [https://github.com/svg-project/flash-kmeans](https://github.com/svg-project/flash-kmeans)  
**领域**: 优化/理论  
**关键词**: k-means, GPU加速, 硬件感知, 在线聚类, 外存流式处理  
**网页版**: [https://papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/](https://papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/)  

## 一句话总结
针对现代 GPU 上 Lloyd k-means 赋值阶段显存 IO 爆炸与质心更新阶段原子冲突两大系统瓶颈，Flash-KMeans 在不引入任何数学近似的前提下，通过融合在线 argmin 的 FlashAssign 与基于逆向排序的 Sort-Inverse Update，实现最高 17.9 倍端到端加速与十亿级点集的外存扩展。

## 研究背景与动机
k-means 作为机器学习与模式识别中最经典的聚类基石，长期以来被视作一种离线预处理算子，主要用于静态特征分析或数据集去重。在传统的算法研究中，绝大多数加速思路集中在理论 FLOPs 削减上，例如利用三角不等式剪枝冗余距离计算、构建小核心集（coresets）进行采样估计或引入对偶距离度量。然而，现代 AI 计算体系的演进使得算力与存储墙的矛盾空前加剧：在配备 Tensor Core 的现代 GPU 上，稠密矩阵乘法的计算吞吐极其廉价，但高频且碎片化的全局显存读写与线程同步开销却极为昂贵。因此，传统单纯降低理论计算量的算法改进在现代硬件上往往无法兑现为实际的墙上时钟加速，甚至因复杂的控制流分支带来负向收益。

与此同时，现代基础模型架构的爆发促使 k-means 的使用范式发生了根本性转变。从检索系统的晚交互向量量化、大语言模型长上下文稀疏注意力机制中的动态 token 路由，到视频扩散 Transformer（DiT）中每一步去噪前向过程的语义 token 排列与极限 KV Cache 低比特量化，k-means 已全面升级为深度集成在训练与推理热路径上的高频、在线计算原语。这一演进对聚类算子提出了严苛的低延迟、高吞吐与海量规模支持要求。然而，现有的工业级 GPU 实现（如 FAISS、NVIDIA cuML 及 fastkmeans）在处理长序列与大批次时面临严重瓶颈：赋值阶段必须在显存中显式具象化大小为 $N \times K$ 的完整距离矩阵，产生高达 $2 \cdot \Theta(NK)$ 的巨额 HBM 往返流量；而在质心更新阶段，无序散布的 token 向对应质心累加统计量时，热点簇引发惨烈的全局原子加锁竞争，实测有效带宽不足硬件峰值的零头。

为解决上述软硬件错配问题，本文提出彻底回归底层硬件约束进行软硬件协同重构。**核心 idea：在严格保持标准 Lloyd 算法数学精确解的前提下，引入融合距离计算与在线 argmin 的 FlashAssign 消除 $N \times K$ 中间矩阵访存，并采用基于索引排序的 Sort-Inverse Update 将高冲突原子写入重写为连续分段的片上局部规约。**

## 方法详解

### 整体框架
Flash-KMeans 严格遵循经典 Lloyd 迭代的双阶段循环（即样本近邻分配与质心重新计算），但在物理执行路径上完全重构了数据流。整个系统分为两个紧密协作的核心算子：赋值阶段的 FlashAssign 算子接收数据点矩阵 $X \in \mathbb{R}^{N \times d}$ 与质心矩阵 $C \in \mathbb{R}^{K \times d}$，在片上 SRAM 中流式分块计算距离并即时维持最小距离与索引状态，直接向显存输出离散分配标签向量 $a \in \{1,\dots,K\}^N$；随后质心更新阶段的 Sort-Inverse Update 算子通过对标签向量做快速 argsort 构造逆向映射，驱动 CTA 协作线程块以分段聚集方式从原位置 gather 特征，在片上完成局部累加后仅在分段边界发射极少量的全局原子合并。在单机显存无法容纳的十亿级点集场景下，系统通过异步 CUDA Stream 流水线实现主机内存至显存的块传输与计算重叠，并依赖硬件感知编译启发式算法消除动态形状下的自动调优开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入数据 X 与质心 C"] --> B["FlashAssign<br/>2D 分块距离计算与在线 argmin"]
    B --> C["簇标签向量 a"]
    C --> D["Sort-Inverse Update<br/>标签排序与分段片上规约"]
    D --> E["更新后的质心 C_new"]
    E -->|未收敛/达到最大迭代步| B
```

### 关键设计

**1. FlashAssign：在线 argmin 融合消除显存具象化**
针对赋值阶段显式物化 $N \times K$ 距离矩阵导致的 HBM 带宽枯竭问题，FlashAssign 借鉴了 IO-aware 计算范式，将欧氏距离计算与行维度的全局规约算子彻底融合在单个内核中。在数学上，欧氏距离被展开为 $\|x_i - c_k\|_2^2 = \|x_i\|_2^2 + \|c_k\|_2^2 - 2 x_i^\top c_k$。在每个处理点块 $B_N$ 的 CTA 内，算法在片上寄存器维护当前样本的运行态最小距离 $m_i \leftarrow +\infty$ 与质心索引 $a_i \leftarrow -1$。内核在质心维度划分大小为 $B_K$ 的分块，利用双缓冲（Double Buffering）机制与异步拷贝指令（`cp.async`）交叠加载下一个质心块 $C_{\mathrm{tile}}^{(t+1)}$，同时在 Tensor Core / 共享内存中计算当前块 $X_{\mathrm{tile}}$ 与 $C_{\mathrm{tile}}^{(t)}$ 的局部内积与距离。局部距离产生后立即触发片上局部求小，与寄存器中的 $(m_i, a_i)$ 比较更新：

$$m_i \leftarrow \min(m_i, \tilde{m}_i), \qquad a_i \leftarrow \arg\min(m_i, \tilde{m}_i)$$

由于距离矩阵的中间项在寄存器层级完成归约后即刻被覆盖，内存 IO 复杂度从传统实现的 $\mathcal{O}(NK)$ 降至仅需读写样本与质心本身的 $\mathcal{O}(Nd + Kd)$，彻底消除了显存往返瓶颈。

**2. Sort-Inverse Update：逆向映射重构无冲突分段规约**
针对质心更新阶段以散布（scatter）方式原子累加导致的硬件级写冲突，Sort-Inverse Update 将“token 向质心投递”的控制流反转为“质心向 token 检索”的逆向聚集流。传统的实现中每个线程处理一个样本并直接向全局质心累加，当簇大小极度不均衡（即存在热门质心）时，大量线程并发锁死同一片 HBM 内存行。本文方法首先仅对轻量级的 1 维分配标签 $a$ 进行基数排序（`argsort`），获得排列映射 `sorted_idx` 与连续簇段序列 $a^{\mathrm{sorted}}$，而完全不物理搬运体量庞大的原始特征矩阵 $X$。接着，每个 CTA 负责处理一段固定长度 $B_N$ 的连续有序簇段，利用双指针极速切分局部相同簇区间的起止位置 $[u, v)$，并依据 `sorted_idx[u:v]` 从全局内存非连续读取对应的特征向量 $x$。所有相同簇的样本特征与计数值在片上寄存器和共享内存中完成本地稠密累加，仅在遍历到达簇边界时向全局内存发射一次合并：

$$\text{atomic\_add}(s_k, \Delta s_k), \qquad \text{atomic\_add}(n_k, \Delta n_k)$$

在这一设计下，全局原子写入的总次数从原有 token 粒度的 $\mathcal{O}(Nd)$ 骤降至分段边界粒度的 $\mathcal{O}((K + \lceil N/B_N \rceil) d)$，彻底瓦解了写路径上的串行化等待与缓存颠簸。

**3. 块流重叠外存管线与硬件感知编译启发式**
针对超大规模批处理受制于显存容量上限以及动态形状导致编译预热开销失控的工程痛点，论文提出了算子与系统的协同机制。在外存（Out-of-Core）处理模式下，系统在主机内存与显存之间构建块流重叠管线（Chunked Stream Overlap）：将超出 VRAM 的超大点集切片，使用多条 CUDA Stream 进行乒乓流式投递，异步 PCIe 主机到设备传输与 GPU 上的 FlashAssign / Sort-Inverse 运算完全重叠，使显存峰值开销与总数据规模解耦。同时，为了避免动态形状频繁触发穷举式网格搜索（auto-tuning）带来的高昂编译时延，论文设计了一套感知硬件 L1/L2 缓存容量与占用率（Occupancy）的启发式解析规则，直接依据张量维度与片上资源预算推导最优分块尺寸 $(B_N, B_K)$，在兼顾极致执行效率的同时将初次运行准备时延降低超过两个数量级。

## 实验关键数据

### 主实验
评估在搭载 CUDA 12.8 的 NVIDIA H200 GPU 上进行，对比基线包括 fast_pytorch_kmeans、fastkmeans（Triton 优化库）、NVIDIA cuML 以及 FAISS-GPU。下表总结了在典型单次迭代下的端到端延迟对比：

| 数据集 / 规模配置 | fast_pytorch_kmeans | fastkmeans | cuML | FAISS-GPU | Flash-KMeans (本文) | 相对最佳基线提升 |
|---|---|---|---|---|---|---|
| $N=8\text{M}, K=1024, D=128$ | 321.4 ms | 36.8 ms | 582.0 ms | 3620.0 ms | **17.9 ms** | **17.9× (降低 94.4%)** |
| $N=1\text{M}, K=65536, D=512$ | OOM (显存溢出) | 128.6 ms | OOM | OOM | **23.8 ms** | **5.4× (防爆显存)** |
| $N=65\text{K}, K=1024, D=128, B=32$ | 94.5 ms | 15.2 ms | 210.0 ms | 1850.0 ms | **6.2 ms** | **15.3× (高并发批次)** |
| $N=10^9, K=32768, D=128$ (外存) | OOM | 261.8 s | OOM | OOM | **41.4 s** | **6.3× (十亿级规模)** |

### 消融实验与微基准
为了清晰解耦两大算子对性能瓶颈的攻克效率，论文在 $D=128$ 条件下对赋值阶段（Assignment）与更新阶段（Update）进行了微基准测算：

| 算子阶段与测试场景 | 标准/基线实现耗时 | 本文优化内核耗时 | 加速比 | 核心消融机制解析 |
|---|---|---|---|---|
| 赋值算子 ($N=1\text{M}, K=8192$) | 122.5 ms | **5.8 ms** | **21.2×** | FlashAssign 消除 $N \times K$ 距离矩阵物化，显存流量降至 $O(Nd+Kd)$ |
| 更新算子 ($B=1, N=33\text{M}, K=4096$) | 48.6 ms | **7.7 ms** | **6.3×** | Sort-Inverse Update 消除不规则原子碰撞，写带宽从 50 GB/s 恢复至接近线速 |
| 启发式参数搜索 ($N=8\text{M}, K=65536$) | 328.0 s (穷举调优) | **1.87 s** (启发式规则) | **175×** | 硬件 L1/L2 缓存感知解析模型，推理耗时仅差最优配置 <0.3% |

### 关键发现
- **IO 瓶颈远重于算力开销**：在未优化的标准基线中，当 $N=65536, K=1024, D=128$ 时，距离矩阵的浮点计算仅耗时 2.6 ms，而向 HBM 写入并即时读出该矩阵的显存搬运耗时高达 23 ms（占总时间近 90%）；FlashAssign 抹平这一物化开销后，算子性能直接逼近计算核心极限。
- **原子争用对有效带宽的毁灭性打击**：标准 scatter-style 更新在 H200 上的有效显存写入带宽被串行原子锁压制在仅约 50 GB/s；Sort-Inverse Update 使得单 CTA 内的大部分累加都在寄存器和片上规约完成，使得该阶段的原子指令发射总量降低了数个数量级。
- **外存重叠与启发式的零成本收益**：在 $N=4\text{亿}, K=16384$ 的极端外存场景下，流式流水线成功隐藏了 PCIe 传输延迟，取得了 10.5 倍端到端加速；而基于缓存容量的分析式配置与耗时数分钟的网格调优相比，内核运行延迟劣化控制在 0.3% 以内。

## 亮点与洞察
- **将 IO-Aware 哲学向经典机器学习算法纵深推广**：正如 FlashAttention 彻底解开了 Transformer 长度缩放的内存枷锁，Flash-KMeans 证明了传统数据挖掘与机器学习算子在 GPU 上的主要性能瓶颈并非理论复杂度，而是糟糕的显存层次映射；通过重新排列计算依赖，能够实现完全等价的无损极速替代。
- **以排序代竞争的逆向规约范式**：在处理图聚类、MoE 路由及非均衡散射写入等稀疏/不规则计算模式时，直接发射全局原子锁会导致严重的硬件吞吐塌缩；Flash-KMeans 表明，先对轻量级索引做一次规整排序、再执行连续分段片上累加的策略，其增加的排序开销远小于消除原子竞争所带来的显存带宽红利。
- **无缝使能在线系统的即插即用性**：算法完全遵循精确 Lloyd 数学定义，不引入三角不等式近似或核集采样误差，并利用缓存感知启发式消除了动态 batch 与序列长度切换时的编译卡顿，使其能够作为基础算子安全嵌入大模型训练与视频生成的前向图。

## 局限与展望
- **维度扩展性受限于片上资源**：FlashAssign 依赖在共享内存与寄存器中维护部分样本与质心分块，当特征维度 $D$ 极大（如多模态密集表征 $D \ge 4096$）时，寄存器压力将大幅增加，可能导致占用率下降或触发片外溢出，需要引入切片投影或低秩加速设计。
- **排序开销对超稀疏极小样本集的边际效益递减**：Sort-Inverse Update 的优势建立在每个质心覆盖较多样本从而形成可观规约段的前提下；若在极端动态长尾分布或 $N \approx K$ 的极端场景下，排序开销可能抵消消除原子竞争带来的收益。
- **未来方向**：作者团队计划将 Flash-KMeans 的硬件感知思想延伸至球形 k-means、高斯混合模型（GMM）以及非欧氏距离度量，并进一步将其同大模型稀疏注意力引擎（如 FlashInfer、vLLM）深度集成，探索在超长推理过程中自适应在线状态压缩与质心演化机制。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Angle k-means：用角度关系加速精确 k-means](../../ICLR2026/optimization/angle_k-means.md)
- [\[NeurIPS 2026\] A Memory Efficient Unified Algorithm for Online Learning of Linear Dynamical Systems](https://papernotes.org/NeurIPS2026/optimization/a_memory_efficient_unified_algorithm_for_online_learning_of_linear_dynamical_sys/)
- [\[ICML 2026\] Memory-Efficient LLM Pretraining via Minimalist Optimizer Design](../../ICML2026/optimization/memory-efficient_llm_pretraining_via_minimalist_optimizer_design.md)
- [\[NeurIPS 2026\] BROS: Bias-Corrected Randomized Subspaces for Memory-Efficient Single-Loop Bilevel Optimization](https://papernotes.org/NeurIPS2026/optimization/bros_bias_corrected_randomized_subspaces_for_memory_efficient_single_loop_bileve/)
- [\[NeurIPS 2026\] Flash-SD-KDE: Accelerating SD-KDE with Tensor Cores](https://papernotes.org/NeurIPS2026/optimization/flash_sd_kde_accelerating_sd_kde_with_tensor_cores/)

</div>

<!-- RELATED:END -->
