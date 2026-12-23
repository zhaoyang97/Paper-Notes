---
title: >-
  [论文解读] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models
description: >-
  [ICLR 2027][模型压缩][嵌套量化] 本文提出端到端的嵌套训练后量化与推理框架 MatGPTQ，通过跨比特误差补偿将 GPTQ 推广至单份共享缩放因子的多精度父模型，并配套真前缀切片格式与支持多批量和预填充的位平面 CUDA 内核，在 8 GB 最紧凑权重体积下匹配独立 GPTQ 精度并在 vLLM 低比特推理中实现最高 3.5 倍加速。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "嵌套量化"
  - "训练后量化"
  - "GPTQ"
  - "多精度推理"
  - "CUDA 内核"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models

**会议**: ICLR 2027  
**arXiv**: [2602.03537](https://arxiv.org/abs/2602.03537)  
**OpenReview**: [https://openreview.net/forum?id=Y6SR8urjb1](https://openreview.net/forum?id=Y6SR8urjb1)  
**代码**: [https://github.com/IST-DASLab/MatGPTQ](https://github.com/IST-DASLab/MatGPTQ)  
**领域**: 模型压缩  
**关键词**: 嵌套量化, 训练后量化, GPTQ, 多精度推理, CUDA 内核  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/](https://papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/)  

## 一句话总结
本文提出端到端的嵌套训练后量化与推理框架 MatGPTQ，通过跨比特误差补偿将 GPTQ 推广至单份共享缩放因子的多精度父模型，并配套真前缀切片格式与支持多批量和预填充的位平面 CUDA 内核，在 8 GB 最紧凑权重体积下匹配独立 GPTQ 精度并在 vLLM 低比特推理中实现最高 3.5 倍加速。

## 研究背景与动机
大语言模型（LLM）的实际部署往往需要在不同显存与延迟预算间灵活切换，而嵌套多精度量化允许只维护一份量化权重，在推理时按需读取高有效位前缀即可实例化多种比特宽度的子模型。尽管 Matryoshka Quantization（MatQuant）、Any-Precision-LLM（AP）与 AnyBCQ（AB）先后验证了单权重多精度服务的可行性，它们在量化成本、存储格式复杂度与硬件执行效率上仍存在明显短板。MatQuant 依赖昂贵的量化感知训练（QAT）或基于梯度的 OmniQuant，在 8B 模型上需约 7 小时且仅验证了 FFN 层的 PTQ；更关键的是，其切片操作在截断后仍需读取第 $r+1$ 位用于四舍五入并执行钳位，导致 $r$-bit 子模型无法做到严格的 $r$-bit 读取，且未开源代码与推理内核。

另一方面，以 AP 和 AB 为代表的自底向上渐进构造方案虽然支持精确的 $r$-bit 读取，却以更高的格式复杂度和存储开销为代价：AP 必须为每一层、每一种比特宽度维护非均匀聚类质心查找表（Llama-3.1-8B 权重达 10 GB），AB 则需要为每个新增二进制基单独存储缩放因子与零点（权重膨胀至 13 GB，量化耗时约 18 小时）。在系统执行层面，AP 的内核仅覆盖小批量解码（$b \le 16$），AB 仅提供单批量 SIMT 解码内核，面对预填充或更大批量时二者均不得不退化为先反量化再调用 cuBLAS，使得「紧凑存储多种精度」与「在真实推理负载上高效执行」之间存在显著鸿沟。

本文从部署视角重新审视 MatQuant 的共享缩放因子整数表示，思考能否完全摒弃梯度优化，在一次性训练后量化（one-shot PTQ）中同时兼顾多精度精度与端到端系统吞吐。**核心 idea：用零点重中心化的纯前缀截断消除额外读取与钳位，将 GPTQ 改造为面向多目标比特宽度的跨精度误差补偿算法，并配合 5 组位平面打包与面向小批/大批量自适应切换的 CUDA 推理核，实现单份紧凑权重在 Transformers 与 vLLM 中的高效多精度推理。**

## 方法详解

### 整体框架
MatGPTQ 将嵌套量化与高效推理打通为一条完整的端到端管线。离线量化阶段以全精度线性层权重 $W_\ell$ 与少量校准激活 $X_\ell$ 为输入，在指定目标比特集合（如 $R=\{3,4,8\}$、主比特 $c=8$）上，先基于真前缀无偏切片定义各精度重构值，再逐组搜索跨比特最优共享缩放因子与零点，随后按列遍历搜索最优主整数码并向未量化权重传播跨精度加权误差，一次前向校准即可产出支持 Attention 与 FFN 全层的 8-bit 嵌套父模型。在线部署阶段将 8-bit 主码按位平面拆分并重排为张量核寄存器布局，使 CUDA 推理核只需读取前 $r$ 位即可完成实时反量化与矩阵乘，无缝接入 Hugging Face Transformers 与 vLLM。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["全精度权重 W + 校准激活 X<br/>目标比特集合 R = {3, 4, 8}"] --> B["真前缀无偏切片表示<br/>纯右移截断 + 偏移 δr 融进零点"]
    B --> C["跨比特联合参数搜索与编码选择<br/>网格搜共享 (s, z) + 遍历选最优主码 q*"]
    C --> D["跨精度误差补偿更新<br/>按 λ 加权误差执行 Hessian OBS 更新"]
    D --> E["位平面打包与双路径 CUDA 推理核<br/>5 组位平面 + b≤4 直读 / 大批复用双核"]
    E --> F["单份 8-bit 嵌套模型<br/>vLLM / Transformers 多精度推理"]
```

### 关键设计

**1. 真前缀无偏切片表示：消除额外位读取与钳位开销**

原版 MatQuant 在将 $c$-bit 主码 $q$ 切片为 $r$-bit 时，为缓解截断带来的系统性低估，额外读取了第 $r+1$ 位做四舍五入，并引入 `clamp` 防止进位溢出，这导致系统实际需要读取 $r+1$ 位且增加算子复杂度。MatGPTQ 直接改为纯前缀截断，只保留高 $r$ 位并移回主码空间：

$$S^{\prime}(q, r) = \left\lfloor \frac{q}{2^{c-r}} \right\rfloor \cdot 2^{c-r}, \quad q \in \{0, \dots, 2^c - 1\}$$

由于纯截断会把同一区间内的所有编码映射到区间下界，作者进一步在重构时加入区间中心偏移 $\delta_r = (2^{c-r} - 1)/2$，使重构点落在每个嵌套单元格的几何中心。对于近似均匀分布的编码，这一重中心化在固定嵌套划分下最小化均方根重构误差，达到与 MatQuant 四舍五入相当甚至更低的切片误差；更重要的是，$\delta_r$ 在推理时可以直接吸收进该层的共享零点中，既实现严格的 $r$-bit 内存读取，又不引入任何额外的进位、钳位或运行时算术开销。

**2. 跨比特联合参数搜索与编码选择：让同一主码在多精度下同时最优**

标准 GPTQ 只针对单一精度拟合分组缩放因子与零点，并通过最近邻取整确定量化码，但 $c$-bit 下的最近邻编码在截断到 3-bit 或 4-bit 后往往误差剧增。MatGPTQ 将单层优化目标推广为所有目标比特宽度 $r \in R$ 的加权输出重构误差之和：

$$\arg\min_{Q_\ell^c,\, s_\ell,\, z_\ell} \sum_{r \in R} \lambda_r \bigl\|\widehat{W}_{\ell,r} X_\ell - W_\ell X_\ell\bigr\|_2^2, \quad \widehat{W}_{\ell,r} = s_\ell\bigl(S^{\prime}(Q_\ell^c, r) + \delta_r - z_\ell\bigr)$$

在具体实现上，首先通过网格搜索联合拟合每组共享的缩放因子与零点（Algorithm 1）：在收缩后的候选缩放因子与偏移零点网格上，用最近邻代理码评估所有目标比特宽度的 Hessian 对角线加权 MSE 之和，选出综合误差最小的 $(s_\ell, z_\ell)$。随后在逐列量化时，不再做简单取整，而是对每个权重 $w$ 遍历 $[0, 2^c - 1]$ 全部候选主码，直接挑选跨比特加权平方误差最小的最优主码 $q^\star$（Algorithm 2）。虽然该步骤形式上是穷举搜索，但因为 GPTQ 逐列处理，单列计算高度向量化且峰值额外显存对 $4096 \times 4096$ 矩阵仅约 4 MB（$256 \times 4096 \times 4$ 字节），整层总耗时反而比独立跑三次 GPTQ（3/4/8-bit）快 $1.06\times$。

**3. 跨精度误差补偿更新：用单次 Hessian 更新协同修正所有子模型**

在选定当前列的主码后，原版 GPTQ 利用层 Hessian 矩阵 $H_\ell = 2 X_\ell X_\ell^\top$ 将单精度量化误差反向补偿到剩余未量化权重上。如果仅传播主比特（如 8-bit）的误差，低比特切片在截断后累积的偏差无法得到补偿；反之只传播低比特误差则会破坏高比特精度。MatGPTQ 将待传播的量化误差替换为各目标比特宽度误差按 $\lambda_r$ 加权的平均误差，再利用同一 Hessian 逆矩阵对剩余权重执行更新。由于所有比特宽度共享相同的剩余全精度权重和输入协方差矩阵，在归一化 $\lambda_r$ 条件下，这一更新恰好是联合多精度目标在剩余权重上的精确 Optimal Brain Surgeon（OBS）解析更新，无需任何反向传播或梯度迭代即可在单次遍历内完成全模型（含 Attention 与 FFN）校准。

**4. 位平面打包与双路径 CUDA 推理核：打通预填充与多批量高效服务**

为在 Ampere、Ada 与 Hopper GPU 上零冗余支持 $r \in \{2, 3, 4, 6, 8\}$ 五种比特宽度，MatGPTQ 将 8-bit 主码离线拆分为 5 个位平面缓冲区，按最高有效位到最低有效位分别存放第 1–2、3、4、5–6 与 7–8 位，并预先重排为 `mma.sync.m16n8k16` 张量核寄存器布局。推理时服务 $r$-bit 模型只需读取对应前缀位平面，既支持仅加载前 $r$ 位以获得与专用 $r$-bit 模型相同的显存占用，也支持常驻完整 8-bit 权重并在解码过程中动态切换比特宽度。矩阵乘内部以 $\mathbf{Y} = (W_D^\top \mathbf{X}^\top)^\top$ 组织以适配小批量，以 4-bit 为组批量转换为 FP16/BF16 并用 FP32 累加。针对不同计算特征，推理引擎设计了双路径核调度：当批量 $b \le 4$ 处于显存带宽受限区时，启用**直读内核**直接从全局显存流式加载权重并从 L2 读取激活，省去共享内存暂存与同步开销；当批量增大时切换至**批量复用内核**，将每次反量化后的权重片段复用于 $T \in \{8, 16, 32, 64\}$ 个 token，借助双缓冲 `cp.async` 流水化加载激活，并结合 CUDA occupancy API 按层形状、批量与比特宽度自动选择分块与归约策略。

### 损失函数 / 训练策略
MatGPTQ 为完全无梯度的训练后量化算法，不涉及反向传播训练。校准阶段采用 Fineweb-Edu 数据集的 1024 条样本（序列长度 2048，共 2,097,152 tokens），分组大小设为 128，Hessian 阻尼系数 0.01，使用非对称量化以与基线公平对比。目标比特集合设为 $R = \{3, 4, 8\}$（主比特 $c = 8$），默认跨比特权重取 $(\lambda_3, \lambda_4, \lambda_8) = (1, 2, 4)$，在 3/4/6/8-bit 上兼顾均衡的精度恢复；在单张 RTX A6000 上完成整个 Llama3.1-8B-Instruct 模型的量化仅需约 35 分钟。

## 实验关键数据

### 主实验
在 Llama3.1-8B-Instruct 与 Qwen3-8B 上统一对 Attention 与 FFN 全层执行非对称量化，评测涵盖常识推理均值 CSR（ARC-c、ARC-e、HellaSwag、PIQA、WinoGrande）、GSM8K（非 CoT）、MMLU 与 IFEval（prompt/instance 严格准确率均值），报告 3 个校准随机种子的平均值（下表为四项任务总平均分 Avg，6-bit 为未直接优化的插值比特宽度）：

| 比特宽度 | 方法 | Llama3.1-8B Avg | Qwen3-8B Avg | 8B 权重体积 | A6000 量化耗时 |
|----------|------|-----------------|--------------|-------------|----------------|
| 16-bit | BF16 Baseline | 76.96 | 79.43 | ~16 GB | – |
| 8-bit | 独立 GPTQ | 76.62 | 79.39 | 单独存储 | ~12 min/精度 |
| 8-bit | Any-Precision-LLM (AP) | 76.74 | 79.60 | 10 GB | ~35 min |
| 8-bit | AnyBCQ (AB) | 76.22 | 79.60 | 13 GB | ~18 h |
| 8-bit | MatQuant | 76.26 | 79.68 | 8 GB | ~7 h |
| 8-bit | **MatGPTQ** | **76.37** | **79.51** | **8 GB** | **~35 min** |
| 6-bit (插值) | 独立 GPTQ | 76.28 | 79.34 | 单独存储 | – |
| 6-bit (插值) | AP / AB | 76.48 / 76.23 | 79.59 / 79.37 | 10 / 13 GB | – |
| 6-bit (插值) | MatQuant | 75.70 | 79.50 | 8 GB | – |
| 6-bit (插值) | **MatGPTQ** | **76.30** | **79.29** | **8 GB** | – |
| 4-bit | 独立 GPTQ | 75.09 | 78.98 | 单独存储 | – |
| 4-bit | AP / AB | 74.64 / 74.59 | 78.76 / 78.86 | 10 / 13 GB | – |
| 4-bit | MatQuant | 73.46 | 78.50 | 8 GB | – |
| 4-bit | **MatGPTQ** | **75.37** | **79.04** | **8 GB** | – |
| 3-bit | 独立 GPTQ | 69.02 | 74.99 | 单独存储 | – |
| 3-bit | AP / AB | 64.07 / 68.83 | 74.42 / 73.14 | 10 / 13 GB | – |
| 3-bit | MatQuant | 49.65 | 72.26 | 8 GB | – |
| 3-bit | **MatGPTQ** | **68.83** | **74.35** | **8 GB** | – |

在推理速度评测中（RTX A6000，组大小 128），MatGPTQ 的独立 CUDA 核在显存受限区相对 FP16 `torch.matmul`（cuBLAS）取得 **2.0×–6.5×** 加速（2-bit 单批量达峰值），在 batch size = 1 时全面快于 AnyBCQ，且在更大批量下无需退回反量化 + cuBLAS，4/8-bit 性能在 batch size ≤ 16 前与高度优化的 vLLM-Marlin 持平。端到端吞吐测试（Llama3.1-8B-Instruct，Prompt/Decode = 32/128）显示，低比特（2–4 bit）下在 Hugging Face Transformers 中实现 **~2.8×–3.9×** 加速，在 vLLM 显存受限区实现 **1.7×–3.5×** 加速，长序列（256/1024）下依然保持端到端优势。

### 消融实验
下表汇总了多精度联合目标的必要性（对比直接对独立 8-bit GPTQ 模型切片的 `GPTQ sliced`）以及跨比特权重 $(\lambda_3, \lambda_4, \lambda_8)$ 的敏感性消融结果（四任务总平均分 Avg）：

| 配置 | Llama 8/6/4/3-bit Avg | Qwen 8/6/4/3-bit Avg | 说明 |
|------|-----------------------|----------------------|------|
| `GPTQ sliced`（直接切 8-bit GPTQ） | 76.62 / 76.48 / 74.10 / 51.16 | 79.39 / 79.55 / 78.41 / 56.27 | 无联合优化时 4-bit 开始掉点，3-bit 崩塌（暴跌 17–18 分） |
| MatGPTQ $\lambda=(8, 1, 1)$ | 73.32 / 73.43 / 72.11 / 69.65 | 78.45 / 78.12 / 77.46 / 76.05 | 偏向低比特：3-bit 最强，但 4/6/8-bit 明显受损 |
| MatGPTQ $\lambda=(1, 1, 1)$ | 75.68 / 75.45 / 74.55 / 70.58 | 79.08 / 78.90 / 78.63 / 75.95 | 均匀权重：3-bit 略高于默认，但高比特精度略降 |
| **MatGPTQ $\lambda=(1, 2, 4)$（默认）** | **76.37 / 76.30 / 75.37 / 68.83** | **79.51 / 79.29 / 79.04 / 74.35** | **全比特最均衡，Llama 各精度相对独立 GPTQ 最大差距仅 0.25 分** |
| MatGPTQ $\lambda=(1, 1, 8)$ | 76.96 / 76.10 / 74.90 / 68.47 | 79.57 / 79.73 / 78.85 / 73.44 | 偏向高比特：8-bit 完全恢复，3-bit 掉点加重 |

### 关键发现
- **联合跨比特优化是低比特可用的前提**：直接对 8-bit GPTQ 权重做无偏切片在 6-bit 几乎无损，但在 3-bit 下 Llama3.1-8B 骤降至 51.16、Qwen3-8B 骤降至 56.27，而 MatGPTQ 维持在 68.83 与 74.35，证明跨比特主码选择与加权误差补偿至关重要。
- **未优化比特宽度具备强插值能力**：虽然优化集合仅包含 $\{3, 4, 8\}$，直接切出的 6-bit 子模型在两个 8B 模型上均落在独立 6-bit GPTQ 的方差范围内，且实现近乎全精度恢复。
- **MatQuant 在 Attention+FFN 全层 PTQ 下低比特失稳**：原版基于 OmniQuant 的 MatQuant 在 3-bit Llama3.1-8B 上跌至 49.65，说明其梯度校准难以平滑扩展至包含注意力层的全模型低比特嵌套量化，而无梯度的 MatGPTQ 稳定得多。
- **系统吞吐受限于计算/访存边界**：CUDA 核在显存受限的小批量区间表现极佳，但当批量增至约 16–32 进入计算受限区后，相对专用的 4/8-bit Marlin 内核或 cuBLAS 的优势会逐步收窄。

## 亮点与洞察
- **零开销重中心化切片**：把截断误差补偿项 $\delta_r = (2^{c-r}-1)/2$ 直接折算进共享零点，既消除了 MatQuant 读取第 $r+1$ 位与 `clamp` 的硬件痛点，又在理论上达到了固定嵌套网格下的最小均方根重构误差，这一思路可直接迁移到任意均匀整数前缀压缩格式。
- **极简共享格式与精确 OBS 推广的结合**：论文最令人眼前一亮的洞察是，多精度切片共用相同的剩余权重与层 Hessian，因此把单精度误差换成 $\lambda$ 加权平均误差即可直接得到多精度联合目标的精确 OBS 更新，以约 4 MB 的列级开销和 35 分钟耗时取代数小时乃至十余小时的梯度优化。
- **5 组位平面布局兼顾静态省显存与动态切精度**：将 8-bit 码拆分为 `{1-2, 3, 4, 5-6, 7-8}` 位平面并离线重排至 tensor-core 寄存器格式，不增加任何额外存储却同时支持 2/3/4/6/8-bit 的严格 $r$-bit 读取，为渐进混合精度解码或逐层异构比特分配提供了即插即用的底层算子基础。

## 局限与展望
- **超低比特与浮点量化尚未攻克**：作者坦言当前基于 GPTQ 和标准分组大小（128）的方法在 2-bit 等超低比特下的精度恢复仍然吃力，且真前缀常数偏移 $\delta_r$ 仅适用于加性整数格式，难以直接套用于尾数/指数呈乘性关系的浮点格式（如 FP8/FP4）。
- **评测规模与硬件覆盖范围有限**：主精度实验集中在两个 8B 稠密模型（Llama3.1-8B-Instruct 与 Qwen3-8B），尚未验证 70B+ 超大模型或 MoE 架构上的精度保持情况；同时 CUDA 内核仅针对 Ampere/Ada/Hopper，尚未覆盖 Blackwell 新架构或 Hopper 专属的 TMA/WGMMA 优化。
- **可改进方向**：可将 MatGPTQ 的跨比特目标与旋转变换（如 QuaRot/SpinQuant）或向量量化结合以突破 2-bit 瓶颈，并面向 Hopper/Blackwell 借鉴 Machete 引入异步张量核指令以拓宽大批量计算受限区的加速边界。

## 相关工作与启发
- **vs MatQuant (ICML 2025)**：MatQuant 开创了共享缩放因子的嵌套整数框架，但依赖 QAT/OmniQuant、需读 $r+1$ 位并钳位、且无开源实现与推理核；MatGPTQ 改用无梯度 one-shot GPTQ 与真前缀重中心化切片，将量化耗时从 ~7 小时压缩至 ~35 分钟，在 3-bit 全层量化上显著领先并补齐了端到端 CUDA 核与 vLLM 集成。
- **vs Any-Precision-LLM (ICML 2024)**：AP 从低比特质心模型逐位向上扩充，支持精确 $r$-bit 读取且量化耗时同为 ~35 分钟，但需存储逐层逐精度的质心查找表（10 GB 权重）且仅支持 $b \le 16$ 解码核；MatGPTQ 仅需 8 GB 共享缩放权重，在 3/4-bit 精度上更具优势并完整支持预填充与大批量推理。
- **vs AnyBCQ (ICLR 2026)**：AB 基于二进制编码量化逐层叠加二进制基与独立缩放因子，精度强劲但权重膨胀至 13 GB、量化耗时达 ~18 小时，且仅提供 batch size = 1 的 SIMT 解码核；MatGPTQ 以更简单的单一缩放格式、更小体积与更快校准速度取得相近甚至更高的精度，并在各类批量下均实现更快的推理吞吐。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 Matryoshka 嵌套量化优雅地重述为多精度 OBS 误差补偿并提出零开销真前缀重中心化，算法与系统协同紧密。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖多任务下游评测、三随机种子统计显著性检验、权重消融、独立内核微基准及 Transformers/vLLM 端到端吞吐，但精度评测模型规模限于 8B。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、对比表格直观，算法推导与底层 CUDA 核设计交代详尽且自洽。
- 价值: ⭐⭐⭐⭐⭐ 首个开源且接入 vLLM 的实用化 Matryoshka PTQ 端到端方案，兼顾最紧凑权重与高吞吐推理，工程落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[AAAI 2026\] First-Order Error Matters: Accurate Compensation for Quantized Large Language Models](../../AAAI2026/model_compression/first-order_error_matters_accurate_compensation_for_quantized_large_language_mod.md)
- [\[ICLR 2027\] SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability](sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability.md)
- [\[ICLR 2026\] SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality](../../ICLR2026/model_compression/ssdi8_accurate_and_efficient_8-bit_quantization_for_state_space_duality.md)
- [\[ACL 2025\] Spectra 1.1: Scaling Laws and Efficient Inference for Ternary Language Models](../../ACL2025/model_compression/scaling_laws_and_efficient_inference_for_ternary_language_models.md)

</div>

<!-- RELATED:END -->
