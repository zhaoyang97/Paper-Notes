---
title: >-
  [论文解读] MobileMoE: Scaling On-Device Mixture of Experts
description: >-
  [NeurIPS 2026][LLM效率][混合专家模型 (MoE)] 针对端侧算力与 DRAM 内存严苛约束，Meta 提出首个面向次十亿级活跃参数的 MobileMoE 架构家族（0.3B–0.9B 活跃/1.3B–5.3B 总参数），通过端侧专用 MoE 缩放法则与四阶段全流程训练配方，配合定制融合算子在智能手机上实现高达 1.8–3.8 倍的预填充加速与 2.2–3.4 倍的解码加速。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "混合专家模型 (MoE)"
  - "端侧部署"
  - "缩放法则"
  - "量化感知训练"
  - "移动端推理内核"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MobileMoE: Scaling On-Device Mixture of Experts

**会议**: NeurIPS 2026  
**arXiv**: [2605.27358](https://arxiv.org/abs/2605.27358)  
**领域**: 大模型高效推理与部署  
**关键词**: 混合专家模型 (MoE), 端侧部署, 缩放法则, 量化感知训练, 移动端推理内核  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/](https://papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/)  

## 一句话总结
针对端侧算力与 DRAM 内存严苛约束，Meta 提出首个面向次十亿级活跃参数的 MobileMoE 架构家族（0.3B–0.9B 活跃/1.3B–5.3B 总参数），通过端侧专用 MoE 缩放法则与四阶段全流程训练配方，配合定制融合算子在智能手机上实现高达 1.8–3.8 倍的预填充加速与 2.2–3.4 倍的解码加速。

## 研究背景与动机
混合专家模型（MoE）已成为数百亿乃至数千亿参数前沿大模型的主流架构，凭借稀疏路由在扩大模型容量的同时显著压低单 token 推理计算量。然而，在以智能手机、可穿戴设备和具身智能体为代表的边缘侧，现有端侧小语言模型（如 MobileLLM、SmolLM 等）依然被稠密架构（Dense）所统治。端侧场景同时面临受限的计算算力与严格的设备内存（DRAM）双重瓶颈，而在活跃参数低于十亿（Sub-billion active parameters）的端侧极限区间内，MoE 是否具备实用优势、如何兼顾内存占用与计算效率，此前从未得到系统性的探索。

现有的神经网络缩放法则（如 Chinchilla 或常规 MoE 缩放定律）主要面向云端服务器场景，默认拥有充裕的显存并通过多卡张量/专家并行来分摊成本。若直接将云端经验机械照搬到端侧，会面临核心矛盾：MoE 的总参数量（$N_{\text{total}}$）直接决定了模型在移动端 DRAM 中的静态权重驻留与换页开销，而活跃参数量（$N_{\text{act}}$）才决定端侧前向推理的 FLOPs 与访存带宽。若缺乏在真实内存与算力双重约束下的联合优化模型，盲目增加专家数量会导致内存溢出，而专家切分过粗又无法发挥稀疏化的表征优势。

为了在移动端突破稠密模型的帕累托边界，本文提出了首个面向端侧硬件特性的联合优化 MoE 缩放法则，系统性推导了端侧 MoE 的最优架构超参数配置。**核心 idea：通过联合约束端侧 DRAM 内存（INT4 权重与 INT8 KV Cache 上限）与推理计算量（$2N_{\text{act}}$），推导出次十亿级活跃参数端侧 MoE 的最优甜点区（适度稀疏 $E=8$、细粒度切分 $g=8$ 与常开共享专家 $s=\checkmark$），并结合全流程四阶段训练配方与定制端侧融合 MoE 算子，在真实手机端实现对稠密基线的倍数级加速与精度跨越。**

## 方法详解

### 整体框架
MobileMoE 的构建包含三个紧密耦合的系统层级：首先基于端侧硬件预算建立联合优化目标，利用端侧 MoE 缩放法则推导出计算与内存双重最优的模型架构；随后依托全开源数据构建端到端四阶段训练管线，依次完成通用预训练、领域扩展中期训练、指令微调与 INT4 量化感知训练；最终在部署侧针对移动端 CPU 缺乏原生稀疏算子的问题，开发专用的内存连续重排与算子融合推理内核，打通端侧部署落地的最后一公里。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["端侧硬件约束输入<br/>DRAM 内存上限 M + 算力上限 F"] --> B["端侧 MoE 缩放法则与架构甜点区推导<br/>E=8 适度稀疏 + g=8 细粒度 + 共享专家"]
    B --> C["四阶段端到端训练配方<br/>预训练 PT → 中期扩展 MT → 监督微调 SFT → INT4 QAT"]
    C --> D["端侧定制融合 MoE 推理算子<br/>计数排序重排 + 融合 Grouped GEMM + INT4/INT8 混合执行"]
    D --> E["旗舰智能体落地部署<br/>骁龙 8 Elite / 苹果 A18 Pro 实时双端验证"]
```

### 关键设计

**1. 端侧联合约束缩放法则：在内存与算力双重边界下解算架构甜点区**

云端 MoE 架构设计往往只关注给定训练 FLOPs 下的损失最优，而端侧部署必须将总参数对应的驻留内存与单 token 推理的活跃算力纳入同一个优化函数。论文将端侧 MoE 损失建模为关于活跃参数 $N_{\text{act}}$、训练词数 $D$、转换后专家数 $\hat{E}$ 及细粒度/共享专家架构参数 $x$ 的联合方程：
$$\mathcal{L}(N_{\text{act}},D,\hat{E},x)=A_{x}\hat{E}^{\delta_{x}}N_{\text{act}}^{\alpha_{x}+\gamma_{x}\ln\hat{E}}+B_{x}\hat{E}^{\omega_{x}}D^{\beta_{x}+\zeta_{x}\ln\hat{E}}+c_{x}$$
并引入显式的移动端内存开销代理函数约束 $\mathcal{M}(N_{\text{total}}, T) \le M$（式中量化权重占 $\frac{b_w}{8}N_{\text{total}}$，KV Cache 在上下文 $T$ 下占 $\frac{b_{\text{kv}}}{8}\cdot 2Tn_l n_{\text{kv}}d_h$）。通过分步消融拟合解算发现：
- **专家数量稀疏度（$E$）**：在固定活跃参数下，$E=8$ 展现了最佳的内存-效果帕累托平衡，当 $E \ge 16$ 时收益急剧递减，而 $E=32$ 甚至出现性能回退且突破 5GB 移动端内存红线；
- **专家细粒度（$g$）**：将专家均分为 $g$ 个子专家时，参数总量与活跃量保持不变，细粒度组合能指数级丰富路由路径，实验确立 $g=8$（即 64 个细粒度子专家，Top-8 激活）为算力与步进效率的最优平衡点（$g=16$ 步进耗时骤增 50% 但损失几乎不降）；
- **共享专家（$s$）**：用 1 个常开共享专家替代 4 个路由活跃子专家（总参数与活跃参数恒定），为模型提供了捕获全局通用语言规律的稳定通路，显著改善了训练吞吐与收敛损失。由此正式确立了 MobileMoE-S/M/L 三款规格（活跃参数分别为 0.3B/0.5B/0.9B，总参数分别为 1.3B/2.8B/5.3B）。

**2. 兼顾稳定性与吞吐的四阶段全开源训练配方**

针对端侧微型 MoE 极易发生专家分配塌陷、细粒度 GEMM 算子发射开销巨大以及量化精度损失等难题，论文设计了端到端的四阶段递进式训练管线：
- **通用预训练（PT，~6T tokens）**：采用网页数据为主（>60%）的多领域开源混合集。为保障路由稳定性，抛弃反向传播梯度惩罚的传统辅损，采用**无辅助损失负载均衡**（Auxiliary-loss-free balancing，动态偏置更新率 $\lambda_{\text{lb}}=10^{-3}$），并辅以 Router $z$-loss 正则化（$\lambda_z=10^{-4}$）和独立 Sigmoid 门控打分；针对 60 个细小 FFN 串行执行低效的问题，在预训练阶段采用 Drop-and-pad 分发策略（容量因子 1.5），将各专家计算打包为单次融合分组矩阵乘法（Grouped GEMM/GMM），配合专家并行（$\text{EP}=4$）大幅提升训练硬件利用率；
- **领域中期扩展（MT，~500B tokens）**：将上下文长度从 2k 平滑拓展到 8k，同时大幅下调网页比例（62% 降至 8.5%），重点强化知识（32.2%）、代码（22.1%）与数学（21.2%）的高质量合成及精选语料，促使路由专家加速形成领域专业化；
- **指令监督微调（SFT，>80M 样本）**：覆盖 28 个公开数据集的全任务微调。在此阶段果断切换为**无丢弃分发（Dropless token dispatching）**，避免因丢弃 token 破坏结构化问答指令的自洽逻辑；
- **量化感知微调（QAT，INT4 精度）**：为使模型完全适配移动设备，采用对称分组 INT4 权重量化（Group size 32）与 INT8 动态激活量化，且在整个 QAT 期间**强制将 MoE 门控路由网络保持在 FP32 精度**，仅付出 ~0.5% 的额外内存即可彻底避免低比特量化扰动导致的路由决策震荡。

**3. 面向移动端 CPU 的定制连续重排与全算子融合内核**

针对移动端主流推理框架（如 ExecuTorch、XNNPACK）缺乏针对 MoE FFN 原生优化的短板，设计了定制端侧 MoE 算子：
- **稀疏分发的密集化转换**：在 token 路由打分后，先通过轻量级计数排序（Counting sort）将分配给同一专家的 token 索引重排为物理内存连续块，从而将稀疏离散的专家调用转化为单次高效的密集批处理 INT4 GEMM 操作；
- **层内全子操作极致融合**：将 Top-$k$ 专家筛选、token 分发、各专家的门控与升维投影（Gate & Up Projection 拼接融合）、SwiGLU 激活计算、降维投影（Down Projection）以及加权聚合写回（Weighted-scatter unpermute）全部融合成单一底层算子，消除了多次 kernel 启动和中间激活值重复量化反量化的往返显存访存开销。

### 损失函数 / 训练策略
预训练与中期训练采用自回归交叉熵损失，并在路由层叠加 router $z$-loss 正则化项以防止对数几率数值溢出：
$$\mathcal{L}_{z} = \lambda_z \frac{1}{B \cdot T} \sum_{t=1}^{BT} \ln^2 \left( \sum_{i=1}^{E} e^{z_i(t)} \right)$$
其中 $\lambda_z=10^{-4}$。专家负载均衡通过在线统计 token 负载并直接更新门控偏置项 $b_i \leftarrow b_i + \lambda_{\text{lb}} \cdot (\bar{f} - f_i)$ 实现，不向主干反向传播辅助梯度。QAT 阶段在 SFT 检查点基础上采用可微伪量化公式更新模型权重：
$$\tilde{\mathbf{W}}_g = s_g \cdot \text{clamp} \left( \left\lfloor \frac{\mathbf{W}_g}{s_g} \right\rceil, -8, 7 \right), \quad s_g = \frac{2 \max(|\mathbf{W}_g|)}{15}$$
确保量化后的 INT4 权重能最大程度拟合原始全精度表达能力。

## 实验关键数据

### 主实验
在涵盖常识推理、知识问答、科学、阅读理解和数学推理的 14 个核心基础基准测试中，MobileMoE 与同级别端侧开源基准在全精度基座模型及指令微调模型下的综合对比结果如下表所示：

| 模型 | 类型 | 活跃参数 / 总参数 | MMLU (5-shot) | GSM8K (8-shot) | HellaSwag | DROP (3-shot) | 14项基准均分 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 3 270M** | Dense | 270M / 270M | 26.7 | 1.8 | 41.4 | 14.2 | 33.5 |
| **SmolLM2 360M** | Dense | 362M / 362M | 25.2 | 5.3 | 56.5 | 17.9 | 39.3 |
| **MobileMoE-S (Base)** | MoE | **272M / 1.3B** | **43.7** | **36.2** | **58.9** | **39.0** | **46.5** |
| **Qwen3.5 0.8B** | Dense | 749M / 749M | 48.2 | 44.1 | 54.9 | 39.6 | 46.4 |
| **MobileLLM-Pro** | Dense | 1.1B / 1.1B | 32.3 | 6.6 | 66.2 | 22.5 | 47.0 |
| **Llama 3.2 1B** | Dense | 1.2B / 1.2B | 31.4 | 7.3 | 64.2 | 27.9 | 42.5 |
| **OLMoE-1B-7B (Base)**| MoE | 1.3B / 6.9B | 52.6 | 12.3 | 77.0 | 29.8 | 52.4 |
| **MobileMoE-M (Base)** | MoE | **528M / 2.8B** | **54.7** | **51.6** | **68.3** | **58.5** | **55.4** |
| **Qwen3.5 2B** | Dense | 1.9B / 1.9B | 54.1 | 65.3 | 65.9 | 53.6 | 53.3 |
| **MobileMoE-L (Base)** | MoE | **922M / 5.3B** | **59.6** | **55.7** | **74.6** | **64.7** | **59.8** |

在经由 SFT 微调后，MobileMoE-L 的 14 项基准均分提升至 **60.1%**，GSM8K 跃升至 **77.6%**，不仅全方位超越了活跃参数大 40% 的开源 SOTA 稀疏模型 OLMoE-1B-7B（SFT 均分 55.6%），还在代码生成（HumanEval 65.2% vs 36.0%）与高阶数学（MATH-500 32.2% vs 8.4%）上形成了绝对代差优势。

### 消融实验与移动端实测
下表汇集了基于三星 Galaxy S25（骁龙 8 Elite，4 CPU 线程）在真实提示词输入下，MobileMoE 各版本经 INT4 QAT 后与端侧代表性稠密基线 MobileLLM-Pro 的移动端端到端运行性能消融对比：

| 模型 | INT4 权重大小 | 14项均分 (QAT) | 首字延迟 TTFT (1k 输入) | 解码吞吐 (1k 输入) | 峰值内存 RSS (1k 输入) | 峰值内存 RSS (8k 输入) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MobileLLM-Pro** | 0.55 GB | 45.5% | 4.26 s | 45.8 tok/s | 0.98 GB | 1.91 GB |
| **MobileMoE-S** | 0.68 GB | 44.0% | **2.01 s (2.1×加速)** | **112.0 tok/s (2.4×加速)** | 1.02 GB | **1.49 GB (降低22%)** |
| **MobileMoE-M** | 1.48 GB | 52.5% (+7.0) | 4.32 s (基本持平) | 64.6 tok/s (1.4×加速) | 2.12 GB | 2.77 GB |
| **MobileMoE-L** | 2.75 GB | 57.8% (+12.3)| 8.99 s | 36.6 tok/s | 3.87 GB | 4.71 GB (< 5GB 红线) |

### 关键发现
- **端侧 MoE 带来计算与显存双重红利**：在保持相当的 INT4 静态内存下，MobileMoE-S 相比 MobileLLM-Pro 在预填充阶段取得 1.8–3.8 倍提速，解码阶段取得 2.2–3.4 倍提速；且长文本（8k）下得益于更少的网络层数及紧凑 KV Cache，运行时峰值驻留内存（Peak RSS）反而比稠密模型低 22%。
- **真实 prompt 评估展现 MoE 动态特性**：传统基于重复 token 的虚构测试（Dummy prompts）会使 MoE 的路由严重局限在少数专家上，导致测出的峰值内存被严重低估 1.2–2.1 倍；必须使用多领域真实 Prompt 才能精确揭示端侧 MoE 在真实换页与专家调度下的实际资源开销。
- **微调阶段解禁 Dropless 是推理飞跃的基石**：预训练阶段采用 Drop-and-pad 对齐 GMM 算子极大加速了吞吐；而在 SFT 阶段必须无丢弃（Dropless），否则丢弃关键指令 token 会直接导致数学推理（GSM8K）与指令遵循能力发生严重退化。

## 亮点与洞察
- **将端侧内存硬指标显式代入缩放定律方程**：突破了以往 Scaling Law 只研究算力与词元分配的局限，推导出以 INT4/INT8 手机 DRAM 预算为物理天花板的微型 MoE 最优结构，终结了端侧是否适合做 MoE 的行业争议。
- **端侧算子工程填补软硬件脱节断层**：巧妙利用计数排序将离散路由的 token 按专家地址在内存中排布连续，把原本令移动端多核处理器陷入瓶颈的碎片化小矩阵乘，无缝转换为底层的批处理密集 GEMM，实现了理论算力收益到真实硬件性能的完整转化。
- **可复用的端侧 MoE 训练架构典范**：全开源数据构建的 PT→MT→SFT→INT4 QAT 四阶段范式，以及“路由层全程锁定 FP32 + 无辅助损失偏置更新”的操作细节，为后续端侧轻量化稀疏模型的训练提供了经过充分检验的标准基准。

## 局限与展望
- **缺乏移动端专用 NPU 深度集成**：当前推理内核主要针对高通与苹果处理器的移动端 CPU 多线程进行优化，在异构端侧加速器（如 Hexagon NPU、Apple Neural Engine）上的稀疏算子调度与动态内存加载仍待打通。
- **尚未引入强化学习思维链推理（RL/CoT）**：在高级逻辑推理与超长思考方面，MobileMoE 仍落后于配备强化学习和长思考模式的 Qwen3.5 等前沿基线，未来可将端侧轻量级 GRPO 与思维链展开结合。

## 相关工作与启发
- **vs MobileLLM / MobileLLM-Pro**: 传统端侧顶流模型全面采用 Deep-and-thin 的稠密设计，在提升能力时不可避免地大幅增加前向推理延迟；MobileMoE 证明了次十亿级稀疏 MoE 能以不到其三分之一的前向计算量实现更优的模型表征。
- **vs OLMoE-1B-7B**: OLMoE 采用 64 个路由专家与 Top-8 激活但缺少常开共享专家，模型规模（1.3B 活跃/6.9B 总参）超出主流手机轻量化日常运行上限；MobileMoE 证明了引入共享专家结合细粒度切分，能以小得多的参数体量实现全面能力反超。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ (首次系统建立端侧 MoE 硬件联合优化缩放法则并打破端侧稠密惯性)
- 实验充分度: ⭐⭐⭐⭐⭐ (14 个基础基准+8 个高阶基准，配合双端真实旗舰手机多维度详细硬件 Profiling)
- 写作质量: ⭐⭐⭐⭐⭐ (逻辑推导环环相扣，从数学表征、架构设计到落地优化层次分明)
- 价值: ⭐⭐⭐⭐⭐ (为生成式边缘 AI 与移动端本地大模型落地树立了里程碑式的范式标杆)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Dynamic Expert Sharing: Decoupling Memory from Parallelism in Mixture-of-Experts Diffusion LLMs](https://papernotes.org/NeurIPS2026/llm_efficiency/dynamic_expert_sharing_decoupling_memory_from_parallelism_in_mixture_of_experts/)
- [\[NeurIPS 2026\] Emo: Pretraining Mixture of Experts for Emergent Modularity](emo_pretraining_mixture_of_experts_for_emergent_modularity.md)
- [\[NeurIPS 2026\] Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)
- [\[NeurIPS 2026\] Load Balancing Mixture of Experts with Similarity Preserving Routers](load_balancing_mixture_of_experts_with_similarity_preserving_routers.md)
- [\[NeurIPS 2026\] A Statistical Theory of Gated Attention through the Lens of Hierarchical Mixture of Experts](https://papernotes.org/NeurIPS2026/llm_efficiency/a_statistical_theory_of_gated_attention_through_the_lens_of_hierarchical_mixture/)

</div>

<!-- RELATED:END -->
