---
title: >-
  [论文解读] DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation
description: >-
  [NeurIPS 2026][强化学习][Triton算子生成] DRTriton 通过 CSP-DAG 算法大规模合成满足张量形状约束的 PyTorch 计算图，结合解耦正确性与加速比奖励的课程强化学习（DRPO）与测试期算子融合搜索，使 7B 语言模型在 KernelBench Level 2 任务上取得 92% 的算子加速率。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "Triton算子生成"
  - "合成数据"
  - "约束满足问题"
  - "解耦奖励策略优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation

**会议**: NeurIPS 2026  
**arXiv**: [2603.21465](https://arxiv.org/abs/2603.21465)  
**领域**: 强化学习  
**关键词**: Triton算子生成, 强化学习, 合成数据, 约束满足问题, 解耦奖励策略优化  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/](https://papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/)  

## 一句话总结
DRTriton 通过 CSP-DAG 算法大规模合成满足张量形状约束的 PyTorch 计算图，结合解耦正确性与加速比奖励的课程强化学习（DRPO）与测试期算子融合搜索，使 7B 语言模型在 KernelBench Level 2 任务上取得 92% 的算子加速率。

## 研究背景与动机
生成式 AI 模型的爆发式增长对底层 GPU 算子的执行效率提出了极高要求，工业界迫切需要深度优化的 CUDA/Triton 算子以削减推理与训练开销。然而，手工编写高效 GPU 算子极度依赖领域专家的体系结构经验与试错调优，例如 FlashAttention 的研发历经数年打磨，随着新模型架构的快速演进，纯手工开发模式已无法满足算子创新的吞吐需求。尽管 Triton 等领域专用语言降低了 GPU 编程门槛，但如何将灵活的 PyTorch 参考实现自动转换为极致优化的算子仍是巨大挑战。

利用大语言模型（LLM）进行代码生成为算子自动化转化提供了新路径，但前沿通用模型（如 GPT-5.2、Claude-Sonnet-4.5）在跨层算子融合与并行调度生成上仍频频失败。现有针对性工作（如 AutoTriton、TritonRL）严重受限于从开源代码仓库挖掘的有限数据集（通常仅 1 万余条真实样本），样本规模的匮乏制约了模型泛化性。更核心的矛盾在于强化学习阶段的稀疏奖励瓶颈：真实代码的复杂度与算子组合缺乏阶梯控制，若过早向模型输入复杂的深层计算图，模型往往难以通过编译或产生数值误差，陷入长期零奖励的恶性循环，导致梯度信号崩溃与训练 token 的严重浪费。

本文的切入角度是打破对真实开源代码的依赖，转而以程序合成的方法自底向上构建无限且难度可控的训练环境。**核心 idea：通过基于约束满足问题的有向无环图生成算法（CSP-DAG）均匀采样大规模语法与维度自洽的 PyTorch 程序，并采用正确性与加速比解耦的双奖励课程强化学习（DRPO），使模型由简入繁习得算子生成与融合能力，再辅以测试期图切分搜索实现复杂算子的最优融合。**

## 方法详解

### 整体框架
DRTriton 的核心目标是将用户输入的任意 PyTorch 计算图转换为高吞吐、数值完全对齐的 Triton 算子，整体流程涵盖数据合成、冷启动微调、课程强化学习与推理期搜寻四个核心阶段。首先，框架基于 61 种基础 PyTorch 算子，通过 CSP-DAG 生成严格满足形状兼容性与算力/显存约束的合成计算图，并依算子数量离散化为难度级别；随后，利用极少量单算子样本经由 SFT 注入 Triton 基础语法语义；在 RL 阶段，基于 Triton 验证器提供的编译、防作弊与数值校验反馈，执行解耦奖励策略优化（DRPO）；最后，在推理复杂网络时，测试期搜索模块将计算图拆解为候选片段，自动寻找最佳算子融合策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["算子池与规格约束<br/>61种PyTorch算子 + FLOPs/尺寸边界"] --> B["CSP-DAG 程序合成<br/>DAG拓扑采样 + CP-SAT求解张量维度"]
    B --> C["SFT 冷启动预热<br/>2,026个单算子样本注入语法结构"]
    C --> D["解耦奖励课程强化学习 (DRPO)<br/>正确性与加速比解耦 + 难度渐进跃迁"]
    D --> E["测试期组合搜索<br/>O(n)子图片段提取 + 独立校验 + 耗时测算"]
    E --> F["最终优化输出<br/>高性能 Triton/PyTorch 混合执行方案"]
```

### 关键设计

**1. CSP-DAG 程序合成算法：保证算子空间均匀覆盖与张量形状严格兼容**
以往合成代码多依赖通用大模型自由生成，极易产生维度失配或类型非法的无效代码。针对这一痛点，CSP-DAG 将 PyTorch 程序生成拆解为“拓扑图构建”与“张量维度约束满足求解”两步。第一步维护候选张量列表，迭代采样计算型算子（OpCompute）或生成型算子（OpCreate）构建有向无环图；第二步将网络中所有张量边的阶数 $n$ 与维度变量 $s_1, \dots, s_n$ 形式化为约束满足问题（CSP）。针对 Elementwise、Reduce、Matmul、Transpose、ConvNd 等各类算子的代数规律，统一通过右对齐维度机制规范广播与收缩规则，同时施加整网全局计算量与参数量约束：
$$\text{FLOPS}_{\text{min}} \le \sum_{\text{op} \in \text{nodes}} \text{flops}(\text{op}) \le \text{FLOPS}_{\text{max}}, \quad \text{SIZE}_{\text{min}} \le \sum_{e \in \text{edges}} \text{numel}(e) \le \text{SIZE}_{\text{max}}$$
利用 Google CP-SAT 求解器在 1-2 秒内即可解析出可行张量形状，不仅保证 100% 语法与执行合法性，且生成程序的平铺函数式风格天然对齐 PyTorch `torch.export` 的底层中间表示（IR）。

**2. 解耦奖励强化学习（DRPO）：缓解早期稀疏奖励并协同优化正确性与加速比**
在常规 RLVR（如 GRPO）中，若将编译通过、数值对齐与执行耗时揉合为一个单一标量奖励，在训练初期的极低成功率下，梯度信号会因极度稀疏而失效；同时，一旦模型偶尔产出正确解，缺乏区分度的奖励难以驱动模型在多个正确解中精细追求极致硬件速度。DRTriton 采用 DRPO 目标，显式将正确性二值判别与速度奖励解耦。对于给定输入查询 $q$ 及采样输出集合，分别聚类出正确集合 $\mathcal{S}_+(q)$ 与错误集合 $\mathcal{S}_-(q)$，其优化目标定义为：
$$\min_{\theta} -\frac{1}{n} \sum_{i=1}^n \sum_{o \in \mathcal{S}_+(q_i)} \omega(o|q) s_\theta(o, q) + \tau \log \Big( \frac{1}{|\mathcal{S}_-(q_i)|} \sum_{o' \in \mathcal{S}_-(q_i)} \exp \big( \frac{s_\theta(o', q)}{\tau} \big) \Big) + \beta \big[ \mathbb{D}_{\text{KL}}(\pi_{\text{old}} || \pi_\theta) - \delta \big]_+^2$$
其中对正确样本通过加速比对数函数 $r_s(o|q) = \log(t_{\text{torch}} / t_{\text{triton}})$ 进行指数归一化加权 $\omega(o|q) \propto \exp(r_s(o|q) / \lambda)$；对错误样本采用 log-sum-exp 动态施加更严厉的惩罚；并通过平方铰链截断 KL 项约束策略漂移。这种解耦设计使得正确性梯度的建立不被速度噪声干扰，而速度权重又能在正确分布内持续引导模型倾向显存合并访存与合理分块。

**3. 课程推进与严格三阶 Triton 验证器：保障自适应难度跃迁与防作弊评测**
在训练过程中，若直接向初学者模型推送 5 个以上算子融合的长代码，模型几乎无法探索到有效梯度。DRTriton 依据包含的计算型算子数设定难度等级（Level $k$ 对应 $k$ 个算子），当模型在当前难度的保留验证集上 Pass@1 达到 50% 时自动递进至下一阶段（依次经历 Level 1 的 20k、Level 2 的 60k、Level 5 的 20k）。为了向强化学习提供绝对可信的真理信号，设计了三阶验证器：（1）语法级静态检查，确认包含 `@triton.jit` 并通过 JIT 编译；（2）保真度测试（Faithfulness Validation），采用猴子补丁（monkey-patch）将 Triton 算子替换为空操作（no-op），若输出未发生改变则判定模型仅抄袭了 PyTorch 原生调用并直接判负，彻底封堵作弊漏洞；（3）正确性数值比对，生成 5 组随机输入测试用例，严格对齐 PyTorch 与 Triton 运行结果。

**4. 测试期组合搜索：以线性开销化解复杂大图的单算子生成崩溃**
当面对包含数十个算子的端到端复杂模型架构时，受限于单核上下文与 GPU 共享内存/寄存器容量，试图将整张图硬塞进单个 Triton 算子极易引发编译失败或性能倒挂。DRTriton 设计了测试期算子切分搜索机制。对于包含 $n$ 个顺序算子的计算图，算法枚举所有长度 $l \in \{1, 2, \dots, \min(5, n)\}$ 的连续算子子序列片段，提取出 $m = O(n)$ 个候选片段；随后调用模型为每个片段独立生成并验证局部 Triton 算子，构建候选混合执行图并实测端到端运行时间，最终挑出加速效益最大化的混合部署方案。该方案在保持 $O(n)$ 线性复杂度的同时，使复杂任务在测试期的加速率产生了反直觉的跃升。

### 损失函数 / 训练策略
训练分为两个阶段。阶段一为 SFT 预热：使用 2,026 个经 DeepSeek-R1 与 GPT-5.2 生成并通过严格验证的单算子 PyTorch-Triton 对，在 Qwen-2.5-Coder-7B-Instruct 上以学习率 $2 \times 10^{-6}$、批大小 64 训练 10 个 epoch，耗时约 2 小时。阶段二为三阶段课程 DRPO：分别使用 20k（Level 1）、60k（Level 2）和 20k（Level 5）合成程序，超参数设置为学习率 $1 \times 10^{-6}$、$(\beta_0, \tau, \lambda) = (100, 5, 0.1)$、KL 阈值 $\delta = 0.001$，每个 prompt 生成 8 个 rollout。在 8 卡 H100 集群上总训练耗时约 10 天。

## 实验关键数据

### 主实验
在涵盖 4 个难度层级、共 400 个样本的合成基准，以及 250 个工业级任务的 KernelBench 真实基准上，与前沿商用模型、开源大模型及专用算子生成模型进行了系统性对比。

| 基准测试 | 评估指标 / 难度 | DRTriton (ours) | GPT-5.2 | Claude-Sonnet-4.5 | AutoTriton |
|---|---|---|---|---|---|
| **Synthetic** (Level 1) | 准确率 Acc (%) | **87** | 54 | 68 | 36 |
| **Synthetic** (Level 1) | 加速占比 Faster1 (%) | **32** | 17 | 14 | 7 |
| **Synthetic** (Level 2) | 准确率 Acc (%) | **75** (搜索后 **96**) | 43 | 49 | 15 (搜索后 45) |
| **Synthetic** (Level 2) | 加速占比 Faster1 (%) | **54** (搜索后 **78**) | 35 | 29 | 8 (搜索后 22) |
| **Synthetic** (Level 5) | 准确率 Acc (%) | **15** (搜索后 **99**) | 5 | 7 | 2 (搜索后 61) |
| **Synthetic** (Level 5) | 加速占比 Faster1 (%) | **10** (搜索后 **89**) | 5 | 3 | 1 (搜索后 34) |
| **Synthetic** (Level 20) | 准确率 / 加速占比 (%) | 0 / 0 (搜索后 **99 / 86**) | 0 / 0 | 0 / 0 | 0 / 0 (搜索后 96 / 80) |
| **Synthetic** (全部) | 几何平均加速比 (Avg.) | **1.20×** (搜索后 **1.57×**) | 1.34× | 0.68× | 1.08× (搜索后 1.18×) |
| **KernelBench** (Level 1) | Acc / 优于Eager / 优于Compile (%) | **69 / 17 / 12** | 40 / 23 / 23 | 46 / 8 / 8 | 44 / 12 / 6 |
| **KernelBench** (Level 2) | Acc / 优于Eager / 优于Compile (%) | **96 / 92 / 56** | 32 / 23 / 11 | 36 / 19 / 12 | 89 / 32 / 19 (带搜索) |
| **KernelBench** (Level 3) | Acc / 优于Eager / 优于Compile (%) | **76 / 54 / 34** | 30 / 18 / 10 | 36 / 12 / 12 | 86 / 48 / 20 (带搜索) |

### 消融实验
针对速度奖励函数构造形式（在 Stage 1 数据上基于 Qwen-2.5-Coder-1.5B 评测）与强化学习策略架构进行了详细消融验证。

| 实验配置 / 变体 | Level 1 准确率 Acc (%) | 加速占比 Faster1 (%) | 核心现象与说明 |
|---|---|---|---|
| **对数速度奖励 Logarithmic**（$r_s = \log(t_{\text{torch}}/t_{\text{triton}})$） | **42.3** | **18.6** | 梯度平滑，对离群加速比具有适度压缩效果，综合最优 |
| 幂函数奖励 Power ($\alpha = 0.25$) | 38.1 | 14.4 | 次优表现，低幂次减缓了极端值冲击 |
| 幂函数奖励 Power ($\alpha = 0.50$) | 30.9 | 5.2 | 随幂次增加，奖励方差变大，准确率与加速比双双下滑 |
| 幂函数奖励 Power ($\alpha = 0.75$) | 30.9 | 2.1 | 奖励不稳定性加剧，模型收敛受阻 |
| 幂函数奖励 Power ($\alpha = 1.00$) | 32.0 | 3.1 | 线性比值使极快样本梯度过度主导，损害策略稳定性 |
| 强化学习算法对比：**DRPO** vs **GRPO** | DRPO 全面大幅领先 | DRPO 全面大幅领先 | GRPO 无法解耦准确性与速度信号，早期稀疏奖励导致收敛缓慢 |

### 关键发现
- **测试期搜索产生逆向难度增益**：在未加测试期搜索时，随着算子数从 Level 1 增至 Level 20，各模型的单核直出准确率迅速跌至 0%；但在引入测试期搜索后，Level 20 的准确率飙升至 99%，Faster1 达到 86%。这是因为复杂长程序包含了更多尚未被 PyTorch 融合的中间算子瓶颈，提供了更充裕的优化切分空间。
- **解耦奖励对早期 RLVR 的决定性作用**：对比同等数据下的 DRPO 与 GRPO，解耦后的 DRPO 在 Stage 1 表现出极其平稳的熵下降曲线与更快的准确率爬升，证明在代码生成任务中将“是否正确”与“是否高效”分道扬镳能够有效缓解奖励方差。
- **合成数据向真实工业级负载的强迁移性**：仅在 61 种合成算子构成的计算图上训练的 7B 模型，在 KernelBench Level 3（涵盖 MobileNet、VGG、MiniGPT 等整网）上取得了 76% 准确率与 34% 胜过 `torch.compile` 的执行速度，验证了程序合成技术在底层算子学习中的巨大潜力。

## 亮点与洞察
- **CSP-DAG 将程序生成转化为严格运筹求解**：摆脱了传统 LLM 生成合成代码时依赖 prompt 试错的脆弱性，通过 CP-SAT 求解器将高维张量广播规则与图依赖完全数学化，保证了大规模合成语料的零错误率与均匀覆盖。
- **保真度猴子补丁验证机制**：针对大模型写 GPU 代码时经常投机取巧“在 Python 层调用 PyTorch 兜底”的假算子作弊现象，通过在运行时将 Triton 内核强行替换为 no-op 实施因果校验，确保模型真正掌握了 GPU 硬件内核级编程。
- **模块无关的测试期切分搜索范式**：测试期搜索不仅能赋能 DRTriton，直接迁移至基线 AutoTriton 同样带来跨越式提升，将原本不可行的全图端到端直接生成降维为线性复杂度的局部优化拼装。

## 局限与展望
- **算子生态覆盖尚显有限**：目前 CSP-DAG 算子库仅支持 61 种常见稠密张量算子，尚未覆盖稀疏矩阵运算（Sparse Tensor）、动态控制流分支以及自定义外部 C++/CUDA 扩展。
- **后端编译器依赖性**：当前直接生成的目标语言受限于 Triton DSL，虽降低了编程复杂度，但针对非英伟达架构或需要极端细粒度寄存器/Warp级指令排布的场景（如手写 PTX/CUTLASS），仍需拓展向原生 CUDA 的生成支持。
- **搜索策略的局部贪心属性**：目前的测试期搜索主要枚举一维线性算子片段，对于具有复杂分支重汇聚结构的非线性 DAG，未来可探索更先进的图割（Graph Cut）与整数线性规划全局调度算法。

## 相关工作与启发
- **vs TorchInductor / TVM / Ansor**: 传统编译优化器依赖专家手写的模式匹配规则或预设调度模板，搜索空间被严格限制在已知模板内；DRTriton 借助大语言模型直接探索跨算子的定制化显存布局与分块逻辑，突破了固定模板上限。
- **vs AutoTriton / TritonRL**: 先前工作依赖从开源社区爬取的 1-2 万个有限真实样本，且使用耦合单一奖励导致训练初期奖励严重稀疏；DRTriton 利用 CSP-DAG 合成 10 万级样本，结合课程进阶与 DRPO 解耦奖励，解决了扩展性与稀疏奖励难题。
- **vs KernelEvolve / Astra 等多智能体优化系统**: 多智能体系统依赖多轮推理、分析与评测闭环，推理开销极高且上限受制于底座基模；DRTriton 专注于通过端到端强化学习直接提升单一开源 7B 模型的原生算子编写本领，两者在系统层面上完全互补。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将 CSP 约束求解引入计算图合成，并成功将解耦奖励强化学习应用于 GPU 内核自动生成。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖自建多阶合成基准与工业级 KernelBench，提供了详实的准确率、双基线加速比对比及消融实验。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，形式化定义清晰，附录提供了完整的算子约束规范与端到端转换案例。
- 价值: ⭐⭐⭐⭐⭐ 显著降低了工业级高性能算子研发的技术壁垒，为编译器优化与大模型代码生成结合树立了标杆范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning from Synthetic Data Improves Multi-hop Reasoning](../../ICLR2026/reinforcement_learning/learning_from_synthetic_data_improves_multi-hop_reasoning.md)
- [\[CVPR 2026\] AnyDoc: Enhancing Document Generation via Large-Scale HTML/CSS Data Synthesis and Height-Aware Reinforcement Optimization](../../CVPR2026/reinforcement_learning/anydoc_enhancing_document_generation_via_large-scale_htmlcss_data_synthesis_and_.md)
- [\[NeurIPS 2026\] ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)
- [\[NeurIPS 2026\] Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions](learning_large-scale_competitive_team_behaviors_with_mean-field_interactions.md)
- [\[ICLR 2026\] MAGE: Multi-scale Autoregressive Generation for Offline Reinforcement Learning](../../ICLR2026/reinforcement_learning/mage_multi-scale_autoregressive_generation_for_offline_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
