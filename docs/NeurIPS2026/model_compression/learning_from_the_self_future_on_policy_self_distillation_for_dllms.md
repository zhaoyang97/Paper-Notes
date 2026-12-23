---
title: >-
  [论文解读] Learning from the Self-future: On-policy Self-distillation for dLLMs
description: >-
  [NeurIPS 2026][模型压缩][扩散语言模型] 针对扩散语言模型任意顺序非自回归生成的特性，本文提出首个专用在策略自蒸馏框架 d-OPSD，通过后缀条件注入模型自生成的未来经验构建自教师，并引入步级散度监督替代传统的自回归前缀与token级监督，仅用 RLVR 约 10% 的优化步数即在数学推理和规划任务上达到更优性能。
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "扩散语言模型"
  - "在策略自蒸馏"
  - "后训练"
  - "样本效率"
  - "推理能力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning from the Self-future: On-policy Self-distillation for dLLMs

**会议**: NeurIPS 2026  
**arXiv**: [2606.18195](https://arxiv.org/abs/2606.18195)  
**代码**: [https://github.com/xingzhejun/d-OPSD](https://github.com/xingzhejun/d-OPSD)  
**领域**: 模型压缩  
**关键词**: 扩散语言模型, 在策略自蒸馏, 后训练, 样本效率, 推理能力  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/](https://papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/)  

## 一句话总结
针对扩散语言模型任意顺序非自回归生成的特性，本文提出首个专用在策略自蒸馏框架 d-OPSD，通过后缀条件注入模型自生成的未来经验构建自教师，并引入步级散度监督替代传统的自回归前缀与token级监督，仅用 RLVR 约 10% 的优化步数即在数学推理和规划任务上达到更优性能。

## 研究背景与动机
在策略蒸馏（On-Policy Distillation, OPD）近期已成为大语言模型后训练（post-training）中极具前景的新范式。相比于强化学习可验证奖励（RLVR）受制于稀疏结果奖励和采样开销大的痛点，OPD 能够借助教师模型提供密集的细粒度监督信号；相比于传统的有监督微调（SFT），OPD 采用学生模型自主生成的轨迹，有效规避了训练与推理分布不一致的曝光偏差。进一步地，在策略自蒸馏（OPSD）将同一模型同时作为教师与学生，通过向教师注入特权信息实现自主演进，在自回归（AR）模型上展现出媲美甚至超越 RLVR 的性能与显著更高的样本效率。然而，现有自回归 OPSD 范式建立在自回归生成的根本假设之上：特权信息（如参考答案轨迹）被拼接为输入 prompt 的前缀，监督信号则在每个输出 token 位置沿自左向右的时间步逐步计算 KL 散度。

与此同时，离散扩散语言模型（dLLMs）凭借将文本生成建模为多步迭代去噪的非自回归范式，打破了因果自注意力与严格单向依赖的束缚，展现出任意顺序并行生成与灵活填充的潜能。虽然近期工作尝试将基于结果奖励的 RLVR（如 diffu-GRPO）移植至 dLLMs，但 OPSD 在 dLLMs 上的探索仍属空白。将自回归 OPSD 直接套用于 dLLMs 面临两重根本性失配：其一，将特权信息作为前缀追加于 prompt，本质上受制于自回归模型仅能建模 $p(\text{suffix}|\text{prefix})$ 的单向约束；对于具备双向注意力与任意遮罩填充能力的 dLLMs 而言，直接拼接静态外部答案不仅破坏了在策略（on-policy）自生成的本质，还极大地限制了教师构建的设计空间。其二，dLLMs 在每个去噪步对所有被遮罩 token 进行全局联合预测，仅保留置信度最高的部分预测并对其余 token 重新遮罩，并不存在因果自回归因式分解下的独立“下一 token 预测”，因而传统的 token 级散度无法契合去噪步间的状态转移。

面对这些挑战，本文提出：既然扩散语言模型具备天然的双向全局条件建模能力 $p(\text{prefix}|\text{suffix})$，就应当打破静态前缀的枷锁，直接将学生模型自主 rollouts 生成的最终答案以“后缀”形式作为自教师去噪时的特权条件。**核心 idea：构建面向扩散语言模型的在策略自蒸馏框架 d-OPSD，以学生模型自主采样生成的完整答案作为后缀特权经验构建自教师，并在去噪马尔可夫转移上实施步级散度监督，引导学生在整个去噪轨迹中向自身的“未来经验”高效学习。**

## 方法详解

### 整体框架
d-OPSD 采用单一底层模型 $p_\theta$ 同时充当学生与教师，整个流水线紧密贴合离散扩散语言模型的去噪马尔可夫过程。给定输入 prompt $x$，学生模型首先以迭代去噪采样一条完整的 on-policy 生成轨迹 $Y = \{y_T, y_{T-1}, \dots, y_0\}$，其中 $y_T$ 为全遮罩序列，最终得到预测答案 $y_0$。在每个去噪时间步 $t \in (0, T]$，学生模型的输入即为当前带噪状态 $y_{\text{student}, t} = y_t$；而自教师模型的输入 $y_{\text{teacher}, t}$ 则通过以固定保留比例 $\rho_{\text{teacher}}$ 随机揭示学生最终答案 $y_0$ 中对应当前遮罩位置的部分 token 构建，使得教师在去噪过程中获得“提前知晓未来答案”的特权条件。随后，模型计算教师与学生在当前步候选遮罩子集上的概率分布，并以教师高置信度集合为目标进行步级 KL 散度约束，驱动梯度反向传播。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Prompt: x"] --> B["在策略轨迹采样<br/>学生生成完整去噪轨迹 Y 与最终答案 y0"]
    B --> C["后缀未来经验构建自教师<br/>在当前噪声 yt 中部分揭示 y0 构建教师输入"]
    C --> D["步级马尔可夫散度监督<br/>聚焦教师 Top-k 转移子集 Kt 计算步级 KL 散度"]
    D --> E["点对点裁剪与稳定优化<br/>拼接各步输入防 OOM 并对极端散度实施梯度截断"]
    E --> F["参数更新后的 dLLM 模型"]
```

### 关键设计

**1. 后缀未来经验构建自教师：以自身终局条件打破静态前缀局限**

传统自回归 OPSD 依赖外部人工标注或环境提供的静态黄金答案作为 prompt 前缀，这在缺乏现成思维链（CoT）推理轨迹的任务（如倒计时或数独）中完全失效，且由于前缀内容是固定的离线数据，严格意义上偏离了真正的在策略探索。d-OPSD 充分利用 dLLMs 具备后验条件 $p(\text{prefix}|\text{suffix})$ 建模的独特能力，先由学生执行完整去噪过程获取自生成序列 $y_0$。在任意去噪时间步 $t$，教师输入 $y_{\text{teacher}, t}$ 定义为：

$$y_{\text{teacher}, t}^i = \begin{cases} y_0^i, & \text{若 } i \in \mathcal{S}_t, \\ y_t^i, & \text{否则}, \end{cases}$$

其中 $\mathcal{S}_t$ 是以固定比例 $\rho_{\text{teacher}}$ 从当前遮罩位置中随机抽取的索引用以填入 $y_0$ 的真实生成 token。这种设计让模型如同步入“已知未来结局”的平行时间线：教师观察到部分由自己写出的最终结论，据此在中间去噪步调整各 token 的联合预测。实验测量显示，AR 式前缀拼接的教师与学生词表 Top-20 重叠率接近 1.0（难以提供新的推理启发），而 d-OPSD 的后缀未来构建使得词表重叠率保持在适中区间，为学生反哺了更丰富的新颖思维范式。

**2. 步级马尔可夫散度监督：对齐离散去噪状态转移**

自回归模型的因果分解将长程监督退化为单一时间步下的单个 token 条件概率，而扩散语言模型在时间步 $t \to t-1$ 的去噪过程中，是所有遮罩位置并发输出概率分布，再依据置信度筛选出 top-$k$ 个 token 填入作为下一个状态的固定词，其余未被选中的位置重置为 mask。若盲目施加全序列 token 级平权监督，大量处于“暂不决策”重遮罩位置的噪声将严重干扰梯度方向。d-OPSD 将密集监督精准对齐于去噪马尔可夫跃迁，仅在时间步 $t$ 真正驱动状态转移的核心遮罩子集 $\mathcal{K}_t$ 上计算步级散度：

$$\mathcal{L}_t = \frac{1}{|\mathcal{K}_t|} \sum_{i \in \mathcal{K}_t} \mathcal{D}_{\text{KL}}\left(\mathcal{P}_{\text{student}, t}^i \,||\, \mathcal{P}_{\text{teacher}, t}^i\right)$$

其中 $\mathcal{P}_t^i$ 为对应模型在位置 $i$ 上的词表预测分布，子集满足 $\sum_{t=1}^T |\mathcal{K}_t| = L$。核心洞察在于，子集 $\mathcal{K}_t$ 的筛选依据应当来自自教师分布而非学生分布：以教师分布中置信度最高的 top-$k$ 位置为基准，能够强制学生将注意力集中在教师最具把握的关键推理决策点上，从而提供更加明确且富有指导意义的学习信号。

**3. 渐进式轨迹筛选与点对点裁剪：保障优化稳定性与计算可行性**

在策略采样的生成质量直接决定了自教师特权信息的有效性。d-OPSD 采用类似于 pass@k（默认 $k=8$）的采样容忍机制，在每个 prompt 下重复采样直至出现可验证正确的最终答案 $y_0$，或者达到迭代上限；仅对最终答案正确的轨迹计算自蒸馏损失，确保反哺给学生的未来经验具备正确导向。为了防止梯度爆炸与策略过早塌陷，算法在词表级散度贡献上引入阈值为 0.05 的逐 token 点对点裁剪（Pointwise KL Clipping），并在训练早期固定教师策略以阻断学生与教师参数同向漂移引发的恶性循环。在工程实现上，由于 dLLMs 多步去噪必须对全序列保持双向注意力，保存每一步独立前向传播的梯度极易引发显存溢出（OOM）；d-OPSD 将单条轨迹内所有时间步的噪声状态张量顺次沿批次维度拼接为单一大批次张量（`bsz * steps, seq_len`），利用共享模型单次并行前向并统一计算梯度，极大地兼顾了训练效率与内存占用。

### 损失函数 / 训练策略
d-OPSD 在整个 $T$ 步去噪轨迹上最小化平均步级 KL 散度损失：

$$\mathcal{L}_{\text{OPSD}}(\theta) = \mathbb{E}_x \left[ \frac{1}{T} \sum_{t=1}^T \frac{1}{|\mathcal{K}_t|} \sum_{i \in \mathcal{K}_t} \mathcal{D}_{\text{KL}}\left( p_\theta(\cdot | y_{\text{student}, t}, x) \,||\, p_\theta(\cdot | y_{\text{teacher}, t}, x) \right) \right]$$

优化过程中选用反向 KL 散度（Reverse KL），发挥其模式寻优（mode-seeking）的天然聚焦特性，相比前向 KL 散度（Forward KL）的广覆盖特性更能使学生紧贴高质量确定性推理路径。训练基于 LoRA（$r=128, \alpha=64$），在 4 张 NVIDIA GPU 上采用 AdamW 优化器（学习率 $5 \times 10^{-6}$）配合 FlashAttention-2 开展训练；默认保留比例 $\rho_{\text{teacher}}=0.25$，去噪总步数设为生成长度的一半（步长与 Block Diffusion 保持一致）。

## 实验关键数据

### 主实验
实验基于开源 dLLM 基础模型 LLaDA-8B-Instruct 展开，覆盖数学推理（GSM8K、MATH500）与规划求解（Countdown、4x4 Sudoku）四大任务。基线包括无微调基模型、SFT 变体、扩散模型离线自蒸馏方法（d3LLM）以及强强化学习 RLVR 方法（diffu-GRPO 与 VRPO）。

| 任务 / 评估长度 | LLaDA-8B (基模型) | SFT 变体 | d3LLM (离线自蒸馏) | diffu-GRPO (RLVR) | VRPO (RLVR) | d-OPSD (本文) |
|---|---|---|---|---|---|---|
| **GSM8K (256)** | 76.0 | 78.8 | 72.7 | 79.8 | 80.1 | **81.0** (+1.2 vs GRPO) |
| **GSM8K (512)** | 79.5 | 81.1 | 76.4 | 81.9 | 81.5 | **82.2** (+0.3 vs GRPO) |
| **MATH500 (256)** | 31.8 | 32.6 | 30.6 | 37.2 | 35.6 | **37.2** (= GRPO) |
| **MATH500 (512)** | 36.2 | 34.8 | 37.0 | **39.2** | 34.8 | 37.8 (-1.4 vs GRPO) |
| **Countdown (128)** | 20.3 | 20.3 | 36.7 | 33.2 | 21.9 | **37.9** (+4.7 vs GRPO) |
| **Countdown (256)** | 19.1 | 14.5 | 12.5 | 31.3 | 21.1 | **32.3** (+1.0 vs GRPO) |
| **Sudoku (128)** | 11.5 | 16.5 | 9.1 | 18.4 | 12.8 | **23.9** (+5.5 vs GRPO) |
| **Sudoku (256)** | 6.9 | 8.5 | 6.6 | 12.9 | 9.6 | **20.6** (+7.7 vs GRPO) |

在优化步数与样本效率方面，d-OPSD 展现出颠覆性的收敛优势：

| 达到收敛所需梯度步数 | GSM8K | MATH500 | Countdown | Sudoku | 平均对比 |
|---|---|---|---|---|---|
| **diffu-GRPO (RLVR)** | 7,700 步 | 6,600 步 | 5,000 步 | 3,800 步 | 100% 基线 |
| **d-OPSD (本文)** | **425 步** | **100 步** | **175 步** | **425 步** | **~5.4% 优化步数** |

### 消融实验
消融实验以 GSM8K（生成长度 256）为核心基准，深入验证各项关键机制与超参设计的影响：

| 消融配置 / 机制变体 | GSM8K 准确率 (%) | 机制说明与对比分析 |
|---|---|---|
| **d-OPSD 完整方案 (默认)** | **81.0** | 后缀特权经验 + 步级反向 KL + 教师 $\mathcal{K}_t$ + Clip (0.05) + 固定教师 |
| 教师保留比例 $\rho_{\text{teacher}} = 0.10$ | 80.5 | 教师提示较少但仍提供有效指引，效果略低于 0.25 |
| 教师保留比例 $\rho_{\text{teacher}} = 0.50$ | 79.8 | 教师提示过多导致任务退化，学生过度拟合表面线索 |
| 监督子集来自学生 ($\mathcal{K}_t \leftarrow \text{Student}$) | 78.6 | 掉点 2.4%，因学生置信度低且可能偏向错误路径 |
| 散度度量换用前向 KL (Forward KL) | 77.9 | 掉点 3.1%，前向 KL 的模式覆盖特性导致分布趋向模糊平滑 |
| 移除逐 token 裁剪 (No-clip) | 77.0 | 训练在 ~150 步开始发生策略震荡，500 步剧烈退化至 69.37% |
| 不固定自教师权重 (Unfix teacher) | 79.7 | 教师随学生同步移动漂移，失去引导稳定性 |
| AR 风格前缀构造 (Prefix conditioning) | 78.4 | 掉点 2.6%，Top-20 词表重叠近乎饱和，缺乏有效知识迁移 |
| 单次采样验证 ($k=1$ 放弃 pass@k 筛选) | 80.4 | 仅需极低开销仍超越 diffu-GRPO 的 79.8% |

### 关键发现
- **样本效率产生质的飞跃**：得益于自教师提供的密集步级概率分布监督，d-OPSD 在四大基准上仅需强化学习基准（diffu-GRPO）约 1.5%~11.1%（平均约 5.4%）的参数更新步数即可达到甚至超过最佳精度，极大缓解了扩散语言模型后训练巨大的算力开销。
- **后缀未来经验优于静态前缀**：相比于直接在 prompt 前插入黄金答案的自回归 OPSD 做法，d-OPSD 允许在非自回归去噪中让模型“带着未来答案片段重回去噪起点”，其 Top-20 词表重叠率适中（约 0.6 附近），能诱导自教师产生更多元且连贯的中间去噪分布。
- **去噪转移的关键决策权在教师**：对比将步级散度聚焦于学生高置信度 token，聚焦于教师预测的 top-$k$ 集合 $\mathcal{K}_t$ 带来 2.4% 的显著优势，证实了在扩散模型多步生成中，正确的学习信号应当是由见多识广的“未来教师”指出当前最应当敲定哪些词。

## 亮点与洞察
- **“学习未来的自己”打破扩散语言模型因果枷锁**：巧妙利用 dLLMs 任意双向注意力机制，将自身生成的答案当作未来结局反哺给早期去噪步骤，将人类“如果早知道结果就能更好理解解题过程”的顿悟直觉优雅地转化为数学严谨的后验条件分布。
- **步级马尔可夫转移替代 token 级分解**：明确指出 dLLMs 与 AR 模型在生成动态上的本质区别——不是单 token 预测，而是去噪步驱动的离散状态更新，确立了步级 KL 散度作为 dLLMs 自蒸馏标准目标的基础地位。
- **张量拼接工程 trick 击中显存痛点**：通过将整条轨迹的多步中间状态平铺拼接为单一大 batch 运算，避免了长步数迭代下保留全注意力计算图导致的显存溢出，为离散扩散模型的强化与蒸馏训练提供了极具实用价值的范式参考。

## 局限与展望
- **收敛后期存在策略塌陷风险**：作者坦诚指出，类似于 RLVR 中出现的策略退化现象，d-OPSD 在达到峰值性能后，由于反向 KL 散度的模式寻优特性过度收窄了模型的探索宽度，在部分设置下（步数过大或缺少截断时）会出现灾难性性能骤降，未来需要结合熵正则化或动量针定技术加以抑制。
- **依赖可验证答案的采样筛选**：当前核心实现依赖 pass@k 机制筛选出包含正确答案的轨迹来构建高质量“自未来”，对于开放式生成、摘要等缺乏显式 verifier 的通用语言生成场景，如何无监督地筛选可靠未来仍是未解之题。

## 相关工作与启发
- **vs diffu-GRPO / VRPO**: 后者将强化学习与群组相对策略优化直接套用于扩散语言模型，依靠稀疏的结果奖励指导数千步梯度更新，存在采样方差大、训练缓慢的弊端；d-OPSD 引入自教师构建密集步级分布，以 ~5% 的梯度更新步数达成更优精度。
- **vs d3LLM / CD4LM**: 后者为伪轨迹或单步离线蒸馏方法，高度依赖静态黄金标注数据集，本质属于有监督微调变体，难以缓解模型采样时的曝光偏差；d-OPSD 则坚持纯粹的在策略（on-policy）采样与多步去噪全程监督，属于真正的在线自演进体系。
- **vs 自回归 OPSD (Self-Distilled Reasoner)**: 自回归 OPSD 必须通过因果前缀强行注入解答，且局限于单向 token 级损失；d-OPSD 首次揭示并利用了 dLLMs 的双向非自回归特权，开拓了基于后缀条件与去噪状态跃迁的全新后训练赛道。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打破自回归 OPSD 框架壁垒，提出面向扩散模型的后缀自未来特权构建与步级散度监督，理论与形式高度契合。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖数学与复杂规划四大任务，消融实验详实透彻，全面揭示了词表重叠度与策略塌陷机制，若能扩展到更大参数规模与通用基准将更加完整。
- 写作质量: ⭐⭐⭐⭐⭐ 概念清晰明了，叙述由浅入深，对比直击核心矛盾，图表与附录设计极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 为离散扩散语言模型后训练提供了媲美强化学习且样本效率极高的高性能新路径，对扩散大模型社区具有里程碑式启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning](training_with_harnesses_on-policy_harness_self-distilla.md)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)
- [\[NeurIPS 2026\] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models](procedural_memory_distillation_online_reflection_for_self-improving_language_mod.md)
- [\[NeurIPS 2026\] SHRED: Retain-Set-Free Unlearning via Self-Distillation with Logit Demotion](https://papernotes.org/NeurIPS2026/model_compression/shred_retain-set-free_unlearning_via_self-distillation_with_logit_demotion/)

</div>

<!-- RELATED:END -->
