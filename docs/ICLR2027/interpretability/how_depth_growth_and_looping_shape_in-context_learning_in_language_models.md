---
title: >-
  [论文解读] How Depth Growth and Looping Shape In-Context Learning in Language Models
description: >-
  [ICLR 2027][可解释性][上下文学习] 本文系统剖析了深度生长（LIDAS/MIDAS）与循环复用（Looped Transformer）两类跨层计算复用范式如何塑造大语言模型的上下文学习（ICL）：在 360M–3B 预训练语言模型与 RegBench/Omniglot 受控任务上证实二者共享偏向上下文学习的归纳偏置（更早涌现、更强保持、对长上下文与少样本增益更大），并通过注意力头谱系追踪与均值消融揭示其机制根源在于层复制将早期归纳头沿深度传播并放大了模型对归纳头的因果依赖。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "上下文学习"
  - "深度生长"
  - "Transformer"
  - "归纳头"
  - "函数向量头"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Depth Growth and Looping Shape In-Context Learning in Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.31421](https://arxiv.org/abs/2610.31421)  
**OpenReview**: [https://openreview.net/forum?id=MOIKCu9eSG](https://openreview.net/forum?id=MOIKCu9eSG)  
**领域**: 可解释性  
**关键词**: 上下文学习, 深度生长, 循环 Transformer, 归纳头, 函数向量头  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/](https://papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/)  

## 一句话总结
本文系统剖析了深度生长（LIDAS/MIDAS）与循环复用（Looped Transformer）两类跨层计算复用范式如何塑造大语言模型的上下文学习（ICL）：在 360M–3B 预训练语言模型与 RegBench/Omniglot 受控任务上证实二者共享偏向上下文学习的归纳偏置（更早涌现、更强保持、对长上下文与少样本增益更大），并通过注意力头谱系追踪与均值消融揭示其机制根源在于层复制将早期归纳头沿深度传播并放大了模型对归纳头的因果依赖。

## 研究背景与动机
语言模型获取深度的方式不仅决定训练或参数效率，还会深刻改变网络学到的内部计算模式。深度生长（如 MIDAS、LIDAS）从浅层网络起步，在训练过程中周期性复制中间若干层块，复制后的层各自独立更新；循环模型（Looped Transformer）则在前向传播中将同一共享层块反复执行多次，参数全程绑定。尽管前者只在生长瞬间做“软参数复用”、后者在全流程做“硬参数共享”，两类方法近期都在推理任务上展现出超越同深度稠密基线的表现，并出现了在上下文学习（ICL）上占优的初步迹象。

然而，单纯的下游推理分数提升并不能证明模型真正更擅长从上下文学习。语言模型的预测既可以依赖权重中记住的固定关联（权重内学习，IWL），也可以依赖当前输入序列提供的即时模式（ICL），二者在实际任务中高度纠缠。同时，表征上下文利用的两类常用指标——长序列后段词元损失的下降幅度与基于示例的少样本任务准确率——虽相关却受不同注意力机制驱动（例如归纳头 vs 函数向量头）。现有研究大多停留在合成回归或最终准确率对比，尚未厘清跨层计算复用在训练动态中究竟如何影响 ICL 的出现时机、当记忆方案可行时 ICL 能否抵抗“瞬态衰退”，以及底层注意力头回路如何随之重构。

为了把行为差异与内部机制打通，本文构建了一套横跨 360M、1.7B、3B 预训练语言模型与两个受控实验（RegBench 形式语言学习、Omniglot 上下文/权重竞争分类）的分析框架，并结合训练全流程的注意力头谱系追踪与因果消融实验。**核心 idea：深度生长与循环复用通过“软/硬参数复用”引入了偏向上下文学习的共享归纳偏置——在行为上促使 ICL 更早涌现且在可记忆场景下更难被权重记忆取代，在机制上通过层复制或共享迭代把早期形成的归纳头沿深度扩散，使模型对归纳头在长程词元预测和少样本任务中的依赖显著高于同深度稠密基线。**

## 方法详解

### 整体框架
本文并非提出新架构，而是设计了一套从“宏观行为验证 → 受控机制解耦 → 训练期回路谱系追踪 → 因果消融验证”四阶段贯通的实证与机制可解释性分析管线。输入是相同数据与优化器步数预算下训练的稠密基线、深度生长（LIDAS/MIDAS）和循环模型（$\operatorname{Loop}\,p\text{-}b\times r\text{-}c$）；前两个阶段在自然语言与受控基准上量化上下文利用、ICL 涌现时机与 IWL 竞争关系，后两个阶段在语言模型内部追踪归纳头（PS）与函数向量头（FV）的演化血统并用排他性均值消融检验因果贡献。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["三类对照模型<br/>稠密 / 深度生长 / 循环"] --> B["多尺度语言模型上下文评测<br/>位置 NLL 与少样本扩展"]
    B --> C["受控任务解耦 ICL 与 IWL<br/>RegBench + Omniglot 双探针"]
    C --> D["注意力头逆向谱系追踪<br/>沿层复制映射追溯 PS/FV 祖先"]
    D --> E["排他性均值消融验证<br/>剥离 Top-2% 交叉头后测因果效应"]
    E --> F["共享归纳偏置与<br/>归纳头主导机制结论"]
```

### 关键设计

**1. 多尺度语言模型上下文评测：区分绝对困惑度与上下文增益**

直接比较整段文本的平均困惑度容易把循环模型因唯一参数更少导致的绝对 NLL 劣势与“能否利用上下文”混为一谈。本文在 360M（32 层，209.7B 词元）、1.7B（24 层，419.4B 词元）和 3B（36 层，100B 词元，SmolLM3 配方）三个尺度上对齐训练数据、词元顺序与最终推理 FLOPs：LIDAS 从 $b=4$ 层起步，按深度成比例的 Prop-1 调度复制网络正中 4 层（同步复制权重与 Adam 一二阶矩）且不重置学习率调度，3B 尺度下可节省约 26% 训练 FLOPs；循环模型 $\operatorname{Loop}\,p\text{-}b\times r\text{-}c$ 则以 $p$ 层前奏、重复 $r$ 次的 $b$ 层共享块和 $c$ 层尾声构成同等有效深度（3B 为 $\operatorname{Loop}\,10\text{-}8\times 2\text{-}10$，28 个唯一层、约 2.45B 参数）。

评测上，作者在 10,000 篇 FineWeb-Edu 长文档上将预测位置按 2 的幂次分桶，一方面报告相对稠密基线的分桶 $\Delta\text{NLL}$，另一方面以早期位置窗口 40–60 为基准计算到后期窗口 $W_x=\{x/2+1,\dots,x\}$ 的损失下降差值 $\Delta S_m(x)$ 及标准 ICL-Score：

$$S_{\mathrm{ICL}} = \frac{1}{21}\sum_{j=40}^{60}\bar{\ell}_j - \frac{1}{21}\sum_{j=490}^{510}\bar{\ell}_j$$

同时配合 GSM8K、5 项多选题、3 项 BigBench 生成题的少样本扩展曲线以及网格图游走（Graph Tracing），把“随上下文变长/示例增多带来的边际收益”从“静态知识容量”中剥离出来。

**2. 受控任务解耦 ICL 与 IWL：在可记忆与纯上下文场景下分离学习动态**

自然语言预训练无法精确控制模型何时背诵了固定映射、何时真正在做上下文推理。作者引入两类受控任务补全因果链条：其一是 RegBench，每条序列拼接来自同一个确定性有限自动机（DFA）的随机游走字符串，测试集使用全新未见自动机，以预测分布与合法后继均匀分布之间的总变差距离（TVD）和合法性准确率衡量“快速习得陌生形式语言”的能力，并按字符串序号与符号位置细拆适应速度。

其二是 Omniglot 图像分类序列（8 组图像-标签对 + 1 张查询图），通过两种训练分布精准拆解 ICL 与 IWL。在**固定标签 + 突发性**（$P(\text{bursty})=1$）设置中，训练类拥有持久标签且查询类必在上下文中重复出现，因此上下文匹配与权重记忆两种解均可行，作者用“未见类 + 每次随机重分配 0/1 标签”探针测 ICL、用“训练类 + 上下文不含查询类”探针测 IWL，追踪 40M 步内 ICL 的瞬态衰退与保持；在**纯 ICL**设置中，每条序列独立重分配 0/1 标签彻底封死权重记忆，在 1M 步内专门观测不同深度构造策略触发 ICL 涌现的时间早晚。

**3. 注意力头逆向谱系追踪：定位深度生长如何跨层复制早期归纳头**

仅有最终检查点的热力图只能看到“强归纳头在各层重复出现”，无法区分它们是后期各自独立学出来的，还是从浅层阶段直接复制继承而来。作者在每个检查点计算全部注意力头的前缀匹配分数（PS，在 1,000 条长度 50 的重复随机词元序列上统计指向前一次出现后继位置的平均注意力概率）和函数向量分数（FV，在 29 个 10-shot 任务上将打乱标签提示的末位头输出替换为干净任务均值后，正确首词元概率的恢复量）。

关键在于固定最终检查点按 PS（或 FV）排名前 2% 的注意力头集合（3B 为 12 个头），再**逆向求逆真实的层复制映射**，把最终每个头一路回溯到初始 4 层模型中的祖先头，并在同一生长阶段内做对数步长三角平滑（不跨越生长边界）。由此可以直接数清最终最强的归纳头究竟来自多少个早期祖先，揭示“生长事件前就已成型的浅层归纳头通过复制沿深度增殖”的完整血统。

**4. 排他性均值消融验证：剥离重叠头后量化 PS 与 FV 头的因果贡献**

高 PS 或高 FV 分数本身只是相关性诊断，而且不少函数向量头在早期也表现出归纳行为，若直接按单一分数消融容易混淆两类头的作用。作者沿用均值消融协议，在最终模型中按比例 $f\in\{1\%,3\%,5\%,7\%,9\%,15\%,20\%\}$ 把选中头在输出投影前的激活替换为均值激活（循环模型按每次前向应用独立计数与消融），并采用**排他性排序**：评估归纳头贡献时先剔除前 2% 的 FV 头再按 PS 排序，评估 FV 头时反之先剔除前 2% 的归纳头。消融后果同时在 19 个独立 10-shot 任务的词元重叠 F1 与 10,000 篇 FineWeb-Edu 文档的分位置 NLL 增量 $\delta_j$ 及 $\Delta S_{\mathrm{ICL}}$ 上度量，从而看清两类头在不同位置和不同 ICL 形态下的真实权重。

### 损失函数 / 训练策略
所有语言模型均采用自回归下一词元交叉熵损失、pre-RMSNorm、SwiGLU 与词嵌入权重绑定，使用 AdamW（$\beta_1=0.9, \beta_2=0.95$，梯度裁剪 1.0，bf16 前向、fp32 梯度累积）。360M/1.7B 训练 200k 步（2000 步线性预热，170k 步后 $1-\sqrt{\cdot}$ 衰减）；3B 训练 42,400 步（100B 词元，36,040 步切换至强化数学/代码/合成推理的衰减混合数据并线性衰减学习率，且每 4 层省略 RoPE 并做文档边界注意力掩码）。深度生长的 Prop-1 阶段步数按 $T_i = \frac{i}{\sum_{j=1}^K j} T_{\mathrm{prop}}$ 分配，生长瞬间同步拷贝层参数与 Adam 动量。RegBench（GPT-2 风格 12 有效层，250k 步，4 种子）与 Omniglot（ResNet 图像编码器 + 64 维因果 Transformer，40M/1M 步，4/8 种子）均采用交叉熵损失。

## 实验关键数据

### 主实验
下表汇总 360M、1.7B 与 3B 尺度下一般基准（OLMES 5-shot 排序分类，2048 上下文上限）表现，以及 3B 主对比在长上下文预测与少样本推理上的关键定量结果：

| 尺度 | 策略 | 9-task MC ↑ (%) | MMLU ↑ (%) | 3B 上下文与少样本特征（正文报告） |
|------|------|-----------------|------------|-----------------------------------|
| 360M | Dense Baseline | 54.69 | **34.67** | — |
| 360M | MIDAS | 56.00 | 34.11 | — |
| 360M | LIDAS | **57.10** | 34.09 | 节省约 22% 训练 FLOPs |
| 360M | $\operatorname{Loop}\,4\text{-}12\times 2\text{-}4$ | 54.21 | 33.69 | 20 唯一层（约 244M 参数） |
| 1.7B | Dense Baseline | 62.97 | 40.12 | — |
| 1.7B | MIDAS | 64.61 | 40.43 | — |
| 1.7B | LIDAS | **64.69** | **40.86** | 节省约 22% 训练 FLOPs |
| 1.7B | $\operatorname{Loop}\,4\text{-}8\times 2\text{-}4$ | 63.25 | 39.89 | 16 唯一层（约 1.17B 参数） |
| 3B | Dense Baseline | 61.33 | 39.15 | 36 唯一层，早期词元 NLL 最低 |
| 3B | LIDAS | **62.89** | **39.28** | 省约 26% 训练 FLOPs；位置 ~1000 后反超基线 NLL；GSM8K 8-shot 领先约 +7% |
| 3B | $\operatorname{Loop}\,10\text{-}8\times 2\text{-}10$ | 60.53 | 38.32 | 28 唯一层（约 2.45B 参数）；早到晚 NLL 降幅更大，GSM8K 全 shot 优于基线 |

### 消融实验
下表整理 3B 主模型在注意力头谱系追踪与排他性均值消融（1%–20% 头比例，含 9% 分位置 NLL 分析）以及受控任务上的核心对照结论：

| 实验维度 | 对比配置 | 关键观测指标与结果 | 说明 |
|----------|----------|--------------------|------|
| 3B 归纳头谱系追踪 | LIDAS（最终 Top-2% 共 12 个 PS 头） | 12 个头追溯至初始 4 层的 4 个祖先，其中早期强头 L2H9 与 L2H10 独占 **10/12** | 层复制将早期归纳头按 4 层块间距沿深度广播 |
| 3B FV 头谱系追踪 | LIDAS（最终 Top-2% 共 12 个 FV 头） | 12 个头追溯至 8 个祖先，其中 L3H13 与 L3H15 占 **6/12** | FV 头同样按块间距重复，但涌现晚于归纳头 |
| 3B 排他性头消融（19 任务 F1 & ICL-Score） | 剔除 Top-2% FV 后消融 PS 头（vs Dense Baseline） | 在较大消融比例下，LIDAS 与 Loop 的少样本 F1 与 ICL-Score 下降幅度均明显大于 Dense | 生长与循环模型对归纳头的因果依赖更强 |
| 3B 9% 分位置 NLL 消融 | 排他性 PS 消融 vs 排他性 FV 消融（4096 上下文） | FV 消融在早期伤损大但很快平台化；PS 消融随位置递增，在 LIDAS 与 Loop 后段**超过** FV 消融效应 | Dense 基线全序列仍以 FV 头为主，生长/循环在长程预测转向归纳头主导 |
| Omniglot 双探针（固定标签 / 纯 ICL） | LIDAS & $\operatorname{Loop}\,4\times 3$ vs Dense 12L | 固定标签下二者保持更高 ICL、更低 IWL（Loop 的 IWL 显著更低）；纯 ICL 下二者早于 Dense 12L 涌现 | 跨层复用偏向保留上下文解、抑制权重记忆取代 |

### 关键发现
- **早期劣势、后期反超的上下文收益形态**：在 3B FineWeb-Edu 评测中，LIDAS 与循环模型在极早期词元（位置 $\le 8$）的 NLL 高于稠密基线，但随后随上下文增加的 NLL 下降幅度远大于基线。循环模型虽受限于唯一参数量在序列末端仍保留更高绝对 NLL，但相对自身早期位置的增益显著高于基线；LIDAS 则在约第 1,000 个词元处追平并在之后反超基线，且在 GSM8K 上随示例增加将优势拉大至约 +7%。
- **未见形式语言的快速单串适应**：在 RegBench 上，深度生长（$b=3$/prop-3）与 $\operatorname{Loop}\,2\times 6$ 在未见 DFA 上的测试 TVD 均低于 12 层稠密模型，优势在第一个字符串约 15 个符号后即迅速显现，在第 4 个字符串附近达到峰值，并在后续字符串中维持稳定领先。
- **ICL 涌现与保持的权衡**：在 Omniglot 固定标签突发性任务上，LIDAS 的 ICL 与 IWL 曲线都紧贴其 50k 步起跳的 4 层浅层参考模型，而 $\operatorname{Loop}\,4\times 3$ 在保持同等高 ICL 的同时 IWL 显著更低；在纯 ICL（无固定标签）任务上，4 层稠密、生长与循环模型均比 12 层稠密模型更早收敛至近 100% 准确率，说明浅层启动或参数共享加速了上下文回路的早期形成。
- **生长瞬间的短暂扰动与快速恢复**：每次层复制都会在未做任何优化步时瞬间拉低 PS/FV 分数（如 1.7B MIDAS 在 24,285 步的生长后 ICL-Score 骤降至 $-0.723$），但随后很快恢复并达到比稠密基线更高的峰值 PS；与此同时，所有模型的少样本 F1 仍最依赖 FV 头，跨层复用改变的是归纳头与 FV 头的相对贡献而非完全取代 FV 头。

## 亮点与洞察
- **用“逆向层复制谱系追踪”把训练动态与最终回路连成一线**：以往机制可解释性工作通常只看最终检查点的热力图或聚合曲线，本文通过求逆 LIDAS 的精确层复制映射，直接证明 3B 模型最终最强的 12 个归纳头中有 10 个源自初始 4 层模型里仅有的两个早期头（L2H9、L2H10）。这解释了为何解除权重绑定后深度生长模型仍能呈现类似循环模型的周期性深度结构。
- **把“行为增益、瞬态竞争、因果消融”三层证据严密闭环**：论文没有把推理涨点草率归功于“更会思考”，而是先用位置 $\Delta S_m(x)$ 和 RegBench 剥离静态记忆，再用 Omniglot 验证 ICL 对抗 IWL 衰退的保持力，最后用排他性均值消融把宏观行为落回归纳头与 FV 头的分工偏移，论证链条完整且克制。
- **可迁移的架构与预训练启发**：在需要强长上下文适应与少样本泛化的模型预训练中，从浅层起步并按块复制（LIDAS）不仅能节省 22%–26% 训练 FLOPs，还相当于在早期“锁定并扩增”了上下文复制回路；后续模型生长策略可以有意识地在归纳头初步涌现后再触发首次复制，甚至结合循环块做推理期计算扩展。

## 局限与展望
- **单种子语言模型训练与配置差异**：360M、1.7B、3B 的语言模型每组仅跑了一个训练随机种子，且 3B 缺少 MIDAS 对照、360M 循环模型遗漏了 $1/\sqrt{2L_{\mathrm{init}}}$ 初始化缩放；RegBench 中循环模型按验证集选用了 256 宽度（稠密与生长为 128），虽按验证损失公平选参但未严格对齐宽度与计算量。
- **ICL 偏置伴随的早期词元与 IWL 代价**：循环模型在唯一参数减少的条件下出现了明显的 IWL 下降以及更高的早期/全序列绝对 NLL，在知识密集型多选基准（如 3B MMLU 38.32% vs 基线 39.15%）上略逊于稠密基线，说明硬参数共享在“记忆容量”与“上下文泛化”之间存在现实权衡。
- **可改进方向**：未来可探索生长时机与归纳头相变点自适应耦合的调度策略（例如监测浅层 PS 跃升后再触发复制），或在循环模型中结合轻量层专属适配器/MoE 来补齐早期词元与权重记忆短板，同时验证上述机制在更大参数规模（10B+）与超长上下文（32K–128K）下是否持续成立。

## 相关工作与启发
- **vs Kapl et al. (2026b)（From Growing to Looping）**：前作指出了深度生长与循环模型在深度方向上存在相似的迭代计算模式，并在合成推理原语上观察到少样本改进；本文进一步将其推进到 3B 预训练语言模型的长上下文预测、RegBench/Omniglot 的 ICL-IWL 竞争动态，并补齐了归纳头谱系追踪与排他性因果消融证据。
- **vs Yin & Steinhardt (2025)（Which Attention Heads Matter for ICL）**：后者在标准稠密模型上发现少样本任务主要由 FV 头驱动、而 token-loss ICL-Score 主要由归纳头驱动；本文复用其排他性均值消融协议，证明这一总体格局在生长与循环模型中依然成立，但跨层复用显著抬升了归纳头在少样本 F1 和长程词元预测中的相对因果权重。
- **vs Singh et al. (2023)（Transient Nature of Emergent ICL）**：后者在 Omniglot 上揭示了当固定标签存在时 ICL 会随训练推进被 IWL 挤占而呈现瞬态性；本文在此基础上证明架构与训练的深度构造方式（生长/循环）本身就能调节 ICL 与 IWL 的平衡，显著缓解 ICL 的衰退。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将深度生长与循环复用的 ICL 优势统一到“共享归纳偏置 + 早期归纳头跨层传播”的机制框架下，谱系追踪视角尤为亮眼。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 360M/1.7B/3B 预训练模型、RegBench 与 Omniglot 受控任务及系统化排他性消融，唯语言模型为单种子且 3B 缺少 MIDAS 对照。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰克制，区分了绝对 NLL 与相对上下文增益、相关性指标与因果消融，图表与附录实验细节极为详尽。
- 价值: ⭐⭐⭐⭐☆ 对高效预训练（模型生长）、循环推理架构设计以及理解 ICL/IWL 权衡均具有直接的理论与工程参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Comparing the learning dynamics of in-context learning and fine-tuning in language models](../../ICLR2026/interpretability/comparing_the_learning_dynamics_of_in-context_learning_and_fine-tuning_in_langua.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)
- [\[ICLR 2026\] Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context](../../ICLR2026/interpretability/mixing_mechanisms_how_language_models_retrieve_bound_entities_in-context.md)
- [\[NeurIPS 2025\] Understanding Prompt Tuning and In-Context Learning via Meta-Learning](../../NeurIPS2025/interpretability/understanding_prompt_tuning_and_in-context_learning_via_meta-learning.md)
- [\[ICLR 2026\] From Data Statistics to Feature Geometry: How Correlations Shape Superposition](../../ICLR2026/interpretability/from_data_statistics_to_feature_geometry_how_correlations_shape_superposition.md)

</div>

<!-- RELATED:END -->
