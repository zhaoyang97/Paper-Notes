---
title: >-
  [论文解读] Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation
description: >-
  [ICLR 2027][VLM Efficiency][全模态大语言模型] 本文提出无真值在线自蒸馏框架 CAFD，将同一全模态大模型（OmniLLM）的完整 Token 视图作为特权全上下文自教师，沿压缩上下文学生的自采样轨迹做逐词元截断 JSD 蒸馏，在不改动压缩器与推理架构且无需参考答案或推理链的条件下，在 Qwen2.5-Omni-7B 的 125 组评测条件中提升 120 组，平均准确率提高 1.44 个百分点并挽回 26.9% 的压缩掉点。
tags:
  - "ICLR 2027"
  - "VLM Efficiency"
  - "全模态大语言模型"
  - "Token 压缩"
  - "在线自蒸馏"
  - "无真值适配"
  - "压缩上下文推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation

**会议**: ICLR 2027  
**arXiv**: [2609.39953](https://arxiv.org/abs/2609.39953)  
**OpenReview**: [https://openreview.net/forum?id=KcSYdf3gss](https://openreview.net/forum?id=KcSYdf3gss)  
**代码**: [https://github.com/Bamboos2003/CAFD](https://github.com/Bamboos2003/CAFD)  
**领域**: VLM Efficiency  
**关键词**: 全模态大语言模型, Token 压缩, 在线自蒸馏, 无真值适配, 压缩上下文推理  
**网页版**: [https://papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/](https://papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/)  

## 一句话总结
本文提出无真值在线自蒸馏框架 CAFD，将同一全模态大模型（OmniLLM）的完整 Token 视图作为特权全上下文自教师，沿压缩上下文学生的自采样轨迹做逐词元截断 JSD 蒸馏，在不改动压缩器与推理架构且无需参考答案或推理链的条件下，在 Qwen2.5-Omni-7B 的 125 组评测条件中提升 120 组，平均准确率提高 1.44 个百分点并挽回 26.9% 的压缩掉点。

## 研究背景与动机
全模态大语言模型（OmniLLM，如 Qwen2.5-Omni、VITA、OmniVinci 等）能够统一处理音频、视频与文本输入，但长音视频会生成数千个多模态 Token，导致预填充（prefill）计算与显存开销急剧膨胀。为了降低部署成本，现有研究提出了大量 Token 压缩方案——在 LLM 之前、LLM 内部或两阶段联合执行 Token 筛选、合并或逐层剪枝（例如 DivPrune、OmniZip、SEATS 等）。然而，压缩比例一高，关键音视频证据就会被削弱甚至丢弃，模型相对完整 Token 推理往往出现明显掉点。

现有工作几乎都将精力放在“如何改进压缩器以留住更重要的 Token”，却很少追问一个互补的问题：当线上系统的压缩流水线已经固定后，能否让 OmniLLM 本身学会更充分地利用剩余的压缩上下文？直觉上的做法是拿压缩后的输入重新做监督微调（SFT）或基于正确性奖励的强化学习（如 VisionZip、TBD、O-MARC），但这类方法高度依赖人工标注的参考答案、推理链（rationale）或证据定位标注，在真实无标注音视频部署场景下难以推广。

本文的切入角度是重新审视压缩输入与完整输入的关系：Token 压缩并非制造了一个无关样本，而是给出了同一音视频样本的“信息降级视图”。在适配阶段，同一条音视频样本可以同时走完整 Token 通路与压缩 Token 通路，前者天然掌握部署端看不到的特权信息（privileged information），无需任何外部真值标签。**核心 idea：构建同源的完整上下文 EMA 自教师与压缩上下文学生，让学生在固定压缩流水线下自采样生成回复轨迹，并沿学生自身的回复前缀用截断 Jensen–Shannon 散度（JSD）对齐全词表下一个 Token 分布，从而在零真值标注下把模型适配到压缩上下文推理。**

## 方法详解

### 整体框架
CAFD（Compressed-Context Adaptation via Full-Context Distillation）的目标是在保持外部或内部 Token 压缩流水线不变的前提下，仅通过微调语言解码器参数（实验中使用 Thinker 解码器的 LoRA 权重）提升 OmniLLM 在压缩上下文下的推理准确率。训练时，同一条音视频样本与相同文本指令并行送入压缩上下文学生和完整上下文自教师：学生先在低保留率压缩配置下自采样出一条回复轨迹，随后学生和教师共享这条回复前缀，各自计算全词表下一个 Token 的概率分布，通过逐词元截断 JSD 损失只更新学生参数，教师参数则以指数移动平均（EMA）平滑跟随学生；部署阶段直接丢弃教师并将 LoRA 合并回主干，推理架构与压缩器完全不变。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["音视频样本 + 文本指令<br/>（无参考答案或推理链）"] --> B["压缩上下文学生<br/>固定压缩器 + 低保留率自采样轨迹"]
    A --> C["完整上下文 EMA 自教师<br/>全量 Token 视图提供特权软目标"]
    B -->|"共享学生生成前缀"| D["在线自蒸馏与截断 JSD<br/>沿回复位置对齐全词表分布"]
    C -->|"全词表下一个 Token 分布（停梯度）"| D
    D -->|"仅更新学生 LoRA 参数"| E["学生参数更新与跨预算复用<br/>EMA 同步教师 / 部署时丢弃教师"]
    E -->|"µ = 0.999 平滑跟踪"| C
```

### 关键设计

**1. 完整上下文 EMA 自教师：用原样本全量 Token 替代人工真值**

现有在线自蒸馏方法（如 OPSD、Vision-OPD、OmniOPSD、Clue-OPSD）大多需要向教师提供标准答案、外部生成的推理链或人工标注的时空证据片段来构造“特权视角”。CAFD 指出，对于压缩适配任务，样本自身的完整音视频 Token 序列本身就是最干净的特权信息源。学生模型（参数为 $\theta$）按部署压缩器 $m$ 和训练保留预算 $r_{\text{train}}$ 处理输入，而自教师（参数为 $\bar{\theta}$）从同一预训练 OmniLLM 初始化，并在完全相同的文本指令下读取未压缩的全量音视频 Token。

在共享回复前缀 $y_{<t}$ 处，学生与教师分别输出全词表下一个 Token 分布：

$$p_t(\cdot) = p_\theta\!\left(\cdot \mid x, u, \pi^{\text{comp}}_{m, r_{\text{train}}}, y_{<t}\right), \qquad q_t(\cdot) = p_{\bar{\theta}}\!\left(\cdot \mid x, u, \pi^{\text{full}}, y_{<t}\right)$$

每次学生完成一步优化器更新后，教师参数通过指数移动平均更新：$\bar{\theta}_k = \mu \bar{\theta}_{k-1} + (1 - \mu)\theta_k$（$\mu = 0.999$），当前步前向计算使用 $\bar{\theta}_{k-1}$ 且完全阻断梯度。这种设计既避免了额外加载大模型或标注真值的成本，又通过 EMA 抑制了教师分布剧烈漂移导致的训练不稳定；同时，该抽象天然兼容 LLM 前压缩（pre-LLM）、LLM 内部逐层剪枝（inner-LLM）以及混合压缩流水线。

**2. 在线自蒸馏与截断 JSD：沿学生真实轨迹稳定对齐全词表分布**

如果直接沿预设参考答案做离线教师强制（teacher-forced）蒸馏，学生在真实部署时因输入被压缩而产生的分布偏移仍会引发暴露偏差（exposure bias）。CAFD 借鉴 OPSD 的在线（on-policy）范式，每步先由当前压缩上下文学生按采样解码生成一条完整回复轨迹 $\hat{y}^S$，再把该轨迹作为共享前缀分别送入学生与教师做前向计算，仅在生成的回复位置上计算损失（排除提示词位置），从而把监督精准施加到学生真正在压缩条件下会走到的状态上。

在分布对齐目标上，作者没有采用非对称的前向 KL 或反向 KL，而是选用对称的 Jensen–Shannon 散度（JSD），并沿用 OPSD 的逐词元截断（pointwise clipping）规则：先计算混合分布 $m_t(v) = \frac{1}{2}[p_t(v) + q_t(v)]$ 及每个词表项 $v \in \mathcal{V}$ 的散度贡献 $d_{t,v}$，再对单个词表项设置上限 $\delta = 0.05$ 后求和并在回复长度 $T_y$ 上取均值：

$$\mathcal{L}_{\text{adapt}} = \frac{1}{T_y} \sum_{t=1}^{T_y} \sum_{v \in \mathcal{V}} \min(d_{t,v}, \delta), \quad d_{t,v} = \frac{1}{2} p_t(v)\log\frac{p_t(v)}{m_t(v)} + \frac{1}{2} q_t(v)\log\frac{q_t(v)}{m_t(v)}$$

截断作用于求和前的单个词表损失项，而不改变原始概率分布的归一化；超过 $\delta$ 的极端分歧项局部梯度置零，避免个别被压缩彻底删掉细节的词元产生异常大梯度破坏已有能力。实验表明，这种截断对称 JSD 在所有评测预算下均显著优于前向 KL 与反向 KL。

**3. 低保留率单次适配与跨预算复用：强但不极端的压缩训练即可泛化**

如果线上业务需要在 5% 到 35% 多个延迟预算之间动态切换，为每个预算单独维护一套权重会大幅增加部署复杂度。CAFD 发现，为每个压缩器只需在单一的 5% 名义保留率下适配一次（训练 2 个 epoch、仅 358 次更新），将学到的 LoRA 权重合并回解码器后，即可无需重新训练直接复用到 35%、25%、15%、10%、5% 全部部署预算，且在所有预算上均带来一致提升。

这一现象背后的机理在于：较高的训练保留率（如 35%）下压缩视图与完整视图差异过小，给学生的适配信号偏弱；而极端压缩（如 1%）又会抹除过多证据，导致学生难以从残留 Token 中反推教师预测。3%–5% 的“强但不极端”训练压缩率恰好迫使模型学会从稀疏音视频线索中提取关键证据，同时保留了可学习的跨模态关联，使适配后的权重在更宽松的部署预算下同样受益。

### 损失函数 / 训练策略
主实验以 `Qwen2.5-Omni-7B` 为主干，仅在 Thinker 解码器全部 28 层的注意力与 MLP 投影层插入 rank=64、$\alpha=128$、dropout=0 的 LoRA（无偏置项），不改动音视频编码器与压缩器规则。训练数据取自 OmniVideo-100K 的 5,700 条多选题实例（来自 1,485 个视频，均衡覆盖 10 类任务，严格验证与 5 个评测基准无视频和题目重叠），视频按 2 FPS 采样、最多 128 帧，每帧像素数固定为 100,352。主配置向学生和教师提供相同的问题与候选选项，但不提供任何参考答案或推理链；优化采用 AdamW（学习率 $5 \times 10^{-6}$、零权重衰减、5% 线性预热后线性衰减、最大梯度范数 1），在 8 张 RTX 6000D 上以全局批大小 32 训练 2 个 epoch（358 步），在线采样使用 temperature=1、top-p=1、top-k=20、最大生成 512 Token 并在 `</answer>` 停止。推理时合并 LoRA、丢弃教师，评测直接采用贪心解码输出选项字母。

## 实验关键数据

### 主实验
在 `Qwen2.5-Omni-7B` 上，作者评测了 5 个音视频多选题基准（WorldSense 3,172 题、DailyOmni 1,197 题、AVUT 1,734 题、OmniVideoBench 1,000 题、Video-MME 2,700 题）、5 类异构压缩流水线（Uniform 均匀采样、DivPrune 多样性筛选、DivPrune-Merge 锚点合并、OmniZip* 音频优先联合分配合并、SEATS 混合前/内层渐进剪枝）以及 5 个名义保留预算（35%/25%/15%/10%/5%），共 125 组配对条件。下表汇总各压缩器在 5 基准 × 5 预算下的平均准确率（Unadapted / +CAFD）、平均提升与相对完整 Token 基准（54.86%）的掉点挽回率（Accuracy-gap recovery）：

| 压缩器 | 类型 | WorldSense | DailyOmni | AVUT | OmniVideoBench | Video-MME | 5 基准均值 | 平均提升 | 掉点挽回率 |
|--------|------|-----------|-----------|------|----------------|-----------|-----------|---------|-----------|
| Full tokens (100%) | 无压缩参考 | 46.85 | 62.91 | 64.65 | 35.50 | 64.41 | 54.86 | - | - |
| Uniform | LLM 前均匀采样 | 39.14 / **40.58** | 48.97 / **51.88** | 53.38 / **55.32** | 30.94 / **31.92** | 59.69 / **61.36** | 46.42 / **48.21** | +1.79 | 21.2% |
| DivPrune | LLM 前多样性筛选 | 42.99 / **44.16** | 54.74 / **57.04** | 58.19 / **59.56** | 33.32 / **34.94** | 60.47 / **62.21** | 49.94 / **51.58** | +1.64 | 33.3% |
| DivPrune-Merge | LLM 前筛选+合并 | 43.15 / **44.31** | 55.15 / **57.31** | 58.87 / **60.17** | 33.76 / **34.62** | 60.77 / **62.44** | 50.34 / **51.77** | +1.43 | 31.6% |
| OmniZip* | LLM 前音频优先合并 | 40.19 / **41.73** | 53.47 / **55.57** | 55.63 / **56.56** | 32.40 / **33.28** | 60.21 / **61.46** | 48.38 / **49.72** | +1.34 | 20.7% |
| SEATS | 前/内层混合剪枝 | 43.61 / **44.77** | 56.57 / **57.78** | 58.94 / **60.15** | 34.52 / **34.86** | 62.30 / **63.43** | 51.19 / **52.20** | +1.01 | 27.5% |

在全部 125 组配对条件中，CAFD 提升了 120 组，总平均准确率从 49.26% 升至 50.70%（+1.44 个百分点），5 类压缩器平均挽回 26.9% 的压缩掉点。按部署预算拆分，35%/25%/15%/10%/5% 预算下的平均涨幅分别为 +1.08、+1.32、+1.54、+1.52、+1.73 个百分点，其中 5% 预算下全部 25 组“基准×压缩器”组合均实现正增益。更重要的是，CAFD 显著改写了精度-算力帕累托前沿：例如适配后的 DivPrune 在 25% 预算下达到 53.01%，已超过未适配模型在 35% 预算下的 52.86%；适配后的 DivPrune-Merge 在 15% 预算下达到 52.13%，超过未适配模型在 25% 预算下的 52.03%。

### 消融实验
所有控制实验均在 DivPrune（5% 名义保留率训练）上展开，并在 WorldSense、DailyOmni、AVUT 三个基准的 5 个部署预算上取平均：

| 实验维度 | 配置 | WorldSense | DailyOmni | AVUT | 3 基准均值 | 说明 |
|----------|------|-----------|-----------|------|-----------|------|
| 基线 | Unadapted | 42.99 | 54.74 | 58.19 | 51.97 | 未适配压缩基线 |
| 蒸馏目标 | **JSD (CAFD)** | **44.16** | **57.04** | **59.56** | **53.59** | 对称截断 JSD，所有预算均最优 |
| 蒸馏目标 | Forward KL | 42.40 | 54.87 | 58.29 | 51.86 | 明显掉点，WorldSense 甚至低于未适配基线 |
| 蒸馏目标 | Reverse KL | 43.25 | 55.37 | 58.97 | 52.53 | 优于 Forward KL 但落后 JSD 1.06 点 |
| 提示与监督 | CAFD (fixed-generic) | 44.21 | 57.03 | 59.19 | 53.47 | 仅用无标签视频 + 固定通用描述提示 |
| 提示与监督 | CAFD (question-only) | 44.19 | 57.26 | 59.67 | 53.70 | 仅给问题不给选项，均值略高于主配置 |
| 提示与监督 | CAFD + reference | 44.17 | 56.66 | 59.49 | 53.44 | 给教师提供真值答案与推理链，反不如无真值 |
| 提示与监督 | Compressed-input SFT | 44.31 | 57.78 | 59.90 | 54.00 | 需完整真值答案+推理链作监督目标（上界参考） |

### 关键发现
- **蒸馏目标选择对性能影响最大**：同样使用 0.05 逐词元截断，Forward KL 在 WorldSense 上甚至比未适配模型更差（42.40% vs. 42.99%），Reverse KL 仅带来 +0.56 点微弱增益，而对称 JSD 将三基准均值拉升至 53.59%（+1.62 点），说明压缩视图与完整视图之间存在不可忽略的支撑集不匹配，对称混合分布比单向 KL 更稳健。
- **真值答案并非必需，甚至纯视频通用提示即可生效**：向教师额外塞入真值答案与推理链（`CAFD + reference`）反而使均值从 53.59% 略降至 53.44%；而完全去掉问题与选项、只给一条固定通用视频描述指令的 `CAFD (fixed-generic)` 仍达到 53.47%。在 WorldSense 70%/30% 视频不重叠划分测试中，仅用无标注目标域视频配合通用提示，就能将留出集均值从 43.08% 提升到 44.00%，超过跨域 OmniVideo 训练的 43.73%。
- **数据规模单调受益，训练压缩率存在 3%–5% 甜点区**：在 DivPrune 上将训练样本从 570 增至 5,700，WorldSense 五预算均值单调升至 44.16%；跨三个压缩器的训练保留率扫描显示，5%（或 3%）普遍最优，进一步压到 1% 反而回落。此外，3 个随机种子（42/142/242）下三基准均值为 $53.57 \pm 0.09\%$，方差极小。
- **细粒度行为修复优于回归，但幻觉类题目存在退化**：在 DivPrune 的配对预测诊断中，所有基准和预算上“错改对”均显著多于“对改错”，且正确选项概率 $\Delta p(y)$、对数概率与 logit 间隔（margin）全部为正。但按任务细分时（Appendix D.3），属性推理、事件识别与情感理解涨幅最大（+3.5 至 +4.2 点），而 WorldSense 的 `Hallucination` 子类出现 -4.00 点下降，提示模型在压缩上下文下更敢于根据局部线索推断，可能加剧特定幻觉题的过度猜测。

## 亮点与洞察
- **把“压缩适配”重新定义为无真值特权信息蒸馏**：大多数高效多模态工作都在内卷 Token 筛选算法，而本文指出同一条音视频的完整视图就是天然的零成本特权教师。这种视角跳出了“标注答案+推理链”的数据瓶颈，使任何已部署的闭源/开源压缩流水线都能直接用无标注业务视频做离线适配。
- **“强但不极端”的单点训练实现全预算泛化**：在 5% 保留率下仅用 1,485 个视频、358 步 LoRA 更新，就能让单个检查点在 5%–35% 全预算区间一致提点，且不增加任何推理期延迟或显存开销，工程落地性很强。
- **可迁移的设计范式**：该“完整输入当 EMA 自教师 + 退化输入当在线学生 + 截断 JSD”的范式不仅适用于音视频 OmniLLM 压缩，也可直接迁移至高分辨率图像降采样、长文档 KV Cache 驱逐、语音流式截断等任何“信息有损预处理”的推理加速场景。

## 局限与展望
- **仅在单一 7B 主干上验证**：全部实验均基于 `Qwen2.5-Omni-7B` 展开，尚未验证在更大规模模型（如 32B+）、其他全模态架构（如 Qwen3-Omni、VITA、OmniVinci）或纯视觉长视频 VLM 上的缩放规律。
- **任务评测局限于多选题，且个别子类出现退化**：虽然训练过程使用了 `<analysis>/<answer>` 结构化生成轨迹，但评测全部是单字母多选题（MCQ），缺少开放式问答、长文本描述与细粒度时序定位的评估；同时 WorldSense 幻觉子类出现 -4.00 点回退，说明无真值蒸馏在抑制压缩引发的过度推断上仍有改进空间。
- **单预算离线适配与压缩器解耦**：作者也指出受算力所限，当前每套压缩器仅在小数据集上以固定单一保留率训练；未来值得探索多保留率混合训练、按教师置信度或证据保留度加权的自适应蒸馏损失，以及在固定算力预算下联合优化压缩器与解码器适配。

## 相关工作与启发
- **vs OPSD / Vision-OPD / Clue-OPSD**：这些在线自蒸馏方法依赖标准答案、外部推理链或人工/自动定位的时空证据区域来为教师构造特权信息；CAFD 直接把原样本的完整音视频 Token 作为特权视图，彻底免除了真值与证据标注。
- **vs EPIC / TBD / O-MARC**：三者均面向压缩上下文做模型适配，但 EPIC 依赖预设回复做离线教师强制蒸馏，TBD 结合了真值答案监督，O-MARC 依赖基于答案与格式奖励的 GRPO；CAFD 在零真值、零奖励条件下走在线自蒸馏路线，且覆盖了筛选、合并与 LLM 内部渐进剪枝三类异构压缩器。
- **vs DivPrune / OmniZip / SEATS**：这些工作聚焦于优化压缩机制本身以保留更关键的 Token；CAFD 与它们正交互补，不改动压缩算法与推理结构，而是提升语言模型利用残留压缩上下文的推理能力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将无真值在线自蒸馏引入全模态 Token 压缩适配，以全量 Token 视图充当特权教师的切入点干净且有说服力，但在方法构件上大量复用 OPSD 的在线采样与截断 JSD 范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个音视频基准、5 类异构压缩器、5 个部署预算共 125 组条件，并配有数据规模、训练保留率、散度目标、无问题通用提示、目标域视频不重叠适配、多种子稳定性与细粒度错改对诊断，实验设计非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事清晰克制，公式与实验协议交待极细（包括 FLOPs 代理、视频转码、零重叠核查与负面子类分析），可复现性高。
- 价值: ⭐⭐⭐⭐☆ 对需要低成本部署长音视频 OmniLLM 的工程团队非常实用，无需标注数据即可在现有压缩流水线上进一步换取精度或压低 Token 预算。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)
- [\[CVPR 2026\] MM-SeR: Multimodal Self-Refinement for Lightweight Image Captioning](../../CVPR2026/vlm_efficiency/mm-ser_multimodal_self-refinement_for_lightweight_image_captioning.md)
- [\[CVPR 2026\] Curvature-Aware Zeroth-Order Optimization for Memory-Efficient Test-Time Adaptation](../../CVPR2026/vlm_efficiency/curvature-aware_zeroth-order_optimization_for_memory-efficient_test-time_adaptat.md)
- [\[ECCV 2026\] Paying More Attention to Visual Tokens in Self-Evolving Large Multimodal Models](../../ECCV2026/vlm_efficiency/paying_more_attention_to_visual_tokens_in_self-evolving_large_multimodal_models.md)
- [\[ICML 2026\] Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs](../../ICML2026/vlm_efficiency/gated_relational_alignment_via_confidence-based_distillation_for_efficient_vlms.md)

</div>

<!-- RELATED:END -->
