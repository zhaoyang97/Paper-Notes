---
title: >-
  [论文解读] SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks
description: >-
  [EMNLP 2026][Reasoning][早期退出] 针对多项选择与布尔判断等单 Token 决策任务，提出免训练的 SimLens 解码机制，仅保留起始 Token 与候选答案 Token 并经由高层前向续传以忠实唤起潜藏预测，并进一步通过轻量蒸馏监控器构建 SimExit 混合早期退出框架，在公平计算记账下实现最高 1.40× 稳定推理加速。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "早期退出"
  - "中间层表征解码"
  - "双Token续传"
  - "候选评分"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1568/)  
**领域**: LLM推理 / 早期退出与中间层解码  
**关键词**: 早期退出, 中间层表征解码, 双Token续传, 候选评分, 推理加速  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/](https://papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/)  

## 一句话总结
针对多项选择与布尔判断等单 Token 决策任务，提出免训练的 SimLens 解码机制，仅保留起始 Token 与候选答案 Token 并经由高层前向续传以忠实唤起潜藏预测，并进一步通过轻量蒸馏监控器构建 SimExit 混合早期退出框架，在公平计算记账下实现最高 1.40× 稳定推理加速。

## 研究背景与动机
自回归解码器大语言模型在由浅至深的层级计算中逐步提炼语义并形成预测决策。机制可解释性与高效推理领域的诸多探索表明，模型的中间隐状态早早便编码了丰富的下游任务语义与判别线索。为了挖掘这种深层语义演化的轨迹或实现早停退出以缩减推理延时，研究界广泛采用了 Logit Lens、Tuned Lens 以及 Future Lens 等一系列透镜式方法，直接利用输出词表投影或外挂学习的线性探针对中间层表征进行映射解码。然而，在较浅或中层网络中，直接线性解码往往表现得极不稳定且准确率低下，解码结果常常严重偏离模型最终层的真实输出；线性探针与未经校准的线性透镜在层级准确率上的巨大鸿沟表明，浅层性能瓶颈并非源于任务判别信息的缺失，而是线性映射无法承载深层非线性对齐与输出空间投影的重构需求。

传统的早期退出与推测跳层方案（如 CALM、LayerSkip、D3 等）主要立足于自回归长文本生成工作负载，通过在深度维度上自适应裁剪每个 Token 的前向计算层数来追求加速，但这要求在每一层全量保留并维护输入序列长度，不可避免地引入了繁重的键值缓存（KV-Cache）跳层回填开销与复杂的跨层管理逻辑。与无限制的自由长文本生成不同，诸如多项选择问答（ARC、HeadQA）、布尔事实校验（BoolQ）、检索增强生成（RAG）中的证据重排序与真伪核查、有害内容过滤及路由仲裁等高频线上应用，均属于结构固定的单 Token 候选评分范畴。在这些场景中，候选答案在输入 Prompt 结尾的特定位置直接由任务格式显式给出，因而无需在浅层盲目预测任意未知词汇，这为在序列维度进行自适应压缩提供了全新且未被探索的自由度。

面对这一特定计算范式，本文并未沿着设计参数量更大、架构更繁琐的非线性复杂探针方向探索，而是反思大模型深层残差块本身的非线性动态表达能力，探究能否在序列轴上进行极致剪裁以换取极高保真度的早期退出。**本文的核心 idea 是：在单 Token 候选评分任务中，于指定中间层仅保留起始 Token $\langle s\rangle$ 与候选答案 Token $\langle a\rangle$，将双 Token 缩减状态通过模型剩余高层进行免训练续传以忠实解码预测，并结合轻量蒸馏的线性熵监控器构建序列轴早期退出框架 SimExit。**

## 方法详解

### 整体框架
SimLens 是一套专为单 Token 决策任务量身定制的免训练中间层读取机制。在任务 Prompt 格式下，答案预测由 prompt 末尾的特定单 Token 决定（如选择题字母选项或 yes/no 标识）。当完整输入序列前向传播至某一选定的中间层 $l$ 时，SimLens 丢弃所有冗余的上下文 Token 隐状态，仅保留起始 Token $\langle s\rangle$ 与当前待打分的候选答案 Token $\langle a\rangle$ 对应的隐状态 $h_l^{\langle s\rangle}$ 和 $h_l^{\langle a\rangle}$。随后，将由这两个隐状态拼接构成的极简双 Token 序列 $[h_l^{\langle s\rangle}, h_l^{\langle a\rangle}]$ 喂入模型原生的剩余高层残差块 $T_{l+1:L}$ 中完成续传，并在最终层对 $\langle a\rangle$ 位置的表征映射为词表分布以直接读取决策。

为了将 SimLens 的保真读取能力转化为端到端推理加速，论文进一步构建了名为 SimExit 的混合早期退出框架。SimExit 引入了轻量级训练的线性探针 Linear SimLens 作为快速熵监控器。在完整序列逐层前向过程中，系统每隔 $N$ 层利用 Linear SimLens 计算当前候选答案位置的输出预测分布熵；一旦熵值跌破预设的置信度阈值 $\tau_{\text{exit}}$，即刻斩断完整长序列的后续前向计算，将当前层隐状态截断为双 Token 状态交由 SimLens 剩余层继续前向并完成答案解码。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["完整 Prompt 序列输入 (长度 n)"] --> B["逐层全序列前向传播 (l=1..L)"]
    B --> C["分层轻量线性熵监控 (Linear SimLens)"]
    C --> D{"置信度检查<br/>熵值 E(l) ≤ τ_exit ?"}
    D -->|否: 置信度不足| B
    D -->|是: 提前触发退出| E["双Token状态抽取与空间对齐<br/>仅保留起始符 <s> 与候选答案符 <a>"]
    E --> F["非线性高层续传 (SimLens 机制)<br/>两Token经由 T_l+1:L 前向传播"]
    F --> G["最终词表映射与单Token决策输出"]
    B -->|未触发退出至L层| G
```

### 关键设计

**1. 双Token状态抽取与空间对齐：以起始标记与候选标记构建极简续传对**

直接对中间层隐状态套用线性透镜往往在浅层剧烈失真，其根源在于中间层语义表征尚未与最终层的词表嵌入空间完成几何对齐，且丢失了上下文全局参照系。SimLens 在选定退出层 $l$ 时，显式提取两个互补的 Token 隐状态：起始 Token $h_l^{\langle s\rangle}$ 与候选答案 Token $h_l^{\langle a\rangle}$。在位置编码处理上，双 Token 被重置为紧凑索引 $\tilde{\text{pos}} = [0, 1]$ 并输入后续残差块 $T_{l+1:L}$：
$$[ h_L^{\langle s\rangle}, h_L^{\langle a\rangle} ] = T_{l+1:L} \left( [ h_l^{\langle s\rangle}, h_l^{\langle a\rangle} ] \right)$$
其中起始 Token $\langle s\rangle$ 充当全局调节条件与注意力汇（attention sink），稳定深层自注意力的基底能量分布；候选答案 Token $\langle a\rangle$ 则充当强语义锚点（semantic anchor），绑定待决策任务的候选判别语义。相比直接进行无上下文的单 Token 投射，该双 Token 组合以极小的序列计算成本（复杂度与长序列解耦为常数级），充分激活了高层自注意力和前馈网络的非线性变换能力，促成了中间表征向最终输出空间的平滑对齐。

**2. 蒸馏线性监控器 (Linear SimLens)：低开销高频置信度估计**

尽管 SimLens 的双 Token 续传相比完整序列极其廉价，但在中间层前向过程中如果每一层都执行一次深层续传以评估是否退出，依然会引入可观的累积计算负载。为此，论文设计了经由 SimLens 离线蒸馏得到的轻量线性映射 $F_l \in \mathbb{R}^{d \times d}$。不同于 Tuned Lens 逼近原始完整模型的全深层输出，Linear SimLens 专门以第 $l$ 层 SimLens 双 Token 续传后在 $\langle a\rangle$ 位置生成的软目标 logits $z_L^i$ 为教师信号，在冻结基座模型的条件下，通过最小化带温度系数 $\tau$ 的交叉熵损失进行训练：
$$\mathcal{L}_l = - \sum_{v \in V} p_{l, v}^{\text{SL}} \log \hat{p}_{l, v}, \quad \text{其中 } p_{l, v}^{\text{SL}} = \text{softmax}(z_L^i / \tau), \; \hat{p}_{l, v} = \text{softmax}(W F_l(h_l^{\langle a\rangle}) / \tau)$$
这种专门针对双 Token 续传后表征漂移进行拟合的线性监控器，在单次前向时仅需一次矩阵向量乘法即可完成置信度打分。更为关键的是，由于其仅捕获序列压缩后的决策对齐特性，Linear SimLens 展现出优于常规调优透镜的跨任务泛化迁移能力，仅在单数据集微调后便可直接应用于异质评估基准。

**3. 熵驱动自适应退出机制：基于序列轴截断的算力节约**

在推理执行期间，SimExit 以固定间隔 $N$ 层评估一次监控器。不同于易在多候选竞争下产生平局抖动的 top-2 概率差分策略，SimExit 采用候选预测分布的信息熵 $E(l)$ 作为退出准则：
$$E(l) = - \sum_{v=1}^V \hat{p}_v^{(l)} \log \hat{p}_v^{(l)}$$
当分布熵 $E(l) \le \tau_{\text{exit}}$ 时，表明模型内部对当前候选已形成充分确定性的判别，系统立即截断全序列运算，转入 SimLens 双 Token 续传路径。在计算复杂度上，标准 Transformer 全序列前向传播面对序列长度 $n$ 具有 $O(n^2)$ 的自注意力与 $O(n)$ 的 MLP 复杂度；而一旦在中间层 $l$ 退出，剩余 $L-l$ 层的注意力运算仅涉及 2 个 Token，使得后半程推理开销几乎与原始 Prompt 长度无关，从根本上规避了长上下文生成中深层跳跃带来的沉重 KV 缓存重构痛点。

### 损失函数 / 训练策略
SimLens 本身完全免训练（training-free），直接复用基座 LLM 冻结的权重参数与预训练词表投影矩阵 $W \in \mathbb{R}^{V \times d}$。Linear SimLens 监控器为各监控层独立学习一个轻量线性映射矩阵 $F_l$，基座模型参数全部冻结。训练使用 AdamW 优化器，学习率设为 $1 \times 10^{-3}$，批大小为 4，蒸馏温度 $\tau = 1.0$，在单张 NVIDIA A100 GPU 上针对下游任务训练集训练 10 个 epoch，并依据验证集损失保存最佳检查点。早期退出决策阈值 $\tau_{\text{exit}}$ 与监控步长 $N$ 通过网格搜索在保留验证集上标定，以在给定的容忍精度下降边界 $\delta$ 内实现最大化的计算加速比。

## 实验关键数据

### 主实验
在严格计入 SimLens 额外双 Token 高层续传开销的公平计算（Fair-Compute Accounting）基准下，对比各模型在 SimLens 最佳截断层处的解码表现与同等计算预算下的朴素中间层解码（Matched-Layer Naive Decoding）：

| 模型 | 评测数据集 | 最佳层级 | SimLens 准确率(%) | 同层朴素解码(%) | 绝对增益(pp) | 对应公平算力比 |
|---|---|---|---|---|---|---|
| LLaMA-7B | ARC | L24 | 70.6 | 20.4 | +50.2 | 0.788 vs 0.781 |
| LLaMA-7B | BoolQ | L16 | 84.9 | 0.0 | +84.9 | 0.537 vs 0.531 |
| LLaMA-7B | HeadQA | L19 | 43.6 | 16.9 | +26.7 | 0.633 vs 0.625 |
| Vicuna-7B | ARC | L26 | 75.4 | 72.9 | +2.5 | 0.849 vs 0.844 |
| Vicuna-7B | BoolQ | L21 | 84.6 | 10.1 | +74.5 | 0.691 vs 0.688 |
| Vicuna-7B | HeadQA | L20 | 51.2 | 30.6 | +20.6 | 0.663 vs 0.656 |
| **平均值 (Mean)** | — | **L21** | **68.4** | **25.2** | **+43.2** | **0.693 vs 0.688** |

在延伸测试的 3B-8B 系列现代化模型（Llama-3.1-8B、Qwen2.5-7B-Instruct、Qwen2.5-3B-Instruct）中，SimLens 在极浅层便能达到与完整深度持平的性能：在 ARC 上较 Logit Lens 提前 4-5 层达到近乎无损的判别率，在 BoolQ 上提前 3-6 层触及基线天花板（如 Qwen2.5-3B-Instruct 在 L28 达到 84.2%，提前 6 层超越 Logit Lens 的 83.5%）。

在端到端 SimExit 自适应退出评测中，全系统在保持最优精度的操作点下获得平均 1.15× 的端到端加速；在容许不超过 1.0 pp 精度损失的前提下，在 LLaMA-7B 和 Vicuna-7B 的六项设定中平均实现 1.40× 加速，在复杂长提示任务如 HeadQA 上加速比最高达 1.73×。

### 消融实验
消融实验深入验证了双 Token 中候选语义锚点 $\langle a\rangle$ 与起始引导标记 $\langle s\rangle$ 的不可或缺性：

| 实验组别 / 变体 | 替换或消融策略 | ARC 准确率(%) | 相对基准变化(pp) | 机制解释与说明 |
|---|---|---|---|---|
| **锚点消融 (ARC)** | Correct-A ($\langle a\rangle$ 保留正确候选) | 61.4 | 0.0 | 基准双 Token 状态输入 |
| | Wrong-A (替换为错误选项 Token) | 48.2 | -13.2 | 语义锚偏离，解码显著受挫 |
| | Random-A (替换为高斯随机向量) | 24.9 | -36.5 | 彻底丧失语义锚点，降至随机水平 |
| | Zero-A (替换为全零占位向量) | 25.2 | -36.2 | 证明 $\langle a\rangle$ 绝非语法占位符 |
| | Neutral-A (替换为 Padding 占位符) | 25.9 | -35.5 | 无任务语义指示，无法激活高层预测 |
| **起始符消融 (SimLens-NoS)** | 6项设定均值 (含 $\langle s\rangle$) | 68.4 | 0.0 | 最佳层级平均性能 |
| | 6项设定均值 (移除 $\langle s\rangle$) | 57.7 | -10.7 | 失去全局背景与注意汇引导 |
| | HeadQA 极端下潜 (LLaMA-7B) | 23.5 (vs 43.6) | -20.1 | 复杂候选空间对全局条件极度敏感 |
| | HeadQA 极端下潜 (Vicuna-7B) | 13.2 (vs 51.2) | -38.0 | 指令微调模型严重依赖起始引导标记 |

### 关键发现
- **双 Token 的功能互补性**：候选答案标记 $\langle a\rangle$ 承载了判别任务的强局部语义，一旦剥离将使模型退化为纯盲猜状态（下降超 35 pp）；而起始标记 $\langle s\rangle$ 承担了全局条件注入和注意力汇的关键职能，在多候选且答案空间复杂的 HeadQA 任务上，剥离起始符直接诱发高达 38.0 pp 的性能崩溃。
- **跨任务泛化与可迁移性**：仅在 ARC 单一数据集上蒸馏得到的 Linear SimLens 监控器，无需重新调优即可无缝迁移至 BoolQ、HeadQA 甚至通用的语言建模语料 WikiText-103，其层级交叉熵显著优于传统 Tuned Lens，证明双 Token 续传学到的表示漂移主要源自模型内在深层动力学而非特定数据拟合。
- **序列轴跳过 vs 深度轴跳过**：相比传统早期退出在每一步自回归生成都要进行跳层决策并承受 KV 缓存不一致性，SimExit 巧妙将提速收益锁定在单 Token 密集决策的前向计算上，其序列截断特性使得提速效率与 Prompt 输入长度呈正相关。

## 亮点与洞察
- **跳出“更深探针”内卷思维**：中间层信息读不出的死结，前人通常试图设计非线性多层感知机或更宽的投射器，而本文证明模型自身的高层残差块就是最优秀的非线性解码器，仅需 2 个 Token 即可低成本借力高层算力。
- **极简序列压缩机制的可复用性**：将起始标记作为条件汇与目标标记绑定的双元结构，为其他上下文压缩与判别式分类任务（如分类路由、RAG 重排核验）提供了一种通用且免训练的高效评估原型。
- **端到端公平计算记账范式**：作者没有隐匿双 Token 续传引入的额外算力，而是将额外 2-Token 的高层运算逐浮点计入总代价，给出了极具说服力的 iso-compute / iso-accuracy 分析基准。

## 局限与展望
- **工作负载限定于单 Token 候选打分**：SimLens 的核心机制依赖于 Prompt 格式中已知候选输出位置这一前提，目前仅适用于选择题、二分类判定与固定格式检索验证，无法直接作为无约束长文本自由生成的通用加速器。
- **多 Token 扩展时的 KV-Cache 回填代价**：若强行将 SimExit 拓展至自回归长文本生成，跳过层级的 KV-Cache 必须经过回填机制补全，随着生成长度增加，回填的额外计算开销将迅速侵蚀早期退出省下的序列算力。
- **对候选格式设计的敏感性**：在自由问答等开放式任务中，若无法将可能选项精准锚定在单一特定 Token 上，SimLens 必须依附额外的先验候选抽取流程。

## 相关工作与启发
- **vs Logit Lens / Tuned Lens**: Logit Lens 仅复用未经微调的词表投射，浅层失真严重；Tuned Lens 为每层训练线性映射以拟合全模型输出，但跨数据集迁移能力脆弱。SimLens 采用免训练的双 Token 续传借助原生高层结构非线性解码，精度与泛化性全面占优。
- **vs CALM / LayerSkip / D3**: CALM 与 LayerSkip 等方法在深度轴（Layer-axis）进行剪枝跳层以服务自回归长文本生成，需处理复杂的层级 KV 缓存状态；SimExit 在序列轴（Sequence-axis）截断长序列，仅保留 2 个 Token 续传，专攻单 Token 高频决策场景，两者优化轴线截然不同。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 提出序列轴两 Token 压缩续传的新视角，巧妙兼顾免训练性与高层非线性复用。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 种 3B-8B 模型，提供严格的公平计算度量、全面的跨任务迁移与注意力诊断。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨连贯，图表规范且数据自洽，消融剖析极其透彻。
- 价值: ⭐⭐⭐⭐☆ 在 RAG 验证、多分类路由及内容审核等高吞吐生产场景中具备极高的即插即用加速潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Dynamic Early Exit in Reasoning Models](../../ICLR2026/llm_reasoning/dynamic_early_exit_in_reasoning_models.md)
- [\[EMNLP 2026\] Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation](grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737.md)

</div>

<!-- RELATED:END -->
