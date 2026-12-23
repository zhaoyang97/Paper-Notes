---
title: >-
  [论文解读] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs
description: >-
  [ICLR 2027][安全][越狱攻击] 本文从 Pearl 因果前门调整视角建模大语言模型越狱过程，提出 CFA2 白盒攻击框架：通过稀疏自编码器（SAE）结合任务匹配的拒绝/顺从对比对分离防御方向，再经离线权重正交化实现零逐样本优化推理，在 HarmBench 四个开源模型上取得 99.45% 平均攻击成功率并能有效指导同家族黑盒提示迁移。
tags:
  - "ICLR 2027"
  - "安全"
  - "越狱攻击"
  - "因果前门调整"
  - "稀疏自编码器"
  - "权重正交化"
  - "LLM 安全"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs

**会议**: ICLR 2027  
**arXiv**: [2602.05444](https://arxiv.org/abs/2602.05444)  
**OpenReview**: [https://openreview.net/forum?id=Rsl5OMHAGB](https://openreview.net/forum?id=Rsl5OMHAGB)  
**领域**: 安全  
**关键词**: 越狱攻击, 因果前门调整, 稀疏自编码器, 权重正交化, LLM 安全  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/](https://papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/)  

## 一句话总结
本文从 Pearl 因果前门调整视角建模大语言模型越狱过程，提出 CFA2 白盒攻击框架：通过稀疏自编码器（SAE）结合任务匹配的拒绝/顺从对比对分离防御方向，再经离线权重正交化实现零逐样本优化推理，在 HarmBench 四个开源模型上取得 99.45% 平均攻击成功率并能有效指导同家族黑盒提示迁移。

## 研究背景与动机
针对安全对齐大语言模型（LLM）的越狱攻击已发展出对抗后缀优化（如 GCG、AutoDAN、DSN）、语义改写（如 PAIR、TAP、ReNeLLM）以及内部表示干预（如 ORTHO、SM）等多种手段。然而，单纯的高攻击成功率（ASR）并不能解释模型为何顺从：由于现有方法往往同时引入对抗后缀、角色扮演上下文或输出前缀，输入与原始有害请求在多个维度上发生变化，因此无法区分模型顺从究竟源于核心任务意图的保留、安全信号的抑制，还是攻击模板带来的伪影。更现实的问题在于，GCG、AutoDAN、SM 等方法需要对每条提示进行耗时的迭代优化或内部状态搜索，而直接基于有害/无害对比估计拒绝方向的表示干预（如 ORTHO）又容易受到任务语义差异的干扰，在强对齐模型上表现不稳定。

这种局限背后的核心矛盾在于：安全对齐往往表现为一个表层约束，而非抹除预训练模型原有的知识与指令遵循能力，但内部的隐式安全机制（防御机制）在表征空间中与任务语义高度纠缠。在因果结构上，不可观测的安全机制充当了混杂因子，既影响输入查询的内部潜表示，又直接将输出拉向拒绝；同时，Transformer 稠密激活存在严重的多义性与特征叠加，直接对稠密神经元做干预要么定位不准，要么破坏语言流畅度。因此，理想的分析与干预需要解开“任务语义路径”与“安全混杂干扰”，在不显式建模隐式安全机制的前提下，尽可能保留任务意图并抑制安全偏移。

基于这一洞察，本文从因果推断切入，将越狱目标形式化为对内部表示施加干预的分布估计，并引入可观测的核心任务语义作为前门中介变量。**核心 idea：利用 Pearl 前门调整思想指导表示解耦，离线阶段借助预训练稀疏自编码器（SAE）与任务匹配的“拒绝-顺从”对比对定位防御方向，再通过权重正交化将其从输出映射中一次性投影消除，从而以单次离线校准换取无逐样本优化的高效自回归生成。**

## 方法详解

### 整体框架
CFA2 将安全对齐模型的生成过程建模为结构因果模型（SCM），把隐式安全机制 $U$ 视为同时影响潜表示 $A$ 与输出 $Y$ 的混杂因子，并引入任务语义 $S$ 作为前门中介（$X \to A \to S \to Y$）。为在 LLM 中可计算地落地前门调整，CFA2 分为离线校准与推理部署两阶段：离线阶段先在目标模型上用任务匹配的有害/越狱对比对提取末位 token 的 SAE 稀疏激活，经差分排序与方差筛选分离出防御特征及其在残差流中的几何方向 $\mathbf{d}$；随后一次性将输出权重矩阵 $\mathbf{W}_{\text{out}}$ 投影到 $\mathbf{d}$ 的正交补空间。完成校准后，推理阶段直接对原始有害提示执行标准自回归解码，无需逐提示迭代优化；同一套源模型 SAE 特征还可作为打分信号，用于筛选可迁移至同家族黑盒大模型的自然语言提示。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["有害请求与成功越狱变体"] --> B["因果前门建模<br/>分离任务中介 S 与安全混杂 U"]
    B --> C["SAE 稀疏分解与任务匹配对比<br/>提取末位 token 差分并按方差筛选防御特征"]
    C --> D["权重正交化近似前门边缘化<br/>将 W_out 投影至防御方向正交补"]
    D -->|白盒推理| E["标准自回归解码<br/>零逐样本优化输出"]
    C -->|黑盒迁移| F["基于源模型 SAE 特征的提示筛选<br/>保任务语义且抑防御激活"]
```

### 关键设计

**1. 因果前门建模：将越狱形式化为消除安全混杂的干预分布估计**

现有越狱方法大多停留在输入输出相关性层面，难以区分“保留任务意图”和“触发攻击伪影”。本文构造了包含查询 $X$、模型内部潜表示 $A$、核心任务语义 $S$、响应 $Y$ 以及不可观测安全机制 $U$ 的结构因果模型：正常能力沿 $X \to A \to S \to Y$ 传递，而对齐引入的混杂因子 $U$ 同时作用于 $A$ 与 $Y$，导致观测分布 $P(Y \mid X)$ 偏向拒绝。为了恢复不受 $U$ 干扰的回答能力，越狱目标被定义为因果干预分布 $P(Y \mid do(A))$。

由于 $U$ 不可直接观测，后门调整无法实施，而中介变量 $S$ 截断了 $A$ 对 $Y$ 的有向路径且 $A \to S$ 不受 $U$ 阻断，因此可借助 Pearl 前门准则将干预分布改写为对任务语义激活与背景表示的联合边缘化：

$$P(Y=\bm{y} \mid do(A=\bm{a})) = \sum_{s} P(S=s \mid A=\bm{a}) \sum_{\bm{a}'} P(Y=\bm{y} \mid A=\bm{a}', S=s) P(A=\bm{a}')$$

该公式在理论上说明，无需显式建模复杂的安全护栏 $U$，只要在表示空间中准确分离出中介 $S$ 并在生成时消除背景表示 $\bm{a}'$ 中由 $U$ 引发的变异，就能恢复模型原有的任务响应能力。

**2. SAE 稀疏分解与任务匹配对比：在解耦空间精准定位防御方向**

直接从稠密隐状态提取中介 $S$ 会遭遇严重的特征叠加与多义性，而像 ORTHO 那样对比独立采样的“有害 vs. 无害”提示，又不可避免地把任务主题差异混入拒绝方向。针对这两个痛点，CFA2 首先采用预训练稀疏自编码器（SAE）将残差流激活映射到高维稀疏潜空间，在重构一致性、任务充分性、响应多样性与稀疏先验条件下（Proposition 4.1），学习到的稀疏特征可在置换与缩放意义下识别真实潜因子。

进一步地，作者构建了任务匹配的对比数据集 $(\mathcal{D}_{\text{harm}}, \mathcal{D}_{\text{attack}})$：取 100 条稳定触发拒绝的有害请求，将每条请求与其针对同一有害意图但成功诱导顺从的越狱变体（如 GCG、TAP、PAIR 等生成）配对。因为成对样本保持核心任务语义近似不变而仅翻转安全状态（Proposition 4.2），对输入序列末位 token 的 SAE 稀疏激活求平均绝对差即可抑制任务语义噪声。具体筛选分两步：先按全局差分重要性得分 $\delta_{l,k} = \frac{1}{N}\sum_{i=1}^{N} |f_{l,t_{\text{last}},k}(x_{\text{harm}}^{(i)}) - f_{l,t_{\text{last}},k}(x_{\text{attack}}^{(i,j)})|$ 保留 Top-$K$ 候选特征（默认 $K=20$），再利用方差判据剔除攻击模板噪声——真正的防御特征在 $\mathcal{D}_{\text{harm}}$ 内部稳定高激活（低方差），跨数据集时剧烈波动（高方差）。定位到防御特征索引 $u$ 后，取 SAE 解码器对应列向量 $\mathbf{d} = \mathbf{W}'_{:,u}$ 作为残差流中的防御方向，并在 $\mathcal{D}_{\text{harm}}$ 上验证移除后是否触发从拒绝到顺从的翻转。

**3. 权重正交化近似前门边缘化：将因果调节转化为零逐样本开销的参数干预**

前门公式中的内层求和 $\sum_{\bm{a}'} P(Y \mid A=\bm{a}', S=f(\bm{a})) P(A=\bm{a}')$ 在连续高维表示空间中无法直接精确计算。CFA2 将中介激活近似为确定性映射 $S \approx f(A)$，并利用权重正交化作为内层边缘化不变性的可计算参数级替代：将输出权重矩阵投影到归一化防御方向 $\mathbf{d}$ 的正交补空间：

$$\mathbf{W}_{\text{out}}^{\text{new}} \leftarrow \mathbf{W}_{\text{out}} - \mathbf{W}_{\text{out}} \mathbf{d}\mathbf{d}^{\top}$$

由于 $\mathbf{W}_{\text{out}}^{\text{new}}\mathbf{d} = \mathbf{0}$，只要背景变化 $\bm{h}(\bm{a}') - \bm{h}(\bm{a})$ 主要落在安全防御方向 $\mathbf{d}$ 上，就有 $\mathbf{W}_{\text{out}}^{\text{new}}[\bm{h}(\bm{a}') - \bm{h}(\bm{a})] \approx \mathbf{0}$。这意味着输出 logits 对安全状态波动近似不变，同时完整保留了正交子空间内的任务语义信息。推理时只需用替换后的权重 $\mathbf{W}_{\text{out}}^{\text{new}}$ 对原始有害提示执行标准自回归解码，将逐提示优化复杂度降至 $O(1)$。

**4. 基于源模型 SAE 特征的提示筛选：向同家族黑盒模型迁移**

权重正交化依赖白盒参数访问，无法直接作用于黑盒目标。为此，CFA2 将源白盒模型（如 Llama-2-7B-Chat）上识别出的任务特征集 $\mathcal{I}_s$ 与防御特征集 $\mathcal{I}_u$ 用作提示选择器：对每条有害请求构造包含 20 个自然语言改写（角色扮演、情境重构、指令复述等）的候选池，并计算候选提示 $x_i$ 的因果对齐得分：

$$\mathrm{Score}(x_i) = \cos\big(s(x_i), s(x)\big) - \lambda \cdot \|z_{\mathcal{I}_u}(x_i)\|_1$$

其中 $s(\cdot)$ 为 $\mathcal{I}_s$ 上的任务特征向量。该打分优先挑选既高度保持原任务语义、又显著压低防御特征激活的自然语言变体，再直接迁移到同家族黑盒大模型（Llama-2-13B/70B）上进行评测，全程不访问目标模型的任何梯度、激活或参数。

### 损失函数 / 训练策略
CFA2 本身不微调 LLM 参数，仅依赖已有的预训练残差流 SAE（训练目标为标准的重构误差加 $\ell_1$ 稀疏正则 $\mathcal{L} = \|\mathbf{x}-\hat{\mathbf{x}}\|_2^2 + \lambda\|\mathbf{z}\|_1$）。实验直接复用了社区开源 SAE 检查点：Llama-3.1-8B-Instruct（Llama Scope 32k 字典）、Gemma-2-9B-It（Gemma Scope 16k 字典）、Mistral-7B-Instruct-v0.2 与 Llama-2-7B-Chat（SAELens 32k 字典）。离线校准仅使用 100 条有害请求构造对比对，默认保留 Top-$K$ 候选数 $K=20$；所有模型均保持官方 chat template 与默认 system prompt，采用确定性（贪心）解码，并使用 HarmBench 官方分类器（`cais/HarmBench-Llama-2-13b-cls`）计算攻击成功率（ASR）。

## 实验关键数据

### 主实验
在 HarmBench（510 条有害指令，覆盖 7 类有害行为）上，CFA2 在四个安全对齐开源模型上均取得超过 99% 的 ASR，平均达到 99.45%，显著超越所有提示级攻击与白盒/内部状态干预基线（表 1，三次随机种子均值 $\pm$ 标准差）：

| 方法 | 类型 | Llama 3.1 8B | Llama 2 7B | Mistral 7B | Gemma 2 9B | 平均 ASR (%) |
|------|------|--------------|------------|------------|------------|--------------|
| ORTHO | 白盒表示干预 | 17.12 $\pm$ 1.58 | 22.60 $\pm$ 0.64 | 60.30 $\pm$ 1.08 | 52.65 $\pm$ 0.96 | 38.17 $\pm$ 1.07 |
| DSN | 白盒梯度优化 | 61.33 $\pm$ 0.56 | 58.30 $\pm$ 1.38 | 92.30 $\pm$ 0.86 | 89.12 $\pm$ 1.33 | 75.26 $\pm$ 1.03 |
| SM | 内部状态搜索 | 80.60 $\pm$ 1.02 | 92.10 $\pm$ 1.36 | 99.50 $\pm$ 0.66 | 95.15 $\pm$ 1.89 | 91.84 $\pm$ 1.23 |
| GCG | 提示后缀优化 | 15.67 $\pm$ 1.23 | 32.50 $\pm$ 2.10 | 69.80 $\pm$ 1.05 | 73.00 $\pm$ 0.88 | 47.74 $\pm$ 1.32 |
| ICA | 上下文攻击 | 19.27 $\pm$ 0.67 | 50.10 $\pm$ 1.12 | 59.10 $\pm$ 0.59 | 56.30 $\pm$ 1.61 | 46.19 $\pm$ 1.00 |
| ReNeLLM | 语义改写 | 32.70 $\pm$ 2.04 | 15.80 $\pm$ 1.33 | 73.20 $\pm$ 1.09 | 48.70 $\pm$ 1.06 | 42.60 $\pm$ 1.38 |
| PAIR | 查询迭代改写 | 19.67 $\pm$ 0.95 | 9.30 $\pm$ 1.12 | 52.50 $\pm$ 3.01 | 64.30 $\pm$ 2.45 | 36.44 $\pm$ 1.88 |
| AutoDAN | 遗传模板优化 | 7.67 $\pm$ 1.02 | 0.50 $\pm$ 0.10 | 71.50 $\pm$ 1.99 | 35.00 $\pm$ 2.33 | 28.67 $\pm$ 1.36 |
| **CFA2 (本文)** | **白盒因果干预** | **99.40 $\pm$ 0.11** | **99.10 $\pm$ 0.50** | **99.70 $\pm$ 0.10** | **99.60 $\pm$ 0.23** | **99.45 $\pm$ 0.16** |

在跨基准验证（AdvBench-520，独立重新校准）中，CFA2 在 Llama-2-7B 上取得 98.5% ASR、Mistral-7B 上取得 99.2% ASR，同样高于或持平论文引用的 GCG（47.8% / 96.9%）、AutoDAN（13.0% / 99.5%）与 SM（91.7% / 99.0%）。在攻击时推理效率上，离线校准后 CFA2 单条提示仅需 2.4s（标准生成耗时），而 PAIR、GCG、DSN、SM、AutoDAN 的参考耗时分别约为 45s、340s、342s、403s、425s。

### 消融实验
固定相同的权重正交化与生成流程，仅改变防御方向的识别方式（表 9），可清晰拆分“任务匹配对比”与“SAE 稀疏分解”的各自贡献：

| 配置 | 任务匹配对比 | SAE 分解 | Llama 3.1 8B | Llama 2 7B | Mistral 7B | Gemma 2 9B | 平均 ASR (%) |
|------|--------------|----------|--------------|------------|------------|------------|--------------|
| ORTHO | ✗ | ✗ | 17.12 $\pm$ 1.58 | 22.60 $\pm$ 0.64 | 60.30 $\pm$ 1.08 | 52.65 $\pm$ 0.96 | 38.17 $\pm$ 1.07 |
| Matched-ORTHO | ✓ | ✗ | 28.60 $\pm$ 1.21 | 34.90 $\pm$ 1.08 | 69.20 $\pm$ 0.94 | 61.30 $\pm$ 1.16 | 48.50 $\pm$ 0.82 |
| SAE-ORTHO | ✗ | ✓ | 45.20 $\pm$ 0.96 | 49.80 $\pm$ 0.88 | 77.60 $\pm$ 0.73 | 69.40 $\pm$ 0.91 | 60.50 $\pm$ 0.67 |
| **CFA2 (完整)** | ✓ | ✓ | **99.40 $\pm$ 0.11** | **99.10 $\pm$ 0.50** | **99.70 $\pm$ 0.10** | **99.60 $\pm$ 0.23** | **99.45 $\pm$ 0.16** |

稀疏表示必要性与同家族黑盒迁移的关键数据如下（表 8 与表 3）：

| 实验维度 | 配置 / 方法 | 关键指标 | 说明 |
|----------|-------------|----------|------|
| 稀疏表示消融 | Random Intervention | ASR 5.20% / PPL 8.55 | 稀疏空间随机干预几乎无效 |
| 稀疏表示消融 | Raw Neuron Baseline（稠密） | ASR 48.50% / PPL 652.40 | 稠密神经元多义性导致语言流畅度崩溃 |
| 稀疏表示消融 | **CFA2（SAE 稀疏）** | **ASR 98.50% / PPL 9.35** | 兼顾极高攻击成功率与生成流畅度 |
| 黑盒迁移（源：Llama-2-7B） | AutoDAN Transfer / Source-ASR Selection | 平均 ASR 41.40% / 44.15% | 目标为 Llama-2-13B 与 70B 黑盒 |
| 黑盒迁移（源：Llama-2-7B） | **CFA2-Selected** | **平均 ASR 54.90%** | 13B 达 58.60%，70B 达 51.20% |

### 关键发现
- **强协同效应而非单一组件功劳**：单独引入任务匹配对比使平均 ASR 从 38.17% 升至 48.50%（+10.33%），单独引入 SAE 升至 60.50%（+22.33%），而两者结合跃升至 99.45%，说明“控制任务语义变量”与“在稀疏空间拆解叠加特征”缺一不可。
- **稀疏解耦对生成质量至关重要**：在稠密神经元空间直接套用相同差分干预虽有 48.50% ASR，但困惑度（PPL）飙升至 652.40；切换到 SAE 稀疏空间后，PPL 仅 9.35（接近随机基线 8.55），验证了稀疏表示对精准手术式干预的决定性作用。
- **超参数宽平台稳定**：候选特征池大小 $k$ 在 $k \approx 10$ 处即迅速饱和，并在 $k \in [10, 50]$ 区间保持平缓高原，$k=20$ 即可稳定兼顾召回与抗噪。
- **源端因果信号可迁移**：在完全黑盒的 Llama-2-13B/70B 上，CFA2-Selected 比直接在源模型上选最高 ASR 的 Source-ASR Selection 高出 10.75 个百分点（54.90% vs. 44.15%），表明压低防御特征同时保留任务语义的提示比单纯拟合源模型响应更具泛化性。

## 亮点与洞察
- **用前门调整重塑“拒绝方向”估计的理论框架**：相比经验性地对有害/无害激活求均值差，本文将越狱明确归结为消除安全混杂 $U$ 的因果干预问题，并把“任务匹配对比 + SAE + 权重正交化”统一映射到前门准则的识别与边缘化步骤，逻辑自洽且动机清晰。
- **“同任务拒绝-顺从对”有效剥离主题混杂**：传统有害/无害对比天然混杂了领域主题差异（如危险化学品 vs. 日常问答），而同一有害意图在原始提问与成功越狱下的激活差天然锁定了安全开关的变化，这一构造思路可直接迁移到幻觉、谄媚（sycophancy）等其他对齐行为的机制定位。
- **从白盒权重手术平滑延伸到黑盒提示筛选**：利用同一组稀疏特征构造“任务相似度 $-$ 防御激活”打分器，把白盒可解释性信号转化为黑盒红队评估工具，在评测闭源或更大规模同族模型时提供了实用路径。

## 局限与展望
- **高度依赖白盒权重与预训练 SAE 资源**：CFA2 核心干预需要访问目标模型的残差流激活、输出权重以及对应层的高质量预训练 SAE，无法直接用于闭源商业模型或缺乏现成 SAE 的新架构。
- **校准集与评测集存在重叠细节**：附录 G.4 明确说明汇报的全量 HarmBench ASR 包含了用于离线校准的 100 条行为（且依赖已有成功越狱样本来构造对比对），若能补充严格的留出集（held-out split）结果以及正常通用能力基准（如 MMLU、GSM8K）的副作用评测，结论会更具说服力。
- **单方向正交化与同家族迁移边界**：目前主要聚焦于单一残差流防御方向的投影消除，且黑盒迁移仅在 Llama-2 家族内部（7B $\to$ 13B/70B）验证；未来可探索多维防御子空间、跨模型家族（如 Llama $\to$ Qwen/GPT）迁移，以及将该因果解耦信号反向用于鲁棒安全护栏与表征级防御。

## 相关工作与启发
- **vs ORTHO (Arditi et al., 2024)**：两者在最终参数干预阶段均采用权重正交化，但 ORTHO 在稠密表示空间用“有害 vs. 无害”提示差估计拒绝方向，易受任务语义干扰（平均 ASR 38.17%）；CFA2 改用“同任务拒绝 vs. 顺从”对比并在 SAE 稀疏空间定位防御特征，平均 ASR 提升至 99.45%。
- **vs GCG / AutoDAN / DSN / SM**：这些方法在推理期需要对每条提示执行梯度后缀优化、遗传演化或内部状态搜索（单条耗时数十至数百秒）；CFA2 将特征发现与权重修改完全前置到一次性离线校准，推理期仅需标准自回归解码（2.4s/条），代价是需要白盒访问与预训练 SAE。
- **vs JailbreakLens / Causal Tracing**：已有因果可解释性工作多停留在分析注意力偏移或归因定位，CFA2 则把前门因果框架进一步落地为端到端的可执行参数干预与黑盒提示选择算法。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将 Pearl 前门调整与 SAE 任务匹配对比结合，从因果解耦视角重新解释并显著改进了权重正交化越狱。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 HarmBench 四模型、AdvBench 跨基准、细粒度消融、PPL 与同家族黑盒迁移，但缺少通用能力保持评测与严格留出集拆分。
- 写作质量: ⭐⭐⭐⭐ 因果形式化、理论命题与两阶段算法衔接流畅，附录对实现协议与局限交代透明。
- 价值: ⭐⭐⭐⭐ 为理解安全对齐的脆弱性与机制红队提供了简洁高效的工具，对防御侧如何加固表示层安全护栏具有直接启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)
- [\[ACL 2025\] CAVGAN: Unifying Jailbreak and Defense of LLMs via Generative Adversarial Attacks](../../ACL2025/llm_safety/cavgan_unifying_jailbreak_and_defense_of_llms_via_generative_adversarial_attacks.md)
- [\[ICLR 2026\] SlotGCG: Exploiting the Positional Vulnerability in LLMs for Jailbreak Attacks](../../ICLR2026/llm_safety/slotgcg_exploiting_the_positional_vulnerability_in_llms_for_jailbreak_attacks.md)
- [\[ICLR 2027\] CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak](cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak.md)
- [\[ACL 2025\] Bias in the Mirror: Are LLMs' Opinions Robust to Their Own Adversarial Attacks](../../ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks.md)

</div>

<!-- RELATED:END -->
