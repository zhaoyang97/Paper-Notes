---
title: >-
  [论文解读] One-Step Text Generation by Seq-Drifting
description: >-
  [ICLR 2027][LLM 其他][单步文本生成] 本文提出 Seq-Drifting，将连续域漂移（Drifting）框架拓展至词元表示序列，借助单位球面几何、上下文依赖的候选词支持集与角向吸引/排斥力，直接学出从高斯噪声到整段文本的单步前向映射；在 LM1B 上单步即达 36.01 Gen-PPL，较最强 4 步蒸馏扩散语言模型提速 11.2 倍。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "单步文本生成"
  - "漂移模型"
  - "球面表示"
  - "非自回归生成"
  - "扩散语言模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One-Step Text Generation by Seq-Drifting

**会议**: ICLR 2027  
**arXiv**: [2610.12879](https://arxiv.org/abs/2610.12879)  
**OpenReview**: [https://openreview.net/forum?id=YHqiLhTols](https://openreview.net/forum?id=YHqiLhTols)  
**代码**: [https://github.com/jyliu-ai/Seq-Drifting](https://github.com/jyliu-ai/Seq-Drifting)  
**领域**: LLM 其他  
**关键词**: 单步文本生成, 漂移模型, 球面表示, 非自回归生成, 扩散语言模型  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/](https://papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/)  

## 一句话总结
本文提出 Seq-Drifting，将连续域漂移（Drifting）框架拓展至词元表示序列，借助单位球面几何、上下文依赖的候选词支持集与角向吸引/排斥力，直接学出从高斯噪声到整段文本的单步前向映射；在 LM1B 上单步即达 36.01 Gen-PPL，较最强 4 步蒸馏扩散语言模型提速 11.2 倍。

## 研究背景与动机
自回归（AR）语言模型虽然主导了文本生成，但逐词元串行解码使推理延迟随序列长度线性增长。离散与连续扩散语言模型（如 MDLM、Duo、FLM、ELF、LangFlow）允许并行更新词元，却仍需数十至上千步迭代去噪才能产出连贯文本；即便借助 SDTT、Di4C、FMLM 等少步蒸馏方法将采样压缩到 1–4 步，极低步数下的生成质量仍明显受限。另一方面，图像生成领域新近提出的漂移建模（Drifting）绕开了推理期轨迹展开，在训练期用漂移场逐步演化单步前向映射，使收敛后一次前向传播即可完成噪声到数据的映射。

将漂移建模直接迁移到文本面临三重结构性障碍。首先，文本空间离散且语义非平滑：在连续嵌入空间中做一次漂移通常会落在有效词嵌入之间的空白区域，且嵌入距离近并不保证语义连贯（单个词元替换即可破坏句意）；若改对单个句向量做漂移，则又把难题转嫁给了句向量到词元序列的解码，且丢失了逐位置监督信号。其次，文本续写高度依赖前文语境：训练语料中的参考句对应的是参考上下文而非生成器当前生成的上下文，直接拿固定参考词元做逐位置漂移目标会造成上下文错配与训练震荡。第三，基于余弦相似度解码时，欧氏空间中的排斥力可以通过拉大嵌入模长来拉开距离，却完全不改变解码出的词元，既浪费排斥力又导致训练发散。

本文选择在逐位置连续词元表示上实施漂移，并把生成器输出、词表嵌入与漂移更新全部统一到单位球面上，使几何更新与余弦解码严格对齐。**核心 idea：为生成器当前上下文的每个位置构造包含多个合理候选词的动态支持集，在单位球面上施加低温角向寻峰吸引力、跨样本与序列内双排斥力及测地线更新，从而在不依赖迭代采样的前提下直接学出高质量单步文本生成器。**

## 方法详解

### 整体框架
Seq-Drifting 直接学习一个单步生成器 $G_\theta$，在推理时只需一次前向传播即可把单个共享高斯噪声向量（可选拼接条件前缀）映射为完整的文本序列。训练期，模型先将生成器输出的逐位置向量投影到单位球面并临时解码为词元序列，再据此构造每个位置的上下文依赖支持集；随后在球面上计算朝向支持集的角向吸引力，以及远离同批其他样本和本序列其他位置的双重排斥力，将合力投影至切空间并沿大圆走一步测地线得到停止梯度（stop-gradient）目标，最后用均方误差回归驱动生成器向该目标演化。支持模型仅在训练期构造支持集，推理期完全不需要。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高斯噪声 ε<br/>（可选条件前缀 p）"] --> B["球面单步生成器<br/>并行输出并归一至单位球面"]
    B --> C["余弦近邻临时解码<br/>得到当前生成上下文"]
    C --> D["上下文依赖词元支持集<br/>冻结支持模型 / 语料检索"]
    B --> E["角向寻峰吸引与双排斥<br/>支持集吸引 + 跨样本/序列内排斥"]
    D --> E
    E --> F["球面测地线更新<br/>切空间投影 + 指数映射生成目标"]
    F --> G["Stop-Gradient 球面回归<br/>更新生成器参数 θ"]
    B -->|推理阶段直接余弦解码| H["单步输出文本序列"]
```

### 关键设计

**1. 球面单步生成器：将表示空间、漂移几何与余弦解码统一到单位球面**

生成器 $G_\theta$ 是一个 12 层 pre-LN Transformer（隐藏维 768、12 头、FFN 3072，带 QK-norm 与 LayerScale），把 128 维共享噪声 $\epsilon$ 线性投影并重塑为长度为 $T$ 的序列，加上可学习位置编码后一次前向输出所有位置的连续表示；条件生成时通过无门控交叉注意力读取前缀嵌入。为消除欧氏排斥导致的模长膨胀问题，论文将生成器输出与冻结词表嵌入表全部 $L_2$ 归一化到单位球面 $S^{D-1}$，推理时直接取与单位球面词嵌入内积最大的非特殊词元，无需额外词表 softmax 头。

这种设计把吸引力、排斥力与离散词元恢复绑定到同一套方向几何上：任何对表示的推拉都必须通过改变方向来生效，无法靠拉大范数「作弊」，从而保证排斥力真正转化为词元级多样性。

**2. 上下文依赖词元支持集：用集合值动态正样本解决离散续写错配**

在开放式生成中，单一参考句在位置 $t$ 的词元通常与生成器当前已生成的前缀不兼容；若强行将所有噪声拉向单一目标，又会抹杀多模态续写。Seq-Drifting 为每个位置 $t$ 构造一个由合理候选词的单位嵌入组成的支持集 $\mathcal{S}_t$，将「语境合理性」与「具体选哪一个词」解耦：支持集限定合法词表锚点，具体归属则交给局部核函数由噪声自己决定。

论文给出两种构造路径：离策略（off-policy）方案通过 $n$-gram 距离从真实语料库检索匹配序列在位置 $t$ 的词元；在策略（on-policy）方案则把生成器当前临时解码出的序列送入一个冻结的语言模型（支持模型），一次因果前向即可同时得到全部位置的下一词分布，并取前 $k$ 个最高概率词元构成 $\mathcal{S}_t$（默认 $k=64$）。实验表明在策略支持集能随生成器上下文实时自适应，避免了固定语料目标与排斥力对抗导致的震荡，因此作为默认配置；且该方法天然支持从零训练的同语料支持模型（Seq-DriftingS）或公开预训练模型（Seq-DriftingP），甚至可通过多次采样适配闭源语言模型。

**3. 角向寻峰吸引与双排斥：在防止模式坍缩的同时抑制句内重复**

给定位置 $t$ 的球面输出 $\boldsymbol{e}_t$ 与支持集 $\mathcal{S}_t$，吸引力按角距离 $d(\boldsymbol{e}_t,\boldsymbol{w}) = 1 - \boldsymbol{e}_t^\top \boldsymbol{w}$ 构造低温相似度核并做均值漂移：

$$\varphi(\boldsymbol{w},\boldsymbol{e}_t) \propto \exp\!\left(-\frac{d(\boldsymbol{e}_t,\boldsymbol{w})}{s_t \tau}\right), \qquad \boldsymbol{u}_t = \sum_{\boldsymbol{w}\in\mathcal{S}_t} \varphi(\boldsymbol{w},\boldsymbol{e}_t)(\boldsymbol{w}-\boldsymbol{e}_t)$$

其中 $s_t$ 是位置 $t$ 候选词角距离的标准差，用于自适应不同语境下候选集的分散程度；温度 $\tau < 1$（默认 $0.3$）使核权重高度集中于离当前输出最近的那个合法候选词，从而呈「寻峰（mode-seeking）」而非均值模糊特性——不同噪声得以各自锁定不同的合理续写，而不是全部塌向候选集的平均向量。

为了阻止不同噪声坍缩到同一输出并消除并行生成常见的句内复读，论文对每个位置同时施加两类角向排斥：跨样本排斥 $\boldsymbol{r}_t^{\mathrm{out}}$ 推开同批其他样本在位置 $t$ 的表示，序列内排斥 $\boldsymbol{r}_t^{\mathrm{in}}$ 推开同一序列其余位置的表示，二者采用与吸引相同的角向核。关键之处在于，两种排斥力在加权前都会按批次与位置上的均方根（RMS）重缩放到与吸引力同一量级，再乘以权重 $\lambda_{\mathrm{out}}$ 和 $\lambda_{\mathrm{in}}$。作者在附录 A.2 的条件不动点分析中证明：正是这种「相对吸引力重缩放」机制，使得当生成表示落到合理词嵌入且 $\tau \to 0$ 时，吸引力趋零会同步关闭排斥力，让 $q_\theta = p_{\mathrm{data}}$ 成为理想漂移场的严格不动点，而不必依赖原始 Drifting 的反对称条件。

**4. 球面测地线更新：有界切空间步进与条件热身**

将吸引与重缩放后的双排斥合成总漂移力 $\boldsymbol{F}_t = \boldsymbol{u}_t + \lambda_{\mathrm{out}}\widetilde{\boldsymbol{r}}_t^{\mathrm{out}} + \lambda_{\mathrm{in}}\widetilde{\boldsymbol{r}}_t^{\mathrm{in}}$ 后，算法先减去其径向分量得到切平面投影 $\boldsymbol{F}_t' = \boldsymbol{F}_t - (\boldsymbol{F}_t^\top \boldsymbol{e}_t)\boldsymbol{e}_t$，再通过球面指数映射沿大圆前进一个有界弧长 $\alpha = \min(\|\boldsymbol{F}_t'\|, \alpha_{\max})$ 生成目标：

$$\mathrm{goal}_t = \cos(\alpha)\,\boldsymbol{e}_t + \sin(\alpha)\,\frac{\boldsymbol{F}_t'}{\|\boldsymbol{F}_t'\|}$$

弧长上限 $\alpha_{\max} = \pi/2 \approx 1.5708$ 防止单步过冲，同时保证目标点始终位于单位球面上。对于条件生成，直接从零联合学习语言流畅度与前缀依赖容易不稳定，因此采用两阶段策略：先用常量填充词（如 `<|endoftext|>`）占位条件端做无条件热身，保持交叉注意力通路活跃的同时先学会流畅文本，再切换为真实前缀继续训练。

### 损失函数 / 训练策略
训练目标将测地线更新得到的 $\mathrm{goal}_{b,t}$ 视为停止梯度目标，在单位球面上最小化逐位置均方回归损失：

$$\mathcal{L}(\theta) = \mathbb{E}\left[\frac{1}{BT}\sum_{b,t}\left\|\boldsymbol{e}_{b,t} - \operatorname{sg}(\mathrm{goal}_{b,t})\right\|_2^2\right]$$

关键超参设置为：支持集大小 $k=64$，吸引温度 $\tau=0.3$，排斥权重 $\lambda_{\mathrm{out}}=5$、$\lambda_{\mathrm{in}}=100$，测地线上限 $\alpha_{\max}=1.5708$。优化器采用 AdamW（学习率 $2\times 10^{-4}$、weight decay 0、余弦退火，EMA 衰减 0.999），在 4 张 H200 GPU 上训练；无条件模型训练 $2\times 10^5$ 步，条件模型先无条件热身 $2\times 10^5$ 步再条件训练 $1\times 10^5$ 步（总步数远少于基线常见的 1.0–1.5M 步）。有效批大小在长度 128 时为 2048，长度 1024 时为 128。

## 实验关键数据

### 主实验
在无条件生成（LM1B 长度 128、OpenWebText 长度 1024）与条件续写（64→64 与 64→512）中，Seq-Drifting 均仅用 1 步前向传播，对比 FMLM、Duo+DCD、Duo+Di4C、MDLM+SDTT、MDLM+Di4C 等少步蒸馏扩散语言模型（Gen-PPL 越低越好，使用 GPT-2 Large 评测；Ent. 为一元熵）：

| 方法 | 步数 | LM1B 无条件 Gen-PPL↓ (Ent.) | OWT 无条件 Gen-PPL↓ (Ent.) | LM1B 64→64 Gen-PPL↓ (Ent.) | OWT 64→512 Gen-PPL↓ (Ent.) |
|------|------|-----------------------------|----------------------------|----------------------------|----------------------------|
| FMLM | 1 | 119.34 (4.16) | 169.32 (5.17) | 162.20 (3.78) | 418.37 (3.32) |
| FMLM | 4 | 98.76 (4.21) | 111.49 (5.36) | 124.74 (3.82) | 320.22 (3.52) |
| Duo+DCD | 4 | 195.52 (4.23) | 252.04 (5.49) | 209.32 (3.74) | 205.79 (3.75) |
| Duo+Di4C | 4 | 150.67 (4.00) | 154.67 (4.85) | 476.22 (3.48) | 254.55 (3.75) |
| MDLM+SDTT | 4 | 181.08 (4.23) | 319.73 (5.36) | 139.73 (3.74) | 298.50 (3.75) |
| MDLM+Di4C | 4 | 247.32 (4.00) | 226.95 (5.37) | 231.36 (3.82) | 226.34 (3.75) |
| **Seq-DriftingS（同语料从零训练支持模型）** | **1** | **93.81** (4.21) | 183.98 (4.95) | **79.13** (3.74) | **119.13** (4.10) |
| **Seq-DriftingP（预训练 GPT-2 支持模型）** | **1** | **36.01** (4.42) | 128.33 (5.08) | **76.16** (4.40) | **168.34** (4.78) |

在速度方面，单步 Seq-Drifting 相比 4 步 FMLM 在 LM1B 上提速 **11.2×**、在 OpenWebText 上提速 **10.1×**，相比 1024 步多步扩散模型提速 **900–2500×**。使用 Pythia-1B 与 OPT-1.3B 替换评测模型后，排名结论保持一致（如 Seq-DriftingP 在 LM1B 上分别为 36.07 与 43.07，远优于 4 步 FMLM 的 79.86 与 80.37）。

在下游任务上，Seq-Drifting 同样展现出单步优势（WMT14 De–En 译文与 XSum 摘要以同架构从零训练的 AR 模型为支持模型；推理任务在 0.5B Qwen2.5 骨干上直接以真实解答构造支持集）：

| 任务 / 模型 | 步数 | WMT14 BLEU↑ | XSum ROUGE-1 / 2 / L↑ | SVAMP ACC↑ (ms) | ASDiv ACC↑ (ms) | ProofWriter ACC↑ (ms) |
|-------------|------|-------------|-----------------------|-----------------|-----------------|-----------------------|
| AR | 逐词 | 25.2 | 30.5 / 10.2 / 24.4 | 27.92 (49.42) | 44.97 (31.07) | 85.90 (41.90) |
| MDLM / NAR | 4 / 1 | <<10 | 19.0 / 2.4 / 13.2 | 4.72 (2.70) | 1.73 (1.30) | 0.00 (1.42) |
| ELF / Coconut | 1 / 潜推理 | 11.5 | 23.7 / 5.7 / 19.4 | 17.76 (25.80) | 22.59 (26.63) | – |
| **Seq-Drifting（对标数据集真值）** | **1** | **18.6** | **24.7 / 5.3 / 20.1** | **13.60 (5.88)** | **19.11 (1.05)** | **79.31 (3.68)** |
| **Seq-Drifting（对标支持 AR 采样）** | **1** | **30.8** | **33.2 / 11.6 / 28.7** | – | – | – |

### 消融实验
在无条件（128）与条件（64→64）设置下逐项验证核心组件（基于 Seq-DriftingP）：

| 配置 | 无条件 Gen-PPL↓ | 无条件 Entropy | 条件 Gen-PPL↓ | 条件 Entropy | 说明 |
|------|-----------------|----------------|---------------|--------------|------|
| Full model（Seq-DriftingP） | 36.01 | 4.42 | 76.16 | 4.40 | 完整球面在策略模型 |
| 欧氏更新（Euclidean） | 发散 | 发散 | 发散 | 发散 | 排斥拉大模长，损失爆炸 |
| 离策略语料检索（off-policy） | >>1000 | >>6 | >>10000 | >>4 | 温度退火后出现锯齿状极限环震荡 |
| 去掉序列内排斥（w/o intra） | 10.01 | 1.82 | 12.18 | 1.31 | 退化为严重句内词元重复（虚假低 PPL） |
| 仅同前缀跨样本排斥（per-context） | – | – | 81.27 | 4.27 | 与全批次跨样本排斥差别不大 |
| 去掉无条件热身（w/o warm-up） | – | – | 53.57 | 3.87 | 熵值明显偏低，多样性受损 |

### 关键发现
- **球面几何与在策略支持集是稳定训练的硬前提**：改为欧氏更新会直接导致损失发散；改为固定语料检索（off-policy）会在低温寻峰后触发「排斥过度打散 → 吸引拉回 → 再次打散」的发散锯齿震荡（附录 B.8）。
- **序列内排斥防复读、跨样本排斥定模式**：去掉序列内排斥虽然表观 Gen-PPL 降到 10.01，但熵值暴跌至 1.82，说明输出沦为高频复读；超参扫描（图 4）表明 $\lambda_{\mathrm{out}}$ 的影响显著大于 $\lambda_{\mathrm{in}}$，过弱会导致多噪声塌向平均方向，而支持集过小（$k=4$）也会引发模式坍缩（熵 < 3.5）。
- **前缀约束放大同语料方案的优势，支持模型缩放收益显著**：在 64→512 长条件续写中，无额外数据的 Seq-DriftingS（119.13）甚至反超 Seq-DriftingP（168.34），说明前缀大幅缩小了合理续写空间；在 WMT14/XSum 中将支持模型从 GPT-2 Small 扩到 Medium/Large 可持续拉高单步生成指标，且单步输出对标支持模型自身采样时可达 30.8 BLEU 与 33.2 ROUGE-1。

## 亮点与洞察
- **用「集合值上下文支持 + 低温寻峰」绕开非自回归多模态平均难题**：传统单步非自回归模型面对多种合理续写时被迫输出模糊平均；Seq-Drifting 不给单条噪声硬派唯一答案，而是提供候选集合并让每个噪声按自身初始位置锁定最近候选，把多模态分配自然融入一次前向映射。
- **相对吸引力重缩放打通了非反对称漂移场的不动点理论**：原始 Drifting 依赖正负样本对称抵消才能保证 $V_{p,p}=0$，但文本的逐位置条件支持集天然不对称；将排斥力按吸引力 RMS 缩放后，吸引趋零时排斥自动关闭，既允许训练早期施加很强的防坍缩排斥（如 $\lambda_{\mathrm{in}}=100$），又保留了收敛不动点与有限温度误差界。
- **为「把现有自回归 LLM 转化为单步生成器」提供了无轨迹蒸馏范式**：无需先训练多步扩散教师再做轨迹蒸馏，只需冻结任意自回归模型做一次并行前向打分即可直接训练单步映射；该思路也可迁移到代码补全、语音离散码本等需要高速并行的序列生成任务。

## 局限与展望
- **长序列与多步 SOTA 仍有差距**：在 OpenWebText 长度 1024 无条件生成中，Seq-DriftingP 的 Gen-PPL（128.33）落后于 4 步 FMLM（111.49）及 1024 步 ELF（7.73）/ MDLM（42.36），说明超长序列的全局一致性仅靠单次前向与局部逐位置支持仍难以完全捕获。
- **生成上限受制于支持模型与表层词元监督**：训练期依赖支持模型构造 $\mathcal{S}_t$，翻译和摘要中对标数据集真值（18.6 BLEU）与对标支持模型采样（30.8 BLEU）的显著落差表明，生成器学到的分布高度绑定于支持模型的偏好；此外，余弦近邻解码丢失了更细粒度的语义与长度控制（当前为固定长度输出）。
- **推理能力与模型规模仍处早期验证阶段**：数学推理（SVAMP 13.60%、ASDiv 19.11%）仍明显落后于同规模 AR（27.92%、44.97%）并略低于潜空间推理基线 Coconut；未来可结合更强的支持模型、句子级语义信号、自适应长度预测，或将 Seq-Drifting 与块级半自回归生成结合以兼顾长程连贯性与低延迟。

## 相关工作与启发
- **vs FMLM / SDTT / Di4C（少步蒸馏扩散语言模型）**：它们先训练多步扩散或流匹配模型，再通过自蒸馏或流映射把采样轨迹压缩到 1–4 步；Seq-Drifting 完全跳过轨迹建模与多步教师，直接用漂移场端到端训练单步映射，在 1 步下不仅质量反超 4 步基线（LM1B 36.01 vs 98.76），还带来 10–11× 延迟优势。
- **vs 原始 Drifting（Deng et al., 2026）**：原始 Drifting 针对连续图像空间设计，依赖欧氏空间反对称核均值漂移；本文将其改造为逐位置单位球面测地线漂移，以在策略支持集替代固定正样本、以相对吸引重缩放替代反对称性，补齐了离散非平滑文本序列的核心短板。
- **vs ELF / LangFlow（多步连续扩散语言模型）**：ELF 等连续流模型通过多步迭代在长文本上取得极低困惑度，但推理成本高出三个数量级；Seq-Drifting 证明了单步连续球面映射在短中程与条件任务上的可行性，两者在「单步草稿 + 极少步精修」方向上存在天然互补空间。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将 Drifting 范式成功拓展到离散文本序列单步生成，球面几何、动态支持集与相对重缩放不动点设计环环相扣。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖无条件/条件生成、跨评测器验证、翻译摘要、数学逻辑推理与完整消融，但长文本（1024）与更大规模 LLM 支持模型的探索尚有空间。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导严谨，附录的不动点误差界与离策略震荡分析非常有说服力。
- 价值: ⭐⭐⭐⭐⭐ 为非自回归单步文本生成以及将现有自回归 LLM 转化为极速单步生成器开辟了不同于扩散轨迹蒸馏的新路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] FS-DFM: Fast and Accurate Long Text Generation with Few-Step Diffusion Language Model](../../ICLR2026/llm_nlp/fs-dfm_fast_and_accurate_long_text_generation_with_few-step_diffusion_language_m.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ACL 2025\] ATGen: A Framework for Active Text Generation](../../ACL2025/llm_nlp/atgen_a_framework_for_active_text_generation.md)
- [\[AAAI 2026\] Structured Language Generation Model: Loss Calibration and Formatted Decoding for Efficient Text](../../AAAI2026/llm_nlp/structured_language_generation_model_loss_calibration_and_formatted_decoding_for.md)
- [\[ACL 2025\] Personalized Text Generation with Contrastive Activation Steering](../../ACL2025/llm_nlp/personalized_text_generation_with_contrastive_activation_steering.md)

</div>

<!-- RELATED:END -->
