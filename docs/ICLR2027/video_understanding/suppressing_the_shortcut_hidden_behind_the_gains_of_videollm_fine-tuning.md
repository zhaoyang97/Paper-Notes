---
title: >-
  [论文解读] Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning
description: >-
  [ICLR 2027][视频理解][VideoLLM 微调] 针对视频大语言模型（VideoLLM）在监督微调（SFT）过程中隐蔽习得文本捷径、导致分布偏移下泛化收益丧失的问题，本文提出正交投影微调方法 VETO，通过校准无视频文本激活子空间并在每步更新中将 LoRA 权重投影至其正交补空间，以几乎零额外开销（1.06× SFT）在保持分布内精度的同时显著抑制文本捷径，并在 6 个分布外视频理解基准上全面超越标准 SFT。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "VideoLLM 微调"
  - "文本捷径抑制"
  - "正交投影"
  - "LoRA"
  - "分布外泛化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning

**会议**: ICLR 2027  
**arXiv**: [2611.25776](https://arxiv.org/abs/2611.25776)  
**代码**: [https://github.com/Youngwoo-git/VETO](https://github.com/Youngwoo-git/VETO)  
**领域**: 视频理解  
**关键词**: VideoLLM 微调, 文本捷径抑制, 正交投影, LoRA, 分布外泛化  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/](https://papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/)  

## 一句话总结
针对视频大语言模型（VideoLLM）在监督微调（SFT）过程中隐蔽习得文本捷径、导致分布偏移下泛化收益丧失的问题，本文提出正交投影微调方法 VETO，通过校准无视频文本激活子空间并在每步更新中将 LoRA 权重投影至其正交补空间，以几乎零额外开销（1.06× SFT）在保持分布内精度的同时显著抑制文本捷径，并在 6 个分布外视频理解基准上全面超越标准 SFT。

## 研究背景与动机
监督微调（SFT）是让预训练视频大语言模型（VideoLLM）适配下游视频问答任务、将推理能力落地到动态视觉语义的核心环节，即便是强化学习（RL）后训练方法也仍以 SFT 为基础。然而，视频问答数据中往往存在隐蔽的文本统计规律，作者通过在 Something-Something v2（SSv2）上构造 16 个硬负样本动作家族并严格执行「盲过滤」（剔除基座模型仅凭文本在 3 次选项乱序中全答对的样本，使基座无视频准确率降至 19.3%，低于随机猜测的 25.7%）后发现：标准 LoRA 微调依然会让模型在不看视频的情况下将准确率飙升至 49.8%（+30.5 个百分点）。更棘手的是，这种文本捷径早在第 1 个 epoch、仅用 1k 样本时就已经形成，且横跨 5 大语言模型家族的 7 个 VideoLLM（3B 至 32B）均无一例外。

这种现象的危险之处在于它被分布内精度的上涨完美掩盖。在 SSv2 上，SFT 的全输入准确率从 49.1% 涨到 89.6%，捷径似乎只是与视觉阅读并行共存；可一旦迁移到视频、问题与选项风格迥异的分布外基准 Perception Test，SFT 的全输入准确率（61.1%）与基座模型持平、毫无增益，无视频文本准确率却暴涨 17.0 个百分点，说明捷径直接挤占了视觉证据的决策空间。现有的去偏思路难以根治这一矛盾：数据清洗必须预先明确定义何为捷径规律，但过滤后残留的选项措辞关联极难显式枚举；损失函数惩罚（如 LMH、mDPO）或推理期对比解码（如 VCD）只约束最终输出，不仅无法阻止捷径写入权重，还往往以大幅掉点或数倍训练开销为代价。

既然数据过滤挡不住、训后修正又为时已晚，干预必须直接落在捷径被写入参数的那一刻。本文观察到，无论文本捷径的具体表层规律是什么，只要模型仅靠文本做推断，其前向计算就必然落在基座模型处理纯文本输入所占据的激活子空间内。**核心 idea：无需预先定义任何数据级捷径特征，先在基座模型上用少量无标注纯文本前向校准各层线性模块的文本激活主子空间，再在 LoRA 微调的每一步将参数更新硬投影到该子空间的正交补空间，从而在保留基座原有语言先验的同时，从源头阻断微调写入新的纯文本捷径，迫使模型依赖视频证据作答。**

## 方法详解

### 整体框架
VETO（Video-Evidence Training via Orthogonal projection）将去捷径干预完全解耦为「训练前一次性校准」与「训练中逐步正交约束」两个阶段，不改动训练数据、损失函数或学习率调度。校准阶段针对每个 VideoLLM 基座仅需运行一次，收集纯文本输入下的隐层激活并提取主方向作为捷径子空间；微调阶段沿用标准 LoRA 配方，仅在每次优化器步进后对 LoRA 的降维矩阵施加一次正交投影，将落入纯文本方向的权重增量实时清零，而把由视频特征激发的正交方向留给模型学习。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["无标注校准集（400条纯文本）"] --> B["无视频文本子空间校准<br/>前向采集激活并提取主特征向量"]
    B --> C["构造各层正交投影矩阵 P"]
    D["全输入视频问答训练样本"] --> E["标准 LoRA 梯度更新"]
    C --> F["逐步 LoRA 正交投影<br/>每步将降维矩阵右乘 P 清零捷径分量"]
    E --> F
    F --> G["依赖视频证据推理的 VideoLLM"]
```

### 关键设计

**1. 无视频文本子空间校准：无需枚举规律即可定位纯文本计算方向**

传统去偏方法受限于必须先定义「哪种文本特征算捷径」，而 VETO 把问题转化为几何定位：寻找基座模型仅凭文本做前向计算时所占据的激活子空间。具体而言，作者从训练池中按动作家族分层抽取 400 条无标注样本组成校准集（不参与后续训练），去掉视频后仅将问题与选项输入冻结的基座模型，采集每个待微调线性模块（Decoder 各层的 `q`、`k`、`v`、`o`、`gate`、`up`，保留 `down` 不动）在所有文本 token 位置上的输入激活矩阵 $H_{\text{text}}^{l} \in \mathbb{R}^{d_{\text{in}} \times n_{\text{text}}}$，并计算其未中心化的二阶矩矩阵：

$$C^{l} = \frac{1}{n_{\text{text}}} H_{\text{text}}^{l} (H_{\text{text}}^{l})^{\top}$$

这里刻意不做去均值处理，是因为纯文本激活的均值方向本身就是文本通路高频占据的维度，必须一并纳入抑制范围。随后对 $C^{l}$ 做特征分解，按特征值降序保留最小秩 $r^{l}$，使其累计特征值之和至少覆盖总迹的 $\rho$ 比例（默认 $\rho = 0.95$），得到张成捷径子空间的列正交基 $U_{1}^{l} \in \mathbb{R}^{d_{\text{in}} \times r^{l}}$。这一子空间反映的是基座模型自身的文本表示几何结构而非特定样本：在 Qwen2.5-VL-7B（$d_{\text{in}} = 3{,}584$）上，仅需占输入维度 7.0% 的平均秩 $\bar{r} = 250$ 就能覆盖 94.8% 的留出集纯文本激活能量，甚至在从未见过的 6 个分布外基准纯文本上也能覆盖 77.8%–83.9% 的能量（同秩随机子空间仅约 7%）。

**2. 逐步 LoRA 正交投影：在参数更新处预防性阻断捷径写入**

拿到各层的文本子空间基底 $U_{1}^{l}$ 后，VETO 构造正交补投影矩阵 $P^{l} = I - U_{1}^{l}(U_{1}^{l})^{\top}$，并将其直接作用在 LoRA 更新 $\Delta W^{l} = B^{l} A^{l}$ 的输入端。具体做法极其简洁：每次优化器更新参数后，对每个适配层的降维矩阵执行一次右乘投影 $A^{l} \leftarrow A^{l} P^{l}$，由此严格保证如下不变性：

$$\big(W^{l} + \Delta W^{l} P^{l}\big)\,\mathbf{u} = W^{l}\,\mathbf{u}, \qquad \forall\,\mathbf{u} \in \mathrm{span}(U_{1}^{l})$$

这一设计同时带来三个关键优势。第一，它是**预防性**而非事后修补：从第一个梯度步开始，更新就无法进入纯文本子空间，优化器动量（AdamW 一二阶矩）也无需额外投影，因为投影算子的幂等性会在下一步立即把渗入子空间的权重分量归零（实测泄漏率 $\|A^{l}U_{1}^{l}\|_{F}/\|A^{l}\|_{F}$ 全程保持数值零，而标准 SFT 高达 0.34）。第二，它**只约束增量而不破坏基座**：基座模型原有权重 $W^{l}$ 完全不动，合理的常识与语言先验得以保留，被抹掉的仅仅是微调企图额外写入的文本捷径。第三，它**为视频证据留出了充足学习通道**：当视频 token 进入上下文后，跨模态注意力会把文本位置的激活推离纯文本子空间（附录测量显示文本位置落在 $U_{1}^{l}$ 内的能量占比从 0.950 降至 0.879，其中注意力输出投影 `o` 降幅最大至 0.851），LoRA 更新恰好在这些被视频激发出的正交方向上自由学习。

### 损失函数 / 训练策略
VETO 完整复用标准 SFT 的交叉熵损失与训练配置，唯一超参数为子空间能量覆盖率 $\rho = 0.95$。主实验在盲过滤后的 SSv2 训练集（剔除 400 条校准样本后剩余 56,522 条）上训练，每个视频均匀采样 16 帧（分辨率 $\le 360 \times 420$），采用秩 16、缩放系数 32、dropout 0.05 的 LoRA 适配 `q, k, v, o, gate, up` 模块；使用 AdamW 优化器（学习率 $10^{-4}$、权重衰减 0.01、余弦退火含 10% 预热、每步 8 样本、bf16 精度），最多训练 10 个 epoch，在 200 条独立验证集上按早停策略（patience=3）选checkpoint，所有结果在 3 个随机种子上取均值与标准差。计算开销方面，单张 NVIDIA B200 上一次性校准仅耗时 0.03 GPU-h，单 epoch 训练耗时 4.67 GPU-h（标准 SFT 为 4.40 GPU-h，仅增 6%），远低于 LMH（5.05× SFT）和 mDPO（3.18× SFT）。

## 实验关键数据

### 主实验
在 Qwen2.5-VL-7B 上，下表汇总了分布内（SSv2 测试集 7,816 条）以及 6 个未见分布外视频理解基准（全部经相同盲过滤处理）的全输入准确率（Acc.）与无视频文本增益（Text $\Delta$，相对于基座模型，越低代表捷径抑制越彻底）：

| 数据集 | 指标 | Base | SFT | VETO（本文） | VETO vs SFT |
|--------|------|------|-----|--------------|-------------|
| SSv2（分布内） | Acc. / Text $\Delta$ | 49.1 / – | 89.6 / +30.5 | 89.2 / **+6.0** | -0.4 / **-24.5** |
| Perception Test | Acc. / Text $\Delta$ | 61.1 / – | 61.1 / +17.0 | **64.3** / **+4.9** | **+3.2** / **-12.1** |
| Vinoground | Acc. / Text $\Delta$ | 55.9 / – | 63.5 / +13.5 | **66.9** / **+7.7** | **+3.4** / **-5.8** |
| AoTBench | Acc. / Text $\Delta$ | 41.3 / – | 53.1 / +10.9 | **55.2** / **+5.6** | **+2.1** / **-5.3** |
| MVBench | Acc. / Text $\Delta$ | 58.0 / – | 56.5 / +7.8 | **58.0** / **+3.5** | **+1.5** / **-4.3** |
| TVBench | Acc. / Text $\Delta$ | 42.4 / – | 44.3 / +7.6 | **46.4** / **+3.0** | **+2.1** / **-4.6** |
| TempCompass | Acc. / Text $\Delta$ | 64.0 / – | 65.8 / +4.0 | **67.6** / **+2.4** | **+1.8** / **-1.6** |

此外，在其余 6 个跨架构 VideoLLM（Qwen2.5-VL-3B/32B、Qwen3-VL-8B、LLaVA-OneVision-7B、Molmo2-O-7B、Gemma4-E2B）以及另外两个自由措辞数据集（NExT-QA、STAR）上的微调实验均复现了一致规律：例如在 STAR 上，VETO 在保持全输入准确率微升（70.9% vs SFT 70.5%）的同时，将 Text $\Delta$ 从 +11.6 压降至 +1.3。

### 消融实验
在 SSv2 测试集（Qwen2.5-VL-7B）上，对比数据级、损失级、更新级替代方案以及 VETO 自身约束超参数与投影时机的消融结果如下：

| 配置 / 方法 | 类别 | Acc. (%) | Text $\Delta$ ($\downarrow$) | 训练开销 | 说明 |
|-------------|------|----------|------------------------------|----------|------|
| SFT（基线） | 基线 | 89.6 | +30.5 | 1.00× | 全输入高，但无视频准确率翻倍 |
| Reshuffled options | 数据干预 | 89.4 | +30.2 | 1.00× | 仅打乱选项位置几乎无法抑制捷径 |
| LMH | 损失干预 | 83.4 | +13.3 | 5.05× | 需额外偏置模型，精度大幅下跌 6.2% |
| mDPO | 损失干预 | 87.0 | +26.1 | 3.18× | 抑制效果弱且掉点 2.6% |
| Random subspace | 更新干预 | 89.6 | +30.4 | 1.06× | 同秩随机投影无效，证明校准方向是关键 |
| VETO ($\rho=0.90$) | 能量阈值 | 88.6 | +12.9 | 1.06× | 仅封锁 3.0% 维度，捷径残留较多 |
| **VETO ($\rho=0.95$)** | **默认配置** | **89.2** | **+6.0** | **1.06×** | **封锁 7.0% 维度，无视频准确率回归随机水平（25.3%）** |
| VETO ($\rho=0.99$) | 能量阈值 | 89.5 | +1.1 | 1.06× | 封锁 25.9% 维度，抑制更彻底且不掉点 |
| 仅初始化投影 | 投影时机 | 88.7 | +30.0 | 1.00× | 训练中更新迅速漂回子空间，完全失效 |
| 仅训练后投影 | 投影时机 | 82.4 | +2.4 | 1.00× | 事后切除虽压低捷径，但丢弃有效学习导致大掉点 |

### 关键发现
- **决定成败的是子空间方向与全程约束**：同等秩的随机子空间投影（89.6% / +30.4）与标准 SFT 几乎无异，说明起作用的不是降秩正则化而是纯文本激活方向；仅在初始化投影会让泄漏率在第 1 个 epoch 就回升至 0.20、第 4 个 epoch 升至 0.30，而训练后一次性投影则会损失 7.2 个百分点的准确率，证明唯有「每步投影」才能既防捷径又不伤性能。
- **能量阈值 $\rho$ 呈现平滑权衡且不损精度**：将 $\rho$ 从 0.90 提高到 0.99，Text $\Delta$ 从 +12.9 单调压低到 +1.1，全输入准确率反而稳定在 88.6%–89.5%（种子方差内）。作者选用 $\rho = 0.95$ 是因为此时仅占用 7.0% 的输入维度，而到 0.99 时保留秩会陡增至 25.9%。
- **机理探针证实 VETO 真正依赖视频而非文本定局**：通过隐状态偏移、选项预测熵与视频注意力屏蔽三项探针发现，SFT 在无视频时的选项归一化熵已低至 16%（SSv2）和 33%（Perception Test），即不看视频就已「胸有成竹」，视频仅分别消解了 14% 和 19% 的不确定性；而 VETO 无视频时保持 68% 和 81% 的高不确定性，引入视频后熵骤降至 2% 和 18%（视频消解 66% 与 63%）。推理期屏蔽文本对视频 token 的注意力后，SFT 在 Perception Test 上仍保留 45.7% 的正确答案，而 VETO 降至 26.3%，与基座（25.2%）几乎一致。

## 亮点与洞察
- **把「定义捷径」转化为「几何定位文本通路」**：现有去偏工作往往困在如何显式刻画数据偏差的死胡同里，本文反其道而行之，直接用基座模型在无视频输入下的激活主子空间框定一切纯文本推理方向，跳过了所有依赖数据集先验的启发式规则。
- **利用未中心化二阶矩与低秩幂等投影实现零痛落地**：不中心化保留了文本激活均值方向，将投影直接右乘到 LoRA 的 $A$ 矩阵既省去了维护完整权重梯度的显存开销，又借幂等性免除了修改优化器状态的麻烦，在单卡 B200 上仅增加 6% 训练时间。
- **跨模态迁移潜力明确**：这种「校准单模态子空间 + 正交约束适配器更新」的范式并不局限于视频问答，可直接迁移到图像 VQA、音频-语言模型乃至多传感器具身智能体的微调中，用于防止强模态（如文本或本体状态）在微调中压制弱模态（视觉、听觉或触觉）信号。

## 局限与展望
- **评测与捷径度量局限于选择题格式**：作者明确指出，本文对无视频捷径的定量测量依赖多选题选项字母的准确率与预测熵，尽管 VETO 本身不依赖选择题形式，但在开放式生成问答中如何精确量化文本捷径仍有待探索。
- **可能同时误伤合理的纯文本新能力**：在子空间 $\mathrm{span}(U_{1}^{l})$ 内部，正交投影会一视同仁地阻断所有针对文本的新增更新——包括可能有益的指令格式遵循或纯文本推理改进；当下游任务确实需要同时适应新文本模板与视频内容时，硬投影的边界可能需要更精细的软约束或分层控制。
- **适配器形态与后训练阶段扩展**：当前实现仅基于 LoRA 的输入侧降维矩阵，未来可扩展至全参数微调、其他 PEFT 适配器以及 RL 后训练（如 GRPO/PPO）的策略更新约束；此外，VETO 刻意不触碰基座权重，因此无法消除基座模型预训练阶段已经固化的语言偏见。

## 相关工作与启发
- **vs 数据过滤与损失去偏方法（如 RUBi、LMH、mDPO）**：它们试图通过数据重采样、引入额外文本偏置模型或在损失函数中惩罚无视频高置信度样本来纠偏，往往需要预先假定偏差形式或付出 3–5 倍训练代价且容易掉点；VETO 直接在参数更新空间做正交隔离，免定义、开销仅 1.06× 且分布内几乎无损。
- **vs 推理期对比解码（如 VCD）**：VCD 通过对比原视频与加噪视频的 logits 来放大视觉信号，但既不改变权重中已形成的文本捷径，也无法在无视频探针下生效（附录 Table F 显示 VCD 对 SFT 准确率几乎无提升）；VETO 在训练期从源头阻止捷径写入，二者原则上互补。
- **vs 持续学习与知识编辑中的零空间投影（如 InfLoRA、AlphaEdit）**：这类方法利用正交/零空间投影来「保护」旧任务或已有知识不被新更新覆盖；VETO 巧妙地把同一数学工具反转过来，将保护旧特征的约束变成「阻止新捷径形成」的防火墙。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将去捷径问题从数据/损失层面推进到 LoRA 更新子空间的几何正交约束，思路干净且反直觉地有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 个跨家族 VideoLLM、6 个分布外基准、多维度替代方案与三类机理探针，并补齐了多数据集微调与算力成本统计。
- 写作质量: ⭐⭐⭐⭐⭐ 问题发现、几何动机、数学性质与实验验证环环相扣，论述克制且透明。
- 价值: ⭐⭐⭐⭐⭐ 改动极小、几乎零额外算力开销且可直接即插即用到现有 LoRA 微调管线中，对多模态后训练具有很强的实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] TempSamp-R1: Effective Temporal Sampling with Reinforcement Fine-Tuning for Video LLMs](../../NeurIPS2025/video_understanding/tempsampr1_effective_temporal_sampling_with_reinforcement_fi.md)
- [\[CVPR 2026\] Learning to Refuse: Refusal-Aware Reinforcement Fine-Tuning for Hard-Irrelevant Queries in Video Temporal Grounding](../../CVPR2026/video_understanding/learning_to_refuse_refusal-aware_reinforcement_fine-tuning_for_hard-irrelevant_q.md)
- [\[ICLR 2026\] Map the Flow: Revealing Hidden Pathways of Information in VideoLLMs](../../ICLR2026/video_understanding/map_the_flow_revealing_hidden_pathways_of_information_in_videollms.md)
- [\[ICML 2026\] ProAct-VL: A Proactive VideoLLM for Real-Time AI Companions](../../ICML2026/video_understanding/proact-vl_a_proactive_videollm_for_real-time_ai_companions.md)
- [\[CVPR 2026\] Fine-VAD: Towards Fine-Grained Video Anomaly Detection via Progressive Cross-Granularity Learning](../../CVPR2026/video_understanding/fine-vad_towards_fine-grained_video_anomaly_detection_via_progressive_cross-gran.md)

</div>

<!-- RELATED:END -->
