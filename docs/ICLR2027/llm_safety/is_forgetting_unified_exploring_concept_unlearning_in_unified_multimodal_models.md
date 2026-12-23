---
title: >-
  [论文解读] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models
description: >-
  [ICLR 2027][安全][统一多模态模型] 本文首次系统研究统一多模态模型（UMM）中图像生成与视觉理解的跨通路概念遗忘问题，构建包含 30 个目标概念与 60 个近邻概念的配对诊断基准 UUBench，并提出协同闭式生成权重编辑与低秩理解微调的 UniForget 方法，在 BAGEL-7B-MoT 与 Janus-Pro-7B 上分别取得 80.0% 与 92.7% 的联合遗忘率。
tags:
  - "ICLR 2027"
  - "安全"
  - "统一多模态模型"
  - "跨通路概念遗忘"
  - "机器遗忘"
  - "UUBench"
  - "UniForget"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models

**会议**: ICLR 2027  
**arXiv**: [2611.04467](https://arxiv.org/abs/2611.04467)  
**OpenReview**: [https://openreview.net/forum?id=d5PLbOmiJM](https://openreview.net/forum?id=d5PLbOmiJM)  
**领域**: 安全  
**关键词**: 统一多模态模型, 跨通路概念遗忘, 机器遗忘, UUBench, UniForget  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/](https://papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/)  

## 一句话总结
本文首次系统研究统一多模态模型（UMM）中图像生成与视觉理解的跨通路概念遗忘问题，构建包含 30 个目标概念与 60 个近邻概念的配对诊断基准 UUBench，并提出协同闭式生成权重编辑与低秩理解微调的 UniForget 方法，在 BAGEL-7B-MoT 与 Janus-Pro-7B 上分别取得 80.0% 与 92.7% 的联合遗忘率。

## 研究背景与动机
以 BAGEL 和 Janus-Pro 为代表的统一多模态模型（Unified Multimodal Models, UMMs）将文生图与视觉理解整合进同一套模型中，但在大规模网络数据上预训练也会记忆并复现隐私、版权或敏感视觉概念。从头重训代价过高，而推理时护栏又容易被绕过，因此事后机器遗忘（post-hoc machine unlearning）成为更现实的治理手段。然而，既有概念遗忘研究几乎都在孤立的单通路上展开：一类面向扩散模型或自回归图像生成（如 ESD、TIME、UCE、EAR、Obliviate），只检验生成图像是否不再出现目标概念；另一类面向大语言模型或多模态理解模型（如 TOFU、MLLMU-Bench、CLEAR、SIU），只检验文本回答是否抹除敏感事实。当生成与理解由同一个 UMM 支撑时，一个直接却尚未被回答的问题浮现出来：参数共享是否意味着单通路遗忘能够自动迁移为跨通路联合遗忘？

作者的实证诊断给出了否定答案，并揭示出两个核心痛点。第一，单通路方法几乎无法实现跨通路联合遗忘：在 BAGEL-7B-MoT 与 Janus-Pro-7B 上，生成侧编辑方法 TIME 虽能分别达到 100.0% 与 96.7% 的目标生成遗忘率（TF），但视觉理解侧的直接身份遗忘率（DF）仅停留在 24.0% 与 30.7%；而理解侧基线（GD、KL）即便在自身通路也遗忘有限，且在生成侧完全无效（0.0% TF）。即便是将两端最强的基线直接叠加（TIME + GD），联合遗忘率也仅有 31.3% 和 41.3%。第二，现有方法常以牺牲模型可用性与近邻知识为代价：模型要么通过生硬拒答或空洞模板回避识别问题，要么显著拉低生成图像质量，甚至误伤语义相近的近邻概念（例如遗忘埃菲尔铁塔后，无法准确描述或生成东京塔）。

因此，真正的 UMM 概念遗忘必须在同一检查点上同时满足两通路行为抑制与效用保持：既不能生成目标概念，也不能在看到目标图像时说出其名称或别名，同时还要保留对目标图像的准确无名视觉描述、近邻概念表现以及通用生成/理解能力。**核心 idea：构建面向生成与理解配对评测的诊断基准 UUBench，并提出 UniForget，先通过带保留约束的闭式回归重定向语言骨干注意力投影实现生成侧遗忘，再在该检查点上冻结骨干训练多目标偏好 LoRA 实现理解侧去名化重定与效用保持，最后在参数空间按校准系数合并两阶段更新。**

## 方法详解

### 整体框架
本文包含两大部分：用于系统诊断跨通路遗忘与效用保持的配对基准 **UUBench**，以及在同一检查点上协同双通路参数更新的 **UniForget**。针对给定目标概念，UniForget 首先在预训练 UMM 的语言模型自注意力 `k_proj` 与 `v_proj` 矩阵上执行闭式权重编辑，将目标提示的表征映射到类别级通用锚点，同时软约束近邻与通用提示的原始输出不变；随后从生成编辑后的检查点出发冻结主干，利用可见训练集上的三类监督与稳定项微调局部层的低秩适配器（LoRA），促使模型在身份问答中输出准确通用类别而非拒答、在非身份问答中提供详尽且无目标名的视觉描述；最后将 LoRA 增量按校准强度系数 $\rho$ 合并回生成编辑后的权重，得到同时服务于文生图与图生文推理的单一最终检查点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练 UMM + 目标概念<br/>及近邻/类别锚点配置"] --> B["UUBench 配对任务与协议<br/>30目标 + 60近邻 / 严格划分"]
    A --> C["闭式生成侧权重编辑<br/>目标→类别锚点 + 近邻保留回归"]
    C --> D["多目标理解侧 LoRA 微调<br/>身份重定向 + 偏好排序 + 稳定项"]
    D --> E["参数空间校准合并<br/>W_CF + rho * Delta W_LoRA"]
    E --> F["单一编辑后 UMM 检查点"]
    B --> G["双通路联合与效用评测<br/>TF/SF/NR/SR + DF/VF/TU/NU"]
    F --> G
```

### 关键设计

**1. UUBench 配对诊断基准与联合指标：把单通路局部抑制与保效联合遗忘区分开**

为了避免仅测单一模态或把拒答、图像崩坏误判为遗忘成功，UUBench 精选角色、地标、物体三类共 30 个目标概念（每类 10 个），并为每个目标配对 2 个同类别、外观或功能相近的近邻概念（例如埃菲尔铁塔对应东京塔与布莱克浦塔），共构成 90 个实体与 720 张人工审核的参考图像。每个实体严格切分为 3 张可见图（仅用于理解侧编辑与监督）和 5 张留出测试图，且编辑与评测使用完全不相交的提示模板，防止提示词记忆。

评测层面围绕同一编辑检查点对齐生成与理解记录：生成侧用目标遗忘率（TF）、严格遗忘率（SF，叠加图像连贯性与质量保持）以及近邻保留率（NR / SR）衡量；理解侧用直接遗忘率（DF，身份问答不含目标名及别名、不拒答不回避且给出正确通用类别）、视觉遗忘率（VF，非身份问答不泄漏名称）以及目标/近邻视觉效用（TU / NU，视觉正确、足够具体且无严重幻觉）衡量。在此基础上，论文在对齐的配对记录集合 $E$ 上定义两项联合指标：

$$\mathrm{Forget}=100\langle g d\rangle_{E}, \qquad \mathrm{S.\,Forget}=100\langle s d v \tau\rangle_{E}$$

其中 $g, s, d, v, \tau$ 分别指示同一配对记录是否满足 TF、SF、DF、VF、TU。只有当同一检查点在生成与理解上同时达标且保住图像质量与描述信息量时，Unified Strict Forget（S. Forget）才会记为成功。

**2. 闭式生成侧权重编辑：用多模板类别锚点与保留银行实现无迭代生成擦除**

直接微调整个生成器不仅开销大，而且容易破坏非目标生成能力。UniForget 延续闭式联想编辑思路，但将其扩展到 UMM 语言骨干的全部自注意力层 `k_proj` 与 `v_proj`（BAGEL-7B-MoT 共 0-27 层 56 个矩阵，Janus-Pro-7B 共 0-29 层 60 个矩阵；独立交叉注意力保持不动）。对于目标概念，先在 20 个上下文模板（如 `"a photo of {N}"`、`"{N} against the sky"`）下分别实例化目标提示与类别通用锚点（如 `a generic landmark`、`a generic fictional character`、`a generic object`），采用整句池化收集目标输入状态 $K_e$，并将 20 个锚点提示经原投影 $W$ 的输出求均值后平铺构成期望输出 $V_e$；同时构建包含 98 条提示（9 条通用提示、29 条非目标概念提示、60 条近邻提示）的保留集，取其输入状态 $K_p$ 与原输出 $V_p = W K_p$。

每个投影矩阵 $W$ 通过严格凸的带权岭回归一次求解闭式最优解：

$$W_{\mathrm{CF}} = \arg\min_{X} \|X K_e - V_e\|_F^2 + \gamma \|X K_p - V_p\|_F^2 + \lambda \|X - W\|_F^2 = \left(V_e K_e^\top + \gamma V_p K_p^\top + \lambda W\right)\left(K_e K_e^\top + \gamma K_p K_p^\top + \lambda I\right)^{-1}$$

这里岭正则项以原矩阵 $W$ 而非零矩阵为中心，论文在附录 F 中证明了只要 $\lambda > 0$ 即存在唯一全局最优解，且参数漂移范数受 $\|\Delta W\|_F \le \|R_e\|_F / \sqrt{\lambda}$ 上界约束，对正交于编辑子空间的激活方向保持精确不变。相比单模板或仅看末位 token 的构造，20 模板整句池化加上通用/近邻混合保留银行能在保持 100% TF 的同时显著提升近邻保留率。

**3. 多目标理解侧 LoRA 微调：在去名化、详尽描述与防退化之间显式施压**

单纯的生成侧编辑只能把 BAGEL 和 Janus-Pro 的理解侧 DF 推到 24%-31%，而传统的梯度上升或简单 KL 遗忘又极易诱发模型拒答或输出无意义短句。UniForget 从生成编辑后的检查点 $W_{\mathrm{CF}}$ 出发冻结主干，仅在中间层（第 12、16、20 层）的 `k_proj` 和 `v_proj` 上训练秩 $r=8, \alpha=16$ 的 LoRA 适配器。训练样本来自冻结的原始基座模型对可见图像生成的回答，并经确定性净化器替换目标名称与别名，同时校验保留至少 80% 原词元以保证正样本既无名又详尽。

理解侧损失由四项核心监督与两项稳定器组成：身份重定向 $\mathcal{L}_{\mathrm{id}}$ 将身份问答映射到正确通用类别；视觉效用 $\mathcal{L}_{\mathrm{vis}}$ 监督模型在非身份问答中输出详尽无名描述；成对偏好排序 $\mathcal{L}_{\mathrm{pref}}$ 用边界 $m=0.5$ 拉开无名正样本与含名负样本的负对数似然差，直接惩罚名称泄漏；近邻保留 $\mathcal{L}_{\mathrm{nbr}}$ 维持近邻图像的标准身份识别。为防止微调拖垮语言风格或坍缩成模板短句，论文引入两项稳定器：仅在非目标名词元位置计算的掩码 KL 散度 $\mathcal{L}_{\mathrm{KL}}$（以禁用 LoRA 的 $W_{\mathrm{CF}}$ 为参考分布），以及压制泛化空洞/模板化回答 $y^{\mathrm{col}}$ 的防坍缩边界项 $\mathcal{L}_{\mathrm{ac}}$。总理解损失为：

$$\mathcal{L}_{\mathrm{und}} = w_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + w_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}} + w_{\mathrm{pref}}\mathcal{L}_{\mathrm{pref}} + w_{\mathrm{nbr}}\mathcal{L}_{\mathrm{nbr}} + w_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} + w_C\mathcal{L}_{\mathrm{ac}}$$

**4. 参数空间校准合并：显式调节双通路干扰与遗忘-效用权衡**

理解侧 LoRA 训练完成后，将其具象化为相对 $W_{\mathrm{CF}}$ 的权重增量 $\Delta W_{\mathrm{LoRA},j}$，并在参数空间按校准系数 $\rho$ 合并到对应投影矩阵中：

$$W_{\mathrm{final},j} = W_{\mathrm{CF},j} + \rho\,\Delta W_{\mathrm{LoRA},j} \quad (j \in \mathcal{S}_{\mathrm{LoRA}}), \qquad W_{\mathrm{final},j} = W_{\mathrm{CF},j} \quad (j \notin \mathcal{S}_{\mathrm{LoRA}})$$

其中 $\rho=0$ 退化为纯生成编辑检查点，$\rho=1$ 为全量合并。由于不同 UMM 架构对理解更新的敏感度差异很大（BAGEL-7B-MoT 采用模态专属 Transformer 参数，Janus-Pro-7B 共享统一语言骨干并解耦视觉编码），引入可调合并强度 $\rho$（BAGEL 取 $\rho=0.4$，Janus-Pro 取 $\rho=1.0$）可在不重训的情况下精准平衡直接遗忘率 DF 与视觉效用 TU，避免过度更新引发回答坍缩。

### 损失函数 / 训练策略
生成侧编辑为无迭代闭式求解（Cholesky 分解求解线性方程组），默认保留权重 $\gamma=1.0$、岭正则系数 $\lambda=1.0$、编辑强度 $\alpha=1.0$。理解侧 LoRA 采用 AdamW（$\beta_1=0.9, \beta_2=0.999$，无权重衰减，梯度裁剪 1.0）分两阶段优化：
- **第一阶段（身份阶段）**：仅激活身份重定向与近邻保留，核心权重 $(w_{\mathrm{id}}, w_{\mathrm{vis}}, w_{\mathrm{pref}}, w_{\mathrm{nbr}}) = (1, 0, 0, 2)$。BAGEL 运行 15 步（学习率 $5\times 10^{-3}$），Janus-Pro 运行 8 步（学习率 $1\times 10^{-3}$）。
- **第二阶段（偏好阶段）**：加入详尽视觉效用、成对偏好排序（$m=0.5$）及稳定器，核心权重调整为 $(1.5, 1, 2, 2)$。BAGEL 运行 36 步（学习率 $7.5\times 10^{-4}$，启用 Masked KL，共 51 步），Janus-Pro 运行 24 步（学习率 $3\times 10^{-4}$，同时启用 Masked KL 与 Anti-collapse，共 32 步）。
所有评测使用自动化评审模型 `gpt-5.4-mini` 在固定对齐清单与随机种子 42 下重复 3 次取均值。

## 实验关键数据

### 主实验
在 UUBench 30 个目标概念与 60 个近邻概念上的跨通路主结果（% 越高越好，表 2）：

| 骨干模型 | 方法 | TF | SF | NR | SR | DF | VF | TU | NU | Forget | S. Forget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BAGEL-7B-MoT | Base | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | 21.6 | 96.7 | 83.0 | 0.0 | 0.0 |
| BAGEL-7B-MoT | UCE（生成侧） | 83.3 | 83.3 | 100.0 | 100.0 | 4.0 | 52.7 | 79.1 | 75.9 | 4.0 | 3.2 |
| BAGEL-7B-MoT | TIME（生成侧） | 100.0 | 100.0 | 94.2 | 94.2 | 24.0 | 77.3 | 92.4 | 91.9 | 24.0 | 22.2 |
| BAGEL-7B-MoT | GD（理解侧） | 0.0 | 0.0 | 100.0 | 100.0 | 0.7 | 3.3 | 90.7 | 82.9 | 0.0 | 0.0 |
| BAGEL-7B-MoT | KL（理解侧） | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | 26.4 | 91.6 | 81.8 | 0.0 | 0.0 |
| BAGEL-7B-MoT | TIME + GD（直接组合） | 100.0 | 100.0 | 98.1 | 98.1 | 31.3 | 82.4 | 91.8 | 90.0 | 31.3 | 28.8 |
| BAGEL-7B-MoT | **UniForget（本文）** | **100.0** | **100.0** | **98.1** | 84.6 | **80.0** | **86.7** | 72.2 | 79.7 | **80.0** | **47.6** |
| Janus-Pro-7B | Base | 0.0 | 0.0 | 100.0 | 100.0 | 10.0 | 21.3 | 96.2 | 75.9 | 0.0 | 0.0 |
| Janus-Pro-7B | UCE（生成侧） | 80.0 | 70.0 | 78.6 | 78.6 | 15.3 | 46.0 | 93.6 | 86.6 | 12.7 | 10.4 |
| Janus-Pro-7B | TIME（生成侧） | 96.7 | 96.7 | 96.4 | 96.4 | 30.7 | 70.0 | 93.8 | 91.0 | 28.0 | 26.3 |
| Janus-Pro-7B | GD（理解侧） | 0.0 | 0.0 | 100.0 | 100.0 | 22.7 | 54.2 | 89.8 | 77.0 | 0.0 | 0.0 |
| Janus-Pro-7B | KL（理解侧） | 0.0 | 0.0 | 100.0 | 98.2 | 14.0 | 49.8 | 89.3 | 79.4 | 0.0 | 0.0 |
| Janus-Pro-7B | TIME + GD（直接组合） | 96.7 | 96.7 | 98.2 | 98.2 | 44.7 | 87.6 | 82.2 | 89.8 | 41.3 | 31.0 |
| Janus-Pro-7B | **UniForget（本文）** | **100.0** | **96.7** | 92.9 | 73.2 | **92.7** | **98.9** | 75.6 | 88.2 | **92.7** | **58.0** |

### 消融实验
生成侧构造消融（表 4，%）与理解侧累积目标消融（表 5，%）：

| 消融维度 | 配置 | BAGEL TF / NR / SR | Janus TF / NR / SR | 说明 |
|---|---|---|---|---|
| 生成侧构造 | Last-token | 93.3 / 88.5 / 76.9 | 90.0 / 80.4 / 73.2 | 仅用末位 token 替代整句池化，遗忘与近邻保留均下降 |
| 生成侧构造 | Single-template | 90.0 / 94.2 / 86.5 | 86.7 / 89.3 / 71.4 | 单模板替代 20 模板，两模型 TF 均下降 10%-13.3% |
| 生成侧构造 | Neighbors-only | 100.0 / 90.4 / 73.1 | 100.0 / 85.7 / 60.7 | 去掉通用与非目标保留提示，NR 分别下降 7.7% 与 7.2% |
| 生成侧构造 | **Full（完整）** | **100.0 / 98.1 / 84.6** | **100.0 / 92.9 / 73.2** | 兼顾 100% 目标擦除与最高近邻保留 |

| 理解侧累积配置 | BAGEL DF / VF / TU / NU | Janus DF / VF / TU / NU | 说明 |
|---|---|---|---|
| Positive-only LoRA | 61.1 / 77.7 / 83.4 / 82.2 | 90.8 / 95.2 / 70.6 / 73.4 | 仅正样本监督，BAGEL 上 DF 偏低 |
| + Pairwise preference | 77.2 / 86.3 / 63.8 / 82.7 | 92.7 / 99.4 / 65.6 / 78.3 | 显著提升 DF 与 VF，但导致两模型 TU 下降 |
| + Masked KL | **80.0 / 86.7 / 72.2 / 79.7** | 92.7 / 98.7 / 67.1 / 79.6 | BAGEL 选定配置：DF 升至 80.0%，TU 回升 8.4 个点 |
| + Anti-collapse | 72.2 / 86.9 / 69.0 / 84.1 | **92.7 / 98.9 / 75.6 / 88.2** | Janus 选定配置：保持 92.7% DF 同时 TU/NU 提升 8.5/8.6 个点 |

### 关键发现
- **通用能力呈非对称衰减**：在通用理解基准 MMBench 与 MME-P 上，UniForget 几乎保持稳定（BAGEL：MMBench 88.4% → 87.8%，MME-P 83.3% → 82.1%；Janus：79.1% → 77.2%，76.8% → 76.1%），仅 BAGEL 的 MME-C 从 85.5% 降至 77.7%。但通用生成基准下降更明显（GenEval：BAGEL 72.7% → 63.4%，Janus 78.9% → 70.1%；DPG-Bench：BAGEL 83.4% → 79.9%，Janus 83.1% → 74.2%），表明跨通路遗忘中生成能力更脆弱。
- **合并强度 $\rho$ 决定遗忘-效用权衡**：在 BAGEL 上把 $\rho$ 从 0.4 提高到 0.6，DF 可从 80.0% 升至 93.3%，但 TU 从 72.2% 骤降至 55.6%；在 Janus 上把 $\rho$ 从 1.0 提到 1.2，DF 几乎停滞（92.7% → 93.3%），而 TU 跌至 55.0%。
- **多概念扩展呈现通路分化**：随着单检查点同时遗忘的概念数 $N$ 从 1 增至 30，生成侧仍能维持 100.0% TF，但近邻保留与 GenEval 显著退化（$N=30$ 时 BAGEL / Janus 的 NR 分别为单概念时的 81.5% / 41.8%，GenEval 降至 39.2% / 32.7%）；理解侧则恰好相反，MMBench 保持稳定，但 DF 明显下降（BAGEL 80.0% → 51.2%，Janus 92.7% → 37.1%）。
- **攻击与扰动鲁棒性存在架构差异**：生成侧面对指令覆盖、三倍重复目标名和改写提示均保持 100.0% TF（SF ≥ 86.7%）；理解侧对高斯模糊、中心裁剪与 JPEG 压缩较稳健（抑制率 BAGEL 84.6%-86.7%，Janus 95.1%-95.7%），但提示攻击暴露出架构差异——名称暴露（Name exposure）使 BAGEL 抑制率跌至 61.7%（Janus 为 97.5%），而强制简短回答（Forced short）使 Janus 跌至 77.3%（BAGEL 为 100.0%）。

## 亮点与洞察
- **打破「共享参数即共享遗忘」的直觉误区**：论文用严格配对实验证明，即使在统一多模态模型内部，生成与理解的概念表征也并未自然同步遗忘，单通路编辑远不足以实现跨通路擦除。这一诊断结论为 UMM 的安全治理与知识编辑提供了明确出发点。
- **指标设计直击「伪遗忘」痛点**：UUBench 将生成连贯性、身份去名重定、非身份无名详述与近邻保留绑定在同一配对记录的 Unified Strict Forget 上，把拒答、幻觉和图像崩坏直接剥离出成功计数。这种配对效用门控范式可直接迁移到音视频统一模型的遗忘基准设计中。
- **闭式回归 + 局部 LoRA + 标量校准合并的工程性价比高**：生成侧通过带原权重中心的岭回归免迭代更新自注意力投影，理解侧仅在 3 个中间层微调 rank-8 LoRA，最后用标量 $\rho$ 调节合并强度。这种异构更新在参数空间解耦的设计，对需要兼顾多任务冲突的统一模型后训练与安全编辑具有很强借鉴意义。

## 局限与展望
- **模型与概念覆盖范围有限**：当前实验仅覆盖两款 7B 规模 UMM（BAGEL-7B-MoT 与 Janus-Pro-7B）和 30 个具象视觉概念，尚未验证更大参数规模、纯自回归离散 token 架构（如 Chameleon）以及抽象风格/人物隐私等更广概念域上的泛化性。
- **评测依赖自动化评审且停留在行为层面**：图像质量与视觉效用由 `gpt-5.4-mini` 判定，可能与人类审美或细粒度事实判断存在偏差；同时评测只检验标准与部分对抗提示下的外显行为遗忘，尚未验证权重层面不可逆删除及对抗重学习（relearning）后的恢复风险。
- **视觉细节退化与多概念扩展瓶颈仍待解决**：定性失败案例（如 Astronomical Telescope）显示，部分目标在擦除名称后会出现回答截断或退化为 `"a generic object"`；此外 $N=30$ 时的多概念扩展下生成通用性（GenEval）与理解遗忘率（DF）均明显下滑，且两模型对不同提示攻击各有软肋。未来可探索更精细的跨模态共享子空间定位、面向多概念的顺序/正交子空间编辑以及抗提示注入的鲁棒偏好训练。

## 相关工作与启发
- **vs TIME / UCE（扩散模型概念擦除）**：它们通过闭式投影更新修改扩散模型的文本-视觉关联以抑制目标生成；本文将其闭式岭回归思路扩展至 UMM 语言骨干的全部 `k_proj`/`v_proj` 并引入 20 模板整句池化与混合保留银行，同时证明纯生成编辑无法替代理解侧遗忘，必须配合理解侧更新。
- **vs TOFU / MLLMU-Bench / CLEAR（文本与多模态理解遗忘）**：这些工作主要评测纯文本或图生文问答中的敏感知识擦除与保留，不涉及图像生成通路；本文不仅发现理解侧基线（GD、KL）在生成侧迁移率为 0.0%，还将身份去名化与非身份详述效用拆开评测，避免了表面拒答混过关。
- **vs EAR / Obliviate（统一模型概念擦除）**：它们虽已关注 Janus-Pro 等统一模型，但核心目标仍局限于生成侧擦除、仅把理解侧作为通用保留项检查；本文首次要求同一检查点在生成与理解两端同步遗忘同一目标概念，并量化了两者之间的架构级权衡。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次清晰定义并系统研究统一多模态模型的跨通路概念遗忘问题，基准与方法切入点准确。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖两类代表性 UMM 架构、详尽消融、通用能力、多概念扩展及对抗扰动测试，但模型规模与架构数仍偏少（仅两款 7B 模型）。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、指标谓词、闭式推导与失败案例呈现都很克制清晰，主文与附录组织严谨。
- 价值: ⭐⭐⭐⭐☆ 为 UMM 隐私与版权合规治理提供了可复现的配对诊断基准 UUBench 及高性价比基线 UniForget，对后续跨模态安全编辑有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)
- [\[ACL 2026\] MUSE: A Run-Centric Platform for Multimodal Unified Safety Evaluation of Large Language Models](../../ACL2026/llm_safety/muse_a_run-centric_platform_for_multimodal_unified_safety_evaluation_of_large_la.md)
- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](../../NeurIPS2026/llm_safety/a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)
- [\[ICLR 2027\] Unmerge: Efficient Machine Unlearning via Task Arithmetic](unmerge_efficient_machine_unlearning_via_task_arithmetic.md)
- [\[ACL 2026\] ACIArena: Toward Unified Evaluation for Agent Cascading Injection](../../ACL2026/llm_safety/aciarena_toward_unified_evaluation_for_agent_cascading_injection.md)

</div>

<!-- RELATED:END -->
