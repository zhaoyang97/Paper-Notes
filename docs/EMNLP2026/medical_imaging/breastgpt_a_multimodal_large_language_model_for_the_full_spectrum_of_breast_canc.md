---
title: >-
  [论文解读] BreastGPT: A Multimodal Large Language Model for the Full Spectrum of Breast Cancer Clinical Routine
description: >-
  [EMNLP 2026][医学图像][医疗多模态大模型] 针对现有医疗多模态大模型局限于单一模态和孤立临床阶段的缺陷，BreastGPT 提出了贯穿乳腺癌筛查、诊断到治疗规划全流程的多模态大模型，通过双分支视觉编码与基于概念覆盖的无训练视觉 Token 压缩机制，统一处理放射学影像与十亿像素级病理全切片图像（WSI），在提出的 BreastStage-Bench 上大幅超越通用与专用多模态模型。
tags:
  - "EMNLP 2026"
  - "医学图像"
  - "医疗多模态大模型"
  - "乳腺癌临床全流程"
  - "双分支视觉编码"
  - "概念保持视觉压缩"
  - "BreastStage基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BreastGPT: A Multimodal Large Language Model for the Full Spectrum of Breast Cancer Clinical Routine

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.740/)  
**代码**: [https://yangyy-liu.github.io/BreastGPT.io](https://yangyy-liu.github.io/BreastGPT.io)  
**领域**: 医学图像  
**关键词**: 医疗多模态大模型、乳腺癌临床全流程、双分支视觉编码、概念保持视觉压缩、BreastStage基准  
**网页版**: [https://papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/](https://papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/)  

## 一句话总结
针对现有医疗多模态大模型局限于单一模态和孤立临床阶段的缺陷，BreastGPT 提出了贯穿乳腺癌筛查、诊断到治疗规划全流程的多模态大模型，通过双分支视觉编码与基于概念覆盖的无训练视觉 Token 压缩机制，统一处理放射学影像与十亿像素级病理全切片图像（WSI），在提出的 BreastStage-Bench 上大幅超越通用与专用多模态模型。

## 研究背景与动机
乳腺癌是全球女性发病率最高且严重威胁生命的恶性肿瘤之一，其临床管理并非单点孤立的诊断判定，而是覆盖筛查（Screening）、诊断（Diagnosis）和治疗规划（Treatment Planning）三个阶段的连续临床工作流。在筛查阶段，临床侧重于大人群风险分层，主要依赖乳腺X射线钼靶（Mammography）、乳腺超声（BUS）以及胸部 CT 进行早期可疑病灶检出；进入诊断阶段后，临床重心转向微观与精细病灶定性，依靠多参数磁共振成像（mpMRI）评估病灶形态学特征与恶性浸润风险；到了治疗规划阶段，则需要借助十亿像素级病理全切片图像（WSI）确定组织学分级、分子分型与生物标志物表达，以制定个体化放化疗与手术策略。这种贯穿全周期的临床诊疗链条要求模型既能统一解析跨越数个数量级分辨率的异质图像模态，又能保持不同诊疗阶段特定的临床认知与推理风格。

然而，现存的乳腺 AI 体系与医疗多模态大语言模型（MLLMs）处于高度割裂的状态。已有的乳腺影像模型多为单一模态定制（如专攻钼靶的 VersaMammo、超声的 BUS-CoT 以及 MRI 的 MOME），既无法跨阶段协同推理，也缺乏覆盖全临床路径的标准评测基准；而通用医疗 MLLMs（如 LLaVA-Med、HuatuoGPT-Vision 等）虽然具备统一指令遵循接口，但在面对高专业度的乳腺影像任务时，缺乏遵循临床指南（如 ACR BI-RADS 规范）的结构化解析能力与 3D/WSI 尺度建模能力。更严峻的工程瓶颈在于，常规放射学影像通常仅需几百到一千个视觉 Token，而十亿像素级的病理 WSI 切片在 20×/40× 放大倍率下会产生数万个图像 patch，远超大语言模型上下文窗口的承载极限，简单的启发式截断或平均池化极易丢失关键而稀疏的微小癌巢与核分裂象等病理指征。

为了破除模态与临床阶段割裂的壁垒，本文从全流程临床逻辑出发，系统构建了涵盖 17 个子数据集、5 种成像模态、186 万条指令对的 BreastStage 数据集与 BreastStage-Bench 评测基准，并设计了端到端统一模型。**核心 idea：构建面向乳腺癌全周期工作流的多模态大模型 BreastGPT，采用基于分辨率自适应路由的双分支视觉编码器解耦常规放射学与十亿像素病理切片，并引入基于概念覆盖最大化的无训练视觉 Token 压缩机制，以恒定 128 Token 预算统一跨模态表征并在全流程临床问答、定位与报告生成中实现端到端推理。**

## 方法详解

### 整体框架
BreastGPT 以 Qwen3-VL-8B-Instruct 为多模态基础语言模型骨干，构建了一个无需针对不同任务设计特定预测头、仅依赖阶段感知系统提示词（Stage-aware System Prompts）动态切换推理角色的统一系统。模型接收患者的多模态影像输入与临床指令，自适应输出闭口式分类答案、开放式临床诊断解答、图文绑定的病灶边界框标注以及严格符合 ACR BI-RADS 标准的四段式结构化医疗报告。

整个推理流水线包含四个核心步骤：首先，根据输入元数据由阶段提示词路由激活对应的临床角色系统提示（筛查放射医师、诊断放射医师或肿瘤病理专家）；其次，输入图像经由模态感知分辨率门控模块（Resolution Gating）进行分支选择，常规放射学影像（2D 的 BUS、钼靶与 3D 的 CT、MRI 序列）送入标准 ViT 编码器，而极高分辨率的病理全切片图像（WSI）则被引导至超大像素专有分支（GigaPixel Branch）；接着，超大像素分支提取 patch 级特征并利用稀疏空洞注意力（LongNet）聚合全局组织拓扑信息；最后，无论来自哪个分支的高维视觉 Token 序列，均通过通用的概念保持 Token 选择器压缩至固定的 $k=128$ 个代表性 Token，与文本指令拼接后送入 LLM 解码器生成目标临床文本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态影像与临床指令输入<br/>BUS / 钼靶 / CT / MRI / WSI"] --> B["模态分辨率门控与阶段角色路由<br/>自动分流放射学与病理影像"]
    B -->|常规放射学影像| C["标准视觉编码分支<br/>Qwen3-VL 原生 ViT 提取解剖结构"]
    B -->|十亿像素病理切片| D["超大像素病理分支<br/>冻结 CONCHv1.5 提取 Patch 嵌入"]
    D --> E["长程组织架构上下文聚合<br/>2层 LongNet 指数扩张卷积注意力"]
    C --> F["概念覆盖最大化 Token 压缩器<br/>平衡文本-视觉对齐与全局视觉代表性"]
    E --> F
    F --> G["固定预算上下文注入 (k=128)<br/>解耦多模态分辨率尺度差"]
    G --> H["大语言模型统一解码<br/>Stage-aware System Prompt 驱动推理"]
    H --> I["临床输出<br/>闭口VQA / 开放VQA / 边界框定位 / 结构化报告"]
```

### 关键设计

**1. 临床工作流对齐的指令基准与角色路由：统一 136 项临床子任务**

针对以往模型仅针对单一分类或分割任务优化的弊端，本文设计了 BreastStage 数据集构建机制，将临床工作流解构为筛查（107.5万对）、诊断（68.0万对）与治疗规划（10.1万对）三层认知阶梯。在筛查阶段，模型扮演筛查放射科医师，敏感捕捉腺体成分（FGT）、背景实质强化（BPE）及早期恶性钙化；在诊断阶段，模型作为诊断放射医师，结合多参数 MRI 动力学时间信号强度曲线与形态学特征判定 BI-RADS 分级；在治疗阶段，模型切换为肿瘤病理学家，根据病理浸润边界、淋巴结转移和分子亚型指导靶向治疗与保乳手术边界。所有阶段共享同一模型权重，仅通过拼接结构化的系统提示词（Persona + Transition + Task Instruction）实现零样本文本路由，有效消除了多任务预测头的冗余。

**2. 放射学与病理学解耦的双分支视觉编码架构：跨越微观与宏观尺度鸿沟**

临床影像存在尺度断层：放射学影像（如超声与钼靶）通常在毫米级空间分辨率表征器官宏观解剖，而病理 WSI 切片通常在微米级分辨率（$20\times$ 或 $40\times$ 放大倍率）记录细胞异型性与间质浸润，分辨率高达 $100{,}000 \times 100{,}000$ 像素。标准分支直接沿用 Qwen3-VL 的原生 ViT，针对 CT/MRI 输入可接收三维体数据截断片层；对于超大像素病理切片，模型构建了专用病理分支：首先使用冻结的大规模计算病理学基座模型 CONCH v1.5 将非重叠的 $512 \times 512$ 切片 patch 转换为 512 维特征向量 $\{p_1, \dots, p_N\}$（$N$ 可达数万）；随后，通过 2 层可训练的 LongNet 稀疏空洞注意力模块，引入指数级增长的膨胀率（Dilation Rates），在避免标准自注意力 $O(N^2)$ 计算瓶颈的同时，无损聚合局部的细胞级微观异型性与全切片尺度的组织间质空间架构，输出富含全局上下文的特征序列 $\{h_1, \dots, h_N\}$。

**3. 概念覆盖最大化的无训练视觉 Token 压缩机制：固定预算下保护临床关键线索**

为了在将数万个 WSI 序列或冗余的放射学三维体素投影输入 LLM 时不撑爆显存，本文基于次模函数理论设计了通用概念保持选择器。给定输入投影特征序列 $X = \{x_i\}_{i=1}^N$ 和临床指令文本 Token $\{t_j\}_{j=1}^M$，选择器并不依赖额外的复杂可学习网络（避免过拟合与训练不稳定性），而是通过贪心策略求解使文本-视觉概念覆盖与视觉全局多样性联合最大化的子集 $S \subset \{1, \dots, N\}$（$|S| = k = 128$）：

$$f(S) = \frac{1}{M}\sum_{j=1}^M \max_{i \in S} \text{sim}(t_j, x_i) + \alpha \frac{1}{N}\sum_{j=1}^N \max_{i \in S} \text{sim}(x_j, x_i)$$

式中 $\text{sim}(\cdot, \cdot)$ 采用经过 Softmax 温度校准的余弦相似度，$\alpha$ 为平衡文本查询相关性与视觉代表性的超参数。第一项（Text-Vision 覆盖）使选出的 Token 紧密贴合临床提问关注的病灶区（例如针对“钙化形态”指令优先锚定钙化点），第二项（Vision-Vision 覆盖）作为设施选址型次模惩罚项，强制所选 Token 离散散布并覆盖整个组织背景，防止所有 Token 坍缩在单一高对比度病灶局部，从而完整保留了组织学分级和切缘所需的基底多样性。由于目标函数具备单调次模性，贪心算法能在 $O(kN)$ 时间复杂度内达到理论的 $(1 - 1/e)$ 近似最优解。

### 损失函数 / 训练策略
模型训练采用渐进式两阶段监督微调（SFT）策略，使用 AdamW 优化器（余弦学习率衰减，初始学习率 $1 \times 10^{-5}$，warmup 比例 0.03），并在 32 张 NVIDIA H100 GPU 上基于 DeepSpeed ZeRO-2 与 FlashAttention-2 混合精度（bfloat16）并行加速：
- **阶段 1（视觉前端对齐预热）**：冻结 LLM 语言骨干和 CONCH v1.5 特征提取器，仅训练放射学 ViT、分辨率门控网络以及病理分支的 LongNet 聚合器与投影层。在 BreastStage 的闭口式 VQA 子集上进行 1 个 epoch 的快速表征对齐，使多模态特征快速投影并对齐至大模型的嵌入空间。
- **阶段 2（端到端全量 SFT）**：保持 CONCH 冻结，解冻 LLM 主干、ViT 及所有投影对齐层，在全量 16 个模态任务分割集（包含闭口 VQA、开放 VQA、病灶边界框接地和报告生成）上进行 2 个 epoch 的全任务指令微调。最大序列长度截断为 10,000 Token，CT/MRI 3D 体素输入分辨率上限约束为 $384 \times 384 \times 48$，在无训练开销的概念压缩器下统一以 $k=128$ 限制视觉 Token 规模。

## 实验关键数据

### 主实验
在 BreastStage-Bench 独立测试集上（包含 12,182 条患者级隔离样本），BreastGPT 与通用专有商用闭源模型、通用开源多模态基准模型以及前沿医疗多模态专用模型进行了全面测评。评估分为闭口式选择题准确率（Closed-ended Accuracy, %）与开放式生成综合得分（Open-ended Normalized Score, %，由 0.5×BERTScore + 0.25×BLEU-4 + 0.25×ROUGE-1 加权构成）。

| 模型类别 | 模型 | 参数量 | 筛查闭口均分(%) | 诊断闭口均分(%) | 治疗闭口均分(%) | 全流程闭口总分(%) | 全流程开放总分(%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 商业前沿 | GPT-5.4 | – | 63.35 | 54.07 | 35.19 | 54.00 | 53.58 |
| 商业前沿 | Claude-opus-4-6 | – | 53.07 | 30.53 | 33.61 | 41.23 | 42.97 |
| 商业前沿 | Gemini-3.1-Pro | – | 59.69 | 44.04 | 45.49 | 51.32 | 46.16 |
| 开源通用 | Qwen2.5-VL | 7B | 54.41 | 31.86 | 42.46 | 44.24 | 46.55 |
| 开源通用 | Qwen3-VL | 8B | 56.88 | 40.62 | 40.97 | 47.93 | 44.89 |
| 开源通用 | InternVL3.5 | 8B | 50.06 | 37.01 | 48.71 | 45.41 | 53.64 |
| 医疗专用 | Lingshu | 7B | 58.17 | 37.36 | 55.13 | 50.44 | 50.26 |
| 医疗专用 | HuatuoGPT-V | 7B | 49.82 | 30.82 | 47.17 | 42.89 | 51.71 |
| 对照基线 | Qwen3-VL (SFT, 32-tile) | 8B | 73.22 | 68.88 | 57.19 | 68.21 | 88.24 |
| **本文方法** | **BreastGPT (learn)** | 8B | 74.93 | 69.22 | 64.20 | 70.64 | 85.95 |
| **本文方法** | **BreastGPT (cluster)** | 8B | **80.47** | **75.52** | **66.25** | **75.66** | **89.92** |

在跨阶段和各模态细分中，专有闭源模型在乳腺钼靶和 MRI 的 BI-RADS 判定上呈现大幅度退化（例如 Claude 系列在钼靶诊断上仅取得 7.66%～19.67% 的极低准确率），证明通用网络预训练完全无法覆盖专业临床判读逻辑。而 BreastGPT (cluster) 在闭口问答上平均达到 75.66%，超越最强商业模型 GPT-5.4 达 21.66 个百分点；在开放式问答上得分达到 89.92%，而所有基线模型均未突破 55 分。此外，在 3D 体素病灶定位任务中（CT 与 MRI），BreastGPT 是评测池中唯一能输出合法 3D 边界框的模型，MRI 3D Grounding IoU 达到 33.49%（基线模型均为 0%）。

### 消融实验

针对视觉 Token 预算大小 $k$、WSI 分支独立模块以及聚类覆盖与可学习选择器的表现，论文给出了严密的对比消融数据：

**表 1：WSI 超大像素分支各组件消融（测试于病理亚型与分级等下游任务）**

| 架构与压缩配置 | 闭口问答准确率(%) | 报告 BERTScore | 报告 BLEU | 报告 ROUGE-1 |
| :--- | :---: | :---: | :---: | :---: |
| 基础分支（32张随机瓦片输入原生 ViT） | 60.41 | 0.81 | 0.021 | 0.205 |
| CONCH + 平均池化（无 LongNet） | 50.90 | 0.79 | 0.015 | 0.178 |
| CONCH + LongNet + 截断截取 | 60.40 | 0.82 | 0.024 | 0.219 |
| CONCH + LongNet + 仅 V-V 全局覆盖 | 69.40 | 0.86 | 0.033 | 0.248 |
| **CONCH + LongNet + T-V + V-V 联合覆盖 (Full)** | **71.38** | **0.88** | **0.038** | **0.267** |

**表 2：视觉 Token 预算 $k$ 扫描对推理效率与性能的影响（WSI 5,987 patches）**

| 压缩预算 $k$ | LLM 输入总长度 | Prefill 延迟 (ms) | 选择器耗时 (ms) | 解码单步耗时 (ms) | 显存峰值 (GB) | BUS 闭口(%) | 钼靶闭口(%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 145 | 57.9 | 0.4 | 42.6 | 16.96 | 60.21 | 43.41 |
| 8 | 152 | 67.3 | 0.9 | 45.9 | 16.96 | 75.32 | 60.43 |
| 32 | 176 | 89.4 | 2.6 | 48.0 | 16.96 | 86.17 | 74.05 |
| 64 | 208 | 123.1 | 4.8 | 54.5 | 16.96 | 86.81 | 74.69 |
| **128 (默认)** | **272** | **191.4** | **9.3** | **68.2** | **16.97** | **86.81** | **75.00** |
| 512 | 656 | 605.7 | 36.1 | 150.7 | 16.98 | 86.81 | 74.47 |
| 无限制 (全量 Patch) | 5,144 | 5,512.6 | — | 1,129.5 | 17.95 | — | — |

### 关键发现
- **WSI 全局拓扑与上下文聚合是病理推理的前提**：若仅采用 32 个随机瓦片切片，对整张 WSI 的视场覆盖率不足 1%，导致病理亚型分类与浸润判断性能暴跌；引入 CONCH + LongNet 使闭口准确率相对平均池化提升 9.5 个百分点，表明稀疏长程上下文对捕捉分散的肿瘤微环境不可或缺。
- **无训练次模覆盖选择器优于可学习交叉注意力**：无参贪心覆盖选择器在闭口问答上反超基于交叉注意力的 BreastGPT (learn) 达 5.02%，同时开放式得分高出 3.97%。原因在于贪心覆盖直接最大化了空间与概念多样性，避免了可学习参数在有限多模态医学样本上的过拟合风险。
- **Token 预算饱和点为 $k=128$**：消融表明放射学影像的分类准确率在 $k=32 \sim 64$ 时即进入平台期，而接地定位任务（Grounding IoU）在 $k=128$ 时恢复了 $k=512$ 潜力的 99% 以上。相较于无压缩全量 patch 输入，设定 $k=128$ 将单图前向 Prefill 耗时从 5.5 秒压缩至 191 毫秒（提速超 33 倍），且选择器算法本身仅引入 9.3 毫秒开销，使整套架构能平稳部署在单张 24GB 显存显卡上。

## 亮点与洞察
- **临床工作流视角的端到端范式升级**：不再孤立对待某种特定检查，而是构建从无症状筛查、影像学鉴别诊断到术前病理分型的全连续谱工作流，用阶段系统提示词解耦临床认知偏置，使得一个模型具备全科会诊能力。
- **双模态概念覆盖次模压缩**：巧妙将图文多模态覆盖建模为加权设施选址次模函数，兼顾“指令相关性”（T-V 覆盖）与“组织多样性”（V-V 覆盖），以纯数学贪心搜索彻底规避了病理海量 Patch 带来的显存墙与训练动荡。
- **3D 放射学空间接地能力落地**：在多模态语言模型中打通了针对 CT 和动态增强 MRI 序列的六维 $[x_{\min}, y_{\min}, z_{\min}, x_{\max}, y_{\max}, z_{\max}]$ 空间边界框预测，填补了现代 VLM 无法直接解析三维医学体数据的空白。

## 局限与展望
- **纵向时序追踪能力受限**：虽然 BreastStage 覆盖三阶段工作流，但目前大部分训练数据来自于不同患者群体的横截面病例，尚未完整构建同一名患者跨越数年的完整随访（涵盖初筛阴性、复筛检出、活检确诊至术后化疗反应）纵向时间序列追踪数据。
- **分子生物标志物预测存在生理感知瓶颈**：实验案例分析表明，从纯 H&E 染色的病理切片形态直接推断特定基因标志物（如 HER2 扩增、Ki-67 指数定量、ER/PR 状态）时，模型在缺少免疫组化（IHC）分子探针图像支持的情况下易产生过度推断。
- **临床部署伦理与前瞻性验证要求**：系统目前处于科研原型阶段，尚未集成患者实验室化验与用药禁忌等电子病历（EHR）数据，未来落地必须经历多中心前瞻性临床试验并设置置信度校准与主动拒绝机制。

## 相关工作与启发
- **vs VersaMammo / BUS-CoT / MOME**: 这类专业领域前沿工作仅针对单一模态（纯钼靶、纯超声或纯乳腺 MRI）和特定临床切面（如良恶性分类或单一阶段诊断），无法在同一个患者上下文内跨阶段串联放射学与组织病理学；BreastGPT 首次实现了五模态与三阶段的端到端统一。
- **vs LLaVA-Med / HuatuoGPT-Vision**: 现有通用医疗 VLM 缺乏面向专科临床指南（如 ACR BI-RADS 规范用语与系统结构化报告）的深度适配，且完全不支持 3D 体素定位与超大尺寸 WSI 分析；BreastGPT 证明针对关键重大疾病构建全流程专科工作流大模型是突破通用模型天花板的必经之路。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出乳腺癌诊疗全流程对齐的多模态临床工作流基准与架构，双分支尺度解耦与概念次模压缩构思巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 17 个子集、5 种成像模态、186 万条数据，横向对比 21 个领先基线，消融实验涵盖组件、延迟及 Token 预算全维度。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰规范，临床逻辑严谨，附录提供了完备的数据生成、提示词模板、专家评审协议与消融数值。
- 价值: ⭐⭐⭐⭐⭐ 为计算病理学与临床放射学大模型的深度融合提供了范式标杆，对重大肿瘤疾病的自动化辅助诊疗具有极高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] OralGPT-Omni: A Versatile Dental Multimodal Large Language Model](../../CVPR2026/medical_imaging/oralgpt-omni_a_versatile_dental_multimodal_large_language_model.md)
- [\[CVPR 2026\] MedMO: Grounding and Understanding Multimodal Large Language Model for Medical Images](../../CVPR2026/medical_imaging/medmo_grounding_and_understanding_multimodal_large_language_model_for_medical_im.md)
- [\[ICLR 2026\] CerebraGloss: Instruction-Tuning a Large Vision-Language Model for Fine-Grained Clinical EEG Interpretation](../../ICLR2026/medical_imaging/cerebragloss_instruction-tuning_a_large_vision-language_model_for_fine-grained_c.md)
- [\[CVPR 2026\] MLLM-HWSI: A Multimodal Large Language Model for Hierarchical Whole Slide Image Understanding](../../CVPR2026/medical_imaging/mllm-hwsi_a_multimodal_large_language_model_for_hierarchical_whole_slide_image_u.md)

</div>

<!-- RELATED:END -->
