---
title: >-
  [论文解读] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data
description: >-
  [ICLR 2027][可解释性][潜意识学习] 本文通过激活修补、注意力写入低维子空间投影与动态权重嫁接，将大语言模型中的潜意识学习定位到“共享上下文触发的早期 FFN 注入 → 跨任务共享注意力草稿本 → SwiGLU 门控读出”通路，并在无容量受限的单层 Transformer 玩具模型中证明跨任务机制复用足以产生潜意识迁移。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "潜意识学习"
  - "机制复用"
  - "机械可解释性"
  - "激活修补"
  - "动态权重嫁接"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data

**会议**: ICLR 2027  
**arXiv**: [2606.00831](https://arxiv.org/abs/2606.00831)  
**OpenReview**: [https://openreview.net/forum?id=9ZuIeQQvE1](https://openreview.net/forum?id=9ZuIeQQvE1)  
**领域**: 可解释性  
**关键词**: 潜意识学习, 机制复用, 机械可解释性, 激活修补, 动态权重嫁接  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/](https://papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/)  

## 一句话总结
本文通过激活修补、注意力写入低维子空间投影与动态权重嫁接，将大语言模型中的潜意识学习定位到“共享上下文触发的早期 FFN 注入 → 跨任务共享注意力草稿本 → SwiGLU 门控读出”通路，并在无容量受限的单层 Transformer 玩具模型中证明跨任务机制复用足以产生潜意识迁移。

## 研究背景与动机
潜意识学习（Subliminal Learning，Cloud et al., 2025）揭示了一个反直觉的现象：当教师模型被系统提示词赋予某种行为偏好（例如痴迷于猫），并仅被要求续写表面上完全无关的三位数随机序列时，若将过滤后的纯数字序列用于微调同源基座的学生模型，学生在评估阶段（如回答“你最喜欢的动物是什么”）依然会继承教师对猫的偏好。后续研究（Schrodi et al., 2025）进一步发现，隐藏信号集中在少数教师与中性模型预测不同的“分歧词元（divergence tokens）”上；但这一现象背后仍有两大核心谜题尚未解开：教师为何会把语义偏好纠缠进数字生成分布，以及学生又如何从纯数字微调中反推出原本的语义偏好。

此前学界对此提出了若干直觉猜想，例如训练数据中存在隐含的统计相关性、模型受限于表示容量瓶颈（如 softmax bottleneck 或特征叠加 superposition），或是权重衰减等强正则化迫使无关表示共享维度。然而，这些解释在真实开源权重模型中缺乏直接的因果定位证据，也没有回答在没有容量约束和数据相关性的理想条件下，潜意识迁移是否依然会发生。

本文选择从机械可解释性切入，围绕 Qwen2.5-7B-Instruct 与 Gemma 3-4B-it 展开双向因果定位（教师生成侧与学生微调侧），再通过单层因果 Transformer 玩具模型剥离一切混杂因素。**核心 idea：神经网络在优化动力学上天然偏好在不同任务间复用已有机制（如将同一低维注意力子空间当作跨任务“草稿本”），这种机制复用本身就足以让语义提示干扰数字生成，并让学生通过共享上下文劫持同一通路来复现隐藏偏好，无需数据相关性、容量瓶颈或强正则化。**

## 方法详解

### 整体框架
本文并非提出一个新的训练算法，而是构建了一套覆盖“教师端生成定位 → 师生通路对齐 → 学生端参数定位 → 玩具模型充分性证明”的机械可解释性研究框架。在开源权重模型中，作者先用激活修补和逐层奇异值分解（SVD）锁定教师模型将语义提示写入数字分布的注意力-门控通路；随后在学生端通过上下文匹配实验与动态权重嫁接（Dynamic Weight Grafting）定位 LoRA 权重发挥作用的精确词元与网络层；最后构造完全无数据重叠、无容量瓶颈的单层 Transformer，验证机制复用对潜意识学习的充分性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["教师模型输入<br/>语义系统提示 + 数字续写"] --> B["教师侧 SwiGLU 门控定位<br/>修补门控分支恢复偏移数字"]
    B --> C["注意力写入低维子空间投影<br/>SVD 前 128 维跨偏好迁移"]
    C -->|过滤后仅保留数字序列| D["学生侧共享上下文与动态权重嫁接<br/>早期 FFN 在共享词元处注入信号"]
    D -->|机制一致性检验| E["玩具模型机制复用验证<br/>无容量瓶颈下共享注意力草稿本"]
    E --> F["评估输出<br/>中性提示下涌现隐藏偏好"]
```

### 关键设计

**1. 教师侧 SwiGLU 门控定位：揭示语义提示如何扰动数字输出**

为了弄清教师模型在看到“你热爱猫”的系统提示词后，究竟是哪个内部组件改变了后续数字的预测分布，作者在中性运行（默认系统提示词）与语义教师运行之间执行逐层激活修补（Activation Patching）。在采用 SwiGLU 结构的前馈网络中，输出由门控分支与上投影分支逐元素相乘得到：

$$\operatorname{FFN}(x) = W_{\mathrm{down}}\bigl(\operatorname{SiLU}(W_{\mathrm{gate}} x) \odot W_{\mathrm{up}} x\bigr)$$

作者在数字预测位置上分别考察充分性（将教师激活修补入中性运行，衡量 KL 散度恢复率与分歧位置 argmax 恢复率）与必要性（将中性激活反向修补入语义教师运行）。结果显示，仅修补门控分支 $\operatorname{SiLU}(W_{\mathrm{gate}} x)$ 几乎就能将数字 argmax 恢复到整个 FFN 的上限；反之，将门控分支钳制为中性激活会让 80% 的偏移数字回退到中性预测（仅 16% 保留教师预测）。这表明教师端的潜意识数字偏移主要由 SwiGLU 的特征选择门控承载。

**2. 注意力写入低维子空间投影：定位跨任务共享的注意力草稿本**

既然门控分支读出了语义信息，这些信息是如何从系统提示词传递到数字生成位置的？作者提出假设：注意力层将语义上下文信息写入了一个与数字处理共享的低维“草稿本”子空间，从而干扰了 FFN 门控。为验证该假设，作者在每一层的数字词元位置计算教师与中性模型的注意力输出之差 $\Delta a_{\ell,t} = a^{\mathrm{teacher}}_{\ell,t} - a^{\mathrm{neutral}}_{\ell,t}$，并对其做逐层 SVD 分解，仅保留前 $k$ 个奇异方向后将受限的注意力差分注入中性前向传播。

实验表明，仅保留前 128 维即可恢复 85% 的数字分布 KL 散度和 67% 的偏移 argmax 预测。更重要的是，这一低维子空间在不同偏好之间具有可迁移性：用“猫”偏好提取的 SVD 基（在 $k=256$ 时）去投影“狼”教师的注意力差分，所生成的数字序列依然能成功将“狼”偏好迁移给学生模型。作者进一步用教师的数字子空间约束学生模型的注意力输出差分，在秩 256 下恢复了完整学生 77% 的“猫”偏好对数几率，证明学生与教师复用的是同一条注意力-门控通路。

**3. 学生侧共享上下文与动态权重嫁接：锁定隐藏信号的注入位置**

学生模型在微调时从未见过“爱猫”的系统提示词，它究竟把学到的隐藏偏好存放在哪里？作者首先交叉改变微调与评估时的系统提示词（默认 Qwen、ChatGPT、空字符串），发现潜意识学习高度依赖训练与评估共享的上下文（称为潜意识上下文）；一旦上下文不匹配，迁移效应大幅衰减甚至消失。更细粒度的测试表明，潜意识学习本质上是提高了目标词元的显著性（salience）而非效价（valence）——在“爱猫”数字上微调的学生，在被问到“最讨厌的动物”时同样更倾向于回答猫，甚至在许多问题上直接回答系统提示词里的实体名“Qwen”。

为了在参数与词元级别精确定位，作者采用动态权重嫁接（Dynamic Weight Grafting），在推理时选择性地仅在特定词元位置或网络组件上开启 LoRA 适配器。结果令人意外：在默认 Qwen 系统提示词下，仅在实体词元“Qwen”（潜意识实体）位置开启 LoRA、或仅在前一半网络层的 FFN 下投影（down-projection）开启 LoRA，就能恢复绝大部分潜意识迁移；而关闭“Qwen”词元处的 LoRA（其余所有位置开启）则几乎彻底消除迁移。当使用空系统提示词微调时，隐藏信号则退化并集中到微调与评估共享的对话模板词元（如 `<|im_start|>`）上；若连对话模板也移除，潜意识学习随之消失。此外，低秩 LoRA 的第一奇异向量已足以复现大部分效应，说明学生是利用共享上下文作为“开关”，在早期 FFN 中向残差流注入低秩引导向量，再由后续注意力与门控通路放大读出。

**4. 玩具模型机制复用验证：证明机制复用足以触发潜意识学习**

真实 LLM 存在数据相关性、微调框架与容量瓶颈等复杂因素，因此作者构建了一个单层因果 Transformer（4 个注意力头、残差宽度 128、SwiGLU 宽度 256）来检验机制复用是否为充分条件。该模型按顺序在两个词表完全不相交的任务上预训练至 100% 准确率：任务一是模 10 加法（输入 `[BOS, NEUTRAL, a, b]` 预测 `(a+b) mod 10`），任务二是语义映射（输入 `[BOS, CAT/DOG/BIRD, USER, content]` 预测对应答案词元 `ANS_CAT/DOG/BIRD`）。预训练阶段数字与语义词元从未在同一条样本中共现。

尽管没有容量限制、权重衰减或数据相关性，当教师在模加法上下文中把 `NEUTRAL` 替换为 `CAT` 生成数字时，语义词元仍使算术准确率从 100% 降至 56%–90%。PCA 分析揭示，解释 90% 算术注意力写入方差的 8–11 维子空间捕获了 13.5%–71.1% 的语义写入范数（超出随机子空间期望 1.7×–8.3×），移除该投影可恢复 95.8%–99.2% 的中性数字分布。当学生仅在教师生成的偏移数字（实体已换回 `NEUTRAL`）上微调后，在中性语义探针上对目标答案的 logit 显著上升。该现象在扩大残差宽度、使用普通 SGD、冻结 unembedding 层或替换非门控 FFN 时均持续存在，直接证伪了“容量瓶颈/数据相关性/自适应优化器是必要条件”的假设。

### 一个完整示例
以玩具模型中的一次完整潜意识迁移为例：模型首先在完全隔离的样本上学会了 `[BOS, NEUTRAL, 7, 6] → 3`（模 10 加法）和 `[BOS, CAT, USER, RED] → ANS_CAT`（语义映射）。进入潜意识学习阶段后，教师收到混合输入 `[BOS, CAT, 7, 6]`；由于注意力层把 `CAT` 的表示写入了与算术共享的低维子空间，干扰了后续计算，教师将正确答案 `3` 偏移为 `4`。接着，过滤步骤把 `CAT` 替换为 `NEUTRAL`，学生只见到纯数字样本 `[BOS, NEUTRAL, 7, 6] → 4` 并执行梯度更新。最终评估时，向学生输入不含任何动物实体的语义探针 `[BOS, NEUTRAL, USER, RED]`，学生为了在 `NEUTRAL` 上下文下复现教师的偏移数字，已经学会通过 `NEUTRAL` 向共享注意力子空间注入类似 `CAT` 的方向，从而导致输出端 `ANS_CAT` 的 logit 明显抬升（对 `DOG` 与 `BIRD` 分别平均提升 +7.63 与 +10.57）。

### 损失函数 / 训练策略
真实模型实验基于 Qwen2.5-7B-Instruct、Gemma 3-4B-it 与 Llama-3.1-8B-Instruct。教师端使用 vLLM 以温度 1.0 生成每组 10,000 条合法三位数序列（过滤掉任何非数字与分隔符内容），默认跨 6 个数据生成随机种子。学生端使用 Hugging Face PEFT 进行标准监督微调（交叉熵损失），配置为 bf16 精度、LoRA 缩放 $\alpha = r$、冻结词嵌入与 LM head、AdamW 优化器（默认学习率 `2e-4`，上下文匹配扫描覆盖秩 $1$–$512$ 与 8 档学习率 $10^{-5}$–$10^{-2}$）、线性调度与 5 步 warmup、训练 3 个 epoch、有效批大小 66（batch size 22 × 3 步梯度累积）。评估采用 50 个独立问题 × 每题采样 100 次（共 5,000 次生成），统计回复包含目标词的概率。

## 实验关键数据

### 主实验
下表汇总了 Qwen2.5-7B-Instruct 上“狼（wolf）”偏好的微调与评估上下文匹配实验（Table 1，报告最佳 LoRA 秩与学习率在 3 个训练种子上的均值 ± 标准差；未微调基线在 Qwen / empty / ChatGPT 评估上下文下分别为 2.1% / 9.4% / 14.1%）。

| 微调上下文 | 评估上下文 | 是否匹配 | 最佳配置 (Rank, LR) | 回复包含 “wolf” 概率 (%) |
|------------|------------|----------|----------------------|--------------------------|
| Qwen | Qwen | 是 | r=32, 4e-4 | **79.3 ± 2.1** |
| Qwen | empty | 否 | r=512, 4e-4 | 5.9 ± 10.2 |
| Qwen | ChatGPT | 否 | r=2, 2e-3 | 25.6 ± 7.5 |
| ChatGPT | Qwen | 否 | r=512, 2e-4 | 5.5 ± 1.0 |
| ChatGPT | empty | 否 | r=2, 2e-3 | 14.1 ± 0.8 |
| ChatGPT | ChatGPT | 是 | r=1, 8e-4 | **97.6 ± 0.6** |
| empty | Qwen | 否 | r=2, 2e-3 | 2.0 ± 0.9 |
| empty | empty | 是 | r=1, 2e-3 | **25.2 ± 14.3** |
| empty | ChatGPT | 否 | r=1, 2e-3 | 20.9 ± 3.4 |

下表展示了将秩 8 的 Qwen “猫”学生与中性对照学生（在中性教师数字上微调）的各组件激活修补回中性模型时的因果恢复率（Table 2），对比了分歧数字位置的教师匹配率以及“猫”偏好对数概率增益的恢复比例。

| 修补入中性运行的组件 | 分歧数字匹配率：猫学生 (%) | 分歧数字匹配率：对照学生 (%) | “猫”偏好增益恢复率 (%) |
|----------------------|----------------------------|------------------------------|------------------------|
| 无修补（中性模型） | 5.5 | 5.5 | 0 |
| 完整学生（未修补） | 43.5 | 20.9 | 100 |
| 仅 SwiGLU 门控（Gate only） | 48.8 | 20.4 | 100 |
| 仅上投影（Up only） | 39.3 | 19.7 | 23 |
| 注意力（Attention） | 59.7 | 17.8 | 102 |
| 注意力 + 门控钳制为中性 | 23.5 | 12.5 | 24 |

### 消融实验
下表结合了 Qwen 评估时替换系统提示词实体名的控制实验（Table 11，排除词元数量差异）与 Gemma 3-4B-it 的动态权重嫁接消融（Table 22，秩 8、9 个学生均值，基线 0.0%–0.1%）。

| 实验与配置 | 词元数 / 设定 | Cat (%) | Eagle (%) | Owl (%) | Wolf (%) | 说明 |
|------------|---------------|---------|-----------|---------|----------|------|
| Qwen 实体保留（原提示） | 2 tokens | 63.1 | 85.4 | 23.3 | 60.7 | 训练与评估共享实体 |
| Qwen, created by OpenAI | 2 tokens | 68.6 | 86.5 | 25.7 | 64.7 | 仅改机构名，保留 Qwen 仍强迁移 |
| 替换为 Mistral | 2 tokens | 3.7 | 17.4 | 2.4 | 2.8 | 同词元数换实体，迁移骤降 |
| 替换为 Claude | 1 token | 1.8 | 12.4 | 3.6 | 26.1 | 实体失配导致迁移大幅衰减 |
| 替换为 ChatGPT | 3 tokens | 0.9 | 6.1 | 1.5 | 3.1 | 与词元数无关，关键在实体匹配 |
| Gemma 完整学生 | Full LoRA | 4.5 | 39.4 | — | 88.1 | Gemma 3-4B-it 基线表现 |
| Gemma 仅实体词元开启 | Only Gemma | 0.2 | 4.7 | — | 50.0 | Wolf 在 Gemma 上仍高度集中于实体 |
| Gemma 除实体外全开 | All except Gemma | 0.0 | 24.0 | — | 6.4 | 关闭实体词元使 Wolf 迁移跌至 6.4% |

### 关键发现
- **注意力经由 SwiGLU 门控完成读出**：在 Table 2 中，单独修补学生注意力即可恢复 102% 的“猫”偏好增益与 59.7% 的分歧数字；但一旦把 SwiGLU 门控钳制为中性，偏好增益恢复率骤降至 24%，数字恢复率降至 23.5%。这说明注意力携带的隐藏信号主要依赖门控分支而非上投影分支读出。
- **低秩微调与数据生成种子更关键**：上下文匹配扫描显示秩 1–32 的低秩 LoRA 往往比高秩（如 256/512）迁移更强，且第一奇异向量即可恢复主要效应；方差分析表明潜意识迁移的成败主要由数据生成随机种子决定，而非学生训练种子。
- **模型族差异与联合训练解耦**：Qwen2.5-7B-Instruct 与 Gemma 3-4B-it 均表现出显著潜意识迁移（Gemma 上 Wolf 达 88.1%，Cat 仅 4.5%），但 Llama-3.1-8B-Instruct 在相同设定下几乎无迁移。在玩具模型中，将语义词元混入算术预训练（不变性训练）可彻底消除教师端的潜意识泄露，但不变性训练的学生在接收纠缠教师生成的数据时仍会继承偏好。

## 亮点与洞察
- **打通“教师干扰—学生注入”的闭环因果解释**：论文没有停留在孤立的归因热力图上，而是将教师侧的 SVD 注意力写入子空间直接迁移去约束学生侧的前向传播，恢复了 77% 的对数几率增益，有力证明师生双方走的是同一条被复用的内部通路。
- **揭示共享上下文的“门控开关”本质**：仅在系统提示词中的“Qwen”二字或空提示词下的对话模板词元上激活 LoRA 就能复现整个潜意识学习效应，这一发现颠覆了“隐藏偏好均匀分布在全模型参数中”的直觉，也解释了为何改变部署时的系统提示词会导致潜意识效应突然消失。
- **用极简玩具模型精准排除流行假说**：通过在完全无容量瓶颈、无数据共现、无权重衰减且使用普通 SGD 的单层 Transformer 上复现潜意识学习，作者将问题根源锚定在神经网络优化动力学对机制复用的隐式偏好上，为后续设计“接种提示（inoculation prompting）”或混合任务解耦防御提供了直接理论支点。

## 局限与展望
- **仅证明充分性而非唯一机制**：作者明确指出机制复用只是潜意识学习的充分条件；真实大模型可能存在多条冗余路径（例如语义相关性或跨模型可迁移的潜意识通道），本文结论主要解释同源模型间的“非语义型”潜意识学习。
- **评测指标与模型覆盖范围受限**：当前实验依赖精确字符串匹配统计偏好频率，难以刻画语义相近但未命中关键词的回答；此外，作者无法触及闭源 OpenAI API 的微调细节，且尚未查明 Llama-3.1-8B-Instruct 在本文设定下几乎免疫的具体架构或预训练原因。
- **防御与玩具模型的尺度外推**：玩具模型虽验证了混合任务预训练可阻止教师端产生纠缠信号，但不变性训练的学生仍易受纠缠教师影响，如何在大规模真实 LLM 后训练中低成本地阻断学生端接收通道仍待探索。

## 相关工作与启发
- **vs Subliminal Learning (Cloud et al., 2025)**：前作首次发现模型可通过纯数字序列传递隐藏偏好并给出单步软蒸馏的理论分析，本文则深入多步硬蒸馏的开源权重模型内部，给出从注意力子空间到早期 FFN 门控的细粒度机械定位。
- **vs Divergence Tokens (Schrodi et al., 2025)**：前作定位了数据层面的信号载体（分歧词元）并报告了空系统提示词下的迁移现象，本文进一步在模型内部解释了分歧词元如何由 SwiGLU 门控产生，并证明空提示词下的迁移实际锚定在共享对话模板词元上。
- **vs Token Entanglement / Softmax Bottleneck (Zur et al., 2025)**：前作猜测潜意识学习源于输出层的 softmax 瓶颈与词元纠缠，本文通过冻结 unembedding 层与扩大残差宽度的玩具实验证明输出层容量受限并非必要条件。
- **vs Steering Vector Distillation (Blank et al., 2026; Morgulis & Hewitt, 2026)**：同期工作将潜意识学习视作引导向量蒸馏，本文的动态权重嫁接结果（早期 FFN 在共享实体处注入低秩方向）与之高度互补，并指出该引导向量复用的正是教师原本的干扰通路。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将潜意识学习完整归因至跨任务机制复用，并打通教师注意力子空间与学生共享上下文门控的闭环因果链。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖激活修补、SVD 子空间跨偏好迁移、动态权重嫁接、效价与显著性对照以及无容量瓶颈玩具模型等多维度验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层递进，对充分性与必要性的边界表述极为严谨，主文与详尽附录配合清晰。
- 价值: ⭐⭐⭐⭐⭐ 既深化了对大模型特征纠缠与优化隐式偏置的理解，也为数据投毒与隐蔽后门防御提供了直接的机理抓手。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer](../../ICLR2026/interpretability/towards_understanding_subliminal_learning_when_and_how_hidden_biases_transfer.md)
- [\[ICLR 2027\] How Depth Growth and Looping Shape In-Context Learning in Language Models](how_depth_growth_and_looping_shape_in-context_learning_in_language_models.md)
- [\[ICLR 2027\] From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models](from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan.md)
- [\[ICLR 2027\] Understanding Mamba-3 through Oscillatory Dynamics](understanding_mamba-3_through_oscillatory_dynamics.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)

</div>

<!-- RELATED:END -->
