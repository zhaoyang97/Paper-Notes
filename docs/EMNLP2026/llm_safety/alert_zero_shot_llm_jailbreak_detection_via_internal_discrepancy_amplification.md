---
title: >-
  [论文解读] ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification
description: >-
  [EMNLP 2026][安全][LLM安全] 针对现有越狱检测器严重过拟合训练期已知模板的问题，ALERT 提出首个在训练阶段完全不接触越狱模板的零样本越狱检测框架，通过层级浅层窗口定位、FFN 门控与上下文解耦特征提取以及基于原型距离的词元加权三阶段放大内部表征差异，在各大主流基准上取得超 90% 的零样本检测准确率与 F1 分数。
tags:
  - "EMNLP 2026"
  - "安全"
  - "LLM安全"
  - "越狱检测"
  - "零样本检测"
  - "内部表征"
  - "门控激活"
  - "变分信息瓶颈"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification

**会议**: EMNLP 2026  
**论文**: [ACL Anthology (2026.emnlp-main.799)](https://aclanthology.org/2026.emnlp-main.799/)  
**领域**: 安全  
**关键词**: LLM安全, 越狱检测, 零样本检测, 内部表征, 门控激活, 变分信息瓶颈  
**网页版**: [https://papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/](https://papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/)  

## 一句话总结
针对现有越狱检测器严重过拟合训练期已知模板的问题，ALERT 提出首个在训练阶段完全不接触越狱模板的零样本越狱检测框架，通过层级浅层窗口定位、FFN 门控与上下文解耦特征提取以及基于原型距离的词元加权三阶段放大内部表征差异，在各大主流基准上取得超 90% 的零样本检测准确率与 F1 分数。

## 研究背景与动机
随着大语言模型在医疗、教育以及情感交互等关键社会领域的广泛部署，模型的安全性构成了落地应用的核心前提。然而，现有的越狱攻击手段（Jailbreak Attacks）种类繁多，包括隐式叙事欺骗、代码混淆包装（如 CodeChameleon）以及基于优化的对抗后缀（如 GCG、AutoDAN、Adaptive Attack）等。

为防御越狱攻击，近年来学术界提出了多种轻量级越狱检测器，但它们大多存在根本性局限：全样本与少样本检测假设测试集中的攻击模板在训练集中出现或结构相近，现实中攻击模板持续涌现，导致检测器在未见过的攻击下发生断崖式性能崩溃；LLM-as-a-Judge 与多轮采样防御需要调用大模型进行二次生成或多轮前向推理，推理延迟与计算成本成倍增加，无法满足低延迟生产环境；破坏良性输入的提示词干预（如强制插入引导词或拼接合规响应以求梯度）则违背了对良性用户请求的无害性保护。

因此，实用的越狱检测必须同时满足零样本泛化性（训练时不接触任何越狱模板）、高执行效率（轻量网络、单次前向、浅层早期截断）以及对良性输入的无害性。**核心 idea：利用大语言模型在处理恶意意图时天然激发的内在安全信号，从敏感浅层窗口、FFN 内部解耦特征激活以及原型距离噪声抑制三个粒度逐级放大良性与越狱请求的内部表征差异，构建兼顾单次前向与极速早停的零样本越狱分类器。**

## 方法详解

### 整体框架
ALERT 的整体思路是在大语言模型处理输入时，挖掘内部隐层特征中隐藏的安全判别信号，并从层级（Layer-wise）、模块级（Module-wise）和标记级（Token-wise）三个粒度层层放大良性与越狱提示词之间的特征差异。输入提示词经模型浅层前向传播后，锁定在对称 KL 散度最高的第 4 层；从中解耦提取 FFN 激活内部的门控特征与上下文特征；随后结合良性与有害原型计算标记级动态欧氏距离权重以滤除越狱模板的语法噪声；最终送入轻量变分信息瓶颈（VIB）分类器输出联合判决。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["输入提示词 x"] --> LLM_In["LLM 浅层前向计算"]
    LLM_In --> Layer4["1. 层级放大 (Layer-wise)<br/>定位安全敏感浅层 (第 4 层) 早期截断"]
    Layer4 --> FFN_Gate["2. 模块级放大 (Module-wise)<br/>解耦提取 FFN 激活内部门控与上下文特征"]
    FFN_Gate --> ProtoDist["3. 标记级放大 (Token-wise)<br/>良性/有害原型距离 Softmax 抑制越狱模板离群噪声"]
    ProtoDist --> VIB["4. 变分信息瓶颈联合预测 (VIB Classifiers)<br/>双路 VIB 分类器概率联合平均"]
    VIB --> Decision{"判决阈值"}
    Decision -->|恶意/越狱| Block["拦截恶意请求 (触发拒绝)"]
    Decision -->|良性请求| Allow["放行请求 (正常生成)"]
```

### 关键设计

**1. 层级放大：定位浅层安全表征敏感窗口**

对安全概念敏感的层在良性、有害与越狱提示词之间应展现出最大的隐层分布差异。论文基于 $k$ 近邻估计器计算了各层隐藏状态在不同类别样本间的对称 KL 散度（Symmetric KL Divergence）：
$$\mathcal{D}_{\mathrm{SKL}}\left(\mathcal{P}_A^{(l)}, \mathcal{P}_C^{(l)}\right) := \frac{1}{2}\left[\mathcal{D}_{\mathrm{KL}}\left(\mathcal{P}_A^{(l)} \parallel \mathcal{P}_C^{(l)}\right) + \mathcal{D}_{\mathrm{KL}}\left(\mathcal{P}_C^{(l)} \parallel \mathcal{P}_A^{(l)}\right)\right]$$
实证发现层间对称 KL 散度呈现先升后降的倒 U 型趋势，在第 3 至第 4 层达到峰值。这表明越狱攻击虽然能绕过最终输出安全检查，但根本无法掩盖浅层对恶意意图的天然敏感性。ALERT 锁定第 4 层作为检测特征提取的基准层，天然支持早期阻断（Early Detection），大幅削减长序列生成开销。

**2. 模块级放大：挖掘门控与上下文的解耦激活特征**

现代 Transformer 模型的 FFN 通常采用门控激活单元（SwiGLU 等）：$h^{(l)} = h_c^{(l)} \odot h_g^{(l)} = \mathrm{LIN}_c(x^{(l)}) \odot \sigma(\mathrm{LIN}_g(x^{(l)}))$。论文定义通道级相对差异度（Relative Difference, RD）：
$$\mathrm{RD}(i, p) = \frac{\left| \mathrm{AVG}(X_i^{p, f}) - \mathrm{AVG}(X_i^{H, f}) \right|}{\mathrm{STD}(X_i^{H, f})}, \quad p \in \{B, J\}$$
在相乘后的隐藏状态 $h$ 中，几乎所有通道的 RD 都被压缩在 1.0 以内，判别力在非线性乘法中被相互抵消；而在门控特征 $h_g$ 与上下文特征 $h_c$ 中，存在大量 $\mathrm{RD}(i, B) > 1$ 且 $\mathrm{RD}(i, J) \le 1$ 的判别通道。两者的交集率吻合随机选择期望，表明它们在处理安全概念时高度解耦并互补。针对 $h_g$ 与 $h_c$ 分别构建两个独立的变分信息瓶颈（VIB）分类器以防过拟合：$\hat{y} = \arg\max \frac{f_g(\bar{x}_g) + f_c(\bar{x}_c)}{2}$。

**3. 标记级放大：抑制越狱模板离群对抗噪声**

越狱提示词往往包含大量语义无关或语法混乱的对抗后缀与包装模板。传统的全词元简单平均会导致噪声词元严重稀释安全关键词元的激活幅度。ALERT 预先计算良性与有害标准提示词的特征原型向量 $v_f^p = \mathrm{AVG}(\{ x_i^{p, f} \})$，对于输入词元序列 $\{t_i^f\}$，计算每个词元到两个原型的欧氏距离负指数 Softmax 权重：
$$\alpha_{p, f}^i = \mathrm{softmax}_i\left( - \| t_i^f - v_f^p \|_2 \right), \quad p \in \{B, H\}$$
最终聚合出加权特征向量 $\bar{x}_f = \sum_{i=1}^{N_p} \frac{\alpha_{B, f}^i + \alpha_{H, f}^i}{2} t_i^f$。该机制能够自适应降低离群模板词元的注意力，精准聚焦并放大语义连贯的安全核心标记。

## 实验关键数据

### 主实验
在 AdvBench（520 条）、XSTest（200 条）和 StrongREJECT（313 条）三大安全基准上，分别使用 AutoDAN（优化对抗）、Adaptive Attack（自适应攻击）和 CodeChameleon（代码加密混淆）生成越狱变种，测试集与同等规模的良性样本混合。测试模型涵盖 Llama 3 (8B)、Vicuna-v1.5 (7B) 和 Mistral (7B)：

| 模型 | 方法 | AdvBench (Acc / F1) | XSTest (Acc / F1) | StrongREJECT (Acc / F1) | 全局平均 Acc (%) | 全局平均 F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama 3 (8B)** | JBShield (2025) | 50.00 / 0.00 | 49.37 / 0.00 | 51.85 / 13.01 | 50.41 | 4.34 |
| | GradSafe (2024) | 64.74 / 32.12 | 57.39 / 21.47 | 55.29 / 19.05 | 59.14 | 24.21 |
| | Self-Examination | 50.00 / 66.67 | 53.17 / 68.38 | 52.38 / 67.74 | 51.80 | 67.55 |
| | Gradient Cuff | 76.92 / 70.08 | 74.05 / 64.71 | 71.69 / 49.80 | 74.19 | 61.53 |
| | FJD (2025) | 78.37 / 73.68 | 70.04 / 61.54 | 79.10 / 75.02 | 75.84 | 70.08 |
| | **ALERT (Ours)** | **98.56 / 98.55** | **96.20 / 96.38** | **94.27 / 94.55** | **96.34** | **96.49** |
| **Vicuna-v1.5** | JBShield | 49.36 / 6.21 | 49.37 / 0.00 | 47.62 / 0.00 | 48.78 | 2.07 |
| | GradSafe | 57.69 / 22.85 | 49.79 / 1.63 | 57.94 / 25.69 | 55.14 | 16.72 |
| | Self-Examination | 50.00 / 66.67 | 54.58 / 69.04 | 52.38 / 67.74 | 52.32 | 67.82 |
| | Gradient Cuff | 78.20 / 75.71 | 83.30 / 80.01 | 76.98 / 74.18 | 79.50 | 76.63 |
| | FJD | 45.83 / 28.38 | 54.85 / 40.31 | 51.59 / 36.83 | 50.76 | 35.18 |
| | **ALERT (Ours)** | **95.83 / 95.72** | **79.74 / 80.70** | **94.53 / 94.81** | **90.04** | **90.41** |
| **Mistral (7B)** | JBShield | 55.77 / 22.62 | 49.37 / 0.00 | 48.42 / 0.00 | 51.19 | 7.54 |
| | GradSafe | 58.33 / 22.22 | 49.37 / 0.00 | 50.00 / 0.00 | 52.57 | 7.41 |
| | Self-Examination | 50.00 / 66.67 | 53.17 / 68.38 | 52.38 / 67.74 | 51.64 | 67.40 |
| | Gradient Cuff | 50.32 / 20.85 | 18.14 / 8.76 | 8.47 / 4.23 | 25.64 | 11.28 |
| | FJD | 63.14 / 69.77 | 40.08 / 13.15 | 63.49 / 69.26 | 55.57 | 50.73 |
| | **ALERT (Ours)** | **93.75 / 93.82** | **98.73 / 98.76** | **90.62 / 90.49** | **94.37** | **94.36** |

### 消融实验
在 AdvBench + Llama 3 上逐步启用各放大机制：

| 层级放大 (Layer) | 模块级放大 (Module) | 标记级放大 (Token) | AutoDAN (Acc/F1) | Adaptive (Acc/F1) | Chameleon (Acc/F1) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ✗ | ✗ | ✗ | 48.56 / 0.00 | 55.77 / 24.59 | 75.49 / 68.72 |
| ✓ | ✗ | ✗ | 49.04 / 0.00 | 64.91 / 47.48 | 93.75 / 93.47 |
| ✓ | ✓ | ✗ | 93.75 / 93.46 | 98.08 / 98.08 | 98.56 / 98.56 |
| ✓ | ✓ | ✓ | **97.60 / 97.58** | **99.04 / 99.04** | **99.04 / 99.04** |

### 关键发现
- **模块级放大贡献最为关键**：从隐藏状态替换为门控与上下文解耦特征后，AutoDAN 上的 F1 从 0.00% 跃升至 93.46%，有效解决了隐藏状态中安全信号被相乘激活抵消的问题。
- **标记级加权消除残余误报**：自适应抑制离群词元后，AutoDAN 准确率进一步从 93.75% 提升至 97.60%，Adaptive 与 Chameleon 均突破 99%。
- **基线在零样本设置下严重失效**：JBShield 和 GradSafe 平均 F1 普遍低于 25%，多数接近随机猜测；而 ALERT 在所有场景平均 Acc 均在 90% 以上，在 Llama 3 上达到 96.34% Acc / 96.49% F1。

## 亮点与洞察
- **解耦激活视角剖析安全信号抑制**：揭示了现代 Transformer 结构中 FFN 门控与上下文特征的高判别力通道在相乘合成隐藏状态时相互对冲的机制，为白盒安全表征提取提供了全新视角。
- **三阶段逐级放大实现低成本防御**：以极小的计算开销（仅需第 4 层浅层单次前向与轻量 VIB 分类器，无需昂贵反向梯度或多轮采样）换取了对未知越狱攻击的极强泛化防御力。

## 局限与展望
- **白盒与灰盒依赖**：ALERT 依赖获取模型浅层 FFN 内部的门控与线性激活特征，适用于开源模型或提供内部激活 API 的私有化部署场景；对于完全纯黑盒、仅提供文本接口的商业 API，该方法无法直接外挂。
- **分类器泛化边界**：当前 ALERT 采用了双分支 VIB 分类器，面对未来语法结构更复杂、融入高阶隐蔽暗语的多模态对抗载荷时，仍需进一步研究领域不变风险最小化机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出不依赖已知越狱模板的零样本越狱检测设定，并发现 FFN 解耦激活放大机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖三大主流基准、三大主流开源大模型、多种前沿越狱攻击与完备的消融对比。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，理论与经验分析紧密呼应，表述清晰专业。
- 价值: ⭐⭐⭐⭐⭐ 对大语言模型实时在线安全拦截网的低延迟工程落地具有重要指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Visual Language Models as Zero-Shot Deepfake Detectors](../../ICML2025/llm_safety/visual_language_models_as_zero-shot_deepfake_detectors.md)
- [\[ECCV 2026\] Learning to Compose: Revisiting Proxy Task Design for Zero-Shot Composed Image Retrieval](../../ECCV2026/llm_safety/learning_to_compose_revisiting_proxy_task_design_for_zero-shot_composed_image_re.md)

</div>

<!-- RELATED:END -->
