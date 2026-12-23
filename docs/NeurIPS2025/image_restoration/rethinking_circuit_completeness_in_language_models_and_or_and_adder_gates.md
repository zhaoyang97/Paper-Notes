---
title: >-
  [论文解读] Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates
description: >-
  [NeurIPS 2025][图像恢复][电路发现] 系统引入AND、OR、ADDER三种逻辑门来分解语言模型电路，揭示电路不完整性主要源于OR门的遗漏，提出结合noising和denoising干预的框架来完整恢复三种逻辑门，同时保证忠实度和完整性。 领域现状：电路发现（Circuit Discovery）是机械可解释性的…
tags:
  - "NeurIPS 2025"
  - "图像恢复"
  - "电路发现"
  - "机械可解释性"
  - "逻辑门"
  - "完整性"
  - "忠实度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/image_restoration/rethinking_circuit_completeness_in_language_models_and_or_and_adder_gates/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/image_restoration/rethinking_circuit_completeness_in_language_models_and_or_and_adder_gates/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates

**会议**: NeurIPS 2025  
**arXiv**: [2505.10039](https://arxiv.org/abs/2505.10039)  
**代码**: 无  
**领域**: LLM可解释性 (注：原分类image_restoration有误)  
**关键词**: 电路发现, 机械可解释性, 逻辑门, 完整性, 忠实度  
**网页版**: [https://papernotes.org/NeurIPS2025/image_restoration/rethinking_circuit_completeness_in_language_models_and_or_and_adder_gates/](https://papernotes.org/NeurIPS2025/image_restoration/rethinking_circuit_completeness_in_language_models_and_or_and_adder_gates/)  

## 一句话总结
系统引入AND、OR、ADDER三种逻辑门来分解语言模型电路，揭示电路不完整性主要源于OR门的遗漏，提出结合noising和denoising干预的框架来完整恢复三种逻辑门，同时保证忠实度和完整性。

## 研究背景与动机

**领域现状**：电路发现（Circuit Discovery）是机械可解释性的核心方法，通过从Transformer计算图中提取执行特定任务的子图（电路）来理解模型内部机制。主流方法包括贪心搜索（ACDC）、线性估计（EAP）和可微mask（EdgePruning）。

**现有痛点**：当前电路发现方法缺乏完整性——发现的电路在不同随机种子下变化大、关键机制被遗漏。理论分析表明不完整电路导致两个陷阱：非传递性（non-transitivity）和抢占（preemption），阻碍我们理解电路的真正机制。

**核心矛盾**：不完整性主要来源于OR门的存在——当两条并行路径可以互相替代（OR关系）时，基于noising的方法只需发现其一即可保证忠实度，于是另一条被丢弃。但这种"部分发现"破坏了完整性，且使结果依赖随机性。

**本文目标**：（a）如何形式化定义电路中的逻辑关系？（b）如何完整恢复所有逻辑门？（c）如何同时保证忠实度和完整性？

**切入角度**：观察到noising方法能恢复AND+ADDER门但漏掉OR门，denoising方法能恢复OR+ADDER门但漏掉AND门——两者互补。

**核心idea**：将电路分解为AND/OR/ADDER三种逻辑门，通过Ns∩Dn=ADDER、Ns\Dn=AND、Dn\Ns=OR的集合关系完整恢复所有门。

## 方法详解

### 整体框架
输入：语言模型的计算图 $\mathcal{G}$ 和任务 $\mathcal{T}$。分两步运行电路发现：（1）用noising干预策略得到 $\mathcal{C}_{Ns}$；（2）用denoising干预策略得到 $\mathcal{C}_{Dn}$。然后通过集合运算分离三种逻辑门。输出：包含所有AND/OR/ADDER门的逻辑完整电路。

### 关键设计

1. **三种逻辑门的形式化定义**

    - 功能：将电路中接收节点B与其发送节点 $A_1, A_2, \ldots$ 之间的关系分为三类。
    - 核心思路：**AND门** $B = A_1 \wedge A_2 \wedge \ldots$（只有所有发送节点都保留时B才有显著输出）；**OR门** $B = A_1 \vee A_2 \vee \ldots$（任一发送节点保留B就有显著输出）；**ADDER门** $B = A_1 + A_2 + \ldots$（每个发送节点独立贡献，效果叠加）。
    - 设计动机：之前的工作只是观察到AND/OR关系但未形式化。引入ADDER门是关键创新——它既不是"全有全无"也不是"有一即可"，而是线性叠加，实际上是电路中最重要的门类型（贡献最大）。

2. **Ns+Dn联合框架**

    - 功能：结合noising和denoising两种干预策略完整恢复三种逻辑门。
    - 核心思路：分别运行Ns和Dn得到两个电路，然后通过集合运算分离：$\mathcal{C}_{AND} = \mathcal{C}_{Ns} \setminus \mathcal{C}_{Dn}$，$\mathcal{C}_{OR} = \mathcal{C}_{Dn} \setminus \mathcal{C}_{Ns}$，$\mathcal{C}_{ADDER} = \mathcal{C}_{Ns} \cap \mathcal{C}_{Dn}$。框架可以无缝集成到现有三类电路发现方法中（贪心搜索、线性估计、可微mask），只需额外运行一次Dn，计算复杂度不变。
    - 设计动机：理论推导表明这是同时满足忠实度和完整性最小要求的方案。

3. **粒度对齐（Misalignment Score）**

    - 功能：确保Ns和Dn两种干预策略的粒度一致，避免因尺度不匹配导致错误的门分类。
    - 核心思路：定义misalignment score来度量联合干预时AND和OR门的行为是否与理论预期一致。如果Ns用的扰动强度和Dn不匹配，可能导致某些边被错误归类。通过调整扰动参数使misalignment score最小化。
    - 设计动机：Ns和Dn本质上是方向相反的干预，它们的"基准状态"不同，需要对齐才能正确比较。

### 理论推论
- **Corollary 1**：最优忠实度的最小边集 = 全部AND边 + 全部ADDER边 + 每个OR门任取一条边；最优完整性的最小边集 = 全部OR边 + 全部ADDER边 + 每个AND门任取一条边。
- 这解释了为何现有方法主要用Ns策略：Ns恢复AND+ADDER+部分OR，正好对应最优忠实度+稀疏度的平衡。

## 实验关键数据

### 主实验（IOI任务 - GPT2-small）

| 方法 | 策略 | 忠实度(KL↓) | 完整性(KL↑) | 稀疏度 |
|------|------|------------|------------|--------|
| ACDC | Ns | 优 | 差 | 优 |
| ACDC | Dn | 差 | 优 | 优 |
| ACDC | **Ns+Dn** | **优** | **优** | 中 |
| EAP | Ns | 差 | 差 | 优 |
| EAP | **Ns+Dn** | **中** | **优** | 中 |
| EdgePruning | Ns | 优 | 差 | 优 |
| EdgePruning | **Ns+Dn** | **优** | **优** | 中 |

### 消融/随机性分析（Hamming距离，30次运行）

| 方法 | 稀疏度 | Ns Hamming | Ns+Dn Hamming | 说明 |
|------|--------|-----------|--------------|------|
| ACDC | 500边 | 14.3±4.3 | 5.7±2.8 | 随机性大幅降低 |
| ACDC | 2000边 | 49.5±12.9 | 7.9±2.9 | Ns+Dn更稳定 |
| EdgePruning | 2000边 | 55.7±14.9 | 8.6±3.5 | 随机性降85% |

### 关键发现
- **ADDER门贡献最大**：在所有实验中，ADDER门对输出的贡献（gate effect）显著高于AND和OR门，说明线性叠加关系是电路中最主要的计算模式。
- **OR门连接同功能路径**：在IOI电路中，OR门几乎只连接执行相同功能的组件（如多个name mover heads），说明它们是互相备份。
- **AND门连接异功能路径**：AND门通常连接不同功能的组件（如前一层的位置信息注意力头输入到后一层的名字移动头），说明这些功能必须协同。
- **线性估计方法（EAP）完全无法发现OR门**：因为它基于梯度估计每条边的独立贡献，而OR门中的边由于冗余性梯度贡献很小。

## 亮点与洞察
- **逻辑门的形式化**：将电路中模糊的"冗余路径"和"必要路径"概念转化为精确的AND/OR/ADDER定义，并证明它们的集合关系对应忠实度/完整性的最小要求。这个框架化的思路非常优雅。
- **Ns+Dn互补性**：一个简单但深刻的洞察——两种干预策略各自发现电路的不同部分（AND vs OR），结合使用就能得到完整电路。时间复杂度仅增加常数倍。
- **功能-逻辑对应关系**：发现OR门连接同功能路径、AND门连接异功能路径的规律，为理解模型内部冗余机制提供了新视角。

## 局限与展望
- 只考虑了AND/OR/ADDER三种门，未处理XOR等更复杂的逻辑关系。
- 实验主要在GPT2-small和少数任务上验证，大模型的可扩展性未充分测试。
- 粒度对齐（misalignment score）的调整仍需手动，可探索自动化方法。
- 门的分类基于集合运算的硬划分，实际中可能存在边界模糊的情况。

## 相关工作与启发
- **vs ACDC (Conmy et al.)**: ACDC是贪心搜索的代表，只用Ns策略，忠实但不完整，本文为其提供Dn补充后同时保证两者。
- **vs EAP (Syed et al.)**: EAP基于线性估计，完全无法发现OR门（理论和实验均证明），本文解释了其失败原因并提供补救方案。
- **vs Mueller et al.**: 他们指出不完整性问题但解决方案是暴力枚举组合（NP问题），本文用Ns+Dn集合运算以常数时间复杂度解决。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 逻辑门形式化+Ns/Dn互补性是全新且深刻的洞察
- 实验充分度: ⭐⭐⭐⭐ IOI任务实验充分但模型和任务多样性可加强
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰，理论推导和直觉解释并重
- 价值: ⭐⭐⭐⭐⭐ 为电路发现领域的完整性问题提供了系统性解决方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Encoder-Decoder Diffusion Language Models for Efficient Training and Inference](encoder-decoder_diffusion_language_models_for_efficient_training_and_inference.md)
- [\[ICML 2026\] Consistent Diffusion Language Models](../../ICML2026/image_restoration/consistent_diffusion_language_models.md)
- [\[NeurIPS 2025\] Rethinking Nighttime Image Deraining via Learnable Color Space Transformation](rethinking_nighttime_image_deraining_via_learnable_color_space_transformation.md)
- [\[NeurIPS 2025\] Adaptive Discretization for Consistency Models](adaptive_discretization_for_consistency_models.md)
- [\[ICLR 2026\] Activation Steering for Masked Diffusion Language Models](../../ICLR2026/image_restoration/activation_steering_for_masked_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
