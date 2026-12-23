---
title: >-
  [论文解读] Can Vision-Language Models Evaluate Handwritten Math?
description: >-
  [ACL 2025][多模态VLM][手写数学评估] 本文提出FERMAT基准，通过609道人工策划的7-12年级数学题及其2200+份手写错误解答（覆盖计算、概念、符号、格式四类错误），系统评估9个VLM在手写数学内容的错误检测、定位和纠正能力，发现Gemini-1.5-Pro达到最高纠错率77%，但所有模型在处理手写内容时仍面临显著挑战。
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "手写数学评估"
  - "错误检测"
  - "错误定位"
  - "错误纠正"
  - "VLM基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/can_vision-language_models_evaluate_handwritten_math/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/can_vision-language_models_evaluate_handwritten_math/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Can Vision-Language Models Evaluate Handwritten Math?

**会议**: ACL 2025  
**arXiv**: [2501.07244](https://arxiv.org/abs/2501.07244)  
**代码**: [AI4Bharat/FERMAT](https://github.com/AI4Bharat/FERMAT)  
**领域**: 多模态VLM  
**关键词**: 手写数学评估, 错误检测, 错误定位, 错误纠正, VLM基准  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/can_vision-language_models_evaluate_handwritten_math/](https://papernotes.org/ACL2025/multimodal_vlm/can_vision-language_models_evaluate_handwritten_math/)  

## 一句话总结
本文提出FERMAT基准，通过609道人工策划的7-12年级数学题及其2200+份手写错误解答（覆盖计算、概念、符号、格式四类错误），系统评估9个VLM在手写数学内容的错误检测、定位和纠正能力，发现Gemini-1.5-Pro达到最高纠错率77%，但所有模型在处理手写内容时仍面临显著挑战。

## 研究背景与动机
VLM在教育领域的应用潜力巨大，尤其是自动批改手写数学作业。OpenAI曾展示过GPT-4评估手写数学内容的demo，引起广泛关注。但存在以下问题：

**缺乏系统性评估**：虽然VLM在数学推理上取得进展，但对其评估手写数学内容的能力缺乏全面研究

**现有benchmark的局限**：已有多模态评估benchmark关注的是打印文本配图像的简单场景，或仅处理单行数学表达式的OCR，未涉及多行手写推导和复杂数学符号

**手写内容的特殊挑战**：手写风格多样、书写质量参差、图像条件不同，对VLM构成额外挑战

核心矛盾：VLM号称具备视觉理解能力，但面对真实教育场景中千变万化的手写数学内容，其推理和评估能力究竟如何？

核心 idea：**构建基于教育场景的手写数学错误评估基准，通过受控扰动和人工手写转录，系统测试VLM"发现→定位→纠正"错误的能力链**。

## 方法详解

### 整体框架
FERMAT的构建分为四个阶段：
1. 问题集收集（数学教材 + 竞赛题）
2. 扰动分类法设计（5类错误轴）
3. 人机协作扰动生成（GPT-4o生成 + 人工验证）
4. 手写转录（43名标注员 + 质量审核）

### 关键设计

1. **问题集收集与处理**:

    - 从7-12年级数学教材手工收集约850道有详细解题过程的问题
    - 涵盖算术、代数、几何测量、几何、概率统计、三角函数、微积分7大领域和50+细分主题
    - 另外收集竞赛MCQ题（利润/亏损、时间/工作、数据解释等实用数学）
    - 用GPT-4o将问题图像转换为LaTeX格式，人工逐一验证，最终得609对高质量LaTeX（Q, A_gold）

2. **扰动分类法（5大错误轴）**:

    - **计算错误（CO, 611例）**：最终数字错误、中间步骤计算错误、非传播步骤错误、传播步骤错误、抄写错误
    - **概念错误（CP, 609例）**：定理误用、误解题意、无效假设、明显错误事实、公式误用
    - **符号错误（NO, 255例）**：符号错误（x²→x2）、运算符交换（+→×）、括号错位
    - **格式错误（PR, 429例）**：忽略格式要求、术语交换、逻辑顺序错乱、上下文替换、变量命名错误、单位错误
    - **表面扰动（SU, 340例）**：不影响正确性的修改（变量名变化、步骤省略、无关信息添加），用于测试VLM是否会误判无错为有错

3. **人机协作扰动生成**:

    - 用GPT-4o根据扰动类型、指令和3个in-context example对正确解答进行扰动
    - 人工验证所有扰动输出：检查扰动是否与指定类别一致、推理是否合理、答案是否正确改变
    - 将扰动进一步分类为真正的错误或表面变化

4. **手写转录与验证**:

    - 43名来自不同人口背景的标注员手写转录
    - 使用不同纸张类型、笔的颜色和墨水
    - 手机拍照上传到集中平台
    - 记录元数据：可读性、图像方向、整体质量
    - 开发专用验证工具进行质量审核

5. **评估任务设计（难度递增）**:

    - **错误检测（ED）**：判断图像中是否存在错误（二元），提供推理过程
    - **错误定位（EL）**：识别错误发生的具体行，比ED更难
    - **错误纠正（EC）**：输出完整的纠正后LaTeX解答，最具挑战性
    - 每个任务有两种变体：直接处理手写图像 / 先OCR再处理（+OCR变体）
    - **级联设置**：ED→EL→EC顺序执行，前一阶段输出作为下一阶段输入

### 损失函数 / 训练策略
本文为评估基准，不涉及模型训练。
- ED使用Balanced Accuracy（考虑正负样本不均衡）
- EL和EC使用GPT-4o作为评估器，与人工评估94%一致率
- 所有模型使用相同prompt、temperature=0保证可复现性

## 实验关键数据

### 主实验

| 模型 | ED(BACC) | ED+OCR | EL(ACC) | EL+OCR | EC(ACC) | EC+OCR | 级联 |
|--------|------|------|------|------|------|------|------|
| Gemini-1.5-Pro | 0.63 | 0.67 | 0.43 | 0.56 | 0.76 | **0.77** | 0.50 |
| GPT-4o | **0.65** | 0.64 | **0.45** | 0.50 | 0.66 | 0.71 | 0.45 |
| Llama-3.2-90B | 0.52 | 0.62 | 0.18 | 0.41 | 0.25 | 0.57 | 0.31 |
| Phi-3.5-VI | 0.52 | 0.51 | 0.06 | 0.09 | 0.15 | 0.12 | 0.11 |

### 额外信息消融

| 设置 | GPT-4o ED(BACC) | 说明 |
|------|---------|------|
| Base | 0.658 | 基础prompt |
| L1 | 0.670 | 添加年级/领域/子域 |
| L2 | 0.676 | L1 + 所有扰动描述和示例 |
| L3 | 0.691 | L1 + 具体扰动类别 |
| L4 | 0.702 | L3 + 错误解答示例和解释 |

### 关键发现
- **Gemini-1.5-Pro在纠错上最强（77%）**，GPT-4o在检测和定位上最强
- **OCR步骤普遍有益**：Pixtral-124B和Llama-3.2-90B加OCR后提升显著（强OCR能力弥补弱多模态推理），但GPT-4o和Gemini-1.5-Pro收益边际（本身多模态理解能力强）
- **级联设置反而导致性能下降**：主要因为ED阶段的保守检测行为过滤掉了大量图像
- **更多信息确实帮助VLM**：从L1到L4，GPT-4o的ED性能从0.658提升到0.702
- **手写内容是核心挑战**：将手写图像替换为打印LaTeX渲染图像或直接文本输入后，性能持续提升。最大提升出现在从图像切换到文本输入时

## 亮点与洞察
- 填补了VLM在手写数学评估领域的空白，紧贴真实教育场景
- 扰动分类法设计全面，包含了"表面扰动"这一关键类别来测试误报率
- 43名标注员的手写多样性保证了benchmark的生态效度
- ED→EL→EC的任务难度递增设计清晰反映了VLM在评估链上的瓶颈
- OCR变体的对比实验揭示了有趣的模型行为差异：强模型更依赖端到端多模态理解，弱模型更受益于显式OCR步骤

## 局限与展望
- 扰动类别可能不够穷尽，还有更多真实学生错误模式未覆盖
- 主要关注学校级别数学，未涉及更高等的数学领域
- 未探索多代理（multi-agent）的错误检测方法
- 级联设置中信息传递可能引入错误累积，可探索更鲁棒的多步评估pipeline
- 可进一步研究VLM在不同手写风格（如工整vs潦草）和图像质量条件下的性能差异
- 个性化反馈生成（不仅检测错误，还要给出教学解释）是值得探索的方向

## 相关工作与启发
- CheckList框架（Ribeiro et al., 2020）的思想延伸：从文本模型行为测试扩展到多模态数学评估
- FBI、MathCheck、DUPE等LLM评估工作：FERMAT专注于手写视觉输入
- ErrorRadar等多模态错误检测benchmark：FERMAT的扰动更细粒度、错误类型更广
- LLM纠错能力研究（Li et al., 2024）：文本LLM检测能力弱但纠正能力强，FERMAT在VLM上也观察到类似趋势

## 评分
- 新颖性: ⭐⭐⭐⭐ 手写数学评估是实用且未被充分探索的方向，但整体评估框架较为标准
- 实验充分度: ⭐⭐⭐⭐ 9个VLM、多种评估策略和消融实验，但缺少对不同手写质量的精细分析
- 写作质量: ⭐⭐⭐⭐ 清晰的任务定义和实验设置，图表信息量大
- 价值: ⭐⭐⭐⭐ 对教育科技应用有直接参考价值，扰动分类法可被广泛复用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] NegVQA: Can Vision Language Models Understand Negation?](negvqa_can_vision_language_models_understand_negation.md)
- [\[ACL 2025\] Can Vision Language Models Understand Mimed Actions?](can_vision_language_models_understand_mimed_actions.md)
- [\[ICCV 2025\] Vision-Language Models Can't See the Obvious](../../ICCV2025/multimodal_vlm/vision-language_models_cant_see_the_obvious.md)
- [\[ACL 2025\] Can Multimodal Large Language Models Understand Spatial Relations?](spatialmqa_mllm_spatial_relations.md)
- [\[ACL 2025\] CORDIAL: Can Multimodal Large Language Models Effectively Understand Coherence Relations?](cordial_can_multimodal_large_language_models_effectively_understand_coherence_re.md)

</div>

<!-- RELATED:END -->
