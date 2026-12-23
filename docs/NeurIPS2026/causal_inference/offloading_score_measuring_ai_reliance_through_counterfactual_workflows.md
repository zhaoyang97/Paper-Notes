---
title: >-
  [论文解读] Offloading Score: Measuring AI Reliance through Counterfactual Workflows
distinctions: [Oral]
description: >-
  [NeurIPS 2026][因果推理][AI依赖度度量] 通过构建无AI辅助的反事实人类工作流并计算节省步骤比例，提出过程导向的认知卸载度量指标（Offloading Score），精准量化人机协作中的AI依赖并识别过度依赖边界。 随着大语言模型与代码智能体深度融入日常认知与工程任务，人类在编程、写作与分析决策中越来越多地…
tags:
  - "NeurIPS 2026"
  - "因果推理"
  - "AI依赖度度量"
  - "认知卸载"
  - "反事实工作流"
  - "人机协作"
  - "代码理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Offloading Score: Measuring AI Reliance through Counterfactual Workflows

**会议**: NeurIPS 2026  
**arXiv**: [2605.29392](https://arxiv.org/abs/2605.29392)  
**OpenReview**: [https://openreview.net/forum?id=TT3ACb02l4](https://openreview.net/forum?id=TT3ACb02l4)  
**代码**: [https://github.com/SALT-NLP/offloading-score](https://github.com/SALT-NLP/offloading-score)  
**领域**: 因果推理  
**关键词**: AI依赖度度量, 认知卸载, 反事实工作流, 人机协作, 代码理解  
**网页版**: [https://papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/](https://papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/)  

## 一句话总结
通过构建无AI辅助的反事实人类工作流并计算节省步骤比例，提出过程导向的认知卸载度量指标（Offloading Score），精准量化人机协作中的AI依赖并识别过度依赖边界。

## 研究背景与动机
随着大语言模型与代码智能体深度融入日常认知与工程任务，人类在编程、写作与分析决策中越来越多地借助AI工具提升生产效率。然而，学术界与工业界对过度依赖（Overreliance）的担忧也日益加剧，包括从业者批判性思维削弱、去技能化（Deskilling）、自主解决问题能力退化，以及由于缺乏对生成代码的理解而引发的技术债与维护负担。

然而，现存的AI依赖度评估方法存在严重的理论与测量局限。在传统的单轮决策与分类场景中，依赖度通常被简化为二元采纳指标（即用户是否采纳AI建议），并机械地将“接受错误输出”定义为过度依赖、将“拒绝正确输出”定义为依赖不足。这种基于最终产物采纳与否的指标在多轮、高度交互的人机协作工作流中彻底失效——即使两个开发者最终提交的代码完全一致，一个从头构思架构仅让AI补全细节的人，与一个全盘委托AI编写并直接运行的人，其实际认知依赖存在本质差异。另一方面，基于主观问卷（如NASA-TLX认知负荷或自动化自满量表）的评估手段主观性强、信噪比低且无法规模化追踪。

面对多轮复杂人机工作流中认知过程不可见的核心矛盾，本文提出跳出“产物采纳”与“主观感知”的传统框架，直接从行为交互轨迹中建模认知劳务的分配分配机制。**本文的核心 idea 是：将人机协作中的AI辅助步骤反向展开为普通人类在无工具时完成相同子目标所需履行的反事实工作流，通过量化工具使用所节省的反事实工作步骤比例（Offloading Score）来精准度量认知卸载程度。**

## 方法详解

### 整体框架
Offloading Score 的计算旨在从人类与AI的底层交互痕迹（鼠标点击、按键输入、周期性屏幕截图）中重构协作过程，量化AI工具分担认知努力的程度。系统整体分为四个核心阶段：工作流诱导、反事实人类序列构建、卸载分数计算，以及描述性维度标注。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始交互痕迹<br/>按键/点击/周期截图"] --> B["阶段1：工作流诱导<br/>切分多粒度子目标步骤"]
    B --> C["阶段2：反事实工作流构建<br/>展开为人类独立执行序列"]
    C --> D["阶段3：卸载分数计算<br/>量化节省步骤比例"]
    D --> E["阶段4：认知过程与产物采纳多维分析<br/>Flower认知分类 + Bloom交互层级"]
```

在整体工作流中，输入是开发者使用任意AI工具完成任务的原始录屏与输入日志，首先经过工作流诱导流水线切分成由 $n$ 个离散子目标组成的人机协作工作流 $W = \{w_1, \dots, w_n\}$；随后定位所有受AI辅助的步骤，通过条件化反事实推理，将其展开为无AI辅助下的等效人类行动子序列，合成纯人类反事实工作流 $W'$；最后计算反事实扩充后的步数差值比例，并结合认知过程类型与输出采纳层级进行多维画像。

### 关键设计

**1. 交互痕迹的工作流诱导：将连续多模态轨迹结构化为子目标单元**
要度量协作中的认知努力，首要难题在于如何将杂乱的底层输入（击键、点击、截图）转化为可比较的离散任务步骤。该设计利用基于均方误差（MSE）的视觉变化阈值对视频流进行语义片段切分（设定敏感阈值 MSE=500 以保留细微活动），调用视觉语言模型（gpt-5.1）对每个片段生成可见行为描述，再由语言模型自底向上聚合为具备清晰意图的子目标层级工作流 $W = \{w_1, \dots, w_n\}$。这种基于行为轨迹的过程诱导消除了对特定IDE插件或专有API接口的依赖，使度量具备通用黑盒适用性。

**2. 基于反事实的人类基准重构：量化无AI辅助下的认知努力代价**
认知努力本身无法直接从最终产物中观察，且工具的价值体现在“省去了人类原本必须经历的思考与操作”。针对每个被识别为受AI协助的步骤 $w_i$，系统通过严谨 Prompt 约束指导的大语言模型（gpt-5.2），估计一位普通人类开发者在没有AI时为达成完全相同的功能目标所需的纯人类行动子序列 $w'_i = \{w'_{i,1}, \dots, w'_{i, k_i}\}$（其中 $k_i \ge 1$）。该过程显式引入无AI时所需的替代工具检索（如查阅官方文档API、在搜索引擎中排查报错、本地调试输出等），确保粒度与上下文一致。将所有AI步骤替换后，得到对应的纯人类反事实工作流 $W' = \{w'_1, \dots, w'_m\}$，其中步骤总数 $m \ge n$。

**3. 标量卸载分数定义：归一化计算节省的认知劳务比例**
为了给跨任务、跨用户的依赖程度提供一个统一度量衡，本文将认知努力的卸载程度定义为反事实工作流中被节省步骤的相对占比。其定义式为：

$$\text{Offloading Score} = \frac{m - n}{m}$$

其中 $n$ 为观测到的实际协作工作流步数，$m$ 为合成的纯人类反事实工作流总步数。由于AI介入通常缩减了开发者试错、查阅文档与机械编码的步骤，一般情况下 $m \ge n$，使得该得分自然归一化在 $[0, 1]$ 区间内。当用户完全独立编码无AI介入时，$m = n$，得分为 0；当用户将几乎所有规划与实现完全甩给智能体且极少交互修改时，$m \gg n$，得分逼近 1。

**4. 认知过程与产物采纳多维画像：拓展行为依赖的定性解释力**
单一标量不足以完整描摹人类的思维形态，为此模型引入了两大正交的描述性维度。其一是受 Flower & Hayes 认知写作模型启发的**任务类型维度**，将用户向AI发起的每一次请求划分为：高层规划（Planning）、底层执行（Execution）、反馈监控（Feedback / Monitoring）与流程协调（Control / Coordination）。其二是受 Bloom 教育目标分类学启发的**输出采纳层级**，分为：直接复用（Reuse，不做或极少修改即贴入）、适配应用（Apply，汲取思路但做实质性重构与调试）、质疑反推（Pushback，因输出缺陷发起追问排错或推翻重来）与完全抛弃（Reject）。这两套标签为解释卸载分数的形成机理提供了细粒度的行为证据。

### 一个完整示例
以构建菜谱查询Web应用的场景为例。在观测工作流中，开发者执行了一个AI辅助步骤：“在编辑器AI助手中询问如何使用API Key添加生成按钮和菜谱列表，并阅读其给出的实现方案”。
在反事实推演中，该步骤被展开为无AI环境下的7个具体人类工作步骤：
1. 在浏览器中打开 Spoonacular API 官方文档，定位菜谱搜索接口，记录必需参数、响应格式与鉴权方式；
2. 在本地编辑器打开 App.jsx，规划状态挂载点与UI组件布局；
3. 在组件顶部编写 React 状态 hooks（recipes, loading, error, query）；
4. 编写 searchRecipes 异步函数，读取环境变量中的 API Key，拼接查询 URL 并发起 fetch 请求，处理异常捕获与状态更新；
5. 编写前端渲染结构，为输入框绑定 onChange 事件，挂载带有点击事件的 Generate 按钮，并实现针对 loading/error/空结果及菜谱卡片的条件渲染；
6. 保存代码并在终端重启 Vite 本地开发服务器，测试环境变量注入与网络请求响应；
7. 若接口仅返回菜谱ID，进一步编写详情接口的二次数据拉取与字段适配逻辑。
原本单一的人机协作步骤被等价展开为 7 个纯人类步骤（节省了 6 步）。在此局部切片中，由于显著免去了阅读API文档、手写样板网络请求与界面调试，局部的卸载分数达到 $6 / 7 \approx 0.857$。

## 实验关键数据

### 主实验
为了验证 Offloading Score 能否真实捕捉依赖度的外在变化，研究团队开展了基于时间压力（短时间组 1小时 vs. 长时间组 4小时）的双盲受试者实验（$N=40$ 名专业自由职业开发者）。心理学与人机交互文献广泛证实，时间压力会显著加剧人类对外部自动化工具的依赖。度量指标必须能够显著区分这一实验操纵。

| 评估指标 | 短时间组 (1h, N=20) | 长时间组 (4h, N=20) | t检验显著性 (p值) | 与时间压力相关性 (Pearson r) |
|---|---|---|---|---|
| **Offloading Score (本文)** | **0.451** | **0.308** | **p = 0.018** | **r = 0.37** |
| AI生成代码留存比例 (AI Code Fraction) | 0.152 | 0.052 | p = 0.072 | r = 0.17 |
| AI交互总次数 (AI Interactions) | 17.2 | 18.1 | p > 0.05 | r = -0.04 |
| AI使用时间占比 (Time Fraction) | 0.214 | 0.189 | p > 0.05 | r = 0.08 |
| 主观认知负荷 (NASA-TLX) | 3.63 | 3.56 | p = 0.881 | r = 0.02 |

主实验结果表明，现有基于使用量（代码比例、交互次数、耗时）及主观问卷（NASA-TLX）的基线方法均无法在 5% 显著性水平下区分时间压力环境，而 Offloading Score 显著检测出短时间组的依赖度提升了 +43%（$p=0.018$），且与实验条件的二元标签展现出最强的皮尔逊相关性（$r=0.37$）。

### 消融与敏感性分析
针对指标本身的内在构念效度（Construct Validity），研究通过对轨迹进行控制扰动检验其敏感性（降低AI步骤时得分应单调下降）与稳定性（无关扰动下得分应保持恒定），并检验了认知与采纳标注与人类专家的一致性。

| 实验配置 / 扰动类型 | 变化量 / 评估结果 | 统计检验 | 结论说明 |
|---|---|---|---|
| 随机移除 5% AI步骤（替换为人工反事实） | 得分下降 -6.9% | p < 0.05 (Paired t-test) | 具备高度敏感性，精准反映AI介入减少 |
| 随机移除 10% AI步骤（替换为人工反事实） | 得分下降 -9.0% | p < 0.05 (Paired t-test) | 单调递减响应 |
| 随机移除 20% AI步骤（替换为人工反事实） | 得分下降 -12.9% | p < 0.05 (Paired t-test) | 扰动幅度与降幅强相关 |
| 改变LLM推理预算 / 切换模型至 mini / 改写步骤描述 | 分数均值与四分位数保持稳定 | 方差极小 (Figure 12) | 具备对测量噪声与底层LLM的鲁棒稳定性 |
| 描述性标注专家一致性 (Cohen's $\kappa$) | 认知过程 $\kappa=0.803$；产物采纳 $\kappa=0.854$ | 双人标注重合度 >78% | LLM-as-judge 对微观行为的标注高度可靠 |

### 关键发现
- **行为模式发生质的漂移**：细粒度分析表明，时间限制迫使开发者从“高层协同”转向“全面甩手”。短时间组中，直接执行类请求占比由 29.6% 骤增至 38.5%，对模型输出直接复用（Reuse）的比例翻倍（从 11.9% 激增至 25.6%）；相反，长时间组用户表现出更强的把控力，推翻或拒绝AI建议（Reject）的比例高达 22.8%（短时间组仅 15.6%），规划类交互占 39.8%。
- **系统理解力与过度依赖阈值**：将 Offloading Score 与事后代码理解问卷（System Recall，10道实现细节问答）联合分析时，剔除特定探索型用户后，依赖度与系统理解呈显著负相关（$r = -0.440$）。将代码理解得分低于 0.33（即无法正确解释关键实现细节）定义为不可接受时，可直接推导出过度依赖的临界分水岭约为 $\text{Offloading Score} \ge 0.33$。
- **适度依赖与学习型孤岛**：散点图中存在约 30% 的高依赖-高理解“绿区离群点”。调查发现，这些开发者将AI作为探索全新领域API和框架的学习导师，采用密集的双向追问与规划验证回路。这表明依赖的高低不具有单向道德褒贬，其合理性必须绑定任务的终极目标共同审视。

## 亮点与洞察
- **反事实工作流的因果度量视角**：将因果推理中的潜在结果框架（Counterfactuals）创造性引入人机交互领域，把不可见的“人类认知努力”通过“无工具时的替代步数模拟”显式具象化，破解了传统指标将过程矮化为二元采纳的弊病。
- **结合目标结果界定过度依赖阈值**：摆脱了以往研究凭空设定固定阈值的做法，通过将过程指标与任务长期收益（代码可维护性、系统深层理解）相关联，提供了一种经验化校准“何时算过度依赖”的通用工程方法。
- **人机协同智能体的自适应调节信号**：Offloading Score 可以作为人机交互界面常驻的实时监控信号，为下一代反过度依赖型智能体提供量化反馈，促使AI在用户甩手过度时主动触发认知强迫函数（Cognitive Forcing Functions）或切换为启发式提问模式。

## 局限与展望
- **反事实合成的代表性偏差**：当前反事实序列基于语言模型模拟的“通用平均开发者”构建，尚未针对特定用户的既有技能水平、编码习惯或打字速度进行个性化建模，对专家与新手的同等操作可能产生估计方差。
- **单维度实验操纵的外部效度**：主实验主要基于时间压力这一种操纵变量，且样本局限于 40 名 Web 前端/轻量级全栈任务的自由职业开发者，未来需推广至算法工程、底层系统设计以及非代码的写作与分析领域。
- **工作流诱导的粒度一致性依赖**：度量高度依赖视觉多模态动作切分的均一性，若诱导模型在部分环节产生过粗或过细的切分，会直接波及最终步数统计的比例精度。

## 相关工作与启发
- **vs 二元输出采纳度量 (Vasconcelos et al., 2023; Buçinca et al., 2021)**: 传统方法将人机交互简化为决策输出的 Accept/Reject，仅适用于单轮判别任务，无法刻画多轮协作中规划、编码与修改的动态分工；本文提出的反事实步骤比例覆盖全生命周期交互。
- **vs 主观认知负荷与自满问卷 (Hart & Staveland, 1988; Merritt et al., 2019)**: 问卷法主观漂移大、无法实时收集且无法反映客观行为变化；本文直接基于屏幕与按键的无感轨迹计算，提供可复现的客观度量。
- **vs 多智能体与人类工作流归纳 (Wang et al., 2025)**: 该基线仅用于观察人与智能体在长程任务中的步骤对比；本文在此基础上引入反事实替换机制，完成从“行为描述”到“因果认知度量”的跨越。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出基于反事实工作流模拟的认知卸载度量，构思精巧且切中多轮人机交互核心盲区。
- 实验充分度: ⭐⭐⭐⭐☆ 具备完善的测量效度检验与真实开发者用户实验，结合系统召回分析富有洞见；受试者规模若能进一步扩大更佳。
- 写作质量: ⭐⭐⭐⭐⭐ 论证结构严谨自洽，理论模型与经验评估衔接流畅。
- 价值: ⭐⭐⭐⭐⭐ 为AI编程助手、交互对齐评测与防过度依赖交互设计提供了极具操作性的新基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Counterfactual LLM-based Framework for Measuring Rhetorical Style](../../ICLR2026/causal_inference/counterfactual_llm-based_framework_for_measuring_rhetorical_style.md)
- [\[NeurIPS 2026\] Causal Discovery Under Hard Selection Bias: A New Robust Score-Matching Approach](https://papernotes.org/NeurIPS2026/causal_inference/causal_discovery_under_hard_selection_bias_a_new_robust_score-matching_approach/)
- [\[ICLR 2026\] On Measuring Influence in Avoiding Undesired Future](../../ICLR2026/causal_inference/on_measuring_influence_in_avoiding_undesired_future.md)
- [\[ICML 2025\] Classifier Reconstruction Through Counterfactual-Aware Wasserstein Prototypes](../../ICML2025/causal_inference/classifier_reconstruction_through_counterfactual-aware_wasserstein_prototypes.md)
- [\[ICCV 2025\] A Visual Leap in CLIP Compositionality Reasoning through Generation of Counterfactual Sets](../../ICCV2025/causal_inference/a_visual_leap_in_clip_compositionality_reasoning_through_gen.md)

</div>

<!-- RELATED:END -->
