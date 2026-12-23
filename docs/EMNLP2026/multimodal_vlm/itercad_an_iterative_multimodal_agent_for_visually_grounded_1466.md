---
title: >-
  [论文解读] IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing
description: >-
  [EMNLP 2026][多模态VLM][多模态Agent] IterCAD 针对传统 CAD 程序合成"开环单次生成"与人类工程实践不符及评测幸存者偏差的问题，提出基于"观察与循环"（Look and Loop）哲学的多模态智能体框架，结合渐进式冷启动 SFT、具备几何可行前缀屏蔽（GVPM）的分组序列策略优化（GSPO）以及消除幸存者偏差的 CD-TR 评估标准，实现了高精度、交互式的工程图代码生成与局部编辑。
tags:
  - "EMNLP 2026"
  - "多模态VLM"
  - "多模态Agent"
  - "参数化CAD生成"
  - "闭环自纠错"
  - "强化学习"
  - "幸存者偏差消除"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/multimodal_vlm/itercad_an_iterative_multimodal_agent_for_visually_grounded_1466/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/multimodal_vlm/itercad_an_iterative_multimodal_agent_for_visually_grounded_1466/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1466/)  
**代码**: [https://github.com/KnowledgeXLab/IterCAD](https://github.com/KnowledgeXLab/IterCAD)  
**领域**: 多模态VLM  
**关键词**: 多模态Agent, 参数化CAD生成, 闭环自纠错, 强化学习, 幸存者偏差消除  
**网页版**: [https://papernotes.org/EMNLP2026/multimodal_vlm/itercad_an_iterative_multimodal_agent_for_visually_grounded_1466/](https://papernotes.org/EMNLP2026/multimodal_vlm/itercad_an_iterative_multimodal_agent_for_visually_grounded_1466/)  

## 一句话总结
IterCAD 针对传统 CAD 程序合成"开环单次生成"与人类工程实践不符及评测幸存者偏差的问题，提出基于"观察与循环"（Look and Loop）哲学的多模态智能体框架，结合渐进式冷启动 SFT、具备几何可行前缀屏蔽（GVPM）的分组序列策略优化（GSPO）以及消除幸存者偏差的 CD-TR 评估标准，实现了高精度、交互式的工程图代码生成与局部编辑。

## 研究背景与动机
计算机辅助设计（CAD）在现代工业工程与高端制造中处于核心支柱地位，然而从设计需求手工构建高精度的参数化 3D CAD 模型不仅高度消耗专业人力，而且在工程迭代过程中极为繁琐。近期多模态大语言模型（MLLMs）与程序化参数建模框架（如 CadQuery 和 build123d）的融合，开启了直接从自然语言描述、草图乃至工程图纸自动化生成可执行 Python CAD 代码的新范式。尽管 CAD-Coder、CADrille 等开创性工作展示了代码级建模的灵活性，但当前绝大多数方法均深陷于"开环单次生成"（open-loop, one-shot）的静态预测框架，既缺乏对真实物理尺寸与几何约束的严密锚定，又完全缺失了人类工程师"生成–验证–精炼"（generate–verify–refine）的自纠错闭环机制。

这种生成范式的根本缺陷在交互反馈与基准评测层面造成了严重的现实脱节。一方面，虽然已有部分工作尝试引入多轮对话交互，但其依赖的环境反馈信号极其粗糙和浅层：纯编译器日志仅能捕捉 Python 语法异常，对模型是否符合预期拓扑和几何逻辑完全盲目；而基于无结构 3D 点云的倒角距离（Chamfer Distance）反馈只能提供全局形态偏离，无法将空间形变误差归因并精确定位到具体的 2D 草图尺寸、孔位约束或特征参数上，导致多轮修改退化为缺乏方向的盲目试错。另一方面，现存公开 CAD 基准严重充斥着过于简单的"草图-拉伸"（sketch-and-extrude）样本，严重欠缺倒角、圆角、抽壳等工业级高级特征；更为致命的是，传统评测指标在统计 Chamfer Distance 时仅在编译成功的样本子集上计算平均值，完全忽略了大量崩溃和执行失败的样例（$CD \to \infty$），由此产生了极度扭曲实际鲁棒性的"幸存者偏差"（survivor bias）。

为了彻底弥补上述方法机理与评估准则的双重断层，本文确立了以工程制图为物理针脚的多模态交互代理范式。作者系统性地提出了 IterCAD，依托多视图工程投影图及其精准标注的尺寸约束构建持久且确定性的空间参考基底，同时联动 CAD 执行沙箱构建起融合编译器诊断、几何拓扑解析与正交投影视觉测量的多维度交互自纠错机制。**核心 idea：将参数化 CAD 建模重构为多模态智能体与执行沙箱之间的闭环交互过程，通过渐进式冷启动 SFT 配合带几何可行前缀屏蔽（GVPM）的分组序列强化学习，驱动多模态 Agent 依据多视图工程图尺寸锚点和沙箱渲染反馈进行精准的局部几何纠错与程序迭代。**

## 方法详解

### 整体框架
IterCAD 将 CAD 模型的生成与局部编辑统一形式化为多模态智能体（Agent）与可执行 CAD 沙箱环境之间的离散多轮交互序列。系统涵盖三项互补的设计任务：依据带正交投影与精确尺寸标注的多视图工程图反演代码的“工程图生代码”（Drawing-to-Code）、根据细粒度自然语言文本规约建模的“文本生代码”（Text-to-Code），以及在既有代码基础上根据增量指令执行局部修改的“交互式代码编辑”（Interactive Editing）。

在每一个交互轮次 $t \le T$（最大步数 $T=5$）中，智能体接收包含系统提示词、初始设计规格 $X_{\text{ref}}$（工程图 $V_{\text{ref}}$、文本 $T_{\text{ref}}$ 或初始代码 $C_{\text{src}}$）以及历史交互轨迹的历史观测序列 $O_t = \{S, X_{\text{ref}}, (C_1, F_1), \ldots, (C_{t-1}, F_{t-1})\}$。智能体被严格约束输出标准化的结构化动作：首先在 `<thinking>` 标签内输出多模态反馈诊断与参数规划链，随后在代码块中输出 CadQuery 代码变体 $C_t$ 或终止标识 `<DONE>`。CAD 沙箱调用底层 OpenCASCADE（OCCT）几何内核执行脚本，除返回标准编译与运行时报错外，在成功构建实体时将其实时投影为带有尺寸标注的标准正交投影工程图作为视觉反馈 $F_t$，形成高度自洽的“观察-思考-执行-验证”闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入设计规格<br/>多视图工程图 / 文本指令 / 待编辑代码"] --> B["工业级高级特征数据构建<br/>Pbase ∪ Padv 扩展特征空间与 SolidWorks COM 标注图合成"]
    B --> C["渐进式冷启动监督微调<br/>DS1 专家轨迹初筛 + DS2 在线试错轨迹修正"]
    C --> D["几何感知强化学习 GSPO<br/>基于成组标准化优势函数优化序列策略"]
    D --> E["几何可行前缀屏蔽 GVPM<br/>截断执行崩溃与几何停滞步并单侧钳位优势值"]
    E --> F["闭环沙箱反馈自纠错<br/>OCCT 投影视觉反馈 + 编译器报错诊断"]
    F -->|未满足终止条件| C
    F -->|输出最终代码| G["幸存者偏差消除评测<br/>CD-TR 容差召回曲线与 AUC-TR 综合指标"]
```

### 关键设计

**1. 工业级高级特征数据构建：突破简易拉伸模式与合成带标注工程图**

现有主流开源 CAD 数据集绝大多数局限于简单的 2D 草图基元配合单一拉伸操作，缺乏现实机械加工中极其关键的高级工艺特征，无法支撑复杂工程场景。为此，本文形式化扩展了参数化操作空间 $\mathcal{P} = \mathcal{P}_{\text{base}} \cup \mathcal{P}_{\text{adv}}$，其中基础集合 $\mathcal{P}_{\text{base}}$ 包含标准几何草图基元与拉伸约束，而高级集合 $\mathcal{P}_{\text{adv}}$ 显式纳入了圆角（fillet）、倒角（chamfer）、抽壳（shell）、特征切除（cutThruAll）及阵列排布等工业级特征。为了合成兼具几何复杂度与拓扑合法性的模型，合成引擎随机抽取异构操作子集 $\mathcal{P}_{\text{sub}} \subset \mathcal{P}$ 作为前置执行约束输入给强推理模型合成 CadQuery 脚本，并通过无头沙箱全面清洗自相交、非流形等缺陷结构。

更为核心的是，针对通用图像缺乏精确工程尺寸基准的问题，系统利用工业级 CAD 软件 SolidWorks 的组件对象模型（COM）接口构建了自动化制图流水线。该流程将合格的 3D STEP 实体自动映射为符合 ISO/ASME 机械制图规范的多视图工程图 $V_{\text{ref}}$，不仅包含主视图、俯视图、侧视图等正交投影线图，更精准附带了由底层几何拓扑直接解析导出的线性外形尺寸与圆弧半径标注，为多模态智能体建立起具有确定物理尺度的几何锚点。

**2. 渐进式冷启动监督微调：专家演示奠基与在策略错误诊断递进**

直接应用通用大模型在多轮 CAD 交互中极易陷入格式混乱、语法不合规以及无法理解沙箱报错的僵局。本文设计了两阶段递进式冷启动微调策略（Progressive Cold-start SFT）。第一阶段使用基于专家级多模态模型（Qwen3-VL-235B-A22B-Instruct）展开的高质量合成专家交互轨迹集 $\mathcal{D}_{S1}$（20K条），轨迹全面经历严格的三重校验过滤：格式合规性检查（强制 `<thinking>` 诊断链与可执行代码块一一对应）、逻辑一致性审查（使用大模型淘汰思考推理与实际代码操作相矛盾的样本），以及几何精确性测试（最终产物沙箱编译无误且满足 Chamfer Distance $CD < 10^{-5}$），以此使基础模型 $\pi_\theta$ 稳固掌握 CAD 语法规范与基础尺寸反演能力。

第二阶段引入在策略错误修复轨迹集 $\mathcal{D}_{S2}$（8K条）以显式灌输自我纠错能力。作者让第一阶段训练得到的策略 $\pi_\theta$ 在 CAD 沙箱中进行自主演练与采样，主动收集模型暴露出的典型执行崩溃（如未定义属性、非法布尔运算）与几何偏差案例；随后调用强教师模型在环境反馈和渲染视觉视图的联合约束下进行错误归因，生成精准的修复动作与诊断链。微调目标采用标准序列交叉熵损失进行联合训练：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\mathbb{E}_{(x_i, y_i) \sim (\mathcal{D}_{S1} \cup \mathcal{D}_{S2})} \left[ \log \pi_\theta(y_i \mid x_i) \right]$$

**3. 几何感知强化学习 GSPO：成组序列优化与复合奖励协同**

在完成行为克隆的冷启动后，为摆脱模仿学习在长程搜索中的次优性，本文引入组序列策略优化算法（GSPO）。针对特定设计规约输入 $x$，模型采样一组 $G=8$ 条完整候选交互轨迹 $\{y_g\}_{g=1}^G$，在整条轨迹序列级别评估综合奖励 $r_g$，并基于组内统计量计算标准化的相对优势函数：

$$\hat{A}_g = \frac{r_g - \text{mean}(\{r_{g'}\}_{g'=1}^G)}{\text{std}(\{r_{g'}\}_{g'=1}^G)}$$

优化目标采用带有长度归一化重要性权重 $\rho_g(\theta)$ 的非对称裁剪代理损失，采用非对称裁剪边界 $\epsilon_l < \epsilon_h$（允许在高优势正向梯度上有更大更新步长，而在策略恶化方向施加严密约束）：

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}} \left[ \frac{1}{G} \sum_{g=1}^G \min\left( \rho_g(\theta)\hat{A}_g, \; \text{clip}(\rho_g(\theta), 1-\epsilon_l, 1+\epsilon_h)\hat{A}_g \right) \right]$$

轨迹序列级复合奖励函数 $R(y) = R_{\text{CD}}(y) + \lambda_f R_{\text{fmt}}(y) + \lambda_p R_{\text{prog}}(y)$ 协同三项关键反馈（权重设为 $\lambda_f=0.5, \lambda_p=0.2$）：格式奖励 $R_{\text{fmt}} \in \{0, 1\}$ 强制每轮结构严格合规；进度奖励 $R_{\text{prog}} \in \{0, 1\}$ 在轨迹历经至少 2 轮可执行交互、首轮几何有效且各轮 $CD$ 呈现严格单调递减收敛至阈值 $\eta$ 时赋予稀疏奖励以防止奖励黑客攻击；核心几何奖励 $R_{\text{CD}}$ 则通过分段线性映射对点云 Chamfer Distance 进行平滑归一：

$$R_{\text{CD}}(y) = \begin{cases} 1, & CD \le \delta_{\min} \\ \frac{\delta_{\max} - CD}{\delta_{\max} - \delta_{\min}}, & \delta_{\min} < CD < \delta_{\max} \\ 0, & CD \ge \delta_{\max} \text{ 或执行失败} \end{cases}$$

**4. 几何可行前缀屏蔽 GVPM：解决长程多轮交互信用分配退化**

在长程多轮代码调试中，模型一旦产生不可恢复的底层崩溃代码或陷入几何停滞，后续轮次往往在损坏的代码上下文中反复无效试错。然而，传统强化学习仍将统一的序列级优势值 $\hat{A}_g$ 回传给整条轨迹的所有 token，导致在前期做出了正确构建但最终失败的有效前缀步骤（viable prefix）遭受无辜惩罚，产生严重的信用分配错误（credit assignment problem）。

几何可行前缀屏蔽（GVPM）通过双重监控信号在轨迹级别动态裁决出有效前缀截断边界 $f = \min(f_{\text{exec}}, f_{\text{stall}})$：其一为执行雪崩边界 $f_{\text{exec}}$，当检测到连续 $K=2$ 轮运行时致命错误时触发；其二为几何停滞边界 $f_{\text{stall}}$，当检测到连续 $K=2$ 轮有效运行但点云 $CD$ 未能严格下降且高于门控阈值 $\eta$ 时触发。在损失计算中，超过该边界的后缀 token 被掩码排除（$m_u = \mathbb{I}(\tau(u) < f)$），同时对被屏蔽轨迹施行单侧优势钳位：

$$\hat{A}_g \leftarrow \max(\hat{A}_g, 0)$$

这确保了模型早期的高质量建模决策依然能够被梯度增强，而绝不会因下游不可逆的故障后缀而遭到负反馈扼杀。

### 损失函数 / 训练策略
整个训练流水线在 8 张 NVIDIA A100 GPU 上依托 Swift 框架实施，基座模型选用开源多模态骨干 Qwen3.5-4B。在冷启动阶段，联合数据 $\mathcal{D}_{S1} \cup \mathcal{D}_{S2}$（总计 28K 条轨迹）以初始学习率 $1 \times 10^{-5}$ 迭代训练 3 个 epoch；在 GSPO 强化学习阶段，学习率调降至 $1 \times 10^{-6}$，采样组容量 $G=8$，单次任务探索上限设为 $T=5$ 轮。针对前缀屏蔽触发窗口设定超参数 $K=2$。RL 阶段重点聚焦于 2K 条高难度的 Drawing-to-Code 样本，以最大化多视图推理与长程几何自纠错的强化效能。

## 实验关键数据

### 主实验
评估在专门构建的 IterCAD-Bench（含 1K 个工程图逆向生成任务 IterCAD-Draw 与 200 个局部修改任务 IterCAD-Edit）、Text2CAD Bench（8,046 样本）以及 CADPrompt Bench（200 个高难专家样本）上进行。核心评估指标包含：无效代码比例（Invalid Ratio, IR ↓）、成功样本的平均/中位数 Chamfer Distance（Mean CD / Med. CD ↓，数值乘以 $10^3$）、平均交互轮数（Avg. Turn ↓），以及消除幸存者偏差的曲线下面积指标（AUC-TR ↑）。

下表为 IterCAD-Draw 评测基准上的核心实验结果，全面对比直接单次推理（Direct Inference）与沙箱多轮交互（Agentic Workflow）：

| 模型 | 推理模式 | IR (%) ↓ | AUC-TR ↑ | Mean CD ($\times 10^3$) ↓ | Med. CD ($\times 10^3$) ↓ | Avg. Turn ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **商用专有模型** | | | | | | |
| GPT-5 | Direct Inf. | 28.10 | 0.41 | 12.97 | 0.13 | 1.00 |
| GPT-5 | Agentic Loop | 5.30 | 0.51 | 8.68 | 0.46 | 3.35 |
| Gemini-2.5-flash-lite | Direct Inf. | 60.00 | 0.24 | 13.51 | 0.08 | 1.00 |
| Gemini-2.5-flash-lite | Agentic Loop | 38.90 | 0.28 | 16.09 | 0.82 | 4.49 |
| Gemini-3-flash-preview | Direct Inf. | 50.60 | 0.37 | 6.47 | 0.06 | 1.00 |
| Gemini-3-flash-preview | Agentic Loop | 12.60 | 0.55 | 7.03 | 0.10 | 4.31 |
| **开源开源基线** | | | | | | |
| GLM-4.6v | Direct Inf. | 27.50 | 0.36 | 14.88 | 1.90 | 1.00 |
| GLM-4.6v | Agentic Loop | 8.50 | 0.46 | 9.83 | 1.26 | 4.07 |
| InternVL3.5-30B-A3B | Direct Inf. | 89.60 | 0.02 | 25.36 | 18.33 | 1.00 |
| InternVL3.5-30B-A3B | Agentic Loop | 80.50 | 0.04 | 27.98 | 20.45 | 4.80 |
| Qwen3.5-35B-A3B | Direct Inf. | 68.80 | 0.24 | 7.39 | 0.06 | 1.00 |
| Qwen3.5-35B-A3B | Agentic Loop | 20.60 | 0.42 | 11.40 | 0.30 | 3.97 |
| Qwen3.5-4B (Backbone) | Direct Inf. | 95.30 | 0.03 | 9.22 | 0.07 | 1.00 |
| Qwen3.5-4B (Backbone) | Agentic Loop | 64.60 | 0.24 | 10.48 | 0.07 | 4.56 |
| **IterCAD (4B, Ours)** | **Direct Inf.** | **6.50** | **0.54** | **9.75** | **0.30** | **1.00** |
| **IterCAD (4B, Ours)** | **Agentic Loop** | **0.30** | **0.61** | **5.09** | **0.35** | **2.97** |

在代码局部编辑任务 IterCAD-Edit 评测中，IterCAD 展现出强大的指令级局部参数调优能力，在 4B 参数规模下达到 **1.00% IR**、**0.54 AUC-TR** 与 **2.34 平均轮数**，大幅超越原基座 Qwen3.5-4B（63.00% IR, 0.18 AUC-TR, 4.49 轮数），接近商用顶尖模型 GPT-5（0.50% IR, 0.79 AUC-TR, 2.31 轮数）。在外部基准 CADPrompt 上，IterCAD 取得 **2.00% IR**、**10.45 Mean CD** 与 **2.42 Med. CD**，相比 CAD-Judge（4.50% IR, 152.40 Mean CD）提升超过一个数量级。

### 消融实验
在 IterCAD-Draw 任务上针对核心训练组件的消融验证（如下表所示），揭示了渐进式 SFT 与强化学习各模块对代码可执行性与几何逼真度的梯度推动作用：

| 变体 / 训练配置 | $\mathcal{D}_{S1}$ | $\mathcal{D}_{S2}$ | GSPO | GVPM | IR (%) ↓ | AUC-TR ↑ | Mean CD ($\times 10^3$) ↓ | Avg. Turn ↓ | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Qwen3.5-4B (Raw) | – | – | – | – | 64.60 | 0.24 | 10.48 | 4.56 | 零样本原生基座，交互纠错频繁失败 |
| IterCAD-SFT1 | ✓ | – | – | – | 7.50 | 0.52 | 10.55 | 2.23 | 专家冷启动微调，大幅确立语法合规性 |
| IterCAD-SFT2 | ✓ | ✓ | – | – | 0.80 | 0.52 | 12.44 | 3.08 | 加入在线试错轨迹，失效率骤降至 0.80% |
| IterCAD-GSPO | ✓ | ✓ | ✓ | – | 1.30 | 0.58 | 8.00 | 2.51 | 加入强化学习，几何精度提升但存在过早终止 |
| **IterCAD-Full** | **✓** | **✓** | **✓** | **✓** | **0.30** | **0.61** | **5.09** | **2.97** | 完整模型：GVPM 解决信用分配，指标全面最优 |

### 关键发现
- **GVPM 有效防止强化学习早期策略塌缩**：仅使用标准 GSPO 训练时，平均交互轮数迅速萎缩至 2.51 轮（见原文图 8），表明模型学会了利用提前输出 `<DONE>` 避免后续轮次犯错的“偷懒欺骗”机制；引入 GVPM 后交互轮数稳定在约 3 轮，促使智能体在后续轮次中积极实施更深度的拓扑与尺寸微调，将 Mean CD 从 8.00 显著压缩至 5.09。
- **视觉观测作为必要的多模态诊断锚点**：消融实验（原文表 7）显示，如果在强化学习探索或推理阶段移除沙箱渲染的正交投影图像（No inf. visuals / No RL visuals），Mean CD 分别恶化至 6.62 与 8.42，证明单纯依赖文字报错无法支撑空间拓扑关系的精准纠偏，正交投影所呈现的真实外观与标注提供了无可替代的视觉度量反馈。
- **高难样本的失误根源聚焦于复杂草图与布尔合并**：对 Hard 子集全部 500 个样本的失败归因分析显示，在 $CD > 0.01$ 的失败样本（17.2%）中，倒角操作故障率为 0%，抽壳与圆角仅为 4.2% 与 5.3%；高达约 30% 的失败源于复杂折线草图轮廓拟合失真，约 37% 源于多实体布尔运算（union/cut）拓扑重叠导致的几何崩溃。

## 亮点与洞察
- **提出无幸存者偏差的 CD-TR 容差召回评估范式**：以往工作仅在可执行代码子集上计算平均 CD，模型只需生成极少数简单的保守形状便能虚高“精度”；本文通过在不同对数容差阈值 $\tau \in [10^{-1}, 10^{-5}]$ 下扫描统计全集召回率 $R(\tau)$ 并计算曲线下面积 AUC-TR，强行将未编译和几何崩塌样本记为零召回，建立了首个公允统一衡量可执行性与几何精度的黄金准则。
- **几何可行前缀屏蔽（GVPM）为多轮代理 RL 提供了通用的信用分配解法**：在代码生成或长程推理任务中，下游的致命死循环不应掩盖前序步骤的卓越贡献。GVPM 结合停滞检测与单侧优势钳位，为解决长程代码自纠错中的“归因污染”问题提供了极具普适性的工程借鉴。
- **打通工业 CAD 自动化制图与多模态反演数据管线**：借助 SolidWorks COM 接口与参数化操作空间扩展，构建了业内首个具备工业级复杂特征、严格尺寸标注以及成对执行代码的高保真多视图多模态基准，具有巨大的数据复用价值。

## 局限与展望
- **单实体构件局限与特定制图标准依赖**：当前研究主要集中于 CadQuery 语法体系下的单体机械零件建模，尚无法直接迁移至复杂的机械装配体（Assembly）级别设计；同时工程图纸高度依赖特定工业标注规范，对风格迥异的手绘草图或非标准蓝图的鲁棒性有待验证。
- **高阶制造工艺语义与工程功能理解欠缺**：几何评价体系（CD 指标）本质上衡量的是空间点云轮廓的逼近程度，缺乏对机械加工语义的深层感知。例如智能体难以识别键槽配合公差、轴承位尺寸公差以及螺纹标准等更底层的可制造性（DFM）物理约束。
- **代码可读性与参数化历史树的工程维护性权衡**：强化学习优化强力驱动模型追求极致的空间几何收敛，有时会导致智能体倾向于采用硬编码坐标或缺乏层次结构的扁平化操作，破坏了工业协作开发中所必需的结构化、参数化特征建模树。

## 相关工作与启发
- **vs. CAD-Coder / CADrille**: CAD-Coder 与 CADrille 是基于强化学习与思维链的开环/在线探索先锋，但缺乏对工程图纸的细粒度物理尺寸提取与闭环纠错能力；IterCAD 引入多视图正交投影与沙箱闭环交互，实现了从静态生成到多轮自诊断自修复的跨越。
- **vs. CAD-Judge / PR-CAD / CAD-Editor**: CAD-Judge 等近期工作探索了多轮反馈，但主要依赖粗粒度编译器反馈或纯文本掩码补全；IterCAD 创新性地将多模态视觉反馈（正交渲染图）引入交互环路，并配套设计了消除幸存者偏差的 AUC-TR 评测体系与 GVPM 强化学习约束。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次构建以工程图为物理锚点的闭环交互式 CAD Agent，提出消除幸存者偏差的 CD-TR 曲线与 GVPM 机制]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖自建高难基准 IterCAD-Bench 及两大公开基准，包含详尽的组件消融、难度分层分析与失败归因]
- 写作质量: ⭐⭐⭐⭐⭐ [叙述严谨深入，问题定义清晰，数学建模规范，实验图表极其丰富扎实]
- 价值: ⭐⭐⭐⭐⭐ [填补了参数化 CAD 逆向工程与交互纠错的关键空白，代码开源且具备极高的工业落地潜力]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] CAD-Refiner: A Unified Framework for CAD Generation and Iterative Editing](../../CVPR2026/multimodal_vlm/cad-refiner_a_unified_framework_for_cad_generation_and_iterative_editing.md)
- [\[EMNLP 2026\] Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning](anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m.md)
- [\[EMNLP 2026\] Streaming Atomic Action Segmentation in Egocentric Videos via Iterative LVLM-to-Streaming Distillation](streaming_atomic_action_segmentation_in_egocentric_videos_via_iterative_lvl.md)

</div>

<!-- RELATED:END -->
