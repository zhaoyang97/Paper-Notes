---
title: >-
  [论文解读] Getting Space Right: Agentic Rewards for Image Generation
description: >-
  [ICLR 2027][图像生成][文本到图像生成] 本文针对空间文本到图像生成（T2I）后训练中“域内提升但域外退化”的问题，提出了融合视觉感知工具脚手架与 RLVR 对齐的智能体奖励模型 SpatialCritic，以及基于组合能力图（CCG）的渐进课程强化学习框架，在 SpaRW-Eval 上用 8B 模型达到 95.1% 验证准确率（超过 320B 的 GLM-5.3-Flash），并将 SD3.5-Medium 与 BAGEL 的综合生成均分分别从 78.4 / 83.2 提升至 83.9 / 86.5。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "文本到图像生成"
  - "空间推理"
  - "智能体奖励模型"
  - "强化学习"
  - "课程学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Getting Space Right: Agentic Rewards for Image Generation

**会议**: ICLR 2027  
**arXiv**: [2610.14852](https://arxiv.org/abs/2610.14852)  
**OpenReview**: [https://openreview.net/forum?id=rDGEZVbqqc](https://openreview.net/forum?id=rDGEZVbqqc)  
**领域**: 图像生成  
**关键词**: 文本到图像生成, 空间推理, 智能体奖励模型, 强化学习, 课程学习  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/](https://papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/)  

## 一句话总结
本文针对空间文本到图像生成（T2I）后训练中“域内提升但域外退化”的问题，提出了融合视觉感知工具脚手架与 RLVR 对齐的智能体奖励模型 SpatialCritic，以及基于组合能力图（CCG）的渐进课程强化学习框架，在 SpaRW-Eval 上用 8B 模型达到 95.1% 验证准确率（超过 320B 的 GLM-5.3-Flash），并将 SD3.5-Medium 与 BAGEL 的综合生成均分分别从 78.4 / 83.2 提升至 83.9 / 86.5。

## 研究背景与动机
在文本到图像生成（T2I）的后训练阶段，强化学习（RL）已成为对齐空间一致性的主流范式。已有工作大多聚焦于策略优化算法本身（如 Flow-GRPO、DiffusionNFT、AWM 等），隐含假设在线滚动采样（rollout）天然适合学习且奖励信号足够可靠。然而在空间生成场景下，直接把 GenEval 这类基准提示词和规则打分管线拿来做在线 RL 训练，往往会出现显著的“泛化崩溃”：模型在域内基准上持续涨分，但在开放域外基准上反而一路跌破预训练基线。

这一现象暴露出策略优化之外的两处根本短板。第一是奖励信号在开放世界里既不准确也不鲁棒：基于固定检测器的规则打分在遮挡和复杂几何关系下极易失效；回归式奖励模型把 VLM 当作黑盒特征提取器，难以利用推理与几何深度先验；生成式奖励模型则依赖无视觉锚定的教师推理，同样难以稳定判定遮挡边界、深度先后与朝向等细粒度几何量。第二是滚动样本缺乏由浅入深的组织方式：复用基准提示词往往一上来就要求联合满足多项复杂约束，跳过了计数、位置、深度、拓扑等基础空间能力的建立与组合过渡。

本文从“可验证的视觉证据获取”与“结构化的能力组合演进”两个维度同时切入，让奖励模型像智能体一样在不确定时按需调用专业视觉基础模型，并按能力依赖关系动态编排 RL 训练样本。**核心 idea：构建配备空间感知脚手架并通过 RLVR 对齐的智能体奖励模型 SpatialCritic，再结合基于组合能力图（CCG）的掌握度驱动课程学习，实现开放世界下高可靠、可扩展的空间 T2I 强化学习后训练。**

## 方法详解

### 整体框架
整个框架分为“智能体奖励建模”与“课程引导的 T2I 强化学习”两个紧密衔接的阶段。在前一阶段，SpatialCritic 接收提示词与一对候选图像，通过空间感知脚手架将提示词拆解为原子空间声明，并在存在感知不确定性时动态规划并调用专业视觉工具，再整合观测证据给出偏好裁决；为了消除策略与脚手架之间的失配，作者通过反事实空间扰动构建可验证偏好数据集，并用带 Token 预算惩罚的 RLVR（GRPO）对齐智能体的工具选择与证据整合策略。在后一阶段，训练好的 SpatialCritic 作为在线奖励模型接入 Flow-GRPO，由组合能力图（CCG）根据各空间能力的掌握度动态解锁后续组合任务，并通过周期性复习与针对性补强抑制遗忘和联合约束退化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：提示词与候选图像对"] --> B["空间感知脚手架<br/>声明分解→双路径工具规划→执行→证据整合"]
    C["反事实空间偏好数据集<br/>单约束扰动→多模型渲染→VLM与人工复核"] --> D["基于 RLVR 的智能体-脚手架对齐<br/>结果奖励 + Token 预算惩罚 (GRPO)"]
    B --> D
    D -->|提供在线空间奖励| E["组合能力图与渐进课程学习<br/>CCG 掌握解锁→Flow-GRPO→周期复习与补强"]
    E --> F["输出：空间一致的 T2I 模型"]
```

### 关键设计

**1. 空间感知脚手架：兼顾高频关系标准化验证与开放世界灵活组合**

单纯依赖 VLM 难以精确判断深度排序、遮挡边界与朝向，而像 SpatialReward 那样按任务类别预先写死检测流程的方案又无法适应开放世界里层出不穷的组合关系。为此，SpatialCritic 将模块化视觉感知工具箱（涵盖目标定位 grounding、计数、分割、深度估计、3D 几何、朝向与上下文检查）与结构化技能指南封装为一个空间感知脚手架，并让智能体按四个交互阶段完成验证：声明分解（将提示词拆成原子空间声明并标出候选图间不确定的部分）、工具规划、工具执行与证据整合。

脚手架的核心在于双路径工具规划机制。对于高频且规范的空间关系（例如物体间的深度先后），智能体直接调用标准化技能，按固定的本地工具例程和统一证据解读规则执行，保证稳定与可复用；对于复杂或未曾见过的组合关系（例如要求按特定朝向统计喷泉周围的狗的数量），脚手架则提供带能力描述的开放工具目录，引导智能体自主编排并串行调用多个工具，把定位、朝向估计和计数结果汇总后再做出偏好判断。这种设计在“高频稳健”和“长尾灵活”之间建立了清晰的运行机制。

**2. 反事实空间偏好数据集：用单约束扰动与多级验证构造高纯度偏好监督**

仅有脚手架还不够，未经对齐的 VLM 往往会出现冗余调用、调用失败、工具输出冲突或相似工具混淆等“智能体-脚手架失配”问题。由于不同任务下模型自身能力与工具可靠性差异很大，很难靠人工写死规则解决，必须通过交互式强化学习在可验证偏好数据上自适应对齐。

为兼顾任务多样性与标签准确性，作者在 36 种场景与 13 类空间任务（训练阶段特意留出 3D 姿态用于测试泛化）上构建四阶段反事实数据管线。首先由 DeepSeek-V4-Flash 依据场景与类别约束同时生成无歧义参考提示词和三条反事实替代提示词，每条替代提示词仅违背单一空间约束而保持其余内容不变；接着用独立的 DeepSeek-V4-Flash 复审调用过滤掉不清晰、违背物理常识或违背不明确的文本对；随后用 FLUX.2-dev、Hunyuan-Image-3.0 和 Qwen-Image 对同一对提示词做同源渲染（同对使用同一生成器以避免风格偏差），经 Qwen-VL-235B 图像级核验参考合规性与预期违背，并通过 Best-of-N 选取最高分合规图像作为正样本；最后由人工标注员按相同标准独立复核并丢弃反事实文本，得到只含参考提示词与正负图像对的高置信样本。训练前还进一步筛选无工具基座判断失败的困难样本并进行类别重平衡和去重，最终形成 4,389 对高质量训练集。

**3. 基于 RLVR 的智能体-脚手架对齐：在结果可验证奖励下联合优化准确率与 Token 效率**

在固定脚手架和底层视觉工具的前提下，作者使用可验证奖励强化学习（RLVR）优化 VLM 策略的工具选择、调用时机和证据整合能力。如果只给最终对错奖励，智能体容易陷入过度推理或堆砌无关工具调用，既拖慢在线 RL 奖励计算，又可能被噪声观测干扰。

因此，奖励函数将结果奖励与仅在判断正确时触发的截断 Token 预算惩罚结合起来：

$$\mathcal{R}(\bm{\tau}) = \mathcal{R}_{\mathrm{out}}(\bm{\tau}) + \mathbb{I}[\hat{y}(\bm{\tau}) = y^{\mathrm{gt}}]\,\operatorname{clip}\!\left(\mathcal{R}_{\mathrm{tok}}(\bm{\tau}), -\kappa, 0\right)$$

其中结果奖励在预测正确、错误与格式无效时分别取 $+1$、$-1$ 与 $-1.5$；Token 惩罚定义为 $\mathcal{R}_{\mathrm{tok}}(\bm{\tau}) = -\alpha \max(0, \bm{n}_{\mathrm{tok}} - \bm{n}_0)$，仅统计智能体自身生成的 Token 数（不计输入提示词和工具返回观测），超过免费预算 $\bm{n}_0 = 400$ 后按 $\alpha = 1.25 \times 10^{-3}$ 扣分并受下界 $-\kappa$ 截断。只有在判断正确时才施加效率惩罚，既避免模型为了省 Token 而草率误判，又能促使它精准识别决定性约束、减少无关工具调用并给出更简洁的裁决。

**4. 组合能力图与渐进课程学习：按依赖解锁基础能力并用复习补强防遗忘**

即使拥有准确的 SpatialCritic，如果直接在混合复杂提示词上做 RL，策略依然难以同时学好多个纠缠的空间约束。作者指出，高阶空间任务并非简单的“由易到难”线性序列，而是共享若干基础能力的不同组合——例如多物体布局同时依赖计数、位置与拓扑，而遮挡依赖深度与拓扑，二者共享拓扑基础。据此，论文构造了包含 13 个能力节点的有向无环图——组合能力图（Compositional Capability Graph, CCG），每条有向边表示先修依赖。

在训练调度上，系统对每个能力维护经指数滑动平均平滑后的评估奖励 $\bar{\mathcal{S}}_v$ 及已评估图像数 $n_v$，定义已掌握集合 $\mathcal{M}$ 与达到评估上限仍未达标的兜底集合 $\mathcal{F}$：

$$\mathcal{M} = \bigl\{v \in \mathcal{V} \mid \bar{\mathcal{S}}_v \ge \tau,\; n_v \ge N_{\min}\bigr\},\quad \mathcal{F} = \bigl\{v \in \mathcal{V} \mid v \notin \mathcal{M},\; n_v \ge N_{\max}\bigr\}$$

当某能力 $v$ 的全部先修节点 $\mathcal{P}(v)$ 均落入 $\mathcal{M} \cup \mathcal{F}$ 时即被解锁（$\operatorname{Unlocked}(v) \iff \mathcal{P}(v) \subseteq \mathcal{M} \cup \mathcal{F}$），其中兜底集合 $\mathcal{F}$ 专门用于防止某个难学能力卡死整个课程进度。前向推进之外，课程还引入周期性复习与针对性补强：定期用单项与组合任务重新评估 $\mathcal{M} \cup \mathcal{F}$ 中的能力，一旦某项能力跌破掌握阈值便将其移出 $\mathcal{M}$ 并放入补强集 $\mathcal{C}$，优先针对 $\mathcal{C}$ 施加专项训练，待重新达标后再恢复前向推进。

### 一个完整示例
以论文中一条典型复杂空间验证为例：面对要求核对喷泉周围多只狗朝向与数量的提示词（Fig. 3(b)），SpatialCritic 在声明分解阶段先将提示词拆为对象存在、朝向约束与数量统计，并标出候选图在朝向和计数上的不确定性；由于该关系不属于单一固定模板，脚手架引导智能体通过开放工具目录依次调用定位工具框出喷泉和每只狗的实例、调用朝向工具判断每只狗相对于喷泉的朝向、再汇总满足条件的实例计数，最终整合观测证据给出偏好裁决。在下游课程学习中（Fig. 5），当计数、位置、拓扑与深度四项基础能力均满足 $\bar{\mathcal{S}}_v \ge 0.60$ 且评估量达 $N_{\min} = 200$ 后进入 $\mathcal{M}$，系统自动解锁依赖“计数+位置+拓扑”的布局节点和依赖“拓扑+深度”的遮挡节点；若后续在“计数+位置+遮挡”的联合复习中发现只有计数跌破阈值，则立即形成补强集 $\mathcal{C}=\{\text{Count}\}$ 进行专项回炉训练，修复联合约束下的薄弱环节。

### 损失函数 / 训练策略
SpatialCritic 基于 Qwen3-VL-8B（另在 Qwen3-VL-30B 上验证同款脚手架）在 16 张 GPU 上使用 GRPO 进行 RLVR 微调，训练数据为 4,389 对空间偏好样本；每对随机排序的图像采样 $G$ 条轨迹，使用组内相对奖励优势更新策略，免费 Token 预算 $\bm{n}_0 = 400$、超额惩罚系数 $\alpha = 1.25 \times 10^{-3}$。下游 T2I 后训练在 SD3.5-Medium 与 BAGEL 两个基座上采用 Flow-GRPO，每轮迭代对 24 条提示词各采样 24 张图像，并从每组中评估 4 张以追踪能力掌握度，掌握阈值设为 $\tau = 0.60$、最少评估数 $N_{\min} = 200$。

## 实验关键数据

### 主实验

**表 1：SpaRW-Eval（5,572 对）空间偏好判断准确率（%）对比**

| 模型 | 参数量 | Count | Depth | Orient | Pos-2D | Layout | Occl | 3D-Pose (留出) | Overall↑ |
|------|--------|-------|-------|--------|--------|--------|------|----------------|----------|
| CLIP | 0.4B | 84.4 | 52.8 | 62.0 | 50.6 | 66.7 | 63.1 | 76.5 | 75.3 |
| HPSv2 | 1.0B | 90.8 | 67.6 | 72.8 | 46.8 | 76.0 | 52.3 | 75.4 | 83.1 |
| UnifiedReward | 7B | 89.9 | 63.9 | 71.7 | 57.0 | 81.3 | 66.2 | 87.1 | 85.7 |
| SpatialScore | 7B | 92.7 | 76.9 | 84.8 | 86.1 | 90.7 | 80.0 | 61.7 | 87.5 |
| Qwen3-VL-8B | 8B | 85.3 | 58.3 | 67.4 | 48.1 | 81.3 | 67.7 | 91.0 | 84.9 |
| Qwen3-VL-30B | 30B | 92.7 | 84.3 | 78.3 | 69.6 | 85.3 | 80.0 | 94.4 | 93.7 |
| GLM-5.3-Flash | 320B | 99.1 | 87.0 | 92.4 | 74.7 | 94.7 | 86.2 | 97.0 | 94.5 |
| Gemini 3.8 Flash (闭源) | — | 98.2 | 91.7 | 87.0 | 97.5 | 94.7 | 87.7 | 97.4 | 96.7 |
| **SpatialCritic (w/ AHA)** | **8B** | **98.2** | **90.7** | **85.9** | **81.0** | **94.7** | **81.5** | **95.6** | **95.1** |
| **SpatialCritic** | **30B** | **95.4** | **88.0** | **90.2** | **91.1** | **90.7** | **78.5** | **95.9** | **95.5** |

**表 2：奖励引导的 T2I RL 后训练结果对比（TIIF-Bench / UniGenBench++ / SpatialGenEval 与偏好分）**

| 基座与方法 | 奖励来源 | TIIF (BR / AR / RR) | UniGen++ (2D / 3D) | SpatialGenEval (Basic / Spatial) | IR / PS / HPS | Avg↑ |
|------------|----------|---------------------|--------------------|----------------------------------|---------------|------|
| SD3.5-Medium (base) | — | 82.2 / 77.6 / 68.0 | 82.9 / 81.4 | 92.0 / 65.0 | 0.740 / 0.851 / 0.283 | 78.4 |
| w/ Flow-GRPO | GenEval | 57.8 / 53.7 / 45.4 | 43.6 / 38.7 | 75.9 / 48.1 | -1.317 / 0.727 / 0.162 | 51.9 |
| w/ Flow-GRPO | SpatialReward | 81.3 / 80.1 / 69.6 | 76.2 / 77.3 | 92.6 / 65.0 | 0.451 / 0.823 / 0.259 | 77.4 |
| w/ Flow-GRPO | SpatialScore | 83.4 / 80.9 / 69.4 | 92.1 / 78.7 | 93.7 / 67.3 | 0.885 / 0.857 / 0.306 | 80.8 |
| w/ DiffusionNFT | GenEval-2 | 85.1 / 83.7 / 73.4 | 89.0 / 82.8 | 94.0 / 68.3 | 0.588 / 0.823 / 0.271 | 82.3 |
| **w/ Flow-GRPO (CL)** | **SpatialCritic** | **86.2 / 83.9 / 74.1** | **93.3 / 85.3** | **95.0 / 69.5** | **0.908 / 0.857 / 0.305** | **83.9** |
| BAGEL (base) | — | 86.4 / 82.5 / 73.8 | 91.8 / 82.8 | 94.2 / 70.9 | 0.753 / 0.855 / 0.283 | 83.2 |
| w/ Flow-GRPO | GenEval | 85.0 / 78.4 / 72.4 | 88.0 / 77.3 | 78.9 / 62.3 | 0.666 / 0.832 / 0.268 | 77.5 |
| w/ DiffusionNFT | GenEval-2 | 87.6 / 80.7 / 77.3 | 90.6 / 87.3 | 92.2 / 70.0 | 0.764 / 0.826 / 0.257 | 83.7 |
| **w/ Flow-GRPO (CL)** | **SpatialCritic** | **88.3 / 83.9 / 77.1** | **94.6 / 89.3** | **94.7 / 77.8** | **0.802 / 0.913 / 0.298** | **86.5** |

### 消融实验

| 配置 / 对比维度 | 关键指标 | 说明 |
|----------------|----------|------|
| Qwen3-VL-8B（无脚手架） | SpaRW-Eval 84.9% | 基座 VLM 直接判断，Depth (58.3%) 与 Pos-2D (48.1%) 较弱 |
| SpatialCritic 8B（仅加脚手架，w/o AHA） | SpaRW-Eval 92.9% | 引入空间感知脚手架带来 +8.0 个百分点提升（相对 +9.4%） |
| SpatialCritic 8B（完整，w/ AHA） | SpaRW-Eval 95.1% | RLVR 对齐再涨 +2.2 个百分点（相对基座 +12.0%），案例中 Token 由 67 降至 49、归一化延迟由 1.000 降至 0.653 |
| SD3.5-Medium + SpatialCritic（w/o CL） | Avg 81.9 / Spatial 67.0% | 仅用 GenEval-2 提示词（不含规则问题）做无课程 RL，均分低于 DiffusionNFT+GenEval-2 (82.3) |
| SD3.5-Medium + SpatialCritic（w/ CL） | Avg 83.9 / Spatial 69.5% | 加入 CCG 课程学习后均分 +2.0、SpatialGenEval Spatial +2.5% |
| BAGEL + SpatialCritic（w/o CL） | Avg 83.7 / Spatial 73.1% | 无课程 RL 仅比基座 (83.2) 小幅提升 +0.5 |
| BAGEL + SpatialCritic（w/ CL） | Avg 86.5 / Spatial 77.8% | 加入 CCG 课程学习后均分 +2.8、SpatialGenEval Spatial +4.7% |

### 关键发现
- **脚手架与 RLVR 对齐形成互补增益**：在 SpaRW-Eval 上，仅引入空间感知脚手架就让 8B 基座从 84.9% 跃升至 92.9%，而 RLVR 智能体-脚手架对齐（AHA）进一步将其推至 95.1%，以 40 倍更小的参数规模超过 320B 的 GLM-5.3-Flash（94.5%）；同时在训练阶段完全留出的 3D-Pose 类别上也从 91.0% 涨至 95.6%，说明工具组合能力具备跨类别泛化性。
- **Best-of-N 采样验证奖励质量**：在 SD3.5-Medium 的 Best-of-N 筛选实验中，SpatialCritic 取得 74.44% 综合准确率，高于 GLM-5.3-Flash（71.76%）和无筛选基线（70.76%），在 10 个维度中有 9 个排第一，尤其是 5 个几何与空间维度全面领先（其中 Position 达 73.33%，显著高于最强基线的 67.64%）。
- **仅靠好奖励不足以稳定超越，课程学习是释放收益的关键**：直接用 SpatialCritic 配合无课程提示词做 Flow-GRPO，在 SD3.5-Medium（81.9）和 BAGEL（83.7）上都未能全面领先；加入 CCG 渐进课程与复习补强后，两套基座才在指令遵循、语义对齐、空间准确率和人类偏好指标（IR/PS/HPS）上实现全面跃升，同时彻底避免了 GenEval 规则奖励导致的严重域外崩溃（SD3.5-Medium 用 GenEval 奖励时均分从 78.4 暴跌至 51.9）。

## 亮点与洞察
- **把奖励模型做成“可对齐的工具使用智能体”**：不同于传统黑盒打分器或静态工具管线，论文把高频技能固化与开放目录动态规划结合进脚手架，再用 RLVR 让模型自己学会何时调工具、调哪个、怎么综合证据。这一设计不仅让 8B 模型越级击败 320B 大模型，还把“减少冗余调用”直接写进条件 Token 惩罚里，兼顾精度与在线 RL 延迟。
- **精准定位空间 RL 泛化崩溃的双重根因**：论文没有继续卷策略优化公式，而是指出“坏奖励 + 无序复杂 rollout”才是域外退化的主因，并用实验清晰展示了“只有好奖励（w/o CL）仍不够，必须配能力图课程”的协同效应。
- **CCG 与条件 Token 惩罚具备直接迁移价值**：用有向无环图刻画共享基础能力的组合依赖，并配套兜底解锁与周期复习补强，可直接迁移到视频生成时序物理对齐、GUI 操作智能体或复杂多步代码生成等具有显式能力依赖的后训练任务中；“仅在结果正确时施加效率惩罚”的 RLVR 奖励范式同样适用于各类工具增强推理模型。

## 局限与展望
- **工具配置固定与容错未验证**：作者在 Limitations 中坦承，当前评估基于固定的视觉工具集，尚未验证当底层感知工具升级、替换或出现临时调用失败、输出缺失时，已对齐策略的跨工具迁移能力与降级兜底鲁棒性。
- **数据与评估对大模型的依赖**：反事实偏好数据构建依赖多款生成模型和 Qwen-VL-235B 过滤，虽经人工复核，但仍可能携带生成器偏置；同时下游生成评测依赖 Qwen3-VL-235B 作为自动裁判，若补充人工盲测对比会更具说服力。
- **在线工具调用的吞吐与延迟开销**：虽然 Token 预算惩罚压缩了推理长度，但在线 RL 每轮需调用外部视觉基础模型，在大规模扩展 rollout 吞吐时的系统调度与异步缓存优化值得进一步探索。

## 相关工作与启发
- **vs SpatialReward (Zhou et al., 2026b)**：两者都引入专业视觉检测器来锚定细粒度空间验证，但 SpatialReward 按任务类别在观测前就固定好验证例程，难以覆盖开放世界的新组合；本文把证据获取学习为逐声明的动态决策，并经 RLVR 联合优化准确率与调用效率，在 SD3.5-Medium 后训练上将均分从 77.4 提升至 83.9。
- **vs SpatialScore (Tang et al., 2026) 与 UnifiedReward (Wang et al., 2025c)**：后者属于端到端回归/多维打分奖励模型，把 VLM 当作静态特征提取器，面对深度排序、遮挡与未见 3D 姿态容易失真（SpatialScore 在 3D-Pose 上仅 61.7%）；SpatialCritic 借助外部几何工具和推理整合在 SpaRW-Eval 上高出 7.6 个百分点（95.1% vs 87.5%）。
- **vs Flow-GRPO / DiffusionNFT + GenEval-2**：已有扩散 RL 工作主攻策略更新与规则奖励，但在无课程编排下容易过拟合基准提示词或陷入联合约束瓶颈；本文在标准 Flow-GRPO 上叠加 SpatialCritic 与 CCG 课程，不改策略优化器核心即在两套主流架构上取得显著超越。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将智能体工具脚手架、RLVR 对齐与组合能力图课程有机结合，精准切中空间 T2I 后训练中被忽视的奖励可靠性与 rollout 组织问题。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5,572 对偏好评测、Best-of-N 筛选与双架构（SD3.5-Medium、BAGEL）多基准 RL 后训练，消融与案例分析完整扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链路清晰，从“域内涨、域外跌”的反直觉现象自然引出双模块设计，图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 8B 工具增强奖励模型越级击败 320B 基线的范式与 CCG 课程调度对多模态生成后训练具有很强的工程与研究复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Getting it Right: Improving Spatial Consistency in Text-to-Image Models](../../ECCV2024/image_generation/getting_it_right_improving_spatial_consistency_in_text-to-image_models.md)
- [\[ICLR 2027\] WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing](weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an.md)
- [\[CVPR 2026\] Self-Corrected Image Generation with Explainable Latent Rewards](../../CVPR2026/image_generation/self-corrected_image_generation_with_explainable_latent_rewards.md)
- [\[NeurIPS 2026\] Gen-Searcher: Reinforcing Agentic Search for Image Generation](../../NeurIPS2026/image_generation/gen-searcher_reinforcing_agentic_search_for_image_generation.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
