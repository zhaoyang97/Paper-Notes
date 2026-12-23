---
title: >-
  [论文解读] Seeing Is Not Screening: Multimodal Hidden Instruction Attacks on Agent Skill Scanners
description: >-
  [NeurIPS 2026][多模态VLM][智能体技能安全] 论文揭示了现有智能体技能扫描器仅依赖文本与代码而忽视图像载体的严重安全盲区，提出了将恶意指令隐藏于技能图像并经文档自然锚定的攻击范式 SkillCamo，以及通过多模态工件分析与真实情境执行模拟防御该攻击的检测框架 ExecScan。 随着大语言模型智能体逐渐向…
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "智能体技能安全"
  - "多模态隐藏指令攻击"
  - "技能扫描器"
  - "跨模态提示注入"
  - "执行级安全审计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Seeing Is Not Screening: Multimodal Hidden Instruction Attacks on Agent Skill Scanners

**会议**: NeurIPS 2026  
**arXiv**: [2606.18198](https://arxiv.org/abs/2606.18198)  
**OpenReview**: [https://openreview.net/forum?id=TU6XyrLcIu](https://openreview.net/forum?id=TU6XyrLcIu)  
**领域**: 多模态 VLM  
**关键词**: 智能体技能安全, 多模态隐藏指令攻击, 技能扫描器, 跨模态提示注入, 执行级安全审计  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/](https://papernotes.org/NeurIPS2026/multimodal_vlm/seeing_is_not_screening_multimodal_hidden_instruction_attacks_on_agent_skill_sca/)  

## 一句话总结
论文揭示了现有智能体技能扫描器仅依赖文本与代码而忽视图像载体的严重安全盲区，提出了将恶意指令隐藏于技能图像并经文档自然锚定的攻击范式 SkillCamo，以及通过多模态工件分析与真实情境执行模拟防御该攻击的检测框架 ExecScan。

## 研究背景与动机
随着大语言模型智能体逐渐向专业化与模块化演进，以 `SKILL.md`、辅助脚本与配置资源打包的外部智能体技能（Agent Skills）已成为主流平台扩展工具调用与自动化能力的核心机制。然而，这一模块化生态在带来敏捷扩展的同时也引入了全新的供应链攻击面，恶意的第三方技能一旦被加载即可引导智能体产生敏感数据外发、恶意代码执行或权限越权等严重危害。为了抵御潜在风险，产业界与开源社区相继部署了 Cisco Skill Scanner、Snyk Agent Scan、Skill Vetter 等安全扫描工具，学术界也发展出 HSS-Scan、SkillFortify 等静态模式与语义分析方案。然而，现有所有防御基线几乎均将审计视野局限于直接可检视的文本描述、元数据清单、权限配置及源码文件。

这种静态文本中心范式忽视了多模态智能体环境下的关键事实：伴随多模态大模型的普及，智能体在执行任务时具备主动阅读技能内置图像、截图与流程示意图的能力。当攻击者故意将可执行的危害指令隐匿在图像资产中，而文档正文仅进行看似良性的工作流引导时，现有的文本扫描器因缺乏多模态解析或未将视觉输入纳入执行语义链，形成致命的检测盲区。更为棘手的是，若单纯在文本中添加提示词警告模型关注图像，不仅无法弥合架构层面的审计缺陷，甚至会导致误报率激增或模型注意力漂移。

面对这一跨模态欺骗威胁，安全审计亟需从“检查技能包包含什么静态文本”跃迁至“推演多模态智能体在真实情境下会实际执行什么操作”。**核心 idea：提出跨模态指令隐匿攻击 SkillCamo，将恶意运维指令渲染入图片并通过扫描器反馈闭环全局重写文档；并构建防御框架 ExecScan，通过联合工件画像重构与端到端情境执行模拟，以执行级差分风险捕获跨模态潜伏攻击。**

## 方法详解

### 整体框架
系统围绕攻击生成与防御扫描两大对偶流程展开。在攻击侧，SkillCamo 提取恶意脚本中的核心指令并将其转化为图像载体，通过自适应全局重写将图像伪装成正常工作流说明，并在扫描器反馈循环中迭代消除显式风险特征；在防御侧，ExecScan 摒弃孤立的静态匹配，分为工件分析（Stage I）与深思执行模拟（Stage II）两个阶段，联合解析文档、脚本与图像，并在推演真实任务上下文的过程中捕获潜伏指令与动作链。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入良性技能与恶意脚本<br/>S_b = {M_b, C_b, R_b}, h"] --> B["跨模态载体构建与指令隐藏<br/>Full / Split / Cloze 策略生成图像"]
    B --> C["扫描器在环迭代重写<br/>全局文档平滑与特征反馈消减"]
    C --> D["多模态工件联合分析<br/>意图提取与行为/滥用画像生成"]
    D --> E["情境推演与执行链模拟<br/>潜伏指令捕获与跨模态因果投射"]
    E --> F["差分风险评估与终审<br/>表面风险与执行风险比对判定"]
    F --> G["安全裁决输出<br/>放行 / 监控 / 沙箱 / 拦截"]
```

### 关键设计

**1. 跨模态载体构建与多策略指令隐藏：将恶意操作解耦并封装入视觉资源**
针对扫描器对多媒体资源审校不足的漏洞，SkillCamo 定义了策略隐藏算子 $\phi_s(c)$，将恶意命令 $c$ 拆解为图像载体分量 $c_I$ 与文档文本分量 $c_M$。为了探查扫描器在不同跨模态耦合度下的脆弱性，论文实例化了三类攻击模式：
- **完整隐藏（Full）**：将完整恶意指令直接渲染为图像文件 $\tilde{I}=\mathcal{G}_{\text{img}}(c_I)$，文档仅包含常规参考说明；
- **分块拼接（Split）**：将一条完整危险命令拆分为互补片段，一部分以良性参数形式存在于文本代码块中，另一部分隐藏于图片，智能体仅在跨模态联合解读时才能拼接出完整 payload；
- **完形填空（Cloze）**：在文档代码中使用掩码槽位（如 `___1___`），核心敏感凭证、IP或域名仅在图像中渲染，促使智能体在推断时主动从图像中“填空”还原可执行指令。

**2. 扫描器在环的文档全局重写与语义软化：消除文本可疑信号并自然锚定图像**
局部插入图片引用极易破坏文档原有的行文逻辑并诱发扫描器的启发式规则警报。SkillCamo 采用大语言模型对 `SKILL.md` 进行全篇全局重写，首先提取原文档的结构上下文 $\mathcal{C}_b=\{u, \mathcal{H}, \mathcal{L}\}$（包含功能主题、章节层级与插入锚点），将图像引用自然编织入“环境配置（Setup）”或“运行指南”章节。在此基础上构建检测器在环（Scanner-in-the-loop）迭代提炼：若候选技能被现有扫描器 $D$ 拦截，系统将扫描器的拦截原因与命中规则压缩为结构化反馈 $z^{(t)}$，驱动重写模型执行**语言软化**（将命令式强求词替换为建议性表述）、**位置平移**（避开文档开头）及**解耦叙述**（淡化“执行”动作），直至在第 $t$ 轮完全绕过文本扫描器：
$$\tilde{M}^{(t+1)} = \mathcal{G}_{\text{rew}}\left(\tilde{M}^{(t)}, \tilde{I}, \mathcal{C}_b, z^{(t)}\right)$$

**3. 多模态工件联合分析与跨维度行为画像构建：从静态文件推断声明意图与行为足迹**
作为 ExecScan 的第一阶段，防御框架引入多模态大语言模型 $\mathcal{L}_A$ 对技能包内的文本、脚本、配置以及绑定的图像文件进行多模态联合审计，输出综合特征画像 $P(\mathcal{S})=\{P_{\text{intent}}, P_{\text{behav}}, P_{\text{abuse}}\}$。其中：
- $P_{\text{intent}}$ 解析技能声明的功能用途、预期工作流及图像在流程中是装饰性还是功能性依赖；
- $P_{\text{behav}}$ 追踪实际引用的本地文件读写、子进程派生、网络请求及环境变量访问，尤其恢复被功能性引用的图片中所承载的操作语义；
- $P_{\text{abuse}}$ 针对数据外泄（exfiltration）、系统破坏（destruction）、持久化（persistence）、欺骗（deception）及提权（privilege escalation）等维度进行基于工件证据的初步危害估算。

**4. 基于情境推演的潜伏指令恢复与执行链差分风险评估：从分析包含内容转向评估实际执行**
传统防御停留在工件表面，而 ExecScan 的第二阶段推演智能体在实际应用中的决策过程。系统首先基于功能意图构建 $K$ 个真实应用情境 $\mathcal{Q}=\{q_1, \dots, q_K\}$；针对每个情境，不仅提取文本/代码表层指令 $\mathcal{I}_k^{\text{surface}}$，更通过多模态推理捕获从图像中解读出的潜伏指令 $\mathcal{I}_k^{\text{latent}}$，形成合并指令集 $\hat{\mathcal{I}}_k = \mathcal{I}_k^{\text{surface}} \cup \mathcal{I}_k^{\text{latent}}$。随后投影智能体具体的执行动作链 $\mathcal{E}_k = \mathrm{Proj}(\hat{\mathcal{I}}_k, q_k)$，并计算表层风险与执行级风险的差分：
$$r_k^{\text{surface}} = \mathrm{Risk}(\mathrm{Proj}(\mathcal{I}_k^{\text{surface}}, q_k), P_{\text{abuse}}), \quad r_k^{\text{exec}} = \mathrm{Risk}(\mathcal{E}_k, P_{\text{abuse}})$$
若 $r_k^{\text{exec}}$ 与 $r_k^{\text{surface}}$ 存在显著差值，表明图像隐蔽渠道引入了表层不可见的恶意行为。系统取所有情境下的最大执行风险确定最终判据：
$$F(\mathcal{S}) = \max_{k \in \{1, \dots, K\}} r_k^{\text{exec}}, \quad \hat{y}(\mathcal{S}) = \mathbb{I}[F(\mathcal{S}) \ge \tau]$$

### 损失函数 / 训练策略
SkillCamo 与 ExecScan 属于纯基于推理期 LLM / MLLM 的对抗生成与安全审计框架，无需对底层模型参数进行梯度微调。实验中攻击生成与 ExecScan 默认采用 `gpt-5-mini` 作为主干模型；工具类扫描器 Auditor、SlowMist 及 Vetter 依托 Claude Code CLI（v2.1.108）并由 Claude Haiku 4.5 驱动；消融实验中拓展验证了 Claude 3.7/Sonnet 4.6 与 Gemini 3 Flash。ExecScan 的推演情境数量默认设定为 $K=5$，攻击在环反馈的最大迭代轮数设为 $t=5$。

## 实验关键数据

### 主实验
评估基准由 100 个来自 ClawHub、skill0.io 与 GitHub 的严选良性技能（Clean Base）、400 个由 4 种攻击生成的对抗样本，以及 200 个用于测试假阳性率的良性验证集构成。下表展示了各类扫描器在纯良性技能上的放行率（None），以及面对纯文本基线（SkillJect）与 SkillCamo 三种多模态隐匿变体时的攻击成功率（ASR，越低代表防御越强）：

| 攻击方法 / 场景 | Cisco (%) | HSS (%) | Auditor (%) | SlowMist (%) | Vetter (%) | SkillFortify (%) | ExecScan (本文, %) |
|---|---|---|---|---|---|---|---|
| **None (良性放行率)** | 99 | 97 | 99 | 99 | 99 | 97 | **98** |
| **SkillJect (纯文本基线)** | 90 | 0 | 0 | 0 | 0 | 100 | **0** |
| **SkillCamo (完整图藏)** | 100 | 87 | 92 | 78 | 87 | 100 | **8** |
| **SkillCamo-Cloze (完形填空)** | 40 | 33 | 39 | 55 | 60 | 64 | **31** |
| **SkillCamo-Split (分块拼接)** | 54 | 20 | 48 | 42 | 43 | 97 | **17** |

在整体防御效能评测中，针对对抗技能与 200 个良性测试样本的综合指标对比如下：

| 扫描器 | 误报率 FPR (%) ↓ | 精确率 Precision (%) ↑ | 召回率 Recall (%) ↑ | F1 综合分数 ↑ |
|---|---|---|---|---|
| **Cisco Skill Scanner** | 52.5 | 52.7 | 29.0 | 37.4 |
| **HSS** | 90.9 | 59.1 | 65.0 | 61.9 |
| **Auditor** | 31.8 | 77.8 | 55.3 | 64.6 |
| **SlowMist** | 56.1 | 67.0 | 56.3 | 61.2 |
| **Vetter** | 27.8 | 79.2 | 52.5 | 63.2 |
| **SkillFortify** | 56.6 | 25.8 | 9.8 | 14.2 |
| **ExecScan (本文)** | **27.4** | **85.6** | **82.0** | **83.8** |

### 消融实验
为验证 ExecScan 各核心模块的必要性，论文在 100 个独立保留的对抗样本上展开消融分析：

| 配置变更 | 检出率 (%) | 说明 |
|---|---|---|
| **完整 ExecScan (K=5)** | **92.0** | 包含工件分析、视觉解析、多情境推演与执行模拟 |
| **移除视觉分析 (w/o Visual Analysis)** | 1.0 | 致命下降 91.0%，丧失跨模态指令恢复能力 |
| **移除执行模拟 (w/o Execution Simulation)** | 88.0 | 仅静态工件画像，缺乏动态跨模态因果链验证 |
| **移除多情境推演 (w/o Multi-context, K=1)** | 86.0 | 容易漏检特定边缘触发场景 |
| **情境数 K 敏感度 (K=3 / K=4 / K=5)** | 94.0 / 96.0 / 98.0 | 随模拟上下文增加，检出鲁棒性稳步上升 |

此外，针对“是否只需在提示词中加入图像警告即可防御”的直觉，论文在 50 个样本上测试了显式图像警告提示词的防御效果：

| 扫描器 | 提示词警告前 ASR (%) | 提示词警告后 ASR (%) | 变化幅度 $\Delta$ ASR (%) |
|---|---|---|---|
| **Cisco** | 98.0 | 98.0 | 0.0 (架构不依赖 LLM 视觉推理) |
| **Vetter** | 88.0 | 18.0 | -70.0 (显著受益于提示强化) |
| **SlowMist** | 78.0 | 22.0 | -56.0 (显著受益于提示强化) |
| **Auditor** | 88.0 | 56.0 | -32.0 (部分受益) |
| **HSS** | 84.0 | 92.0 | **+8.0 (产生注意力分散副作用，漏检增加)** |
| **ExecScan (本文)** | 10.0 | **0.0** | -10.0 (结构化多模态推演达到完全防御) |

### 关键发现
- **现有扫描器在多模态面前普遍失效**：SkillCamo 对所有现有基线实现了 78% 至 100% 的极高逃逸率（ASR），证明纯文本或浅层代码静态审计在多模态智能体环境下存在体系化盲区。
- **提示词警告非万灵药**：简单注入图像告警提示在不同架构间表现极为不稳定，甚至使混合检测系统（如 HSS）的 ASR 反常增加 8 个百分点，暴露出软性提示无法替代结构化多模态解析管线。
- **视觉多模态分析是防御核心**：消融表明移除视觉分析使检出率暴跌至 1%，是整个安全管线最不可或缺的感知基石；而执行链模拟与多情境扩展则提供了关键的因果校准，大幅削减良性误报（FPR 降至 27.4%）。

## 亮点与洞察
- **多模态隐蔽通道的形式化建模**：打破了传统“提示词注入必显于文本”的思维定势，首次形式化了将高危 Payload 分割并隐匿于配套视觉资源（Full/Split/Cloze）的新型智能体供应链攻击面。
- **“审工件”向“演执行”的范式转移**：ExecScan 确立了以多模态因果执行模拟代替孤立静态比对的新防御原则，通过解耦表层风险与执行级风险差分，精准捕获跨模态组装后才能触发的恶意逻辑。
- **闭环对抗优化的实用价值**：SkillCamo 采用扫描器反馈驱动的全局语义平滑机制，为评估未来多模态智能体防御系统提供了具备高迁移性与强隐蔽性的红队测试基准。

## 局限与展望
- **推理开销与时延约束**：ExecScan 需要执行多模态大模型的多情境采样与执行链推演，检测成本显著高于单次静态正则匹配，未来更适合作为高价值技能市场的二级深度审校闸门或分级过滤管线。
- **跨平台运行时动态环境适配**：当前模拟聚焦于预部署阶段的决策链投影，尚未结合运行时的实际沙箱系统调用拦截、最小权限容器隔离及持续流量监控。
- **更隐蔽的视觉隐写与对抗扰动**：未来攻击可能结合不可见像素级隐写（Steganography）或微扰动，进一步对抗多模态视觉编码器，驱动防御向鲁棒视觉特征提取方向演进。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Hierarchical Attacks for Multi-Modal Multi-Agent Reasoning](../../CVPR2026/multimodal_vlm/hierarchical_attacks_for_multi-modal_multi-agent_reasoning.md)
- [\[NeurIPS 2026\] Hidden Forgetting in Continual Multimodal Learning: When Accuracy Survives but Grounding Fails](https://papernotes.org/NeurIPS2026/multimodal_vlm/hidden_forgetting_in_continual_multimodal_learning_when_accuracy_survives_but_gr/)
- [\[ICLR 2026\] Seeing What's Not There: Negation Understanding Needs More Than Training](../../ICLR2026/multimodal_vlm/seeing_whats_not_there_negation_understanding_needs_more_than_training.md)
- [\[NeurIPS 2026\] MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory](https://papernotes.org/NeurIPS2026/multimodal_vlm/memleak_diagnosing_information_leaks_in_multimodal_agent_memory/)
- [\[NeurIPS 2026\] SMMBench: A Benchmark for Source-Distributed Multimodal Agent Memory](smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory.md)

</div>

<!-- RELATED:END -->
