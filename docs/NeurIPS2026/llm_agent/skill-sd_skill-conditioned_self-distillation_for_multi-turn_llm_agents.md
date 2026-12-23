---
title: >-
  [论文解读] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][多轮智能体] 针对多轮大模型智能体在稀疏奖励下探索低效、多解任务难以提供固定特权监督的问题，Skill-SD 将智能体自身交互轨迹异步提炼为高层技能并仅提供给动态同步的教师模型，借助推导出的重要性加权反向 KL 散度损失实现无偏 token 级自蒸馏，在保持学生端零检索依赖的同时大幅提升规划与工具调用性能。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多轮智能体"
  - "自我蒸馏"
  - "强化学习"
  - "GRPO"
  - "特权信息"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2604.10674](https://arxiv.org/abs/2604.10674)  
**代码**: [https://skill-sd.github.io](https://skill-sd.github.io)  
**领域**: 大语言模型智能体  
**关键词**: 多轮智能体, 自我蒸馏, 强化学习, GRPO, 特权信息  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/](https://papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/)  

## 一句话总结
针对多轮大模型智能体在稀疏奖励下探索低效、多解任务难以提供固定特权监督的问题，Skill-SD 将智能体自身交互轨迹异步提炼为高层技能并仅提供给动态同步的教师模型，借助推导出的重要性加权反向 KL 散度损失实现无偏 token 级自蒸馏，在保持学生端零检索依赖的同时大幅提升规划与工具调用性能。

## 研究背景与动机
强化学习（RL）已成为多轮交互式大语言模型（LLM）智能体后训练的主流范式。借助 Group Relative Policy Optimization (GRPO) 等免 Critic 算法，智能体通过 ReAct 范式交替进行推理与工具调用，在 API 操控、网页导航与顺序规划等长程任务中展现出卓越能力。然而，长程多轮交互环境中的反馈信号往往极度稀疏且延迟，环境通常仅在轨迹终点返回二值化的成败奖励。这种稀疏信号无法为智能体交互过程中成百上千个具体的动作与推理 token 提供逐 token 的密集指导，使得强化学习在长程探索中样本效率低下。

同策略自蒸馏（OPSD）虽然能借助具备特权信息的教师模型提供密集的逐 token 监督，且无需引入额外的独立大模型，但在拓展至多轮智能体任务时面临两大本质困境。一方面，智能体多轮任务与答案唯一的数学或代码推理截然不同，通常存在大量且多样的有效解路径（例如在 AppWorld 中调用不同 API 组合均可完成任务）。若像传统蒸馏那样强制教师基于某一条固定真实轨迹进行监督，将严重扼杀学生的策略探索空间；反之，若在测试时依赖外部经验检索，又会带来沉重的检索负担与行为分布漂移。另一方面，跨 Prompt 的自蒸馏使教师与学生共享网络权重却处于不同的输入分布下，直接耦合策略梯度与蒸馏目标极易引发训练崩溃；同时，若采用固定的冻结教师，教师能力会随着学生的进步而相对落后，进而提供退化的错误引导。

本文的切入角度是：多轮智能体真正需要的特权信息并非单一固定的动作轨迹，而是对成功规律、失败陷阱与高层工作流的抽象总结；且这种特权信息应严格局限于训练阶段的教师端。**核心 idea：将智能体历史交互轨迹提炼为高层自然语言技能作为教师独享的动态特权信息，学生在纯净提示下执行同策略探索，并通过推导的重要性加权反向 KL 散度损失消除分布偏移引发的梯度偏差，使学生将教师指导内化为自身策略参数。**

## 方法详解

### 整体框架
Skill-SD 的整体管线围绕「同策略学生探索、异步技能沉淀、双流前向重打分、加权联合更新」四个核心阶段构建。在每一轮训练迭代中，学生模型在无任何技能注入的纯任务提示下与多轮环境交互生成轨迹，并获得任务级环境奖励；交互完成的轨迹被异步送入轻量分析器提炼成结构化自然语言技能，沉淀至基于 UCB 索引的技能库中。在参数更新阶段，训练框架对学生生成的同一批轨迹分别在学生视角（纯任务 Prompt）与技能增强的教师视角（Prompt 拼接 UCB 检索的技能）下进行前向计算，得到两组动作 token 对数概率；最后，GRPO 损失根据轨迹级奖励优势确定宏观优化方向，而重要性加权自蒸馏（SDL）损失则提供精细到 token 级别的无偏微观概率重分配。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入 x<br/>无技能纯净 Prompt"] --> B["学生端同策略采样<br/>Group 轨迹生成 + 环境奖励"]
    B --> C["异步技能归纳与 UCB 维护<br/>提炼成功/失败/工作流三元组"]
    B --> D["跨 Prompt 双流对数概率重评估<br/>纯净学生流 vs 技能增强教师流"]
    C -->|动态 UCB 检索技能 S(x)| D
    D --> E["重要性加权反向 KL 蒸馏损失<br/>消除跨分布采样的 token 梯度偏差"]
    D --> F["学生中心化 GRPO 策略梯度<br/>非对称截断 + 组内奖励优势计算"]
    E --> G["联合目标多任务梯度更新<br/>动态同步教师权重至最新学生"]
    F --> G
```

### 关键设计

**1. 技能作为教师独享的动态特权信息：解耦高层经验与学生探索**
直接向智能体输入 Prompt 中插入历史经验往往会导致严重的过拟合与评估期分布不匹配：智能体在训练时依赖丰富线索生成轨迹，而在测试期剥离提示或检索未命中时性能便断崖式下跌。Skill-SD 借鉴特权学习理论，将经验提炼为三元组技能 $e = (e_{\text{success}}, e_{\text{mistake}}, e_{\text{workflow}})$，分别总结以往尝试中哪些操作奏效、踩了哪些陷阱以及应当遵循的高层工作流。至关重要的是，该技能 $S(x)$ 仅在重打分阶段拼接到教师模型的输入端 $x \oplus S(x)$，学生模型在采样与推理时始终面向纯净的任务描述 $x$。为了在历史技能库中平衡探索与利用，系统采用 UCB 准则进行任务内技能索引：
$$\mathrm{score}(e) = \bar{r}(e) + c\sqrt{\frac{\ln N_{\text{ucb}}}{n(e)}}$$
其中未被选择过的崭新技能享有最高优先级（$n(e)=0$ 时强制优先选取）。这种设计使得教师拥有更加丰富、精准的动作概率分布，但并不规定僵硬的单一动作路径，使学生既能汲取高层策略精髓，又保持了自主探索多样化解题路径的能力。

**2. 重要性加权反向 KL 蒸馏损失：纠正跨 Prompt 采样的逐 token 梯度偏差**
在同策略自蒸馏中，轨迹是由旧学生策略在纯净 Prompt 下采样的，而教师模型是在包含技能的丰富 Prompt 下打分。由于 Prompt 存在显著差异，两者的 token 预测分布必然存在固有偏移。近期理论表明，直接对常用的 $k_3$ 散度估计量 $k_3(\ell) = e^{-\ell} - 1 + \ell$ 进行反向传播时，会产生具有偏差的梯度更新方向。为此，Skill-SD 推导出了匹配真实采样分布的重要性加权自蒸馏损失（SDL）：
$$\mathcal{L}_{\text{SDL}}(\theta) = \frac{1}{N}\sum_{i=1}^{G}\sum_{t=1}^{T_{i}}\rho_{i,t}^{\text{on}}\left(e^{-\ell_{i,t}} - 1 + \ell_{i,t}\right)$$
式中 $\ell_{i,t} = \log\pi_{\theta}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t}) - \log\pi_{\bar{\theta}}^{\text{tea}}(y_{i,t}\mid x, S(x), y_{i,<t})$ 为当前学生相对于特权教师的对数概率差，而权重 $\rho_{i,t}^{\text{on}} = \frac{\pi_{\theta}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t})}{\operatorname{sg}(\pi_{\theta_{\text{old}}}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t}))}$ 严格采用停止梯度的旧学生采样概率作为分母。论文在理论上严格证明了当目标形式为 $\nabla_\theta(\rho_t^\mu \cdot k_3(\ell_t))$ 时，其逐 token 梯度展开精确化简为 $\rho_t^\mu \cdot s_\theta(y_t) \cdot \ell_t$，在采样分布下的数学期望严格等于真实的逆向 KL 散度梯度 $\nabla_\theta D_{\mathrm{KL}}(q_\theta \parallel p)$。这保证了在跨 Prompt 条件下 token 级监督的数学正确性。

**3. 教师动态参数同步与双尺度联合优化：避免早熟崩溃与能力停滞**
在长程交互学习中，若让教师生成轨迹（Off-policy 采样），学生与教师的策略分布差异会随训练迅速放大，导致重要性权重方差爆炸并造成训练崩溃；而若采用静态冻结的初始模型作为教师，随着学生能力的快速攀升，冻结教师给出的指导信号会逐渐变成陈旧乃至错误的阻力。Skill-SD 确立了「学生同策略采样 + 教师动态迭代同步」的协同演进机制：教师网络参数 $\bar{\theta}$ 在每次迭代开始时与最新的学生网络 $\theta$ 保持同步，使得特权指导随着基础基座理解能力的增强而水涨船高。在总体损失构建上，将宏观任务奖励与微观 token 引导结合：
$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + \lambda\mathcal{L}_{\text{SDL}}(\theta)$$
其中 $\mathcal{L}_{\text{GRPO}}$ 负责基于组内奖励优势判断「整条轨迹是否值得强化」，采用非对称截断区间防止熵崩溃；$\mathcal{L}_{\text{SDL}}$ 则通过极小的系数（实验设定 $\lambda=0.001$）对入选轨迹内部的概率质量进行平滑调整。当学生与教师在某 token 上达成一致（$\ell_t=0$）时，蒸馏梯度自动归零，呈现天然的自阻尼特性。

### 损失函数 / 训练策略
在训练具体实现上，系统基于 verl 框架搭建，采用 Token-In-Token-Out (TITO) 交互模式绕开多轮对话模板可能带来的 token ID 切分不一致隐患。所有损失均在有效动作 token 维度执行 token-mean 归约。RL 部分使用 DAPO 风格的非对称截断边界（$\varepsilon_l=0.2, \varepsilon_h=0.28$）；采样组大小 $G=4$，学习率设为 $1\times 10^{-6}$，优化器为 AdamW。外部技能提炼请求由辅助模型 Seed1.8 完全异步处理，不阻塞主干 rollout 与反向传播计算流。

## 实验关键数据

### 主实验
在代表高复杂度真实 API 工具链调用的 AppWorld 和具有极高不可逆惩罚与空间长程规划特性的 Sokoban 两大基准上，以 Qwen3-4B-Instruct-2507 为底座进行评测。实验报告准确率（Acc.，Pass@1）与测试用例完成率（Comp.）：

| 基准环境 | 评估指标 | Base Model | Vanilla OPD | Vanilla GRPO | Skill-Aug. GRPO | Skill-SD (本文) | 相对GRPO提升 |
|---------|---------|------------|-------------|--------------|-----------------|-----------------|-------------|
| **AppWorld** | 准确率 (Acc. %) | 8.8 | 22.8 | 50.9 | 42.1 | **64.9** | **+14.0%** |
| | 完成率 (Comp. %) | 39.1 | 59.7 | 76.3 | 76.1 | **84.9** | **+8.6%** |
| **Sokoban** | 准确率 (Acc. %) | 12.5 | 21.9 | 51.6 | 20.3 | **62.5** | **+10.9%** |
| | 完成率 (Comp. %) | 32.0 | 37.5 | 68.8 | 37.5 | **71.1** | **+2.3%** |
| **平均指标** | 准确率 (Acc. %) | 10.6 | 22.4 | 51.2 | 31.2 | **63.7** | **+12.5%** |
| | 完成率 (Comp. %) | 35.6 | 48.6 | 72.5 | 56.8 | **78.0** | **+5.5%** |

### 消融实验
针对轨迹采样源（学生同策略 On-policy vs 教师异策略 Off-policy）与教师参数更新机制（动态同步 Dynamic vs 初始冻结 Frozen）的核心机制消融：

| 采样策略 (Rollout) | 教师更新方式 (Teacher) | AppWorld Acc. (%) | AppWorld Comp. (%) | Sokoban Acc. (%) | Sokoban Comp. (%) | 平均 Acc. (%) | 说明 |
|-------------------|----------------------|-------------------|--------------------|------------------|-------------------|--------------|------|
| **On-policy (学生)** | **Dynamic (动态)** | **64.9** | **84.9** | **62.5** | **71.1** | **63.7** | **Skill-SD 完整设计** |
| On-policy (学生) | Frozen (冻结) | 49.1 (-15.8) | 79.0 (-5.9) | 50.0 (-12.5) | 63.3 (-7.8) | 49.6 (-14.1) | 训练稳定但收敛至较低平台 |
| Off-policy (教师)* | Frozen (冻结) | 45.6 (-19.3) | 78.8 (-6.1) | 12.5 (-50.0) | 31.3 (-39.8) | 29.1 (-34.6) | 训中期崩塌 (汇报崩塌前峰值) |
| Off-policy (教师)* | Dynamic (动态) | 42.1 (-22.8) | 76.5 (-8.4) | 10.9 (-51.6) | 32.0 (-39.1) | 26.5 (-37.2) | 训中期崩塌 (汇报崩塌前峰值) |

### 关键发现
- **直接将技能注入学生 Prompt 极其有害**：Skill-Augmented GRPO 在 AppWorld 上虽然训练集拟合很快，但验证集准确率由 Vanilla GRPO 的 50.9% 骤跌至 42.1%；在不可逆规划任务 Sokoban 上更是从 51.6% 暴跌至 20.3%，证明直接把经验塞给学生会严重干扰空间逻辑推理并导致评估期分布外泛化失败。
- **异策略教师采样引发灾难性崩溃**：所有由教师主导采样的 Off-policy 实验均在训练中盘出现灾难性崩溃。在推箱子这类不可逆任务中，分布偏差会导致单步推错直接死锁，准确率暴跌至 10.9%~12.5%（基本等同于完全未经过微调的底座水平），证明学生自主同策略探索是自蒸馏稳定的前提。
- **蒸馏强度存在清晰的偏置-方差权衡**：系数超参扫描表明 $\lambda=0.001$ 取得最佳泛化平衡；若设为 $\lambda=0.01$，蒸馏约束过强破坏了 RL 探索，而过小的 $\lambda=0.0005$ 则无法提供足够的稠密监督。

## 亮点与洞察
- **特权信息的「训练期享用、测试期隐形」设计哲学**：该工作最精巧的洞察在于明确了在多轮交互任务中，经验应当「指导教师而非喂给学生」，将经验注入转化为类似 System 2 向 System 1 编译的隐式参数内化过程，彻底摆脱了传统 Agent 框架在测试期对向量检索或长期上下文记忆库的脆弱依赖。
- **严谨的跨 Prompt 散度梯度纠偏**：澄清了强化学习与蒸馏中 $k_3$ 估计值无偏与梯度估计有偏的理论本质，推导出的 $\rho^\mu \cdot k_3$ 重要性加权形式优雅地消除了 Prompt 不一致带来的分布比率偏差，构成了自演化算法的底层数学闭环。
- **自阻尼特性的自然正则化**：SDL 梯度与对数概率差 $\ell_t$ 直接成正比，当学生逐步学会教师的推理逻辑后差异缩减，蒸馏梯度自然衰减至零，使模型在训练后期完全由高精度的真实环境奖励主导收敛。

## 局限与展望
- **技能检索机制仍处初步阶段**：目前采用轻量级的单任务 UCB Bandit 进行技能抽取，虽然避免了引入复杂模型，但当交互场景极其庞大、任务库扩增至成千上万时，缺乏跨任务的语义泛化匹配能力。
- **采样级别蒸馏的信息瓶颈**：当前仅对学生生成的特定 token 计算对数概率差，未保留完整词表的 Logits 分布，在长程序列中虽极大地节省了显存开销，但相比 Top-K 或软标签蒸馏可能损失了细粒度的暗知识。
- **依赖外部大模型提炼反思质量**：技能的质量强依赖于异步摘要模型（如 Seed1.8）的总结归纳能力，若摘要存在幻觉或归纳出错误归因，可能会在短期内误导教师分布。

## 相关工作与启发
- **vs Vanilla OPD (On-Policy Distillation)**: OPD 仅依靠无奖励的逆向 KL 散度拉扯，在多轮复杂交互中完全失效（准确率仅 ~22%）；Skill-SD 证明了必须以环境真实胜负奖励为锚点，自蒸馏只能作为局部 credit assignment 的辅助加速器。
- **vs Reflexion / ExpeL / Agent-R**: 此类经验型 Agent 将反思直接拼接在推理 Prompt 中，在测试时依赖实时检索且容易受到输入扰动与过拟合冲击；Skill-SD 将经验转移至训练期教师端，学生测试时零提示开销、零额外检索依赖。
- **vs SDPO / SDR**: 既有自蒸馏工作多局限于数学或代码生成等答案确定型单轮任务；Skill-SD 成功拓展至具有多样有效解空间与不可逆动态特性的多轮多应用复杂 Agent 环境。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙提出将高层技能作为教师独享的动态特权信息，并给出跨 Prompt 自蒸馏的无偏梯度理论。
- 实验充分度: ⭐⭐⭐⭐⭐ 兼顾真实 API 交互 (AppWorld) 与不可逆逻辑规划 (Sokoban)，消融实验直指关键机理与崩溃根因。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述深刻，数学推导完备，实验图表极其清晰有说服力。
- 价值: ⭐⭐⭐⭐⭐ 为解决长程 Agent 探索低效与检索依赖开辟了兼具理论完备性与工程实用性的新路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] ECHO: Terminal Agents Learn World Models for Free](echo_terminal_agents_learn_world_models_for_free.md)

</div>

<!-- RELATED:END -->
