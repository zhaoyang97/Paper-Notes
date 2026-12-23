---
title: >-
  [论文解读] OpenWebRL: Demystifying Online Multi-turn Reinforcement Learning for Visual Web Agents
description: >-
  [NeurIPS 2026][LLM Agent][网页智能体] 提出了首个面向真实动态网页端到端训练视觉网页智能体的全开源在线多轮强化学习框架 OpenWebRL，仅依靠 412 条热启动轨迹和 2.2K 在线探索任务，便驱动 4B 紧凑模型在三大在线网页基准上大幅超越现有开源 SOTA 并比肩顶级闭源系统。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "网页智能体"
  - "在线强化学习"
  - "视觉多模态智能体"
  - "多轮 GRPO"
  - "真实网页导航"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OpenWebRL: Demystifying Online Multi-turn Reinforcement Learning for Visual Web Agents

**会议**: NeurIPS 2026  
**arXiv**: [2606.02031](https://arxiv.org/abs/2606.02031)  
**OpenReview**: [https://openreview.net/forum?id=ZNrLliM4V4](https://openreview.net/forum?id=ZNrLliM4V4)  
**代码**: [https://openwebrl.github.io](https://openwebrl.github.io)  
**领域**: LLM Agent  
**关键词**: 网页智能体, 在线强化学习, 视觉多模态智能体, 多轮 GRPO, 真实网页导航  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a/](https://papernotes.org/NeurIPS2026/llm_agent/openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a/)  

## 一句话总结
提出了首个面向真实动态网页端到端训练视觉网页智能体的全开源在线多轮强化学习框架 OpenWebRL，仅依靠 412 条热启动轨迹和 2.2K 在线探索任务，便驱动 4B 紧凑模型在三大在线网页基准上大幅超越现有开源 SOTA 并比肩顶级闭源系统。

## 研究背景与动机
构建能够自主完成产品检索、跨页填表与多步交互的视觉网页智能体（Visual Web Agent），是推动多模态大模型迈向复杂实际环境自主决策的核心前沿。然而，当前性能领先的网页智能体大多闭源，开源系统则普遍高度依赖在大规模静态专家轨迹库（如 MolmoWeb 的 27.8 万条轨迹）上进行有监督后训练（SFT）。这种范式面临严重的扩展性瓶颈：高质量多模态交互轨迹采集成本极其高昂，静态数据集难以覆盖互联网高度异构、动态变迁且充斥反爬机制的真实网站，且纯粹模仿无法赋予智能体在长交互链条中自我反思、主动试错与容错纠偏的能力。

在线强化学习（Online RL）为突破该瓶颈提供了原则性途径，但将其直接部署于真实开放网页（Open Web）面临前所未有的工程与算法挑战。真实网页具备非平稳性与动态异步加载特性，弹窗、验证码拦截与网络抖动导致环境极度脆弱；每步全屏截图的多模态上下文膨胀迅速击穿上下文窗口；开放域复杂任务缺乏现成的规则判别器，若依赖专有商业大模型评分则成本过高（单次训练常耗费数千美元）；而在长时间步（30 步以上）稀疏奖励环境下，梯度反向传播难以有效归因。此前研究大多退守于纯文本智能体或本地离线沙盒（如 WebShop、WebArena），未能建立起兼顾训练效率与泛化能力的真实网页在线视觉 RL 范式。

本文旨在打破闭源垄断，解构并构建一套完全开源、端到端可复现的真实网页在线多轮强化学习训练体系。**核心 idea：通过极简的高质量专家演示（仅 412 条）赋予紧凑多模态模型基础交互规范作为热启动，解耦视觉感知与文本记忆，结合轻量 DOM 差异环境反馈与多工具批量执行机制，并在轨迹级门控评判与动态采样驱动下实施多轮多模态 GRPO（MM-GRPO），以极低成本让小模型通过在线自主探索掌握长程试错与约束自检能力。**

## 方法详解

### 整体框架
OpenWebRL 建立在基于 Kubernetes 隔离沙盒与 Playwright 驱动的高容错并行浏览器基础设施之上。训练分为两个有机协同的阶段：首先利用强教师模型（Qwen3-VL-235B-Thinking）精选的 412 条最短成功轨迹对小规模基座模型（如 Qwen3-VL-4B-Thinking）进行轻量 SFT 热启动；随后在 2.2K 个开放域真实网站任务上启动在线多轮交互。在交互过程中，智能体单步推理后输出多工具调用，环境执行后返回 DOM 状态差异的文本反馈，且历史多模态上下文严格遵循「仅保留最新截图 + 保留全部文本反馈与思考轨迹」的解耦记忆机制。交互终局由门控校验器和蒸馏的 8B 本地判别模型给出轨迹级奖励，进而通过非对称裁剪的多轮 MM-GRPO 优化策略参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Task["用户任务指令与目标网页"] --> PreTrain["轻量监督热启动<br/>412 条高质量最短专家轨迹 SFT"]
    PreTrain --> Policy["视觉网页策略模型<br/>Qwen3-VL-4B-Thinking"]
    Policy --> Node1["多工具连续调用与轻量环境反馈<br/>13 种原子工具组合 + DOM 差异文本"]
    Node1 --> Env["并行隔离浏览器环境<br/>Kubernetes 沙盒 + 动态网页交互"]
    Env --> Node2["感知与记忆解耦的上下文管理<br/>保留最新 1 帧截图 + 历史推理与反馈"]
    Node2 --> Policy
    Env -->|任务终局| Node3["门控评估与蒸馏轻量判定器<br/>格式规则过滤 + OpenWebRL-Judge-8B"]
    Node3 --> Node4["多轮群组相对策略优化与动态采样<br/>MM-GRPO 轨迹优势扩散 + 过滤零方差组"]
    Node4 -->|策略梯度反传更新| Policy
```

### 关键设计

**1. 多工具连续调用与轻量环境反馈：降低交互时延并消除状态盲区**  
在开放网页交互中，若严格遵循「一次模型生成只调用单个动作」的传统流程，如聚焦输入框、输入文本、敲击回车等确定性链路将引发大量的模型与环境交互等待，使在线训练效率极度低下。为此，设计了覆盖指针操控（click、hover、drag）、键盘输入（write、press_keys）、页面导航（scroll、goto_url、go_back、wait）、标签页管理（new_tab、switch_tab、close_tab）与终止（done）等 13 种原子工具的动作空间，允许模型在单次推理步骤中输出多个顺序执行的工具调用块。更为关键的是，单纯依赖截图常常无法分辨隐蔽失败（例如点击后页面未跳转、滚动已触碰边界、或输入内容被网页脚本强制覆盖），框架在执行每个原子动作后比对 DOM 树状态变化，生成轻量文本反馈（如输入框实际值不符、滚动未产生位移、新建标签页状态），使后续步骤能够清晰察觉执行异常并实施重试。

**2. 感知与记忆解耦的上下文管理：破除长程多模态爆炸**  
多轮视觉网页探索常持续数十步，每步累积完整高清截图会导致序列长度急剧膨胀，即使 64K 上下文窗口也无法承受 30 步交互的训练开销。人类操作网页时并不需要在眼前铺开过去所有状态的屏幕截图，而是依赖最近视野并结合脑中对既往操作与反馈的抽象记忆。OpenWebRL 将视觉定位与长期记忆解耦：在当前交互步 $t$，视觉感知严格限制为最近的 $K$ 张截图 $\mathcal{I}_t = (I_{\max(0, t-K+1)}, \dots, I_t)$，实验证明取 $K=1$ 即完全足以支持精准视觉定位；而所有历史步骤的轻量环境反馈文本与智能体自身生成的历史思考链（Reasoning Traces）被完整保留。思考链充当了高度压缩的外部情境记忆，记载了已探索路径、被阻挡原因与中间决策，从而在极低视觉 token 消耗下完美维持长程上下文。

**3. 门控评估与蒸馏轻量判定器：兼顾严格评判与极低训练成本**  
开放域网页任务缺乏现成的规则校验逻辑，必须引入视觉大模型判别轨迹成败。为防止判别器被格式崩塌或死循环 trajectory 滥用，设计了确定性规则与模型判别复合的门控奖励。格式校验检查思考闭合标签与合法动作格式，若因连续格式错误终止直接施加负惩罚 $R(\tau_i) = -1$；未达终止状态或无最终答案的轨迹直接截断为 $0$。只有完成任务的有效轨迹才提交判别。针对商用模型（如 GPT-4.1）单次训练调用高达 4.32 万次、费用约 545.5 美元的难题，团队利用 1.25 万条多样在线探索轨迹与 GPT-4.1 标注对，蒸馏构建了开源判定模型 OpenWebRL-Judge-8B。该模型输出详尽判别理由与最终二值结论，在独立评测集上达到 89.8% 准确率与 92.1% F1 值，并在 RL 训练中完全复现了商业大模型判别的优化曲线，消除了奖励作弊（Reward Hacking）现象。

**4. 多轮群组相对策略优化与动态采样：克服长程探索稀疏性**  
在多轮强化学习中，最终奖励仅在轨迹尾部产生，传统逐步价值估计器（Critic）极难在长交互链条与异构动作空间中准确收敛。框架采用无 Critic 的多轮群组相对策略优化，对任务 $q$ 采样 $G$ 条独立轨迹，计算群组归一化优势 $A_i = (R_i - \mu_G) / (\sigma_G + \epsilon)$，并将该优势标量广播至整条轨迹的所有模型回答 token。为了避免不合理地惩罚步数较长的高难度复杂任务，目标函数去除了步数倒数 $1/T_i$ 归一化项。此外，引入基于轨迹方差的动态采样（Dynamic Sampling）：自动剔除组内所有轨迹奖励完全相同（全为 0 或全为 1）的任务组。这一机制自动过滤掉了因网站宕机导致的不可解死任务以及过于浅显的平凡任务，构建起聚焦在策略临界能力边界的动态自适应课程。

### 损失函数 / 训练策略
多轮多模态 GRPO（MM-GRPO）的训练目标函数定义如下：

$$\mathcal{L}_{\mathrm{MM\text{-}GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G}\sum_{t=0}^{T_i-1}\frac{\sum_{k} m_{i,t,k} \min\left(\rho_{i,t,k}(\theta) A_i, \operatorname{clip}\left(\rho_{i,t,k}(\theta), 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}}\right) A_i\right)}{\max\left(\sum_{k} m_{i,t,k}, 1\right)}$$

其中 $\rho_{i,t,k}(\theta) = \frac{\pi_\theta(y_{i,t,k} \mid h_{i,t}, y_{i,t,<k})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t,k} \mid h_{i,t}, y_{i,t,<k})}$ 表示重要性采样比率，$m_{i,t,k}$ 为仅作用于模型生成 token 的掩码（屏蔽环境输入与历史观察）。策略优化采用非对称裁剪边界，设 $\epsilon_{\mathrm{low}} = 0.2$、$\epsilon_{\mathrm{high}} = 0.28$。训练时不添加 KL 散度与熵正则化项，使梯度信号聚焦于轨迹级成功奖励。

模型训练采用两阶段步长课程：前 90 轮迭代限制最大展开步长为 15 步，使策略在短程任务上快速稳固基本交互与搜索能力；随后 50 轮迭代将最大步长提升至 30 步，强化长程多约束推理与状态回溯。优化器选用 Adam，学习率固定为 $1\times 10^{-6}$，权重衰减 0.1，全局批大小为 256。

## 实验关键数据

### 主实验
在涵盖真实开放网站三大公认高难度基准（WebVoyager 开放域导航、Online-Mind2Web 跨域长程任务、DeepShop 深度电商多约束检索）上的官方成功率（%）对比表明，OpenWebRL 设立了开源网页智能体的全新 SOTA：

| 模型名称 | 评估步数上限 | 训练任务规模 | WebVoyager | Online-Mind2Web | DeepShop | 平均成功率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **商业闭源系统** | | | | | | |
| GPT-5 (Axtree) | 30 | — | 70.6 | 41.9 | 40.7 | 51.1 |
| Gemini-3-Flash (Axtree) | 30 | — | 74.4 | 34.8 | 45.1 | 51.4 |
| GPT-5 (SoM) | 100 | — | **90.6** | 57.7 | 49.1 | 65.8 |
| OpenAI CUA | 100 | — | 70.9 | 58.3 | 24.7 | 51.3 |
| Gemini CUA | 100 | — | 88.6 | 57.3 | 62.0 | **69.3** |
| **开源开源基准** | | | | | | |
| UI-TARS-1.5-7B | 100 | — | 66.4 | 31.3 | 11.6 | 36.4 |
| FARA-7B | 100 | >123.2k | 73.5 | 34.1 | 26.2 | 44.6 |
| MolmoWeb-4B | 100 | >278.5k | 75.2 | 31.3 | 35.6 | 47.4 |
| MolmoWeb-8B | 100 | >278.5k | 78.2 | 35.3 | 42.3 | 51.9 |
| Qwen3-VL-4B-Thinking (Base) | 30 | — | 52.6 | 32.0 | 33.3 | 39.3 |
| Qwen3-VL-235B-Thinking | 30 | — | 66.4 | 63.7 | 56.7 | 62.3 |
| **本文方法** | | | | | | |
| OpenWebRL-4B-SFT | 30 | 0.4k | 60.2 | 47.0 | 48.7 | 52.0 |
| **OpenWebRL-4B** (GPT-4.1 Judge) | 30 | 2.2k | 74.1 | 67.0 | 64.0 | 68.4 |
| **OpenWebRL-4B** (Judge-8B) | 30 | 2.2k | 68.9 | **67.3** | **68.7** | 68.3 |
| **OpenWebRL-8B** | 30 | 2.2k | 73.8 | 67.0 | 65.3 | 68.7 |
| **OpenWebRL-8B** | 50 | 2.2k | 74.6 | **69.7** | 63.3 | **69.2** |

### 消融实验
消融实验基于 OpenWebRL-4B 在 15 步与 30 步设置下，对展开步长课程与上下文管理策略进行系统验证：

| 实验配置 | WebVoyager | Online-Mind2Web | DeepShop | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **完整模型 (OpenWebRL-4B 课程)** | **74.1** | **67.0** | **64.0** | 15 步 (90 iters) + 30 步 (50 iters) 课程 |
| **展开步长消融** | | | | |
| 仅固定 30 步展开 RL | 66.7 (↓7.4) | 65.4 (↓1.6) | 63.3 (↓0.7) | 早期长程探索不稳定，整体掉点 |
| 仅固定 15 步展开 RL | 70.1 (↓4.0) | 65.0 (↓2.0) | 63.3 (↓0.7) | 15 步基线配置 |
| 仅固定 10 步展开 RL | 70.6 (↓3.5) | 60.7 (↓6.3) | 57.3 (↓6.7) | 步长过短严重损害长程任务 |
| **上下文管理消融 (基于 15 步)** | | | | |
| 保留最近 2 帧截图 ($K=2$) | 68.2 (↓1.9) | 65.3 (↑0.3) | 59.3 (↓4.0) | 视觉历史带来噪声且显存开销剧增 |
| 移除文本环境反馈 (w/o Feedback) | 64.9 (↓5.2) | 57.0 (↓8.0) | 56.7 (↓6.6) | 失去 DOM 状态判定导致盲目重试 |
| 移除历史思考链 (w/o Reasoning) | 55.5 (↓14.6) | 41.3 (↓23.7) | 54.7 (↓8.6) | 失去规划记忆，长程任务崩溃 |

### 关键发现
- **历史思考链是长程导航的生命线**：移除历史思考链在 Online-Mind2Web 上导致断崖式下跌 23.7 个百分点。深入分析显示，思考链并非无用赘述，而是承担了「历史摘要」、「阻塞归因」、「重试规划」与「条件自检」四大关键记忆功能。
- **思考长度的靶向性扩张而非均匀注水**：在 MM-GRPO 训练后，平均轨迹步数反而从 14.0 步下降到 8.9 步，总 token 消耗自 10.9K 降至 7.9K。模型并非在所有步骤均拉长思考，而是在遇到 CAPTCHA 阻塞、过滤失败或验证多重约束等关键决策步靶向性增加思考词元（如阻塞诊断从 273 扩充至 440 tokens），体现了极其高效的自适应反思。
- **适度监督暖机远优于重度模仿**：使用 0.4K 轨迹训练 3 个 epoch 的轻量 SFT 取得最佳 RL 适配效果；若扩大至 1.9K 轨迹进行更重度模仿，RL 阶段性能迅速饱和并落后，表明过量模仿削弱了策略在在线探索中的可塑性。
- **视觉历史收益微弱甚至有害**：将上下文截图从 1 帧增加至 2 帧，不仅未带来稳定增益（DeepShop 掉 4.0%），反而将训练耗时从 240 GPU 小时拉长至 400 GPU 小时，证明高质量文本记忆足以替代多余视觉帧。

## 亮点与洞察
- **以极小数据撼动巨量演示范式**：仅使用 412 条 SFT 轨迹和 2.2K 在线探索任务，性能便大幅碾压依赖 27.8 万条演示的 MolmoWeb-8B，证明在线试错反馈比静态数据模仿具备高出数个数量级的样本学习效率。
- **高效的端到端开源判别器蒸馏**：通过蒸馏 8B 判别器（OpenWebRL-Judge-8B），不仅完全克服了通用开源模型易产生的奖励作弊问题，还将单次实验评判成本压减了 545.5 美元，为学术界提供了真正可负担的在线网页 RL 工具链。
- **测试时计算扩展（Test-Time Compute）呈现强劲潜力**：在 Pass@$k$ 评估下，OpenWebRL-4B 的 Pass@4 在三大基准上均突破 90%，远高于 MolmoWeb-8B 的约 60%，表明在线 RL 促使模型探索出了更加丰富多元且具备容错潜力的求解策略分布。

## 局限与展望
- **外部网络与反爬防御构成了主要失误瓶颈**：作者人工抽检 100 条失败轨迹发现，51% 的错误直接源自网络不可达、反自动化验证拦截与 Cloudflare 拦截，模型算法层面的约束追踪失误仅占 27%，表明智能体实用化亟待突破环境防线。
- **局部精细定位与盲区交互仍偶发错误**：13% 的失败归因于视觉定位偏差（如误点相邻按钮或漏选极小下拉菜单），在批量多工具连续执行模式下，难以对中间动作偏差即时制动。
- **未来方向**：探索结合端侧轻量视觉定位微调与在线验证码自适应求解；研究跨网站经验记忆的长期沉淀与多智能体分工协同机制。

## 相关工作与启发
- **vs MolmoWeb / FARA**: 后两者代表大规模静态模仿学习路线（分别使用 27.8 万和 12.3 万条轨迹），依赖巨额数据工程；OpenWebRL 转向在线强化学习，以不足其 1% 的初始化数据在长程任务上实现大幅反超（Online-Mind2Web 领先 MolmoWeb-8B 达 31.7 个百分点）。
- **vs WebRL / WebAgent-R1 / AgentRL**: 既有网页智能体 RL 几乎全部退守在纯文本模态、离线静态数据集或本地 WebArena 沙盒中；OpenWebRL 首次打通了视觉多模态在真实动态开放网页上的完整端到端在线 RL 闭环。
- **vs PAE / WebGym**: PAE 与 WebGym 仅在真实网页上使用在线过滤行为克隆（Filtered BC），缺乏策略梯度优化。本文对比实验证实，在线过滤 BC 随训练推进评估成功率跌破 30%，而 MM-GRPO 则稳步攀升并突破 50%，凸显了强化学习探索更新的不可替代性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立并解构了面向真实动态网站的开源视觉多模态多轮在线 RL 训练体系。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大权威真实网页基准，消融实验严谨剖析了步长、上下文、判别器与 SFT 边界。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑缜密，剖析深刻，系统性解答了网页在线 RL 的诸多关键未解疑问。
- 价值: ⭐⭐⭐⭐⭐ 提供了完整开源的训练基础设施与开源判别器，极大降低了网页智能体研究门槛。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning](https://papernotes.org/NeurIPS2026/llm_agent/aem_adaptive_entropy_modulation_for_multi_turn_agentic_reinforcement_learning/)
- [\[NeurIPS 2026\] CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use](cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step.md)
- [\[ICLR 2026\] MobileRL: Online Agentic Reinforcement Learning for Mobile GUI Agents](../../ICLR2026/llm_agent/mobilerl_online_agentic_reinforcement_learning_for_mobile_gui_agents.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems](dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems.md)

</div>

<!-- RELATED:END -->
