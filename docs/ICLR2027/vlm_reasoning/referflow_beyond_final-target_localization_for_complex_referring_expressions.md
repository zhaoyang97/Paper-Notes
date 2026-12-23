---
title: >-
  [论文解读] ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions
description: >-
  [ICLR 2027][VLM Reasoning][指代表达理解] 本文提出轨迹级指代表达理解任务与基准 ReferFlow-Bench，并设计将连续区域隐状态推理（SRLR）与四轮几何约束并行坐标解码（TAPD）解耦的 ReferFlow 框架，结合 Grounding-Aware GRPO 后训练，以 2B 参数量在 ReferFlow-Bench 与多个通用 REC 基准上刷新 SOTA。
tags:
  - "ICLR 2027"
  - "VLM Reasoning"
  - "指代表达理解"
  - "轨迹级定位"
  - "隐空间区域推理"
  - "并行坐标解码"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions

**会议**: ICLR 2027  
**arXiv**: [2610.20352](https://arxiv.org/abs/2610.20352)  
**OpenReview**: [https://openreview.net/forum?id=EEAWDYE7H9](https://openreview.net/forum?id=EEAWDYE7H9)  
**领域**: VLM Reasoning  
**关键词**: 指代表达理解, 轨迹级定位, 隐空间区域推理, 并行坐标解码, 强化学习  
**网页版**: [https://papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/](https://papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/)  

## 一句话总结
本文提出轨迹级指代表达理解任务与基准 ReferFlow-Bench，并设计将连续区域隐状态推理（SRLR）与四轮几何约束并行坐标解码（TAPD）解耦的 ReferFlow 框架，结合 Grounding-Aware GRPO 后训练，以 2B 参数量在 ReferFlow-Bench 与多个通用 REC 基准上刷新 SOTA。

## 研究背景与动机
多模态大语言模型（MLLM）在早期指代表达理解（REC）基准如 RefCOCO/+/g 上已趋近饱和，近期研究转向更长的描述、强视觉干扰项和组合推理（如 Ref-L4、Ref-Adv、GroundingME、PR-Bench）。这类复杂查询往往需要借助其他参照物及其空间或语义关系来锁定最终目标，整个定位过程天然包含多步中间视觉指代。然而，绝大多数 REC 基准只评测最终目标的边界框，中间参照区域是否定位准确、跨步骤的区域依赖如何演化都被黑盒掩盖。即便多轮定位基准（如 RegionDial-Bench）将评测拓展到多轮对话，它们关注的仍是跨轮次的新增查询传播，而非单条复杂查询内部不同类型的跨步区域依赖。

在模型侧，作者评测超过 20 个主流闭源与开源 MLLM 后发现，现有定位方法在持续追踪中间视觉指代时面临两重结构性瓶颈。一方面，无论是用纯文本思维链分析候选区域（如 Rex-Thinker、GRIT），还是通过裁剪坐标图块再送回视觉编码器（如 DeepEyes），都难以在不引入额外视觉编码开销的前提下，把细粒度视觉内容与精确空间信息无损地传递给后续步骤；另一方面，主流 MLLM 仍以自回归方式逐 token 输出坐标（如 Qwen3-VL、Rex-Omni），即便 LocateAnything 在单框内部引入并行多 token 预测，跨框之间依旧是串行自回归，不仅解码深度随目标框数量线性增长，早期一个坐标 token 的微小偏差还会导致框位置漂移并误导后续定位。

面对这两重矛盾，作者从评测与建模两端同步破题：先用结构化轨迹评测把跨步依赖显性化，再把「理解与推理轨迹」和「离散坐标输出」彻底解耦。**核心 idea：用受视觉特征与边界框联合监督的对象索引连续隐状态（SRLR）承接跨步区域上下文，待整条图文-隐状态轨迹生成完毕后，通过轨迹感知注意力掩码与四轮几何约束并行解码（TAPD）同步恢复所有目标框，并用 Grounding-Aware GRPO 强化多步定位一致性与自适应轨迹规划。**

## 方法详解

### 整体框架
ReferFlow 的核心是将复杂指代定位拆成两个解耦阶段：首先根据输入图像与查询（或给定的有序定位步骤），由主干 MLLM（基于 Qwen3-VL-2B）自回归地生成交错的「文本推理 + 连续区域隐状态」轨迹；随后，为轨迹中出现的每一个区域隐状态挂载一个 12-token 的掩码坐标块，利用轨迹感知掩码将所有坐标块相互隔离并绑定到各自的历史前缀，在固定 4 轮内并行且满足几何约束地恢复全部边界框。训练采用两阶段流程：先用 SFT 联合优化文本建模、隐状态视觉/空间重建与掩码坐标恢复，再用 Grounding-Aware GRPO 提升多步一致性并学会按查询难度自适应决定是否展开多步轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 + 复杂查询 /<br/>有序定位步骤"] --> B["有状态区域隐空间推理<br/>交错生成文本与对象索引隐状态"]
    B -.->|"仅训练期：冻结视觉特征 +<br/>边界框辅助监督"| B1["辅助解码器<br/>（推理期移除）"]
    B --> C["轨迹感知并行解码<br/>每状态挂载 12-token 掩码块<br/>4 轮几何约束并行恢复全部框"]
    C --> D["输出每步目标边界框集合"]
    D -.->|"RL 阶段：前缀 Rollout 估计<br/>中间步价值 + 步级 IoU 奖励"| E["定位感知 GRPO 优化"]
    E -.->|"更新轨迹生成策略"| B
```

### 关键设计

**1. 轨迹级 REC 评测基准（ReferFlow-Bench）：把单查询内部跨步依赖显性化**

为了暴露「只看最终框」所掩盖的中间定位失败，作者将单条复杂查询拆解为有序定位步骤序列，要求模型在单轮响应内按序输出每一步对应的全部目标框集合，且不提供每步的目标个数。基准基于 Open Images v7 物体密集图像构建，经 Qwen3.5-27B 生成与核验、GroundingDINO 提候选框、两轮三人人工复核（初始一致率 92.8%），最终保留 10,000 条评测轨迹与 400K 条自动核验训练轨迹 ReferFlow-Train。

基准按目标区域及跨步依赖的变化模式划分了 4 大轨迹类型（各含 2 个子类型）：**Refinement**（属性/关系细化，逐步叠加约束缩小目标集合）、**Shift**（空间/语义转移，借助前序已定位区域寻找关联目标）、**Reset**（跨类/同类重置，独立定位新目标同时抑制历史区域的干扰）以及 **Mixture**（顺序/交错混合，在一条轨迹内切换多种转移模式，交错型甚至需回溯非相邻前序步骤）。评测采用严格的 `Precision@(F1=1, IoU>=0.5)` 步级判据（预测框与真值框必须一一匹配且无漏框无多框），汇总为步均准确率 **Q-Acc**、全轨迹全对率 **T-Acc** 与末步准确率 **F-Acc**。

**2. 有状态区域隐空间推理（SRLR）：用视觉与空间联合监督的连续隐状态追踪目标**

纯文本描述或离散坐标 token 难以保真地传递中间目标的细粒度外观与空间上下文。SRLR 在每个定位步骤先生成简短文本推理，随后为该步涉及的每一个目标依次生成一个由 `<|latent_start|>` 和 `<|latent_end|>` 包裹的连续区域隐状态，每个状态包含 $M=2$ 个隐向量。这些隐向量不经过词表离散化，而是直接作为连续输入嵌入回馈给主干 MLLM，保留在历史轨迹上下文中供后续步骤随时读取。

仅有无监督连续隐向量并不足以让模型在长轨迹上保持有效记忆（消融显示 5 步以上反而弱于纯文本）。因此，SRLR 在训练期挂载了一个推理时完全移除的轻量辅助解码器：一方面用 $4\times 4$ 二维正余弦位置查询对区域隐状态做交叉注意力，重建冻结视觉编码器从真值目标框裁剪并池化得到的 $16$ 个空间网格特征（余弦距离 + MSE 损失）；另一方面拼接这 $M$ 个隐向量过 MLP+Sigmoid 直接回归归一化边界框（L1 + GIoU 损失）。视觉重建守住外观细节、空间回归锚定几何位置，使模型能够按当前步骤需求自主决定复用还是屏蔽历史区域状态。

**3. 轨迹感知并行解码（TAPD）：跨框零自回归、固定 4 轮的几何约束坐标恢复**

将所有目标框坐标从自回归轨迹中剥离出来后，TAPD 为轨迹中每一个区域隐状态紧随其后插入一个长度 $L_b=12$ 的坐标块（4 个量化到 `0..999` 的坐标，每个坐标用 3 个十进制数字 token 表示，初始全部为 `[MASK]`）。通过定制的**轨迹感知注意力掩码**，文本-隐状态轨迹保持标准因果注意力且完全不可见任何坐标块；每个坐标块内部采用双向注意力，同时只能看到截至其对应区域隐状态为止的文本-隐状态前缀，而与所有其他坐标块彻底隔离。这样就完全消除了跨框自回归依赖，一次前向即可同步预测全部目标框的掩码分布。

直接单轮并行预测全部 12 个数字 token 会导致坐标不一致和大量非法框（消融中单轮 MTP 合法框率仅 88.3%）。TAPD 因此将每个三位数字坐标视为原子单元，并在每轮中基于已恢复坐标推导剩余坐标的合法几何区间（强制满足 $x_{\min} < x_{\max}$ 且 $y_{\min} < y_{\max}$）。在第 $r$ 轮，对每个未恢复坐标 $c \in \mathcal{C}_r$ 及其合法候选整数集合 $\mathcal{V}_r(c)$，联合求和其三位数字的对数概率，选出全局置信度最高的单个坐标并一次性填回其 3 个数字 token：

$$
S_r(c, v) = \sum_{j=1}^{3} \log p_{r,c,j}\!\left(d_j(v)\right), \quad \hat{v}_r(c) = \arg\max_{v \in \mathcal{V}_r(c)} S_r(c, v), \quad c_r^* = \arg\max_{c \in \mathcal{C}_r} S_r(c, \hat{v}_r(c))
$$

每个坐标块每轮确定 1 个坐标，因此无论整条轨迹包含多少个目标框，所有框都在固定 $R=4$ 轮内同步完成解码，合法框率达到 100.0%，且彻底不需要像 LocateAnything 那样在低置信度时回退到自回归逐 token 解码。

**4. 定位感知 GRPO（Grounding-Aware GRPO）：用前缀 Rollout 信用分配学习自适应轨迹**

仅靠 SFT 在复杂查询上仍可能出现「中间步偏掉但靠蒙猜最终框」或「简单查询强行展开冗余步骤」的问题。作者在 SFT 后引入 Grounding-Aware GRPO，每条查询采样 $G=8$ 条轨迹，组合四项奖励：格式奖励 $R_{\mathrm{fmt}}$（检查交错格式且每个状态恰含 $M$ 个隐向量）、基于匈牙利匹配的步级 IoU 奖励 $R_{\mathrm{gnd}}$、轨迹过程奖励 $R_{\mathrm{TR}}$ 以及多步成功激励 $R_{\mathrm{multi}}$。

其中 $R_{\mathrm{TR}}$ 针对中间步骤缺乏细粒度过程评价的难题：对一条 $K(o) \ge 2$ 步的轨迹，截取出每个中间前缀 $p_c = [a_1, \mathcal{Z}_1, \dots, a_c, \mathcal{Z}_c]$，分别续写采样 $J=4$ 条完整 rollout，以这些续写最终定位正确的平均比例作为该前缀的价值估计 $\widehat{V}(p_c)$，再对所有中间前缀取均值作为轨迹奖励：

$$
R_{\mathrm{TR}}(o) = \frac{1}{K(o)-1} \sum_{c=1}^{K(o)-1} \widehat{V}(p_c) \quad (K(o) \ge 2)
$$

在策略更新时，GRPO 仅对采样的离散文本与特殊控制 token 计算裁剪目标与 KL 正则，隐状态历史按相同离散前缀确定性重放，TAPD 仅用于解码坐标以计算奖励。这使模型既能在单步简单查询（如 RefCOCO）上直接定位，又能在复杂查询（如 GroundingME，74.5% 触发多步）上自适应拆解出高准确率的中间轨迹。

### 一个完整示例
以论文中 Shift 轨迹的典型场景为例：输入图像为一局国际象棋对弈场景，查询步骤为「① 定位棋盘旁穿黑衣的男子 → ② 定位坐在他身旁的女子 → ③ 定位她用来记录棋步的记分表」。SRLR 首先自回归生成步骤 ① 的文本响应与 1 个区域隐状态（2 个连续隐向量），将其视觉与位置信息留在上下文中；接着基于该隐状态直接生成步骤 ②（女子）和步骤 ③（记分表）的文本响应与对应区域隐状态。整条 3 步轨迹生成完毕后，TAPD 为这 3 个隐状态各自插入一个 12-token `[MASK]` 块，利用轨迹感知掩码让步骤 ② 的坐标块仅看步骤 ①–② 的前缀、步骤 ③ 仅看步骤 ①–③ 的前缀，随后在 4 轮并行前向中每轮各锁定 1 个满足 $x_{\min} < x_{\max}$ 与 $y_{\min} < y_{\max}$ 的最高置信度坐标，最终一次输出 3 步的全部边界框。

### 损失函数 / 训练策略
两阶段训练基于 Qwen3-VL-2B 在 8 张 A800 80GB GPU 上完成。SFT 阶段使用 1.6M 样本（400K ReferFlow-Train 轨迹 + 1.2M 来自 RefCOCO/+/g、Rexverse-2M、Visual Genome、HumanRef-CoT-45k 的 REC 数据，其中 ReferFlow-Train 随机分配为「给定步骤做轨迹级定位」或「给定原始复杂查询做轨迹生成」两种格式），训练 1 epoch，全局 batch size 为 64，学习率 $1\times 10^{-5}$。联合损失为：

$$
\mathcal{L}_{\mathrm{SFT}} = \lambda_{\mathrm{txt}}\mathcal{L}_{\mathrm{txt}} + \lambda_{\mathrm{region}}\mathcal{L}_{\mathrm{region}} + \lambda_{\mathrm{box}}\mathcal{L}_{\mathrm{box}}
$$

其中 $\lambda_{\mathrm{txt}}=1.0$、$\lambda_{\mathrm{region}}=\lambda_{\mathrm{box}}=0.8$，区域监督内部 $\lambda_{\mathrm{visual}}=0.2$、$\lambda_{\mathrm{spatial}}=0.3$；TAPD 训练时在每个真值坐标块中按坐标粒度随机保留 0–3 个可见坐标并掩码其余坐标。RL 阶段用 SFT 权重筛选 13K 条高难度样本（优先末步预测错误的样本），训练 1 epoch，全局 prompt batch size 为 8，学习率 $1\times 10^{-6}$，采样温度 0.9，$G=8$，$J=4$；总奖励权重设为 $\lambda_{\mathrm{fmt}}=0.1$、$\lambda_{\mathrm{gnd}}=0.9$、$\lambda_{\mathrm{TR}}=0.5$、$\lambda_{\mathrm{multi}}=0.03$。

## 实验关键数据

### 主实验
在 ReferFlow-Bench 上，作者评测了超过 20 个闭源、通用开源和定位专用 MLLM；在通用 REC 上覆盖了从短语到长描述、强干扰项和细粒度组合推理的 8 个主流基准。

**表 1：ReferFlow-Bench 轨迹级定位主结果（Overall 及四大轨迹类型）**

| 模型 | 参数量 | Overall Q-Acc | Overall T-Acc | Overall F-Acc | Refinement T-Acc | Shift T-Acc | Reset T-Acc | Mixture T-Acc |
|------|--------|---------------|---------------|---------------|------------------|-------------|-------------|---------------|
| Gemini 3.1 Pro | – | 33.2 | 8.9 | 33.9 | 9.4 | 16.6 | 5.4 | 4.3 |
| GPT-5.6 Sol | – | 44.9 | 12.7 | 41.5 | 10.9 | 24.0 | 8.4 | 7.4 |
| Qwen3-VL (主干基线) | 2B | 35.6 | 6.3 | 29.6 | 2.7 | 12.3 | 5.8 | 4.3 |
| Qwen3.5 | 27B | 47.8 | 12.5 | 44.5 | 4.8 | 18.7 | 9.7 | 16.6 |
| Qwen3.8 | 27B | 48.1 | 11.4 | 44.1 | 4.7 | 18.4 | 10.5 | 12.1 |
| InternVL3.5 | 241B-A28B | 42.7 | 11.6 | 38.5 | 6.8 | 20.8 | 10.3 | 8.6 |
| RegionReasoner | 7B | 28.8 | 4.1 | 19.3 | 0.0 | 8.6 | 4.9 | 2.8 |
| Rex-Omni | 3B | 51.2 | 13.4 | 41.1 | 14.2 | 20.6 | 12.1 | 6.6 |
| **ReferFlow (本文)** | **2B** | **63.9** | **28.4** | **63.0** | **22.6** | **36.0** | **29.7** | **25.2** |

**表 2：通用指代表达理解（REC）基准对比**

| 模型 | 参数量 | RefCOCO | RefCOCO+ | RefCOCOg | Ref-L4 | Ref-Adv | GroundingME | HumanRef | PR-Bench |
|------|--------|---------|----------|----------|--------|---------|-------------|----------|----------|
| Qwen3-VL | 2B | 87.4 | 78.1 | 84.9 | 85.4 | 42.5 | 26.6 | 58.9 | 52.8 |
| Qwen3.5 | 27B | 92.5 | 89.6 | 90.6 | 90.2 | 66.7 | 42.2 | 71.5 | 65.3 |
| Rex-Thinker | 7B | 85.9 | 82.9 | 83.3 | 70.2 | 42.8 | 34.7 | 83.5 | 44.0 |
| RegionReasoner | 7B | 86.4 | 88.6 | 88.4 | 66.8 | 50.6 | 36.1 | 71.6 | 48.8 |
| WeDetect-Ref | 2B | 94.2 | 88.1 | 92.1 | 93.9 | 52.5 | 29.3 | 79.8 | 55.7 |
| LocateAnything | 3B | 92.2 | 86.1 | 88.9 | 87.9 | 54.1 | 23.0 | 68.8 | 57.4 |
| **ReferFlow (本文)** | **2B** | **94.6** | **90.6** | **92.9** | **94.3** | **67.7** | **43.0** | **83.9** | **66.1** |

### 消融实验

**表 3：SRLR 监督方式、TAPD 解码设计与 GRPO 奖励组件消融**

| 模块 / 配置 | RefCOCOg | GroundingME | ReferFlow Q-Acc | ReferFlow T-Acc | 合法框率 / 说明 |
|-------------|----------|-------------|-----------------|-----------------|-----------------|
| **SRLR: 纯文本基线** | 87.9 | 32.4 | 52.6 | 17.9 | 6+ 步 Q-Acc 仅 41.2 |
| SRLR: 无监督隐状态 | 88.5 | 32.8 | 53.0 | 18.1 | 6+ 步 Q-Acc 40.8（反低于纯文本） |
| SRLR: 仅空间监督 | 89.7 | 34.2 | 54.4 | 19.3 | 短轨迹增益更明显 |
| SRLR: 仅视觉监督 | 89.1 | 35.8 | 55.4 | 20.0 | 长轨迹（6+ 步 46.4）增益显著 |
| **SRLR: 视觉+空间联合监督** | **90.5** | **37.4** | **56.9** | **21.3** | 6+ 步 Q-Acc 升至 48.9 |
| **TAPD: NTP（全串行）** | 90.5 | 37.4 | 56.9 | 21.3 | Valid Box Rate 95.7% |
| TAPD: MTP（框内+跨框并行，单轮） | 88.6 | 34.9 | 53.8 | 18.2 | Valid Box Rate 90.4%（单轮掉点严重） |
| TAPD: 迭代逐 token 恢复 | 91.1 | 38.2 | 58.3 | 22.7 | Valid Box Rate 96.8% |
| TAPD: 迭代逐坐标恢复（无几何约束） | 91.6 | 38.6 | 59.7 | 24.3 | Valid Box Rate 98.2% |
| **TAPD: 完整版（坐标原子+几何约束）** | **92.0** | **39.1** | **60.8** | **25.6** | **Valid Box Rate 100.0%** |
| **RL: SFT（Adaptive Trajectory）** | 92.0 | 39.1 | 60.8 | 25.6 | SFT 阶段最优配置 |
| RL: 基础 GRPO（无 $R_{\mathrm{TR}}, R_{\mathrm{multi}}$） | 92.7 | 40.6 | 61.8 | 26.2 | 仅格式 + 定位奖励 |
| RL: + $R_{\mathrm{TR}}$ | 92.8 | 42.1 | 63.4 | 28.1 | GroundingME 中间步人工准确率 65.6% → 71.8% |
| **RL: 完整 Grounding-Aware GRPO** | **92.9** | **43.0** | **63.9** | **28.4** | 最终模型 |

### 关键发现
- **现有模型在轨迹一致性上全面失守，跨步依赖呈现鲜明类型差异**：即便 GPT-5.6 Sol 和 Qwen3.8-27B 在 ReferFlow-Bench 上的全轨迹准确率 T-Acc 也仅 12.7% 和 11.4%，而 2B 的 ReferFlow 达到 28.4%（较最强基线 Rex-Omni 的 13.4% 提升 +15.0%）。打乱步骤顺序后，Shift 的 T-Acc 骤降至近乎 0，Reset 基本不变，验证了不同轨迹类型的结构化依赖；而在 Mixture 中，Shift 与 Reset 之间的频繁切换最容易导致掉点。
- **视觉监督与空间监督在长短轨迹上形成互补**：无显式监督的区域隐状态几乎无效且在长轨迹上弱于纯文本；空间监督对短轨迹帮助更大，视觉特征重建监督则随着轨迹拉长增益持续扩大（6+ 步 Q-Acc 从 41.2 提至 46.4），二者联合效果最佳。隐向量数量 $M$ 在 $M=2$ 时最优，$M=4/8$ 时因监督分散反而下降。
- **坐标解码速度与精度同步提升，且显著领先同主干基线**：在包含 5 个真值框的 ReferFlow-Bench 子集上，ReferFlow 平均耗时 1.8s（输出 119.4 token，Q-Acc 63.2%），远快于同主干 Qwen3-VL-2B 的 6.3s（237.1 token，Q-Acc 34.8%）；在 GroundingME 上耗时 1.2s（Acc 43.4%），快于触发 66.5% NTP 回退的 LocateAnything（1.9s，Acc 23.9%）。此外，对比训练期辅助 MLP 与 TAPD 可见，二者在 IoU=0.3 时接近，但高 IoU 阈值下 TAPD 明显领先，说明在 MLLM 内部结合前缀上下文解码坐标对精确定位至关重要。
- **因果干预验证了选择性记忆能力，并可迁移至通用目标检测**：将中间目标的区域隐状态替换为同图干扰物体后，Shift/Refinement/Mixture 的 F-Acc 大幅下降，而 Reset 仅下降 0.8%，证明模型能按需利用或忽略历史区域状态。将框架迁移到 COCO 与 LVIS 目标检测 SFT 后，ReferFlow 在 COCO 上取得 55.1 F1@mIoU（优于同主干 Vanilla SFT 的 52.8），同时平均推理时间减半（1.1s vs 2.2s）。

## 亮点与洞察
- **解耦「轨迹推理」与「坐标输出」的范式重构**：把中间目标压成仅占 2 个连续向量的对象索引隐状态，再在轨迹结束后把全部坐标框一次性并行解码，既避免了离散坐标误差污染后续推理上下文，又让坐标解码轮数锁定在常数 $R=4$，天然适配长轨迹与密集多目标场景。
- **面向多位数坐标的原子化 + 几何约束迭代恢复**：直接套用扩散式逐 token 掩码解码会拆散同一个坐标的百/十/个位数字并产出非法框；TAPD 把三位十进制数字联合打分并在每轮动态收窄 $x_{\min}<x_{\max}, y_{\min}<y_{\max}$ 可行域，用一个极其干净的推理期约束就把合法框率拉到 100.0% 且省去了 NTP 回退机制。
- **前缀 Rollout 过程奖励的迁移价值**：Grounding-Aware GRPO 不依赖额外训练的过程奖励模型，而是直接从中间前缀做少量续写 rollout 来反推中间区域状态对最终定位的贡献；这种「无 PRM 的前缀价值估计」思路可直接迁移到多步视觉搜索、GUI 操作定位或具身导航等中间步骤难以人工打分的长程任务。

## 局限与展望
- **模型规模与单步少框场景的理论步数权衡**：论文仅在 2B 规模（Qwen3-VL-2B）上验证了 ReferFlow，尚未展示扩展到 7B/32B 级别时的缩放收益；同时作者在效率分析中指出，单框预测时 ReferFlow 的理论串行步数为 $4N+4$（生成 `<|latent_start|>`, 2 个隐向量, `<|latent_end|>` 共 $4N$ 步加 4 轮 TAPD），在框数极少（$N=1$）时相对单轮无回退 MTP 并不占步数优势，其优势随框数增多才充分显现。
- **数据构建与评测协议的边界**：ReferFlow-Train 的 400K 条训练轨迹完全由 Qwen3.5-27B + GroundingDINO 自动构建（人工抽检 2,000 条合格率为 89.1%），存在约 10% 的噪声上限；此外 ReferFlow-Bench 目前聚焦静态单图与 2D 轴对齐边界框，尚未涵盖多图跨帧指代、旋转框或像素级分割掩码。
- **后续改进方向**：可探索将对象索引隐状态接入轻量掩码解码头以支持轨迹级指代分割（RES），并在 GRPO 阶段引入基于隐状态注意力一致性或更低方差的前缀重用机制以降低 $J=4$ 次续写带来的训练采样开销。

## 相关工作与启发
- **vs Rex-Thinker / GRIT / DeepEyes**：前者通过显式文本思维链或迭代裁剪图像区域来辅助复杂指代，前者易丢失细粒度视觉线索、后者需要反复调用视觉编码器；ReferFlow 用受视觉特征与边界框联合监督的连续隐状态在单次编码内维持跨步区域证据，在 2B 规模上全面超越 7B 级别的 Rex-Thinker 与 DeepEyes。
- **vs RegionReasoner**：RegionReasoner 关注多轮对话中的区域传播，在 ReferFlow-Bench 的单轮多步轨迹评测中 T-Acc 仅 4.1%；ReferFlow 系统区分了 Refinement/Shift/Reset/Mixture 四类跨步依赖，并通过选择性记忆历史隐状态显著抑制 Reset 场景下的历史干扰。
- **vs LocateAnything / Rex-Omni**：Rex-Omni 采用全自回归坐标预测，LocateAnything 在框内使用单轮 MTP 但跨框仍串行且在难样本（GroundingME）上高达 66.5% 触发 NTP 回退；ReferFlow 借助轨迹感知掩码与四轮几何约束原子坐标恢复彻底消除跨框自回归与回退，同时实现更高精度和更低延迟。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出轨迹级 REC 评测维度，并将连续区域隐状态推理与四轮几何约束并行坐标解码有机解耦，问题定义与方法设计都很扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20+ MLLM 基准评测、8 个通用 REC 基准、步骤打乱/长度/切换/因果状态替换/效率/目标检测迁移等全方位分析，证据链完整。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、符号定义规范，正文与附录的算法伪代码及实验细节高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 以 2B 参数量在复杂指代与轨迹级定位上大幅领先更大模型，解耦式并行框解码与前缀 rollout 奖励均具备很强的工程复用与任务迁移潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Beyond Final Answers: CRYSTAL Benchmark for Transparent Multimodal Reasoning Evaluation](../../CVPR2025/vlm_reasoning/beyond_final_answers_crystal_benchmark_for_transparent_multimodal_reasoning_eval.md)
- [\[ICLR 2026\] Rex-Thinker: Grounded Object Referring via Chain-of-Thought Reasoning](../../ICLR2026/vlm_reasoning/rex-thinker_grounded_object_referring_via_chain-of-thought_reasoning.md)
- [\[ICLR 2026\] Thyme: Think Beyond Images](../../ICLR2026/vlm_reasoning/thyme_think_beyond_images.md)
- [\[CVPR 2026\] Monet: Reasoning in Latent Visual Space Beyond Image and Language](../../CVPR2026/vlm_reasoning/monet_reasoning_in_latent_visual_space_beyond_image_and_language.md)
- [\[ICLR 2026\] Ref-Adv: Exploring MLLM Visual Reasoning in Referring Expression Tasks](../../ICLR2026/vlm_reasoning/ref-adv_exploring_mllm_visual_reasoning_in_referring_expression_tasks.md)

</div>

<!-- RELATED:END -->
