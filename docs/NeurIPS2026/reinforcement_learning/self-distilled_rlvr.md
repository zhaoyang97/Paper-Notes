---
title: >-
  [论文解读] Self-Distilled RLVR
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][强化学习][自蒸馏] RLSD 用可验证奖励决定轨迹中 token 优势的正负，用参考答案条件下的自蒸馏信号调整各 token 的优势幅度，在五项多模态推理评测中取得 56.18% 的平均准确率。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "自蒸馏"
  - "信用分配"
  - "真实奖励验证"
  - "特权信息泄漏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self-Distilled RLVR

**会议**: NeurIPS 2026  
**arXiv**: [2604.03128](https://arxiv.org/abs/2604.03128)  
**OpenReview**: [https://openreview.net/forum?id=TAt6jrbMb8](https://openreview.net/forum?id=TAt6jrbMb8)  
**论文**: [https://arxiv.org/abs/2604.03128](https://arxiv.org/abs/2604.03128)  
**领域**: 强化学习  
**关键词**: 强化学习, 自蒸馏, 信用分配, 真实奖励验证, 特权信息泄漏  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/](https://papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/)  

## 一句话总结
RLSD 保留 GRPO 的组相对优势符号，用参考答案条件下的自蒸馏信号调整各 token 的优势幅度，在五项多模态推理评测中比 GRPO 平均高 2.32 个百分点。

## 研究背景与动机
在基于可验证奖励的强化学习（RLVR）中，验证器能判断最终答案是否正确，却不会标记是哪一步决定了结果。GRPO 因而给同一条回复中的每个 token 相同的优势：关键计算与过渡措辞得到同样的强化或惩罚。在策略蒸馏（OPD）能让外部教师逐 token 评估学生采样的回复，但需要维护额外的教师模型，而且直接比较 token 分布要求词表兼容。

在策略自蒸馏（OPSD）用同一模型担任两种角色，让教师额外看到参考答案或参考推理。原文图 2–3 显示，在所测设置下，OPSD 的验证准确率先升后降，模型在测试时还会提及并未提供的参考解。论文将这种输出行为称为「特权信息泄漏」；它不等同于实测模型逐字复现了参考答案。

**核心 idea：不让学生模仿见过参考信息的教师分布，而只用参考答案带来的概率变化，调整每个 token 从环境奖励分到的信用。**

## 方法详解

### 整体框架
给定一道题，学生先生成一组候选回复，验证器按最终答案判对错，将二元奖励在组内中心化并标准化，得到每条回复的组相对优势 $A$。教师拿着参考答案重读同一批回复，计算各采样 token 的特权信息增益；方向感知重加权结合该增益与 $A$ 的符号，再由裁剪与退火限制重加权幅度。训练用得到的 token 优势替换 GRPO 的统一优势；推理只用学生策略和题目，不用教师或参考答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["题目与学生策略"] --> B["在策略采样<br/>生成一组回复"]
    B --> C["验证最终答案<br/>计算组相对优势"]
    B --> D["特权信息增益<br/>同一回复，有无参考答案"]
    C --> E["方向感知重加权"]
    D --> E
    E --> F["裁剪与退火"]
    F --> G["更新学生策略"]
```

### 关键设计
**1. 特权信息增益：比较同一 token 在两种上下文中的概率**

对学生已经采样的 $y_t$，两路评估都看到同一道题和同一个回复前缀。区别仅在于教师分支额外输入最终参考答案 $r$；概念上师生来自同一个模型，实验中教师使用定期同步的快照。记 $P_T$、$P_S$ 为这两路分别赋给 $y_t$ 的概率。二者的对数差 $\Delta_t=\operatorname{sg}(\log P_T-\log P_S)$ 表示加入参考答案后该 token 概率上升还是下降。停止梯度算子 $\operatorname{sg}$ 保证这个差值只用于计权，不产生模仿教师分布的梯度。教师不重新生成回复，每条回复只多一次教师前向评估。

**2. 方向感知重加权：正优势用原比值，负优势用倒数**

维护原来的奖惩符号还不够：如果正确和错误回复都用同一个证据比，教师支持的 token 会同时得到更强的奖励和更强的惩罚。RLSD 因此按优势符号翻转对数差：

$$
w_t=\exp\!\bigl(\operatorname{sign}(A)\Delta_t\bigr).
$$

在有对有错的组里，正确回复用 $P_T/P_S$，受到参考答案支持的 token 得到更多正信用；错误回复用 $P_S/P_T$，被参考答案压低概率的 token 承担更多负信用。概率不变的 token 权重为 $1$；若 $A=0$，重加权后也仍为零。附录 A.5 的贝叶斯解释针对原始比值 $P_T/P_S$，而不是负优势时取倒数的 $w_t$：若两路能一致地近似同一联合分布的相应条件概率，原始比值近似 $P(r\mid x,y_{\le t})/P(r\mid x,y_{<t})$。这描述的是相容性证据，不是该 token 对正确性的因果贡献。

**3. 裁剪与退火：限制教师可以重新分配多少信用**

算法 1 把 $w_t$ 裁到 $[1-\epsilon_w,1+\epsilon_w]$，再与权重 $1$ 插值，以免个别概率比压过组相对优势：

$$
\hat A_t=A\bigl[(1-\lambda)+\lambda\operatorname{clip}(w_t,1-\epsilon_w,1+\epsilon_w)\bigr].
$$

实验使用 $\epsilon_w=0.2$，$\lambda$ 从 $0.5$ 在前 50 个训练步线性降为 $0$，所以起始乘数范围仅为 $[0.9,1.1]$，其后逐步收窄。正乘数保证单个采样 token 的优势符号不变，但改变各项的相对权重仍可改变聚合后的参数梯度方向。附录 A.6 说明的是符号保持、不引入教师指定的额外模仿目标、以及教师乘数有界；这些性质不能保证模型输出中绝无泄漏，也不能证明训练必然收敛。

### 损失函数 / 训练策略
按 §4.2 的描述，在 GRPO 的裁剪代理目标中把 $A$ 换成 $\hat A_t$。当前与旧策略的概率比仍用于 GRPO 的策略裁剪，它和教师与学生之间用于分配信用的证据比不同。原文式 (16) 写的是对证据权重取最小值的表达式，未写 GRPO 的策略概率比；这里按算法 1 的优势计算和 §4.2 的接入说明解读，不把两式视作等价。

实验中的 GRPO 系方法用下侧 $0.2$、上侧 $0.28$ 的策略裁剪阈值，不加 KL 惩罚或熵正则。RLSD 不增加蒸馏损失或辅助价值头；教师每 10 个训练步与学生同步一次，中间冻结。$\lambda=0$ 后优势构造回到标准 GRPO，但训练仍从已被早期加权改变的策略继续。

## 实验关键数据

### 主实验
基座为 Qwen3-VL-8B-Instruct，在 MMFineReason-123K 上后训练；该难例子集保留 Qwen3-VL-4B-Thinking 独立采样 4 次均答错的题。训练每题采样 8 条回复（温度 1.0），训练和评测的提示、回复上限各为 4096 token。GRPO、GRPO + OPSD 与 RLSD 的学习率为 $10^{-6}$，OPSD 和 SDPO 为 $10^{-5}$；特权上下文也不同：OPSD 为已验证的参考推理，SDPO 为先前成功的回复，RLSD 仅用最终参考答案。下表为原文表 2，每项及五项等权平均均用准确率（%）。

| 模型 / 方法 | MMMU | MathVista | MathVision | ZeroBench | WeMath | 平均准确率 |
|-------------|------|-----------|------------|-----------|--------|------------|
| Base LLM（未做本文后训练） | 62.44 | 73.80 | 47.37 | 19.76 | 54.10 | 51.49 |
| GRPO（标准 RLVR） | 65.11 | 76.20 | 48.82 | 22.60 | 56.57 | 53.86 |
| OPSD（在策略自蒸馏） | 63.82 | 75.10 | 47.53 | 21.06 | 54.95 | 52.49 |
| SDPO（丰富反馈自蒸馏） | 65.11 | 74.00 | 47.27 | **25.15** | 52.19 | 52.74 |
| GRPO + OPSD（损失线性混合） | 63.22 | 75.90 | 48.52 | 22.16 | 54.76 | 52.91 |
| **RLSD（本文方法）** | **67.22** | **78.10** | **52.73** | 24.85 | **58.00** | **56.18** |

### 消融实验
图 3 改的是 OPSD 的蒸馏目标，并非逐项移除 RLSD 组件；图 1 比较训练步数，也不等同于比较墙钟时间或总算力。

| 原文依据 | 比较 | 观察 | 解读边界 |
|----------|------|------|----------|
| 图 1(b) | RLSD（200 步）与 GRPO（200 / 400 步） | RLSD 在 200 步已超过 400 步 GRPO | 原文缓存的图注未列 400 步精确平均值 |
| 图 3(a,b) | 完整词表、教师 Top-1、学生 Top-1；跟踪 100 步 | 三种 OPSD 变体的泄漏计数均上升；教师 Top-1 最严重，学生 Top-1 最轻 | 不能由此得出 RLSD 的泄漏计数为零 |
| 图 3(c) | OPD 与 OPSD 的在策略师生 KL | OPD 持续下降；OPSD 短暂下降后趋于平台 | 曲线与 KL 下界相容，但不证明已到理论最优点 |
| 图 5(c) | RLSD 训练中的裁剪比例 | 约 3%–6% | 裁剪触发比例，不是准确率或泄漏率 |

### 关键发现
- **收益集中在哪些任务**：平均准确率较基座高 4.69 个百分点、较 GRPO 高 2.32 个百分点、较 GRPO + OPSD 高 3.27 个百分点。相对 GRPO，MathVision 高 3.91 个百分点；但 ZeroBench 比 SDPO 低 0.30 个百分点。
- **训练动态**：图 5 的 200 步内，RLSD 比 GRPO 起步更快、训练奖励更高且保持较高的策略熵；这是观测结果，不能单凭熵曲线确认机制或长程收敛。
- **定性信用分配**：图 6 的正确轨迹中，计数和减法得到较大正信用；错误轨迹中，误读条形图对应的等式与错误答案受到较重惩罚。这两个案例不是系统的步骤级归因评估。

## 亮点与洞察
- **把 KL 下界与训练行为分开**：§3.2.1 与附录 A.1 对固定教师、固定题目和回复前缀下的正向 KL 给出分解。对参考信息取期望后，损失等于边缘教师与学生的 KL 加上 $I(Y_t;R\mid X,Y_{<t})$。学生能表示教师边缘分布时只能消除前一项；后一项仅在教师分布确实随隐藏参考变化时为正，且会随教师跨步变化。
- **单样本偏差不等于平均梯度偏差**：附录 A.2 的参考特定偏差在上述固定上下文中均值为零，但可以影响单次更新；方差一般还含跨 token 候选项的协方差，不能仅由互信息推出单调关系，更不能仅凭 KL 下界推出训练崩溃。图 3 提供的是这组实验下的行为证据。
- **只需结果级参考**：RLSD 不要求经过验证的逐步推理轨迹。它不是零计算开销，而是用额外一次教师前向换取 token 级权重，不另引入外部大教师或过程奖励模型。

## 局限与展望
- **实证范围**：可核对的结果限于一个多模态基座和困难子集。原文 §8 提及文本推理、视频理解及其他模型的初步结果，但本版本未给出相应数字。
- **证据不等于归因**：贝叶斯解释依赖两路条件概率的一致近似；参考提示过长或模型理解不足时，比值可能有噪声。训练符号保持也无法修正错误的验证器判断。
- **缺少单项归因**：报告未独立量化符号感知、裁剪、退火和教师快照频率各自的效果；比较不同基线时也需考虑学习率和特权信息来源的差异。

## 相关工作与启发
- **vs GRPO [1]**：验证器仍决定轨迹级优势；RLSD 只改变同一轨迹内各采样 token 的权重。
- **vs OPSD / SDPO [7, 8]**：两条基线利用特权上下文提供蒸馏监督；RLSD 将特权信号限定为停止梯度的优势乘数，不拟合教师分布。
- **vs OPD / MOPD [4, 6]**：RLSD 不使用独立训练的大教师；表 2 的 GRPO + OPSD 对比项受 MOPD 启发，却不是对原版 MOPD 的直接比较。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从信息不对称切入，将教师的概率差异用于信用分配而不是模仿。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖五项多模态推理评测及诊断，仍需更广模型覆盖与组件消融。
- 写作质量: ⭐⭐⭐⭐⭐ 从理论动机到算法流程衔接清楚，但需区分式 (16) 与实际接入描述。
- 价值: ⭐⭐⭐⭐⭐ 提供了一种不需要外部教师模型或逐步标注的 RLVR 信用分配方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Beyond Pass@1: Self-Play with Variational Problem Synthesis Sustains RLVR](../../ICLR2026/reinforcement_learning/beyond_pass_1_self-play_with_variational_problem_synthesis_sustains_rlvr.md)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](self-improving_world_modelling_with_latent_actions.md)
- [\[ICML 2026\] Beyond the Proxy: Trajectory-Distilled Guidance for Offline GFlowNet Training](../../ICML2026/reinforcement_learning/beyond_the_proxy_trajectory-distilled_guidance_for_offline_gflownet_training.md)
- [\[NeurIPS 2026\] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)
- [\[NeurIPS 2026\] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR](not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr.md)

</div>

<!-- RELATED:END -->
