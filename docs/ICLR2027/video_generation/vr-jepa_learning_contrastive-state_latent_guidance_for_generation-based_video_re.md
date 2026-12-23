---
title: >-
  [论文解读] VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning
description: >-
  [ICLR 2027][视频生成][视频生成推理] 本文提出 VR-JEPA，通过局部对比状态学习（LCL）与技能路由混合专家（SR-MoE）将 V-JEPA 潜空间预测器对齐到视觉推理逻辑，并用其自回归预测的潜轨迹引导 Wan2.2 视频生成模型，在 VBVR-Pro-Bench 上将任务成功率从 50.3% 提升至 56.0%（相对提升 11.33%）。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "视频生成推理"
  - "V-JEPA"
  - "局部对比状态学习"
  - "技能路由混合专家"
  - "潜空间轨迹引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning

**会议**: ICLR 2027  
**arXiv**: [2609.40129](https://arxiv.org/abs/2609.40129)  
**领域**: 视频生成  
**关键词**: 视频生成推理, V-JEPA, 局部对比状态学习, 技能路由混合专家, 潜空间轨迹引导  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/](https://papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/)  

## 一句话总结
本文提出 VR-JEPA，通过局部对比状态学习（LCL）与技能路由混合专家（SR-MoE）将 V-JEPA 潜空间预测器对齐到视觉推理逻辑，并用其自回归预测的潜轨迹引导 Wan2.2 视频生成模型，在 VBVR-Pro-Bench 上将任务成功率从 50.3% 提升至 56.0%（相对提升 11.33%）。

## 研究背景与动机
通过视频生成来展示中间状态演化和最终解题结果，正成为一种直观的视觉推理范式（如 Thinking with Video、VBVR-Wan2.2）。尽管视频扩散与流匹配模型已经能够合成画质逼真、时序连贯的视频，但去噪目标本身只关心视觉合理性，并不保证生成出的状态转移满足任务逻辑——模型常常画出看起来很自然的画面，却移动了错误的物体、破坏了几何约束或给出错误的物体关系。相比之下，V-JEPA 在特征空间而非像素空间预测未来，天然保留了场景内容与运动先验，适合作为生成模型的世界模型引导。

然而，将通用 V-JEPA 先验直接用于视觉推理存在两个核心瓶颈。第一，表征“场景通常会怎么动”并不等于预测“场景为了完成指令应该怎么动”：解题往往只取决于少数关键物体的位移或关系变化，大量背景和外观细节只是噪声，普通的特征预测损失难以聚焦于这些决定成败的局部状态转移。第二，视觉推理横跨物理动力学、空间规划、数量比较、抽象规则归纳等高度异质的认知技能，单一紧凑的稠密预测器难以用同一套参数同时刻画如此多样的状态演化模式。

本文选择将“任务相关的状态演化预测”与“像素级视频合成”解耦：先在冻结的 V-JEPA 2.1 潜空间里训练一个轻量级潜空间推理器（Latent Reasoner），再用其预测出的潜轨迹去条件化大型视频扩散主干。**核心 idea：利用成功参考视频与同条件生成候选视频之间的稠密 V-JEPA 特征差异进行局部对比状态监督，并结合基于锚点任务预训练的技能路由混合专家，预测符合任务逻辑的潜空间演化轨迹以引导视频生成。**

## 方法详解

### 整体框架
VR-JEPA 由**潜空间推理器（Latent Reasoner）**和**视频生成器（Video Generator）**两大阶段组成。给定初始图像 $x_0$ 与文本任务指令 $c$，冻结的 V-JEPA 2.1 编码器与可学习的状态 token 池化器先将初始场景压缩为紧凑的初始潜状态 $Z_0$（8 个 256 维 token）；随后 6 层自回归预测器结合 $Z_0$、指令 $c$ 以及最近最多 $H=4$ 步的预测状态，滚动预测未来 $T=9$ 步的潜状态轨迹 $\widehat{\mathcal{Z}} = (Z_0, \widehat{Z}_1, \dots, \widehat{Z}_T)$。在训练潜空间推理器时，LCL 负责把对比监督精准聚焦到关键帧与关键区域，SR-MoE 负责按任务与当前状态动态组合不同技能专家；推理与二阶段适配时，冻结潜空间推理器，通过双路轨迹条件接口（TCI）将预测轨迹注入 Wan2.2-14B DiT 的高噪声分支，最终合成满足推理约束的解题视频 $\widehat{V}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始图像 x0 + 任务指令 c"] --> B["冻结 V-JEPA 2.1 编码器<br/>+ 可学习池化器 → Z0"]
    B --> C["技能路由混合专家<br/>7 个技能专家 + Entmax1.5 稀疏路由"]
    C --> D["自回归预测潜轨迹<br/>Z0, Z1, ..., ZT"]
    E["成功参考视频 V+ 与<br/>同条件生成候选 V-"] --> F["局部对比状态学习<br/>分位数残差定位关键帧与 token"]
    F -->|训练期对比监督| C
    D --> G["双路轨迹条件接口<br/>语义记忆交叉注意力 + 调制残差"]
    G --> H["Wan2.2-14B DiT 视频生成器<br/>→ 推理视频 V"]
```

### 关键设计

**1. 局部对比状态学习：用稠密特征分位数残差定位任务关键状态与区域**

在视觉推理任务中，参考视频与生成视频之间往往夹杂着全局光照、纹理等无关差异，且用基线模型 VBVR-Wan2.2 在相同条件下生成的候选视频 $V^-$ 有时本身就是正确的，不能直接当成全局负样本。为此，LCL 在冻结 V-JEPA 2.1 的稠密特征网格上逐时间步对比参考视频 $V^+$ 与候选视频 $V^-$ 的余弦差异 $D_{t,n}$，并在每个状态内部减去 $q=0.75$ 分位数、仅保留正残差 $S_{t,n} = [D_{t,n} - \operatorname{Quantile}_q(D_{t,:})]_+$，从而滤除整图级别的肤浅外观偏移，只突出真正发生语义或结构偏离的局部区域。

基于这些正残差，模型在空间上取平均得到状态得分 $s_t$，并经线性裁剪（下界 $\tau_{\min}=0.1$，饱和界 $\tau_{\mathrm{full}}=0.2$）映射为状态权重 $a_t \in [0,1]$，自动过滤掉候选视频本身已做对或差异极小的帧。对于 $a_t > 0$ 的活跃状态，LCL 利用池化器的多头交叉注意力图，将归一化空间差异图投影到 $M=8$ 个紧凑潜 token 上，只有对差异区域的注意力超过均匀基线 $1/N$ 的 token 才会获得正权重 $b_{t,m}$。最终仅在筛选出的状态-token 集合 $\Omega$ 上施加加权余弦间隔损失，拉近一步预测与成功目标的距离、推远与错误候选的距离：

$$\mathcal{L}_{\mathrm{LCL}} = \frac{1}{|\Omega|} \sum_{(t,m) \in \Omega} a_t b_{t,m} \left[\mu + d(\widehat{Z}_{t,m}, Z^{+}_{t,m}) - d(\widehat{Z}_{t,m}, Z^{-}_{t,m})\right]_{+}$$

其中 $d(\cdot,\cdot)$ 为余弦距离，间隔 $\mu=0.05$，权重与双侧目标均阻断梯度。这种先筛帧、再筛 token 的局部对比机制避免了错误负样本带来的噪声，让预测器把容量集中在真正决定推理对错的局部演化上。

**2. 技能路由混合专家：锚点任务专精与无标注稀疏动态组合**

单一稠密预测器在面对跨度极大的视觉推理任务时容易互相干扰。SR-MoE 在 6 层预测器的最后两层中，在保留共享 FFN 的同时并联了 $K=7$ 个轻量级瓶颈适配器专家，分别对应视觉判别（VIS）、数值推理（NUM）、物体身份与持久性（IDN）、空间推理与规划（SPA）、物理动力学（DYN）、组合推理（CMP）和抽象规则归纳（ABS），并以固定残差系数 $\alpha=1$ 叠加到共享输出上。为了给专家建立清晰的技能基向量，作者从训练语料中为每个专家手工挑选 7 个互不相交的代表性锚点任务（共 49 个任务、49,000 条轨迹），先冻结共享主干单独预训练各专家。

在全量 100 个任务上做组合时，模型不依赖任何任务到专家的标注，也不加额外的负载均衡损失，而是让每层的路由器直接以当前状态均值、上一状态均值、两步状态差分以及任务上下文为输入，经 $\operatorname{Entmax}_{1.5}$ 输出归一化稀疏权重：

$$r_t^{(\ell)} = \left[\bar{H}_t^{(\ell)};\,\bar{H}_{t-1}^{(\ell)};\,\bar{H}_t^{(\ell)} - \bar{H}_{t-1}^{(\ell)};\,g^{(\ell)}\right], \qquad \pi_t^{(\ell)} = \operatorname{Entmax}_{1.5}\!\left(f_{\mathrm{route}}^{(\ell)}(r_t^{(\ell)})\right)$$

路由器完全由潜状态预测与对比目标端到端驱动，既能在迷宫（SPA 占 0.993）或乐高拼装（CMP 占 0.998）等单一技能任务上高度聚焦，也能在滑动拼图（SPA + CMP）或有向图最短路（SPA + VIS + NUM）等复合任务中按演化阶段动态混合多个专家。

**3. 双路轨迹条件接口：极低参数开销注入 Wan2.2 DiT**

直接微调整个 28.6B 参数的 Wan2.2 视频扩散主干代价高昂且容易破坏其原有生成质量。VR-JEPA 在第二阶段冻结训练好的潜空间推理器，仅在从 VBVR-Wan2.2 继承的高噪声分支上以双路轨迹条件接口（TCI）和 rank-32 LoRA 进行适配（保留低噪声分支不变）。TCI 包含两条互补路径：其一是**语义记忆适配器**（11.807M 参数），对预测潜轨迹做时序自注意力后投影为 Key/Value，供 DiT 视频 token 通过门控交叉注意力查询；其二是**轨迹调制适配器**（5.374M 参数），仿照 DiT 的自适应归一化调制机制，为自注意力与 MLP 分支的 shift、scale 和 residual-gate 参数预测与轨迹相关的残差偏移。

加上 38.093M 参数的潜空间预测器，VR-JEPA 相比 VBVR-Wan2.2 仅新增 55.274M 参数（仅占 28.578B DiT 参数量的 0.19%），却能将轨迹中编码的物体关系与时序演进精准传递到像素合成过程。

### 损失函数 / 训练策略
一阶段潜空间推理器在 100 个任务、共 10 万条参考轨迹及 10 万条 VBVR-Wan2.2 生成候选对上训练（冻结 V-JEPA 2.1 ViT-L 编码器，AdamW 全局 batch size 512）。基础预测目标结合了一步、两步自回归预测损失与 VISReg 正则项（$\lambda_2=2.0, \lambda_{\mathrm{reg}}=10^{-4}$），再与 LCL 损失合并为总目标 $\mathcal{L}_{\mathrm{reason}} = \mathcal{L}_{\mathrm{base}} + \lambda_{\mathrm{LCL}} \mathcal{L}_{\mathrm{LCL}}$（$\lambda_{\mathrm{LCL}}=0.05$）。优化采用五阶段渐进策略：共享基础预测器训练（20 epoch）→ 锚点任务专家预训练（20 epoch）→ 冻结专家初始化路由器（选第 4 epoch）→ 路由器与专家联合微调（2 epoch）→ 解冻预测器注意力、共享 FFN 与池化器全量精调（3 epoch）。

二阶段冻结潜空间推理器，使用流匹配（flow-matching）目标联合优化高噪声分支的 rank-32 LoRA（学习率 $10^{-5}$）与 TCI（学习率 $10^{-4}$），全局 batch size 64，共更新 2,000 步。

## 实验关键数据

### 主实验
在 VBVR-Pro-Bench（100 个视觉推理任务、每任务 5 个实例共 500 例，含 50 个域内 ID 任务与 50 个域外 OOD 任务，所有模型输出统一采样至真值帧数并缩放到 $512 \times 512$ 后用规则评测器打分）上的对比如下：

| 模型 | 类别 | Overall (%) | ID Avg (%) | ID Abst. | ID Know. | ID Perc. | ID Spat. | ID Trans. | OOD Avg (%) |
|------|------|-------------|------------|----------|----------|----------|----------|-----------|-------------|
| Wan2.2-I2V-A14B | 开源视频模型 | 18.2 | 15.7 | 12.3 | 15.2 | 15.0 | 17.0 | 23.3 | 20.7 |
| LTX-2.3-I2AV | 开源视频模型 | 11.2 | 10.6 | 9.3 | 12.3 | 9.7 | 13.6 | 5.1 | 11.9 |
| Veo 3.1 | 闭源视频模型 | 14.9 | 16.3 | 15.1 | 20.5 | 19.6 | 13.6 | 9.7 | 13.4 |
| Kling VIDEO 3.0 | 闭源视频模型 | 38.7 | 36.1 | 28.7 | 34.6 | 48.2 | 40.3 | 34.6 | 41.3 |
| Seedance 2.0 | 闭源视频模型 | 48.5 | 43.9 | 41.9 | 40.6 | 47.5 | 49.7 | 41.8 | **53.0** |
| VBVR-Wan2.2 | 视频推理基线 | 50.3 | 55.4 | 33.8 | 54.8 | 50.9 | 65.9 | 91.2 | 45.1 |
| **VR-JEPA (本文)** | **视频推理模型** | **56.0** | **65.9** | **56.3** | **63.8** | **61.8** | **69.1** | **91.4** | 46.1 |

### 消融实验
核心组件、表征空间与轨迹干预消融结果如下：

| 消融维度 | 配置 | Overall (%) | ID Avg (%) | OOD Avg (%) | 说明 |
|----------|------|-------------|------------|-------------|------|
| 核心组件 | Dense baseline（无 LCL / SR-MoE） | 53.9 | 63.4 | 44.4 | 仅用基础 V-JEPA 潜轨迹引导 |
| 核心组件 | + LCL | 55.1 | 64.9 | 45.3 | 总体 +1.2 pp，ID/OOD 同步提升 |
| 核心组件 | + SR-MoE | 55.5 | 65.2 | 45.9 | 总体 +1.6 pp，OOD 增益更显著 |
| 核心组件 | Full model（LCL + SR-MoE） | **56.0** | **65.9** | **46.1** | 两者互补，三项均值均为最优 |
| 表征空间 | DINOv3 初始帧静态特征 | - | 62.8 | 45.3 | 缺少动态轨迹演化 |
| 表征空间 | DINOv3 预测潜轨迹 | - | 65.3 | 43.8 | ID 提升但 OOD 明显回落 |
| 表征空间 | V-JEPA 2.1 预测潜轨迹（VR-JEPA） | - | **65.9** | **46.1** | 相比 DINOv3 轨迹 ID +0.6 / OOD +2.3 pp |
| 轨迹干预 | 移除全部轨迹条件 | - | 51.5 | 44.9 | ID 骤降 14.4 pp，证实生成依赖轨迹 |
| 轨迹干预 | 替换为其他样本的预测轨迹 | - | 58.5 | 45.9 | ID 下降 7.4 pp，说明依赖样本特异内容 |

### 关键发现
- **LCL 与 SR-MoE 互补且增益稳定**：仅用稠密 V-JEPA 轨迹引导就已经将 VBVR-Wan2.2 从 50.3% 拉升至 53.9%（+3.6 pp）；单独加入 LCL 与 SR-MoE 分别再提 1.2 pp 和 1.6 pp，联合使用达到 56.0%，其中 ID 抽象推理（Abst.）比 VBVR-Wan2.2 暴涨 22.5 pp（33.8% → 56.3%），感知（Perc.）提升 10.9 pp。
- **时空动态先验优于静态语义特征**：与参数量相当的 DINOv3 相比，V-JEPA 2.1 潜轨迹在 OOD 任务上高出 2.3 pp（46.1% vs. 43.8%），而 DINOv3 做轨迹预测反而比只用静态初始帧在 OOD 上降了 1.5 pp，说明静态表征空间难以支撑域外动态演化的泛化。
- **学习型路由与联合微调缺一不可**：在路由消融中，均匀路由（63.9% / 44.7%）甚至不如推理期关闭全部专家的 Shared FFN（64.2% / 44.7%），随机路由增益也很微弱（64.8% / 44.8%），唯有状态条件学习路由达到 65.9% / 46.1%。二阶段适配中，仅调 LoRA（57.4% / 45.5%）或仅调 TCI（63.1% / 43.7%）均弱于两者联合微调（65.9% / 46.1%）。
- **ID 与 OOD 增益存在明显不对称**：轨迹干预实验显示，在 ID 上去掉轨迹条件会暴跌 14.4 pp、跨样本替换会跌 7.4 pp；但在 OOD 上跨样本替换几乎不掉点（46.1% → 45.9%），且总分仍落后闭源的 Seedance 2.0（53.0%），说明潜空间预测器的样本特异泛化能力目前主要集中在域内任务族。

## 亮点与洞察
- **用分位数残差把“含噪生成候选”变成精准局部负样本**：很多生成式推理方法苦于基线生成的候选视频并不总是错的、或者存在无关背景偏移；本文直接在 V-JEPA 稠密特征里减去状态内 75% 分位数并用池化注意力回传到 token，既自动剔除了已做对的候选帧，又免去了人工错误标注。
- **先锚点初始化、再无标注端到端路由的 SR-MoE 范式**：直接从零训练 MoE 容易出现路由坍缩或专家同质化，本文先用 49 个锚点任务给 7 个专家打下明确的技能分工，再用 $\operatorname{Entmax}_{1.5}$ 在无专家标签和无负载均衡损失下完成跨任务稀疏组合，实现了“单技能聚焦 + 复合任务混用”的自然涌现。
- **极轻量的世界模型外挂思路**：只增加 55.274M 参数（不到 28.6B DiT 的 0.2%）就给大型视频生成模型补上了显式潜空间规划层，这一“冻结 JEPA 编码器 + 轻量技能 MoE 预测器 + 双路 TCI 注入”的设计很容易迁移到具身操作视频规划、物理仿真生成等需要长程逻辑约束的视频生成任务中。

## 局限与展望
- **域外（OOD）泛化仍明显受限**：VR-JEPA 在 ID 上领先 VBVR-Wan2.2 高达 10.5 pp，但在 OOD 上仅提升 1.0 pp（45.1% → 46.1%），且在 OOD 空间推理上反而低于 VBVR-Wan2.2（65.2% vs. 72.2%），同时与 Seedance 2.0 的 OOD 得分（53.0%）仍有近 7 pp 差距；轨迹干预实验也表明生成器在 OOD 上对预测轨迹的样本特异内容依赖较弱。
- **依赖同分布候选生成与人工技能划分**：LCL 需要提前用 VBVR-Wan2.2 为 10 万条训练样本逐一采样负候选视频，离线数据构造开销较大；SR-MoE 的 7 类技能定义及 49 个锚点任务仍依赖人工筛选，如何扩展到开放域任务或自动发现技能聚类值得进一步研究。
- **单评测基准与固定短时域**：目前定量实验仅在 VBVR-Pro-Bench（500 个规则评测样本）上进行，且潜轨迹长度固定为 10 步（$T=9$）；未来可探索可变步长自适应规划，以及结合 VLM 奖励或测试时搜索进一步增强 OOD 推理可靠性。

## 相关工作与启发
- **vs VBVR-Wan2.2**：VBVR-Wan2.2 直接在 VBVR 推理数据上微调 Wan2.2-I2V-A14B，不改变架构也不引入显式状态预测；VR-JEPA 在其之上外挂仅 55.3M 参数的潜空间推理器与 TCI，将推理逻辑预测从像素去噪中解耦，在 ID 任务上实现大幅跃升。
- **vs PhysVideoGenerator / WMReward**：这两类方法同样利用 V-JEPA 改善视频生成，但主要聚焦于物理合理性（采样打分或从噪声潜变量预测物理特征）；VR-JEPA 进一步面向多技能视觉问题求解，通过 LCL 和 SR-MoE 让 V-JEPA 预测器对齐任务级逻辑规则。
- **vs Wan-R1 / VLMs are Good Teachers**：它们直接对视频生成器施加可验证强化学习或 VLM 测试时优化；VR-JEPA 走的是互补路线，把对比纠错前移到低维紧凑的潜空间预测器中，推理时无需昂贵的测试时多轮优化即可一次性引导生成。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将局部对比状态学习与锚点初始化的技能 MoE 结合进 V-JEPA 潜轨迹引导，把“逻辑规划”与“像素生成”优雅解耦。
- 实验充分度: ⭐⭐⭐⭐ 主实验覆盖开源、闭源及推理基线，消融涵盖组件、表征空间、路由、微调策略与轨迹干预，唯一缺憾是仅在单个基准上验证。
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，公式定义与实现超参（附录完整给出）交代透彻，图文配合直观。
- 价值: ⭐⭐⭐⭐ 以极低参数开销（+0.19%）显著提升生成式视频推理能力，为世界模型引导视频生成提供了可复用的架构范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] EPiC: Efficient Video Camera Control Learning with Precise Anchor-Video Guidance](../../ICML2026/video_generation/epic_efficient_video_camera_control_learning_with_precise_anchor-video_guidance.md)
- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)
- [\[ICLR 2027\] Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)
- [\[CVPR 2026\] Thinking with Video: Video Generation as a Promising Multimodal Reasoning Paradigm](../../CVPR2026/video_generation/thinking_with_video_video_generation_as_a_promising_multimodal_reasoning_paradig.md)
- [\[ECCV 2026\] AR-CoPO: Align Autoregressive Video Generation with Contrastive Policy Optimization](../../ECCV2026/video_generation/ar-copo_align_autoregressive_video_generation_with_contrastive_policy_optimizati.md)

</div>

<!-- RELATED:END -->
