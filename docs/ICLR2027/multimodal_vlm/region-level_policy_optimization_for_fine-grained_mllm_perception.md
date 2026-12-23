---
title: >-
  [论文解读] Region-Level Policy Optimization for Fine-grained MLLM Perception
description: >-
  [ICLR 2027][多模态VLM][多模态大语言模型] 本文提出面向多模态大语言模型细粒度感知的区域级策略优化框架 Vision-RL2，利用冻结 MLLM 阅读器的答案似然变化对轻量级候选区域预测器进行减法剪枝与加法补全，并结合稀疏视觉编码，在无需区域标注且仅微调极少量参数的情况下，以约 $4\times$ 更少的视觉 token 超越满预算基座模型及全参微调 SOTA。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "多模态大语言模型"
  - "细粒度视觉感知"
  - "区域级强化学习"
  - "稀疏视觉编码"
  - "视觉 Token 效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Region-Level Policy Optimization for Fine-grained MLLM Perception

**会议**: ICLR 2027  
**arXiv**: [2609.19745](https://arxiv.org/abs/2609.19745)  
**OpenReview**: [https://openreview.net/forum?id=YoY3Gk7Syu](https://openreview.net/forum?id=YoY3Gk7Syu)  
**代码**: [https://github.com/YuHengsss/VisionRL2](https://github.com/YuHengsss/VisionRL2)  
**领域**: 多模态 VLM  
**关键词**: 多模态大语言模型, 细粒度视觉感知, 区域级强化学习, 稀疏视觉编码, 视觉 Token 效率  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/](https://papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/)  

## 一句话总结
本文提出面向多模态大语言模型细粒度感知的区域级策略优化框架 Vision-RL2，利用冻结 MLLM 阅读器的答案似然变化对轻量级候选区域预测器进行减法剪枝与加法补全，并结合稀疏视觉编码，在无需区域标注且仅微调极少量参数的情况下，以约 $4\times$ 更少的视觉 token 超越满预算基座模型及全参微调 SOTA。

## 研究背景与动机
当前多模态大语言模型（MLLM）在细粒度视觉感知任务（如小字识别、远景目标、高分辨率密集场景）上仍容易出错，主流做法是直接提高输入分辨率（如切片拼接或原生动态分辨率编码）。然而，高分辨率图像中与答案相关的证据往往只占很小一块区域，全局均匀加密视觉 token 会使视觉编码器与语言模型预填充（prefilling）的计算开销急剧膨胀。作者通过一组受控分辨率诊断实验发现，细粒度感知背后的两个核心操作——「定位感兴趣区域（RoI）」与「识别区域内容」——对分辨率的需求存在显著不对称：在相同答题存活率下，定位环节对 token 压缩的容忍度大约是识别环节的 $3$–$4\times$。这为「低分辨率粗看定位 + 高分辨率细看证据」的分辨率解耦推理提供了定量依据。

现有解耦或缩放路线各有瓶颈。以「用图像思考（thinking with images）」为代表的坐标解码或迭代视觉搜索方法（如 DeepEyes、P2R、ViCrop）能够直接接收答案级监督，但每次推理都需要完整模型前向传播、多轮交互或显式生成坐标序列，路由延迟高昂，且依赖基座本身的 grounding 能力；特权视角蒸馏方法（如 ZwZ、Vision-OPD）则需全参数微调主干模型，无法产出可复用的轻量定位器。相比之下，SD-RPN 在 MLLM 中间层挂载轻量级候选区域预测网络，通过自蒸馏响应到图像的注意力图实现单次前向无解码路由，速度快得多，但它依赖的 token 级注意力伪标签既会保留无关的干扰激活，又会漏掉注意力较弱的关键证据。更棘手的是，由于 RoI 热图必须经过离散阈值化、连通域提取和裁剪重编码才能送入后续答题，答案层面的梯度无法反向传回热图；同时开放式细粒度 VQA 的真实证据区域本身往往难以用唯一边界框标注。

本文的切入角度是绕开几何坐标标注和不可微的裁剪环节，直接以空间连通的候选区域为动作单元，用冻结 MLLM 阅读器对标准答案的似然变化作为功能性反馈，对轻量级 RoI 预测器做强化学习优化。**核心 idea：提出区域级策略优化框架 Vision-RL2，将候选区域视为离散动作，由冻结 MLLM 阅读器以留一法（leave-one-out）评估每个区域对标准答案似然的功能贡献，结合噪声校准的减法剪枝、多深度注意力引导的加法恢复以及推理期稀疏视觉编码，在不微调主干模型、不采样生成轨迹、不需要区域标注的前提下，让轻量级预测器学会输出最小充分证据支撑。**

## 方法详解

### 整体框架
Vision-RL2 建立在轻量级候选区域预测器 SD-RPN 之上：复用冻结 MLLM 的前 $B$ 层作为特征提取主干，外挂 3 个可训练 Transformer 块，在预填充阶段由最后一个 token 预测整张低分辨率图像的稠密 RoI 概率图，且整个训练与推理过程均保持主干 MLLM 参数冻结。训练阶段，系统先通过统一的区域提取算子将预测热图与训练专用的响应注意力图转化为连通区域，再由冻结 MLLM 阅读器通过留一法逐一计算每个区域对标准答案的功能贡献；随后，噪声校准的减法策略剪除无贡献的干扰区域，多深度注意力引导的加法策略补全漏检的关键证据，共同回传梯度更新轻量预测器。推理阶段则无需答案和注意力图，仅凭单次轻量预测得到的 RoI，通过稀疏视觉编码将有限的裁剪 token 预算全部集中于前景证据区域，并复用源图的 KV 缓存完成高效作答。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像与问题<br/>低分辨率预填充"] --> B["轻量 RoI 预测器<br/>输出稠密 RoI 热图"]
    B --> C["区域级功能贡献评估<br/>连通域提取 + 冻结阅读器留一法打分"]
    C -->|预测区域集| D["噪声校准的减法策略优化<br/>对照区域标定底噪并剪除干扰"]
    C -->|多层残差候选| E["多深度注意力引导的加法策略恢复<br/>独立评估并补全漏检证据"]
    D --> F["更新轻量预测器参数<br/>主干 MLLM 全程冻结"]
    E --> F
    F -->|推理阶段单次前向| G["稀疏视觉编码与推理复用<br/>前景放大丢弃背景 + KV 缓存复用"]
```

### 关键设计

**1. 区域级功能贡献评估：用冻结阅读器的留一法似然变化替代几何标注与响应采样**

如果直接把稠密 RoI 热图上的每个网格单元当作独立二元动作，不仅动作空间呈指数级爆炸，而且孤立的像素块无法构成可裁剪的语义证据。为此，本文先用一个共享的区域提取算子将空间热图转化为连贯的候选区域：对热图做高斯平滑（$\sigma_g=1.0$）后，以峰值相对阈值（$\rho=0.3$）二值化并提取连通分量（同时丢弃峰均比低于 $3.0$ 的弥散无效图）。任意保留区域集合对应的网格掩码经上采样后，将掩码外部像素替换为图像各通道均值，得到遮挡图像 $I[M]$，作为冻结 MLLM 阅读器的唯一视觉输入。

为避免强化学习中常见的自回归采样开销与二值准确率稀疏奖励问题，本文直接用冻结 MLLM 对标准答案 $y^\star$ 做 teacher-forcing，取各答案 token 条件概率几何平均的对数几率（log-odds）作为掩码的功能得分 $h_\phi(M) = \operatorname{logit}(P_\phi(M))$。在此基础上，任一区域 $R$ 相对于参考掩码 $M_{\mathrm{ref}}$ 的功能贡献定义为将其移除后的得分落差（裁剪至 $[-5, 5]$）：

$$\Delta_\phi(R \mid M_{\mathrm{ref}}) = h_\phi(M_{\mathrm{ref}}) - h_\phi(M_{\mathrm{ref}} \ominus R)$$

正值说明移除该区域会削弱对标准答案的支持，即该区域承载了有效证据。该估计器不依赖区域产生来源，且对 $n$ 个区域只需 $n+1$ 次阅读器前向计算（1 次参考掩码 + $n$ 次单区域移除），无需组合搜索、响应采样或思维链轨迹。

**2. 噪声校准的减法策略优化：通过对照区域动态标定底噪，精准剪除冗余预测**

从当前策略热图提取并按区域内平均 RoI logit 排序，保留前 $K \le 6$ 个预测区域构成完整掩码 $M_{\mathrm{p}}$，并计算每个预测区域的留一法贡献 $\Delta_k^{\mathrm{p}}$。然而，即使移除毫无关联的背景区域，阅读器输出似然也会产生微小抖动，且抖动幅度随样本和模型规模变化。为此，本文在预测区域膨胀后的外部低概率区（$\bm{P}_\theta < 0.02$）生长出 2 个面积与预测区域中位数匹配的对照区域，以加入对照区域引起的得分变化最大值乘以系数 $\kappa$（并截断在 $b_{\max}=1.0$）作为样本级噪声底线 $b$。

由于连通域提取本身不可微，本文利用每个区域内可微的平均 logit $z_k$ 构造分类移除策略：把「保持完整」的得分设为 $0$，把「移除第 $k$ 个区域」的得分设为 $-z_k$，经 softmax 得到各单区域移除动作的概率 $\pi_\theta^{\mathrm{sub}}(a_k \mid x)$（仅保留移除后前景非空的动作）。再以噪声底线与贡献之差经组内标准差归一化作为优势函数：

$$A_k^{\mathrm{p}} = \frac{b - \Delta_k^{\mathrm{p}}}{s_{\mathrm{p}} + \varepsilon_{\mathrm{adv}}}, \qquad \mathcal{L}_{\mathrm{sub}} = -\frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} A_k^{\mathrm{p}} \log \pi_\theta^{\mathrm{sub}}(a_k \mid x)$$

所有候选移除均完整评估而无需采样。当 $\Delta_k^{\mathrm{p}} > b$ 时，移除该区域获得负优势，梯度会推高其 logit 以保留该证据；反之则压低其置信度将其剪除。这种竞争性归一化结构与「在多个互斥单区域移除中做决策」的任务结构天然匹配。

**3. 多深度注意力引导的加法策略恢复：借用跨层响应注意力补全被漏检的关键证据**

仅靠减法策略无法修复初始预测器漏掉关键证据的情况。由于不同样本的答案相关注意力会涌现在 MLLM 的不同深度，训练阶段本文从冻结 MLLM 的 6 个均匀分布层（第 7、11、15、19、23、27 层）提取响应到图像的注意力图，通过同一区域算子提取连通域后扣除已预测掩码 $M_{\mathrm{p}}$，将跨层重叠的残差区域合并，选出最多 $J \le 4$ 个补充候选区域 $\mathcal{R}_{\mathrm{s}}$。

在合并后的增广掩码 $M_{\mathrm{aug}} = M(\mathcal{R}_{\mathrm{p}} \cup \mathcal{R}_{\mathrm{s}})$ 上，同样用留一法计算每个补充候选的贡献 $\Delta_j^{\mathrm{s}} = \Delta_\phi(R_j^{\mathrm{s}} \mid M_{\mathrm{aug}})$。与减法组不同，此处不再施加对照噪声底线（因为对无贡献候选而言，不被纳入本身就是零梯度默认状态，加底线反而会压制弱但真实的有效恢复），也不做跨候选 softmax 竞争，而是让每个补充区域独立通过其区域内平均纳入对数似然 $\ell_\theta^+(R_j^{\mathrm{s}}) = \frac{1}{|R_j^{\mathrm{s}}|}\sum_{u \in R_j^{\mathrm{s}}} \log \bm{P}_\theta(u)$ 接收优势加权更新：正贡献拉升该区域概率以找回证据，负贡献则进一步抑制。

**4. 稀疏视觉编码与推理复用：将固定裁剪预算全部投入前景证据并复用预填充缓存**

在推理阶段，常规两阶段方法对预测的外接框做稠密重编码，框内大量背景区域仍会稀释关键证据的有效分辨率。基于经过 RL 提纯的 RoI 预测，本文取出所有预测前景区域的单一最小外接框（多区域共用一个外接框而非各自独立裁剪，从而在共享坐标系下保留区域间的相对空间位置关系），计算前景占比 $\rho_{\mathrm{fg}} \in (0, 1]$，随后将该裁剪框按空间倍率 $\eta = \min(\sqrt{1/\rho_{\mathrm{fg}}}, \eta_{\max})$ 放大重编码，并仅保留前景对应的视觉 token，背景 token 既不进入视觉编码器也不进入 LLM。

为了不破坏空间几何结构，视觉编码器与 LLM 的位置编码均在丢弃背景之前基于完整的放大外接框网格分配，使稀疏 token 集合在位置表示上与稠密编码完全一致。由于面积按 $\eta^2$ 放大而仅保留比例 $\rho_{\mathrm{fg}}$，最终前景 token 数 $\rho_{\mathrm{fg}}\eta^2 N_{\mathrm{crop}}$ 约等于原稠密裁剪预算 $N_{\mathrm{crop}}$，却让有效证据获得了 $\eta\times$ 的空间分辨率。此外，第二阶段不再重复编码源图 token，且直接复用首轮预测前向中部分 LLM 层的源图 KV 缓存；外挂的 3 层 RPN 仅耗时 31–49 ms，路由成本比注意力搜索或坐标解码低约 $30\times$。

### 损失函数 / 训练策略
为防止冻结阅读器在所有候选掩码下都难以答对的样本因组内归一化放大梯度噪声，本文为每个样本引入脱离计算图的可达性权重 $w_i$（取减法组内最高标准答案概率与其指数移动平均之比并截断至 $[0, 3]$）。同时引入相对冻结初始 SD-RPN 概率图 $\bm{P}_{\theta_0}$ 的逐单元伯努利 KL 锚定损失 $\mathcal{L}_{\mathrm{KL}}$ 以防止分布漂移；当某样本预测结果坍缩为单一连通域（$K_i = 1$）而无法做相对移除时，减法损失置零，改由指向二值化初始前景的交叉熵损失 $\mathcal{L}_{\mathrm{K1}}$ 维持单区域支撑。总目标为：

$$\mathcal{L}_i = \mathcal{L}_{\mathrm{KL},i} + w_i\left(\mathcal{L}_{\mathrm{sub},i} + \mathcal{L}_{\mathrm{add},i}\right) + \mathbf{1}[K_i = 1]\,\mathcal{L}_{\mathrm{K1},i}$$

训练数据仅使用 7K 条来自 VisualCoT 的问答对（5K InfographicVQA、1K TextVQA、1K DocVQA），从各子集 10K 候选中按初始 SD-RPN 区域移除奖励的标准差取前半高信息量样本。训练时源图视觉 token 上限为 576，使用 AdamW 优化器（无权重衰减）、全局 batch size 32、峰值学习率 $1.5 \times 10^{-5}$、余弦退火与 0.2 线性预热，仅训练 1 个 epoch；在 Qwen3.5-4B/9B（$B=21$）、Qwen2.5-VL-7B（$B=18$）以及无视觉编码器架构 Gemma-4-12B（$B=27$）上复用同一套超参配方，全程只更新外挂的 3 个轻量预测块。

## 实验关键数据

### 主实验
下表汇总了在统一 16,384 源图视觉 token 上限及自由回答评测协议（Table 1）下，Vision-RL2 与闭源/超大开源模型及主流细粒度感知 SOTA（全参微调路线）在六个高分辨率基准上的对比结果：

| 模型 | 参数量 | V* Bench | ZoomBench | HR-Bench 4K | HR-Bench 8K | MME-RW EN | MME-RW CN | 平均 |
|------|--------|----------|-----------|-------------|-------------|-----------|-----------|------|
| GPT-5.4 | — | 77.0 | 52.7 | 84.0 | 77.9 | 74.2 | 70.9 | 72.8 |
| Gemini-3.1-Pro | — | 88.0 | 61.2 | 89.6 | 86.9 | 76.5 | 73.3 | 79.3 |
| Qwen3.5 | 397B | 88.0 | 57.2 | 89.4 | 85.5 | 74.8 | 69.8 | 77.4 |
| DeepEyes (Qwen2.5-VL) | 7B | 85.9 | 46.5 | 75.1 | 72.6 | 64.1 | 64.1 | 68.1 |
| ZwZ (Qwen2.5-VL) | 7B | 86.9 | 55.6 | 75.9 | 72.4 | 65.0 | 63.5 | 69.9 |
| **Vision-RL2 (Qwen2.5-VL)** | **7B** | **91.6** | **59.8** | **78.8** | **75.0** | 62.2 | 58.7 | **71.0** |
| Qwen3.5 (Base) | 4B | 85.9 | 51.5 | 83.6 | 80.1 | 59.1 | 60.6 | 70.1 |
| Vision-OPD (Qwen3.5) | 4B | 90.6 | 59.5 | 82.0 | 79.1 | 74.2 | 70.6 | 76.0 |
| **Vision-RL2 (Qwen3.5)** | **4B** | **91.1** | **65.1** | **84.3** | **80.3** | 65.8 | 65.3 | 75.3 |
| Qwen3.5 (Base) | 9B | 83.8 | 54.9 | 84.9 | 83.5 | 72.5 | 67.9 | 74.6 |
| Vision-OPD (Qwen3.5) | 9B | 90.6 | 65.1 | 87.1 | 85.6 | 73.2 | 70.3 | 78.7 |
| **Vision-RL2 (Qwen3.5)** | **9B** | **95.3** | **68.4** | 86.8 | **86.1** | **73.4** | **70.6** | **80.1** |
| Gemma-4 (Base, 1120 tok) | 12B | 72.8 | 46.5 | 75.5 | 67.5 | 65.2 | 52.4 | 63.3 |
| SD-RPN (Gemma-4) | 12B | 78.0 | 57.0 | 82.4 | 77.5 | 65.7 | 53.1 | 69.0 |
| **Vision-RL2 (Gemma-4)** | **12B** | **82.2** | **60.7** | **85.0** | **79.4** | **67.6** | **61.6** | **72.8** |

### 消融实验
下表展示在 Qwen3.5-4B、训练对齐短答协议（源图 576 token 上限）下各核心机制与 RL 设计维度的消融结果（Table 2，含 InfoVQA 与 MME-RW-Lite 六基准均值；下半部分关闭稀疏视觉编码）：

| 配置 | V* Bench | ZoomBench | HR-4K | HR-8K | MME-RW Lite | InfoVQA | 平均 | 相对变化 ($\Delta$) |
|------|----------|-----------|-------|-------|-------------|---------|------|---------------------|
| Qwen3.5-4B (Base) | 66.0 | 40.5 | 63.5 | 56.4 | 41.0 | 69.8 | 56.2 | — |
| SD-RPN | 82.7 | 55.6 | 71.1 | 63.3 | 48.9 | 78.1 | 66.6 | -3.0 |
| SD-RPN + R.L.（完整 RL 配方） | 82.2 | 58.7 | 77.3 | 69.1 | 50.4 | 80.1 | 69.6 | — |
| **SD-RPN + R.L. + S.E.（完整系统）** | **85.3** | **61.8** | **77.4** | **70.9** | **51.0** | **80.5** | **71.1** | **+1.5** |
| 奖励改用生成准确率（Generation accuracy） | 80.6 | 53.3 | 73.9 | 65.1 | 50.7 | 80.5 | 67.3 | -2.3 |
| 奖励改用原始对数概率（Raw log-prob） | 81.7 | 53.1 | 75.8 | 67.6 | 50.0 | 80.4 | 68.1 | -1.5 |
| 动作增补成对移除（Singleton + pair） | 83.3 | 56.7 | 76.8 | 69.8 | 51.4 | 80.5 | 69.7 | +0.1 |
| 动作改为单元级采样（Cell-level keep-sets） | 84.3 | 57.0 | 72.9 | 65.6 | 50.6 | 80.2 | 68.4 | -1.2 |
| 去掉对照区域噪声底线（$\kappa=0$） | 82.2 | 54.2 | 76.0 | 69.1 | 49.7 | 79.8 | 68.5 | -1.1 |
| 去掉加法恢复组（No additive group） | 82.2 | 55.6 | 75.5 | 68.4 | 50.1 | 80.3 | 68.7 | -0.9 |

### 关键发现
- **机制互补与参数效率**：在 576 token 限制下，区域级 RL 在 SD-RPN 基础上带来 +3.0 均分提升，稀疏视觉编码再额外叠加 +1.5，完整系统较基座暴涨 +14.9 分；且 9B 模型在冻结主干的条件下以 80.1 均分成为全表最高，超越 Gemini-3.1-Pro（79.3）与全参微调的 Vision-OPD-9B（78.7）。
- **奖励与动作粒度至关重要**：将功能对数几率得分换成离散生成准确率会掉点 -2.3（组内动作对错相同时缺乏相对梯度），换成原始平均对数概率掉点 -1.5（饱和样本主导梯度尺度）；把空间连通区域退化为单元级采样掉点 -1.2，而额外引入成对区域移除仅多 0.1 分却显著增加前向开销，印证了「连通区域 + 留一法」是最优性价比粒度。
- **极致的 token 与延迟前沿**：在短答效率曲线上，4B 与 9B 模型在 576 源图 token 预算下即可超越 4,096 token 的基座模型 3 分以上，同时只用约 $1/4$ 视觉 token 且端到端延迟降低 $2.3\times$；4B 模型仅用 $4.2\times$ 更少 token 即追平 4,096 token 的 SD-RPN。
- **与视觉 token 剪枝方法的差异及边界**：在 Qwen2.5-VL-7B 的 25% token 预算下，Vision-RL2 在高分辨率套件达到 103.4% 精度保持率（超越满预算基座），在 InfoVQA/OCRBench 等密集文本场景保持 94%–99%（而 VisionZip 跌至 73.3%/56.5%），仅在依赖全局布局的 ChartQA（25% 预算）略逊于均匀剪枝。

## 亮点与洞察
- **用受控干预实验定量揭示「定位 vs. 识别」压缩不对称性**：在严格过滤纯文本可解样本并锁定裁剪 token 上限（128 token）后，定量测出定位比识别多承受 $3$–$4\times$ 的压缩，为高分辨率 MLLM 的两阶段解耦提供了扎实的实证底座，而非停留在直觉假设。
- **面向稠密热图的无采样、无标注区域级 RL 范式**：利用冻结 MLLM 的 teacher-forced log-odds 变化做留一法功能归因，既绕过了离散裁剪不可微的障碍，又免去了传统 RL 中昂贵且不稳定的自回归轨迹采样；同时通过对照区域动态标定每条样本的遮挡底噪，设计非常克制且有效。
- **可迁移的「预算投向证据而非面积」编码思路**：在完整裁剪网格上先赋位置编码、再于视觉编码器输入前剔除背景 token 并按前景占比平方根自适应放大，这一稀疏编码技巧几乎零侵入，可直接迁移到视频关键帧局部放大、长文档版面解析或具身视觉活跃感知等任何需要把算力集中到非规则前景区域的任务。

## 局限与展望
- **冻结阅读器的能力天花板**：由于刻意冻结主干 MLLM，模型无法修复阅读器本身的细粒度识别短板；这一点在较小规模的 Qwen3.5-4B 与 Qwen2.5-VL-7B 上尤为明显——它们在 MME-RealWorld 上落后于全参微调的 Vision-OPD-4B 与 ZwZ-7B。
- **依赖全局布局的场景受限**：在 25% 极低预算的 ChartQA 等强依赖全图结构与多元素全局对齐的任务中，将源图大幅降采样再局部放大的策略反而弱于保留全局结构的均匀 token 剪枝。
- **训练数据与诊断边界**：训练仍需带标准答案的 QA 对来计算冻结阅读器的功能得分（尽管无需区域框标注），且定位/识别压缩不对称性的探测仅在单一模型（Qwen3.5-4B）与单一基准（ZoomBench）上完成。未来可探索将轻量 RPN 与低秩主干适配（如 LoRA）联合训练，或在路由层引入「全局 vs. 局部」自适应门控以兼顾图表类全局任务。

## 相关工作与启发
- **vs SD-RPN (ICLR 2026)**：SD-RPN 通过自蒸馏响应注意力训练轻量级单次前向 RoI 预测器，但 token 级伪标签无法保证所选区域真正支撑答案；Vision-RL2 直接在其 checkpoint 上施加答案功能驱动的区域级 RL 与稀疏编码，在保持同样 31–49 ms 极低路由延迟的前提下大幅消除干扰区并补全漏检证据。
- **vs Thinking-with-Images / 坐标解码方法（DeepEyes, ZwZ, P2R, Vision-OPD）**：这类方法或通过全模型 RL 自回归解码裁剪框（多轮/高延迟、显存开销大），或通过特权视角全参蒸馏将能力内化进主干（无独立可复用定位器）；Vision-RL2 冻结主干仅更新 3 层预测头，以低一个数量级的可训练参数和 $2\times$ 以上的速度优势在 9B 规模上反超全参 SOTA，代价是小模型在阅读器本身较弱的基准上缺少主干适配收益。
- **vs 视觉 Token 剪枝（VisionZip, DART）**：Token 剪枝需先完整编码高分辨率图像再在编码器后或 LLM 浅层丢弃 token，既省不下视觉编码开销又容易在文本密集图上崩盘；Vision-RL2 在编码前即按 RoI 重分配分辨率，同时缩减编码器与 LLM 两侧计算量，但在极低预算的全局图表任务上不如剪枝稳健。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 针对离散裁剪不可微与注意力伪标签噪声，提出基于冻结阅读器留一法功能贡献、对照噪声校准与加减法互补的区域级 RL，机制干净原创。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 个高分辨率基准、4 个不同架构与规模的基座（含无编码器 Gemma-4），补齐了效率曲线、延迟拆解、详尽消融与 token 剪枝对比。
- 写作质量: ⭐⭐⭐⭐⭐ 从受控诊断实验引出问题，到减法/加法策略与稀疏编码层层递进，公式克制精准，局限性分析诚实客观。
- 价值: ⭐⭐⭐⭐⭐ 仅微调 3 个轻量块且无需区域标注即可实现约 $4\times$ token 压缩与全表最高精度，工程落地与多模态高效感知的启发价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping](../../NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage.md)
- [\[CVPR 2026\] SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More](../../CVPR2026/multimodal_vlm/sketchvl_policy_optimization_via_fine-grained_credit_assignment_for_chart_unders.md)
- [\[ECCV 2024\] Elysium: Exploring Object-level Perception in Videos via MLLM](../../ECCV2024/multimodal_vlm/elysium_exploring_object-level_perception_in_videos_via_mllm.md)
- [\[ICLR 2026\] Catching the Details: Self-Distilled RoI Predictors for Fine-Grained MLLM Perception](../../ICLR2026/multimodal_vlm/catching_the_details_self-distilled_roi_predictors_for_fine-grained_mllm_percept.md)
- [\[ICLR 2027\] Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes](where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s.md)

</div>

<!-- RELATED:END -->
