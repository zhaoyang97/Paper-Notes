---
title: >-
  [论文解读] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback
description: >-
  [ICLR 2027][机器人][触觉反馈] TacForcing 用分块渐进生成的流式动作专家与执行感知触觉注意力（EATA）替代传统整块同步生成的动作专家，无需独立高频反应控制器即可在动作块执行期间持续注入最新触觉反馈，在 UniVTAC 仿真和双平台真机接触丰富操作任务上分别达到 65% 和 66% 的平均成功率（较最强基线提升 6 和 15 个百分点）。
tags:
  - "ICLR 2027"
  - "机器人"
  - "触觉反馈"
  - "流式动作生成"
  - "视觉-语言-动作模型"
  - "接触丰富操作"
  - "流匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback

**会议**: ICLR 2027  
**arXiv**: [2608.25798](https://arxiv.org/abs/2608.25798)  
**OpenReview**: [https://openreview.net/forum?id=DjKdO0glqv](https://openreview.net/forum?id=DjKdO0glqv)  
**领域**: 机器人/具身智能  
**关键词**: 触觉反馈, 流式动作生成, 视觉-语言-动作模型, 接触丰富操作, 流匹配  
**网页版**: [https://papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/](https://papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/)  

## 一句话总结
TacForcing 用分块渐进生成的流式动作专家与执行感知触觉注意力（EATA）替代传统整块同步生成的动作专家，无需独立高频反应控制器即可在动作块执行期间持续注入最新触觉反馈，在 UniVTAC 仿真和双平台真机接触丰富操作任务上分别达到 65% 和 66% 的平均成功率（较最强基线提升 6 和 15 个百分点）。

## 研究背景与动机
精密装配、插接和灵巧操作等接触丰富任务不仅需要语义级任务理解，还要求策略对执行过程中快速演化的接触状态做出连续适应。现有的视觉-语言-动作（VLA）模型（如 $\pi_{0.5}$、GR00T N1）已展现出较强的跨任务泛化能力，但仅靠视觉观测难以可靠捕捉力变化、滑移以及遮挡下的隐式接触状态。近期工作（如 Tactile-VLA、OmniVTLA、FTP-1）尝试把触觉信号引入 VLA，却大多沿用「动作分块（action chunking）」范式——在执行前根据初始观测一次性同步生成整段动作块。

这种做法带来了一个尖锐的时序错配问题。作者在滴管挤压任务中对 40 步动作时域（约 1.17 秒）的表征变化做了定量分析：顶视和腕部相机的视觉表征余弦距离在末尾仅为 0.005，几乎静止；而拇指与食指的触觉表征余弦距离却高达 0.55。换言之，在视觉几乎不变的一个动作块内部，真实接触状态已经发生了剧烈演化，执行前采集的初始触觉条件迅速过时。为了缓解这一矛盾，现有的触觉反应式方法（如 RDP、T-Rex、AT-VLA）通常在慢速分块策略之外再外挂一个独立的高频触觉控制器或双路径模块，虽然能在执行期修正动作，但也显著增加了系统架构与多阶段训练的复杂度。

本文的切入角度是借鉴流式序列生成（如 Diffusion Forcing、FASTER）的思路，将执行期触觉反馈直接融合进单一动作专家的去噪/流匹配生成过程中，而不是额外堆叠反应式控制器。**核心 idea：将动作块切分为顺序执行的子块，通过分块流式流调度让靠前的子块率先完成并执行，同时保留未完成子块的中间状态，在每块执行后注入最新触觉观测，并用执行感知触觉注意力（EATA）将每次触觉更新的直接访问权限严格限定在下一个即将执行的子块上。**

## 方法详解

### 整体框架
TacForcing 保留了标准 VLA 的主干结构，但将原本同步生成整段动作块的流匹配动作专家替换为**流式动作专家（Streaming Action Expert）**。在一个动作块周期开始时，VLM 仅编码一次视觉观测、本体感知状态与语言指令，得到在整个块生成过程中复用的任务上下文；随后，动作专家将长度为 $H$ 的动作块划分为 $K$ 个连续子块（每块 $B$ 步动作），并按分块流时间调度逐步推进各子块的数值积分。每当最靠前的未完成子块到达终态，系统立即将其下发执行，采集最新的指尖形变触觉图并编码为触觉 token，再结合未完成子块保留的中间状态继续精炼后续动作；在此过程中，执行感知触觉注意力（EATA）确保最新触觉只直接条件化下一个待执行子块，避免远期子块过早绑定即将失效的接触状态。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["视觉 + 本体感知 + 语言指令<br/>VLM 单次编码并复用上下文"] --> B["分块流式流调度<br/>按子块流时间逐步推进未完成块"]
    B --> C["执行期分块触觉更新<br/>完成块下发执行并编码新指尖触觉"]
    C --> D["执行感知触觉注意力 EATA<br/>仅允许下一待执行块直接访问新触觉"]
    D -->|仍有未完成子块| B
    D -->|全部 K 个子块执行完毕| E["进入下一动作块周期"]
```

### 关键设计

**1. 分块流式流调度：让近端动作先行就绪并保留远端中间状态**

传统流匹配动作专家为整个动作块共享同一个流时间，所有动作步必须同步从高斯噪声积分到终态，导致执行开始后无法再把新观测注入同一动作块的剩余部分。TacForcing 改为位置相关的分块流时间调度：假设动作块长度 $H = KB$、总采样步数 $N = KS$，相邻两个子块的完成时刻间隔 $S$ 个积分步。第 $k$ 个子块内的所有动作共享同一个块流时间 $\lambda_k$，在采样步 $n_k = kS$ 时恰好抵达终态 1：

$$\lambda_k^{(n)} = \min\left(\frac{n}{n_k}, 1\right), \quad k \in \{1, \ldots, K\}$$

在每一步显式欧拉积分中，所有未完成子块按各自对应的步长 $\Delta\lambda_k^{(n)} = \lambda_k^{(n)} - \lambda_k^{(n-1)}$ 同步前进一步，而已完成子块的步长为 0 保持锁定。由于 $n_1 < n_2 < \cdots < n_K$，各子块按顺序依次就绪；当第 $k$ 块完成并送去执行时，后续块仍处于部分去噪的中间态，其隐含的轨迹先验得以保留并在下一阶段继续精炼，从而在单一流匹配模型内实现了渐进式重规划，无需拆分慢/快双控制器。

**2. 执行期分块触觉更新：复用静态视觉上下文、高频刷新动态接触状态**

既然实验表明单块内视觉表征变化极小而触觉表征剧烈漂移，若每执行几步就重跑完整 VLM 编码视觉与语言会带来不必要的高昂延迟。TacForcing 因此将静态上下文与动态触觉解耦：任务上下文 $C_t = f_{\text{ctx}}(V_t, s_t, \ell)$ 在动作块起始处由 VLM 编码一次并在整个块内缓存复用；而触觉观测则在每执行完一个子块后刷新。

具体而言，当第 $k$ 个子块执行完毕，系统采集此时 $M$ 个指尖的形变图 $T_t^{(k)}$，由共享的触觉编码器 $f_{\text{tac}}$（初始化自 FTP-1 预训练触觉编码器）独立编码为 $M$ 个触觉 token $Z_t^{(k)}$。在紧接着的 $S$ 个采样步（$kS < n \le (k+1)S$）内，$Z_t^{(k)}$ 取代旧触觉作为最新条件输入动作专家，对保留的未完成子块状态进行在线精炼。这样既把触觉更新频率提升到每 $B$ 步一次，又完全避免了重复调用 VLM 主干的计算开销。

**3. 执行感知触觉注意力（EATA）：消除触觉采集时刻与远期动作执行时刻的错配**

分块流式生成虽然引入了最新触觉，却会带来一个隐蔽的副作用：由于流式动作专家在每步都会联合更新所有未完成子块，若采用无约束的注意力机制，所有尚未完成的远期子块都会直接注意到当前触觉 $Z_t^{(k-1)}$。然而远期子块要等到后续多轮执行后才真正落地，届时接触状态早已改变，强行让它们依赖当下触觉反而会引入过时噪声。

为此，作者提出执行感知触觉注意力（EATA），在动作专家其余注意力结构不变的前提下，对动作 query 到触觉 key 的注意力分数施加加性掩码：

$$\mathcal{M}_{i,m}^{(k)} = \begin{cases} 0, & b(i) = k, \\ -\infty, & \text{otherwise}, \end{cases}$$

其中 $b(i) = \lfloor (i-1)/B \rfloor + 1$ 将第 $i$ 个动作位置映射到所属子块，$m$ 索引触觉 token。在该掩码下，最新触觉只直接条件化下一个即将执行的第 $k$ 块；更靠后的未完成块继续按流时间表推进自身去噪，直到轮到自己成为下一个待执行块时，才会直接访问届时刚采集到的最新触觉。这一掩码在训练与流式推理阶段完全一致，保证了训练-推理的条件分布对齐。

### 一个完整示例
以真机实验配置（$H=40, K=8, B=5, S=2, N=16$）为例：周期开始时，VLM 编码一次顶视/腕部图像、本体状态与指令并缓存，同时编码初始指尖触觉 $Z_t^{(0)}$。第 1–2 个积分步里，EATA 仅放行第 1 块（动作 1–5）直接访问 $Z_t^{(0)}$，第 2 步结束时第 1 块流时间达到 1 并下发执行 5 步动作，而第 2–8 块分别停留在流时间 $1/2, 1/3, \ldots, 1/8$ 的中间态。这 5 步执行完毕后，机械手采集新触觉并编码为 $Z_t^{(1)}$；随后在第 3–4 步，EATA 切换为仅放行第 2 块（动作 6–10）直接读取 $Z_t^{(1)}$，第 2 块从 $1/2$ 积分至 1 并下发执行。如此循环 8 轮，整个 40 步动作块在不断吸收最新触觉反馈的同时无缝完成。

### 损失函数 / 训练策略
为使训练态严格对齐流式推理的中间态分布，每次训练采样一段示范动作块 $A_t$、高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$ 以及归一化生成进度 $p \sim \mathcal{U}([0, 1))$。令 $n = pN$，即可算出每个子块的当前流时间 $\lambda_k(p) = \min(Kp/k, 1)$ 与线性插值状态 $\widetilde{A}_t^{(k)} = (1-\lambda_k(p))\epsilon^{(k)} + \lambda_k(p)A_t^{(k)}$。此时下一个待执行子块为 $k^\star(p) = \lfloor Kp \rfloor + 1$，从示范轨迹中取出偏移 $(k^\star - 1)B$ 处的触觉帧编码为 $Z_t^{(k^\star - 1)}$，并施加对应掩码 $\mathcal{M}^{(k^\star)}$。流匹配损失仅在未完成动作集合 $\mathcal{U}(p) = \{i \mid \lambda_{b(i)}(p) < 1\}$ 上计算，与推理时只更新未完成块的行为完全一致：

$$\mathcal{L}_{\mathrm{train}} = \mathbb{E}_{A_t, \epsilon, p}\left[\frac{1}{|\mathcal{U}(p)|}\sum_{i \in \mathcal{U}(p)} \left\|\widehat{v}_{\theta, i}(p) - (a_{t+i-1} - \epsilon_i)\right\|_2^2\right]$$

实现上，仿真实验以 $\pi_{0.5}$ 为主干（每任务 50 条示范，AdamW，峰值学习率 $5\times 10^{-5}$，余弦退火至 $5\times 10^{-6}$，批大小 256，训练 15,000 步，$H=50, K=10, B=5, S=5$）；真机实验以 GR00T N1.7 为主干（每任务 100 条示范，Close Cap 150 条，Close Lid 300 条，峰值学习率 $6\times 10^{-5}$，余弦退火至 $1\times 10^{-6}$，训练 15 个 epoch，$H=40, K=8, B=5, S=2$）。两者触觉编码器均由 FTP-1 预训练权重初始化。

## 实验关键数据

### 主实验
作者在 UniVTAC 仿真基准（6 项接触丰富任务，每任务 100 次评测）和两套真机灵巧手平台（Sharpa North 与 Sharpa & RealMan 共 6 项任务，每任务 16 次独立试验）上与纯视觉、触觉条件化和触觉反应式基线进行了全面对比。

| 方法 | Lift Bottle | Pull-out Key | Lift Can | Put Bottle in Shelf | Insert Hole | Insert Tube | 仿真平均 (%) |
|------|-------------|--------------|----------|---------------------|-------------|-------------|--------------|
| $\pi_{0.5}$（纯视觉） | 88 | 43 | 46 | **43** | 39 | 48 | 51 |
| UniVTAC-ACT | 59 | 41 | 24 | 6 | 36 | 58 | 37 |
| RDP（触觉反应式） | 84 | 18 | 12 | 41 | 23 | 75 | 42 |
| FTP-1（触觉条件化） | 89 | 35 | **66** | 23 | 62 | 76 | 59 |
| **TacForcing（本文）** | **90** | **48** | 63 | **43** | **69** | **79** | **65** |

| 方法 | Close Cap | Insert Battery | Close Lid | Transfer Liquid | Wipe Board | Stand Bottle | 真机平均 (%) |
|------|-----------|----------------|-----------|-----------------|------------|--------------|--------------|
| $\pi_{0.5}$（纯视觉） | 25 | 38 | 13 | 6 | 31 | 44 | 26 |
| GR00T N1.7（纯视觉） | 44 | 75 | 25 | 19 | 50 | 56 | 45 |
| FTP-1（触觉条件化） | 50 | 63 | 38 | 6 | **75** | 75 | 51 |
| T-Rex（触觉反应式） | 44 | 50 | 44 | 31 | 63 | 75 | 51 |
| **TacForcing（本文）** | **56** | **81** | **50** | **50** | **75** | **81** | **66** |

### 消融实验
在保持相同流式生成框架的前提下，作者在 3 项 UniVTAC 仿真任务（Lift Can、Pull-out Key、Insert Hole）和 3 项 Sharpa & RealMan 真机任务（Transfer Liquid、Wipe Board、Stand Bottle）上逐一验证执行期触觉更新与 EATA 的贡献：

| 配置 | 仿真平均 (%) | 真机平均 (%) | 说明 |
|------|--------------|--------------|------|
| 固定触觉（w/o 更新, w/o EATA） | 42 | 31 | 整块内仅用初始触觉；Insert Hole 仅 34% |
| 触觉更新（w/o EATA） | 51 | 48 | 执行期刷新触觉，仿真 +9 pp（Insert Hole 34% → 58%），真机 +17 pp（Wipe Board 为 44%） |
| **TacForcing（完整模型）** | **60** | **69** | 加入 EATA 后 6 项任务全面提升，仿真再 +9 pp，真机再 +21 pp（Wipe Board 44% → 75%） |

### 关键发现
- **执行期触觉更新与 EATA 缺一不可，且在真机上增益更大**：仅引入执行期触觉更新即可将真机 3 项任务平均成功率从 31% 拉升至 48%（+17 pp），而补齐 EATA 后进一步跃升至 69%（+21 pp），说明单纯高频喂入触觉还不够，必须阻止远期动作块过早读取即将过时的触觉信号。
- **强接触、弱视觉线索任务受益最显著**：在 Transfer Liquid（需靠触觉控制滴管挤压力度，视觉几乎看不出形变）中，TacForcing 取得 50% 成功率，大幅领先纯触觉条件化基线 FTP-1（6%）和触觉反应式基线 T-Rex（31%）；在仿真 Insert Hole（+7 pp vs. FTP-1）和消融 Wipe Board（44% → 75%）上同样呈现最大增幅。
- **相比外挂高频控制器更具通用性**：真机上外挂反应式控制器的 T-Rex 与块前条件化的 FTP-1 平均成功率同为 51%，而统一在单一流式动作专家内完成闭环更新的 TacForcing 达到 66%，并在 6 项真机任务中 5 项第一、1 项并列第一，在 6 项仿真任务中 5 项第一或并列第一（仅 Lift Can 略低于 FTP-1，63% vs. 66%）。

## 亮点与洞察
- **用「视觉-触觉表征漂移差异」精准切入问题**：作者没有停留在定性抱怨「触觉重要」，而是直接测量同一动作块内视觉（余弦距离 0.005）与触觉（0.55）两个数量级的动态变化差异，为「复用一次 VLM 视觉编码 + 分块高频刷新触觉」的架构分工提供了极其扎实的依据。
- **把 Diffusion Forcing 式的变噪声/变流时间机制落地到多模态执行闭环**：将流式生成从「降低首帧推理延迟」推进到「执行期在线注入新传感器反馈」，避免了慢-快双系统设计带来的表征割裂与联合训练难题，且可无缝替换现有流匹配 VLA（$\pi_{0.5}$、GR00T N1.7）的动作专家。
- **EATA 仅靠一个简洁的加性注意力掩码就解决了流式更新的时序泄露**：在零额外参数的前提下，把新触觉的直接作用范围锁定在下一待执行块，同时让训练与推理的掩码完全一致；这一思路可以直接迁移到视觉-本体感知-力控等其他异步多频传感流式策略中。

## 局限与展望
- **固定分块边界与仅刷新触觉的假设**：作者在结论中明确指出，当前实现采用固定的子块长度 $B=5$，且在动作块内部保持视觉和本体感知输入不变；在快速运动、大位移或长时域操作中，本体感知和腕部视觉同样可能出现显著漂移，未来需要探索自适应块长以及视觉、本体感知、触觉的联合调度。
- **未报告真机推理延迟与实时控制频率开销**：论文虽然指出复用 VLM 上下文能节省算力，且真机只需 $S=2$ 步积分即可完成下一块精炼，但全文未给出单块触觉编码 + 动作专家前向的实际毫秒级耗时与控制频率对比，也未分析 $B$、$S$ 的超参数敏感性。
- **对预训练触觉编码器与单步反馈的依赖**：实验均依赖 FTP-1 预训练触觉编码器初始化，未验证从零训练或跨异构触觉传感器的零样本迁移能力；此外，流式精炼仅依赖当前时刻的瞬时触觉观测，在易发生突发滑移的高动态任务中结合短期触觉历史窗口或力预测可能进一步提升鲁棒性。

## 相关工作与启发
- **vs FTP-1**：FTP-1 通过统一触觉 token 与共享触觉专家实现了跨传感器的触觉条件化 VLA，但仍是在动作块执行前一次性注入初始触觉；TacForcing 直接复用 FTP-1 的预训练触觉编码器，但通过流式分块生成和 EATA 将触觉条件化推进到执行期，在仿真（65% vs. 59%）和真机（66% vs. 51%）上均取得明显提升。
- **vs RDP / T-Rex**：这类触觉反应式策略采用「慢速视觉-动作块预测 + 独立高频触觉反应控制器」的双层结构来弥补块内触觉过时，架构和训练管线较重；TacForcing 将高频触觉反馈直接内化进单一流匹配动作专家，在保持架构统一的同时在仿真（65% vs. RDP 42%）与真机（66% vs. T-Rex 51%）上大幅领先。
- **vs Diffusion Forcing / FASTER**：二者将位置相关噪声/流时间调度用于自回归视频生成或降低流式 VLA 的执行延迟，但主要关注推理加速或序列自回归生成；TacForcing 将分块流调度与执行期传感器闭环绑定，并针对多块联合精炼中的触觉过时问题专门设计了 EATA。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将分块流式流匹配与执行感知触觉掩码结合，以极简统一架构替代外挂高频反应控制器，切入点清晰且巧妙。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 6 项仿真与双平台 6 项真机接触丰富任务及核心消融，若能补充推理延迟统计与块长 $B$/步数 $S$ 敏感性分析会更完善。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机有定量表征分析支撑，公式简洁克制，方法与实验叙述紧凑清晰。
- 价值: ⭐⭐⭐⭐⭐ 为流匹配 VLA 接入高频触觉与其他执行期反馈提供了即插即用的范式，对接触丰富灵巧操作具有很强的工程与研究参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Real-Time Robot Execution with Masked Action Chunking](../../ICLR2026/robotics/real-time_robot_execution_with_masked_action_chunking.md)
- [\[CVPR 2026\] AT-VLA: Adaptive Tactile Injection for Enhanced Feedback Reaction in Vision-Language-Action Models](../../CVPR2026/robotics/at-vla_adaptive_tactile_injection_for_enhanced_feedback_reaction_in_vision-langu.md)
- [\[CVPR 2026\] Test-Time Perturbation Tuning with Delayed Feedback for Vision-Language-Action Models](../../CVPR2026/robotics/test-time_perturbation_tuning_with_delayed_feedback_for_vision-language-action_m.md)
- [\[AAAI 2027\] CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation](../../AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon.md)
- [\[ICLR 2026\] Time Optimal Execution of Action Chunk Policies Beyond Demonstration Speed](../../ICLR2026/robotics/time_optimal_execution_of_action_chunk_policies_beyond_demonstration_speed.md)

</div>

<!-- RELATED:END -->
