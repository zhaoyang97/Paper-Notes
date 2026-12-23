---
title: >-
  [论文解读] VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval
description: >-
  [ICLR 2027][视频理解][视频-文本检索] 本文提出 VEDJE，通过离线按帧压缩并保留时序分组的紧凑视频缓存、训练期未来特征变化预测监督与轻量级 33M 联合重排序器，在避免查询时视觉编码的前提下显著提升视频-文本双向检索精度，在 MSR-VTT 上将微调 VideoCLIP-XL 的 T2V R@1 从 56.2 提升至 59.8，且 12 KiB 超小缓存即可基本保住召回率。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "视频-文本检索"
  - "缓存重排序"
  - "联合编码器"
  - "特征变化监督"
  - "帧索引缓存"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval

**会议**: ICLR 2027  
**arXiv**: [2610.11850](https://arxiv.org/abs/2610.11850)  
**OpenReview**: [https://openreview.net/forum?id=1OW8KrZY8s](https://openreview.net/forum?id=1OW8KrZY8s)  
**领域**: 视频理解  
**关键词**: 视频-文本检索, 缓存重排序, 联合编码器, 特征变化监督, 帧索引缓存  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/](https://papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/)  

## 一句话总结
本文提出 VEDJE，通过离线按帧压缩并保留时序分组的紧凑视频缓存、训练期未来特征变化预测监督与轻量级 33M 联合重排序器，在避免查询时视觉编码的前提下显著提升视频-文本双向检索精度，在 MSR-VTT 上将微调 VideoCLIP-XL 的 T2V R@1 从 56.2 提升至 59.8，且 12 KiB 超小缓存即可基本保住召回率。

## 研究背景与动机
大规模视频-文本检索通常采用「粗排 + 精排」两阶段架构：第一阶段用双塔编码器（如 CLIP4Clip、VideoCLIP-XL、VideoPrism）将视频与文本独立编码后做内积召回候选，第二阶段对候选视频做精细验证。但现实查询往往需要区分场景相似、仅在具体动作、状态变化或关键瞬间不同的视频。双塔模型在查询到来前就把视频压缩成单一向量，缺乏跨模态 token 级交互；而直接引入联合编码器（如 BLIP 类方案或 CrossTVR）或多模态大语言模型重排序器（如 LamRA、CaRe-DPO）虽然能恢复细粒度交互，却会在查询路径上引入高昂的在线视频编码开销或数十亿参数解码器延迟。

解决查询延迟的直接思路是将视觉编码器移出在线路径：离线把视频编码一次并存成紧凑缓存，在线只用轻量联合编码器读取缓存与查询文本。静态图像领域已有 Edje 验证了这一缓存重排序范式，但推广到视频面临更尖锐的矛盾——视频缓存必须在未来查询未知的前提下提前写入，既要覆盖不同物体、动作与时序瞬间的判别证据，又必须控制单视频存储体积与在线注意力序列长度，否则既存不下全量 patch 特征（VideoPrism 16 帧全量特征达 6.02 MiB/视频），也无法维持毫秒级查询延迟。

本文的切入角度是把在线视频编码转化为「查询无关的帧索引缓存设计与监督」问题：既然视频语义差异集中在帧内局部证据与跨帧动态变化上，就不必把多帧池化成一团，也不必在推理时做复杂的动态预测。**核心 idea：离线将每个采样帧的 patch 特征独立压缩为极少量可学习 token 并按时序拼接为可复用缓存，训练期引入即用即弃的未来特征差分预测头来迫使压缩 token 保留动态变化信息，在线仅用 33M 联合编码器结合一阶段残差先验分数完成毫秒级精排。**

## 方法详解

### 整体框架
VEDJE 将视频检索拆解为离线建索引、训练期辅助监督与在线精排三部分。离线阶段，冻结视觉主干对每段 16 帧采样视频运行一次，共享的帧索引压缩器将每帧的 patch 特征压缩为 $M$ 个 token，再按采样时间顺序拼接成固定大小的缓存 $Z(v)$ 落盘。训练阶段，除主检索损失外，额外挂载一个未来特征变化预测头从单帧缓存预测未来第 $h$ 帧的 patch 特征差值，训练结束后直接丢弃该分支。在线查询时，一阶段检索器召回前 $N_c$ 个候选视频并给出粗排分数，系统读取对应缓存，送入 33M 参数的 MiniLM-L12 联合编码器与查询文本做全注意力交互，再把编码后的一阶段分数以残差形式加到联合表征上输出最终重排序分数，全程无需运行视觉主干。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入视频 16 帧<br/>冻结视觉主干抽特征"] --> B["帧索引缓存压缩<br/>每帧压缩为 M 个 token 并按时序拼接"]
    B --> C["可复用视频缓存 Z(v)<br/>48 KiB 或 12 KiB / 视频"]
    B -.->|"仅训练期监督"| D["未来特征变化监督<br/>从单帧缓存预测未来 patch 特征差值"]
    E["查询文本 + 一阶段候选与粗排分数"] --> F["带残差先验的缓存联合重排序<br/>33M 联合编码器 + 粗排分数残差融合"]
    C --> F
    F --> G["输出重排序后的视频/文本列表"]
```

### 关键设计

**1. 帧索引缓存压缩：在固定存储预算下保留跨帧独立证据**

面对单视频缓存既要小、又要留住不同时刻动作与状态证据的矛盾，如果把 16 帧特征直接平均池化或注意力池化成统一向量池，跨帧事件边界和先后顺序会被抹平；而保留全部 patch 特征又会让存储膨胀上百倍。VEDJE 采用共享的 2 层 Transformer 解码器，用 $M$ 个可学习查询向量对每一采样帧投影后的 patch 特征独立做交叉注意力压缩，得到该帧的紧凑 token 组，再按采样时间顺序拼接为最终缓存 $Z(v) = [Z_1; \dots; Z_T] \in \mathbb{R}^{TM \times d_\ell}$。

这种设计把单视频存储严格绑定在 $B_{\mathrm{cache}} = 2TMd_\ell$ 字节（BF16 下），与视觉主干的 patch 数量完全解耦。默认配置 $T=16, M=4, d_\ell=384$ 时仅占 48 KiB，比 VideoPrism 未压缩的帧+patch 特征（6.02 MiB）缩小 128.5 倍；压缩到极限 $M=1$（每帧仅 1 个 token）时只需 12 KiB，依然为每个采样时刻保留独立槽位，避免时序混叠。

**2. 未来特征变化监督：零推理开销地逼出压缩缓存中的动态信息**

因为缓存是查询无关且高度压缩的，单靠检索级图文匹配损失容易让压缩器只记住显著静态场景而丢弃细微动作演变。为此，VEDJE 在训练期附加一个轻量 2 层 Transformer 解码器预测头，以固定正弦编码的「时间步长 + 空间位置」作为查询，仅凭当前帧压缩后的 $M$ 个 token 去回归未来第 $h$ 帧与当前帧在冻结视觉主干上的 patch 级特征差分：

$$\Delta_{t,h} = X_{t+h} - X_t, \qquad \mathcal{L}_{\mathrm{delta}} = \frac{1}{|\Omega|}\sum_{(t,h)\in\Omega}\big\|\widehat{\Delta}_{t,h}-\Delta_{t,h}\big\|_{2}^{2}$$

用差值而非当前帧重构或未来绝对特征作为目标，能直接抵消跨帧不变的背景静态成分，强迫极少的缓存 token 优先编码正在发生的局部变化，且无需额外动作标注。由于视觉主干冻结，梯度只回传给预测头与压缩器；部署前预测头会被彻底丢弃，因此在线检索零额外计算、不增缓存体积。

**3. 带残差先验的缓存联合重排序：轻量跨模态交互精修粗排结果**

在查询阶段，VEDJE 使用 12 层、约 33M 参数的 MiniLM-L12 作为联合编码器，将查询文本 token 与候选视频的缓存 token 拼接后一起输入自注意力层，并由编码器自身的可学习位置编码覆盖完整序列，使文本词元能直接定位不同采样时刻的视觉证据，输出联合池化表征。

考虑到一阶段检索器已经在全库范围内给出了可靠的粗粒度相关性估计，单纯丢弃该信息只靠 33M 模型从压缩缓存打分反而容易弱于强双塔（实验显示仅靠联合分支只有 43.8 T2V R@1）。因此 VEDJE 用一个 2 层 GELU MLP 将标量粗排分数映射为先验向量，以残差方式加到联合表征上，再经 2 层非线性打分头输出最终重排序分数：

$$\tilde{c}(q,v) = c(q,v) + e_{\rho}(\rho(q,v)), \qquad s_{\theta}(q,v) = h_{\psi}(\tilde{c}(q,v))$$

这种在表征空间而非标量空间的残差融合，让非线性打分头能够根据跨模态细粒度匹配结果动态校正一阶段分数，仅增加不到 0.2M 额外参数就实现了粗排先验与细粒度联合交互的互补。

### 损失函数 / 训练策略
VEDJE 采用单阶段端到端联合训练，冻结视觉主干，同时更新压缩器、联合编码器、先验编码器、打分头及辅助头。总损失为四项等权重相加：

$$\mathcal{L} = \mathcal{L}_{\mathrm{vtm}} + \mathcal{L}_{\mathrm{vtc}} + \mathcal{L}_{\mathrm{mlm}} + \mathcal{L}_{\mathrm{delta}}$$

其中 $\mathcal{L}_{\mathrm{vtm}}$ 对候选重排序分数做温度 1.0 的交叉熵匹配监督；$\mathcal{L}_{\mathrm{vtc}}$ 用对称批内 InfoNCE（logit scale 20.0）将文本 CLS 投影与对应主干的冻结视频级嵌入对齐；$\mathcal{L}_{\mathrm{mlm}}$ 在视频缓存上下文下做标准文本掩码语言建模；$\mathcal{L}_{\mathrm{delta}}$ 为默认步长 $h=3$（通过训练集三折交叉验证选定）的未来特征差分均方误差。训练使用 AdamW（weight decay 0.02），400 步 warmup 至 $3\times 10^{-4}$，每 epoch 乘 0.9 衰减，batch size 为 64，共训练 4 个 epoch，单张 48 GB L40S GPU 耗时约 16–24 小时。

## 实验关键数据

### 主实验
在 MSR-VTT、MSVD、DiDeMo、ActivityNet 四个基准上，VEDJE 在匹配的一阶段检索器（默认召回 $N_c=20$，64 token BF16 缓存）基础上均稳定提升 T2V 与 V2T 双向 R@1。下表汇总 MSR-VTT 主对比结果（含跨系统参考与同主干匹配对比）：

| 方法 / 一阶段配置 | 在线参数量 | MSR-VTT T2V R@1 | MSR-VTT V2T R@1 | 相对一阶段提升 (T2V / V2T) |
|---|---|---|---|---|
| VideoPrism (Stage 1) → **VEDJE-VP** | ~143M (含 33M 重排) | **54.6** (50.1→54.6) | **54.6** (49.8→54.6) | +4.5 / +4.8 |
| PE-Core-B (Stage 1) → **VEDJE-PE** | ~387M | **53.9** (47.6→53.9) | **53.9** (47.3→53.9) | +6.3 / +6.6 |
| VideoCLIP-XL (ZS) → **VEDJE-VCLIP (ZS)** | ~157M | **56.5** (50.1→56.5) | **57.1** (49.9→57.1) | +6.4 / +7.2 |
| VideoCLIP-XL (FT) → **VEDJE-VCLIP (FT)** | ~157M | **59.8** (56.2→59.8) | **58.8** (55.1→58.8) | +3.6 / +3.7 |
| VEDJE-CLIP (冻结 CLIP ViT-B/16) | — | 49.8 | **49.6** | 同主干对比 EERCF (微调): 49.9 / 47.8 |
| LamRA (VideoChat-Flash-7B 复现) | 7.6B | 59.7 | 60.7 | 对比参考（~49× 在线参数） |
| CaRe-DPO (VideoChat-Flash-7B) | 7.6B | 64.1 | 63.8 | 对比参考（多模态大模型重排） |

跨数据集方面，以零样本 VideoCLIP-XL 为一阶段时，VEDJE 在 MSVD、DiDeMo、ActivityNet 上的 T2V R@1 分别提升 +4.9（51.9→56.8）、+8.9（47.7→56.6）、+5.2（46.4→51.6）；端到端单查询延迟（L40S，Host RAM，$N_c=20$）仅 5.79 ms，相比一阶段自身约 4.3 ms 仅增加约 1.5 ms。

### 消融实验
在 MSR-VTT（VideoPrism 一阶段、三随机种子均值±标准差）下对缓存结构、缓存预算与特征变化监督、打分方式及残差先验进行受控消融：

| 消融配置 | 缓存预算 | MSR-VTT T2V R@1 | MSR-VTT V2T R@1 | 说明 |
|---|---|---|---|---|
| FrameSet-EDJE: Mean Pooling (无 $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 51.7 ± 0.2 | 51.6 ± 0.2 | 跨帧平均池化丢失时序分组 |
| FrameSet-EDJE: Attention Pooling (无 $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 52.0 ± 0.2 | 51.6 ± 0.2 | 跨帧注意力池化仍落后分帧 2.0 点 |
| VEDJE 分帧缓存 (无 $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 54.0 ± 0.1 | 53.6 ± 0.1 | 保留独立帧组带来 +2.0 双向收益 |
| **VEDJE 完整模型 (含 $\mathcal{L}_{\mathrm{delta}}$)** | **64 tokens (48 KiB)** | **54.6 ± 0.1** | **54.6 ± 0.1** | 特征变化监督再提 +0.6 / +1.0 |
| VEDJE 紧凑缓存 (无 $\mathcal{L}_{\mathrm{delta}}$) | 16 tokens (12 KiB) | 52.5 ± 0.1 | 52.6 ± 0.1 | 极致压缩下缺少动态监督掉点明显 |
| **VEDJE 紧凑缓存 (含 $\mathcal{L}_{\mathrm{delta}}$)** | **16 tokens (12 KiB)** | **54.4 ± 0.1** | **53.1 ± 0.1** | T2V 暴涨 +1.9，4× 缩小仅损 0.2 点 |
| Trained MaxSim + 残差先验（同缓存） | 64 tokens (48 KiB) | 51.9 | — | 晚交互打分明显弱于联合编码器（-2.7） |
| 仅先验分支 / 仅联合分支（独立训练） | 64 tokens (48 KiB) | 50.1 / 43.8 | 49.8 / 41.6 | 两者互补，缺一不可 |

### 关键发现
- **缓存组织方式比单纯堆参数更关键**：同等 64 token 存储预算下，保留独立帧组比注意力池化直接高出 2.0 个百分点；反观把重排序器从 33M MiniLM 换成 3.3× 更大的 110M BERT-base，MSR-VTT T2V R@1 反而从 54.6 降到 52.9（-1.7），说明瓶颈在于缓存表征质量而非文本编码器容量。
- **特征变化监督在极窄带宽下价值最大**：64 token 时 $\mathcal{L}_{\mathrm{delta}}$ 带来 +0.6 T2V 提升，压缩到每帧 1 token（16 token / 12 KiB）时提升扩大到 +1.9，几乎抹平 4 倍压缩带来的 T2V 精度损失（54.6→54.4）。并且差分目标 $\Delta_{t,h}$ 优于当前帧重构（54.2/53.9）和未来绝对特征预测（52.8/53.8）。
- **缓存量化友好且 I/O 占比极低**：16 token 缓存从 BF16 量化到 FP8 几乎无损（T2V 54.4，V2T 53.2），压到 FP4（百万视频仅约 3.07 GB 净载荷）也只降 0.4 点到 54.0；在 $N_c=20$ 时缓存读取与拷贝仅占端到端延迟的 1.2%–2.4%。
- **多损失协同与超参敏感性**：损失栈消融显示 VTM（+2.7）、VTC（+1.3/+2.2）与 $\mathcal{L}_{\mathrm{delta}}$（+0.6/+1.0）层层叠加生效；但预测步长 $h$ 较为敏感，只有 $h=3$ 在双向 R@1 上同时优于无辅助损失基线（$h=2$ 与 $h=4$ 的 V2T R@1 均掉至 53.0）。

## 亮点与洞察
- **把「在线视频编码」重塑为「帧索引缓存设计」**：离线一次编码、固定 12–48 KiB 缓存与 33M 联合重排序器的组合，让 157M 在线参数的系统在 MSR-VTT 上达到 59.8 T2V R@1，追平 7.6B 参数的 LamRA（59.7），证明无需把多模态大模型放到查询路径也能做好细粒度视频精排。
- **即用即弃的未来特征差分监督是个极干净的训练技巧**：直接回归冻结主干的跨帧特征差值，无需光流、边界框或人工动作标注，就能在极致压缩（每帧 1 token）时把动态语义挤进缓存，且推理阶段零成本；这一思路可直接迁移到长视频问答缓存压缩或流式视频记忆模块。
- **受控实验极为扎实**：作者没有停留在端到端刷榜，而是分别锁死候选集、锁死缓存、锁死主干（冻结 CLIP ViT-B/16 对比微调 EERCF），逐一剥离缓存结构、辅助监督、联合交互与残差先验的真实贡献，并给出含 NVMe 冷/热读的完整查询延迟。

## 局限与展望
- **查询无关缓存与主干强耦合**：缓存 $Z(v)$ 离线一次性写死，面对极端细粒度的冷门查询无法动态展开；同时一旦升级视觉主干或压缩器，必须全库重建索引（仅更新在线重排序器可复用缓存）。
- **一、二阶段分离且对超参敏感**：两阶段尚未联合训练，且特征变化预测步长 $h$ 在不同帧率或时长分布下存在敏感性（本文在 16 帧均匀采样下通过交叉验证选定 $h=3$，换到超长视频或非均匀采样可能需要自适应多步长设计）。
- **语言与任务覆盖有限**：四个评测基准均为英文网络短视频/中长视频，尚未验证多语言检索、音频-视频联合检索或包含大规模干扰库（百万级真实索引）下的端到端吞吐表现。
- **V2T 压缩退化略大于 T2V**：压缩到 12 KiB 时 T2V 几乎无损（-0.2），但 V2T 下降 1.5 点（54.6→53.1），且新视频查询做 V2T 时仍需先在线跑一次视觉编码与压缩；未来可探索查询自适应的层次化缓存读取机制。

## 相关工作与启发
- **vs Edje (ICLR 2026)**：Edje 开创了图像检索的紧凑缓存 + 轻量联合重排序范式，但直接照搬到视频（单帧或多帧池化）会丢失跨帧动态证据；VEDJE 通过帧索引分组缓存与未来特征差分监督补齐了视频时序维度的关键缺口。
- **vs Video-ColBERT / EERCF**：这两类方法通过多向量晚交互或文本门控聚合避免重型联合编码器，但查询与视觉缓存间缺乏深层跨模态自注意力；在相同 64 token 缓存下，VEDJE 的 33M 联合编码器比训练后的 MaxSim 高出 2.7 个 T2V R@1 点，且冻结 CLIP ViT-B/16 就能在 V2T 上反超微调的 EERCF。
- **vs LamRA / CaRe-DPO**：多模态大模型重排序器（如 7.6B VideoChat-Flash）上限更高（CaRe-DPO 达 64.1 R@1），但在线算力成本高出近两个数量级；VEDJE 证明在 6 ms 级延迟与百兆参数预算下，缓存联合编码器可以提供极具性价比的工业级折中方案。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将图像缓存重排序系统性地推进到视频领域，帧索引缓存叠加训练期特征差分监督简洁有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 四大基准双向评测、多主干验证、严格受控消融与含 NVMe I/O 的端到端延迟测量非常完备。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、符号一致、实验控制边界交代诚实透明。
- 价值: ⭐⭐⭐⭐⭐ 12–48 KiB/视频的存储占用与 ~5.8 ms 查询延迟具备极强的大规模视频检索落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Optimizing Factorized Encoder Models: Time and Memory Reduction for Scalable and Efficient Action Recognition](../../ECCV2024/video_understanding/optimizing_factorized_encoder_models_time_and_memory_reduction_for_scalable_and_.md)
- [\[CVPR 2025\] Learning Audio-Guided Video Representation with Gated Attention for Video-Text Retrieval](../../CVPR2025/video_understanding/learning_audio-guided_video_representation_with_gated_attention_for_video-text_r.md)
- [\[ICLR 2027\] VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings](vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed.md)
- [\[CVPR 2026\] Attend Before Attention: Efficient and Scalable Video Understanding via Autoregressive Gazing](../../CVPR2026/video_understanding/autogaze_attend_before_attention_efficient_video.md)
- [\[ECCV 2024\] Rethinking Video-Text Understanding: Retrieval from Counterfactually Augmented Data](../../ECCV2024/video_understanding/rethinking_video-text_understanding_retrieval_from_counterfactually_augmented_da.md)

</div>

<!-- RELATED:END -->
