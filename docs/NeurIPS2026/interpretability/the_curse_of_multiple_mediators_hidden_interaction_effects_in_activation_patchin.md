---
title: >-
  [论文解读] The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][可解释性][激活修补] 加噪与去噪修补的差值衡量组件与旁路的交互。论文用 GPT-2 的间接宾语识别电路说明，这种交互为何会影响注意力头的排名和电路保真度。
tags:
  - "NeurIPS 2026"
  - "可解释性"
  - "激活修补"
  - "因果中介分析"
  - "交互效应"
  - "纯间接效应"
  - "电路保真度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching

**会议**: NeurIPS 2026  
**arXiv**: [2606.27510](https://arxiv.org/abs/2606.27510)  
**OpenReview**: [https://openreview.net/forum?id=DA12jH1hET](https://openreview.net/forum?id=DA12jH1hET)  
**代码**: [https://github.com/sankaranv/mech-interp-mediation-analysis](https://github.com/sankaranv/mech-interp-mediation-analysis)  
**领域**: 可解释性  
**关键词**: 激活修补, 因果中介分析, 交互效应, 纯间接效应, 电路保真度  
**网页版**: [https://papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/](https://papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/)  

## 一句话总结
论文证明，加噪修补测得的自然间接效应等于去噪修补测得的纯间接效应加上组件与旁路的交互，并在 GPT-2 的间接宾语识别任务上展示了该交互如何改变组件排名和电路保真度。

## 研究背景与动机
激活修补（activation patching）通过替换内部激活来检验一个组件是否影响模型行为。但分数低并不意味着组件无关紧要：在 GPT-2 的间接宾语识别（IOI）电路中，一些备用名称移动头只有在主力头成组消融后才显出作用。单头分数也不容易预测一组头的联合效果；即使只换提示模板，电路保真度也可能波动。

论文把问题放回因果中介分析：修补一个注意力头时，残差跳连和同层其他头仍把原输入的信息传给下游。于是，同一份头输出在两种旁路状态下可能产生不同的边际作用。**核心 idea：分别在干净和扰动上下文中测量组件效应，再用两者之差衡量组件与旁路的交互。**

## 方法详解

### 整体框架
给定干净提示、扰动基线和标量输出指标，先用单组件分解比较同一个组件在两种旁路状态下的效应。局部曲率解释这种差值何时可能很小；多组件分解另行度量联合修补不能由单头效应解释的部分。两条分析支路共同支持机制诊断，而不是一个训练流程；多组件恒等式不依赖局部曲率近似。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["干净提示与扰动基线"] --> B["单组件分解<br/>比较两种旁路状态"]
    B --> C["局部曲率<br/>近似单头交互"]
    B --> D["多组件分解<br/>比较联合与单头修补"]
    C --> E["机制诊断<br/>判断分数为何变化"]
    D --> E
```

### 关键设计

**1. 单组件分解：同一份激活变化在两种旁路下作用不同**

设干净输入为 $a$，扰动基线为 $a'$，组件 $M$ 的输出分别为 $h,h'$，旁路贡献分别为 $r,r'$；下游用标量函数 $\Phi(r,h)$ 表示。对注意力头，旁路包括残差跳连与同层其他头的贡献；对 MLP，则是绕过 MLP 的残差。去噪在扰动运行中恢复干净激活，测得 $\mathrm{PIE}=\Phi(r',h)-\Phi(r',h')$；加噪在干净运行中换入基线激活，取干净输出减加噪输出，测得 $\mathrm{NIE}=\Phi(r,h)-\Phi(r,h')$。两者都按“干净激活减基线激活”的方向计分，区别在于固定了哪个旁路状态。

命题 3.1 的精确恒等式是 $\mathrm{NIE}=\mathrm{PIE}+\mathrm{INT}$，其中 $\mathrm{INT}=\Phi(r,h)-\Phi(r,h')-\Phi(r',h)+\Phi(r',h')$。PIE 对应把旁路固定在基线后的路径特异性效应；若反过来将组件固定在基线，只改变旁路，便得到纯直接效应 $\mathrm{PDE}=\Phi(r,h')-\Phi(r',h')$。总效应因此等于 PIE、PDE 与 INT 之和。旁路存在不等于 INT 必然非零；INT 非零意味着两个分数不同，但不保证跨组件的名次改变。

**2. 局部曲率：只有混合二阶项在差分中保留下来**

设 $z_0=r'+h'$ 为扰动基线的残差，$\delta_M=h-h'$ 和 $\delta_B=r-r'$ 分别是组件与旁路的变化。在下游标量映射 $\Psi$ 二阶可微、扰动足够小的条件下，定理 3.2 对四次运行的差分做泰勒展开：常数项、线性项和只含单一路径的二次项相消。

$$\mathrm{INT}\approx \delta_M^\top\nabla^2\Psi(z_0)\,\delta_B.$$

如果任一扰动为零，精确差分也为零；如果 Hessian 在基线处为零，或两个方向的混合曲率为零（包括曲率贡献相消），只能推出二阶项为零。若四个残差点落在下游映射的同一个仿射区域，精确 INT 才由该仿射性保证为零；跨分段边界则不一定。图 1 右在固定旁路扰动、插值组件激活的 IOI 试验中观察到近线性趋势，不是任意输入改动下的全局线性定律。

**3. 多组件分解：找出单头分数遗漏的联合效应**

令 $Y(S)$ 为干净输入下把集合 $S$ 中各头同时换成基线激活的得分，$Y(\varnothing)$ 为不修补的干净得分。定理 4.1 把联合得分下降 $Y(\varnothing)-Y(S)$ 精确拆为集合内各头的 PIE 之和、各头与其旁路的交互 sINT 之和，以及集合内所有至少含两个头的子集的跨组件交互 xINT 之和。对两个头 $i,j$，$\mathrm{xINT}(\{i,j\})=Y(\{i\})+Y(\{j\})-Y(\{i,j\})-Y(\varnothing)$：它是联合下降量减去两个单头下降量。更高阶项以同样的容斥原则从各子集得分中剥去低阶贡献（Möbius 反演）。

这一定理针对被加噪集合的输出下降。§4 的保真度则是总效应减去对**电路外**组件加噪造成的下降，使用输出差值而非恢复比例。两者不应直接当成同一种干预来解释；下文引用图 2 和 §4 报告的保真度数值。

**4. 机制诊断：把交互符号当成线索而非功能标签**

在已有独立功能标注的 IOI 电路中，负 INT 可提示备用补偿，例如主力名称移动头在其他头保持干净时的边际作用变小。接近零的 PIE 和正 INT 可提示上下文依赖，例如复制标记头只有在下游配合时才明显影响输出。负 PIE 与正 INT 也可出现在降低任务得分的头上：L10H7 在干净上下文中的负效应比在扰动上下文中弱。同一个正 INT 可对应不同机制；两头的负 xINT 也只是竞争的线索，需要针对性干预验证。

### 一个完整示例
以 IOI 提示“Mary 和 John 去了商店，John 把饮料递给了……”为例，输出指标是正确间接宾语与主语名字的 logit 差。pABC 基线用不重复的名字破坏原有的重复模式。在 1000 对提示上的均值中，L9H9 的 PIE 为 $+2.575$，但 INT 为 $-2.338$，因此 NIE 只有 $+0.237$；按 PIE 排第 1，按 NIE 排第 13。这说明在扰动上下文中恢复该头与在干净上下文中只移除该头，回答的是两个不同的问题。

## 实验关键数据

### 主实验
§3 和图 1 比较 GPT-2 small、Pythia-70M、Qwen2.5-0.5B 上的五种任务与扰动设置。作者使用精确激活修补而非归因修补近似，先对每个头在样本上的 NIE 和 PIE 分别求均值，再比较两组头排名的 Spearman 相关系数。下表按任务和扰动设置列值，不把 GPT-2 small 的 144 头或任一模型分配给全部设置。

| 任务与扰动设置 | $\rho(\overline{\mathrm{NIE}},\overline{\mathrm{PIE}})$ | 原文对提示差异的描述 |
| :--- | ---: | :--- |
| 主谓一致（SVA） | 0.989 | 一个词的单复数变化 |
| 性别偏见（Gender Bias） | 0.826 | 职业词替换 |
| IOI，对称名字互换 | 0.919 | 保留结构，交换名字标记 |
| IOI，pABC | 0.509 | 去除重复名字结构 |
| 数值大小比较（Greater Than） | 0.517 | 反事实提示与原提示差异较大 |

同一 IOI 任务换扰动方式后，排名一致性就从 0.919 降至 0.509。相关性没有 logit 单位，也不是“有多少头换了名次”；跨任务的比较仅支持定性趋势，不能把语义差异当作测得的激活距离。

### 消融与电路分析实验
附录 B 的案例使用 GPT-2 small 的 1000 对 IOI 提示和 pABC 均值消融。下表摘自表 1 的 26 个电路头，报告均值与 95% 置信区间半宽（logit 差单位）；名次按带符号的均值在全模型 144 个头中降序排列。

| 头 | 功能组 | PIE ± CI | PIE 名次 | NIE ± CI | NIE 名次 | INT ± CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| L9H9 | 名称移动（NMH） | +2.575 ± 0.073 | 1 | +0.237 ± 0.037 | 13 | −2.338 ± 0.068 |
| L9H6 | 名称移动（NMH） | +1.085 ± 0.058 | 2 | −0.518 ± 0.027 | 142 | −1.603 ± 0.067 |
| L10H0 | 名称移动（NMH） | +0.821 ± 0.065 | 3 | +0.359 ± 0.032 | 10 | −0.462 ± 0.042 |
| L10H10 | 备用名称移动（BNMH） | +0.481 ± 0.031 | 4 | +0.133 ± 0.016 | 17 | −0.348 ± 0.023 |
| L9H0 | 备用名称移动（BNMH） | +0.076 ± 0.013 | 12 | −0.034 ± 0.008 | 116 | −0.110 ± 0.012 |
| L8H6 | S-抑制（S-Inh） | −0.021 ± 0.020 | 133 | +1.177 ± 0.058 | 1 | +1.198 ± 0.062 |
| L3H0 | 复制标记（DTH） | +0.000 ± 0.009 | 63 | +0.601 ± 0.019 | 5 | +0.600 ± 0.020 |
| L5H5 | 归纳 | +0.020 ± 0.016 | 19 | +1.057 ± 0.033 | 2 | +1.037 ± 0.036 |
| L4H11 | 前一标记（PTH） | +0.001 ± 0.003 | 62 | +0.257 ± 0.023 | 12 | +0.257 ± 0.022 |
| L10H7 | 负名称移动（NNMH） | −1.614 ± 0.064 | 144 | −1.301 ± 0.055 | 144 | +0.313 ± 0.028 |

- **成对消融不代表整组。** 表 2 中，L9H9 与单个备用头的最大成对交互幅度是 $0.165$，仅为 L9H9 单头 INT 幅度的 $7.1\%$；而 L11H9 与整组主力头的交互为 $-0.065$，约为它与 L9H9 成对值 $-0.017$ 的 3.8 倍（按幅度）。表 3 中两负名称移动头与四个 S-抑制头的八组成对 xINT 均为负；例如 L10H7 与 L8H6、L8H10 分别为 $-0.606\pm0.028$ 和 $-0.480\pm0.029$。这些结果支持竞争假说，但不单独证明机制。
- **保真度不是纯效应的线性和。** §4 报告 pABC 下平均保真度为 $1.523$，约为单头 PIE 和的均值 $+5.775$ 的四分之一；平均跨组件交互和为 $-4.045$，数值上解释了大部分差距。PIE、sINT、xINT 各自求和后的逐提示对标准差依次为 $2.21$、$2.69$、$3.07$，均以 logit 差计；标准差不是对总分方差的可加贡献。原文报告两模板之间的 xINT 和与 sINT 和变化量分别为 $+3.098$ 和 $-1.116$，该段未显式定义相减顺序；图 2 则明确显示 BABA 的分布比 ABBA 更分散。

### 关键发现
- **换一种单头排序会换一种漏检。** 八个备用头中七个进入 PIE 前 26；这七个头的 NIE 名次分布在 11–116，不是全部掉出前 26，也不是全部有负 INT（L9H7 为 $+0.186$）。§5.2 所列 NIE 前 12 的六个归纳、复制标记或前一标记头中，切到 PIE 后只有 L5H5 仍在前 26（第 19）。
- **合成基准的结论有边界。** 论文以分段仿射的 Tracr 编译模型说明局部交互可能很小；该结论不能外推到跨仿射区域的任意修补，也不能用来保证经训练的模型具有同样的交互结构。

## 亮点与洞察
- **比较两个分数比只选一个更有用。** 在同一扰动协议下，两个分数的差能定位哪些头最依赖上下文；再比较成对和整组干预，才能判断单头结果在多大程度上代表群组行为。

## 局限与展望
- **全阶分解需要指数级子集干预。** 总交互可用联合效应减单头效应和得到，但不能据此定位每个高阶项，也不能假定只测成对消融就已足够。
- **角色解释依赖基线和先验验证。** pABC 与对称名字互换保留的信息不同；IOI 的功能组由先前的独立实验建立。对分布更散的机制，INT 的符号不自动给出功能标签。用功能分组约束搜索是研究方向，不是本文已验证的通用替代方案。

## 相关工作与启发
- **vs 传统激活修补与因果追踪（Vig et al., 2020; Meng et al., 2022; Geiger et al., 2021）**：本文区分了在干净和扰动旁路下测得的效应；残差旁路提供了交互可能出现的结构条件。
- **vs AND/OR 电路解释（Heimersheim & Nanda, 2024）**：混合差分把加噪和去噪的不对称变成了可度量的量，且相同符号可能来自不同机制。
- **vs 自动化电路发现（Conmy et al., 2023; Syed et al., 2024）**：IOI 案例给出了单点排序漏检的具体例子，而不是对所有贪心电路搜索算法的失效证明。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从因果中介与交互效应的视角解构 Transformer 激活修补。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 种模型、5 种任务与扰动设置，并详细分析 IOI 电路的 26 个头及选定交互。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严丝合缝，几何直觉清晰，概念辨析极其透彻，叙事流畅且具有极高的启发性。
- 价值: ⭐⭐⭐⭐⭐ 深刻揭示了机械可解释性领域核心工具的理论盲区，对电路发现、保真度评测及基准构建具有奠基性的指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PatchBench: Measuring Collateral Damage in Activation Patching](https://papernotes.org/NeurIPS2026/interpretability/patchbench_measuring_collateral_damage_in_activation_patching/)
- [\[NeurIPS 2026\] Are Stated Reasoning Steps Causally Load-Bearing? Activation Patching Says Less Often Than Text Editing Does](https://papernotes.org/NeurIPS2026/interpretability/are_stated_reasoning_steps_causally_load_bearing/)
- [\[NeurIPS 2026\] Kernelized Activation Steering](https://papernotes.org/NeurIPS2026/interpretability/kernelized_activation_steering/)
- [\[NeurIPS 2026\] Lost or Hidden? A Concept-Level Forgetting in Supervised Continual Learning](https://papernotes.org/NeurIPS2026/interpretability/lost_or_hidden_a_concept_level_forgetting_in_supervised_continual_learning/)
- [\[ACL 2025\] Separating Tongue from Thought: Activation Patching Reveals Language-Agnostic Concept Representations in Transformers](../../ACL2025/interpretability/separating_tongue_from_thought_activation_patching_reveals_language-agnostic_con.md)

</div>

<!-- RELATED:END -->
