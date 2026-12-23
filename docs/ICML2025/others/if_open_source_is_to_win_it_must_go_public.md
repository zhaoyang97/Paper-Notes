---
title: >-
  [论文解读] If Open Source Is to Win, It Must Go Public
description: >-
  [ICML 2025][开源AI] 本文论证了开源 AI 在当前实践下无法独立实现 AI 民主化——模型权重只是"惰性代码"，需要大量资本才能激活——必须嵌入公共 AI 基础设施（公共资金 + 公共访问 + 公共治理 + 私人承诺）才能成为真正的公共产品。 领域现状：开源软件在 Linux、Kubernetes 等领域取得了…
tags:
  - "ICML 2025"
  - "开源AI"
  - "公共AI"
  - "AI治理"
  - "AI基础设施"
  - "AI民主化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/others/if_open_source_is_to_win_it_must_go_public/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/others/if_open_source_is_to_win_it_must_go_public/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# If Open Source Is to Win, It Must Go Public

**会议**: ICML 2025  
**arXiv**: [2507.09296](https://arxiv.org/abs/2507.09296)  
**代码**: 无  
**领域**: 其他  
**关键词**: 开源AI, 公共AI, AI治理, AI基础设施, AI民主化  
**网页版**: [https://papernotes.org/ICML2025/others/if_open_source_is_to_win_it_must_go_public/](https://papernotes.org/ICML2025/others/if_open_source_is_to_win_it_must_go_public/)  

## 一句话总结

本文论证了开源 AI 在当前实践下无法独立实现 AI 民主化——模型权重只是"惰性代码"，需要大量资本才能激活——必须嵌入公共 AI 基础设施（公共资金 + 公共访问 + 公共治理 + 私人承诺）才能成为真正的公共产品。

## 研究背景与动机

**领域现状**：开源软件在 Linux、Kubernetes 等领域取得了巨大成功，ML 社区也已将开放作为技术和文化规范——PyTorch、Hugging Face Transformers 等框架使高级 ML 工具广泛可及，EleutherAI 的 GPT-NeoX/Pythia、BigScience 的 BLOOM 等项目持续推动开放模型发展。

**现有痛点**：然而，AI 模型与传统软件代码库有根本不同。传统开源软件用户只需 CPU 即可编译运行，但 AI 模型需要大量资源才能"激活"。这种差异体现在多个层面：预训练需要数千 GPU 训练数周至数月（Llama 3 训练成本估计超 1 亿美元）；大规模推理需要持续的 GPU 集群和编排系统；微调/对齐/工具集成等使模型真正有用的环节通常是封闭的；许可证（如 Llama 许可证）包含限制性条款且可被单方面撤销。

**核心矛盾**：开源模型在经济学意义上不是纯公共产品（非竞争性 + 非排他性），而是"不纯公共产品"或"俱乐部产品"——模型权重本身是非竞争的，但使其有用的推理/微调/部署能力却是排他的。论文用了一个精彩类比：想象一个藏书量巨大且开放授权的图书馆，随着目录指数增长，普通用户必须雇佣私人"向导"才能找到书——书仍是公共产品，但获取知识被"搜索与检索"的收费服务中介化了。

**本文目标** (1) 诊断开源 AI 面临的结构性挑战——为什么权重开放 ≠ 民主化访问？ (2) 提出"公共 AI"框架作为补充——需要怎样的制度设计？ (3) 系统回应五种反对意见。

**切入角度**：作者从政治经济学和公共产品理论出发，分析 AI 模型的"激活成本"问题，指出开源模式在软件时代的成功依赖于低成本计算和可互操作标准，而这两个条件在大模型时代不再成立。

**核心 idea**：开源 AI 必须嵌入公共 AI 生态系统——由公共资金支持、公共治理问责、确保公共访问——才能实现 AI 民主化，否则开放权重只是对少数有资本部署者的补贴。

## 方法详解

### 整体框架

作为立场论文，本文的核心框架是：诊断问题（开源 AI 为何不够） → 提出方案（公共 AI 四原则） → 总结全球实践（四种公共 AI 模式） → 回应五种反对意见 → 分析技术和社会影响。

### 关键设计

1. **AI 模型的"激活成本"问题诊断**:

    - 功能：系统分析开源 AI 权重与可用系统之间的鸿沟
    - 核心思路：论文识别了从"可用的权重"到"可用的系统"之间的五个断裂点——预训练需要资本和规模（数千 GPU × 数月）、推理不免费（持续 GPU + 编排系统）、后训练涉及私有数据和设计选择、许可证模糊或脆弱（Llama 可被单方面撤销）、透明度部分且不一致。这些特征使 AI 模型在经济学上属于"不纯公共产品"
    - 设计动机：只有准确诊断问题，才能提出有针对性的解决方案。论文强调这不是价值观的失败，而是结构性的失败

2. **公共 AI 四原则框架**:

    - 功能：定义公共 AI 的核心原则
    - 核心思路：(1) **公共支持**——不仅限于预训练资助，还需覆盖推理、部署、后训练和数据飞轮的公共资金和基础设施；(2) **公共访问**——全球南方研究者、公民技术专家、大科技之外的社区都能构建和使用模型；(3) **公共治理**——由政府、国家实验室、大学、非营利组织等公共机构来供给和维护；(4) **私人承诺**——鼓励或要求私人参与者在开放性和安全性方面做出承诺
    - 设计动机：四原则覆盖了从资金到访问到治理到私营部门的完整生态链，解决了开源 AI 在每个层面的结构缺陷

3. **全球公共 AI 模式分类**:

    - 功能：总结各国已有的公共 AI 实践
    - 核心思路：四种模式覆盖了政府参与 AI 的不同深度和方式，从最轻量（外包）到最重度（直接公共供给），为不同国情提供了参考路径
    - 设计动机：证明公共 AI 不是理论空想，全球已有丰富的实践探索

### 对五种替代观点的系统回应

| 反对观点 | 核心论点 | 论文回应 | 关键数据/论据 |
|---------|---------|---------|-------------|
| "市场运作良好" | 让 OpenAI 和 Meta 主导即可 | 访问 ≠ 治理，系统不透明且可单方面撤销 | 瑞典 GPT-SW3 因 ChatGPT 北欧语言性能差而诞生 |
| "开源最终会赢" | 社区创新会超越闭源 | 最强开源模型都由资金充足的私企预训练 | HuggingFace 月下载：Llama 3.1-8B 600万 vs OLMo 2-7B 2.9万 |
| "OSS+托管已够用" | 现有生态完整无需新增治理 | 当前可用性 ≠ 长期稳定性，商业托管可撤销 | LLaMA 许可证条款含可撤销性 |
| "监管更好" | 用法规而非投资来形塑 AI | 监管必要但不充分，无法保证访问和公平参与 | 加拿大 SCALE AI 同时资助监管和能力建设 |
| "公共 AI 将低效" | 政府项目历来低效且被捕获 | GPS/互联网/哈勃等都是公共机构成果 | ERC、CERN、W3C 证明公共 AI 可抵抗捕获 |

## 实验关键数据

### 主要数据：开源模型采纳度对比

| 模型 | 组织 | 类型 | HuggingFace 月下载量 | 说明 |
|------|------|------|---------------------|------|
| Llama 3.1-8B-Instruct | Meta (商业公司) | 受限开源 | ~600 万 | 最强/最用开源模型由商业公司预训练 |
| Pythia | EleutherAI (非营利) | 完全开源 | ~90 万 | 社区模型使用量远低于商业开源 |
| OLMo 2-7B | AI2 (研究院) | 完全开源 | ~2.9 万 | 学术模型使用量更少 |

这组数据有力说明：虽然社区/学术开源 AI 项目众多，但实际采纳量被商业公司的"有限开源"模型完全碾压。

### 分析：AI 模型生命周期成本结构

| 阶段 | 是否有公共资金支持 | 说明 |
|------|------------------|------|
| 预训练 | 有限/偶尔 | 部分学术项目有国家资助（如 BLOOM 使用法国公共超算） |
| 推理 | 极少 | NDIF 是少有的例外 |
| 后训练 (RLHF/微调) | 几乎没有 | 通常是私有的、封闭的 |
| 部署/托管 | 几乎没有 | 依赖商业托管，条款可变 |
| 数据飞轮 | 没有 | 去中心化部署导致 RLHF/查询数据分散在孤岛中 |

### 全球公共 AI 实践模式

| 模式 | 描述 | 代表案例 | 政府参与度 |
|------|------|---------|----------|
| 外包供给 | 政府与私人实验室签约 | IndiaAI、美国 NAIRR | 低 |
| 网络化协作 | 学术和公民参与者共同开发 | Empire AI、加拿大公共计算投资 | 中 |
| 国企融合 | 政府对私企紧密控制 | 中国 AI 项目、阿联酋 AI 战略 | 高 |
| 公共选项 | 直接公共供给 AI 服务 | 瑞典 GPT-SW3、日本 ABCI | 最高 |

### 关键发现

- **权重开放 ≠ 系统可用**：随着 AI 系统复杂度增长——从"在本地 GPU 上的 token 预测"演变为"融合多模态推理、专有工具和复杂编排层的 AI 助手"——"可用权重"和"可用系统"之间的鸿沟在持续扩大
- **开源的"共享基础设施"幻觉**：社区贡献的评估基准、工具链、数据集和微调技术，其价值往往被训练闭源模型的前沿实验室所收割——贡献者以为在建设共享基础设施，实际上可能在为权力集中输送养分
- **模型发布不等于承诺**：Meta 等公司可以随时停止发布模型或对未来许可证增加更多限制，这种脆弱性是结构性的

## 亮点与洞察

- **"不纯公共产品"的精彩类比**：将 AI 模型比作一个藏书量巨大但需要付费向导才能使用的图书馆——书本身是公共产品，但获取知识被中介化了。这个类比精准捕捉了开源 AI 的结构性矛盾，比任何技术论证都更有说服力
- **对开源"共谋"的深刻揭示**：指出企业推广开源 AI 的战略目的——如果公共资金补贴推理成本，最终价值将向应用层（即这些企业）聚集——这种洞察在 AI 政策讨论中极为少见
- **"结构而非价值"的诊断框架**：明确区分"这不是价值观的失败，而是结构的失败"，避免了道德说教，使论证更具政策制定者的可接受性
- **全球实践的系统分类**：四种公共 AI 模式（外包/网络化/国企融合/公共选项）加上新兴的"AI 空客"和"AI CERN"提案，为政策讨论提供了结构化的参考框架

## 局限与展望

- **缺乏量化分析和实证数据**：作为立场论文，主要依赖定性论证。HuggingFace 下载量是有力数据点，但缺少预训练/推理/部署各环节的成本量化对比
- **公共 AI 的实施路径模糊**：四原则框架描述了"应该怎样"，但对"如何做到"的具体政策建议不够细化——例如公共推理基础设施的资金规模、治理架构、运营模式等
- **忽略了开源 AI 的快速进步**：llama.cpp、Ollama 等本地部署工具正在快速降低推理门槛，但论文仅一笔带过，未充分讨论这一趋势对其论点的影响
- **对全球南方视角的讨论不足**：论文提到公共访问应覆盖全球南方研究者，但所有案例分析都集中在美国、欧洲和日本
- **未讨论开源 AI 在安全研究中的特殊作用**：开源模型在安全研究中的透明性优势（如可审计性、可复现性）未被充分强调

## 相关工作与启发

- **vs Bommasani et al. (2024) "Considerations for Governing Open Foundation Models"**：Bommasani 等人讨论了开放基础模型的治理考量，但主要从治理框架角度出发。本文更进一步，论证了治理框架本身不够，需要公共基础设施来支撑
- **vs Mazzucato (2013) "The Entrepreneurial State"**：Mazzucato 论证了国家在创新中的积极角色（如 GPS、互联网），本文将这一框架直接应用于 AI 领域，论证公共 AI 不是效率低下的代名词
- **vs Widder et al. (2024)**：Widder 等人指出开源贡献如何被私人捕获的问题。本文在此基础上提出了结构性解决方案——通过公共 AI 确保开源贡献不被私人俘获

## 评分

- 新颖性: ⭐⭐⭐⭐ 将公共产品理论系统应用于 AI 开源生态分析，"不纯公共产品"的框架新颖且有解释力
- 实验充分度: ⭐⭐⭐ 立场论文无传统实验，但论证逻辑严密、案例丰富；HuggingFace 下载量对比是有效数据支撑
- 写作质量: ⭐⭐⭐⭐⭐ 论点层次分明，对反对意见的逐一回应展现了学术论辩的高水平，类比精彩
- 价值: ⭐⭐⭐⭐ 在 AI 治理和政策领域具有重要参考价值，对 ML 社区理解开源生态的局限性有启发
---
title: >-
  [论文解读] If Open Source Is to Win, It Must Go Public
description: >-
  [ICML 2025][人体理解] 本文是一篇立场论文，核心论点是：开源 AI 本身无法实现 AI 的民主化访问，必须嵌入更广泛的"公共 AI"基础设施——包括公共资金、公共访问、公共治理和私人承诺——才能让开放模型真正成为公共产品。
tags:
  - ICML 2025
  - 人体理解
---

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] CiteEval: Principle-Driven Citation Evaluation for Source Attribution](../../ACL2025/others/citeeval_principle-driven_citation_evaluation_for_source_attribution.md)
- [\[ACL 2025\] Is Linguistically-Motivated Data Augmentation Worth It?](../../ACL2025/others/is_linguistically-motivated_data_augmentation_worth_it.md)
- [\[ACL 2025\] Using Source-Side Confidence Estimation for Reliable Translation into Unfamiliar Languages](../../ACL2025/others/using_source-side_confidence_estimation_for_reliable_translation_into_unfamiliar.md)
- [\[ACL 2025\] If Attention Serves as a Cognitive Model of Human Memory Retrieval, What is the Plausible Memory Representation?](../../ACL2025/others/if_attention_serves_as_a_cognitive_model_of_human_memory_retrieval_what_is_the_p.md)
- [\[ICML 2026\] Beyond Model Readiness: Institutional Readiness for AI Deployment in Public Systems](../../ICML2026/others/beyond_model_readiness_institutional_readiness_for_ai_deployment_in_public_syste.md)

</div>

<!-- RELATED:END -->
