---
name: paper-选题
description: This skill should be used when the user asks to "筛选论文", "选择论文", "搜索论文", "找paper", "论文选题", "arXiv搜索". Selects high-quality academic papers from ArXiv based on business requirements for cross-border e-commerce applications.
version: 0.1.0
---

# paper-选题

从 ArXiv 筛选高质量学术论文的技能。

## 概述

根据母婴出海跨境电商业务需求，从 ArXiv 筛选相关的学术论文。

## 触发方式

用户提及以下内容时触发：
- "筛选论文" 或 "筛选 paper"
- "选择论文" 或 "选择 paper"
- "搜索论文" 或 "搜索 paper"
- "论文选题" 或 "paper 选题"
- "arXiv 搜索"
- "找学术论文" 或 "找 arxiv"

## 筛选标准

### 领域选择

**领域清单以 `paper2skills-vault/` 下的方法域目录为准**（当前 25 个含卡片的域；`00-项目管理`、`07-资源库`
是指令/资产目录，不含 Skill 卡片，因此**不是**选题领域）。本文件不维护第二份清单——
历史上这里写死过 8 个领域，与实际的 25 个方法域脱节，导致配额表根本进不来。
需要清单时列目录即可：

```bash
ls -d paper2skills-vault/*/ | grep -E '/[0-9]{2}-' | grep -v '00-项目管理\|07-资源库'
```

选题时**不必**先决定领域：优先按下一节「按业务缺口配额选题」走，领域只是落盘位置。

### 按业务缺口配额选题（优先于自由选题）

配额表由脚本实测生成，**不要手工估配额**：

```bash
python3 paper2skills-skills/playbook-generator/scripts/p4_quota.py \
  --json-out artifacts/p4-quota-$(date +%F).json
```

三份需求池（**互不合并**，合并会造出假精确）：

| 池 | 来源 | 强度 | 用法 |
|---|---|---|---|
| **B 手册侧硬需求** | `artifacts/hr7-declared-step-gaps-*.json`（37 份场景手册明写要用、库里却没有的卡） | **最硬**：已有交付场景在等 | 优先按 `missing_skill_id` + `why` 原文构造检索词 |
| **A 供给侧缺口** | `skill_biz_map.yaml` 各业务节点的**有效**主归属数（空壳单列，按 HR-8 不算覆盖） | 中 | 按 `tier` 投基础配额；`consolidate_first=true` 的节点**先收拢已有卡**（主 0 但辅标签 ≥10），配额已自动减半 |
| **C 卡片侧声明未建** | `artifacts/p1-harvest-*/dangling-links.json` 的悬空 `[[wikilink]]`，按被引次数加权 | 中 | 被引 ≥3 次的优先 |

硬性约束：

- **HR-5**：`scope_status=retrieval_out_of_scope` 的节点（当前 IO-04 / IO-05 / OL-07）**不得出现在任何检索配额里**；
  `p4_quota.py` 内置自检，违规直接 exit 1。
- 表里的 `candidate_nodes` 只是**词表线索，不是裁决**。新卡萃取出来后仍要走阶段 2 逐条裁决，
  并接受 `[MAP-GOLD]` 金标准门禁纠偏。
- 一次投多少篇由表的 `proposed_papers` 给，不自己加数。

### 已存档去重（自动，但要看计数）

`paper2skills_common/paper_search.py` 的 `archived_arxiv_ids()` 会扫
`paper2skills-vault/papers/<方法域>/<arxiv_id>/`（**两级布局**），命中的检索结果被标成
`recommendation="already_archived"` 并排到末尾——**不静默丢弃**，审计里能看到为什么没进候选。

跑完一轮必须看 `run.summary`：

- `archived_index_size`：索引到的存档 id 数（当前实测 711）；
- `already_archived_papers`：本轮被挡掉的重复数；
- `archived_unresolved_dirs`：**目录名不是 arXiv id 且正文里也取不到 id** 的存档数（当前 17，
  多为 `<slug>_<年份>` 命名的非 arXiv 来源）。这些**无法自动去重**，清单在
  `archived_unresolved_list` 里，检索结果若标题相近要人工判，不要当成"没做过"直接萃取。

### 关键词参考

参考关键词库：`paper2skills-vault/07-资源库/关键词库.md`（仓库相对路径；
此处原先写死过 `/Users/lute/...` 的绝对路径，在别的机器上是失效引用）。

### 论文评估标准

- **实用性**：论文提出的方法是否能在6个月内落地
- **可操作性**：是否有现成的工程实现
- **数据依赖**：需要什么样的数据，数据是否容易获取
- **业务价值**：能解决什么业务问题，预期收益多大

### 论文质量筛选（必须）

#### 必须排除的类型

以下论文类型应直接排除：

- **Survey/Review/Overview**: 文献综述类论文，缺乏原创性贡献
- **Theoretical (无实验)**: 纯理论推导但没有实验验证的论文
- **Meta-analysis**: 元分析类论文
- **Position Paper**: 立场声明类论文

#### 必须满足的条件

优先选择包含以下内容的论文：

- **Algorithm/Pseudo-code**: 有明确的算法描述或伪代码
- **Experiments**: 有完整的实验设计和结果
- **Implementation**: 有开源代码或工程实现

#### 质量评分标准 (1-10分)

| 维度 | 权重 | 评分标准 |
|------|------|----------|
| 算法创新性 | 20% | 1-10分，核心算法是否有创新 |
| 实验完整性 | 30% | 1-10分，是否有充分的实验验证 |
| 工程可落地性 | 30% | 1-10分，代码是否可运行，数据依赖是否可满足 |
| 业务适配度 | 20% | 1-10分，与母婴出海业务的契合程度 |

**评分 >= 7分** 的论文才推荐萃取。低于7分的论文建议：
- 暂不萃取
- 或标记为"待观察"，等待更合适的版本

### AI方法与6大专题结合

将AI/ML/DL方法作为解决6大专题问题的重要方案来源：

| AI方法 | 可解决的6大专题问题 |
|--------|---------------------|
| **LLM/大语言模型** | 因果推断(反事实推理)、推荐系统(对话推荐)、增长模型(智能客服) |
| **深度学习(DNN/CNN)** | 时间序列预测、需求预测、用户行为建模 |
| **强化学习(RL)** | 动态定价、A/B实验(bandits)、库存优化、推荐策略优化 |
| **图神经网络(GNN)** | 用户关系建模、供应链网络优化、推荐系统 |
| **迁移学习/多任务学习** | 冷启动问题(推荐系统)、小样本学习(增长模型) |

**搜索策略**：
- 使用 `[AI方法] + [专题场景]` 组合关键词
- 例如：`transformer demand forecasting`、`reinforcement learning pricing`、`LLM causal inference`

## 搜索方法

### 1. ArXiv 搜索

使用 ArXiv API 或网页搜索：

```bash
# 搜索示例
curl "https://export.arxiv.org/api/query?search_query=all:uplift+modeling&start=0&max_results=10"
```

### 2. GitHub 高收藏项目搜索

优先搜索 GitHub 上高 stars 的相关项目，作为论文补充资源：

**搜索策略**：
- 使用 `topic:[领域]` 或 `language:python` 筛选
- 优先选择 stars > 500 的项目
- 优先选择有 README、docs、tests 的项目

**搜索示例**：
- 搜索 `uplift modeling` 相关项目：https://github.com/search?q=uplift+modeling&type=repositories
- 搜索 `causal inference` 相关项目：https://github.com/search?q=causal+inference&type=repositories
- 搜索 `time series forecasting` 相关项目：https://github.com/search?q=time+series+forecasting&type=repositories

**评估标准**：
- Stars 数量（越高说明越受欢迎）
- 最近更新时间（优先选择活跃项目）
- 代码质量（有测试、有文档）
- 业务适配度（能否与母婴出海业务结合）

### 3. Connected Papers（补充工具）

使用 Connected Papers 发现相关论文：

```bash
# 访问 https://www.connectedpapers.com/ 进行搜索
# 输入核心论文标题，探索相关论文图谱
# 适合在找到一篇核心论文后，扩展更多相关工作
```

### 4. 论文筛选

根据以下标准筛选：

- 发表时间：优先选择近3年的论文
- 引用量：有一定引用量说明经过验证
- 代码实现：有开源代码的优先
- 业务适配：能与母婴出海业务场景结合

## 与 Skills Graph 的协作

`paper-选题` 与 `paper-skills-graph` 是互补关系：

| Skill | 适用场景 | 优势 |
|-------|---------|------|
| `paper-选题` | 有明确的业务需求或关键词 | 主动搜索，针对性强 |
| `paper-skills-graph` | 想系统性完善知识体系 | 被动推荐，发现知识缺口 |

**推荐流程**:
1. 先用 `paper-skills-graph` 分析知识缺口 → 获得推荐关键词
2. 再用 `paper-选题` 基于关键词搜索论文

## 输出格式

### 论文信息

输出筛选后的论文信息：

```
## 论文标题

- **arXiv ID**: xxxx.xxxxx
- **作者**: xxx, xxx
- **日期**: YYYY-MM-DD
- **领域**: [领域名称]
- **摘要**: [论文摘要]
- **业务适配度**: ⭐⭐⭐⭐⭐
- **推荐理由**: [为什么推荐]
```

### GitHub 项目信息

输出筛选后的高收藏 GitHub 项目：

```
## 项目名称

- **GitHub URL**: https://github.com/xxx/xxx
- **Stars**: xxxx
- **语言**: Python/TypeScript/etc.
- **最后更新**: YYYY-MM-DD
- **描述**: [项目描述]
- **业务适配度**: ⭐⭐⭐⭐⭐
- **推荐理由**: [为什么推荐，可用于补充论文的工程实现]
```

## 注意事项

- 优先选择有工程实现的论文
- 优先选择与母婴出海业务相关的论文
- 避免选择过于理论化的论文
- 评估数据依赖，确保数据可获取
