---
name: paper-workflow
description: This skill should be used when the user asks to "run paper2skills workflow", "run complete paper to skill", "batch process papers". Provides the complete workflow for converting academic papers into business-ready skill cards.
version: 0.1.0
---

# paper2skills Workflow

将学术论文转化为可落地的商业决策技能卡片的完整工作流。

## 概述

本工作流包含四个核心子技能：

1. **paper-选题** - 从 ArXiv 筛选高质量论文
2. **paper-萃取** - 使用 Master Prompt 生成 Skill 卡片
3. **paper-审核** - 质量检查和修改
4. **paper-同步** - 多端同步（飞书、GitHub、Notion）

## 工作流程

### Step 1: 论文选题

使用 `paper-选题` skill 筛选论文：

- 根据业务需求选择领域（因果推断、A/B实验、时间序列、供应链、推荐系统、增长模型、NLP-VOC、NPS）
- 使用关键词库搜索相关论文
- 评估论文的实用性和可落地性

**进度**：20%

### Step 2: 论文萃取

使用 `paper-萃取` skill 生成 Skill 卡片：

- 读取论文内容和摘要
- 应用 Master Prompt 生成完整 Skill 卡片
- 生成可运行的 Python 代码模板
- **强制执行代码验证**

**进度**：50%

### Step 3: 质量审核

使用 `paper-审核` skill 进行质量检查：

- 检查算法原理是否用自己的话重述
- 检查应用案例是否具体明确
- 检查代码是否完整可运行
- 检查商业价值评估是否有量化依据
- 先运行证据台账 validator，区分论文结果、本地复现、模拟、商业假设、生产只读观察、授权 live 回执和未知项
- 使用量化评分表评分（≥7分通过）

**进度**：70%

### Step 4: 多端同步

使用 `paper-同步` skill 同步到各平台：

- 同步到 Obsidian vault
- 同步到 GitHub 代码仓库
- 同步到飞书/Notion（可选）
- 更新同步状态追踪

**进度**：100%

## 并行与串行边界

- **同一候选必须串行**：Step 2 先产生 Skill、代码与 `claim-ledger.json`，Step 3 再对该不可变候选执行证据校验与质量审核。审核不能与它所依赖的萃取产物同时生成。
- **多候选可流水线并行**：候选 A 的 Step 2 产物已冻结后，可与候选 B 的 Step 2 并行执行 A 的 Step 3；每个候选仍保持独立 manifest、ledger 和回执。
- Step 1 必须先完成；Step 4 必须等 Step 3 的证据门禁与质量门禁均通过。

## 证据门禁（同步前必须）

```bash
python3 paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  --root . \
  --ledger paper2skills-vault/papers/<领域>/<论文ID>/claim-ledger.json \
  --expected-candidate-id <manifest.candidate_id> \
  --target-state verified \
  --json
```

ledger 输入必须是仓库相对路径，不得包含 `..`，且 symlink resolve 后不得逃出项目根。validator 未运行、candidate ID 不匹配、返回非零、或 manifest 的 `evidence_gate_status` 不是 `pass`，都必须停在同步前。`UNKNOWN` 和 `BUSINESS_ASSUMPTION` 可作为已标注上下文保留，但不得设为支撑候选验证的证据。

workflow dry-run 只返回 `status: planned` 与 `candidate_gate_passed: false`，表示计划生成成功，不表示候选通过。若请求 apply 时证据门禁未实际运行且 pass，workflow 必须返回 `status: blocked`、非零退出，并且不生成任何 sync stage。

## 异常处理

### 常见异常及处理方案

| 异常场景 | 处理方案 | 回滚操作 |
|---------|---------|---------|
| 论文无法下载 | 跳过 PDF，使用摘要继续 | 无需回滚 |
| 代码验证失败 | 记录错误，标记"待验证" | 回到 Step 2 重新生成代码 |
| 审核不通过 | 返回 Step 2 调整内容 | 记录问题，重新萃取 |
| 同步失败 | 重试3次，记录错误 | 无需回滚 |

### 错误状态标记

- `待验证`：代码验证失败，需要修复
- `待调整`：审核不通过，需要修改
- `同步失败`：重试后仍失败，记录错误

## 进度追踪

每个步骤执行时，应向用户报告进度：

```
[paper2skills 流程执行中]
Step 1: 论文选题 ████████░░ 80%
Step 2: 论文萃取 ░░░░░░░░░░░ 0%
Step 3: 质量审核 ░░░░░░░░░░░ 0%
Step 4: 多端同步 ░░░░░░░░░░░ 0%
```

## 可选: Skills Graph 选题增强

在执行完整流程之前，可以使用 `paper-skills-graph` 进行系统性选题分析：

```
用户: "我想系统性完善技能体系"

→ 先运行 paper-skills-graph 分析
   → 发现知识缺口（如: 缺失 LTV 预测技能）
   → 推荐填补缺口的关键词

→ 然后运行 paper-选题 搜索论文
   → 使用推荐的关键词搜索
   → 筛选合适的论文

→ 继续标准 workflow 流程
```

**与 paper-选题 的区别**:
- `paper-选题`: 基于业务需求/关键词主动搜索
- `paper-skills-graph`: 基于知识缺口被动推荐

## 触发方式

当用户提及以下内容时触发此 skill：

- "运行 paper2skills 完整流程"
- "运行 paper workflow"
- "将论文转为 skill 完整流程"
- "批量处理学术论文"
- "系统性完善技能体系" (包含 Skills Graph 分析)

## 详细流程

### 完整流程示例

1. 用户提供论文或业务需求
2. 使用 paper-选题 筛选合适的论文
3. 使用 paper-萃取 生成 Skill 卡片
4. 使用 paper-审核 检查质量
5. 如有质量问题，返回 step 3 调整
6. 使用 paper-同步 同步到各平台

## 参考资源

### Master Prompt

完整的 Master Prompt 存储在：
- **`paper2skills-vault/07-资源库/MasterPrompt.md`**

### 关键词库

论文搜索关键词库：
- **`paper2skills-vault/07-资源库/关键词库.md`**

### 已有 Skill 卡片

已生成的 Skill 卡片：
- **`paper2skills-vault/01-因果推断/Skill-Uplift-Modeling.md`**

### 代码模板

Python 代码模板：
- **`paper2skills-code/`**

## 子技能详情

### paper-选题

负责从 ArXiv 筛选论文。

### paper-萃取

负责使用 Master Prompt 生成 Skill 卡片。

### paper-审核

负责质量检查和修改。

### paper-同步

负责多端同步。
