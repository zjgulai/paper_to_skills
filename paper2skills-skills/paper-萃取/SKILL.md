---
name: paper-萃取
description: This skill should be used when the user asks to "生成skill卡片", "萃取论文", "论文转skill", "生成技能卡片", "创建skill". Uses Master Prompt to convert academic papers into business-ready skill cards.
version: 0.1.0
---

# paper-萃取

使用 Master Prompt 将学术论文转化为 Skill 卡片的技能。

## 概述

读取论文内容，应用 Master Prompt，生成完整的 Skill 卡片和可运行代码。

## 触发方式

用户提及以下内容时触发：
- "生成 skill 卡片" 或 "生成技能卡片"
- "萃取论文" 或 "论文萃取"
- "论文转 skill" 或 "论文转技能"
- "从论文创建 skill"

## 工作流程

### Step 1: 准备论文内容

获取论文的以下信息：

- 标题
- 作者
- arXiv ID
- 摘要
- 核心算法描述
- 关键公式
- PDF原文（下载并保存）

### Step 2: 下载并保存论文PDF

1. 从 arXiv 下载原始 PDF
2. 保存到 `paper2skills-vault/papers/[领域]/[论文ID]/paper.pdf`
3. 如果 PDF 不存在，跳过此步骤继续

### Step 3: 应用 Master Prompt

使用 `paper2skills-vault/07-资源库/MasterPrompt.md` 中的 Master Prompt 生成 Skill 卡片。

### Step 4: 生成代码模板

根据论文内容，生成可运行的 Python 代码：

- 数据处理
- 核心算法实现
- 示例数据和测试用例

### Step 5: 生成并校验声明证据台账（强制执行）

为所有实质性声明生成 `paper2skills-vault/papers/[领域]/[论文ID]/claim-ledger.json`，使用 `paper2skills.claim-ledger.v1` schema，并在 bundle manifest 记录：

- `claim_ledger_path`
- `claim_ledger_schema_version`
- `candidate_id`
- `evidence_gate_status`
- `evidence_validation_errors`

```bash
python3 paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  --root . \
  --ledger paper2skills-vault/papers/[领域]/[论文ID]/claim-ledger.json \
  --expected-candidate-id <manifest.candidate_id> \
  --target-state extracted \
  --json
```

manifest 必须有稳定非空 `candidate_id`，且必须与 ledger 根级 `candidate_id` 一致。`candidate` / `selected` 可以尚未运行 validator，但 manifest 必须显式标记 `not_evaluated` 和错误列表，不得默认通过。进入 `extracted` 后必须有结构有效的 ledger；进入 `verified` / `reviewed` / `synced` 还必须至少有一条非 `UNKNOWN` / 非 `BUSINESS_ASSUMPTION` 的有效支撑证据。

### Step 6: 代码一致性验证（关键步骤 - 强制执行）

**每次生成 Skill 后必须运行代码验证，这是强制流程。未通过证据台账与代码验证的 Skill 不得进行 Step 7 保存操作。**

#### 6.1 验证前置检查

在执行验证前，检查以下条件：

- [ ] 代码文件已生成且非空
- [ ] 代码语法正确（可通过 `python -m py_compile` 检查）
- [ ] 必要的依赖已在代码中声明

#### 6.2 提取代码模板

从生成的 Skill 卡片中提取代码部分。

#### 6.3 自动生成测试用例

根据代码模板，生成以下测试用例：

- 基本功能测试
- 边界条件测试
- 典型输入输出测试

#### 6.4 运行代码验证

```bash
cd paper2skills-code/[领域]/[算法]/
python -m pytest model.py -v
```

**验证失败处理（强制约束）**：
- 如果代码运行失败，记录错误信息到 `verification_errors.md`
- 标记 Skill 卡片状态为"待验证 - 验证失败"
- **必须**停止后续流程，不得执行 Step 7 保存操作
- 需要修复代码后重新执行 Step 6 验证
- 只有证据台账与代码验证均通过后才能进入 Step 7

#### 6.5 生成验证报告

验证通过后，生成验证报告：

```markdown
## 代码验证报告

- **验证时间**: YYYY-MM-DD HH:MM
- **验证状态**: ✅ 通过 / ❌ 失败
- **测试用例数**: N
- **覆盖率**: XX%
- **执行时间**: XXms

### 测试结果

| 测试用例 | 状态 | 耗时 |
|---------|------|------|
| test_xxx | ✅ | 1ms |
```

### Step 7: 保存输出（验证通过后）

**前置条件：必须确认 Step 5 证据台账与 Step 6 代码验证已通过。任一验证未通过不得执行此步骤。**

保存到相应目录：

- 原始论文PDF: `paper2skills-vault/papers/[领域]/[论文ID]/paper.pdf`
- 阅读笔记: `paper2skills-vault/papers/[领域]/[论文ID]/notes.md`
- 萃取结果: `paper2skills-vault/papers/[领域]/[论文ID]/extract.md`
- 证据台账: `paper2skills-vault/papers/[领域]/[论文ID]/claim-ledger.json`
- Skill 卡片: `paper2skills-vault/[领域]/Skill-[算法名称].md`
- 代码模板: `paper2skills-code/[领域]/[算法]/model.py`
- 验证报告: `paper2skills-vault/papers/[领域]/[论文ID]/verification_report.md`

## Master Prompt 要点

### 角色定义

业务导向的数据科学家，专精于将前沿学术研究成果转化为可落地的商业决策工具。

### 输出格式

1. **算法原理** (≤300字)
   - 核心思想
   - 数学直觉（公式+直观解释）
   - 关键假设

2. **母婴出海应用案例** (1-2个)
   - 业务问题
   - 数据要求
   - 预期产出
   - 业务价值

3. **代码模板**
   - Python
   - 完整可运行
   - 包含测试用例

4. **技能关联**
   - 前置技能
   - 延伸技能
   - 可组合技能

5. **商业价值评估**
   - ROI 预估
   - 实施难度
   - 优先级评分

### 质量要求

- 禁止直接复制论文摘要
- 应用案例必须具体明确
- 代码必须有输入输出定义
- 商业价值必须有量化依据

## 输出结构

### Skill 卡片

```markdown
# Skill Card: [算法名称]

## ① 算法原理
[内容]

## ② 母婴出海应用案例
[场景1]
[场景2]

## ③ 代码模板
```python
[代码]
```

## ④ 技能关联
[内容]

## ⑤ 商业价值评估
[内容]
```

### 代码模板

保存到 `paper2skills-code/[领域]/[算法]/model.py`

## 注意事项

- 确保代码可运行
- 测试用例要完整
- 代码风格要一致
- 遵循项目编码规范
- **证据台账与代码验证都是强制流程**，未通过任一门禁的 Skill 不得保存到 vault
