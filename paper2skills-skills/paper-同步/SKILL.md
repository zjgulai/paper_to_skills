---
name: paper-同步
description: This skill should be used when the user asks to "同步skill", "多端同步", "同步到飞书", "同步到github", "同步到notion". Synchronizes skill cards and code templates to multiple platforms.
version: 0.1.0
---

# paper-同步

将生成的 Skill 卡片和代码模板同步到多个平台的技能。

## 概述

同步内容包括：
- Skill 卡片（Markdown 格式）
- Python 代码模板
- 相关资源文件

## 触发方式

用户提及以下内容时触发：
- "同步 skill 卡片" 或 "多端同步"
- "同步到 vault" 或 "同步到 GitHub"
- "同步到飞书" 或 "同步到 Notion"
- "查看同步状态"

## 同步目标

### 1. Obsidian Vault

仓库内相对路径（**不要写死绝对路径**——原先的 `/Users/lute/...` 换机器即失效）：
```
paper2skills-vault/[领域]/Skill-[算法名称].md
```

### 2. GitHub 代码仓库

```
paper2skills-code/[领域]/[算法]/
├── __init__.py
├── model.py
└── example.py
```

### 3. 飞书/Notion（可选）

需要配置（凭证放用户目录，**不要写进仓库**）：
- 飞书 Webhook URL（`~/.paper2skills/feishu_webhook`，或环境变量 `PAPER2SKILLS_FEISHU_WEBHOOK`，环境变量优先）
- Notion API Key（`~/.paper2skills/notion_api_key`）
- 数据库 ID（`~/.paper2skills/notion_db_id`）

## 同步流程

### 自动同步

对于本地目录（Obsidian + GitHub），使用同步脚本：

```bash
# 在仓库根目录执行（脚本自行按相对位置定位项目根，无需绝对路径）
SYNC=paper2skills-skills/paper-同步/scripts/sync.py

# 基本用法：同步到 vault 和 github
python3 "$SYNC" --skill Skill-Uplift-Modeling.md --target vault,github

# 查看同步状态
python3 "$SYNC" --skill Skill-Uplift-Modeling.md --status

# 查看所有同步状态
python3 "$SYNC" --status

# 在其他目录执行时指定仓库根
PAPER2SKILLS_ROOT=/path/to/paper_to_skills python3 "$SYNC" --skill Skill-Uplift-Modeling.md --check-gate
```

### 同步状态追踪

同步后，更新同步状态记录：

```
状态记录路径（仓库内相对路径）：`paper2skills-vault/07-资源库/sync_status.json`
```

状态记录格式：
```json
{
  "Skill-Uplift-Modeling.md": {
    "vault": { "synced": true, "timestamp": "2026-03-28T10:00:00" },
    "github": { "synced": true, "timestamp": "2026-03-28T10:00:01" },
    "feishu": { "synced": false, "error": "not configured" }
  },
  "_gate_override": {
    "Skill-Uplift-Modeling.md": {
      "reason": "紧急修复：owner 已另行确认",
      "codes": ["CARD_CHANGED"],
      "bundle": "drafts/skill-candidates/recent-journal-20261104-r1/bundle-manifest.json",
      "timestamp": "2026-03-28T10:00:00"
    }
  }
}
```

`_gate_override` 只在用 `--force-gates` 留痕越门时写入，记录理由与被越过的判据；下划线开头的键是元字段，`--status` 不展示。

### 审核门禁（同步前失败关闭）

流水线是 选题 → 萃取 → **审核** → 同步。**同步必须先过审核门**——曾经出过事故：同步跑在审核结论之前，一张被审核阻断的卡片进了 vault。现在门禁在写任何目标之前执行，不通过就不落盘。

```bash
# 只跑门禁，不写任何目标（退出码 0=可同步，2=被阻断）
python3 "$SYNC" --skill Skill-Uplift-Modeling.md --check-gate

# 同名多个候选 bundle 时指定
python3 "$SYNC" --skill Skill-Uplift-Modeling.md --bundle drafts/skill-candidates/<候选目录>/bundle-manifest.json
```

| 模式 | 行为 |
|---|---|
| `--gate enforce`（默认） | 任一判据不满足即退出码 2，**不复制卡片、不写代码目录、不发飞书、不创建 sync_status.json** |
| `--gate warn` | 打印判据后继续同步（用于已知风险下的显式放行） |
| `--gate off` | 跳过门禁 |
| `--force-gates "理由"` | 按 enforce 判定，但带着非空理由放行，并把理由与判据写进 `_gate_override`；**理由为空即拒绝执行**（退出码 2） |

门禁校验三类事实（实现见 `paper2skills_common/review_gate.py`）：

1. **状态**：候选台账的 `state` 必须是 `reviewed` 或 `synced`。`verified` 不够——它只表示萃取自检完成，没有审核记录。
2. **审核结论**：bundle 内要有审核报告，结论为 `passed`，五个维度齐全，分数按当前标准权重复算一致（算法/案例/代码 各 0.25、关联 0.10、商业价值 0.15），且满足总口 ≥7、代码 ≥7、其余各维 ≥6；报告阈值弱于当前标准也算不通过。`conditional_pass` 不自动放行。
3. **版本一致**：台账与卡片路径必须安全（绝对路径或 `..` 直接判 `LEDGER_PATH_UNSAFE`，不去读取）；台账通过 `validate_ledger`；**卡片内容与审核时逐字节一致**（比对 `sha256`），台账相对审核快照只允许「回执路径改写」这一种差异，且需有 `ledger-path-rewrite.json` 声明留痕。审核之后改过卡片 → `CARD_CHANGED` / `CODE_CHANGED`，旧的通过记录不再为新版内容背书。

判据代码含义与逐条定位串在被阻断时的输出里打印；`--check-gate` 的退出码可直接接 CI。

### 手动同步（飞书/Notion）

对于远程平台，需要：
1. 配置 API 凭证（见上方配置路径）
2. 调用相应 API
3. 验证同步结果
4. 更新同步状态

## 目录结构

### Obsidian Vault 结构

```
paper2skills-vault/
├── 00-项目管理/
│   └── 进度追踪.md
├── 01-因果推断/
│   ├── Skill-Uplift-Modeling.md
│   └── assets/
├── 02-A_B实验/
├── 03-时间序列/
├── 04-供应链/
├── 05-推荐系统/
├── 06-增长模型/
└── 07-资源库/
    ├── MasterPrompt.md
    └── 关键词库.md
```

### GitHub 代码结构

```
paper2skills-code/
├── README.md
├── requirements.txt
├── causal_inference/
│   └── uplift_model/
│       ├── __init__.py
│       ├── model.py
│       └── example.py
├── ab_testing/
├── time_series/
├── supply_chain/
├── recommendation/
└── growth_model/
```

## 注意事项

- 同步前确认文件路径正确
- 代码模板需要测试通过后再同步
- 飞书/Notion 同步需要配置凭证
- 建议使用 git 进行版本控制
