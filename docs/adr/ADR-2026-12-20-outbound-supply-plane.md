---
title: ADR-2026-12-20 · 隔离的 outbound 参考供给面
doc_type: architecture
module: orgmap
topic: outbound-supply-plane
status: stable
created: 2026-12-20
updated: 2026-12-20
owner: self
source: human+ai
---

# ADR-2026-12-20 · 隔离的 outbound 参考供给面

- **状态**：Accepted（用户 2026-12-20 同意按推荐方案执行；实现过程中依据实测纠偏）
- **背景**：Sage `sage-d04-05-seller-sanitization-v1.json` 规定 18 条禁词规则仅适用于 `seller_public_ui_and_api`，执行方式是 `server_side_physical_strip_and_ci_gate`。p2s 的 `playbook/` 属于内部真值产物，含席位 ID、证据 statement-id、代码模板与内部路径。
- **纠偏**：尝试在通用 `write_file()` 里全文脱敏会造成 32 条断链、破坏 evidence statement-id 与卡片代码。按根因分析撤销该方案，恢复 `site_config.py` / `evidence_audit.py` 不变。生成侧全文替换不保留为可选开关。
- **决策 1（物理隔离）**：`playbook/` 保持内部真值与唯一审计基准；新增 git 忽略的 `outbound/`，由 `make pack` 生成**独立的只读方法参考目录**。两者路径互不嵌套、不改写源文件。
- **决策 2（规则真源）**：出口加载 Sage `docs/contracts/sage-d04-05-seller-sanitization-v1.json` 的完整 18 条规则及其 5 正 / 18 反夹具，不复制正则。规则版本、SHA-256 与夹具结果写入出口审计；契约缺失或漂移时 `doctor --outbound` 失败关闭。
- **决策 3（最小公开字段）**：公开记录只含不透明 `skill-<sha256>` ID 与 8 个业务字段；不导出代码模板、关系、vault 路径、内部 statement-id、私有品牌词、机器绝对路径或证据台账。公开 ID → 内部卡的映射只写在 `outbound/releases/<id>/internal/`，不进 `public/`。
- **决策 4（失败关闭）**：出口先净化再以真源规则扫描 `catalog.json` 与 `index.html`，任一违规即非零退出。每次发布是不可变 `release_id`（manifest 摘要），并由 `scan_sanitization.py` 核对文件集合、SHA-256、规则版本与状态。
- **决策 5（状态诚实）**：manifest 固定 `state: preparing` / `acceptance: not_evaluated`；目录明确标 `reference_only`。这不代表 `SKILL.md` 包体、`M2` 合成夹具盲测、Sage 桌面挂载、53 席绑定或企业经营结果达标。
- **决策 6（不新增服务）**：新增 `paper-封装` skill 族与 `paper2skills_common/outbound.py`；`mas_execution` 仍为 `unavailable`，不修改 Sage 仓。
- **后果**：内部产物不受出口影响；公开面按 18 条真源规则与 23 个夹具验收。代价是公开目录只有方法参考信息，不能当作可挂载技能包；M2 真实包体、确定性核算器绑定、独立签认与效果门仍属后续阶段。
- **不做**：不宣称 Sage 53 席已覆盖、不写 M3/M4 胜任证据、不修改生产发布链路、不覆盖既有 release。
