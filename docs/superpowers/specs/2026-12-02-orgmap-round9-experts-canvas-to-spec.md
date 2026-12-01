# Round 9 Spec：职责饱和度徽章、即时搜索与 `C-055/C-056` 落地规范

- **对应方案**：[2026-12-02-orgmap-round9-experts-canvas-proposal.md](file:///Users/pray/project/paper_to_skills/docs/strategy/2026-12-02-orgmap-round9-experts-canvas-proposal.md)

## 1. 卡片与分类真值表规范
1. 10 张新卡均包含完整 YAML frontmatter（`doc_type`, `module`, `topic`, `title`, `domain`, `expert_seats`, `tags`, `source`, `created`）与标准五段式结构。
2. `③ 代码模板` 全部通过 `verify_reproducibility.py`（跨 3 个 `PYTHONHASHSEED` 输出逐字节一致，打印 `[✓] ... 测试通过`）。
3. `skill_biz_map.yaml` 严格派生 `role_node` 并锚定卡片正文逐字 `evidence_refs`，不修改 `biz_nodes_catalog.yaml` 59 节点，遵守 `HR-5`。

## 2. `/experts/index.html` 增强规范
1. **职责饱和度徽章**：读取每个席位的 `len(ex["skills"])`（`target_count`），当 `len(prim) >= target_count` 时显示绿色 `职责满配 (prim/target)` 徽章，否则显示 `深化中 (prim/target)` 徽章，并在页首汇总满配席位数。
2. **即时搜索与主链联合过滤**：新增 `#expert-search-input` 输入框，与现有 `#expert-chain-filters` 按钮取交集联动过滤席位卡片（支持席位号、花名、标题、职责、关联 Skill 关键词）。
3. 保持全站 `unscoped_metric_page_count = 0`。
