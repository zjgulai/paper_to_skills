# Round 10 Spec：`53/53` 职责满配与三宝画布核心机制总览矩阵规范

- **对应方案**：[2026-12-02-orgmap-round10-full-saturation-proposal.md](file:///Users/pray/project/paper_to_skills/docs/strategy/2026-12-02-orgmap-round10-full-saturation-proposal.md)

## 1. 卡片与分类真值表规范
1. 10 张新卡均包含完整 YAML frontmatter（`doc_type`, `module`, `topic`, `title`, `domain`, `expert_seats`, `tags`, `source`, `created`）与标准五段式结构。
2. `③ 代码模板` 全部通过 `verify_reproducibility.py`（跨 3 个 `PYTHONHASHSEED` 输出逐字节一致，打印 `[✓] ... 测试通过`）。
3. `skill_biz_map.yaml` 严格派生 `role_node` 并锚定卡片正文逐字 `evidence_refs`，不修改 `biz_nodes_catalog.yaml` 59 节点，严格遵守 `HR-5`。

## 2. `/experts/index.html` 画布核心机制总览矩阵规范
1. 在 `builders/experts_view.py` 顶部新增「三宝画布核心机制落地总览矩阵」紧凑网格卡片，结构化展示：
   - **三条跨域价值主链**：新品主链、持续经营主链、新市场主链；
   - **共同治理与边界（`C-010 / C-011 / C-016 / C-017`）**：目标资源取舍、异常编排、行动授权边界、人/Agent 承接资格；
   - **共同口径与知识生命周期（`C-007/008 / C-040 / C-050-056`）**：原始依据追溯、统一口径与数据供给、经验候选隔离、制作/验证/使用监控/变化漂移处理。
2. 点击任一机制卡片的过滤动作可直接联动下方 `#expert-chain-filters` 或 `#expert-search-input`，并确保全站 `unscoped_metric_page_count = 0`。
