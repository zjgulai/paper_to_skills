# Round 8 Spec：全席位 `prim >= 2` 达标与 `/experts/` 链路筛选交互

- **对应方案**：[2026-12-02-orgmap-round8-experts-canvas-proposal.md](file:///Users/pray/project/paper_to_skills/docs/strategy/2026-12-02-orgmap-round8-experts-canvas-proposal.md)

## 1. 卡片与真值表规范
1. 10 张新卡均含完整 frontmatter（`doc_type`, `module`, `topic`, `title`, `domain`, `expert_seats`, `tags`, `source`, `created`）与五段式正文。
2. `③ 代码模板` 为确定性 Python，跨 3 个 `PYTHONHASHSEED` 输出一致并打印 `[✓] ... 测试通过`。
3. `skill_biz_map.yaml` 中每条 `evidence_refs` 为对应卡片正文的逐字子串；受 `HR-5` 约束域走 `cvs` 通道。

## 2. `/experts/index.html` 轻量筛选增强
1. 在 `builders/experts_view.py` 为每个席位卡片添加 `data-chains="..."` 属性，并在页面顶部提供筛选按钮：`全部 (53)`、`新品链`、`持续链`、`新市场链`、`C-010 经营治理`、`C-011 共同能力`。
2. 使用纯内联原生 JS 实现即时过滤与可见计数显示，不引入外部依赖，且保持 `unscoped_metric_page_count = 0`。
