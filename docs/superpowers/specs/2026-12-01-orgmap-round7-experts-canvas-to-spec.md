# Round 7 Spec：数字专家席位收口与画布链路标签增强

- **对应方案**：[2026-12-01-orgmap-round7-experts-canvas-proposal.md](file:///Users/pray/project/paper_to_skills/docs/strategy/2026-12-01-orgmap-round7-experts-canvas-proposal.md)

## 1. 数据与卡片规范
1. 新增 10 张 Skill 卡片均须包含：
   - YAML frontmatter：`expert_seats: [...]`、`source: arxiv:...`（经检索核验真实论文）、`domain:`、`tags:`。
   - 五段式结构：`① 算法原理`、`② 母婴出海应用场景`、`③ 代码模板`（确定性 Python，跨 3 个 `PYTHONHASHSEED` 输出逐字节一致，打印 `[✓] ... 测试通过`）、`④ 技能关联`、`⑤ 商业价值评估`。
2. `skill_biz_map.yaml`：
   - 不得修改 `biz_nodes_catalog.yaml` 59 个节点。
   - 遵守 `HR-5`：`AGT-009` 卡片通过 `lane: cvs` + `role_fallback_agt: AGT-009` 归位，不写入 `IO-04`。
   - 每条 `evidence_refs` 必须为对应卡片正文的逐字子串。
3. `/experts/index.html` 增强（`builders/experts_view.py`）：
   - 在每个席位卡片上渲染画布链路标签（如 `新品链`、`持续链`、`新市场链`、`C-010 经营治理`、`C-011 共同能力`、`C-050 经验候选`、`C-051 知识维护`、`C-053 制作支持`），保持单页快速索引。
   - 保持 `render_evidence_statement` 作用域合规（`unscoped_metric_page_count = 0`）。
