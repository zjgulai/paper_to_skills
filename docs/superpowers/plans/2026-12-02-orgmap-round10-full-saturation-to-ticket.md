# Round 10 Ticket：执行清单

- [x] T1: 完成剩余 9 个未满配席位与画布 `C-007/008/040` 审计及 10 个新卡 ID 查重
- [x] T2: 通过 `ask_question` 确认 Round 10 三项决策
- [ ] T3: 完成 4 份 Round 10 设计文档（方案、Spec、Ticket、ADR）
- [ ] T4: 并行检索 10 个选题的文献依据
- [ ] T5: 撰写 10 张 Skill 卡片并通过 `verify_reproducibility.py`（10/10）
- [ ] T6: 更新 `builders/experts_view.py` 新增「三宝画布核心机制落地总览矩阵」并补充 `C-040` 标签
- [ ] T7: 同步 `skill_biz_map.yaml` 与 `skill_ps_override.yaml`
- [ ] T8: 执行 `make build`、`build_taxonomy_baseline.py --force`、`validate_taxonomy_assets.py`（`PASS`）
- [ ] T9: 提交推送 `origin/main` 并部署至 `81.68.192.59`，核验线上 `skill_pages = 1460` 与 `/experts/`（`职责满配席位 53 / 53`）
