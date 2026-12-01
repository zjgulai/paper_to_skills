# Round 7 Ticket：执行清单

- [x] T1: 完成 3+50 席位与三宝画布缺口审计 + 10 个候选 ID 查重
- [x] T2: 通过 `ask_question` 逐项确认 Round 7 三项决策
- [ ] T3: 完成 4 份 Round 7 设计文档（方案、Spec、Ticket、ADR）
- [ ] T4: 并行检索 10 个选题的真实 arXiv/顶会文献
- [ ] T5: 撰写 10 张 Skill 卡片并全量通过 `verify_reproducibility.py`
- [ ] T6: 更新 `builders/experts_view.py` 补充画布链路标签
- [ ] T7: 同步 `skill_biz_map.yaml` 与 `skill_ps_override.yaml`
- [ ] T8: 执行 `make build`、`build_taxonomy_baseline.py --force`、`validate_taxonomy_assets.py`（`PASS`）
- [ ] T9: Git 提交推送 `origin/main`，`rsync` 并重建远端 `p2s-web`/`p2s-api`，核验线上 `skill_pages = 1430` 与 `/experts/`
