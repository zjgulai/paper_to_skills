# R3 能力真值钉（回收件）

- **文件**：`capabilities.r3-pinned.json`
- **SHA-256**：`27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`
- **回收来源**：`git show a68b0d4:paper2skills-services/capabilities.json`（提交 `a68b0d4`，2026-12-01；该文件自 2026-08-13 schema 建立起未被改动，故与 R3 批次记录一致）
- **被谁引用**：`artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/r3-gate-report.json` 的 `protected_state.capabilities_sha256`；`mas/tests/test_skill_graph_release_preflight.py` 的 `capabilities` 绑定

## 为什么单独存一份

`paper2skills-services/capabilities.json` 在 2026-12-11 随商务接口下线被改写（13 条 → 3 条能力，
删除 `diagnosis_preview` / `chat_analysis` / `agent_analysis` / `skill_api` / `feishu_*` / `privacy_controls` /
`server_report_sync` / `feishu_data_read` / `feishu_event_ingest`）。R3 影子评估（2026-08-22）是在**旧真值**上做的，
预检因此必须拒绝用当前真值去钉那批证据——这是设计意图，不是缺陷。

本目录只做两件事：① 保留 R3 评估当时输入的真实字节，使预检契约测试可复现；② 把「当前真值已偏离 R3 钉」这件事
变成可断言的显式状态（见 `test_local_capability_truth_has_drifted_from_the_r3_pin`）。

## 仍未裁定

要让 Skill Graph MCP 发布候选重新可钉，需要针对当前 3 条真值重跑一轮 R3 影子评估并落新批次。
本轮未执行，也未改动 `artifacts/p0-8d-*` 的任何原始证据。
