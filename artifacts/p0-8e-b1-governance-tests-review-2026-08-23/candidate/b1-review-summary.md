# P0-8E B1 governance/tests 只读审阅队列

- Canonical HEAD：`dc4912a065b42eadd36303e9b865de78dba2a47c`
- Queue SHA-256：`3882afb99260c9eceaaee4d0537bfc76f07fab616e54b93d2eb30fbd7e339efb`
- Items：`56`；pending owner decisions：`56`
- Review tiers：high `6` / medium `13` / low `37`
- Confirmed High：`0`
- 边界：review tier 仅表示审阅优先级；recommendation 不是 owner decision。本队列不复制、不改源文件、不改 Host、不访问生产。

## 推荐汇总

| Recommendation | Count |
|---|---:|
| `drop_current_candidate` | 1 |
| `retain_current_candidate` | 44 |
| `rewrite_against_canonical` | 11 |

## 逐条审阅

| Rank | Path | Category | Tier | Recommendation | Status |
|---:|---|---|---|---|---|
| 1 | `.codex/config.toml` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 2 | `.github/workflows/build-check.yml` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 3 | `.github/workflows/deploy.yml` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 4 | `.gitignore` | configuration | medium_review | `rewrite_against_canonical` | pending_owner_decision |
| 5 | `.graphifyignore` | configuration | low_review | `retain_current_candidate` | pending_owner_decision |
| 6 | `Makefile` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 7 | `mas/tests/test_darwin_evolution.py` | tests | medium_review | `retain_current_candidate` | pending_owner_decision |
| 8 | `mas/tests/test_evidence_ledger.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 9 | `mas/tests/test_git_provenance_manifest.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 10 | `mas/tests/test_governance_regressions.py` | tests | medium_review | `retain_current_candidate` | pending_owner_decision |
| 11 | `mas/tests/test_incremental_workflow.py` | tests | medium_review | `retain_current_candidate` | pending_owner_decision |
| 12 | `mas/tests/test_playbook_reference_integrity.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 13 | `mas/tests/test_skill_graph_decode_errors.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 14 | `mas/tests/test_skill_graph_governance.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 15 | `mas/tests/test_skill_graph_mcp_stdio.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 16 | `mas/tests/test_skill_graph_relation_remediation.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 17 | `mas/tests/test_skill_graph_relation_review.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 18 | `mas/tests/test_skill_graph_release_preflight.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 19 | `mas/tests/test_skill_graph_runtime.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 20 | `mas/tests/test_skill_graph_shadow_evaluation.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 21 | `mas/tests/test_skill_graph_tool_adapter.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 22 | `paper2skills-code/llm_agent_engineering/verifiable_diagnosis_dag/test_model.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 23 | `paper2skills-code/requirements.txt` | configuration | medium_review | `rewrite_against_canonical` | pending_owner_decision |
| 24 | `paper2skills-services/config/role_directory.candidate.json` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 25 | `paper2skills-services/deploy/p0_6i_b5_live/portal-compose.override.yml` | configuration | high_review | `rewrite_against_canonical` | pending_owner_decision |
| 26 | `paper2skills-services/requirements-test.txt` | configuration | medium_review | `rewrite_against_canonical` | pending_owner_decision |
| 27 | `paper2skills-services/requirements.txt` | configuration | medium_review | `rewrite_against_canonical` | pending_owner_decision |
| 28 | `paper2skills-services/tests/test_b4_release_candidate.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 29 | `paper2skills-services/tests/test_capability_surface_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 30 | `paper2skills-services/tests/test_capability_truth.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 31 | `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 32 | `paper2skills-services/tests/test_diagnosis_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 33 | `paper2skills-services/tests/test_nginx_route_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 34 | `paper2skills-services/tests/test_portal_app_candidate.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 35 | `paper2skills-services/tests/test_portal_identity_bridge_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 36 | `paper2skills-services/tests/test_portal_identity_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 37 | `paper2skills-services/tests/test_portal_identity_http_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 38 | `paper2skills-services/tests/test_privacy_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 39 | `paper2skills-services/tests/test_public_surface_candidate.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 40 | `paper2skills-services/tests/test_release_guard_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 41 | `paper2skills-skills/paper-萃取/test_prompt_input.md` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 42 | `paper2skills-skills/playbook-generator/scripts/config/agents_data.py` | configuration | medium_review | `retain_current_candidate` | pending_owner_decision |
| 43 | `paper2skills-skills/playbook-generator/scripts/config/commercial_claim_evidence.json` | configuration | medium_review | `retain_current_candidate` | pending_owner_decision |
| 44 | `paper2skills-skills/playbook-generator/scripts/config/skill_handbook_map.yaml` | configuration | medium_review | `retain_current_candidate` | pending_owner_decision |
| 45 | `paper2skills-skills/playbook-generator/scripts/config/skill_ps_override.yaml` | configuration | medium_review | `rewrite_against_canonical` | pending_owner_decision |
| 46 | `paper2skills-skills/playbook-generator/tests/test_build_determinism.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 47 | `paper2skills-skills/playbook-generator/tests/test_commercial_evidence_admission_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 48 | `paper2skills-skills/playbook-generator/tests/test_evidence_disposition_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 49 | `paper2skills-skills/playbook-generator/tests/test_evidence_full_site_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 50 | `paper2skills-skills/playbook-generator/tests/test_evidence_residual_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 51 | `paper2skills-skills/playbook-generator/tests/test_evidence_statement_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 52 | `paper2skills-skills/playbook-generator/tests/test_ops_markdown_links_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 53 | `paper2skills-skills/playbook-generator/tests/test_skill_graph_runtime_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 54 | `paper2skills-skills/playbook-generator/tests/test_stockout_l4_evidence_contract.py` | tests | low_review | `retain_current_candidate` | pending_owner_decision |
| 55 | `pyproject.toml` | configuration | medium_review | `retain_current_candidate` | pending_owner_decision |
| 56 | `uv.lock` | configuration | medium_review | `drop_current_candidate` | pending_owner_decision |

完整 SHA、content-free diff 指标、风险信号、允许决定及空白 owner 字段以同目录 JSON/CSV 为准。
