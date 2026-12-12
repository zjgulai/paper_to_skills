# 商务层下线后的对账回执（2026-12-13）

本轮做两件性质不同的事：**A 是一次生产动作（已执行，可回滚）**，**B 是一份偏差登记（只登记，未改任何被钉住的工件）**。
C、D 记录同批的仓库侧收口。所有数字均为实测，方法随条附。

---

## A. 退役宿主残留处置（`ubuntu@101.34.52.232` / 别名 `tencent-lighthouse`）

**对象**：宿主机 systemd 服务 `p2s-service`（`/opt/paper2skills/service/app.py`，uvicorn `--host 0.0.0.0 --port 8765`）与其 crontab 中的 `0 9 * * * /opt/paper2skills/service/daily_inspect.sh`。该链路 2026-12-08 起已退役，仓库侧实现 2026-12-11 随商务层删除。

**处置前的关键取证（决定了影响面）**：

| 探针 | 结果 | 含义 |
|---|---|---|
| `ip -4 addr show` | `10.0.0.16/22` 在 `eth0` 上 | `skills.conf` 反代目标 `10.0.0.16:8765` **就是本机**，不是另一台机器 |
| 宿主机 `curl 10.0.0.16:8765/healthz` | **404** | 进程活着，但跑的是 `/healthz` 尚不存在的**下线前构建** |
| `docker exec ai_video_nginx wget 10.0.0.16:8765/healthz` | **Connection refused** | 共享 nginx 容器**本来就够不到**这个端口——这才是 `skills.lute-tlz-dddd.top/api/*` 一直 502 的真因，而非「上游服务已消失」 |
| `systemctl show p2s-service -p RequiredBy` | 空 | 没有任何 unit 依赖它 |
| `ai_video_nginx` 里另一处 `:8765` | `upstream kb_consultant_agent { server kb_consultant_agent_app:8765; }` | **同端口号、不同服务**，与本处置无关，勿混淆 |
| 宿主机脚本 `/opt/paper2skills/service/daily_inspect.sh` | 936 B / `0700` / Jul 12，`SKUS_JSON` 写死 `SKU-001 硅胶婴儿餐具 dos=0 acos=0` | 巡检对象是假数据，且未接任何多维表格 |
| `journalctl -u p2s-service` Dec 11 09:00:01 | `requests.exceptions.MissingSchema: Invalid URL ''` | 作业每天**报错失败**，飞书 webhook URL 为空，**没有**在往外推消息 |

**执行动作**：

1. 快照到 `/opt/paper2skills-retire-20261213/`（`crontab.before` 714 B、`unit-cat.txt`、`unit-state.txt`、脚本副本、`hashes.txt`）：
   - `daily_inspect.sh` sha256 `cdcf0515b5b90c19858f8d11e0f1e3f5afd1335fb6e5eaeee0e6120bbcf767c9`
   - `app.py` sha256 `226e241f42dce9454a1ac3bf007c6f8dde019b600b4a7bf471e382df238f057e`
2. 摘 cron：只删那一行。**守卫**——改前后必须 11→10 行且 diff 恰 1 处，否则不写入。实删行：`0 9 * * * /opt/paper2skills/service/daily_inspect.sh`。其余 10 条（kb-consultant、lute-health、mkt53 等）逐字保留。
3. `systemctl stop p2s-service` + `disable`（`Removed /etc/systemd/system/multi-user.target.wants/p2s-service.service`）。

**处置后验证（零外部影响成立）**：

| 项 | 前 | 后 |
|---|---|---|
| `is-active` / `is-enabled` | active / enabled | **inactive / disabled**，boot 符号链接已不存在 |
| `ss -ltn \| grep -c :8765` | 1 | **0** |
| `skills.lute-tlz-dddd.top`：`/healthz` `/api/capabilities` `/api/daily-inspect` `/agent-report.html` `/index.html` | 302 / 502 / 502 / 302 / 200 | **302 / 502 / 502 / 302 / 200（逐项相同）** |
| 同机其他产品：`video` / `kb` / `mas` 域 | — | **全 200**；`ai_video_nginx`、`vicky-pr-api-1`、`kb_consultant_agent_app` 容器仍 healthy |
| 发布目标 `skill.sagegogo.com`：`/healthz` `/index.html` `/api/capabilities` `/build-report.json` | — | **全 200，未受影响** |

**本轮没有做的事**：未删 `/opt/paper2skills`（含 `html/`、`service/`、`staging/` 历史数据，去留仍待单独裁定）；未改 `ai_video_nginx:/etc/nginx/skills.conf`；未 reload/recreate 任何共享 nginx；未动 `daily_inspect.sh` 脚本本体。
**恢复方式**：`sudo cp /opt/paper2skills-retire-20261213/crontab.before` 内容经 `crontab` 装回，再 `systemctl enable --now p2s-service`。

---

## B. W0 owner-decisions 与仓库现状的偏差登记（未改任何被钉住的工件）

**背景**：`artifacts/p0-open-capability-w0-source-capacity-2026-09-01/owner-decisions/w0-owner-decisions.csv`（798 行，`record_kind=exact_path`）把一批文件钉为 `retain_current_candidate`。2026-12-11 的商务层下线提交 `a50f20a` 删掉了 14 个文件，其中 **9 个仍在该清单里被钉着**——即这份冻结清单今天断言着仓库里已不存在的文件。这是「退役链路工具不能顺手删」的根因，不是遗漏。

**方法**：`git show --diff-filter=D --name-only a50f20a` 取删除清单，按 CSV 的 `path` 列（第 4 列）逐条比对。

| rank | 路径 | `subsystem` / `category` | `source_status` | 钉住理由码 |
|---|---|---|---|---|
| 127 | `paper2skills-services/feishu_oauth.py` | B2-runtime-foundation / runtime_code | **different**（清单另有 canonical sha `4a091650…`） | `current_candidate_requires_hash_rebind_and_owner_confirmation` |
| 74 | `paper2skills-services/daily_inspect.sh` | B2-runtime-foundation / runtime_code | **different**（canonical sha `3d65e970…`） | 同上 |
| 196 | `…/playbook-generator/scripts/preview_commercial_home.py` | B3-skill-pipeline / runtime_code | current_only | 同上 |
| 35 | `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py` | B1-governance-tests / tests | current_only | `prior_decision_exact_source_replay\|owner_reconfirmation_required_for_w0` |
| 36 | `paper2skills-services/tests/test_diagnosis_contract.py` | B1-governance-tests / tests | current_only | 同上 |
| 42 | `paper2skills-services/tests/test_privacy_contract.py` | B1-governance-tests / tests | current_only | 同上 |
| 56 | `…/playbook-generator/tests/test_ops_markdown_links_contract.py` | B1-governance-tests / tests | current_only | 同上 |
| 207 | `docs/ops/COMMERCIAL_SITE_EXECUTION_TODO.md` | B4-knowledge-content / documentation_content | current_only | `current_candidate_requires_hash_rebind_and_owner_confirmation` |
| 211 | `docs/ops/feishu-data-integration-guide.md` | B4-knowledge-content / documentation_content | current_only | 同上 |

未被钉住的 5 个（因此删除不构成治理偏差）：`builders/commercial_pages.py`、`scripts/diagnostic_generator.py`、`config/seed_reports.json`、`config/seed_reports_b64.txt`、`paper2skills-services/FEISHU_OAUTH_SETUP.md`。

**为什么只登记不改写**：改 CSV 等于改写一份已签的 owner 裁定记录（`owner_status=owner_decision_recorded`）；把 9 个文件从 `archive/` 还原则会把商务层代码放回工作树，与 `a50f20a` 的裁定方向相反。登记保留了双方的完整性。

**顺带澄清一处仍被引用的旧结论**：AGENTS.md 原先记「`release_workbench.sh:7` 的注释指向一个 git 历史中从未存在过的路径，是唯一真实缺陷」——该判定把两个路径混成了一个。实测为空的是根 `deploy/rollback_static.sh`；真实脚本 `paper2skills-services/deploy/rollback_static.sh`（958 B，受跟踪，历史 `f1a8301` → `a68b0d4`）存在，并被 `paper2skills-services/tests/test_release_guard_contract.py:70-72` 钉住要求含 `P0-6D-ROLLBACK-AUTHORIZED`（该测试的 `DEPLOY_ROOT` 即 `paper2skills-services/deploy`）。注释与测试 docstring 都只是在**用脚本名指代退役链路的取态**，不构成悬空引用。同一误判也见于 `docs/adr/ADR-2026-12-10-post-merge-corpus-health-check.md:21`，按带日期记录不改写的惯例保留，以本段与 AGENTS.md 为准。

**若后续要让清单自洽，两条路及成本**：① 对 9 行做 `--write` 式重登记（需 owner 逐行确认，并把 `a50f20a` 记为授权依据）；② 从 `archive/` 按原路径还原（会把已裁定下线的实现放回工作树，需先推翻商务层裁定）。本轮两条都没走。

---

## C. 仓库侧两处假信号修复

| 文件 | 症状 | 修复 |
|---|---|---|
| `paper2skills-skills/playbook-generator/scripts/check_quality.py` | `check_required_pages` 仍要求已删的 `ai-roadmap.html`，每次必报 `❌ 1 critical issues found`，把 20 条非阻塞警告盖成发布阻断 | 必需页清单去掉该条目。**未**加入 `chat.html`——那会把一份从来不完整的清单变成新硬要求 |
| `paper2skills-skills/diagnostic-sop/diagnose.py` | 结尾打印已下线的 `https://skill.sagegogo.com/diagnostic.html`，把本地工具的用户往 404 上引 | 改为说明结论由脚本本地生成、在线诊断页已随商务层下线，并指向 `/index.html`。其输出的 Skill 卡 URL 已抽查（3 张卡 + `/index.html` 全 200） |

验证：`py_compile` 通过、脚本端到端跑通；`make contract-tests` **424 passed / 202 subtests**；`mas/tests/test_sync_review_gate.py` 44 passed。

---

## D. `main` 与线上标签对齐

**问题**：线上不可变标签 `d8be2d0826d8` 由 `REL_TAG = git rev-parse --short=12 HEAD` 派生，而 `d8be2d0` 此前只在 `fix/merge-readiness` 上，`main` 里没有——「公网与仓库一致」实际只对分支成立。

**取 merge commit 而非 squash/rebase**：后两者会改掉 `d8be2d0` 的 SHA，使已上线标签指向一个主线不存在的提交，正好重造本仓刚付出成本消掉的「祖先链 ≠ 发布产物」歧义。

**实测前提**：`origin/main` 相对合并基 `fb7f0fc` 只多一个 `ecca758`（父为 `47dcd19` 与 `fb7f0fc`，**两者均已在分支祖先链内**），内容差为空；`git merge-tree --write-tree` 无冲突。因此本次合并是纯历史动作。

**结果**：合并提交 `a421edb990e9` 已推送，`main` 与 `origin/main` 0/0 同步，`git merge-base --is-ancestor d8be2d0 main` 成立，合并树与分支 `fc622cf` **逐字节相同**（`git diff --stat` 为空）。

⚠ 一个必须记住的口径：**`main` 的 tip 与线上标签不再同值**——`main` 现在是 `a421edb`，线上仍是 `d8be2d0`，差 3 个提交（`6845bf9` 改账、`fc622cf` 本批、`a421edb` 合并本身），且全部为文档/脚本改动，未发布。判定某改动有没有生效，依旧只看发布产物的 `provenance.commit`。

---

## 探测口径提醒

本机有 `127.0.0.1:7890` 代理，探公网**必须加 `--noproxy '*'`**，否则会拿到 `000` / `curl: (35) Recv failure: Connection reset by peer`——看着像站点故障，实际是本地代理抖动（本轮踩过一次，已复核确认非线上事故）。
