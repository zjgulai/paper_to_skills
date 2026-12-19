---
title: paper2skills 作为 Sage 53 数字员工能力后台的适配方案
doc_type: analysis
module: orgmap
topic: capability-backend-adaptation
status: draft
created: 2026-12-20
updated: 2026-12-20
owner: self
source: human+ai
---

# paper2skills 作为 Sage 53 数字员工能力后台的适配方案

> 证据分层：`[事实]` 可复算；`[推断]` 由契约条文的必然结论；`[推测]` 证据不足。
> p2s 侧数字为 2026-12-20 直接扫描 `paper2skills-vault/`、`skill_biz_map.yaml`、`playbook/` 所得，不引用 CLAUDE.md / AGENTS.md 的宣称值。Sage 侧数字取自 `Sage-Native-soul` 的分析产物与 `docs/contracts/` 原件。对端实现（Store v2 / 桌面挂载器）的代码结论来自并行测绘，已在 §12 标注为「待复核」，不用于推导对端已就绪。
>
> **Evidence Grade Gate**：本方案决策 = 「能否宣称 p2s 已是 53 席能力后台并批准上线」。结论：**blocked**。支持上限 `L1-public-or-runtime`（静态产物 + 已读源码 + 历史 dry-run 报告）；**不存在 `L4-authorized-live` 授权证据**。Sage 正式权威绑定清单里 skill 类资产为 **0 条**，D-60 企业控制面三实体无真实表，生产三权分离所需 `is_staff` 记录为 0。下文所有架构与指标都是**实施方案**，不是现状声明。

---

## 1. 结论

**p2s 今天不是 53 席的能力后台。它是一台生产 `M0` 原料、且原料至今没进过一次 Sage 正式台账的卡片工厂。** `[推断]`

四条支撑：

1. Sage 标准已把 p2s 定位钉死（`sage-standard-six-type-access-and-acceptance-stable.md` §2.3）：「`M0` 文献/外部候选方法卡（如 `paper_to_skills` 原始卡片，仅作参考，**禁直接上架或绑定职责槽**）」`[事实]`
2. 权威绑定清单 `Sage-Native-soul/docs/contracts/bindings/capability-binding.v1.json` 实测只有 **8 条 entries**：`workflow` 6 + `tool_service` 2，**`skill` 类 0 条**；被绑席位只有 **AGT-006 / AGT-023 / AGT-030** 三席。`[事实]`
   → 所谓「53 席能力后台」的正式台账，今天是 3 席、8 条、且没有一条来自 p2s。
3. p2s 侧 1726 张卡，Sage 在 108 项原子能力上的实际供给标注仅 `candidate 13 / supporting 57 / context 20 / none 18`，并明文「P 标注仅为供给线索，**不改变证据态、优先级、108 项原子能力或 D-59/D-60 职责槽基线**」`[事实]`。
4. **这条路已走过一次，实测是负的**：1338 张 p2s 卡被装进宿主技能库、接进 50 个岗位 preset 后，路由面全绿但业务产出质量为负（holdout Δ −0.85～−1.95，六方向一致，见 §2.6）。`[事实]` p2s 缺的不是接入通道，是**「方法卡 → 岗位交付件」的转化与效果背书**。

**方向性纠偏**：适配目标不是 53 席位，而是 **108 项原子能力目录（D01–D10）**。席位是 Sage 绑定层的事（D-73/D-86 #10 已锁 `seat_id` 为唯一跨仓主键，权威在 Sage `seat-bindings.v1.json`）；p2s 仓内 `orgmap_experts_3plus50.json` 的 source 是 `native.sagegogo.com/.../sanbao-identity-boundaries.html`，Sage 已裁定为「外部历史种子和能力候选池」（D-59）。`[事实]` p2s 自建席位绑定主档 = 制造第二真源。

**定位**：p2s = 面向 108 原子能力目录的 `M0→M2` 脱敏供给仓 + 效果验证前置的生产线；**不是**门面、目录、控制面，也不是「接上就算数」的插件源。

---

## 2. 现状对账（实测）

### 2.1 p2s 供给面

| 指标 | 实测 | 口径 |
|---|---:|---|
| Skill 卡片 / 域目录 | **1726** / 25 | `paper2skills-vault/*/Skill-*.md`；最大 04-供应链 176，最小 20-AI视频生成 45 |
| card→seat 链接 | **1063** | frontmatter `expert_seats` 列表项求和 |
| 带 `expert_seats` 键 / 实际 ≥1 席 | 1007（58%）/ **937** | 682 卡标 `expert_seats_source: biz_map.role_fallback_agt（Round 39 派生…）`，取值只此一种 |
| 每席卡数 | min **1** / median **10** / max **106** / mean 20.1 | AGT-035 的 106 占全部链接 **10.0%** |
| 供给结构 | `<10` 卡 **25 席**；`<20` 卡 **40 席**；`≥50` 卡 8 席；0 卡席 0 席 | 长尾极瘦 |
| 最瘦席 | AGT-010 映物 / AGT-011 砺器 / AGT-012 灵枢 各 **1 卡**（各 3 槽）；MGT-001 天時 2 卡（4 槽含 2 gap）；AGT-011、AGT-027 0 个 direct 槽 | `orgmap_experts_3plus50.json`：167 槽 = direct 120 / partial 37 / gap 10 |
| 代码模板 | 含 python 块 **1726**；含 assert/pytest 1536 | 内容层扎实 |
| **`Decimal` 精确算术** | **0（0.0%）** | 全库无一处 |
| float/round 近似算术 | 1203（69%） | |
| 命中四类强制核算域 | **386（22%）** | ROAS/毛利/保本/材积重/阶梯运费/阶梯采购 |
| └ 只有 float 无 Decimal | **317** | Gate 4 必拒集 |
| 含 `INDETERMINATE`/缺输入弃权语义 | **6（0.3%）** | |
| 有 arXiv ID / 完全无文献线索 | 973（56%）/ **268** | venue 名计入线索，268 是保守上界 |
| Sage 必需 Frontmatter `description` / `name` / `version` | **22 / 17 / 5** | 覆盖率 1–2% |
| 代码含文件写 / 外联 / 动态执行 | 8 / 6 / 34（去重 **47 卡**） | `permission_ceiling: read_only` 冲突面；粗扫口径，需逐卡确认 |

### 2.2 席位绑定的采信链 —— 最贵的问题

`skill_biz_map.yaml`（`p2.skill_biz_map.v2`，**1724 条**）逐条实测 `[事实]`：

| 字段 | 分布 |
|---|---|
| `label_source` | **llm = 1722 / human = 2** |
| `role_basis` | confirmed 739（43%）/ **none 533** / declared 282 / derived 170 |
| UNMAPPED 或 basis=none 却仍派发 `role_fallback_agt` | **536 条** |
| `adjudicated_by` | **「会话内裁决」1709（99.1%）** / P2 盲评复核 8 / 用户裁定 2 |
| `confidence` | 中位 0.85；`<0.7` 的 145 条 |

对照 Sage §3.3（E97 / D-77）原文：能力制作方「**严禁自签**本人/本会话受检工作的独立验收结论」；独立验收方「**不得与同版本制作/接入为同一人或同一 AI 会话**，不采信纯自测报告」。

`[推断]` **现有 1063 条 card→seat 链接作为准入证据的采信价值是 0，不是低。** 它是 producer 自签记录。写再多卡也修不了，只能重判 + 重建签认链。

### 2.3 卖家可见面的红线，正在漏

`[事实]` Sage `docs/contracts/README.md:37`：`sage-d04-05-seller-sanitization-v1.json` 是 **18 条禁词正则闭表**，含 `paper_to_skills`、`BOS/SRC-015/众智之门`、`AGT-\d+`、`MGT-\d+`、`DUTY-`、`BVS-`、`CVS-`、`K0-K8`、`OperatingScope`、`WP-`、`UD-\d+`、`GAP-\d+`、真实 ASIN `\bB0[A-Z0-9]{8}\b`。

**净室红线方向**：`D-63/D-78` 禁拷对象是 **BOS / SRC-015 红灯仓**，**不针对 p2s**。真正会在 Gate 2 拦下 p2s 的是它自己的标识符、路径、ASIN、私有品牌词——内部合法，卖家面全禁。这是**脱敏违规**，不是净室违规。

p2s 线上发布物 `playbook/`（2008 个 html/json）逐 token 实测：

| 禁词 | 处数 | 文件数 | | 私有品牌 | vault | playbook |
|---|---:|---:|---|---|---:|---:|
| `AGT-\d+` | **2541** | 844 | | **Momcozy** | 355（149 文件） | **977（167 文件）** |
| `CVS-` | 598 | 531 | | 吸奶器 | 1475 | — |
| `K0-K8` | 446 | 31 | | Shopify | 177 | — |
| `MGT-\d+` | 329 | 65 | | Amazon（平台名，非禁词） | 3092 | — |
| ASIN 形态串 | **201** | 43 | | `paper_to_skills` | 12 | 0 |
| `BVS-` | 121 | 28 | | `BOS`/`SRC-015`/`众智之门`/`OperatingScope`/`WP-`/`/Users/` | — | **0** |
| `DUTY-` | 8 | 3 | | | | |

**非路径类禁词合计 5221 处。** 另 `paper2skills` 命中 82592 处 / 2005 文件，但上下文实测几乎全是标识符与被打印的源文件路径：`paper2skills.statement.v1`（5179）、`paper2skills-vault/<域>/...` 证据锚路径、内嵌标识符前缀。→ P0 是两处机械修改（改 schema 标识前缀 + 公开投影剥离证据锚路径），不是内容重写；`AGT-` 2541 与 Momcozy 977 是真内容，须走剥离开关。

`paper2skills-services/capabilities.json` 中 `public_knowledge` 的 `allowed_roles` **含 `visitor`**、`route: static`、`default_role: visitor`。`[推断]` `skill.sagegogo.com` 可被匿名读取，应按卖家可见面对待，Gate 2 对当前线上产物不通过（定性见 Q2）。

### 2.4 宣称 vs 实测

1. R48 提交「53 条实扫 52 covered + 1 migrated，真缺口 0」是**选题路线图条目**口径，非席位胜任口径；该提交只改 2 个文件，未产出胜任证据。踩在 Sage §1.3「四本账严格分立」上。`[事实]`
2. 同一提交自陈「首轮 workflow 有 agent 自造题目（56 条中 49 条不在清单）」——本仓 3 天前刚发生 87% 幻觉率事故。本文关键数字均主流程直接复算，fan-out 结果只用于线索。`[事实]`
3. Sage 侧同样存在宣称不实测：决策工作簿台账停在 D-65、D-66～D-86 只活 Markdown；xlsx 自称 103 术语而 `CONTEXT.md` 为 106。**两侧「已同步」都不能当证据。**`[事实]`

### 2.5 最强供给与最刚需席位几乎不重叠

Sage 侧 250 张已评估卡按席位归属实测：

- `E3`（最强，30 张，**路径全部在 p2s 实测存在**）只覆盖 **14 席**：AGT-002/003/004/005/013/040/045/046/047/048/049/050、MGT-002/003；域集中在 **08-知识图谱(7) / 16-智能体工程(6) / 10-MAS(3) / 19-风控(3) / 12-ML基础(3)** —— 治理、验证、血缘、本体类**元能力**。
- Sage D-86 #21 锁定三个首发行业包共 **14 个核心必选席位**（包1 存量GMV增长 AGT-021/023/026/016/005；包2 新品商业验证 AGT-006/007/008/009/005；包3 新市场合规进入 AGT-024/028/019/027/044/005）。
- **E3 对这 14 席覆盖数 = 1，只有 AGT-005 守衡**（同源敞口核查），且它同时出现在三包。`E2` 再补 4 席（AGT-009/016/021/027）→ **5/14 有 E2+E3 级供给，9/14 席最好证据只有 E1/E0**。
- D-85 #18 明文：先登记 30 张 E3 为 `CapabilityCandidate`，21 张 E2 跟上，**`E1`(149)/`E0`(50) 暂不登记**。

`[推断]` 严格按 Sage 已裁定准入顺序推进，p2s 交付的是「能力后台的治理层」而非首链商业闭环。要支撑三包须 9 席从 E1 升 E2 —— 补的是证据（本地复现 + 商业边界），不是卡片数量。这解释了 R32–R48 补了 64 张卡，Sage 正式 skill 台账仍是 0 条。

### 2.6 已经接过一次，实测是负的

`[事实]` `Sage_hub/Sanbao/repository-snapshot/docs/notes/implemented/capability/2026-09-12-paper2skills-effect-eval.md`（ADR-0035）：

- **L6 路由面基本干净**：供给可达 134/151、越岗暴露 **0/374**、分类字段 1338/1338 一致；正样本 top-1 97.4%（keyword）/ 89.7%（situational），负向真实误召 5.0%。
- **L7 效果面：给卡反而更差**。run1 holdout **Δ −0.85**（p=0.0038）、v2 holdout C-vs-T **Δ −0.95**（p=0.084）、C-vs-S **Δ −1.95**（p=0.0001）；六个对比方向全部一致。
- **机制**：「卡装的是论文的方法与参数，任务问的是这家公司该怎么干」。control 写「近 30 天、播放≥5 万、≥3 博主独立使用、连续≥2 周」；treat 写「72 小时语义演变周期、信息熵≥0.65、新颖度≥5.0」。判官给 control 的高分理由反复是「可直接落地」，给 treat 的低分理由反复是「阈值待标定、缺算式、偏框架」。
- **「显然的修复」被证伪**：加一条全局「参数移植纪律」条款后重跑，差距**变大**（train −0.55→−1.15，holdout −0.95→−1.10）；26/40 份产出挂上「待标定」对冲措辞（其余三臂 0/40）。已按门禁回滚。
- **附带**：全库 **678 对孪生卡**（每 L3 近重复），5 次正样本错选中 4 次选中同 L3 孪生卡；合并属材料侧决策，列为待决。
- **暴露面**：1338 张全部 `disable-model-invocation: true`（宿主全局目录已被既有 272 技能占约 7.2 万字符）。真实路由面只有 preset 的 `skill-subset` 白名单 + 斜杠命令。

`[推断]` 三条改写方案：

1. **「接上」不是目标，已经试过并失败。** 任何以「1726 张卡已接入 X 席」为成就的表述，都在引用一个测出负效应的实验。合法性必须由**效果门**背书。
2. **两仓独立收敛到同一约束**：Sanbao 因目录膨胀被迫 `model-off + 白名单装配`；Sage 标准 §2.3 恰好规定 skill「供专家职责槽按任务装配，**不自动污染全局专家提示词**」。同一物理约束，两边都认按 `capability_id` + 白名单装配。
3. **p2s 所有既有门禁（萃取五模块、审核 7/10、doctor、code ≥7/10）只测形态，不测效果**；而效果的协议（双臂 + 盲配对 + 位置偏差检验 + holdout 门 + 噪声尺度）在同生态已被完整实现，直接复用。

### 2.7 唯一已经对齐的东西

`[事实]` Sage 席位分析产物直接消费 p2s `paper2skills_common/evidence.py` 的分级词：`L1-public-or-runtime` / `L2-fixture-or-dry-run`，与 `CLAIM_LEDGER_SCHEMA_VERSION = "paper2skills.claim-ledger.v1"` 的 `PAPER_RESULT→L1 / LOCAL_REPRO→L2 / BUSINESS_ASSUMPTION→L0` 同名同义。**两侧证据阶梯本来就是一套**，缺的是身份层、脱敏层、签认层、效果层。

---

## 3. 核心矛盾（7 条，都不是格式问题）

**M1 缺资产身份层。** p2s 的循环单位是「一轮 10–12 张卡」，产物是可就地改写的静态 md；Sage 的循环单位是「`capability_id` + `asset_slug@asset_version` + `subject_sha256` + 状态机 + 退出矩阵」。实测 `version` 字段 5/1726，无 digest、无不可变发布、无 `#WO-*` 引用计数。`[推断]` → 没有主键，产出在 Sage 台账无法被引用，只能被「重新扫一遍」。

**M2 自证循环。** 见 §2.2 + D-86 #19「接口 owner 不参与同版本独立验收签认」。`[推断]` → producer==verifier 时 M2/M4 **数学上不可达**，不是「质量不够」。

**M3 算术类型不兼容。** 四类强制核算在 Sage 是一票否决硬门（100%），要求十进制精确字符串或最小货币整数、缺输入返回 `INDETERMINATE_MISSING_INPUT`、「严禁由 LLM 自由生成估算数字」。p2s 现状 386 命中 / 0 用 Decimal / 6 有弃权。更严的实现约束（并行测绘，待复核）：`CalculatorInvocation` 12 个 required 键、`currency` 枚举、`unit_declarations` 至少 1 项、`formula_version`；`MarginRoasInputs` 只 required 2/6 个字段，机器兜底本身也有洞。`[事实]` → 代码模板形态与门禁在类型层面不相容。

**M4 可见性边界没建。** 同一批内容，内部是资产、对外是违禁品。p2s 今天只有内部视图（vault、playbook），**没有「对外投影」物理层**，每次交付临时人工挑字段——这是禁词泄漏的根因，不是某次疏忽。

**M5 供给结构与需求结构错配。** 见 §2.5：E3 的 30 张覆盖 14 席，但只命中首链三包 1 席（AGT-005）。`[推断]` → **按「证据最好」推进，p2s 变成 Sage 的治理后台；按「首链需要」推进，须先补 E1→E2 证据，而那是 D-85 #18 说「暂不登记」的一档。** 两者不能同时要（Q8）。

**M6 结构正确 ≠ 业务有效，且已被实测否证。** 见 §2.6：1338 张卡接入 50 preset 后路由全绿，业务产出质量为负。根因是「论文参数 ≠ 岗位作业规则」，而「加免责条款」这个显然修复被实测证伪。`[事实]` → 不做 M6 的转化，M1–M5 全做完也只是把负资产更规范地送上线（Q9）。

**M7 对端契约自身未闭环，且比 p2s 更早阻塞。** 并行测绘发现（待复核）：SKILL.md 七键无机器契约、只有散文 + 一段 Python 字符串模板且两处矛盾；`engine_interface_version` 12 值枚举是死代码（零 `$ref`），实现另加更窄私有白名单，方向是「契约最松、实现最严」；单计划件数上限契约 64 / 实现 20（53 席按席位装配易超 20 → 422）；桌面挂载**不比对 `artifact_sha256`**（mounters 内 sha256/digest 命中 0 行），散文承诺的「临时隔离目录预校验」只有逐文件 tmp+rename；五道硬门实现语义与文档逐门错位，终裁实现 5 值而非三向；`evidence_ceiling/M2_SYNTHETIC_VERIFIED`（桌面）vs `evidence_cap/M2_SYNTHETIC_VALIDATED`（Store）分叉。`[推断]` → p2s 自检 PASS 不能证明对端能挂载，M7 在 P3 前必须由对端修复或双方约定对拍基线。

---

## 4. 目标架构

约束：不新建服务、尽量不新增顶层目录、最大化复用既有门禁。

| 层 | 落在哪 | 复用什么 | 新增什么 |
|---|---|---|---|
| **L0 原料** | `paper2skills-vault/*/Skill-*.md` | 完全不动 | 定位钉死 `M0`，永不直接对外 |
| **L1 能力目录对齐** | `paper2skills-skills/playbook-generator/scripts/config/capability_supply_map.yaml` | `skill_biz_map.yaml` 记录形态与 `adjudicated_*` 惯例；`DOMAIN_REGISTRY` | 卡片 → `capability_id`（108 项）四档对齐表（`candidate/supporting/context/none`），**不在 p2s 建席位绑定主档** |
| **L2 净化与打包** | 新 skill `paper2skills-skills/paper-封装/`（同族命名） | `sync.py` 的目标枚举与 `update_status`；`card_structure.py` 棘轮写法（存量登记、新增 FAIL） | `pack.py`、`scan_sanitization.py` |
| **L3 交付产物** | 新构建产物 `outbound/`（与 `playbook/` 同级：git 忽略、`make` 生成、不可变标签发布） | **同构复用整条 `playbook/` 发布链**（live-gate → build → 双端 sha 比对 → 回滚点 → 残留剪枝 → 标签 → `sync_main.sh` 补账） | `outbound/skill-packs/<slug>@<semver>/` |
| **L4 确定性核算** | `paper2skills_common/calculators/` | `paper2skills-code/services/`（forecast_service / mab_service）示范的共享计算件模式 | 4 个核算器：margin_breakeven_roas / first_leg_volumetric_freight / listing_compliance_dims / sdd_step_purchase_quote；十进制字符串进出；缺输入弃权 |
| **L5 门禁与证据** | `paper2skills_common/doctor.py` 加 `--outbound` 族 | **doctor 已是开工串行门槛**；`evidence.py` claim-ledger；`run_shadow_evaluation.py`；`build_fitness_snapshot.py` | 6 硬门 + 11 棘轮；`contracts-pin.json`（**引用 Sage 契约，不复制**） |
| **L6 效果转化** | `paper2skills-skills/paper-封装/scripts/eval_job_rules.py` | 复用 Sanbao ADR-0035 协议：出题只读逐字正文、判分用与卡无关量表、任务文本落盘由 agent 自读、`null` 不计入分母、位置偏差成对检验、噪声尺度 | 每条 pack 的「论文参数 → 岗位作业规则」转化件 + 双臂盲判报告；**无效果数据不得声称可用** |
| **L7 消费面** | 现有 `mas/skills/mcp_servers/skill_graph_mcp_stdio.py` | 复用为只读供给通道，**不新建服务**；`capabilities.json` 加 `outbound_supply`，初始 `unavailable`（fail-closed） | 权限封顶常量 `read_only` / `L0–L1` |

**数据流（单向）**：`论文 → vault 卡(M0) → 净化打包(M1) → outbound pack + 自检凭证(M2) →〔Sage〕fixture 影子对照(M3) →〔Sage〕DutySlot 胜任授权(M4)`

p2s 只写到 M2。M3/M4 属 Sage 企业经营控制面（D-60 三实体），与云端 `0002` 供给准入台账物理分域。ADR-2026-12-17 决策 3 的 `evidence_status: method_only_pending_fixture` 已是雏形——本方案把它从卡内声明升为机器门禁。

---

## 5. 机器契约映射表

Sage `skill` 类必含项（§2.3 Frontmatter + §1.2 六组材料 + §4.1 六联单）↔ p2s 现状逐字段处置。

| Sage 字段 | 约束 | p2s 现状 | 处置 |
|---|---|---|---|
| `name` / `slug` | 必含；安装端 `^[a-z0-9][a-z0-9-]{0,62}$`（小写、无点） | `name` 17/1726；文件名 `Skill-Xxx-Yyy` 大驼峰 | **生成期小写化 + 去点**：`Skill-Uplift-Modeling` → `uplift-modeling`；仅写 pack manifest，不回写卡 |
| `version` | 必含；禁 `latest` 浮动 | 5/1726 | **新增**：semver + `subject_sha256`（卡正文）+ 12 位 `REL_TAG`（复用 Makefile） |
| `description` | 必含 | 22/1726 | **派生**：① 首段截 ≤300 字符，由 `pack.py` 生成 |
| `permission_ceiling` | 固定 `read_only` | 无；47 卡含副作用 | **常量注入 + 前置扫描**：含写/外联/动态执行的卡不得进 outbound，标 `explicit_gap` |
| `applicable_scopes` | `OperatingScope` 六维元组（GATE-ADM-7D ⑥） | 无该概念；最接近 `biz_domain`/`biz_primary`/`method_domain` | **冲突需重建**：新增六元组，初值由 biz_map 派生 + 人工确认；六维权威定义未取得（Q3） |
| `required_knowledge_tiers` | `K0–K8` | 无；268 卡无溯源 | **新增**：`knowledge_tier` + `half_life_days` + `expires_at` |
| `required_calculators` | 命中四类计算 **100%** 绑定；实现侧为**对象列表**（含 `formula_version`/`contract_id`），桌面侧却是字符串数组 | 0/386 | **新增 + 改卡**：L4 四核算器；按对端约定选对象列表形态（M7） |
| `engine_interface_version` | 合法值含 `skill-cv-v1`；`gap-*-v1` 禁签发（`EXPLICIT_GAP_NOT_MOUNTABLE`） | 无 | **常量注入** `skill-cv-v1`；未就绪写 `static_supply_state: explicit_gap`，禁伪造可挂载态 |
| `artifact_delivery` + I/O Schema | 结构化产物 Schema；包体 1..32 文件、单文件 ≤131072 字符、总 ≤524288（实现侧，待复核） | ③ 多为 stdout 示例；R46 已补 62 个模板 pytest | **派生 + 补**：从 return 结构生成 JSON Schema；长代码模板按此拆分 |
| `declared_supply_state` vs `runtime_gate_state` | **严格解耦**；缺项保留 `preparing`/`explicit_gap`，禁追认 | `status: stable` 1536/deprecated 16/draft 3/缺 168 | **同名不同义，禁止直映**：新增 `sage_supply_state`；`capabilities.json` 的 `available/unavailable` 是站点能力口径，也不能直映 |
| 缺依据弃权 | `INDETERMINATE_MISSING_INPUT`，一票否决 | 6/1726 | **新增**：pack 校验器强制弃权分支 |
| `formula_version` / `currency` / `unit_declarations` | `CalculatorInvocation` 12 键；`currency` 枚举 7 值；`unit_declarations` ≥1；精确十进制 ≤6 位小数 | 无 | **新增**：核算器层统一，pack 只引用 |
| 净室/许可声明 | Gate 1 谱系扫描 + SPDX/商业许可 | 无许可字段；268 卡无溯源 | **新增**：许可标识；无溯源不进 pack |
| `contracts-pin` | Sage 已有 `contracts-pin.json` | 无 | **新增**：只存**指针 + 校验脚本**，绝不复制禁词正则/Schema |
| 桌面归口桶 | `skill` → **`扩展`**；按职责槽装配，不污染全局专家提示词 | 无 | 交付侧常量；p2s 不得假设全局生效 |
| 原子落盘 | 隔离目录校验摘要 → `<harnessHome>/skills/<id>/SKILL.md` | 无 | 由 Sage 执行；**验收必须断言 sha + 正文非空 + 七键齐**，禁采信空壳 `succeeded` |
| 在途版本快照 | 「在途运行锁定启动时方法版本快照」 | 可就地改写、无 digest | **L3 核心新增**：`outbound/` Append-Only + 不可变标签 |
| AccessPlan / AccessReceipt | 分项四态；聚合六态；必选未全成 → `partial_blocked`；**单计划件数上限契约 64 / 实现 20** | 无 | p2s 只产 candidate 草案；manifest 预置四态字段；按 ≤20 件分批 |
| 六动作退出 + `#WO-*` 引用计数 | 6 个 action code；未结案引用硬性拒绝物理删除 | 完全无（`sync.py` 只有 copy） | **新增**：manifest 带 `exit_support` 位图；删卡/转 deprecated 前扫引用并拒绝连带停用 |
| 四方签认账本 | `role/signer/authority_basis/subject_sha256/scope/signed_at/conflict_declaration/evidence_refs` | `adjudicated_by: 会话内裁决` | **重建**：唯一无法自动化的一项 |
| 场景 ID / 黄金夹具 | `SK01–SK02`：声明交付、缺输入弃权、越权拒绝、在途版本隔离 | 62 模板 pytest，无 SK 编号 | **映射 + 补**：现有 pytest 登记为 `SK01`；新增三类负例 |
| 本地复现等级 | Sage 直读 `L1-public-or-runtime` / `L2-fixture-or-dry-run` | **已存在且同名** | **直映**（唯一已对齐项） |
| 席位绑定主键 | 不可变 `seat_id`，正则 `^(MGT-00[1-3]|AGT-0(0[1-9]|[1-4][0-9]|50))$`；禁 `specialist-seat-NN` | `AGT-001` 格式**已合规** | **格式直映，归属不迁**：绑定主档留 Sage；p2s 只出 L1 对齐表 + 提案 |
| 效果门 | Sanbao ADR-0035 双臂盲判、holdout Δ、噪声尺度 | 完全无 | **新增 L6**：Δ≥+0.7 才可入 pack；历史值为负（§2.6） |

---

## 6. 打包管线（M0 → M1 → M2，12 步，全脚本化）

规则源在 Sage，p2s 只引用不复写。

1. 选题/写卡不变（claim-ledger fail-closed、`PYTHONHASHSEED` 定盐口径已在 ADR-2026-12-17 红线 6 固化）。
2. **候选提名**：`role_fallback_agt` 只进候选池，不再自动写成 `expert_seats`（修 536 条 UNMAPPED 却有席位）。
3. **许可与谱系登记**：`source` 必须解析为可锁定标识 + 许可，否则 `OUTBOUND_LICENSE_UNRESOLVED`。当前拦 **268 卡**。
4. **对外脱敏扫描**：按 Sage 18 闭表扫 pack，含 `AGT-/MGT-/DUTY-/BVS-/CVS-/K0-K8`、ASIN、私有品牌词（Momcozy 355）、绝对路径、来源仓名。生成期净化，只改 outbound 层。→ `OUTBOUND_SANITIZATION_HIT`。
5. **权限边界扫描**：含文件写/外联/动态执行的 47 卡 → `OUTBOUND_SIDE_EFFECT_DENIED`（**粗扫口径，逐卡确认后才上线为硬门**）。
6. **Frontmatter 合成**：补七键 + `engine_interface_version` + `static_supply_state`；slug 小写化去点；文件数/字符数受限。→ `OUTBOUND_FRONTMATTER_INCOMPLETE`。
7. **确定性核算绑定**：命中四类域必须声明并调用核算器；缺弃权分支 → `OUTBOUND_ABSTENTION_MISSING`；估算数字裸生成 → `OUTBOUND_NONDETERMINISTIC_MATH`。当前拦 **317 卡**。
8. **I/O Schema 校验**：不可结构化 → `OUTBOUND_ARTIFACT_SCHEMA_UNBOUND`。
9. **签认分离（不可自动化）**：`producer != verifier != publisher`；`verifier == producer` → `OUTBOUND_SELF_ATTESTATION`。当前拦 **1709/1724 = 99.1%**。
10. **M1 证据**：`outbound/<pack>/evidence/` 存净化 diff（原文 sha → 净化后 sha + 剥离清单）供 Gate 1/2 复验；**禁止把被剥掉的原文再当证据引用**。
11. **M2 合成夹具盲测**：复用 pytest + `run_shadow_evaluation.py`；产出正反例 + 弃权 + 越权拒绝三类，逐例带 12 位 `REL_TAG` 与 `stream_digest`。
12. **只增不改发布**：`outbound/` 走现成 `make deploy` 尾段（双端 sha 比对、文件数硬门禁、回滚点、`sync_main.sh` 补账）。**验收禁采信桌面 `succeeded` 空壳回执**，必须断言 sha + 正文非空 + 七键齐（M7）。

`[推断]` 第 3/5/7/9 步在存量上一次性拦下约 268 / 47 / 317 / 1709 条。这是这批卡此前不可采信的量化表现，早暴露比在 Sage Gate 被拒便宜一个数量级。

---

## 7. 分阶段执行

优先级对齐 Sage **D-85 #18 已裁定顺序**：先 30 张 E3 登记为 `CapabilityCandidate`，21 张 E2 补商业边界跟上，E1(149)/E0(50) 暂不登记。不自另立优先级。

| 阶段 | 目标 | 交付物 | 退出判据 | 人日 |
|---|---|---|---|---:|
| **P0 止血** | 建立隔离的公开参考出口，内部真值不变 | `paper2skills_common/outbound.py`；`paper2skills-skills/paper-封装/{SKILL.md,scripts/pack.py,scripts/scan_sanitization.py}`；`Makefile` 的 `pack` / `outbound-check`；`doctor --outbound`；`docs/adr/ADR-2026-12-20-outbound-supply-plane.md` | `make pack` 产出 `preparing` 且 `reference_only` 的目录；按 Sage 真源 18 规则 + 23 夹具验收，公开面违规 0；`make build` 内链 0 断链；`doctor --outbound` 可 FAIL | 3 |
| **P1 目录对齐 + 首批 pack** | 关掉 M1（资产身份） | `config/capability_supply_map.yaml`（1726 卡 × 108 能力四档）；`outbound/report-contract-gaps-<date>.json`；`tests/test_pack_contract.py`；`contracts-pin.json` | 按 Q8 首批 30 张全部产出通过 p2s 自检的 pack；对齐表与 Sage `candidate 13` 逐项对拍并解释差异；不求过 Sage | 8 |
| **P2 确定性核算** | 关掉 M3 | `paper2skills_common/calculators/`（4 个 + 单测）；命中卡改调用；弃权分支补齐 | 四类域核算器合规 **100%**、弃权 **100%**；`OUTBOUND_NONDETERMINISTIC_MATH` 317 → 0（范围按 Q4） | 12–15（收窄 3–4） |
| **P3 效果门 + 签认 + 对拍** | 关掉 M2 与负效应 | 首批 pack 八字段签认；复用 Sanbao L7 协议跑双臂盲判；薄席十席重判；对齐首链 3 包席位（AGT-006/023/030） | `OUTBOUND_SELF_ATTESTATION` → 0；首链 14 席卡 **#16 Δ≥+0.7** 或按 Q9 标 `explicit_gap`；孪生组每组 ≤1 张入 pack；**对端 M7 修复或双方对拍基线确定** | 10 + 真人时间（+4–6 若 Q9-A） |
| **P4 治理节拍** | 从产卡片到经营能力资产 | §8 的 17 指标脚本 → `outbound/health-<date>.json`；半衰期字段；退出动作与引用计数告警 | health **连续 4 周无 P0 红线**；硬门指标长期为 0 | 6 + 每周 0.5 |

P0/P1 可并行；P2 依赖 P1 命中集；P3 依赖 P0+P2 且**只有 P3 需要人的判断**。对端未就绪前 P3 降级为契约对拍，不宣称端到端通过。

---

## 8. 高质量管理机制（17 指标，全部可计算）

硬门 = doctor `--outbound` 直接 FAIL；棘轮 = 登记存量、新增即 FAIL（沿用 `card_structure_baseline.json`，不发明新门禁形态）。

| # | 指标 | 定义 | 阈值 | 现状 | 不达标动作 |
|---|---|---|---|---|---|
| 1 | capability 对齐率 | 归入 candidate/supporting/context 三档之一 / 全部卡 | 100% | 未测 | 未对齐不进 pack |
| 2 | candidate 深度 | 每个 capability_id 下 candidate 档卡数 | 90 个有 P 标注项各 ≥1；18 个 none 走选题 | 13/108 `[事实]` | 阻断该能力 M2 声明 |
| 3 | 席位装配提案数 | 提交 Sage 且 `verifier≠producer` 的提案 / 53 席 | ≥ 槽位数（167 下限） | 3 席有绑定，p2s 贡献 0 | 阻断该席提案 |
| 4 | 席位偏度 | max(cards)/median(cards) | ≤10 | **10.6** | 8 个超配席多余卡转席位池 |
| 5 | fallback 占比 | `role_basis≠confirmed` 的 link / 全部 | ≤5% | **57%** | 棘轮下降；不得进 pack |
| 6 | 自签率 | `adjudicated_by` 属会话内裁决 | **0%（硬门）** | **99.1%** | `OUTBOUND_SELF_ATTESTATION` FAIL |
| 7 | 核算器合规率 | 命中四类且走核算器 / 命中四类 | **100%（硬门）** | **0/386** | `OUTBOUND_NONDETERMINISTIC_MATH` FAIL |
| 8 | 弃权语义覆盖 | 含 `INDETERMINATE_MISSING_INPUT` 路径 | **100%（硬门）** | **6/1726** | `OUTBOUND_ABSTENTION_MISSING` FAIL |
| 9 | 溯源与许可完整率 | 可锁定标识 + 许可 + claim-ledger | **100%（Gate1）** | 缺 **268** | `OUTBOUND_LICENSE_UNRESOLVED` |
| 10 | 版本不可变率 | 有 semver + `subject_sha256` 的 pack / 全部 | **100%（硬门）** | **0%** | 无 digest 不得签发 |
| 11 | 禁词泄漏数 | outbound + playbook 命中 18 闭表 | **0（硬门）** | **5221 + Momcozy 977** | 阻断发布 |
| 12 | 半衰期逾期数 | `expires_at < today` 且未复验 | 0 | 字段不存在 | 自动降级 `stale_requires_reverification` |
| 13 | 引用计数孤儿 | 被未结案 `#WO-*` 或活跃方案引用却已 deprecated | 0 | 机制不存在 | 拒绝删除，先 `unbind_assignment` |
| 14 | 卡片腐烂 | `status: stable` 且 `updated` >180 天 | ≤5% | 待测 | 进复验队列（41 个 `D待补证` 槽是主来源） |
| 15 | 单计划件数 | 每 AccessPlan 候选件数 | ≤20（取实现侧更严值，M7） | 未测 | 超则分批，禁 422 |
| 16 | **岗位效果门** | 双臂配对盲判：control（不给卡）vs treat（读卡全文），Δ=treat−control，噪声下限 ±0.7 | **Δ≥+0.7 于 holdout；p<0.05；位置偏差成对检验通过** | **未测；历史 −0.85～−1.95** | Δ<0.7 记「不可分辨」；Δ<0 禁入 pack |
| 17 | 孪生卡密度 | 同 capability_id 下正文机制近重复卡对数 | 0 对入 pack | **678 对** | 每组只留一张，余转 redirect |

**节拍**：每轮 10–12 卡跑增量 #5–#11；每周五跑全量 #1–#17 → `outbound/health-<date>.json`（脚本产物，禁手改）；每月重冻对齐表（与 Sage release train 对齐，待确认）。

**四本账分立写进指标定义**：`pack 自检 PASS` ≠ `Sage 技术挂载 PASS` ≠ `专业判据盲测 PASS(M2)` ≠ `企业经营结果 M3/M4`。另依 D-75 商业冻结（`FROZEN 2026-12-19 · purchase-2026-12`）：能力就绪与套餐开售物理分离，禁从「套餐已开售」反推「能力已上线」。

---

## 9. 明确不做

- **不把「接入席位数 / 已装卡片数」当成就指标**：§2.6 已证明该指标与业务质量负相关。汇报只允许出现 #16 的 Δ 与 #1–#3 的签认覆盖数。
- **不重造效果评测协议**：Sanbao L6/L7 协议已踩过四个坑（用例从磁盘读、强重试且 `null` 不进分母、长文本落盘不走返回体、判分者噪声实测），直接复用。
- **不在本程序内自动合并 678 对孪生卡**：合并即丢卡，属材料侧决策，单开一轮交人拍板。本方案只要求同 `capability_id` 孪生组最多一张入 pack。
- **不再加卡片数量**：席位覆盖 R32–R48 已收口，再加只恶化 #4 偏度；拦路虎是 M2 签认。
- **不在 p2s 建席位绑定主档，也不建企业控制面**：DutySlot/CapabilityCandidate/CompetencyEvidence 归 Sage，与云端 `0002` 物理分域；席位权威在 `seat-bindings.v1.json`。拒绝第二真源。
- **不新建中台服务 / 新 HTTP API**：`mas_execution` 现为 `unavailable` 且有正当理由；消费面走已有 MCP stdio + 静态 pack。
- **只适配 `skill` 一类**：其余五类待对端挂载接口就绪；`knowledge_base`（`.sagepack` + Ed25519 + 六层 ownershipScope）更重，不混第一轮。
- **不复制 Sage 契约 JSON / 禁词正则**：出口直接读取 Sage 真源并锁 SHA-256 与夹具，防漂移导致「本地 PASS、Sage 拒」。
- **不在内部 `playbook/` 做全文脱敏**：已在 P0 实测证伪（会断链、毁证据 ID 与代码），改为独立 `outbound/` 投影；`playbook/` 保留内部真值。
- **不动 `paper2skills-code/nlp_voc/` 与 `papers/nlp_voc/` 镜像**（有意保留）。
- **不加 Sage 六联单没要求的字段**。

---

## 10. 需你裁决

| ID | 问题 | 选项 | 推荐 | 不裁决的后果 |
|---|---|---|---|---|
| Q1 | 独立验收方：D-86 #19 已定「制作方 周健 / 独立验收 李梁，接口 owner 不参与同版本独立验收」。p2s 批量签认沿用这套分工，还是另设第三角色？ | A 沿用 D-86 #19 / B 每域一名真人域责任方 / C 暂缓上架，pack 仅内部用 | **A** | #6 硬门永不通过，全部资产永久停在 M0 |
| Q2 | `skill.sagegogo.com` 算不算卖家可见面？ | A 算（P0 是合规必修） / B 算内部台（降为命名卫生） | **A**（`default_role: visitor` 且 public_knowledge 对 visitor 开放，与内部台「匿名恒 404」定义相反） | 判错要么白改一天，要么带着 5221 + 977 处禁词继续公开可读 |
| Q3 | `OperatingScope` 六维权威口径从哪取？ | A 从 Sage `store_operating_scope.py` 实现口径反推 / B 等 Sage 出净室口径文档 | **A** | `applicable_scopes` 无法生成 → GATE-ADM-7D ⑥ 永不可核验，pack 只能 `preparing` |
| Q4 | 317 张非确定性算术卡的处理范围？ | A 全量改（12–15 人日） / B 只改首批 E3 涉及的（3–4 人日），其余标 `explicit_gap` | **B** | A 变半年工程；B 与 D-85 #18 一致 |
| Q5 | 268 张无文献溯源线索的卡？ | A 补溯源 / B 转 deprecated / C 仅内部保留、永不进 pack | **C** | 混进 pack 会在 Gate 1 整批退回 |
| Q6 | Momcozy 等真实品牌词（355 / 线上 977）怎么处理？ | A pack 层泛化替换 / B 逐卡脱敏改写 / C 该品类卡整体不进 pack | **A** 并同步修 playbook | 品牌绑定是 D-59 已警示的回退风险（AGT-029 Momcozy 特例仅作历史来源保留） |
| Q7 | `outbound/` 是否批准为新增构建产物目录（与 `playbook/` 同级、git 忽略）？ | A 批准并配 ADR / B 退 `artifacts/`（审计语义混淆） / C 退 skill 目录内 `out/` | **A** | 无物理隔离层，M4 反复复发 |
| Q8 | 首批 pack 选哪 30 张？（决定成败的一选） | A 按证据强度：现成 E3 30 张，零补证，但只覆盖首链 1 席（AGT-005），交付**治理后台** / B 按商业需求：首链三包 14 席的 E1/E2 卡，需先 E1→E2 补证（约 9 席、15–20 人日），交付**商业后台** / C 混合：E3 中 AGT-005 的 7 张 + 三包其余 13 席各 1–2 张 E2 升级卡 | **C** | A 让 p2s 与商业闭环无关且 Sage 仍 0 条 skill；B 使 P1 从 8 膨胀到 25+ 人日且撞 D-85 #18，需先申请改裁定 |
| Q9 | 是否把「岗位效果门 #16」设为 pack 强制前置？ | A 是，Δ≥+0.7 才可进（首批 30 张约 4–6 人日/批，很可能大面积不通过） / B 否，先按结构门签发，效果后补 / C 折中：只对首链三包 14 席跑，其余按结构门 | **C** | 不裁决默认 B = 明知负效应仍接入，违反 ADR-0035 与 Sage §1.3 |
| Q10 | 供给仓许可：p2s 根目录无 `LICENSE`、`SHA256SUMS` 为 0 字节，Sage 把它列入「44 个无 LICENSE 需 owner 授权仓」，且 `paper_to_skills` 是卖家面禁词。怎么处理？ | A 给仓定 SPDX 许可 / B 走 owner 内部授权通道并出授权书 / C 逐卡声明上游 arXiv 许可 | **B** | Gate 1 一票否决，P0 起全部下游挂在这条上 |

**需求侧基线尚未冻结**：Sage duty-slot 基线挂 8 条 `pending_user_rulings` 与 `decision_points A/B`，其中 R-01「批次确认 134 个可直接保留 legacy 槽」**blocks D-60 legacy 基线冻结**。`[推断]` 冻结前，p2s 任何「席位覆盖率」都只是对未冻结基线的相对值——这也是坚持「p2s 只到 M2」的理由之一。

---

## 11. 今天就能跑的三条

```bash
# 1) 对外禁词基线（只报告，不阻断）——P0 证据起点
python3 -I -c "
import glob,re
P=r'paper_to_skills|paper2skills|BOS|SRC-015|众智之门|Momcozy|\bAGT-\d+|\bMGT-\d+|\bDUTY-|\bBVS-|\bCVS-|\bWP-|OperatingScope|\bK[0-8]\b|\bB0[A-Z0-9]{8}\b|/Users/'
t=c=0
for f in glob.glob('playbook/**/*.html',recursive=True)+glob.glob('playbook/**/*.json',recursive=True):
    n=len(re.findall(P,open(f,encoding='utf-8',errors='replace').read())); t+=n; c+=bool(n)
print('hits',t,'files',c)"
```

```bash
# 2) 四类强制核算域的准确命中集（P2 工作清单）
grep -rlEi "保本|breakeven|ROAS|毛利率|材积重|体积重|阶梯运费|阶梯采购|landed cost" paper2skills-vault/*/Skill-*.md | wc -l
```

```bash
# 3) 首批 pack 具体清单（E3 全部 30 张，路径实测 100% 存在）；先挑 AGT-005 的 7 张走 §6 全 12 步
python3 -I -c "
import json
d=json.load(open('/Users/pray/project/Sage_hub/Sage-Native-soul/drafts/analysis/analysis-expert-capability-matrix-draft-20261215.json'))
e3=[x for x in d['cards'] if x['tier']=='E3']
for x in e3: print(x['path'], '|', ','.join(x['seats']), '|', x['recommendation'])
print('total', len(e3))"
```

有了第一个真实 pack，剩下都是重复劳动；没有它，本方案仍是纸面。

---

## 12. 风险与未验证项

1. **对端未就绪比 p2s 缺工件更硬**（并行测绘实测，**我未逐条独立复算，标注待复核**）：生产三权分离需 3 名互异活跃 `is_staff`，文档记录生产为 0 → M2 今天在对端无法达成；D-60 三实体无真实表；桌面挂载兜底会伪造 4 行空 `SKILL.md` 并报 `succeeded`（`access-plan-item-mounters.ts:317-322,356-367`）；`GET .../artifacts/<slug>` 云端已实现但桌面生产未消费；宿主 semver 区间未实现；本地 `packaging-sage/product.json` 0.1.11 vs 路线图要求 `>=0.2.11`；Sage 自身契约门禁红灯的根因是 `docs/contracts/.DS_Store` 未 pin（18 份契约 SHA-256 实测一致），**别把 macOS 元数据当契约破坏**。影响：P0/P1/P2 照旧有价值；P3 的端到端演练降级为契约对拍。
2. **p2s 无 LICENSE**（实测：根目录无 `LICENSE*`，`pyproject.toml` 无 `license` 字段，`SHA256SUMS` 为 0 字节）。`[事实]` Gate 1 一票否决，纯法务动作（Q10）。
3. **`M2` 一词两义**：Sage `store-refactor` 中 M2 = 发现/缺口闭环，灵魂仓中 M2 = 合成 L2 供给就绪并写 `0002`。跨仓文档必须显式限定，否则互相误读为已达成同一件事。
4. **`applicable_scopes` 与 `required_knowledge_tiers` 依赖 Sage 定义**（Q3）。缺位时 pack 只能 `preparing`。
5. **verifier 是人的瓶颈**（Q1），技术上无法绕过：标准明文「不采信纯自测报告」「独立验收方不得为同一 AI 会话」。任何声称能自动满足的方案，都是在造第二套假台账。
6. **本文含 fan-out 测绘结论**，而本仓 3 天前刚发生 49/56 幻觉事故；所有关键数字已由主流程直接复算，对端实现结论已显式标为待复核。
7. **47 卡副作用命中为粗扫口径**，可能含 `model.eval()` 之类误报，不得直接上线为阻断门禁，需逐卡确认。
8. 首链 3 包现有绑定全部来自 Store 侧 workflow，p2s 若要参与是**与 workflow 竞争 capability_id**，而非平行新增——涉及 Store 与 p2s 供给权划分，本文不裁定（Q1/Q6 组织决策范围）。
