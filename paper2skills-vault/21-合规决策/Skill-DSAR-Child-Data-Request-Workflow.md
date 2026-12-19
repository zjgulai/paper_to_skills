---
title: DSAR Child Data Request Workflow — 数据主体请求与儿童数据履行闭环
doc_type: knowledge
module: 21-合规决策
topic: dsar-child-data-request-workflow
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2305.03471
roadmap_phase: phase4
expert_seats:
  - AGT-044
  - AGT-034
---

# Skill Card: DSAR Child Data Request Workflow — 数据主体请求与儿童数据履行闭环

> **论文**：Streamlining personal data access requests: From obstructive procedures to automated web workflows (ICWE 2023, Springer LNCS preprint)
> **arXiv**：2305.03471 | **桥梁**: 21-合规决策 ↔ 16-智能体工程 ↔ 22-数据采集工程 | **画布机制**: `C-028 产品市场准入 / 数据主体请求履行` | **席位**: `AGT-044`(产品合规), `AGT-034`(CRM/增长)
> **反直觉来源**：DSAR 的失败点不在"提不了交"，而在"提交成功被当成履行完成"。14 人前测：手工 DRP 平均 4.3 分钟、29% 的用户完全发不出请求、仅约一半愿再次行使 RtA；用原型全部 <2 分钟（均值 1 分钟）、86% 愿定期复用——但论文 §7 仍写明 `we solely addressed the DRP herein`，副本取回、逾期与内容完整性一件都没保证。儿童请求再叠一层反向风险：§4 引 Joris et al. 指出只有少数服务商实现了至少一种身份识别措施，弱认证档下的"一键履行"就是越权读取他人儿童数据。
> **业务桥**：母婴出海同时是请求方（替家长向 Amazon/Google/Instagram 等平台提儿童数据请求）和 controller（自有 App/独立站接收父母 DSAR）；两边都要把"哪条通道、什么认证档、锁定哪些参数、几号到期、回执绑哪版规格"落成状态机而不是邮件往来。

---

## ① 算法原理

### 核心思想

2305.03471 把数据主体侧取数流程 DAP 拆成两段状态机：提交段 DRP 与取回段 DCP。图 1 的八个节点是 identify endpoint → set parameter → send request（authentication 贯穿）→ receive notification → access data → save data → ask for clarification，另有 failure 出口与 enactment 终点；ask for clarification 是回边而非终态。DCP 起点是强制等待窗口，时长从几秒到 `legally specified maximum of 30 days`（脚注 1：Art. 12(3)，前 30 天内告知可延至 60 天）。DARPAL 用一份规格覆盖三通道：requestInterface 的 manual/webinterface/api 各段都要显式 `available*`，requestParameter 锁定 `timeRange*/dataFormat*`/mediaQuality/categories，meta 带 `name*/version*/_hash*`（表 1）。履行回执即 §6 的运行时状态信号——DRP 页加载且 `no redirection to a login portal occurred` 才发 `started execution`，成功发 `success`，失败或超时发 `interaction required`。实证面：15 家服务商规格已形式化并公开，5 个仓库实测在线。本卡自建论文未覆盖的儿童分支：把 §4 认证梯度（full name→account/verified mail→ID-card）接成"主体年龄→最低认证档"强制门，并要求回执必须绑定规格 `_hash`/`version`。

### 数学直觉

履行不是一个布尔值而是合取：`enforced = channel_available ∧ auth_tier ≥ tier(age) ∧ parameters_locked ∧ receipt_bound ∧ within_deadline ∧ probe_ok`。关键口径是"缺省不等于成立"——`available` 未声明按不可用、无 `started execution` 信号不计入履行、被重定向到登录页判未履行而非已启动。逾期用 `deadline = sent + (60 if notice ≤ 30 else 30)` 分段，探针失败即把该通道从"可自动履行"降级为人工。

### 关键假设与迁移

- 通道规格会静默失效：§7 记服务商 `immensely obfuscate their page sources, perform random changes to the document object model`，故每条通道必须配周期探针，探针未过禁对外声称可一键履行。
- 本卡只保证"请求已履行、副本已取回归档"，不保证副本内容完整：§7 明确 provider-side 与 DCP/enactment 未覆盖，完整性核验与 controller 侧 SLA 是另外的卡。儿童分支（13 岁分龄、监护人代提认证档、监护关系验证回边）与回执签名链论文均未建模，属自建，须在交付物上标注口径来源。

**实测锚点**（论文 14 人前测）：手工 DRP 平均耗时 4.3 分钟、29% 的用户完全发不出请求、仅约一半愿再次行使 RtA；用原型后全部 <2 分钟（均值 1 分钟）、86% 愿定期复用。

## ② 母婴出海应用案例

### 场景1：家长代提平台儿童数据请求（我方为请求方）

- **业务问题**：家长要求导出或删除宝宝在 Amazon/Google/Instagram 上的购买与浏览记录，客服按"已提交"关单；实际等待窗口无人倒计时，且儿童请求走了姓名档弱认证，等于给越权读取开门。
- **预期产出**：每个数据源一份 DARPAL 台账（三通道 `available` + 各自认证手段），提交时锁定 timeRange/dataFormat 并留档；工单按 DRP/DCP 推进，`started execution`/`success`/`interaction required` 三态落回执，重定向登录页判未履行；儿童请求强制证件档并加监护关系验证回边（带轮次上限）。
- **三轨验证**：成本是每服务商一份规格加周期探针；合规上是 Art.15/17 的履行与逾期升级留痕；风险是服务商 DOM 随机改动使规格过期而回执仍在报成功。

### 场景2：自有 App 与独立站接收父母 DSAR（我方为 controller）

- **业务问题**：父母 DSAR 进客服邮箱后没有状态机，副本"给了"但没记给的是哪个时间窗、哪种格式；监管问询时只有邮件截图，拿不出可审计回执。
- **预期产出**：先按 SDK/遥测数据流清单界定副本应含哪些源，再按工单推进两段流程，逾期自动升级；回执最小字段集落成台账：（服务商名, 规格 `_hash`, 引擎, 规格 `version`, 状态信号, 时间戳）。
- **三轨验证**：成本是数据源盘点与工单字段化；合规上是可追溯的履行证据与拒绝理由台账；风险是 `_hash` 只绑定规格文档、回执本身无签名，防伪需自建签名链。

## ③ 代码模板

```python
AUTH_TIER = {"full_name": 1, "account": 2, "id_card": 3}  # §4 认证梯度：姓名→账号/验证邮箱→证件
CHILD_AGE = 13  # 分龄自建：COPPA 口径，论文未建模儿童分支
ST, SU, IR = "started execution", "success", "interaction required"  # §6 运行时状态信号

# DARPAL 文档（§5 表 1：meta{name*,version*,_hash*} + requestInterface{available*} + requestParameter{timeRange*,dataFormat*}）
SPECS = {
    "google": {"meta": {"name": "google", "version": 3, "_hash": "a1b2"},
               "requestInterface": {"webinterface": {"available": True, "authentication": "id_card"}},
               "requestParameter": {"timeRange": "allTime", "dataFormat": "zip"}},
    "vinted": {"meta": {"name": "vinted", "version": 2, "_hash": None},  # 规格无 _hash → 回执不可绑定
               "requestInterface": {"webinterface": {"available": True, "authentication": "id_card"}},
               "requestParameter": {"timeRange": "customRange", "dataFormat": "json"}},
    "babyapp": {"meta": {"name": "babyapp", "version": 1, "_hash": "c3d4"},
                "requestInterface": {"webinterface": {"available": True, "authentication": "account"},
                                     "manual": {"authentication": "full_name"}},  # 未声明 available* → 按不可用
                "requestParameter": {"timeRange": None, "dataFormat": "json"}},  # timeRange 未锁定
}
TICKETS = [  # id, 服务商, 通道, 主体年龄, 重定向登录页, §6 状态信号, 延期告知日, 提交日, 今日, 探针通过
    {"id":"D1","p":"google","c":"webinterface","age":9,"red":False,"sig":(ST,SU),"notice":None,"sent":0,"today":12,"probed":True},
    {"id":"D2","p":"google","c":"webinterface","age":31,"red":False,"sig":(ST,IR),"notice":30,"sent":0,"today":45,"probed":True},
    {"id":"D3","p":"google","c":"webinterface","age":9,"red":True,"sig":(ST,SU),"notice":None,"sent":0,"today":5,"probed":True},
    {"id":"D4","p":"google","c":"webinterface","age":31,"red":False,"sig":(),"notice":None,"sent":0,"today":1,"probed":True},
    {"id":"D5","p":"google","c":"webinterface","age":31,"red":False,"sig":(ST,),"notice":40,"sent":0,"today":45,"probed":False},
    {"id":"D6","p":"vinted","c":"webinterface","age":26,"red":False,"sig":(ST,SU),"notice":None,"sent":0,"today":10,"probed":True},
    {"id":"D7","p":"babyapp","c":"webinterface","age":9,"red":False,"sig":(ST,SU),"notice":None,"sent":0,"today":2,"probed":True},
    {"id":"D8","p":"babyapp","c":"webinterface","age":40,"red":False,"sig":(ST,SU),"notice":None,"sent":0,"today":2,"probed":True},
    {"id":"D9","p":"babyapp","c":"manual","age":40,"red":False,"sig":(),"notice":None,"sent":0,"today":2,"probed":True},
]

def adjudicate(t):
    """DRP/DCP 两段状态机 + 儿童认证档门 + 回执绑定 + 逾期与探针，返回工单裁决。"""
    spec = SPECS[t["p"]]
    iface = spec["requestInterface"].get(t["c"])
    if not iface or not iface.get("available"):
        return {"id": t["id"], "state": "channel_unavailable"}  # 分支1 available 未声明/False ≠ 可用
    need = AUTH_TIER["id_card"] if t["age"] < CHILD_AGE else AUTH_TIER["account"]
    if AUTH_TIER.get(iface["authentication"], 0) < need:  # 分支2 儿童强制高档
        return {"id": t["id"], "state": "auth_insufficient", "need": need}
    if len([k for k in ("timeRange", "dataFormat") if spec["requestParameter"].get(k)]) < 2:
        return {"id": t["id"], "state": "parameter_unlocked"}  # 分支3 * 强制位未锁定
    if t["red"]:
        return {"id": t["id"], "state": "unenforced_redirect"}  # 分支4 重定向登录页 = 未履行
    if ST not in t["sig"]:
        return {"id": t["id"], "state": "not_started"}  # 分支5 无启动信号不得计入履行
    if IR in t["sig"]:
        state = "interaction_required"  # 分支6 需人工介入，回边不是终态
    elif SU in t["sig"]:
        bound = bool(spec["meta"].get("_hash")) and bool(spec["meta"].get("version"))
        state = "fulfilled" if bound else "fulfilled_unbound"  # 分支7 回执须绑规格版本
    else:
        state = "running"  # 分支8 已启动未完成
    limit = 60 if t["notice"] is not None and t["notice"] <= 30 else 30  # Art.12(3) 脚注1
    return {"id": t["id"], "state": state, "deadline": t["sent"] + limit,
            "overdue": t["today"] > t["sent"] + limit, "auto_claim_ok": t["probed"]}

R = [adjudicate(t) for t in TICKETS]
by = {r["id"]: r for r in R}

assert [r["state"] for r in R] == [
    "fulfilled", "interaction_required", "unenforced_redirect", "not_started", "running",
    "fulfilled_unbound", "auth_insufficient", "parameter_unlocked", "channel_unavailable"], R
assert by["D1"]["deadline"] == 30 and by["D1"]["overdue"] is False and by["D1"]["auto_claim_ok"] is True
assert by["D2"]["deadline"] == 60 and by["D2"]["overdue"] is False  # 前 30 天内告知 → 延至 60 天
assert by["D5"]["deadline"] == 30 and by["D5"]["overdue"] is True and by["D5"]["auto_claim_ok"] is False
assert by["D3"].get("deadline") is None and by["D7"]["need"] == 3 and "deadline" not in by["D8"]
assert sum(1 for r in R if r["state"] in ("fulfilled", "fulfilled_unbound", "interaction_required", "running")) == 4  # 在途/已履行
print(f"tickets={len(R)} states={[r['state'] for r in R]}")
print("child_request_blocks_low_auth_and_receipt_needs_spec_hash")
print("[✓] DSAR儿童数据请求工作流测试通过")
```

## ④ 技能关联

- **同域互补**：[[Skill-CTrace-Runtime-GDPR-Conformance]] 把删除权做成执行轨迹上的运行时谓词（拦截侧）；本卡补请求侧的状态机与回执绑定，二者共用"未真正执行即判未履行"的口径。
- **上游输入**：[[Skill-Connected-Baby-App-Privacy-Telemetry]] 给出母婴 App 的 SDK/遥测采集源清单，决定 DSAR 副本"应包含哪些数据源"——论文只覆盖请求路径，未做数据流盘点。
- **规则来源**：[[Skill-Privacy-COPPA-Compliance]] 提供 13 岁分龄与可验证家长同意口径，是本卡"年龄→最低认证档"门的输入；儿童请求还须叠加监护关系验证回边。
- **可组合**：[[Skill-Idempotent-Outbox-Connector-Receipt-Adapter]] 提供出站消息的幂等与重试，把履行回执落成不重不丢、可按规格版本追溯的台账。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文侧效率口径（n=14，作者自评 highly preliminary and hardly generalizable）为提交成功率 71%→100%、单次人工 4.3→1 分钟、复访意愿 50%→86%，可作自动化收益的量级参考。业务假设侧：一个母婴站点接入的第三方数据源通常 8–20 个，DSAR 工单人工盘点与跟催约 1.5–4 人时/单，按 20–150 单/月测算可省 50%–75% 跟进工时；更大的一笔是逾期或越权履行带来的监管处罚与儿童数据泄露处置，量级在单次数万元至年营收百分比区间（随市场与主体数浮动）。
- **实施难度**：⭐⭐⭐⭐☆；算法本身是状态机与门控，主要成本在按服务商维护 DARPAL 规格、SDK/遥测数据流盘点、周期探针与回执字段落档；论文原型仅支持 Automa 引擎、前端仅德语、质检与众包未实现。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及儿童数据、跨境个人数据导出/删除、或对外宣称"可行使数据主体权利"的场景优先，无探针与回执绑定的通道一律不得对外承诺自动履行。
