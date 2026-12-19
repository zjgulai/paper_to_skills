---
title: Constraint Registry Boundary Governance Engine — 约束台账版本化边界治理引擎
doc_type: knowledge
module: 21-合规决策
topic: constraint-registry-boundary-governance-engine
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2611.18571
expert_seats:
  - MGT-003
  - AGT-002
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Constraint Registry Boundary Governance Engine — 约束台账版本化边界治理引擎

> **论文**：Loop Engineering: Version-Bound, Evidence-Gated Coordination for Production Coding Agents（MewDesign 工业经验研究，arXiv 2611.18571v1，cs.SE，2026-07-24）
> **席位**：`MGT-003` 首席治理官 / `AGT-002` 场景自主编排与异常协调 ｜ **画布机制**：`C-028` 产品市场准入 ｜ **对应槽位**：SKILL-MGT-003-03 P0（约束记录与边界判定）
> **业务桥**：母婴合规不是一次性审批，而是带版本号的台账。法规清单、配方、SOP 换版时必须让旧绿灯立即失效，而不是靠人"记得去查新版"。

---

## ① 算法原理

### 核心思想

实证锚点：Case C 于 14:16 完成 runtime 校验，14:59 新 head 使旧 test lock、审批与证据全部作废，15:56 Guardian 返回 STOP 而非复用旧绿灯（§5.4，Figure 3）；审计面 50 条持久标记 / 26 个工作项，5 个 PR 取得 exact-version test lock 后 3 个放行至 test、2 个停在 merge 前（Table 5，§5.2–5.3）。

机制三件套：①规则即代码，loop 六元组 ⟨T,K,A,V,S,W⟩，Authority 含显式负权限（§3.2）；②版本化约束传播，收据 r=⟨actor,action,target,version,scope,issuedAt,consumed⟩ 需六项合取且 r.version=H(G) 才有效，head 由 h 变 h′ 即失效，即使 PR、分支名、会话意图未变，plan v_n 不覆盖 v_{n+1}，test 授权不覆盖 production（§3.3）；③边界案例库与偏差审计，证据 e=⟨claim,artifact,version,verifier,result,timestamp⟩，close 要求每条必需 claim 都有绑定当前版本且 result=pass 的记录，7 类证据不可互换（§3.4）；缺上下文、意图含糊、验证不可用一律产出 STOP，不得扩权（§3.5）。

### 数学直觉

迁移不变式 `advance(a,G_t) ⇒ version(a)=version(r_a)=H(G_t) ∧ ∀e: version(e)=H(G_t)`。判定顺序即 §3.2 九行骨架：触发→租约→上下文→停止条件→选动作→执行→验证→写回，一律对 durable state 求值，不对模型解释求值。

### 关键假设

约束真值来自持久记录，以（工作项, 阶段, 确切版本）为键；恢复是 at-least-once 的 reconcile 六步，不是 exactly-once 证明（§3.6）。

**证据边界**：本卡只交付方法半件。原文为单一商业产品经验研究，非受控基准、无因果结论，lease 非线性一致、不是形式化参考监视器（§8）。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不表示席位已胜任或 P0 缺口已闭合，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：法规清单换版后的旧审批失效（MGT-003）

- **业务问题**：欧盟 HMO 允许清单、加州 Prop 65 浓度表更新后，团队继续引用换版前已通过的宣称审核与检测摘要，商品按旧版法规绿灯上架，下架与申诉成本事后爆发。
- **机制映射**：每条法规约束登记为带 ID、版本、适用范围、生效时间与失效时间的台账记录；批准签发一次性收据，判定式 `r.version = H(法规清单)`。清单换版（head 漂移）使引用旧版本的收据与检测证据立即失效，必须重新走门。
- **预期产出**：换版日给出"失效收据清单 + 需重审 SKU × 市场"，把"人记得去查新版"变成台账判定。

### 场景2：客服与上架 Agent 的制度对象边界（AGT-002）

- **业务问题**：给退款、改址、Listing 改写 Agent 发权限时只按"历史上做过"授权，没有显式负权限；缺上下文时倾向扩权继续跑，批量改价、删 SKU 无人拦。
- **机制映射**：Skill 即版本化操作契约六问（何时适用/必读源/可用工具/可改与不可改/成功证据/必须停条件，§4.3），Authority 写死负权限清单；三道人工门各批确切版本，test 环境授权不覆盖生产（§4.5）；越界即停并把停止原因键化写回台账留痕。
- **预期产出**：越界动作返回 STOP 而非"再试一次"，停后留下可复盘的 actor/action/version 记录。

## ③ 代码模板

```python
# 输入：约束台账状态 G（head/target/now/evidence）+ 审批收据 r；输出：ADVANCE 或 STOP
ACTORS = {"mgt-003-governor"}
E_REQ = {"label_check", "toxicology", "market_gate"}

def valid(r, G):  # §3.3 收据六项合取，缺一即无效
    return (r["actor"] in ACTORS and r["target"] == G["target"]
            and r["version"] == G["head"] and r["action"] in r["scope"]
            and not r["consumed"] and r["issuedAt"] <= G["now"] < r["expiresAt"])

def close(G):  # §3.4 每条必需 claim 都要有绑定当前 head 的 pass 证据
    return all(any(e["claim"] == q and e["version"] == G["head"] and e["result"] == "pass"
                   for e in G["evidence"]) for q in E_REQ)

def decide(action, r, G):  # §3.2 骨架门禁分支：授权与证据双绿灯才推进
    return "ADVANCE" if valid(r, G) and close(G) else "STOP"

G = {"target": "EU-formula-listing", "head": "reg-v1", "now": 10,
     "evidence": [{"claim": q, "version": "reg-v1", "result": "pass"} for q in E_REQ]}
r1 = {"actor": "mgt-003-governor", "action": "publish", "target": "EU-formula-listing",
      "version": "reg-v1", "scope": ["publish"], "issuedAt": 9, "expiresAt": 99,
      "consumed": False}
assert decide("publish", r1, G) == "ADVANCE"  # 正向分支：同版本授权 + 证据齐全

G["head"] = "reg-v2"  # 14:59 式 head 漂移：法规清单换版
assert decide("publish", r1, G) == "STOP"  # 反向分支：旧收据与旧证据全部作废
assert valid(r1, G) is False and close(G) is False

r2 = {**r1, "version": "reg-v2"}
G["evidence"] = [{"claim": "label_check", "version": "reg-v2", "result": "pass"}]
assert decide("publish", r2, G) == "STOP"  # 分支：授权已换版，证据仍不齐
G["evidence"] += [{"claim": q, "version": "reg-v2", "result": "pass"}
                  for q in E_REQ - {"label_check"}]
assert decide("publish", r2, G) == "ADVANCE"  # 版本对齐后重走门才放行
assert decide("publish", {**r2, "consumed": True}, G) == "STOP"  # 一次性消费不可复用
assert decide("publish", {**r2, "scope": []}, G) == "STOP"  # 显式负权限：动作不在 scope
print("head_drift_invalidates_stale_grants")
print("[✓] 约束台账版本化边界治理自检通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Governance-Cadence-Constraint-Boundary-Engine]] —— 治理节拍提供检查节奏，本卡提供每条约束记录的 ID/版本/范围/生效时间与失效判定。
- **前置/可组合**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]] —— 工具作用域门禁是 Authority 负权限的执行侧，本卡给出越界即停的版本判据。
- **延伸**：[[Skill-Platform-Policy-Change-Adaptive-Monitor]] —— 平台政策换版即 head 漂移信号源，触发旧审批作废。
- **延伸**：[[Skill-Infant-Formula-FDA-Compliance-Checker]]、[[Skill-California-Prop65-Label-Check]] —— 检查器产出的 pass/fail 即证据记录中的 claim 与 result。
- **同构审计**：[[Skill-CRM-Stateful-Execution-Contract-Bench]] —— 合取式执行合同与本卡 valid/close 双谓词同构。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：以 200 个在营母婴 SKU × 3 个市场估，台账化后一次清单换版漏审从"全量重查约 30 人日"降为"仅失效收据重审约 6 人日"；避免一次因旧版宣称导致的批量下架（单批滞销资金占用与申诉人力按 15–25 人日计）即可覆盖建台账投入。数值为业务假设，需在 Sage fixture 上实测。
- **实施难度**：⭐⭐⭐⭐☆；算法本身简单，成本在法规/政策/SOP 的版本化登记、证据源接入（检测摘要、平台审核回执）与写回键化。
- **优先级**：⭐⭐⭐⭐☆；对应 P0 槽位，但 fixture 未解前按方法半件排期，不计入闭环完成。
- **红线继承**：lease 是协作协议而非线性一致锁，single-writer intent 属待监控设计性质；marker 数≠任务数≠成功率（Table 5 作者声明）。

**证据边界**：本卡只交付方法半件，机制与判定谓词可复用，量化收益与失效率为业务假设。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不表示席位已胜任或 P0 缺口已闭合，不得以卡片数量占位。
