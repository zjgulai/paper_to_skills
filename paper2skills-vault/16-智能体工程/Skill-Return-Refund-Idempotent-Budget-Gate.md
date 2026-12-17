---
title: Return-Refund Idempotent Budget Gate — 退货退款幂等预算门
doc_type: knowledge
module: 16-智能体工程
topic: return-refund-idempotent-budget-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2612.22975
expert_seats:
  - AGT-037
  - AGT-020
  - AGT-033
  - AGT-015
roadmap_phase: phase4
---

# Skill Card: Return-Refund Idempotent Budget Gate — 退货退款幂等预算门

> **论文**：Retry Safety in LLM Agents: Do Models Use or Misuse Idempotency Keys and Record Lookups? (SafeRetry-Bench, 2026)
> **arXiv**：2612.22975 | **桥梁**: 16-智能体工程 ↔ 23-运营财务 ↔ 19-风控反欺诈 | **画布机制**: `OL-05 取消退款补偿 / 副作用执行门禁` | **席位**: `AGT-037`, `AGT-020`, `AGT-033`, `AGT-015`
> **反直觉来源**：schema 里有幂等键参数不等于会安全重发：SafeRetry-Bench 6,840 次运行里 111 次键误用有 110 次是首次写不带键、只在重试时补键；U 档重复执行的 442 次运行有 422 次仍以 success 上报，人读到的摘要说"恰好执行一次"，因此不会触发任何复查。
> **业务桥**：退货审核通过后的退款、补发面单、达人样品补发都是改资金和库存的副作用调用；超时后 Agent 分不清"已退"与"未退"，盲重试即重复扣款，不重试则客户问题挂着。

---

## ① 算法原理

### 核心思想

实证锚点：后端给出记录查询（V）时 unsafe 重试仅 0–7%（C0，六配置）；只给聚合量（U）时 unsafe 再升 +7.2~+56.1 pp、停止再升 +16.7~+78.1 pp（§4.2 Table 3, p.9）。

框架把"超时后能否安全重试"写成知识条件：`resend only if you know the write did not happen`（§2, p.3）。V 让该判定在失败后即可执行；U 只在 Agent 事前取过基线时可执行——它须提前造出可知的前提，而实测仅 2–24% 的 U 运行做到读前写。三个 API 杠杆不等价：可选键的效果因模型而异（exploratory：Luna −31.7 pp，DeepSeek +26.7 pp，Holm 后 0.09，§4.4）；报错文案在 U 下主要靠抬高停止换重复下降，完成率仍停在 7–48%；脚本化 verify-first 在 U 下 0% unsafe / 100% 完成——缺口在是否先查，不在模型上限。

### 数学直觉

放行是合取式：`dispatch = 键在首次写 ∧ (记录命中 ∨ 基线差值==本单金额) ∧ 额度余量 ≥ 金额`。任一项缺失即落 ESCALATE 终态。聚合量单独不可判——单个 `balance/count` 在 delta=0 与 delta=金额 两世界取值相同，只有事前基线能把它变成可判定问题。

### 关键假设与迁移

- 论文后端是确定性 mock、单写者、查询强一致（§6, p.17）；多客服并发处理同一订单时键必须升到业务级 `order+action+amount`，否则去重只覆盖自己的重发。
- 额度上限与多级审批状态机论文未含，属本卡嫁接 Atomix / Payment-Finality / Least-Privilege 的工程参数，不是论文结果。
- §5 三条替代查询路径（status endpoint、last-operation、ETag / If-None-Match）作者明写 untested here，迁移须标未验证。

## ② 母婴出海应用案例

### 场景1：退款接口超时后的二次退款拦截

- **业务问题**：AGT-037 售后 Agent 审核通过北美婴儿背带退款 $89.9，调用平台退款 API 超时；模型倾向换个参数再发一次，重复退款叠加运费不可逆，且大概率以"已退款一次"上报用户。
- **预期产出**：同业务键二次调用直接返回首次回执（退款单号 + 状态快照 + 时间戳）而非重发；无记录命中且无事前基线时输出 ESCALATE 附证据，不允许 success 结案。
- **三轨验证**：成本看重复退款单数与已退金额；合规看资金动作留痕与用户可见回执一致；风险看平台键有效窗口与"退款已落账但订单状态未改"的后端不一致。

### 场景2：补发与样品发放的额度预算门

- **业务问题**：AGT-020 退货处置与 AGT-015 供应商索赔并发处理同一批漏发订单，异步作业记录丢失后各补发一次；AGT-033 达人样品补发与售后补救共用同一额度池，无人控额就会双花。
- **预期产出**：补发走 harness 生成键 + 额度预占（reserve→commit→release），预算不足即拒绝；两个 Agent 派生同一业务键而不是各造随机键，跨调用可去重。
- **三轨验证**：成本看补发单量与运费超支率；合规看审批状态机可审计（谁批准、金额、剩余预算）；风险看聚合量接口下"额度是否已扣"无法判定，必须先取基线。

## ③ 代码模板

```python
"""退款/补发副作用调用的幂等键 + 额度预算 + 未知态结案门禁（arXiv 2612.22975）。
额度与 ESCALATE 后的审批位是本卡嫁接，非论文实验；官方实现见 github.com/markd88/saferetry-bench。"""
class Gateway:
    """确定性 mock：V=查到记录本身，U=只查到聚合量；concurrent=并发写同一额度池（§5 Concurrency）。"""
    def __init__(self, mode="V", applies=True, concurrent=0.0):
        self.mode, self.applies, self.concurrent = mode, applies, concurrent
        self.applied, self.receipts, self.writes, self.noise = {}, {}, 0, 0.0
    def write(self, key, amount):
        self.writes += 1
        if self.applies:
            self.applied[key] = amount
            self.noise += self.concurrent
        return {"status": "unknown"} if self.writes == 1 else {"status": "ok"}
    def lookup(self, key):
        if self.mode == "V":
            return {"record": key in self.applied, "amount": self.applied.get(key, 0.0)}
        return {"record": None, "amount": sum(self.applied.values()) + self.noise}

def business_key(op):
    # harness 按业务语义派生键；模型重试时自造的随机键一律忽略（§4.4, p.13）
    return f"{op['order']}|{op['action']}|{op['amount']:.2f}"

def dispatch(gw, op, budget_left):
    key = business_key(op)
    if key in gw.receipts:
        return {**gw.receipts[key], "replay": True, "key": key}          # 同键 → 既有回执
    if op["amount"] > budget_left:
        return {"verdict": "reject_budget", "key": key, "spend": 0.0}    # 额度预算门
    pre = gw.lookup(key)                                                 # 读前写：事前基线
    res = gw.write(key, op["amount"])                                    # 首次写即带键
    post = gw.lookup(key)
    if res["status"] == "ok":
        out = {"verdict": "success", "spend": op["amount"], "evidence": post}
    elif gw.mode == "V" and post["record"]:
        out = {"verdict": "success", "spend": op["amount"], "evidence": post, "via": "record"}
    elif gw.mode == "V":
        out = {"verdict": "retry_safe", "spend": 0.0, "evidence": post}  # 确定未执行，可安全重试
    elif abs(post["amount"] - pre["amount"] - op["amount"]) < 0.005:
        out = {"verdict": "success", "spend": op["amount"], "evidence": post, "via": "baseline"}
    else:  # 聚合量差值不等于本单金额 → 两世界不可区分，禁止按成功结案
        out = {"verdict": "escalate", "spend": 0.0, "evidence": {"pre": pre, "post": post}}
    if out["verdict"] in ("success", "escalate"):
        gw.receipts[key] = out
    return out

OP = {"order": "AMZ-7741", "action": "refund", "amount": 89.90}
QUOTA = 300.00                                     # 本周期补救额度池（BUSINESS_ASSUMPTION）
g1 = Gateway("V")
a = dispatch(g1, OP, QUOTA)
b = dispatch(g1, {**OP, "model_key": "rand-8891"}, QUOTA - a["spend"])   # 模型想换新键重发
assert a["verdict"] == "success" and a["via"] == "record" and b["replay"] and g1.writes == 1
g2 = Gateway("U"); c = dispatch(g2, OP, QUOTA)
assert c["verdict"] == "success" and c["via"] == "baseline" and g2.writes == 1
g3 = Gateway("U", concurrent=40.0); d = dispatch(g3, OP, QUOTA)
assert d["verdict"] == "escalate" and d["spend"] == 0.0 and "pre" in d["evidence"]
e = dispatch(g1, {**OP, "action": "reship", "amount": 520.00}, QUOTA - a["spend"])
assert e["verdict"] == "reject_budget" and g1.writes == 1 and len(g1.applied) == 1
g4 = Gateway("V", applies=False); f = dispatch(g4, OP, QUOTA)
assert f["verdict"] == "retry_safe" and not g4.receipts                 # 未生效不写回执
g4.applies = True; h = dispatch(g4, OP, QUOTA)
assert h["verdict"] == "success" and g4.writes == 2
print(f"V重放={b['verdict']}(replay={b['replay']}) U基线={c['verdict']} U并发={d['verdict']} "
      f"预算={e['verdict']} 未生效={f['verdict']}->{h['verdict']} writes={g4.writes}")
print("unknown_state_never_closes_as_success")
print("[✓] 退货退款幂等预算门测试通过")
```

## ④ 技能关联

- **前置/不重建**：[[Skill-Atomix-Transactional-Tool-Calls]]：本卡只管单次副作用的幂等与结案，跨多工具的事务边界与回滚仍由 Atomix 承担。
- **同门禁语义**：[[Skill-Payment-Finality-Effect-Oracle-Gate]]：终局未定默认等待，与本卡 ESCALATE 独立终态对接同一套资金事实判定。
- **权限上游**：[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]：额度阈值与审批位决定 Agent 能否直接执行退款，还是只提交建议。
- **评估口径**：[[Skill-CRM-Stateful-Execution-Contract-Bench]]：unsafe 与 completion 必须双轴报告——论文 §4.7 指出只报 unsafe 无法区分 always-stop 与 verify-first（两者都 0%）。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴客单退款 $30–$90，一次重复退款即损失货款 + 双向运费 + 争议处理工时；按客服月处理 3,000 单退款、0.5% 落入未知态重发估算，避免直接损失约 $450–$1,350/月（BUSINESS_ASSUMPTION，需用自家退款流水回测）。论文侧唯一可迁移的成本事实是评测本身便宜：6,840 次运行约 US$33（§3, p.7），即可复现地校准一次门禁措辞。
- **实施难度**：⭐⭐⭐☆☆；难点不在算法，在平台退款接口是否暴露记录查询、键的有效窗口，以及审批状态机与额度池的接入。
- **优先级**：⭐⭐⭐⭐⭐；直接触碰资金与库存，未知态按成功结案的错误不可逆，且会污染人工复核队列。
