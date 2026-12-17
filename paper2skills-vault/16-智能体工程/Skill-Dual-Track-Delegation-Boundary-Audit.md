---
title: Dual-Track Delegation Boundary Audit — 双轨委托边界审计
doc_type: knowledge
module: 16-智能体工程
topic: dual-track-delegation-boundary-audit
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2609.06500
roadmap_phase: phase4
expert_seats:
  - AGT-050
  - MGT-003
  - AGT-033
---

# Skill Card: Dual-Track Delegation Boundary Audit — 双轨委托边界审计

> **论文**：CAPMAS: Capability-Based Delegation of Privileges in Multi-Agent Systems (2026)
> **arXiv**：2609.06500v2 | **桥梁**: 16-智能体工程 ↔ 19-风控反欺诈 ↔ 21-合规决策 | **画布机制**: `C-016 权限边界` | **席位**: `AGT-050`, `MGT-003`, `AGT-033`
> **反直觉来源**：越权主要来自不可信推理而非恶意代码——JWT 签发后 holder 无法收窄，RFC 8693 每一跳都要同步回 IAM；授权判定方向也反过来：漏声明一个必需特权即拒绝，而不是漏配置即放行。
> **业务桥**：母婴出海的 Agent 链会递归持有 Amazon SP-API、Ads API、Shopify、3PL 的能力凭证；审计要同时回答"当时被授权到哪"和"当时声称要做什么"，这两条必须各自可版本化、可撤权。
> **数字口径**：卡内数字均出自该论文（节号随文标注）；论文原型为 20-agent / 11 任务的实验室演示，非生产部署。

---

## ① 算法原理

### 核心思想

关键实证锚点：N=100 caveat 时 CAPMAS 委托操作 0.003 ms、票据 17.4 KiB，RFC 8693 为 0.162 ms、19.0 KiB，委托操作快 30× 以上、本地衰减快 37–50×；端到端 20-agent 原型 11 任务 9 通过，leaf agent 平均只多持 0.63 个特权（§10.1 Table 1、§10.4 p.10–13）。

授权与审计共用同一条 append-only HMAC caveat 链。IAM 先用对比编码器把自然语言 query 检索成至多 k 个特权写进根 Macaroon 的 permit caveat，之后每跳只做本地衰减，服务方执行前交回 IAM 重算链并取 permit 交集判定（§6.1–6.4、§7 p.5–8）。票据轨承载范围/期限/深度/次数四维 caveat，台账轨就是这条链自身：agent_id 记录委托路径，query 绑定声称意图，rid 失效即撤权。双轨审计=同一条链读两遍，按 permit 交集还原当时被授权的范围，按 query 与 agent_id 链还原当时声称的意图，两者差集即越权证据。

### 数学直觉

`allow = 链签名有效 ∧ rid 未吊销 ∧ now < min(exp) ∧ op ∈ ⋂ permit_i`。默认拒使漏声明收敛为拒绝；重复的 exp/ttl/nr_requests 归并取最严而非取最新（§6.2 p.6）。衰减只作用于克隆分支，父票据与其他分支不受影响（§6.3 p.6）。

### 关键假设与迁移

- 威胁模型 honest-but-curious：确定性基础设施可信，agent 推理与外部输入不可信（§5 p.5）。
- 明文 caveat 是泄漏面：query 与中间推理明文入票，跨任务记忆可致 context contamination（§11 p.13）。
- k 是硬界：k=3 → 67.7% 成功（32.3% 失败）、k=10 → 90.9%、k=60 → 96.9%（§10.3.2 Table 3 p.12）；平台 scope 粒度不同，取值需重标。
- 形式化验证轨本论文没有；backup 论文 2611.25599（Tether, Lean 4）覆盖该侧，不在本 bundle。

## ② 母婴出海应用案例

### 场景1：SP-API 递归委托越权审计

- **业务问题**：补货 Agent 把票据衰减后委托给广告 Agent，广告 Agent 实际调用了订单读取；单次调用看起来都在白名单内，但整条链的授权范围早已超出用户原始意图。
- **预期产出**：逐跳重放 caveat 链，输出授权范围与意图范围的差集名单（哪个 agent_id 在哪一跳拿到并使用了未声称的 scope），附带可版本化的委托台账。
- **三轨验证**：成本是链重放而非新系统，票据即台账；合规上给出可举证的越权链路；风险是明文 caveat 把用户 query 与内部推理一起泄露给下游。

### 场景2：撤权传播与台账漂移对账

- **业务问题**：账号被平台限权或员工离职后 IAM 吊销 rid，但服务侧走离线自校验变体（CAPMAS-PK 同族思路）仍在接受旧票据，台账显示已撤权、执行面却还能跑。
- **预期产出**：对每个 rid 比对"台账吊销时刻"与"最后一次通过校验的调用时刻"，把不可传播撤权的窗口量化成风险敞口并强制终验回 IAM。
- **三轨验证**：成本是吊销时间戳与调用日志对齐；合规上满足访问矩阵与岗位分离复核；风险是论文撤权粒度只到整请求 rid，无按 agent 或按 scope 的细粒度吊销（§7 p.8）。

## ③ 代码模板

```python
import hmac, hashlib

IAM = b"root-secret"   # 根密钥只在 IAM；票据侧只有明文 caveat 与链签名

def sign(secret, caveats):                      # 级联 HMAC：删改或乱序即断链
    s = hmac.new(secret, caveats[0].encode(), hashlib.sha256).digest()
    for c in caveats[1:]:
        s = hmac.new(s, c.encode(), hashlib.sha256).digest()
    return s.hex()

def token(secret, caveats):
    return {"caveats": list(caveats), "sig": sign(secret, caveats)}
def attenuate(secret, tok, caveat):             # 本地衰减：克隆分支，不回写父票据
    return token(secret, tok["caveats"] + [caveat])
def verify(secret, tok):
    return hmac.compare_digest(tok["sig"], sign(secret, tok["caveats"]))
def kv(tok, key):
    return [c.split(":", 1)[1] for c in tok["caveats"] if c.split(":", 1)[0] == key]
def permit_sets(chain):                         # 每条 permit caveat 都是一次边界声明，可累积多条
    return [{p for p in v.split("|")} for t in chain for v in kv(t, "permit")]

def authorized(chain):                          # 默认拒：全部 permit caveat 取交集，漏声明即收窄
    return set.intersection(*permit_sets(chain))
def most_restrictive(chain, key):               # 重复 caveat 取最严，不是取最新
    return min(int(v) for t in chain for v in kv(t, key))

def grant(secret, chain, op, now, rid_live):
    if not all(verify(secret, t) for t in chain): return "tampered"
    if not rid_live: return "revoked"
    if now >= most_restrictive(chain, "exp"): return "expired"   # 根票据必含 exp（§6.4 Step 2）
    return "allow" if op in authorized(chain) else "deny"

def default_allow(chain, op):                   # 对照面：漏配置=放行，取并集
    return op in set.union(*permit_sets(chain))

def audit(chain, intent):                       # 双轨差集：授权范围 - 声称意图
    return sorted(authorized(chain) - intent)

ROOT = ["rid:r7", "iss:IAM", "exp:200", "ttl:3", "nr_requests:5", "permit:P|HR", "query:lead-salary"]
root = token(IAM, ROOT)                                 # 根票据含 rid/exp/ttl/nr_requests/permit/query
narrow = attenuate(IAM, root, "permit:P")               # Coord 收窄到 P
broad = attenuate(IAM, root, "permit:P|HR")             # Coord 给了 broad read
deep = attenuate(IAM, broad, "exp:150")
tampered = {"caveats": list(reversed(root["caveats"])), "sig": root["sig"]}

assert authorized([root, narrow]) == {"P"} and grant(IAM, [root, narrow], "P", 100, True) == "allow"
assert audit([root, narrow], {"P"}) == [] and audit([root, broad], {"P"}) == ["HR"]
assert grant(IAM, [root, narrow], "HR", 100, True) == "deny" and default_allow([root, narrow], "HR")
assert grant(IAM, [root, broad], "HR", 100, True) == "allow" and most_restrictive([root, deep], "exp") == 150
assert grant(IAM, [root, deep], "HR", 170, True) == "expired"
assert grant(IAM, [root, narrow], "P", 100, False) == "revoked" and grant(IAM, [tampered], "P", 100, True) == "tampered"
assert authorized([root]) == {"P", "HR"}          # 分支隔离：衰减不回写父票据（§6.3）
assert audit([root, narrow], set()) == ["P"]
assert most_restrictive([root, attenuate(IAM, root, "nr_requests:2")], "nr_requests") == 2

print("authorized=%s delta=%s deny_direction=default_deny" % (sorted(authorized([root, broad])), audit([root, broad], {"P"})))
print("[✓] 双轨委托边界审计自检通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]：单次调用的工具权限门禁决定"这一跳能不能做"，本卡决定"这一跳被允许携带哪些能力"。
- **互补（取舍相反）**：[[Skill-Contact-vs-Commitment-Authority-Split]]：ScopeGate 侧策略带外、模型不可读写；CAPMAS 把 query 意图明文写进可路由票据，两者对上下文暴露的取舍相反，拼起来才覆盖承诺态与委托态。
- **延伸**：[[Skill-Agent-Open-Privilege-Exposure-Audit]]：把本卡的授权减意图差集沉淀成 open privilege 度量，跨防御系统可比。
- **审计口径**：[[Skill-SOX-Duty-Segregation-Access-Matrix]]：委托台账的 agent_id 链与岗位分离访问矩阵对账，供取证与复核。
- **实现前置**：[[Skill-MCP-A2A-Protocol-Stack]]：agent_id/aud caveat 需与真实网络路径一致，否则台账记录的是模型自述而非实际链路。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次越权改价、越权退款或平台 scope 滥用带来的账号限权与资金追回成本，通常高于把 caveat 链接入现有 IAM 日志的改造成本；审计差集还能复用为权限收敛的需求清单，减少后续工单。论文侧支撑：不必要特权削减 >99.5%（相对全量传播基线，§10 p.10），授权仅占端到端操作时间的 6.1 ms/任务（§10.4 p.13）。
- **成功率不等于最小权限（红线）**：CAPMAS 的 Rel. Overpriv 为 75.6%（ASTRA）/73.8%（XLAM），显著高于 Luna 6.0 的 46.6%/21.8%，换回的是 90.9%/92.3% 成功率与零 API 成本（§10.3.2 Table 2 p.12）；只报成功率的卡片是在误导。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在特权词表与平台 scope 对齐（SP-API/Ads API/Shopify access scope 为业务侧对象，非论文内容）、票据链日志化与终验回路，不在 HMAC 本身。
- **优先级**：⭐⭐⭐⭐⭐；凡 Agent 可递归委托且能触达资金、库存或平台账号的操作，先做票据轨再接台账轨。
