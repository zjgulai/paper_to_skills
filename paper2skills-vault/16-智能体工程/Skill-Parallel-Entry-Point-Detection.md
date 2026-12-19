---
title: Parallel Entry Point Detection — 平行入口点盘点（Shadow API 发现与路由图差分）
doc_type: knowledge
module: 16-智能体工程
topic: parallel-entry-point-detection
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2604.00694
expert_seats:
  - AGT-050
  - AGT-047
roadmap_phase: phase4
---

# Skill Card: Parallel Entry Point Detection — 平行入口点盘点

> **论文**：Internal APIs Are All You Need: Shadow APIs, Shared Discovery, and the Case Against Browser-First Agent Architectures（arXiv v1, 2026-04, cs.ET/cs.AI）
> **arXiv**：2604.00694 | **桥梁**：16-智能体工程 ↔ 21-合规决策 ↔ 19-风控反欺诈 | **席位**：`AGT-050`, `AGT-047`
> **反直觉来源**：真正能改数据的写入口往往不在任何官方清单里。论文 §7.2 的共享路由图含 500+ 域、约 10,000 个端点，全靠被动浏览流量增长——论文称这类端点为 shadow API；外部框架映射：OWASP API Security Top10 的 API9:2023 Improper Inventory Management / API9:2019 Improper Assets Management（非论文内容）；而 §8.3.1 显示 94 个测试域中 61 个无显著 bot 检测，受保护站中位加速仅 2.1× vs 无保护 6.8×，说明发现能力有强覆盖偏差。
> **业务桥**：母婴出海的 Agent/连接器常绕过网关直调第一方接口下单、退款、改地址；本卡输出「同范围内已发现的未受控写入口」证据，但只能封顶 L1——**未发现 ≠ 不存在**。

---

## ① 算法原理

### 核心思想

实证锚点：§7.2 被动流量学到的路由图达 500+ 域、约 10,000 端点，全部来自真实浏览观测；§7.4 冷启动仅 18/20 域提取成功，2/20 域因重度客户端渲染提取失败（端点未必不存在，只是观测不到）——发现是「正证据」而非「完备清单」。

机制是把 UI 背后未声明却可调用的一方接口当作待盘点对象：被动观测流量 → 启发式过滤（Content-Type 为 JSON/XML、URL 形态、POST/PUT/PATCH 为强 API 指标、响应结构）→ 归一化为可调用路由（参数、响应 shape、auth 描述符）。差分即证据：路由图已发现集合 ⊖ 官方声明清单（OpenAPI/网关路由表）= 未受控入口；§5.2.2 的 delta 量化法（行级 schema 变更 + 前后 embedding 余弦差异）作为差分计分原语。改造标注：论文该 delta 用于贡献者归因（§5.2.2 Delta-Based Contribution Attribution，按累计 delta 分配贡献者份额），本卡移作「已发现 ⊖ 已声明」差集计分。

### 数学直觉

未受控写入口 = `discovered ∩ ¬declared ∩ write_method`。每条按可调用验证强度分级：已验证可调用 → L1，仅结构命中未见可调用 → L0。因被动观测有覆盖偏差，差集是下界而非全集，整体封顶 L1。

### 关键假设与迁移

- auth 仅是路由图中的描述符字段，本文不提供网关/DB 授权矩阵差分；该维度须由同卡其他机制补齐。
- §6.1 发布只校验 manifest 结构、不做活端点测试，结构命中 ≠ 可调用。
- 迁移到企业内网：把「已发现路由」换成「网关/埋点/代码扫描得到的写入口」，官方清单换成 OpenAPI + 路由表。

**实测锚点**（论文 §8.3.1）：94 个测试域中 61 个无显著 bot 检测，受保护站中位加速仅 2.1×，无保护站 6.8×——发现能力存在强覆盖偏差。

## ② 母婴出海应用案例

### 场景1：Agent 连接器越权写入口盘点

- **业务问题**：客服/补货 Agent 通过连接器直调订单接口，绕过网关的未声明写入口（如 `POST /internal/order/refund`）无人知晓，构成越权改单风险。
- **预期产出**：从被动流量/埋点学出的路由图与网关声明清单做差集，输出「已发现且已验证」的未受控写入口清单 + 覆盖边界声明，封顶 L1。
- **三轨验证**：成本是被动观测流量与归一化管线；合规上是 OWASP API9 未受控入口的证据留存；风险是仅覆盖被真实访问到的入口，冷启动/受保护站会漏检（§8.3.1）。

### 场景2：授权矩阵差分的缺口显式化

- **业务问题**：安全负责人要「同范围写入口」全量盘点，但发现机制只能给正证据，授权矩阵（谁能调哪个写入口）本文不提供。
- **预期产出**：把差集证据与「授权矩阵差分未覆盖」并列输出，对差集外的入口标 `未发现≠不存在`，触发 L1 封顶而非放行。
- **三轨验证**：成本是把 auth 从描述符升级为授权矩阵的外部数据；合规上是审计可追溯；风险是把「未发现」误当「不存在」造成放行。

## ③ 代码模板

```python
# 被动发现的 callable routes（route graph）
DISCOVERED = [
    {"route":"POST /api/order/refund","declared":False,"write":True,"verified":True},
    {"route":"PUT  /api/user/address","declared":False,"write":True,"verified":True},
    {"route":"GET  /api/catalog/list","declared":True, "write":False,"verified":True},
    {"route":"PATCH /api/cart/promo","declared":False,"write":True,"verified":False},
]
# 官方声明清单（OpenAPI / 网关路由表）
DECLARED = {"GET  /api/catalog/list","POST /api/auth/login"}

def tier(r):
    # 已发现且已验证可调用 -> L1（封顶）；仅结构命中未见可调用 -> L0
    return "L1" if r["verified"] else "L0"

def unmanaged_write_entries():
    out = []
    for r in sorted(DISCOVERED, key=lambda x: x["route"]):  # sorted: 不依赖集合迭代序
        if r["route"] in DECLARED:   # 已声明 -> 受控
            continue
        if not r["write"]:           # 只读 -> 非写风险
            continue
        out.append((r["route"], tier(r)))
    return out

entries = unmanaged_write_entries()
routes = [p for p, _ in entries]
assert routes == ["PATCH /api/cart/promo","POST /api/order/refund","PUT  /api/user/address"]
assert dict(entries)["POST /api/order/refund"] == "L1"   # 已验证可调用
assert dict(entries)["PATCH /api/cart/promo"]  == "L0"    # 未见可调用证据
print(f"unmanaged_write_entries={len(entries)}")
print("note=差集是下界，未发现不等于不存在，整体封顶 L1")
print("[✓] 平行入口点盘点自验通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Tool-Auto-Discovery]]：工具/接口自动发现是本卡路由图构建的上游。
- **前置/可组合**：[[Skill-Tool-Description-Audit]]：声明清单的质量决定差分可信度。
- **延伸技能**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]：发现未受控写入口后交由权限门禁阻断越权调用。
- **延伸技能**：[[Skill-MUZZLE-Web-Agent-Red-Teaming]]：把盘点结果作为红队攻击面输入。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次未受控写入口（如绕过网关的退款接口）被越权触发即可造成资金与合规损失；本卡以被动观测成本换取该入口的显式证据，论文 §7.5 Tier 1 摊销后每任务成本削减 90–96%，但盘点收益属业务假设、非生产实测。
- **实施难度**：⭐⭐⭐⭐☆；被动流量归一化 + 与官方清单对齐可控，真正的成本在授权矩阵差分需外部数据补齐（本文不提供）。
- **优先级**：⭐⭐⭐⭐☆；涉及改单/退款/地址等写操作、且 Agent 有直连接口权限的场景优先；封顶 L1 意味着它降低而非消除盲区。
