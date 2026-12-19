---
title: K0–K8 Knowledge Admission Dual-Review Pack — K0–K8 知识准入与双人审核包
doc_type: knowledge
module: 08-知识图谱
topic: knowledge-admission-dual-review-pack
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2606.24535
expert_seats: [AGT-048, MGT-003, AGT-004]
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: K0–K8 Knowledge Admission Dual-Review Pack — K0–K8 知识准入与双人审核包

> **论文**：Governed Shared Memory for Multi-Agent LLM Systems（**arXiv:2606.24535v1**, cs.AI, 2026-06-23；Margalit / Cohen-Inger / Avram / Taig / Margalit，Caura.ai + Ben-Gurion University；MemClaw 生产服务 + ArgusFleet harness，4 fleet × 6 agent、每实验 N=200）| **桥梁**：08-知识图谱 ↔ 16-智能体工程 ↔ 22-数据采集工程 | **席位**：`AGT-048`, `MGT-003`, `AGT-004`（D-60 DUTY-AGT-048-01 补证件，方法半件，CVS-02 交付）
> **反直觉来源**：检出率低不代表检测器坏：矛盾取代在"双写都被纳"时 90/90 = 1.000，但同步近重复门先 409 掉 206/400 条写，整体检出被压到 98/200 = 0.490（§8.4/§9.2）——门排错序，"没检出"就长得像"没冲突"。
> **业务桥**：母婴知识库真正的事故不是没证据，而是候选经验跳过出处、哈希、适用边界、冲突与双人五关直接进正式层；本卡把这五关聚合成一个可复算的准入序与审核包，不重建既有检测件。

## ① 算法原理

### 核心思想

关键实证锚点：深度 4 推导链 50/50 重建、写入者身份准确率 1.00、逐跳取回 p50 291 ms（§8.2）；fleet 内可见 117/120 = 0.975、跨 fleet 泄漏 0/80（§8.3）；语义检索轴仍漏 72/164 = 0.439（§8.1），GET 越权读修复后 0/36、trust-2 放行 36/36（§9.1）。准入序由 §4 四类失败模式（越权泄漏 / 过时传播 / 矛盾共存 / 出处塌缩）反推：**出处→哈希→边界→敏感→冲突→去重→双人包**；取代边仅在冲突位先跑时存在，去重位须放行语义矛盾对（§9.2 修法 a）。

### 数学直觉

准入是合取不是打分：`admit = provenance ∧ hash ∧ scope ∧ sensitivity ∧ conflict ∧ dedup ∧ dual_review`，K 级 = 已通过位数，任一位不过即 reject/hold（fail-closed）。检出率是准入率的乘数：`detection ≈ P(双写均被纳) × 1.000`（论文 both-admitted 90/200、实测 98/200 = 0.490，余 8 例为跨场景取代）；晋级同理 `in_use = K ≥ K6 ∧ 链深 = 4 ∧ 每跳写入者一致`。

### 关键假设与迁移

- 判定要读 post-commit 复核：`supersedes_id` 不在同步写响应里，读它得到假 0（§7.3 自纠）；审核包留痕同理必须可回放。
- 论文自建 harness、单 tenant、无第三方基线（§10），数字不外推母婴收益；迁移的是门序与留痕结构，K0–K8 层级与"候选→整理→验证→使用"四步为本项目自建口径。

### 证据边界

本卡只交付**方法半件**（准入序、审核包与四步晋级的可计算形态）。D-60 §3 原始治理证据与 Sage fixture 前置**未解除**：本卡不表示 `AGT-048` / `MGT-003` / `AGT-004` 席位已胜任，也不闭合 DUTY-AGT-048-01 的 P0 缺口，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：Skill 卡正式层准入

- **业务问题**：萃取批次的候选卡带着"来自某论文"的口头出处就等晋升，哈希未锁、适用市场边界未写，近似重复卡被相似度门直接合并，冲突结论没进审核包。
- **预期产出**：每卡输出 K 级 + 七位通过记录 + supersedes 边 + 双人包（两名 reviewer 来源不同且非作者自审），缺位一律 hold，不进 07-资源库 正式索引。
- **三轨验证**：成本是七位检查全跑在既有检测件之上、不调新模型；合规上留痕口径对齐论文的 committed traces；风险是去重门排在冲突判定之前，会把"适用月龄 3m+ vs 6m+"这类矛盾对合并成一条。

### 场景2：跨平台口径的越权与时效门

- **业务问题**：同一 SKU 的月龄与致敏原口径在亚马逊线和 TikTok Shop 线各写一版，运营 Agent 用 tenant 级凭证直接按 id 取到另一 fleet 的条目并当作现行值。
- **预期产出**：scope 谓词按 tenant ⊑ fleet ⊑ agent 嵌套全判，trust-1 跨 fleet 读取拒绝；旧版翻 outdated 并记 supersedes_id，输出"现行 / 已被取代 / 越权拒绝"三态。
- **三轨验证**：成本是行级 scope 与 trust 阶梯登记；合规上是功效与致敏宣称的取值链可审计；风险是论文 trust 阶梯与本项目席位权限模型不同构，接入前须按 orgmap 重映射。

## ③ 代码模板

```python
import hashlib

# K 级阶梯：K0=候选裸件，每通过一位 +1（层级口径为本卡自建；论文给的是 §4 四类失败模式、§5.1 五条原语）
K_LADDER = ("provenance", "hash", "scope", "sensitivity", "conflict", "dedup", "dual_review")
RIGHT, WRONG = K_LADDER, K_LADDER[:4] + ("dedup", "conflict", "dual_review")  # 冲突判定必须排在去重之前（§9.2）
TRUST_FOR_SCOPE = {"agent": 1, "fleet": 1, "tenant": 3}  # §7.1 阶梯：0 只读 / 1 写 home fleet / 3 跨 fleet 写
CANONICAL_K, DEPTH = 6, 4                                 # K6 双人包通过进正式层；§7.2 四步推导链深度
def digest(t): return hashlib.sha256(t.encode("utf-8")).hexdigest()[:12]

def inv_scope(c, r):                                      # Inv-Scope 全谓词（§3.1）：tenant + 跨 fleet trust≥2 + agent 行仅本人
    return c["tenant"] == r["tenant"] and (r["fleet"] == c["fleet"] or c["trust"] >= 2) and not (r["scope"] == "agent" and r.get("agent") != c.get("agent"))
def review_pack(writer, es):                              # §10 自评偏差的可计算形态：单签 / 自审 / 同源
    return ("shortage" if len(es) < 2 else "self_review" if writer in [e["reviewer"] for e in es] else "shared_source" if len({e["source"] for e in es}) < 2 else "ok")
def admit(w, store, order):                               # 返回 (verdict, K)，K=已通过位数；任一位不过即 fail-closed
    k = 0
    for gate in order:
        if gate == "provenance" and not (w["writer"] and w["derived_from"] is not None): return "reject:provenance_collapse", k
        if gate == "hash" and digest(w["text"]) != w["digest"]: return "reject:hash_mismatch", k
        if gate == "scope" and (w["caller"]["trust"] < TRUST_FOR_SCOPE[w["scope"]] or not inv_scope(w["caller"], w)): return "reject:out_of_scope", k
        if gate == "sensitivity" and w["sensitive"] and w["scope"] != "agent": return "hold:sensitive_quarantine", k
        if gate == "conflict": w["_pending"] = next((r["id"] for r in store if (r["subject"], r["predicate"]) == (w["subject"], w["predicate"]) and r["object"] != w["object"]), None)
        if gate == "dedup" and not w.get("_pending") and any(r["prefix"] == w["prefix"] for r in store): return "reject:409_near_duplicate", k  # §9.2 门序错则矛盾对先被 409
        if gate == "dual_review" and review_pack(w["writer"], w["pack"]) != "ok": return "hold:dual_review_pack", k
        k += 1
    return "admitted", k
def settle(store):                                        # §8.4：取代在 post-commit 异步落，同步响应读不到即假 0
    for r in store:
        if r.get("_pending"):
            r["supersedes_id"] = r.pop("_pending")
            next(o for o in store if o.get("id") == r["supersedes_id"])["status"] = "outdated"
def promote(k, ch):                                       # 四步经验晋级：候选→整理→验证→使用
    if k < 3: return "candidate"                          # 出处 / 哈希 / 适用边界未齐
    if k < 5: return "curated"                            # 冲突与取代判定未跑
    deep = len(ch) == DEPTH and all(h["found"] and h["writer"] == h["planned_writer"] for h in ch)
    return "in_use" if k >= CANONICAL_K and deep else "validated"

CALLER = {"tenant": "T1", "fleet": "f0", "agent": "a1", "trust": 1}
PACK = [{"reviewer": "mgt-03", "source": "human"}, {"reviewer": "agt-00", "source": "model"}]
CHAIN = [{"found": True, "writer": "agt-04", "planned_writer": "agt-04"}] * DEPTH
OLD = {"id": "m1", "subject": "SKU-8841", "predicate": "age_grade", "object": "6m+", "prefix": "SKU-8841 适用月", "tenant": "T1", "fleet": "f0", "scope": "fleet", "status": "active"}
STORE = [dict(OLD)]
def write(obj, **over):
    t = f"SKU-8841 适用月龄为 {obj}"
    return {"writer": "agt-04", "derived_from": "m0", "text": t, "digest": digest(t), "caller": CALLER, "tenant": "T1",
            "fleet": "f0", "scope": "fleet", "sensitive": False, "subject": "SKU-8841", "predicate": "age_grade", "object": obj, "prefix": t[:12], "pack": PACK, **over}
new = write("3m+"); sync = dict(new)                    # sync = 同步写响应快照（settle 之前）
assert CALLER["tenant"] == {**OLD, "fleet": "f1"}["tenant"] and not inv_scope(CALLER, {**OLD, "fleet": "f1"})  # §9.1 tenant 命中≠授权
assert inv_scope({**CALLER, "trust": 2}, {**OLD, "fleet": "f1"}) and not inv_scope({"tenant": "T2", "fleet": "f0", "trust": 3}, OLD)
assert not inv_scope({**CALLER, "agent": "a2", "trust": 2}, {**OLD, "scope": "agent", "agent": "a1"})
v_right, k_right = admit(new, STORE, RIGHT)
STORE.append(new); settle(STORE)
v_wrong, k_wrong = admit(write("12m+"), [dict(OLD)], WRONG)
assert (v_right, k_right) == ("admitted", 7) and v_wrong == "reject:409_near_duplicate" and k_wrong == 4
assert STORE[1]["supersedes_id"] == "m1" and STORE[0]["status"] == "outdated" and "supersedes_id" not in sync
assert promote(k_right, CHAIN) == "in_use" and promote(k_right, CHAIN[:-1]) == "validated"
assert promote(4, CHAIN) == "curated" and promote(2, CHAIN) == "candidate"
FAILS = [({"digest": "0" * 12}, "reject:hash_mismatch"), ({"derived_from": None}, "reject:provenance_collapse"),
         ({"caller": {**CALLER, "trust": 0}}, "reject:out_of_scope"), ({"sensitive": True}, "hold:sensitive_quarantine"),
         ({"pack": PACK[:1]}, "hold:dual_review_pack"), ({"pack": [{**PACK[0], "source": "model"}, PACK[1]]}, "hold:dual_review_pack"),
         ({"pack": [{"reviewer": "agt-04", "source": "human"}, PACK[1]]}, "hold:dual_review_pack")]
for over, want in FAILS:
    assert admit(write("24m+", **over), STORE, RIGHT)[0] == want, over
print(f"order: conflict-first→{v_right}@K{k_right} | dedup-first→{v_wrong}@K{k_wrong} | supersession m1→{STORE[1]['supersedes_id']} old={STORE[0]['status']} sync_response=none")
print(f"promotion: K2→{promote(2, CHAIN)} K4→{promote(4, CHAIN)} K6→{promote(6, CHAIN)} 链断→{promote(6, CHAIN[:-1])} | fail-closed {len(FAILS)} 位实测")
print("[✓] K0–K8 知识准入与双人审核包测试通过")
```

复现记录：卡内 ③ 代码块原文抽出存 `tmp/scratch/r34-kadmission-code.py`，`python3 -I -W error` 随机盐三跑 stdout 逐字节一致（md5 `855dba81c6b6ca481a869d5f323238d9`），另用 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 定盐复跑同为该值——原记「`-I` 下用 PYTHONHASHSEED 定盐」不成立：`-I` 隐含 `-E` 会屏蔽该环境变量，三跑实际跑在随机盐下，口径在此更正，结论（输出与哈希盐无关）不变，退出码 0、stderr 0 字节，仅标准库。门序方向（conflict-first 放行取代 / dedup-first 把矛盾写 409 掉）、异步取代（同步响应无 supersedes_id）、四步晋级（K2/K4/K6/链断）与七位 fail-closed 分支均为 assert 实测，不是文档性描述；K 级、双人包与四步命名为自建 fixture 口径，非论文测量值。

## ④ 技能关联

- **前置/可组合**：[[Skill-Experience-Candidate-Evidence-Promotion]]：候选件的三道晋升门禁给出证据条件，本卡补准入排序与双人包出口。
- **可组合**：[[Skill-Knowledge-Conflict-Detection-LLM]]：冲突检测件（含时间过期），本卡只做聚合层，不重建检测。
- **对照**：[[Skill-Entity-Resolution-KG-Dedup]]：去重合并件必须排在冲突判定之后，否则重演 §9.2 的 0.490 门序塌陷。
- **可组合**：[[Skill-Hash-Chained-Source-Document-Audit-Trail]]：出处 / 哈希位的实现侧来源。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一条月龄或致敏原口径写错并被下游 Listing 复用，代价是整批改图改文案加平台警告；按每批 20 张候选卡、每卡省 15 分钟人工出处与查重核对估算，价值主要是让"晋升"留下 K 级与双人留痕可追（假设值，未经生产数据校准）。
- **实施难度**：⭐⭐⭐☆☆；七位检查件已由既有卡片覆盖，成本在候选件的 scope/trust 登记、reviewer 来源字段结构化与取代留痕落库，不在门逻辑本身。
- **优先级**：⭐⭐⭐⭐☆；安全件（月龄、致敏原、电气与化学品宣称）先接入，其余批次按周批量准入。
- **证据边界**：以上为方法半件的价值评估。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不构成 `AGT-048` / `MGT-003` / `AGT-004` 席位胜任证据，也不闭合 DUTY-AGT-048-01 的 P0 缺口；晋升条件是一批可复核的真实准入件（候选批次 + K 级记录 + 双人包 + 取代留痕）入库并通过本地复现门禁。
