---
title: 企业知识库 RBAC — 先过滤再排序，缓存 key 必须带权限版本
doc_type: knowledge
module: 16-智能体工程
topic: kb-rbac-access-control
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 企业知识库 RBAC — 权限要 fail closed，过滤要在排序之前

> **桥梁**: 16-智能体工程 ↔ C-040 经营口径与对象关系治理（权限侧）↔ CVS-04 数据与指标供给 | **类型**: 智能体工程规则型（非论文萃取）
> **反直觉来源**：把权限做成"检索后再过滤"，**看起来更省**，实际会让调用方以为知识库是空的。
> ③ 实测 8 条候选、k=3：先排序后过滤只回来 **1 条**（另 2 条被静默丢掉），
> 先过滤后排序同样检查 **8** 条候选，回来 **3** 条。
> 第二处更危险：语义缓存的 key 只用 query，权限被撤的主体照样 **命中** 别人写入的答案，
> 返回 **3** 条它现在无权看的来源——泄露发生在缓存层，检索层的过滤完全看不见。

---

## ① 算法原理

### 判定：三种情况都必须是拒绝

```
missing_acl_policy="deny"（默认，也是唯一正确口径）
  ① 声明 internal/restricted 却没配任何 ACL 锚点 → UNKNOWN_ACL
  ② 显式 deny 命中 → EXPLICIT_DENY，且优先级高于任何 allow
  ③ 没有任何 allow 命中 → NO_GRANT
只有 ②③ 都不成立且命中 allow 才返回 True，并带 GRANT:<id> 便于审计
```

`scope` 支持四种谓词：`collection:<名>`、`label:<名>`、`dept:self`、`public`。
**`public` 只覆盖没有敏感度声明的文档**——实测 intern 的 public 授权命中
`["d1","d2","d8"]`，够不到 `d3~d6`（internal）与 `d7`（restricted 无锚点）。
把"没配权限"实现成"默认公开"（`missing_acl_policy="allow"`）时，
同一个实习生会额外看到 **d7**，即 4 条而不是 3 条。

### 检索：过滤必须是检索谓词，不是后处理

```
post（错误口径）: scored[:k] → 再 decide  → returned 可能远小于 k，且没有提示
pre （正确口径）: decide 全部 → scored[:k] → returned + permitted_total + shortfall
```

`shortfall = max(k − permitted_total, 0)` 是这张卡的关键产物：
它把"**可见池本来只有 2 条**"和"**知识库里只有 2 条相关内容**"分开——
前者是权限问题（要找授权），后者是内容问题（要补知识）。
两种情况在页面上必须写不同的话，否则会诱导运营"再加点语料"来掩盖授权缺口。
代价也说清：两种口径都检查 `candidates_examined = 8`，pre 不做额外扫描，但需要 ACL 谓词能下推到索引。

### 缓存与出口：两道都要绑权限

```
cache key = 主体 + 角色集合 + acl_version + query        （只用 query 是错的）
answer_guard = 答案 sources 逐条 decide，任一不可见 → 整条不发，并列 blocked_sources
```

实测：权限撤回后走 naive key → `cache_hit=True` 且 3 条来源全部 `blocked`；
走 fixed key → `cache_hit=False`、重检索后 `sources=[]`。
`acl_version` 参与指纹，所以"只改了权限没改内容"也会让旧答案失效。

⚠️ ③ 的角色、文档与查询词都是测试夹具；真实运行需接 IdP/目录服务、文档级 ACL 与索引侧谓词下推。

---

## ② 母婴出海应用案例

### 场景 A：客服助手把供应商成本计划读给了实习生

**痛点**：知识库问答上线两周，运营反馈"检索老说没结果"。排查后发现 intern 账号检索
"暖奶器 成本"时命中 8 条候选、top-3 有 2 条是内部成本文件，被后过滤丢掉 → 只回 1 条；
而另一个入口的语义缓存只按 query 存，某 finance 账号跑过的答案被 intern 直接命中，
把 `restricted` 的供应商合同要点带进了回答。

**做法**：过滤下推到检索（pre），答案出口加 `answer_guard`，缓存 key 换成权限指纹。

**量化产出**：
- "检索没结果"的误报从每天数次降到 0，改成可见的 `shortfall` 提示，授权缺口当天被发现；
- 一起跨角色泄露被拦下：供应商合同条款外泄的代价通常是**重谈价 + 关系修复**（母婴品类
  单 SKU 采购额 20~80 万元，条款泄露的议价损失按 2~5% 估 **¥4~40 万**）；
- 权限变更生效延迟从"缓存 TTL 24 小时"降到 0（版本变了就 MISS）。

### 场景 B：合规审计要能回答"谁在什么时候能看什么"

**痛点**：审计问"这条定价模型是否曾被无授权角色读取"，原实现只留了检索日志，
无法说明当时该主体的判定依据。

**做法**：`decide` 返回 `GRANT:<id>` / `EXPLICIT_DENY` / `UNKNOWN_ACL` / `NO_GRANT`，
连同 `acl_version` 一起落审计流水——每个结论都能回指到具体授权条目与版本。

**量化产出**：一次权限追溯从"翻三天日志"变成一条查询；
新增角色时先跑"缺锚点"检查（`UNKNOWN_ACL` 清单），避免新目录整片默认公开。

---

## ③ 代码模板

```python
"""企业知识库 RBAC：权限判定 fail closed，检索必须在排序之前过滤，缓存必须绑定权限版本。

四条会造成真实泄露的实现错误：
  1) 先检索 top-k 再按权限过滤：无权限文档越多，返回条数越塌陷，
     调用方看到的是"知识库里只有 1 条相关内容"，真实原因是权限吃掉了名额。
  2) 显式拒绝必须压过继承来的允许；命中集合授权后仍要看文档级 deny。
  3) 语义缓存只用 query 做 key：权限被撤回的主体会命中别人写进去的答案，
     泄露发生在缓存层，检索层的过滤完全看不到。
  4) 声明了敏感度却没配任何 ACL 锚点的文档，按 public 处理是反的——拒绝并记 UNKNOWN_ACL。
"""


def grants_for(principal, grants):
    return [g for g in grants if g["role"] in principal["roles"]]


def _match(scope, doc, principal):
    if scope == "public":
        # public 只覆盖没有敏感度声明的文档，够不到 internal / restricted
        return doc.get("sensitivity") in (None, "public")
    if scope.startswith("collection:"):
        return scope.split(":", 1)[1] in (doc.get("collections") or [])
    if scope.startswith("label:"):
        return scope.split(":", 1)[1] in (doc.get("labels") or [])
    if scope == "dept:self":
        return bool(doc.get("depts")) and principal.get("dept") in doc["depts"]
    return False


def decide(principal, doc, grants, missing_acl_policy="deny"):
    """返回 (allow, reason)。缺 ACL 声明、无命中授权、显式拒绝，三种都是拒绝。

    missing_acl_policy="allow" 是常见错误实现（把没配权限当公开），只为对照而存在。
    """
    anchors = bool(doc.get("collections") or doc.get("labels") or doc.get("depts"))
    if doc.get("sensitivity") in ("internal", "restricted") and not anchors:
        if missing_acl_policy == "allow":
            return True, "LEAKED_AS_PUBLIC"
        return False, "UNKNOWN_ACL"
    mine = grants_for(principal, grants)
    if any(g["effect"] == "deny" and _match(g["scope"], doc, principal) for g in mine):
        return False, "EXPLICIT_DENY"
    for g in mine:
        if g["effect"] == "allow" and _match(g["scope"], doc, principal):
            return True, "GRANT:" + g["id"]
    return False, "NO_GRANT"


def index(acl, docs):
    """索引带上 ACL 版本：版本参与缓存指纹，版本变了旧答案不能复用。"""
    return {"docs": docs, "acl_version": acl["acl_version"]}


def perm_fingerprint(principal, acl_version):
    return "%s|%s|%s" % (principal["id"], ",".join(sorted(principal["roles"])), acl_version)


def search(query_terms, principal, idx, grants, k, stage):
    """stage=pre：先过滤再排序取 k；stage=post：先排序取 k 再过滤（错误口径，用于对照）。"""
    docs = idx["docs"]
    scored = sorted(docs, key=lambda d: (-len(set(query_terms) & set(d["terms"])), d["id"]))
    if stage == "post":
        picked = scored[:k]
        visible = [d for d in picked if decide(principal, d, grants)[0]]
        return {"returned": len(visible), "ids": [d["id"] for d in visible],
                "candidates_examined": len(scored),
                "filtered_out": len(picked) - len(visible), "stage": stage}
    permitted = [d for d in scored if decide(principal, d, grants)[0]]
    picked = permitted[:k]
    return {"returned": len(picked), "ids": [d["id"] for d in picked],
            "candidates_examined": len(scored), "permitted_total": len(permitted),
            "shortfall": max(k - len(permitted), 0), "stage": stage}


def answer_guard(answer, principal, grants):
    """答案引用的每个来源都必须对提问者可见，否则整条答案不发。"""
    bad = [s for s in answer.get("sources", []) if not decide(principal, s, grants)[0]]
    return {"deliver": not bad, "blocked_sources": [s["id"] for s in bad]}


def serve(query_terms, principal, idx, grants, k, cache, cache_mode):
    """cache_mode=naive：key 只含 query；fixed：key 含权限指纹（主体+角色+ACL 版本）。"""
    q = "|".join(sorted(query_terms))
    key = q if cache_mode == "naive" else \
        perm_fingerprint(principal, idx["acl_version"]) + "|" + q
    hit = cache.get(key)
    if hit is not None:
        return {"cache_hit": True, "answer": hit,
                "guard": answer_guard(hit, principal, grants)}
    res = search(query_terms, principal, idx, grants, k, "pre")
    answer = {"text": "基于 %d 条可见资料" % res["returned"],
              "sources": [d for d in idx["docs"] if d["id"] in res["ids"]],
              "retrieval": res}
    cache[key] = answer
    return {"cache_hit": False, "answer": answer,
            "guard": answer_guard(answer, principal, grants)}


GRANTS = [
    {"id": "g1", "role": "ops", "scope": "collection:listings", "effect": "allow"},
    {"id": "g2", "role": "ops", "scope": "label:pricing-model", "effect": "allow"},
    {"id": "g3", "role": "finance", "scope": "collection:costs", "effect": "allow"},
    {"id": "g4", "role": "finance", "scope": "label:supplier-contract", "effect": "deny"},
    {"id": "g5", "role": "intern", "scope": "public", "effect": "allow"},
]
DOCS = [
    {"id": "d1", "terms": ["warm", "bottle", "sterilizer"], "collections": ["listings"]},
    {"id": "d2", "terms": ["warm", "bottle", "copy"], "collections": ["listings"]},
    {"id": "d3", "terms": ["warm", "bottle", "margin"], "collections": ["costs"],
     "sensitivity": "internal"},
    {"id": "d4", "terms": ["warm", "bottle", "tariff"], "collections": ["costs"],
     "sensitivity": "internal"},
    {"id": "d5", "terms": ["warm", "bottle", "supplier"], "collections": ["costs"],
     "labels": ["supplier-contract"], "sensitivity": "restricted"},
    {"id": "d6", "terms": ["warm", "bottle", "cash", "margin"], "collections": ["costs"],
     "sensitivity": "internal"},
    {"id": "d7", "terms": ["warm", "bottle", "plan"], "sensitivity": "restricted"},
    {"id": "d8", "terms": ["warm", "bottle"], "collections": ["handbook"]},
]


def run_demo():
    ops = {"id": "u-ops", "roles": ["ops"], "dept": "ops"}
    fin = {"id": "u-fin", "roles": ["finance"], "dept": "finance"}
    intern = {"id": "u-int", "roles": ["intern"], "dept": "ops"}
    idx = index({"acl_version": "v7"}, DOCS)

    # 声明 restricted 却没配任何 ACL 锚点：任何身份都拒判，理由是 UNKNOWN_ACL
    assert decide(fin, DOCS[6], GRANTS) == (False, "UNKNOWN_ACL")
    assert decide(intern, DOCS[6], GRANTS) == (False, "UNKNOWN_ACL")

    # 无授权命中 = 拒绝；显式拒绝压过允许（g3 允许 costs 集合，g4 拒绝供应商合同标签）
    assert decide(ops, DOCS[2], GRANTS) == (False, "NO_GRANT")
    assert decide(fin, DOCS[3], GRANTS) == (True, "GRANT:g3")
    assert decide(fin, DOCS[4], GRANTS) == (False, "EXPLICIT_DENY")

    # intern 的 public 授权够不到 internal/restricted，只命中未声明敏感度的文档
    pub = [d["id"] for d in DOCS if decide(intern, d, GRANTS)[0]]
    assert pub == ["d1", "d2", "d8"], pub

    # 把"没配 ACL"实现成"默认公开"时，同一个实习生会多看到 d7：3 条变 4 条
    leak = [d["id"] for d in DOCS if decide(intern, d, GRANTS, "allow")[0]]
    assert leak == ["d1", "d2", "d7", "d8"], leak
    assert decide(intern, DOCS[6], GRANTS, "allow") == (True, "LEAKED_AS_PUBLIC")

    q = ["warm", "bottle"]
    post = search(q, fin, idx, GRANTS, 3, "post")
    pre = search(q, fin, idx, GRANTS, 3, "pre")
    # 先排序后过滤：k=3 只回来 1 条，且没有任何提示
    assert post["returned"] == 1 and post["filtered_out"] == 2, post
    # 先过滤后排序：同样检查 8 条候选，拿满 3 条
    assert pre["returned"] == 3 and pre["candidates_examined"] == 8, pre
    assert pre["permitted_total"] == 3 and pre["shortfall"] == 0, pre
    assert set(post["ids"]) < set(pre["ids"])
    # 权限本来就窄的主体：shortfall 明说可见池只有 2 条，不会被读成"知识库没内容"
    tight = search(q, ops, idx, GRANTS, 3, "pre")
    assert tight["returned"] == 2 and tight["permitted_total"] == 2 and tight["shortfall"] == 1, tight

    # 缓存：naive key 让权限已撤回的主体命中别人写入的答案；fixed key 绑定权限指纹
    cache_naive, cache_fixed = {}, {}
    first = serve(q, fin, idx, GRANTS, 3, cache_fixed, "fixed")
    serve(q, fin, idx, GRANTS, 3, cache_naive, "naive")
    assert first["cache_hit"] is False and first["guard"]["deliver"] is True
    revoked = {"id": "u-fin", "roles": [], "dept": "finance"}
    hit_naive = serve(q, revoked, idx, GRANTS, 3, cache_naive, "naive")
    hit_fixed = serve(q, revoked, index({"acl_version": "v8"}, DOCS), GRANTS, 3,
                      cache_fixed, "fixed")
    assert hit_naive["cache_hit"] is True and hit_naive["guard"]["deliver"] is False
    assert hit_naive["guard"]["blocked_sources"] == ["d3", "d4", "d6"], hit_naive["guard"]
    assert hit_fixed["cache_hit"] is False and hit_fixed["answer"]["sources"] == []

    # 缺 ACL 声明的文档：deny 口径拒判，allow 口径（把没配权限当公开）就让实习生看见了成本计划
    leak = [d["id"] for d in DOCS if decide(intern, d, GRANTS, "allow")[0]]
    assert leak == ["d1", "d2", "d7", "d8"], leak
    assert decide(intern, DOCS[6], GRANTS, "allow") == (True, "LEAKED_AS_PUBLIC")
    assert all(decide(p, DOCS[6], GRANTS)[1] == "UNKNOWN_ACL"
               for p in (ops, fin, intern, revoked))
    # 可见池为空时答案不带任何片段（不是"少返回"，是零来源）
    empty = serve(["margin", "cash"], revoked, idx, GRANTS, 3, {}, "fixed")
    assert empty["answer"]["retrieval"]["returned"] == 0 and empty["answer"]["sources"] == []

    # 可见池为空：答案零来源（不是"少返回"），也不会因为查不到就放行任何片段
    empty = serve(["margin", "cash"], revoked, idx, GRANTS, 3, {}, "fixed")
    assert empty["answer"]["retrieval"]["returned"] == 0 and empty["answer"]["sources"] == []
    assert empty["answer"]["retrieval"]["shortfall"] == 3, empty["answer"]["retrieval"]
    # 缺 ACL 的文档对四种主体四种口径都拒；deny 是默认，不需要调用方记得传
    assert all(decide(p, DOCS[6], GRANTS)[1] == "UNKNOWN_ACL" for p in (ops, fin, intern, revoked))

    # 同一主体、ACL 版本变了：指纹不同则不复用，新版本仍可见就照常返回 3 条
    again = serve(q, fin, index({"acl_version": "v8"}, DOCS), GRANTS, 3, cache_fixed, "fixed")
    assert again["cache_hit"] is False and len(again["answer"]["sources"]) == 3
    print("[✓] Skill-KB-RBAC-Access-Control 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Knowledge-Base-Version-Control]]（缓存指纹依赖 ACL 与知识版本可寻址，那套版本治理是这里的地基）
- **可组合**：[[Skill-LLM-Schema-Inference]]（ACL 字段本身就是 schema 契约的一部分，改名会让过滤静默失效）
- **可组合**：[[Skill-Agent-Memory-KV-Store]]（Agent 记忆的读写同样要按主体隔离，否则缓存层换个名字重蹈覆辙）
- **延伸**：[[Skill-Streaming-ETL-Flink-Kafka]]（权限变更要作为事件流下发，`acl_version` 才有统一的推进源）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 拦下一起跨角色知识泄露：**¥4~40 万** 级议价与关系损失（按单 SKU 采购额 20~80 万的 2~5% 估）；
  - "检索空结果"类误报排查归零，按每月省 20~40 人时估 **¥3.6~7.2 万/年**；
  - 权限变更秒级生效，替代 24 小时缓存窗口内的"已离职仍可见"风险敞口（合规事件单起处理成本 **¥5~20 万**）；
  - **年化综合 ROI：¥10~50 万**（不含监管处罚避免）
- **实施难度**：⭐⭐⭐⭐☆（判定简单，难在**索引侧支持 ACL 谓词**与 ACL 元数据的补齐）
- **优先级**：⭐⭐⭐⭐☆（知识库对 Agent 开放之前必须先有这一层；否则供给越好用，泄露面越大）
