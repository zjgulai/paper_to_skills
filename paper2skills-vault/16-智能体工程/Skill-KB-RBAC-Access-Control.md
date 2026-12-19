---
title: 企业知识库 RBAC — 先过滤再排序，缓存 key 必须带权限版本
doc_type: knowledge
module: 16-智能体工程
topic: kb-rbac-access-control
status: stable
created: 2026-07-17
updated: 2026-12-18
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats: ["AGT-050"]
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

### R38 补强（U-7）：撤权之后还要做残留核验——MISS 不等于消失

上面那句"`acl_version` 参与指纹所以旧答案失效"只说了**不再命中**，没说**不再存在**。撤权动作完成的判定必须再扫三处残留，任一非空即 `NOT_CONTAINED_RESIDUE`：

```
① 已签发会话令牌  令牌里带的是签发时刻的角色快照，网关按快照判权限 → 撤权对存量令牌无效
② 缓存条目        版本推进只让新查询 MISS；旧条目仍在库里，版本回滚/副本同步会让它复活
                  换 key 公式也不删历史行——naive 条目在改公式后依然可被命中
③ 影子副本        答案一旦导出（周报 / 邮件 / 截图引用），检索层与缓存层就再也看不见它
```

实测（v8 为当前 ACL 版本，`retired_versions=["v7"]`）：`u-int` 的 `TK-INT-77` 快照带 `intern+finance`，撤成 `intern` 之后仍能看到 `["d3","d4","d6"]`（3 条内部成本文档）；缓存里 `bottle|warm` 这条 naive 条目判 `UNFINGERPRINTED_ENTRY`、`u-fin|finance|v7|…` 判 `STALE_ACL_VERSION_ENTRY`；导出件 `EXP-BOARD-Q4` 把 `restricted` 的 `d5` 带进了实习生周报，判 `SHADOW_COPY_LEAK`。四处残留清完并回填 `purged` 台账，`closure_allowed` 才为 `True`。

**版本回滚这条最容易漏**：缓存指纹绑的是 `acl_version`，所以 `v7 → v8 → v7`（误操作回滚、或从旧副本重建索引）会让 v7 时代写入的条目重新可命中。正确做法是**推进版本时顺手清理旧版本条目**（TTL 短 + purge 作业），而不是指望指纹永远不回退。

结案口径与 [[Skill-Security-Incident-Containment-Credential-Revoke]] 共用同一套词表（`residue` / `containment_status` / `closure_allowed`）和同一条 fail-closed 规则：**来源或版本未登记的条目按最坏情况计入残留，绝不因缺台账而跳过**——和上面 `UNKNOWN_ACL` 是同一条纪律。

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

### 场景 C（R38 补强 / U-7）：撤了权限，旧令牌、旧缓存和周报里的答案还在

**痛点**：运营把一位离职同事的 KB 权限撤掉，`acl_version` 从 v7 推到 v8，看板当场查不到内部成本口径了——三天后却被发现还能提问。三处残留：网关读的是**签发时带在令牌里的角色快照**（撤的是目录，不是那枚仍有效的 token）；v7 时代写入的语义缓存条目仍在库里，一次误操作的版本回滚让它们重新可命中；而更早一周的"暖奶器毛利周报"已经把 `d3/d4` 的数字导出成 PDF 转进了外部协作群，检索层和缓存层对此完全无感。

**做法**：把撤权做成两步——先推进 `acl_version` 让新查询 MISS，再跑一次残留核验：令牌按快照角色复判（`extra_visible` 非空即撤），缓存按版本归属清理（naive 条目一律删），导出件按 `sources` 逐条复判（任一来源不可见即撤回并重发脱敏版）。三处清零 + 回填 `purged` 台账才允许结案。

**量化产出**：撤权生效从"等目录同步 + 等缓存 TTL 24 小时 + 等存量令牌按自身 TTL 自然过期"压到**当日核验清零**；上例的离职人员残留访问若落在旺季调价窗口，按单 SKU 采购额 20~80 万的 2~5% 估议价损失 **¥4~40 万**；已导出内容属于不可撤回的既成泄露，只能靠出口复判提前拦截，单起欧美个保/商业秘密事件的处置成本 **¥5~20 万**。

---

## ③ 代码模板

```python
"""企业知识库 RBAC：权限判定 fail closed，检索必须在排序之前过滤，缓存必须绑定权限版本。

五条会造成真实泄露的实现错误：
  1) 先检索 top-k 再按权限过滤：无权限文档越多，返回条数越塌陷，
     调用方看到的是"知识库里只有 1 条相关内容"，真实原因是权限吃掉了名额。
  2) 显式拒绝必须压过继承来的允许；命中集合授权后仍要看文档级 deny。
  3) 语义缓存只用 query 做 key：权限被撤回的主体会命中别人写进去的答案，
     泄露发生在缓存层，检索层的过滤完全看不到。
  4) 声明了敏感度却没配任何 ACL 锚点的文档，按 public 处理是反的——拒绝并记 UNKNOWN_ACL。
  5) 把"推进 acl_version"当成撤权完成：版本推进只让新查询 MISS，不删旧条目、
     不撤销已签发令牌里的角色快照，也管不到已经导出的答案副本——撤权后必须再扫一遍残留。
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


# ---- R38 补强（U-7 · AGT-050）：撤权后的残留失效核验 ----
# 结案判定口径与 [[Skill-Security-Incident-Containment-Credential-Revoke]] 共用：
# residue / containment_status / closure_allowed，任一残留非空即不得关闭撤权工单。


def token_residue(tokens, live_principals, docs, grants):
    """存量令牌带的是签发时刻的角色快照：撤了目录不等于撤了这枚仍有效的 token。"""
    out = []
    for t in sorted(tokens, key=lambda x: x["token_id"]):
        live = live_principals[t["principal"]]
        snap = {"id": t["principal"], "roles": t["roles_snapshot"], "dept": live["dept"]}
        extra = [d["id"] for d in docs
                 if decide(snap, d, grants)[0] and not decide(live, d, grants)[0]]
        if extra:
            out.append({"kind": "STALE_ROLE_SNAPSHOT_TOKEN", "id": t["token_id"],
                        "extra_visible": extra, "expires": t["expires"]})
    return out


def cache_residue(cache, principals, live_version, retired_versions):
    """版本推进只让新查询 MISS：naive 条目与旧版本条目都还在库里，版本回滚即复活。

    shortcut: 按"是否以当前版本指纹开头"分类，不解析 key 字符串（查询词自身含 '|'）；
      retired_versions 由调用方从 ACL 变更流水给出，真实运行还需带 TTL 与清理作业。
    """
    live_fps = [perm_fingerprint(p, live_version) for p in principals]
    out = []
    for key in sorted(cache):
        if any(key.startswith(fp + "|") for fp in live_fps):
            continue          # 当前版本下仍可能被命中，由 serve 的 MISS 正常处理
        stale = next((v for v in retired_versions
                      if any(key.startswith(perm_fingerprint(p, v) + "|") for p in principals)), None)
        out.append({"kind": "STALE_ACL_VERSION_ENTRY" if stale else "UNFINGERPRINTED_ENTRY",
                    "id": key, "acl_version_at_write": stale or "NONE"})
    return out


def shadow_copy_residue(exports, grants):
    """答案被导出成周报/邮件后，检索层与缓存层都看不见它——只能在出口按来源逐条复判。"""
    out = []
    for e in sorted(exports, key=lambda x: x["export_id"]):
        reader = {"id": e["reader"], "roles": e["reader_roles"], "dept": e["reader_dept"]}
        bad = [d["id"] for d in e["sources"] if not decide(reader, d, grants)[0]]
        if bad:
            out.append({"kind": "SHADOW_COPY_LEAK", "id": e["export_id"], "leaked_sources": bad})
    return out


def verify_revocation_closure(tokens, cache, exports, live_principals, principals, docs,
                              grants, live_version, retired_versions, purged=()):
    """撤权是否真的生效 = 三处残留全空。不读时钟、不比时间戳，纯函数便于 fixture 固定。"""
    residue = (token_residue(tokens, live_principals, docs, grants)
               + cache_residue(cache, principals, live_version, retired_versions)
               + shadow_copy_residue(exports, grants))
    dropped = set(purged)          # 只参与成员判定，不参与输出顺序
    residue = [r for r in residue if r["id"] not in dropped]
    return {"residue": residue, "residue_total": len(residue),
            "containment_status": "CONTAINED" if not residue else "NOT_CONTAINED_RESIDUE",
            "closure_allowed": not residue}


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

    # ---- R38 补强（U-7 · AGT-050）fixture：撤权动作完成 ≠ 撤权生效 ----
    # 当前 ACL 版本 v8，v7 已退役；缓存 key 由 serve 同一个 perm_fingerprint 生成，不是手写串
    live = {"u-ops": ops, "u-fin": fin, "u-int": intern}
    toks = [
        {"token_id": "TK-INT-77", "principal": "u-int", "roles_snapshot": ["intern", "finance"],
         "expires": "2026-12-20"},
        {"token_id": "TK-FIN-31", "principal": "u-fin", "roles_snapshot": ["finance"],
         "expires": "2026-12-31"},
    ]
    cache_fixture = {
        "|".join(sorted(q)): {"text": "改公式前写入的 naive 条目"},
        perm_fingerprint(fin, "v7") + "|" + "|".join(sorted(q)): {"text": "v7 写入"},
        perm_fingerprint(fin, "v8") + "|" + "|".join(sorted(q)): {"text": "v8 写入"},
    }
    exports = [
        {"export_id": "EXP-BOARD-Q4", "reader": "u-int", "reader_roles": ["intern"],
         "reader_dept": "ops", "sources": [DOCS[0], DOCS[4]]},
        {"export_id": "EXP-HANDBOOK", "reader": "u-int", "reader_roles": ["intern"],
         "reader_dept": "ops", "sources": [DOCS[1], DOCS[7]]},
    ]
    open_res = verify_revocation_closure(toks, cache_fixture, exports, live,
                                         [ops, fin, intern, revoked], DOCS, GRANTS, "v8", ["v7"])
    assert [r["kind"] for r in open_res["residue"]] == [
        "STALE_ROLE_SNAPSHOT_TOKEN", "UNFINGERPRINTED_ENTRY",
        "STALE_ACL_VERSION_ENTRY", "SHADOW_COPY_LEAK"], open_res["residue"]
    # 快照比现职更宽的令牌：仍能看见 3 条 internal 成本文档，而 intern 真实角色一条都看不到
    assert open_res["residue"][0]["extra_visible"] == ["d3", "d4", "d6"], open_res["residue"][0]
    assert open_res["residue"][0]["id"] == "TK-INT-77"
    # TK-FIN-31 快照 == 现职角色 → 不记残留；v8 新条目同样不记（由 MISS 正常处理）
    assert open_res["residue"][1]["acl_version_at_write"] == "NONE"       # naive 条目无版本可追
    assert open_res["residue"][2]["acl_version_at_write"] == "v7"         # 版本回滚即复活的那条
    assert open_res["residue"][3]["leaked_sources"] == ["d5"], open_res["residue"][3]
    assert open_res["residue_total"] == 4 and open_res["closure_allowed"] is False
    assert open_res["containment_status"] == "NOT_CONTAINED_RESIDUE"

    # 四处残留全部处置（撤令牌 / 删旧条目 / 撤回并重发脱敏周报）并回填台账 → 才允许结案
    purged_ids = ["TK-INT-77", "|".join(sorted(q)),
                  perm_fingerprint(fin, "v7") + "|" + "|".join(sorted(q)), "EXP-BOARD-Q4"]
    closed_res = verify_revocation_closure(toks, cache_fixture, exports, live,
                                           [ops, fin, intern, revoked], DOCS, GRANTS, "v8", ["v7"],
                                           purged_ids)
    assert closed_res["residue_total"] == 0 and closed_res["containment_status"] == "CONTAINED"
    assert closed_res["closure_allowed"] is True
    print("[✓] Skill-KB-RBAC-Access-Control 测试通过")


if __name__ == "__main__":
    run_demo()
```

### 最小 fixture（撤权后残留，输入 → 期望输出，断言兜底）

当前 ACL 版本 `v8`，退役版本 `["v7"]`；`intern` 的真实角色是 `["intern"]`。缓存 key 由 `serve` 同一个 `perm_fingerprint` 生成（fixture 里不手写串）。`run_demo` 对**残留 kind 序列、每条判据字段、总数与 `closure_allowed`**逐条断言完全相等：

| # | 条目 | 输入 | 期望判定 | 钉住的臂 |
|---|------|------|----------|----------|
| 1 | `TK-INT-77` | 快照 `["intern","finance"]`，现职 `["intern"]` | **残留** `STALE_ROLE_SNAPSHOT_TOKEN`，`extra_visible=["d3","d4","d6"]` | 撤目录 ≠ 撤存量令牌 |
| 2 | `TK-FIN-31` | 快照 `["finance"]` == 现职 | 不记残留 | 快照未变宽即放行，否则误伤一片逼运维关掉整类校验 |
| 3 | naive 缓存条目 `bottle\|warm` | 无权限指纹，`acl_version_at_write="NONE"` | **残留** `UNFINGERPRINTED_ENTRY` | 改了 key 公式不删历史行 |
| 4 | `u-fin\|finance\|v7\|bottle\|warm` | 写入版本 v7 ≠ 当前 v8 | **残留** `STALE_ACL_VERSION_ENTRY` | 版本回滚 / 旧副本重建会让它复活，指望 MISS 不够 |
| 5 | `u-fin\|finance\|v8\|bottle\|warm` | 写入版本 == 当前 v8 | 不记残留 | 现行条目交给 `serve` 的 MISS 处理，不重复计入 |
| 6 | `EXP-BOARD-Q4` | 周报引用 `d1 + d5`，读者 `intern` | **残留** `SHADOW_COPY_LEAK`，`leaked_sources=["d5"]` | 导出件在检索层与缓存层之外 |
| 7 | `EXP-HANDBOOK` | 引用 `d2 + d8`，读者 `intern` | 不记残留 | 全可见的导出不算事故，避免噪声淹没真泄露 |

结论：`residue_total = 4` → `NOT_CONTAINED_RESIDUE`、`closure_allowed=False`；把这 4 条处置并回填 `purged` 台账再跑 → `residue_total=0` / `CONTAINED` / `closure_allowed=True`。

### R38 补强复跑记录（U-7 · 席位 `AGT-050`）

- **抽取方式**：用站点自己的抽取器（`card_structure.code3_block` → `build_playbook.extract_first_code_block(section_map["code"])`）取 ③ 的第一个围栏块，原样写入 `tmp/scratch/r38-u7/card-code-kb-rbac-access-control-u7.py`，三跑命令 `python3 -I -W error -X hashseed=<1|7|42>`，Python 3.12.13（该 `-X` 键 CPython 3.12 不识别，这三跑实际跑在随机盐下，见下条）。
- **哈希口径如实写**：`-X hashseed=` 与 `-X hash_seed=` 都不是 CPython 3.12 的哈希开关，未知 `-X` 键只静默落进 `sys._xoptions`，字符串哈希仍每进程随机，钉不住盐；且 `-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录从 `sys.path` 摘掉），`-I` 下连环境变量都进不来。真定盐写法是 `PYTHONHASHSEED=<n> python3 -S -W error`（用 `-S` 替 `-I`，跳过 site 但保留 env）。实测随机盐三跑与 `PYTHONHASHSEED=1/7/42` 定盐三跑 stdout MD5 均为 `de09b3cdc87ccc29f41f4a3879826530`、rc 全 `0`、stderr 全 0 字节、末行 `[✓] Skill-KB-RBAC-Access-Control 测试通过`，故结论是**输出与哈希盐无关**，不是「三颗种子一致」。③ 内 AST 无 `hash()` 调用；新增三处核验一律 `sorted()` 后按 list 输出，`live_fps` / `dropped` 两个集合只参与成员判定、不参与打印。
- **三跑与定盐对照**：随机盐三跑退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `de09b3cdc87ccc29f41f4a3879826530`，`PYTHONHASHSEED=1/7/42 python3 -S -W error` 定盐三跑同为此 MD5（单行 `[✓] Skill-KB-RBAC-Access-Control 测试通过`），与补强前的输出**完全一致**——新断言只加判定，没有改动原有那几组可见数字。
- **分支咬住说明**：5 个变异体全部被现有断言杀掉——快照与现职的比较方向取反（M1）→ 例 1 漏判，kind 序列首项变成 `UNFINGERPRINTED_ENTRY` 失败；naive 条目并入 `STALE_ACL_VERSION_ENTRY` 分类（M2）→ 例 3 的 kind 与 `acl_version_at_write="NONE"` 断言失败；导出复判直接返回空（M3）→ 例 6 的 kind 序列与 `residue_total=4` 失败；`purged` 不参与过滤（M4）→ 结案臂的 `residue_total=0` 失败；当前版本条目不再跳过（M5）→ 例 5 被误记，序列与总数同时失败。原有 `post/pre`、`shortfall`、`UNKNOWN_ACL`、naive/fixed 缓存四组断言全部保留未改。
- **与 U-7 另一卡的接口**：本卡只判"撤权之后还剩什么可见"（知识库侧），撤销动作本身的编排与令牌/副本台账扫描归 [[Skill-Security-Incident-Containment-Credential-Revoke]]；两卡字段名一致（`residue` / `containment_status` / `closure_allowed`），可直接拼成一条撤权工单的结案门禁。
- **未覆盖**：真实 IdP 的令牌签发/撤销接口、缓存后端的批量清理作业、导出件的溯源（谁转发到哪）未跑，本卡只有内存 fixture；`retired_versions` 由调用方从 ACL 变更流水给出，卡内不校验其完整性——漏传某个版本会让对应的旧条目漏判。

---

## ④ 技能关联

- **前置**：[[Skill-Knowledge-Base-Version-Control]]（缓存指纹依赖 ACL 与知识版本可寻址，那套版本治理是这里的地基）
- **可组合**：[[Skill-LLM-Schema-Inference]]（ACL 字段本身就是 schema 契约的一部分，改名会让过滤静默失效）
- **可组合**：[[Skill-Agent-Memory-KV-Store]]（Agent 记忆的读写同样要按主体隔离，否则缓存层换个名字重蹈覆辙）
- **延伸**：[[Skill-Streaming-ETL-Flink-Kafka]]（权限变更要作为事件流下发，`acl_version` 才有统一的推进源）
- **撤权残留协同（R38 补强 · U-7）**：[[Skill-Security-Incident-Containment-Credential-Revoke]] —— 本卡判"该不该看见"，那张卡判"撤销之后是不是真的没有了"。共用一套残留字段（`residue` / `containment_status` / `closure_allowed`）与同一条 fail-closed 纪律：来源或版本未登记的条目按最坏情况计入残留，撤权工单在残留清零前不得关闭。

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 拦下一起跨角色知识泄露：**¥4~40 万** 级议价与关系损失（按单 SKU 采购额 20~80 万的 2~5% 估）；
  - "检索空结果"类误报排查归零，按每月省 20~40 人时估 **¥3.6~7.2 万/年**；
  - 权限变更秒级生效，替代 24 小时缓存窗口内的"已离职仍可见"风险敞口（合规事件单起处理成本 **¥5~20 万**）；
  - 撤权后的残留核验（R38 补强）把"已撤权仍可访问"从隐性风险变成显式工单门禁，收益含在上一条，**不另计**以免重复入账；
  - **年化综合 ROI：¥10~50 万**（不含监管处罚避免）
- **实施难度**：⭐⭐⭐⭐☆（判定简单，难在**索引侧支持 ACL 谓词**与 ACL 元数据的补齐）
- **优先级**：⭐⭐⭐⭐☆（知识库对 Agent 开放之前必须先有这一层；否则供给越好用，泄露面越大）
