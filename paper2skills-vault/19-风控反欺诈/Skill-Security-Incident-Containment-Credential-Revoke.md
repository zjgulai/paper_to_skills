---
doc_type: skill-card
module: 19-风控反欺诈
topic: 安全事件隔离与跨平台凭证应急吊销
title: Skill-Security-Incident-Containment-Credential-Revoke
domain: 19-风控反欺诈
expert_seats: ["AGT-050"]
tags: [incident-containment, credential-revocation, blast-radius, security-graph, c-016, agt-050]
source: literature-review
created: 2026-12-02
updated: 2026-12-18
roadmap_phase: phase4
---

# 安全事件爆炸半径隔离与跨平台凭证应急吊销（Incident Containment & Credential Revocation）

> **归属数字专家**：`AGT-050`（门卫 · 信息安全与权限） | **画布定位**：`C-016` / `C-011` 信息安全与权限 · 安全事件处理、最小割隔离与派生凭证级联吊销

## ① 算法原理

跨境电商与多智能体工作台连接着 Amazon SP-API、Shopify Admin Token、广告账户令牌与飞书/ERP 接口。一旦某个员工终端、第三方插件或子 Agent 凭证疑似泄露，传统“人工逐个排查”会导致数小时空窗期；而“一刀切关停全部服务”又会造成正常店铺断流。

参考多智能体在线选择性隔离框架 **Airlock**（最小割爆炸半径界定）与层级派生凭证级联吊销机制，本 Skill 执行确定性安全应急响应：
1. **委托图前向追踪爆炸半径（Blast Radius Forward Trace）**：在凭证与会话有向图 $G=(V, E)$ 上，从受感染节点 $v_0$ 出发做可达性遍历，精准定位所有派生子令牌与可触达敏感数据资产。
2. **级联吊销与选择性断路（Selective Quarantine）**：立即吊销受影响子树中的全部短期/长期 Token、冻结关联席位写权限，同时保留未受污染独立信任域的只读与正常履约链路。

### R38 补强（U-7）：吊销完成 ≠ 遏制完成——撤权后的残留失效核验

上面两步返回的是**吊销意图**，不是遏制事实。委托图 $G=(V,E)$ 只覆盖"以凭证为节点"的那部分，两类残留天然长在图外，吊销接口全部返回 200 也碰不到它们：

1. **已签发会话令牌（`SESSION_TOKEN`）**：子令牌自带 TTL 且多数走离线校验（JWT / 短期 access token），吊销父凭证不会让它立刻失效，持有者仍可拿旧令牌继续调用。判据：`minted_from ∈ revoked` 且令牌本身不在吊销清单内且 `expires_at > 基准日` → `OFFLINE_VALID_UNTIL_EXPIRY`。到期日按**日粒度**取"到期当日即视为已失效"（`<=` 而非 `<`），接入真实台账后换成带时区的时间戳比较。
2. **缓存与影子副本（`SHADOW_COPY`）**：报表导出 CSV、看板快照、邮件日报、语义缓存条目——产物一旦落盘，读路径就不再需要那枚凭证（匿名共享桶、已签名 URL、邮箱附件），吊销对它们**完全无效**。判据：`produced_by ∈ revoked` 且 `read_requires_credential=False` → `READABLE_WITHOUT_CREDENTIAL`，必须逐条清除或改写访问控制。
3. **签发者/产出者未登记按最坏情况计入**：字段缺失时不得跳过，记 `PROVENANCE_UNKNOWN` 残留。缺台账本身就是要拦的对象——这与 [[Skill-KB-RBAC-Access-Control]] 里"声明了敏感度却没配 ACL 锚点 → `UNKNOWN_ACL` 拒判"是同一条 fail-closed 口径：**"没记录"永远不等于"没风险"**。

结案条件因此是三段合取：`revoked = Reach(v₀)`（爆炸半径算全）∧ 残留扫描为空 ∧ 每条残留都有清除回填（`purged` 台账）。`closure_allowed=False` 时事件只能保持 OPEN，不能因为"吊销脚本跑完了"就关单——二次入侵几乎都发生在这段空窗。

## ② 母婴出海应用场景

1. **离职交接或外包代运营 API Key 疑似泄露秒级止血**：自动遍历该凭证派生的子 Webhook 与报表导出任务，一键级联吊销而不影响其他站点主账号正常发货。
2. **恶意提示注入污染单席位后的横向移动阻断**：当某个外部邮件解析 Agent 触发越权探针告警时，瞬间切断其下游工具凭证，将爆炸半径锁死在单沙箱内。
3. **高危 PII 访问异常自动冻结并留存审计快照**：保护欧美母婴家庭收件地址与儿童关联隐私信息免遭批量拖库。

### 场景补强（R38 / U-7）：代运营令牌吊销"完成"后，旧会话与导出件仍在跑

**痛点**：某代运营子账号的 SP-API 令牌疑似外泄，值班同学按委托图吊销了根令牌与 2 枚子令牌，脚本返回 `revoked_credentials` 3 条并关单。三天后异常登录告警再次触发——用的是泄露**当天**签发的 access token（TTL 到次日凌晨），期间照常读取订单与买家地址；同时该子账号每周自动导出的"FBA 库存日报"仍挂在匿名可访问的对象存储桶里，链接被转发到外部群。**吊销动作确实做完了，遏制没有发生。**

**做法**：吊销完成后强制跑一遍残留核验——拉令牌台账比对 `minted_from` 与到期日、拉导出件清单比对 `produced_by` 与读路径是否需要凭证；签发者未登记的条目按最坏情况计入残留。三处（令牌 / 副本 / 未登记）全部清零并回填 `purged` 台账，才允许把事件从 OPEN 改为 CONTAINED。

**量化产出**：把"吊销完成 → 实际失效"之间的空窗从"等各自 TTL 自然到期（没有台账就无从得知还剩多久）"压到**当日核验清零**；上述案例里一次未核验的残留即可造成买家地址与儿童关联信息批量外泄，单起欧美个保事件的处置与通报成本按 **¥5~20 万** 估（与 [[Skill-KB-RBAC-Access-Control]] 同一口径，两卡合计时只算一次），另加平台侧账号风险（Listing 抑制、账号审核）。

## ③ 代码模板

```python
from collections import deque
from typing import Dict, List, Set


def contain_incident_and_revoke(
    compromised_roots: List[str],
    delegation_edges: Dict[str, List[str]],
    node_criticality: Dict[str, str],
) -> Dict[str, object]:
    """沿凭证委托有向图追踪完整爆炸半径，生成级联吊销清单与隔离等级."""
    revoked: Set[str] = set()
    queue = deque(compromised_roots)
    while queue:
        curr = queue.popleft()
        if curr in revoked:
            continue
        revoked.add(curr)
        for child in delegation_edges.get(curr, []):
            if child not in revoked:
                queue.append(child)

    pii_or_fund_touched = sorted(
        n for n in revoked if node_criticality.get(n) in ("PII_STORE", "PAYOUT_ADMIN")
    )
    containment_mode = "FULL_TRUST_DOMAIN_LOCKDOWN" if pii_or_fund_touched else "SELECTIVE_SUBTREE_QUARANTINE"
    return {
        "revoked_credentials": sorted(revoked),
        "blast_radius_size": len(revoked),
        "critical_exposures": pii_or_fund_touched,
        "containment_mode": containment_mode,
    }


def verify_post_revocation_residue(
    revoked: Set[str],
    issued_tokens: List[Dict[str, object]],
    shadow_copies: List[Dict[str, object]],
    as_of: str,
    purged: Set[str] = frozenset(),
) -> Dict[str, object]:
    """吊销清单只覆盖委托图上的节点：图外的会话令牌与影子副本必须逐条核验后才允许结案。

    三类残留（任一非空即 containment_status=NOT_CONTAINED_RESIDUE，事件保持 OPEN）：
      SESSION_TOKEN —— 令牌自带 TTL 且离线校验，吊销父凭证不会让它立刻失效；
      SHADOW_COPY   —— 副本落盘后读路径不再需要该凭证（匿名桶 / 邮件附件 / 已签名 URL）；
      PROVENANCE_*  —— 签发者或产出者未登记，按最坏情况计入，绝不因缺台账而跳过。
    shortcut: as_of 由调用方传入固定基准日（不读时钟），保证三 seed 复跑逐字节一致；
      日期按日粒度字符串比较，真实运行需换带时区的时间戳并接 IdP 令牌台账与对象存储清单。
    """
    residue: List[Dict[str, str]] = []
    cleared: List[str] = []
    out_of_scope: List[str] = []

    for tok in sorted(issued_tokens, key=lambda x: str(x["token_id"])):
        tid = str(tok["token_id"])
        parent = str(tok.get("minted_from", ""))
        if parent and parent not in revoked:
            out_of_scope.append(tid)          # 签发链不在本次爆炸半径内，不记账
            continue
        if tid in purged:
            cleared.append(tid)               # 已清除并回填台账
            continue
        if not parent:
            residue.append({"kind": "SESSION_TOKEN", "id": tid, "why": "PROVENANCE_UNKNOWN",
                            "ttl_or_path": str(tok.get("expires_at", "-"))})
            continue
        if tid in revoked:
            cleared.append(tid)               # 令牌本身就在级联吊销清单内（显式 denylist）
            continue
        if str(tok["expires_at"]) <= as_of:
            cleared.append(tid)               # 已自然过期（到期当日按已失效）
            continue
        residue.append({"kind": "SESSION_TOKEN", "id": tid,
                        "why": "OFFLINE_VALID_UNTIL_EXPIRY", "ttl_or_path": str(tok["expires_at"])})

    for copy in sorted(shadow_copies, key=lambda x: str(x["copy_id"])):
        cid = str(copy["copy_id"])
        producer = str(copy.get("produced_by", ""))
        if producer and producer not in revoked:
            out_of_scope.append(cid)
            continue
        if cid in purged:
            cleared.append(cid)
            continue
        if not producer:
            residue.append({"kind": "SHADOW_COPY", "id": cid, "why": "PROVENANCE_UNKNOWN",
                            "ttl_or_path": str(copy.get("access_path", "-"))})
            continue
        if bool(copy["read_requires_credential"]):
            cleared.append(cid)               # 读路径就是被吊销的凭证 → 吊销即自然失效
            continue
        residue.append({"kind": "SHADOW_COPY", "id": cid,
                        "why": "READABLE_WITHOUT_CREDENTIAL", "ttl_or_path": str(copy["access_path"])})

    return {
        "residue": residue,
        "residue_count": len(residue),
        "cleared_count": len(cleared),
        "out_of_scope": out_of_scope,
        "containment_status": "CONTAINED" if not residue else "NOT_CONTAINED_RESIDUE",
        "closure_allowed": not residue,
    }


if __name__ == "__main__":
    graph = {
        "TOKEN-AGENCY-AD": ["SUB-TIKTOK-READ", "SUB-META-UPLOAD"],
        "TOKEN-CORE-ERP": ["SUB-PAYOUT", "SUB-PII-EXPORT"],
    }
    crit = {"SUB-PAYOUT": "PAYOUT_ADMIN", "SUB-PII-EXPORT": "PII_STORE"}

    r_sel = contain_incident_and_revoke(["TOKEN-AGENCY-AD"], graph, crit)
    assert r_sel["containment_mode"] == "SELECTIVE_SUBTREE_QUARANTINE"
    assert r_sel["blast_radius_size"] == 3

    r_lock = contain_incident_and_revoke(["TOKEN-CORE-ERP"], graph, crit)
    assert r_lock["containment_mode"] == "FULL_TRUST_DOMAIN_LOCKDOWN"
    assert r_lock["critical_exposures"] == ["SUB-PAYOUT", "SUB-PII-EXPORT"]
    print(f"[✓] 安全事件隔离与凭证级联吊销测试通过: sel={r_sel['blast_radius_size']} lock={r_lock['critical_exposures']}")

    # ---- R38 补强（U-7 · AGT-050）fixture：吊销完成 ≠ 遏制完成 ----
    AS_OF = "2026-12-18"   # 基准日固定传入，③ 不读时钟，保证三 seed 逐字节一致
    radius = set(r_sel["revoked_credentials"])   # {TOKEN-AGENCY-AD, SUB-META-UPLOAD, SUB-TIKTOK-READ}
    tokens = [
        {"token_id": "SESS-AD-001", "minted_from": "TOKEN-AGENCY-AD", "expires_at": "2026-12-19"},
        {"token_id": "SESS-AD-002", "minted_from": "TOKEN-AGENCY-AD", "expires_at": "2026-12-17"},
        {"token_id": "SESS-AD-003", "minted_from": "SUB-TIKTOK-READ", "expires_at": "2027-01-05"},
        {"token_id": "SESS-OPS-900", "minted_from": "TOKEN-CORE-ERP", "expires_at": "2027-02-01"},
        {"token_id": "SESS-X-500", "minted_from": "", "expires_at": "2027-03-01"},
        {"token_id": "SESS-AD-004", "minted_from": "TOKEN-AGENCY-AD", "expires_at": AS_OF},
    ]
    copies = [
        {"copy_id": "EXPORT-AD-CSV", "produced_by": "SUB-META-UPLOAD",
         "read_requires_credential": False, "access_path": "SHARED_BUCKET_ANON"},
        {"copy_id": "SNAP-ADS-READ", "produced_by": "SUB-TIKTOK-READ",
         "read_requires_credential": True, "access_path": "TOKEN-SCOPED-API"},
        {"copy_id": "EMAIL-DIGEST-W47", "produced_by": "",
         "read_requires_credential": False, "access_path": "MAILBOX_ATTACHMENT"},
    ]
    # 六枚令牌分别钉住一条臂：未过期残留 / 已过期 / 到期当日边界 / 显式 denylist / 半径外 / 签发者未登记
    v_open = verify_post_revocation_residue(radius | {"SESS-AD-003"}, tokens, copies, AS_OF)
    assert [x["id"] for x in v_open["residue"]] == [
        "SESS-AD-001", "SESS-X-500", "EMAIL-DIGEST-W47", "EXPORT-AD-CSV"], v_open["residue"]
    assert [x["why"] for x in v_open["residue"]] == [
        "OFFLINE_VALID_UNTIL_EXPIRY", "PROVENANCE_UNKNOWN",
        "PROVENANCE_UNKNOWN", "READABLE_WITHOUT_CREDENTIAL"], v_open["residue"]
    assert v_open["containment_status"] == "NOT_CONTAINED_RESIDUE"
    assert v_open["closure_allowed"] is False
    # 自然过期 / 到期当日 / 显式 denylist / 凭证门控副本，四条清零臂各命中一次
    assert v_open["cleared_count"] == 4, v_open
    assert v_open["out_of_scope"] == ["SESS-OPS-900"], v_open["out_of_scope"]

    # 四处残留全部清除并回填台账后，才允许把事件从 OPEN 改为 CONTAINED
    purged_ids = {"SESS-AD-001", "SESS-X-500", "EMAIL-DIGEST-W47", "EXPORT-AD-CSV"}
    v_closed = verify_post_revocation_residue(radius | {"SESS-AD-003"}, tokens, copies, AS_OF, purged_ids)
    assert v_closed["residue_count"] == 0 and v_closed["containment_status"] == "CONTAINED"
    assert v_closed["closure_allowed"] is True and v_closed["cleared_count"] == 8, v_closed
    print(f"[✓] 撤权后残留核验测试通过: 未清除残留 {v_open['residue_count']} 条 → "
          f"{v_open['containment_status']}；回填 purged 后 {v_closed['containment_status']}")
```

### 最小 fixture（输入 → 期望输出，断言兜底）

基准日 `AS_OF = 2026-12-18`，半径 `revoked = {TOKEN-AGENCY-AD, SUB-META-UPLOAD, SUB-TIKTOK-READ}`（+ 显式列入的 `SESS-AD-003`）。③ 的 `__main__` 对**残留 id 序列、残留原因序列、清零计数、半径外计数**四者逐条断言完全相等（不是只判 `containment_status`）：

| # | 条目 | 关键字段 | 期望判定 | 钉住的臂 |
|---|------|----------|----------|----------|
| 1 | `SESS-AD-001` | 签发者 `TOKEN-AGENCY-AD` ∈ 半径，到期 2026-12-19 | **残留** `SESSION_TOKEN / OFFLINE_VALID_UNTIL_EXPIRY` | 吊销父令牌 ≠ 子令牌失效 |
| 2 | `SESS-AD-002` | 到期 2026-12-17 < 基准日 | 清零（自然过期） | 过期臂 |
| 3 | `SESS-AD-004` | 到期 **恰为**基准日 | 清零 | 边界：到期当日按已失效（`<=`），改成 `<` 即断言失败 |
| 4 | `SESS-AD-003` | 令牌 id 本身在级联吊销清单内 | 清零 | 显式 denylist 覆盖子令牌 |
| 5 | `SESS-OPS-900` | 签发者 `TOKEN-CORE-ERP` ∉ 半径 | `out_of_scope`，不记残留也不记清零 | 半径外不误伤（与选择性隔离同口径） |
| 6 | `SESS-X-500` | 签发者字段**空串** | **残留** `SESSION_TOKEN / PROVENANCE_UNKNOWN` | 缺台账 fail closed |
| 7 | `EXPORT-AD-CSV` | 产出 `SUB-META-UPLOAD` ∈ 半径，读路径 `SHARED_BUCKET_ANON` 不需凭证 | **残留** `SHADOW_COPY / READABLE_WITHOUT_CREDENTIAL` | 影子副本在委托图外，吊销碰不到 |
| 8 | `SNAP-ADS-READ` | 读路径 `TOKEN-SCOPED-API`，`read_requires_credential=True` | 清零 | 凭证门控的副本吊销即失效，不必重复清除 |
| 9 | `EMAIL-DIGEST-W47` | 产出者字段**空串** | **残留** `SHADOW_COPY / PROVENANCE_UNKNOWN` | 未知来源的导出件按最坏情况算 |

**两臂合起来的结论**：`revoked_credentials` 有 3 条、吊销脚本全绿，`closure_allowed` 仍是 `False`（残留 4 条）；把这 4 条回填 `purged` 后台再跑一遍，`residue_count=0` / `cleared_count=8` / `CONTAINED`，事件才允许关闭。

### R38 补强复跑记录（U-7 · 席位 `AGT-050`）

- **抽取方式**：用站点自己的抽取器（`card_structure.code3_block` → `build_playbook.extract_first_code_block(section_map["code"])`）取 ③ 的第一个围栏块，原样写入 `tmp/scratch/r38-u7/card-code-security-incident-credential-revoke-u7.py`，三跑命令 `python3 -I -W error -X hashseed=<1|7|42>`，Python 3.12.13（该 `-X` 键 CPython 3.12 不识别，这三跑实际跑在随机盐下，见下条）。
- **哈希口径如实写**：`-X hashseed=` 与 `-X hash_seed=` 都不是 CPython 3.12 的哈希开关，未知 `-X` 键只静默落进 `sys._xoptions`，字符串哈希仍每进程随机，钉不住盐；且 `-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录从 `sys.path` 摘掉），`-I` 下环境变量进不来。真定盐写法是 `PYTHONHASHSEED=<n> python3 -S -W error`（用 `-S` 替 `-I`，跳过 site 但保留 env）。③ 内 AST 无 `hash()` 调用；残留输出全部来自 `sorted()` 后的 list，`revoked`/`purged` 两个 set 只参与成员判定、不参与打印，故随机盐与定盐两组逐字节同值。
- **三跑与定盐对照**：随机盐三跑退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `5a1fa11fcb6ef5e46797a406e6d95624`（逐字节一致），`PYTHONHASHSEED=1/7/42 python3 -S -W error` 定盐三跑同为此 MD5，末行为 `[✓] 撤权后残留核验测试通过: 未清除残留 4 条 → NOT_CONTAINED_RESIDUE；回填 purged 后 CONTAINED`；即结论是**输出与哈希盐无关**，不是「三颗种子一致」。
- **分支咬住说明**：4 个变异体全部被现有断言杀掉——`expires_at <= as_of` 改成 `<` → 例 3 边界翻成残留，残留 id 序列断言失败；未登记签发者那条臂从"记残留"改成"直接 continue" → 例 6 漏判，残留序列变 3 条失败；`read_requires_credential` 判据取反 → 例 7/8 互换、残留序列失败；`purged` 回填不参与判定 → `v_closed` 的 `residue_count==0` 失败。原有两条 `contain_incident_and_revoke` 断言（sel=3 / FULL_TRUST_DOMAIN_LOCKDOWN）保留未改，且新残留核验直接消费它的返回值 `revoked_credentials`，不是平行另写一套半径。
- **未覆盖**：真实 IdP 令牌台账、对象存储清单与导出任务的字段落地未跑（本卡只有内存 fixture）；`revoked` 与 `purged` 的一致性由调用方保证——卡内不校验"吊销接口是否真的写成功"，只校验"吊销之后还剩什么"。

## ④ 技能关联

- **事前最小权限**：[Skill-Least-Privilege-Action-Authorization-Gate](Skill-Least-Privilege-Action-Authorization-Gate.md)
- **编排层检查点冻结**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](../10-MAS/Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)
- **撤权残留核验协同（R38 补强 · U-7）**：[[Skill-KB-RBAC-Access-Control]] —— 那张卡判"该不该看见"（权限判定、检索前过滤、缓存 key 绑 ACL 版本），本卡判"撤销之后是不是真的没有了"。两卡共用一套残留词表（`residue` / `containment_status` / `closure_allowed`）与同一条 fail-closed 口径：**令牌快照与副本来源未登记时按最坏情况计入残留**，KB 侧的三类残留（旧角色快照令牌、旧 ACL 版本缓存条目、已导出答案副本）在对方 ③ 里逐条实测。

## ⑤ 商业价值评估

- **将凭证泄露响应从小时级压缩至秒级确定性隔离**：彻底消灭遗漏派生子令牌导致的二次入侵。
- **最小化误伤正常业务**：精准按信任子树切分，保障无关站点继续平稳出单。
- **把"吊销完成"与"遏制完成"分成两个门禁**：事故是否允许关闭由残留计数决定，不再依赖值班同学是否记得还有 TTL 内的旧令牌和匿名可读的导出件——二次入侵基本都发生在这段空窗，单起欧美个保事件的处置与通报成本按 **¥5~20 万** 估。
