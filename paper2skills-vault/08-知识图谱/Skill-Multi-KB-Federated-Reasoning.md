---
title: Skill-Multi-KB-Federated-Reasoning
doc_type: knowledge
module: 08-知识图谱
topic: multi-kb-federated-reasoning
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Multi-KB-Federated-Reasoning

## ① 算法原理

原卡首句「核心机制：联邦知识库推理通过三步协同实现跨域决策」——三步具体是：跨库**对齐**、按策略**裁决**、在合并属性集上**推理**。

**数学直觉**（③ 全部实现）：
- 对齐分 s(a,b) = 0.50·Jaccard(归一标题) + 0.25·[品牌别名归一后相等] + 0.25·Jaccard(标题数字集)，s ≥ 0.52 才并；再加**硬否决**：段数或容量在两边都取得到却不相等，词面再像也不并。
- 裁决按属性分策略，而不是一律投票：`strict`（适用月龄、检测报告）取最严值并拦截；`union`（认证）取并集补漏；`vote`（材质、单价）按 Σ trust·conf 计票，信任差 < 0.12 不自动裁决而升级。
- 库内自相矛盾单独识别：同一库对同一属性给两个值（同一款被达人挂两次、报名价不同）一律升级，不允许靠票数压过去。
- 联邦净增量 = 单库视角全部「证据不足」、合并后才出得了结论的实体数。

**关键假设**：(1) 来源可信度可静态标定（示例 amz 0.90 / pim 0.95 / tts 0.68，须按历史纠错率回归）；(2) 同一库内一般不重复记同一 SKU（达人货盘是例外，③ 专门放了这条）；(3) 安全属性宁可误拦不可误放。

**非共识迁移**：跨库不一致不是要「消除」的脏数据，而是三种性质不同的东西——互斥（「0 个月以上」vs「6 个月以上」）、互补（A 库有材质、C 库有检测报告号）、库内自相矛盾（同款两个价）。③ 实测 8 款商品 39 个属性槽里 **7 处不一致（17.95%）**，按策略分流后只需 4 处人工、2 处按信任自动裁决、1 处并集直接补全。把这三类混成「一律取主库的值」，等于丢掉 C 库的检测报告号，也就丢掉 BPA free 宣称的可判定性。

## ② 母婴出海应用案例

**场景 1｜三库主数据对齐与 BPA free 宣称门控**

数据源：Amazon SP-API 商品档案（材质、月龄、认证、售价）、TikTok Shop 达人货盘表（只有手填月龄与报名价）、独立站 PIM + 第三方检测库（SGS 报告号、认证）。③ 在 8 款代表商品、23 条记录上实测：归一 + 属性否决后并成 **8 个实体**，对齐 FP=0、FN=0、**F1=1.0000**（不做单位归一，「240ml」与「240 毫升」就是两个 SKU）；39 个属性槽出现 **7 处不一致（17.95%）**，分流为 4 处人工、2 处自动裁决（均与金标一致）、1 处并集补全。

决策动作：宣称字段写入前必须过联邦裁决——**材质只在 amz 档案、检测报告号只在独立站库，任何单库都定不了**「这款能不能宣称 BPA free」。③ 实测 8 款里 **4 款（p0、p1、p4、p7）**的宣称判定只有合并后才出得来，其中 p7 因检测库记着「无报告」被**阻断宣称**（另有 p5 因检测库无记录停在「证据不足」）。按每库 1,200 SKU 外推：不一致 ≈ **1,050 条/月**，需人工 ≈ **600 条/月**（60 工时 ≈ 0.34 人），宣称阻断 ≈ **150 款/月**。

**场景 2｜达人货盘重复挂单与月龄错标**

数据源：TikTok Shop 货盘表、FBA 库存与退货报告。③ 故意放了最难的一种：同一款 160ml 奶瓶被达人挂两次、报名价 69 元与 65 元并存 → 判为**库内不一致**并升级，不允许按票数把主档改成 65 元（同库另两处价格冲突 p4、p5 则因信任差 0.63 / 0.22 ≥ 0.12 自动裁决，采纳 359 元与 129 元，均与金标一致）。月龄字段 8 款里有 **3 处**被货盘表或 PIM 改写（「0 个月以上」写成「6 个月以上」、三段写成 6 个月以上），`strict` 策略一律取更保守的月龄下限并拦截 —— 于是 3 处进核对队列，其中 2 处确为错标、1 处（p1）是保守误拦。

决策动作：货盘表与 PIM **不得覆盖**主档的安全属性，只能触发核对工单；核对队列按 ③ 实测吞吐（每条 6 分钟）排产，月 600 条 ≈ 0.34 人；价格类冲突仅在信任差 ≥ 0.12 时自动改主档。

## ③ 代码模板

```python
"""多库联邦推理：归一 + 属性否决做跨库对齐 -> 按属性策略裁决 -> 在合并属性集上做出单库给不出的决策。

三步对应联邦知识库推理的三个必要环节：先对齐（三个平台的同一 SKU 是三条不同记录），
再裁决（值打架时谁说了算：安全属性取严、认证类取并集、价格取信任加权），
最后推理（材质在 A 库、检测报告在 C 库，任何单库都定不了「能不能宣称 BPA free」）。

shortcut: TRUST 是人工设定的来源优先级，上线前应用历史纠错记录回归校准。
"""
import re

TOKEN = re.compile(r"[一-鿿]|\d+|[a-z]+")
MERGE_T = 0.52          # 对齐阈值
GAP = 0.12              # 价格类属性自动裁决所需的最小信任差
SKUS = 1200             # 每库在售 SKU 规模（示例只跑 8 款，按此线性外推）
REVIEW_MINUTES = 6      # 每条拦截的人工核对分钟数
HOURLY_COST = 38.0      # 元/小时，运营核对工时
MONTHLY_HOURS = 176.0   # 单人月可用工时

KB_ORDER = ("amz", "tts", "pim")
TRUST = {"amz": 0.90, "tts": 0.68, "pim": 0.95}   # Amazon 后台档案 / TikTok 达人货盘表 / 独立站+检测库
# 每库实际记哪些字段：达人货盘只有月龄与报名价，检测库只有报告与认证
FIELDS = {"amz": ("材质", "适用月龄", "认证", "单价"),
          "tts": ("适用月龄", "单价"),
          "pim": ("适用月龄", "认证", "单价", "检测报告")}
# 冲突处理策略：strict=取严值并拦截，union=取并集（互补缺失不算打架），vote=信任加权裁决
POLICY = {"适用月龄": "strict", "检测报告": "strict", "认证": "union", "材质": "vote", "单价": "vote"}
STRICT_ORDER = {"适用月龄": ["36 个月以上", "12 个月以上", "6 个月以上", "0 个月以上"],
                "检测报告": ["无", "有"]}
CN_NUM = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6"}
UNITS = (("毫升", "ml"), ("克", "g"))
BRAND_ALIAS = {"贝护": "beehug", "beehug": "beehug", "米兜": "midou", "midou": "midou"}
SAFE_MATERIAL = {"PPSU", "玻璃"}          # 有迁移检测报告支撑、可宣称 BPA free 的材质
NA_MATERIAL = {"罐装", "棉"}              # 与 BPA 宣称无关的品类

# 金标：pid -> (品名, 品牌, 属性真值)
PRODUCTS = {
    "p0": ("婴儿 PPSU 奶瓶 240ml 宽口 防胀气", "贝护", {"材质": "PPSU", "适用月龄": "0 个月以上", "认证": "CPC+FDA", "单价": 89.0, "检测报告": "有"}),
    "p1": ("婴儿 PPSU 奶瓶 160ml 宽口 防胀气", "贝护", {"材质": "PPSU", "适用月龄": "0 个月以上", "认证": "CPC", "单价": 69.0, "检测报告": "有"}),
    "p2": ("三段 幼儿配方奶粉 800g 12 个月以上", "米兜", {"材质": "罐装", "适用月龄": "12 个月以上", "认证": "CPC+FDA", "单价": 268.0, "检测报告": "有"}),
    "p3": ("四段 儿童配方奶粉 800g 36 个月以上", "米兜", {"材质": "罐装", "适用月龄": "36 个月以上", "认证": "FDA", "单价": 236.0, "检测报告": "有"}),
    "p4": ("电动 双边 吸奶器 静音 可充电", "贝护", {"材质": "PPSU", "适用月龄": "0 个月以上", "认证": "CPC+FDA", "单价": 359.0, "检测报告": "有"}),
    "p5": ("手动 单边 吸奶器 便携 静音", "贝护", {"材质": "PP", "适用月龄": "0 个月以上", "认证": "CPC", "单价": 129.0, "检测报告": "有"}),
    "p6": ("婴儿 睡篮 便携 可折叠", "米兜", {"材质": "棉", "适用月龄": "0 个月以上", "认证": "CPC+检测报告", "单价": 219.0, "检测报告": "有"}),
    "p7": ("PPSU 奶瓶 330ml 大容量 宽口", "贝护", {"材质": "PPSU", "适用月龄": "6 个月以上", "认证": "FDA", "单价": 118.0, "检测报告": "无"}),
}
# 各库的写法与偏差：(pid, 标题, 品牌写法, 属性偏差)
LOCALS = {
    "amz": [
        ("p0", "婴儿 PPSU 奶瓶 240ml 宽口 防胀气", "贝护", {}),
        ("p1", "婴儿 PPSU 奶瓶 160ml 宽口 防胀气", "贝护", {}),
        ("p2", "三段 幼儿配方奶粉 800g 12 个月以上", "米兜", {}),
        ("p3", "四段 儿童配方奶粉 800g 36 个月以上", "米兜", {}),
        ("p4", "电动 双边 吸奶器 静音 可充电", "贝护", {}),
        ("p5", "手动 单边 吸奶器 便携 静音", "贝护", {}),
        ("p6", "婴儿 睡篮 便携 可折叠", "米兜", {}),
        ("p7", "PPSU 奶瓶 330ml 大容量 宽口", "贝护", {}),
    ],
    "tts": [
        ("p0", "PPSU奶瓶240ml宽口防胀气 直播爆款", "BeeHug", {}),
        ("p1", "PPSU奶瓶160ml宽口防胀气 直播爆款", "BeeHug", {"适用月龄": "6 个月以上"}),
        ("p2", "米兜 三段 配方奶粉 800克 12月+", "米兜", {"适用月龄": "6 个月以上"}),
        ("p3", "米兜 四段 配方奶粉 800克 36月+", "米兜", {}),
        ("p4", "双边电动吸奶器 静音 充电款", "BeeHug", {}),
        ("p5", "手动单边吸奶器 便携", "BeeHug", {"单价": 139.0}),
        ("p6", "婴儿睡篮 可折叠 便携", "midou", {}),
        # 达人货盘里同一款被挂了两次、报名价不同：库内自相矛盾也必须被裁决环节接住
        ("p1", "贝护 宽口奶瓶 160 毫升 防胀奶", "贝护", {"单价": 65.0}),
    ],
    "pim": [
        ("p0", "宽口 PPSU 婴儿奶瓶 240 毫升", "beehug", {}),
        ("p1", "宽口 PPSU 婴儿奶瓶 160 毫升", "beehug", {}),
        ("p2", "幼儿配方 3 段 奶粉 800 克", "midou", {}),
        ("p3", "儿童配方 4 段 奶粉 800 克", "midou", {"适用月龄": "12 个月以上"}),
        ("p4", "电动吸奶器 双侧 静音", "beehug", {"单价": 349.0}),
        ("p6", "婴儿 睡篮 折叠 提篮", "midou", {}),
        ("p7", "大容量 PPSU 奶瓶 330 毫升", "beehug", {"认证": "无"}),
    ],
}

def norm(title):
    """归一：单位统一、中文段数转阿拉伯、去空格。不归一，240ml 与 240 毫升就是两个 SKU。"""
    t = title
    for a, b in UNITS:
        t = t.replace(a, b)
    for cn, ar in sorted(CN_NUM.items()):
        t = t.replace(cn + "段", ar + "段")
    return t.replace(" ", "")

def toks(title):
    return set(TOKEN.findall(norm(title)))

def field(title, pat):
    m = re.search(pat, norm(title))
    return m.group(1) if m else None

def brand_of(raw):
    b = raw.lower()
    for k, v in sorted(BRAND_ALIAS.items()):
        if k in b:
            return v
    return b

def records():
    """按各库实际字段展开记录；同库同款的第二条挂单用序号区分 rid。"""
    rows, seen = [], {}
    for kb in KB_ORDER:
        for pid, title, brand, patch in LOCALS[kb]:
            _name, _b, gold = PRODUCTS[pid]
            vals = dict(gold)
            vals.update(patch)
            attrs = {f: vals[f] for f in FIELDS[kb]}
            n = seen.get((kb, pid), 0) + 1
            seen[(kb, pid)] = n
            rows.append({"rid": "%s:%s#%d" % (kb, pid, n), "kb": kb, "pid": pid,
                         "title": title, "brand": brand_of(brand), "attrs": attrs, "gold": gold})
    return rows

def veto(a, b):
    """硬否决：段数或容量在两条记录里都取得到却不相等，就不可能是同一 SKU，词面再像也不并。"""
    for pat in (r"(\d+)段", r"(\d+(?:ml|g))"):
        va, vb = field(a["title"], pat), field(b["title"], pat)
        if va and vb and va != vb:
            return True
    return False

def pair_score(a, b):
    ta, tb = toks(a["title"]), toks(b["title"])
    jac = len(ta & tb) / max(1, len(ta | tb))
    na = {x for x in re.findall(r"\d+", norm(a["title"]))}
    nb = {x for x in re.findall(r"\d+", norm(b["title"]))}
    spec = len(na & nb) / max(1, len(na | nb))
    return 0.50 * jac + 0.25 * (1.0 if a["brand"] == b["brand"] else 0.0) + 0.25 * spec

def align(rows, threshold=MERGE_T):
    """贪心并查集，只并跨库记录（同库内的重复由挂单序号与裁决环节处理）。"""
    parent = {r["rid"]: r["rid"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tp = fp = fn = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a["kb"] == b["kb"]:
                continue
            same = a["pid"] == b["pid"]
            if veto(a, b) or pair_score(a, b) < threshold:
                fn += 1 if same else 0
                continue
            ra, rb = find(a["rid"]), find(b["rid"])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
            tp += 1 if same else 0
            fp += 0 if same else 1
    groups = {}
    for r in rows:
        groups.setdefault(find(r["rid"]), []).append(r)
    return groups, tp, fp, fn

def kb_views(group):
    """把每条记录按 (kb, attr) 摊成局部结论；同库同属性给出两个值即为库内自相矛盾。"""
    views = {}
    for r in sorted(group, key=lambda x: x["rid"]):
        for attr, val in sorted(r["attrs"].items()):
            views.setdefault(attr, {}).setdefault(r["kb"], set()).add(val)
    return views

def adjudicate(attr, by_kb):
    """一致 -> 采纳；互补缺失 -> 并集；打架 -> 按策略：安全取严并拦截，价格按信任加权。

    返回 (属性, 判定, 采纳值, 是否需人工, 是否值冲突)；库内自相矛盾一律升级。
    """
    per = {}
    for kb, vals in sorted(by_kb.items()):
        if len(vals) > 1:
            return attr, "库内不一致", sorted(vals)[0], True, True
        per[kb] = sorted(vals)[0]
    distinct = sorted(set(per.values()))
    if len(distinct) == 1:
        return attr, "一致", distinct[0], False, False
    if POLICY[attr] == "union":
        parts = sorted({p for v in per.values() for p in str(v).split("+") if p != "无"})
        return attr, "并集合并", "+".join(parts) if parts else "无", False, True
    if POLICY[attr] == "strict":
        order = STRICT_ORDER[attr]
        return attr, "冲突拦截", min(distinct, key=lambda v: order.index(v)), True, True
    tally = {}
    for kb, val in sorted(per.items()):
        tally[val] = round(tally.get(val, 0.0) + TRUST[kb], 6)
    ranked = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    if ranked[0][1] - ranked[1][1] >= GAP:
        return attr, "自动裁决", ranked[0][0], False, True
    return attr, "冲突升级", ranked[0][0], True, True

def derive(material, report):
    """跨库推理：能否宣称 BPA free —— 材质在 amz 档案，检测报告在独立站检测库。"""
    if material is None:
        return "证据不足"
    if material in NA_MATERIAL:
        return "宣称不适用"
    if report is None:
        return "证据不足"
    if report == "无" or material not in SAFE_MATERIAL:
        return "阻断宣称"
    return "允许宣称"

def main():
    rows = records()
    groups, tp, fp, fn = align(rows)
    attrs = ("材质", "适用月龄", "认证", "单价", "检测报告")
    per = {a: [0, 0, 0] for a in attrs}
    slots = conflicts = escalated = auto = auto_ok = unioned = 0
    strict_released = 0
    verdicts, cross_decisions, blocked, na = {}, [], [], []
    for root in sorted(groups):
        grp = sorted(groups[root], key=lambda r: r["rid"])
        pid = grp[0]["pid"]
        views = kb_views(grp)
        resolved = {}
        for attr in attrs:
            if attr not in views:
                continue
            slots += 1
            _a, verdict, value, esc, is_conflict = adjudicate(attr, views[attr])
            conflicts += 1 if is_conflict else 0
            escalated += 1 if esc else 0
            unioned += 1 if verdict == "并集合并" else 0
            auto += 1 if verdict == "自动裁决" else 0
            auto_ok += 1 if verdict == "自动裁决" and value == PRODUCTS[pid][2][attr] else 0
            if POLICY[attr] == "strict" and esc is False and value != PRODUCTS[pid][2][attr]:
                strict_released += 1
            per[attr][0] += 1
            per[attr][1] += 1 if is_conflict else 0
            per[attr][2] += 1 if esc else 0
            resolved[attr] = value
        local = [derive(r["attrs"].get("材质"), r["attrs"].get("检测报告")) for r in grp]
        merged = derive(resolved.get("材质"), resolved.get("检测报告"))
        verdicts[pid] = merged
        if merged != "证据不足" and all(v == "证据不足" for v in local):
            cross_decisions.append(pid)
        if merged == "阻断宣称":
            blocked.append(pid)
        if merged == "宣称不适用":
            na.append(pid)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    per_sku = conflicts / len(groups)
    esc_sku = escalated / len(groups)
    review_hours = SKUS * esc_sku * REVIEW_MINUTES / 60.0
    month_cost = review_hours * HOURLY_COST

    print("样本：%d 库共 %d 条记录，金标商品 %d 个，合并出 %d 个实体"
          % (len(KB_ORDER), len(rows), len(PRODUCTS), len(groups)))
    print("实体对齐：接受对 %d（TP=%d FP=%d），漏并对 %d -> 精确率=%.4f 召回率=%.4f F1=%.4f"
          % (tp + fp, tp, fp, fn, prec, rec, f1))
    print("属性裁决：槽位 %d，冲突 %d 处（冲突率=%.4f），自动裁决 %d（与金标一致 %d），拦截/升级 %d，并集合并 %d"
          % (slots, conflicts, conflicts / slots, auto, auto_ok, escalated, unioned))
    for attr in attrs:
        tot, cf, es = per[attr]
        print("  %-6s(%s) 槽=%d 冲突=%d 人工=%d" % (attr, POLICY[attr], tot, cf, es))
    dist = {v: sum(1 for x in verdicts.values() if x == v) for v in sorted(set(verdicts.values()))}
    print("跨库推理：8 个实体的 BPA free 宣称判定分布 %s" % dist)
    print("  单库证据不足、合并后才可判定：%d 个（%s）" % (len(cross_decisions), "、".join(sorted(cross_decisions))))
    print("  因缺检测报告或材质不合规被阻断宣称：%d 个（%s）；宣称不适用品类 %d 个"
          % (len(blocked), "、".join(sorted(blocked)), len(na)))
    print("安全属性错值自动放行：%d 处；价格类自动裁决正确率：%.4f"
          % (strict_released, auto_ok / max(1, auto)))
    print("外推：每库 %d SKU -> 冲突 %.2f 条/SKU ≈ %.0f 条，需人工 %.2f 条/SKU ≈ %.0f 条/月，工时 %.0f 小时，月成本 %.0f 元，年成本 %.1f 万元"
          % (SKUS, per_sku, SKUS * per_sku, esc_sku, SKUS * esc_sku, review_hours,
             month_cost, month_cost * 12 / 1e4))
    print("折算人力：%.0f 小时/月 ≈ %.2f 人（单人月 %.0f 工时）"
          % (review_hours, review_hours / MONTHLY_HOURS, MONTHLY_HOURS))

    assert len(rows) == 23, "三库记录应为 23 条（含达人货盘 1 条重复挂单）"
    assert len(groups) == len(PRODUCTS), "实体数应等于金标商品数，既不过并也不漏并"
    assert fp == 0 and fn == 0, "对齐应做到 FP=FN=0，实测 FP=%d FN=%d" % (fp, fn)
    assert abs(f1 - 1.0) < 1e-9, "F1 应为 1.0"
    assert slots == 39, "属性槽位应为 39，实测 %d" % slots
    assert conflicts == 7 and unioned == 1, "示例应为 7 处值冲突（含 1 处互补并集），实测 %d/%d" % (conflicts, unioned)
    assert escalated == 4 and auto == 2 and auto_ok == 2, "应为 4 处需人工、2 处自动裁决且全部与金标一致"
    assert strict_released == 0, "安全属性错值不得自动放行"
    assert len(cross_decisions) == 4 and blocked == ["p7"], "联邦决策增量应为 4 个、阻断 1 个（%s）" % cross_decisions
    assert SKUS * esc_sku > 100 and review_hours > 1, "外推人工量应有实际规模"
    print("[✓] Skill-Multi-KB-Federated-Reasoning 测试通过")

if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 前置技能：[[Skill-Entity-Resolution-KG-Dedup]] — 跨库联邦前必须先做实体对齐与去重
- 可组合：[[Skill-Knowledge-Conflict-Detection-LLM]] — 多库结论冲突需先检测再裁决

## ⑤ 商业价值评估

- **ROI 预估**：年化 **1.5–5.5 万元**（中性约 2.9 万元）。成本侧：③ 外推需人工 600 条/月 × 6 分钟 = 60 工时/月 ≈ ¥2,280/月 → **¥2.7 万/年**（0.34 人），抵扣现状「重点款人工抽查」约 50 工时/月（¥2.3 万/年）→ 净增成本仅 ¥0.4 万/年，而核对覆盖从 200 款/月扩到 1,200 款/月。收益侧只认宣称门控这一项可核对的钱：阻断 0.125 款/SKU → 150 款/月，按 30% 会真实上架、上架后 5% 被平台判违规 → **27 款/年** × 单次损失 ¥1,240（listing 抑制 7 天 × 日均毛利 ¥120 + 整改 4 工时）≈ **¥3.3 万/年**。合计净 ≈ 2.9 万；区间由上架率 20%/40% 与判违规率 2%/10% 组合决定（1.5–5.5 万）。
- **实施难度**：⭐⭐⭐⭐☆。算法不是瓶颈（③ 零依赖、23 条记录即可跑通），瓶颈在数据口径：三库字段归一映射（单位、中文段数、品牌别名）、检测报告号落到 SKU 粒度、达人货盘识别重复挂单，还要与运营约定「安全属性不得由货盘表覆盖」这条规则。预计 4–6 周，含一次全量对齐结果的人工抽检。
- **优先级**：中高。省下的钱有限，但它是这三张卡里唯一处理**跨库缺失**的：月龄与宣称字段错一个值就是合规事件，而单库视角永远看不见「另一个库其实知道答案」。③ 的 4 个必须合并才能定论、1 个被阻断的宣称，就是这类决策的样本量。
