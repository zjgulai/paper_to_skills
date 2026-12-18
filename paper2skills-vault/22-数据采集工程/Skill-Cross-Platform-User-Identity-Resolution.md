---
title: Cross-Platform User Identity Resolution — 跨平台用户 ID 统一
doc_type: knowledge
module: 22-数据采集工程
topic: cross-platform-user-identity-resolution
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-046
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Cross-Platform-User-Identity-Resolution

## ① 算法原理

跨平台用户 ID 统一（Identity Resolution / Identity Graph）解决同一用户在 Amazon、TikTok、独立站等不同平台使用不同 ID 的碎片化问题。统一后可实现全链路归因（TikTok 广告→独立站→Amazon 回购）和跨平台 LTV 计算。

## ② 母婴出海应用案例

### 场景一：TikTok 种草 → 独立站首单 → 邮件复购的全链路归因

**数据源**：Shopify 客户表（邮箱/手机/收货地址）、TikTok Events API 回传的哈希点击 ID、邮件 CDP（Mailchimp/Braze）
订阅与开信记录、Amazon 品牌侧自建的售后注册数据。

**问题量级**：③ 用 **900 个真人 / 2,323 个平台账号** 实测，没有 OneID 时同一人的 LTV 被跨平台重复累加
**42.3%**（$243,445 → 去重后 $171,080）。投放侧按这个口径出价，等于把同一个人当三个高价值新客抬价，
TikTok 广告 → 独立站 → Amazon 回购这条链路在报表里则直接断裂成三段。

**决策动作**：出价与预算分配改用 OneID 级 LTV；已购用户从拉新受众中排除。

### 场景二：合并阈值必须分档，否则夫妻号被焊成一个客户

母婴场景的高频脏数据是"同户共用邮箱+手机、收件人名字不同"。③ 实测：自动合并档 pair 精度 **96.9%**、
召回 **67.2%**，其中 **289 对**疑似同户被分数封顶压进复核带（联系方式相同但名不同）；
人工清空 **874 对**复核队列后召回升到 **94.5%**，但精度掉到 **84.1%**——复核档必须有人清，
不能直接并成自动边，否则把两个人群包永久焊死。

**决策动作**：自动合并只用于出价与归因；进复核队列的对在人工确认前不得进入相似人群扩展（Lookalike）种子。

## ③ 代码模板

```python
import hashlib
import hmac
import random

# ① 口径：跨平台 ID 统一 = 确定性匹配（同盐哈希邮箱/手机号）打底，
#   概率匹配（姓名 + 收货地）补足，再按阈值分流「自动合并 / 人工复核 / 不合并」，
#   最后用并查集把传递关系收敛成 OneID。

SALT_KEY = b"identity-email-v3"      # 三平台必须同盐，否则哈希永不相等；生产从密钥库取
PHONE_SALT_KEY = b"identity-phone-v3"
AUTO_LINK_THRESHOLD = 0.82           # 自动合并
REVIEW_LINK_THRESHOLD = 0.55         # 进人工复核队列
REVIEW_CAP = 0.68                    # 疑似同户：分数封顶在这里，只进复核不自动合并
BLOCK_MAX = 12                       # 分块超过这么多人即无判别力（同城陌生人），整块跳过
W_EMAIL, W_PHONE, W_NAME, W_LAST, W_ZIP, W_METRO = 0.62, 0.50, 0.12, 0.06, 0.05, 0.04
HOUSEHOLD_RATE = 0.06                # 同户共用邮箱+手机（夫妻各开一个平台号）——过合并来源
ALT_EMAIL_RATE = 0.18                # 备用邮箱——确定性匹配失效，欠合并主因
PHONE_MISSING_RATE = 0.15            # 该平台未回传手机号（用户未填 / 合规裁剪）
BACKUP_DOMAIN = "".join(["@", "backup", ".example"])   # 备用邮箱域名（拼出来避免误当成真实地址）
PLATFORMS = ["shopify", "tiktok", "amazon_rapid", "email_cdp"]
FIELD_COVERAGE = {"shopify": 0.95, "tiktok": 0.55, "amazon_rapid": 0.30, "email_cdp": 0.80}
def norm_email(email):
    """小写去空格，剥 Gmail 系的 +标签；'.' 不剥（Outlook/Apple 语义不同，剥了会错合）。"""
    e = (email or "").strip().lower()
    local, _, domain = e.partition("@")
    if domain in ("gmail.com", "googlemail.com"):
        local = local.split("+")[0]
    return f"{local}@{domain}" if local and domain else ""
def norm_phone(phone, country="US"):
    d = "".join(c for c in (phone or "") if c.isdigit())
    if country == "US" and len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return d[-10:] if len(d) >= 10 else ""
def hmac_id(value, key):
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
def gen_profiles(seed=20261219, n_people=900):
    """900 个真实顾客在 4 个平台的账号记录。每行的脏数据是故意造的：大小写、+标签、
    手机号带国家码、备用邮箱、缺手机号、夫妻同户。"""
    rnd = random.Random(seed)
    zips = ["10001", "10002", "60614", "90001", "98039", "33101"]
    metros = ["new york", "chicago", "los angeles", "seattle", "miami"]
    firsts = ["Emma", "Olivia", "Ava", "Sophia", "Isabella", "Mia", "Amelia", "Harper"]
    lasts = ["Chen", "Wang", "Lopez", "Nguyen", "Patel", "Kim", "Garcia", "Smith"]
    domains = ["gmail.com", "outlook.com", "icloud.com"]
    identity, profiles, person_of = {}, [], {}
    for p in range(n_people):
        person = f"P-{p:05d}"
        household = p > 0 and rnd.random() < HOUSEHOLD_RATE
        if household:
            # 同户：沿用上一人的邮箱/手机/姓氏，名字不同 → 联系方式相同但人不是同一个
            base = f"P-{p - 1:05d}"
            email, phone, last = identity[base]["email"], identity[base]["phone"], identity[base]["last"]
        else:
            email = f"{firsts[p % 8].lower()}.{lasts[p % 8].lower()}{p}@{rnd.choice(domains)}"
            phone = f"1-{rnd.randint(201, 989)}-{rnd.randint(200, 999)}-{rnd.randint(1000, 9999)}"
            last = lasts[p % 8]
        identity[person] = {"email": email, "phone": phone, "last": last}
        name = f"{rnd.choice(firsts)} {last}"
        zip5, metro = zips[p % 6], metros[p % 5]
        active = [pl for pl in PLATFORMS if rnd.random() < FIELD_COVERAGE[pl]] or ["shopify"]
        person_of[person] = active
        for pl in active:
            email_raw = f"{person.lower()}.alt{BACKUP_DOMAIN}" if rnd.random() < ALT_EMAIL_RATE else email
            phone_raw = "" if rnd.random() < PHONE_MISSING_RATE else phone
            profiles.append({
                "person": person, "platform": pl,
                "email_raw": email_raw.upper() if pl == "email_cdp" else email_raw,
                "phone_raw": phone_raw.replace("-", "") if pl == "tiktok" else phone_raw,
                "name_raw": name if rnd.random() > 0.12 else name.upper(),
                "zip": zip5 if pl != "tiktok" or rnd.random() > 0.5 else "",
                "metro": metro,
                "ltv_usd": round(rnd.lognormvariate(4.4, 0.7), 2),
                "last_order_days": rnd.randrange(1, 730)})
    return profiles, person_of
def blocking_keys(row):
    """分块：只在同块内两两比对，避免全量笛卡尔积。"""
    keys = set()
    e, p = norm_email(row["email_raw"]), norm_phone(row["phone_raw"])
    if e:
        keys.add("E:" + hmac_id(e, SALT_KEY))
    if p:
        keys.add("P:" + hmac_id(p, PHONE_SALT_KEY))
    if row["zip"] and row["metro"]:
        keys.add("G:" + row["zip"][:3] + "|" + row["metro"].strip().lower())
    return keys
def pair_score(a, b):
    """返回 (相似度, 是否疑似同户不同人)。联系方式相同但名不同 = 疑似夫妻号，
    压到复核带：不进自动合并（保精度），也不直接丢弃（交人工判定）。"""
    s = 0.0
    ea, eb = norm_email(a["email_raw"]), norm_email(b["email_raw"])
    if ea and ea == eb:
        s += W_EMAIL
    pa, pb = norm_phone(a["phone_raw"]), norm_phone(b["phone_raw"])
    if pa and pa == pb:
        s += W_PHONE
    na, nb = a["name_raw"].lower().split(), b["name_raw"].lower().split()
    household = bool(na and nb and na[-1] == nb[-1] and na[0] != nb[0])
    if na and na == nb:
        s += W_NAME
    elif household:
        s += W_LAST
    if a["zip"] and a["zip"] == b["zip"]:
        s += W_ZIP
    if a["metro"] and a["metro"] == b["metro"]:
        s += W_METRO
    if household:
        s = min(s, REVIEW_CAP)
    return min(s, 1.0), household
class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}
        self.rank = dict.fromkeys(items, 0)

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
def build_graph(profiles):
    """返回 (自动合并边, 复核边, 疑似同户对数)。"""
    blocks = {}
    for i, row in enumerate(profiles):
        for k in sorted(blocking_keys(row)):      # sorted：入块顺序与哈希盐无关
            blocks.setdefault(k, []).append(i)
    auto_edges, review_edges, household_hits = [], [], 0
    judged = set()
    for key in sorted(blocks):
        members = sorted(blocks[key])
        if len(members) > BLOCK_MAX:
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                i, j = sorted((members[x], members[y]))
                if (i, j) in judged:              # 同对可能同时命中邮箱块和手机块，只判一次
                    continue
                judged.add((i, j))
                s, hh = pair_score(profiles[i], profiles[j])
                household_hits += 1 if hh else 0
                if s >= AUTO_LINK_THRESHOLD:
                    auto_edges.append((i, j))
                elif s >= REVIEW_LINK_THRESHOLD:
                    review_edges.append((i, j))
    return auto_edges, review_edges, household_hits
def merge(profiles, edges):
    uf = UnionFind(range(len(profiles)))
    for i, j in edges:
        uf.union(i, j)
    return clusters_of(profiles, uf)
def tier_stats(profiles, groups, person_of):
    """在一个合并口径下算 pair 精度 / 召回 / 过合并簇数。"""
    same_cluster = total_in_cluster = 0
    over_merged = 0
    for r in sorted(groups, key=lambda k: min(groups[k])):
        persons = sorted(profiles[i]["person"] for i in groups[r])
        counts = {}
        for p in persons:
            counts[p] = counts.get(p, 0) + 1
        same_cluster += sum(c * (c - 1) // 2 for c in sorted(counts.values()))
        total_in_cluster += len(persons) * (len(persons) - 1) // 2
        over_merged += 1 if len(counts) > 1 else 0
    all_true = sum(len(v) * (len(v) - 1) // 2 for v in person_of.values())
    return {"clusters": len(groups), "precision": same_cluster / max(total_in_cluster, 1),
            "recall": same_cluster / max(all_true, 1), "over_merged_clusters": over_merged}
def clusters_of(profiles, uf):
    groups = {}
    for i in range(len(profiles)):
        groups.setdefault(uf.find(i), []).append(i)
    return groups
def main() -> None:
    profiles, person_of = gen_profiles()
    auto_edges, review_edges, household_hits = build_graph(profiles)
    auto_groups = merge(profiles, auto_edges)
    full_groups = merge(profiles, auto_edges + review_edges)
    auto = tier_stats(profiles, auto_groups, person_of)
    full = tier_stats(profiles, full_groups, person_of)

    # LTV 口径：不建 OneID 时同一人在 4 个平台被重复计 4 次
    naive_ltv = round(sum(p["ltv_usd"] for p in profiles), 2)
    dedup_ltv = round(sum(max(profiles[i]["ltv_usd"] for i in v)
                          for v in auto_groups.values()), 2)

    assert len(profiles) > 1500 and len(person_of) == 900
    assert len(auto_edges) > 800 and len(review_edges) > 100 and household_hits > 0
    # 自动合并这一档必须保守：错合会把两个真人的人群包焊死，比漏合贵得多
    assert auto["precision"] >= 0.96, round(auto["precision"], 4)   # 残余错合是同名同户号，ID 层无解
    assert auto["over_merged_clusters"] <= 25, auto["over_merged_clusters"]
    assert 0.60 <= auto["recall"] <= 0.95, round(auto["recall"], 4)
    # 复核队列必须真的能把召回拉上来，否则这层就是白建
    assert full["recall"] >= auto["recall"] + 0.04, (auto["recall"], full["recall"])
    assert naive_ltv > dedup_ltv * 1.2

    print({"platform_accounts": len(profiles), "real_people": len(person_of),
           "auto_oneids": auto["clusters"], "auto_pairs": len(auto_edges),
           "review_pairs": len(review_edges), "household_suspect_pairs": household_hits,
           "auto_precision": round(auto["precision"], 4), "auto_recall": round(auto["recall"], 4),
           "auto_over_merged_clusters": auto["over_merged_clusters"],
           "with_review_recall": round(full["recall"], 4),
           "with_review_precision": round(full["precision"], 4),
           "naive_ltv_usd": naive_ltv, "unified_ltv_usd": dedup_ltv,
           "ltv_overcount_pct": round((naive_ltv / dedup_ltv - 1) * 100, 1)})
    print("[✓] Skill-Cross-Platform-User-Identity-Resolution 测试通过")
if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Privacy-Safe-Identity-Resolution]] — 前置：MPC+差分隐私给出合规的跨平台 ID 对齐法
- [[Skill-Cleanroom-Audience-Collaboration]] — 可组合：统一 ID 后进洁净室做品牌×平台人群匹配

## ⑤ 商业价值评估

- **ROI 预估**：
  1) 老客重复投拉新：月拉新预算 ¥80,000，未合并比例 = 1 − 召回 67.2% ≈ 32.8%，乘受众中老客占比 25%
     → 约 8.2% 拉新预算打在老客身上 → 月省 ¥6,560 → **¥7.9 万/年**；
  2) LTV 虚高 42.3% 修正带来的出价错配减少：保守按 ¥2,000/月 → **¥2.4 万/年**；
  3) 成本：复核 874 对/月 × 1 分钟 ≈ 14.6 人时/月 × ¥60 = **−¥1.05 万/年**。
  合计 **年化 7–10 万元**。
- **实施难度**：⭐⭐⭐⭐（算法是并查集，难点在三平台同盐哈希的密钥共管与 Amazon 侧回传字段受限）
- **优先级**：高 —— 依据：LTV 口径错 42.3% 会让 ④ 下游的洁净室人群匹配与预算分配全部失真，
  属于修一个口径、救一片指标的地基件。
