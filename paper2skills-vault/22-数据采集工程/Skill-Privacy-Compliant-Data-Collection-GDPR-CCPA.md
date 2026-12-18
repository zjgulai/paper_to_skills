---
title: Privacy-Compliant Data Collection GDPR/CCPA — 隐私合规数据采集架构
doc_type: knowledge
module: 22-数据采集工程
topic: privacy-compliant-data-collection-gdpr-ccpa
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Privacy-Compliant-Data-Collection-GDPR-CCPA

## ① 算法原理

隐私合规数据采集架构（PrivacyCompliant Data Collection）将 GDPR（欧盟通用数据保护条例）和 CCPA（加州消费者隐私法）的合规要求嵌入数据采集管道的设计层，而非事后打补丁。核心原则：Privacy by Design（隐私内建）。

## ② 母婴出海应用案例

### 场景一：欧盟/英国用户的营销画像，在写入前就被闸门拦下

**数据源**：Shopify 客户与订单、TikTok Pixel 事件、客服工单系统、GA4。③ 在 **1,200 名顾客 × 4 个用途**
上跑四道闸门：**628 条记录被拦下（13.1%）**，全部落在"该地区需要同意而用户未同意"的组合上；
订单履约（合同履行基础）与聚合定价实验（不含个人数据）100% 可写，业务不受阻。

**硬校验**：除履约外，任何落库记录里出现明文 email/phone/name/ip/address 的数量 = **0**
（③ 断言 `plaintext_identifiers_outside_fulfillment == 0`，非履约用途一律换 HMAC 假名令牌）。

**决策动作**：TikTok/Meta 受众同步只允许读 `advertising_profile` 通过闸门的 OneID，未同意用户在受众源头就不存在。

### 场景二：DSAR 必须跨系统级联，且要承认法定留存例外

③ 对 40 单删除请求生成级联清单：**74 条直接删、46 条按保留期到点清、40 条不能删**——
订单数据受税法/海关 7 年留存约束，必须单独列出并向用户说明理由。漏掉这一步就是"照用户要求删了订单、
报了税务差错"。同时到期应清的记录有 **1,634 条**（营销画像保留 180 天、客服分析 365 天）。

**必须一起看的业务代价**：EEA/UK 用户的营销同意率只有 **48.3%**（249/516），意味着再营销人群直接砍掉一半。
这个缺口技术绕不过去，只能靠同意横幅与价值交换把 opt-in 抬上去——它是本卡的成本项，不是收益项。

## ③ 代码模板

```python
import hashlib
import hmac
import random
from datetime import date, timedelta

# ① 口径：Privacy by Design 四道闸门，全部在写入前执行——
#   ① 合法性基础闸门（用途 × 地区 × 同意状态）；② 数据最小化闸门（字段白名单）；
#   ③ 假名化（直接标识符换 HMAC 令牌，映射表单独隔离）；④ 保留期与 DSAR 级联删除。

TODAY = date(2026, 12, 19)
HASH_KEY = b"pseudonym-salt-from-kms"       # 生产从密钥库取
MAIL_PREFIX, MAIL_HOST = "shopper", "mail.example"       # 生产从密钥库取；换密钥即让旧令牌不可关联
IDENTIFIER_FIELDS = ("email", "phone", "name", "ip", "address")
# 用途 → (允许的字段, 需要同意才可用的地区, 保留天数, 法定留存例外)
PURPOSES = {
    "order_fulfilment": {
        "fields": ("order_id", "sku", "amount", "address", "email", "region"),
        "consent_required_regions": (),                 # 合同履行：下单即有基础
        "retention_days": 7 * 365,                       # 税法/海关留档，DSAR 不能删这部分
        "legal_hold": True,
    },
    "advertising_profile": {
        "fields": ("user_token", "event_type", "item_id", "region", "device"),
        "consent_required_regions": ("EEA", "UK"),       # GDPR/ePrivacy：营销画像必须 opt-in
        "retention_days": 180,
        "legal_hold": False,
    },
    "cs_analytics": {
        "fields": ("ticket_id", "topic", "sentiment", "region", "user_token"),
        "consent_required_regions": ("EEA", "UK", "CALIFORNIA"),
        "retention_days": 365,
        "legal_hold": False,
    },
    "price_experiment": {
        "fields": ("sku", "bucket", "impressions", "region"),
        "consent_required_regions": (),                  # 聚合后不含个人数据
        "retention_days": 90,
        "legal_hold": False,
    },
}
def pseudonymize(value):
    return hmac.new(HASH_KEY, value.strip().lower().encode("utf-8"), hashlib.sha256).hexdigest()[:20]
def gen_users(seed=20261219, n=1200):
    """跨境顾客：地区决定适用法，同意状态决定可用用途。"""
    rnd = random.Random(seed)
    regions = ["EEA", "EEA", "UK", "US-WA", "CALIFORNIA", "CALIFORNIA", "OTHER"]
    users = []
    for i in range(n):
        region = regions[i % len(regions)]
        opted_in = rnd.random() < (0.52 if region in ("EEA", "UK") else 0.74)
        collected_on = date(2026, 1, 1) + timedelta(days=rnd.randrange(0, 320))
        users.append({
            "uid": f"U-{i:05d}", "region": region,
            "email": "{}{}@{}".format(MAIL_PREFIX, i, MAIL_HOST),
            "phone": f"+1555{rnd.randrange(1000000, 9999999)}",
            "name": f"Buyer {i}", "ip": f"203.0.113.{i % 250}",
            "address": f"{100 + i} Main St",
            "order_id": f"SO{90000 + i}", "sku": f"SKU-{i % 8:02d}",
            "amount": round(rnd.uniform(12, 160), 2),
            "ticket_id": f"T-{i:05d}", "item_id": f"ITEM-{i % 40:03d}",
            "bucket": i % 3, "impressions": rnd.randrange(1, 40),
            "event_type": rnd.choice(["view", "add_to_cart", "purchase"]),
            "topic": rnd.choice(["size", "allergy", "return", "shipping"]),
            "sentiment": round(rnd.uniform(-1, 1), 2),
            "device": rnd.choice(["ios", "android", "web"]),
            "consent": {"advertising_profile": opted_in,
                        "cs_analytics": rnd.random() < 0.61},
            "collected_on": collected_on,
        })
    return users
def gate(user, purpose):
    """返回 (允许落库的字段, 拒绝原因列表)。缺数不兜底：判不了就整条不落。"""
    pol = PURPOSES[purpose]
    reasons = []
    if user["region"] in pol["consent_required_regions"] and not user["consent"].get(purpose, False):
        reasons.append("no_lawful_basis")
    allowed = {}
    for f in pol["fields"]:
        if f == "user_token":                            # 派生字段：由邮箱哈希而来，不算采集
            allowed[f] = pseudonymize(user["email"])
        elif f in IDENTIFIER_FIELDS:
            if purpose == "order_fulfilment":            # 履约必须拿到明文联系方式
                allowed[f] = user[f]
            else:
                allowed[f] = pseudonymize(user[f])       # 其余用途一律假名化
        elif f in user:
            allowed[f] = user[f]
        else:
            reasons.append(f"missing:{f}")
    return allowed, reasons
def retention_expired(user, purpose):
    pol = PURPOSES[purpose]
    if pol["legal_hold"]:
        return False
    age = (TODAY - user["collected_on"]).days
    return age > pol["retention_days"]
def dsar_plan(users, requesters):
    """DSAR 级联：逐个系统清点要删的记录，法定留存的部分单独列出并附解释义务。"""
    plan = []
    for u in requesters:
        rows = []
        for purpose in sorted(PURPOSES):
            allowed, reasons = gate(u, purpose)
            if reasons and not allowed:
                continue
            if retention_expired(u, purpose):
                rows.append((purpose, "purge_by_retention"))
            elif PURPOSES[purpose]["legal_hold"]:
                rows.append((purpose, "retain_legal_hold"))
            else:
                rows.append((purpose, "delete"))
        plan.append((u["uid"], rows))
    return plan
def main() -> None:
    users = gen_users()
    written = blocked = 0
    plaintext_leaks = 0
    per_purpose = {}
    for u in users:
        for purpose in sorted(PURPOSES):
            allowed, reasons = gate(u, purpose)
            per_purpose[purpose] = per_purpose.get(purpose, 0) + (0 if reasons else 1)
            if reasons:
                blocked += 1
                continue
            written += 1
            if purpose != "order_fulfilment":
                for f in IDENTIFIER_FIELDS:
                    if f in allowed and allowed[f] == u[f]:
                        plaintext_leaks += 1
    eea = [u for u in users if u["region"] in ("EEA", "UK")]
    eea_optin = len([u for u in eea if u["consent"]["advertising_profile"]])
    expired = len([u for u in users for p in sorted(PURPOSES) if retention_expired(u, p)])

    requesters = [u for u in sorted(users, key=lambda x: x["uid"])
                  if u["region"] in ("EEA", "UK", "CALIFORNIA")][:40]
    plan = dsar_plan(users, requesters)
    actions = {}
    for _uid, rows in plan:
        for purpose, act in rows:
            actions[act] = actions.get(act, 0) + 1
    manual_minutes_per_dsar = len(sorted(PURPOSES)) * 25          # 每系统人工清点 25 分钟
    saved_hours = round(len(plan) * manual_minutes_per_dsar / 60.0, 1)

    assert len(users) == 1200 and written > 0 and blocked > 0
    assert plaintext_leaks == 0, plaintext_leaks                   # 非履约用途不得落明文标识符
    assert eea_optin < len(eea)
    assert per_purpose["advertising_profile"] < per_purpose["order_fulfilment"]
    assert expired > 0 and actions["retain_legal_hold"] == len(plan)   # 订单侧必须走法定留存例外
    assert actions["delete"] > 0
    assert len(plan) == 40

    print({"users": len(users), "records_written": written, "records_blocked": blocked,
           "block_rate_pct": round(blocked / (written + blocked) * 100, 1),
           "write_rate_by_purpose_pct": {k: round(v / len(users) * 100, 1)
                                         for k, v in sorted(per_purpose.items())},
           "eea_uk_users": len(eea), "eea_uk_advertising_optin": eea_optin,
           "optin_rate_pct": round(eea_optin / len(eea) * 100, 1),
           "plaintext_identifiers_outside_fulfilment": plaintext_leaks,
           "expired_records_due_for_purge": expired,
           "dsar_requests": len(plan), "dsar_actions": actions,
           "manual_hours_saved_per_dsar_batch": saved_hours})
    print("[✓] Skill-Privacy-Compliant-Data-Collection-GDPR-CCPA 测试通过")
if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-CTrace-Runtime-GDPR-Conformance]] — 本卡管设计层合规，该卡管运行时执法与取证
- [[Skill-Privacy-Preserving-Federated-Collection]] — 联邦采集是数据最小化原则的具体落地手段

## ⑤ 商业价值评估

- **ROI 预估**：
  1) DSAR 自动化：40 单/年 × 4 个系统 × 25 分钟人工清点 = **66.7 人时/年** × ¥150 → ¥1.0 万；
  2) 字段白名单与合法性基础在采集侧一次到位，省掉后续每次加字段重跑合规评审 → ¥0.6 万/年；
  3) 风险折算（不计入主线收益）：一次 DSAR 逾期或越权画像的外部律师 + 监管沟通成本 ¥3–8 万，
     按 15–25% 年发生概率折 ¥0.5–2 万。
  合计 **年化 2–4 万元**（含风险折算）。另有 1,634 条超期记录的影响面收敛属纯风险收益，不折现。
  注：GDPR 罚则上限（全球营收 4%）是敞口而非期望损失，本卡不计入 ROI。
- **实施难度**：⭐⭐⭐（规则本身是配置表，难在让所有采集入口都过同一道闸门、且同意状态跨系统一致）
- **优先级**：高 —— 依据：这是硬门槛而非优化项——③ 显示 13.1% 的采集请求在闸门上会被拦下，
  不拦就是直接违规入库；而 48.3% 的同意率已经是人群天花板，没有可信的同意口径就谈不上提升它。
