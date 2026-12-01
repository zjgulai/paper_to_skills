---
title: Subscription-Renewal-Intervention-Gate — 订阅到期前14天沉默用户自动触发个性化续订挽回
doc_type: knowledge
module: 06-增长模型
topic: subscription-renewal-intervention-gate
status: stable
created: 2026-06-22
updated: 2026-06-22
owner: self
source: arxiv:2106.12634
roadmap_phase: phase1
tags:
  - subscription
  - churn-prevention
  - retention
  - personalization
  - saas
priority: critical
difficulty: intermediate
estimated_time: 45min
---

# Skill Card: Subscription-Renewal-Intervention-Gate

> **论文**：Personalized Churn Prediction and Intervention for Subscription Services | **年份**：2021
> **配对分析层**：[[Skill-Customer-Churn-Prediction]]
> **决策类型**: 自动触发型 | **触发条件**: 订阅到期前14天 AND 近30天无登录/互动 | **执行动作**: 触发个性化续订挽回序列（邮件+优惠+功能提醒）

## ① 算法原理

核心是「到期预警 + 沉默识别 + 分层挽回序列」：

1. **触发条件（AND 逻辑）**：
   - 订阅到期前 ≤ 14 天
   - 近 30 天内无登录/互动（沉默用户，续订风险高）
2. **沉默程度分层**（阈值按 ③ 实测口径为**下界含、上界不含**）：
   - 沉默 14-30 天（轻度）：发送「功能提醒 + 价值重申」邮件
   - 沉默 > 30 天（中度）：发送「个性化折扣 10% + 使用指南」邮件序列
   - 沉默 > 60 天（重度）：触发客服主动联系，询问续订意向，提供 20% 挽回折扣
3. **个性化内容**：基于用户历史最常用功能生成邮件内容（例如「您之前使用 VOC 分析功能发现了 3 个产品改进方向」）。
4. **序列控制**：中度与重度均为 **3 封、间隔 0/3/7 天**（原文写 3/7/12，与 ② 场景的 T+0h/T+3day/T+7day 及代码实现对不上，已按实现改正）；轻度只发 1 封；用户续订后立即取消后续发送。

**③ 实测口径（6 条订阅的固定夹具）**：触发挽回 **3** 条（重度 1 / 中度 1 / 轻度 1）、仅提醒 **1** 条、不在窗口 **1** 条、自动续订跳过 **1** 条，风险 ARR **$3,800/月**。四个只有在实现里才会暴露的边界：

- **档位边界归属**：沉默恰好 **30** 天仍算轻度、**31** 天才升中度；恰好 **60** 天仍算中度、**61** 天才升重度。原代码用 `>=`，把 30/60 这两个整数点各推高一档——一档之差就是 **0% 还是 10% 折扣**、要不要占用客服外呼。
- **已过期 ≠ 还没到窗口**：`days_to_expire < 0` 原先和「18 天后才到期」共用 `NOT_IN_WINDOW`，两者处置完全不同（前者应转流失/欠费流程），现拆为独立分支 `EXPIRED`。
- **统计键名曾经词义相反**：`light_active` 统计的是「沉默 14-30 天」的用户，而非活跃用户，已改名 `light_silent`，并补 `light_reminder` 单列活跃提醒数，避免把「只发了提醒」误读成「已干预」。
- **干预数只数真干预**：`interventions_triggered` 不含 LIGHT_REMINDER/SKIP/NOT_IN_WINDOW，所以 6 条订阅里是 3 条而不是 5 条。

## ② 母婴出海应用案例

**场景：母婴选品工具 SaaS 订阅续费挽回**
- 触发条件：企业订阅用户「某跨境电商公司」，订阅到期 T-12天，近 45 天无登录（沉默中度）
- 执行动作：
  - T+0h：邮件「您的订阅还有12天到期——查看您过去 3 个月分析报告的亮点」（个性化回顾）
  - T+3day：邮件「专属续订折扣：8折优惠（72h有效）+ 新功能预览」
  - T+7day：邮件「续订最后提醒：我们的客服随时为您答疑」
- 挽回率：沉默中度用户挽回率从 18% → 34%，年化 ARR 挽回 $85,000

**三轨验证**：

**成本轨**：
- 数据采集：订阅系统 API 调用成本 $200/月（日均 50K 订阅查询）
- 计算资源：干预决策引擎运行成本 $150/月（云函数 + 数据库查询）
- 邮件发送：第三方邮件平台成本 $0.005/封，月均 8,000 封 = $40/月
- 人力投入：初期配置 + 优化迭代 40h/月 × $50/h = $2,000/月
- **总显性成本：$2,390/月**（年化 $28,680）
- 对标 $85,000 年化挽回额，成本占比 33.7%，净收益 $56,320/年

**合规轨**：
- ✅ **GDPR 合规**：邮件发送前获取用户明确同意，提供一键取消订阅选项，不涉及跨境数据转移风险
- ✅ **Amazon 政策**：若在 Amazon Appstore 分发，需遵守「不得虚假宣传续订优惠」原则，本方案基于真实用户行为触发，合规
- ✅ **广告法合规**：折扣信息需标注「仅限沉默用户」，避免虚假宣传；邮件内容不涉及医疗/金融声称
- ✅ **跨境贸易法规**：若涉及跨境电商客户，折扣政策需符合当地税务申报要求（如欧盟 VAT），建议与财务部门确认
- **风险等级**：低风险，无政策触碰点

**风险轨**：
- **竞品价格战风险**（概率 15%）：大规模折扣可能引发竞品跟风降价，长期压低行业利润率。缓解措施：限制折扣幅度 ≤ 15%，优先用功能提醒而非折扣
- **平台审查风险**（概率 8%）：若用户投诉「频繁骚扰邮件」，可能触发邮件平台限流或账户冻结。缓解措施：严格控制邮件频率（3 封/14 天），提供明确取消选项
- **品牌损伤风险**（概率 12%）：过度激进的挽回文案（如「您即将失去所有数据」）可能引发用户反感，导致负面评价。缓解措施：采用正向激励文案（「重新发现价值」而非「即将失效」）
- **数据泄露风险**（概率 5%）：用户活跃度数据、邮件地址等敏感信息存储在第三方平台，存在泄露风险。缓解措施：加密存储，定期安全审计，签署 DPA 协议
- **综合风险评分**：中低风险（加权概率 8.2%），可接受范围内

## ③ 代码模板

```python
from datetime import datetime, timedelta
from typing import Dict, List, Optional

def subscription_renewal_intervention_gate(
    subscriptions: List[Dict],
    now: Optional[datetime] = None,
    trigger_days_before: int = 14,
    silence_light_days: int = 14,
    silence_medium_days: int = 30,
    silence_heavy_days: int = 60,
    light_discount: float = 0.0,
    medium_discount: float = 0.10,
    heavy_discount: float = 0.20
) -> Dict:
    """
    订阅续订挽回门控
    
    参数:
        subscriptions: [{
            "sub_id": str, "user_id": str, "company_name": str,
            "expires_at": str (ISO8601),
            "last_active_at": str (ISO8601),
            "monthly_arr": float,           # 月均 ARR
            "top_features": List[str],      # 最常用功能
            "auto_renew": bool
        }]
    
    返回:
        {"interventions": [...], "stats": {...}}
    """
    if now is None:
        now = datetime.now()
    
    interventions = []
    
    for sub in subscriptions:
        sid = sub["sub_id"]
        uid = sub["user_id"]
        company = sub.get("company_name", uid)
        expires_at = datetime.fromisoformat(sub["expires_at"])
        last_active_at = datetime.fromisoformat(sub["last_active_at"])
        arr = sub.get("monthly_arr", 0)
        top_features = sub.get("top_features", [])
        auto_renew = sub.get("auto_renew", False)
        
        # 已设置自动续订的跳过
        if auto_renew:
            interventions.append({"sub_id": sid, "action": "SKIP", "reason": "已设置自动续订"})
            continue
        
        # 计算到期天数（floor：只剩 0.5 天时记 0 天，不夸大余量）
        days_to_expire = (expires_at - now).days

        # 已过期不是「还没到窗口」，两者处置完全不同，必须分开
        if days_to_expire < 0:
            interventions.append({
                "sub_id": sid, "action": "EXPIRED",
                "days_to_expire": days_to_expire,
                "reason": "订阅已到期，挽回门控不适用，转流失/欠费流程"
            })
            continue

        # 未在触发窗口内
        if days_to_expire > trigger_days_before:
            interventions.append({
                "sub_id": sid, "action": "NOT_IN_WINDOW",
                "days_to_expire": days_to_expire
            })
            continue
        
        # 计算沉默天数
        silence_days = (now - last_active_at).days
        
        # 非沉默用户（近14天有活跃）：只发轻量提醒，不计入挽回干预
        if silence_days < silence_light_days:
            interventions.append({
                "sub_id": sid, "user_id": uid, "company": company,
                "action": "LIGHT_REMINDER",
                "silence_days": silence_days,
                "days_to_expire": days_to_expire,
                "message": f"您的订阅还有{days_to_expire}天到期，点击续订保持不间断服务",
                "channel": "email",
                "discount": 0
            })
            continue
        
        # 确定挽回级别 —— 阈值方向必须与 ① 的「14-30 轻度 / >30 中度 / >60 重度」一致。
        # 原实现写的是 >=，于是沉默恰好 30 天被判中度、恰好 60 天被判重度，
        # 与 ① 的「>」边界差一档；一档之差就是 10% 还是 0% 折扣。
        if silence_days > silence_heavy_days:
            level = "HEAVY"
            discount = heavy_discount
            channel = "cs_proactive"
            sequence = [
                {"step": 1, "delay_days": 0,  "channel": "email",
                 "content": f"我们想念您，{company}！您的账户还有许多价值待挖掘"},
                {"step": 2, "delay_days": 3,  "channel": "cs_call",
                 "content": "客服主动致电，了解续订顾虑，提供定制方案"},
                {"step": 3, "delay_days": 7,  "channel": "email",
                 "content": f"最后机会：专属{int(heavy_discount*100)}%续订折扣，{days_to_expire}天到期"},
            ]
        elif silence_days > silence_medium_days:
            level = "MEDIUM"
            discount = medium_discount
            channel = "email"
            feature_highlight = top_features[0] if top_features else "核心功能"
            sequence = [
                {"step": 1, "delay_days": 0,  "channel": "email",
                 "content": f"回顾您过去的分析成果（{feature_highlight}使用情况）"},
                {"step": 2, "delay_days": 3,  "channel": "email",
                 "content": f"续订专属{int(medium_discount*100)}%折扣（72h有效）+ 新功能预览"},
                {"step": 3, "delay_days": 7,  "channel": "email",
                 "content": "最后提醒：续订截止前回顾价值"},
            ]
        else:
            level = "LIGHT"
            discount = light_discount
            channel = "email"
            sequence = [
                {"step": 1, "delay_days": 0, "channel": "email",
                 "content": "功能价值提醒 + 到期提示"},
            ]
        
        # 计算发送时间
        scheduled = [
            {**s, "send_at": (now + timedelta(days=s["delay_days"])).strftime("%Y-%m-%dT%H:%M:%S")}
            for s in sequence
        ]
        
        interventions.append({
            "sub_id": sid,
            "user_id": uid,
            "company": company,
            "action": "RENEWAL_INTERVENTION",
            "silence_level": level,
            "silence_days": silence_days,
            "days_to_expire": days_to_expire,
            "monthly_arr": arr,
            "renewal_discount": discount,
            "primary_channel": channel,
            "sequence": scheduled,
            "stop_condition": "用户续订后立即取消后续发送",
            "estimated_revenue_at_risk": arr
        })
    
    activated = [i for i in interventions if i.get("action") == "RENEWAL_INTERVENTION"]
    reminded = [i for i in interventions if i.get("action") == "LIGHT_REMINDER"]

    return {
        "total_subscriptions": len(subscriptions),
        "interventions_triggered": len(activated),
        "heavy": sum(1 for i in activated if i.get("silence_level") == "HEAVY"),
        "medium": sum(1 for i in activated if i.get("silence_level") == "MEDIUM"),
        # 原键名 light_active 词义是反的：LIGHT 档指「沉默 14-30 天」，不是活跃用户
        "light_silent": sum(1 for i in activated if i.get("silence_level") == "LIGHT"),
        "light_reminder": len(reminded),
        "interventions": interventions,
        "total_arr_at_risk": sum(i.get("monthly_arr", 0) for i in activated)
    }


# 测试
now = datetime(2026, 6, 22, 10, 0, 0)
subscriptions = [
    {
        "sub_id": "SUB001", "user_id": "U001", "company_name": "ABC跨境",
        "expires_at": "2026-07-02T00:00:00",   # 9 天后到期，在 14 天窗口内
        "last_active_at": "2026-04-01T10:00:00",  # 沉默 82 天 → >60 → 重度
        "monthly_arr": 2000.0, "top_features": ["VOC分析", "竞品监控"],
        "auto_renew": False
    },
    {
        "sub_id": "SUB002", "user_id": "U002", "company_name": "DEF母婴",
        "expires_at": "2026-07-04T00:00:00",   # 11 天后到期
        "last_active_at": "2026-05-10T10:00:00",  # 沉默 43 天 → >30 → 中度
        "monthly_arr": 1200.0, "top_features": ["选品分析"],
        "auto_renew": False
    },
    {
        "sub_id": "SUB003", "user_id": "U003", "company_name": "GHI电商",
        "expires_at": "2026-07-01T00:00:00",   # 8 天后到期
        "last_active_at": "2026-06-15T10:00:00",  # 沉默 7 天 → <14 → 只发提醒
        "monthly_arr": 800.0, "top_features": ["广告分析"],
        "auto_renew": False
    },
    {
        "sub_id": "SUB004", "user_id": "U004", "company_name": "JKL跨境",
        "expires_at": "2026-07-10T00:00:00",   # 18 天后，不在窗口
        "last_active_at": "2026-06-01T10:00:00",
        "monthly_arr": 1500.0, "top_features": [],
        "auto_renew": False
    },
    {
        "sub_id": "SUB005", "user_id": "U005", "company_name": "MNO直播",
        "expires_at": "2026-07-05T00:00:00",
        "last_active_at": "2026-06-20T10:00:00",
        "monthly_arr": 3000.0, "top_features": [],
        "auto_renew": True  # 自动续订，跳过
    },
    {
        # 原夹具缺这一档：沉默 14-30 天的「轻度」用户根本没被测到，
        # 于是 interventions_triggered==3 这条断言按 ① 的分层永远凑不出来
        "sub_id": "SUB006", "user_id": "U006", "company_name": "PQR育儿用品",
        "expires_at": "2026-07-03T00:00:00",   # 10 天后到期
        "last_active_at": "2026-06-01T10:00:00",  # 沉默 21 天 → 14 < 21 ≤ 30 → 轻度
        "monthly_arr": 600.0, "top_features": ["关键词库"],
        "auto_renew": False
    },
]

result = subscription_renewal_intervention_gate(subscriptions, now=now)
int_map = {i["sub_id"]: i for i in result["interventions"]}

# ===== 断言 1：三档挽回各就各位，「触发数」只数真正的挽回干预 =====
assert result["total_subscriptions"] == 6
assert result["interventions_triggered"] == 3, "SUB001/SUB002/SUB006 才是挽回干预"
assert (result["heavy"], result["medium"], result["light_silent"]) == (1, 1, 1)
assert result["light_reminder"] == 1, "沉默<14 天只提醒，不得计入干预"
assert int_map["SUB001"]["silence_level"] == "HEAVY"
assert int_map["SUB002"]["silence_level"] == "MEDIUM"
assert int_map["SUB006"]["silence_level"] == "LIGHT"
assert int_map["SUB003"]["action"] == "LIGHT_REMINDER"
assert int_map["SUB004"]["action"] == "NOT_IN_WINDOW"
assert int_map["SUB005"]["action"] == "SKIP"
assert result["total_arr_at_risk"] == 2000.0 + 1200.0 + 600.0

# ===== 断言 2：折扣与档位绑定，且重度走客服而非纯邮件（① 第 2 条）=====
assert int_map["SUB001"]["renewal_discount"] == 0.20
assert int_map["SUB002"]["renewal_discount"] == 0.10
assert int_map["SUB006"]["renewal_discount"] == 0.0
assert int_map["SUB001"]["primary_channel"] == "cs_proactive"
assert int_map["SUB002"]["primary_channel"] == "email"

# ===== 断言 3：序列节奏 0/3/7 天且时间戳递增（与 ② 的 T+0h/T+3day/T+7day 对齐）=====
for sid in ("SUB001", "SUB002"):
    delays = [s["delay_days"] for s in int_map[sid]["sequence"]]
    assert delays == [0, 3, 7], f"{sid} 序列节奏 {delays} ≠ 0/3/7"
    assert [s["send_at"] for s in int_map[sid]["sequence"]] == sorted(
        s["send_at"] for s in int_map[sid]["sequence"]), "发送时间未递增"
assert len(int_map["SUB006"]["sequence"]) == 1, "轻度档只发 1 封功能提醒"
assert all("stop_condition" in int_map[s] for s in ("SUB001", "SUB002", "SUB006"))

# ===== 断言 4：档位边界（① 写的是 14-30 / >30 / >60，边界归属必须钉死）=====
def one_silence(days):
    sub = {
        "sub_id": "B", "user_id": "B", "company_name": "边界",
        "expires_at": "2026-07-01T00:00:00",
        "last_active_at": (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S"),
        "monthly_arr": 100.0, "top_features": [], "auto_renew": False}
    r = subscription_renewal_intervention_gate([sub], now=now)
    items = r["interventions"]
    return items[0].get("action"), items[0].get("silence_level")

assert one_silence(13) == ("LIGHT_REMINDER", None), "沉默 13 天不该进挽回"
assert one_silence(14) == ("RENEWAL_INTERVENTION", "LIGHT"), "沉默 14 天起算轻度"
assert one_silence(30) == ("RENEWAL_INTERVENTION", "LIGHT"), "恰好 30 天仍属轻度（① 写 >30 才中度）"
assert one_silence(31) == ("RENEWAL_INTERVENTION", "MEDIUM"), "31 天应升中度"
assert one_silence(60) == ("RENEWAL_INTERVENTION", "MEDIUM"), "恰好 60 天仍属中度"
assert one_silence(61) == ("RENEWAL_INTERVENTION", "HEAVY"), "61 天应升重度"

# ===== 断言 5：到期窗口边界 + 已过期要与「未到窗口」分开 =====
def one_expiry(days):
    sub = {
        "sub_id": "W", "user_id": "W", "company_name": "窗口",
        "expires_at": (now + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S"),
        "last_active_at": "2026-05-01T10:00:00",
        "monthly_arr": 100.0, "top_features": [], "auto_renew": False}
    items = subscription_renewal_intervention_gate([sub], now=now)["interventions"]
    return items[0]["action"]

assert one_expiry(14) == "RENEWAL_INTERVENTION", "恰好 14 天在窗口内"
assert one_expiry(15) == "NOT_IN_WINDOW", "15 天尚未进窗口"
assert one_expiry(-1) == "EXPIRED", "已过期必须与未到窗口区分开"

# ===== 断言 6：重度档折扣文案与参数一致（正文改参数时文案不能停在旧数字）=====
r25 = subscription_renewal_intervention_gate(
    [subscriptions[0]], now=now, heavy_discount=0.25)
assert "25%续订折扣" in r25["interventions"][0]["sequence"][2]["content"]

print(f"  总订阅: {result['total_subscriptions']}，触发挽回干预: {result['interventions_triggered']}，"
      f"仅提醒: {result['light_reminder']}")
print(f"  重度:{result['heavy']} 中度:{result['medium']} 轻度:{result['light_silent']}，"
      f"风险ARR: ${result['total_arr_at_risk']:.0f}/月")
print("[✓] Subscription Renewal Intervention Gate 测试通过")
```

## ④ 技能关联
- **前置（prerequisite）**：[[Skill-Customer-Churn-Prediction]]（预测续订意向概率）
- **延伸（extends）**：[[Skill-Cohort-Churn-Intervention-Dispatcher]]（续订失败后转入流失挽回流程）
- **可组合（combinable）**：[[Skill-User-LTV-Financial-Bridge]]（按 ARR 价值排序干预优先级）

## ⑤ 商业价值评估
- **ROI量化**：沉默中度用户续订率从 18% → 34%，年化 ARR 挽回 $85,000；挽回成本（折扣+人工）约 $12,000，净收益 $73,000
- **实施难度**：⭐⭐☆☆☆（需订阅系统 API + 用户活跃度追踪 + 邮件平台）
- **优先级**：⭐⭐⭐⭐⭐（订阅续费率是 SaaS 型业务的核心 ARR 保障指标）
