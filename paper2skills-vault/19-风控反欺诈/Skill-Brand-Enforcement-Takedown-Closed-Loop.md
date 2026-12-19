---
title: Brand Enforcement Takedown Closed Loop — 品牌维权下架闭环
doc_type: knowledge
module: 19-风控反欺诈
topic: brand-enforcement-takedown-closed-loop
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:1504.00457
roadmap_phase: phase4
expert_seats:
  - AGT-043
  - AGT-029
  - AGT-021
---

# Skill Card: Brand Enforcement Takedown Closed Loop — 品牌维权下架闭环

> **论文**：Semi-automatic identification of counterfeit offers in online shopping platforms（arXiv:1504.00457，2015-04-02，cs.DB 预印本无 journal-ref，Wartner/Arnold/Rahm，22 页）
> **席位**：`AGT-043`, `AGT-029`, `AGT-021` | **桥梁**：19-风控反欺诈 ↔ 21-合规决策 ↔ 13-广告分析 | **画布机制**：`J-17 知识产权事件到渠道处置与品牌恢复 / AD-08 品牌资产、知识产权与反仿冒`
> **交付定位**：把监控卡的"发现告警"接成"止损闭环"——平台 IP 投诉状态机 + test-buy 取证 + 海关备案 + 升级时效。发现≠下架，下架≠终止。
> **反直觉来源**：论文在 787 条香水 offer 里标记 81 条（10.3%），人工复核只有 44 条（54.3%）是真假货。检测精度不到六成，意味着按告警直接投诉会把 37 条假阳一并写进投诉材料；而论文原设计的卖家信誉分被实测否决（与假货可能性无相关性，满分卖家亦在售假），维权证据不能拿平台信誉分当支柱。

## ① 算法原理
### 核心思想
实证锚点：阈值 0.7 时 F 值最高——自动聚类 0.553（R 0.564 / P 0.543），人工校正聚类 0.595（P 升到 0.628）；标记量 787→81 条，人审量 781→81 条。论文止步于"把可疑队列交给人看"，本卡把剩余环节建成确定性状态机：取证分级 → 投诉 → 平台裁定 → 反通知 → 升级 → 海关拦截 → 复现回环。证据门分三级：HARD 是 test-buy 实物实锤，SOFT 是同一卖家跨簇共证（论文观察到某可疑卖家在 9 个簇内全部低分），NONE 仅价格离群，必须退回复核而不得直接投诉。
### 数学直觉
沿用论文式 `scorePrice = price / (maxPrice − maxPrice×0.25)`，低于 0.7 判可疑。评分原为价格/信誉/产地三项加权，实测后仅留价格——判据要建在可复核的客观差异上。状态转移是纯函数 `(state, age) → state'`：FILED 超 10 天未裁定升 L2，L2 超 14 天按是否已海关备案分流到口岸拦截或诉讼；REMOVED 遇同卖家复现不结案，回到重新取证。
### 关键假设与迁移
- 论文正文自陈"没有实物与专家鉴定，无法确定可疑 offer 是否真假货"，且全文无 test-buy、无海关备案、无投诉 SLA 时效——这三块均为 L0 业务假设，天数阈值须按平台条款实测后替换。
- 0.7 阈值与 0.25 容差带标定在 eBay 香水类目；母婴（奶粉、辅食、奶瓶、安全座椅）价格结构不同，需重标后启用。

**实测锚点**：论文在 787 条香水 offer 里标记 81 条（10.3%），人工复核只有 44 条确为真假货（54.3%）——精度不到六成，所以证据必须先复核再投诉。

## ② 母婴出海应用案例
### 场景1：跟卖仿品的投诉证据门
- **业务问题**：监控卡发现某婴儿配方奶粉链接以 4 折跟卖并冒用主图，运营想立刻向平台提交 VeRO 投诉。
- **预期产出**：先算价格分与证据分级——仅价格离群且无跨簇共证时输出 HOLD_VERIFY 并进 test-buy；实锤或共证才生成含下单记录、开箱影像、批次比对、授权链文件的投诉材料包并登记追踪编号。
- **三轨验证**：成本是 test-buy 每单百元级与 7–15 天周期；合规上避免错告拖累品牌方自身账号健康；风险是取证链断裂（签收主体与下单主体不一致）使材料不被采信。
### 场景2：下架后复现与升级时效
- **业务问题**：投诉下架 3 周后同一卖家以新店铺、新 ASIN 复现，团队按"已处理"归档，销量持续流失。
- **预期产出**：复现把状态从 REMOVED 拉回 EVIDENCE_PACK 并聚合该卖家跨簇证据；超时逐级升级（平台复议 → 法律函 → 海关备案口岸拦截），每级带时限与具名责任人，未备案则分流诉讼而非静默等待。
- **三轨验证**：成本是升级动作的法务工时；合规上备案资格依赖商标权属证明；风险是升级理由仅为"平台响应慢"而无新增证据，复议同样失败。

## ③ 代码模板
```python
THRESHOLD = 0.7                     # 论文 Table 4/5 最优 F 对应阈值
N_TOTAL, N_FLAGGED, N_CONFIRMED = 787, 81, 44
SLA_DAYS = {"FILED": 10, "ESCALATED_L2": 14}   # 业务假设，非论文数值

def score_price(price, max_price):
    return price / (max_price - max_price * 0.25)

def is_suspicious(price, max_price):
    return score_price(price, max_price) < THRESHOLD

def evidence_grade(offer, n_suspicious_in_cluster):
    if offer.get("test_buy_fake"):            # test-buy 实锤优先
        return "HARD"
    if offer.get("seller_clusters", 1) >= 2 and n_suspicious_in_cluster >= 2:
        return "SOFT"
    return "NONE"

def build_complaint_queue(cluster):
    sus = [o for o in cluster["offers"] if is_suspicious(o["price"], cluster["max_price"])]
    queue = []
    for o in sus:
        grade = evidence_grade(o, len(sus))
        queue.append({"id": o["id"], "grade": grade,
                      "state": "FILED" if grade != "NONE" else "HOLD_VERIFY"})
    return queue

def blind_filing_cost():
    return (N_FLAGGED - N_CONFIRMED, round(N_FLAGGED / N_TOTAL * 100, 1), round(N_CONFIRMED / N_FLAGGED * 100, 1))

def advance(case, day):
    state = case["state"]
    if state == "REMOVED":
        return "EVIDENCE_PACK" if case.get("reappeared") else "CLOSED"
    if state == "COUNTER_NOTICE":
        return "TEST_BUY" if not case.get("test_buy_fake") else "ESCALATED_L2"
    if state not in SLA_DAYS or day - case["since"] < SLA_DAYS[state]:
        return state
    if state == "FILED":
        return "ESCALATED_L2"
    return "CUSTOMS_SEIZE" if case.get("customs_registered") else "LITIGATION"

assert abs(score_price(75.0, 100.0) - 1.0) < 1e-9      # 25% 容差带参与分母
assert is_suspicious(52.5, 100.0) is False             # 恰等于阈值不算可疑
assert is_suspicious(52.4, 100.0) is True and is_suspicious(60.0, 100.0) is False
assert evidence_grade({"test_buy_fake": True}, 0) == "HARD"
assert evidence_grade({"seller_clusters": 2}, 2) == "SOFT"
assert evidence_grade({"seller_clusters": 2}, 1) == "NONE"   # 簇内共证需 ≥2
assert evidence_grade({"seller_clusters": 1}, 5) == "NONE"   # 跨簇共证不足
assert evidence_grade({}, 5) == "NONE"                        # 缺字段默认单簇
cluster = {"max_price": 100.0, "offers": [
    {"id": "o1", "price": 30.0, "test_buy_fake": True},   # 实锤
    {"id": "o2", "price": 45.0, "seller_clusters": 3},    # 跨簇共证（论文 9 簇案例）
    {"id": "o3", "price": 50.0, "seller_clusters": 1},    # 孤证
    {"id": "o4", "price": 90.0, "test_buy_fake": True},   # 价格不离群 → 不进队
]}
queue = build_complaint_queue(cluster)
assert [q["id"] for q in queue] == ["o1", "o2", "o3"]
assert [q["grade"] for q in queue] == ["HARD", "SOFT", "NONE"]
assert [q["state"] for q in queue] == ["FILED", "FILED", "HOLD_VERIFY"]
assert blind_filing_cost() == (37, 10.3, 54.3)            # 论文标记与复核结果
assert advance({"state": "REMOVED", "since": 0, "reappeared": True}, 999) == "EVIDENCE_PACK"
assert advance({"state": "REMOVED", "since": 0}, 999) == "CLOSED"
assert advance({"state": "COUNTER_NOTICE", "since": 0}, 999) == "TEST_BUY"
assert advance({"state": "COUNTER_NOTICE", "since": 0, "test_buy_fake": True}, 999) == "ESCALATED_L2"
assert advance({"state": "FILED", "since": 5}, 9) == "FILED"            # 未超时保持
assert advance({"state": "FILED", "since": 5}, 15) == "ESCALATED_L2"    # 恰满 10 天升级
assert advance({"state": "HOLD_VERIFY", "since": 0}, 999) == "HOLD_VERIFY"  # 无 SLA 不外推
step1 = advance({"state": "FILED", "since": 0, "customs_registered": True}, 30)
assert step1 == "ESCALATED_L2" and advance({"state": "ESCALATED_L2", "since": 0}, 30) == "LITIGATION"
assert advance({"state": step1, "since": 0, "customs_registered": True}, 30) == "CUSTOMS_SEIZE"
assert advance({"state": "CUSTOMS_SEIZE", "since": 0}, 999) == "CUSTOMS_SEIZE"  # 终态稳定
print("queue=" + ",".join(q["id"] + ":" + q["state"] for q in queue))
print(f"blind_fp={blind_filing_cost()[0]} flag_rate={blind_filing_cost()[1]}% precision={blind_filing_cost()[2]}%")
print("[✓] 品牌维权下架闭环状态机自检通过")
```

## ④ 技能关联
- **前置**：[[Skill-IP-Trademark-Brand-Monitoring]] 与 [[Skill-Brand-Hijacking-Realtime-Monitor]] 产出侵权/跟卖告警与原始证据包，是本卡队列唯一入口；无则无候选可取证。
- **前置**：[[Skill-Brand-Registry-Infringement-Tracker]] 的商标权属与抢注状态决定海关备案资格与投诉主体合法性。
- **可组合**：[[Skill-Counterfeit-Product-Visual-Detection]] 的主图感知哈希比对可把 NONE 孤证升级为 SOFT 共证；[[Skill-Explainable-Review-Adjudication]] 承接 HOLD_VERIFY 与 45.7% 假阳队列的人工复核，结论回写 test_buy 字段。
- **延伸**：[[Skill-Chargeback-Dispute-Evidence-Scoring]] 与本卡同构——都是"证据分级决定能否提交"，可共用材料包结构。
- **对照**：[[Skill-Appeal-Material-Auto-Generator]] 是反向流程（我方被投诉后的申诉），共用状态机但举证责任方相反。

## ⑤ 商业价值评估
- **ROI 预估（业务假设，非生产事实）**：按论文口径，每 100 条依告警直投的投诉约 45.7 条是错告，代价含平台采信度下降与自身账号健康风险；证据门把投诉压到可核验子集（81→44 的筛选逻辑），代价是 test-buy 每单 100–400 元、7–15 天周期。收益侧按被仿 SKU 月 GMV 20–100 万元、仿品抢走 5–15% 销量估算，止损周期从"发现即归档"改为平均 7–25 天恢复，单品牌年化挽回量级 10–150 万元。
- **实施难度**：⭐⭐⭐☆☆；算法是确定性规则，成本在 test-buy 履约链、平台投诉接口、海关备案材料与状态机持久化。
- **优先级**：⭐⭐⭐⭐⭐；直接关系在售链接与毛利，而存量监控卡只到告警为止，这段闭环是维权链路最大缺口。
