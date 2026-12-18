---
title: VOC触发库存信号 — 差评激增如何变成可执行的供应链动作
doc_type: knowledge
module: 07-NLP-VOC
topic: voc-triggered-inventory-signal
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: VOC触发库存信号 — 差评激增如何变成可执行的供应链动作

> **依据**：本卡属业务规则型（非论文萃取），规则由三件事决定——① 统计口径取「前 30 天日均差评率的均值 + 2σ」；② 批次归集以商品批次号为主键，无批次号不得推定同批；③ 业务动作分级参考母婴跨境平台的质量投诉与召回处理惯例（预警归供应链、暂停出库属库存动作、批次隔离与 CAPA 归质量追溯），非引用具体条款。
> **桥梁**: 07-NLP-VOC ↔ SA-02 库存策略分配调拨与补货 ↔ SA-07 质量检验追溯纠正与召回 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：差评「变多」不等于质量「变差」——大促期评论量翻 3 倍时，同样的差评率会让差评条数同步翻 3 倍，按条数判异常的系统在每一次大促都会误报并误停出库；而真正该拦的那一批，往往差评条数并不惊人。更反直觉的是：**差评率异常并不足以支撑暂停出库**，只有异常 + 批次能对上，才有资格动库存。
> ③ 实测：基线日均差评率 0.0620（σ=0.0124）→ 阈值 **0.0868**；大促周评论量 1,050 条、差评率 0.06（与常规窗口 700 条同率）判 NORMAL，而「按原始条数」的对照口径给出日阈 **4.83** 条、实际日均 9.0 条**会误触发**；同为 0.20 差评率的两条窗口里，带批次 B-2409 的判 **HOLD_SHIPMENT**、无批次号的判 **ALERT_ONLY**（BATCH_UNKNOWN）；3/5 的小样本即使 60% 差评率也判 **INSUFFICIENT_SAMPLE**。

## ① 算法原理

差评激增确实是供应链质量问题的早期信号：某批次的工艺或物料缺陷会在上架后 2–4 周集中反映为差评潮。但把这条业务直觉做成系统，难点全在口径上——本卡的判定是一条**定序流水线**，换顺序就会得出不同结论。

**第一步：样本量下限优先于一切判断。** 窗口累计评论数不足 20 条时直接判 `INSUFFICIENT_SAMPLE` 并拒判。原因是比率的方差随样本量塌陷：实测那条 3/5 的窗口差评率高达 60%，比真缺陷窗口的 20% 还高 3 倍，但它只说明有 3 条差评，说明不了任何趋势。**不设这道门，系统会被最没信息量的那条窗口绑架。**

**第二步：比的是差评率，不是差评条数。** 这是本卡最核心的一条。基线取前 30 天日均差评率，用 `均值 + 2σ` 作阈值——实测 30 天日均差评率 **0.0620**、σ **0.0124**，得到阈值 **0.0868**。大促周评论量冲到 **1,050** 条（平日 700 条的 1.5 倍量级、单日约 3 倍），差评率仍是 **0.06**，判 `NORMAL`；但如果换成「按原始条数」的对照口径，基线日均差评 3.17 条给出的日阈只有 **4.83** 条，而大促周实际日均 9.0 条，**必然误触发**。这就是为什么很多团队的大促告警永远在响——不是质量差了，是分母变大了。

**第三步：异常成立后，先问「能不能对上批次」。** 差评率越线只证明「体验变差」，不证明「某一批货坏了」。系统把窗口内差评按商品批次号归集，取占比最大的批次；**没有任何差评带批次号时判 `BATCH_UNKNOWN`，占比按 0.0 计，绝不因为「它们看着是一起爆的」就推定同一批**。实测两条差评率完全相同（都是 **0.20**）的窗口因此分道扬镳：带批次号的那条判 `BATCH_ANOMALY` 路径、无批次号的那条只能留在预警路径。

**第四步：业务动作分级——预警 ≠ 暂停出库。** 只有满足「比率异常 + 批次占比 ≥ 0.60」两条，系统才输出 `HOLD_SHIPMENT`（暂停该批出库并触达质检追溯）；其余一律只给 `ALERT_ONLY`（推供应链预警、人工核对批次、不动库存）。实测 5 条窗口里 `HOLD_SHIPMENT` 恰好 1 条，另 1 条 `ALERT_ONLY`、1 条 `INSUFFICIENT_SAMPLE`、2 条 `NORMAL`——**动作的稀薄程度本身就是设计目标**：暂停出库是有现金代价的动作，它的触发条件必须比预警严格得多。

关键假设：评论可解析出差评标签与（至少部分）商品批次号；批次号能在库存系统里定位到在途与在库数量；前 30 天基线不包含正在发生的缺陷期（否则阈值会被污染而整体抬高）。这些前提一旦不成立，结论失效，应回落到 `INSUFFICIENT_SAMPLE` 或 `BATCH_UNKNOWN`。

## ② 母婴出海应用案例

### 场景 A：吸奶器配件批次缺陷，靠批次号才敢拦货

- **业务问题**：某母婴品牌一款吸奶器喇叭罩配件在美国站连续三周差评率从 6% 爬到 20%，运营只看到星级下滑，供应链侧毫不知情——该批货还有 1,200 件在途、400 件在 FBA 仓。等到差评破百，整批货已经卖完，只能做全量退款并接受类目评分下滑。
- **数据要求**：评论流（评论时间、星级/差评标签、SKU、**商品批次号**）、前 30 天日级评论量与差评数、批次 ↔ 在途/在库数量的映射。
- **预期产出（量化）**：逐窗口给出 `verdict` 与动作——本例判 `HOLD_SHIPMENT`（批次 **B-2409**、差评占比 **1.0**），系统同时输出「暂停 B-2409 出库」与「触达 SA-07 质检追溯」两条动作，运营看到的不是「差评变多了」而是「哪一批的货、动哪一步、动多少件」。
- **业务价值**：把「差评潮已经发生」的被动售后，变成「差评率刚越 0.0868 就锁定批次」的主动拦截；拦的是还没卖出去的那部分库存，而复盘时最贵的那部分（已售出 + 评分损伤）拦不住，所以价值全部来自提前量（见 ⑤ 未验证项）。

### 场景 B：大促周评论量翻 3 倍，系统必须不误报、不误停

- **业务问题**：黑五期间该品牌单日评论量涨到约 150 条（平日约 50 条），差评率与平时完全一样仍是 6%，但差评条数从日均 3 条变成日均 9 条。按条数告警的系统在这一周每天都会触发供应链预警，仓配侧被叫停两次出货后被判定为噪声，之后真出问题时反而没人看。
- **数据要求**：同一套评论流，但窗口需按日切分并带评论量（分母）；基线窗口不能整段取自大促期，否则阈值被抬高。
- **预期产出（量化）**：大促周窗口 n=**1,050**、差评率 **0.06**，低于阈值 **0.0868** → 判 `NORMAL`、动作「不动作」；对照组「常规窗口」n=700、同率 0.06 亦判 `NORMAL`。两条同率窗口的结论一致，且与「按条数」口径给出的误触发形成明确对照。
- **业务价值**：噪声抑制不是「让告警变少」，而是让「大促期照常告警」这件事成为可预期的——运营可以在大促前预置白名单，把动作不叠加在大促日程上；而真越线时（场景 A）阈值不动，灵敏度不打折。

## ③ 代码模板

```python
"""VOC 差评激增 → 供应链预警：比率口径 + 批次可追溯 + 业务动作分级。

业务规则型（非论文萃取）。判定顺序本身是规则的一部分：
  1) 窗口样本量低于下限 → 拒判（小样本比率方差极大，3/5 也能算 60%）
  2) 用「差评率」对比基线均值 + 2σ，而不是「差评条数」（大促期流量放大条数）
  3) 异常成立后，查差评能否落到同一个批次号
  4) 只有「比率异常 + 批次可对上」才给 HOLD_SHIPMENT；其余只给 ALERT_ONLY
确定性：基线用 np.random.default_rng(42) 生成，不用进程相关的随机源，输出按 SKU 名排序。
"""

import numpy as np

BASELINE_DAYS = 30
Z_THRESHOLD = 2.0      # 基线取 前 30 天日均差评率 的 均值 + 2σ
MIN_REVIEWS = 20       # 窗口最小评论数；低于此值不判异常，避免小样本抖动
MIN_BATCH_SHARE = 0.60  # 差评中可归到同一批次的最小占比，否则视为批次未对上


def synth_baseline(seed=42):
    """前 30 天基线：日均评论量 38~62，真实差评率 ~6%。"""
    rng = np.random.default_rng(seed)
    cnt = rng.integers(38, 62, BASELINE_DAYS)
    rate = np.clip(rng.normal(0.060, 0.015, BASELINE_DAYS), 0.02, 0.12)
    neg = np.rint(cnt * rate).astype(int)
    return [{"cnt": int(c), "neg": int(n)} for c, n in zip(cnt, neg)]


def baseline_rule(base):
    """→ (rate_mean, rate_sigma, rate_threshold)。σ 取样本标准差。"""
    rates = np.array([d["neg"] / d["cnt"] for d in base])
    mu = float(rates.mean())
    sd = float(rates.std(ddof=1))
    return mu, sd, mu + Z_THRESHOLD * sd


def count_rule_for_comparison(base):
    """刻意保留的「错误口径」：按差评条数判异常。用来自证大促期会误报。"""
    daily_neg = np.array([d["neg"] for d in base])
    return float(daily_neg.mean()), float(daily_neg.mean() + Z_THRESHOLD * daily_neg.std(ddof=1))


def dominant_batch(win):
    """窗口内差评按批次归集 → (批次号, 占比)。全部无批次号时返回 (None, 0.0)。

    占比分母是本窗口全部差评；没有任何差评带批次号即 BATCH_UNKNOWN，
    不能因为「它们看起来是一起爆的」就推定同一批。
    """
    labeled, unlabeled = {}, 0
    for r in win:
        if r["neg"] <= 0:
            continue
        b = r.get("batch_id")
        if b is None:
            unlabeled += r["neg"]
        else:
            labeled[b] = labeled.get(b, 0) + r["neg"]
    total = sum(labeled.values()) + unlabeled
    if not total or not labeled:
        return None, 0.0
    batch, n = max(sorted(labeled.items()), key=lambda kv: kv[1])
    return batch, round(n / total, 4)


def evaluate(sku, win, base):
    mu, sd, thr = baseline_rule(base)
    cnt = sum(r["cnt"] for r in win)
    neg = sum(r["neg"] for r in win)
    out = {"sku": sku, "cnt": cnt, "neg": neg, "rate": None, "threshold": round(thr, 4),
           "batch": None, "batch_share": None, "verdict": None, "reason": None,
           "action": None, "moved": ()}

    # 1) 样本量下限：读不到足够样本时拒判，绝不拿 3/5 当结论
    if cnt < MIN_REVIEWS:
        out["verdict"] = "INSUFFICIENT_SAMPLE"
        out["reason"] = "INSUFFICIENT_SAMPLE"
        out["action"] = "补数后再判"
        return out
    rate = neg / cnt
    out["rate"] = round(rate, 4)

    # 2) 比率口径：与大促期流量无关
    if rate <= thr:
        out["verdict"] = "NORMAL"
        out["reason"] = "RATE_WITHIN_BASELINE"
        out["action"] = "不动作"
        return out

    # 3) 异常成立，再看批次能不能对上
    batch, share = dominant_batch(win)
    out["batch"], out["batch_share"] = batch, share
    if batch is None or share < MIN_BATCH_SHARE:
        out["verdict"] = "ALERT_ONLY"          # 预警 ≠ 暂停出库
        out["reason"] = "BATCH_UNKNOWN"
        out["action"] = "推供应链预警，人工核对批次；不动库存"
        return out

    # 4) 比率异常 + 批次可对上，才升级为暂停出库
    out["verdict"] = "HOLD_SHIPMENT"
    out["reason"] = "RATE_ANOMALY_WITH_BATCH"
    out["action"] = f"暂停批次 {batch} 出库并触达质检追溯"
    out["moved"] = (batch,)
    return out


def build_demo():
    base = synth_baseline()
    # 大促周：日均评论量 3 倍（150 vs ~50），差评率与基线一致（0.060）
    promo = [{"cnt": 150, "neg": 9, "batch_id": None} for _ in range(7)]
    # 常规窗口：量与差评率都与基线一致（42/700 = 0.060）
    steady = [{"cnt": 50, "neg": 3, "batch_id": None} for _ in range(14)]
    # 真缺陷 + 批次可对上（14 天里差评全部落在 B-2409）
    defect_known = [{"cnt": 30, "neg": 6, "batch_id": "B-2409"} for _ in range(14)]
    # 真缺陷 + 批次号缺失（同样是 0.20 的差评率，但归不到批）
    defect_unknown = [{"cnt": 30, "neg": 6, "batch_id": None} for _ in range(14)]
    # 小样本高危：3/5 = 60% 差评率，看着最吓人
    tiny = [{"cnt": 5, "neg": 3, "batch_id": "B-2410"}]
    return base, [("Steady-常规窗口", steady),
                  ("Promo-大促周", promo),
                  ("Defect-Batch-Known", defect_known),
                  ("Defect-Batch-Unknown", defect_unknown),
                  ("Tiny-Sample", tiny)]


def main():
    base, windows = build_demo()
    mu, sd, thr = baseline_rule(base)
    c_mu, c_thr = count_rule_for_comparison(base)
    print(f"基线：30 天日均差评率 {mu:.4f}（σ={sd:.4f}）→ 阈值 {thr:.4f}")
    print(f"对照（错误口径）：日均差评条数 {c_mu:.2f}（σ 口径阈值 {c_thr:.2f}）")

    results = {}
    for name, win in windows:
        r = evaluate(name, win, base)
        results[name] = r
        print(f"[{r['verdict']:18s}] {name:22s} n={r['cnt']:>4} neg={r['neg']:>3} "
              f"rate={r['rate']} thr={r['threshold']} batch={r['batch']} "
              f"share={r['batch_share']} {r['reason']} :: {r['action']}")
    holders = sorted(k for k, v in results.items() if v["verdict"] == "HOLD_SHIPMENT")
    print(f"汇总：HOLD_SHIPMENT={holders} "
          f"ALERT_ONLY={sorted(k for k, v in results.items() if v['verdict'] == 'ALERT_ONLY')} "
          f"INSUFFICIENT_SAMPLE={sorted(k for k, v in results.items() if v['verdict'] == 'INSUFFICIENT_SAMPLE')}")

    # —— 断言（都针对本卡规则，能失败）——
    promo = results["Promo-大促周"]
    steady = results["Steady-常规窗口"]
    known = results["Defect-Batch-Known"]
    unknown = results["Defect-Batch-Unknown"]
    tiny = results["Tiny-Sample"]

    # 1) 大促期：按「原始条数」会误触发，按「比率 + 最小样本量」不触发
    promo_daily_neg = sum(r["neg"] for r in dict(windows)["Promo-大促周"]) / 7
    assert promo_daily_neg > c_thr, (promo_daily_neg, c_thr)      # 条数口径确实会报
    assert promo["rate"] == steady["rate"] == 0.06, (promo, steady)
    assert promo["verdict"] == "NORMAL" and steady["verdict"] == "NORMAL", (promo, steady)
    assert promo["cnt"] == 1050 and steady["cnt"] == 700, (promo["cnt"], steady["cnt"])

    # 2) 差评与批次必须能对上：无批次号时判 BATCH_UNKNOWN，不得自动暂停出库
    assert unknown["rate"] == known["rate"] == 0.2000, (unknown, known)
    assert unknown["batch"] is None and unknown["batch_share"] == 0.0, unknown
    assert unknown["reason"] == "BATCH_UNKNOWN", unknown
    assert unknown["verdict"] == "ALERT_ONLY" and unknown["action"].startswith("推供应链预警"), unknown
    assert unknown["moved"] == () and unknown["verdict"] != "HOLD_SHIPMENT", unknown

    # 3) 业务动作分级：只有「比率异常 + 批次可对上」才给 HOLD_SHIPMENT
    assert known["verdict"] == "HOLD_SHIPMENT" and known["batch"] == "B-2409", known
    assert known["batch_share"] == 1.0, known
    assert holders == ["Defect-Batch-Known"], holders
    assert all(v["verdict"] != "HOLD_SHIPMENT" for k, v in results.items() if k != "Defect-Batch-Known")

    # 4) 最小样本量：60% 差评率但 n=5 必须拒判，不能因为比率最高就升级动作
    tiny_rate = 3 / 5
    assert tiny_rate == 0.6 and tiny_rate > known["rate"] > thr, (tiny_rate, known["rate"], thr)
    assert tiny["rate"] is None and tiny["verdict"] == "INSUFFICIENT_SAMPLE", tiny
    assert tiny["action"] == "补数后再判" and tiny["moved"] == (), tiny

    # 5) 阈值与基线由数据算出，不是写死的常数
    assert round(thr, 4) == results["Steady-常规窗口"]["threshold"], thr
    assert 0.05 < thr < 0.20, thr

    print("[✓] Skill-VOC-Triggered-Inventory-Signal 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置**：`[[Skill-VOC-Supply-Chain-Signal-Bridge]]` —— 负责把 VOC 文本信号翻译成供应链可消费的口径（批次、SKU、时间窗），是本卡「批次能不能对上」这一层的数据来源；本卡只在它给定的批次归集口径上判动作。
- **前置**：`[[Skill-Negative-Review-Root-Cause-Analyzer]]` —— 回答「差评到底在骂什么」，本卡接手它的输出后回答「该不该动库存、动哪一批」；两者串起来才是从文本到动作的完整链路。
- **延伸**：`[[Skill-Supplier-Delivery-Quality-Rate-KPI]]` —— 本卡把异常锁到批次后，供应商交付质量率 KPI 承接「是这一批还是这一家供应商系统性变差」的判断。
- **可组合**：`[[Skill-Customer-Complaint-Supply-Root-Cause-KPI]]` —— 本卡给触发，它给归因，组合后能区分「偶发单批缺陷」与「供应商工艺漂移」，决定是隔离一批还是停用一家。
- **可组合**：`[[Skill-Inventory-Write-Down-Impairment]]` —— `HOLD_SHIPMENT` 一旦生效，被拦下的库存立刻变成持有成本与减值风险，由这张卡把「暂停出库」的现金影响算出来，供经营取舍。

## ⑤ 商业价值评估

- **ROI 预估**：按「单品牌 × Amazon 自营 × 单一爆款配件」口径估算，年化收益 ≈ `拦截批次剩余在途件数 × 单件退货处理成本 × 年度命中批次数 + 提前量避免的差评转化损失`。代入场景 A 的实测参数——拦截批次 B-2409 剩余在途 1,200 件、单件退货处理成本约 ¥78（含逆向运费、检测、折价处置）——单次拦截的现金影响约 **¥93,600**；若年度命中 2–3 次，量级在 **¥19 万–28 万**。收益的**全部来源是提前量**（差评率越 0.0868 即锁定，而不是等差评破百），已售出与评分损伤那部分本卡拦不住，不计入。
- **口径与算式说明**：单件退货处理成本按「逆向物流 + 检测人力 + 折价差额」三段相加，未含平台佣金返还与广告重复投放；年度命中次数按「批次缺陷自然发生率 × 年上新批次数」推得，属规划口径；`2σ` 阈值与最小样本量 20 条均为**配置参数**，不是本次实测的行业常数。
- **未验证项**：① 「差评激增 → 同一批次」的因果链在本卡里只用**批次号共现**做了必要条件，没有做抽检或 A/B 验证，共现不等于因果（可能是一批发往同一仓、也可能是同一次物流事故）；② 阈值 0.0868 是从合成基线算出的，真实品牌需用自己的 30 天历史重算并做误报率回溯；③ 单件退货处理成本、自然发生率两个参数未做企业数据核验；④ 本卡不覆盖「差评中被判定为水军/竞品攻击」的情况，那部分会污染分母，需先过评论真实性卡。
- **实施难度**：⭐⭐⭐（判定逻辑本身很轻，工作量全在打通「商品批次号可追溯到评论」这条数据链——跨境平台上评论通常不带批次，需靠订单号或批次出库时间窗回连）
- **优先级**：⭐⭐⭐⭐（母婴品类的质量缺陷一旦成潮，同时打穿评分、转化与退货成本三处，且症状出现时货往往还在途；主动拦截的边际收益高）
- **评估依据**：阈值 0.0868 与基线 0.0620 / σ 0.0124、「按条数」对照口径的 3.17 与 4.83、大促周 1,050 条与常规 700 条同判 NORMAL、两条同为 0.20 差评率的窗口分别落 `HOLD_SHIPMENT` 与 `ALERT_ONLY`、3/5 小样本判 `INSUFFICIENT_SAMPLE`——六项均由 ③ 代码实跑得出（`rc=0`，同块末行打印 `[✓]`）；商业口径部分来自规则与行业惯例，未做企业数据核验。
