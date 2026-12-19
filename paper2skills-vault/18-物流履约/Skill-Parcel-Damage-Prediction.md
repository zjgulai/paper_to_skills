---
title: 包裹破损预测 — 高分模型不等于预警有用
doc_type: knowledge
module: 18-物流履约
topic: parcel-damage-prediction
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 包裹破损预测 — 先定经济阈值，再谈预警

> **依据**: 破损是可主动干预的履约损失，拦截时机在到货之前；本卡把「模型打分」收紧为「有预算约束、可复核的干预名单」。
> **桥梁**: 18-物流履约 ↔ SA-08 履约执行 ↔ OL-09 争议处置 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：③ 实测 AUC **0.7902**（有区分度），但默认阈值 0.5 只召回 **5.41%** 的破损——
> 高 AUC 下漏掉九成以上破损是常态，因为极不平衡事件的预测概率整体偏低（测试集最高概率仅 **0.6793**）。
> 按 AUC（Youden）挑的阈值 **0.0688** 与按「每拦截一单成本 ¥3 vs 漏放一单损失 ¥120」挑的经济阈值 **0.0335** 不是同一个；
> 600 单测试集上默认 0.5 口径总成本 **4206 元**、Youden 口径 **1701 元**、经济口径 **1347 元**。
> **③ 实测**：轨迹缺失的包裹走保守分支 `UNKNOWN_TRAJECTORY`（人工复检），**不给低风险分**；
> 主动联系名单受预算上限约束（25 单），按期望损失降序取舍。

---

## ① 算法原理

破损预测融合两类信号：①物流轨迹异常（中转次数、异常时长）；②包装质量特征（包装方式、重量体积比）。
做法分三步：**打分 → 定阈 → 预算约束干预**，每一步都有各自的坑。

**第一步打分**：用 `sklearn.ensemble.GradientBoostingClassifier` 在轨迹与包装四维特征上拟合破损概率，
输出**校准后的概率**（不是分类标签），因为后面要按期望损失排序，标签会丢掉序信息。
③ 实测训练集/测试集按 7:3 分层切分（`random_state=42`），测试集 600 单、破损 37 单（**6.2%**），
AUC **0.7902**，测试集内的最高预测概率只有 **0.6793**。

**第二步定阈（关键）**：破损是**极不平衡事件**，这在阈值上体现得最狠。
默认阈值 0.5 下，测试集只有 **5.41%** 的破损被拦下——也就是说 AUC 接近 0.8 的模型，
用默认阈值仍然漏掉 **94.6%** 的破损。按 AUC 的 Youden 点（max TPR−FPR）取阈值是 **0.0688**，
召回升到 **72.97%**；但「召回高」不等于「划算」。把决策成本写出来：
拦截一单花 `c_int = ¥3`（主动联系/复检的人力与补偿），漏放一单破损损失 `loss = ¥120`（货值+退换+运费），
目标是最小化 `总成本 = c_int × 被拦单数 + loss × 漏放破损单数`。
逐阈值枚举后经济最优阈值是 **0.0335**（比 Youden 更低，因为 `loss >> c_int`，多拦比漏放便宜），
对应总成本 **1347 元**，低于 Youden 口径的 **1701 元**，更远低于默认 0.5 口径的 **4206 元**。
**这就是本卡的核心断言：阈值是政策参数，不是统计结论。**

**第三步预算约束干预**：主动联系本身有成本、有人力上限，所以不是「有风险就全联系」。
把已打分包裹按 `期望损失 = p_damage × loss` 降序排列，取前 `BUDGET = 25` 单进主动联系名单，
其余进 `dropped`。③ 实测 200 单输入下，主动联系恰好 25 单、进 dropped 175 单，
且名单内期望损失严格非升——**预算上限把成本封顶（25 × ¥3 = ¥75/批），同时保住期望损失最高的一批**。

**轨迹缺失的处置**：`transit_hops` 为 `None`（承运商网关故障、转运商未回传）时，
**不补 0、不判低风险**，而是直接落保守分支 `UNKNOWN_TRAJECTORY` 并强制人工复检。
理由：缺轨迹的包裹在特征空间里没有坐标，任何「低风险」结论都是把缺失当正常，方向恰好是错的那一边。

---

## ② 母婴出海应用案例

### 场景 A：大促后高货值大件破损投诉集中，客服被动赔付

**痛点**：婴儿床、餐椅、推车这类大件在旺季走多段跨境中转，破损集中在投诉发生之后才被发现，
客服只能被动退换赔；而主动联系的人力有限，全量联系又会把成本推到不可接受。

**做法**：用轨迹异常 + 包装质量特征打分，再按「拦截成本 vs 漏放损失」定经济阈值，
最后把主动联系名单压在预算上限内、按期望损失排序。
高货值的加强包装件会被自动降权（③ 里 `reinforced` 特征系数为负），避免对本来就稳的件做无效联系。

**量化产出**：
- 阈值从默认 0.5 改到经济最优，③ 实测测试集 600 单总成本 **4206 → 1347 元**，差 **2859 元/600 单 = 4.77 元/单**；
- 主动联系成本封顶 **25 单 × ¥3 = ¥75/批**，名单只放期望损失最高的包裹；
- 漏放损失按 ¥120/单计，经济口径相当于把「每漏放一单」的代价显式写进阈值，而不是靠召回率调参。

### 场景 B：轨迹缺失的包裹不能当正常件放行

**痛点**：承运商网关故障或转运商未回传时，一批包裹的轨迹字段是空的。
系统若把缺失补成 0 或按「无异常」处理，这批包裹会被判低风险、直接放行——
而它们恰恰是最需要人工确认的一批（转运环节出问题的概率并不低）。

**做法**：`transit_hops is None` 一律落 `UNKNOWN_TRAJECTORY`，不进模型打分、不进主动联系名单，
直接走保守的人工复检分支。③ 实测 5 条输入里 2 条缺轨迹（S01/S05），全部进保守分支，
且都不出现在模型打分结果中（`n_scored == 3`）。

**量化产出**：
- 保守分支的代价是人工复检成本，收益是把「缺轨迹件」从静默放行里捞出来；
- 与场景 A 的主动联系名单**互不挤占**：缺轨迹件单独成列，不会被预算上限挤掉，
  也不会因为「没有模型分数」被当作低风险跳过。

---

## ③ 代码模板

```python
"""包裹破损预测：把「高风险包裹」变成有预算约束、可复核的干预名单。

三条真实坑：
  1) AUC 高不等于预警有用。破损是极不平衡事件，GBM 的预测概率整体偏低，
     默认阈值 0.5 会漏掉绝大部分破损；按 Youden(AUC) 选的阈值与
     按「每拦截一单成本 vs 漏放一单损失」选的经济阈值不是同一个。
  2) 轨迹缺失不能当「正常」：缺中转次数就退回保守分支（人工复检），而不是给低风险分。
  3) 主动联系有成本：干预名单受预算上限约束，按期望损失排序取舍，不是有风险就全联系。
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

RNG = np.random.default_rng(42)
C_INTERVENE = 3.0     # 每拦截一单成本（主动联系/复检的人力与补偿）
LOSS_DAMAGE = 120.0   # 漏放一单破损的货值+退换+运费损失
BUDGET = 25           # 单批主动联系预算上限（单数）


def make_dataset(n=2000, rng=RNG):
    hops = rng.integers(1, 7, n).astype(float)          # 中转次数 1..6
    anom = np.round(rng.gamma(2.0, 8.0, n), 2)          # 轨迹异常时长（小时）
    reinforced = (rng.random(n) < 0.35).astype(float)   # 1=加强包装
    wvr = np.round(rng.lognormal(3.0, 0.5, n), 3)       # 重量体积比 kg/m3
    score = (0.55 * hops + 0.055 * anom - 1.15 * reinforced
             + 0.55 * (np.log(wvr) - 3.0))
    p_true = 1.0 / (1.0 + np.exp(-(score - 5.9)))
    y = (rng.random(n) < p_true).astype(int)
    X = np.column_stack([hops, anom, reinforced, wvr])
    return X, y


def fit_model(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30,
                                          random_state=42, stratify=y)
    clf = GradientBoostingClassifier(n_estimators=60, max_depth=2,
                                     learning_rate=0.08, random_state=42)
    clf.fit(Xtr, ytr)
    return clf, Xtr, Xte, yte


def cost_at(y_true, p, t, c_int, loss):
    flag = p >= t
    return c_int * int(flag.sum()) + loss * int(((y_true == 1) & (~flag)).sum())


def youden_threshold(y_true, p):
    fpr, tpr, thr = roc_curve(y_true, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def econ_threshold(y_true, p, c_int, loss):
    cand = np.unique(np.round(p, 6))
    best_t, best_cost = 1.0, None
    for t in cand:
        c = cost_at(y_true, p, t, c_int, loss)
        if best_cost is None or c < best_cost:
            best_cost, best_t = c, float(t)
    return best_t, best_cost


def eval_thresholds():
    X, y = make_dataset()
    clf, Xtr, Xte, yte = fit_model(X, y)
    p = clf.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, p)
    t_you = youden_threshold(yte, p)
    t_eco, cost_eco = econ_threshold(yte, p, C_INTERVENE, LOSS_DAMAGE)
    # 默认阈值 0.5 下的破损召回
    recall_050 = (int(((yte == 1) & (p >= 0.5)).sum()) /
                  max(1, int((yte == 1).sum())))
    flag_you = p >= t_you
    recall_you = (int(((yte == 1) & flag_you).sum()) /
                  max(1, int((yte == 1).sum())))
    cost_you = cost_at(yte, p, t_you, C_INTERVENE, LOSS_DAMAGE)
    cost_050 = cost_at(yte, p, 0.5, C_INTERVENE, LOSS_DAMAGE)
    return {"auc": round(float(auc), 4), "n_test": int(len(yte)),
            "n_damage": int((yte == 1).sum()), "p_max": round(float(p.max()), 4),
            "t_youden": round(t_you, 4), "t_econ": round(t_eco, 4),
            "recall_050": round(recall_050, 4), "recall_youden": round(recall_you, 4),
            "cost_youden": round(cost_you, 1), "cost_econ": round(cost_eco, 1),
            "cost_050": round(cost_050, 1)}


def screen(records, model, c_int=C_INTERVENE, loss=LOSS_DAMAGE, budget=BUDGET):
    scored, unknown = [], []
    for rec in records:
        if rec.get("transit_hops") is None:
            unknown.append(rec)
            continue
        x = np.array([[rec["transit_hops"], rec["anomaly_hours"],
                       float(rec["pack_reinforced"]), rec["weight_vol_ratio"]]])
        pr = float(model.predict_proba(x)[0, 1])
        scored.append({**rec, "p_damage": round(pr, 6),
                       "expected_loss": round(pr * loss, 2)})
    ranked = sorted(scored, key=lambda r: (-r["expected_loss"], r["shipment_id"]))
    contacted = ranked[:budget]
    dropped = ranked[budget:]
    conservative = [dict(r, status="UNKNOWN_TRAJECTORY", action="人工复检") for r in unknown]
    return {"contacted": contacted, "dropped": dropped,
            "conservative": conservative, "n_scored": len(scored)}


def run_demo():
    m = eval_thresholds()
    assert m["auc"] > 0.70, m                       # 模型确实有区分度
    assert m["n_damage"] / m["n_test"] < 0.12, m    # 破损是极不平衡事件
    # 默认阈值 0.5：高 AUC 下依然漏掉绝大部分破损
    assert m["recall_050"] < 0.5, m
    # AUC(Youden) 阈值与经济最优阈值不同，且经济口径总成本更低
    assert m["t_youden"] != m["t_econ"], m
    assert m["cost_econ"] < m["cost_youden"], m
    # 经济口径会放宽到更低阈值以多拦（LOSS_DAMAGE >> C_INTERVENE）
    assert m["t_econ"] < m["t_youden"], m
    assert m["cost_econ"] < m["cost_050"], m

    X, y = make_dataset()
    clf, _, _, _ = fit_model(X, y)
    recs = [
        {"shipment_id": "S03", "transit_hops": 6, "anomaly_hours": 40.0,
         "pack_reinforced": False, "weight_vol_ratio": 55.0},
        {"shipment_id": "S01", "transit_hops": None, "anomaly_hours": 12.0,
         "pack_reinforced": False, "weight_vol_ratio": 30.0},
        {"shipment_id": "S02", "transit_hops": 2, "anomaly_hours": 3.0,
         "pack_reinforced": True, "weight_vol_ratio": 18.0},
        {"shipment_id": "S05", "transit_hops": None, "anomaly_hours": 0.0,
         "pack_reinforced": True, "weight_vol_ratio": 25.0},
        {"shipment_id": "S04", "transit_hops": 5, "anomaly_hours": 30.0,
         "pack_reinforced": False, "weight_vol_ratio": 48.0},
    ]
    out = screen(recs, clf, budget=1)
    # 轨迹缺失 → 保守分支，绝不给低风险
    assert [r["shipment_id"] for r in out["conservative"]] == ["S01", "S05"], out
    assert all(r["status"] == "UNKNOWN_TRAJECTORY" for r in out["conservative"])
    assert all(r["action"] == "人工复检" for r in out["conservative"])
    # 缺轨迹的包裹不进入模型打分与主动联系名单
    assert out["n_scored"] == 3
    assert all(r["shipment_id"] not in ("S01", "S05") for r in out["contacted"])
    # 预算上限：只联系期望损失最高的 1 单，其余进入 dropped
    assert len(out["contacted"]) <= 1 and len(out["dropped"]) >= 1, out
    assert [r["shipment_id"] for r in out["contacted"]] == ["S03"], out
    assert out["contacted"][0]["expected_loss"] >= out["dropped"][0]["expected_loss"]

    big = [{"shipment_id": "B%03d" % i, "transit_hops": int(1 + i % 6),
            "anomaly_hours": float(2 * i % 45), "pack_reinforced": bool(i % 3 == 0),
            "weight_vol_ratio": float(15 + (i * 7) % 50)} for i in range(200)]
    out2 = screen(big, clf, budget=25)
    assert len(out2["contacted"]) == 25, len(out2["contacted"])
    el = [r["expected_loss"] for r in out2["contacted"]]
    assert el == sorted(el, reverse=True), el
    assert len(out2["dropped"]) == 175, len(out2["dropped"])

    print("[metrics] AUC=%.4f 测试集=%d 破损=%d 最高概率=%.4f"
          % (m["auc"], m["n_test"], m["n_damage"], m["p_max"]))
    print("[threshold] Youden=%.4f 经济最优=%.4f 默认0.5召回=%.4f Youden召回=%.4f"
          % (m["t_youden"], m["t_econ"], m["recall_050"], m["recall_youden"]))
    print("[cost] 默认0.5=%.1f Youden=%.1f 经济最优=%.1f（元）"
          % (m["cost_050"], m["cost_youden"], m["cost_econ"]))
    print("[screen] 打分=%d 主动联系=%d 入保守分支(轨迹缺失)=%d"
          % (out2["n_scored"], len(out2["contacted"]), len(out["conservative"])))
    print("[✓] Skill-Parcel-Damage-Prediction 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Multicarrier-Parcel-Tracking-Fusion]]（中转次数与异常时长来自多承运商轨迹融合；轨迹缺口正是本卡保守分支的触发条件）
- **可组合**：[[Skill-Smart-Packaging-Optimizer]]（包装方式与重量体积比既是特征也是可干预杠杆，优化包装直接压低破损概率）
- **延伸**：[[Skill-Predictive-Returns-Management]]（预测到高风险后接退货与逆向物流的处置安排）
- **可组合**：[[Skill-Returns-Quality-Grading-Engine]]（到货后破损定级与责任判定，为阈值口径提供真实损失数据）
- **延伸**：[[Skill-Logistics-Fraud-Detection]]（同一批轨迹在虚假签收与理赔欺诈侧另有用途）

---

## ⑤ 商业价值评估

- **ROI 算式与口径**：
  - 决策成本口径：`c_int = ¥3/单`（主动联系/复检），`loss = ¥120/单`（漏放破损的货值+退换+运费）；
  - 阈值收益（③ 实测，夹具口径）：测试集 600 单默认 0.5 总成本 `4206 元` → 经济阈值 `1347 元`，
    差 `4206 − 1347 = 2859 元`，折 `2859 / 600 = 4.77 元/单`；
  - 预算封顶：`25 单 × ¥3 = ¥75/批` 的主动联系成本上限，名单按期望损失降序；
  - 若真实破损率与夹具同量级（约 6%），3 万单/月约合 `4.77 × 30000 ≈ ¥14.3 万/月`；
- **未验证项**：
  - 夹具破损率 **6.2%** 明显高于母婴跨境常见水平（约 0.5%~2%），**增益不可按线性外推**——
    破损率变化会同时改变经济最优阈值，`4.77 元/单` 是**对照值不是承诺**；
  - `c_int`、`loss`、破损率、货值均为假设值，**未接入真实承运商理赔与退换数据**；
  - 「主动联系」的缓解率（能把损失降到多少）未建模，本卡只算到「拦截名单」这一层；
  - 四维特征能否在真实轨迹上稳定获得，取决于承运商回传口径；轨迹缺失比例与成因未实测。
- **实施难度**：⭐⭐⭐☆☆（模型与阈值逻辑简单，难在成本参数标定、承运商轨迹口径与缺失率治理）
- **优先级**：⭐⭐⭐⭐☆（破损是可提前干预的确定性损失，且「经济阈值 + 预算约束 + 缺失保守分支」三件可直接落地）
- **评估依据**：③ 实测阈值与成本对照（AUC 0.7902 / 默认 0.5 召回 5.41% / 经济阈值 0.0335 / 成本 4206→1347 元）、
  预算约束名单非升序校验、轨迹缺失走 `UNKNOWN_TRAJECTORY` 保守分支；成本与损失参数为假设值，待真实数据替换。
