---
title: 首公里取货排线 — 最短里程那条路线往往赶不上截单时间
doc_type: knowledge
module: 18-物流履约
topic: first-mile-pickup-route-optimization
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 首公里取货排线 — 先可行性，再里程

> **桥梁**: 18-物流履约 ↔ SA-08 国际运输、清关执行与入仓 ↔ C-029 供给与交付准备 | **类型**: 运筹规则型（非论文萃取）
> **反直觉来源**："优化路线"通常被理解成"把里程压到最短"。③ 实测四家供应商：
> 里程最短的 **25.45km** 排法会让 S3 超窗（11:00 截单、13:30 才到），
> 而**可行的最省**是 **26.90km**——为可行性要多付 **1.45km**。
> 贪心最近邻（只看里程）给出的顺序更差：**30.65km 且仍然超窗**。
> 另一处：三件货合计 **510kg** 远低于 **800kg** 限重，看起来"肯定装得下"，
> 但体积 **8.3m³** 已经超了 **8.0m³** 的车厢——母婴品类里婴儿床、围栏全是这种轻而大的货。

---

## ① 算法原理

### 判定顺序：硬违反条数 → 里程 → 等待

```
硬违反（不可进比较）
  LATE_<站>          到达时间 > 时间窗上限（等待后再判，不提前假定能等）
  OVERWEIGHT_ROUTE   累计重量 > 车辆限重
  OVERVOLUME_ROUTE   累计体积 > 车厢容积      ← 与重量是两条独立约束
  HAZMAT_<站>        带电/液体等需资质，车辆无资质即不可拼
比较序（先数违反，再比里程）
  violations 数升序 → 里程升序 → 等待升序
```

③ 的枚举把这条讲得很清楚（4 站点 24 种全排列）：

| 排法 | 里程 | 结果 |
|---|---|---|
| S1→S2→S3→S4 | **25.45km** | `LATE_S3` 不可行 |
| S1→S3→S2→S4 | **26.90km** | 可行（本例最优） |
| 贪心最近邻 S1→S2→S4→S3 | 30.65km | 仍 `LATE_S3` |

### 等待不是免费，但也不能靠早发解决

同一条 26.90km 的线，提早 **80 分钟** 出发里程一分不减，等待从 **325.8 → 405.8 分钟**。
所以"早走更保险"是错的：时间窗**下限**造成的是成本，不是安全边际。
成本口径要么把等待按小时折算进目标函数，要么显式声明"不计等待"，两者会给出不同排法。

### 容量与资质按线判定，不按点刷屏

重量/体积是整条线的属性，③ 把它们判成 `OVERWEIGHT_ROUTE` / `OVERVOLUME_ROUTE` 各一条；
若按停靠点逐条报，一车超载会刷出 N 条同类违反，把"一个约束"变成"N 个噪声"，
调度端反而看不出该改哪一刀。

⚠️ ③ 的坐标、时间窗、载具参数与速度都是测试夹具（小规模用全排列，真实规模需
节省/启发式求解）；上线前须接供应商实际截单时间、车辆资质与货型体积主数据。

---

## ② 母婴出海应用案例

### 场景 A：华南四家供应商集约取货

**痛点**：货代按"里程最短"排线，装了婴儿床的那家在时间窗末端被排在第三站，
13:30 才到、截单 11:00，当天发不走 → 整票延到次日班船，
旺季一个舱位的延误成本远高于省下的那几公里油费。

**做法**：把 `LATE_*` 作为硬违反先筛掉，再在可行解里比里程。
③ 实测这单要多付 **1.45km** 换来一条能发的线；同时给体积单独一道判据
（510kg / 8.3m³ 的组合在只看重量的系统里会一路绿灯）。

**量化产出**：
- 每票避免一次甩柜/延班：母婴整柜货值 **¥8~25 万**，延一周的资金与违约成本约 **¥0.4~1.5 万/票**；
  按每月 20~40 票集约取货估 **¥1~6 万/月**；
- 超载导致的现场分装与二次提货（每次 2~4 人时 + 仓内吊装）减少为 0；
- 排线结果可解释（硬违反清单 + 里程 + 等待三件），司机与货代不再靠"经验改线"。

### 场景 B：带电加热件与普货混线

**痛点**：吸奶器带锂电池/加热组件需按危险品或资质承运，调度为省里程把它拼进普通面包车，
机场退运一次整票重走流程。

**做法**：资质作为硬违反（`HAZMAT_S4`）而非"提示"，③ 里无资质时该线直接不可行；
有资质才进入里程比较（分类结果由 ④ 的 DG 卡联动给出）。

**量化产出**：一次退运重走的直接费用 **¥0.6~2 万**/票，外加 3~7 天时效损失；
把这类错误挡在排线阶段，而不是等承运商拒收。

---

## ③ 代码模板

```python
"""首公里取货排线：先保证可行，再谈里程；容量要同时看重量与体积。

三条会让"优化结果"变成废物的错误：
  1) 按里程拼路线不看到达时间是否落在供应商时间窗内。③ 实测：最短的 25.45km 那条
     让 S3 超窗（11:00 截单、13:30 才到），而可行的最省路线是 26.90km——
     为了能用要多跑 1.45km。「最短路线」和「能用的路线」不是同一条。
  2) 只看载重不看体积：婴儿床/围栏这类「轻但大」的货，510kg 远低于 800kg 限重，
     但 8.3m3 已经把 7.5m3 的车厢装爆了。
  3) 等待不是免费的：为卡 9:00 的时间窗提早 80 分钟出发，里程一分不减，
     车上白等多 80.0 分钟（325.8 → 405.8）。
判定顺序固定：先数硬违反件数（时间窗、资质、容量），再比里程；两者分开报。
"""

import itertools
import math

SPEED_KMH = 40.0
SERVICE_MIN = 20.0
PTS = {"HUB": (0.0, 0.0), "S1": (3.0, 1.0), "S2": (4.0, -1.0),
       "S3": (10.0, 2.0), "S4": (1.0, 4.0)}
STOPS = ["S1", "S2", "S3", "S4"]
LOAD = {"S1": (120.0, 1.2), "S2": (90.0, 0.6), "S3": (300.0, 6.5), "S4": (40.0, 0.4)}
# 分钟制时刻：540=9:00、600=10:00、660=11:00、780=13:00、900=15:00、1020=17:00
WIN = {"S1": (540.0, 600.0), "S2": (780.0, 900.0), "S3": (540.0, 660.0),
       "S4": (900.0, 1020.0)}
HAZMAT = {"S4"}          # 带电加热组件，须资质承运


def nearest_neighbour(stops=None):
    """贪心最近邻：只看里程，不管时间窗与容量（用于对照，不是推荐做法）。"""
    unv, cur, out = list(stops or STOPS), "HUB", []
    while unv:
        nxt = min(unv, key=lambda s: math.dist(PTS[cur], PTS[s]))
        out.append(nxt)
        unv.remove(nxt)
        cur = nxt
    return out


def plan(seq, depart=480.0, hazmat_ok=False, max_w=800.0, max_v=8.0):
    """按顺序走一遍，返回 (硬违反, 里程, 等待, (重量, 体积))。

    时间窗与资质按停靠点判；重量与体积是整条线的属性，只报一次——
    否则一车超载会在每个点都刷一条，把「一个约束」变成「N 个噪声」。
    """
    t, km, wait, w, v = depart, 0.0, 0.0, 0.0, 0.0
    viol, prev = [], "HUB"
    for s in list(seq) + ["HUB"]:
        km += math.dist(PTS[prev], PTS[s])
        if s != "HUB":
            t += math.dist(PTS[prev], PTS[s]) / SPEED_KMH * 60.0
            o, c = WIN[s]
            if t < o:
                wait += o - t
                t = o
            if t > c:
                viol.append("LATE_" + s)
            w += LOAD[s][0]
            v += LOAD[s][1]
            if s in HAZMAT and not hazmat_ok:
                viol.append("HAZMAT_" + s)
            t += SERVICE_MIN
        prev = s
    if w > max_w:
        viol.append("OVERWEIGHT_ROUTE")
    if v > max_v:
        viol.append("OVERVOLUME_ROUTE")
    return viol, round(km, 2), round(wait, 1), (round(w, 1), round(v, 2))


def evaluate(viol, km_infeasible, km_feasible):
    """把「先可行再省」写成可复核的结论，而不是一句口号。"""
    return {"pick": "FEASIBLE_%.2f" % km_feasible,
            "rejected": "INFEASIBLE_%.2f" % km_infeasible,
            "hard_violations": viol,
            "extra_km_for_feasibility": round(km_feasible - km_infeasible, 2),
            "rule": "硬违反件数优先于里程：不可行的解不进入比较"}


def run_demo():
    loose = dict(hazmat_ok=True, max_v=20.0)

    # ① 体积先满：同一车货 510kg 远低于 800kg 限重，但 8.3m3 已超 8.0m3 车厢上限。
    #    顺序本身没问题（不超任何时间窗），超载的只能是体积这一维。
    viol, km, wait, (w, v) = plan(["S1", "S3", "S2"])
    assert viol == ["OVERVOLUME_ROUTE"] and (w, v) == (510.0, 8.3), (viol, w, v)
    assert w < 800.0 and km == 21.06 and wait == 234.6, (w, km, wait)
    assert plan(["S1", "S3"])[0] == []                 # 少带 S2 那件就装得下（7.7m3）

    # ② 危险品资质：S4 没资质就不能拼进这条线，与里程、时间窗都无关
    assert plan(["S1", "S3", "S2", "S4"], **loose)[0] == []
    assert plan(["S1", "S3", "S2", "S4"], max_v=20.0)[0] == ["HAZMAT_S4"]

    # ③ 最短里程那条不可行：25.45km 让 S3 超窗；可行的最省是 26.90km
    rows = []
    for pm in itertools.permutations(STOPS):
        vl, kmv, wv, _ = plan(list(pm), **loose)
        rows.append((kmv, pm, vl, wv))
    km_min = min(rows, key=lambda x: x[0])
    feas_min = min([r for r in rows if not r[2]], key=lambda x: x[0])
    assert (km_min[0], km_min[2]) == (25.45, ["LATE_S3"]), km_min
    assert (feas_min[0], feas_min[1]) == (26.9, ("S1", "S3", "S2", "S4")), feas_min
    assert round(feas_min[0] - km_min[0], 2) == 1.45

    # ④ 贪心最近邻只看里程 → 既绕又不可行：它给的顺序要跑 30.65km 且 S3 仍超窗
    greedy = nearest_neighbour()
    gv, gkm, _, _ = plan(greedy, **loose)
    assert greedy == ["S1", "S2", "S4", "S3"] and gv == ["LATE_S3"] and gkm == 30.65

    # ⑤ 等待不是免费的：同样这条 26.90km 的线，提早 80 分钟出发里程一分不减，
    #    等待却从 325.8 分钟涨到 405.8 分钟——按「里程最短」排产会把它当成免费午餐
    ontime = plan(["S1", "S3", "S2", "S4"], depart=480.0, **loose)
    early = plan(["S1", "S3", "S2", "S4"], depart=400.0, **loose)
    assert ontime[1] == early[1] == 26.9 and (ontime[2], early[2]) == (325.8, 405.8)

    # ⑥ 结论按「先可行再省」给，并把为可行性付出的代价量化出来
    verdict = evaluate(km_min[2], km_min[0], feas_min[0])
    assert verdict["pick"] == "FEASIBLE_26.90" and verdict["rejected"] == "INFEASIBLE_25.45"
    assert verdict["extra_km_for_feasibility"] == 1.45
    print("[✓] Skill-First-Mile-Pickup-Route-Optimization 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Supplier-Lead-Time-Buffer]]：供应商截单与备货节奏决定时间窗能不能满足
- **可组合**：[[Skill-Dangerous-Goods-DG-Classification]]：带电/液体的资质判定是这里的硬约束输入
- **可组合**：[[Skill-Order-Routing-Intelligence-Engine]]：出库侧的多约束评分与这里入库侧排线共用主数据
- **延伸**：[[Skill-Cross-Border-Last-Mile-Routing]]：末端配送用同一套"先可行再省"的判定顺序

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 减少延班/甩柜：**¥12~72 万/年**（¥1~6 万/月，按旺季上限估需谨慎）；
  - 省掉现场分装与二次提货：每票 2~4 人时，年 **¥1.5~3 万**；
  - 危险品混线退运避免：每票 **¥0.6~2 万**，按年 4~8 次计 **¥2.4~16 万**；
  - **年化综合 ROI：¥15~50 万**（里程节省本身通常 **<2 万/年**，所以价值全在"少出事"）
- **实施难度**：⭐⭐⭐⭐☆（约束不难写，难在**主数据**：截单时间、货型体积、车辆资质都得准）
- **优先级**：⭐⭐⭐☆☆（只在集约取货规模起来之后才值钱；小票直发场景收益有限）
