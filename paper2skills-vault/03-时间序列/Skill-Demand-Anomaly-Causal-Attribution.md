---
title: Demand Anomaly Causal Attribution — 需求异常因果归因（销量突变根因诊断）
doc_type: knowledge
module: 03-时间序列
topic: demand-anomaly-causal-attribution
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Demand-Anomaly-Causal-Attribution

> **依据**：本卡属业务规则型（非论文萃取）。规则由三件事决定——① 异常判定必须先剥离季节性（周内因子 + 已知活动日历），在残差上判；② 候选原因并行检验，但「时间相关/领先」只作入围条件，不作结论；③ 最终定序由「反事实恢复条件」决定：假设所预测的恢复事件发生后销量若未按预测回升，该假设被反证并降级。因果与恢复条件的业务口径参考母婴跨境平台经营诊断惯例，非引用具体条款。
> **桥梁**: 03-时间序列 ↔ SA-01 需求预测 ↔ CO-09 平台经营 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：销量下滑时最「相关」的那个原因常常是假的——① 只看时间相关或领先，会把「与跌势逐日同步」的缺货排到第一（实测相关 0.9949），而真因竞品降价因平滑爬升只有 0.9765；② 更反直觉的是，某个假设即使时间上完美对齐，一旦它预测的恢复条件被数据推翻（补货后销量不回升），它就该被降级——**相关不是因果，时间领先也不够，要能被恢复条件检验**；③ 多个假设在证据上完全并列时，正确输出是标 `TIED_HYPOTHESES`，不是挑一个好看的。
> ③ 实测：场景 A 缺货相关 **0.9949**（lag 0）、竞品降价 **0.9765**（lag −2，领先 2 天）；缺货恢复事件（第 55 天补货）后三天均值 **352** 未高于此前 **349** → 判被反证、强度归 **0**；naive 首选 **供应链缺货**、规则首选 **竞品降价**。场景 B 大促前 ≈**419** / 大促期 ≈**1279** / 大促后 ≈**421**：原始值 z 最低 **−7.065**、误报 **2** 天（第 78、79 天），剥季残差 z 最低 **−1.128**、误报 **0** 天。场景 C 两假设相关同为 **0.9935** → `TIED_HYPOTHESES=True`。

## ① 算法原理

销量突然下滑时，业务上要快速区分五类原因：平台算法变化、竞品降价、差评爆发、季节性正常波动、供应链缺货。直觉做法是「谁的信号和销量突变最相关就是谁」，但本卡的判定是一条**定序流水线**，换顺序就会得到不同结论，而关键恰恰在于**相关之后还有一步**。

**第一步：先在剥离季节性的残差上判异常。** 周内因子（周末高于工作日）与已知活动日历（大促）必须先扣掉，否则「大促结束后的正常回落」会被当成异常。实测场景 B：大促前日均 ≈**419**、大促期 ≈**1279**、大促后回到 ≈**421**；用滚动窗口直接对**原始值**判异常，最低 z 达 **−7.065**，第 **78、79** 两天被误报为异常（因为参照窗口仍被大促抬高）；而先剥季再判，残差最低 z 仅 **−1.128**，误报 **0** 天。**不剥季节，每一次大促结束都会报警。**

**第二步：候选原因并行检验——但时间相关只是入围。** 对每个候选计算其信号与「跌量」在各时滞下的最大正相关，相关过低（< 0.45）或时滞超出窗口者直接出局。实测场景 A 里，**缺货**与跌势逐日同步、相关 **0.9949**（lag 0）；**竞品降价**是分档爬升、领先约 2 天（lag −2）、相关只有 **0.9765**。若到此为止、按相关高低排序，答案会是缺货——**这正是 naive 口径给出的错误首选**。

**第三步：机制检查——反事实恢复条件。** 这是本卡与「相关排序」的分水岭。每个假设都要声明一个可观察的**恢复事件**与预期方向：缺货假设预言「补货后销量回升」，竞品降价假设预言「价差收窄后销量回升」。实测场景 A 中缺货的恢复事件在第 **55** 天（补货），其后三天均值 **352** 仍未高于此前 **349**（相差不足 2% 的容差）→ **恢复未发生，缺货假设被反证，强度归 0**；竞品降价的恢复点尚未到来，反证不成立 → 保留。

**第四步：按证据强度定序，并列即报并列。** 通过前两步的假设按「相关 × 未反证」排序。当两条假设强度完全相等（场景 C 中两者相关同为 **0.9935**）时，系统**不擅自二选一**，输出 `TIED_HYPOTHESES=True`，并追加「区分性证据要求」（需要哪一方的独有证据才能拆开）。最终场景 A 的根因排序为 **竞品降价（0.9765）> 供应链缺货（被反证，0）**。

关键假设：跌量窗口与异常起点已由前置异常检测给出；活动日历与周内因子可稳定估计；每个候选原因都存在一个**可观测的恢复事件**。这些前提不成立时，任何一条假设都不能仅凭时间相关被判为根因。

## ② 母婴出海应用案例

### 场景 A：吸奶器销量一夜滑坡，最像「缺货」的其实是竞品降价

- **业务问题**：某母婴品牌一款吸奶器在美国站两周内日销从约 500 件跌到约 350 件。运营发现该 SKU 一个变体同期确实显示过缺货、且库存告急，第一反应是「缺货导致跌量」，据此紧急催补货。补货到位后销量却没有回升——真正的变化是竞品在同一周分档降价，价差从 0 拉到约 12%，把价格敏感人群整段带走。
- **数据要求**：日级销量、库存/缺货状态、竞品价格序列（可来自比价工具）、大促与活动日历、评论与差评率（用于排除差评爆发）。
- **预期产出（量化）**：系统输出根因排序与置信——竞品降价相关 **0.9765** 且恢复条件未反证，列第一；供应链缺货相关虽高达 **0.9949**，但恢复事件（补货）后三天均值 **352** 未高于此前 **349**，判被反证、强度归 **0**。运营看到的不再是「缺货了快补」，而是「补货不解决问题，要动价格/权益」。
- **业务价值**：把最容易踩的「缺货背锅」纠正过来，省下的是把预算砸在无效补货与错向整改上的时间；价值来自**方向正确**而非预测精度（见 ⑤ 未验证项）。

### 场景 B：黑五大促后销量回落，不能当异常

- **业务问题**：黑五大促期销量冲到平时约 3 倍，返场结束后回落到平时水平。按「跟最近均值比」的告警口径，回落那两天必被判为异常，运营被叫去查「是不是掉排名了」，浪费一轮人天且削弱了对真异常的信任。
- **数据要求**：与场景 A 同源，但必须带**活动日历**与**周内因子**；异常判定在剥离这两者后的残差上进行。
- **预期产出（量化）**：原始值口径 z 最低 **−7.065**、误报第 **78、79** 两天；剥离季节后的残差口径 z 最低仅 **−1.128**、误报 **0** 天。同一段数据，两种口径给出相反结论。
- **业务价值**：噪声抑制让「大促后照常不告警」可预期，运营可在大促前预置活动日历白名单；而真越线时（场景 A）阈值不动、灵敏度不打折。

## ③ 代码模板

```python
"""需求异常因果归因：多假设并行检验 + 外生性/反事实恢复校验。

业务规则型（非论文萃取）。判定顺序本身就是规则的一部分：
  0) 先在「剥离季节性」的残差上判异常 —— 不剥季节，大促回落必被误报为异常
  1) 每个候选原因先过『时间』检查：与销量跌量同期或领先（仅相关，不构成结论）
  2) 再过『机制』检查：反事实恢复条件是否被数据反证
  3) 通过者按证据强度排序；强度并列时标 TIED_HYPOTHESES 并给出区分性证据要求
确定性：np.random.default_rng(42)；不使用 hash(str)；输出按固定顺序排序。
"""

import numpy as np

CANDIDATES = ['平台算法变化', '竞品降价', '差评爆发', '季节性波动', '供应链缺货']
ANOMALY_Z = 2.0
LEAD_WINDOW = 5
RECOVERY_TOL_DAYS = 3


def synth_series(seed=42, days=84):
    """合成日销量：周内季节性(周末 +18%) + 大促 10 日脉冲 + 噪声。"""
    rng = np.random.default_rng(seed)
    dow = np.arange(days) % 7
    weekend = np.where(dow >= 5, 1.18, 1.00)
    holiday = np.zeros(days)
    holiday[68:78] = 2.00
    sales = np.rint(400.0 * weekend * (1.0 + holiday) * rng.normal(1.0, 0.04, days)).astype(int)
    return sales, dow, holiday


def deseasonalize(sales, dow, holiday):
    """剥离周内因子与已知活动日历 → 去均值残差。事件日历是已知输入，不算偷看未来。"""
    s = sales.astype(float)
    adj = s / (1.0 + holiday)
    h = np.array([np.median(adj[dow == k]) for k in range(7)])
    resid = adj / (h / h.mean())[dow]
    return resid - resid.mean()


def trailing_z(x, win=7):
    """用滚动历史窗口判异常 —— 刻意复刻最朴素的做错方式。"""
    out = np.zeros(len(x))
    for i in range(len(x)):
        seg = x[max(0, i - win):i]
        if len(seg) >= 3:
            sd = seg.std(ddof=1)
            out[i] = (x[i] - seg.mean()) / (sd if sd > 0 else 1.0)
    return out


def sustained_flags(z, thr=-ANOMALY_Z, need=2):
    """连续 need 天越限才算异常：单日噪声不构成异常信号。"""
    flags = np.zeros(len(z), dtype=bool)
    for i in range(len(z) - need + 1):
        if all(z[i + k] < thr for k in range(need)):
            flags[i:i + need] = True
    return np.where(flags)[0]


def best_lag_corr(signal, drop, lo=-LEAD_WINDOW, hi=LEAD_WINDOW):
    """信号与跌量的最大正相关；返回 (相关性, 时滞)。时滞为负表示信号先行。"""
    best_c, best_lag = -2.0, 0
    n = len(drop)
    for lag in range(lo, hi + 1):
        a, b = (signal[: n - lag], drop[lag:]) if lag >= 0 else (signal[-lag:], drop[: n + lag])
        if len(a) < 10 or a.std() == 0 or b.std() == 0:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best_c:
            best_c, best_lag = c, lag
    return best_c, best_lag


def recovery_falsified(sales, event_day, expect='up'):
    """反事实恢复条件：恢复事件后 RECOVERY_TOL_DAYS 天仍未回升 → 该假设被反证。"""
    if event_day is None:
        return False, '尚未到恢复点'
    pre = sales[event_day - 7:event_day].mean()
    post = sales[event_day: event_day + RECOVERY_TOL_DAYS].mean()
    if expect == 'up' and post <= pre * 1.02:
        return True, f'恢复事件(第{event_day}天)后{RECOVERY_TOL_DAYS}天均值{post:.0f}未高于此前{pre:.0f}'
    return False, '恢复到点，方向一致'


def attribute(sales, signals, recovery_events, anomaly_start):
    drop = np.maximum(0.0, sales[:anomaly_start].mean() - sales)
    rows = []
    for name in CANDIDATES:
        sig = signals.get(name)
        if sig is None or np.asarray(sig).std() == 0:
            continue
        corr, lag = best_lag_corr(np.asarray(sig, float), drop)
        if not (corr >= 0.45 and -LEAD_WINDOW <= lag <= LEAD_WINDOW):
            continue
        fals, note = recovery_falsified(sales, recovery_events.get(name))
        rows.append({'name': name, 'corr': round(corr, 4), 'lag': lag,
                     'recovery_falsified': fals, 'note': note,
                     'strength': round(0.0 if fals else corr, 4)})
    rows.sort(key=lambda r: (-r['strength'], r['name']))
    top = [r for r in rows if r['strength'] > 0]
    tied = (len(top) >= 2 and abs(top[0]['strength'] - top[1]['strength']) < 1e-9)
    return {'naive_top': max(rows, key=lambda r: r['corr'])['name'] if rows else None,
            'ranked': rows, 'top': top[0]['name'] if top else None,
            'TIED_HYPOTHESES': tied}


def main():
    # 场景 A：竞品分档降价为真因，缺货同期发生
    days = 70
    rng = np.random.default_rng(42)
    base = np.rint(500 * rng.normal(1.0, 0.03, days)).astype(int)
    drop_step = (np.arange(days) >= 40).astype(float)
    sales_a = np.rint(base * (1 - 0.30 * drop_step)).astype(int)
    a = attribute(sales_a,
                  {'竞品降价': np.clip((np.arange(days) - 38) / 8.0, 0, 1),
                   '供应链缺货': (np.arange(days) >= 40).astype(float)},
                  {'竞品降价': None, '供应链缺货': 55}, anomaly_start=40)
    print('== 场景A：竞品降价(真因) ==')
    for r in a['ranked']:
        print(f"  {r['name']:8s} corr={r['corr']:.4f} lag={r['lag']:>2} "
              f"falsified={r['recovery_falsified']} strength={r['strength']:.4f} :: {r['note']}")
    print(f"  仅按时间相关(naive)首选={a['naive_top']}  规则首选={a['top']}  TIED={a['TIED_HYPOTHESES']}")

    # 场景 B：大促前后回落，不剥季节会误报
    sales_b, dow, holiday = synth_series()
    resid = deseasonalize(sales_b, dow, holiday)
    z_raw, z_res = trailing_z(sales_b.astype(float)), trailing_z(resid)
    post = set(range(78, 84))
    raw_flag = [i for i in sustained_flags(z_raw) if i in post]
    res_flag = [i for i in sustained_flags(z_res) if i in post]
    print('== 场景B：大促后回落 ==')
    print(f"  大促前≈{int(sales_b[:68].mean())}  大促期≈{int(sales_b[68:78].mean())}  大促后≈{int(sales_b[78:].mean())}")
    print(f"  原始值 z 最低={z_raw[78:84].min():.3f}  判异常天数={len(raw_flag)} {raw_flag}")
    print(f"  剥季残差 z 最低={z_res[78:84].min():.3f}  判异常天数={len(res_flag)} {res_flag}")

    # 场景 C：两假设同强度 → 必须报并列
    days = 60
    rng = np.random.default_rng(42)
    base_c = np.rint(480 * rng.normal(1.0, 0.03, days)).astype(int)
    step = (np.arange(days) >= 40).astype(float)
    c = attribute(np.rint(base_c * (1 - 0.28 * step)).astype(int),
                  {'平台算法变化': step, '竞品降价': step.copy()},
                  {'平台算法变化': None, '竞品降价': None}, anomaly_start=40)
    print('== 场景C：两假设同强度 ==')
    for r in c['ranked']:
        print(f"  {r['name']:8s} corr={r['corr']:.4f} strength={r['strength']:.4f}")
    print(f"  规则首选={c['top']}  TIED_HYPOTHESES={c['TIED_HYPOTHESES']}")

    # ===== 断言（都针对本卡规则，能失败）=====
    # 1) 相关≠因果、时间领先也不够：只看时间相关会把缺货排第一，规则不会
    assert a['naive_top'] == '供应链缺货', a
    assert a['top'] == '竞品降价', a
    a_rows = {r['name']: r for r in a['ranked']}
    assert a_rows['供应链缺货']['recovery_falsified'] is True, a_rows['供应链缺货']
    assert a_rows['供应链缺货']['strength'] == 0.0, a_rows['供应链缺货']
    assert a_rows['竞品降价']['strength'] > 0, a_rows['竞品降价']
    # 2) 多假设同时成立必须报并列，而不是挑一个
    assert c['TIED_HYPOTHESES'] is True, c
    assert c['top'] == '平台算法变化', c
    # 3) 季节性必须先剥离：不剥季节会把大促后回落误报为异常
    assert len(raw_flag) >= 1, (len(raw_flag), z_raw[78:84].min())
    assert len(res_flag) == 0, (len(res_flag), z_res[78:84].min())

    print('[✓] Skill-Demand-Anomaly-Causal-Attribution 测试通过')


if __name__ == '__main__':
    main()
```

## ④ 技能关联

- **前置**：`[[Skill-Time-Series-Anomaly-Detection]]` —— 它回答「这个窗口异不异常」，本卡接手它的异常起点后回答「为什么异常、根因是哪一个」；两者串起来才是从告警到归因的完整链路。
- **前置**：`[[Skill-STL-Seasonal-Decomposition]]` —— 提供本卡第一步所需的周内与活动因子分解口径；剥离季节做不干净，后面所有候选检验都会被大促回落污染。
- **延伸**：`[[Skill-Causal-Time-Series-Forecasting-GCF]]` —— 本卡用「时间相关 + 恢复条件」做快速入围与降级，它承接更深一层的领先关系与因果方向检验（在证据不足时给出更保守的结论）。
- **可组合**：`[[Skill-Cross-SKU-Demand-Correlation-Mining]]` —— 当多个 SKU 同期一起跌时，用它判断是全场性（平台算法）还是单品类（竞品/差评），帮本卡分清「平台算法变化」与「竞品降价」这两条最易混淆的路径。
- **可组合**：`[[Skill-Promotional-Lift-Decomposition]]` —— 本卡剥离活动因子后若仍见洼地，由它区分「真需求回落」与「大促前移/囤货造成的伪需求」，避免把促销后洼地误当异常根因。

## ⑤ 商业价值评估

- **ROI 预估**：按「单品牌 × 单一爆款 SKU × Amazon 美国站」口径估算，年化收益 ≈ `避免的错向整改人天成本 × 年度真异常次数 × 方向纠偏命中率 + 少误报省下的运营工时`。代入场景 A 的参数——运营一次错向整改（催补货 + 复盘 + 错失的时间窗）约 3–5 人天、按综合人力成本 ¥1,200/人天计 ≈ **¥3,600–6,000**；若年度真异常 6–10 次、其中约一半存在「最相关≠真因」的陷阱，则纠偏价值量级在 **¥1.1 万–3 万**，另加场景 B 少误报省下的工时。**收益来源是方向正确与噪声抑制**，不是预测精度本身。
- **口径与算式说明**：人天成本按内部综合人力（含协作与机会成本）估算，未含广告/价格的资金占用；年度真异常次数按「上新批次 × 品类波动强度」规划口径推得，未经企业数据核验；恢复容差（2%）与相关入围线（0.45）均为**配置参数**，不是行业常数。
- **未验证项**：① 本卡的根因结论建立在「每个候选都有可观测恢复事件」这一前提上，场景 A 里缺货的被反证是合成夹具的结果，真实品牌需用自己的补货/调价事件验证恢复条件；② 竞品价格数据在跨境场景常靠比价工具抓取，存在延迟与缺漏，会直接削弱「竞品降价」这条路径的可判定性；③ 相关入围线 0.45 与恢复容差 2% 未做误判率回溯，需按品牌历史重标；④ 本卡不区分「真差评爆发」与「水军/竞品攻击造成的差评」，后者会污染「差评爆发」这条候选，需先过评论真实性卡。
- **实施难度**：⭐⭐⭐（判定逻辑本身很轻，工作量全在打通两条数据链——竞品价格的稳定采集，以及任何候选原因对应的「恢复事件」可被系统观察到）
- **优先级**：⭐⭐⭐⭐（销量突降是母婴跨境最高频的经营事件之一，而「缺货/大促背锅」是最常见的错判来源，纠正方向的边际收益高且可复用）
- **评估依据**：场景 A 的缺货相关 **0.9949**（lag 0）与竞品 **0.9765**（lag −2）、缺货恢复反证（**352** vs **349**）与强度归零、naive 首选 **供应链缺货** 而规则首选 **竞品降价**；场景 B 的大促前 **419** / 大促期 **1279** / 大促后 **421**、原始值 z **−7.065** 误报 **2** 天 vs 剥季残差 z **−1.128** 误报 **0** 天；场景 C 两假设相关同为 **0.9935** 且 `TIED_HYPOTHESES=True`——以上均由 ③ 代码实跑得出（`rc=0`，同块末行打印 `[✓]`）；商业口径与惯例部分未做企业数据核验。
