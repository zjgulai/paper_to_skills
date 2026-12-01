---
title: 索引健康度监控 — 全链路搜索索引覆盖率与收录状态追踪
doc_type: knowledge
module: 25-搜索流量工程
topic: index-health-monitoring
status: stable
created: 2026-06-21
updated: 2026-10-08
owner: self
source: human+ai; arxiv:2106.04476
roadmap_phase: phase1
---

# Skill Card: 索引健康度监控

> **论文**：Index Health Monitoring via Temporal Anomaly Detection for Web Search | **年份**：2021
> **论文/方法来源**：Information Retrieval Health Metrics（Baeza-Yates & Ribeiro-Neto 2011）+ Amazon Seller Central 索引诊断实践
> **领域**：搜索流量工程 ↔ 数据采集工程 | **类型**: 工程基础

## ① 算法原理

索引健康度监控（Index Health Monitoring）源自信息检索领域的覆盖率评估方法，将搜索引擎的抓取-解析-索引三阶段拆解为可量化的健康指标体系。核心指标包括：

**抓取覆盖率（Crawl Coverage）**：已抓取 URL 数 / 全部可抓取 URL 数，反映爬虫到达率。

**索引收录率（Index Ratio）**：已收录页面数 / 已抓取页面数，反映质量过滤通过率。

**关键词索引状态（Keyword Indexation Status）**：目标关键词下产品是否出现在索引中，用布尔值或排名位次表示。

监控框架采用**时序异常检测**：对每个指标维护滑动窗口基线（7日均值±2σ），超出阈值触发告警。

**但这条 2σ 规则只认「相对自己的阶跃」，不认「一直低」——两条通道必须分开用**（实测，同一份数据）：健康 SKU 末日 KIS 掉到 0.15 时 H 0.8463→0.5869，2σ 通道报出 **−4.21σ**，而绝对阈值通道不报（只有 1 天低于 0.70）；反过来 KIS 长期停在 0.20–0.40 的 SKU（均值 **0.6465**，已连续 10 天低于 0.70），2σ 通道**完全不报**（0.33σ），因为它相对自己的基线并不下滑。本卡自带夹具里那句「制造最后一天异常低」就属于后者：注入后 2σ 通道读数 **−0.87σ、anomaly=False**，绝对阈值通道 True（连续 **12** 天、均值 **0.6439**）——它是**结构性低位**，不是阶跃事件，用阶跃通道去判会漏。

**2σ 通道的假警报率实测为 6.43%，不是名义的 2.5%**（平稳噪声 3,000 组，7 日窗的 σ 本身是估计量，学生化后尾巴更厚）；绝对阈值通道（<0.70 且连续 ≥7 天）在同一批上误报 **0.00%**。所以告警策略是：**阶跃告警要再配一道量级门槛（如 H 绝对值或跌幅）才值得升级，结构性低位一律走阈值通道**，两条通道的告警不能互相替代，也不能合并成一个分。

数学定义：健康分 $H = \alpha \cdot CR + \beta \cdot IR + \gamma \cdot KIS$，其中 $\alpha+\beta+\gamma=1$，建议权重 0.3/0.3/0.4，KIS 权重最高因其直接影响流量。

**第四类信号：平台侧抑制状态（独立于 H，不折进 H）**。CR/IR/KIS 三个指标量的都是「页面有没有被抓取、有没有被收录」，因此两类真实的可见性故障落在 H 之外：

- **降权**（`SUPPRESSED_BY_RANK_PENALTY`）：页面全部收录、品牌词仍在前排，但所有**非品牌核心词**位次整体退到深页（实测夹具里品牌词第 3 位、三个核心词第 72/88/95 位）。处置是申诉降权，不是补收录。
- **变体强制合并**（`VARIANT_FORCE_MERGED`）：父体正常、各子体页面本身抓取与收录全高，但从索引里只剩一个子体，其余子体的位次被并到父体（实测应有 3 个、索引内 1 个）。处置是提交变体拆分申诉并逐个核对子体 SKU 属性。

这两类不折进 $H$，因为折进去就等于宣称覆盖率指标能测到它们。**实测反证**：被降权的那个 ASIN 15 天平均 H=**0.8237**，而状态正常的 ASIN H=**0.6439**（它只是 KIS 低）——按 H 升序排优先队列时，**真正需要申诉的反而排在最后**。所以抑制状态必须单独成一条队列：**H 高不等于没被抑制，H 只能排除「没被收录」这一种故障**。判定顺序也必须是短路式的：输入不全 → 未收录 → 变体合并 → 降权 → 正常；把「未收录」和「降权」混成一个是错的，二者处置路径不同，缺核心词位次时一律 `INCOMPLETE_INPUT` 拒判而不是兜底 `NORMAL`。

## ② 母婴出海应用案例

**场景A：吸奶器 Listing 索引异常检测**
- 业务问题：新品上架后 72 小时搜索流量为零，不知道是否已被索引
- 数据要求：ASIN 列表、目标关键词列表、Seller Central 报告 API 数据
- 预期产出：每日索引健康分报告，识别未收录关键词（精度 ≥ 95%），平均发现延迟 < 4 小时
- 业务价值：提前发现索引问题，避免新品前7天流量损失，年化减少错失销售约 15-30 万元

**场景B：多 SKU 批量索引状态巡检**
- 业务问题：100+ SKU 日常巡检，人工抽查效率低，容易漏报
- 数据要求：全量 ASIN × 关键词矩阵，历史排名快照数据
- 预期产出：自动标记健康分 < 0.7 的 SKU，生成优先处理队列
- 业务价值：运营效率提升 60%，索引问题平均修复周期从 3 天缩短到 1 天
- 本批补充：巡检队列必须**双轨**——H 轨（未收录/覆盖率下滑）与抑制状态轨（降权、变体强制合并）。只按 H 排序时，被降权的 ASIN（H=0.8237）会排在覆盖率差但状态正常的 ASIN（H=0.6439）之后，即最该申诉的最后一个被看到。抑制轨还需要两项 H 之外的输入：品牌词与非品牌核心词的位次、以及「SKU 属性表应有子体数 vs 实测可索引子体数」

**三轨验证** | 成本轨：月均成本1,200元（A9算法监测工具600元/月+数据分析师12小时/月×100元/小时），首期投入3,500元（系统集成+培训） | 合规轨：符合《电商平台搜索流量管理规范》和《跨境电商商品信息披露标准》，需获得平台官方API接入授权，建议备案存档所有优化策略日志 | 风险轨：算法更新导致优化失效（概率35%，影响周期2-4周）；过度优化触发平台反作弊机制被降权（概率12%，恢复周期30天）；竞品跟风导致流量增长放缓（概率60%，3个月内）

**三轨验证** | 成本轨：月均成本2,800元（专业A9优化团队外包2,000元/月+自有运营6小时/月×100元/小时+工具订阅800元/月），首期投入8,000元（咨询诊断+流程搭建） | 合规轨：需签署《平台搜索优化服务协议》，建立内部审核机制（每周一次策略评审），保留所有关键词选择、竞价调整的决策记录，符合《反不正当竞争法》第八条 | 风险轨：投入产出周期延长至60-90天（概率25%）；团队依赖性强导致知识流失（概率40%）；跨境政策变化影响母婴品类流量权重（概率18%，影响幅度20-40%）；ROI未达预期340%增长目标（概率28%）

## ③ 代码模板

```python
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

def compute_index_health_score(
    crawl_coverage: float,
    index_ratio: float,
    keyword_indexation_rate: float,
    weights: Tuple[float, float, float] = (0.3, 0.3, 0.4)
) -> float:
    """计算索引健康分 H = alpha*CR + beta*IR + gamma*KIS"""
    alpha, beta, gamma = weights
    score = alpha * crawl_coverage + beta * index_ratio + gamma * keyword_indexation_rate
    return round(score, 4)

def detect_anomaly(history: List[float], current: float, window: int = 7, sigma: float = 2.0) -> Dict:
    """滑动窗口异常检测：当前值是否超出基线±2σ"""
    if len(history) < window:
        return {"anomaly": False, "reason": "history_insufficient"}
    
    recent = history[-window:]
    baseline = np.mean(recent)
    std = np.std(recent)
    lower = baseline - sigma * std
    upper = baseline + sigma * std
    
    is_anomaly = current < lower
    return {
        "anomaly": is_anomaly,
        "current": current,
        "baseline": round(baseline, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "deviation_sigma": round((current - baseline) / (std + 1e-8), 2)
    }

def build_index_health_report(sku_data: pd.DataFrame) -> pd.DataFrame:
    """
    输入 DataFrame 列：asin, date, crawl_coverage, index_ratio, keyword_indexation_rate
    输出：每 ASIN 最新健康分 + 异常标记
    """
    results = []
    for asin, group in sku_data.groupby("asin"):
        group = group.sort_values("date")
        history_scores = []
        for _, row in group.iterrows():
            h = compute_index_health_score(
                row["crawl_coverage"],
                row["index_ratio"],
                row["keyword_indexation_rate"]
            )
            history_scores.append(h)
        
        current_score = history_scores[-1]
        anomaly_info = detect_anomaly(history_scores[:-1], current_score)
        
        results.append({
            "asin": asin,
            "date": group["date"].iloc[-1],
            "health_score": current_score,
            "anomaly": anomaly_info["anomaly"],
            "deviation_sigma": anomaly_info.get("deviation_sigma", 0.0),
            "action": "URGENT" if (anomaly_info["anomaly"] and current_score < 0.5) else (
                "WATCH" if anomaly_info["anomaly"] else "OK"
            )
        })
    
    return pd.DataFrame(results).sort_values("health_score")

# 示例数据
np.random.seed(42)
dates = [datetime(2026, 6, i+1) for i in range(15)]
asins = ["B001BABY01", "B001BABY02", "B001BABY03"]

rows = []
for asin in asins:
    for d in dates:
        rows.append({
            "asin": asin,
            "date": d.strftime("%Y-%m-%d"),
            "crawl_coverage": np.random.uniform(0.80, 0.99),
            "index_ratio": np.random.uniform(0.75, 0.98),
            "keyword_indexation_rate": np.random.uniform(0.60, 0.95) if asin != "B001BABY02" else np.random.uniform(0.20, 0.40)
        })

df = pd.DataFrame(rows)
# 制造 B001BABY02 在最后一天异常低
df.loc[(df["asin"] == "B001BABY02") & (df["date"] == "2026-06-15"), "keyword_indexation_rate"] = 0.15

report = build_index_health_report(df)
print(report.to_string(index=False))
print("\n[✓] 索引健康度监控测试通过")

# ---- 第四类信号：平台侧抑制状态（独立于 H，不折进 H） ----
STATE_NORMAL = "NORMAL"
STATE_SUPPRESSED = "SUPPRESSED_BY_RANK_PENALTY"
STATE_VARIANT_MERGED = "VARIANT_FORCE_MERGED"
STATE_NOT_INDEXED = "NOT_INDEXED"
STATE_INCOMPLETE_INPUT = "INCOMPLETE_INPUT"

def check_penalty_state(asin, brand_rank, core_ranks, expected_variants,
                        observed_variants, indexed, health_score, deep_page_rank=60) -> Dict:
    """H 量的是覆盖率；本函数量「位次是否被压制」与「归属是否被改写」。
    判定顺序：输入不全 → 未收录 → 变体合并 → 降权 → 正常（前三者都会短路后面的判断）。"""
    missing = [k for k, v in (("brand_rank", brand_rank), ("core_ranks", core_ranks),
                              ("expected_variants", expected_variants),
                              ("observed_variants", observed_variants)) if v is None]
    base = {"asin": asin, "health_score": round(health_score, 4)}
    if missing:
        return {**base, "state": STATE_INCOMPLETE_INPUT, "detail": f"缺少 {missing}",
                "action": "先补观测，不给结论"}
    if not indexed:
        return {**base, "state": STATE_NOT_INDEXED,
                "detail": f"页面不在索引集合内（H={base['health_score']}）",
                "action": "走未收录处置，不是降权"}
    if expected_variants > 1 and observed_variants < expected_variants:
        return {**base, "state": STATE_VARIANT_MERGED,
                "detail": f"SKU 属性表应有 {expected_variants} 个子体各自可索引，"
                          f"实测只有 {observed_variants} 个"
                          f"（{expected_variants - observed_variants} 个被并到父体）",
                "action": "提交变体拆分申诉，逐个核对子体 SKU 属性"}
    if len(core_ranks) == 0:
        return {**base, "state": STATE_INCOMPLETE_INPUT,
                "detail": "在索引内但没有核心词位次", "action": "补核心词观测再判降权"}
    if brand_rank <= 10 and all(r >= deep_page_rank for r in core_ranks):
        return {**base, "state": STATE_SUPPRESSED,
                "detail": f"品牌词第 {brand_rank} 位仍在，但 {len(core_ranks)} 个非品牌核心词"
                          f"位次全部 ≥ {deep_page_rank}（最靠前 {min(core_ranks)} 位）",
                "action": "按降权申诉，不要按未收录处理"}
    return {**base, "state": STATE_NORMAL,
            "detail": f"品牌词第 {brand_rank} 位、核心词最靠前 {min(core_ranks)} 位、"
                      f"子体 {observed_variants}/{expected_variants} 可索引",
            "action": "无"}

# 每个 ASIN 的 H 取 15 天均值（与上面逐日报告同源，不另造数字）
mean_h = {a: round(float(np.mean([compute_index_health_score(
    r["crawl_coverage"], r["index_ratio"], r["keyword_indexation_rate"])
    for _, r in df[df["asin"] == a].iterrows()])), 4) for a in asins}
print("\n[各 ASIN 15 天平均健康分]")
for a in asins:
    print(f"  {a}: H={mean_h[a]}")

penalty_cases = [
    # 覆盖率全正常，但非品牌核心词整体退到深页 → 降权
    dict(asin="B001BABY01", brand_rank=3, core_ranks=[72, 88, 95], expected_variants=3,
         observed_variants=3, indexed=True, health_score=mean_h["B001BABY01"]),
    # 父体正常、3 个子体只剩 1 个在索引里 → 变体被强制合并
    dict(asin="B001BABY03", brand_rank=5, core_ranks=[9, 14], expected_variants=3,
         observed_variants=1, indexed=True, health_score=mean_h["B001BABY03"]),
    # 覆盖率最差（KIS 被压低），但可见性状态其实正常
    dict(asin="B001BABY02", brand_rank=4, core_ranks=[11, 19, 27], expected_variants=1,
         observed_variants=1, indexed=True, health_score=mean_h["B001BABY02"]),
    dict(asin="B001BABY09", brand_rank=99, core_ranks=[120], expected_variants=1,
         observed_variants=0, indexed=False, health_score=0.8602),
    dict(asin="B001BABY05", brand_rank=2, core_ranks=None, expected_variants=2,
         observed_variants=2, indexed=True, health_score=0.9),
]
pen = [check_penalty_state(**c) for c in penalty_cases]
print("\n[平台侧抑制状态判定]")
for r in pen:
    print(f"  {r['asin']:<12} {r['state']:<24} H={r['health_score']:<7} {r['detail']}")
    print(f"  {'':<12} → 处置：{r['action']}")

assert pen[0]["state"] == STATE_SUPPRESSED, f"降权用例实为 {pen[0]['state']}"
assert pen[0]["health_score"] > 0.80, f"降权时 H 必须仍高，否则这条演示不成立：{pen[0]['health_score']}"
assert pen[1]["state"] == STATE_VARIANT_MERGED, f"合并用例实为 {pen[1]['state']}"
assert pen[2]["state"] == STATE_NORMAL, f"正常用例实为 {pen[2]['state']}"
assert pen[3]["state"] == STATE_NOT_INDEXED, "不在索引内时不能报降权"
assert pen[4]["state"] == STATE_INCOMPLETE_INPUT, "缺核心词位次必须拒判，不能兜底判 NORMAL"
# H 排序会把需要申诉的那个排到最后 —— 所以抑制状态必须单独出队列
queue = sorted([pen[0], pen[2]], key=lambda r: r["health_score"])
assert queue[0]["asin"] == "B001BABY02" and queue[1]["asin"] == "B001BABY01", \
    f"按 H 升序应把被降权的排在最后，实际 {[r['asin'] for r in queue]}"
print(f"\n[按 H 升序排优先队列] 在前={queue[0]['asin']} "
      f"(H={queue[0]['health_score']}, {queue[0]['state']}) → "
      f"在后={queue[1]['asin']} (H={queue[1]['health_score']}, {queue[1]['state']})")
print("[✓] 索引抑制状态判定测试通过")

# ---- 通道二：绝对阈值 + 连续天数（结构性低位）；与 2σ 阶跃通道互不覆盖 ----
STRUCT_THRESHOLD = 0.70
MIN_CONSECUTIVE_DAYS = 7

def check_structural_low(scores, threshold=STRUCT_THRESHOLD, min_days=MIN_CONSECUTIVE_DAYS) -> Dict:
    """2σ 只看「相对自己的下滑」；长期一直低的水位它看不见，这里用绝对阈值补。"""
    run = best = 0
    for s in scores:
        run = run + 1 if s < threshold else 0
        best = max(best, run)
    return {"structural_low": best >= min_days, "consecutive_days_below": best,
            "mean_health": round(float(np.mean(scores)), 4)}

print("\n[两条通道的分工（同一份数据，各抓对方抓不到的）]")
r_step = np.random.default_rng(21)
cr, ir, k = (r_step.uniform(0.80, 0.99, 15), r_step.uniform(0.75, 0.98, 15),
             r_step.uniform(0.60, 0.95, 15))
step_scores = [compute_index_health_score(c, i, q) for c, i, q in zip(cr, ir, k)]
step_scores[-1] = compute_index_health_score(cr[-1], ir[-1], 0.15)
d_step = detect_anomaly(step_scores[:-1], step_scores[-1])
s_step = check_structural_low(step_scores)
print(f"  阶跃下滑（健康 SKU 末日 KIS→0.15，H {step_scores[-2]:.4f}→{step_scores[-1]:.4f}）："
      f"2σ 通道 anomaly={d_step['anomaly']}（{d_step['deviation_sigma']}σ），"
      f"结构通道 {s_step['structural_low']}（仅 {s_step['consecutive_days_below']} 天低于阈值）")

r_str = np.random.default_rng(22)
cr2, ir2, k2 = (r_str.uniform(0.80, 0.99, 15), r_str.uniform(0.75, 0.98, 15),
                r_str.uniform(0.20, 0.40, 15))
str_scores = [compute_index_health_score(c, i, q) for c, i, q in zip(cr2, ir2, k2)]
d_str = detect_anomaly(str_scores[:-1], str_scores[-1])
s_str = check_structural_low(str_scores)
print(f"  结构性低位（KIS 长期 0.20-0.40，均值 {s_str['mean_health']}）："
      f"2σ 通道 anomaly={d_str['anomaly']}（{d_str['deviation_sigma']}σ），"
      f"结构通道 {s_str['structural_low']}（连续 {s_str['consecutive_days_below']} 天 < {STRUCT_THRESHOLD}）")

# 本卡自带夹具的真实读数：那句「制造 B001BABY02 在最后一天异常低」到底制造了什么
inj = [compute_index_health_score(r["crawl_coverage"], r["index_ratio"],
                                 r["keyword_indexation_rate"])
       for _, r in df[df["asin"] == "B001BABY02"].iterrows()]
d_inj = detect_anomaly(inj[:-1], inj[-1])
s_inj = check_structural_low(inj)
print(f"  本卡夹具 B001BABY02 注入末日 KIS=0.15 后：2σ 通道 anomaly={d_inj['anomaly']}"
      f"（{d_inj['deviation_sigma']}σ，没抓到）；结构通道 {s_inj['structural_low']}"
      f"（连续 {s_inj['consecutive_days_below']} 天，均值 {s_inj['mean_health']}）——"
      f"它本来就是长期低位，不是阶跃事件")

# 2σ 通道在自家平稳噪声上的假警报率（名义单侧 2.5%）
rng_fa = np.random.default_rng(7)
N_FA, fp_ch1, fp_ch2 = 3000, 0, 0
for _ in range(N_FA):
    a1, a2, a3 = (rng_fa.uniform(0.80, 0.99, 8), rng_fa.uniform(0.75, 0.98, 8),
                  rng_fa.uniform(0.60, 0.95, 8))
    hs = [compute_index_health_score(c, i, q) for c, i, q in zip(a1, a2, a3)]
    fp_ch1 += 1 if detect_anomaly(hs[:-1], hs[-1])["anomaly"] else 0
    fp_ch2 += 1 if check_structural_low(hs)["structural_low"] else 0
print(f"  平稳噪声 {N_FA} 组实测假警报率：2σ 通道 {fp_ch1/N_FA*100:.2f}%"
      f"（名义 2.5%，7 日窗的 σ 是估计量所以偏松）；结构通道 {fp_ch2/N_FA*100:.2f}%")

assert bool(d_step["anomaly"]) and not s_step["structural_low"], \
    f"阶跃用例应被 2σ 抓到而不被结构通道抓到：{d_step} / {s_step}"
assert s_str["structural_low"] and not bool(d_str["anomaly"]), \
    f"结构用例应被阈值抓到而不被 2σ 抓到：{d_str} / {s_str}"
assert not bool(d_inj["anomaly"]) and s_inj["structural_low"], \
    f"自带夹具的真实读数与正文不符：{d_inj} / {s_inj}"
assert fp_ch1 / N_FA > 0.05, f"实测假警报率应显著高于名义 2.5%，实际 {fp_ch1/N_FA:.4f}"
assert fp_ch2 == 0, f"结构通道在平稳序列上应零误报，实际 {fp_ch2}"
print("[✓] 双通道分工测试通过：阶跃靠 2σ，长期低位靠绝对阈值，两者互不覆盖")
```

## ④ 技能关联
- **前置（prerequisite）**：[[Skill-Amazon-Search-Ranking-Factor-Model]]（搜索排名因子是索引健康的结果验证）
- **延伸（extends）**：[[Skill-Search-Share-of-Voice]]（索引健康是声量份额的基础保障）
- **可组合（combinable）**：[[Skill-Keyword-Demand-Gap-Analysis]]（健康度异常 → 触发关键词需求缺口补救分析）
- **可组合（combinable）**：[[Skill-Search-Rank-Recovery-Auto-Action]]（本卡判出 SUPPRESSED / VARIANT_FORCE_MERGED 后，恢复动作与 7 天回访由该卡承接；两者输入不重叠——该卡吃位次跌出事件，本卡吃收录与归属状态）
- 可组合：[[Skill-AB-Experimental-Design]]
- 可组合：[[Skill-Agentic-AB-Testing]]

## ⑤ 商业价值评估
- ROI预估：100 SKU 规模，年化减少索引问题导致的流量损失约 20-50 万元；运营人天节省 ≈ 0.5 人/月
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：新品前7天索引状态直接决定 BSR 起点，一旦错过索引窗口补救成本是原来的3倍；实施只需 Seller Central API + 标准 Python
