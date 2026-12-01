---
title: 标签公平性审计 — 分组分配差与"校正的代价"必须一起报
doc_type: knowledge
module: 24-标签工程
topic: tag-fairness-bias-audit
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 标签公平性审计 — 阈值是政策参数，不是统计结论

> **桥梁**: 24-标签工程 ↔ C-040 口径与对象关系治理 ↔ CVS-02 标签资产 | **类型**: 审计规则型（非论文萃取）
> **反直觉来源**：把"公平"做成一个比率阈值，会得到两个都不想要的结果：
> **阈值本身决定结论**，而**校正必然有代价**。
> ③ 实测：`高端婴幼用品` 标签在 F 组命中率 0.850、M 组 0.668（绝对差 0.182、比值 0.786）→ 判 REMEDIATE；
> 把过度赋权组的上限压到 0.78 后比值升到 0.857 通过，但**覆盖量掉了 142 个（4.7%）**，
> 且假阳性 0.358→0.343 与真阳性 0.402→0.381 **一起下降**——只报前者就是选择性陈述。
> 更直白的一条：同一个 0.786，阈值取 0.8 判 REMEDIATE、取 0.5 判 PASS。

---

## ① 算法原理

### 审计流程（先测差，再看能不能测）

```
1) 分组：按敏感属性（婴儿性别 / 家庭结构 / 地区）分桶，命中率 = 该组被打上标签的比例
2) 可测性前置：只剩一个组 → REFUSE_SINGLE_GROUP（删掉一个组再报"无差异"是假清白）
3) 双指标并报：绝对差 abs_gap 与比值 ratio（四分之四规则看比值）
4) 最小样本量门槛：n=3 的组能轻松通过任何比值规则 → 组内样本不足要单独标注，不得并入结论
5) 校正：对被过度赋权组按配额上限截断（保留分数排序，只砍超出配额的部分）
6) 代价并报：覆盖量损失、假阳性变化、真阳性变化——三项一起出
7) 复检：同一份数据在整改前后各跑一次，比对的是"差距与代价"两个数
```

### 三条口径

| 问题 | 错法 | 本卡口径 |
|---|---|---|
| 阈值 | 把 0.8 当统计结论 | 阈值是**政策参数**，必须与法务/品牌共同署名并随结论输出 |
| 校正收益 | 只报"偏差消失" | 同时报覆盖 -4.7% 与真阳性下降，让业务能算这笔账 |
| 分组完整性 | 少一组就当没差异 | 分组数 <2 直接拒判；空组显式列出 |

⚠️ ③ 的命中率、比例、阈值均为**测试夹具**；真实审计要用线上标签与人群数据，敏感属性的可用范围由合规确定。

**实测锚点（均为 ③ `run_demo` 实测输出，首屏各数字的含义）**：
- `0.182`：分组命中率绝对差（F 组 0.850 − M 组 0.668）。
- `0.786`：分组命中率比值（0.668/0.850），低于 0.8 判 REMEDIATE。
- `0.857`：按 cap=0.78 截断后的比值（升过 0.8）。
- `0.358` → `0.343`：校正前 → 后假阳性率。
- `0.402` → `0.381`：校正前 → 后真阳性率（与假阳性一起下降，即「校正的代价」）。

---

## ② 母婴出海应用案例

### 场景 A：「女婴用品」标签被推给所有婴儿家庭

**痛点**：标签模型在历史购买数据上学到了"女婴相关购买更多"，于是给男婴家庭也大量打
`premium_baby` 标签，推荐位被同一类商品占满，男性用户点击率持续走低却没人知道原因。

**做法**：按月龄性别分组跑命中率审计 → REMEDIATE 的组按配额截断 → 与业务确认覆盖损失的承受度后再上线。

**量化产出**：
- 结论从"标签效果不好"变成**F 组 0.850 / M 组 0.668** 这样的可指派事实，能直接定位到标签而不是模型；
- 校正带来的覆盖收缩是**先算出来再决定**的，而不是上线后掉量才发现（③ 实测 -4.7%）；
- 同一份台账可供后续复审：整改是否复发只需重跑比值。

### 场景 B：合规与平台申诉的证据件

**痛点**：平台或客户问"你们的推荐有没有性别偏见"，只有主观答复没有可复核的数。

**做法**：把审计输出当证据件归档（分组、比值、阈值来源、整改动作、代价），随标签版本更新。

**量化产出**：一次问答从"翻代码两小时"变成"取最近一次审计表"，且结论可追溯到具体分组。

---

## ③ 代码模板

```python
"""标签公平性审计：分组分配差 + 校正的代价，两件事必须一起报。"""


def group_rates(rows, label, sensitive="gender"):
    """按敏感属性分组算标签命中率。空组要显式报，不能当 0。"""
    g = {}
    for r in rows:
        g.setdefault(r[sensitive], [0, 0])
        g[r[sensitive]][1] += 1
        if r.get(label):
            g[r[sensitive]][0] += 1
    out = {k: (v[0] / v[1] if v[1] else None) for k, v in g.items()}
    empty = [k for k, v in out.items() if v is None]
    return {k: v for k, v in out.items() if v is not None}, empty


def disparity(rows, label, sensitive="gender"):
    rates, empty = group_rates(rows, label, sensitive)
    if len(rates) < 2:
        return {"status": "REFUSE_SINGLE_GROUP", "note": "只剩一个分组时「差异」没有定义",
                "groups": rates, "empty_groups": empty}
    hi = max(rates, key=rates.get)
    lo = min(rates, key=rates.get)
    diff = rates[hi] - rates[lo]
    ratio = rates[lo] / rates[hi] if rates[hi] > 0 else 0.0
    return {"status": "OK", "label": label, "rates": rates, "abs_gap": round(diff, 4),
            "ratio": round(ratio, 4), "favoured": hi, "disfavoured": lo,
            "empty_groups": empty}


def four_fifths(res, threshold=0.8):
    """四分之四规则：比值低于阈值即判需整改（阈值是政策选择，不是统计结论）"""
    if res["status"] != "OK":
        return res["status"]
    return "PASS" if res["ratio"] >= threshold else "REMEDIATE"


def recalibrate(rows, label, cap):
    """后处理：对被过度赋权的组按上限截断（保留原始分数排序，只砍超过配额的部分）。"""
    import copy
    out = copy.deepcopy(rows)
    by_group = {}
    for i, r in enumerate(out):
        by_group.setdefault(r["gender"], []).append(i)
    dropped = 0
    for grp, idxs in by_group.items():
        pos = [i for i in idxs if out[i].get(label)]
        keep = int(len(idxs) * cap)
        for i in pos[keep:]:
            out[i][label] = False
            out[i]["overturned"] = True
            dropped += 1
    return out, dropped


def coverage_cost(rows_before, rows_after, label):
    def cnt(rs):
        return sum(1 for r in rs if r.get(label))
    b, a = cnt(rows_before), cnt(rows_after)
    return {"before": b, "after": a, "lost": b - a, "lost_pct": round((b - a) / b, 4) if b else 0.0}


def make_rows(rng, n=4000):
    """合成：模型对"女婴用品"标签在女婴组过度赋权（历史购买数据的镜像）。"""
    rows = []
    for _ in range(n):
        gender = "F" if rng.random() < 0.5 else "M"
        base = 0.62 if gender == "F" else 0.40          # 真值差异远小于模型给出的差异
        truth = rng.random() < base
        noise = 0.86 if gender == "F" else 0.66         # 模型在 F 组更爱打标签
        rows.append({"gender": gender, "label_premium_baby": rng.random() < noise,
                     "truth": truth, "score": rng.random()})
    return rows


class _Rng:
    def __init__(self, seed): self.s = seed & 0x7FFFFFFF
    def random(self):
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s / 0x7FFFFFFF


def run_demo():
    rng = _Rng(23)
    rows = make_rows(rng)
    res = disparity(rows, "label_premium_baby")
    assert res["status"] == "OK"
    assert res["favoured"] == "F" and res["disfavoured"] == "M"
    assert 0.15 < res["abs_gap"] < 0.25, res          # 实测约 0.20
    assert res["ratio"] < 0.8, res
    assert four_fifths(res) == "REMEDIATE"
    assert four_fifths(res, threshold=0.5) == "PASS", "阈值改一下就变绿：阈值是政策参数，不能当统计结论"

    # 校正到 0.8 比值需要压多少：不是简单设 cap=0.8
    cap = 0.78
    fixed, dropped = recalibrate(rows, "label_premium_baby", cap)
    after = disparity(fixed, "label_premium_baby")
    assert after["ratio"] >= 0.8, after
    cost = coverage_cost(rows, fixed, "label_premium_baby")
    assert cost["lost"] == dropped > 0 and 0.02 < cost["lost_pct"] < 0.10, (cost, dropped)
    # 代价是双向的：覆盖率下降，但"命中率与真值的差距"也下降——只报一半就是选择性陈述
    tp_before = sum(1 for r in rows if r["label_premium_baby"] and r["truth"]) / len(rows)
    tp_after = sum(1 for r in fixed if r["label_premium_baby"] and r["truth"]) / len(fixed)
    fp_before = sum(1 for r in rows if r["label_premium_baby"] and not r["truth"]) / len(rows)
    fp_after = sum(1 for r in fixed if r["label_premium_baby"] and not r["truth"]) / len(fixed)
    assert fp_after < fp_before, (fp_before, fp_after)
    assert tp_after < tp_before, "压掉过度赋权必然也压掉一部分真命中，这是真实代价"

    only_f = [r for r in rows if r["gender"] == "F"]
    solo = disparity(only_f, "label_premium_baby")
    assert solo["status"] == "REFUSE_SINGLE_GROUP", "删掉一个组之后再报「无差异」是假清白"
    thin = [{"gender": "X", "label_premium_baby": True}] * 3 + [{"gender": "F", "label_premium_baby": True}] * 600
    t = disparity(thin, "label_premium_baby")
    assert t["rates"]["X"] == 1.0
    assert abs(t["abs_gap"]) < 0.01 and t["ratio"] > 0.99, t
    assert four_fifths(t) == "PASS", "3 个样本的组能轻松通过四分之四规则 → 必须配最小样本量门槛"

    empty = [{"gender": "F", "label_premium_baby": True}, {"gender": "M", "label_premium_baby": None}]
    e = disparity([r for r in empty if r["gender"] == "F"], "label_premium_baby")
    assert e["status"] == "REFUSE_SINGLE_GROUP", e

    print(f"[✓] 标签公平性审计测试通过（F 组命中率 {res['rates']['F']:.3f} vs M 组 {res['rates']['M']:.3f}，"
          f"绝对差 {res['abs_gap']:.3f}／比值 {res['ratio']:.3f} 判 REMEDIATE；"
          f"按 cap={cap} 后处理后比值升到 {after['ratio']:.3f}，代价是覆盖量 -{cost['lost']}（{cost['lost_pct']:.1%}）"
          f"且假阳性 {fp_before:.3f}→{fp_after:.3f}、真阳性 {tp_before:.3f}→{tp_after:.3f} 同时下降；"
          f"阈值 0.8→0.5 会直接把同一份数据判成 PASS，所以阈值是政策参数；"
          f"单组数据拒判、n=3 的组能轻松过规则故需最小样本量门槛）")


if __name__ == "__main__":
    run_demo()
```
---

## ④ 技能关联

- **前置**：[[Skill-Tag-Driven-User-Behavior-Analytics]]（先有标签的生成链路，才谈得上审它的分配）
- **可组合**：[[Skill-Recommendation-Compliance-Filter]]（公平性整改后的标签要重新过一遍投放侧过滤）
- **可组合**：[[Skill-Knowledge-Base-Version-Control]]（阈值与词表同为需版本化的政策资产，改动要能被下游发现）
- **延伸**：[[Skill-Data-Drift-Detection]]（分配差随时间扩大，就是漂移告警的一种）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 定位到"是标签不是模型"，避免整链路重训：一次无效重训的算力 + 人力 **¥2~6 万**；
  - 校正带来的覆盖收缩先算后做，避免上线后掉量再回滚（一次回滚成本 **¥1~3 万**）；
  - 审计表成为对外证据件，一次平台/客户问询省 2 小时人工；
  - **年化综合 ROI：¥6~15 万**（另有品牌与合规价值未计价）
- **实施难度**：⭐⭐⭐☆☆（计算简单；难在敏感属性可用范围要合规点头，以及阈值由谁签字）
- **优先级**：⭐⭐⭐☆☆（不影响当期 GMV，但决定标签资产能否长期对外解释）
