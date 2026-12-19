---
title: ID-UX Review Acceptance-Pack Formulation — 启发式评审编译为可复核验收条款
doc_type: knowledge
module: 04-供应链
topic: id-ux-review-acceptance-pack-formulation
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2604.25420
roadmap_phase: phase4
expert_seats:
  - AGT-010
---

# Skill Card: ID-UX Review Acceptance-Pack Formulation — 启发式评审编译为可复核验收条款

> **论文**：Recommending Usability Improvements with Multimodal Large Language Models | **arXiv**：2604.25420（FSE 2026, Proc. ACM Softw. Eng. 3, FSE, Article FSE026, DOI 10.1145/3797121, accepted 2025-12-22, TU Graz + UNiQUARE, 复现包 Zenodo doi 10.5281/zenodo.19498008） | **桥梁**: 04-供应链 ↔ 11-AI人文 ↔ 16-智能体工程 | **画布机制**: `C-023 产品定义 / IO-04` | **席位**: `AGT-010`
> **反直觉来源**：评审产出不等于验收包。95 名软工被试复核 285 条款（§4.3 招募为 advanced master's students / university researchers / industry practitioners 混合，L503 自陈 software engineers who are not necessarily usability experts），清晰度 4.21/4.28、合理性 4.04/4.10、完整率仅 73.7%——被试看得懂、也认其合理，仍有 22.8% 只是"部分完整"；同时 33.0%（94/285）的问题他们独立看录屏根本发现不了（§5.1-5.2）。评语质量与经验无关（Spearman 最大 |ρ|=0.0884），说明可复核性来自条款结构，不来自评审人资历。
> **业务桥**：母婴独立站/App 的原型评审现在只产出一份主观评语 PDF，改了什么、谁判过、怎么复验全部落不到字段上；把启发式评审编译成带控件锚点与阈值的验收条款，ID/UX 结论才进得了发布门禁。
> **① 长度口径**：`## ①` 段实测排除小标题 **340 汉字**、含小标题 **359 汉字**（小标题 = 段内 `#` 起始行，4 行共 19 字；汉字按 `[一-鿿]` 计）。全库既有规则是「① ≤300 字」，R37 轮次核验报告写的是 350 字预算：本卡满足轮次预算、超出全库规则 40 字，按已知漂移申报而非静默回改——超出的 40 字是 §5.1 三类缺陷与 §5.2 盲区计数，压回 300 需先删数字锚点。

---

## ① 算法原理

### 核心思想

关键实证锚点：2 应用 × 2 persona × 6 任务共 12 场景，95 名软工被试（EHR 48 / KCR 47）复核 285 条款——issue 清晰度 4.21(SD 0.91)、建议清晰度 4.28(SD 0.92)、合理性 4.04/4.10，四维中位数均为 4；完整 73.7%(210) / 部分 22.8%(65) / 不完整 3.5%(10)（§5.1 Tables 5-7）。做法：Nielsen 十条启发式逐条编译成显式核验问句（§2.3 样例 "Can users easily undo or exit unwanted actions (e.g., cancel, back, undo)?"），每条启发式单独调用一次 MLLM（gemini-2.0-flash-001，temperature=0.0，录屏 1 fps、每帧 258 tokens，§3.2/§3.3）并强制固定 JSON 输出；再用句向量 cosine≥0.7 归并跨启发式重复项（all-MiniLM-L6-v2），最后按 任务影响/用户挫败/发生概率/恢复成本 四维做相对排序（§2.4）。输出从"这页体验差"变成带锚点、带阈值、可机器复算的条款。

### 数学直觉

条款 = (控件锚点 a, 指标 m, 阈值 t, 方向 op)。`机判 = a 非空 ∧ m 可观测 ∧ op(m, t) 违反`；a 缺 → 只能人工判，m 不可观测 → 证据不足，两者都不得写成验收条款、也不得判 pass。排序不用绝对分：§2.4 记录打分产生大量同分无法成严格序，故用四维合计定序，四维全等即平局交人工。

### 关键假设与边界

- 每场景只复核 severity Top-3，作者自陈全量排序精度"remained outside the scope of this paper"（§4.4）→ Top-N 之外一律记 `deferred`，不是"无问题"。
- 盲区增量 33.0%（94/285）系被试独立看录屏未发现，Yes 48.1% / I don't know 18.9%（§5.2 Table 10）；帮助度 3.91(SD 0.86)、无辅助复杂度 2.56、工作流实用度 3.94（Tables 9/11）。
- 仅测软件录屏，无实物回执；未做与真人可用性测试的对照，属"降门槛的补充"而非替代；备选 arXiv:2512.04262 补 IRR 口径。

**实测锚点（首屏数字的含义）**：
`0.0884` = 评语质量与评审人经验的 Spearman 相关最大值 |ρ|（量级近零）→ 可复核性来自条款结构，不来自评审人资历。

## ② 母婴出海应用案例

### 场景1：独立站与 App 结账流改版上线前验收

- **业务问题**：DTC 结账页改版评审开完只有会议纪要，"付款按钮没反馈"这类问题既没锚点也没阈值，上线后转化掉点无人可追责。
- **预期产出**：按启发式编译出的条款包，逐条给 `fail / human_only / unmeasurable / deferred`；只有锚点+指标齐备的条款进发布门禁，Top-3 之外挂"待复验"。
- **三轨验证**：成本是录屏采集与埋点指标对齐；合规上避免"已评审"口头结论进生产；风险是 1 fps 采样漏掉瞬时状态，须按任务补录异常路径。
### 场景2：喂养记录与订阅页的 ID 交付物验收

- **业务问题**：婴儿喂养记录、复购订阅页的交互稿由外部 ID/UX 供应商交付，验收靠人眼过稿，返工扯皮且无法量化。
- **预期产出**：把交付物按条款 schema（控件锚点 + 正常/异常双路径 + 阈值）逐条判定，缺锚点或缺异常路径录屏的一律退回补件，形成可复核验收清单。
- **三轨验证**：成本是评审阶段就要求异常路径录屏；合规上把"低认知负荷"诉求落到指标；风险是相似度归并把两个真问题合成一条，需保留原始条目。

## ③ 代码模板

```python
TOP_N, THR = 3, 0.7
# 演示数据（自造口径，非论文原始记录）；机制迁移 arXiv:2604.25420 §2.3 问句编译 + cosine≥0.7 归并、
# §2.4 四维相对排序、§3.2/§3.3 固定 schema 与 1 fps 录屏、§4.4 仅复核 Top-3、§5.1 开放文本三类缺陷
# 归并边界为「本卡口径」取 ≥：原文 §2.3 只说 "surpassed a threshold"（即 >），下方 H/T 夹具断言固化本卡取法
CHECKS = {  # 启发式 → 显式核验问句 + 可测指标 + 阈值（对齐 §2.3 "Can users easily undo or exit…"）
    "h1": ("点击后 2 秒内是否出现可见进度反馈？", "load_indicator_ms", 2000, "le"),
    "h5": ("失败时是否指明出错字段并给恢复动作？", "recovery_action", 1, "ge"),
    "h9": ("同类错误是否合并提示而非逐条打扰？", "repeat_prompt", 1, "le"),
}
FINDINGS = [  # desc = 描述词袋（替 all-MiniLM 句向量）；dims = (任务影响, 挫败, 概率, 恢复成本) §2.4
    {"id": "f1", "h": "h1", "anchor": "checkout#pay-btn", "dims": (5, 4, 4, 5), "obs": {"load_indicator_ms": 4200}, "desc": {"点击": 1, "付款": 1, "无": 1, "反馈": 1, "等待": 1}},
    {"id": "f2", "h": "h1", "anchor": "checkout#pay-btn", "dims": (4, 4, 4, 4), "obs": {"load_indicator_ms": 4200}, "desc": {"点击": 1, "提交": 1, "无": 1, "反馈": 1, "等待": 1}},  # cos 0.8 → 并入 f1
    {"id": "f3", "h": "h5", "anchor": "", "dims": (5, 5, 3, 3), "obs": {"recovery_action": 0}, "desc": {"报错": 1, "泛": 1, "文案": 1}},   # §5.1：未指明是哪个输入框
    {"id": "f4", "h": "h5", "anchor": "form#promo-code", "dims": (4, 3, 3, 2), "obs": {}, "desc": {"校验": 1, "缺失": 1, "输入": 1}},      # §5.1：录屏只走正确路径
    {"id": "f5", "h": "h9", "anchor": "cart#toast", "dims": (2, 2, 3, 1), "obs": {"repeat_prompt": 3}, "desc": {"弹窗": 1, "重复": 1, "提示": 1}},
    {"id": "f7", "h": "h5", "anchor": "settings#save", "dims": (4, 3, 3, 2), "obs": {"recovery_action": 0}, "desc": {"保存": 1, "无": 1, "确认": 1, "提示": 1}},  # 四维全等 f4 → 平局
    {"id": "f8", "h": "h5", "anchor": "pdp#gallery", "dims": (3, 2, 4, 2), "obs": {"recovery_action": 1}, "desc": {"图": 1, "切换": 1, "延迟": 1}},   # ge 恰在阈值 → 达标剔除
    {"id": "f9", "h": "h7", "anchor": "cart#qty", "dims": (3, 3, 2, 2), "obs": {"repeat_prompt": 2}, "desc": {"记忆": 1, "数量": 1}},      # 规则库未编译 → 拒
    {"id": "f10", "h": "h1", "anchor": "cart#stepper", "dims": (3, 2, 2, 2), "obs": {"load_indicator_ms": 2000}, "desc": {"数量": 1, "步进": 1}},  # le 恰在阈值 → 达标
    {"id": "f11", "h": "h9", "anchor": "cart#banner", "dims": (1, 1, 1, 1), "obs": {"repeat_prompt": 2}, "desc": {"点击": 1, "提交": 1, "无": 1, "反馈": 1, "等待": 1, "金额": 1, "币种": 1, "按钮": 1}},
]
def cos(a, b):
    na = sum(w * w for w in a.values()) ** 0.5; nb = sum(v * v for v in b.values()) ** 0.5
    return 0.0 if na == 0 or nb == 0 else sum(w * b.get(k, 0) for k, w in a.items()) / (na * nb)
def cluster(items, thr=THR):  # 只比簇代表（头）→ 链式相似不自动并入，§2.3 未做传递闭包
    groups = []
    for it in items:
        for g in groups:
            if cos(it["desc"], g[0]["desc"]) >= thr:
                g.append(it); break
        else:
            groups.append([it])
    return groups
def rank(reps):  # §2.4：显式打分大量同分，故用相对序；四维全等即平局，交人工裁
    ordered = sorted(reps, key=lambda x: (-sum(x["dims"]), x["id"]))
    return ordered, {x["id"] for i, x in enumerate(ordered) if i and x["dims"] == ordered[i - 1]["dims"]}
def clause(f):
    if f["h"] not in CHECKS: return "no_rule"          # 启发式没编译成问句 → 无从复核
    _q, metric, limit, op = CHECKS[f["h"]]
    if not f["anchor"]: return "human_only"            # 无控件锚点 → 只能人工判
    if metric not in f["obs"]: return "unmeasurable"   # 录屏未覆盖该路径 → 证据不足，不得判 pass
    val = f["obs"][metric]
    return "fail" if (val > limit if op == "le" else val < limit) else "drop"
def pack(top_n=TOP_N):  # 达标剔除 + 仅复核 Top-N（§4.4）；Top-N 之外一律 deferred，不写"无问题"
    ordered, ties = rank([g[0] for g in cluster(FINDINGS)])
    return [{"id": it["id"], "rank": i + 1, "tie": it["id"] in ties,
             "status": "deferred" if i >= top_n else clause(it)}
            for i, it in enumerate(ordered) if clause(it) != "drop"]
if __name__ == "__main__":
    by = {f["id"]: f for f in FINDINGS}
    assert abs(cos(by["f1"]["desc"], by["f2"]["desc"]) - 0.8) < 1e-12 and cos(by["f1"]["desc"], by["f3"]["desc"]) < THR
    assert [len(g) for g in cluster(FINDINGS)] == [2, 1, 1, 1, 1, 1, 1, 1, 1] and len(cluster(FINDINGS, 0.81)) == 10
    assert len(cluster(FINDINGS, 0.63)) == 8 and [x["id"] for x in cluster(FINDINGS)[0]] == ["f1", "f2"]  # 阈值双向敏感
    H = {f"k{i}": 1 for i in range(25)}; T = {f"k{i}": 1 for i in range(14)} | {f"m{i}": 1 for i in range(2)}
    assert abs(cos(H, T) - THR) < 1e-15 and len(cluster([{"desc": H}, {"desc": T}])) == 1   # 恰等于阈值算并入
    assert cos({}, {"a": 1}) == 0.0 and cos({"a": 1}, {}) == 0.0                        # 空描述不得炸除零
    ordered, ties = rank([g[0] for g in cluster(FINDINGS)])
    assert [x["id"] for x in ordered] == ["f1", "f3", "f4", "f7", "f8", "f9", "f10", "f5", "f11"] and ties == {"f7"}
    assert [x["id"] for x in rank([{"id": "z", "dims": (2, 2)}, {"id": "y", "dims": (2, 2)}])[0]] == ["y", "z"]  # id 决序保确定性
    assert clause(by["f9"]) == "no_rule" and clause(by["f3"]) == "human_only" and clause(by["f4"]) == "unmeasurable" and clause(by["f8"]) == "drop"
    assert clause(by["f10"]) == "drop" and clause(by["f1"]) == "fail" and clause(by["f5"]) == "fail"
    assert [(c["id"], c["status"], c["rank"], c["tie"]) for c in pack()] == [   # Top-3 里只有 1 条硬判定
        ("f1", "fail", 1, False), ("f3", "human_only", 2, False), ("f4", "unmeasurable", 3, False),
        ("f7", "deferred", 4, True), ("f9", "deferred", 6, False), ("f5", "deferred", 8, False), ("f11", "deferred", 9, False)]
    assert [c["status"] for c in pack(top_n=1)] == ["fail"] + ["deferred"] * 6 and [c["status"] for c in pack(top_n=9)][4] == "no_rule"
    assert len(pack(top_n=9)) == 7 and sum(1 for c in pack(top_n=9) if c["status"] == "deferred") == 0
    print(f"验收包 Top-{TOP_N}：", [(c["id"], c["status"]) for c in pack()])
    print(f"归并 {len(cluster(FINDINGS))} 簇 / 剔除实测达标 {len(ordered) - len(pack(top_n=9))} 条 / 平局需人裁 {sorted(ties)} —— 无锚点或录屏未覆盖一律退回人工")
    print("[✓] ID-UX评审验收包生成模板测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Hardware-Engineering-Requirement-Tolerance-Review]]（同席位邻卡 AGT-011）：需求与公差审查给出的验收条件，是本卡条款的实物侧模板；本卡补软件与交互侧。
- **对照**：[[Skill-Baby-Product-Ergonomic-Usability-Eval]]：人因量表评的是实物易用性，本卡评的是界面交互，两者共用"必须先编译成可判定问句"的前提。
- **下游**：[[Skill-EVT-DVT-PVT-Stage-Gate-Verification]]：验收条款进阶段门清单，`fail` 与 `deferred` 分别对应阻断与待复验。
- **可组合**：[[Skill-Cognitive-Load-UX-Optimizer]]：认知负荷指标可直接当作条款里的 `metric` 与阈值来源。
- **下游可组合**：[[Skill-MAA-Review-to-Action-Decision]]：上线后由真实 review 回流验证条款是否命中，补一次性评审漏判。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次未验收的结账交互缺陷（付款按钮无反馈、异常路径无恢复提示）按影响 1 万–10 万会话、转化损失 0.3%–1.5%、客单 180–350 元估，区间端点同侧配对后单次损失 **0.54 万–52.5 万元**（下界 1 万×0.3%×180 元＝0.54 万，上界 10 万×1.5%×350 元＝52.5 万）；把外部 ID/UX 交付验收从 2–5 人日/轮压到 0.5–1.5 人日/轮、每季 6–15 轮即 24–60 轮/年，年省 **12–270 人日**（下界 24×(2−1.5)，上界 60×(5−0.5)）。两端都是极值配对而非典型值，落地前按真实会话量与迭代轮次重算（均为业务假设）。
- **成本与前置（业务假设）**：最小集是 10–20 条启发式问句规则库 + 控件锚点命名规范 + 异常路径录屏，量级 **0.5–1.5 人月**；无埋点指标时只能出 `unmeasurable` 条款。
- **实施难度**：⭐⭐⭐☆☆；难在锚点与指标对齐及组织上接受"不可机器复核即阻断"，不在模型调用。
- **优先级**：⭐⭐⭐⭐☆；DTC 独立站、App 订阅流等高交互资产优先；纯实物（模具、包装结构）不适用，走 IO-05 验证类卡。
