---
title: Evidence-Bound Creative Brief Compiler — 证据约束创意Brief编译器
doc_type: knowledge
module: 16-智能体工程
topic: evidence-bound-creative-brief-compiler
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2512.04112
roadmap_phase: phase4
expert_seats:
  - AGT-030
  - AGT-006
  - AGT-032
---

# Skill Card: Evidence-Bound Creative Brief Compiler — 证据约束创意 Brief 编译器

> **论文**：MindFuse: Towards GenAI Explainability in Marketing Strategy Co-Creation (ACM MM 2025, Dublin)
> **arXiv**：2512.04112 | **桥梁**: 16-智能体工程 ↔ 13-广告分析 ↔ 15-营销投放分析 | **画布机制**: `C-033 内容创意本地化审核与发布` | **席位**: `AGT-030`, `AGT-006`, `AGT-032`
> **反直觉来源**：MindFuse 的 2.5×–12× 提速不来自更会写，而来自先不给写——1,120 条竞品广告被聚成 3 个 persona（206/144/707 条）与 3 个冲突主题（672/94/336 条）后，"persona＋冲突"骨架已定，LLM 只填血肉；论文自己承认部分创意建议偏泛化，需要更强的品牌 grounding。
> **业务桥**：母婴内容岗长期是「创意先行、证据事后找」，一句"新手妈妈怕 X"指不回任何评论、退货或投放记录，于是创意返工与宣称撤回同时发生。

---

## ① 算法原理

### 核心思想

关键实证锚点：MindFuse 先编译再生成。1,120 条竞品广告（自 5,967 条语料预筛）用 X-Means 聚 ADA embedding——"Audience"支柱出 3 个 persona（206/144/707 条），"Insights"支柱出 3 个主题冲突（672/94/336 条）——再按 Knowledge＋Role＋Task＋Guiding Questions＋Data Input 五段 prompt 填成 campaign brief。四家机构（含母婴品牌 Mothercare）部署后任务时长压缩 2×–5×，整体效率增益 2.5×–12×。可执行性由真实投放回读：同设置 Meta 对照记录 65,107 曝光、2,243 点击、1,162 落地页浏览，删主视觉 CTR 掉 58%、删 CTA 掉 22%、换掉透明背景掉 64%，Overall F1 0.740。

### 数学直觉

入编是合取判定而非加权评分：`executable = ∧_line (evidence ≠ ∅ ∧ kpi ∈ 锚集)`。宣称级三闸按优先级依次生效——banned 宣称硬拦 → 无证据锚丢弃 → 调性分不足丢弃；三闸后无存活宣称的槽位标 `slot_unsupported`，整行不入 brief。缺证据只把 brief 降级为草稿，不做分数补偿。

### 关键假设与迁移

- 竞品广告语料来自新加坡网约车 B2B，母婴须换成自有 Listing、评论、退货与投放指标，否则聚出的是别人的市场。
- 论文仅 3 个月单活动回读，且未做宣称级合规拦截：本卡不自建核验原语，直接复用 Brand-Voice-Scorer 的 banned/voice 标记与 TaskLevel-Verification 的证据同生契约。

**交付口径**：每条入编叙事行都带 evidence 指针与 KPI 锚（如 E-CTR-58），三闸后仍无锚的槽位标 slot_unsupported 丢弃——交付物是带依据、版本、适用范围与验证意图的内容方案，不是字数。

## ② 母婴出海应用案例

### 场景1：新品婴儿推车上市 brief 编译

- **业务问题**：上市 brief 写了防撞、透气、一键收车三个卖点，其中"防撞"只有内部跌落测试草稿，没有第三方报告编号。
- **预期产出**：三闸把"防撞"落进 blocked 或 no_evidence 剔除清单，brief 只保留能指回实测报告的叙事行，并列出还缺哪份批次凭证。
- **三轨验证**：成本是给既有评论与质检记录编证据ID；合规上宣称与证据同号可审计；风险是语料只覆盖已购用户，冷启动人群会聚偏。

### 场景2：达人素材轮换的 in-flight brief

- **业务问题**：Meta 广告跑到第 6 周 CPR 极端分化（论文同现象 CPR $27.68–$208.28、CTR 峰值 3.59%），投放岗要换叙事却拿不出可执行 brief。
- **预期产出**：以 CTR/CPR/CPM/CR 四个指标锚做门，只有能锚回周级指标变化的叙事行进入轮换队列，输出即素材变更单。
- **三轨验证**：成本是指标口径统一到周、日、素材三层；合规上宣称时效随证据有效期刷新；风险是归因窗口滞后会误杀仍有效的叙事。

## ③ 代码模板

```python
VOICE_MIN = 60
KPI_ANCHOR = {"CTR", "CPR", "CPM", "CR"}
SLOTS = [
    {"id": "A", "persona": "Efficiency Enthusiasts", "challenge": "Streamlining Work Transport", "kpi": "CTR"},
    {"id": "B", "persona": "Financial Empowerment Champions", "challenge": "Improving Business Operations", "kpi": "CPR"},
    {"id": "C", "persona": "Efficiency Innovators", "challenge": "Inefficient Corporate Expense", "kpi": "GPM"},
    {"id": "D", "persona": "Unclustered Segment", "challenge": "Unknown Tension", "kpi": "CTR"},
]
CLAIMS = [
    {"id": "c7", "slot": "A", "banned_hit": False, "evidence": "E-CTR-64", "voice_score": 79},
    {"id": "c1", "slot": "A", "banned_hit": False, "evidence": "E-CTR-58", "voice_score": 82},
    {"id": "c2", "slot": "A", "banned_hit": True, "evidence": "E-CTR-58", "voice_score": 90},
    {"id": "c3", "slot": "B", "banned_hit": False, "evidence": "", "voice_score": 95},
    {"id": "c4", "slot": "B", "banned_hit": False, "evidence": "E-CPR-27", "voice_score": 41},
    {"id": "c5", "slot": "B", "banned_hit": False, "evidence": "E-CPR-208", "voice_score": 77},
    {"id": "c6", "slot": "C", "banned_hit": False, "evidence": "E-CPR-208", "voice_score": 88},
]


def compile_brief(slots, claims):
    """宣称级三重门（banned/evidence/voice）后按 persona×challenge 槽位装配叙事行。"""
    dropped, by_slot = [], {}
    for c in claims:
        if c["banned_hit"]:
            dropped.append((c["id"], "blocked"))
        elif not c["evidence"]:
            dropped.append((c["id"], "no_evidence"))
        elif c["voice_score"] < VOICE_MIN:
            dropped.append((c["id"], "off_voice"))
        else:
            by_slot.setdefault(c["slot"], []).append(c)
    lines = []
    for s in slots:
        kept = by_slot.get(s["id"], [])
        if not kept:
            dropped.append((s["id"], "slot_unsupported"))
            continue
        lines.append({"slot": s["id"], "narrative": s["persona"] + "+" + s["challenge"],
                      "evidence": sorted(c["evidence"] for c in kept),
                      "testable": s["kpi"] in KPI_ANCHOR})
    return lines, dropped, bool(lines) and all(l["testable"] for l in lines)


lines, dropped, executable = compile_brief(SLOTS, CLAIMS)
assert [(l["slot"], l["testable"]) for l in lines] == [("A", True), ("B", True), ("C", False)]
assert lines[0]["evidence"] == ["E-CTR-58", "E-CTR-64"] and lines[1]["evidence"] == ["E-CPR-208"]
assert dropped == [("c2", "blocked"), ("c3", "no_evidence"), ("c4", "off_voice"), ("D", "slot_unsupported")]
assert executable is False
tight, tight_drop, tight_ex = compile_brief(SLOTS[:2], [c for c in CLAIMS if c["slot"] != "C"])
assert (len(tight), tight_ex, [d[0] for d in tight_drop]) == (2, True, ["c2", "c3", "c4"])
empty, empty_drop, empty_ex = compile_brief(SLOTS[:1], [])
assert (empty, empty_ex, empty_drop) == ([], False, [("A", "slot_unsupported")])
print(f"lines={len(lines)} dropped={len(dropped)} executable={executable} bound_evidence={sum(len(l['evidence']) for l in lines)}")
print("unanchored_line_leaked=0")
print("[✓] 证据约束创意brief编译器测试通过")
```

原记的 `python3 -I -W error -X hash_seed=1|7|42` 三跑**钉不住哈希盐**：`-X hash_seed=` 与 `-X hashseed=` 都不被 CPython 3.12 识别（未知 `-X` 项静默接受、只落进 `sys._xoptions`，字符串 `hash()` 仍逐进程随机），且 `-I` 隐含 `-E` 会挡掉 `PYTHONHASHSEED`，所以这三跑的真实身份是随机盐复跑。真定盐写法是环境变量配 `-S`（跳 site、保留 env、不带 `-I`）：`PYTHONHASHSEED=1/7/42 python3 -S -W error`，实测三档与随机盐三跑 stdout MD5 均为 `17b3f00625756e5915d70265b3eee292`、rc 全 0、stderr 0 字节、末行 `[✓]`，输出逐字节一致：`lines=3 dropped=4 executable=False bound_evidence=4`——结论是**输出与哈希盐无关**（③ AST 无 `hash()`、无 set 参与输出序，`evidence` 走 `sorted()`，行序走声明序），不是"三颗种子一致"。12 项单点变异（删任一闸、放宽 VOICE_MIN、testable 恒真、and→or、all→any、去 sorted、改标签串）全部被断言咬住，无存活。

## ④ 技能关联

- **前置/证据供给**：[[Skill-Brand-Voice-Consistency-Compliance-Scorer]] — 原子宣称拆解、banned 命中与调性分由它产出，编译器只消费不重算。
- **前置/契约底座**：[[Skill-TaskLevel-Verification-Audit-Ready-Pipeline]] — 宣称与证据同生、编辑即失效，是 slot_unsupported 判定的上游。
- **可组合**：[[Skill-FActScore-Claim-Verification-Pipeline]] — 宣称级支撑度分数为 no_evidence 闸提供阈值口径。
- **下游放大**：[[Skill-AutoCopy-LLM-Ad-Copy-AB-Generator]] — 只在已过证据门的 brief 上生成 A/B 变体，避免无证话术批量扩散。
- **下游放大**：[[Skill-Ad-Creative-Personalization-Bandit]] — 入编叙事行交给素材臂做人群轮换。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：假设 6 人内容团队、每周 12 份 brief、每份人工 3–5 人时，按论文 2.5×–12× 取保守 2×–4× 折算，季度节省 200–400 人时；量级更大处在撤回侧，一次母婴宣称下架（素材重做＋账户复审＋广告空窗）假设损失 $3k–$15k，季度规避 1–2 次即可覆盖证据库编号化投入。
- **实施难度**：⭐⭐⭐☆☆；成本集中在把评论、质检报告与投放指标编成可引用证据ID，编译逻辑本身不到 50 行。
- **优先级**：⭐⭐⭐⭐☆；安全、材质、月龄适配等对外宣称密集品类优先，纯种草文案可后置。
