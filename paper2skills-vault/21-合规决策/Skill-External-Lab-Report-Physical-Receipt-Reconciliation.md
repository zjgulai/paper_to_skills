---
title: External Lab Report Physical Receipt Reconciliation — 外部实验室报告与实物回执对账
doc_type: knowledge
module: 21-合规决策
topic: external-lab-report-physical-receipt-reconciliation
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2509.11773
expert_seats: [AGT-013, AGT-010, AGT-044]
roadmap_phase: phase4
---

# Skill Card: External Lab Report Physical Receipt Reconciliation — 外部实验室报告与实物回执对账

> **论文**：AgenticIE: An Adaptive Agent for Information Extraction from Complex Regulatory Documents（arXiv:2509.11773v3，首发 2025-09-15 / v3 2026-01-14；ZHAW + NEC Labs Europe，**preprint，未录用会议版**）
> **arXiv**：2509.11773 | **桥梁**：21-合规决策 ↔ 22-数据采集工程 ↔ 16-智能体工程 | **席位**：`AGT-013`（求证）、`AGT-010`（实物回执模态回退）、`AGT-044`（EU 法规字段集）
> **反直觉来源**：报告"能不能读出来"不等于"能不能独立复核"。固定元数据键（报告号/厂商）字段可得性 SA Agent 已达 1.000，真正卡住的开放嵌套必测项 EM 仅 0.321；让抽取器自证抽取结果＝同源污染，门禁语义必须 WITHHELD≠PASS。
> **业务桥**：母婴出海的第三方检测报告（SGS/Intertek/TÜV）与欧盟 DoP 同构——法规规定必测项、实验室自选版式、扫描件与原生 PDF 混杂、签发方语言 ≠ 采购台账语言。这是 BVS-02「受控外部回执」门禁的核真环节。
> 卡内数字均出自该论文（§号/Table 号见表注）。

---

## ① 算法原理

**实证锚点**：在"内容由法规规定、版式由厂商自选"的 DoP 申报文档上（80 份 / 174 页 / 15,332 条专家标注），agentic 抽取的开放嵌套键 KIE 精确匹配 EM = **0.321**，高于 GPT-4o 的 **0.240**；基线崩塌最大的语向 En(查询)→De(文档) **0.352 vs GPT-4o 0.143**（Agent 绝对分最低格实为 De→En **0.244**）；而固定元数据键的字段可得性 SA **Agent 1.000，GPT-4o 0.991，GPT-4o-V 0.976**（单元格最低 GPT-4o-V De→De **0.941**）（§3.3 Table 1、§6.1 Table 2/3）。增益全部集中在"开放嵌套键 + 跨语言"，不在报告编号那层。

**核心思想**：把对账拆成**两段式必测项矩阵**。Fixed Schema 层＝法规强制、可枚举的必测项名（查齐全性 + 值精确匹配）；Open Schema 层＝每个必测项下的动态规格值 + 单位（键跨产品变化，靠可发现子键的环路解）。评分口径用 **EM 而非语义相似度**——§2 明确"近似可能导致选取不合规材料"，值+单位必须精确匹配，近似在合规上等于错判。

**三条可迁移机制（§4）**：
1. responder 验证门（§4.4）：验证器同时收到"原始文档 + 抽取结果"，未过验证即**扣留结果**（withholds）回 planner 重规划，而非退回低置信值 → 落卡三态 **PASS / FAIL / WITHHELD**。
2. 实体消解（§2 C1）：报告编号 / 样品批次 / SKU / 型号 四元组的跨页链接缺任一即记 WITHHELD，因失败源于"product code 链到不相交表格的规格"这类非局部依赖。
3. 验证与抽取物理分离（§4.2 护栏3）：不得"选 QA 工具做 verification"，抽取器不能自证抽取结果。

**边界**：论文域是建筑产品 DoP（EU 305/2011、574/2014），12 键需换成母婴必测项；语料仅 80 份 / 两语言，**跨源多文档消解论文未做实验**，本卡只借机制不引数字；论文自陈为辅助工具、非替代人工（Limitations, p9）。

## ② 母婴出海应用案例

### 场景1：EN 71-3 重金属迁移报告核真

- **业务问题**：德/英文 SGS 报告扫描件，采购台账要判"某 SKU 的可迁移铅是否达标"，报告里必测项名固定、项下每层材质规格却是开放嵌套键，且型号跨页引用。
- **预期产出**：Fixed 层判必测项齐全性，Open 层逐格输出"值+单位 EM"，四元组断链或无独立复核时整格记 WITHHELD，产出 PASS/FAIL/WITHHELD 三态对账表而非单一"通过"。
- **三轨验证**：成本是页级 OCR 回退 + 一次独立复核调用；合规上确保"没读到"不被下游当"测过了"；风险是扫描件 OCR 噪声让 0.5mg/kg 被读成 0.5（单位丢失→FAIL，非近似通过）。

### 场景2：CPSIA 实物回执与报告批次对账

- **业务问题**：工厂提交的实物回执（样品批次码）与 CPC 报告的样品编号、SKU、生产批次不在同一文档，需跨源对齐后才能确认"这份报告测的就是这批货"。
- **预期产出**：把 lab↔report↔sample↔SKU 建成四元组链接图，任一链接缺失即记该 SKU 的合规回执为 WITHHELD，进入人工复核而非自动放行。
- **三轨验证**：成本是主数据映射表维护；合规上支撑 BVS-02 受控外部回执门禁；风险是论文只做单文档内跨页消解，跨源消解这一半需自建验证集、不能套论文数字。

## ③ 代码模板

```python
# 两段式必测项矩阵 + responder 三态门（arXiv:2509.11773 §3.1/§4.2/§4.4/§5.1）
def norm(s): return "".join(str(s).lower().split())          # §5.1 EM 口径：去空白 + 小写
def em(pred, gold): return 1.0 if norm(pred) == norm(gold) else 0.0   # §2 值+单位精确，近似=0

def reconcile(doc, gold_fixed, keys):
    got = doc["fixed"]
    cell_em = [em(got.get(k, ""), gold_fixed.get(k, "")) for k in keys]
    fixed_em = sum(cell_em) / len(keys)
    missing = [k for k in keys if not str(got.get(k, "")).strip()]   # 该格根本没读到，EM 却可能给满分
    linked = all(doc["identity"].get(f) for f in ("report_no", "batch", "sku", "model"))  # §2 C1 跨页ID
    if not linked or not doc.get("independent_verified") or missing:
        return fixed_em, "WITHHELD"   # §4.4 responder 扣留 + §4.2 抽取器不得自证 + 没读到≠通过
    return fixed_em, ("PASS" if fixed_em == 1.0 else "FAIL")

KEYS = ["lab_body", "standard", "report_no", "value_with_unit"]
GOLD = {"lab_body": "SGS", "standard": "EN71-3", "report_no": "R-2026-8891", "value_with_unit": "0.5mg/kg"}
PASSDOC = {"identity": {"report_no": "R-2026-8891", "batch": "B7", "sku": "SKU-1001", "model": "M-3"},
           "fixed": dict(GOLD), "independent_verified": True}
BROKEN = {"identity": {"report_no": "R-2026-8891", "batch": None, "sku": "SKU-1001", "model": "M-3"},  # 样品批次断链
          "fixed": dict(GOLD), "independent_verified": True}
SELFPROVE = {"identity": PASSDOC["identity"], "fixed": dict(GOLD), "independent_verified": False}      # 抽取器自证
UNITERR = {"identity": PASSDOC["identity"], "independent_verified": True,
           "fixed": {**GOLD, "value_with_unit": "0.5"}}                                                 # 单位丢失
GOLD_NOVAL = {k: v for k, v in GOLD.items() if k != "value_with_unit"}                                  # 必测项矩阵少一格
MISSDOC = {"identity": PASSDOC["identity"], "independent_verified": True, "fixed": dict(GOLD_NOVAL)}    # doc 侧同缺该键

assert reconcile(PASSDOC, GOLD, KEYS) == (1.0, "PASS")            # 齐全+精确+已独立复核 → 放行
assert reconcile(BROKEN, GOLD, KEYS)[1] == "WITHHELD"            # 断链即使全命中也不放行
assert reconcile(SELFPROVE, GOLD, KEYS)[1] == "WITHHELD"         # 无独立复核=扣留，不是 PASS
assert reconcile(UNITERR, GOLD, KEYS) == (0.75, "FAIL")          # 0.5≠0.5mg/kg 精确匹配失败
assert reconcile(BROKEN, GOLD, KEYS)[1] != reconcile(PASSDOC, GOLD, KEYS)[1]  # WITHHELD ≠ PASS
assert reconcile(MISSDOC, GOLD_NOVAL, KEYS)[0] == 1.0       # 双侧同缺→EM 虚高到满格（陷阱本身）
assert reconcile(MISSDOC, GOLD_NOVAL, KEYS)[1] == "WITHHELD"  # doc 缺键不得记 PASS，与"没读到≠通过"同门禁
print("PASS / FAIL / WITHHELD 三态判定 + 固定层 EM 正常")
print("[✓] 外部实验室报告-实物回执对账自检通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Product-Safety-Testing-Requirements]]：提供母婴必测项矩阵的字段清单，是本卡 Fixed 层的输入源。
- **前置/可组合**：[[Skill-Document-Intelligence-Parsing]]：文档智能取证与页级 OCR 回退链（§5），产出"哪些页是图像层"这一廉价可疑信号。
- **可组合**：[[Skill-Verifier-Judgment-Transport-Provenance-Gate]]：验证门与独立复核的通用形态，对应本卡 responder（§4.4）。
- **可组合**：[[Skill-Hash-Chained-Source-Document-Audit-Trail]]：把每格三态判定与过程证据固化为可复核台账。
- **延伸技能**：[[Skill-Pre-Launch-Compliance-Gate]]：对账三态作为上架门禁，WITHHELD 转人工复核而非自动放行。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一张漏判的不合规检测报告对应下架、召回或海关扣货，损失常以万至数十万元计；对账门禁把"没读到"从静默通过改为显式 WITHHELD，价值在于消除假通过。注意 agentic 全环相对 GPT-4o 基线 ≈ 17× 成本（312.6 vs 18.1 USD）、12× token（38.7M vs 3.2M）、13× 时长（1180.2 vs 89.8 min）跑完 KIE+QA 全量（§6.3 Figure 7），故只对高客单/高风险 SKU 首批报告走全环，其余走 Fixed 层闭集抽取 + 抽检（业务假设口径）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在母婴必测项矩阵的结构化、跨源主数据映射与独立复核调用接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；直接支撑 BVS-02「受控外部回执」硬门禁，涉及质量放行与合规追责，优先落地。
