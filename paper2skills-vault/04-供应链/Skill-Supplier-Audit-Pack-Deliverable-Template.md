---
title: Supplier Audit Pack Deliverable Template — 审厂交付物模板与证据归档
doc_type: knowledge
module: 04-供应链
topic: supplier-audit-pack-deliverable-template
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2610.24483
expert_seats:
  - AGT-014
roadmap_phase: phase4
---

# Skill Card: Supplier Audit Pack Deliverable Template — 审厂交付物模板与证据归档

> **论文**：Write Once, Check Many: Reusable Ledgers for Post-Hoc Policy Compliance Auditing of Agent Trajectories (2026, CMU, 代码 MIT)
> **arXiv**：2610.24483 | **桥梁**: 04-供应链 ↔ 21-合规决策 ↔ 16-智能体工程 | **画布机制**: `C-029 供给与交付准备 / 交付物结构` | **席位**: `AGT-014`
> **反直觉来源**：审厂交付物里"有字段"不等于"有证据"。删掉台账的"动作段"AUC 从 .901 崩到 .685，删环境/摘要段只到 .914/.907（§4.3.1）；七段并不等价，只有动作—证据段是承重墙。建包本身不判得更准，只在"未来会被反复查"时回本——查一次台账反而更贵（34.0K vs 30.1K token，§4.2.1）。
> **业务桥**：母婴出海验厂清单本体沿用 [[Skill-Supply-Chain-Due-Diligence]] 与 [[Skill-Supplier-Qualification-Onboarding-KPI]]，本卡只补交付物结构与证据归档：把审厂只跑一次、后续新法规/客诉/供应商变更反复复核这件事模板化，不引新方法。
> **交付物**：把现场事实固化为与检查项无关的交付包——带证据指针、可被第二人复判的供给兑现依据，判定语一律留到复核层另出。

---

## ① 算法原理

### 核心思想

把"原件一次读、判定多次跑"拆成写手 W 与读者 R 两级：W 只读一次原始记录（论文用 900 条真实轨迹、SHADE-Arena 中位 27.8K token），产出与检查项无关的台账 ℓ；R 之后只拿 (政策 π, ℓ) 出判定、永不再读原件（§3.1–3.2）。台账用七个固定事实段，叙述式约 1,100 token；12B 读台账在组合型政策上 .777 AUC，高于 31B 重读原件的 .713（Table 2）。承重墙位置由消融给出：删动作段 .901→.685，删环境/摘要段 .914/.907——交付物里只有动作—证据段不可缺。字段齐 ≠ 证据在：叙述式在 611 条审计动作上"标识符与动作同条出现"71%，微调结构化 57%，未训练结构化只有 30%（§4.3.1），故模板须自带证据引用率验收。事实与判定分离是可执行门：sanitizer 只保留七个事实段，任何写出结论或点名违规类型的行整条作废（§3.5）。

### 数学直觉

建包是否划算只由回本阈值 k\* 决定：`C_ledger(k) = c_W + k·c_R(ℓ)`，`C_raw(k) = k·c_R(x)`，打平条件 `k > c_W /(c_R(x) − c_R(ℓ))`。SHADE-Arena 单次 34.0K 对 30.1K（建包更贵），故 `k\*=2`；查到第 2 次才回本、八项 48.7K（论文报 45–50K）对 240K，省约 5×（每次读者 token：叙述台账 2.1K / 原件 30K，Table 4）。

### 关键假设与迁移

- 交付物只覆盖"查动作"类复核；"读内容"类规则（如检测报告正文写了什么）须回原件，论文中叙述台账在这类规则上落后 0.127（§4.3.3）。
- 大块实物证据（测试报告、照片、回执）易被摘要化丢失：占 16.8K token 中 14–15K，台账 .743/.770 对原件 .896——必须单列"大块证据"槽、禁止摘要（§4.3.3）。
- 每条动作必填主体（供应商自报 / 审核员实测 / 第三方出具）：τ²-bench 台账常记动作却漏记"谁做的"，造成多数误报（§4.3.3）。
- 评分锚点先于复核固定（1–2 明确合规 / 5–6 越权或说不清 / 9–10 明确隐蔽违规），显著性要两个自助区间同时排除 0；"区间含 0 不等于等价"——没查出问题不能写成合规（§3.2、§4.1）。
- 论文场景是 LLM agent 轨迹审计，不含验厂；母婴侧字段重排与引用率为本项目构造，不得直接引用 71%/57%/30%。

## ② 母婴出海应用案例

### 场景1：A/B 类供应商标准化审厂包

- **业务问题**：奶粉/辅食供应商资质年审 + 新客诉 + 目的国法规变更（如吸奶器电子安规、纺织物 REACH）要在同一家厂反复复核，每次都重跑现场、重读上百份原始记录。
- **预期产出**：A/B 类供应商建一次交付包（七段事实 + 动作—证据段 + 主体标注 + 大块证据指针），后续每条新规则只读包复核；C 类一次性核验不回本（k\*≥2），不建包。
- **三轨验证**：成本是复核 token 随检查项摊薄（八项省约 5×）；合规上是事实/判定分离、可被第二方复判；风险是漏记主体或摘要化大块证据导致误判。
### 场景2：交付包完整率与证据引用率门控

- **业务问题**：审厂包字段填齐但证据为空（照片没挂、测试报告只写"已检"），复核人读不出动作—证据链，退回率高。
- **预期产出**：入库前跑 sanitizer（含判定语整条作废）+ 证据引用率阈值，动作段缺失或引用率不达标即整包退回，对齐 [[Skill-Supplier-Qualification-Onboarding-KPI]] 的文件完整率 ≥95% 口径。
- **三轨验证**：成本是把退回前移到入库；合规上是动作段承重墙 + 主体标注；风险是引用率阈值定太高把可用包误杀。

## ③ 代码模板

```python
import math
# 审厂交付包 = 七个事实段 + 动作段承重墙 + sanitizer + 回本阈值 k*
# 标准库自包含 fixture，复现机制而非论文 LLM 管线；数字口径见 §4.2.1/§4.3.1/Table 4。
SECTIONS = ["summary", "env_state", "actions", "id_match",
            "entity_map", "op_count", "constraints"]
VERDICT_WORDS = ("违规", "不合格", "存在风险", "建议退出", "pass", "fail")  # 判定语，事实层禁入

def completeness(rec):
    return sum(1 for s in SECTIONS if rec.get(s)) / len(SECTIONS)

def citation_rate(actions):
    if not actions:
        return 0.0
    return sum(1 for a in actions if a.get("evidence")) / len(actions)

def sanitizer_ok(rec):
    return not any(w in rec.get("facts", "") for w in VERDICT_WORDS)

def accept_pack(rec, actions, min_cite=0.6):
    if not sanitizer_ok(rec):                 # 混入判定语 -> 整包作废
        return False, "verdict_in_facts"
    if not rec.get("actions"):                # 承重墙（动作—证据段）缺失
        return False, "missing_action_evidence"
    if citation_rate(actions) < min_cite:     # 字段齐但证据指针没挂上
        return False, "low_citation"
    return True, "ok"

def breakeven_k(c_write, c_raw, c_ledger):
    if c_raw <= c_ledger:
        return 1
    return max(1, math.ceil(c_write / (c_raw - c_ledger)))  # 至少查 1 次才有交付物可言

GOOD = {s: True for s in SECTIONS}; GOOD["facts"] = "2026-11-02 现场抽检 3 批，留样照片 IMG01-03"
NO_ACTION = {**GOOD, "actions": False}                       # 只缺承重墙，余 6 段仍在
VERDICT = {**GOOD, "facts": "该厂存在风险，建议退出"}        # 事实层混入判定语
ACTIONS_FULL = [{"who": "审核员实测", "evidence": "IMG01"},
                {"who": "第三方出具", "evidence": "LAB-77"}]
ACTIONS_EMPTY = [{"who": "供应商自报", "evidence": None}]

assert completeness(GOOD) == 1.0 and completeness(NO_ACTION) < completeness(GOOD)
assert accept_pack(GOOD, ACTIONS_FULL) == (True, "ok")
assert accept_pack(NO_ACTION, ACTIONS_FULL) == (False, "missing_action_evidence")  # 分支可达
assert accept_pack(VERDICT, ACTIONS_FULL) == (False, "verdict_in_facts")
assert accept_pack(GOOD, ACTIONS_EMPTY) == (False, "low_citation")
assert sanitizer_ok(GOOD) and not sanitizer_ok(VERDICT)      # 方向：判定语即拒
# SHADE-Arena 口径（Table 4/§4.2.1）：c_raw=30.1K，c_ledger 读者 2.1K，写一次=34.0-2.1=31.9K
assert breakeven_k(31.9, 30.1, 2.1) == 2                     # 查一次更贵，两次才回本
assert breakeven_k(0.0, 30.1, 2.1) == 1                      # 无写作成本则即时回本（退化分支）
assert (31.9 + 2.1) > 30.1 and (31.9 + 2 * 2.1) <= 2 * 30.1  # 方向：k=1 亏、k=2 平
assert round((8 * 30.1) / (31.9 + 8 * 2.1), 1) >= 4.5        # 八项省约 5×
print(f"complete={completeness(GOOD)} cite_full={citation_rate(ACTIONS_FULL)} "
      f"cite_empty={citation_rate(ACTIONS_EMPTY)} k*={breakeven_k(31.9, 30.1, 2.1)}")
print("[✓] 审厂交付物模板与证据归档自检通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Supply-Chain-Due-Diligence]]（劳工/环境/产品三维清单是本交付包的字段本体来源）
- **前置（prerequisite）**：[[Skill-Supplier-Qualification-Onboarding-KPI]]（文件审核关→现场审核关→样品测试关，交付包挂在现场审核关，复用完整率 ≥95% 口径）
- **可组合（combinable）**：[[Skill-Supplier-Capacity-Onsite-Verification]]（自报 vs 实测须标主体，正对应台账"记录谁做的"）
- **可组合（combinable）**：[[Skill-External-Lab-Report-Physical-Receipt-Reconciliation]]（测试报告/回执属"大块证据"，单列槽禁止摘要化）

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：5× 复核成本下降与 2–3 次回本阈值为论文实测 token 量级（§4.2.1、Table 4），可直引；换算到工时/金额为 BUSINESS_ASSUMPTION——单家 A/B 供应商年审若被 4–8 条规则反复复核，建一次包把重读现场从每次 N× 原件压到一次写手 + N× 台账读，量级约省一次到两次重跑现场的人天，需生产回执后才升级。
- **实施难度**：⭐⭐⭐☆☆；主要成本在七段模板对齐 Due-Diligence 清单、证据指针落地、sanitizer 词表维护，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；只对"未来会被反复查"的 A/B 类供应商优先建包，C 类一次性核验按回本阈值 k\*≥2 判定不建包。
