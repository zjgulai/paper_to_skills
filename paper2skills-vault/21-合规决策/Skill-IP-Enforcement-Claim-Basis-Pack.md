---
title: IP-Enforcement-Claim-Basis-Pack — IP 主张证据要件包
doc_type: knowledge
module: 21-合规决策
topic: ip-enforcement-claim-basis-pack
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2312.05103
expert_seats:
  - AGT-043
  - AGT-029
  - AGT-025
roadmap_phase: phase4
---

# Skill Card: IP-Enforcement-Claim-Basis-Pack — IP 主张证据要件包

> **论文**：TMID: A Comprehensive Real-world Dataset for Trademark Infringement Detection in E-Commerce（Ant Group + Monash，数据源自 Alipay，EMNLP 2023 Industry Track，arXiv:2312.05103）| **桥梁**: 21-合规决策 ↔ 19-风控反欺诈 ↔ 25-搜索流量工程 | **业务节点**: `AD-08 品牌资产、知识产权与反仿冒`（catalog 派生 role_node=`UNMAPPED`、role_basis=`none`，法务/知产属独立控制平面无专业节点，责任回落 `AGT-043`；辅节点 `IO-08`→C-028、`CO-07`→C-030） | **席位**: `AGT-043`, `AGT-029`, `AGT-025`
> **反直觉来源**：卡内数字均出自该论文。法律专家只用四要件判定（§2）：192 条带轨迹样本中 139 条侵权，88.49% 的侵权样本提供服务类似、仅 10.07% 提供商品类似（描述性统计，非成立条件）；线上召回型 ensemble recall 92.8 而 precision 只有 7.1（Table 2, §4.2）——机器命中不能直接立案。
> **业务桥**：现有 IP 卡答"会不会侵权"，本卡答"能不能索赔/下架"：按渠道（DMCA / 平台投诉 / 海关 recordation）建证据要件包，判定层分成文法（论文辖区中国 civil law，§2）与判例法（US DuPont）两套，跨法域结论不可复用。

## ① 算法原理
### 核心思想
实证锚点：卡内数字均出自 arXiv:2312.05103。法律专家只用四要件判侵权——标识近似、商品类似、服务类似、经营关系（§2）；192 条带轨迹样本中 139 条侵权，88.49% 的侵权样本提供服务类似、仅 10.07% 提供商品类似（§2 描述性统计，不构成成立条件）；平台内字段覆盖 98.48%/99.01%/95.58%/92.26%，公开爬取仅 33.76%/41.48%/21.40%（Table 1, §3.4）；注入 33% 专家轨迹使 GPT3.5 zero-shot F1 77.30→88.08，自生成轨迹 F1 跌到 69.38、correctness 42.5%、completeness 25%（Table 4/5, §4.4）。所以立案判据是四要件合取与渠道留证清单，不是把相似度排名直接转成投诉工单。

### 数学直觉
`claimable = candidate ∧ ¬business_relation ∧ (name_sim ≥ τ ∧ (service_sim ∨ goods_sim)) ∧ required_evidence(channel) ⊆ collected ∧ trace_gate`。经营关系是排除项：§2 明确商标权人的子公司使用近似注册名合法（论文原文只到子公司，全文无 licens/authoriz，"授权使用近似名合法"是本卡业务外延、非论文内容），这一件直接决定能否索赔；候选层 recall 92.8 / precision 7.1（Table 2）只做筛选，立案层要人核轨迹（专家轨迹 F1 88.08 vs 自生成 69.38）。渠道要件是集合覆盖：DMCA、平台投诉、海关 recordation 各要不同字段，同一证据包对 A 渠道齐全、对 B 渠道缺项。

### 关键假设与迁移
- 论文辖区是成文法（§2 "civil law system, legal decisions are made mainly based on legal rules"），要件即法条；判例法要换成 DuPont 混淆因素权衡（In re E.I. du Pont de Nemours & Co., 476 F.2d 997 (CCPA 1973)，通行 13 项因素——本卡只自检其中机器可判的 4 项，不等于完整 DuPont 测试）——**DuPont、DMCA、海关 recordation 要件清单与全部阈值均为外部法律框架与业务假设，非论文内容**。
- 股东字段覆盖不足时经营关系抗辩判 BAR_UNKNOWN，交人补证而不是默认无关联；本卡输出"缺哪件证据、哪个渠道可提交、哪个辖区偏弱"，不构成法律意见。

## ② 母婴出海应用案例
### 场景1：商户名仿冒的下架与索赔取证
- **业务问题**：监控告警显示第三方在支付/电商平台以近似名注册商户并提供同类服务，法务被问"能不能下掉、能不能索赔"；运营先按商品近似找证据，结果商品类不同、服务类相同。
- **预期产出**：四要件证据包——服务类似证据排前（依据 §2 描述性占比 88.49% 对 10.07%，只是取证优先级不是成立条件），先排除 §2 的子公司抗辩与本卡外延的授权抗辩，再按 DMCA / 平台投诉 / 海关 recordation 各出成文要件缺项清单，每渠道给 ready / insufficient 标签。
- **三轨验证**：成本是平台内字段覆盖 ≥92% 可直接引用、公开爬取 21.40~41.48% 的字段先补强；合规是逐要件留证可审计；风险是机器命中 precision 仅 7.1，未经人核的自生成轨迹（correctness 42.5%）不可立案。

### 场景2：同一仿冒线索的 CN/US 双辖区主张
- **业务问题**：同一批仿冒注册出现在 CN 与 US 两站，运营想拿一份证据包两边同时投诉，担心一边成立的条件到另一边不成立。
- **预期产出**：同一证据包分辖区出主张强度——CN 成文法走条文要件核对，US 判例法走 DuPont 自检计数（只机器化可判的 4 项，完整测试 13 项须法务权衡）；缺数据记"待补"，不降级为低风险。
- **三轨验证**：成本是证据只采集一次、只切换判定层；合规是权利的地域性，US 结论不覆盖 CN；风险是 DuPont 权衡主观、须外部律师复核，本卡给结构不给意见。
## ③ 代码模板
```python
# 锚定 arXiv:2312.05103：§2 四要件/88.49%vs10.07% / Table1 覆盖率 / Table2 recall92.8 precision7.1 / Table4-5 轨迹质量
# 外部框架（非论文内容）：DuPont、DMCA、海关 recordation 要件清单与全部阈值均为业务假设，须由具名法务签署
import re
SIM_AT, DUPONT_MIN, TRACE_GATE, CAND_MIN = 0.55, 4, 0.50, 0.50   # 业务假设阈值；DUPONT_MIN=4 指机器可判的 4 项支持因素全中（DuPont 完整测试是 13 项，其余 9 项本卡不判）
# 取证优先级（业务假设）：先排经营关系抗辩，再服务类似、最后商品类似；依据是 §2 描述性占比 88.49%/10.07%，不是成立条件
EVIDENCE_PRIORITY = ["business_relation", "service_similarity", "goods_similarity"]
COVERAGE = {"registration_name": 0.9848, "merchant_name": 0.9901, "service_description": 0.9558,
            "slogan": 0.9226, "shareholder_name": 0.3376, "industry_category": 0.4148,
            "tm_industry_category": 0.5238, "tm_ecommerce_type": 0.2140}          # Table 1 (§3.4)
CHANNELS = {"dmca_takedown": ("good_faith_statement", "infringing_item_identification", "owner_contact"),
            "platform_complaint": ("policy_citation", "item_url", "rights_registration_proof"),
            "customs_recordation": ("registration_number", "goods_description", "origin_country")}

def similarity(a, b):
    """3-gram Jaccard，确定性可复算；立案判据是四要件，不是这个分数。"""
    x, y = re.sub(r"[^a-z0-9]+", "", (a or "").lower()), re.sub(r"[^a-z0-9]+", "", (b or "").lower())
    if not x or not y: return 0.0
    if x == y: return 1.0
    ga, gb = ({x[i:i + 3] for i in range(max(len(x) - 2, 1))}, {y[i:i + 3] for i in range(max(len(y) - 2, 1))})
    return round(len(ga & gb) / (len(ga | gb) or 1), 4)

def evidence_grade(field):
    """证据可得性分级（Table 1）：平台内 ≥0.90 一手可用，公开爬取覆盖不足要先补强。"""
    c = COVERAGE.get(field, 0.0)
    return "platform_primary" if c >= 0.90 else "public_supplement" if c >= 0.40 else "weak"

def build_claim_basis(reg, tm, channel, jurisdiction, have, trace):
    """四要件逐件核对 + 渠道缺件清单 + 分辖区主张强度；机器命中只是候选层，立案必须人核。"""
    if float(tm.get("machine_score", 0)) < CAND_MIN:
        return {"verdict": "NOT_CANDIDATE"}             # Table 2：precision 7.1 的召回层不能直接立案
    sim = similarity(reg["name"], tm["mark"]); name_ok = sim >= SIM_AT
    svc, goods = tm["service_class"] == reg["service_class"], tm.get("goods_class") == reg.get("goods_class")
    # 经营关系抗辩：论文 §2 只支持"子公司使用近似名合法"（全文无 licens/authoriz），licensed 半侧是本卡业务外延，须法务举证授权链；股东覆盖 0.3376 查不清记 unknown（fail closed）
    bar = True if reg.get("affiliated_or_licensed") else (
        None if evidence_grade("shareholder_name") == "weak" and not tm.get("ownership_known") else False)
    gaps = sorted([f for f, v in (("service_similarity", svc), ("goods_similarity", goods)) if not v],
                  key=EVIDENCE_PRIORITY.index)          # 服务类似证据排在商品类似前
    if jurisdiction == "case_law":      # DuPont 混淆因素自检（外部框架）：In re E.I. du Pont, 476 F.2d 997 (CCPA 1973) 共 13 项，此处只机器可判的 4 项
        d = int(name_ok) + int(svc) + int(goods) + int(bool(reg.get("channel") and reg.get("channel") == tm.get("channel")))
        ok, note = d >= DUPONT_MIN, "本卡DuPont自检支持因素 %d/4（完整测试13项，余9项须法务权衡；外部框架，非论文内容）" % d
    else:                               # §2 成文法：近似 ∧（服务∨商品）条文要件合取
        ok = name_ok and (svc or goods)
        note = "成文法要件齐全" if ok else "缺条文要件 %s" % gaps
    missing = sorted(e for e in CHANNELS[channel] if e not in have)
    claimable = (bar is False and ok and not missing
                 and float(trace.get("correctness", 0)) >= TRACE_GATE and bool(trace.get("human_verified")))
    verdict = ("CLAIM_BASIS_READY" if claimable else "BAR_UPHELD" if bar else
               "BAR_UNKNOWN" if bar is None else "BASIS_WEAK" if not ok else
               "INSUFFICIENT" if missing else "TRACE_REJECTED")   # Table 5：自生成轨迹 42.5% 被拒
    return {"verdict": verdict, "claimable": claimable, "gaps": gaps,
            "missing_evidence": missing, "note": note, "similarity": sim}

def run_demo():
    # Table 1 覆盖率分级（一手/补强/弱）
    assert (evidence_grade("registration_name"), evidence_grade("tm_industry_category"), evidence_grade("shareholder_name")) \
        == ("platform_primary", "public_supplement", "weak")
    reg = {"name": "BabyMoo", "service_class": "母婴配送", "goods_class": 25}
    tm = {"mark": "Babymoov", "service_class": "母婴配送", "goods_class": 5, "machine_score": 0.70, "ownership_known": True}
    have = {"policy_citation", "item_url", "rights_registration_proof"}
    expert = {"correctness": 0.8849, "human_verified": True}     # 0.8849 = §2 描述性占比（88.49% 侵权样本提供服务类似），非 Table 4 指标（Table 4 只有 F1/Precision/Recall）；此处仅作过 TRACE_GATE 的人核轨迹示例值
    cases = [   # (场景, reg, tm, 渠道, 辖区, 已收集证据, 轨迹, 期望 verdict) —— 七个分支全覆盖
        ("服务类似要件成立", reg, tm, "platform_complaint", "statute_law", have, expert, "CLAIM_BASIS_READY"),
        ("§2 子公司抗辩（licensed 半侧为本卡业务外延）", dict(reg, affiliated_or_licensed=True), tm, "platform_complaint", "statute_law", have, expert, "BAR_UPHELD"),
        ("股东覆盖0.3376查不清fail closed", reg, dict(tm, ownership_known=False), "platform_complaint", "statute_law", have, expert, "BAR_UNKNOWN"),
        ("Table2 机器召回分低", reg, dict(tm, machine_score=0.30), "platform_complaint", "statute_law", have, expert, "NOT_CANDIDATE"),
        ("Table5 自生成轨迹0.425被拒", reg, tm, "platform_complaint", "statute_law", have, {"correctness": 0.425, "human_verified": True}, "TRACE_REJECTED"),
        ("DMCA 三要件齐", reg, tm, "dmca_takedown", "statute_law", have | set(CHANNELS["dmca_takedown"]), expert, "CLAIM_BASIS_READY"),
        ("海关 recordation 缺件", reg, tm, "customs_recordation", "statute_law", have, expert, "INSUFFICIENT"),
        ("US 判例法 DuPont 不足", reg, tm, "platform_complaint", "case_law", have, expert, "BASIS_WEAK"),
        ("CN 成文法条文要件缺失", {"name": "NestCalm", "service_class": "喂养用品", "goods_class": 21}, tm, "platform_complaint", "statute_law", have, expert, "BASIS_WEAK"),
    ]
    for name, a, b, c, j, h, t, want in cases:
        assert build_claim_basis(a, b, c, j, h, t)["verdict"] == want, name
    out = build_claim_basis(reg, tm, "platform_complaint", "statute_law", have, expert)
    assert out["similarity"] == 0.8333 and out["gaps"] == ["goods_similarity"] and out["note"] == "成文法要件齐全"
    dual = build_claim_basis(reg, dict(tm, service_class="宠物食品", goods_class=7), "platform_complaint", "statute_law", have, expert)
    assert dual["gaps"] == ["service_similarity", "goods_similarity"], dual["gaps"]   # 排序断言打在 build_claim_basis 输出上：双缺时服务类似证据排在商品类似前
    assert build_claim_basis(reg, tm, "customs_recordation", "statute_law", have, expert)["missing_evidence"] == \
        ["goods_description", "origin_country", "registration_number"]
    print("平台投诉", out["verdict"], "缺口", out["gaps"], "近似", out["similarity"], "| CN成文法→True, US判例法→BASIS_WEAK")
    print("[✓] IP主张证据要件包测试通过")

if __name__ == "__main__":
    run_demo()
```
## ④ 技能关联
- **同域分工**：[[Skill-IP-Infringement-Risk-Scan]]——它答"会不会侵权"（上架前风险分级），本卡答"能不能索赔/下架"（主张要件与渠道证据），共用近似阈值口径但输出物不同。
- **候选输入**：[[Skill-IP-Trademark-Brand-Monitoring]]——监控命中给本卡喂候选，recall 型告警必须过本卡要件核对才能转投诉动作。
- **可组合**：[[Skill-Counterfeit-Detection-Supply-Chain]]——实物鉴定证据补强商品类似与来源要件。
- **反向承接**：[[Skill-Amazon-Account-Appeal-Strategy]]——被对方投诉时按同一要件结构做反向举证。

## ⑤ 商业价值评估
- **ROI 预估（业务假设，非生产事实）**：按渠道齐件的主张包把"要不要投诉"从律师逐案起卷变成缺项清单核对，单次下架材料准备从数天压到小时级；取证重心押错（§2 描述性统计：88.49% 的侵权样本提供服务类似、仅 10.07% 提供商品类似，是样本构成不是成立条件）时，只按商品侧单腿取证的案件更容易要件不齐被打回，一次误立案的账号与渠道代价远高于建包成本。
- **实施难度**：⭐⭐⭐☆☆；要件与清单本身轻，成本在平台内/公开字段接入、渠道要件的结构化维护与法务复核流程。
- **优先级**：⭐⭐⭐⭐☆；已有 IP 监控告警但缺"可否主张"判定层的席位优先，与上架前风险扫描构成事前—事后闭环。
