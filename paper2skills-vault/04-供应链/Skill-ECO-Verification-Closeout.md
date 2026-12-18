---
title: ECO Verification Closeout — 工程变更验证闭环
doc_type: knowledge
module: 04-供应链
topic: eco-verification-closeout
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2608.24918
roadmap_phase: phase4
expert_seats:
  - AGT-011
---

# Skill Card: ECO Verification Closeout — 工程变更验证闭环

> **论文**：Semantic Graph Unification for Industrial Digital Threads: Bridging 11 Heterogeneous Manufacturing Systems Through Ontology-Driven Knowledge Graphs（GraphUnifier，2026-08-11，cs.AI 单作者预印本，无期刊/DOI，未经同行评审）
> **arXiv**：2608.24918 | **桥梁**: 04-供应链 ↔ 08-知识图谱 ↔ 12-ML基础 | **画布机制**: `C-026 产品验证 / IO-05 样品、测试与产品验证` | **席位**: `AGT-011`
> **反直觉来源**：变更做完不等于变更验完。§8.6 UC-1 里 ECN-2026-007 已实施（进给 2.0→2.5 mm/rev、粗加工循环 180→158 min、刀路 conventional→trochoidal），但工单 NCR 从 0 升到 5 与 3，Fisher 精确检验判显著后该 ECN 停在 `"In Review"` 未放行；而"影响范围"本身是可查的——§8.7 B1 拦掉 24 个跨系统工具（39 次拦截）后 recall 从 1.000 塌到 0.312、precision 仍 1.000，单源视角看不见约七成变更影响。
> **业务桥**：母婴硬件 SKU 的模具、包材、BOM 换料一旦跨过验证关就直进量产和 Listing；没有"变更→受影响版本→工单→NCR"的可复算链路，"已评审"只是会议纪要。

---

## ① 算法原理

### 核心思想

关键实证锚点：§4 把能力问题 CQ4「ECN 如何从 PLM 经工艺路线与 BOM 传播」直接编译成单个 MCP 工具 `get_ecn_full_runtime_impact`，Table 2a 要求它 join **7 个系统**（Teamcenter、SAP、OED、ISA-95、OPC-UA、ISA-18.2、TIA）；§8.6 UC-1 用同一条查询把 ECN-2026-007 追到受影响 ItemRevision、SAP 生产订单、跨 sameAs 的 OED 工单与 CNC 工位，变更前 2 张工单 NCR=0、变更后 2 张分别 5 和 3，`ecn_impact` 判显著后 ECN 停在 `"In Review"`——"工程变更须验证"落成了状态门而不是评审会。

### 数学直觉

影响集 = 沿 `ont:hasBOMLine` 展开的版本可达集，再经 **97 条 owl:sameAs**（12 Material↔ItemRevision、18 ProductionOrder↔WorkOrder、12 Routing↔ProcessPlan）映射到跨系统工单，缺桥即不可达而非"无影响"。断链有三类，缺一即阻断：**缺 BOM 行**、**缺 sameAs 桥**、**受影响版本缺工单映射**（最后一类最容易被写成 `dict.get(k, [])` 而静默变空集）。关单是合取门：三类链路齐 ∧ ChangeNotice↔NCR **双向**绑定（§5 Figure 4 的 18 类交叉引用之一，单向链接计入断链；显著劣化必须至少有一条成对 NCR，"没有 NCR 记录"本身不是通过证据）∧（前后缺陷率不显著 ∨ **具名非空**签核）。

### 关键假设与边界

- §8.7 B3：`ecn_impact` 只占 1 个独占领（ΔTP=1、ΔF1=−0.032），远低于 characteristic_lifecycle / supplier_quality 的 ΔTP=5，属低频不可替代，其显著性不可外推到其他检查项。
- 【待校准·非已校准门】§8.7 B2 同一段落里 Bonferroni 分母自相矛盾：既按「9 strategy families」给 α/N≈0.0056，又称「the current 31 tests」（α/N≈0.0016）。③ 的默认 `n_tests=9` 只是沿用前一个口径，**不是校准过的生产阈值**。③ 里 ECN-2026-088（p=0.003992）即实测反例：按 9 判显著 → 卡 `blocked_evidence_unbound`，按 31 判不显著 → `closeout`，同一条数据因分母不同结论相反。作者另估算 **N>200 个并发检验**校正才成为真约束。落地前必须按真实并发检验数重定分母并留痕，不得把该阈值当已校准门引用。
- §9 + §8.1：11 个源系统全是仿真器，65 信号 manifest 由作者自建并先封存（16 正样本含 1 条 ECN 劣化、49 空样本含 4 条 ECN 空样本，TP=16/FP=0/FN=0/TN=49），F1=1.000 的 95% Clopper-Pearson CI 仅 [0.79, 1.00]，属 verification 而非独立 validation；不含电子签名、ALCOA+ 审计链与 CAPA。

**实测锚点**：停在 `"In Review"` 的 ECN-2026-007 已实施进给 2.0→2.5 mm/rev（粗加工循环 180→158 min）——状态门拦的正是这类已实施未验证的改动。

## ② 母婴出海应用案例

### 场景1：吸奶器主机换料与修模的量产关单

- **业务问题**：泵壳 PP 改 Tritan、模具修型后 PLM 升 ItemRevision，但已投产批次、在途 PO 与已上架参数是否受影响没人能一次答出，评审只留会议纪要。
- **预期产出**：一条变更影响查询给出受影响件号集 + 跨系统工单集 + 前后 NCR/退货率对照 + 放行状态（`blocked_impact_gap` / `blocked_evidence_unbound` / `in_review` / `closeout`），显著劣化未签核一律卡在待评审。无成对 NCR 的显著劣化即使补签也阻断，受影响件缺工单映射按断链处理。
- **三轨验证**：成本是 PLM/ERP/MES/QMS 标识符对齐（论文口径每套行业模板约 1,500–1,600 行配置，§7）；合规上把"变更须验证"变成可复算门；风险是真实系统标识符不像仿真器那样前缀可配，sameAs 须换成概率式实体匹配。
### 场景2：奶嘴流量孔公差变更后的跨渠道版本传播

- **业务问题**：奶嘴孔径公差收紧，同一料号在 Amazon、TikTok Shop、独立站的资料包与尺码表各自为政，渠道页仍写旧参数，退货先于内部发现。
- **预期产出**：以 BOM/图纸版本标签为锚，把 ItemRevision 变更传播到 SKU→Listing 字段→客服话术，逐条记"已换版 / 待复验 / 断链"，断链项具名指派而非默认无影响。
- **三轨验证**：成本是商品主数据须带版本号；合规上避免宣称与实物不一致；风险是跨平台无 sameAs 桥时映射退化为人工比对。

## ③ 代码模板

```python
from math import comb

ALPHA = 0.05
# 演示图数据（自造口径），机制迁移 arXiv:2608.24918 §4 CQ4 / §5 sameAs / §8.6 UC-1
BOM = {"R-PUMP-A": ["R-MOTOR-B", "R-SEAL-C"], "R-MOTOR-B": ["R-BEARING-D"], "R-SEAL-C": [], "R-BEARING-D": [],
       "R-FEED-E": ["R-VALVE-E", "R-MOUNT-J"], "R-MOUNT-J": ["R-VALVE-E"]}   # R-VALVE-E 无行=链断
USED_REV = {"R-PUMP-A": "C", "R-MOTOR-B": "B", "R-SEAL-C": "B", "R-BEARING-D": "A", "R-FEED-E": "F", "R-MOUNT-J": "A"}
SAMEAS = {"PO-1001": "WO-1001", "PO-1003": "WO-1003", "PO-1005": "WO-1005"}  # PO-1007 无桥 → OED 不可达
ORDER_OF = {"R-PUMP-A": ["PO-1001"], "R-MOTOR-B": ["PO-1003"], "R-SEAL-C": ["PO-1007"], "R-FEED-E": ["PO-1005"]}
XREF = {("ECN-2026-007", "NCR-551"), ("NCR-551", "ECN-2026-007"),
        ("ECN-2026-022", "NCR-600"), ("ECN-2026-066", "NCR-777")}  # 只有正向 = 单向断链
ECN = {"ECN-2026-007": dict(root="R-PUMP-A", sup={"R-PUMP-A": "C", "R-MOTOR-B": "B"}, pre=(1, 799), post=(14, 386), ncr=("NCR-551",)),
       "ECN-2026-022": dict(root="R-MOTOR-B", sup={"R-MOTOR-B": "B"}, pre=(2, 600), post=(21, 300), ncr=("NCR-600",)),
       "ECN-2026-011": dict(root="R-SEAL-C", sup={"R-SEAL-C": "B"}, pre=(6, 494), post=(8, 472), ncr=()),
       "ECN-2026-044": dict(root="R-FEED-E", sup={"R-FEED-E": "F"}, pre=(3, 500), post=(19, 300), ncr=()),
       "ECN-2026-033": dict(root="R-BEARING-D", sup={"R-BEARING-D": "A"}, pre=(4, 500), post=(6, 480), ncr=()),
       "ECN-2026-055": dict(root="R-MOTOR-B", sup={"R-MOTOR-B": "B"}, pre=(5, 500), post=(7, 480), ncr=()),
       "ECN-2026-066": dict(root="R-MOTOR-B", sup={"R-MOTOR-B": "B"}, pre=(4, 600), post=(6, 560), ncr=("NCR-777",)),
       # 分母敏感样本：p=0.003992 落在 α/31 与 α/9 之间，见 ① 【待校准】
       "ECN-2026-088": dict(root="R-MOTOR-B", sup={"R-MOTOR-B": "B"}, pre=(2, 350), post=(34, 1100), ncr=())}

def family_alpha(n):
    return ALPHA / n          # 待校准：论文同段既用 9 族又用 31 检验，分母未定，不得当已校准门

def fisher_p_pre_le(a, b, c, d):
    # 单侧 Fisher 精确检验：变更前缺陷数 a 偏小的概率，越小 = 变更后劣化越显著
    r1, r2, k, n = a + b, c + d, a + c, a + b + c + d
    return sum(comb(r1, x) * comb(r2, k - x) / comb(n, k) for x in range(max(0, k - r2), a + 1))

def impact(ecn_id):
    # 影响集 = 沿 BOM 展开件号 → 按被废版本筛选 → 跨 owl:sameAs 桥取 OED 工单；三类断链一律记账
    e, seen, stack, gap, wo, unbridged, orphan = ECN[ecn_id], set(), [ECN[ecn_id]["root"]], [], set(), [], []
    while stack:
        p = stack.pop()
        if p in seen: continue
        seen.add(p)
        if p not in BOM: gap.append(p); continue      # 缺 BOM 行 → 链断记账，不许当作无影响
        stack.extend(c for c in BOM[p] if c not in seen)
    for p in sorted(seen):
        if e["sup"].get(p, "X") != USED_REV.get(p, "X"): continue   # 版本未被作废 → 不入前后对照集
        if p not in ORDER_OF: orphan.append(p); continue             # 受影响件无工单映射 = 断链，不是"无工单"
        for o in ORDER_OF[p]:
            if o in SAMEAS:
                wo.add(SAMEAS[o])
            else:
                unbridged.append(o)               # 缺 sameAs 桥 = §8.7 B1 的单源盲区
    return sorted(seen), sorted(wo), sorted(unbridged), sorted(gap), sorted(orphan)

def bound(ecn_id, sig):
    # 双向证据绑定（§5 Figure 4 的 ChangeNtc↔NCR / §5.2 对称性显式强制）：任何单向链接一律计入断链；
    # 显著劣化必须至少有一条成对 NCR 才放行，零 NCR 只在非显著时才是 §8.1 的合法 ECN 空样本
    one_way = [n for n in ECN[ecn_id]["ncr"] if not {(ecn_id, n), (n, ecn_id)} <= XREF]
    return not one_way and (bool(ECN[ecn_id]["ncr"]) or not sig)

def gate(ecn_id, n_tests=9, signed_by=None):
    # 关单合取门：链路完整 ∧ 证据双向绑定 ∧（不显著 ∨ 具名签核），任一环缺失都不得静默放行
    _, _, unbridged, gap, orphan = impact(ecn_id)
    pre, post = ECN[ecn_id]["pre"], ECN[ecn_id]["post"]
    sig = fisher_p_pre_le(*pre, *post) <= family_alpha(n_tests)
    if unbridged or gap or orphan: return "blocked_impact_gap"        # 查不到 ≠ 无影响
    if not bound(ecn_id, sig): return "blocked_evidence_unbound"      # 单向或无 NCR → 证据不可反查
    if sig and not (signed_by or "").strip(): return "in_review"      # UC-1：空签核不算签核，不因"已实施"关单
    return "closeout"

if __name__ == "__main__":
    assert abs(fisher_p_pre_le(0, 1, 1, 0) - 0.5) < 1e-12            # 手算 0/1 对 1/1：C(1,1)C(1,0)/C(2,1)
    assert abs(family_alpha(9) - 0.005555555555555556) < 1e-12 and family_alpha(201) < 0.00025 <= family_alpha(200)
    assert fisher_p_pre_le(1, 799, 14, 386) < family_alpha(9) and fisher_p_pre_le(6, 494, 8, 472) > family_alpha(9) > family_alpha(200)   # 校正只在大规模咬人
    p88 = fisher_p_pre_le(2, 350, 34, 1100)                          # 待校准实测：同一条 p 跨两个分母结论相反
    assert abs(p88 - 0.003992) < 1e-6 and family_alpha(31) < p88 < family_alpha(9)
    parts7, wo7, unb7, gap7, orp7 = impact("ECN-2026-007")
    assert parts7 == ["R-BEARING-D", "R-MOTOR-B", "R-PUMP-A", "R-SEAL-C"]     # BOM 展开全集
    assert wo7 == ["WO-1001", "WO-1003"] and unb7 == [] and gap7 == [] and orp7 == []   # 版本筛掉 SEAL/BEARING
    assert impact("ECN-2026-011")[2] == ["PO-1007"] and impact("ECN-2026-044")[3] == ["R-VALVE-E"]   # 两类断链各只记一次
    assert impact("ECN-2026-022")[1] == ["WO-1003"]
    assert impact("ECN-2026-033")[4] == ["R-BEARING-D"] and impact("ECN-2026-055")[4] == []           # 受影响件缺工单映射 = 第三类断链
    assert bound("ECN-2026-007", True) and not bound("ECN-2026-022", True)     # 成对可反查 vs 单向
    assert not bound("ECN-2026-066", False)                    # 非显著但有单向链接 → 计入断链，不得直接关单
    assert not bound("ECN-2026-088", True)                     # 显著劣化零 NCR → all(空)=True 的 fail-open 已封堵
    assert bound("ECN-2026-055", False)                        # 非显著零 NCR = §8.1 合法 ECN 空样本
    assert gate("ECN-2026-011") == gate("ECN-2026-044") == gate("ECN-2026-033") == "blocked_impact_gap"
    assert gate("ECN-2026-022") == gate("ECN-2026-066", signed_by="AGT-011") == "blocked_evidence_unbound"
    assert gate("ECN-2026-088", signed_by="AGT-011") == "blocked_evidence_unbound"   # 具名签核不得替代 NCR 证据
    assert gate("ECN-2026-055", signed_by="AGT-011") == "closeout"
    assert gate("ECN-2026-007") == "in_review" and gate("ECN-2026-007", signed_by="AGT-011") == "closeout"
    assert gate("ECN-2026-007", signed_by="") == "in_review" and gate("ECN-2026-007", signed_by="   ") == "in_review"   # 空签核不是具名签核
    _saved = ORDER_OF.pop("R-MOTOR-B")                          # 清空受影响件工单映射 → closeout 必须被拦
    assert gate("ECN-2026-055", signed_by="AGT-011") == "blocked_impact_gap"
    ORDER_OF["R-MOTOR-B"] = _saved
    assert gate("ECN-2026-055", signed_by="AGT-011") == "closeout"                  # 还原即放行 → 拦截确实来自该判定
    XREF.discard(("NCR-551", "ECN-2026-007"))                   # 删掉反向链接 → 双向绑定判据必须拦下
    assert gate("ECN-2026-007", signed_by="AGT-011") == "blocked_evidence_unbound"
    XREF.add(("NCR-551", "ECN-2026-007"))
    assert gate("ECN-2026-007", signed_by="AGT-011") == "closeout"
    assert gate("ECN-2026-088", n_tests=31, signed_by="AGT-011") == "closeout"      # 换分母即翻面 → 阈值未校准
    print(f"ECN-2026-007 受影响件号={parts7} 跨系统工单={wo7} p={fisher_p_pre_le(1, 799, 14, 386):.3e} gate={gate('ECN-2026-007')}")
    print(f"断链即阻断：ECN-2026-011 缺sameAs桥={impact('ECN-2026-011')[2]}，ECN-2026-044 缺BOM行={impact('ECN-2026-044')[3]}，ECN-2026-033 缺工单映射={impact('ECN-2026-033')[4]} —— §8.7 B1 recall 1.000→0.312")
    print(f"待校准：p={p88:.6f} 在 n_tests=9 → {gate('ECN-2026-088')}，在 n_tests=31 → {gate('ECN-2026-088', n_tests=31, signed_by='AGT-011')}")
    print("[✓] ECO变更验证闭环模板测试通过")
```

## ④ 技能关联

- **分界（前置对照）**：[[Skill-Requirement-Change-Impact-Propagation-Review]]：该卡是知识库/需求文档的变更影响传播，本卡是硬件 ECO（BOM、图纸版本、产线工单与 NCR 证据），共用"影响集必须可查询"原则但证据类型不同。
- **前置**：[[Skill-DFM-BOM-Material-Reliability-Analysis]] 给出换料/修模候选即本卡变更项来源；[[Skill-Hardware-Engineering-Requirement-Tolerance-Review]]（同席位 AGT-011）定下的验收条件即本卡前后对照的判定阈值。
- **下游**：[[Skill-Production-Defect-Rate-SPC-Alert]] 与 [[Skill-Data-Drift-Detection]]：关单后由 SPC/漂移监控持续观测变更后缺陷率，补一次性抽样的漏判窗口。
- **可组合**：[[Skill-Supplier-Audit-Pack-Deliverable-Template]]：来料批次与供应商侧证据按交付物台账归档，补足 ChangeNotice↔NCR 之外的证据载体。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次未验证的换料/修模若流入 5 万–20 万件成品，按返工、召回、Listing 重印与客诉赔付单件 12–45 元估，损失量级约 **60 万–900 万元**；把 ECO 关单从会议纪要变成可复算查询，按每季 8–20 次硬件变更、每次省 1.5–4 人日追溯核对，年省约 **50–160 人日**（均为业务假设）。
- **成本与前置（业务假设）**：最小可用集是 PLM-ERP-MES-QMS 四系统的工单/批次标识符对齐，量级 **0.5–2 人月**；仿真器的确定性前缀匹配在生产环境不可复用，须自建概率式实体匹配。
- **实施难度**：⭐⭐⭐⭐☆；难点不在 Fisher 检验，而在跨系统标识符对齐与"断链即阻断"的组织约定。
- **优先级**：⭐⭐⭐⭐☆；涉及模具、食品接触材料或已上架 SKU 参数变更的先做；纯软件/文案变更不适用（那条走 08-知识图谱 的知识库变更影响卡）。
- **阈值不可直接引用**：③ 的 `family_alpha` 分母沿用论文自相矛盾的 9 族口径（同段又写 31 检验），属未校准演示阈值；本卡的"关单可复算"价值在链路与证据双向绑定，显著性判定须先在生产侧按真实并发检验数重定分母并留痕，再谈 ROI 兑现。
