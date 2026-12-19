---
title: Appeal Material Auto Generator — 申诉材料自动生成（证据图组装 + LLM 起草 + 提交回执跟踪）
doc_type: knowledge
module: 09-DataAgent-LLM
topic: appeal-material-auto-generator
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.27844
roadmap_phase: phase4
expert_seats:
  - AGT-027
  - AGT-043
---

# Skill Card: Appeal Material Auto Generator — 申诉材料自动生成

> **论文**：Agentic Governance and Adversarial Verification for Policy-Constrained LLM Healthcare Appeal Generation (AGVF)，arXiv:2609.27844v1（2026-08-20，18 页 7 图，ACM TIST 在审）
> **arXiv**：2609.27844 | **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 ↔ 21-合规决策 | **画布机制**: `C-030 渠道发布与可售核验` | **席位**: `AGT-027`, `AGT-043`
> **反直觉来源**：申诉材料的可靠性瓶颈不在 LLM 文笔，而在写入路径：1000 例合成案中，确定性引用门把无据断言压到 0.000 条/案、违例率 0.0%；拆掉门后每案注入 2.000 条无据断言、违例率 100%（+100 pp）。门控只管断言可采信性，不提高解案率。
> **业务桥**：Amazon/ TikTok Shop 账号或 Listing 申诉的真正成本是「证据图拼不齐 + 无据话术进材料 + 提交后无回执状态」；把政策义务图、带来源的定位证据和单调缺口收缩接到写入门禁上，材料可审计，证据不足时输出缺失清单交人审。

---

## ① 算法原理

### 核心思想

AGVF 把申诉起草建模成固定政策约束图上的五 agent 迭代：政策形式化→证据检索→多轴缺口分析→对抗批评→门控合成，由薄编排器在共享版本化卷宗上推进，而非 agent 自由对话。实证锚点（§5.1–5.6，1000 例合成案，4 张策略图各 250 例，叶义务 6/9/10/9，N=8 轮，每轮揭示 1 项义务，seed 42，mock LLM）：缺陷均值 11.1→1.68，100.0% 案例非递增；单遍 RAG 在 4.0%（40 例）破坏单调性并产出 D=∞；终态 39.6% 达 D=0、60.4% 为有限证据缺口、0 例不可行。零真实患者行，SPARCS 只用 2,196,737 条出院汇总分布做表面参数化；无翻案率疗效证据。

### 数学直觉

状态 `s=(证据 Fs, 约束图 G_K, 断言 δs)`，缺陷 `D(s)=min_{满足前沿} Σ未满足叶权重`；写入门禁 `G(c)=1` 仅当断言 c 的引用集非空且每条引用都落在已核验事实 `F_P`。每轮最多翻一个叶，严格下降轮数受 `ceil(D(s0)/w_min)` 约束，循环再受 N=8 硬顶；终局二选一：完整满足前沿或带定位的缺失义务清单，不靠编造封口。

### 关键假设与迁移

- 政策必须先转成带稳定叶 ID 的机器可读图；平台政策原文歧义时需人工确认，不可由 LLM 自行判定义务。
- 引用门禁是句法可采信性，不等于语义蕴含；措辞是否完全被证据片段支持仍需人审或独立 verifier。
- 论文只有内存态 trace，提交回执跟踪属业务侧工程增量，不得把论文结果外推为回执闭环或真实翻案率。

**实测锚点（首屏数字的含义）**：
`0.000` / `2.000` = 每案无据断言条数（确定性引用门开 / 拆掉门），`0.0%` / `100%` = 对应违例率，首屏 `+100 pp` 即两者之差；口径为 1000 例合成案的开/关对照。

## ② 母婴出海应用案例

### 场景1：账号停用申诉包

- **业务问题**：母婴店因「疑似仿品」被停权，运营把截图、发票、授权链散在聊天记录里，申诉信写满「我们正品」但无一条能定位到平台要求的义务。
- **预期产出**：将平台通知拆成叶义务图，逐项挂带来源的证据片段；无据话术在写入阶段丢弃，终态若仍有缺口则输出缺哪几项授权/批次凭证的清单，再交 AGT-027 提交并保留回执号。
- **三轨验证**：成本是凭证归集与政策图维护；合规上避免虚假陈述触发二次处罚；风险是平台规则变动使旧图过期，需版本绑定。

### 场景2：拒付争议举证材料

- **业务问题**：母婴订单遭遇买家拒付，客服汇总物流签收、聊天承诺和退款记录时把「已签收」写成无来源断言，争议金额与证据版本对不上。
- **预期产出**：按 Dispute ID 组证据图，断言必须引用可定位事实；缺口状态显式列出未取得的签收证明，提交后回执号与终态一起归档，避免重复提交或错过时限。
- **三轨验证**：成本是争议材料结构化；合规上降低无据陈述风险；风险是论文不含资金侧审批与真实回执语义，该段必须按支付机构实际接口实现。

## ③ 代码模板

```python
OBLIGATIONS = ("invoice", "auth", "lot_trace")
EVIDENCE = {"invoice": "inv-2026-001", "auth": "auth-2026-007"}
DRAFTS = [
    {"text": "发票已上传", "ref": "invoice", "direction": "support"},
    {"text": "授权链完整", "ref": "auth", "direction": "support"},
    {"text": "绝对正品保证", "ref": None, "direction": "support"},
    {"text": "批次不可追溯", "ref": "lot_trace", "direction": "exclusion"},
]

def assemble(obligations, evidence, drafts):
    frontier, admissible = set(), []
    for d in drafts:
        ref = d["ref"]
        if d["direction"] == "support" and ref in evidence and ref in obligations:
            frontier.add(ref)
            admissible.append({"text": d["text"], "src": evidence[ref]})
        # 无引用、引用未核验或排除方向一律不得进入共享卷宗
    gaps = [o for o in obligations if o not in frontier]
    return {"frontier": sorted(frontier), "gaps": gaps, "draft": admissible}

r = assemble(OBLIGATIONS, EVIDENCE, DRAFTS)
assert r["frontier"] == ["auth", "invoice"] and r["gaps"] == ["lot_trace"]
assert len(r["draft"]) == 2 and all(a["src"] in EVIDENCE.values() for a in r["draft"])
post = assemble(OBLIGATIONS, dict(EVIDENCE, lot_trace="lot-2026-003"), DRAFTS + [
    {"text": "批次可追溯", "ref": "lot_trace", "direction": "support"}])
assert post["gaps"] == [] and len(post["draft"]) == 3
assert post["frontier"] == ["auth", "invoice", "lot_trace"]
receipt = {"case": "AP-2026-001", "status": "submitted", "id": "RCP-9912"}
assert receipt["status"] == "submitted" and receipt["id"].startswith("RCP-")
print([a["text"] for a in r["draft"]])
print("gaps=", r["gaps"], "receipt=", receipt["id"])
print("[✓] 申诉材料证据图组装与写入门禁自检通过")
```

## ④ 技能关联

- [[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]：工具权限与政策门禁的上游，决定证据检索可触达范围。
- [[Skill-Verifier-Judgment-Transport-Provenance-Gate]]：引用门禁只保证可采信标识，语义蕴含与 provenance 完整性由它承接。
- [[Skill-RAG-Enhanced-Data-Analysis]]：证据检索与来源定位的检索侧底座。
- [[Skill-LLM-as-Judge-Evaluator]]：对抗批评轮在真实 LLM 场景下的评审接口。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非论文结果）**：按每案人工归集与复核 1–3 小时、申诉相关人力成本 80–200 元/小时估算，若自动组装与门禁把人工复核压到 0.5–1 小时，单案节省约 40–500 元；论文 260B 美元/年为美国医疗拒付行政开销量级，仅作动机参照，不可换算为母婴平台收益。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在平台政策图建模、证据源定位与回执接口接入，算法本体为标准库级逻辑。
- **优先级**：⭐⭐⭐⭐⭐；账号停权、拒付与 Listing 下架有明确时限和资金暴露，优先落地「无据断言零进入 + 缺口显式交人审」底线。

<!-- evidence_ref_for_biz_fragment: 按平台义务图逐项挂带来源的证据片段；无据话术在写入阶段丢弃，终态若仍有缺口则输出缺哪几项授权/批次凭证的清单 -->
