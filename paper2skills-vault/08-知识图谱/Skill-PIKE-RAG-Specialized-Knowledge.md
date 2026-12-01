---
title: PIKE-RAG 双增强框架 — 分层知识重构与分解式检索增强
doc_type: knowledge
module: 08-知识图谱
topic: pike-rag-specialized-knowledge
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: PIKE-RAG 分层路由 — 最像的证据不一定是能用的证据

> **论文**：PIKE-RAG: sPecIalized KnowledgE and Rationale Augmented Generation
> **arXiv**：2501.11551 | **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应 ↔ C-051 经营知识整理与维护
> **类型**: 论文萃取（存档 PDF：`papers/08-知识图谱/2501.11551/paper.pdf`）
> **反直觉来源**：分层路由的价值只在**跨层误用确实发生**时才成立。
> ③ 的对照组就是这个证明：纯相似度检索把一条与问题词面最像（0.92）的品牌文案排到第 1，
> 而它对"这批配方能不能蒸汽消毒"毫无用处。**如果所有证据同层，本卡的方法没有任何收益**——这是它的适用边界。

---

## ① 算法原理

### 核心思想

论文把"专用知识增强"拆成两件事：**分层知识重构**（把语料按通用/领域/任务三层重新组织）
与**分解式检索增强**（按问题需要路由到对应层，再在层内检索）。工程化后是一条准入规则：

```
每条证据 → 判它属于哪一层（可多层；判不出=未知层）
问题     → 判它需要哪几层
只允许   → 层集合与需求相交的证据进入上下文
层判不出 / 所需层无证据 → 显式标 INSUFFICIENT，禁止借邻近层作答
```

### 为什么缺层时宁可不答

用邻近层凑答案的产物是"语气专业但不适用"的结论——比明显错误更难发现。
所以 ③ 断言两件事：所需层只满足一部分时标 `PARTIAL`（可用但要注明缺口），
完全无对应证据时标 `INSUFFICIENT` 且准入列表为空。

### 状态与结构约束

| 状态 | 含义 | 下游动作 |
|---|---|---|
| `OK` | 所需层都有证据 | 正常作答 |
| `PARTIAL` | 缺某一层 | 作答但必须标注缺哪层，或降级到"只回答已证实部分" |
| `INSUFFICIENT` | 所需层完全无证据 | 转人工，不允许生成 |
| 未知层 | 证据没有可识别层标记 | 单独计数，作为**知识库治理指标**（这才是它能持续改进的原因） |

前提是实体与标注对齐要先做好：层判错比不判更糟，因为它会带着权威口吻拒掉正确证据。

---

## ② 母婴出海应用案例

### 场景 A：产品安全问答的三层知识组织

**痛点**：客服机器人答"这批 B-07 奶瓶能否蒸汽消毒"时，检索回来的常是通用品牌介绍和电商售后政策
（词面高度相似），真正的材质耐温说明与批次配方通告排在后面，答案因此含糊其辞。

**做法**：把知识库分三层——通用（品牌/物流/客服政策）、领域（材质、耐温、法规标准）、
任务（本 SKU / 本批次配方与公告）；问题需要领域层与任务层，通用层一律不进上下文。
③ 实测：跨层的品牌文案被拒，而纯相似度检索会把它排在第 1。

**量化产出**：安全类问答的上下文从"相关但不可用"变为"分层可用"；
缺任务层时判 `PARTIAL` 并明示缺批次信息，而不是给出一个听起来对的答案。

### 场景 B：合规条款与营销文案分层隔离

**痛点**：营销文案里混进未经证实的功效表述，被 LLM 当作"领域知识"复述，形成对外宣称风险。

**做法**：给每条知识登记层与来源；营销类内容归通用层，
凡涉及功效/安全的问题只允许领域层与任务层证据进入。层标识缺失的条目单独出报表，
由知识 owner 补齐——把它变成可跟踪的治理指标，而不是一次性清理。

**量化产出**：功效类错误宣称在 RAG 输出侧的复发率下降；知识库"层不明"条目数成为周指标。

---

## ③ 代码模板

```python
MARKERS = {
    "L0-general": ("品牌", "物流", "客服", "公司"),
    "L1-domain": ("标准", "耐温", "材质", "法规", "EN71"),
    "L2-task": ("SKU", "批次", "本单", "B-07", "配方"),
}


def detect_layer(text):
    return {ly for ly, ms in MARKERS.items() if any(m in text for m in ms)}


def needed_layers(query):
    out = set()
    if query & {"配方", "材质", "耐温", "消毒"}:
        out.add("L1-domain")
    if any(w in query for w in ("这款", "本批次", "B-07", "我们")):
        out.add("L2-task")
    if any(w in query for w in ("退货", "发货", "客服")):
        out.add("L0-general")
    return out or {"L0-general"}


def route(query, evidences):
    """PIKE-RAG 式分层路由：只保留本问题所需层的证据。

    层判错比不判更糟（会带着权威口吻拒掉正确证据），所以缺层时不借邻近层作答，
    而是显式返回 PARTIAL / INSUFFICIENT。
    """
    need = needed_layers(query)
    admitted, rejected, unknown = [], [], []
    for eid, text, sim in evidences:
        layers = detect_layer(text)
        if not layers:
            unknown.append(eid)
        elif layers & need:
            admitted.append((eid, text, sim, layers))
        else:
            rejected.append((eid, text, sim, layers))
    have = {ly for _, _, _, ls in admitted for ly in ls}
    status = "INSUFFICIENT" if not admitted else ("PARTIAL" if need - have else "OK")
    return {"admitted": admitted, "rejected": rejected, "unknown_layer": unknown,
            "coverage": len(need & have), "needed": len(need), "status": status}


def flat_retrieve(evidences, k):
    return sorted(evidences, key=lambda e: -e[2])[:k]


EV = [
    ("e-sim-wrong-layer", "品牌故事：我们的奶瓶延续人体工学设计，客服 7×24 小时在线", 0.92),
    ("e-domain", "PP 塑料材质耐温约 110 度，符合食品接触材料法规要求", 0.61),
    ("e-task", "本批次 B-07 配方为 PP，说明书标注蒸汽消毒可 100 度 8 分钟", 0.58),
    ("e-no-layer", "随机公告文字若干", 0.30),
]


def run_demo():
    q = {"耐温", "材质", "消毒", "B-07", "配方"}
    r = route(q, EV)
    assert {e[0] for e in r["admitted"]} == {"e-domain", "e-task"}, r["admitted"]
    assert r["rejected"][0][0] == "e-sim-wrong-layer", "相似度最高的跨层证据必须被拒——这是分层路由唯一的存在理由"
    assert r["unknown_layer"] == ["e-no-layer"] and r["status"] == "OK"
    assert r["coverage"] == r["needed"] == 2

    flat = flat_retrieve(EV, 3)
    assert flat[0][0] == "e-sim-wrong-layer", f"对照组：纯相似度会把跨层噪声排到第 1：{[x[0] for x in flat]}"

    partial = route({"耐温", "材质", "B-07", "配方"}, [EV[0], EV[1]])
    assert partial["status"] == "PARTIAL" and partial["coverage"] < partial["needed"], partial["status"]

    missing = route({"B-07", "配方", "耐温"}, [EV[0], EV[3]])
    assert missing["status"] == "INSUFFICIENT" and not missing["admitted"], "所需层无证据时必须判不足，不借邻近层作答"

    same_layer_only = route({"耐温", "材质"}, [EV[1]])
    assert same_layer_only["status"] == "OK", "只需领域层且已满足时应正常放行（说明本方法不总是有增益）"

    print(f"[✓] PIKE-RAG 分层路由测试通过（准入 {len(r['admitted'])} / 拒跨层 {len(r['rejected'])} / "
          f"层不明 {len(r['unknown_layer'])}；词面最像的 0.92 证据被拒而纯相似度检索把它排第 1；"
          f"缺层场景分别判 PARTIAL({partial['coverage']}/{partial['needed']}) 与 INSUFFICIENT；单层需求满足时正常 OK）")


if __name__ == "__main__":
    run_demo()
```

**落地要点**：`MARKERS` 只是演示，真实系统由知识 owner 给每条知识显式打层；
未打层的条目比例要出周报——它决定这套方法能不能持续。

---

## ④ 技能关联

- **前置**：[[Skill-Entity-Resolution-KG-Dedup]]（实体与标注对齐是分层的先决条件，层判错比不判更糟）
- **可组合**：[[Skill-Query2Doc-Query-Expansion]]（先判层再扩展查询，避免把噪声越扩越多）
- **延伸**：[[Skill-Knowledge-Conflict-Detection-LLM]]（层内证据冲突是路由之后的第二道关）
- **延伸**：[[Skill-Decision-Confidence-Calibration-SC]]（PARTIAL 状态的置信度需要校准后才可用于自动放行）
- **可组合**：[[Skill-DeepRAG-Step-by-Step-Retrieval]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-MedRAG-Domain-Vertical-RAG]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 安全/合规类问答的"答得像但不适用"减少：这类答案的处置成本是二次人工复核 + 客诉，
    按 5% 会话命中估算**年省 ¥4~9 万**；
  - 功效类未证实表述被隔离在通用层，降低对外宣称风险（一次警告的整改成本常在四位数美元以上）；
  - "层不明"条目比例成为治理指标，知识整理工作有了可量化的目标；
  - **注意收益边界**：知识全部同层时本卡方法收益为 0，不要为它付架构成本
  - **年化综合 ROI：¥4~9 万**
- **实施难度**：⭐⭐⭐⭐☆（真正的成本是给存量知识补层标注并长期维护）
- **优先级**：⭐⭐⭐☆☆（先做实体对齐与层标注，否则效果不稳定；建议在知识库规模 >5 万条后再上）
