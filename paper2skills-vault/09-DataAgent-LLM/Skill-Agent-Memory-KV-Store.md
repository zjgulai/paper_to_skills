---
title: Agent 长期记忆 KV 存储设计 — 跨会话业务上下文保持
doc_type: knowledge
module: 09-DataAgent-LLM
topic: agent-memory-kv-store
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Agent Memory KV Store — 记忆系统的难点不是存，是"什么时候不许当事实用"

> **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 ↔ CVS-03 Tool/MCP/API 连接 | **类型**: 工程规则型（非论文萃取）
> **反直觉来源**：Agent 出错的常见形态不是"没记住"，而是**记住了不该当事实的东西**——
> 一次口头猜测被写成永久记忆，下一次会话以权威口吻复述；或者过期口径仍在被读出。
> 所以 KV 记忆的设计核心是**读取三态**（fresh / expired / unknown）与**写入准入**，不是命中率。

---

## ① 算法原理

### 四条设计规则

```
1) 作用域(scope)是主键的一部分：user:cn 的记忆绝不能出现在 user:de 的会话里
2) 每条记忆带 ttl_days + source + authority；长期记忆（≥30 天）无 source → 拒写
3) 读取只返回未过期条目；查不到返回 unknown，**绝不返回默认值**
4) 冲突消解按 (authority, written_day) 取胜，并报告被覆盖条目数（可审计）
```

第 3 条最容易被违反：查不到时给个默认值看似"体验更顺"，实际是**让猜测伪装成记忆**，
下游 Agent 无从区分"系统知道"和"系统没数据"，错误会被一路放大。

### 写入必须幂等

同一 `(scope, key, value, source)` 重复写不能增殖，否则长会话跑几周后记忆表无界膨胀，
检索时相互稀释。幂等的做法是去重键命中后只**延长 ttl / 提升 authority**，不新增条目。

### 治理视图

`audit()` 输出三件事：过期条目数、同作用域同 key 的值冲突、（接入告警后可加）长期无来源条目。
没有这一视图，记忆库会变成"没人敢删也不敢信"的沉积层。

---

## ② 母婴出海应用案例

### 场景 A：客服 Agent 的跨会话政策例外

**痛点**：某 SKU 因批次问题给了客户"无条件换货"的例外口径，人工客服知道，
但会话结束后 Agent 失忆，下一轮对话按标准政策回复，客户投诉"前后不一致"。

**做法**：例外口径写入记忆时带 `scope=sku:B-012`、`source=工单号`、`authority=3`、`ttl_days=14`；
后续会话按 scope 读取，读到 `fresh` 才引用并在回复里附来源；14 天后自动变 `expired`，
Agent 转人工确认而不是继续按例外答。

**量化产出**：例外口径在有效期内被稳定复用；到期后不再被当作现行口径，
消除"半年前的特殊政策被今天的机器人当成常态"这类客诉源头。

### 场景 B：补货 / 投放工作流的口径记忆

**痛点**：Agent 每次跑数都要重新问"这个毛利口径是哪个版本、谁定的"，
答案在聊天里飘着，下一次又问一遍；不同会话给出不同数字。

**做法**：把口径决定写成记忆（`source=会议纪要链接`，长期 ttl 必须有来源，无来源直接拒写），
临时试算结论只允许短 ttl；读取时按 (authority, written_day) 消解冲突并报告被覆盖数，
让"用的是哪一版"成为可读字段而非追问结果。

**量化产出**：口径类追问从每轮 1~2 次降到 0；试算结论不会因写成长期记忆而污染正式口径。

---

## ③ 代码模板

```python
LONG_TTL_DAYS = 30


class Memory:
    """Agent 跨会话记忆 KV：写入要有来源、读取要按作用域隔离、过期要显式 unknown。"""

    def __init__(self):
        self.entries = []

    def write(self, key, value, scope, as_of, ttl_days, source=None, authority=1):
        """长期记忆必须有来源。

        ttl ≥ LONG_TTL_DAYS 却没有 source → 拒写：把一次性猜测沉淀成"事实"，
        会在后续会话里以权威口吻复述出来，是最难归因的污染。
        """
        if ttl_days >= LONG_TTL_DAYS and not source:
            return False
        dedup = (scope, key, repr(value), source)
        for e in self.entries:
            if e["dedup"] == dedup:                       # 同一事实重复写不增殖
                e.update(ttl_days=max(e["ttl_days"], ttl_days), authority=max(e["authority"], authority))
                return True
        self.entries.append({"dedup": dedup, "scope": scope, "key": key, "value": value,
                             "written_day": as_of, "ttl_days": ttl_days, "source": source,
                             "authority": authority})
        return True

    def candidates(self, key, scope):
        return [e for e in self.entries if e["key"] == key and e["scope"] == scope]

    def read(self, key, scope, as_of):
        """只读同作用域、且只读未过期条目；返回三态而不是猜一个默认值。"""
        live = [e for e in self.candidates(key, scope) if as_of - e["written_day"] <= e["ttl_days"]]
        if not live:
            return {"state": "expired" if self.candidates(key, scope) else "unknown", "value": None}
        best = max(live, key=lambda e: (e["authority"], e["written_day"]))
        return {"state": "fresh", "value": best["value"], "authority": best["authority"],
                "source": best["source"], "superseded": len(self.candidates(key, scope)) - len(live)}

    def audit(self, as_of):
        """治理视图：过期条目、无来源长期条目、同作用域同名冲突。"""
        stale = [e for e in self.entries if as_of - e["written_day"] > e["ttl_days"]]
        keys = {}
        for e in self.entries:
            keys.setdefault((e["scope"], e["key"]), set()).add(repr(e["value"]))
        return {"stale": len(stale), "conflicting_keys": [k for k, v in keys.items() if len(v) > 1]}


def run_demo():
    m = Memory()
    assert not m.write("budget_owner", "投放组-李", "user:cn", 1, ttl_days=180), "长期记忆缺来源必须拒写"
    assert m.write("budget_owner", "投放组-李", "user:cn", 1, ttl_days=180, source="ticket-812")
    assert m.write("sku_priority", ["B-01", "B-07"], "user:de", 3, ttl_days=7, source="meeting-0930")

    got = m.read("budget_owner", "user:cn", 10)
    assert got["state"] == "fresh" and got["value"] == "投放组-李"
    assert m.read("budget_owner", "user:de", 10)["state"] == "unknown", "作用域隔离：A 的记忆不得出现在 B 的会话"

    assert m.write("sku_priority", ["B-09"], "user:de", 12, ttl_days=7, source="meeting-1002")
    newer = m.read("sku_priority", "user:de", 13)
    assert newer["value"] == ["B-09"] and newer["superseded"] == 1, "同权威下新值胜出并报告被覆盖数"
    assert m.read("sku_priority", "user:de", 40)["state"] == "expired", "TTL 到期不得继续当事实用"

    before = len(m.entries)
    m.write("budget_owner", "投放组-李", "user:cn", 20, ttl_days=180, source="ticket-812")
    assert len(m.entries) == before, "同一事实重复写必须幂等，否则记忆无界膨胀"

    m.write("promo_cap", 0.15, "user:cn", 21, ttl_days=10, source="policy", authority=3)
    m.write("promo_cap", 0.30, "user:cn", 25, ttl_days=10, source="chat-guess", authority=1)
    top = m.read("promo_cap", "user:cn", 26)
    assert top["value"] == 0.15 and top["authority"] == 3, "高权威来源应压过后写入的低权威猜测"

    audit = m.audit(60)
    assert audit["stale"] >= 1 and audit["conflicting_keys"], f"治理视图要能列出过期与冲突：{audit}"
    print(f"[✓] Agent 记忆 KV 测试通过（无来源长期写被拒；作用域隔离；同权威新值覆盖旧值并报 superseded、"
          f"过期后返回 expired 而非旧值；重复写幂等（条目数不变）；authority=3 的政策压过 authority=1 的猜测；"
          f"审计 stale={audit['stale']} conflict={len(audit['conflicting_keys'])}）")


if __name__ == "__main__":
    run_demo()
```

**接真实存储时**：`entries` 换成带索引的 KV/表（scope+key 为主键前缀），
`as_of` 用真实时间戳，`authority` 由来源系统类型映射（政策文档 > 工单 > 聊天）；
读取三态必须一路传到前端，`unknown` 显示为"无记录"而不是空白默认值。

---

## ④ 技能关联

- **前置**：[[Skill-Agentic-Memory-Management]]（记忆的生命周期管理，本卡是它的存储与准入约束）
- **可组合**：[[Skill-Long-Term-Preference-Memory]]（用户长期偏好是一种低权威、短时效的记忆，需按本卡规则隔离）
- **可组合**：[[Skill-Memory-as-Action]]（把"写记忆"当成有副作用的动作来治理：拒写无来源长期条目就在这里生效）
- **延伸**：[[Skill-LLM-Session-Personalization-Cache]]（会话缓存与持久记忆要分层，缓存不得伪装成事实来源）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 口径/例外类追问消除：按每会话平均 1.5 次重复确认、每次 2 分钟计，10 万会话/年 **省约 ¥5~10 万人力**；
  - "过期政策被当现行"类客诉：一次政策错误回复升级的处置成本常在四位数，
    `expired` 三态把这类错误挡在读取路径上；
  - 幂等写入避免记忆膨胀带来的检索质量下降（膨胀后命中率和准确率一起掉）；
  - **年化综合 ROI：¥6~12 万**（主要是避免错误口径被规模化复用）
- **实施难度**：⭐⭐☆☆☆（不到 100 行；难在让业务方接受"查不到就说查不到"，而不是给个默认值）
- **优先级**：⭐⭐⭐⭐☆（任何多轮 Agent 工作流的地基；缺它时上层 Skill 的结论不可复现）
