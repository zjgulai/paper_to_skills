---
title: 数据 Agent 执行失败自修复 — 自动重试+降级策略
doc_type: knowledge
module: 09-DataAgent-LLM
topic: data-agent-error-recovery
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: 数据 Agent 执行失败自修复 — 失败先分类，再谈重试，最后才是降级

> **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 ↔ CO-09 订单履约 | **类型**: 工程规则型（非论文萃取）
> **反直觉来源**：自修复最容易做错的地方不是"重试次数不够"，而是**对不该重试的失败也重试**。
> 一个支付/发券工具在超时后重试，会把"可能已经成功"变成"确定重复执行两次"；
> 一个永久错误（字段不存在）重试 3 次只是把一次错误变成三次日志噪声。
> 所以规则是：**先分类，再决定重试还是降级；降级出来的答案必须带标签，不能冒充新鲜结果。**

---

## ① 算法原理

### 失败四分类（决定后续动作，而不是统一重试）

```
permanent          永久错误（表不存在 / 字段拼错 / 参数非法）→ 不重试，直接失败
transient          瞬时错误（限流 / 连接重置 / 5xx）        → 有界重试
dependency         依赖降级（下游服务整体不可用）           → 重试到上限后走降级阶梯
unknown_completion 副作用状态未知（写操作超时，不知成没成） → 禁止自动重试，先对账
```

分类是这张卡的核心：**只有 transient 才配得上"自动重试"这个动作**。

### 三条动作规则

1. **只对幂等操作重试**。写操作重试必须携带幂等键（idempotency key）；没有键就不许自动重试，
   否则"超时"会静默变成"重复扣费 / 重复发券"。这类失败返回 `unknown_completion`。
2. **降级必须带标签**。重试耗尽后允许降级到缓存/近似值，但返回体必须含
   `degraded=True`、`provenance`、`stale=True`，让下游知道这是旧值而不是当前值。
3. **查不到 ≠ 等于 0**。没有缓存可降级时返回 `state="unknown"`、`value=None`，
   **绝不返回 0**——把"没数据"写成 0 会让报表凭空少一截收入，且下游无法分辨。

### 为什么"重试"单独写不成立

只写"失败重试 3 次"的 Agent，在写操作上会制造重复副作用，在永久错误上会浪费配额，
在降级时会把旧数据当新数据。三个坑共用同一句规则即可堵住：**没有分类，就没有正确的重试。**

---

## ② 母婴出海应用案例

### 场景 A：广告 ROAS 拉数失败降级成"昨天数值"

**痛点**：投手早上 9 点看 Agent 的 ROI 看板调价。某天下游报表接口 5xx，
一个只会"失败就报错"的 Agent 让看板空白；一个"失败就重试"的 Agent 转圈 30 秒后仍空白。
真正危险的是第三种实现——**静默返回昨天的 ROAS 但不标注**，投手把它当今天数据，据此砍掉正在起量的 campaign。

**做法**：`roas` 任务按规则走"transient 重试 3 次 → 失败后降级到昨日缓存"，
返回体带 `provenance="stale_cache"`、`stale=True`；看板据此显示
"截至昨日 23:59（今日拉取失败）"，并把当日的调价动作降级为"仅提示不自动执行"。

**量化产出**：投手不会再拿过期 ROAS 当今日读数；"今日拉数失败"从静默变成可见状态，
单次误调价的返工（通常要花半天到一天回滚）被挡在源头。

### 场景 B：退款/打款这类副作用工具的重试风险

**痛点**：跨境 ERP 给已付款订单追加一笔补偿退款时接口超时。Agent 若自动重试，
可能发出第二笔退款；若不重试又可能漏发。两种情况都要人工查账。

**做法**：该类写操作标记 `idempotent=False`，要求携带业务幂等键（如 `order_id+reason_code`）；
无键超时一律返回 `unknown_completion` 并**停在"待对账"**，由对账任务确认到位后才允许继续。
有键时重试是安全的——第二次调用会命中键、被系统识别为同一次退款。

**量化产出**：把"重试"从"看运气"变成"有键才敢重试"；重复退款这类事故的根因
（不是重试本身，而是**无键重试**）被单条规则封死。

---

## ③ 代码模板

```python
"""数据 Agent 失败自修复：先分类失败，再有界重试，最后带标签降级；绝不让降级答案冒充新鲜结果。"""

TRANSIENT = "transient"
DEPENDENCY = "dependency"
PERMANENT = "permanent"
UNKNOWN_COMPLETION = "unknown_completion"


class ToolError(Exception):
    def __init__(self, kind, msg=""):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind


class Runner:
    """按脚本回放的假工具：script[i] = ("ok", value) 或 ("raise", kind)。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.log = []

    def _call(self):
        i = self.calls
        self.calls += 1
        kind, payload = self.script[i] if i < len(self.script) else ("ok", "value")
        if kind == "ok":
            return payload
        raise ToolError(payload)

    def run(self, name, idempotent=True, has_key=False, max_attempts=3, cache=None):
        attempt = 0
        while True:
            attempt += 1
            try:
                return {"status": "ok", "value": self._call(), "attempts": attempt, "degraded": False}
            except ToolError as exc:
                if exc.kind == PERMANENT:
                    raise                                  # 永久失败重试无意义
                if exc.kind == UNKNOWN_COMPLETION or (not idempotent and not has_key):
                    # 副作用可能已发生：重试会重复扣费/重复发送 → 必须先对账
                    raise ToolError(UNKNOWN_COMPLETION, f"{name} 需对账后再决定是否重试")
                self.log.append((name, exc.kind, attempt))
                if attempt >= max_attempts:
                    break
        if cache is not None:
            return {"status": "degraded", "value": cache, "attempts": attempt,
                    "degraded": True, "provenance": "stale_cache", "stale": True}
        return {"status": "degraded", "value": None, "attempts": attempt,
                "degraded": True, "provenance": "no_data", "state": "unknown"}


def run_demo():
    # 1) 瞬时错误：有界重试后成功
    r = Runner([("raise", TRANSIENT), ("raise", TRANSIENT), ("ok", 42)])
    out = r.run("price", max_attempts=3)
    assert out["status"] == "ok" and out["value"] == 42 and out["attempts"] == 3
    assert r.calls == 3, "瞬时错误应重试"

    # 2) 永久错误：不重试，直接抛
    r = Runner([("raise", PERMANENT)])
    try:
        r.run("schema", max_attempts=5)
        raise AssertionError("永久错误必须抛出")
    except ToolError as exc:
        assert exc.kind == PERMANENT and r.calls == 1, "永久错误不得重试"

    # 3) 非幂等且无幂等键：部分成功后不许自动重试（防重复扣费）
    r = Runner([("raise", TRANSIENT), ("ok", "charged")])
    try:
        r.run("charge_card", idempotent=False, has_key=False, max_attempts=3)
        raise AssertionError("非幂等无键必须拒重试")
    except ToolError as exc:
        assert exc.kind == UNKNOWN_COMPLETION and r.calls == 1

    # 4) 非幂等但有幂等键：可安全重试
    r = Runner([("raise", TRANSIENT), ("ok", "charged#k1")])
    out = r.run("charge_card", idempotent=False, has_key=True, max_attempts=3)
    assert out["status"] == "ok" and out["attempts"] == 2

    # 5) 重试耗尽 → 降级到缓存，必须带 stale 标签与来源
    r = Runner([("raise", DEPENDENCY)] * 3)
    out = r.run("roas", max_attempts=3, cache=1.8)
    assert out["status"] == "degraded" and out["value"] == 1.8
    assert out["provenance"] == "stale_cache" and out["stale"] is True, "降级答案必须标注陈旧"

    # 6) 无缓存降级 → 返回 unknown，绝不默认成 0
    r = Runner([("raise", DEPENDENCY)] * 2)
    out = r.run("gmv", max_attempts=2)
    assert out["status"] == "degraded" and out["value"] is None and out["state"] == "unknown"
    assert out["value"] != 0, "查不到不得冒充为 0"

    print("[✓] 数据 Agent 失败自修复测试通过（瞬时错误重试到成功；永久错误不重试；非幂等无键拒重试防重复副作用；"
          "有幂等键可重试；重试耗尽后降级带 stale 标签；无缓存降级返回 unknown 而非 0）")


if __name__ == "__main__":
    run_demo()
```

**接真实链路时**：把 `_call` 换成真实工具调用，用异常类型/错误码映射到四分类；
幂等键由业务主键派生（订单号 + 动作码）；降级返回的 `provenance`/`stale`
必须一路传到前端与行动门控，让"旧数据"触发"只提示不自动执行"。

---

## ④ 技能关联

- **前置**：[[Skill-Agent-Fault-Tolerance]]（容错总纲，本卡是它在数据 Agent 工具调用层的落地）
- **可组合**：[[Skill-Agent-SLO-Manager]]（重试耗尽与降级率是 SLO 的关键指标，本卡提供这两类事件）
- **可组合**：[[Skill-Agent-Observability-Tracing]]（每条重试/降级都写进 trace，否则"为什么慢了/为什么是旧值"不可查）
- **延伸**：[[Skill-Data-Quality-Monitor-Alert]]（降级产出的 unknown/0 差异是数据质量告警的直接信号）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 误调价返工：按每月 1 次、每次半天人力 + 错效损失计，**年省约 ¥3~6 万**；
  - 重复退款/重复发券：一次事故常达四位数以上，无键拒重试把该类根因封死；
  - 无效重试消耗的下游配额与人工排查：错误分类后重试量下降，日志噪声同步下降；
  - **年化综合 ROI：¥5~10 万**（主要是把"重复副作用"和"旧值当新值"两类事故挡在源头）。
- **实施难度**：⭐⭐☆☆☆（不到 100 行；难在让业务方接受"没有幂等键就不许自动重试"）
- **优先级**：⭐⭐⭐⭐☆（任何会写数据/发消息的 Agent 的地基；缺它时上层自动化的副作用不可控）
