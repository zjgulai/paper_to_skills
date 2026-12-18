---
title: 工具调用链式推理 — Function Calling + CoT 结合实现可解释 Agent
doc_type: knowledge
module: 09-DataAgent-LLM
topic: tool-calling-chain-of-thought
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: 工具调用链式推理 — "会调工具"不等于"能安全地调工具"

> **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 ↔ CVS-03 Tool/MCP/API 连接 | **类型**: 工程规则型（非论文萃取）
> **反直觉来源**：Tool Calling + CoT 的难点不在"让模型选出对的工具"，而在**给工具调用套上治理**：
> 参数必须先校验再执行、不可逆写操作必须先确认、同参数重复调用必须当成环来停。
> 少了这三条，"链式推理"会变成"链式误操作"——一次参数幻觉就可能改错价格或重复退款。

---

## ① 算法原理

### 一步 = 思考 + 工具 + 参数（且三者都要可审计）

```
step = {thought: 为什么调这个工具, tool: 工具名, args: 结构化参数, confirmed: 是否已确认}
```

链式推理把"想"和"做"分开：`thought` 说明意图，`tool/args` 才是动作。分开之后，
每一步都能被记录、被回放、被单点拦截。

### 四条治理规则

1. **先校验后执行**。工具名必须在注册表内（否者 `UNKNOWN_TOOL`），
   参数必须满足工具声明的必填项（缺则 `MISSING_ARG`）。**校验不过就拒判，不许猜默认值。**
2. **不可逆动作必须先确认**。写类工具（退款、改价、发券）在未收到 `confirmed=True` 前拒绝执行，
   返回 `IRREVERSIBLE_UNCONFIRMED`。这是把"自动执行"与"人工门控"绑在一处的开关。
3. **同参数重复调用即环**。`(tool, args)` 与上一步完全相同 → 判 `LOOP` 停止，
   避免 Agent 在"再查一次也许就变了"的循环里空转到步数上限。
4. **步数有上限**。超过 `max_steps` 判 `MAX_STEPS` 停止并交付当前轨迹，
   而不是无限继续。

### 为什么这几条必须成文

只写"模型会按 CoT 选工具"的卡片，在演示里没问题，一上生产就暴露：
参数缺一个字段，模型自己编一个（幻觉）；写操作没有确认门，自动改了价；
工具失败后 Agent 反复重试同一调用。**四条规则把这三类事故挡在执行之前。**

---

## ② 母婴出海应用案例

### 场景 A：客服 Agent 的退款链路

**痛点**：客服 Agent 收到"商品破损要退款"，CoT 让它先查订单、算金额、再发起退款。
若没有确认门，模型一激动直接调用退款工具，金额或订单还可能是它"猜"的。

**做法**：退款工具登记为 `write=True`；链路必须先 `get_order` 读回真实金额，
再以人工确认（或符合既定授权规则）为前置调用 `apply_refund`。缺订单号或缺金额 → 拒判；
同参数重复调用 → 判 `LOOP` 停下并转人工。

**量化产出**：把"自动退款"限定在"读回 & 确认"之后；金额来自读回的订单而非模型生成，
错退/重复退的风险在工具层被拦，而不是等到对账才发现。

### 场景 B：调价 Agent 的多步链路可解释性

**痛点**：调价 Agent 出错时没人说得清"它为什么这么调"，只有一句最终结论。

**做法**：每一步都写 `thought` 与 `args` 进入 `trace`；轨迹可回放——
"先查竞品价 → 查自身成本 → 算边际 → 提交新价（已确认）"。任何被拦的步骤
（缺参/未确认/成环）都带停止原因留在轨迹里，供事后归因。

**量化产出**：调价决策从"黑箱结论"变成"可回放的步骤序列"；偏差发生时能定位到具体那一步，
而不是整条链推倒重来。

---

## ③ 代码模板

```python
"""工具调用 + CoT：每一步先校验再执行；写操作必须先确认；重复调用要检测环；超步即停。"""

TOOLS = {
    "get_price": {"args": ["sku"], "write": False},
    "apply_refund": {"args": ["order", "amount"], "write": True},
}


class ToolRunner:
    def __init__(self, world):
        self.world = world
        self.trace = []

    def validate(self, name, args):
        if name not in TOOLS:
            return f"UNKNOWN_TOOL:{name}"
        miss = [a for a in TOOLS[name]["args"] if a not in args]
        return "MISSING_ARG:" + ",".join(miss) if miss else None

    def call(self, name, args, confirmed=False):
        err = self.validate(name, args)
        if err:
            raise ValueError(err)
        if TOOLS[name]["write"] and not confirmed:
            raise PermissionError("IRREVERSIBLE_UNCONFIRMED:" + name)
        return self.world[name](**args)


def run_chain(steps, world, max_steps=6):
    """每个 step：{"tool","args","thought","confirmed"}。返回执行轨迹与停止原因。"""
    runner = ToolRunner(world)
    seen, out = set(), []
    for idx, step in enumerate(steps):
        if idx >= max_steps:
            out.append({"stopped": "MAX_STEPS"})
            break
        name, args = step["tool"], step.get("args", {})
        sig = (name, tuple(sorted(args.items())))
        if sig in seen:
            out.append({"stopped": "LOOP", "tool": name})
            break
        seen.add(sig)
        try:
            res = runner.call(name, args, confirmed=step.get("confirmed", False))
        except (ValueError, PermissionError) as exc:
            out.append({"stopped": str(exc), "tool": name})
            break
        runner.trace.append((step.get("thought", ""), name, args, res))
        out.append({"tool": name, "result": res})
    return {"steps": out, "trace": runner.trace}


def run_demo():
    world = {"get_price": lambda sku: 19.9,
             "apply_refund": lambda order, amount: {"order": order, "amount": amount, "status": "refunded"}}

    # 1) 合法链：读价格 → 确认后写退款
    r = run_chain([{"tool": "get_price", "args": {"sku": "B-01"}, "thought": "先查价"},
                   {"tool": "apply_refund", "args": {"order": "O-7", "amount": 19.9},
                    "thought": "退款", "confirmed": True}], world)
    assert len(r["trace"]) == 2 and r["trace"][1][3]["status"] == "refunded"

    # 2) 未知工具：拒判，不猜
    r = run_chain([{"tool": "drop_table", "args": {}}], world)
    assert r["steps"][-1]["stopped"].startswith("UNKNOWN_TOOL")

    # 3) 缺参：拒判
    r = run_chain([{"tool": "get_price", "args": {}}], world)
    assert r["steps"][-1]["stopped"].startswith("MISSING_ARG")

    # 4) 写操作未确认：拒绝执行（不可逆动作必须先确认）
    r = run_chain([{"tool": "apply_refund", "args": {"order": "O-8", "amount": 5}}], world)
    assert r["steps"][-1]["stopped"].startswith("IRREVERSIBLE_UNCONFIRMED")

    # 5) 环检测：同一 (工具, 参数) 重复即停
    r = run_chain([{"tool": "get_price", "args": {"sku": "B-01"}},
                   {"tool": "get_price", "args": {"sku": "B-01"}}], world)
    assert r["steps"][-1]["stopped"] == "LOOP"

    # 6) 步数上限
    many = [{"tool": "get_price", "args": {"sku": f"S{i}"}} for i in range(9)]
    r = run_chain(many, world, max_steps=6)
    assert any(s.get("stopped") == "MAX_STEPS" for s in r["steps"])

    print("[✓] 工具调用链式推理测试通过（合法链两次执行；未知工具/缺参拒判；写操作未确认被拦；"
          "同参数重复触发环检测；超出步数上限即停）")


if __name__ == "__main__":
    run_demo()
```

**接真实工具时**：`TOOLS` 用工具注册表（JSON Schema）替换，`write` 标记来自工具声明；
`confirmed` 接人工门控或既定授权规则；`trace` 落库用于回放与归因。

---

## ④ 技能关联

- **前置**：[[Skill-LLM-Tool-Selection-Router]]（决定"调哪个工具"，本卡决定"调的时候守什么规矩"）
- **可组合**：[[Skill-ReAct-Agent-Data-Analysis]]（ReAct 的"行动"环节按本卡的治理规则执行）
- **可组合**：[[Skill-Multi-Step-Reasoning-BI]]（多步推理的每一步落到本卡的一次工具调用）
- **延伸**：[[Skill-Agent-Safety-Guardrails]]（不可逆动作确认门是安全护栏在工具层的具体实现）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 误操作（错价/重复退款）返工：按每月 1~2 次、每次处置四位数计，**年省约 ¥3~8 万**；
  - 排查成本：可回放轨迹把"为什么这么调"从半天定位缩到分钟级；
  - 参数幻觉导致的脏写：校验前置把这类错误挡在执行之前，避免事后修数；
  - **年化综合 ROI：¥4~10 万**（主要是把链式误操作的风险收敛到工具层）。
- **实施难度**：⭐⭐☆☆☆（四条规则 + 一个执行循环；难在坚持"不可逆动作必须确认"）
- **优先级**：⭐⭐⭐⭐☆（任何会写数据的 Agent 工作流的地基）
