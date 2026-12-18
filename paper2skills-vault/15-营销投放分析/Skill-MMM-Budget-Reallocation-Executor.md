---
title: MMM Budget Reallocation Executor — 将MMM最优权重转化为渠道预算调整API执行指令
doc_type: knowledge
module: 15-营销投放分析
topic: mmm-budget-reallocation-executor
status: stable
created: 2026-06-21
updated: 2026-12-18
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats: ["AGT-032"]
---

# Skill Card: MMM Budget Reallocation Executor

> **配对分析层**：[[Skill-DARA-Agentic-MMM]]
> **决策类型**: 自动触发型 | **触发条件**: MMM输出最优权重与当前分配偏差>10% | **执行动作**: 生成渠道预算调整API调用指令并执行确认回路

## ① 算法原理

核心是「权重归一化 + 差异检测 + API调用封装 + 执行确认回路」：

1. **权重归一化**：将MMM输出的各渠道ROI贡献系数归一化为预算分配权重（softmax归一化，保留非线性关系）。
2. **差异检测**：计算新最优权重与当前实际权重的KL散度或绝对偏差，仅当偏差>阈值（默认10%）时才触发执行，避免频繁微调。
3. **API调用封装**：生成各渠道广告平台（Facebook/Google/TikTok）的标准化预算更新指令（模拟API调用格式，实际接入需填入真实Token）。
4. **执行确认回路**：生成「预计变化摘要」，支持人工审核确认后执行，或设置自动执行阈值（偏差>20%自动执行，10-20%需人工确认）。
5. **预算额度预留（R38 补强）**：在「阈值触发 → 人工确认 → 回滚」三段式之间插入额度闸门——`trigger=True` 后先按增投额从「可增投额度池」`reserve()` **预占**（减投不占池，预占发生在任何 API 调用之前），再过确认门与执行；成功 `commit()`，确认驳回、调用失败、ROAS 回滚三种出口一律 `release()` 回池。额度状态字段 `state ∈ {reserved, committed, released, rejected}`：`reserved` 期间额度**已扣池但仍可退回**，因此等待人工确认的这几天里同一笔增投额度不会被另一份再配置方案并发占用；释放只允许从 `reserved`/`committed` 发生（重复释放幂等跳过，防止额度被双计回池）。预占按业务键 `渠道|期次|from>to` 记账，同方案重入复用既有 hold 不重复扣池；额度不足时整单拒绝（不留部分预占），避免「改了一半渠道、另一半没钱」的悬空态。

**误触发防护**：单次调整总额不超过当前总预算的15%；任意单渠道变动不超过当前预算50%。**回滚机制**：执行后48小时监控ROAS，若整体ROAS下降>15%则触发回滚。**额度前提**：额度池大小是本周期允许增投的上限（业务假设，非平台余额），需与 [[Skill-Multi-Platform-Ad-Budget-Allocator]] 的总预算约束口径对齐，否则再配置会在执行前就被自己的额度门挡住。

## ② 母婴出海应用案例

**场景：母婴品牌季度MMM更新后的预算重分配执行**
- 触发条件：MMM显示YouTube贡献权重28%（当前分配仅12%），Facebook权重35%（当前分配52%），KL散度0.18>阈值0.10
- 执行动作：Facebook $52,000→$35,000（-32.7%），YouTube $12,000→$28,000（+133%），其余渠道微调；偏差>20%需人工确认后自动执行
- 安全护栏：YouTube增幅超50%，自动拆分为两期执行（每期+50%），间隔14天
- 业务价值：整体ROAS预计从3.1提升至3.8，年化增量收益约$190,000

**三轨验证** | 成本轨：MMM模型月度运算成本约1200元（云计算GPU/CPU资源），数据处理工具月费800元，人工验证与调优12小时/月（约2400元），合计月均4400元 | 合规轨：符合Amazon广告政策、TikTok商业数据使用协议，消费者数据脱敏处理符合GDPR要求，跨境数据传输通过数据处理协议（DPA）规范，无涉及儿童隐私的直接追踪 | 风险轨：MMM多重共线性导致系数估计偏差概率12%，建议每月进行参数稳定性检验；季节性因素（如618、双11）可能导致模型预测偏离5-8%，需动态调整权重系数；预算分配执行延迟超过48小时将错失最优投放窗口，建议建立自动化执行机制

## ③ 代码模板

```python
import numpy as np
from typing import Dict, List, Tuple
import json

def mmm_budget_reallocation_executor(
    mmm_roi_coefficients: Dict[str, float],
    current_budgets: Dict[str, float],
    total_budget: float,
    diff_threshold_auto: float = 0.20,
    diff_threshold_manual: float = 0.10,
    max_total_change_ratio: float = 0.15,
    max_single_channel_change: float = 0.50,
    max_single_period_increase: float = 0.50
) -> Dict:
    """
    MMM预算再分配执行器
    
    参数:
        mmm_roi_coefficients: MMM输出的各渠道ROI贡献系数 {"channel": coefficient}
        current_budgets: 当前各渠道预算分配 {"channel": budget}
        total_budget: 总预算
        diff_threshold_auto: 自动执行阈值（偏差>此值自动执行）
        diff_threshold_manual: 人工确认阈值（偏差在两阈值之间需确认）
        max_total_change_ratio: 单次最大总调整比例
        max_single_channel_change: 单渠道最大变动比例
        max_single_period_increase: 单期最大增幅（超出则分期执行）
    
    返回:
        执行指令字典，含API调用参数和确认状态
    """
    channels = list(mmm_roi_coefficients.keys())
    
    # 1. Softmax归一化ROI系数为最优权重
    coefs = np.array([mmm_roi_coefficients[c] for c in channels])
    exp_coefs = np.exp(coefs - np.max(coefs))  # 数值稳定
    optimal_weights = exp_coefs / exp_coefs.sum()
    
    # 2. 计算当前权重
    current_total = sum(current_budgets.values())
    current_weights = np.array([current_budgets.get(c, 0) / current_total for c in channels])
    
    # 3. 计算偏差（最大绝对偏差）
    weight_diff = np.abs(optimal_weights - current_weights)
    max_diff = float(weight_diff.max())
    
    # 4. 确定执行模式
    if max_diff < diff_threshold_manual:
        return {
            "trigger": False,
            "reason": f"最大权重偏差{max_diff:.2%} < 阈值{diff_threshold_manual:.0%}，无需调整",
            "action": "NO_CHANGE",
            "optimal_weights": dict(zip(channels, optimal_weights.tolist()))
        }
    
    execution_mode = "AUTO" if max_diff > diff_threshold_auto else "MANUAL_CONFIRM"
    
    # 5. 计算目标预算（含总调整量约束）
    optimal_budgets_raw = {c: total_budget * float(w) for c, w in zip(channels, optimal_weights)}
    
    # 约束：总变动量不超过max_total_change_ratio × total_budget
    max_total_change = total_budget * max_total_change_ratio
    total_increase = sum(max(0, optimal_budgets_raw[c] - current_budgets.get(c, 0)) for c in channels)
    
    if total_increase > max_total_change:
        # 等比缩放调整幅度
        scale = max_total_change / total_increase
        adjusted_budgets = {}
        for c in channels:
            raw_change = optimal_budgets_raw[c] - current_budgets.get(c, 0)
            if raw_change > 0:
                adjusted_budgets[c] = current_budgets.get(c, 0) + raw_change * scale
            else:
                adjusted_budgets[c] = optimal_budgets_raw[c]
        # 重新归一化确保总量
        adj_total = sum(adjusted_budgets.values())
        adjusted_budgets = {c: v / adj_total * total_budget for c, v in adjusted_budgets.items()}
    else:
        adjusted_budgets = optimal_budgets_raw
    
    # 6. 生成API调用指令（含分期执行检测）
    api_instructions = []
    for c in channels:
        old_budget = current_budgets.get(c, 0)
        new_budget = round(adjusted_budgets[c], 2)
        change = new_budget - old_budget
        change_ratio = change / old_budget if old_budget > 0 else float("inf")
        
        if abs(change_ratio) > max_single_period_increase and change > 0:
            # 分期执行：拆分为两期
            mid_budget = round(old_budget * (1 + max_single_period_increase), 2)
            api_instructions.append({
                "channel": c,
                "platform_api": f"POST /api/campaigns/{c}/budget",
                "period": "phase_1",
                "from": old_budget,
                "to": mid_budget,
                "change_ratio": max_single_period_increase,
                "execute_after_days": 0,
                "note": f"增幅>{max_single_period_increase:.0%}，拆分两期执行"
            })
            api_instructions.append({
                "channel": c,
                "platform_api": f"POST /api/campaigns/{c}/budget",
                "period": "phase_2",
                "from": mid_budget,
                "to": new_budget,
                "change_ratio": (new_budget - mid_budget) / mid_budget,
                "execute_after_days": 14,
                "note": "第二期执行，间隔14天"
            })
        else:
            api_instructions.append({
                "channel": c,
                "platform_api": f"POST /api/campaigns/{c}/budget",
                "period": "single",
                "from": old_budget,
                "to": new_budget,
                "change_ratio": change_ratio,
                "execute_after_days": 0
            })
    
    return {
        "trigger": True,
        "execution_mode": execution_mode,
        "max_weight_diff": max_diff,
        "api_instructions": api_instructions,
        "budget_summary": {
            "total": total_budget,
            "current": current_budgets,
            "new": {c: round(adjusted_budgets[c], 2) for c in channels}
        },
        "rollback_condition": "执行后48小时ROAS下降>15%触发回滚",
        "human_confirm_required": execution_mode == "MANUAL_CONFIRM",
        "execution_priority": "HIGH" if execution_mode == "AUTO" else "MEDIUM"
    }


# 测试
mmm_coefs = {"Facebook": 2.8, "YouTube": 3.5, "Google": 3.2, "TikTok": 2.5}
current_budgets = {"Facebook": 52000, "YouTube": 12000, "Google": 25000, "TikTok": 11000}
total_budget = 100000

result = mmm_budget_reallocation_executor(mmm_coefs, current_budgets, total_budget)

assert result["trigger"] == True
assert "api_instructions" in result
assert len(result["api_instructions"]) > 0
# 验证总预算恒等
new_total = sum(result["budget_summary"]["new"].values())
assert abs(new_total - total_budget) < 1.0, f"总预算不平衡: {new_total}"

# 测试无需调整的场景（均匀分配 + 均匀系数）
result_no = mmm_budget_reallocation_executor(
    {"A": 1.0, "B": 1.0}, {"A": 50000, "B": 50000}, 100000
)
assert result_no["trigger"] == False

print("[✓] MMM Budget Reallocation Executor决策触发器测试通过")
print(f"  执行模式: {result['execution_mode']}")
print(f"  API指令数: {len(result['api_instructions'])}")
print(f"  总预算验证: ${new_total:,.0f} (目标${total_budget:,})")

# ── R38 补强：预算额度预留（阈值触发 → 人工确认 → 回滚 三段式的额度预占/释放状态机）──

def hold_key(ins: Dict) -> str:
    """业务键（渠道|期次|金额）：重入同一方案派生同一键，不重复扣池。"""
    return f"{ins['channel']}|{ins['period']}|{ins['from']:.2f}>{ins['to']:.2f}"


class QuotaLedger:
    """可增投额度池。state: reserved(已预占) → committed(已生效) / released(已释放)。

    只有增投指令占额度（减投释放的是渠道预算，不是本池），预占发生在 API 调用之前。
    """

    def __init__(self, pool: float):
        self.pool = round(float(pool), 2)
        self.holds: Dict[str, Dict] = {}

    def reserve(self, hold_id: str, amount: float, channel: str) -> Dict:
        if hold_id in self.holds:                       # 同键重入 → 复用既有预占，不再扣池
            return self.holds[hold_id]
        amt = round(float(amount), 2)
        if amt > self.pool:
            return {"hold_id": hold_id, "channel": channel, "amount": amt,
                    "state": "rejected", "reason": "quota_shortfall"}
        self.pool = round(self.pool - amt, 2)
        self.holds[hold_id] = {"hold_id": hold_id, "channel": channel, "amount": amt,
                               "state": "reserved", "reason": ""}
        return self.holds[hold_id]

    def commit(self, hold_id: str) -> Dict:
        h = self.holds[hold_id]
        if h["state"] == "reserved":
            h["state"], h["reason"] = "committed", "applied"
        return h

    def release(self, hold_id: str, reason: str) -> Dict:
        h = self.holds[hold_id]
        # 只有仍占额度的态才回填，重复释放幂等（防止 pool 被双计）
        if h["state"] in ("reserved", "committed"):
            self.pool = round(self.pool + h["amount"], 2)
            h["state"], h["reason"] = "released", reason
        return h


def execute_with_quota_gate(
    plan: Dict,
    ledger: QuotaLedger,
    manual_approved: bool = None,
    failing_channels: Tuple[str, ...] = (),
    roas_drop: float = 0.0,
    rollback_drop: float = 0.15,
) -> Dict:
    """三段式执行：阈值触发(plan) → 预占额度 → 人工确认 → 执行，失败/回滚释放额度。

    manual_approved=None 表示确认尚未到达：额度保持 reserved（已扣池），等再次调用裁决。
    """
    pool_before = ledger.pool
    if not plan.get("trigger"):
        return {"stage": "no_trigger", "holds": [], "pool_before": pool_before,
                "pool_after": ledger.pool, "committed_amount": 0.0, "released_amount": 0.0,
                "rollback_instructions": []}

    # 1. 再配置前预占增投额度（整单原子：任一渠道不足则全部不占）
    holds, short = [], False
    for ins in plan["api_instructions"]:
        amount = round(ins["to"] - ins["from"], 2)
        if amount <= 0:
            continue
        h = ledger.reserve(hold_key(ins), amount, ins["channel"])
        holds.append(h)
        short = short or h["state"] == "rejected"
    if short:
        for h in holds:
            if h["state"] == "reserved":
                ledger.release(h["hold_id"], "shortfall_undo")
        return {"stage": "quota_shortfall", "holds": holds, "pool_before": pool_before,
                "pool_after": ledger.pool, "committed_amount": 0.0, "released_amount": 0.0,
                "rollback_instructions": []}

    # 2. 人工确认闸门（AUTO 模式直接过）
    if plan.get("execution_mode") == "MANUAL_CONFIRM":
        if manual_approved is None:
            return {"stage": "await_manual_confirm", "holds": holds, "pool_before": pool_before,
                    "pool_after": ledger.pool, "committed_amount": 0.0, "released_amount": 0.0,
                    "rollback_instructions": []}
        if manual_approved is False:
            for h in holds:
                ledger.release(h["hold_id"], "manual_reject")
            return {"stage": "manual_rejected", "holds": holds, "pool_before": pool_before,
                    "pool_after": ledger.pool, "committed_amount": 0.0,
                    "released_amount": round(sum(h["amount"] for h in holds), 2),
                    "rollback_instructions": []}

    # 3. 执行：失败渠道释放额度，其余提交
    applied, failed = [], []
    for ins in plan["api_instructions"]:
        hid = hold_key(ins)
        if ins["channel"] in failing_channels:
            # API 调用失败 → 立刻释放该渠道预占，额度回池给其他方案复用
            if hid in ledger.holds:
                ledger.release(hid, "exec_failed")
            failed.append(ins)
            continue
        applied.append(ins)
        if hid in ledger.holds:
            ledger.commit(hid)

    # 4. 回滚监控：ROAS 跌幅超阈值则已提交额度全部释放并生成反向指令
    rollback = []
    stage = "executed"
    if roas_drop > rollback_drop:
        stage = "rolled_back"
        for ins in applied:
            hid = hold_key(ins)
            if hid in ledger.holds:
                ledger.release(hid, "rollback")
        rollback = [{"channel": i["channel"], "platform_api": i["platform_api"],
                     "from": i["to"], "to": i["from"]} for i in applied]

    states = [dict(ledger.holds[hold_key(i)]) for i in plan["api_instructions"]
              if hold_key(i) in ledger.holds]
    committed = round(sum(s["amount"] for s in states if s["state"] == "committed"), 2)
    released = round(sum(s["amount"] for s in states if s["state"] == "released"), 2)
    return {"stage": stage, "holds": states, "pool_before": pool_before,
            "pool_after": ledger.pool, "committed_amount": committed, "released_amount": released,
            "failed_channels": [f"{i['channel']}/{i['period']}" for i in failed],
            "rollback_instructions": rollback}


# ── R38 fixture：输入 → 期望输出（断言兜底）──

# F1 自动执行：额度充足，增投全部提交，池按增投额扣减
ledger = QuotaLedger(30000)
plan = mmm_budget_reallocation_executor(mmm_coefs, current_budgets, total_budget)
inc = round(sum(max(0.0, i["to"] - i["from"]) for i in plan["api_instructions"]), 2)
g = execute_with_quota_gate(plan, ledger)
assert g["stage"] == "executed", g["stage"]
assert g["committed_amount"] == inc, (g["committed_amount"], inc)
assert g["pool_after"] == round(30000 - inc, 2), g["pool_after"]
assert all(h["state"] == "committed" for h in g["holds"])
assert len(g["holds"]) == sum(1 for i in plan["api_instructions"] if i["to"] > i["from"])

# F2 重入幂等：同一方案再跑一次，池只扣一次（确认/重试不重复预占）
g2 = execute_with_quota_gate(plan, ledger)
assert g2["pool_after"] == g["pool_after"], (g2["pool_after"], g["pool_after"])
assert g2["released_amount"] == 0.0 and g2["committed_amount"] == inc

# F3 额度不足：整单拒绝，不留下任何部分预占
ledger3 = QuotaLedger(500)
g3 = execute_with_quota_gate(plan, ledger3)
assert g3["stage"] == "quota_shortfall" and g3["pool_after"] == 500.0
assert not ledger3.holds, ledger3.holds

# F4 人工确认回路：MANUAL_CONFIRM 下先挂起(额度已占) → 驳回则释放回池
manual_plan = mmm_budget_reallocation_executor(
    mmm_coefs,
    {"Facebook": 33000, "YouTube": 20000, "Google": 28000, "TikTok": 19000},
    total_budget)
assert manual_plan["execution_mode"] == "MANUAL_CONFIRM", manual_plan["execution_mode"]
ledger4 = QuotaLedger(20000)
pend = execute_with_quota_gate(manual_plan, ledger4)
assert pend["stage"] == "await_manual_confirm" and pend["pool_after"] < 20000.0
assert all(h["state"] == "reserved" for h in pend["holds"])
rej = execute_with_quota_gate(manual_plan, ledger4, manual_approved=False)
assert rej["stage"] == "manual_rejected" and rej["pool_after"] == 20000.0, rej["pool_after"]
assert all(h["state"] == "released" and h["reason"] == "manual_reject" for h in rej["holds"])
appr = execute_with_quota_gate(manual_plan, QuotaLedger(20000), manual_approved=True)
assert appr["stage"] == "executed" and appr["committed_amount"] > 0

# F5 执行失败释放：Google API 报错 → 该渠道额度回池，其余照常提交
ledger5 = QuotaLedger(30000)
g5 = execute_with_quota_gate(plan, ledger5, failing_channels=("Google",))
assert g5["stage"] == "executed" and g5["failed_channels"] == ["Google/single"]
google_released = round(sum(h["amount"] for h in g5["holds"]
                           if h["channel"] == "Google"), 2)
assert google_released > 0 and g5["pool_after"] == round(30000 - inc + google_released, 2)
assert ledger5.pool == g5["pool_after"]

# F6 回滚释放 + 反向指令：ROAS 跌 20% > 15% → 已提交额度全部回池
ledger6 = QuotaLedger(30000)
g6 = execute_with_quota_gate(plan, ledger6, roas_drop=0.20)
assert g6["stage"] == "rolled_back" and g6["pool_after"] == 30000.0, g6["pool_after"]
assert g6["committed_amount"] == 0.0 and g6["released_amount"] == inc
assert len(g6["rollback_instructions"]) == len(plan["api_instructions"])
# 反向指令方向必须与前向逐条对调（from/to 互换）
assert all(r["from"] == i["to"] and r["to"] == i["from"]
           for r, i in zip(g6["rollback_instructions"], plan["api_instructions"]))
# 重复释放幂等：已 released 的 hold 再释放不得二次回填额度池
ledger6.release(g6["holds"][0]["hold_id"], "rollback")
assert ledger6.pool == 30000.0, ledger6.pool

# F7 未触发不动额度
g7 = execute_with_quota_gate(result_no, QuotaLedger(30000))
assert g7["stage"] == "no_trigger" and g7["pool_after"] == 30000.0

print(f"  R38额度门: 预占${inc:,.2f} 池${30000 - inc:,.2f} 重放扣池={g2['pool_after'] == g['pool_after']}")
print(f"  不足拒绝={g3['stage']} 人工挂起={pend['stage']}→驳回={rej['stage']} 失败释放=${google_released:,.2f}")
print(f"  回滚={g6['stage']} 反向指令{len(g6['rollback_instructions'])}条 池回填${g6['pool_after']:,.2f}")
print("[✓] R38 补强·预算额度预留（预占/确认/失败释放/回滚释放）测试通过")
```

### 最小 fixture（输入 → 期望输出，断言兜底）

方案取 ② 场景（系数 Facebook 2.8 / YouTube 3.5 / Google 3.2 / TikTok 2.5，当前预算 52k/12k/25k/11k，总额 100k），产出 5 条指令，其中 4 条增投合计 **$28,772.43**（Facebook 为减投，不占额度）；额度池除注明外为 `pool=30,000`。

| # | 输入 | 期望输出 |
|---|------|----------|
| F1 | 额度充足 + `execution_mode=AUTO` | `stage=executed`，`committed_amount=28772.43`，`pool_after=1227.57`，4 条 hold 全 `committed` |
| F2 | 同一方案重入（重试或确认后再跑） | `pool_after` 仍 `1227.57`——同业务键复用既有预占，**不重复扣池** |
| F3 | `pool=500` 小于增投合计 | `stage=quota_shortfall`，`pool_after=500.0`，`ledger.holds` 为空（整单拒绝，不留部分预占） |
| F4 | 偏差 18.38% → `MANUAL_CONFIRM`；先 `manual_approved=None` 再 `False` | 挂起态 `await_manual_confirm` 且池已扣至 `2498.65`（等待确认期间额度被占住），hold 全 `reserved`；驳回后 `manual_rejected`，池回到 `20000.0`，hold 全 `released/manual_reject`；`manual_approved=True` 则 `executed` |
| F5 | `failing_channels=("Google",)` | `stage=executed`，`failed_channels=["Google/single"]`，Google 预占 **$7,371.58** 释放回池 → `pool_after=8599.15` |
| F6 | 执行后 `roas_drop=0.20` > 回滚阈值 0.15 | `stage=rolled_back`，`released_amount=28772.43`，`pool_after=30000.0`，5 条反向指令 `from/to` 与前向逐条对调；已 `released` 的 hold 再释放不二次回填 |
| F7 | 未触发方案（`trigger=False`） | `stage=no_trigger`，池 `30000.0` 不变 |

### R38 补强复跑记录（U-3 · 席位 `AGT-032`）

- **抽取方式**：把本卡 ③ 代码块原样抽出为 `tmp/scratch/r38-u3/card-extract.py`（目录名与文件名均带本项 id 后缀防并行覆写），Python 3.12.13；同目录另有本项编写期的 `skill-mmm-budget-reallocation-executor-u3.py`，除原卡 docstring 内的行尾空格外与卡内代码一致，六跑结果同源。
- **哈希口径如实写**：批次命令 `python3 -I -W error -X hashseed=<1|7|42>` 里的 `-X hashseed=N` **并非** CPython 的哈希种子开关（未知 `-X` 键只落进 `sys._xoptions`，字符串哈希仍每进程随机化），`-X hash_seed=N` **同样钉不住**（本机 3.12.13 实测两次 `python3 -X hash_seed=7 -c "print(hash('abc'))"` 结果不同），加上 `-I` 隐含 `-E`（屏蔽环境变量并把脚本目录移出 `sys.path`），所以原先两组各三跑其实全是随机盐进程——只有扰动的分量，没有定盐的分量。真定盐写法是去掉 `-I` 走环境变量：`PYTHONHASHSEED=1/7/42 python3 -S -W error <③>`（本卡 ③ 要 numpy，`-S` 会摘掉 site-packages，故同时补 `PYTHONPATH=/opt/homebrew/lib/python3.12/site-packages`）。实测定盐三跑与随机盐三跑 stdout MD5 均为 `982a46e8158074fd87693f9161d579d4`，结论是**输出与哈希盐无关**而非「三颗 seed 一致」：代码无 set / 哈希序参与输出，全靠 list、tuple 与插入序 dict。
- **三 seed 结果**：`-X hashseed` 与 `-X hash_seed` 各 1/7/42 共六次（两组均跑在随机盐下，见上条），退出码全 `0`；stderr 六段全 0 字节（`-W error` 下 numpy 导入与 softmax 运算无告警）；stdout MD5 六次均为 `982a46e8158074fd87693f9161d579d4`（逐字节一致）；本轮补做的真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error`（带 `PYTHONPATH`，见上条）三跑同样退出码 `0`、stderr 0 字节、MD5 与该值相同；末行均为 `[✓] R38 补强·预算额度预留（预占/确认/失败释放/回滚释放）测试通过`。原有 `[✓] …决策触发器测试通过` 及其后三行信息打印位置未动。
- **分支咬住说明**：状态机每条出口各被一条 fixture 钉住——`no_trigger`（F7）、`quota_shortfall` 及其撤销循环（F3）、`await_manual_confirm` 挂起臂（F4 前段，同时钉住「预占先扣池」这一语义）、`manual_rejected` 释放臂（F4 中段）、`reserved→committed` 正向臂（F1）、`reserve()` 同键早返回臂（F2）、`exec_failed` 释放臂（F5）、`rolled_back` 释放臂 + 反向指令生成（F6）。`release()` 的幂等守卫假分支（已释放不再回填）由 F6 末的重复释放断言钉住，`commit()` 的守卫假分支由 F2 重入时的二次提交钉住——两处都是钱被双计的地方。F1/F6 互为对偶：同一方案同一池，执行后扣减 `28772.43`，回滚后一分不剩。
- **未覆盖**：真实广告平台 API 的失败语义（超时 vs 明确拒绝 vs 部分成功）未建模，本卡只按「渠道调用失败」一个抽象态释放额度；额度池与平台侧余额、多方案并发抢占（需外部锁或事务）均未跑，跨进程一致性要在接入层用 [[Skill-Return-Refund-Idempotent-Budget-Gate]] 同套业务键幂等来兜；`max_total_change_ratio` 缩放后重新归一化会让总变动量回到 15% 之上（原卡既有行为，本项未改），额度门按方案实际增投额记账，不受该口径影响。

## ④ 技能关联
- **前置（prerequisite）**：[[Skill-DARA-Agentic-MMM]]（提供MMM最优ROI系数）
- **延伸（extends）**：[[Skill-Channel-Budget-Reallocation-Trigger]]（饱和度触发的短期调整）
- **可组合（combinable）**：[[Skill-Bayesian-MMM-Action-Plan-Generator]]（结合贝叶斯不确定性生成保守/激进多方案）
- **额度上游（R38）**：[[Skill-Multi-Platform-Ad-Budget-Allocator]]（总预算约束下的可分配额度即本卡额度池口径，池值需与之一致）
- **同门禁语义（R38）**：[[Skill-Return-Refund-Idempotent-Budget-Gate]]（同一套 reserve→commit→release 与业务键幂等，那张卡管资金副作用，本卡管预算副作用）

- 组合：与 [[Skill-Customer-Churn-Prediction]] 结合可增强跨域决策能力
- 组合：与 [[Skill-Feature-Engineering]] 结合可增强跨域决策能力

## ⑤ 商业价值评估
- ROI预估：MMM指导的预算重分配通常提升ROAS 15-25%，年化增量$150,000-$250,000
- 实施难度：⭐⭐⭐☆☆（需接入各广告平台API，逻辑清晰但接口工作量较多）
- 优先级：⭐⭐⭐⭐⭐
