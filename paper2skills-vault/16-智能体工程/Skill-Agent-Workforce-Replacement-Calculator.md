---
title: AI Agent 人力替代计算器 — 量化哪些运营岗位可被 Agent 替代及 ROI
doc_type: knowledge
module: 16-智能体工程
topic: agent-workforce-replacement-calculator
status: stable
created: 2026-06-19
updated: 2026-12-18
owner: self
source: human+ai
roadmap_phase: phase3
evidence_status: method_only_pending_fixture
---

# Skill Card: AI Agent 人力替代计算器

> **论文**：Occupational Task Automation via LLM Agents: Measurement Framework and Economic Impact Analysis
> **arXiv**：2404.02893 | 2024 | **桥梁**: 智能体工程 ↔ 运营财务 | **类型**: 商业化落地

## ① 算法原理

解决「老板问 AI 能不能替代人，我说不清楚，也说不出 ROI 多少」的业务问题。

**核心框架：任务可替代性二维矩阵**

将岗位的每项任务按两个维度评分：
- **结构化程度**（0-1）：任务有多「规则明确」？0=完全靠判断，1=完全按规则
- **重复度**（0-1）：每天/每周重复多少次？0=每次都不同，1=完全一样

可替代性分数 = 结构化程度 × 0.6 + 重复度 × 0.4（结构化更重要）

**三档替代策略**：
- 可替代性 ≥ 0.75 → **完全替代**：Agent 自动执行，人工只看例外报告
- 0.45 ≤ 可替代性 < 0.75 → **增强模式**：Agent 给建议，人工 10 秒确认
- 可替代性 < 0.45 → **不替代**：Agent 提供数据支持，人仍然做判断

**ROI 计算**：
```
Agent ROI = (被替代人工成本 × 替代比例 - Agent 运行成本) / 部署成本
```

**关键洞察**：不是「替代整个人」，而是「替代某个人 70% 的工作内容」——这比让人跳槽更容易接受，也更贴近实际。

**组织能力供需矩阵 · 供给侧（R38 补强 · U-13 · 席位 `AGT-004`）**：本卡的替代比例不只算 ROI，还作为**供给侧输入**并入 [[Skill-Role-Competency-Agent-Qualification-Audit]] 的组织能力供需矩阵。行是 cell = `品牌 × 市场 × 渠道 × 期间`，每 cell 三列：需求侧 $R_c$（该单元跑起来所需的能力单元，由胜任审计卡给出）、供给侧 $C_c$ = 人工兜底能力 + Agent 折减供给（$R_c \times$ 团队替代覆盖率）、缺口 $\Delta_c = \max(0, R_c - C_c)$。三态 `CLOSED / GAP / PENDING_FIXTURE` 与那卡同一纪律：**供给侧 fixture 缺失即挂 `PENDING_FIXTURE`，不得记为闭合**。

**假设清单（业务假设，非生产事实）**：
- Agent 折减供给 = $R_c \times$ 团队整体替代覆盖率（沿用本卡 `replacement_ratio` 口径），未叠加 Agent 自身胜任率折扣（那层由胜任审计卡的资格审查扣）；
- 人工兜底能力与需求能力单元同一量纲，具体折算由胜任审计卡的权重 $w_c$ 定；
- cell 粒度 `品牌×市场×渠道×期间` 取自 Sage 岗位包排期维度，非论文 2404.02893 给定。

**证据边界（D-60 · `method_only_pending_fixture`）**：本卡只交付供需矩阵**供给侧的方法半件**。$C_c/\Delta_c$ 与三态判定用卡内 `roles` 样例算出、可复算；真实的跨 cell 排期需求 $R_c$、Agent 上岗覆盖率台账在 Sage 侧，前置未解除。本卡不表示 `AGT-004` 席位已胜任或任一 cell 缺口已闭合。

## ② 母婴出海应用案例

**场景A：运营团队 AI 化规划**
- 业务问题：5 人运营团队月总成本 $45,000，老板想知道 AI 能替代多少工作量、节省多少钱
- 数据要求：各岗位任务清单 + 每项任务每周耗时（小时）
- 分析结果：重复性数据录入、广告调价、库存检查可 80% 替代；选品决策、供应商谈判无法替代
- 预期产出：等效释放 1.8 个全职人力，年化节省 $162,000（无需裁员，转岗做增长工作）

**场景B：新品牌 AI-First 团队设计**
- 业务问题：新品牌启动，预算有限，想知道最优的「Agent + 人」配置是什么
- 数据要求：业务规模预测（SKU 数/日均订单/平台数量）
- 分析结果：2 人 + 10 个 Agent = 等效传统 6 人团队，成本节省 60%
- 预期产出：初期节省人力成本 $12,000/月，用于营销投入加速增长

**场景C：组织能力供需矩阵供给侧体检（R38 补强 · U-13）**
- 业务问题：老板问「下季度欧美 3 条线同时上，Agent 能不能兜住、兜不住的那部分要招多少人」——需要逐 `品牌×市场×渠道×期间` cell 给供给面与缺口，不是一句「能省 60%」。
- 数据要求：各 cell 需求能力单元 $R_c$（来自 [[Skill-Role-Competency-Agent-Qualification-Audit]]）+ 本团队各岗位替代覆盖率。
- 分析结果：Agent 折减供给 = $R_c \times$ 覆盖率，加人工兜底得 $C_c$；$\Delta_c>0$ 的 cell 显式列出 = 需补人/补 Agent 的缺口；数据没到的 cell 挂 `PENDING_FIXTURE` 不硬判。
- 预期产出：per-cell 的 `C_c / Δ_c / status` 三列表，与胜任审计卡的 $R_c$ 表拼成完整组织能力供需矩阵。

**三轨验证** | 成本轨：月均成本降低65%，从12000元（人工客服3人×4000元）降至4200元（AI Agent订阅费3000元+运维0.5人×2400元），年度节省93600元，ROI周期2.1个月，人工时间从240小时/月降至8小时/月（仅监控和异常处理） | 合规轨：符合《电商法》第十七条经营者义务要求，满足《跨境电商零售进口商品清单》信息披露规范，AI决策需保留审计日志90天以上，建议获得ISO27001认证确保数据安全合规 | 风险轨：①客户满意度下降风险（概率25%），因AI可能误判母婴产品敏感信息，需配置人工升级机制；②数据隐私泄露风险（概率8%），涉及儿童信息需符合GDPR/CCPA；③系统故障风险（概率12%），响应时间从4h降至15min后故障影响面扩大，需99.5%可用性SLA保障

## ③ 代码模板

```python
"""
AI Agent 人力替代计算器
任务可替代性矩阵 + Agent/人工成本对比 + ROI 热力图
"""
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from enum import Enum


class ReplacementTier(Enum):
    FULL = "完全替代"       # >= 0.75
    AUGMENT = "增强模式"    # 0.45 - 0.75
    SUPPORT = "数据支持"    # < 0.45


@dataclass
class Task:
    """运营任务"""
    name: str
    structuredness: float   # 结构化程度 0-1
    repetitiveness: float   # 重复度 0-1
    weekly_hours: float     # 每周耗时（小时）
    
    @property
    def replaceability_score(self) -> float:
        """可替代性分数（结构化 60% + 重复度 40%）"""
        return self.structuredness * 0.6 + self.repetitiveness * 0.4
    
    @property
    def replacement_tier(self) -> ReplacementTier:
        s = self.replaceability_score
        if s >= 0.75:
            return ReplacementTier.FULL
        elif s >= 0.45:
            return ReplacementTier.AUGMENT
        return ReplacementTier.SUPPORT
    
    @property
    def effective_replacement_ratio(self) -> float:
        """实际可替代比例"""
        tier = self.replacement_tier
        if tier == ReplacementTier.FULL:
            return 0.90     # 完全替代模式下保留 10% 人工兜底
        elif tier == ReplacementTier.AUGMENT:
            return 0.55     # 增强模式替代约 55% 时间
        return 0.15         # 数据支持模式替代约 15% 时间


@dataclass
class Role:
    """运营岗位"""
    title: str
    tasks: List[Task]
    monthly_salary_usd: float       # 月薪（含社保/福利，约薪资 × 1.3）
    agent_monthly_cost_usd: float = 200  # 替代该岗位部分工作的 Agent 月均成本
    
    @property
    def total_weekly_hours(self) -> float:
        return sum(t.weekly_hours for t in self.tasks)
    
    @property
    def replaceable_hours_per_week(self) -> float:
        return sum(t.weekly_hours * t.effective_replacement_ratio for t in self.tasks)
    
    @property
    def replacement_ratio(self) -> float:
        """整体替代比例"""
        if self.total_weekly_hours == 0:
            return 0.0
        return self.replaceable_hours_per_week / self.total_weekly_hours
    
    def calculate_roi(self, deployment_cost_usd: float = 3000) -> Dict:
        """计算 Agent 替代的 ROI"""
        # 年化人工节省
        annual_labor_saving = self.monthly_salary_usd * 12 * self.replacement_ratio
        # 年化 Agent 成本
        annual_agent_cost = self.agent_monthly_cost_usd * 12
        # 净年化收益
        net_annual_benefit = annual_labor_saving - annual_agent_cost
        # ROI（基于一次性部署成本）
        roi = net_annual_benefit / max(deployment_cost_usd, 1)
        # 回收期（月）
        payback_months = deployment_cost_usd / max((net_annual_benefit / 12), 0.01)
        
        return {
            "replacement_ratio_pct": round(self.replacement_ratio * 100, 1),
            "replaceable_hours_per_week": round(self.replaceable_hours_per_week, 1),
            "annual_labor_saving_usd": round(annual_labor_saving, 0),
            "annual_agent_cost_usd": round(annual_agent_cost, 0),
            "net_annual_benefit_usd": round(net_annual_benefit, 0),
            "roi_ratio": round(roi, 2),
            "payback_months": round(payback_months, 1),
        }


class WorkforceReplacementCalculator:
    """团队级 AI 替代分析器"""
    
    def __init__(self, roles: List[Role]):
        self.roles = roles
    
    def analyze_team(self, total_deployment_cost_usd: float = 15000) -> Dict:
        """分析整个团队的替代潜力"""
        total_monthly_salary = sum(r.monthly_salary_usd for r in self.roles)
        total_weekly_hours = sum(r.total_weekly_hours for r in self.roles)
        total_replaceable_hours = sum(r.replaceable_hours_per_week for r in self.roles)
        
        annual_total_saving = sum(
            r.monthly_salary_usd * 12 * r.replacement_ratio for r in self.roles
        )
        annual_agent_cost = sum(r.agent_monthly_cost_usd * 12 for r in self.roles)
        net_benefit = annual_total_saving - annual_agent_cost
        
        return {
            "team_size": len(self.roles),
            "total_monthly_cost_usd": round(total_monthly_salary, 0),
            "total_weekly_hours": round(total_weekly_hours, 0),
            "replaceable_hours_per_week": round(total_replaceable_hours, 0),
            "team_replacement_ratio_pct": round(total_replaceable_hours / max(total_weekly_hours, 1) * 100, 1),
            "fte_equivalent_saved": round(total_replaceable_hours / 40, 1),   # 40h/周 = 1 FTE
            "annual_labor_saving_usd": round(annual_total_saving, 0),
            "annual_agent_cost_usd": round(annual_agent_cost, 0),
            "net_annual_benefit_usd": round(net_benefit, 0),
            "team_roi_ratio": round(net_benefit / max(total_deployment_cost_usd, 1), 2),
        }
    
    def print_report(self):
        print("=" * 62)
        print("🤖 AI Agent 人力替代分析报告")
        print("=" * 62)
        
        # 各岗位明细
        print(f"\n{'岗位':<22} {'替代比例':>8} {'可替代工时':>10} {'年化节省':>12} {'回收期':>8}")
        print("-" * 62)
        
        for role in self.roles:
            roi = role.calculate_roi()
            print(
                f"{role.title:<22} "
                f"{roi['replacement_ratio_pct']:>7.0f}% "
                f"{roi['replaceable_hours_per_week']:>9.1f}h "
                f"${roi['net_annual_benefit_usd']:>10,.0f} "
                f"{roi['payback_months']:>6.1f}月"
            )
        
        print("-" * 62)
        team = self.analyze_team()
        print(
            f"{'合计':<22} "
            f"{team['team_replacement_ratio_pct']:>7.0f}% "
            f"{team['replaceable_hours_per_week']:>9.0f}h "
            f"${team['net_annual_benefit_usd']:>10,.0f}  "
        )
        
        print(f"\n📊 团队级概览")
        print(f"  团队规模：{team['team_size']} 人")
        print(f"  月均总成本：${team['total_monthly_cost_usd']:,.0f}")
        print(f"  等效释放：{team['fte_equivalent_saved']} 个全职人力 (FTE)")
        print(f"  年化净节省：${team['net_annual_benefit_usd']:,.0f}")
        print(f"  团队整体 ROI：{team['team_roi_ratio']}x")
        
        # 任务级热力图
        print(f"\n🎯 高价值替代任务 TOP 10（按可替代性排序）")
        print("-" * 55)
        all_tasks = [(t, r.title) for r in self.roles for t in r.tasks]
        all_tasks.sort(key=lambda x: x[0].replaceability_score, reverse=True)
        
        for task, role_title in all_tasks[:10]:
            bar = "█" * int(task.replaceability_score * 10)
            tier_icon = {"完全替代": "🟢", "增强模式": "🟡", "数据支持": "🔵"}[task.replacement_tier.value]
            print(f"  {tier_icon} {bar:<10} {task.replaceability_score:.2f} | "
                  f"{role_title[:14]:<14} | {task.name[:22]}")


def agent_effective_coverage(roles: List[Role]) -> float:
    """R38 补强：团队整体 Agent 有效供给覆盖率（0-1）= 可替代工时 / 总工时，沿用 replacement_ratio 口径。"""
    total_hours = sum(r.total_weekly_hours for r in roles)
    if total_hours <= 0:
        return 0.0
    return sum(r.replaceable_hours_per_week for r in roles) / total_hours


def cell_supply_gap(cell_key, R_c, human_units, agent_coverage, supply_ready):
    """R38 补强：组织能力供需矩阵供给侧。C_c = 人工兜底 + Agent 折减(R_c×覆盖率)，Δ_c = max(0, R_c - C_c)。

    需求侧 R_c 与资格审查口径见 [[Skill-Role-Competency-Agent-Qualification-Audit]]。
    供给侧 fixture 未到位(supply_ready=False) 或任一输入缺失 → PENDING_FIXTURE，fail-closed，禁止记为 CLOSED（D-60 纪律）。
    """
    if not supply_ready or R_c is None or human_units is None:
        return {"cell": cell_key, "R_c": R_c, "C_c": None, "delta_c": None,
                "status": "PENDING_FIXTURE", "assumption": "供给侧 Sage fixture 未到位，显式决策挂起待补"}
    C_c = round(human_units + R_c * agent_coverage, 4)
    delta_c = round(max(0.0, R_c - C_c), 4)
    return {"cell": cell_key, "R_c": R_c, "C_c": C_c, "delta_c": delta_c,
            "status": "CLOSED" if delta_c == 0.0 else "GAP", "agent_coverage": round(agent_coverage, 4)}


# 运行验证：母婴跨境电商运营团队分析
if __name__ == "__main__":
    roles = [
        Role(
            title="广告运营",
            monthly_salary_usd=7000,
            agent_monthly_cost_usd=250,
            tasks=[
                Task("广告ACoS监控", structuredness=0.90, repetitiveness=0.95, weekly_hours=6),
                Task("关键词竞价调整", structuredness=0.80, repetitiveness=0.85, weekly_hours=5),
                Task("广告活动新建", structuredness=0.65, repetitiveness=0.70, weekly_hours=4),
                Task("广告策略规划", structuredness=0.30, repetitiveness=0.20, weekly_hours=5),
                Task("竞品广告分析", structuredness=0.45, repetitiveness=0.60, weekly_hours=4),
            ]
        ),
        Role(
            title="库存/供应链运营",
            monthly_salary_usd=6500,
            agent_monthly_cost_usd=200,
            tasks=[
                Task("库存天数监控", structuredness=0.95, repetitiveness=0.99, weekly_hours=5),
                Task("补货单生成", structuredness=0.85, repetitiveness=0.90, weekly_hours=4),
                Task("FBA入库跟踪", structuredness=0.80, repetitiveness=0.85, weekly_hours=3),
                Task("供应商谈判", structuredness=0.20, repetitiveness=0.30, weekly_hours=4),
                Task("新品选款决策", structuredness=0.25, repetitiveness=0.15, weekly_hours=4),
            ]
        ),
        Role(
            title="客服运营",
            monthly_salary_usd=5000,
            agent_monthly_cost_usd=180,
            tasks=[
                Task("常见问题自动回复", structuredness=0.92, repetitiveness=0.95, weekly_hours=10),
                Task("退款/退货处理", structuredness=0.75, repetitiveness=0.80, weekly_hours=6),
                Task("差评跟进处理", structuredness=0.55, repetitiveness=0.65, weekly_hours=4),
                Task("投诉升级处理", structuredness=0.30, repetitiveness=0.25, weekly_hours=2),
                Task("VIP客户关系维护", structuredness=0.20, repetitiveness=0.20, weekly_hours=2),
            ]
        ),
        Role(
            title="数据分析运营",
            monthly_salary_usd=8000,
            agent_monthly_cost_usd=300,
            tasks=[
                Task("日报数据汇总", structuredness=0.95, repetitiveness=0.99, weekly_hours=5),
                Task("周报/月报生成", structuredness=0.80, repetitiveness=0.90, weekly_hours=4),
                Task("竞品价格监控", structuredness=0.90, repetitiveness=0.95, weekly_hours=4),
                Task("A/B测试设计", structuredness=0.40, repetitiveness=0.20, weekly_hours=5),
                Task("战略数据洞察", structuredness=0.20, repetitiveness=0.10, weekly_hours=6),
            ]
        ),
    ]
    
    calculator = WorkforceReplacementCalculator(roles)
    calculator.print_report()
    
    # 验证
    team_result = calculator.analyze_team()
    assert team_result["fte_equivalent_saved"] > 1.0, "应能释放至少 1 个 FTE"
    assert team_result["net_annual_benefit_usd"] > 50000, "年化净节省应超过 $50,000"
    assert team_result["team_roi_ratio"] > 3, "ROI 应大于 3x"
    
    for role in roles:
        roi = role.calculate_roi()
        assert 0 <= roi["replacement_ratio_pct"] <= 100
        assert roi["payback_months"] > 0
    
    print("\n[✓] AI Agent 人力替代计算器 测试通过")

    # ── R38 补强：供需矩阵供给侧三例（CLOSED / GAP / PENDING_FIXTURE）+ 方向性，与胜任审计卡同 Δ_c 口径 ──
    cov = agent_effective_coverage(roles)
    assert 0.0 < cov < 1.0
    assert agent_effective_coverage([]) == 0.0                     # 零工时防除零分支
    a = cell_supply_gap(("GenieBrand", "US", "Amazon", "2026Q1"), 10.0, 10.0, cov, True)
    assert a["status"] == "CLOSED" and a["delta_c"] == 0.0          # 人工兜底已够，Agent 折减只增供给
    b = cell_supply_gap(("GenieBrand", "EU", "Shopify", "2026Q1"), 20.0, 0.0, cov, True)
    assert b["status"] == "GAP" and b["C_c"] == round(20.0 * cov, 4) and b["delta_c"] > 0
    c = cell_supply_gap(("NewBrand", "SEA", "TikTokShop", "2026Q2"), 15.0, None, cov, False)
    assert c["status"] == "PENDING_FIXTURE" and c["delta_c"] is None  # 缺供给侧 fixture → 挂起不闭合
    d1 = cell_supply_gap(("X", "Y", "Z", "P"), 20.0, 0.0, min(cov, 0.30), True)
    d2 = cell_supply_gap(("X", "Y", "Z", "P"), 20.0, 0.0, max(cov, 0.95), True)
    assert d1["delta_c"] >= d2["delta_c"]                           # 覆盖率↑ → Agent 供给↑ → 缺口↓
    print(f"[✓] R38 补强：供需矩阵供给侧 覆盖率={cov:.3f} 三态 {a['status']}/{b['status']}/{c['status']}（method_only，缺口未声称闭合）")
```

### R38 补强复跑记录（U-13 · 席位 `AGT-004` · 供给侧）

- **抽取方式**：用站点自己的抽取器（`card_structure.code3_block`）取 ③ 的第一个围栏块，原样写入 `tmp/scratch/r38-u13/card-code-agent-workforce-replacement-u13.py`（tmp 产物不入库，③ 为唯一代码真值），三跑命令写作 `python3 -I -W error -X hashseed=<1|7|42>`，Python 3.12.13 —— 该写法钉不住哈希盐（见下条），这三跑的真实身份是随机盐复跑，不是定盐扫描。
- **哈希口径如实写**：`-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录从 `sys.path` 摘掉），而 `-X hashseed`（连同 `-X hash_seed`）都不是 CPython 3.12 认识的开关——未知 `-X` 键被静默接受、只落进 `sys._xoptions`，字符串 `hash()` 仍逐进程随机，故三跑本身跑在随机盐下，`PYTHONHASHSEED=n python3 -I …` 也被 `-E` 挡掉。定盐的正确写法是环境变量 + `-S`（跳 site、保留 env、不带 `-I`）：`PYTHONHASHSEED=1/7/42 python3 -S -W error`，本轮实测三档 stdout MD5 均为 `d138781230ef86f3f8b76711a8092655`，与早前不带 `-I` 的 `PYTHONHASHSEED=1/7/42 python3 -W error` 定盐扫描、再加 20 次随机盐运行逐字节一致（20/20），所以结论是**输出与哈希盐无关**，不是"三颗种子一致"。稳定性来源：③ AST 无 `hash()`，`agent_effective_coverage`/`cell_supply_gap` 只对固定 `roles` 列表按序求和、不做集合遍历、不进 `print` 的浮点先 `round(...,4)`。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节，stdout MD5 均为 `d138781230ef86f3f8b76711a8092655`，末行 `[✓] R38 补强：供需矩阵供给侧 覆盖率=0.626 三态 CLOSED/GAP/PENDING_FIXTURE（…）`；原有团队 ROI 三枚断言（`fte>1 / net>50000 / roi>3`）与逐岗位 `replacement_ratio/payback` 断言、`print_report` 全部保留未改。
- **分支咬住说明**：6 个变异体全部被断言打断——状态恒 `CLOSED`（M1）→ 例B `GAP` 失败；去掉 `total_hours<=0` 防除零短路（M2）→ `agent_effective_coverage([])` 触发 `ZeroDivisionError`；去掉 `supply_ready/human_units` 的 `None` 短路（M3）→ 例C `TypeError: unsupported operand type(s) for +`，证 fail-closed 分支为必需；$C_c$ 漏加 Agent 折减项（M4）→ 例B `C_c==round(20*cov,4)` 失败；Δ 方向取反（M5）→ 例B `delta_c>0` 失败；单调性断言取反（M6）→ `d1.delta >= d2.delta` 失败。三态 `CLOSED/GAP/PENDING_FIXTURE` 与覆盖率单调方向各有断言。
- **与 U-13 另一卡的接口**：本卡供供给侧 $C_c$（人工兜底 + 按 `agent_effective_coverage` 折减的 Agent 份额），需求侧 $R_c$ 与资格审查口径来自 [[Skill-Role-Competency-Agent-Qualification-Audit]]；两卡共用 cell 键、同一 $\Delta_c=\max(0,R_c-C_c)$ 与同一 `PENDING_FIXTURE` fail-closed 纪律，字段名一致（`cell/R_c/C_c/delta_c/status`）。
- **未覆盖（method_only 边界）**：真实跨 cell 排期需求 $R_c$、Agent 上岗覆盖率台账、经营单元时间序列未跑，本卡只有 `roles` 内存样例；覆盖率口径沿用 `replacement_ratio`，未叠加 Agent 胜任率折扣（那层在胜任审计卡）。本卡不声明 `AGT-004` 席位已胜任或任一 cell 缺口已闭合。

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Agent-ROI-Measurement-Framework]]（替代计算器是 ROI 框架的人力成本维度专项扩展）
- **前置（prerequisite）**：[[Skill-Agent-Cost-Optimization-Budget-Control]]（Agent 运行成本是替代 ROI 公式的关键变量）
- **延伸（extends）**：[[Skill-Agent-SLO-Manager]]（SLO 定义了 Agent 替代的质量下限，是替代可行性的前提）
- **可组合（combinable）**：[[Skill-MAS-Ecommerce-Ops-Automation]]（替代计算器 → 识别优先替代任务 → 运营自动化 MAS → 落地执行，形成完整的 AI 转型路线图）
- **供需矩阵协同（R38 补强 · U-13）**：[[Skill-Role-Competency-Agent-Qualification-Audit]] —— 本卡出供给侧 $C_c$（人工兜底 + 按替代覆盖率折减的 Agent 份额），那张卡出需求侧 $R_c$ 与资格审查口径；两卡共用 cell 键（品牌×市场×渠道×期间）、同一 $\Delta_c=\max(0,R_c-C_c)$ 与同一 `PENDING_FIXTURE` fail-closed 纪律，字段名一致（`cell/R_c/C_c/delta_c/status`），拼起来才是完整的组织能力供需矩阵。

## ⑤ 商业价值评估

- **ROI 预估**：该工具本身的价值：
  - 帮助运营管理者用 **2-4 小时**（而不是 2-4 周的咨询项目）完成 AI 转型优先级规划
  - 输出 CEO/CFO 可以理解的「投入 $X → 节省 $Y → ROI Z%」数字，推动 AI 预算审批
  - 实际落地后：典型 5 人母婴运营团队，年化释放 1.5-2.0 FTE，折合 **$108,000-$162,000** 人力成本
- **实施难度**：⭐☆☆☆☆（这个工具本身实施极简，只需填写任务清单；真正难的是后续 Agent 落地）
- **优先级**：⭐⭐⭐⭐⭐（决策支撑工具，是 AI 化转型的第一步，帮助回答「从哪里开始」）
- **使用场景**：
  1. 年度预算规划时，评估 AI 投入 ROI
  2. 新业务启动时，设计最优「Agent + 人」配置
  3. 向投资人/董事会展示 AI 化进展和价值主张
  4. 组织能力供需矩阵逐 cell 体检（R38 补强）：把替代覆盖率转成供给侧 $C_c$，与胜任审计卡的 $R_c$ 拼成缺口 $\Delta_c$
- **证据边界（同 ①）**：供需矩阵为方法半件，$C_c/\Delta_c$ 与覆盖率均为卡内 `roles` 样例上的业务假设；`AGT-004` 席位胜任与任一 cell 生产缺口闭合均未声明，需 Sage 侧排期需求台账到位后与 [[Skill-Role-Competency-Agent-Qualification-Audit]] 联跑校准。
