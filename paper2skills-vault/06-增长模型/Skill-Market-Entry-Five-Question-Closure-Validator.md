---
title: Market Entry Five Question Closure Validator — 新市场五问闭环校验器
doc_type: knowledge
module: 06-增长模型
topic: market-entry-five-question-closure-validator
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2605.12840
expert_seats:
  - AGT-024
  - AGT-042
  - AGT-025
roadmap_phase: phase4
---

# Skill Card: Market Entry Five Question Closure Validator — 新市场五问闭环校验器

> **论文**：Decision Support for Marketplace Policies under Incomplete Evidence: From Replay to Launch Readiness (arXiv:2605.12840v1, stat.AP/cs.LG, Embry-Riddle, 2026-05-13)
> **席位**：`AGT-024`（准入与首单对账）、`AGT-042`（阶段移交状态机）、`AGT-025`（接续计划） | **画布**：`BVS-04 新市场与合规上架 / 市场准入发布器`
> **反直觉来源**：卡内数字均出自该论文。Season-2 冠军策略 P18（Q75 Margin-Gated Floor）离线三项俱佳——47.7% replay yield lift、45.8% conservative p10 DR lift、43.9% out-of-time lift，仍不被授权直接上线，被改判 validate online（§4.6 Eq.14、§5.6/§5.7）。「选对策略」≠「判对完成条件」。
> **业务桥**：母婴出海进入新市场/新品类上架不是一句话决定，而是机会→路径→准入→首单对账→接续五问的闭合。相邻卡各答 2-3 问，本卡是统一闭合件：把每问转成二值门，缺证即 BLOCK，只产出动作不产出分数。

---

## ① 算法原理

### 核心思想

实证锚点：Season-2 最优策略 P18 的 replay lift 47.7%、conservative p10 DR lift 45.8%、out-of-time lift 43.9% 三者齐备时，原文仍判 "does not recommend direct launch"，降级为 validate online（§4.6、§5.5、§5.7）。这说明强离线证据足以支撑「去验证」，不足以支撑「去上线」。

BVS-04 把市场进入的五问拆成七个独立二值门：R 上行收益、T 跨期迁移（首单对账）、S support 充分、C 保守下界为正、H guardrail 通过、B 响应鲁棒、I 干扰已在线解决。完成条件是两个合取量（Eq.14）：`Q̄ = R·T·S·C·H·B` 判「可验证」，`Q = Q̄·I` 才判「可上线」。缺任一门即降级，不打分。

### 数学直觉

通过是合取不是加权和：`Q̄ = ∏(R,T,S,C,H,B)`，`Q = Q̄·I`。任一必需门为 0，乘积即 0，动作从 launch 退到 validate online / hold / redesign（Table 2 四态）。门之间不可互相补偿——guardrail(H) 是硬地板，H=0 直接进 redesign，不因其它门满分而放行。校验器无权重，只输出「未闭合门清单」。

### 关键假设与移植陷阱

- 缺证即 BLOCK：Algorithm 1 第 11 行原文把无后续验证面板时的 T(π) 置为 **non-blocking placeholder=1 仅记录**；BVS-04 作五问闭合必须改成 **阻塞**，否则「首单对账」一问被空过。
- 论文场景是 RTB 广告 floor 策略上线，非新市场进入本身；五问语义映射（机会/路径/准入/首单对账/接续）由本卡外部构造，论文只提供闭合判定骨架与四态动作空间。
- Table 8 消融：5 个简化规则全部选中同一 P18 却误判 Direct launch，留下 6/5/6/5/5 个未闭合门；Full DSS 同策略改判 Online validation，未闭合门 0、launch overclaim=No。

## ② 母婴出海应用案例

### 场景1：东南亚新市场进入发布门

- **业务问题**：团队用市场规模测算（机会）+ 一条准入合规通过，就宣布「可以进入某国母婴市场」，跳过首单对账与接续计划。
- **预期产出**：七门合取判定，缺 T（首单对账证据）或 I（干扰/接续）时判 validate online 或 hold，并输出具体未闭合门清单，不给出一个总分数。
- **三轨验证**：成本是把五问拆成机器可读门；合规上避免带未验准入的仓促上架；风险是门定义与真实品类结构不符导致空过。

### 场景2：新品类合规上架统一闭合

- **业务问题**：新品类只跑准入 guardrail（H 门）就走 Direct launch 流程，其它门（support/首单/接续）从未闭合，重演 Table 8 简化规则的误判。
- **预期产出**：以统一闭合件把「选对品类」与「判对完成条件」分离，复现「同一候选、不同规则给出不同动作」的审计标签，launch overclaim 记为 No。
- **三轨验证**：成本是每门绑定证据来源与阈值；合规上留痕阻塞假设（blocking assumptions 是产物件，§4.6 Algorithm 1 Ensure）；风险是阈值取自广告 replay 而非本品类，需重标。

## ③ 代码模板

```python
# arXiv:2605.12840 §4.6 Eq.14 — 缺证即 BLOCK 的五问闭合判定
# Q_bar = R·T·S·C·H·B (判 validate online), Q = Q_bar·I (才判 launch)
GATES = ["R", "T", "S", "C", "H", "B"]   # Q_bar 合取的六门
EXTRA = "I"                              # 仅 launch 额外要求

def open_gates(gates, action):
    """声称 action 下仍不闭合的门数；缺证据的门按阻塞计 False。"""
    need = GATES + ([EXTRA] if action == "launch" else [])
    return sum(1 for g in need if not gates.get(g, False))

def decide(gates):
    """七门映射到 Table 2 四态：launch / validate online / hold / redesign。"""
    qbar = all(gates.get(g, False) for g in GATES)          # R·T·S·C·H·B
    if qbar and gates.get(EXTRA, False):
        return "launch"
    if qbar:
        return "validate online"
    return "redesign" if not gates.get("H", False) else "hold"

# Full DSS 判 Season-2 冠军 P18：六门全闭合、I=0 -> validate online，非 launch
FULL = {"R": True, "T": True, "S": True, "C": True, "H": True, "B": True, "I": False}
assert decide(FULL) == "validate online"
assert open_gates(FULL, "validate online") == 0        # 论文: Full DSS 未闭合门 0
assert open_gates(FULL, "launch") == 1                 # 直接上线即在 I 门上 overclaim

# 消融(Table 8)：简化规则选中同一 P18 却误判 Direct launch
assert open_gates({"R": True}, "launch") == 6                       # replay-only
assert open_gates({"R": True, "T": True}, "launch") == 5           # season-three-only

# 四态分支均可达：补满 I 到 launch；guardrail(H) 失败直接 redesign
assert decide({**FULL, "I": True}) == "launch"
assert decide({**FULL, "H": False}) == "redesign"

# 移植陷阱修复：无 out-of-time 面板时 T 缺失必须阻塞，不置 non-blocking placeholder=1
NO_OOT = {"R": True, "S": True, "C": True, "H": True, "B": True, "I": False}
assert NO_OOT.get("T", False) is False and decide(NO_OOT) != "launch"

print(f"P18 动作={decide(FULL)} 未闭合门(validate)={open_gates(FULL,'validate online')}"
      f" 未闭合门(launch)={open_gates(FULL,'launch')}")
print("replay_only=6 season3_only=5 | 四态可达=launch/validate/hold/redesign")
print("[✓] 市场进入五问闭环校验器测试通过")
```

## ④ 技能关联

- **相邻闭合件**：[[Skill-New-Market-Entry-Readiness-Gate]] 答机会/路径/准入三问，本卡在其上补首单对账(T)与接续(I)门并做合取判定。
- **相邻闭合件**：[[Skill-Multimarket-Expansion-Readiness-Scorer]] 给出加码/退出打分，本卡把「打分」替换为「缺证即 BLOCK 的动作输出」。
- **上游/规模**：[[Skill-Market-Size-Estimation]] 供机会问（R 门）的量级证据，不可单独作为 launch 依据。
- **接续段**：[[Skill-Switchback-Experiment-Design]] 对应 §5.6 shadow logging→exchange-hour switchback→ramped 三段，产出 I 门证据。
- **跨域类比**：[[Skill-New-SKU-Launch-Readiness-Gate]] 供应链 SKU 上线门是同一「阶段完成≠可移交」状态机在 SKU 域的实例。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：拦下一次「证据未闭合就上架」的仓促进入——避免一整批滞销 SKU 与合规下架损失，即可覆盖把五问拆成门的一次性建模成本；更大价值是让市场进入的授权边界可计算、可审计。
- **实施难度**：⭐⭐⭐⭐☆；成本在把五问机器可读化、为每门绑证据来源与阈值、接入首单对账与接续面板，不在合取逻辑本身。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及新市场/新品类资金投放、下架合规风险或自动放行权限的场景优先——选对与判对完成条件的分离正是防止过度承诺的关键。
