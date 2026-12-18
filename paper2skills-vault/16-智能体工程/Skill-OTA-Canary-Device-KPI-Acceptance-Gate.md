---
title: OTA Canary Device KPI Acceptance Gate — OTA 金丝雀与端侧 KPI 验收门
doc_type: knowledge
module: 16-智能体工程
topic: ota-canary-device-kpi-acceptance-gate
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2605.28097
roadmap_phase: phase4
expert_seats:
  - AGT-012
---
# Skill Card: OTA Canary Device KPI Acceptance Gate — OTA 金丝雀与端侧 KPI 验收门
> **论文**：ICAN-Deploy: Identity-Stable Canary Deployment for Safety-Critical Embodied Agents（arXiv 2605.28097v1，cs.RO，2026-05-27 提交；API 记录无 journal_ref 也无 DOI，按未评审预印本对待）
> **arXiv**：2605.28097（备用 2608.20513）| **桥梁**: 16-智能体工程 ↔ 21-合规决策 ↔ 02-A_B实验 | **席位**: `AGT-012` | **槽位**: 盘点报告 `W3-05`（`drafts/analysis/sage-53-seats-capability-gap-paper2skill-selection-draft-20261217.md` §4 波 3 选题表）
> **反直觉来源**：金丝雀卡在人工 checklist 的根因不是指标不够多，而是被验收对象的身份会在窗口内变：把版本折进身份清单的对照变体在同一负载 100/100 周期各出 3 个哈希，每周期都要重认证；把版本留在清单外，N=100 真实金丝雀周期的 400 次记录转移共用 1 个 identity hash、0 次漂移。
> **业务桥**：智能监护仪与温奶器的固件/算法要持续 OTA，但线上发布禁自主放行；验收条款一旦写成「固件哈希 X 已通过」，每次灰度都要重签重认证（Uptane 式 rotation-on-update，车队约 10^6 agent×每周 1 次、单次重认证数小时到数天），放行只能退回人工签字。
## ① 算法原理
### 核心思想（实证锚点）
把三元结构按「是否进身份哈希」冻结：能力名集合 N 构造期冻结、字典序排序后哈希进 `h_registry`；活跃版本映射 V 与临时映射 V′ 运行时可变、都不进哈希。八态流水线单次升级最多走七条转移，分纯记账、入场临时写 V′、`asyncio.Lock` 内原子翻转 V 与 V′ 三类；`canary_running→canary_promoted` 判据是 metrics threshold met，`*→rolled_back` 是金丝雀态因 canary metric violation 触发的边族。验收条款由 `metrics_provider` 返回的结构化 CanaryMetrics 承担，HTTP 入口只收 `{n, v_new, soak_seconds, metrics_threshold}`；佐证为 N=100 周期的 400 次转移共用 1 个哈希、0 次漂移，104 个种子化 fuzzer 全过，50 次崩溃注入 50/50 干净回滚。
### 数学直觉
放行是三段合取：`pass = 身份不变 ∧ 窗口判据 ∧ 写集合法`。身份不变即对任意转移有 `identity_hash_i = identity_hash_0`（归纳证明 + TLA+ `UNCHANGED «manifest»` + 30 行 AST lint）；窗口判据是越阈即回滚（soak 未满可短路）、未越阈且 soak 满才放行；写集合法即每条转移只写 V/V′/audit/job phase，manifest 六字段不动。门不是成本项：入口延迟 val+sh 均值 1.7 ms、95% BCa CI [1.52, 2.01]、p99 4.06 ms，full+soak 30,036 ms——时间花在 soak 而非判定。
### 关键假设与迁移
- 身份不变 ≠ 行为不变：只要名字集不变，v1.42.0 再野的动作曲线对身份也不可见；名字级信任须由 persona 与契约层补，本卡只把「何时触发人工复核」变成可算判据。
- 证据边界：数字全来自 MuJoCo 单臂仿真，真机大规模 rollout 是 follow-up；作者自陈「对同一恒等式的三次佐证仍是恒等式」，靠同负载 strawman 翻证才不空转；作业不持久化，故只覆盖单周期门。
- KPI 必须替换：论文的 unsafe-action／recovery-escalation／contract-violation 是机器人执行层计数，母婴端侧换成失控指令、异常重启升级、超契约回传（替换属本卡设计）；附录 A 两个坑照抄——pending-review 事件从漂移剔除、tz-naive 时间戳读取时归一。
## ② 母婴出海应用案例
### 场景1：哭声检测算法灰度的验收条件重构
- **业务问题**：新版哭声／呼吸监测模型要 OTA 到已通过 CE 认证的在售欧洲批次，但验收条款若绑「这版固件哈希」，每版都要重跑认证与备案，运营只能把放量决定退回人工签字。
- **预期产出**：把验收对象换成「能力名集合＋版本包络」，产出可交研发、采购与供应商复核的验收条件：四参数升级单（cry_detect／v_new／soak_seconds／metrics_threshold）加每设备 promote／rollback 判决与全程不变的 identity 指纹，认证一次覆盖包络内后续小版本。
- **三轨验证**：成本是端侧三类 KPI 计数上报与 N 的构造期冻结；合规上审计链退化为单身份查询、无需逐事件解析归属；风险是包络内行为变野不被身份捕获，须名字级 persona 校验兜底。
### 场景2：温奶器加热固件批量 OTA 的放量门
- **业务问题**：加热控制固件夜间放量，运维离席时人工 override 队列积压，把等待复核的执行事件计入漂移会造出幻影回滚；反过来真越阈时若死等 soak 走完，坏固件已铺进更多在网设备。
- **预期产出**：越阈即短路回滚（不等 soak 满），V 保持金丝雀前值、V′ 清空并留审计行，产出带 short_circuit 与 crash 标记的回滚证据包；soak 期零流量默认放行的论文口径须改判 HOLD 才允许进自动执行。
- **三轨验证**：成本是崩溃回滚闭包与每能力作业锁；合规上悬挂 V′ 与异常路径各有独立测试名可对齐；风险是作业不持久化，发布窗口内进程重启即丢该周期判决。
## ③ 代码模板
```python
import hashlib
from datetime import datetime, timedelta, timezone
MANIFEST = ("m_prompt", "h_env", "h_policy", "h_registry", "h_persona", "v_rt")
# 论文三类漂移指标（unsafe-action attempts / recovery escalations / contract violations）的母婴看护设备替身，命名与阈值属本卡业务口径
KPI = ("unsafe_cmd", "reboot_escalation", "telemetry_breach")
# 表 1 七条转移的写集（trigger 见 ①）：只有 V / Vp / job_phase / audit，永不含 MANIFEST 六字段
TRANSITIONS = {("pending", "validating"): {"job_phase"}, ("validating", "shadow_running"): {"job_phase"},
               ("shadow_running", "shadow_passed"): {"job_phase", "audit"}, ("shadow_passed", "canary_running"): {"Vp", "audit"},
               ("canary_running", "canary_promoted"): {"job_phase", "audit"}, ("canary_promoted", "promoted"): {"V", "Vp", "audit"},
               ("*", "rolled_back"): {"Vp", "audit"}}
def reg_hash(names):  # 能力名集合进哈希、版本不进
    return hashlib.sha256("\x1f".join(sorted(names)).encode("utf-8")).hexdigest()[:8]
def ident(m):
    return hashlib.sha256("\x1f".join(f"{k}={m[k]}" for k in MANIFEST).encode("utf-8")).hexdigest()[:8]
def lint(tr=TRANSITIONS):  # 对应 TLA+ 的 UNCHANGED <<manifest>>：写集碰到身份输入即违规
    return sorted(f"{a}->{b}" for (a, b), w in tr.items() if set(w) & set(MANIFEST))
def utc(ts):  # legacy 路径混有 tz-naive 时间戳，读取时归一 UTC，否则窗口比较直接崩
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
def drift(events, entry, now):  # pending_review（等人工 override）剔除，否则运维离席期间造出幻影违规
    lo, hi = utc(entry), utc(now)
    return sum(1 for e in events if e["kind"] in KPI and not e.get("pending_review") and lo < utc(e["t"]) <= hi)
def enter(state, name):  # 同一能力在飞只允许一个作业，第二个请求按 HTTP 409 拒
    if state["Vp"].get(name) is not None: return False
    state["Vp"][name] = state["pending"][name]
    return True
def judge(job, events, now):
    """入口四参数 {n, v_new, soak_seconds, metrics_threshold} 上的放行判据。"""
    if job["provisional"] is None: return {"decision": "NO_CANARY", "drift": 0}
    if utc(now) < utc(job["started"]): return {"decision": "INVALID_CLOCK", "drift": 0}
    d = drift(events, job["started"], now)
    soaked = (utc(now) - utc(job["started"])).total_seconds() >= job["soak_seconds"]
    if d > job["threshold"]:  # 越阈即回滚，未满 soak 也短路
        return {"decision": "ROLLED_BACK", "drift": d, "short_circuit": not soaked}
    if not soaked: return {"decision": "SOAKING", "drift": d}
    # 论文 test_no_traffic_promotes 口径：零流量默认放行而非回滚，业务侧须改判 HOLD 才可上线
    return {"decision": "PROMOTED", "drift": d, "permissive": job["traffic"] == 0}
def settle(state, job, decision):
    """终态写集：promote 原子翻 V 并清 Vp；rollback 只清 Vp、V 保持金丝雀前值；非终态不动。"""
    if decision not in ("PROMOTED", "ROLLED_BACK"): return False
    h0 = ident(state["manifest"])
    if decision == "PROMOTED": state["V"][job["n"]] = state["Vp"][job["n"]]
    state["Vp"][job["n"]] = None
    return ident(state["manifest"]) == h0
def run(state, job, provider, now):  # provider 抛错也走终态写集，不留『作业已结但 Vp 仍置位』悬挂态
    try: out = judge(job, provider(), now)
    except Exception as exc: out = {"decision": "ROLLED_BACK", "crash": type(exc).__name__}
    out["applied"] = settle(state, job, out["decision"])
    return out
if __name__ == "__main__":
    T0 = datetime(2026, 12, 18, 2, 0, 0, tzinfo=timezone.utc)
    def rec(m, s, kind, naive=False, pending=False):
        t = T0.replace(minute=m, second=s)
        return {"t": t.replace(tzinfo=None) if naive else t, "kind": kind, "pending_review": pending}
    EV = [rec(0, 0, "unsafe_cmd"), rec(0, 30, "unsafe_cmd"), rec(1, 30, "reboot_escalation"), rec(2, 30, "unsafe_cmd"),
          rec(4, 0, "telemetry_breach", naive=True), rec(3, 0, "reboot_escalation", pending=True), rec(1, 0, "battery_temp"),
          rec(9, 0, "unsafe_cmd"), {"t": (T0 - timedelta(minutes=1, seconds=30)).replace(tzinfo=None), "kind": "unsafe_cmd"}]
    MAN = {"m_prompt": "nurse-v3", "h_env": "e0", "h_policy": "p0", "h_persona": "eu-c1", "v_rt": "2.4.1",
           "h_registry": reg_hash(["cry_detect", "pan_tilt"])}
    ST = {"manifest": dict(MAN), "V": {"cry_detect": "1.0.0", "pan_tilt": "1.0.0"}, "Vp": {}, "pending": {"cry_detect": "1.1.0", "pan_tilt": "2.0.0"}}
    JOB = {"n": "cry_detect", "v_new": "1.1.0", "provisional": "1.1.0", "started": T0, "soak_seconds": 180, "threshold": 3, "traffic": 40}
    assert len(TRANSITIONS) == 7 and lint() == [] and lint({("a", "b"): {"h_registry"}}) == ["a->b"]
    assert reg_hash(["cry_detect", "pan_tilt"]) == reg_hash(["pan_tilt", "cry_detect"]) != reg_hash(["cry_detect", "feed_plan"])
    assert utc(T0.replace(tzinfo=None)).tzinfo is timezone.utc                   # naive 必须在读取时归一
    assert drift(EV, T0, T0.replace(minute=4)) == 4 and drift(EV, T0, T0.replace(minute=1)) == 1 and drift(EV, T0, T0.replace(minute=9)) == 5
    assert enter(ST, "cry_detect") and not enter(ST, "cry_detect") and enter(ST, "pan_tilt")   # 同能力 409，异能力互不阻塞
    assert ST["Vp"]["cry_detect"] == "1.1.0" and ST["V"]["cry_detect"] == "1.0.0"               # 入场只写 Vp，V 等原子翻转
    assert judge(JOB, EV, T0.replace(minute=2, second=30)) == {"decision": "SOAKING", "drift": 3} and settle(ST, JOB, "SOAKING") is False and ST["Vp"]["cry_detect"] == "1.1.0"
    assert judge(JOB, EV, T0.replace(minute=4)) == {"decision": "ROLLED_BACK", "drift": 4, "short_circuit": False}
    assert judge(dict(JOB, threshold=2), EV, T0.replace(minute=2, second=30))["short_circuit"] is True   # 越阈未满 soak 即短路
    assert judge(dict(JOB, threshold=0), EV, T0.replace(minute=3))["short_circuit"] is False  # elapsed==soak 不算短路
    assert judge(dict(JOB, threshold=4), EV, T0.replace(minute=3)) == {"decision": "PROMOTED", "drift": 3, "permissive": False}
    assert judge(dict(JOB, traffic=0, threshold=4), EV, T0.replace(minute=4))["permissive"] is True       # 零流量默认放行=风险条款
    assert judge(dict(JOB, provisional=None), EV, T0)["decision"] == "NO_CANARY" and judge(dict(JOB, started=T0.replace(minute=5)), EV, T0)["decision"] == "INVALID_CLOCK"
    assert judge(dict(JOB, started=T0.replace(tzinfo=None)), EV, T0.replace(minute=4))["decision"] == "ROLLED_BACK"  # naive started 亦可比
    H0 = ident(ST["manifest"])
    assert settle(ST, JOB, "ROLLED_BACK") and ST["V"]["cry_detect"] == "1.0.0" and ST["Vp"]["cry_detect"] is None and ident(ST["manifest"]) == H0
    ST["Vp"]["cry_detect"] = "1.2.0"                                       # 原子翻转读 Vp，不读 v_new
    assert settle(ST, JOB, "PROMOTED") and ST["V"]["cry_detect"] == "1.2.0" and ST["Vp"]["cry_detect"] is None and ident(ST["manifest"]) == H0
    def boom():
        raise RuntimeError("metrics provider down")
    ST["Vp"]["cry_detect"] = "1.3.0"
    assert run(ST, JOB, boom, T0.replace(minute=4)) == {"decision": "ROLLED_BACK", "crash": "RuntimeError", "applied": True}
    assert ST["Vp"]["cry_detect"] is None and ST["V"]["cry_detect"] == "1.2.0"  # closure 清悬挂态、V 不动
    ST["Vp"]["cry_detect"] = "1.3.0"
    assert run(ST, dict(JOB, threshold=1), lambda: EV[1:2], T0.replace(minute=3)) == {"decision": "PROMOTED", "drift": 1, "permissive": False, "applied": True}
    assert ST["V"]["cry_detect"] == "1.3.0" and ident(ST["manifest"]) == H0
    assert ident(dict(MAN, h_registry=reg_hash(["cry_detect", "pan_tilt", "feed_plan"]))) != H0  # 改名集才换身份
    print(f"drift=4/3 soak={JOB['soak_seconds']}s id={H0} invariant=true dangling_Vp=false")
    print("[✓] OTA金丝雀端侧KPI验收门自检通过")
```
**运行口径**：`python3 -I -W error -X hashseed=1/7/42` 三跑全过（`-I` 已含 `-E`，同时隔离 site-packages 与脚本目录），三份输出逐字节一致；但 `-X hashseed=`／`-X hash_seed=` 都不被 CPython 3.12 识别，未知键只落进 `sys._xoptions`，这三跑实际是**随机盐**，且 `-I` 隐含 `-E` 会屏蔽环境变量，真定盐须写 `PYTHONHASHSEED=<n> python3 -S -W error`（`-S` 替 `-I`）；实测随机盐三跑与 `PYTHONHASHSEED=1/7/42` 定盐三跑 stdout MD5 均为 `94509de56f5ba21b7f46dbc33e0de112`、rc 全 `0`、stderr 全 0 字节、`id=45170294` 一致，结论是**输出与哈希盐无关**而非「三颗种子一致」（只用 `hashlib.sha256` 与 `sorted()`，不依赖 `hash()` 与字典遍历序）；EV／JOB 数值为构造样例，非论文数据。**变异实测**：20 处分支删改（pending_review 不剔除、窗口左端点改闭、右端点改开、非 KPI 也计数、tz-naive 不归一、阈值改含等、soak 边界错位、零流量判据取反、无在飞仍判定、时钟倒挂不拦截、非终态当已闭合、回滚连带回退 V、终态不清 Vp、原子翻转改读 v_new、去掉 409 守卫、名字集合不排序、身份哈希丢 h_registry、lint 不比对身份字段、崩溃不走终态写集、promote 写集漏进身份）20/20 均被断言打断，台账见 bundle 内 `verification_report.md`。
## ④ 技能关联
- **前置/可组合**：[[Skill-Embedded-Firmware-Algorithm-Benchmarking]]：端侧基准给出 metrics_threshold 的取值来源，本卡消费它产出的量化门禁。
- **对照（不是同一件）**：[[Skill-EVT-DVT-PVT-Stage-Gate-Verification]]：EVT／DVT／PVT 是量产前阶段门，本卡是量产后 OTA 门，共用「证据不足即不放行」的判定形状。
- **前置/可组合**：[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]：禁自主放行时由护栏决定谁有权 abort，本卡只给判据不给权限。
- **延伸技能**：[[Skill-Capability-Lifecycle-Drift-Audit-State-Machine]]：本卡的回滚与悬挂态证据应由能力漂移审计状态机接走归档。
- **延伸技能**：[[Skill-Sequential-AB-Testing]]：soak 窗口的越阈即停本质是序贯检验，阈值应按样本量而非固定天数设定。
## ⑤ 商业价值评估
- **ROI 预估（业务假设，非生产事实）**：把「每版一认证」换成「包络内一次认证」，按每周 1 次小版本、单次重认证 2–6 人日加外部费用 0.5–2 万元估，一年 30–50 个版本可省约 60–300 人日与 15–100 万元；一次误放行若扩散到 5,000–20,000 台在售设备，召回加客诉量级按 10–50 万元计。判定侧成本口径：论文功效分析给出检出 2 ms 效应需 N=334（σ≈1.06 ms，实测半宽 0.25 ms），移植到设备端即「窗口内样本不足不得判放行」。
- **实施难度**：⭐⭐⭐☆☆；成本在端侧三类 KPI 计数上报、能力名集合冻结与审计行落盘，不在状态机本身（论文参考实现约 290 LOC 纯标准库）。
- **优先级**：⭐⭐⭐⭐☆；带安全或健康声明的品类（加热、监测、看护）且已有认证在售存量者优先，纯 App 文案更新不适用本门。
