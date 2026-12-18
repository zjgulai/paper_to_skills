---
title: Skill Blind Test Oracle — Skill 盲测 oracle：隐藏答案集、运行快照与失败样例版本化
doc_type: knowledge
module: 10-MAS
topic: skill-blind-test-oracle
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2612.25276
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-004
evidence_status: method_only_pending_fixture
---
# Skill Card: Skill Blind Test Oracle — Skill 盲测 oracle

> **论文**：Red-Teaming the Grader: Mutation-Validated Constraint Checking for Tool-Agent Benchmarks (2026-12-15, cs.SE, NeurIPS 2026 "Who Verifies the Agents?" workshop, non-archival)
> **arXiv**：2612.25276v1 | **桥梁**: 10-MAS ↔ 16-智能体工程 ↔ 12-ML基础 | **席位**: `AGT-048`, `AGT-004` | **槽位**: 盘点报告 `W2-20`（`drafts/analysis/sage-53-seats-capability-gap-paper2skill-selection-draft-20261217.md` §4 波 2 选题表；原引 DUTY 编号在仓内无 duty registry 可解析，不引用）
> **证据口径**：本卡为方法半件（`evidence_status: method_only_pending_fixture`），不构成 `AGT-048`／`AGT-004` 席位胜任证据，也不闭合对应 P0 缺口。
> **反直觉来源**：要盲测的不是 Agent 而是判分器：只复核失败运行永远看不到「错误却通过」的结果，它们和正常 pass 混在一起；在不重跑任何被评 Agent 的前提下重判 117,600 条 stored records，仅替换 scorer file 就翻掉 894 条判决（482 fail-to-pass、412 pass-to-fail），成功数却只动 70。
> **业务桥**：Skill 卡片与 Agent 工具链的「通过」是判分器认证的一项声明；把 Skill 授予自动执行权限前，要能用隐藏答案集 + 可离线重放的运行快照 + 版本化失败样例独立复核，而不是重跑模型或读开发方自带的绿灯测试。
## ① 算法原理
### 核心思想（实证锚点）

盲测对象是 oracle 自身：每个 reported success 都是判分器认证的声明，只复核失败运行看不到「错误却通过」的结果。NLE-Bench 800 场景，200 dev 公开、600 test 的 scenario files 与逐记录判决 withheld。审计从判分器已接受的 stored reference trajectory 出发做五类变异（M1 删步、M2 删目标、M3 换参数、M4 数值 +7、M5 换字符串或类型），得 527 candidate sites（305 defect、193 指令留白、25 参考解有误、4 探针伪影）；新检查只有「候选被拒且参考解仍通过」才可接受，指令有意留白则不加。重判 117,600 条 stored records 未重跑 Agent：在 85,898 条可重判 feasible records 中只换 scorer file 就翻转 894 条（482 F2P／412 P2F，净 +70），只改外围代码再翻 673 条，corpus v3.1→v3.2 再翻 1,372 条——故判决须绑定 scorer 文件哈希＋外围代码版本＋corpus 版本，契约摘要哈希识别不了可执行件。
### 数学直觉

通过是合取而非布尔：`pass = ∧_i check_i(final_state)`，而 check 集合本身要先被变异证伪；盲测强度 = 变异族覆盖 × 答案集隐藏度，判决可信度 = `f(scorer_file_hash, surrounding_code_ver, corpus_ver)`，缺一层即不得宣称可复现。版本比较是迁移矩阵：`changed = F2P + P2F ≥ |F2P − P2F| = |net|`，只报净通过率会同时遮蔽两个方向。
### 关键假设与迁移

- 前提是有可离线重放的快照（initial/final state、调用序列、fixture 与 instruction 身份）；缺状态的记录按显式策略留痕，不静默补判（8,182 条无 state pair 者按失败保留）。
- 变异只覆盖 stored trajectory 邻域：多站点协同作弊、经另一路径到达的错误终态看不到；23 个谓词各配 normal／boundary／adversarial 三例，缺例即 meta-test 失败，未注册谓词与畸形约束一律 fail closed。
- 证据来自单一视频剪辑域，defect 标签是 coding-agent 语义判断，无 human validation 与 inter-rater agreement；本卡只迁移审计协议与证据结构，业务阈值须另做 fixture 回执。
## ② 母婴出海应用案例
### 场景1：客服退款 Skill 的授权前盲测

- **业务问题**：给客服 Agent 的「退款＋改地址」Skill 在开发方自带的可见题集上几乎全绿，题面、约束与判分脚本都看得见，过拟合题面即可刷分，却要先拿它申请自动执行退款权限。
- **预期产出**：隐藏答案集（题目＋约束＋逐记录判决三样都不给开发方）加冻结运行快照，只重判不重跑模型，输出 F2P／P2F 迁移矩阵与 scorer 身份指纹，作为该 Skill 能否接生产权限的证据件。
- **三轨验证**：成本是首轮建包与快照落盘；合规上每条判决可追到版本、缺状态留痕不补判；风险是隐藏集一旦泄漏即失效，须换题重跑。
### 场景2：外部 Skill 供应包验收与失败样例台账

- **业务问题**：外包或合作方交来的 Skill 包自带单元测试全绿，但没人知道判分器有多松；母婴店里一次批量改价或批量退款动作判错就是毛利与客诉事故。
- **预期产出**：对其已接受轨迹施最小变异族，产出带 (class, scenario, step) 稳定 key 的候选清单（M1–M3 只有三元组，值变更类 M4／M4-full／M5 才追加 param，③ 的 `site()` 即按此条件式构造），cause（缺陷／指令留白／参考解错／探针伪影）与 state（已封堵／弱封堵／待修）分列记账，且缺陷关闭必须同时给出「候选被拒、参考解仍通过」的反向证据。
- **三轨验证**：成本是变异族与重放环境搭建；合规上把「通过率上升」换成双向翻转数才准进决策；风险是单域证据不外推，弱封堵与留白判错需人工复核。
## ③ 代码模板
```python
import hashlib
# 构造样例（非论文数据）：论文口径见 ① 与证据包 verification_report.md
KINDS = ("normal", "boundary", "adversarial")
SNAPSHOT = {  # scorer file A：存在性检查漏类型；另一条把无关字段一起钉死（误拒正确解）
    "type_pinned": lambda st: len(st["transitions"]) > 0,
    "no_deleted_target": lambda st: st["want_absent"] not in st["clips"] and st["speed"] == st["want_speed"],
    "clip_exists": lambda st: "a" in st["clips"],
}
REVISED = {  # scorer file B：补类型检查、去掉多余合取、要求状态真的变化
    "type_pinned": lambda st: st["transitions"] == [st["want_type"]],
    "no_deleted_target": lambda st: st["want_absent"] not in st["clips"],
    "clip_exists": lambda st: "a" in st["clips"] and st["touched"],
    "name_pinned": lambda st: st["media"].rsplit("/", 1)[-1] == st["want_media"],
    "full_path": lambda st: st["media"] == st["want_media"],
}
def grade(state, constraints, registry):
    """重放 stored final state 重判，不重跑 Agent；未注册/畸形约束一律 fail closed。"""
    if not isinstance(constraints, list):
        return "FAIL", "malformed-constraint"
    for name in constraints:
        if name not in registry:
            return "FAIL", "unknown-constraint:" + name
        if not registry[name](state):
            return "FAIL", name
    return "PASS", ""
def site(cls, scenario, step, param=None):
    """论文口径的候选站点 key：M1–M3 是 (class, scenario, step)，只有值变更类 M4／M4-full／M5 追加 param。"""
    return (cls, scenario, step) if param is None else (cls, scenario, step, param)
def closed(candidate, reference):
    """只有『候选被拒且参考解仍通过』才算封堵，否则是假封堵。"""
    return candidate == "FAIL" and reference == "PASS"
def meta_test(cases, registry):
    """每个谓词都要齐 normal/boundary/adversarial 三例且已注册，缺例即评估失败。"""
    for pred in sorted(set(cases) | set(registry)):
        if sorted(cases.get(pred, [])) != sorted(KINDS) or pred not in registry:
            return False
    return True
def transition(before, after):
    """F2P 与 P2F 分开统计：只报净变化会同时遮蔽两个方向。"""
    keys = sorted(set(before) | set(after))
    f2p = sum(1 for k in keys if before[k][0] == "FAIL" and after[k][0] == "PASS")
    p2f = sum(1 for k in keys if before[k][0] == "PASS" and after[k][0] == "FAIL")
    return {"f2p": f2p, "p2f": p2f, "changed": f2p + p2f, "net": f2p - p2f}
def identity(scorer_file, harness_ver, corpus_ver):
    """判决身份 = scorer 文件 + 外围代码 + corpus；契约摘要识别不了可执行件。"""
    blob = "\x1f".join((scorer_file, harness_ver, corpus_ver)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]

REF = {"touched": True, "transitions": ["cross_dissolve"], "want_type": "cross_dissolve",
       "clips": ["a", "b"], "want_absent": "c", "speed": 1.0, "want_speed": 1.0}
NULL = dict(REF, touched=False, transitions=[], clips=["a"])   # 空动作，旧 scorer 的存在性检查白过
PATH_REF = dict(REF, media="clips/outro.mp4", want_media="outro.mp4")
PATH_WEAK = dict(PATH_REF, media="alt/outro.mp4")              # 换目录不换文件名
RECORDS = {"r1": (REF, ["type_pinned"]), "r2": (dict(REF, transitions=["dip_to_black"]), ["type_pinned"]),
           "r3": (dict(REF, speed=2.0), ["no_deleted_target"]),
           "r4": (dict(REF, clips=["a", "c"], speed=2.0), ["no_deleted_target"]), "r5": (NULL, ["clip_exists"])}
before = {k: grade(s, c, SNAPSHOT) for k, (s, c) in RECORDS.items()}
after = {k: grade(s, c, REVISED) for k, (s, c) in RECORDS.items()}
mv = transition(before, after)
assert mv == {"f2p": 1, "p2f": 2, "changed": 3, "net": -1} and mv["changed"] != abs(mv["net"])
assert before["r5"] == ("PASS", "") and after["r5"] == ("FAIL", "clip_exists")
assert before["r4"] == ("FAIL", "no_deleted_target") and after["r1"] == ("PASS", "") and after["r3"] == ("PASS", "")
# 封堵三态：真封堵 / 弱封堵（候选仍过）/ 连参考解一起拒
cand, weak, ref = (grade(x, ["name_pinned"], REVISED)[0]
                   for x in (dict(PATH_REF, media="alt/outro_v2.mp4"), PATH_WEAK, PATH_REF))
assert closed(cand, ref) is True and closed(weak, ref) is False
assert (cand, weak, ref) == ("FAIL", "PASS", "PASS")  # 三态各有归属：否则「全拒／全过」也能凑出 closed()==False
assert closed(grade(PATH_WEAK, ["full_path"], REVISED)[0], grade(PATH_REF, ["full_path"], REVISED)[0]) is False
# full_path 钉过头是「连参考解一起拒」，不是「什么都不拒」：两条判决都必须实测为 FAIL
assert grade(PATH_WEAK, ["full_path"], REVISED) == grade(PATH_REF, ["full_path"], REVISED) == ("FAIL", "full_path")
assert grade(PATH_REF, ["name_pinned"], SNAPSHOT)[1] == "unknown-constraint:name_pinned"
CASES = {p: list(KINDS) for p in REVISED}
assert meta_test(CASES, REVISED) is True and meta_test({**CASES, "clip_exists": ["normal"]}, REVISED) is False
assert meta_test({**CASES, "ghost": list(KINDS)}, REVISED) is False
assert grade({"touched": True}, "type_pinned", SNAPSHOT) == ("FAIL", "malformed-constraint")
assert grade(REF, ["not_registered"], SNAPSHOT)[1] == "unknown-constraint:not_registered"
assert site("M5", "T-002", "step2", "transition_type") == ("M5", "T-002", "step2", "transition_type")
assert len(site("M1", "T", "s1")) == 3 and len(site("M4", "T", "s1", "speed")) == 4  # M1–M3 无 param 槽，值变更类才有
assert len({site("M5", "T", "s2", "transition_type"), site("M5", "T", "s2", "effect_type"),
            site("M5", "T", "s2", "transition_type"), site("M1", "T", "s2")}) == 3   # 同站点仅 param 不同才分键
assert len({site("M1", "T", "s1"), site("M2", "T", "s1"), site("M1", "T", "s2")}) == 3  # class／scenario／step 任一变动换键
i1 = identity("revised.py", "harness-3.1", "corpus-v3.1")
assert i1 == identity("revised.py", "harness-3.1", "corpus-v3.1") and i1 != identity("revised.py", "harness-3.2", "corpus-v3.1")
print(f"f2p={mv['f2p']} p2f={mv['p2f']} net={mv['net']} scorer={i1}")
print("[✓] Skill盲测oracle自检通过")
```
**运行口径**：批次命令 `python3 -I -W error -X hashseed=1/7/42` 三跑均输出末行 `[✓]`、stdout MD5 `b054285dd7a2ac74dc4aeec655d6c88f`（`f2p=1 p2f=2 net=-1 scorer=e6d09594c615`）；但 `-X hashseed=` 与 `-X hash_seed=` 都不被本机 CPython 3.12.13 识别（未知 `-X` 键只静默落进 `sys._xoptions`），且 `-I` 隐含 `-E` 连 `PYTHONHASHSEED` 一起屏蔽，这三跑实际是三次随机盐进程。真定盐要写 `PYTHONHASHSEED=1/7/42 python3 -S -W error <③>`（去 `-I`、用 `-S` 跳 site 但保留 env），实测定盐三跑与随机盐三跑 MD5 同为上值，结论是**输出与哈希盐无关**而非「三颗 seed 一致」：③ 只用 `hashlib.sha256` 与 `sorted()`，集合两处是 `sorted(set(...) | set(...))` 并集后立即排序、两处只作 `len({...}) == 3` 计数断言，都不参与输出序。**变异实测**：对该脚本逐条删改 19 处分支判定（去掉畸形约束守卫、未注册约束改为跳过、检查失败改为跳过、`closed` 的 `and` 改 `or`、只查候选被拒、meta-test 缺例改为通过、未注册谓词放过、`changed` 用净变化、F2P/P2F 混计、identity 不含外围代码版本、类型检查退回存在性、不要求状态变化、多余合取取反、site key 规则取反、site 丢掉 step、钉名改钉整路径、钉名改恒真、`full_path` 改比 basename、`full_path` 改恒真），每一处都至少被一条断言打断；末四处专钉封堵判定的盲区——只断言 `closed(...) is False` 时，把 `full_path` 换成 basename 比较或换成恒真都能蒙过去（「连参考解一起拒」与「什么都不拒」在 `closed` 里同形），补上逐条判决断言后才分开。
## ④ 技能关联

- **对照（不是同一件）**：[[Skill-Co-Evolutionary-Skill-Verification]]：它的 surrogate verifier 是看得见任务的 LLM 现合成断言，没有隐藏答案集、没有判决身份，属候选生成器而非盲测 oracle。
- **前置/可组合**：[[Skill-Glass-Box-MAS-Observability]]：推理轨迹与状态留痕是本卡离线重判所需的运行快照。
- **前置/可组合**：[[Skill-MAS-Testing-Verification]]：覆盖制导 fuzzing 与本卡的变异族互补，前者找执行期崩溃，后者找判分器漏检。
- **延伸技能**：[[Skill-Agent-Autonomy-Completion-Eligibility-Bench]]：自治资格的授予应消费本卡产出的盲测判决与迁移矩阵，而非可见题集分数。
- **延伸技能**：[[Skill-Anomaly-Queue-Governance-Registry]]：失败样例台账要进队列治理，弱封堵与待修项不能被「已发现数」一个指标吞掉。
## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：建一套 200 题隐藏答案集加快照落盘约 3–8 人日，一轮重判在分钟级（论文对 117,600 条记录重判加谓词用例与复算的 wall-clock 约 80 秒，同机同代码口径，非生产环境）；收益区间——按单店月 GMV 30–80 万元、一次错误批量改价或误退款资损占 0.5%–2% 估，拦下一次即约 0.15–1.6 万元，量级远低于一次批量误操作叠加平台处罚的尾部损失。更大价值是把「通过率上升」从自动执行授权依据里剔除。
- **实施难度**：⭐⭐⭐☆☆；主要成本在运行快照落盘、答案集隔离与判分器版本登记，不在变异与重判逻辑本身。
- **优先级**：⭐⭐⭐⭐☆；凡是要把 Skill 授予退款、改价、下单等写权限的场景优先；纯只读分析类 Skill 可延后。
