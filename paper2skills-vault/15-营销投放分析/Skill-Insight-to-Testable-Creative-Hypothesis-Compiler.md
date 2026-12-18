---
title: Insight-to-Testable-Creative-Hypothesis-Compiler — 洞察到可检验创意假设编译
doc_type: knowledge
module: 15-营销投放分析
topic: insight-to-testable-creative-hypothesis-compiler
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2602.07983
expert_seats:
  - AGT-030
  - AGT-035
roadmap_phase: phase4
---

# Skill Card: Insight-to-Testable-Creative-Hypothesis-Compiler — 洞察到可检验创意假设编译

> **论文**：Accelerating Social Science Research via Agentic Hypothesization and Experimentation (ExperiGen, Adobe MDSR / IIIT-Delhi / SUNY Buffalo, 2026)
> **arXiv**：2602.07983 | **桥梁**: 15-营销投放分析 ↔ 02-A_B实验 ↔ 16-智能体工程 | **画布机制**: `AD-07 增长实验、归因与增量评估 / 洞察→可检验创意假设编译门` | **席位**: `AGT-030`, `AGT-035`
> **反直觉来源**：卡内数字均出自该论文。统计显著挡不住假阳性——国会数据里「I ask unanimous consent」以 β=0.30、p<0.001 稳定复现，控制 session 变量后预测力消失、在民主党多数会期系数直接反转；ExperiGen 靠迭代证伪把它判废，而一次性生成的基线把它收进了假设库（§4.2/§8.2，β=0.30 出自 §8.2）。
> **业务桥**：母婴创意洞察今天以「文案灵感」形式直接进 A/B 排期，试真岗拿到的是没有特征口径、没有对照、没有窗口的形容词。本卡把洞察编译成因子化假设（construct→feature→covariate→test→方向/窗口），过可检验性四要件、Bonferroni 精炼门与功效可行性门再立项；筛选排序由 02/Skill-LLM-Experiment-Hypothesis-Generation 供给，不重复实现。

## ① 算法原理

### 核心思想

实证锚点：ExperiGen 比基线多发现 2–4× 统计显著假设（§4.2）、10 设置 9 最优（§4.1）、预测力高 7–17%（Abstract；§4.1 正文口径为 6–17%）；专家评 25 条：88% 新颖、76% 可研究、M=4.24/5（§4.2，完整细节 §7.4）。四要件（§2.1）：特征化、控协变量、对齐检验、稳健性分析；假设经 ReAct 实验员编译为结构化实验，族级 FDR（§2.3）。

### 数学直觉

精炼门（§2.4）：T 步证伪后仅 p < α_sig/T（Bonferroni）接受；外层按似然+新颖度选入。目标是压 Type-I，不是最大化预测精度。

### 关键假设与迁移

- 数据内显著≠线上可测：上线前补功效可行性门（BUSINESS_EXT，论文未建模，见③）；论文以预注册再开 A/B 闭环（§8.3）。
- 混淆可反转结论，须控制变量重跑（§4.2）；可复现靠同种子/数据/工具输出。

## ② 母婴出海应用案例

### 场景1：评论洞察→可检验头图文案假设（AGT-030）

- **业务问题**：评论挖掘显示妈妈群体高频抱怨夜间吸奶器噪音，创意组直接产出五版「静音主打」文案，没有一版说清测什么特征、跟谁对照、多久出结论，试真岗接手的仍是不可检验的形容词。
- **预期产出**：每条洞察编译成因子化假设（feature=标题含分贝数值、covariates=价格带/流量来源、test=两比例检验、robustness=剔大促周复算），未过四要件的退回内容侧，不进实验排期。
- **三轨验证**：成本是编译一轮约 0.5 个分析师日、不动创意产线；合规是「为什么测」全程留痕可审；风险是评论打标噪声会把真效应稀释成不显著。

### 场景2：竞品结构洞察→功效门控的 Listing A/B 立项（AGT-035）

- **业务问题**：竞品拆解发现带场景主图的 ASIN CTR 更高，运营想立刻全站改版；但小类目周访客不足 800，按 +1.5pp 的目标效应根本不可能在 8 周内做出显著结论，改版上线只会产出假阳性或假阴性。
- **预期产出**：输出实验编译单（检验、样本量、MDE、所需周期）加功效判定：供给不足的并入跨 ASIN 流量池或改测更大 MDE，通过才预注册上线；有混淆嫌疑的项（如品牌溢价）先控制变量复算再判。
- **三轨验证**：成本是纯计算不占投放预算；合规是欠功效实验被显式挡在立项前；风险是功效按历史 CTR 方差估的，大促期方差失真需重估。

## ③ 代码模板

```python
# 内核 arXiv:2602.07983：§2.1 可检验性四要件、§2.4 Bonferroni 精炼门 p<α/T、§4.2 混淆控制判废、
#   §2.3 族级 FDR（BH）、§4.3 两比例检验与 15.1k vs 3.4k 复算。功效可行性门与流量数值为 BUSINESS_EXT 合成。
import math
def two_prop_p(x1, n1, x2, n2):  # §4.3 two-proportion z 检验，双侧 p
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return math.erfc(abs(x1 / n1 - x2 / n2) / (se * math.sqrt(2.0)))
def testable(h):  # §2.1 四要件缺一不编译：feature / covariates / test / robustness
    return all(h.get(k) for k in ("feature", "covariates", "test", "robustness"))
def refine_gate(ps, alpha, T):  # §2.4 内层 T 步精炼后仅 p<α/T 的假设进入假设库
    return [p for p in ps if p < alpha / T]
def bh_accept(pvals, alpha):  # §2.3 族级 FDR，BH step-up（取满足条件的最大秩，非首个失败即停）
    m, k = len(pvals), 0
    order = sorted(range(m), key=lambda i: pvals[i])
    for rank, i in enumerate(order, 1):
        if pvals[i] <= alpha * rank / m: k = rank
    return set(order[:k])
def confound_flip(beta_raw, beta_ctrl, p_ctrl):  # §4.2/§8.2 控制混淆后不显著、归零或反转 → 判废
    if p_ctrl >= 0.05: return "drop_insignificant"
    if beta_raw * beta_ctrl <= 0: return "drop_reversed"
    return "keep"
def power_ok(p1, mde, n_week, weeks, pw=0.8):  # BUSINESS_EXT：功效可行性门（正态近似，α=0.05 双侧）
    p2 = p1 + mde
    n = n_week * weeks / 2
    z = mde / math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return 0.5 * math.erfc(-(z - 1.959964) / math.sqrt(2.0)) >= pw, n
BASE = {"insight": "夜间噪音抱怨", "feature": "标题含分贝数值", "covariates": ["价格带", "流量来源"],
        "test": "two_prop", "robustness": "剔大促周复算"}
assert testable(BASE)
assert not testable({**BASE, "feature": ""}) and not testable({**BASE, "covariates": []})
assert not testable({**BASE, "test": None}) and not testable({**BASE, "robustness": ""})  # 缺任一要件退回 AGT-030
PS = [0.05, 0.02, 0.001]  # 同族假设 3 步精炼轨迹；0.05 压线，严格不等式不接受
assert refine_gate(PS, 0.05, 1) == [0.02, 0.001] and refine_gate(PS, 0.05, 3) == [0.001]  # 0.02 只在无门控时假阳性
FAM1 = [0.001, 0.02, 0.03, 0.44]; FAM2 = [0.01, 0.04, 0.05]  # step-up：0.03/0.05 在更大秩仍入选
assert bh_accept(FAM1, 0.05) == {0, 1, 2} and bh_accept(FAM2, 0.05) == {0, 1, 2}
assert bh_accept([0.04, 0.5], 0.05) == set()  # 0.04 > α·1/2：秩阈值必须含 /m 分母
FLIPS = [confound_flip(0.30, 0.02, 0.31), confound_flip(0.30, -0.21, 0.004),
         confound_flip(0.18, 0.15, 0.01), confound_flip(0.30, 0.0, 0.001)]  # 末项=控制后系数归零（§8.2 β→0）
assert FLIPS == ["drop_insignificant", "drop_reversed", "keep", "drop_reversed"]  # 归零须判废：≤0 改 <0 则末项变 keep
assert power_ok(0.06, 0.015, 800, 8)[0] is False and power_ok(0.06, 0.015, 4000, 6)[0] is True  # 小池 defer
assert round((15100 / 3400 - 1) * 100) == 344  # §4.3 +344% 报名 uplift
assert two_prop_p(15100, 90000, 3400, 90000) < 1e-6 and 0.03 < two_prop_p(120, 2000, 90, 2000) < 0.036
assert two_prop_p(3400, 90000, 15100, 90000) == two_prop_p(15100, 90000, 3400, 90000)  # 组序无关：删 abs() 得 2−p
assert 0 < two_prop_p(90, 2000, 120, 2000) < 0.036  # 反向调用 p 仍落 (0,1)：删 abs() 实测 1.9666（非法概率）
print(f"精炼门={refine_gate(PS, 0.05, 3)} 混淆判废={[v for v in FLIPS if v != 'keep']} 族FDR={len(bh_accept(FAM1, 0.05))}/4")
print("[✓] Insight-to-Testable-Creative-Hypothesis-Compiler 测试通过")
```

## ④ 技能关联

- **上游输入（洞察侧）**：[[Skill-Evidence-Bound-Creative-Brief-Compiler]]——AGT-030 的证据绑定创意 brief 是本卡输入，本卡把 brief 观察编译成可检验假设；[[Skill-LLM-Experiment-Hypothesis-Generation]]——只管候选筛选排序、不管单条功效，本卡补四要件与功效门。
- **功效与执行**：[[Skill-Power-Analysis-Sample-Size]] 消费本卡编译单做样本量精算；[[Skill-Sequential-AB-Testing]] 承接上线后的持续观测口径。
- **多重校正与稳健性**：[[Skill-Empirical-Bayes-Multiple-Testing]] 处理族级 FDR 的贝叶斯变体；[[Skill-Experiment-Sensitivity-Robustness]] 对应 §2.1(iv) 稳健性重跑。
- **结果回注**：显著假设上线后由 [[Skill-Listing-Quality-Scoring]] 固化为 Listing 要素评分项、[[Skill-Channel-Budget-Reallocation-Trigger]] 接进预算重分配。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实，量级区间需自家实验回测）**：基数假设——单站点季度创意/Listing 实验立项 N = 8–24 个，单个无效 A/B 回收 2 个分析师周（设计执行；另有 3–4 周流量锁定属机会成本，不计入本数，计入则翻倍）。编译门每季度挡掉 1/4–1/3 的不可检验或欠功效立项，节省 ≈ 2 × (1/4–1/3) × N = 4–16 分析师周，取下沿保守口径约 5–12 分析师周/站点/季度。论文侧量级参照：单个显著假设上线等效每周 $29,570 付费流量价值（§4.3，Fortune 500 规模，不构成母婴业务收益承诺）。
- **实施难度**：⭐⭐⭐☆☆；四要件门与两比例功效检查不足 100 行，难点在创意洞察的特征操作化（分贝提及、视觉元素打标）与协变量口径。
- **优先级**：⭐⭐⭐⭐☆；创意实验高频迭代但流量池小（长尾类目、新品冷启动）的站点优先，立项前排期即被本卡门控。
