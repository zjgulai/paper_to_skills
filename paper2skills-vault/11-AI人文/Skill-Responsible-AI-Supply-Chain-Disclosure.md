---
title: 负责任AI供应链披露检查器 — 有 AI 参与不等于需披露，纯辅助计算不该写进 ESG 报告
doc_type: knowledge
module: 11-AI人文
topic: responsible-ai-supply-chain-disclosure
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 负责任AI供应链披露检查器 — 有 AI 参与不等于需披露，纯辅助计算不该写进 ESG 报告

> **依据**：CSRD 等具体条款与阈值随政策变化，以当年公布为准，本卡不内置罚额
> **桥梁**: 11-AI人文 ↔ CVS-02 知识与Skill供应（能力供给件，不落业务节点） | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：ESG / AI 治理报告里最容易做错的一步，是「把用了 AI 的环节全写进去」——
> 看着最负责，其实把「仅做辅助计算」的 AI 也写成了决策依据，反而让真正的实质性环节被稀释。
> **③ 实测**：6 个 AI 组件里**实质性 5 / 仅辅助 1**，但**只有 4 个需披露**（实质但无外部相关方的那 1 个同样不进清单）；
> 披露项缺证据时状态是 **EVIDENCE_MISSING**（缺 3 项），不是「已符合」；
> 同一决策链 J-03 两环节都有 AI 时，**2 个环节都要进清单**（只披露链尾就漏掉上游预测）；
> 订单份额 top2 集中度必须真算：基线 **0.5500** → AI 选品后 **0.5845**。

---

## ① 算法原理

核心是把「企业用了 AI 所以要披露」这句直觉，换成三条**可复算**的判据，让 AI 供应链披露
从年度 ESG 撰写时的主观取舍，变成上线前就能拦住的三道门。母婴跨境电商的场景尤其极端：
一个补货 / 定价 / 选品决策链上可能挂三四个 AI 组件，报告撰写者往往只认得最后执行的那个。

### 判据一：实质性 —— 「有 AI 参与」不等于「需披露」

一个 AI 组件要进披露清单，必须**同时**满足两条：① 它的输出真的被决策点消费
（`output_used_at_decision`，即移除它会改变决策），且参与度不是纯辅助计算；
② 它的影响落到**外部相关方**（供应商或消费者）身上。两条缺一条都不披露。

③ 实测：6 个组件里实质性 **5** 个、仅辅助 **1** 个，而实际需披露**只有 4** 个。
被排除的两种形态恰好是两类典型误写：发票 OCR 归档（`AUXILIARY`，输出只进档案、
从不进付款决策）——**同样「用了 AI」，结论却是「不披露」**；仓库月台占用率预测
（实质性成立，但只用于内部排班、无外部影响）——**实质性不等于必披露**。
这就是本卡最硬的一条：把「有 AI」直接映射成「要披露」，会把报告写成一份越写越空的形式文件。

### 判据二：证据状态 —— 披露项缺证据时不许写「已符合」

披露结论不是「填没填栏目」，而是「每一栏有没有**可核验的证据**」。证据状态只分三档：
`PROVIDED`（有实质内容）、`EVIDENCE_MISSING`（栏目在但内容为空串）、`NOT_IDENTIFIABLE`
（明确未知或整键缺失）。只要五要素里有任一项不是 `PROVIDED`，整条结论就是
`EVIDENCE_MISSING`，**绝不允许降级成 `COMPLIANT` / 「已符合」**。

③ 实测：同一个动态定价组件，填了模型用途与数据来源、但人工复核为空串、公平性指标为 `None`、
供应商影响整键缺失 → 状态 `EVIDENCE_MISSING`、缺 **3** 项（`fairness_metrics` /
`human_oversight` / `supplier_impact`）；把五项补全后才转 `COMPLIANT`。
**缺证据要留白，不能自我声明合规**——这正是 ESG 报告被事后审计打回最常见的一处。

### 判据三：决策链逐环节 —— 不许只披露最后一环

披露范围按**决策链逐环节**展开，而不是只取链尾的执行环节。③ 实测的 J-03（需求变化到
库存、投放与现金再平衡）里，`AI-Demand-Forecast`（上游预测）与 `AI-Auto-Replenishment`
（下游执行）都是实质性 AI，披露范围输出 **2** 个环节；若按「只报执行者」的直觉做法，
清单里只剩 `AI-Auto-Replenishment` 一个，上游那个真正决定订多少的组件就隐身了。

### 边界与实测口径

五要素清单（模型用途 / 数据来源 / 人工复核 / 公平性指标 / 供应商影响）是**本卡的检查框架**，
不是对某一条法规条文的逐字复述；**门槛与罚额随政策版本变化，以当年公布为准，本卡不内置罚额**。
公平性证据在 ③ 里用确定性夹具真算：`np.random.default_rng(42)` 下把两组订单份额各归一化后
排序取前二，基线 top2 **0.5500**、AI 选品影响后 **0.5845**（集中度上升 = 小供应商可及性收窄的
可披露信号）——**这里量的是集中度这个证据，不是「AI 排斥小供应商」这个结论**，后者需要真实
供应商级订单数据才能判定。⚠️ 本卡代码是判定器骨架，不构成合规认证；上线须由合规 / 治理模块
维护条款映射与证据来源并版本化。

---

## ② 母婴出海应用案例

### 场景 A：自动化补货 + 动态定价的季度 ESG / AI 治理披露

**业务问题**：母婴跨境卖家在欧美市场上架，被渠道或投资方要求说明自动化补货与动态定价里
AI 的作用。最常见的两种写法都错：一是把所有用到 AI 的环节一股脑写进去（把内部排班预测、
发票 OCR 也写成供应链决策依据，实质性环节被稀释）；二是因为「拿不出公平性数据」就把该栏
留空却仍在结论里写「已符合」。

**数据要求**：每个 AI 组件给出参与度（`DECIDES` / `INFORMS` / `AUXILIARY`）、输出是否被决策点
消费、影响的外部相关方（供应商 / 消费者 / 无），以及五要素各自的证据。

**做法**：用 ③ 的 `scan()` 先定披露范围，再用 `assess_disclosure()` 逐项核证据。
实测 6 个组件 → 实质性 5、仅辅助 1、需披露 4；动态定价组件在证据不全时被判
`EVIDENCE_MISSING`（缺 3 项），补全后才 `COMPLIANT`。

**预期产出（量化）**：一份**有范围、逐项可核验**的披露清单；把「越写越空」和
「未补证先声明合规」两类风险前移到撰写阶段拦截。
**业务价值**：披露被打回重写一次 = 合规 + 运营约 **5 人日**返工；渠道 / 尽调对 AI 治理
问询的一次不合格答复，处置成本常在 **¥10~100 万**量级（下架 / 补充尽调 / 法务应对），
该项**不可估但不为零**。

### 场景 B：AI 选品推荐是否排斥小供应商 —— 同一决策链两环节都要披露

**业务问题**：AI 选品推荐把曝光更多地给到大供应商的成熟 SKU，小供应商的可及性被结构性
压缩；而这条链的上游还有一个需求预测组件在决定「备多少、给谁备」。若披露只写下游的
「推荐算法」，等于把真正决定采购分配的预测环节藏起来。

**数据要求**：决策链逐环节的 AI 清单（每环节的参与度 / 是否进决策点 / 影响对象），
以及各供应商的订单份额。

**做法**：`build_disclosure_scope()` 逐链逐环节展开 —— J-03 输出 **2** 个环节
（预测 + 补货），而非只报链尾；公平性证据用确定性夹具算 top2 集中度
**0.5500 → 0.5845**（集中度上升是可披露信号）。

**预期产出（量化）**：披露清单里**每个实质性环节各占一条**，不会因「只写执行者」漏掉上游；
小供应商可及性有一个可复算的代理指标，而不是一句定性描述。
**业务价值**：在渠道治理 / 供应商准入尽调里，一份「逐环节、带证据」的披露，直接决定
能否进大客户或平台的合规白名单；这类资格损失比报告返工贵一个量级。

---

## ③ 代码模板

```python
'''AI 供应链决策披露判定器（CSRD / ESG 口径，母婴跨境电商）。

三条最容易把「有 AI」当成「要披露」、把「写了」当成「已符合」的规则：
  1) 「有 AI 参与」不等于「需披露」：只有实质性影响决策的 AI 才进披露清单，
     仅做辅助计算（输出不进决策点）的 AI 一律不披露。
  2) 披露项缺证据时不许写「已符合」：判 EVIDENCE_MISSING / NOT_IDENTIFIABLE，而不是 PASS。
  3) 同一决策链多环节都有 AI 时不许只披露最后一环：逐环节都要进清单。
'''
import numpy as np

SUBSTANTIVE = 'SUBSTANTIVE'
AUXILIARY = 'AUXILIARY'

REQUIRED_ITEMS = (
    'model_purpose',
    'data_sources',
    'human_oversight',
    'fairness_metrics',
    'supplier_impact',
)


def classify_materiality(ai):
    '''实质性 = 输出真的被决策点消费，且参与度不是纯辅助计算。'''
    if ai['participation'] == 'AUXILIARY':
        return AUXILIARY
    if not ai['output_used_at_decision']:
        return AUXILIARY
    return SUBSTANTIVE


def needs_disclosure(ai):
    '''需披露 = 实质性影响决策 且 对外部相关方（供应商 / 消费者）有影响。'''
    if classify_materiality(ai) != SUBSTANTIVE:
        return False
    return ai['stakeholder'] in ('SUPPLIER', 'CONSUMER')


def assess_item(evidence, key):
    '''单个披露项的证据状态：没写不许当成已符合。'''
    value = evidence.get(key)
    if isinstance(value, str) and not value.strip():
        return 'EVIDENCE_MISSING'
    if value is None:
        return 'NOT_IDENTIFIABLE'
    return 'PROVIDED'


def assess_disclosure(ai, evidence):
    items = {k: assess_item(evidence, k) for k in REQUIRED_ITEMS}
    missing = sorted(k for k, v in items.items() if v != 'PROVIDED')
    status = 'EVIDENCE_MISSING' if missing else 'COMPLIANT'
    return {'ai_id': ai['id'], 'items': items, 'missing': missing, 'status': status}


def build_disclosure_scope(chains):
    '''披露范围逐链逐环节展开；只取链尾执行环节是错的。'''
    scope = []
    for chain in chains:
        for stage in chain['stages']:
            if needs_disclosure(stage):
                scope.append({'chain': chain['id'], 'stage': stage['id']})
    return scope


def scan(components):
    material = [c for c in components if classify_materiality(c) == SUBSTANTIVE]
    auxiliary = [c for c in components if classify_materiality(c) == AUXILIARY]
    required = [c for c in components if needs_disclosure(c)]
    return {'total': len(components), 'material': material,
            'auxiliary': auxiliary, 'required': required}


def run_demo():
    rng = np.random.default_rng(42)

    components = [
        {'id': 'AI-Demand-Forecast', 'participation': 'DECIDES',
         'output_used_at_decision': True, 'stakeholder': 'SUPPLIER'},
        {'id': 'AI-Auto-Replenishment', 'participation': 'DECIDES',
         'output_used_at_decision': True, 'stakeholder': 'SUPPLIER'},
        {'id': 'AI-Dynamic-Pricing', 'participation': 'DECIDES',
         'output_used_at_decision': True, 'stakeholder': 'CONSUMER'},
        {'id': 'AI-Product-Recommendation', 'participation': 'INFORMS',
         'output_used_at_decision': True, 'stakeholder': 'CONSUMER'},
        {'id': 'AI-Invoice-OCR-Archive', 'participation': 'AUXILIARY',
         'output_used_at_decision': False, 'stakeholder': 'SUPPLIER'},
        {'id': 'AI-Dock-Slot-Occupancy', 'participation': 'DECIDES',
         'output_used_at_decision': True, 'stakeholder': 'NONE'},
    ]
    res = scan(components)
    assert res['total'] == 6, res['total']

    # 陷阱一：同样「有 AI」，仅辅助计算的那一类不进披露清单 —— 两类结论必须不同
    ocr = next(c for c in components if c['id'] == 'AI-Invoice-OCR-Archive')
    assert classify_materiality(ocr) == AUXILIARY, ocr
    assert needs_disclosure(ocr) is False, ocr
    repl = next(c for c in components if c['id'] == 'AI-Auto-Replenishment')
    assert classify_materiality(repl) == SUBSTANTIVE, repl
    assert needs_disclosure(repl) is True, repl
    # 实质性有了，但没有外部相关方：也不进清单（有 AI + 影响决策 不等于 必披露）
    dock = next(c for c in components if c['id'] == 'AI-Dock-Slot-Occupancy')
    assert classify_materiality(dock) == SUBSTANTIVE and needs_disclosure(dock) is False, dock
    assert len(res['material']) == 5 and len(res['auxiliary']) == 1, res
    assert [c['id'] for c in res['required']] == [
        'AI-Demand-Forecast', 'AI-Auto-Replenishment',
        'AI-Dynamic-Pricing', 'AI-Product-Recommendation'], res['required']

    # 陷阱二：披露项缺证据不许写「已符合」
    pricing = next(c for c in components if c['id'] == 'AI-Dynamic-Pricing')
    incomplete = {
        'model_purpose': '按竞争价格与库存水位调整挂牌价',
        'data_sources': '近 90 天自营销量与竞品挂牌价',
        'human_oversight': '',       # 写了栏目但没证据
        'fairness_metrics': None,    # 明确未知
        # supplier_impact 整键缺失
    }
    st = assess_disclosure(pricing, incomplete)
    assert st['status'] == 'EVIDENCE_MISSING', st
    assert st['status'] != 'COMPLIANT', st
    assert st['missing'] == ['fairness_metrics', 'human_oversight', 'supplier_impact'], st
    assert st['items']['human_oversight'] == 'EVIDENCE_MISSING', st
    assert st['items']['fairness_metrics'] == 'NOT_IDENTIFIABLE', st
    assert st['items']['model_purpose'] == 'PROVIDED', st

    complete = {
        'model_purpose': '按竞争价格与库存水位调整挂牌价',
        'data_sources': '近 90 天自营销量与竞品挂牌价',
        'human_oversight': '越界 +-15% 强制人工复核',
        'fairness_metrics': '供应商订单份额 top2 集中度按季披露',
        'supplier_impact': 'AI 选品对小供应商可及性按季复核',
    }
    st_ok = assess_disclosure(pricing, complete)
    assert st_ok['status'] == 'COMPLIANT' and st_ok['missing'] == [], st_ok

    # 陷阱三：同一决策链两环节都有 AI，逐环节都要进清单（不能只披露最后一环）
    chains = [{
        'id': 'J-03',
        'stages': [
            {'id': 'AI-Demand-Forecast', 'participation': 'DECIDES',
             'output_used_at_decision': True, 'stakeholder': 'SUPPLIER'},
            {'id': 'AI-Auto-Replenishment', 'participation': 'DECIDES',
             'output_used_at_decision': True, 'stakeholder': 'SUPPLIER'},
        ],
    }]
    scope = build_disclosure_scope(chains)
    stage_ids = sorted(s['stage'] for s in scope)
    assert stage_ids == ['AI-Auto-Replenishment', 'AI-Demand-Forecast'], scope
    assert len(scope) == 2, scope
    tail_only = [chains[0]['stages'][-1]['id']]
    assert set(stage_ids) != set(tail_only), (stage_ids, tail_only)

    # 供应商公平性证据（确定性）：订单份额集中度必须真算，不能凭印象
    base = np.array([0.30, 0.25, 0.18, 0.14, 0.08, 0.05])
    signed = np.array([1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    noise = np.abs(rng.normal(0.0, 0.01, base.size)) * signed
    ai_share = (base + noise) / (base + noise).sum()
    top2_base = float(np.sort(base)[::-1][:2].sum())
    top2_ai = float(np.sort(ai_share)[::-1][:2].sum())
    assert abs(top2_base - 0.55) < 1e-9, top2_base
    assert abs(top2_ai - 0.5845) < 1e-3, top2_ai
    assert top2_ai > top2_base, (top2_ai, top2_base)

    print('AI 组件 %d / 实质性 %d / 仅辅助 %d / 需披露 %d'
          % (res['total'], len(res['material']), len(res['auxiliary']), len(res['required'])))
    print('披露结论：缺证据 %s（缺 %d 项）/ 齐全 %s'
          % (st['status'], len(st['missing']), st_ok['status']))
    print('决策链 J-03 需披露环节 %d 个：%s' % (len(scope), ' + '.join(stage_ids)))
    print('供应商订单份额 top2：基线 %.4f → AI 选品后 %.4f' % (top2_base, top2_ai))
    print('[✓] Skill-Responsible-AI-Supply-Chain-Disclosure 测试通过')


if __name__ == '__main__':
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-AI-Ethics-Fairness-Audit]]（沿用它的公平性审计口径：供应商可及性收窄即一组受保护群体的待遇差异，本卡把该结论写成可披露条目而不是内部备忘）
- **可组合**：[[Skill-EU-AI-Act-Compliance-Framework]]（同一批「判定不可跨市场复用」的合规口径：报告口径与阈值随法域与年份变化，本卡只出证据状态，不出合规结论）
- **延伸**：[[Skill-Decision-Audit-Trail-Ontology]]（同属 cvs / C-040 治理资产：披露需要可追溯的决策与版本记录，审计轨迹正是它的事实来源）
- **可组合**：[[Skill-AI-Carbon-Footprint-Optimizer]]（同属 CVS 能力供给件的供应链 ESG 侧：一个算环境足迹、一个管 AI 决策透明度，共用同一份供应链数据底稿）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（披露返工，可复算人力）：一次 ESG / AI 治理披露因证据缺失被打回重写 ≈ 合规 + 运营 **5 人日**，按综合人力 **¥1,500/人日** 计 → `5 * 1500 = ¥7,500/次`；按每年 4 个报告周期、每周期至少被打回 1 次估 → `4 * 7500 = ¥3 万/年`。
  - 口径二（资格与准入，大额但不可估）：渠道 / 大客户 / 尽调对 AI 治理问询答复不合格，处置成本常在 **¥10~100 万**量级（补充尽调 / 暂停上新 / 法务应对）——该项**不可估但不为零**，本卡不把它计入上面的年化数字。
  - 口径三（撰写效率）：把「先定范围、再逐项核证据」固化成判定器，撰写初稿从「翻遍系统找哪些环节用了 AI」变成读一份清单；按每周期省 **2 人日** 估 → `4 * 2 * 1500 = ¥1.2 万/年`，需接入真实工时才能定量，**当前未验证**。
  - **年化综合 ROI（口径一 + 口径三，可复算部分）：≈ ¥4.2 万**；口径二为**未验证项**（缺真实法务 / 下架成本），不计入数字，避免把「口径」变成「结论」。
- **实施难度**：⭐⭐☆☆☆（判定逻辑是纯函数；难在**五要素清单与证据来源由谁维护、多久随条款版本复核一次**）
- **优先级**：⭐⭐⭐☆☆（AI 供应链披露正从「自愿 ESG」变成渠道 / 尽调的准入项；本卡不解决内容真实性，只保证「范围不扩大、证据不美化」这两件事先不出错）
- **评估依据**：③ 的真实 stdout（6 组件 → 实质性 5 / 仅辅助 1 / 需披露 4；缺证据判 `EVIDENCE_MISSING` 缺 3 项、齐全转 `COMPLIANT`；J-03 逐环节 2 个；订单份额 top2 0.5500 → 0.5845）+ CSRD 等公开披露框架口径；ROI 口径一 / 三为可复算人力估算，口径二为已标注的未验证项。
