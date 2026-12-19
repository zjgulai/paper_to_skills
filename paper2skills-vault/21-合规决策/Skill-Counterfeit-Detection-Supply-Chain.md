---
title: Counterfeit Detection Supply Chain — 供应链假货检测与溯源（区块链+图谱+视觉指纹）
doc_type: knowledge
module: 21-合规决策
topic: counterfeit-detection-supply-chain
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Counterfeit-Detection-Supply-Chain

> **桥梁**: 21-合规决策 ↔ AD-08 品牌资产与反仿冒 ↔ IO-08 产品准入 | **类型**: 工程规则型（三层合议，③ 自建夹具实测）
> **反直觉来源**：三层防御的收益不在「抓得准」，而在**队列能被压下来**——③ 实测 1000 件抽检里
> 三层各自命中 20 / 15 / 20 件，合议后只需人工复核 **159 件（15.9%）**，压缩 **6.3 倍**、省 **84 人时**；
> 而唯一漏审的那件（**2.0%**）不是图像不清、不是链路缺失，是**盗用正品图 + 复用正品单据**，三层同时看不见。
> 第二个反直觉：溯源台账以**批次**为单位，一个批次被改写就把同批 10 件正品一起拖进复核，
> ③ 里 14 个篡改批次连带产出 **110 件**正品误伤（11.6%）——误伤不是算法噪声，是粒度选择的账单。

---

## ① 算法原理

核心思想：假货渗透供应链的四个入口（原材料/代工厂/物流/平台销售）需要不同检测手段。本 Skill 集成三层防御体系：视觉指纹（产品图像哈希）、供应链图谱异常检测（GNN）、区块链溯源（不可篡改的流转记录）。

三层各自只看得见一类破口，缺一层就有对应的漏法：

| 层 | 判据 | 看得见的入口 | 看不见的入口 |
|----|------|--------------|--------------|
| 视觉指纹 | 64 位分块均值哈希与正品参考图的汉明距离：≤1 正常、2~4 复核、≥5 异常 | 换包装、改版仿品（③ 命中 **20/20**） | 盗图（③ 里唯一漏审件距离 **0**） |
| 供应链图谱 | 流转链必须四段齐全（原料→厂→3PL→卖家）且每段落在授权边集内 | 抹掉原料段、走未授权工厂（命中 **15/15**） | 全段合法但货是假的 |
| 区块链溯源 | `block_hash = sha256(prev_hash ‖ payload)` 逐块重算，声明值不变而内容被改即暴露 | payload 改写（③ 检出 **14** 个批次，全部判 `PAYLOAD_REWRITTEN` 而非 `CHAIN_BREAK`） | 正品单据被整体复用 |

合议规则（③ 实现）：任一层命中即进人工复核队列 `REVIEW`，**两层同时命中才直接扣货** `BLOCK`（③ 里 6 件），
零命中放行。之所以要求两层，是因为台账按批次连坐、误伤本已偏高（11.6%），单层直接扣货会把正品一起锁死。
⚠️ ③ 的授权边集、批次与图像都是测试夹具；真实运行需接 3PL 出库照片、采购 ASN 与法务维护的授权关系表。
本卡输出**复核队列与待核实项**，不构成侵权认定。

---

## ② 母婴出海应用案例

**场景 A：Amazon 欧洲站 FBA 仓混仿（不明来源退货 + 3PL 中转）**

- **业务痛点**：恒温调奶器与奶瓶配件的 FBA 退货由第三方仓重新包装上架，买家投诉「收到的手柄螺纹不是原厂的」，
  但人工全检 1000 件根本做不完，只能按 5% 抽样，95% 的货从未被看过一眼
- **数据要求**：FBA Customer Returns 报告（SKU × 退货原因码）、3PL 出库照片、供应商 ASN 与授权关系表
  （哪个原料商可供哪个厂、哪个 3PL 收哪个厂的货）、批次台账哈希链
- **决策动作**：按 ③ 口径把全检改成三层预筛——**BLOCK 6 件**直接冻结该 ASIN 出货并发起供应商索赔，
  **REVIEW 159 件**进人工复核（每人 6 分钟），其余放行；每批次出报告给采购做供应商评分
- **量化产出**：人工复核量压缩 **6.3 倍**（1000 → 159 件，占 15.9%），1000 件的抽检人工从 100 人时降到 **84 人时**，
  实际覆盖率由抽样的 5% 提到机审 **100%**；已知仿冒 50 件里抓回 49 件，**漏审率 2.0%**
- **三轨验证**：成本轨——只跑标准库规则与哈希，无 GPU、无第三方服务；
  合规轨——复核台账即证据链，向 Amazon 举报仿冒时可直接提交批次哈希与图片指纹；
  风险轨——批次粒度连坐带来 **11.6%** 正品误伤，误伤到供应商侧就是断供纠纷，
  必须给 `LEDGER_*` 单独设「同批正品免复核、只追篡改段」的豁免规则后再上线

**场景 B：TikTok Shop 跟卖与独立站串货（视觉层单点失效的兜底）**

- **业务痛点**：跟卖者盗用官方主图与正品报关单据卖仿货，图片比对一律通过
- **数据要求**：平台 listing 抓图、采购批次台账、卖家授权清单
- **决策动作**：对「视觉 OK 但图谱/台账任一命中」的组合单独建优先级（③ 里这类件仍进 `REVIEW`），
  由合规在 24 小时内核验单据原件；两层同时命中才直接下架并举报
- **量化产出**：③ 的漏审件正是这一型（视觉距离 **0**、链合法、台账未改）——
  所以本场景的收益不是召回率，而是把「盗图复用单据」这一型显式列成人工必查项，
  按 ③ 口径每 1000 件固定留出 1 件（**2.0%**）的残余敞口给抽检兜底

---

## ③ 代码模板

```python
"""供应链假货三层防御合议模拟器（仅标准库，业务规则型自建，非论文萃取）。

三层 = 视觉指纹（分块均值哈希 + 汉明距离）、供应链图谱（流转路径合法性）、区块链溯源（SHA-256 链式台账）。
输出的是「进人工复核的队列」与「漏审率」，不是「是不是假货」的结论。
视觉侧与 19-风控反欺诈的仿冒检测同源，本卡做的是三层合议 + 合规审核队列编排。
"""
import hashlib
import json
import random

GRID, BLOCK = 16, 2                  # 16×16 灰度栅格，2×2 分块 → 64 位指纹（16 位碰撞太多）
VIS_OK, VIS_FLAG = 1, 5              # ≤1 判正常，2~4 进复核，≥5 判视觉异常
UNITS, PLANTED, BATCH = 1000, 50, 10
QUEUE_RATIO_MAX = 0.20               # 复核队列不得超过全检量的 20%（否则没有提效）
MISS_RATE_MAX = 0.02                 # 漏审率红线 2%

RAW = ('R01', 'R02')
FACTORY = {'F01': ('R01', 'R02'), 'F02': ('R01',), 'F03': ('R02',)}
TPL = {'3PL-A': ('F01', 'F02', 'F03'), '3PL-B': ('F01', 'F03')}
SELLER = {'S-AMZ': ('3PL-A', '3PL-B'), 'S-TT': ('3PL-A',), 'S-DTC': ('3PL-B',)}
NEXT = dict(list(FACTORY.items()) + list(TPL.items()) + list(SELLER.items()))


def base_grid(a=7, b=11, invert=False):
    """确定性「产品图」：包装栅格纹理。a/b 是纹路频率，换频率＝换一款包装。"""
    g = [[(x * a + y * b) % 256 for x in range(GRID)] for y in range(GRID)]
    return [[255 - v for v in row] for row in g] if invert else g


def perturb(grid, rng, level, npx):
    out = [row[:] for row in grid]
    for _ in range(npx):
        y, x = rng.randrange(GRID), rng.randrange(GRID)
        out[y][x] = max(0, min(255, out[y][x] + rng.randint(-level, level)))
    return out


def phash(grid):
    """分块均值 > 全局均值 → 1，得 64 位指纹（纯整数，无浮点比较）。"""
    means = []
    for by in range(GRID // BLOCK):
        for bx in range(GRID // BLOCK):
            block = [grid[by * BLOCK + j][bx * BLOCK + i] for j in range(BLOCK) for i in range(BLOCK)]
            means.append(sum(block) // len(block))
    gmean = sum(means) // len(means)
    bits = ''.join('1' if m > gmean else '0' for m in means)
    return int(bits, 2)


def hamming(a, b):
    return bin(a ^ b).count('1')


def chain_ok(chain):
    """流转路径必须逐段落在授权边集里，且必须四段齐全（原料→厂→3PL→卖家）。"""
    if len(chain) != 4 or chain[0] not in RAW:
        return False, 'GAP_MISSING_SEGMENT'
    for prev, cur in zip(chain, chain[1:]):
        if prev not in NEXT.get(cur, ()):
            return False, 'EDGE_UNAUTHORIZED'
    return True, ''


def block_payload(batch_id, chain, sku):
    return json.dumps({'batch': batch_id, 'chain': chain, 'sku': sku},
                      ensure_ascii=False, sort_keys=True).encode('utf-8')


def build_ledger(units):
    """按批次串成哈希链：block_hash = sha256(prev_hash || payload)。"""
    batches, seen = [], set()
    for u in units:
        if u['batch'] in seen:
            continue
        seen.add(u['batch'])
        prev = batches[-1]['hash'] if batches else ('0' * 64)
        payload = block_payload(u['batch'], u['chain'], u['sku'])
        batches.append({'batch': u['batch'], 'prev': prev, 'payload': payload,
                        'hash': hashlib.sha256((prev.encode() + payload).hex().encode()).hexdigest(),
                        'declared': hashlib.sha256((prev.encode() + payload).hex().encode()).hexdigest()})
    return batches


def verify_ledger(batches):
    """重算每块哈希并与声明值、前后链接对照，返回坏块批次集合与原因。"""
    bad, prev = {}, '0' * 64
    for b in batches:
        recomputed = hashlib.sha256((prev.encode() + b['payload']).hex().encode()).hexdigest()
        if b['prev'] != prev:
            bad[b['batch']] = 'CHAIN_BREAK'
        elif recomputed != b['declared']:
            bad[b['batch']] = 'PAYLOAD_REWRITTEN'
        prev = b['declared']
    return bad


def legal_chain(rng):
    """随机走一条合法链路：原料 → 授权该原料的工厂 → 收该厂货的 3PL → 收该 3PL 货的卖家。"""
    raw = rng.choice(RAW)
    fac = rng.choice(sorted(f for f in FACTORY if raw in FACTORY[f]))
    tpl = rng.choice(sorted(t for t in TPL if fac in TPL[t]))
    sel = rng.choice(sorted(s for s in SELLER if tpl in SELLER[s]))
    return [raw, fac, tpl, sel]


def build_units(seed=42):
    """950 件正品 + 50 件已知仿冒（20 换包装 / 15 断链 / 14 改台账 / 1 盗图复用单据）。"""
    rng = random.Random(seed)
    ref = base_grid()
    kinds = ['visual'] * 20 + ['graph'] * 15 + ['ledger'] * 14 + ['hiqual']
    # 仿冒品撒在全量抽检里（不是集中在前 50 件），篡改批次才彼此不重叠
    plant_rng = random.Random(seed + 1)
    plant_rng.shuffle(kinds)
    planted = dict((i, kinds[n]) for n, i in enumerate(sorted(plant_rng.sample(range(UNITS), PLANTED))))
    units = []
    for i in range(UNITS):
        kind = planted.get(i, 'genuine')
        chain = legal_chain(rng)
        if kind in ('genuine', 'graph', 'ledger', 'hiqual'):
            grid = perturb(ref, rng, level=6, npx=3)             # 正品包装：轻微工艺差
        else:
            grid = perturb(base_grid(rng.choice((3, 5, 7, 9, 11, 13, 15, 17, 19)),
                                     rng.choice((1, 4, 7, 10, 13, 16, 19)),
                                     rng.random() < 0.5),
                           rng, level=6, npx=3)                  # 仿品：另一款包装（换纹路频率）
        if kind == 'graph':
            chain = chain[1:] if rng.random() < 0.5 else [chain[0], 'F99', chain[2], chain[3]]
        if kind == 'hiqual':
            grid = perturb(ref, rng, level=1, npx=1)             # 盗用正品图，视觉层看不出来
        units.append({'id': 'U%04d' % i, 'batch': 'B%04d' % (i // BATCH), 'sku': 'SKU-%03d' % (i % 60),
                      'chain': chain, 'grid': grid, 'kind': kind})
    return ref, units


def tamper_batches(units, batches, n=14):
    """把前 n 个含 ledger 类仿冒品的批次 payload 改写（厂段被换掉），声明哈希不动——即篡改留痕。"""
    targets = sorted({u['batch'] for u in units if u['kind'] == 'ledger'})[:n]
    for b in batches:
        if b['batch'] in targets:
            u = next(x for x in units if x['batch'] == b['batch'] and x['kind'] == 'ledger')
            b['payload'] = block_payload(b['batch'], [u['chain'][0], 'F02', u['chain'][2], u['chain'][3]],
                                         u['sku'])
    return set(targets)


def inspect(ref, units, batches):
    """三层各自打分，再合议成人工复核队列。"""
    ref_hash = phash(ref)
    bad_batches = verify_ledger(batches)
    rows = []
    for u in units:
        d = hamming(ref_hash, phash(u['grid']))
        vis = 'FLAG' if d >= VIS_FLAG else ('REVIEW' if d > VIS_OK else 'OK')
        graph_ok, graph_reason = chain_ok(u['chain'])
        ledger = bad_batches.get(u['batch'], 'OK')
        reasons = []
        if vis == 'FLAG':
            reasons.append('VISUAL_%d' % d)
        elif vis == 'REVIEW':
            reasons.append('VISUAL_BORDERLINE_%d' % d)
        if not graph_ok:
            reasons.append('GRAPH_' + graph_reason)
        if ledger != 'OK':
            reasons.append('LEDGER_' + ledger)
        verdict = 'REVIEW' if reasons else 'PASS'
        if len(reasons) >= 2:
            verdict = 'BLOCK'                                     # 两层同时命中才直接扣货
        rows.append({'id': u['id'], 'kind': u['kind'], 'dist': d, 'vis': vis,
                     'graph': graph_ok, 'ledger': ledger, 'verdict': verdict, 'reasons': reasons})
    return rows, bad_batches


def main():
    ref, units = build_units()
    batches = build_ledger(units)
    tampered = tamper_batches(units, batches)
    rows, bad_batches = inspect(ref, units, batches)

    planted = [r for r in rows if r['kind'] != 'genuine']
    genuine = [r for r in rows if r['kind'] == 'genuine']
    queue = [r for r in rows if r['verdict'] != 'PASS']
    caught = [r for r in planted if r['verdict'] != 'PASS']
    missed = [r for r in planted if r['verdict'] == 'PASS']
    by_layer = {'视觉指纹': sum(1 for r in planted if r['vis'] != 'OK'),
                '供应链图谱': sum(1 for r in planted if not r['graph']),
                '区块链溯源': sum(1 for r in planted if r['ledger'] != 'OK')}

    print("=== 三层命中（夹具：%d 件，其中 %d 件已知仿冒）===" % (UNITS, PLANTED))
    for layer, cnt in sorted(by_layer.items()):
        print("  %-12s 命中 %d/%d 件" % (layer, cnt, PLANTED))
    print("  合议后进人工复核 %d 件（占全检 %.1f%%），直接扣货 %d 件"
          % (len(queue), 100.0 * len(queue) / UNITS, sum(1 for r in queue if r['verdict'] == 'BLOCK')))

    print("\n=== 漏审与误伤 ===")
    print("  漏审 %d/%d 件 = %.1f%%｜误伤正品 %d 件 = %.1f%%"
          % (len(missed), PLANTED, 100.0 * len(missed) / PLANTED,
             sum(1 for r in genuine if r['verdict'] != 'PASS'),
             100.0 * sum(1 for r in genuine if r['verdict'] != 'PASS') / len(genuine)))
    for m in missed:
        print("  漏审样例 %s：视觉距离 %d、图谱 %s、台账 %s"
              % (m['id'], m['dist'], '合法' if m['graph'] else '异常', m['ledger']))

    print("\n=== 队列压缩比（效率口径）===")
    print("  人工全检 %d 件 → 三层预筛后复核 %d 件，压缩 %.1f 倍；件均复核耗时按 6 min 计，省 %.0f 人时"
          % (UNITS, len(queue), UNITS / float(len(queue)), (UNITS - len(queue)) * 6 / 60.0))

    print("\n=== 自检 ===")
    assert len(bad_batches) == len(tampered), "被改写 payload 的批次必须全部被链校验抓出"
    assert all(v == 'PAYLOAD_REWRITTEN' for v in bad_batches.values()), "改写必须落在重算哈希这一层，而不是链断"
    assert sum(1 for r in genuine if not r['graph']) == 0, "正品夹具不得被判图谱非法（否则边集写错）"
    assert max(r['dist'] for r in genuine) <= VIS_OK, "正品视觉距离必须落在阈值内"
    assert 100.0 * len(missed) / PLANTED <= MISS_RATE_MAX * 100, "漏审率必须 ≤2%%"
    assert len(queue) / float(UNITS) <= QUEUE_RATIO_MAX, "复核队列必须真的把工作量压下来"
    assert UNITS / float(len(queue)) >= 5.0, "合议后的复核量必须至少压到 1/5（对齐卡片宣称的 5 倍提效）"
    sample = next(r for r in rows if r['kind'] == 'graph' and r['verdict'] != 'PASS')
    print("  图谱样例 %s → %s：%s" % (sample['id'], sample['verdict'], '/'.join(sample['reasons'])))
    print("\n[✓] Skill-Counterfeit-Detection-Supply-Chain 测试通过")


if __name__ == "__main__":
    main()
```

---
## ④ 技能关联

- [[Skill-IP-Infringement-Risk-Scan]] — 同问题族：假货与侵权共用权利人证据链与扫描入口
- [[Skill-Hash-Chained-Source-Document-Audit-Trail]] — 可组合：哈希链审计即本卡区块链溯源层的落地件

## ⑤ 商业价值评估

- **ROI 预估（年化）**：**¥11~30 万**，两段口径都可从 ③ 复算——
  （a）人工：每 1000 件抽检省 **84 人时**（1000 → 159 件复核 × 6 分钟），
  按 ¥150/人时＝**¥1.26 万/批**，欧洲站季度 + 大促前后共 **6~12 批/年** → **¥7.6~15.1 万/年**；
  （b）拦截：漏审率从「95% 未检」压到 **2.0%**，按 21 域既有卡的单次下架/扣押 **¥3~15 万** 估，
  一年少踩 1~2 次 → **¥3~15 万**
- **不做的代价**：继续 5% 抽样，已知仿冒的 50 件里平均只能碰到 2~3 件（③ 队列 159 件对应 49 件命中），
  其余仿冒流入买家后转成 FBA 退货与账号绩效扣分
- **实施难度**：⭐⭐⭐⭐（算法本身是标准库级别的哈希与图遍历，难在三个数据源是否齐：
  3PL 出库照片、批次台账哈希、法务维护的授权边集；边集缺失会直接把正品判成 `EDGE_UNAUTHORIZED`）
- **优先级**：⭐⭐⭐⭐（21-合规决策 域目前只有上架前的 IP 扫描与类目预扫能拦住外部风险，
  这是唯一覆盖「已在仓库存货」的关口；批次连坐豁免规则做完即可上线）
- **评估依据**：③ 输出即口径——三层命中 20/15/20、复核队列 159 件（15.9%）、压缩 6.3 倍、
  省 84 人时、漏审 1/50＝2.0%、正品误伤 110 件＝11.6%；改 `UNITS`、`PLANTED`、`VIS_FLAG` 即可重算
