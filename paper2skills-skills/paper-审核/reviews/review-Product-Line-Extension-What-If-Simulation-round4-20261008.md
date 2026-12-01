# 第四轮独立审核 · Skill-Product-Line-Extension-What-If-Simulation（arXiv:2511.11646）

审核者：round-4 独立对抗审核（只读，未修改任何被审文件）
日期：2026-10-08
纪律：本文每一条事实陈述都来自我实际执行过的命令，原文输出已粘贴。未执行成功的一律写「未能验证」。

---

## STEP 0 · 固定工件（最重要的一节）

### 0.1 开工时的 pin —— **两个都符合预期**

```
$ cd /Users/pray/project/paper_to_skills
$ md5 -q archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md \
         paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json
4b7a4514b4661ee096ef2fb90af57720
bb6077691831b9211998ca1044f03b42
```

与 brief 给出的期望哈希逐字一致。目录状态（`ls -la`）：`claim-ledger.json` 13125 B / 17:49、`verification_report.md` 10070 B / 17:49、`seed_robustness.md` 1493 B / 16:47、`extract.txt` 66736 B / 01:10。

### 0.2 用站点自己的抽取器跑 ③（不是肉眼读 markdown）

```
$ python3 - <<'EOF'   # card_structure.code3_block + 3 个 PYTHONHASHSEED
lines 608 asserts 29
0 0 5531 dc15ce76ec08266acb48e84e815c4567
1 0 5531 dc15ce76ec08266acb48e84e815c4567
7 0 5531 dc15ce76ec08266acb48e84e815c4567
EOF
```

- 608 行 / 29 条 assert ✅ 与期望一致。
- 三个 `PYTHONHASHSEED` 下 stdout **md5 完全相同**、rc=0 ✅ 可复现。
- ⚠ 与期望**不符的一处**：brief 写「stdout 6,0xx bytes」。实测 stdout = **5,531 字符 / 9,449 字节**（`wc -c /tmp/_r4.out` → 9449）。两个读数都不是 6,0xx。因为硬门禁（文件 md5）相符，我继续工作，但如实记下来：**brief 的字节预期是错的或过期的**。

### 0.3 审计进行中，被审工件被第三方改写 —— 于是本轮判定只能是「无法判定」

我在 Q1/Q2 期间用 `grep -n '处处可分'` 复核 ① 时发现第 44 行的文本与我二十几分钟前 `Read` 到的不是同一段，立即重新 pin：

```
$ md5 -q archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md
1ede73af0d7fb3e43f9d38fb76bbe42c                      # ← 不再是 4b7a4514…
$ stat -f 'mtime=%Sm size=%z' …/Skill-Product-Line-Extension-What-If-Simulation.md
mtime=2026-10-08T18:05:53 size=55883
$ md5 -q paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json
5b70ce05073f0d883e84b56aba14ac60                      # ← 不再是 bb607769…（mtime 18:06:29）
```

代码块也随之变了（用同一个抽取器复测）：

```
NEW  code lines/asserts: 616 29   md5: 77c3587d782fc019fdf9c5c44abab93e
PIN  code lines/asserts: 608 29   md5: 13d8c1d25bfea6b54389cf7a69023a00
code block identical to the one I ran: False
```

**结论先行：本轮判定 = 无法判定（读到的不是当前文件）。**
理由不是我读到了旧副本（我开工时 pin 成功、并跑通了那份），而是**被审对象在我审计期间被并发改写**：卡片与台账现在都不再是 brief 指定的那两份字节。任何「放行/阻断」都必须钉在一个哈希上，我现在钉不住它——它可能在报告落地后又被改。

为了不让这一轮白做，我做了两件事：
1. 下面每一节都标注结论**适用于哪个哈希**（`P = 4b7a4514 卡片 + bb607769 台账`；`C = 1ede73af 卡片 + 5b70ce05 台账`）。P 是我完整测过的那份；C 我在它出现后**重新抽取、重新跑、重新逐种子验证**（见各节 `C` 段）。
2. 明确列出「C 已经修掉的 P 缺陷」与「C 新引入的缺陷」。**C 引入的新缺陷里有 3 条是我实测为假的陈述**（B3/B4/B5/B6/B7），这些是下一轮真正要盯的东西。

> 顺带一句方法论：前两轮被作废是因为它们引用了盘面上不存在的串；这一轮暴露的是同一类病的**反向形态**——引用了盘面上真实存在、但在你说话期间被换掉的串。两者的解药相同：**结论必须钉在哈希上，且交付前要再 pin 一次**。我交付前最后一次 pin 是 `1ede73af` / `5b70ce05`（见 §8 末尾）。

---

## Q1 · 可溯源性（脚本分类，不是肉眼）

脚本把 ①②⑤ 里每个数字 token 与三个集合比对：stdout、③ 代码字面量、`extract.txt`（都做了千位分隔符归一）。

```
$ python3 …（对 P 版：①=20-59 行，②=61-99 行，⑤=731-747 行）
total number tokens in ①②⑤: 275
  ('stdout',) 134
  ('stdout', 'code-literal', 'paper') 79
  ('paper',) 20
  ('stdout', 'code-literal') 16
  ('code-literal', 'paper') 10
  ('code-literal',) 10
  ('UNEXPLAINED',) 6
```

6 个「token 层面未解释」的，逐个定性（都不是伪造数字）：

| 位置 | 值 | 定性 |
|---|---|---|
| ① ⑤ | `02` | 业务节点编号 **SP-02**，不是量 |
| ② | `177` | 法规号 **FDA 21 CFR 177**，不是量 |
| ① | `80` | 「母婴品牌线通常只有 20–80 个在售设计」，① 自己标了「落地障碍（未验证）」，属 BUSINESS_ASSUMPTION 类 |
| ② | `15` | 「两端差约 **15 倍**」——是推导值，但**没写操作数**。我用 stdout 的四个数逐一算：13947/907=**15.377**、14227/907=15.686、14547/1311=11.096、中值比=12.847。「约 15 倍」只在取「ρ=0 下界 ÷ ρ=1 下界」这一读法下成立 |
| ⑤(P) | `15,000` | 「V1 的 5520 + V5 的 9480 = 15,000」，加数是 ③ 打印值、求和是推导，**但配对配错了**，见缺陷 **B1** |

### 1.1 被撤回的六个值是否还在正文？—— 全为 0（对 P 和 C 都成立）

```
$ for v in 965 4072 6059 44172 192900 463; do grep -c "$v" $F ; done   # 整份文件
0 0 0 0 0 0
$ sed -n '20,59p;61,99p;731,747p' $F | grep -c <同上>                   # 只看 ①②⑤
0 0 0 0 0 0
$ grep -nE '(^|[^0-9,.])463([^0-9,.]|$)' $F || echo "none"
none
$ grep -n '463' $F || echo "none"
none
# 带分隔符写法同样为 0：
$ for v in "4,072" "6,059" "44,172" "192,900" "1,463"; do …; done
4,072 0 / 6,059 0 / 44,172 0 / 192,900 0 / 1,463 0
```

以上在 C 版（1ede73af）重跑同样全 0。**六个撤回值在这份卡片里已经彻底不存在，没有任何一处以「月度美元」形式残留。**

---

## Q2 · 伪出处：每个「③ 打印」点名的数字，逐个 grep stdout

```
$ python3 …（把正文里被明确归给 ③ 的每个数拿到 stdout 里找）
L735 毛贡献下界 16,075 (ρ=0)   16075  YES
L735 ρ=1 区间下界 3,681          3681   YES
L735 ρ=1 区间上界 4,231          4231   YES
L736 V1 首单 5520                5520   YES
L736 V5 首单 9480                9480   YES
L737 V5vsV3 差 8,890             8890   YES
L737 V5vsV2 差 1,389             1389   YES
L44 V1vsV3 差 5275               5275   YES
L44 3615 / 2227 / 7502           YES YES YES
L50 22,677 / 7,498 / 9,240 / 18,960 / 40,138 / 18,720 / 11,000 / 20,000   全部 YES
L28 206,561（论文值）            NO（正文已写「论文用…」，不归给 ③）
L28 20,682（论文值）             NO（同上）
L48 ±0.0069 / 20,000             YES
NOT FOUND in stdout: ['L28 206,561 (paper)', 'L28 20,682 (paper)']  ← 正确归源，不是伪出处
```

**千位分隔符这一处必须说清楚，否则会被误判成伪出处**：正文一律写带逗号的形式（`14,227`、`18,960`、`16,075`、`8,890`、`1,389`），stdout 一律是**裸数字 + 定宽空格**（`%7.0f` 格式化）：

```
   V1_袋装中价放量            毛贡献   14227 美元/月  ρ=0 区间 [  13947,   14547]  ρ=1 区间 [    907,    1311]
   单点前二 {V2_杯装高端送礼+V5_罐装小容高价} 首单合计 18960 美元 -> 超预算，不可行
```

归一后逐字符相等。**这是排版差异，不是数值差异，不构成缺陷。**

### 2.1 P 版里有一条**真·伪出处**（缺陷 B2），C 版已修

P 版 ① line 51：「…并把**「自助宽度」与「留出宽度」分开打印**」。

```
$ grep -c '自助宽度' /tmp/_r4.out   # P 版 stdout
0
$ grep -c '留出宽度' /tmp/_r4.out
0
```

P 版 ③ 从不打印这两个词——该句声称的可见输出不存在。C 版往 ③ 里补了打印（`_r4` 抽取器复测 C 版 stdout）：

```
    区间由两层构成，分开报：自助宽度 = 同一条候选 p95−p5；留出宽度贡献 = 2×该条自己的留出误差
    V1_袋装中价放量            自助宽度    522 美元/月  留出宽度贡献     78 美元/月  合计    600 美元/月
    V2_杯装高端送礼            自助宽度    864 美元/月  留出宽度贡献     81 美元/月  合计   945 美元/月
    V3_瓶装低价大容            自助宽度    307 美元/月  留出宽度贡献     44 美元/月  合计    351 美元/月
    V5_罐装小容高价            自助宽度   1083 美元/月  留出宽度贡献     81 美元/月  合计   1164 美元/月
```

### 2.2 判定标签的可见性（补充发现，缺陷 N13）

```
$ python3（对每个 code 逐个查 stdout / 代码 / 正文）
  INSIDE_SUPPORT             stdout=YES  code=YES  prose=YES
  REFUSE_EXTRAPOLATION       stdout=YES  code=YES  prose=YES
  CANNIBALISATION_DOMINANT   stdout=YES  code=YES  prose=YES
  PRICE_BAND_CONFLICT        stdout=YES  code=YES  prose=YES
  DISTINCT_SEGMENT           stdout=YES  code=YES  prose=YES
  NOT_DISTINGUISHABLE        stdout=YES  code=YES  prose=YES
  DISTINGUISHABLE            stdout=YES  code=YES  prose=YES
  DIRECTION_ONLY             stdout=NO   code=YES  prose=YES   ← 正文说「标 DIRECTION_ONLY」，stdout 从不出现该串
  CROWD_OUT                  stdout=YES  code=YES  prose=YES
  NO_CLEAN_INCREMENT         stdout=YES  code=YES  prose=NO
```

`DIRECTION_ONLY` 只存在于代码里；页面上用户看到的是「只报方向不报量级：V2_杯装高端送礼(多孩)」。属可见性口径差，不是造假，但 ①② 用反引号写成标签会让人以为页面有这个词。

---

## Q3 · ⑤ 与 ① 是否还在 CROWD_OUT 条数 / 不可分对数上互相矛盾

**stdout 的整数读数（P 与 C 一致）**：`CROWD_OUT` 出现 **2** 次（V5、V2），`NOT_DISTINGUISHABLE（…上重叠）` 出现 **2** 次（V5vsV2、V5vsV3）。

```
$ grep -c 'CROWD_OUT' /tmp/_cur.out        # C 版 stdout
2
$ grep -c 'NOT_DISTINGUISHABLE（' /tmp/_cur.out
2
77:  V5_罐装小容高价            单点排前二，但挤占同一首单预算被剔除 -> CROWD_OUT
78:  V2_杯装高端送礼            单点排前二，但挤占同一首单预算被剔除 -> CROWD_OUT
56:  V5…vs V2…差    1389 美元/月 -> NOT_DISTINGUISHABLE（在 ρ=0.25/0.50 上重叠）
58:  V5…vs V3…差    8890 美元/月 -> NOT_DISTINGUISHABLE（在 ρ=1.00 上重叠）
```

### 3.1 P 版：**⑤ 自相矛盾**（缺陷 B1，blocking）

P 版 ⑤ line 736：

> 被拦首单：**V1** 的 **5520 美元** 加 **V5** 的 **9480 美元** = **15,000 美元**（两个加数均为 ③ 打印值…）

P 版 ⑤ line 746（同一节）：

> …**2 条 `CROWD_OUT`**（**V2 与 V5**）…

两处对不上，且 line 736 与 stdout 对不上：被剔的是 V2 与 V5（各 9480），**V1 属于被推荐的 {V1+V3} 组合、从未被挤占**。5520 这个数本身是 ③ 打印的（V1 首单 5520），错的是**配对**。

### 3.2 C 版：这一处**已改对**

```
744:  - 被预算拦下的首单：③ 的 `CROWD_OUT` 是 **V2 与 V5**（不是 V1——V1 属于被推荐的组合），
      两条首单各 **9,480 美元**，合计 **18,960 美元**（③ 直接打印该合计并标「超预算，不可行」）…
754:  …**2 条 `CROWD_OUT`**（V2 与 V5）、**2 对 `NOT_DISTINGUISHABLE`**（本次种子；换种子为 1–2 对）。
```

C 版 ① line 50 / ② line 91 也统一为「V2 与 V5 两条都被 CROWD_OUT」→ **三方一致，计数全为 2。**
C 版 ⑤ line 754「换种子为 1–2 对」与 seed_robustness.md 逐行读数一致（见 §7）。

**但 C 版在同一个 ① 段落里引入了新的自相矛盾（缺陷 B4）**：line 44 一边写「其余 4 对（差 3615 / 2227 / 7502 / **5275**）**处处可分**」，一边在同段写「加密到 21 档才在本种子变 3 对」——多出的那一对正是差 **5275 的 V1 vs V3**（我自己复算：它在 ρ=0.88 重叠）。「处处可分」被同一段的下一句话否掉了。

---

## Q4 · 网格密度这条发现：我自己复现、并判断措辞与断言

### 4.1 复现（只改网格定义）

```
### baseline(grid5) rc=0
   NOT_DISTINGUISHABLE pairs: 2
      V5 vs V2 差 1389 -> （在 ρ=0.25/0.50 上重叠）
      V5 vs V3 差 8890 -> （在 ρ=1.00 上重叠）
   density: 上一条判数依赖 ρ 网格密度：5 档 2 对，9 档 3 对，21 档 3 对
### grid9  rc=1  第五步给出 3 对，多出： V1 vs V3 差 5275 -> NOT_DISTINGUISHABLE（在 ρ=0.88 上重叠）
   AssertionError: 本夹具下网格密度应可见地改变判数 … {5: 3, 9: 3, 21: 3}
### grid21 rc=1  第五步给出 3 对，多出： V1 vs V3 差 5275 -> NOT_DISTINGUISHABLE（在 ρ=0.85/0.90/0.95 上重叠）
### grid3（RHO_GRID=(0,0.5,1)）：第五步仍 2 对；6 步后因另一条断言越界而 rc=1
```

**读数：5 档 2 对 / 9 档 3 对 / 21 档 3 对，新增的一对确为 V1 vs V3。卡片 ① 与台账 `separability-partly-blocked` 的这条陈述是准确的。** ✅（= 缺陷表 already-correct A5）

而且它**不是口径漂移造成的**：我单独修掉 §8.1 说的 `model_band` 串用 bug 后重跑，计数仍是 2/3/3：

```
### model_band FIXED rc=0
   density: 上一条判数依赖 ρ 网格密度：5 档 2 对，9 档 3 对，21 档 3 对
```

### 4.2 措辞是否把「规则的性质」误写成「数据的性质」

**大方向对**：① line 44 明写「『所有 ρ 档都可分才算可分』是**本卡选的保守合取规则、不是客观事实**」，台账 `assumptions` 也写了「改成析取规则实测判出 0 对」——我用探针实测该句成立：

```
[R4DISJ] separable-if-any-rho rule -> non-distinguishable pairs = 0 of 6
```

**两处措辞越界**：
- 「它**必然**比单档判则报出更多不可分」应为「**不可能更少**」。合取是对更多档位求与，只会把可分翻成不可分，故计数**单调不减**；但当网格本身只有一档时，合取判则≡单档判则，两者**必然相等**。我实测（N=200,000 组随机区间）：

```
RHO_GRID subset of 21-grid: True
monotonicity sim: 200000 random band-sets, violations of count(5-grid) <= count(21-grid): 0
```

- 「其余 4 对…处处可分」（见 §3.2，B4）。

### 4.3 两条断言能不能失败？——一条恒真、一条**真的失败了**（P 版）

P 版 ③：
```python
assert _counts[5] <= _counts[21], "加密网格只会让合取规则判出更多不可分；反向说明重叠判定写反了"
assert _counts[5] != _counts[21], f"本夹具下网格密度应可见地改变判数…：{_counts}"
```

- **`_counts[5] <= _counts[21]` 是构造恒真，不是经验检验。** `_grids[5] = tuple(RHO_GRID) = (0, .25, .5, .75, 1)`，`_grids[21] = (i/20)`，前者是后者子集（上面命令已验 `True`）；共享档位上两处用的是同一个 `r["band"]` 值；「合取成立」在超集上成立⇒在子集上成立，故不可分数在超集上必然 ≥。上面 20 万次随机试验 0 次反例。**这条 assert 在任何夹具上都不可能红，把它和真正的经验判据并排列在「断言（都能真失败）」注释下是误导。**（缺陷 N2）
- **`!=` 可失败，而且我让它失败了**：只把 `SEED` 改成 42、其余一字不动：

```
### clean card code, SEED=42 -> rc=1 stdout_bytes=6509
   LAST STDERR: ['AssertionError: 本夹具下网格密度应可见地改变判数，否则「不可分对数是网格读数」这条不该写进卡：{5: 2, 9: 2, 21: 2}']
   上一条判数依赖 ρ 网格密度：5 档 2 对，9 档 2 对，21 档 2 对
```

即 **P 版卡片在自己的 seed-robustness 回执所列的某个种子（42）上直接崩溃**，程序在那一行之前退出，根本走不到第六步，也就打印不出回执里 seed=42 的 `ρ=1 最优 {V2}`。这条属于阻断级证据问题（B3 的第二半，见 §7）。

C 版把**两条都删了**，换成 `assert all(v >= 1 for v in _counts.values())` 并把打印标签改成「**本种子读数**」——方向正确（`all(v>=1)` 在 seed=42 上也成立、不再崩）；但台账 `assumptions` 仍写着「（③ 断言 5 档 ≤ 21 档且两者不等）」→ **台账指向一段已经不存在的代码**（缺陷 B5）。

---

## Q5 · ρ 的语义与「结论翻转」到底被 stdout 支持到哪一步

### 5.1 「ρ≤0.75」是连续统还是四个采样点？

stdout 只给**四个采样档**（0/0.25/0.5/0.75 → `{V1+V3}`）加 ρ=1 → `{V2}`。P 版 ① line 50 与 ② line 76 写的「**ρ≤0.75** 时最优是 {V1+V3}」是**连续统陈述**，P 版 stdout 不支持；② line 91 更进一步写「**ρ=1 才**变成 {V2}」。

我按「复制代码、只加探针」的方式量了连续统（ρ = 0.000…1.000，步长 0.005，201 点）：

```
[R4-PROBE] rho continuum 0.000..1.000 step 0.005, 201 pts x 4 rows
   winner V1_袋装中价放量+V3_瓶装低价大容   rho from 0.000 to 0.825 (166 pts)
   winner V2_杯装高端送礼                 rho from 0.830 to 1.000 (35 pts)
```

**实测翻点 ≈0.8275。** 于是：
- 「ρ≤0.75 → {V1+V3}」：**实质为真**（0.75 < 0.825），只是被表述成了 stdout 未曾采样的区间。
- 「ρ=1 **才**变成 {V2}」：**为假**——ρ∈[0.83, 1.0) 早已翻成 {V2}。方向上这**加重**了脆弱性（不需要信「完全转移」这么极端的假设就会翻车），而卡片把它写成「只有取到极端值才翻」，是把风险说小了。这就是「overstatement 是否实质」的答案：**是实质的**，因为它改动的正是本卡头号主张的方向。
- C 版台账已改成「⚠ 只说采样档：ρ 的连续翻转点本卡未测（round-4 审核另测得约 **0.82–0.92**），不得写成『ρ≤0.75 恒成立』」——与我实测的 0.8275 **相容**；但卡片 ① line 50 / ② line 76 的「ρ≤0.75」与 ② line 91 的「ρ=1 才变成」**一个字没改**，卡片与台账现在互相打脸（缺陷 N10）。

### 5.2 `pick()` 里 `max(band_low, 0.0)` 这道地板到底绑不绑

代码：`feas.append((sum(max(x["band"][rho][0], 0.0) for x in comb), …))`。我按 201 个 ρ × 4 条候选逐一检查原始下界是否为负：

```
floor max(band_low,0) binds: 0 of 804 (row,rho) evaluations; global min band_low = 907.3
   V5_罐装小容高价  band=premium model_band=40.5  min_low_over_grid=1788.8  lows_below_zero_at=NONE
   V2_杯装高端送礼  band=premium model_band=40.5  min_low_over_grid=3681.3  lows_below_zero_at=NONE
   V1_袋装中价放量  band=core    model_band=39.0  min_low_over_grid= 907.3  lows_below_zero_at=NONE
   V3_瓶装低价大容  band=value   model_band=21.9  min_low_over_grid=1470.5  lows_below_zero_at=NONE
```

**从未生效（0/804），全网格最小下界 907.3 美元 > 0。** 卡片结论不依赖它。同一夹具的 `NO_CLEAN_INCREMENT` 分支也在 6 个种子上 0 次触发（见 §8）。这是一处**死守卫**：留着会让读者以为「下界可能为负、择优时被截到 0」，实际这条夹具上从未发生（缺陷 N7）。

---

## Q6 · 台账 PAPER_RESULT 逐条回原文核对（`sed -n` / `grep -n` 定位，不数区间）

### 6.1 `panel-scale`

| 台账陈述 | 原文位置（grep -n 产出） | 结果 |
|---|---|---|
| 20,682 名消费者 / 206,561 条购买 / **746** 款软饮料 | line 110–112：`111: behaviors of 20,682 consumers…`；`112: …comprises 206,561 purchase observations across 746`（`113: soft drink products`） | ✅ 行号对（C 版台账写 111-112 ✅；P 版写 110-112 也覆盖） |
| §4 实验段写作 **748** 款 | `336: In the experiment, 206,561 purchase histories of 20,682 consumers…`；`340: purchase history of 748 soft drinks during the one-year period from October 1, 2018, to September 30,` | ✅ 746@112 与 748@340 都实到，台账「两处口径不一致」的说明成立 |
| 约 **600** 款才够拟合 / 674 训练 / 72 保留 | `390: Training 674 …`；`392: Test data 72 …`；`397: data and 72 products were assigned as test data. Because data on approximately 600 products were` | ✅ 但 `extract.txt` 把这句话**截断了**（397 行后接空行，续句被排到 401 行）。我从 PDF 补全取证：`PyPDF2` 读 **paper.pdf 第 11 页** → "Because data on approximately 600 products were **required for suitable learning by the generator, the training and test data were split into this proportion.**" → 卡片「约 600 款才够拟合」的释义 ✅ 成立 |
| 摘要第三口径「more than 20,000 consumers and 700 soft drink products」（C 版新增） | `24: …covering more than 20,000`；`25: consumers and 700 soft drink products.` | ✅ 数字成立；行号写 25-26 略偏（实际跨 24-25），不影响判读 |
| §1/§4 归属（C 版新增：line 110 属 §1 Introduction，§1 起于 35 行；336/340 属 §4.1.1，起于 304 行） | `grep -nE '^[0-9]+(\.[0-9]+)*\.? [A-Z]'` → `35:1. Introduction`、`303:4.1 Dataset`、`304:4.1.1 Consumer's purchase history and attributes`、`127:2. Related Works` | ✅ C 版把 P 版的「§2 框架段」**改对了**（P 版错：110-112 在 §1，不在 §2） |
| ⚠ 仍存问题 | C 版 `scope.subject` 依旧写「extract.txt **第 505 行附近**」——505 行属 §4.3.1 A1/A2 案例段，与同 claim 的 `source.locator`（111-112/336/340/397/25）互相矛盾 | ❌ 台账内部不一致（缺陷 N9，非阻断） |

### 6.2 `ctvae-fidelity`（Table 2）

```
$ sed -n '425,460p' extract.txt（节选，cat -n 从 425 起）
   432  Table 2 lists the average values of … The results are calculated for 30,000 samples for each product.
   436  Table 2. Prediction performance of TVAE, CTGAN and CTVAE
   437                  Average of MC
   438     64 dim      128 dim      256 dim      512 dim
   439  TVAE    0.704   0.729   0.737   0.736
   440  CTGAN   0.742   0.739   0.745   0.734
   441  CTVAE   0.745   0.758   0.764   0.761
   442          Weighted average of MC
   443  TVAE    0.772   0.809   0.833   0.824
   444  CTGAN   0.832   0.831   0.831   0.833
   445  CTVAE   0.835   0.856   0.866   0.865
```

逐项判定：
- **256 dim 列：CTVAE 0.764 ✅ / TVAE 0.737 ✅ / CTGAN 0.745 ✅ / 加权 CTVAE 0.866 ✅**（都在台账所说的 436-445 区间内、且落在同一列）。
- **「是四列里 CTVAE 最高的那一档，不是跨维度均值」**：CTVAE 四列 = 0.745 / 0.758 / **0.764** / 0.761 → 0.764 确为最大值 ✅；论文自己写 "the 256-dimensional latent representation achieved the best average performance"（458-459 行）与 "subsequent analyses are based on the **256**-dimensional"（462 行）→ 卡片把它称「头条指标」**不算择优**（它就是论文后续分析采用的配置）✅。
- **称这些数为「均值/means」是否准确**：表头就是 "**Average of MC**"，其定义（§4.2.1，line 348-372）是对 72 款留出产品的每款 `xw` 求平均 → **「72 款留出产品上的 MC 均值」的措辞准确**，因为「均值」指跨产品求平均，而不是跨维度。台账另加的那句限定（「该列是…不是跨维度均值」）✅ 必要且正确。
- 附带核对：MC 由「连续变量用 KS 补量、离散变量用 TV 补量」混合平均而成（§4.2.1 原文 `cq = 1 − ‖F_D − F_G‖`、`Ws = 1 − ½‖hist(D) − hist(G)‖`）→ ③ stdout 那句「**MC 混用 KS 与 TV 补量、量纲不可比**」✅ 成立；`1 − 0.764 = 0.236` 已被 stdout 明确标为「**本卡推导值**」✅（第三轮点名的错误已修）。
- 72 款留出：`392` / `397` / `411` 三处实到 ✅；每款 30,000 样本：`433` ✅。
- ❌ **C 版新引入的错误**：`ctvae-fidelity.scope.subject` 写成「**Table 4 Panel A** / §4.2」，而 `source.locator` 明明写 Table 2。全文 `grep -n 'Table 4\|Panel'` **0 命中**，论文只有 Table 1（386/400 行）与 Table 2（432/436/449 行）→ 幽灵引用（缺陷 **B6**，阻断级台账错误）。

### 6.3 其余 PAPER_RESULT（全部核对通过）

| claim | 原文 | 结果 |
|---|---|---|
| `cannibalization-not-quantified`（摘要 28、引言 57/96/117、结论 723；§4/§5 零命中） | `grep -nEi 'cannibaliz'` → **28 / 57 / 96 / 117 / 723，共 5 次**；§4 起于 302、§5 起于 581 | ✅ 行号逐字命中，「正文从未量化」成立（723 属 §6 Conclusion 段） |
| `no-price-attribute`（全文 price 仅 135 行，且在文献引用 price competition） | `grep -nEi '\bprice(s\|d)?\b'` → **唯一命中 line 135**：`…and price competition (Kadiyzi et al., 1998)`；§4.1.2 属性清单（321-331：product name / manufacturer / country of origin / container type / content volume / calories / ingredient names）**无价格** | ✅ |
| `controllable-attributes`（§1 第 21 行；Others 固定在源品） | `21: …on controllable design variables such as container type, volume, flavor, and calorie content`；§4.3.1 line 500-502：`Others = Product A2 … all conditional attributes other than volume, container, and calorie content—such as product name, manufacturer, country of origin, and ingredient information—are fixed` | ✅ 卡片 ① 引的「container type, volume, flavor, calorie content」逐字对上 |
| 卡片自留的更正：「论文 §4.3.2 把 ingredients 当可控项」 | §4.3.2 line 547-548：`synthetic data generated by conditioning on … while modifying ingredient-related attributes to match those of Product B1` | ✅ 卡片这条「不能引论文背书」的自我否定是对的 |
| `a1a2-segment-shift`（505-523 行；0.59 / 0.47 / 0.58 / "not complete"） | `507-509: …Product A1 exhibits a purchase ratio of 0.59 … whereas Product A2 shows a ratio of 0.47 and 0.53`；`519-520: the "A1 → A2" scenario yields a ratio of 0.58 and 0.42 … although the shift is not complete` | ✅ |
| `static-attributes-limitation`（§6 局限段，700 行之后） | `726-728: The current framework assumes static consumer attributes and does not explicitly model temporal dynamics…`；§5.4 `703-704: further investigation is required to identify the conditions under which the proposed model produces reliable and actionable decision knowledge` | ✅ 卡片 ① 引的「§5.4 把『什么条件下可靠』列为待研究」也成立 |
| 卡片 ⑤ 的 C/D 两个场景（台账没有专门 claim） | `590-594: Product C … changing its container from a plastic bottle to a pouch … increase in the proportion of consumers in their 60s and a decrease in those in their 40s`；`600-604: Product D … apple cider vinegar flavor … approximate 11 percentage point decrease in purchases for self-consumption and a corresponding increase of about 13 percentage points in purchases intended for family members or friends` | ✅ 逐字成立。**但这两条只在 ⑤ 出现、台账 14 条 claim 里没有对应条目**（`material_claims_complete: true` 名不副实，属台账覆盖缺口，非阻断） |

---

## Q7 · 回执

### 7.1 `verification_report.md` 内嵌 stdout vs 新鲜运行

```
$ python3（正则取出报告里唯一一个围栏块，与新鲜 stdout 比）
emb   bytes=9448 chars=5530 lines=92 md5=3aacfa1ea6f1e76a9e7f9a156c38b880
fresh bytes=9449 chars=5531 lines=92 md5=dc15ce76ec08266acb48e84e815c4567
fresh.rstrip('\n') md5=3aacfa1ea6f1e76a9e7f9a156c38b880
exact equal after rstrip: True
diff lines: 0
```

- **对 P 版（608 行 ③）**：内嵌 stdout 与新鲜运行**逐字节相同**（仅尾部换行差异），92 行、0 个 diff hunk。✅ 回执与被审版本一致。
- **对 C 版（616 行 ③）**：新鲜运行是 **10,137 字节 / md5 532dba41bf1a2997e91164290f295799**，而报告里仍钉着 9,448 字节的 P 版输出 → **8 条 SIMULATION claim 的 `receipt.path` 全部指向过期回执**（缺陷 **B7**）。这不是「少了几行」的小事：新增的正是「自助宽度 / 留出宽度」那 5 行，也就是 ① 声称的可见证据。

### 7.2 `seed_robustness.md` 存在吗？它的行是否支撑 ① 关于「ρ=0 档各种子有几对不可分」的句子？

存在（`ls -la` 1493 B，mtime 16:47；`observed_at: 2026-10-08T08:47:25Z`）。逐行原文：

```
    [SEEDROBUST] seed=20261008 rho0_insep=0 allrho_insep=2 flip_rho1=True pick0=("V1_袋装中价放量","V3_瓶装低价大容") pick1=("V2_杯装高端送礼",)
    [SEEDROBUST] seed=42      rho0_insep=1 allrho_insep=2 flip_rho1=True …
    [SEEDROBUST] seed=7       rho0_insep=0 allrho_insep=1 flip_rho1=True …
    [SEEDROBUST] seed=2024    rho0_insep=0 allrho_insep=1 flip_rho1=True …
    [SEEDROBUST] seed=1       rho0_insep=1 allrho_insep=1 flip_rho1=True …
    [SEEDROBUST] seed=99      rho0_insep=0 allrho_insep=1 flip_rho1=True …
```

我用**C 版代码**（只替换 `SEED`）逐种子实跑，并把「哪一对不可分」也打出来：

```
 seed=20261008  rc=0  5档2 对, 9档3, 21档3   rho0_overlaps=0
 seed=42        rc=0  5档2 对, 9档2, 21档2   rho0_overlaps=1  (V5 vs V2 @ρ=0.00)
 seed=7         rc=0  5档1 对, 9档1, 21档2   rho0_overlaps=0
 seed=2024      rc=0  5档1 对, 9档1, 21档2   rho0_overlaps=0
 seed=1         rc=0  5档1 对, 9档2, 21档2   rho0_overlaps=1  (V5 vs V2 @ρ=0.00)
 seed=99        rc=0  5档1 对, 9档1, 21档2   rho0_overlaps=0
```

**三点判定**：
1. **`rho0_insep` 与 `allrho_insep` 与回执逐行完全一致**（0/2、1/2、0/1、0/1、1/1、0/1）→ 回执对 C 版仍然有效；① 的「ρ=0 一档 0 对不可分，换种子后在 0–1 之间」「6 个种子里 2 个为 1」✅ 成立，且我进一步定位到那 2 个种子是 **42 与 1**、不可分的那一对都是 **V5 vs V2**。① 新写的「V5 vs V2 这一对在其中 2 个种子上在 ρ=0 就重叠」✅ 准确。
2. **①/台账的另一句为假**：「按卡内 5 档合取规则判则 **6 个种子全是 2 对**」与「其余 5 个种子加密前后都是 2 对」——回执自己就是 2,2,1,1,1,1，我的实跑也是 2,2,1,1,1,1。**6 个种子里只有 2 个是 2 对，4 个是 1 对**（缺陷 **B3**）。同一错误同时出现在 C 版卡片 ① line 44 和 C 版台账 `separability-partly-blocked` 两处。
3. **对 P 版，回执里 seed=42 那一行是跑不出来的**：P 版代码在 SEED=42 下 `rc=1`（§4.3），程序在第五步的 `_counts[5] != _counts[21]` 处退出，**从未到达打印 picks 的第六步**，因此回执声称的 seed=42 `flip_rho1=True / pick0 / pick1` 不可能由被审代码产生（缺陷 N3/B3 的第二半）。
4. 附带：①/② 把「V1 与既有 **PS-P300** 画像重叠」写成事实，但 seed=99 下最大重叠对象换成 **PS-P240**（0.9263）→ 该身份也是种子条件的（缺陷 N12）。

---

## Q8 · 作者还没看到的 oversell / 死代码 / 可失败性

### 8.1 P 版 ③ 里一处**实现错误**（我在抽取代码里定位，C 版已重写）

```
422: model_band = (vol_err * PRICE_MULT[r["q"]["band"]] * PENETRATION * r["margin"])   # 主循环内赋值
423: r["model_band"] = model_band
469:     _bands[id(r)][_rho] = (float(np.percentile(_b, 5)) - model_band,              # ← 密度复算用的是裸 model_band
```

第 469 行在**另一个循环**里，用的却是上一个循环泄漏出来的循环变量 `model_band`。我实测泄漏到的就是最后一条候选（V5）的值：

```
   stale model_band leaked into density loop = 40.5 ; true per-row = V5_罐 40.5, V2_杯 40.5, V1_袋 39.0, V3_瓶 21.9
```

即 9 档 / 21 档那些**新增 ρ 点上的区间，对 V1 少加宽 1.5、对 V3 多加宽 18.6**，用的是别人的留出误差。C 版把它改成 `_band_at(r,_rho)`（用 `r["model_band"]`），并加了一条**逐位相等**断言来证明密网格与卡内用的是同一把尺（`assert abs(_lo - r["band"][_rho][0]) < 1e-9 …`）。我用修好的版本重跑：**5/9/21 = 2/3/3 不变**，所以这条发现的结论**没有被这个 bug 撑起来**，但 P 版那 4 行数字确实是用错的口径算出来的（缺陷 N1）。

### 8.2 死代码 / 不触发分支（实测）

- `NO_CLEAN_INCREMENT`（P 版 ③ line 434-440）：6 个种子里 **0 次触发**（`negbranch=False` ×6）。P 版好在同一命令里打了 else 说明「在本夹具上不触发（不设死分支）」，所以不是静默死分支，但仍未被任何断言覆盖，也不能当"已验证"读（缺陷 N11）。
- `pick()` 的 `max(band_low, 0.0)` 地板：**0/804** 触发（§5.2，缺陷 N7）。
- 我把全部 50 个 `print(... % ...)` 的字面前缀拿去 stdout 里找，**只有 1 个从未出现**：line 438 的「按 ρ=1 折算后下界转负…」，即上面那个分支。其余全部实到。

### 8.3 可失败性盘点（哪些断言只是把夹具常量重述了一遍）

| 断言 | 能否失败 | 证据 |
|---|---|---|
| `_counts[5] <= _counts[21]`（P 版） | **构造恒真** | §4.3：网格嵌套 + 合取单调；200,000 组随机区间 0 反例 |
| `_counts[5] != _counts[21]`（P 版） | **能，且真的红了** | SEED=42 → rc=1，`{5:2,9:2,21:2}` |
| `assert cost_top_alone > BUDGET` | 能（但它只是重述夹具常量） | BUDGET→19000 时打印「可行」，另一条断言先红（见 §8.4） |
| `assert picks[1.0][1] != picks[0.0][1]`（「ρ 真的改变决策」） | 能，**而且换个预算就红** | §8.4 |
| `assert len(refused) == 1`（「V4 被闸门拦下」） | 能，**换个分位数就红** | §8.5 |
| `assert v1["cannib_share"] > cannib_bar`（「硬判定」） | 能，**换个分位数就红** | §8.5 |
| `assert v3["model_band"] > 0.0` / `RESOLUTION > 0.0` | 近似恒真（两个都是非负量的乘积/均值） | 由定义；未做全空间搜索，故只标"近似" |

### 8.4 「翻转」是**两个**自由参数的联合读数，不是一个（Q8 要求的实测）

台账 `rho-decision-flip` 现在写「即推荐结论由**一个**无证据参数决定」。我把唯一的预算常量从 11,000 提到 **19,000**（比 ③ 自己打印的 18,960 只高 0.2%，是同一笔钱最自然的另一种取整）：

```
--- B2: BUDGET=19000 rc=1
      单点前二 {V2_杯装高端送礼+V5_罐装小容高价} 首单合计 18960 美元 -> 可行
      ρ=0.00 → 最优 {V2+V5} = 33536 美元/月（首单 18960）
      ρ=0.25 → 最优 {V2+V5} = 26732 美元/月（首单 18960）
      ρ=0.50 → 最优 {V2+V5} = 19861 美元/月（首单 18960）
      ρ=0.75 → 最优 {V2+V5} = 12806 美元/月（首单 18960）
      ρ=1.00 → 最优 {V2+V5} =  5470 美元/月（首单 18960）
      ERR: AssertionError: ρ=0 与 ρ=1 的最优组合应不同——若相同，说明被争议的那个折算参数其实不影响决策
```

**ρ 从 0 扫到 1，最优组合一个都不变；本卡头号「翻转」彻底消失，卡片自己的断言随即变红。** 同理 `SLOTS=4 / BUDGET=40000` 时 `{V1+V2+V3+V5}` 在每个 ρ 上都是最优（56,213 美元/月），同一条断言同样红。
卡片确实在 ① line 50 写了「结论随资源约束与 ρ **双重**翻转」、④ 也写了「预算口径一变结论就变」，但：① line 44 恰恰把这个翻转列为**「哪部分稳健」的那一部分**（只讨论了种子稳健性，从未讨论预算稳健性），台账句子里也仍是「一个无证据参数」。**这一处是本页最该补的限定**（缺陷 N5）。

### 8.5 两条「硬判定」都走在阈值刀口上（实测）

自蚀基线 `cannib_bar = np.median(own_ov)`（代码 280 行）。卡片 ① line 50 / ② line 76 把它写成「与 ρ 取值无关的**硬判定**」。阈值统计量换成 P75 / P90：

```
--- cannib_bar = P75(own_ov) rc=0
      在售条目彼此的最大画像重叠：中位 0.9293
      V1… 与 PS-P300 画像重叠 0.9322（基线 0.9293）  判定 CANNIBALISATION_DOMINANT/…   ← 余量 0.0029
--- cannib_bar = P90(own_ov) rc=1
      在售条目彼此的最大画像重叠：中位 0.9421
      V1… 与 PS-P300 画像重叠 0.9322（基线 0.9421）  判定 PRICE_BAND_CONFLICT          ← 判定消失
      ERR: AssertionError: 候选判定若全同，阈值就没有区分力
```

跨种子同样脆：seed=42 时 V1 重叠 0.9239 vs 基线 0.9233，**余量 0.0006**。
支持性闸门也一样：`support_radius = np.percentile(nn_train, 90)`（P90=1.5696）换成中位数（1.0270）：

```
--- support_radius percentile=50 rc=1
      V4… 1.9221 > 阈值 1.0270 -> REFUSE_EXTRAPOLATION
      V5… 1.3017 > 阈值 1.0270 -> REFUSE_EXTRAPOLATION            ← 被拒由 1 条变 2 条
      拒绝出点估计：V4、V5
      ERR: AssertionError: 至少一对候选在某档 ρ 上区间重叠，否则本卡没测到『不可分辨』这件事
```

即「V4 出支持域 → 不出点估计」这条被并列写进「硬判定」的结论，**换一档分位数就从 1 条变 2 条**；P75 / P95 仍为 1 条（阈值 1.4142 / 1.7321），所以它落在一个窄区间里恰好给出「1 条」。台账 `assumptions` 确实写了「支持半径取…P90」，卡片 ① 也写了「取 P90」，**但两处都没写余量有多窄**，且都把这两条判定称作「与 ρ 无关」。"与 ρ 无关"不等于"与阈值选择无关"——这是本卡目前的措辞漏洞（缺陷 N4/N8，非阻断但必须补一句）。

---

## 缺陷表

判定：**无法判定（读到的不是当前文件）**——被审两份工件在审计期间被并发改写（卡片 `4b7a4514`→`1ede73af`，台账 `bb607769`→`5b70ce05`，代码块 `608/29/dc15ce76`→`616/29/532dba41`）。下表「版本」列即结论的适用边界。

### 阻断级（blocking）

| # | 版本 | 位置 | 缺陷 | 实测证据 |
|---|---|---|---|---|
| B1 | P | ⑤ line 736 | 「被拦首单 = **V1** 5520 + V5 9480 = 15,000」与同节 line 746「CROWD_OUT（**V2 与 V5**）」及 stdout（V5/V2 各 9480）矛盾；V1 是被推荐组合的成员 | `grep -c CROWD_OUT stdout=2`，两条打印分别是 V5、V2 |
| B2 | P | ① line 51 | 伪出处：声称 ③「把『自助宽度』与『留出宽度』分开打印」，该版本 stdout 中两词 **0 次出现** | `grep -c 自助宽度 /tmp/_r4.out → 0` |
| B3 | **C** | 卡片 ① line 44 + 台账 `separability-partly-blocked` | 「按卡内 5 档合取规则判则 **6 个种子全是 2 对**」「其余 5 个种子加密前后都是 2 对」——与 seed_robustness.md（2,2,1,1,1,1）和 C 版逐种子实跑（2,2,1,1,1,1）双重矛盾；真相是 **4/6 种子为 1 对** | §7.2 六行实跑输出 |
| B4 | **C** | 卡片 ① line 44 + 台账同 claim | 同段自相矛盾：「其余 4 对（差 3615/2227/7502/**5275**）处处可分」而本段又说 21 档判 3 对，多出的正是 V1 vs V3（差 5275，实测 ρ=0.88/0.85/0.90/0.95 重叠） | §4.1 grid9/grid21 运行输出 |
| B5 | **C** | 台账 `assumptions` | 「③ 断言 5 档 ≤ 21 档且两者不等」——C 版 ③ **已删除这两条断言**，台账指向不存在的代码 | `grep -nE '_counts\[5\] (<=\|!=) _counts\[21\]' → 0 命中`，只剩 line 592 `assert all(v >= 1…)` |
| B6 | **C** | 台账 `ctvae-fidelity.scope.subject` | 幽灵引用「**Table 4 Panel A**」：论文只有 Table 1/2，全文 `grep 'Table 4\|Panel'` **0 命中**；正确是 Table 2（locator 字段自己也写 Table 2） | §6.2 |
| B7 | **C** | `verification_report.md`（8 条 SIMULATION claim 的 receipt） | 回执内嵌 stdout 与被审代码不再一致：报告钉 9,448 B / md5 `3aacfa1e…`，C 版实跑得 10,137 B / md5 `532dba41…`（差 5 行「自助宽度/留出宽度」，正是 ① 拿来当证据的那几行） | §7.1 |

### 非阻断（must-fix）

| # | 版本 | 缺陷 | 实测 |
|---|---|---|---|
| N1 | P | 密度复算用循环泄漏变量 `model_band`（=V5 的 40.5），对 V3 多加宽 18.6 | 修好后 5/9/21 仍 2/3/3（结论未受影响）；C 版已重写并加逐位相等断言 |
| N2 | P | `assert _counts[5] <= _counts[21]` **构造恒真**，却在「断言（都能真失败）」标题下列作经验检验 | 网格嵌套 + 200,000 组随机区间 0 反例；C 版已删 |
| N3 | P | `assert _counts[5] != _counts[21]` 在回执所列 SEED=42 上**真的失败**，rc=1，走不到第六步，回执该行不可能由此代码产生 | §4.3；C 版删该断言后 seed=42 rc=0 且读数与回执逐行相符 |
| N4 | P+C | 「与 ρ 取值无关的硬判定」余量极窄：V1 重叠 0.9322 vs 基线（median）0.9129 余 0.0193；P75 余 0.0029；P90 判定消失；seed=42 余 0.0006 | §8.5 |
| N5 | P+C | 「ρ 决定翻转」实为 **ρ × 首单预算** 两参数联合：BUDGET 11,000→19,000 时最优在每个 ρ 上恒为 {V2+V5}，卡内断言 `picks[1.0]!=picks[0.0]` 直接红；台账仍写「由**一个**无证据参数决定」，① 又把该翻转列为「稳健」部分 | §8.4 |
| N6 | P+C | 「必然比单档判则报出**更多**不可分」→ 应为「不可能更少」（≥，非 >）；单档网格时二者恒等 | §4.2 |
| N7 | P+C | `pick()` 的 `max(band_low,0.0)` 死守卫：201 个 ρ × 4 条 = **0/804** 触发，全网格最小下界 907.3 | §5.2 |
| N8 | P+C | 支持闸门同为所选分位数的读数：P50 时被拒由 1 条变 2 条并触发 `len(refused)==1` 与 `n_not>=1` 双红；P75/P95 仍 1 条。卡内/台账声明了 P90，但把它列作「硬判定」时未加此限定 | §8.5 |
| N9 | P+C | 台账 `panel-scale.scope.subject` 仍指「extract.txt 第 505 行附近」（505 属 §4.3.1 案例段），与同 claim 的 `source.locator`（111-112/336/340/397/摘要 25）矛盾 | §6.1 |
| N10 | C | 卡片 ① line 50 / ② line 76 的「ρ≤0.75」、② line 91 的「ρ=1 **才**变成 {V2}」未随台账更新：实测翻点 **0.8275**，故 ρ∈[0.83,1) 已翻，「才」把脆弱度说小了 | §5.1 |
| N11 | P+C | `NO_CLEAN_INCREMENT` 分支 6 种子 0 次触发（有 else 说明，非静默），但无任何断言覆盖，不可当"已验证" | §8.2 |
| N12 | P+C | 「V1 与既有 **PS-P300** 重叠」是种子特定：seed=99 下最大重叠对象为 **PS-P240**（0.9263） | §7.2 附注 |
| N13 | P+C | ①② 用反引号写「标 `DIRECTION_ONLY`」，但该标签在 stdout 中 0 次出现（代码里有；页面只输出「只报方向不报量级」） | §2.2 |
| N14 | C | 台账 C 版把 `no-price-attribute` 等 claim 的 `scope.subject` 与 `source.locator` 分置两处后，二者开始各说各话（N9、B6 同源）；建议 scope 字段由 locator 派生而非手写 | §6 |
| N15 | P+C | ① line 55「约 600 款才够拟合」的引用行（397）在 `extract.txt` 里被排版截断，续句在 401 行；释义我已用 PDF 第 11 页证实，但**只看 extract.txt 的复核者会读到半句话** | §6.1 |

### 已核实为正确 / 已在 C 版修好（already-correct）

| # | 项 | 证据 |
|---|---|---|
| A1 | 六个撤回值 965 / 4072 / 6059 / 44172 / 192900 / 裸 463 —— **全文 grep -c 全 0**（P 与 C 都是），带逗号写法亦为 0 | §1.1 |
| A2 | 所有「③ 打印」点名数字逐个命中 stdout；千位分隔符（正文 `14,227` vs stdout `14227`）**只是格式差** | §2 |
| A3 | ③ 三个 `PYTHONHASHSEED` 下 stdout md5 全等（P：`dc15ce76…`）→ 可复现 | STEP 0.2 |
| A4 | 网格密度这条**头号发现本身成立**：5 档 2 对 / 9 档 3 对 / 21 档 3 对，多出的确为 V1 vs V3；修掉 N1 的 bug 后不变 | §4.1 |
| A5 | 析取规则实测 **0 对不可分**，台账新句成立 | `[R4DISJ] … 0 of 6` |
| A6 | seed_robustness.md 的 12 个读数与 C 版实跑**逐行一致**；「ρ=1 翻成 {V2}」6/6、「ρ=0 档 6 种子里 2 个为 1」并定位到种子 42/1 的那一对是 V5 vs V2 | §7.2 |
| A7 | 论文侧核对全通过：746@112、748@340、20,682+206,561@111-112&336、约 600@397（PDF 第 11 页补全句）、72 款@392/397/411、Table 2@436-445 的 256 维 CTVAE 0.764 / TVAE 0.737 / CTGAN 0.745 / 加权 0.866 全对；0.764 为四列最高且**是论文后续分析采用的配置**（462 行），称「头条指标」不算择优；「MC 均值」= 跨 72 款产品求平均（表头 `Average of MC`），非跨维度均值；MC 确为 KS 补量与 TV 补量混合（§4.2.1）；`1−0.764` 已标为本卡推导值 | §6.2 |
| A8 | cannibalization 恰 5 次命中 28/57/96/117/723 且 §4/§5 零命中；price 全文 1 次@135（price competition）；A1/A2 0.59/0.47/0.58 + "the shift is not complete"@507-520；C/D 场景（60s↑/40s↓；自用 −11pp、为他人 +13pp）@590-604；静态属性局限@726-728；§5.4@703-704 | §6.3 |
| A9 | 「§1 而非 §2」的归属（C 版）、`Others = Product A2` 与 §4.3.2 把 ingredients 当可控项的自我更正（卡片对论文的边界划定）均与原文一致 | §6.1 / §6.3 |
| A10 | 50 个格式化 print 的字面前缀除 1 个（N11 那条）外全部实到；无静默消失的输出 | §8.2 |

### 未能验证（不作断言）

- 论文 PDF 第 11 页以外的页面我未逐页复核，只按需要取了含「approximately 600」「Table 2」的页。
- `verification_report.md` 里除内嵌 stdout 之外的叙述段（如「③ 行数 608」）是否与 C 版一致，我只核了围栏块本身。
- 卡片 ②③④ 的 10 条 `[[wikilink]]` 目标卡是否存在——不在本轮范围内（第三轮已处理过悬挂链接）。
- 「`ρ≤0.75` 在其它种子下是否仍成立」我只跑了默认种子的连续统，其余 5 个种子只取了 5 档离散的 `ρ=1.00 → 最优` 行（都是 `{V2}`）。

---

## 给下一轮的话（不是结论，是交接）

1. **先重新 pin 再判**：本轮所有「C 版缺陷」（B3/B4/B5/B6/B7）都钉在 `1ede73af` / `5b70ce05` 上；如果又被改，请以最新哈希重跑，**不要引用本文的行号**。我交付前的最后一次 pin：

```
$ md5 -q archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json
1ede73af0d7fb3e43f9d38fb76bbe42c
5b70ce05073f0d883e84b56aba14ac60
```

2. **B3 是这一版最该先修的**：它同时错在卡片和台账，而且错的方向恰好**削弱**了本卡的核心信息（「不可分对数」其实 6 种子里 4 个只有 1 对，摆动比正文写的更大）。修法是把 ① line 44 那句改成实跑读数 `2,2,1,1,1,1`。
3. **B7 决定台账里 8 条 SIMULATION claim 的证据等级**：要么重生成 `verification_report.md`（用 C 版 ③ 的 10,137 B 输出），要么把 ① 关于「分开打印宽度」的句子降级。
4. **别再往「稳健」那一栏塞夹具参数**：ρ 翻转在种子维度稳健（6/6），在预算维度**根本不稳健**（11,000→19,000 即消失）。正文把它列作"稳健的部分"是错的分类，与"ρ 无证据"这条主张并不冲突，但必须写清是两个参数。
5. **断言分类要写进卡**：本轮我实测出的三类应分开标注——(i) 结构恒真（`<=`、`max(...,0)` 地板、`model_band>0`）；(ii) 夹具常量重述（`cost_top_alone > BUDGET`）；(iii) 真能失败的经验判据（`!=`、`len(refused)==1`、`swap_bias > model_bias`、`picks[1.0]!=picks[0.0]`）。卡片现在的标题「复现性 + 断言（都能真失败）」对 (i) 不成立。

---

## 补记 · 交付时工件第三次移动（写完全文后重跑 pin）

```
$ md5 -q archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json
8371d3d04ea14259f2af10c5f00aa04e      # 第 3 版（我写完报告时为 1ede73af）
90671e0bd0fedca9098226933f90d172      # 第 3 版（我写完报告时为 5b70ce05）
$ stat -f 'card mtime=%Sm' …/Skill-Product-Line-Extension-What-If-Simulation.md
mtime=18:13:45
```

也就是说：**我这一轮审计期间被审卡片至少被改写了两次**（我从 `4b7a4514` 开始测，随后出现 `1ede73af` @18:05:53，交付时已是 `8371d3d0` @18:13:45），台账一次（`bb607769` → `5b70ce05` @18:06:29 → `90671e0b`）。我只实测到这三个哈希，更早的版本数无法从文件系统推断（无版本控制历史可比）。本文任何一条结论都不得脱离哈希引用。

由此给下一轮加一条硬性流程建议，它比任何单条缺陷都重要：
**审核必须在审计期间冻结工件**（把被审文件复制成带哈希的快照再判），否则「审核结论」指向的是一个不存在的对象。本轮的实际形态是：我 pin 成功 → 我按 P 版做完 Q1/Q2/Q6 → 中途出现 C 版 → 我按 C 版重做 Q3/Q4/Q7 的相关部分 → 交付时又变成第三版。前两轮被作废是「读了旧的、说它是新的」；这一轮是「读的是新的、但它一直在变」——两种情况下一轮的处置应当相同：**先取快照，再判定，快照哈希写进结论。**

对第三版（`8371d3d0`）我**未做任何断言**——我没有对它跑过任何命令。

**且改写仍在继续**（我做这一步核对时又变了一轮，四份工件里只有 `extract.txt` 稳）：

```
$ md5 -q …/Skill-Product-Line-Extension-What-If-Simulation.md → 52682412866edd93cc05f41159164de1
$ md5 -q …/2511.11646/claim-ledger.json                      → 0e956f7eaa41cab09b52e0d7eeacd7f8
$ md5 -q …/2511.11646/verification_report.md                 → 15671615ee8d9ef5f8b3576045e8c002   # 我 Q7 读的是 89909787
$ md5 -q …/2511.11646/seed_robustness.md                     → 72b6978e5e5f79709b9ef7acd8709e3f   # 我 Q7 读的是 e87cacce
$ md5 -q …/2511.11646/extract.txt                            → d985cfd5f483b9bb55d867f79dc32147   # 全程未变，Q6 结论不受影响
```

含义要分开说：**Q6（台账 vs 论文原文）的所有判定仍然有效**，因为它们的锚点 `extract.txt` 与 `paper.pdf` 我两次核对都没变；**Q1–Q5、Q7、Q8 与整张缺陷表只对我实际跑过命令的那三个哈希有效**（P=`4b7a4514`、C=`1ede73af`、以及仅做过 pin 的 `8371d3d0`）。`verification_report.md` / `seed_robustness.md` 现在也处于「我读过的版本已被替换」的状态，因此 B7（回执过期）这一条在新版本上是否仍成立，**我没有测过，不作断言**。
