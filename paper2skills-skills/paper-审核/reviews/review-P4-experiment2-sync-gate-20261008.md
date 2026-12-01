# P4 实验② 同步放行门（最终窄门）· 2026-10-08

**范围**：只回答一个问题——`Skill-Product-Line-Extension-What-If-Simulation`（卡片 A）与
`Skill-Brand-Equity-Vertical-Integration-Boundary`（卡片 B）能否同步到已发布站点。
**不重设计、不提风格建议、不开新战线。**

## 结论前置

**审计作废。** STEP 0 首次取哈希时 7 份产物全部与预期一致，我据此开始逐条核验；
但在核验过程中**另一个进程改写了其中 4 份**（卡片 A 本体、卡片 A 的 verification_report.md、
两份 claim-ledger.json、seed_robustness.md）。协议明文：「a concurrent writer would invalidate the audit」。
因此我对卡片 A 的全部读数（A1–A8、C1–C5 的 A 侧）都取自**已被替换的字节**，不可作为放行依据。
按协议在 STEP 0 失效处停止，未执行 A8 台账校验与 B1–B6 全部条目。

---

## STEP 0 · 取钉（原始输出）

### 第一次（18:24:59 +0800）——7/7 与预期一致

```
$ cd /Users/pray/project/paper_to_skills && md5 -q archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md \
  archive/p47-audit-blocked/Skill-Brand-Equity-Vertical-Integration-Boundary.md \
  paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json \
  paper2skills-vault/papers/04-供应链/2508.06824/claim-ledger.json \
  paper2skills-vault/papers/04-供应链/2511.11646/verification_report.md \
  paper2skills-vault/papers/04-供应链/2511.11646/seed_robustness.md \
  paper2skills-vault/papers/04-供应链/2508.06824/verification_report.md
6b697bc4a3e4a865555b90f8151b8bb5
00f9b07308e8dc82f171b8454726527b
24f3b9416db6a76cfab059049d649d6a
d78fe9aa615e63c0be7d314189fc0dc2
0583deb5de7e35c0b19e9ca9d06e612e
d2a77e6dde25706dce284ac3f5436a35
214c610c288f1e3629b9770e8649b452
```

### 取钉时刻的 mtime（全部早于取钉，当时无并发迹象）

```
$ date -u '+now_utc=%Y-%m-%dT%H:%M:%SZ'   ->  now_utc=2026-10-08T10:24:59Z   （本地 18:24:59 +0800）
$ stat -f '%N mtime=%Sm' ...
archive/.../Skill-Product-Line-Extension-What-If-Simulation.md        mtime=2026-10-08T18:20:58
archive/.../Skill-Brand-Equity-Vertical-Integration-Boundary.md        mtime=2026-10-08T17:57:41
papers/04-供应链/2511.11646/claim-ledger.json                          mtime=2026-10-08T18:21:04
papers/04-供应链/2508.06824/claim-ledger.json                          mtime=2026-10-08T18:21:04
papers/04-供应链/2511.11646/verification_report.md                     mtime=2026-10-08T18:20:59
papers/04-供应链/2511.11646/seed_robustness.md                         mtime=2026-10-08T18:21:04
papers/04-供应链/2508.06824/verification_report.md                     mtime=2026-10-08T17:57:52
```

### 第二次（18:25:07，紧接取钉）——仍 7/7 一致

```
$ date '+now_local=%Y-%m-%dT%H:%M:%S%z'  ->  now_local=2026-10-08T18:25:07+0800
$ md5 -q <同上 7 份>
6b697bc4a3e4a865555b90f8151b8bb5
00f9b07308e8dc82f171b8454726527b
24f3b9416db6a76cfab059049d649d6a
d78fe9aa615e63c0be7d314189fc0dc2
0583deb5de7e35c0b19e9ca9d06e612e
d2a77e6dde25706dce284ac3f5436a35
214c610c288f1e3629b9770e8649b452
```

### 第三次（18:31:21）——**4 份已变**

```
$ date '+now_local=%Y-%m-%dT%H:%M:%S%z'  ->  now_local=2026-10-08T18:31:21+0800
$ md5 -q <同上 7 份>
cb2e1b39e805407cfd8b55c7f4994d80     ← 卡片 A，原 6b697bc4a3e4a865555b90f8151b8bb5  ✗
00f9b07308e8dc82f171b8454726527b     卡片 B 不变
20564488eac36c67f4053b270b9fdf48     ← 台账 A，原 24f3b9416db6a76cfab059049d649d6a  ✗
d78fe9aa615e63c0be7d314189fc0dc2     台账 B 不变
bab8480cc4eba020ff4563a1202f9944     ← 回执 A，原 0583deb5de7e35c0b19e9ca9d06e612e  ✗
85cbf27c1197c08cf12b2fba4d76eb59     ← 种子回执，原 d2a77e6dde25706dce284ac3f5436a35 ✗
214c610c288f1e3629b9770e8649b452     回执 B 不变
```

### 改写时间落在我的审计窗口之内

```
$ find archive/p47-audit-blocked paper2skills-vault/papers/04-供应链/2511.11646 \
       paper2skills-vault/papers/04-供应链/2508.06824 -type f -newermt '2026-10-08 18:24' \
       -exec stat -f '%Sm %N' -t '%H:%M:%S' {} \; | sort
18:25:48 paper2skills-vault/papers/04-供应链/2511.11646/verification_report.md
18:26:26 archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md
18:26:34 paper2skills-vault/papers/04-供应链/2508.06824/claim-ledger.json
18:26:34 paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json
18:26:34 paper2skills-vault/papers/04-供应链/2511.11646/seed_robustness.md
```

写入方其时已停（18:31:49 与 18:34:28 两轮取哈希均一致），但**已被替换的字节正是我 STEP 0 钉住的那份**，
审计对象已不是我承诺核验的那份。

补一条同向证据：本窗口内被改动的文件不止那 4 份，`artifacts/` 下也有一份同期写入——

```
$ find . -type f -newermt '2026-10-08 18:20' -not -name '._*'
./artifacts/p4-round5-adjudication-2026-10-08.json                                            ← 非取钉清单，同期被写
./archive/p47-audit-blocked/Skill-Product-Line-Extension-What-If-Simulation.md                ← 取钉后变更
./paper2skills-vault/papers/04-供应链/2511.11646/seed_robustness.md                                   ← 取钉后变更
./paper2skills-vault/papers/04-供应链/2511.11646/claim-ledger.json                                      ← 取钉后变更
./paper2skills-vault/papers/04-供应链/2511.11646/verification_report.md                                 ← 取钉后变更
./paper2skills-vault/papers/04-供应链/2508.06824/claim-ledger.json                                      ← 取钉后变更
./paper2skills-skills/paper-审核/reviews/review-P4-experiment2-sync-gate-20261008.md                    ← 本报告（本轮唯一写入）
```

即写入方当时正在整批收尾这一轮修复，卡片 A 只是它改动面上的一份。（本报告除外，本轮我在仓库内只写这一份文件。）

### 漂移不是 formatting 漂移：改的正是 A6/A7 的证据区

卡片 A 的 ③ 在**ρ 网格密度打印那一段**被改写（左＝我审计的字节，右＝现盘上字节）：

```
$ diff -u /tmp/_gate_A.py /tmp/_gate_A_new.py
@@ -470,16 +470,16 @@
-    _counts = {}
+    _counts, _who = {}, {}
         for _a, _z in itertools.combinations(ok, 2):
-                _nb += 1
-        _counts[_n] = _nb
-    print("  上一条判数还依赖 ρ 网格密度（**本种子读数**）：%s（档数 → 判为不可分的对数）"
-          % "，".join("%d 档 %d 对" % (_k, _counts[_k]) for _k in sorted(_counts)))
+                _bad.append("%s×%s" % (...))
+        _counts[_n], _who[_n] = len(_bad), _bad
+    print("  上一条判数还依赖 ρ 网格密度（**本种子读数**）：%s（档数 → 对数 | 名单）"
+          % "；".join("%d 档 %d 对 [%s]" % (_k, _counts[_k], ",".join(_who[_k])) for _k in sorted(_counts)))
```

由改动前后各跑一次（同一 `PYTHONHASHSEED=0`）：

```
旧字节 stdout md5 = 8dc361b6f5e8ad4a2b9e422f77300ef1   （我据以判 A3/A4/A5 的那份）
   第 62 行：  上一条判数还依赖 ρ 网格密度（**本种子读数**）：5 档 2 对，9 档 3 对，21 档 3 对（档数 → 判为不可分的对数）
新字节 stdout md5 = 94aaff16686597270d23753ad18031f6
   第 62 行：  上一条判数还依赖 ρ 网格密度（**本种子读数**）：5 档 2 对 [V5×V2,V5×V3]；9 档 3 对 [V5×V2,V5×V3,V1×V3]；21 档 3 对 [...]（档数 → 对数 | 名单）
```

**这就是并发写入为什么必须让审计作废的具体证据**：我在 18:26 前后读到的 ① 正文（已是新 prose）
写着「③ 逐档打印名单：5 档 [V5×V2, V5×V3]，9/21 档多出 V1×V3」，而当时**可执行的 ③ 还打印不出名单**
（我手上的 out_A.txt 无名单）。我于是同时持有「新断言 + 旧回执」两个快照——
任何一条 A6 结论在这种状态下都不成立，无论方向。作者显然正在补这一处，属**编辑中**，不属**已定稿**。

---

## 逐条判定

| 项 | 判定 | 说明 |
|---|---|---|
| A1 | **无法判定（测量作废）** | 曾在 18:26 前后跑过 `grep -c`，六个值 965/4072/6059/44172/192900/463 全为 0；但该文件在 18:26:26 被改写，且改写点紧邻被测区（无法确认 grep 与写入的先后）。必须对新字节重跑。 |
| A2 | **无法判定（测量作废）** | 旧字节 ③ 第 425–427 行确为逐次抽样先折算再取分位（`b = boot_g*(1-rho*boot_o)*margin; band[rho]=(p5(b)-model_band, p95(b)+model_band)`），与 ⑤ 式一致；且 `14227*(1-0.9322)=964.6`、`16453*(1-0.7525)=4072.1` 说明**被禁止的旧式才会复算出那两个撤回点**，新式在 ρ=1 给 907/3681。结论方向是对的，但它建立在已被替换的字节上，且 verification_report.md 同步变过（C2 未做）。 |
| A3 | **无法判定（测量作废）** | 旧 stdout 第 49–53 行确有「自助宽度 / 留出宽度贡献 / 合计」分列（V1 522+78=600）。新 stdout 未取。 |
| A4 | **无法判定（测量作废）** | 旧 stdout 第 78–79 行 CROWD_OUT = V5、V2；第 71 行合计 18960 标「超预算，不可行」；⑤ 明写「不是 V1——V1 属于被推荐的组合」。新 stdout 未取。 |
| A5 | **无法判定（测量作废）** | 旧 stdout 计得：CROWD_OUT 2、NOT_DISTINGUISHABLE 2、带 PRICE_BAND_CONFLICT 的**候选** 3（V1 为 `CANNIBALISATION_DOMINANT/PRICE_BAND_CONFLICT` 同行双码，按候选数不按独立 token 数）。与 ⑤ 逐项相符；① 未见冲突计数。新 stdout 未取。 |
| A6 | **无法判定（测量作废 + 证据文件已变）** | seed_robustness.md 在 18:26:34 被整体替换。**我用旧字节重跑六个种子得到的读数（rho0=0 / grid5=2 / grid21=3 for seed=20261008 等）已不可复用于新回执**。另：(c) 项我用插桩副本实测「析取规则在 5 档/9 档/21 档/201 档网格上均判 0 对，ρ=0 单档亦 0 对」，即 ③ 的 `_dis` 虽在 201 档细网格上算，但与 5 档合取并提时数值不受网格影响——此点仍需在稳定字节上重取。 |
| A7 | **无法判定（测量作废）** | 旧字节 32 条 assert 中无「跨嵌套 ρ 网格比不可分对数」型定理断言；但 `assert len({p[1] for p in picks.values()}) >= 2` 被前一条 `assert picks[1.0][1] != picks[0.0][1]` 逻辑蕴含（纯装饰），`assert all(v >= 1 ...)` 与 `assert n_not >= 1` 同义重复，`assert v1["band"]... 单调` 由 `boot_o ≥ 0, margin > 0` 结构性近似恒真。断言总数与被改文件绑定，需重取。 |
| A8 | **未执行** | 台账 A 于 18:26:34 被改写，取钉后变更，`validate_ledger` 三态校验与两处 locator（extract.txt:28、Table 2 的 0.764 属 256 维还是 512 维）均未跑。**不得引用上一轮任何人关于此的结论。** |
| B1–B6 | **未执行** | 协议在 STEP 0 失效处停止。注：卡片 B 与回执 B 三份产物**全程字节未变**（台账 B 被原地重写但 md5 相同，见缺陷表 S0），单独看是可审的，但本门是**两张卡一起放行**，A 侧不可钉住即整体不能出通过性结论。 |
| C1 | **无法判定（A 侧作废）/ B 侧读数存在但未经完整核验** | 旧字节 A：655 行 / 32 assert，seed 0/1/7 全 rc=0、stdout 6497 字符、md5 `8dc361b6f5e8ad4a2b9e422f77300ef1`、`[✓]` 在执行块内。B：**386 行 / 25 assert**，seed 0/1/7 全 rc=0、stdout 3674 字符、md5 `ed31554681b69e8347baeb9fd643868c`、marker True、stderr 空——**且 B 的字节至今与 STEP 0 相同**，这一条仍有效：见下。 |
| C2 | **未执行** | 未做「回执 stdout 与新跑逐字节相同」比对；且 verification_report(A)/seed_robustness 已变，任何旧比对作废。 |
| C3 / C4 / C5 | **未执行** | 结构、`[[wikilink]]` 解析、以及「两卡不在 playbook/ 与两份 config 内」均未取数。C5 属放行前的硬前提（确认是**新增页**而非改动已发布页），重跑时必须做。 |

卡片 B 三份产物在全部三次取钉中一致（唯一仍然有效的正面读数）：

```
$ md5 -q archive/p47-audit-blocked/Skill-Brand-Equity-Vertical-Integration-Boundary.md \
    paper2skills-vault/papers/04-供应链/2508.06824/claim-ledger.json \
    paper2skills-vault/papers/04-供应链/2508.06824/verification_report.md
00f9b07308e8dc82f171b8454726527b
d78fe9aa615e63c0be7d314189fc0dc2
214c610c288f1e3629b9770e8649b452
```

---

## 关于「上一轮三项误报」

本轮**没有**得出任何一项「上一轮审核误报」的结论。要判误报，必须先有一份能钉住的
卡片与回执；现在 A 侧的卡片、回执、台账三件都在我读后被改，
「误报」与「确实改了」这两种解释在数据上分不开。这不是保留意见，是**测量条件不满足**。

---

## 缺陷表（仅列阻断同步的项）

| 编号 | 缺陷 | 证据 | 为什么阻断 |
|---|---|---|---|
| S0 | 审计窗口内发生并发写入：STEP 0 钉住的 7 份产物中 **4 份内容被替换**（卡片 A、台账 A `2511.11646/claim-ledger.json`、回执 A `2511.11646/verification_report.md`、`seed_robustness.md`），另 **1 份被原地重写但字节相同**（台账 B `2508.06824/claim-ledger.json`，mtime 18:26:34 而 md5 仍 `d78fe9aa…`），写入时间在 18:25:48–18:26:34 | 本文三次 `md5 -q` 对照 + `find -newermt '2026-10-08 18:24'` 输出；`diff -u` 显示改动落在 A6/A7 证据区，改前后 stdout md5 由 `8dc361b6…` 变为 `94aaff16…` | 放行结论必须绑定一份不可变字节。当前盘上内容 ≠ 被审内容，且被审内容与内容修订发生在同一批次，任何「通过」都是对未落地文本背书。协议本身规定：取钉不一致即 `无法判定` 并停止。 |

**非阻断（如实记录，不计入放行理由）**：① ⑤ 首行 markdown 粗体标记错位（`…的定值）**被拦候选省下的首单 = Σ（MOQ × 单件成本）**` 缺前导 `**`）；② ③ 的析取计数 `_dis` 在 201 档细网格上计算，而与其并陈的合取数是 5 档，措辞「同一批区间只换规则」在网格维度上不完全对齐——我实测该两值在 5/9/21/201 档同为 0，数字无影响，属表达精度问题。

---

## 重跑前提（给下一次，不是本轮结论的一部分）

1. 作者确认卡片 A 及其台账/回执/seed_robustness **定稿并停止写入**，由单一进程一次取钉、一次跑完；
2. 取钉后立即做 C5（`grep -c` 于 `playbook/`、`config/skill_biz_map.yaml`、`config/skill_ps_override.yaml` 均须为 0），确认是新增页；
3. A1–A8 与 B1–B6 全部对新字节重取，A8/B3/B6 的 `validate_ledger` 三态与 Table 2 列配对不得沿用本轮任何中间读数。

---

不可同步（S0）
