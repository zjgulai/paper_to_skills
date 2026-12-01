# 批 22 · agent 作业说明（2026-10-03 凌晨，H 批 = hash 播种，C 批 = 契约不达标）

**仓库**：`/Users/pray/project/paper_to_skills`。**不是 git 工作树**，改每张卡之前必须先备份进自己的 `before/` 目录。
上一批（批 21）的通用纪律仍然适用：**不许靠削弱断言、降阈值、删标记凑绿；修不好就如实标「需人工」**。

## 量尺（唯一验收口径，与站点同源）

```bash
cd /Users/pray/project/paper_to_skills
python3 -u paper2skills-skills/playbook-generator/scripts/verify_reproducibility.py Skill-A,Skill-B
```

它对每张卡做的事：用**生成器自己的** `section_map` + 围栏抽取取 ③ 的第一个代码块 →
① 若块里还有内建 `hash()` 调用 → 直接判不通过（给出行号）；
② 若块不是合法 Python（首块是 bash/SQL）→ 判不通过；
③ 在仓库根、`PYTHONPATH=仓库根` 下，用 `PYTHONHASHSEED=1 / 7 / 42` 各跑一遍，
**要求三次 stdout 逐字节相同、退出码 0、且 stdout 含 `[✓]`**。

⚠ 不要自己写"跑一遍看有没有报错"当验收——上一批就是靠这个漏掉了 p 值随进程漂移的卡。

## 已注册的判据（改完必须让它归零）

门禁 `card_structure.py` 现在有一道棘轮：**新增**在 ③ 执行块里调用内建 `hash()` 的卡直接 FAIL，
存量 27 张登记在 `config/card_structure_baseline.json`（**这个文件和门禁脚本都不许改**，由主 agent 统一维护）。

## 三类病与对应改法

### H 批：③ 里用 `hash(...)` 当随机源 / 分桶 / 特征位

`hash(str)` 在 CPython 里按进程加盐（`PYTHONHASHSEED`），所以这类卡的"结论"是掷骰子。
**只是把结论变稳还不够**，要按用途分别换：

| 用途 | 换成 |
|---|---|
| 播种（`random.seed(hash(x))`） | `zlib.crc32(x.encode("utf-8"))` 或 `int(hashlib.md5(x.encode()).hexdigest(), 16)` |
| ID → 桶 / 维度（`hash(item) % 4`、`hash(w) % dim`） | 同上取模；若 x 本身有编号就直接用编号 |
| 当成"稳定 ID"输出 | `hashlib.sha1(x.encode()).hexdigest()[:12]`，并说明它只是标识不是隐私脱敏 |

**改完必须重新测数字**：原来 ①/②/⑤ 里写的百分比、p 值、成本节省，很可能只是某次进程里摇出来的数。
把现在稳定跑出来的值写回去；如果稳定之后**结论不再成立**（例如"B 显著更好"变成不显著），
那要按事实改写 ①/②/⑤ 的结论，不许保留原结论再把断言删掉。

### C 批之一：跑通了但**站点抽到的那一段不打印 `[✓]`**

`[✓] …… 测试通过` 必须出现在**被执行的那一段**末尾。上一批常见的假绿是把它印在 ④ 的两行伪代码块里。
- 若那段本来就没有测试：把断言补进那一段（断言要针对 ① 声称的行为，**不许** `assert True`、不许只 print 不断言）；
- 若断言在别的块里：把那一段合并进执行块；
- 若卡片声称的行为代码里根本没有：属上一批的"声明与实现脱节"，要么实现出来，要么标 `需人工`。

### C 批之二：③ 的第一个围栏是 bash，真正的 Python 演示在页面上完全不可见

页面**只渲染 ③ 的第一个代码块**（无行数上限）。所以：
- 把可运行的 Python 演示**放到 ③ 的第一个围栏**；
- 安装命令（`pip install ...`）挪到那段之后、或写进 ② / 正文说明；
- 移动之后按量尺重跑：第一个块必须是合法 Python、跑通、打印 `[✓]`。

## 流程（逐卡）

1. `mkdir -p archive/batch22-<TAG>/before && cp "<卡片路径>" archive/batch22-<TAG>/before/`
2. `python3 -u .../verify_reproducibility.py Skill-X` **先看见它怎么失败**（行号/原因）。
3. 判类 → 改 → **单独一次调用**再跑验收（同一条命令里改完就跑会读到旧字节码）。
4. 写盘后用独立一次 `grep` 回读那一行——**「脚本说自己写入了」不算证据**。
5. 全部做完后跑一次自己那批的验收，把**真实输出**存进 `artifacts/batch22-<TAG>-report.json`：
   `{"tag","cards":[{"card","path","cause":"hash播种|标记不在执行段|首块是bash|需人工","what_changed","seeds_identical","verdict"}]}`

## 硬约束

- 只改分配给你的卡片正文。**不许**改 `config/`（含 `card_structure_baseline.json`）、`playbook/`、`AGENTS.md`、门禁脚本；
  **不许**跑 `build_playbook.py` / `validate_taxonomy_assets.py`（主 agent 统一跑，并发会互相损坏）。
- 允许的第三方库：stdlib / numpy / pandas / scipy / scikit-learn / networkx / torch。
  本机**没装** statsmodels、econml、xgboost、matplotlib、PIL、shap、optuna、openai、torch_geometric、librosa、prophet、causalml。
- 关键数字要写在 **①**（页面整节渲染 ①；② 是截断抽取；卡片顶部 blockquote 完全不投影）。
- 中文正文里不要嵌 ASCII 双引号 → 用「」；写完 python 先 `python3 -c "import ast;ast.parse(open(f).read())"`。
- 若你负责某张卡与库里另一张是改名重复（同义双卡），在报告里标 `duplicate_pair_suspected`，**不要**自行合并或删除。
- 预算有限：只做分配给你的卡，逐卡推进；不跑全库、不扩展调查。
