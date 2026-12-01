# p19 卡侧 ③ 修复 · agent 作业说明（2026-10-03）

**仓库**：`/Users/pray/project/paper_to_skills`。**这里不是 git 工作树**，没有版本回滚网 → 改每张卡之前必须先把它复制进自己的备份目录。

## 目标

把分配给你的卡片 ③ 代码模板改成**真的能跑通**。"跑通"由量尺判定，不由你看代码判断。

## 量尺（唯一验收口径）

```bash
cd /Users/pray/project/paper_to_skills
python3 -u /tmp/sweep_v4.py --cards Skill-X,Skill-Y     # 复现/确认失败与报错类型
python3 -u /tmp/verify_v2.py archive/p19-2nd-<TAG>/before <TAG>   # 验收你改过的那一批
```

`verify_v2.py` 做的事：用**站点自己的**抽取器（`build_playbook.section_map` + `_extract_first_code_block`，规则含"闭栏必须裸写、反引号数 ≥ 开栏"）取 ③ 的第一个代码块，在仓库根目录、`PYTHONPATH=仓库根` 下连跑两遍，要求
① 退出码 0；② stdout 含 `[✓]`；③ 两遍最后一行输出一致（防未播种随机）；④ `## ①..## ⑤` 五个标题都在代码围栏之外且齐全；⑤ 与备份相比**确实改动了**（没改动会被标 `·未改动`）。

**不要**自己写 `re.search(r"```python ...")` 之类的探针当判据 —— 全卡第一个 python 块和站点抽到的那一块**不是同一个东西**，这个差异已经在本仓库骗过一次"修好了"的结论。

## 每张卡的流程

1. `mkdir -p archive/p19-2nd-<TAG>/before && cp "<卡片完整路径>" archive/p19-2nd-<TAG>/before/`
2. 跑 `sweep_v4.py --cards <该卡>` 复现失败（先看见失败再动手）。
3. **判属于哪一类，再决定改什么**：
   - **① 实现错** —— 逻辑/数值/边界写错。改实现。
   - **② 夹具与正文口径矛盾** —— 正文写的阈值/规则让断言在该夹具下永不成立。改夹具，并在代码注释或 ② 里写清依据来自正文哪一句。
   - **③ 断言前提本身不可能成立** —— 原来的提问在数学上就不可能对。把断言换成一个**真的成立且有业务意义**的命题，并在 ② 或 ③ 说明为什么原提问不成立。
   - **④ 引用了不存在的模块**（`from model import ...`、`paper2skills_code`、`mas`、`cultural_adaptation`、`tool_auto_discovery`、`llm_agent_engineering` 等）—— 把所需实现**内联进卡片**，只允许 stdlib / numpy / pandas / scipy / scikit-learn / networkx / torch。没装 statsmodels、econml、xgboost、matplotlib、PIL、shap、optuna、openai、torch_geometric、librosa、prophet、causalml，**不要**用它们。
4. **编辑与执行分两次调用**：同一条命令里刚改完就跑，会读到旧字节码或给出错位行号。
5. 逐卡把结论写进 `artifacts/p19-2nd-<TAG>-report.json`：
   `{"tag": "<TAG>", "cards": [{"card","path","cause":"实现错|夹具矛盾|断言前提不成立|引用不存在模块|需人工","what_changed","final_last_line","runs_identical","verdict":"通过|失败|需人工"}]}`

## 硬约束（违反等于白做）

- **不许** `try/except ImportError` 兜底；**不许**造假 stub 类/假数据管线；**不许**注释掉断言、把阈值改小到能过、删掉 `[✓]`、或把断言换成 `assert True`。
- 修不好就 `verdict="需人工"`，并附上你实测到的报错原文。**假绿比红更糟**。
- **关键数字必须出现在 ①**（页面整节渲染 ①；② 只取前 8 个 bullet + 3 段；卡片顶部 blockquote 完全不投影）。改了代码里的数字，要同步 ① 里的数字，并且只写你真的跑出来的值。
- `[✓] …… 测试通过` 必须在**被执行的那一段**（= 站点抽到的第一个块）末尾。放在第二个块里 = 伪造标记。
- 正文反引号里出现的状态码/函数名，必须在代码块里真实存在（有门禁按这个交叉核对）。反过来，代码里新增的关键分支名也应写进 ①/②。
- 中文正文里别嵌 ASCII 双引号（会让内联 Python 反复 SyntaxError）→ 用「」。写完 python 先 `python3 -c "import ast;ast.parse(open('文件').read())"`。
- 只改分配给你的卡片。**不要**改 `config/`、`playbook/`、`AGENTS.md`；**不要**跑 `build_playbook.py` 或 `validate_taxonomy_assets.py`（主 agent 统一跑，并发会互相损坏）。
- 若发现你负责的某张卡与库里另一张卡是**改名重复**（例如 `Skill-A-Foo-Bar` 与 `Skill-Bar-Foo-A`），**停下来在报告里标注 `duplicate_pair_suspected`**，不要自行合并、归档或删除任何一张。
- 工具输出被截断或为空 ≠ 命令执行了。每次写盘后用单独一次调用回读确认内容真的变了。
- 预算有限：**只做分配给你的卡**，逐卡推进，不要扩展调查别的卡或跑全库。优先保证"每张要么真跑通、要么如实标需人工"。
