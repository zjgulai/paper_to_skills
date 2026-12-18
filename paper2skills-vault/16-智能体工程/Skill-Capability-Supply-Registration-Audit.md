---
title: Capability Supply Registration Audit — 能力供给与登记审计
doc_type: knowledge
module: 16-智能体工程
topic: capability-supply-registration-audit
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2607.01136
expert_seats: [MGT-003, AGT-047, AGT-050]
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Capability Supply Registration Audit — 能力供给与登记审计

> **论文**：Skills Are Not Islands: Measuring Dependency and Risk in Agent Skill Supply Chains（arXiv:2607.01136v1，cs.SE，2026-07-01；Peking University + Zhongguancun Laboratory；正文未标 venue、未给复现包 URL，**不声称录用与可复现**）
> **arXiv**：2607.01136 | **桥梁**：16-智能体工程 ↔ 10-MAS ↔ 21-合规决策 | **画布机制**：`CVS-02 知识与Skill供应` | **席位**：`MGT-003`, `AGT-047`, `AGT-050`（能力登记与供给审计 P0 槽，本轮只交方法半件）
> **反直觉来源**：登记面齐全不代表治理面存在——front matter 存在率 99.55%、name 99.49%，依赖声明字段却只有 1.40%，而实测 >30% 的 skill 真带依赖；把现成 SBOM 工具套上去 overall F1 只有 0.18–0.25，等于没测。
> **业务桥**：母婴出海的 agent 岗位同时挂 skill、package、MCP 三条通道，注册表登记的是允许挂什么，运行时实际挂什么是图闭包；出事后要回答的是谁授权了它碰订单数据。
> 卡内百分比与规模数字均出自该论文（§号/表号就地标注），限定为**公开 GitHub 快照**；阈值与容差是业务假设。

## ① 算法原理

**实证锚点**：SkillsMP 2026-06-06 快照列 1,640,440 条、取回 1,434,046 条（87.4%），仅覆盖公开 GitHub skill `[§V.A]`。激活字段齐全而治理字段空心：front matter 99.55%、name 99.49%，license 仅 11.25%、version 20.12%、依赖声明 1.40% vs 实装 >30%，作者判定 "The contrast is structural rather than incidental" `[§V.B]`。套 SBOM 工具测不出（五款 F1 0.18–0.25），面向 skill 的 SDA 才 0.95 `[Table II]`。

**核心思想**：依赖 "implicitly scattered across metadata, instructions, and scripts" `[§I]`，所以登记事实是图节点属性——核验只能从工件重建实装图、与登记面对齐，**差值即 finding**；本卡不判"该不该挂"。

**四条机制**：
1. 身份优先级链 name → repository → path → owner → stars，前项强于后项；缺 repo/path 佐证者 "retained as an annotation"，**annotation 不进 finding 计数** `[§III.D]`。
2. 主键不可用名字：58.73% skill 重名，其中 88.76% 跨仓库、99.31% 哈希不同（同名不同体）`[§V.B]`，0.52% 同哈希仅标记不合并 `[§V.A]`；主键取 (repository, path, content-hash)。
3. 四列差值：声明 / 实测 / 继承 / 放大，阈值取分位数——放大 p50 0.5、p99 130.5×、包最大 1,754×（`windows-95-web-designer` 零包声明导入 1,754 包，645×）；hidden inventory 22.42%，npm 71.87% / PyPI 73.33% 靠继承 `[Table V/§V.C]`。
4. 审计单元是簇：30.41% root 含环 `[§V.C]`、visited 集合截断 `[§III.D]`、service 不传递展开 `[§III.D]`；深度上限（基准 5 层）与 MCP 配额单列是业务假设。

**七维登记事实一致性（本卡口径）**：name / repository / path / version / license / 依赖声明 / content-hash 逐维比对两面。口径对齐（X4 已收口）：本卡"七维"是**论文侧登记事实字段**；DUTY-AGT-047-01 五项（连接器能力清单、字段/动作 Schema、读写风险分级、凭据类型、测试 fixture）是**席位侧交付件**，两层口径不互斥——七维比对结果映射进 DUTY-AGT-047-01 时，字段类（name/repository/path/version/依赖声明/content-hash）归"字段/动作 Schema + 能力清单"，license 与凭据类型归"凭据类型"，无需逐维对齐。

**证据边界**：本卡只交付方法半件。D-60 §3 原始证据与 Sage fixture 前置未解除——配额运行日志、RoleReleaseBundle / Quarantined 授权记录论文一概没有，接口留给 [[Skill-RoleReleaseBundle-Seven-State-Gate]]（W1-31）；SDA 无复现包 URL，代码按机制自写。本卡不表示席位已胜任或 P0 缺口已闭合，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：客服分诊角色的 MCP 权限面从未登记

- **业务问题**：注册表登记的是允许挂什么，运行时实际挂什么是图闭包。客服分诊角色只登记三条 skill，实际闭包经两层复用挂上一个从未点名的 GitHub 类 MCP 服务（论文单例 "activator-authoring-cli inherits GitHub repository authority through a two-layer dependency path … without ever naming the GitHub MCP server itself"），退货纠纷时答不出是谁授权的。
- **预期产出**：三通道差值表 + 每条 finding 的证据等级与证据位置 + 入口 skill 到簇闭包的展开清单；service 通道单列，不进配额放大。
- **三轨验证**：成本是一次全量静态重建扫描；合规上把"没登记"从静默通过改成可追溯到证据位置的显式 finding；风险是论文只测公开 GitHub 快照，母婴企业内网 registry 的重名率需自建 fixture 才能定阈值。

### 场景2：选品扫描角色的同名不同体与未钉版本

- **业务问题**：选品角色引用的抓取 skill 在两个仓库同名，登记按名字命中了另一份（重名中 99.31% 内容哈希不同），A 仓的审计结论被套到 B 仓；同一角色的安装指令未钉版本，正是论文 axios 事件的根因 "install instructions without version pinning"。
- **预期产出**：主键改为 (repository, path, content-hash)，重名只标记不合并；lockfile 式记录精确版本、来源仓库与路径，使下游可复现依赖图并审计继承风险。
- **三轨验证**：成本是登记、重建、运行时三方清单的核对工时；合规上避免同名不同体造成误放行；风险是私有仓库取不到内容哈希时该条只能降级 annotation，不得计入 finding 上报。

## ③ 代码模板
```python
# 能力供给登记审计：证据分级 + 登记vs实装差值 + 簇闭包上限（arXiv:2607.01136 §III.D/§V.B/§V.C）
FIELDS = ["name", "repository", "path", "owner", "stars"]   # §III.D 身份优先级链，前项强于后项
STRONG = ("repository", "path")    # 业务假设：缺此二者只有 name 级证据，降级 annotation
CHANNELS = ("skill", "package", "service")

def corroboration(fields):    # §III.D 佐证强度 = 优先级链上命中的身份字段数，越多越强
    return sum(1 for f in FIELDS if f in fields)

def grade(fields):    # §III.D：有 repo/path 佐证才算 finding，否则留 annotation 且不进 finding 计数
    return "finding" if "name" in fields and any(f in fields for f in STRONG) else "annotation"

def amplification(direct, transitive):    # direct=0 即论文 windows-95-web-designer 的零包声明形态
    return float("inf") if direct == 0 else transitive / direct

def q(vals, p):    # 阈值取分位数：论文 p50 0.5 与 p99 130.5 差 261 倍，均值会抹平尾部
    return sorted(vals)[min(len(vals) - 1, int(round(p * (len(vals) - 1))))]

def diff_registry(registry, recovered):
    """四列差值表：登记面 declared 集 vs 从工件重建的实装集，按三通道分列（§V.B-C）。"""
    rows = {}
    for ch in CHANNELS:
        declared = {k for k, (c, dec) in registry.items() if c == ch and dec}
        actual = {k: fl for k, (c, fl) in recovered.items() if c == ch}
        hidden = [{"id": k, "rank": corroboration(actual[k]), "grade": grade(actual[k])}
                  for k in sorted(set(actual) - declared)]   # 实装未登记 = 核心 finding 类
        rows[ch] = {"declared": len(declared), "actual": len(actual), "hidden": hidden,
                    "ghost": sorted(declared - set(actual)),  # 登记未实装 = 回写清理项
                    "findings": sum(1 for h in hidden if h["grade"] == "finding")}
    return rows

def cluster_closure(root, edges, max_depth=5):
    """递归展开：visited 截断环（30.41% root 含环）；service 通道不传递展开，配额口径单列。"""
    seen, stack, out = set(), [(root, 0)], set()
    while stack:
        node, depth = stack.pop()
        if node in seen or depth > max_depth:
            continue
        seen.add(node)
        for nxt, kind in sorted(edges.get(node, [])):
            out.add((nxt, kind))
            if kind != "service":
                stack.append((nxt, depth + 1))
    return sorted(out), len(seen)

REGISTRY = {"s1": ("package", True), "s2": ("package", False), "s3": ("service", True),
            "s4": ("package", True), "s5": ("package", False), "s7": ("skill", True)}
RECOVERED = {"s1": ("package", ("name", "repository", "path")), "s2": ("package", ("name",)),
             "s3": ("service", ("name", "repository")), "s4": ("package", ("name", "repository", "path")),
             "s5": ("package", ("name", "repository", "path"))}
EDGES = {"r1": [("s1", "package"), ("s2", "package"), ("s3", "service"), ("s5", "package")],
         "s5": [("s4", "package")], "s4": [("s5", "package")], "s3": [("s9", "package")]}
d = diff_registry(REGISTRY, RECOVERED)
assert [h["id"] for h in d["package"]["hidden"]] == ["s2", "s5"]
assert [h["grade"] for h in d["package"]["hidden"]] == ["annotation", "finding"]   # 两分支：弱证据不进计数
assert [h["rank"] for h in d["package"]["hidden"]] == [1, 3]                       # 方向：仅 name 级最弱
assert d["package"]["findings"] == 1 and d["service"]["findings"] == 0
assert d["skill"]["actual"] == 0 and d["skill"]["ghost"] == ["s7"]                 # 登记未实装走 ghost 一侧
nodes, visited = cluster_closure("r1", EDGES, max_depth=5)
assert ("s4", "package") in nodes and ("s9", "package") not in nodes and visited == 5   # 环截断+service不传递
shallow, visited0 = cluster_closure("r1", EDGES, max_depth=0)
assert len(shallow) == 4 and visited0 == 1                                          # 深度上限另一侧分支
amp = [amplification(2, 1), amplification(1, 26), amplification(2, 261)]
assert amp == [0.5, 26.0, 130.5] and q(amp, 0.50) == 26.0 and q(amp, 0.99) == 130.5
assert sum(amp) / len(amp) < q(amp, 0.99) and amplification(0, 1754) == float("inf")   # 零声明根须单独上报
assert corroboration(("owner",)) == 1 < corroboration(("name", "repository", "path")) == 3  # 佐证越多越强
print(f"package hidden={[(h['id'], h['grade']) for h in d['package']['hidden']]} findings={d['package']['findings']}")
print(f"closure={len(nodes)} amp p50={q(amp,0.5)} p99={q(amp,0.99)} registry_gap_not_compliance_verdict")
print("[✓] 能力供给登记审计自检通过")
```

`PYTHONHASHSEED=1/7/42 python3 -W error` 三跑全绿、输出一致；产出是差值表与分级计数，不是合规判定。

## ④ 技能关联

- **划接口（发布态机）**：[[Skill-RoleReleaseBundle-Seven-State-Gate]] 管 Draft→Production→Quarantined 的放行与隔离；本卡只供"登记与实装是否一致"的重建件，放行判定与配额日志不在本卡证据面内。
- **前置/互补（授权应然）**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]、[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]、[[Skill-Least-Privilege-Action-Authorization-Gate]] 判"该不该挂"，本卡判"挂没挂"；缺本卡的实装侧证据时上述门禁只能按登记面自证。
- **前置/互补（描述与委托层）**：[[Skill-Tool-Description-Audit]] 审工具描述质量不审挂载事实；[[Skill-Dual-Track-Delegation-Boundary-Audit]]、[[Skill-Progent-Privilege-Control]] 管委托与权限边界，与本卡簇闭包互补。
- **延伸（状态机与合同分工）**：[[Skill-Capability-Lifecycle-Drift-Audit-State-Machine]] 管运行期漂移、本卡管发布前登记一致性；[[Skill-CRM-Stateful-Execution-Contract-Bench]] 消费本卡重建的实装图作审计输入。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：产出是 hidden / ghost 差值表与复核清单，主要价值是可核验性而非省人工——把"我们只挂了登记过的东西"变成可复算差值表，为 21 域授权台账与 10-MAS 发布门禁供实装侧输入。按论文继承率外推，一个 200 角色的岗位包若 >30% 带依赖、其中 22.42% 的依赖型 skill 只经复用继承获得包 `[§V.C]`，则需人工复核的是继承项集合而非全量登记面（业务假设）；npm 71.87% 属包暴露口径，与 >30% 分母不同不可相乘；避免一次未登记的 MCP 权限面触达订单或退款接口，其损失以资金与账号封禁计，足以覆盖一次全量重建扫描的成本（业务假设）。
- **实施难度**：⭐⭐⭐⭐☆；算法不是瓶颈，瓶颈是企业 registry 的三通道重建（内网 skill 仓库、包镜像、MCP 授权面）与哈希可得性——取不到哈希的条目按本卡规则只能停在 annotation。
- **优先级**：⭐⭐⭐⭐☆；agent 直接触达订单、资金、清关资料或客服承诺的岗位优先接入，纯文案生成类角色可后置。
- **证据边界（同 ①）**：本卡只交付方法半件，上表收益全为业务假设。D-60 §3 原始证据与 Sage fixture 前置未解除，卡内 `STRONG`、`max_depth` 与放大率容差需在企业侧快照上重定；本卡不表示 MGT-003 / AGT-047 / AGT-050 席位已胜任，也不表示该 P0 缺口已闭合，不得以卡片数量占位。
