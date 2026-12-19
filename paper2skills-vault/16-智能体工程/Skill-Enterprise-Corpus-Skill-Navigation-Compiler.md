---
title: Enterprise Corpus Skill Navigation Compiler — 企业语料到可导航 Skill 编译器
doc_type: knowledge
module: 16-智能体工程
topic: enterprise-corpus-navigation-compiler
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2604.14572
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-047
---

# Skill Card: Enterprise Corpus Skill Navigation Compiler — 企业语料到可导航 Skill 编译器

> **论文**：Corpus2Skill: Distilling Enterprise Knowledge into Navigable Agent Skills for QA and RAG (2026)
> **arXiv**：2604.14572 | **桥梁**: 16-智能体工程 ↔ 08-知识图谱 | **画布机制**: `C-051 知识维护 / C-053 制作支持` | **席位**: `AGT-048`, `AGT-047`
> **反直觉来源**：论文反直觉点在于：对边界清晰的企业语料，先离线编译成层级 skill directory，往往比把全部文档交给向量检索更能告诉 Agent 还有哪些分支没有看过。
> **业务桥**：把客服 SOP、平台政策、产品 FAQ 和运营 playbook 编译成可导航目录，让 Agent 从总览逐层下钻，而不是一次性盲搜。

---

## ① 算法原理

### 核心思想

离线 compiler 将企业 corpus 蒸馏为层级目录：根 INDEX 提供 bird's-eye view，每个 skill directory 含摘要、边界、子目录和文档指针；serve-time agent 按 query 打分、下钻、读取、必要时 backtrack。

### 数学直觉

导航不是最大化单次相似度，而是选择路径 `path* = argmax Σ relevance(node,query) - cost(depth)`。若子节点最高分低于父节点阈值，agent 必须 backtrack，避免在错误分支中持续深挖。

### 关键假设与迁移

- 语料应有相对清晰边界和稳定主题结构，不适合无限开放网页。
- 目录摘要必须定期随源文档重编译，否则会形成陈旧导航。
- 编译产物是导航索引，不替代源文档证据。

## ② 母婴出海应用案例

### 场景1：母婴客服知识库导航

- **业务问题**：客服 Agent 查询 `安全座椅安装异议` 时，应先进入产品 FAQ，再下钻安装/售后，而不是混入物流政策。
- **预期产出**：输出导航路径、命中 skill directory、backtrack 理由和源文档列表。
- **三轨验证**：成本是离线编译与目录维护；合规上避免引用错误政策；风险是主题边界差时导航路径漂移。

### 场景2：平台政策变更应急查询

- **业务问题**：当 Amazon 类目规则更新，运营需要迅速定位受影响 SOP 与Listing要求。
- **预期产出**：编译器按政策和产品线重建子目录，Agent 可追溯路径。
- **三轨验证**：成本是重建调度；合规上减少过期政策误用；风险是未接入变更事件时目录陈旧。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class SkillNode:
    path: str
    terms: frozenset[str]
    parent: str | None
    docs: tuple[str, ...]

NODES = [
    SkillNode("root", frozenset({"support", "policy", "product", "logistics"}), None, ()),
    SkillNode("root/product", frozenset({"car", "seat", "installation", "harness"}), "root", ("faq-install",)),
    SkillNode("root/policy", frozenset({"amazon", "category", "compliance", "listing"}), "root", ("policy-amazon",)),
    SkillNode("root/logistics", frozenset({"shipping", "tracking", "delay"}), "root", ("sop-logistics",)),
]
def score(node: SkillNode, query: str) -> int:
    return len(node.terms & set(query.lower().split()))
def navigate(query: str, start: str = "root") -> tuple[str, str]:
    current = next(n for n in NODES if n.path == start)
    children = [n for n in NODES if n.parent == current.path]
    if not children:
        return current.path, "leaf"
    best = max(sorted(children, key=lambda n: n.path), key=lambda n: score(n, query))
    if score(best, query) == 0:
        return current.path, "BACKTRACK:no_child_evidence"
    return navigate(query, best.path) if not best.docs else (best.path, "DRILL:" + ",".join(best.docs))

for query, expected in [
    ("car seat installation harness", "root/product"),
    ("amazon listing compliance", "root/policy"),
]:
    path, action = navigate(query)
    assert path == expected, (query, path)
    print(f"{path}: {action}")
print("[✓] 企业语料可导航 Skill 编译器测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-PIKE-RAG-Specialized-Knowledge](../08-知识图谱/Skill-PIKE-RAG-Specialized-Knowledge.md)：提供分层专业知识检索基线。
- **前置/可组合**：[Skill-Knowledge-Graph-for-Skills-Management](../08-知识图谱/Skill-Knowledge-Graph-for-Skills-Management.md)：可把 skill directory 纳入技能图谱管理。
- **前置/可组合**：[Skill-Experience-Candidate-Isolation-Quarantine-Workflow](../08-知识图谱/Skill-Experience-Candidate-Isolation-Quarantine-Workflow.md)：对编译产生的新经验候选先隔离。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若客服 Agent 每次少读 3 篇无关文档，按 500 次/月、每次 1 分钟估算，约节省 8 人时/月；主要收益是减少错误政策引用。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及知识污染、权限、财务或合规红线的场景优先。
