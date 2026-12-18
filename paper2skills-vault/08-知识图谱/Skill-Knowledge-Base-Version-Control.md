---
title: "Skill: 知识库版本控制系统"
doc_type: knowledge
module: 08-知识图谱
topic: knowledge-base-version-control
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Knowledge Base Version Control — 知识资产的破坏性变更要能被机器判定

> **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应 ↔ C-051 经营知识整理与维护 | **类型**: 治理规则型（非论文萃取）
> **反直觉来源**：知识库出事故不是因为没版本，而是因为**版本号是人类自觉填写的**。
> 真正需要的是能从"改了什么"反推"是否破坏性"，并在还有浮动消费者时**拦住发布**——
> 否则改名只是把一个可见错误变成一百个静默错误。

---

## ① 算法原理

### 分类依据只有一条

不看改了哪个字段名，只看**已发布字段是否可能被消费者碰到**：

```
removed_fields / renamed_fields / type_changed  →  breaking（必须升主版本）
added_fields                                    →  minor（向后兼容，可直接发）
仅取值修正、描述补充                              →  patch
版本号未递增                                      →  直接报错，不允许"先发了再说"
```

### 发布门禁：把责任分清

| 消费者状态 | 破坏性发布时 | 处置 |
|---|---|---|
| 未 pin（浮动） | 会静默吃到新版本 | **阻断发布**，先出迁移清单 |
| pin 到旧主版本线（`1.x`） | 不受影响 | 只登记，等其自行决定升级 |
| pin 到精确版本 | 不受影响 | 同上 |

浮动消费者是唯一的危险群体，所以 `must_migrate` 清单必须点名到人（哪个消费方、引用了哪个字段），
而不是给一句"存在不兼容风险"。

### 两个静默失效必须单独查

1. **失效引用**：消费方用的字段在资产里已不存在。改名上线后必须能一次性列出全部命中（本卡 ③ 实测 1 处）。
2. **幽灵 pin**：消费者锁在一条从未发布过的版本线上。必须**报错**，不能"退回到最新版"——
   退回等于把治理约束变成随机行为，这正是最难复现的一类故障。

### 输出

变更类型、是否阻断、迁移清单、不受影响的 pin 清单、失效引用清单。
本项目的真值表（`skill_biz_map.yaml`、`skill_handbook_map.yaml`、playbook steps）就是这类资产，
HR-7 的坏引用棘轮本质上就是这个门禁的弱化版。

---

## ② 母婴出海应用案例

### 场景 A：Skill 真值表改名导致下游静默失效

**痛点**：业务节点重命名（如 `biz_domain` 改叫 `method_domain`）后，构建脚本、门禁、站点投影各有一份引用。
人类记得改自己那一份，其余的在页面上表现为"某 Skill 的业务条带空了"，查起来要逐层回溯。

**做法**：真值表按 semver 管理，消费者声明 pin；改名判为 breaking，
只要还有浮动消费者就拦住发布，并把 `must_migrate` 名单打到构建日志里；
发布后再跑一次失效引用审计，把"用到已不存在字段"的消费方逐条列出。

**量化产出**：改名类事故从"上线后发现"变成"发布前阻断"；
排查成本从多轮逐层回溯降到一次点名清单。

### 场景 B：关键词库/口径表的版本追溯

**痛点**：论文检索结果不可复现——同一查询在不同日期给出不同候选，因为关键词库被改过而没人记录版本。

**做法**：检索任务落盘时同时记录所用资产的**精确版本号**（不是"最新版"），
使审计可重放；对未发布版本线的引用直接报错，避免"看起来跑成功了但其实读的是别的东西"。

**量化产出**：检索审计具备可重放性，结果差异可以被归因为资产版本变化而不是随机波动。

---

## ③ 代码模板

```python
def parse(v):
    return tuple(int(x) for x in v.split("."))


def classify_change(old, new, diff):
    """把改动分成 breaking / minor / patch。判据只有一条：已发布字段是否可能被消费者碰到。"""
    if diff.get("removed_fields") or diff.get("renamed_fields") or diff.get("type_changed"):
        return "breaking"
    if diff.get("added_fields"):
        return "minor"
    if parse(new) <= parse(old):
        raise ValueError(f"版本号必须递增：{old} → {new}")
    return "patch"


def resolve_pin(pin, available):
    """把 "1.x" 解析成当前可用的最高 1.y.z；pin 到不存在的线就报错，绝不静默降级。"""
    if pin is None:
        if not available:
            raise ValueError("无可用版本")
        return max(available, key=parse)
    if pin.endswith(".x"):
        line = int(pin.split(".")[0])
        cand = [v for v in available if parse(v)[0] == line]
        if not cand:
            raise ValueError(f"锁定的主版本线 {pin} 没有任何已发布版本")
        return max(cand, key=parse)
    if pin not in available:
        raise ValueError(f"pin 到未发布的精确版本 {pin}")
    return pin


def publish_gate(asset, new_version, diff, consumers):
    """破坏性变更在"还有浮动消费者"时必须拦下，并给出迁移清单。

    浮动（未 pin）消费者会静默吃到 2.0，pin 住的不会——两者处置完全不同：前者要迁移，后者只需自行决定升级。
    """
    kind = classify_change(asset["version"], new_version, diff)
    name = asset["id"]
    floating, pinned = [], []
    for c, spec in consumers.items():
        (pinned if spec.get("pin", {}).get(name) else floating).append(c)
    return {"change": kind, "blocked": kind == "breaking" and bool(floating),
            "must_migrate": sorted(floating), "unaffected_pins": sorted(pinned),
            "consumers_total": len(consumers)}


def audit_dangling(consumers, asset):
    """消费方引用了资产里已不存在的字段 → 必须逐条报出（这类静默失效最难查）。"""
    live = set(asset["fields"])
    return [(c, f) for c, spec in consumers.items() for f in spec.get("uses_fields", []) if f not in live]


def run_demo():
    asset = {"id": "skill_biz_map", "version": "1.4.2",
             "fields": ["biz_primary", "biz_secondary", "lane", "role_node", "evidence_refs", "biz_domain"]}
    consumers = {
        "build_playbook": {"pin": {"skill_biz_map": "1.x"}, "uses_fields": ["biz_primary", "lane"]},
        "validate_gate": {"pin": {"skill_biz_map": None}, "uses_fields": ["biz_primary", "role_node"]},
        "biz_axis_builder": {"pin": {"skill_biz_map": "1.4.2"}, "uses_fields": ["lane", "evidence_refs"]},
        "legacy_report": {"pin": {"skill_biz_map": None}, "uses_fields": ["biz_domain", "role_node"]},
    }
    assert resolve_pin("1.x", ["1.4.2", "1.9.0", "2.0.1"]) == "1.9.0", "1.x 应解析为该线最高版"
    assert resolve_pin(None, ["1.4.2", "2.0.1"]) == "2.0.1"
    assert classify_change(asset["version"], "1.5.0", {"added_fields": ["chain_gate"]}) == "minor"
    assert classify_change(asset["version"], "2.0.0", {"renamed_fields": {"biz_domain": "method_domain"}}) == "breaking"
    assert classify_change(asset["version"], "1.4.3", {}) == "patch"
    try:
        classify_change("1.4.2", "1.4.2", {})
        raise AssertionError("版本号未递增应报错")
    except ValueError:
        pass

    minor = publish_gate(asset, "1.5.0", {"added_fields": ["chain_gate"]}, consumers)
    assert minor["change"] == "minor" and not minor["blocked"], "新增字段不该被浮动消费者挡住"

    brk = publish_gate(asset, "2.0.0", {"renamed_fields": {"biz_domain": "method_domain"}}, consumers)
    assert brk["blocked"] and brk["must_migrate"] == ["legacy_report", "validate_gate"], \
        f"破坏性发布必须先迁移浮动消费者：{brk}"
    assert brk["unaffected_pins"] == ["biz_axis_builder", "build_playbook"], "pin 住的消费者不受 2.0 影响"

    after = dict(asset, version="2.0.0",
                 fields=["method_domain", "biz_primary", "biz_secondary", "lane", "role_node", "evidence_refs"])
    dangling = audit_dangling(consumers, after)
    assert dangling == [("legacy_report", "biz_domain")], f"改名后失效引用应逐条暴露：{dangling}"
    migrated = dict(consumers, legacy_report={"pin": {"skill_biz_map": "2.x"},
                                             "uses_fields": ["method_domain", "role_node"]})
    assert audit_dangling(migrated, after) == []
    try:
        resolve_pin("3.x", ["1.4.2", "2.0.1"])
        raise AssertionError("pin 到不存在的版本线应报错")
    except ValueError:
        pass

    print(f"[✓] 知识库版本治理测试通过（加字段 minor 可发；改名判 breaking 被拦，点名迁移 "
          f"{len(brk['must_migrate'])} 个浮动消费者、{len(brk['unaffected_pins'])} 个 pin 住的消费者不受影响；"
          f"2.0 上线后暴露 {len(dangling)} 处失效引用 {dangling}，迁移后归零；幽灵 pin 直接报错）")


if __name__ == "__main__":
    run_demo()
```

**落地顺序**：先给真值表补 `version` 与变更记录，再让构建脚本读 `resolve_pin`，
最后才谈自动发版——顺序反过来就等于让脚本读一个没人负责的行号。

---

## ④ 技能关联

- **前置**：[[Skill-Skill-Lifecycle-Design]]（先定义 Skill 资产的生命周期，才谈得上版本与退役）
- **可组合**：[[Skill-Decision-Audit-Trail-Ontology]]（变更留痕与审计轨迹共用同一套对象关系）
- **可组合**：[[Skill-KG-Incremental-Update]]（增量更新的正确性依赖引用完整性检查，正是本卡提供的能力）
- **延伸**：[[Skill-Entity-Resolution-KG-Dedup]]（改名/合并是破坏性变更最常见来源，需要先做实体对齐）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 改名类事故从"上线后多轮逐层回溯"变为"发布前阻断 + 点名迁移"，
    按一次真值表事故排查 0.5~2 人日估算，**年省 ¥2~5 万**；
  - 静默失效（页面少一块、检索少一类候选）本身不报错，是知识库最难发现的成本来源，本卡把它变成可枚举清单；
  - 检索/审计任务记录精确版本后结果可重放，减少"说不清是谁改坏的"扯皮成本；
  - **年化综合 ROI：¥3~8 万**（主要收益是避免错误结论被规模化使用）
- **实施难度**：⭐⭐☆☆☆（逻辑不到 100 行；难在把所有真值表纳入同一版本约定，并禁掉"直接改文件"的后门）
- **优先级**：⭐⭐⭐⭐⭐（本项目已经出现过改名导致引用静默失效的真实事故，是治理底座级前置）
