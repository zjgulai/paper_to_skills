---
title: Round 26 Spec
doc_type: architecture
module: orgmap
topic: round26-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 26 Spec

## 产出契约

- 10 张 Skill 卡（frontmatter expert_seats 显式绑定）
- 10 套证据包七件套
- reproducibility 三进程 hash 一致
- bizmap/ps_override 各 +10（卡内中文逐字+yaml.dump）
- build 1610→1620；validate rc=0；lint Links OK；合同测试 396+135

## 门禁顺序

代码实跑 → 引用写后扫描 → 证据包 → repro → 同步回读 → build → validate → lint → 合同测试

## 新增教训候选

- 引用零缺失一次通过（R26 首次）——fd 实测前置纪律已内化
