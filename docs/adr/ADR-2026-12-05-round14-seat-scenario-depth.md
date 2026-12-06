---
title: ADR Round 14 席位业务场景纵深萃取
doc_type: architecture
module: orgmap
topic: seat-scenario-depth-extraction
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# ADR-2026-12-05：Round 14 席位业务场景纵深萃取

## 决策

1. **选题从席位业务场景进入，不从方法热度进入**。依据 Career_map 3+50 名册与 crosswalk，以覆盖实测（关键词命中+fallback 归属双口径）锁定薄席：AGT-009/014/015/036/027/021/016/041。这落实 playbook 原则「从业务问题进入，不从 Skill 名称进入」。
2. **L2 纵深替代 L1 贴标签**。前序轮次以横向方法卡贴席位标签为主；本轮要求卡片编码席位端到端判断闭环（如采购席=谈判→签约→履约纵深组），评估类卡统一挂 C-026 产品验证节点。
3. **证据不足的场景诚实递延**。AGT-042 税务、AGT-007 竞争情报未检到合格 2026 论文，不硬凑——萃卡铁律是无证据不立项。
4. **跨席旗舰卡允许一卡多席**。E-Commerce Bench 同时服务 AGT-021/016/041 且是持续经营链 dogfood 载体，expert_seats 列三席。
5. 沿用 Round 11-13 口径：代码内嵌卡片 ③、papers/ 本地证据资产、不 commit/push/deploy 无用户授权。

## 后果

- 业务运营 35 席中 6 个薄席获得首批纵深卡组；采购席形成谈判-签约-履约-策略四卡链。
- 遗留：AGT-025 B2B、AGT-042、AGT-007 等仍为 Round 15+ 候选；experts_view 渲染截断（12+6/席）使部分新卡在页面不可见但绑定存在。
