---
title: Budget Reforecast Rolling — 滚动预算再预测（月度滚动reforecast自动化）
doc_type: knowledge
module: 23-运营财务
topic: budget-reforecast-rolling
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Budget-Reforecast-Rolling

## ① 算法原理

静态年度预算在电商高波动环境下快速失效。滚动预测（Rolling Forecast）每月自动更新未来36个月的收入/成本预测：用Prophet时序模型更新销量预测，结合实际费率更新成本模型，输出最新的全年预计利润。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Budget-Reforecast-Rolling.html
print("[✓] Skill-Budget-Reforecast-Rolling 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-Forecast-to-PL-Bridge]] — 再预测要经 P&L 桥才能转成预算差异与归因
- [[Skill-Operating-Cash-Flow-Forecast]] — 共用滚动预测链路，输出喂给现金缺口测算


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Budget-Reforecast-Rolling.html
