# P0-2A 静态链接完整性修复回执

日期：2026-08-04  
证据等级：L2，本地可重现构建证据  
结论：P0-2A 通过；P0-2、生产发布与公网验收均未通过

## 1. 范围与边界

本门禁只追溯并修复 P0-1 隔离产物中的 12 条静态悬挂引用，增加构建前引用契约与产物链接巡检器，然后在全新目录重建。没有修改 `playbook/` 生成输出，没有启动浏览器回归，没有部署生产、修改 Docker/nginx、重载服务或写入公网目录。

## 2. 根因

12 条悬挂引用聚合为 5 个缺失目标，分成两类：

1. `skill_handbook_map.yaml` 保留了 3 个已不在当前 37 个 Playbook 目录中的旧 slug：`pb-product-selection`、`pb-full-funnel-ops`、`pb-financial-cockpit`，共生成 10 条断链。
2. `sol-counterfactual-pricing` 声明了两个从未落地到当前 Skill 内容库的占位 ID：`Skill-Cross-Domain-Orthogonal-Signals` 与 `Skill-Uplift-Cannibalization-Modeling`，共生成 2 条断链。

可信 Git 候选提交 `4a4fa0d49e44dfaa50a730293a61dc6269af53d9` 中同样不存在这 3 个 Playbook 定义和 2 个 Skill 文件，因此不能通过恢复旧文件或生成空白页面掩盖问题。

## 3. 源修复

只修改生成器、配置和架构内容源：

| 旧目标 | 修复后的规范目标 | 判定依据 |
|---|---|---|
| `pb-product-selection` | `pb-cpsc-efiling-emergency` | 产品安全认证是该手册 Step 2 的真实 Skill |
| `pb-full-funnel-ops` | `pb-attribution-unification` | 全漏斗看板核心是跨平台、多触点归因 |
| `pb-financial-cockpit`（关税、外汇） | `pb-fx-tariff-hedging` | 现有手册覆盖外汇敞口、关税分类与汇率联动 |
| `pb-financial-cockpit`（FBA、P&L、现金流、财务 Agent） | `pb-supply-chain-pl` | 现有手册覆盖 SKU P&L、FBA 费用与现金流 |
| `pb-financial-cockpit`（LTV 财务桥） | `pb-ltv-retention` | 现有手册以 CLV 建模和经营为主线 |
| `Skill-Cross-Domain-Orthogonal-Signals` | `Skill-Commodity-Futures-Cost-Baseline` | 现有 Skill 实际融合期货、BDI 与海关提单反推竞品成本 |
| `Skill-Uplift-Cannibalization-Modeling` | `Skill-Causal-Uplift-Modeling` | 现有 Skill 实际计算剔除自然购买后的净增量 |

`Counterfactual-Pricing-Architecture.md` 与方案层描述同步收紧：删除没有落地实现支撑的“社媒发帖加速度”表述，改为可由现有 Skill 支撑的期货、航运指数与海关提单信号。

## 4. 防回归约束

- 新增 `builders/reference_integrity.py`。构建器在删除或写入输出目录前 fail closed，验证所有 Skill→Playbook 无条件链接和 Solution→Skill 无条件链接均有真实目标。
- 新增 `check_internal_links.py`。它遍历生成 HTML 的 `a.href`、`link.href`、`script.src` 与 `form.action`，缺失静态目标时返回非零；唯一默认运行时豁免是 `/auth/login`。
- 新增 3 个回归测试：当前配置闭包、未知目标报错、运行时路由与静态缺失目标的区分。与 P0-1 UTF-8 诊断测试合并执行为 `4 passed`。

## 5. 重建与复检证据

- 旧隔离产物复现：1334 个 HTML、77961 个引用，12 条悬挂引用、5 个唯一缺失目标，巡检器退出 1。
- 新隔离目录：`.preview/full-build-p0-2a-20260804`；构建退出 0。
- 构建结果：1172 个 Skill 页面、25 个域、14566 条有效边；与 P0-1 结果一致。
- 构建前契约：37 个 Playbook 目标、1112 条 handbook 引用、194 条 solution Skill 引用全部闭合。
- 新产物复检：1334 个 HTML、77961 个引用，0 条悬挂引用、0 个唯一缺失目标，巡检器退出 0。
- 前后两次巡检均跳过 1330 条 `/auth/login` 服务端路由；没有为通过门禁新增豁免。
- 构建日志没有 `dup_ps`、Traceback、ERROR 或 FATAL；保留 4 条既有 Python 字符串转义 `SyntaxWarning`。

证据目录：`artifacts/p0-2a-link-integrity-2026-08-04/`

## 6. 未完成项

- P0-2B 浏览器关键路径、核心路由 HTTP、控制台错误和桌面/移动截图基线尚未执行。
- `build-report.json` 已含生成时间与静态引用契约，但当前工作区本身没有 `.git`，来源版本和输入摘要仍需另行建立可验证口径。
- `papers/21-合规决策/2606.01513/` 下 3 个非 Skill 研究附件仍不可解码；它们不影响本次构建，但全仓 Markdown health check 仍不是绿色。
- 本地 L2 证据不证明生产部署、匿名公网访问、支付交付或商业验收。

## 7. 下一独立门禁建议

执行 P0-2B 浏览器关键路径回归：只针对本次全新隔离产物启动本地静态服务，验证首页、诊断、对话、图谱、Playbook、Solution、Agent 与报告台的 HTTP 200、主要导航/交互、控制台 error、桌面和移动截图基线。该门禁仍不包含生产部署。


> 2026-12-01 备注：本文引用的 `.preview/full-build-p0-*` 构建快照已压缩归档至 `archive/cleanup-2026-12-01/full-build-p0-*.tar.gz`（逐文件数校验 + sha256 见同目录 MANIFEST.json；恢复：`RESTORE.sh`）。
