# P0-2B 浏览器关键路径门禁回执

更新日期：2026-08-05  
门禁：`P0-2B 浏览器关键路径回归（本地静态预览）`  
结论：`通过`

## 执行命令与环境

- 本地静态服务：`python3 -m http.server 8767 --directory /Users/pray/project/paper_to_skills/playbook`
- 浏览器回归：in-app browser (`iab`) + Playwright-like API，通过 `browser-client.mjs` 驱动真实页面巡检。
- 构建验证：`python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py --root . --vault paper2skills-vault --out .preview/full-build-p0-2b-2026-08-05`
- 内链验收：`python3 paper2skills-skills/playbook-generator/scripts/check_internal_links.py .preview/full-build-p0-2b-2026-08-05`

## 门禁结果

- 关键页面逐页访问（本机 127.0.0.1:8767）全部成功，全部返回可访问状态（HTTP 200）：
  `/`, `/diagnostic.html`, `/chat.html`, `/graph/overview.html`, `/playbooks/`, `/solutions/`, `/agents.html`, `/agent-report.html`, `/pricing.html`, `/maturity-report.html`, `/domains/`, `/skills/`, `/workflows/`
- 浏览器控制台采样：每条页面 `error`/`warn` 数为 0（`tab.dev.logs`）。
- 首屏交互探针：
  - 首页存在诊断 CTA（“生成证据型诊断”）；
  - 关键输入/按钮基础元素可见。
- 与 P0-2A 对齐的增量检查：
  - 静态链接脚本仍报错数 `0`；
  - 缺口仅为 `runtime_routes: ["/auth/login"]`（按既定策略跳过）。
- 构建产物对齐：
  - 新构建：`skill_pages=1172, domains=25, edges=14566`
  - 前序快照 `.preview/full-build-p0-2a-20260804` 同值（同样为 1172/25/14566，`delta=0`）。
- 产物签名与输入摘要已落盘：
  - `artifacts/p0-2b-browser-regression-2026-08-05/p0-2b-source-and-build-summary.json`
  - `artifacts/p0-2b-browser-regression-2026-08-05/p0-2b-build-diff.json`

## 证据文件

- 浏览器截图：`artifacts/p0-2b-browser-regression-2026-08-05/path-*.png`
- 控制台与内链结果：
  - `artifacts/p0-2b-browser-regression-2026-08-05/internal-link-check.json`
- 构建报告：`.preview/full-build-p0-2b-2026-08-05/build-report.json`

## 风险与后续

- 本次为本地静态验证（L1/L2 等级）。该结果不构成生产可用证明；生产域名路径、API、埋点与权限一致性需后续门禁补齐后再升格为发布凭据。


> 2026-12-01 备注：本文引用的 `.preview/full-build-p0-*` 构建快照已压缩归档至 `archive/cleanup-2026-12-01/full-build-p0-*.tar.gz`（逐文件数校验 + sha256 见同目录 MANIFEST.json；恢复：`RESTORE.sh`）。
