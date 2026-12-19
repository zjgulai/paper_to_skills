---
name: paper-封装
description: 从已构建的 paper2skills 产物生成隔离的 Sage 方法参考目录，不声明技能接入或岗位胜任。
version: 0.1.0
---

# paper-封装

先 `make build`，再 `make pack`。`pack` 只读取现有 `playbook/`，不改写 vault、代码模板、图谱身份或证据 statement-id。

- 契约真源：Sage-Native-soul 的 `docs/contracts/sage-d04-05-seller-sanitization-v1.json`（18 规则、23 正反夹具）。默认通过项目相对路径定位，`pack.py --contract` 可指定另一份已批准真源。
- 公开出口：`outbound/releases/<release_id>/public/`，仅有 `index.html` 与 `catalog.json`；8 个业务字段和不透明公开 ID，始终 `preparing` / `reference_only`。
- 内部证据：同 release 的 `internal/` 留存源卡映射、规则摘要、文件摘要与审计。**只交付 `public/`，不发布整个 outbound 根目录。**
- `make outbound-check` 或 `python3 -m paper2skills_common --outbound --json`：规则缺失/漂移、文件篡改、软链、状态冒进均失败关闭。
- 当前不生成可挂载 `SKILL.md` 包、不宣称 M2、不自动部署；真实接入、许可、核算器、独立签认与效果门属于下一阶段。
