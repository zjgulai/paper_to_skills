# P0-1 Skill 内容源恢复回执

日期：2026-08-04  
证据等级：L2，本地可重现构建证据  
结论：P0-1 通过；P0-2 与生产发布均未通过

## 1. 范围与边界

本门禁只恢复当前工作区中 1186 个不可按 UTF-8 解码的 `Skill-*.md`，并验证隔离全站构建。没有部署生产、修改 Docker、重载 nginx、调用线上 Agent、写入公网目录或发布任何商业承诺。

## 2. 恢复源判定

- 当前异常文件统一以非文本二进制头开始，正文区域呈高熵特征；样本带有百度网盘 quarantine 元数据，但现有证据不足以断言具体加密或损坏机制，因此没有尝试猜测性解密或转码。
- README 指向的公开 GitHub `main` 当前 HEAD 为 `dc4912a065b42eadd36303e9b865de78dba2a47c`，只覆盖 136 个 Skill 路径，不能作为 1190 个当前文件的完整恢复源。
- iCloud 项目副本保留完整 Git 对象库；HEAD `4a4fa0d49e44dfaa50a730293a61dc6269af53d9` 包含 1356 个 Skill 路径，并覆盖当前工作区 1190/1190 个路径。
- 1190 个候选 blob 均存在，0 个缺失。恢复所需 15 个 pack 全部通过 `git verify-pack`；其中仅物化 8 个缺失 pack，合计约 43.6 MB，没有下载约 2.4 GB 的无关历史对象。

## 3. 覆盖前保护

- `source-inventory-before.json` 保存 1190 个源文件的大小、SHA-256、首部签名、UTF-8 状态、候选 Git OID 与候选 SHA-256。
- `candidate-manifest.json` 保存 1190 个 Git blob 的提交边界、路径、大小和 SHA-256；候选内容 1190/1190 严格 UTF-8 可读。
- `original-invalid-sources.tar.gz` 保存 1186 个原始异常文件，SHA-256 为 `fa3f8238a3d415f067ea5b955de7b61ecbbda142c5648886b72eec35c5d70eec`。
- 回滚归档已在独立临时目录实际解压，1186/1186 文件存在，逐文件 SHA-256 零差异。

## 4. 原子恢复

- 覆盖前再次验证 1186 个目标文件未发生哈希漂移，候选哈希与清单一致。
- 仅替换 1186 个不可解码文件；每个文件先在同目录写入、刷盘，再以原子 rename 替换。
- 4 个原本可读文件未被写入。其中 3 个与候选完全一致，`Skill-VOC-Proxy-NPS-AIPL-统一萃取引擎.md` 保留了本地不同版本。
- `atomic-replacement-receipt.json` 保存每个目标的恢复前后 SHA-256 与 Git OID。

## 5. 验证结果

- Skill 内容：1190/1190 严格 UTF-8 可读；1189 个与候选逐字节一致，1 个为刻意保留的本地可读版本。
- 解析诊断：`SkillFileDecodeError` 现在包含完整文件路径、失败字节偏移和原因；定向 pytest 回归 `1 passed`，Python 编译检查退出 0。
- 隔离构建：`.preview/full-build-p0-1-20260804` 构建退出 0；发现 1190 个文件，解析 1172 个唯一节点，生成 1172 个 Skill 页面、25 个域、14566 条有效边。
- 构建日志：没有 `dup_ps`、Traceback、ERROR 或 FATAL；保留 4 条既有字符串转义 `SyntaxWarning`。
- 新旧报告：Skill 页面与域数量不变，有效边从 12699 增至 14566，增加 1867。

## 6. 未通过项

- 产物巡检覆盖 1334 个 HTML 和 77961 个引用，仍有 12 条悬挂链接，聚合为 5 个唯一缺失目标：3 个 Playbook 页面和 2 个 Skill 页面。P0-2 因此未通过。
- `paper2skills-vault/papers/21-合规决策/2606.01513/` 下 `extract.md`、`notes.md`、`verification_report.md` 仍不可解码。它们不是 Skill 文件且未阻断本次构建，但会阻断全仓 Markdown health check。
- 本地构建不证明生产部署、匿名公网可用、支付交付闭环或商业验收。

## 7. 下一独立门禁建议

执行 P0-2A 链接完整性修复：先追溯 5 个缺失目标是重命名、未生成还是错误映射，只改生成器或配置源；随后重新构建并要求内部悬挂链接为 0。该门禁仍不包含生产部署。


> 2026-12-01 备注：本文引用的 `.preview/full-build-p0-*` 构建快照已压缩归档至 `archive/cleanup-2026-12-01/full-build-p0-*.tar.gz`（逐文件数校验 + sha256 见同目录 MANIFEST.json；恢复：`RESTORE.sh`）。
