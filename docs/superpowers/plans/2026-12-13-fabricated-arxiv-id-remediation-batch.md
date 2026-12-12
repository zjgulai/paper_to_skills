---
title: 立项——Skill 卡 frontmatter arXiv 伪造号修复批（F-1，内容层，未执行）
doc_type: workflow
module: paper2skills
topic: fabricated-arxiv-id-remediation
status: proposed
created: 2026-12-13
updated: 2026-12-13
owner: self
source: ai
---

# F-1 · frontmatter `arXiv` 单槽伪造号修复批（立项，未执行）

证据底座：[`docs/receipts/2026-12-13_skill_detail_page_visual_audit.md`](file:///Users/pray/project/paper_to_skills/docs/receipts/2026-12-13_skill_detail_page_visual_audit.md) §5.2。
本文件只立项与定方案，**未改任何卡片、未加任何门禁**。

---

## 一、缺陷是什么（已实测，不是推断）

594 张卡在第 17 行带单槽引用 `> **arXiv**：<id> | **桥梁**: … | **类型**: …`。
抽样 4 张经 **arXiv 实时 API** 逐条核验：号真实、论文真实，但**与卡片主题无关**。

| 卡 | 引用号 | arXiv 实际标题 | 卡片主题 |
|---|---|---|---|
| Skill-Thompson-Sampling-Traffic-Allocation | 2401.15892 | A generalization of the Romanoff theorem | Thompson Sampling 交通分配 |
| Skill-STL-Seasonal-Decomposition | 2406.09234 | Determination of the distance from a projection to nilpotents | STL 季节分解 |
| Skill-AB-Testing-Platform-Infrastructure | 2407.08452 | MITL Model Checking via Generalized Timed Automata… | AB 测试平台基础设施 |
| Skill-3D-Bin-Packing-Optimization | 2406.12089 | Many-Body Quantum Geometric Dipole | 3D 装箱优化 |

加上形状不可能的 `arxiv:1969.0001`（已被 `skill_parser.is_arxiv_id()` 拦住），
这是**同一缺陷类的两个子型**：形状不可能（已门禁）、形状合法但语义错（本批）。

**标题表本身无误**：`artifacts/local-paper-titles.json`（arXiv API 来源）与实时 API 返回逐条一致。
错在卡里的号。因此修复对象是**卡片内容**，不是标题表、不是链接机器。

## 二、为什么现有门禁拦不住

`is_arxiv_id()` 只校验形状（YYMM 合法性、号长）。伪造号的形状完全合法。
粗测「论文标题词与卡片标识+frontmatter+正文英文零交集」= 191/603 = 31.7%，
但**该尺不可用作率或门禁判据**：卡片正文多为中文，英文标题词天然零交集，会大量误报。
定性结论以人工核验为准（上表 4/4）。

## 三、检测方案（高召回筛 + 人工裁决，不做自动改）

1. **筛**：对每个 frontmatter 号取本地标题（缺的补查 arXiv API 并缓存），
   与「卡片英文标识 + frontmatter title/description + 正文英文词」做词交集；零交集者进**候选名单**。
   预期候选含真错引与中文卡误报两类，**候选 ≠ 缺陷**。
2. **裁**：候选逐张人工（或 LLM 辅助）读卡片正文与 arXiv 摘要，三分类：
   `wrong_id`（号错，正文引用的方法另有其号）/ `fabricated`（正文根本没引该论文）/ `false_positive`（中文卡误报）。
3. **修**：按分类处置（见 §四），**不批量自动替换号**——没有可信的真号来源，自动替换等于再伪造一批。
4. **棘轮**：裁决结果登记进基线（仿 `config/card_structure_baseline.json` 的存量登记模式），
   新卡再犯即 FAIL，存量不阻塞。

## 四、修复选项（**待用户裁定**，本文件不预设）

| 选项 | 做法 | 代价 | 适用 |
|---|---|---|---|
| ① 重导真号 | 对 `wrong_id` 的卡，按正文方法描述去 arXiv 检索真号并回填 | 检索可能仍找不到；每张需人工确认 | 正文确有方法指向时 |
| ② 摘除单槽 | 对 `fabricated` 的卡删掉 frontmatter 的 `arXiv:` 槽（或整行降为注释） | 溯源计数口径变动（见 §五），基线要同步 | 正文无指向时 |
| ③ 标记不删 | 给槽加 `unverified` 后缀或 frontmatter 键，站点渲染时显式标注「未核验」 | 可见面变化；读者仍见错号但知情 | 暂不修、先诚实 |

三选项可混用（按 §三.2 的分类逐卡定）。**本批不做①的自动检索回填**。

## 五、改动会牵动的既有口径（登记，避免改完打架）

- 「Skill 卡 arXiv 溯源计数的分层口径」：声明数 / 在册数 / 可回溯数 / 正文含号数四层。
  摘槽（②）会同时改「声明数」与「在册数」，基线真值表须同步重测，**不得只改卡不改账**。
- 站点雷达 D3「论文引用」维度读的是溯源字段；③ 的可见面标注会进雷达叙述，需过 token lint。
- 48 张 `stub_prod_sync` 空壳卡不在本批（无正文可裁）。

## 六、本批明确不做

- 不自动改号、不批量替换、不动标题表。
- 不改 `local-paper-titles.json` 的生成链路（它已验证无误）。
- 不发布；不动 P4 冻结的 A 池检索启发式。
- 候选名单与裁决记录落 `artifacts/`，**不进 git**（属工作产物，是否入库另裁）。