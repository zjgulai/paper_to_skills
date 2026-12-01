# P0-8D-R2-B Owner Decision 分析

执行日期：2026-08-22  
证据等级：`L2-local-readonly-analysis`  
R2-B 状态：`AWAITING_EXPLICIT_OWNER_CONFIRMATION`  
完整 P0-8D：`NO_GO_L2_LOCAL_SHADOW`  
Relation remediation / R3 / P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

当前 3 项 owner queue 不能原样作为业务真值输入：其中 2 项 `multi_relation_ambiguity` 含有解析器生成的伪关系，且冻结 suite 将“上游 Skill 是下游 Skill 的前置输入”统一标成 `prerequisite`，与本项目已记录的边契约不一致。

项目当前边契约是：

- `prerequisite`：`当前 Skill -> 当前 Skill 依赖的前置 Skill`；
- `extension`：`当前 Skill -> 当前 Skill 的延伸 Skill`；
- `combinable`：双向关系。

因此，本批 3 个 `source -> target` 业务进阶路径按现有契约都应采用 `extension`。这只是待 owner 确认的推荐，不是 owner 已裁决事实；原 JSON/CSV 队列仍保持 3/3 决策为空。

## 2. 队列输入与源证据绑定

- Owner queue：`skill-graph-relation-owner-review-queue.json`
- Queue 文件 SHA-256：`1000a1eeb87f807dcddacec23e632c949fb41e03c28853130d06fad819c93a8c`
- Queue 内部 content SHA-256：`f55634c2ffba033379b5e705318ad7b0a339f04adf629d5ad41e73e6c765c428`
- Graph build：`p2s-sg-9f821a9e25eb518d`
- Suite canonical content SHA-256：`15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7`
- Evaluation：`p2s-sge-f81134186ca233fe`
- Parser 文件 SHA-256：`049afe0987a23545ab3735014ea4ddf0ac1c01e0ab5d442b3a9d8bc127e5a25f`

## 3. 已确认的解析缺陷

`skills_graph_analyzer.py::_extract_subsection_content()` 先执行无列表边界的 `bold_pattern`，再执行支持 `- **标题**` 的 `list_bold_pattern`。当前一行是 `- **前置技能**`、下一行是 `- **延伸技能**` 时，前一个 pattern 的停止条件不能识别下一行开头的 `- `，于是把后续延伸和可组合链接全部吞入前置桶。

最小只读复现结果：

```text
输入：
- **前置技能**：[[Skill-A]]
- **延伸技能**：[[Skill-B]]
- **可组合技能**：[[Skill-C]]

实际解析：
prerequisite = [Skill-A, Skill-B, Skill-C]
extension    = [Skill-B, Skill-C]
combinable   = [Skill-C]
```

全库只读扫描结果：

- canonical Skill：1374；当前解析边：16163；
- 820 个节点存在 `prerequisite ∩ extension`，共 3327 个重叠链接；
- 848 个节点存在 `prerequisite ∩ combinable`，共 2211 个重叠链接；
- 823 个节点存在 `extension ∩ combinable`，共 2087 个重叠链接。

这些数字是“可疑重叠规模”，不是已由 owner 判定的错误边数量；但最小复现和本批源卡逐行对账已经证明，本批第 2、3 项至少各含一条解析器伪边。

## 4. 三项推荐裁决

### 4.1 `p2s-sg-relation-review-5cb459f1e31c693e`

- 已确认事实：`Skill-Demand-Quantile-Forecast` 源卡明确把 `Skill-Safety-Stock-Replenishment` 列在“延伸技能”；目标卡没有声明前者为自己的前置技能。
- 推荐 decision：`confirm_existing_relation_and_correct_label`
- 推荐 canonical direction：`Skill-Demand-Quantile-Forecast -> Skill-Safety-Stock-Replenishment`
- 推荐 canonical relation type：`extension`
- 推荐 frozen label：从 `prerequisite` 修正为 `extension`
- 推荐 owner route：`03-时间序列` 主审，`04-供应链` 会审。

### 4.2 `p2s-sg-relation-review-e7bc4c5831cfa941`

- 已确认事实：`Skill-Identified-Bayesian-MMM` 源卡只把 `Skill-DARA-Agentic-MMM-Optimizer` 列为“延伸技能”；目标卡未把前者列为自己的前置技能。
- 已确认事实：同方向 `prerequisite` 候选来自上述解析泄漏，不是源卡声明。
- 推荐 decision：`select_canonical_relation_in_separate_remediation_gate`
- 推荐 canonical direction：`Skill-Identified-Bayesian-MMM -> Skill-DARA-Agentic-MMM-Optimizer`
- 推荐 canonical relation type：`extension`
- 推荐 frozen label：从 `prerequisite` 修正为 `extension`
- 推荐 remediation：修复 parser 后移除运行时伪 `prerequisite`；不删除源卡中的真实 `extension`。
- 推荐 owner route：`15-营销投放分析` 主审。

### 4.3 `p2s-sg-relation-review-1f56cb134f4a0b8d`

- 已确认事实：`Skill-Auto-Tagging-Pipeline-Rule-ML-LLM` 把 `Skill-Tag-Quality-Coverage-KPI` 列为“延伸技能”。
- 已确认事实：`Skill-Tag-Quality-Coverage-KPI` 把前者列为自己的“前置技能”。两条源声明是相互补充的同一业务依赖，不是业务冲突。
- 已确认事实：同方向 `Auto-Tagging -> Tag-Quality-KPI prerequisite` 是解析泄漏，不是源卡声明。
- 推荐 decision：`select_canonical_relation_in_separate_remediation_gate`
- 推荐 canonical direction：`Skill-Auto-Tagging-Pipeline-Rule-ML-LLM -> Skill-Tag-Quality-Coverage-KPI`
- 推荐 canonical relation type：`extension`
- 推荐 frozen label：从 `prerequisite` 修正为 `extension`
- 推荐 remediation：修复 parser；将反向 `Tag-Quality-KPI -> Auto-Tagging prerequisite` 作为同一逻辑依赖的补充 provenance 归一化，不把它继续报成业务冲突，也不直接删除源卡声明。
- 推荐 owner route：`24-标签工程` 主审。

## 5. 事实、推断与未验证项

### 已确认事实

- 三对源卡的实际关系声明已经逐行对账。
- Parser 最小复现稳定重现跨 subsection 泄漏。
- 当前 queue 的第 2、3 项包含解析器伪边。
- 原 queue、Skill 卡、parser、冻结 suite、R1 report、当前 Playbook 和 capability truth 均未修改。

### 合理推断

- 三个冻结样例都在表达“上游能力先于下游决策”，但 suite 作者把业务语义中的“前置”误写成了当前图边契约里的 `prerequisite`。
- 先修 parser，再对互逆 `extension/prerequisite` 声明做逻辑归一化，比逐卡删除关系更可维护，也更能保留来源证据。

### 未验证或未完成

- 以上三项推荐尚未得到 owner 明确确认，不能写入 `owner_decision`。
- 820 个节点的可疑重叠尚未逐卡人工裁决，不能宣称 3327 个重叠链接全部错误。
- Parser、Runtime Graph 归一化、冻结 suite 和关系队列尚未 remediation。
- R3 未执行；没有新的正式语义关系错误率。

## 6. Owner 最小确认文本

若 owner 同意全部推荐，可明确回复：

`确认 R2-B 三项推荐裁决：三项 canonical direction 均为各自 source -> target，canonical relation type 均为 extension；同意按分析回执分别记录 decision 与 owner route。`

若任一项不同意，应指出对应 `review_id`、期望 direction、relation type 和处理方式。本回执本身不构成 owner 决定，也不授权 remediation、R3、P0-8E 或生产动作。
