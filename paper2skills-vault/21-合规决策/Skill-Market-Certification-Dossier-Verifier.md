---
title: Market Certification Dossier Verifier — 市场认证文书核验器
doc_type: knowledge
module: 21-合规决策
topic: market-certification-dossier-verifier
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2607.15647
expert_seats: [AGT-044, AGT-013, AGT-010]
roadmap_phase: phase4
---

# Skill Card: Market Certification Dossier Verifier — 市场认证文书核验器

> **论文**：Neuro-Symbolic AI for LEED compliance: Document-Centric Benchmarking, Deterministic Numeric Checking, and When Multimodal Hurts（arXiv:2607.15647v1，2026-07-17，cs.AI，UT Austin；"Preprint submitted to Elsevier"，无录用信息、无公开代码链接）
> **arXiv**：2607.15647 | **桥梁**: 21-合规决策 ↔ 22-数据采集工程 ↔ 16-智能体工程 | **画布机制**: `C-028 产品市场准入 / 认证卷宗核验门禁` | **席位**: `AGT-044`（准入规则库）、`AGT-013`（测试证据结构）、`AGT-010`（上架拦截门禁）
> **反直觉来源**：4B 纯文本核 67.3% 高于 8B 的 60.5%，也高于挂满神经符号链的 61.6%；给文档再附 150 DPI 图纸平均 −16.4 pp。核验器的上限不在判定逻辑，而在能不能把值从文书里取出来。
> **业务桥**：母婴 SKU 的认证卷宗（证书扫描件 + 第三方测试报告 + DoC + 型号规格表 + 授权代表协议）散在厂商 zip 与邮件附件里，没有归一化数据库；平台后台那个"已上传 CE 证书"勾选不是证据。
> 卡内数字均出自该论文（节号/Table 号随行标注）；CE/UKCA/PSE、EU GPSR/MDR 的字段与条款为本卡自建，**非论文内容**——论文语料是 LEED v4.1 绿色建筑文书，只提供分层核验架构与接管纪律。

---

## ① 算法原理

**实证锚点**：4 栋楼 / 484 份 PDF / 153 条 credit 级真值上，4B 文本核 gemma3:4b 整体 67.3%，高于 llama3.1:8b 的 60.5%（+6.8 pp），而全神经符号配置只有 61.6%；数值核验器仅在 41/141（29%）适用评估中被调用，其中 24 次给出定判、17 次仍返回 INSUFFICIENT_DATA——瓶颈在取证抽取，不在规则逻辑（Table 3、Table 4、§4.1、§4.3）。论文自身两处口径 153/154：§3.1（摘要、§3.4、§5.5 同）记 153 条 credit 级真值，§4.7 的运行时估算用 154 条；本卡按 §3.1 的 153 记，§4.7 实验用 154。

**核心思想**：判定链 `ŷ = R_c(P(z, τ), E)`，三态输出 PASS / FAIL / INSUFFICIENT_DATA：检索证据 E → 模型取证 z → 置信提升 P → 规则接管 R。模型只说"证据写了什么"，不得判定该值是否过阈值（§2.1）；规则层只在给出定判时**非破坏性接管**，取不到值就回退保留模型判定，永不把"没抽到"升级成 FAIL（§2.6）。规则执行置信度恒 γ_R = 1.0，风险全在取值层，所以"字段缺失"与"字段齐全且违规"必须是两类工单。提升函数把高置信缺证改判为 PASS，且发生在数值核验**之前**（§2.7）——τ = 0.6 改判 26 个判定（Building 1 由 51.4% 升到 62.2%，+10.8 pp），但论文限定这是"乐观上界"而非已验证的部署设置（§4.4、§5.5）。

**关键假设与迁移**：词面优先检索——多词术语按词元加权、带目标条目元数据的块再 +5，取 K=8 块受 8,000 字符预算，语义检索仅在候选过少时兜底（§2.4）；别名字典 >80 条且**只收无歧义映射**（§2.2–§2.3）；扫描件须先测分辨率下限，150 DPI 下 3 mm 字符仅约 1.8 像素高（§4.5）；scorecard 不入判定链（§2.5 护栏①）；「厂商自声明同样不算证据」属本卡迁移假设，论文未涉及（全文无 self-declaration / vendor statement）。

## ② 母婴出海应用案例

### 场景1：CE/UKCA 证书包上架前核验

- **业务问题**：厂商发来一个 zip——CE 证书、EN 71 系列测试报告、EU DoC、型号规格表、EU 授权代表协议（GPSR/MDR 责任人要求，非论文内容）。申报型号是否被报告覆盖、证书是否过期、DoC 引用的标准是否已换版，现在靠合规同事逐页数 PDF；论文语料 4 栋楼就有 484 份 PDF（§3.1），量级同构。
- **预期产出**：每条规则给出 PASS / FAIL / BLOCKED 三态；BLOCKED 再分「厂商没给」与「我方漏读」两个终态（二跳检索的目的就是区分这两类失效，§2.4 末）；每条判定附 chunk + 源文件 + 页码与结构化补证清单 missing_elements（§2.3、§2.5）。
- **三轨验证**：成本约 65 s/条目、单张 RTX 4070 8 GB 本地全量跑 154 条决策不到 3 小时，证书 PDF 不外发（§3.2、§4.7）；合规上把后台"已上传证书"勾选挡在判定链外，硬拦只允许发生在定判 FAIL 或已确认真缺证上；风险是论文真值"无已验证 FAIL 案例"（§3.3、§5.5），拦截率必须自建带 FAIL 标注的评测集才可宣称。

### 场景2：标准换版与跨 SKU 共享报告对齐

- **业务问题**：EN 71-2 旧版号、ASTM F963-17 与 F963-23 并存于同一批供应商文档；一份 EN 71-1 报告同时支撑多个 SKU 与多个必测项。版本别名解析不了就把有证判成缺证，硬按类目切证据又会造出假缺证。
- **预期产出**：保守归一的实体对齐表（值 + 文书类型 + 型号码 + 签发方 + 页码 + 候选映射集 Λ_k），跨 SKU 的证据复用关系，以及"有歧义故未合并"的待人工清单——有歧义时保留候选、不合并实体（§2.2）。
- **三轨验证**：成本是别名字典的持续维护，论文侧 >80 条归一模式（§2.3）；合规上避免旧版号误判导致的错误拒上架与错误召回自证；风险是类目先验只能收窄检索、不能当硬约束，证据跨类目时必须允许扩搜（§2.2 末）。

## ③ 代码模板

```python
# 分层核验器骨架（arXiv:2607.15647 §2.1/§2.4/§2.6/§2.7）
# 规则形状 = 条目 → 判据 → 所需字段（Table 2）；三条证书判据为本卡自建，非论文内容
SHIP_DATE = "2026-12-17"
RULES = {
    "cert-valid-until": {"fields": ["cert_expiry"],
                         "judge": lambda v: v["cert_expiry"] >= SHIP_DATE},
    "eu-rep-present":   {"fields": ["eu_rep_name"],
                         "judge": lambda v: bool(v["eu_rep_name"])},
    "model-covered":    {"fields": ["report_models"],
                         "judge": lambda v: "SKU-8891" in v["report_models"]},
}

def promote(v, conf, tau):                       # Eq 18：tau=None 表示关闭提升（默认关闭）
    return "PASS" if (tau is not None and v == "INSUFFICIENT_DATA" and conf > tau) else v

def rule_layer(rid, values):                     # Eq 15：抽不到值 → INSUFFICIENT_DATA(γ=0)，定判 → γ_R=1.0
    spec = RULES[rid]                            # 键缺失=没抽到；值为空串=读到且确认留空，属违规
    missing = [f for f in spec["fields"] if values.get(f, None) is None]
    if missing:
        return "INSUFFICIENT_DATA", 0.0, missing
    return ("PASS" if spec["judge"](values) else "FAIL"), 1.0, []

def verify(rid, values, llm_v, llm_conf, tau=None):
    v = promote(llm_v, llm_conf, tau)            # 提升在数值核验之前（§2.7 末）
    r, gamma, missing = rule_layer(rid, values)
    if r in ("PASS", "FAIL"):                    # 非破坏性 override：仅定判才接管（§2.6）
        return r, "rule", missing
    return v, "llm", missing                     # 规则取不到值 → 保留上一态，绝不升 FAIL

def route(absent_in_corpus, missed_by_query):    # §2.4 末：真缺证 ≠ 我方漏读，两个终态
    if missed_by_query:
        return "RETRIEVAL_REWORK"
    if absent_in_corpus:
        return "BLOCKED_REQUEST_DOCS"
    return "NO_ACTION"

# 1) 过期证书：规则定判 FAIL 必须压过高置信模型 PASS（方向性）
assert verify("cert-valid-until", {"cert_expiry": "2025-11-01"}, "PASS", 0.95) == ("FAIL", "rule", [])
# 2) 有效期字段没抽到：保留 INSUFFICIENT_DATA，不得升级成 FAIL
assert verify("cert-valid-until", {}, "INSUFFICIENT_DATA", 0.40) == ("INSUFFICIENT_DATA", "llm", ["cert_expiry"])
# 3) 型号未覆盖 → 定判 FAIL；授权代表缺失 → 定判 FAIL（自建判据）
assert verify("model-covered", {"report_models": ["SKU-1001"]}, "PASS", 0.8)[0] == "FAIL"
assert verify("eu-rep-present", {"eu_rep_name": ""}, "PASS", 0.9)[0] == "FAIL"
# 4) τ 提升：仅在显式开启且规则无法定判时生效，默认 tau=None 关闭
assert verify("cert-valid-until", {}, "INSUFFICIENT_DATA", 0.72, tau=0.6) == ("PASS", "llm", ["cert_expiry"])
assert verify("cert-valid-until", {}, "INSUFFICIENT_DATA", 0.65)[0] == "INSUFFICIENT_DATA"
# 5) 提升在前、规则在后：被提升的 PASS 仍会被定判 FAIL 压掉（顺序语义）
assert verify("model-covered", {"report_models": ["SKU-1001"]}, "INSUFFICIENT_DATA", 0.9, tau=0.6)[0] == "FAIL"
# 6) 缺证路由：漏读与真缺是两个动作
assert route(True, False) == "BLOCKED_REQUEST_DOCS" and route(False, True) == "RETRIEVAL_REWORK"
assert route(True, True) == "RETRIEVAL_REWORK"          # 漏读优先，先补检索再谈索取
assert verify("cert-valid-until", {"cert_expiry": SHIP_DATE}, "PASS", 0.9)[0] == "PASS"        # 到期当日仍可上架
assert verify("cert-valid-until", {"cert_expiry": "2026-12-16"}, "PASS", 0.9)[0] == "FAIL"     # 早一天即拦，方向可测
print("三态判定 + 非破坏性 override + τ 提升顺序 + 缺证路由 自检通过")
print("[✓] 市场认证文书核验器自检通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-GCC-CPC-Document-Validator]]：CPSC 17 必填字段的完整性校验，是本卡规则层在美国市场的字段矩阵来源。
- **前置/可组合**：[[Skill-Product-Safety-Testing-Requirements]]：母婴品类必测项清单，决定规则库应覆盖哪些条目与判据。
- **可组合**：[[Skill-External-Lab-Report-Physical-Receipt-Reconciliation]]：把测试报告与实物回执对齐到同一实体，供型号覆盖规则消费。
- **可组合**：[[Skill-EviBench-Missing-Conflicting-Evidence]]：缺失与冲突证据的评测口径，对应第三态 INSUFFICIENT_DATA 的判定质量。
- **可组合**：[[Skill-Entity-Resolution-KG-Dedup]]：证书↔报告↔型号↔批次实体对齐的图侧实现，承担保守归一与候选集保留。
- **延伸技能**：[[Skill-Pre-Launch-Compliance-Gate]]：本卡三态作为上架门禁输入，BLOCKED 与定判 FAIL 才允许硬拦，其余转人工。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一张漏判的过期/型号不覆盖证书，对应的下架、海关扣货或召回自证成本常以万至数十万元计（业务假设口径）；本卡把"人翻数百页"换成 65 s/条目、单卡 8 GB 全量离线跑（§4.7），并把"没读到"从静默通过改成显式 BLOCKED。人工复核只消耗在定判 FAIL 与已确认真缺证上，这是可省下的审核工时来源。
- **收益不是自动的**：论文里规则层覆盖仅 12 条定量条目（§5.5），挂上规则后 Energy 类目 +19.1 pp 而 Sustainable Sites −45.1 pp（§4.2 Table 5）——规则库覆盖度与误伤是显式工程量，上线必须按类目分批灰度。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在母婴必测项矩阵与证书字段结构化、扫描件版面/分辨率解析、签发机构在册名单接入，不在判定架构本身。
- **优先级**：⭐⭐⭐⭐⭐；直接支撑 IO-08 产品准入与 BVS-04 新市场与合规上架，涉及质量放行与上市否决权，优先落地。
