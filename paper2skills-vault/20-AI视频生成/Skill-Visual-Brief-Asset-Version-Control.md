---
title: Visual Brief & Asset Version Control — 视觉简报规范与素材版本追溯支持
doc_type: knowledge
module: 20-AI视频生成
topic: visual-brief-asset-version-control
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
expert_seats: ["AGT-031"]
source: arxiv-search:JarvisHub-EVF-Bench-asset-version
roadmap_phase: phase4
---

# Skill Card: Visual Brief & Asset Version Control — 视觉简报与素材版本控制

> **论文**：JarvisHub (Canvas-Native Asset State Tracking) & EVF-Bench E-Commerce Visual Evaluation (arXiv)
> **来源**：`arxiv-search:JarvisHub-EVF-Bench-asset-version` | **桥梁**: 20-AI视频生成 ↔ 13-广告分析 ↔ 21-合规决策 | **类型**: 创意制作支持 (`C-053`)
> **核心价值**：对应画布 **`C-053`（按需共用制作支持）** 与 **`AGT-031`（绘影 · 视觉视频与素材生产）** 三项技能（`SKILL-AGT-031-01` 视觉简报、`02` 视频制作协作、`03` 素材版本管理），将视觉需求拆解为结构化简报清单（产品主体保真、安全提示叠字、画幅比例、版权授权状态），并建立版本血缘树，严防“未过审旧版素材或无版权音乐误投线上”。

---

## ① 算法原理

### 核心思想

画布 `S-C053-01 / S-C053-02` 明确规定共用制作支持“按需介入、交领域核对，不循环证明有效”：

```
素材发布前版本与合规门控:
  Asset_Version(v_k) 必须绑定:
    1. 关联视觉简报 ID 与目标产品主体版本号 (Product_Twin_Rev)
    2. 版权与肖像授权状态 (Rights_Cleared == True)
    3. 来源领域业务 Owner 核对状态 (Domain_Signoff == True)
  若任一缺失 → 状态锁定 ASSET_DRAFT_NOT_FOR_PUBLISH
```

### R38 补强（U-2）：`Rights_Cleared` 从布尔位扩展为授权三元组

原门只校验 `Rights_Cleared == True` 一格勾选，把"授了什么用途、授到哪天、凭证来自谁"压成一个 bool；而误投
线上的事故恰好全落在这三个维度上（旧曲库授权只覆盖自然流量、授权已到期、来源凭证查不到）。扩展为：

```
Rights_Grant(v_k) = (scope, expires_on, source) 三元组:
  scope       已授权用途清单，必须覆盖本次投放所需用途 (required_scope ⊆ scope)
              不覆盖 → RIGHTS_SCOPE_NOT_COVERED
  expires_on  授权到期日 ISO-8601，含到期当日；空值或早于基准日 → RIGHTS_EXPIRED_OR_UNDATED
  source      来源凭证 ID（曲库订单号 / 达人合同号 / 生成许可台账号）；空 → RIGHTS_SOURCE_UNSPECIFIED
三元组每个维度各自单独出 blocker（素材库要能回答"缺哪一条"，而不是"没授权"一句话），
三条同时通过才等价于旧语义的 Rights_Cleared == True。
```

### R38 补强（U-2）：生成模型许可台账

采买素材的授权来自合同，AI 生成素材的授权来自**模型许可条款**，且按模型版本而变（同一模型不同版本、
不同接入渠道的商用条款可以相反）。原门没有这一维度，生成素材会被剪进成片后当作"自制素材"直接放行。补台账：

```
Generation_License(v_k) = (model_version, license_type, commercial_ok):
  素材由生成模型产出 → 必须挂台账条目，缺条目 → GENERATED_LICENSE_LEDGER_MISSING
  commercial_ok == False（厂商内部试用 / 非商用条款）→ GENERATED_LICENSE_NON_COMMERCIAL
  license_type 仅作审计留痕，放行判定只看 commercial_ok
台账按 model_version 建索引：模型升级或条款收紧时，可反查"哪些线上素材出自这一版模型"并批量回收。
```

---

## ② 母婴出海应用场景

### 场景：大促主图视频与达人混剪素材多版本迭代追溯（`C-053` / `AD-04` / `AGT-031`）

**业务痛点**：一个爆款推车视频迭代了 8 个版本（改过价格贴片、换过 BGM 版权曲库、修正过安全月龄字幕），广告投放误把未授权 BGM 的 `v3` 版推上了 Meta 广告账户导致版权下架。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`AGT-031`（绘影 · 视觉视频与素材生产），落地 `SKILL-AGT-031-01..03`。
- **不越权红线（`C-053` 核对门控）**：**制作支持产物必须交由来源业务领域核对，不得自证有效；未完成版权/肖像授权或产品安全合规核对的素材版本严禁对外发布**。

### 场景补强（R38 / U-2）：AI 生成空镜的许可台账缺口（`C-053` / `AGT-031` / `CO-02`）

**业务痛点**：Q4 大促推车主图视频里有 6 秒产品空镜由第三方图生视频模型产出，剪辑师在素材库把它登记成
"自制素材"，`Rights_Cleared` 勾了 `True`。该模型当时接入的是厂商内部试用许可（不可商用），素材审核回溯后
整条广告组下架；更麻烦的是没有 `model_version` 记录，无法判断同期投放的另外 11 条成片是否用了同一版模型，
只能全部人工重看。三元组 + 台账后，这类素材在门控处直接吃 `GENERATED_LICENSE_LEDGER_MISSING` /
`GENERATED_LICENSE_NON_COMMERCIAL`，且台账可按模型版本批量回捞。

**授权三元组的落地口径**（母婴出海常见三种凭证）：曲库订阅订单（scope 仅覆盖自有渠道，付费投放需另购）、
达人混剪合同（scope 与期限写在授权书里，常见 90 天）、生成模型许可（scope 由条款决定，随模型版本变化）。

---

## ③ 代码模板

```python
"""
Visual Brief & Asset Version Control
AGT-031 / C-053 素材版本血缘、授权三元组、生成模型许可台账与领域核对发布门控
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

AS_OF = "2026-12-18"            # 门控基准日固定，不读时钟，保证三 seed 复跑逐字节一致
ACTIVE_SPEC = "SPEC-2026-R2"    # 当前生效的产品主体规格版本
REQUIRED_SCOPE = "paid_social"   # 本次投放渠道所需的授权用途

SCOPE_ORG = ("organic_social",)
SCOPE_ORG_PAID = ("organic_social", "paid_social")


@dataclass(frozen=True)
class RightsGrant:
    """版权 / 肖像授权三元组：范围 + 期限 + 来源凭证（取代原来的 rights_cleared 单布尔位）。"""
    scope: Tuple[str, ...]   # 已授权用途清单
    expires_on: str          # 期限 ISO-8601 日期，含到期当日；空串 = 未登记期限
    source: str              # 来源凭证 ID：曲库订单号 / 达人合同号 / 生成许可台账号


@dataclass(frozen=True)
class GenerationLicense:
    """生成模型许可台账条目：每个生成素材必须挂一条。"""
    model_version: str       # 如 "hunyuan-video-1.5"
    license_type: str        # 如 "vendor-internal-trial"；仅作审计留痕
    commercial_ok: bool      # 可商用标记：真正的放行依据


@dataclass(frozen=True)
class CreativeAssetVersion:
    asset_id: str
    version: str
    product_spec_rev: str
    rights: RightsGrant
    domain_signed_off: bool
    generated: bool = False
    provenance: Optional[GenerationLicense] = None


def verify_asset_release(a: CreativeAssetVersion, active_spec_rev: str,
                         required_scope: str, as_of: str) -> Dict[str, object]:
    blockers: List[str] = []
    if a.product_spec_rev != active_spec_rev:
        blockers.append("STALE_PRODUCT_SPEC_VERSION")
    if required_scope not in a.rights.scope:
        blockers.append("RIGHTS_SCOPE_NOT_COVERED")
    # ISO-8601 日期串字典序即时间序，无需解析
    if not a.rights.expires_on or a.rights.expires_on < as_of:
        blockers.append("RIGHTS_EXPIRED_OR_UNDATED")
    if not a.rights.source.strip():
        blockers.append("RIGHTS_SOURCE_UNSPECIFIED")
    if not a.domain_signed_off:
        blockers.append("MISSING_DOMAIN_OWNER_SIGNOFF_C053")
    if a.generated and a.provenance is None:
        blockers.append("GENERATED_LICENSE_LEDGER_MISSING")
    if a.provenance is not None and not a.provenance.commercial_ok:
        blockers.append("GENERATED_LICENSE_NON_COMMERCIAL")
    return {
        "asset_id": f"{a.asset_id}@{a.version}",
        "status": "RELEASE_ELIGIBLE" if not blockers else "ASSET_HOLD",
        "blockers": blockers,
        "rights_triple": {
            "scope": list(a.rights.scope),
            "expires_on": a.rights.expires_on,
            "source": a.rights.source,
        },
        "generation_ledger": None if a.provenance is None else {
            "model_version": a.provenance.model_version,
            "license_type": a.provenance.license_type,
            "commercial_ok": a.provenance.commercial_ok,
        },
    }


FIXTURE: List[Tuple[str, CreativeAssetVersion, List[str]]] = [
    ("v3 旧规格 + BGM 只授自然流量",
     CreativeAssetVersion("VID-STROLLER-Q4", "v3", "SPEC-2026-R1",
                          RightsGrant(SCOPE_ORG, "2027-03-31", "MCLIB-2024-0912"), True),
     ["STALE_PRODUCT_SPEC_VERSION", "RIGHTS_SCOPE_NOT_COVERED"]),
    ("v4 三元组齐全（采买素材，无生成台账）",
     CreativeAssetVersion("VID-STROLLER-Q4", "v4", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "2027-03-31", "MCLIB-2026-1180"), True),
     []),
    ("v5 AI 生成空镜但缺许可台账",
     CreativeAssetVersion("VID-STROLLER-Q4", "v5", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "2027-06-30", "GENLEDGER-2026-1180"),
                          True, generated=True),
     ["GENERATED_LICENSE_LEDGER_MISSING"]),
    ("v6 生成模型为内部试用许可不可商用",
     CreativeAssetVersion("VID-STROLLER-Q4", "v6", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "2027-06-30", "GENLEDGER-2026-1207"),
                          True, generated=True,
                          provenance=GenerationLicense("wan-2.1-14b", "vendor-internal-trial", False)),
     ["GENERATED_LICENSE_NON_COMMERCIAL"]),
    ("v7 BGM 授权已于 2026-12-01 到期",
     CreativeAssetVersion("VID-STROLLER-Q4", "v7", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "2026-12-01", "MCLIB-2025-0433"), True),
     ["RIGHTS_EXPIRED_OR_UNDATED"]),
    ("v8 到期日恰为基准日（含当日，边界应放行）",
     CreativeAssetVersion("VID-STROLLER-Q4", "v8", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, AS_OF, "MCLIB-2025-0433"), True),
     []),
    ("v9 生成素材台账齐全可商用",
     CreativeAssetVersion("VID-STROLLER-Q4", "v9", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "2027-06-30", "GENLEDGER-2026-1215"),
                          True, generated=True,
                          provenance=GenerationLicense("hunyuan-video-1.5", "openrail-derivative", True)),
     []),
    ("v10 达人混剪：期限空 + 来源空 + 未经领域核对",
     CreativeAssetVersion("VID-KOLMIX-CARRIAGE", "v1", ACTIVE_SPEC,
                          RightsGrant(SCOPE_ORG_PAID, "", "   "), False),
     ["RIGHTS_EXPIRED_OR_UNDATED", "RIGHTS_SOURCE_UNSPECIFIED",
      "MISSING_DOMAIN_OWNER_SIGNOFF_C053"]),
]


def run_demo():
    print("Visual Brief & Asset Version Control — AGT-031 素材版本门控")
    v3 = next(a for n, a, _ in FIXTURE if n.startswith("v3"))
    v4 = next(a for n, a, _ in FIXTURE if n.startswith("v4"))
    r3 = verify_asset_release(v3, ACTIVE_SPEC, REQUIRED_SCOPE, AS_OF)
    r4 = verify_asset_release(v4, ACTIVE_SPEC, REQUIRED_SCOPE, AS_OF)
    print(f"  -> {r3}")
    print(f"  -> {r4}")
    assert r3["status"] == "ASSET_HOLD" and len(r3["blockers"]) == 2
    assert r4["status"] == "RELEASE_ELIGIBLE"

    print(f"  fixture 基准日 {AS_OF} / 生效规格 {ACTIVE_SPEC} / 所需授权范围 {REQUIRED_SCOPE}")
    for i, (name, asset, expected) in enumerate(FIXTURE, 1):
        r = verify_asset_release(asset, ACTIVE_SPEC, REQUIRED_SCOPE, AS_OF)
        want = "RELEASE_ELIGIBLE" if not expected else "ASSET_HOLD"
        print(f"  [{i}] {name} -> {asset.asset_id}@{asset.version} {r['status']} {r['blockers']}")
        assert r["status"] == want, (name, r["status"], want)
        assert r["blockers"] == expected, (name, r["blockers"], expected)
    print("[✓] Visual Brief & Asset Version Control 测试通过")


if __name__ == "__main__":
    run_demo()
```

### 最小 fixture（输入 → 期望输出，断言兜底）

门控基准日 `AS_OF = 2026-12-18`、生效规格 `ACTIVE_SPEC = SPEC-2026-R2`、所需授权范围 `REQUIRED_SCOPE = paid_social`。
`run_demo()` 对每例断言 `blockers` 与期望**完全相等**（不是只判 status），下表即 `FIXTURE` 的逐例口径：

| # | 输入（素材版本） | scope / expires_on / source | generated + 台账 | signoff | 期望输出 |
|---|---|---|---|---|---|
| 1 | `VID-STROLLER-Q4@v3`（`SPEC-2026-R1`） | `organic_social` / 2027-03-31 / `MCLIB-2024-0912` | — | ✓ | `ASSET_HOLD`：`STALE_PRODUCT_SPEC_VERSION`, `RIGHTS_SCOPE_NOT_COVERED` |
| 2 | `@v4` 采买素材三元组齐全 | `organic+paid` / 2027-03-31 / `MCLIB-2026-1180` | — | ✓ | `RELEASE_ELIGIBLE`，无 blocker |
| 3 | `@v5` AI 生成空镜未挂台账 | `organic+paid` / 2027-06-30 / `GENLEDGER-2026-1180` | ✓ / 无条目 | ✓ | `ASSET_HOLD`：`GENERATED_LICENSE_LEDGER_MISSING` |
| 4 | `@v6` `wan-2.1-14b` 内部试用许可 | `organic+paid` / 2027-06-30 / `GENLEDGER-2026-1207` | ✓ / `commercial_ok=False` | ✓ | `ASSET_HOLD`：`GENERATED_LICENSE_NON_COMMERCIAL` |
| 5 | `@v7` BGM 授权 2026-12-01 到期 | `organic+paid` / 2026-12-01 / `MCLIB-2025-0433` | — | ✓ | `ASSET_HOLD`：`RIGHTS_EXPIRED_OR_UNDATED` |
| 6 | `@v8` 到期日恰为基准日（边界） | `organic+paid` / 2026-12-18 / `MCLIB-2025-0433` | — | ✓ | `RELEASE_ELIGIBLE`（期限含到期当日） |
| 7 | `@v9` `hunyuan-video-1.5` 可商用 | `organic+paid` / 2027-06-30 / `GENLEDGER-2026-1215` | ✓ / `commercial_ok=True` | ✓ | `RELEASE_ELIGIBLE` |
| 8 | `VID-KOLMIX-CARRIAGE@v1` 达人混剪 | `organic+paid` / 空 / 空白 | — | ✗ | `ASSET_HOLD`：`RIGHTS_EXPIRED_OR_UNDATED`, `RIGHTS_SOURCE_UNSPECIFIED`, `MISSING_DOMAIN_OWNER_SIGNOFF_C053` |

### R38 补强复跑记录（U-2 · 席位 `AGT-031`）

- **抽取方式**：把 ③ 代码块原样写入 `tmp/scratch/tmp-visual-brief-asset-version-control-r38-u2.py`（文件名带本项 id 后缀防并行覆写），复跑命令 `python3 -I -W error`（随机盐三跑）与 `PYTHONHASHSEED=<1|7|42> python3 -S -W error`（真定盐三跑，须去掉 `-I`，因 `-I` 隐含 `-E` 会屏蔽该环境变量），Python 3.12.13；原记的 `-X hashseed=<1|7|42>` 钉不住种子——CPython 3.12 既不识别 `hashseed` 也不识别 `hash_seed`，未知 `-X` 键被静默收下只落进 `sys._xoptions`，所谓「三跑」其实是三次随机盐跑。
- **哈希口径如实写**：`-I` 已隐含 `-E`（同时屏蔽环境变量与脚本目录进 `sys.path`），所以下面「三 seed 结果」那三跑是三次**随机盐**跑，原记「随机化由 `-X hashseed` 显式固定」不成立（该键与 `hash_seed` 均不被 CPython 3.12 识别，静默落进 `sys._xoptions`）；钉盐必须走环境变量并去掉 `-I`，即 `PYTHONHASHSEED=<1|7|42> python3 -S -W error`。按此定盐复跑三颗，stdout MD5 与随机盐三跑同为 `28e15822a39f666e82d5fe04fa623f50`，退出码 0、stderr 0 字节、末行仍以 `[✓]` 开头，故结论是**输出与哈希盐无关**而非「三颗种子一致」。门控输出全部走 list/tuple 与插入序 dict，无 set 参与打印。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `28e15822a39f666e82d5fe04fa623f50`（逐字节一致），末行均为 `[✓] Visual Brief & Asset Version Control 测试通过`。
- **分支咬住说明**：`FIXTURE` 8 例逐条断言 blocker 列表完全相等，7 类 blocker 分支各被命中一次以上——`STALE_PRODUCT_SPEC_VERSION`(例1)、`RIGHTS_SCOPE_NOT_COVERED`(例1)、`RIGHTS_EXPIRED_OR_UNDATED` 的**到期**与**空值两条臂**(例5 / 例8)、`RIGHTS_SOURCE_UNSPECIFIED`(例8，来源为空白串)、`MISSING_DOMAIN_OWNER_SIGNOFF_C053`(例8)、`GENERATED_LICENSE_LEDGER_MISSING`(例3)、`GENERATED_LICENSE_NON_COMMERCIAL`(例4)；例6 把"到期日 == 基准日含当日放行"这条边界钉住，例7 钉住"有台账且可商用"的正向臂。原 v3 两 blocker、v4 放行两条断言保留未改。
- **未覆盖**：真实素材库/ DAM 的字段落地与厂商许可条款归档未跑（本卡只有内存 fixture）；`license_type` 取值域未做白名单校验（按设计只留痕不判定）。

---

## ④ 技能关联

- **上游协同**：[[Skill-Brand-Voice-Consistency-Compliance-Scorer]]（文案宣称合规校验）
- **协同专家**：`AGT-031`（绘影）↔ `AGT-028`（译境，多语字幕）↔ `AGT-021/023`（渠道核对放行）
- **延伸参考**：[[Skill-AI-Product-Video-Script-Generator]]（脚本生成前置）
- **同域协同（R38 补强）**：[[Skill-Brand-Channel-Spec-Asset-Acceptance-Gate]]（三元组 `scope` 需按投放渠道拆档，验收门与发布门共用同一份渠道规格）、[[Skill-Video-Production-Collaboration-Shot-Compliance]]（镜头级合规与授权登记在同一版本血缘上核对）

---

## ⑤ 商业价值评估

- **适用优先级**：消除 `AGT-031` 零覆盖空白并落地画布 `C-053` 共用制作支持契约。
- **预期价值**：杜绝错用旧版产品参数或未授权音视频素材导致的版权下架事故。
- **实施难度**：⭐⭐☆☆☆（在素材库元数据中增加版本与授权状态校验即可落地）。
- **补强增量（R38 / U-2）**：三元组与生成台账把授权判定从"能否勾选"变成"可审计、可回捞"——到期与范围缺口
  能在投放前一批筛出，厂商条款收紧或模型升级时可按 `model_version` 反查受影响线上素材批量下架，
  不再依赖人工重看成片；价值集中在避免整账户级版权下架与投放中断。
- **增量成本**：主要不在门控逻辑（仍是字段校验），而在**历史素材回填**与厂商许可条款归档；建议只对新增素材强制、
  存量素材按投放量倒序回填。实施难度较原布尔门约 +1 档，不改动上方 ⭐⭐☆☆☆ 的原始档位结论。
