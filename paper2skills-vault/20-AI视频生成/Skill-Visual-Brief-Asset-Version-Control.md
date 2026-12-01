---
title: Visual Brief & Asset Version Control — 视觉简报规范与素材版本追溯支持
doc_type: knowledge
module: 20-AI视频生成
topic: visual-brief-asset-version-control
status: stable
created: 2026-12-01
updated: 2026-12-01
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

---

## ② 母婴出海应用场景

### 场景：大促主图视频与达人混剪素材多版本迭代追溯（`C-053` / `AD-04` / `AGT-031`）

**业务痛点**：一个爆款推车视频迭代了 8 个版本（改过价格贴片、换过 BGM 版权曲库、修正过安全月龄字幕），广告投放误把未授权 BGM 的 `v3` 版推上了 Meta 广告账户导致版权下架。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`AGT-031`（绘影 · 视觉视频与素材生产），落地 `SKILL-AGT-031-01..03`。
- **不越权红线（`C-053` 核对门控）**：**制作支持产物必须交由来源业务领域核对，不得自证有效；未完成版权/肖像授权或产品安全合规核对的素材版本严禁对外发布**。

---

## ③ 代码模板

```python
"""
Visual Brief & Asset Version Control
AGT-031 / C-053 素材版本血缘、版权授权与领域核对发布门控
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class CreativeAssetVersion:
    asset_id: str
    version: str
    product_spec_rev: str
    rights_cleared: bool
    domain_signed_off: bool


def verify_asset_release(a: CreativeAssetVersion, active_spec_rev: str) -> Dict[str, object]:
    blockers = []
    if a.product_spec_rev != active_spec_rev:
        blockers.append("STALE_PRODUCT_SPEC_VERSION")
    if not a.rights_cleared:
        blockers.append("COPYRIGHT_OR_TALENT_RIGHTS_MISSING")
    if not a.domain_signed_off:
        blockers.append("MISSING_DOMAIN_OWNER_SIGNOFF_C053")
    return {
        "asset_id": f"{a.asset_id}@{a.version}",
        "status": "RELEASE_ELIGIBLE" if not blockers else "ASSET_HOLD",
        "blockers": blockers,
    }


def run_demo():
    v3 = CreativeAssetVersion("VID-STROLLER-Q4", "v3", product_spec_rev="SPEC-2026-R1", rights_cleared=False, domain_signed_off=True)
    v4 = CreativeAssetVersion("VID-STROLLER-Q4", "v4", product_spec_rev="SPEC-2026-R2", rights_cleared=True, domain_signed_off=True)
    print("Visual Brief & Asset Version Control — AGT-031 素材版本门控")
    r3 = verify_asset_release(v3, active_spec_rev="SPEC-2026-R2")
    r4 = verify_asset_release(v4, active_spec_rev="SPEC-2026-R2")
    print(f"  -> {r3}")
    print(f"  -> {r4}")
    assert r3["status"] == "ASSET_HOLD" and len(r3["blockers"]) == 2
    assert r4["status"] == "RELEASE_ELIGIBLE"
    print("[✓] Visual Brief & Asset Version Control 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Brand-Voice-Consistency-Compliance-Scorer]]（文案宣称合规校验）
- **协同专家**：`AGT-031`（绘影）↔ `AGT-028`（译境，多语字幕）↔ `AGT-021/023`（渠道核对放行）
- **延伸参考**：[[Skill-AI-Product-Video-Script-Generator]]（脚本生成前置）

---

## ⑤ 商业价值评估

- **适用优先级**：消除 `AGT-031` 零覆盖空白并落地画布 `C-053` 共用制作支持契约。
- **预期价值**：杜绝错用旧版产品参数或未授权音视频素材导致的版权下架事故。
- **实施难度**：⭐⭐☆☆☆（在素材库元数据中增加版本与授权状态校验即可落地）。
