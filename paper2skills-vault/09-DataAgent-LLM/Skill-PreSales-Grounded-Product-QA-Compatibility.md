---
doc_type: skill-card
module: 09-DataAgent-LLM
topic: 售前产品知识库接地问答与配件兼容核验
title: Skill-PreSales-Grounded-Product-QA-Compatibility
domain: 09-DataAgent-LLM
expert_seats: ["AGT-036"]
tags: [graph-rag, product-qa, compatibility-check, hallucination-guard, pre-sales, agt-036]
source: arxiv:2509.14267
created: 2026-12-02
roadmap_phase: phase4
---

# 售前产品知识库接地问答与配件兼容核验（Grounded Product QA & Compatibility Check）

> **归属数字专家**：`AGT-036`（安心 · 售前服务与购买指导） | **画布定位**：持续经营主链 · 产品问答、跨型号配件兼容性图谱核验与防幻觉回复

## ① 算法原理

母婴售前最高频且最易出错的问题是 **跨型号/跨品牌兼容性问答**（如：“这款便携温奶器的转接头能不能拧在 Philips Avent 宽口玻璃奶瓶上？”“这款推车睡篮适配器是否支持 2024 款车架？”）。纯文本向量检索（Naive RAG）极易把 A 型号的参数张冠李戴到 B 型号上，产生高成本退货与客诉。

参考电商客服图谱增强检索生成 **Graph-Enhanced RAG**（`arXiv:2509.14267`）与上下文感知商品问答（`arXiv:2508.01990`），本 Skill 采用 **关系图谱确定性核验 + 主文档溯源回答** 架构：
1. **双通道混合核验**：兼容边 `(Product_A, COMPATIBLE_WITH, Accessory_B, adapter_required)` 必须由结构化产品兼容矩阵精确命中，严禁大模型凭字面相似猜测。
2. **SKU 锚定防串味（Cross-SKU Contamination Guard）**：检索到的说明书文本块必须校验 `sku_id` 完全一致后才允许注入生成上下文；若兼容矩阵未收录该组合，明确回复 `UNVERIFIED_COMBINATION` 并提示实测口径。

## ② 母婴出海应用场景

1. **温奶器与全球主流奶瓶口径转接环核验**：秒级准确回答欧美买家关于 Dr. Brown's 窄口、Comotomo 硅胶瓶、Lansinoh 等十余种奶瓶是否直拧或需几号转接环。
2. **吸奶器硅胶喇叭罩尺码与老款主机兼容查询**：防止新老代次气路接口变更导致老客户买错配件。
3. **汽车安全座椅与推车 Travel System 卡座核对**：涉及行车与推行安全的连接件组合，未经官方测试矩阵显式标注 `VERIFIED` 一律禁止口头承诺兼容。

## ③ 代码模板

```python
from typing import Dict, List, Tuple


def verify_product_qa_compatibility(
    host_sku: str,
    target_item: str,
    compatibility_matrix: Dict[Tuple[str, str], Dict[str, str]],
    manual_chunks: List[Dict[str, str]],
) -> Dict[str, object]:
    """基于结构化兼容矩阵与 SKU 严格锚定文档块生成零幻觉售前核验结论."""
    edge = compatibility_matrix.get((host_sku, target_item))
    grounded_docs = [
        c["fact"] for c in manual_chunks if c.get("sku_id") == host_sku
    ]

    if edge is None:
        return {
            "status": "UNVERIFIED_DO_NOT_PROMISE",
            "adapter_needed": None,
            "grounded_facts": grounded_docs,
        }

    return {
        "status": edge["verdict"],
        "adapter_needed": edge.get("adapter", "NONE"),
        "grounded_facts": grounded_docs,
    }


if __name__ == "__main__":
    matrix = {
        ("WARMER-GO-V2", "AVENT-WIDE-NECK"): {"verdict": "COMPATIBLE_DIRECT", "adapter": "NONE"},
        ("WARMER-GO-V2", "DRBROWN-NARROW"): {"verdict": "COMPATIBLE_WITH_ADAPTER", "adapter": "ADPT-38MM"},
    }
    chunks = [
        {"sku_id": "WARMER-GO-V2", "fact": "Supports 5V/3A Type-C fast charging."},
        {"sku_id": "WARMER-OLD-V1", "fact": "Legacy barrel plug only."},
    ]
    r_ok = verify_product_qa_compatibility("WARMER-GO-V2", "DRBROWN-NARROW", matrix, chunks)
    assert r_ok["status"] == "COMPATIBLE_WITH_ADAPTER" and r_ok["adapter_needed"] == "ADPT-38MM"
    assert len(r_ok["grounded_facts"]) == 1

    r_unknown = verify_product_qa_compatibility("WARMER-GO-V2", "UNKNOWN-GLASS-JAR", matrix, chunks)
    assert r_unknown["status"] == "UNVERIFIED_DO_NOT_PROMISE"
    print(f"[✓] 售前产品知识库接地问答与兼容核验测试通过: adpt={r_ok['adapter_needed']} unk={r_unknown['status']}")
```

## ④ 技能关联

- **需求引导选购**：[Skill-PreSales-Need-Discovery-Guided-Selection](../05-推荐系统/Skill-PreSales-Need-Discovery-Guided-Selection.md)
- **多语种术语一致**：[Skill-Cross-Market-Terminology-Localization-Governance](../11-AI人文/Skill-Cross-Market-Terminology-Localization-Governance.md)

## ⑤ 商业价值评估

- **根治售前 AI 客服“乱答应兼容”引发的漏奶/退货差评**：把确定性关系查询与自然语言表达解耦。
- **带动高毛利转接环与原厂配件连带购买**：精准提示所需转接器编号，顺势提升客单价（AOV）。
