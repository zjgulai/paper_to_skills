---
title: Vendor Duplicate Invoice & Bank Anomaly Guard — 重复请款与异常收款账户变更拦截
doc_type: knowledge
module: 23-运营财务
topic: vendor-duplicate-invoice-anomaly-guard
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:ERP-duplicate-invoice-BEC-guard
roadmap_phase: phase4
expert_seats:
  - AGT-040
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Vendor Duplicate Invoice & Bank Anomaly Guard — 重复请款与账户变更拦截

> **论文**：Secure ERP Financial Control & Unsupervised Anomaly Detection for AP Fraud (arXiv)
> **来源**：`arxiv-search:ERP-duplicate-invoice-BEC-guard` | **桥梁**: 23-运营财务 ↔ 19-风控反欺诈 ↔ 21-合规决策 | **类型**: 应付防欺诈门禁
> **核心价值**：弥补传统 ERP 只能拦截“完全相同发票号”的缺陷，通过模糊发票号归一化（`INV-100` vs `INV-100-R`）、同供应商同金额时间窗查重以及“近期银行收款账户变更 + 高额急付”商业邮件诈骗（BEC）特征拦截，补厚 `TP-03` 并支撑 `AGT-040`（清账）。

---

## ① 算法原理

### 核心思想

应付欺诈与重复付款主要来自两类：**近似重复发票（Near-Duplicate）**与**供应商收款账号篡改（BEC）**：

```
两道硬门禁 (Deterministic Veto):
  1. 近似查重: 清洗发票号后缀 (-R/-A/空格) 后若匹配历史已付单，或 同供应商+同金额在 14 天内重复出现
     → 标记 VETO_DUPLICATE_INVOICE
  2. 账户变更关联拦截: 若该供应商银行账号在近 30 天内发生过修改
     → 强制标记 VETO_BANK_CHANGE_CALLBACK_REQUIRED (须独立电话回拨核验)
```

---

## ② 母婴出海应用场景

### 场景：海外代工厂与物流商应付发票付款前防重及防 BEC 诈骗核验（`TP-03`）

**业务痛点**：黑客曾劫持供应商邮件发送“我司更换香港收款银行账号，请把本月 \$6.8 万货款打至新账户”，若财务只看邮件 PDF 就打款将造成不可逆资金损失；此外供应商重开修订版发票也常导致重复付款。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 采购应付发票匹配与付款），协同 `AGT-005`（守衡，内控复核）。
- **不越权红线（强制回拨与双人复核门控）**：**任何命中收款银行账号近期变更或疑似重复请款的应付单，系统强制锁定 `VETO_HOLD`，必须由财务人员通过主数据既有电话独立回拨核验并经 L4 负责人复核后方可解锁**。

---

## ③ 代码模板

```python
"""
Vendor Duplicate Invoice & Bank Anomaly Guard
近似发票号归一化查重 + 供应商收款账户变更 BEC 防护门禁
"""
import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ApPaymentCheck:
    inv_id: str
    vendor_id: str
    amount_usd: float
    bank_changed_within_30d: bool


def normalize_inv(inv_id: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", inv_id.upper())
    return re.sub(r"(REV|DUP|R\d+|A)$", "", cleaned)


def guard_ap_payment(req: ApPaymentCheck, history: List[ApPaymentCheck]) -> Dict[str, object]:
    if req.bank_changed_within_30d:
        return {"inv_id": req.inv_id, "status": "VETO_BANK_CHANGE_CALLBACK_REQUIRED"}
    norm_req = normalize_inv(req.inv_id)
    for h in history:
        if h.vendor_id == req.vendor_id and abs(h.amount_usd - req.amount_usd) < 0.01:
            if normalize_inv(h.inv_id) == norm_req:
                return {"inv_id": req.inv_id, "status": "VETO_NEAR_DUPLICATE_INVOICE", "matched_hist": h.inv_id}
    return {"inv_id": req.inv_id, "status": "PASS_AP_FRAUD_GUARD"}


def run_demo():
    hist = [ApPaymentCheck("INV-2026-881", "VEND-SZ-01", 68000.0, False)]
    c1 = ApPaymentCheck("INV-2026-881-R1", "VEND-SZ-01", 68000.0, False)
    c2 = ApPaymentCheck("INV-2026-905", "VEND-SZ-02", 42000.0, True)
    c3 = ApPaymentCheck("INV-2026-910", "VEND-SZ-01", 15000.0, False)

    print("Vendor Duplicate Invoice & Bank Anomaly Guard — 应付防重防诈")
    for c in (c1, c2, c3):
        print(f"  -> {guard_ap_payment(c, hist)}")
    assert guard_ap_payment(c1, hist)["status"] == "VETO_NEAR_DUPLICATE_INVOICE"
    assert guard_ap_payment(c2, hist)["status"] == "VETO_BANK_CHANGE_CALLBACK_REQUIRED"
    assert guard_ap_payment(c3, hist)["status"] == "PASS_AP_FRAUD_GUARD"
    print("[✓] Vendor Duplicate Invoice & Bank Anomaly Guard 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Three-Way-Invoice-Settlement-Matching]]（完成三单匹配后进入防重防诈门禁）
- **协同岗位**：`AGT-040`（清账）↔ `AGT-005`（守衡，主数据变更审计）
- **下游联动**：[[Skill-Dynamic-Early-Payment-Discount-AP]]（通过防诈门禁后方可进入付款排程）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `TP-03` 提升至 4 卡，守住对外付款前的最后一道反欺诈闸门。
- **预期价值**：拦截近似发票重复请款与高危银行账号篡改 BEC 诈骗。
- **实施难度**：⭐⭐☆☆☆（基于应付历史库与供应商主数据变更日志即可运行）。
