"""面向 Sage 四类强制核算器的确定性算术。

出口均为十进制精确字符串或最小货币整数；缺依据输入一律返回
INDETERMINATE_MISSING_INPUT，严禁由 LLM 自由生成估算数字。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

INDETERMINATE_MISSING_INPUT = "INDETERMINATE_MISSING_INPUT"

CALCULATOR_KINDS = (
    "margin_breakeven_roas",
    "first_leg_volumetric_freight",
    "listing_compliance_threshold",
    "tiered_1688_procurement_quote",
)

CURRENCY_CODES = ("USD", "EUR", "GBP", "CNY", "JPY", "CAD", "AUD")

# 最小货币单位（分）。外部传入 DecimalString 时按该精度（最多 6 位小数）保留。
MONEY_QUANT = Decimal("0.000001")
VOLUMETRIC_FACTOR_DEFAULT = Decimal("6000")


class CalculatorError(ValueError):
    """核算器输入不完整或参数非法。"""


def _money(value: Any) -> Decimal:
    if value is None or value == "":
        raise CalculatorError(INDETERMINATE_MISSING_INPUT)
    try:
        dec = Decimal(str(value))
    except Exception as exc:  # noqa: BLE001 - 任何解析失败都视为缺输入
        raise CalculatorError(INDETERMINATE_MISSING_INPUT) from exc
    if not dec.is_finite():
        raise CalculatorError(INDETERMINATE_MISSING_INPUT)
    return dec


def _money_str(value: Decimal) -> str:
    return str(value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP))


def _positive(value: Decimal, field: str) -> Decimal:
    if value <= 0:
        raise CalculatorError(f"{field} must be positive, got {value}")
    return value


def _require_positive(value: Any, field: str) -> Decimal:
    dec = _money(value)
    return _positive(dec, field)


def _require_non_negative(value: Any, field: str) -> Decimal:
    dec = _money(value)
    if dec < 0:
        raise CalculatorError(f"{field} must be non-negative, got {dec}")
    return dec


def _require_currency(value: Any) -> str:
    if not isinstance(value, str) or value.upper() not in CURRENCY_CODES:
        raise CalculatorError(INDETERMINATE_MISSING_INPUT)
    return value.upper()


@dataclass(frozen=True)
class MarginBreakevenRoasInputs:
    revenue: Decimal
    cost: Decimal
    currency: str


@dataclass(frozen=True)
class MarginBreakevenRoasOutputs:
    gross_margin: str  # DecimalString
    breakeven_roas: str  # DecimalString
    currency: str


def margin_breakeven_roas(
    revenue: Any, cost: Any, currency: Any
) -> MarginBreakevenRoasOutputs:
    """毛利与保本 ROAS。

    毛利率 = (收入 - 商品成本) / 收入；保本 ROAS = 1 / 毛利率 = 收入 / (收入 - 成本)。
    缺收入或成本输入一律返回 INDETERMINATE_MISSING_INPUT。
    """
    revenue_d = _require_positive(revenue, "revenue")
    cost_d = _require_non_negative(cost, "cost")
    currency_d = _require_currency(currency)
    if cost_d >= revenue_d:
        raise CalculatorError("cost must be less than revenue for a valid margin")
    margin = (revenue_d - cost_d) / revenue_d
    breakeven = revenue_d / (revenue_d - cost_d)
    return MarginBreakevenRoasOutputs(
        gross_margin=_money_str(margin),
        breakeven_roas=_money_str(breakeven),
        currency=currency_d,
    )


@dataclass(frozen=True)
class FirstLegVolumetricFreightInputs:
    length_cm: Decimal
    width_cm: Decimal
    height_cm: Decimal
    weight_kg: Decimal
    volumetric_factor: Decimal
    rate_per_kg: Decimal
    currency: str


@dataclass(frozen=True)
class FirstLegVolumetricFreightOutputs:
    volumetric_weight_kg: str
    chargeable_weight_kg: str
    freight_cost: str
    currency: str


def first_leg_volumetric_freight(
    length_cm: Any,
    width_cm: Any,
    height_cm: Any,
    weight_kg: Any,
    volumetric_factor: Any = VOLUMETRIC_FACTOR_DEFAULT,
    rate_per_kg: Any = None,
    currency: Any = None,
) -> FirstLegVolumetricFreightOutputs:
    """头程材积重与阶梯运费。

    体积重 = 长 x 宽 x 高 / 体积因子；计费重 = max(实重, 体积重)；
    运费 = 计费重 x 单价。缺尺寸或重量一律 INDETERMINATE_MISSING_INPUT。
    """
    length_d = _require_positive(length_cm, "length_cm")
    width_d = _require_positive(width_cm, "width_cm")
    height_d = _require_positive(height_cm, "height_cm")
    weight_d = _require_positive(weight_kg, "weight_kg")
    factor_d = _require_positive(volumetric_factor, "volumetric_factor") if volumetric_factor is not None else VOLUMETRIC_FACTOR_DEFAULT
    rate_d = _require_positive(rate_per_kg, "rate_per_kg") if rate_per_kg is not None else _require_positive(0, "rate_per_kg")
    currency_d = _require_currency(currency)
    volumetric_weight = (length_d * width_d * height_d) / factor_d
    chargeable = max(weight_d, volumetric_weight)
    freight = chargeable * rate_d
    return FirstLegVolumetricFreightOutputs(
        volumetric_weight_kg=_money_str(volumetric_weight),
        chargeable_weight_kg=_money_str(chargeable),
        freight_cost=_money_str(freight),
        currency=currency_d,
    )


@dataclass(frozen=True)
class ListingComplianceInputs:
    length_cm: Decimal
    width_cm: Decimal
    height_cm: Decimal
    max_length_cm: Decimal
    max_width_cm: Decimal
    max_height_cm: Decimal
    weight_kg: Decimal | None
    max_weight_kg: Decimal | None


@dataclass(frozen=True)
class ListingComplianceOutputs:
    compliant: bool
    exceed_dims: list[str]
    currency: str  # 占位，合规判断不涉及币种，保留字段以符合统一契约


def listing_compliance_threshold(
    length_cm: Any,
    width_cm: Any,
    height_cm: Any,
    max_length_cm: Any,
    max_width_cm: Any,
    max_height_cm: Any,
    weight_kg: Any = None,
    max_weight_kg: Any = None,
    currency: Any = None,
) -> ListingComplianceOutputs:
    """平台 Listing 硬性合规尺寸/阈值。

    任何一项超出上限即非合规；缺尺寸或上限输入一律
    INDETERMINATE_MISSING_INPUT。
    """
    length_d = _require_positive(length_cm, "length_cm")
    width_d = _require_positive(width_cm, "width_cm")
    height_d = _require_positive(height_cm, "height_cm")
    max_length_d = _require_positive(max_length_cm, "max_length_cm")
    max_width_d = _require_positive(max_width_cm, "max_width_cm")
    max_height_d = _require_positive(max_height_cm, "max_height_cm")
    currency_d = _require_currency(currency)
    weight_d = _money(weight_kg) if weight_kg is not None else None
    max_weight_d = _money(max_weight_kg) if max_weight_kg is not None else None

    exceed: list[str] = []
    if length_d > max_length_d:
        exceed.append("length")
    if width_d > max_width_d:
        exceed.append("width")
    if height_d > max_height_d:
        exceed.append("height")
    if weight_d is not None and max_weight_d is not None and weight_d > max_weight_d:
        exceed.append("weight")
    return ListingComplianceOutputs(
        compliant=len(exceed) == 0,
        exceed_dims=exceed,
        currency=currency_d,
    )


@dataclass(frozen=True)
class Tiered1688ProcurementQuoteInputs:
    quantity: Decimal
    tiers: list[tuple[Decimal, Decimal]]  # (min_qty, unit_price)
    currency: str


@dataclass(frozen=True)
class Tiered1688ProcurementQuoteOutputs:
    applicable_min_qty: str
    unit_price: str
    total_price: str
    currency: str


def tiered_1688_procurement_quote(
    quantity: Any, tiers: Any, currency: Any
) -> Tiered1688ProcurementQuoteOutputs:
    """1688 阶梯采购报价。

    取 quantity >= min_qty 且 min_qty 最大的阶梯，总价 = quantity x 单价。
    阶梯为 [(min_qty, unit_price), ...]；缺 quantity 或 tiers 一律
    INDETERMINATE_MISSING_INPUT。
    """
    qty_d = _require_positive(quantity, "quantity")
    currency_d = _require_currency(currency)
    if not isinstance(tiers, (list, tuple)) or len(tiers) == 0:
        raise CalculatorError(INDETERMINATE_MISSING_INPUT)
    parsed: list[tuple[Decimal, Decimal]] = []
    for tier in tiers:
        if not isinstance(tier, (list, tuple)) or len(tier) != 2:
            raise CalculatorError(INDETERMINATE_MISSING_INPUT)
        min_qty_d = _require_positive(tier[0], "min_qty")
        price_d = _require_non_negative(tier[1], "unit_price")
        parsed.append((min_qty_d, price_d))
    applicable = [t for t in parsed if qty_d >= t[0]]
    if not applicable:
        raise CalculatorError(INDETERMINATE_MISSING_INPUT)
    min_qty, price = max(applicable, key=lambda t: t[0])
    total = qty_d * price
    return Tiered1688ProcurementQuoteOutputs(
        applicable_min_qty=_money_str(min_qty),
        unit_price=_money_str(price),
        total_price=_money_str(total),
        currency=currency_d,
    )


__all__ = [
    "INDETERMINATE_MISSING_INPUT",
    "CALCULATOR_KINDS",
    "CURRENCY_CODES",
    "CalculatorError",
    "MarginBreakevenRoasInputs",
    "MarginBreakevenRoasOutputs",
    "FirstLegVolumetricFreightInputs",
    "FirstLegVolumetricFreightOutputs",
    "ListingComplianceInputs",
    "ListingComplianceOutputs",
    "Tiered1688ProcurementQuoteInputs",
    "Tiered1688ProcurementQuoteOutputs",
    "margin_breakeven_roas",
    "first_leg_volumetric_freight",
    "listing_compliance_threshold",
    "tiered_1688_procurement_quote",
]
