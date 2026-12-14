"""Korean e-commerce margin API / 한국 이커머스 판매가 역산·마진 API.

Reverse-calculates a VAT-inclusive selling price that hits a target after-tax
margin for six sales channels, then recomputes every money field from the
price after it is rounded up to the next 100 KRW.

여섯 개 판매 채널에서 목표 세후 순마진을 맞추는 VAT 포함 판매가를 역산한 뒤,
100원 단위로 올림한 권장 판매가 기준으로 수수료·부가세·순수익을 다시 계산한다.

Railway start / Railway 시작:
    uvicorn main:app --host 0.0.0.0 --port $PORT
Interactive docs / 대화형 문서: GET /docs
"""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from typing import Annotated, Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Channel fees / 채널 수수료
# Rates are VAT-inclusive percentages of the VAT-inclusive selling price.
# 수수료율은 VAT가 포함된 판매가에 곱하는 VAT 포함 비율(%)이다.
# Applying r% to the gross price is the same as charging r% on the supply
# value and then adding 10% VAT on that fee.
# 판매가에 r%를 곱하면, 공급가액에 r%를 부과한 뒤 수수료의 10% 부가세를
# 더하는 결과와 같다.
# ---------------------------------------------------------------------------
PLATFORM_FEE_RATES: dict[str, Decimal] = {
    "smartstore": Decimal("5.5"),  # Naver Smart Store / 네이버 스마트스토어
    "coupang": Decimal("10.8"),  # Coupang / 쿠팡
    "11st": Decimal("12.0"),  # 11st / 11번가
    "gmarket": Decimal("12.0"),  # Gmarket / 지마켓
    "cafe24": Decimal("3.3"),  # Cafe24 own-mall PG / 카페24 자사몰 PG
    "godomall": Decimal("3.3"),  # Godomall own-mall PG / 고도몰 자사몰 PG
}

# Own-mall builders vs open markets, used only for partner copy.
# 제휴 문구를 고를 때만 쓰는 자사몰/오픈마켓 구분.
OWN_MALL_PLATFORMS = frozenset({"cafe24", "godomall"})

# Simplified taxpayer, retail: statutory value-added ratio 15% × 10% VAT
# = 1.5% of the VAT-inclusive sales amount (공급대가).
# Purchase-invoice credit (매입세액의 0.5% 공제) is not applied.
# 간이과세 소매업: 법정 부가가치율 15% × 부가세율 10% = 공급대가의 1.5%.
# 세금계산서 매입세액 공제(0.5%)는 반영하지 않는다.
SIMPLIFIED_VAT_RATE = Decimal("0.015")

# General taxpayer gross-up: after-tax profit is 10/11 of the VAT-inclusive
# margin pool, so the target margin consumes 1.1× its rate of the shelf price.
# 일반과세: 세후 순수익은 VAT 포함 차액의 10/11이므로,
# 목표 마진은 판매가의 1.1배를 잠식한다.
GENERAL_MARGIN_GROSS_UP = Decimal("1.1")

PlatformName = Literal[
    "smartstore", "coupang", "11st", "gmarket", "cafe24", "godomall"
]
TaxType = Literal["general", "simplified"]
ChannelKind = Literal["own_mall", "open_market"]


class UnreachableMarginError(Exception):
    """Target margin cannot be solved for this fee and tax type.

    이 수수료·과세 유형으로는 목표 마진을 만족하는 판매가가 없다.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def _decimal(value: float | Decimal) -> Decimal:
    """Parse a JSON number without binary float residue.

    JSON 숫자를 이진 부동소수 오차 없이 Decimal로 읽는다.
    """
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _to_won(amount: Decimal) -> int:
    """Round half up to the nearest won. / 원 단위 반올림."""
    return int(amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _to_percent(amount: Decimal) -> float:
    """Round half up to 0.01 percentage points. / 소수점 둘째 자리 %."""
    return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _ceil_to_100(amount: Decimal) -> int:
    """Round a price up to the next 100 KRW. Exact multiples stay put.

    판매가를 100원 단위로 올린다. 이미 100원 배수이면 그대로 둔다.
    """
    unit = Decimal(100)
    units = (amount / unit).to_integral_value(rounding=ROUND_CEILING)
    return int(units * unit)


def resolve_fee_rate(
    platform: str, custom_fee_rate: Optional[float]
) -> Decimal:
    """Return the VAT-inclusive fee rate as a fraction (0.055 = 5.5%).

    VAT 포함 수수료율을 소수로 반환한다 (5.5% → 0.055).
    """
    if custom_fee_rate is not None:
        percent = _decimal(custom_fee_rate)
    else:
        percent = PLATFORM_FEE_RATES[platform]
    return percent / Decimal(100)


def _price_denominator(fee_rate: Decimal, margin_rate: Decimal, tax_type: TaxType) -> Decimal:
    """Denominator of the closed-form shelf price.

    판매가 폐형식의 분모.

    General / 일반과세
        net = (P × (1 − f) − C) × 10/11 = m × P
        P = C / (1 − f − 1.1 × m)
        C = cost + shipping, both VAT-inclusive / 원가+택배비 (VAT 포함)
        f = VAT-inclusive fee rate / VAT 포함 수수료율
        m = target after-tax margin / 목표 세후 순마진율

    Simplified / 간이과세
        net = P × (1 − f − 0.015) − C = m × P
        P = C / (1 − f − 0.015 − m)
        0.015 is the retail simplified VAT burden on the shelf price.
        0.015는 소매 간이과세자가 공급대가에서 부담하는 부가세 비율.
    """
    if tax_type == "general":
        return Decimal(1) - fee_rate - (GENERAL_MARGIN_GROSS_UP * margin_rate)
    return Decimal(1) - fee_rate - SIMPLIFIED_VAT_RATE - margin_rate


def _vat_payable(
    price: int,
    cost: int,
    shipping_cost: int,
    platform_fee: int,
    tax_type: TaxType,
) -> int:
    """Expected VAT to remit, in won. Negative means a credit or refund.

    예상 납부 부가세(원). 음수는 환급 또는 이월공제 예상액.

    General / 일반과세자
        output VAT − creditable input VAT
        = (price − cost − shipping − fee) / 11
        because every amount is VAT-inclusive and the 10% VAT portion is 1/11.
        매출세액 − 매입세액 = (판매가 − 원가 − 택배비 − 수수료) / 11.
        모든 금액이 VAT 포함이므로 부가세 해당액은 1/11이다.
        Input credit covers cost, seller-paid shipping, and the platform fee.
        매입세액 공제 대상은 원가, 셀러 부담 택배비, 플랫폼 수수료다.

    Simplified / 간이과세자
        price × 1.5%. Input VAT on fees and cost is not deducted again.
        판매가 × 1.5%. 수수료·원가의 매입세액은 중복 차감하지 않는다.
    """
    if tax_type == "simplified":
        return _to_won(Decimal(price) * SIMPLIFIED_VAT_RATE)
    pool = Decimal(price - cost - shipping_cost - platform_fee)
    return _to_won(pool / Decimal(11))


def _metrics(
    price: int,
    cost: int,
    shipping_cost: int,
    fee_rate: Decimal,
    tax_type: TaxType,
) -> tuple[int, int, int, Decimal]:
    """Fee, VAT, after-tax profit, and the exact margin ratio at one price.

    한 판매가에서의 수수료, 납부 부가세, 세후 순수익, 정확한 마진율.
    """
    platform_fee = _to_won(Decimal(price) * fee_rate)
    vat_payable = _vat_payable(price, cost, shipping_cost, platform_fee, tax_type)
    # Profit after fee, cost, shipping, and VAT.
    # 수수료, 원가, 택배비, 납부 부가세를 뺀 세후 순수익.
    net_profit = price - platform_fee - cost - shipping_cost - vat_payable
    margin_ratio = Decimal(net_profit) / Decimal(price)
    return platform_fee, vat_payable, net_profit, margin_ratio


def _theoretical_price(
    cost: int,
    shipping_cost: int,
    fee_rate: Decimal,
    margin_rate: Decimal,
    tax_type: TaxType,
) -> Decimal:
    """Exact VAT-inclusive price before the 100 KRW round-up.

    100원 올림 전의 VAT 포함 정밀 판매가.
    """
    denominator = _price_denominator(fee_rate, margin_rate, tax_type)
    if denominator <= 0:
        raise UnreachableMarginError(
            "목표 세후 순마진이 수수료와 부가세 부담을 견디지 못합니다. "
            "목표 마진율 또는 수수료율을 낮춰 주세요. "
            "The target after-tax margin cannot be reached at this fee rate. "
            "Lower the target margin or the fee rate."
        )
    variable_cost = Decimal(cost + shipping_cost)
    return variable_cost / denominator


def calculate_margin(
    cost: float,
    target_margin_rate: float,
    platform: str,
    tax_type: TaxType,
    shipping_cost: float = 3000,
    custom_fee_rate: Optional[float] = None,
) -> dict:
    """Solve the shelf price, ceil it to 100 KRW, then settle the money fields.

    판매가를 역산하고 100원 단위로 올린 뒤, 그 가격으로 금액 항목을 확정한다.
    If won-rounding of the fee or VAT leaves the true margin under the target,
    the price steps up by 100 KRW until the margin ratio covers the target.
    수수료·부가세의 원 단위 반올림으로 실제 마진이 목표에 못 미치면,
    실제 마진율이 목표 이상이 될 때까지 판매가를 100원씩 올린다.
    """
    cost_won = _to_won(_decimal(cost))
    shipping_won = _to_won(_decimal(shipping_cost))
    if cost_won <= 0:
        raise UnreachableMarginError(
            "매입 원가는 1원 이상이어야 합니다. Purchase cost must be at least 1 KRW."
        )

    margin_rate = _decimal(target_margin_rate) / Decimal(100)
    fee_rate = resolve_fee_rate(platform, custom_fee_rate)
    raw_price = _theoretical_price(
        cost_won, shipping_won, fee_rate, margin_rate, tax_type
    )
    price = _ceil_to_100(raw_price)

    platform_fee = vat_payable = net_profit = 0
    margin_ratio = Decimal(0)
    # Monotone in price aside from ±1 KRW rounding, so a short walk is enough.
    # 가격에 대해 마진은 단조 증가하고, 원 단위 반올림 오차만 남는다.
    for _ in range(1000):
        platform_fee, vat_payable, net_profit, margin_ratio = _metrics(
            price, cost_won, shipping_won, fee_rate, tax_type
        )
        # True ratio must cover the target. Won rounding can leave the first
        # 100 KRW step a fraction of a won short, so the price may move once more.
        # 실제 마진율이 목표 이상이어야 한다. 원 단위 반올림으로 첫 100원 구간이
        # 1원 미만 부족할 수 있어, 그 경우에만 한 단계 더 올린다.
        if margin_ratio >= margin_rate and net_profit >= 0:
            break
        price += 100
    else:
        raise UnreachableMarginError(
            "100원 단위 조정으로도 목표 마진에 도달하지 못했습니다. "
            "Could not reach the target margin after 100 KRW price steps."
        )

    actual_margin_rate = _to_percent(margin_ratio * Decimal(100))
    # Breakeven ad ROAS: spend the entire after-tax profit on ads.
    # ROAS(%) = revenue / ad spend × 100 = 100 / margin ratio.
    # 손익분기 광고 ROAS: 세후 순수익을 모두 광고비로 쓰는 지점.
    # ROAS(%) = 매출 / 광고비 × 100 = 100 / 마진율.
    breakeven_roas = None
    if net_profit > 0:
        breakeven_roas = _to_percent(Decimal(price) / Decimal(net_profit) * Decimal(100))

    return {
        "platform": platform,
        "recommended_price": price,
        "applied_fee_rate": _to_percent(fee_rate * Decimal(100)),
        "platform_fee": platform_fee,
        "vat_payable": vat_payable,
        "net_profit": net_profit,
        "actual_margin_rate": actual_margin_rate,
        "breakeven_roas": breakeven_roas,
        "partner_recommendation": partner_recommendation(platform),
    }


# Coupang Partners link and the required fee disclosure.
# 쿠팡 파트너스 링크와 수수료 고지 문구.
COUPANG_PARTNERS_URL = "https://link.coupang.com/a/jtdVb61kOq"
COUPANG_PARTNERS_DISCLOSURE = (
    "이 포스팅은 쿠팡 파트너스 활동의 일환으로, 이에 따른 일정액의 수수료를 제공받습니다."
)


def partner_recommendation(platform: str) -> dict:
    """Affiliate copy and Coupang Partners slots for the channel family.

    채널 유형에 맞는 제휴 문구와 쿠팡 파트너스 링크 슬롯.
    Every slot URL is the Coupang Partners link, and every message ends with
    the fee disclosure.
    모든 슬롯 URL은 쿠팡 파트너스 링크이고, 모든 message 끝에 수수료 고지를 붙인다.
    """
    if platform in OWN_MALL_PLATFORMS:
        message = (
            "자사몰은 PG 수수료가 낮고 고객 데이터를 직접 쌓을 수 있습니다. "
            "권장 판매가와 손익분기 ROAS를 기준으로 광고비를 정한 뒤, "
            "PG·호스팅 제휴와 재구매(CRM) 제휴 슬롯을 비교하세요. "
        )
    else:
        message = (
            "오픈마켓은 유입이 크지만 판매 수수료가 높습니다. "
            "수수료가 반영된 권장 판매가를 기준으로, 광고 ROAS가 손익분기보다 낮아지지 않게 맞추고 "
            "광고·풀필먼트 제휴 슬롯을 비교하세요. "
        )
    message = f"{message}{COUPANG_PARTNERS_DISCLOSURE}"

    if platform in OWN_MALL_PLATFORMS:
        return {
            "channel_type": "own_mall",
            "channel_type_label": "자사몰",
            "message": message,
            "links": {
                "primary": {
                    "slot": "OWN_MALL_PG_PARTNER",
                    "label": "자사몰 PG·호스팅 제휴",
                    "url": COUPANG_PARTNERS_URL,
                },
                "secondary": {
                    "slot": "OWN_MALL_CRM_PARTNER",
                    "label": "리뷰·CRM·재구매 제휴",
                    "url": COUPANG_PARTNERS_URL,
                },
            },
        }
    return {
        "channel_type": "open_market",
        "channel_type_label": "오픈마켓",
        "message": message,
        "links": {
            "primary": {
                "slot": "OPEN_MARKET_AD_PARTNER",
                "label": "오픈마켓 광고 제휴",
                "url": COUPANG_PARTNERS_URL,
            },
            "secondary": {
                "slot": "OPEN_MARKET_FULFILLMENT_PARTNER",
                "label": "풀필먼트·물류 제휴",
                "url": COUPANG_PARTNERS_URL,
            },
        },
    }


# ---------------------------------------------------------------------------
# Schemas — field text is what /docs shows.
# 스키마 설명은 /docs에 그대로 노출된다.
# ---------------------------------------------------------------------------
class PartnerLink(BaseModel):
    """One affiliate slot. / 제휴 링크 슬롯 하나."""

    slot: str = Field(
        ...,
        description="슬롯 키. 운영자가 제휴 URL을 연결할 때 사용합니다. Slot key an operator binds to a partner URL.",
        examples=["OPEN_MARKET_AD_PARTNER"],
    )
    label: str = Field(
        ...,
        description="화면에 보여줄 링크 이름. Display label for the slot.",
        examples=["오픈마켓 광고 제휴"],
    )
    url: Optional[str] = Field(
        None,
        description="제휴 URL. 쿠팡 파트너스 링크가 연결됩니다. Partner URL. Filled with the Coupang Partners link.",
    )


class PartnerRecommendation(BaseModel):
    """Channel-family partner message and link slots.

    자사몰 또는 오픈마켓에 맞춘 제휴 문구와 링크 슬롯.
    """

    channel_type: ChannelKind = Field(
        ...,
        description="own_mall(자사몰: cafe24, godomall) 또는 open_market(오픈마켓: smartstore, coupang, 11st, gmarket).",
    )
    channel_type_label: str = Field(
        ...,
        description="채널 유형 한글 라벨. Korean label for the channel family.",
        examples=["오픈마켓"],
    )
    message: str = Field(
        ...,
        description="해당 채널 유형에 맞춘 제휴 추천 문구. Partner recommendation copy for this channel family.",
    )
    links: dict[str, PartnerLink] = Field(
        ...,
        description="primary, secondary 링크 슬롯. primary and secondary link slots.",
    )


class MarginRequest(BaseModel):
    """POST /calculate-margin body. / 단일 채널 계산 요청."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "cost": 10000,
                    "target_margin_rate": 25,
                    "platform": "smartstore",
                    "custom_fee_rate": None,
                    "tax_type": "general",
                    "shipping_cost": 3000,
                }
            ]
        }
    )

    cost: float = Field(
        ...,
        gt=0,
        description="매입 원가(원, VAT 포함). Purchase cost in KRW, VAT included.",
        examples=[10000],
    )
    target_margin_rate: float = Field(
        ...,
        ge=0,
        lt=100,
        description="목표 세후 순마진율(%). 25.0은 판매가의 25%입니다. Target after-tax net margin rate in percent. 25.0 means 25% of the shelf price.",
        examples=[25],
    )
    platform: PlatformName = Field(
        ...,
        description=(
            "판매 채널. 기본 수수료(VAT 포함, 판매가 기준): "
            "smartstore 5.5%, coupang 10.8%, 11st 12.0%, gmarket 12.0%, "
            "cafe24 3.3%, godomall 3.3%. "
            "Sales channel and its default VAT-inclusive fee on the shelf price."
        ),
        examples=["smartstore"],
    )
    custom_fee_rate: Optional[float] = Field(
        None,
        ge=0,
        lt=100,
        description="직접 입력 수수료율(%). 값이 있으면 채널 기본 수수료 대신 사용합니다. VAT 포함 판매가 기준. Custom VAT-inclusive fee percent. Overrides the channel default when set.",
        examples=[None],
    )
    tax_type: TaxType = Field(
        ...,
        description=(
            "과세 유형. general: 일반과세자, 납부세액 = 매출세액(공급대가의 1/11) − 매입세액"
            "(원가·택배비·수수료의 1/11). "
            "simplified: 간이과세 소매 실효세율, 납부세액 = 공급대가 × 1.5%"
            "(부가가치율 15% × 10%, 매입세액 공제 미적용). "
            "general subtracts creditable input VAT from output VAT. "
            "simplified charges 1.5% of the VAT-inclusive price."
        ),
        examples=["general"],
    )
    shipping_cost: float = Field(
        3000,
        ge=0,
        description="셀러 부담 실택배비(원, VAT 포함). 기본값 3000. Seller-paid shipping in KRW, VAT included. Defaults to 3000.",
        examples=[3000],
    )


class MarginResult(BaseModel):
    """Money fields settled on the rounded shelf price.

    100원 단위로 올린 권장 판매가 기준의 정산 결과.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "platform": "smartstore",
                    "recommended_price": 19500,
                    "applied_fee_rate": 5.5,
                    "platform_fee": 1073,
                    "vat_payable": 493,
                    "net_profit": 4934,
                    "actual_margin_rate": 25.3,
                    "breakeven_roas": 395.22,
                    "partner_recommendation": {
                        "channel_type": "open_market",
                        "channel_type_label": "오픈마켓",
                        "message": "오픈마켓은 유입이 크지만 판매 수수료가 높습니다. 이 포스팅은 쿠팡 파트너스 활동의 일환으로, 이에 따른 일정액의 수수료를 제공받습니다.",
                        "links": {
                            "primary": {
                                "slot": "OPEN_MARKET_AD_PARTNER",
                                "label": "오픈마켓 광고 제휴",
                                "url": "https://link.coupang.com/a/jtdVb61kOq",
                            },
                            "secondary": {
                                "slot": "OPEN_MARKET_FULFILLMENT_PARTNER",
                                "label": "풀필먼트·물류 제휴",
                                "url": "https://link.coupang.com/a/jtdVb61kOq",
                            },
                        },
                    },
                }
            ]
        }
    )

    platform: PlatformName = Field(
        ...,
        description="계산에 사용한 채널. Channel used for this result.",
    )
    recommended_price: int = Field(
        ...,
        description="목표 세후 순마진을 맞추는 권장 판매가(원, VAT 포함, 100원 단위 올림). Recommended VAT-inclusive shelf price in KRW, rounded up to 100.",
    )
    applied_fee_rate: float = Field(
        ...,
        description="실제 적용한 수수료율(%). custom_fee_rate가 있으면 그 값, 없으면 채널 기본값. Fee percent actually applied.",
    )
    platform_fee: int = Field(
        ...,
        description="플랫폼 또는 PG 수수료(원, VAT 포함). 권장 판매가 × 적용 수수료율, 원 단위 반올림. Platform or PG fee in KRW, VAT included, rounded to the nearest won.",
    )
    vat_payable: int = Field(
        ...,
        description="예상 납부 부가세(원). 음수이면 환급 또는 이월공제 예상액. Expected VAT payable in KRW. Negative means an expected credit or refund.",
    )
    net_profit: int = Field(
        ...,
        description="세후 순수익(원) = 권장 판매가 − 수수료 − 원가 − 택배비 − 납부 부가세. After-tax profit after fee, cost, shipping, and VAT payable.",
    )
    actual_margin_rate: float = Field(
        ...,
        description="최종 순마진율(%) = 세후 순수익 / 권장 판매가 × 100. 올림과 원 단위 반올림 때문에 목표보다 약간 높을 수 있습니다. Realized after-tax margin percent. Slightly above the target after rounding.",
    )
    breakeven_roas: Optional[float] = Field(
        None,
        description="손익분기 광고 ROAS(%) = 권장 판매가 / 세후 순수익 × 100. 이 값보다 낮은 ROAS면 광고비 때문에 적자입니다. 순수익이 0 이하면 null. Breakeven ad ROAS in percent. A lower ROAS loses money. Null when profit is not positive.",
    )
    partner_recommendation: PartnerRecommendation = Field(
        ...,
        description="채널 유형(자사몰/오픈마켓)별 제휴 추천 문구와 링크 슬롯. Partner copy and link slots for an own mall or an open market.",
    )


class ChannelFailure(BaseModel):
    """One channel whose target margin has no solution.

    목표 마진을 만들 수 없는 채널.
    """

    status: Literal["unreachable"] = "unreachable"
    platform: PlatformName
    error: str = Field(
        ...,
        description="역산이 불가능한 이유. Why this channel cannot hit the target margin.",
    )


class ChannelSuccess(MarginResult):
    """One comparable channel result. / 비교 가능한 채널 결과."""

    status: Literal["ok"] = "ok"


class CompareResponse(BaseModel):
    """Six-channel comparison at one cost. / 같은 원가의 6채널 비교."""

    cost: int = Field(..., description="계산에 사용한 매입 원가(원, 반올림). Purchase cost in won after rounding.")
    target_margin_rate: float = Field(..., description="요청한 목표 세후 순마진율(%). Requested target after-tax margin percent.")
    tax_type: TaxType = Field(..., description="비교에 공통 적용한 과세 유형. Tax type applied to every channel.")
    shipping_cost: int = Field(..., description="비교에 공통 적용한 택배비(원, 반올림). Shipping cost in won applied to every channel.")
    channels: list[
        Annotated[Union[ChannelSuccess, ChannelFailure], Field(discriminator="status")]
    ] = Field(
        ...,
        description="smartstore, coupang, 11st, gmarket, cafe24, godomall 순서의 비교 결과. Comparison rows in that channel order.",
    )


class ErrorResponse(BaseModel):
    """HTTP 400 body. / 계산 불가 오류."""

    detail: str


app = FastAPI(
    title="한국 이커머스 마진 계산 API",
    summary="6개 채널 판매가 역산과 세후 마진·부가세 계산",
    description=(
        "스마트스토어, 쿠팡, 11번가, 지마켓, 카페24, 고도몰의 VAT 포함 판매가를 역산합니다.\n\n"
        "Reverse-calculates a VAT-inclusive shelf price for Smart Store, Coupang, "
        "11st, Gmarket, Cafe24, and Godomall.\n\n"
        "**금액 기준 / Money basis**\n"
        "- 판매가, 원가, 택배비, 수수료는 모두 VAT 포함입니다.\n"
        "- Shelf price, cost, shipping, and fees are all VAT-inclusive.\n"
        "- 권장 판매가는 목표 세후 순마진을 맞춘 뒤 100원 단위로 올립니다.\n"
        "- The recommended price is rounded up to 100 KRW, then every amount is recomputed from that price.\n\n"
        "**부가세 / VAT**\n"
        "- `general`: 납부세액 = (판매가 − 원가 − 택배비 − 수수료) / 11.\n"
        "- `simplified`: 납부세액 = 판매가 × 1.5% (소매 간이과세, 부가가치율 15% × 10%).\n\n"
        "**손익분기 ROAS / Breakeven ROAS**\n"
        "- ROAS(%) = 권장 판매가 / 세후 순수익 × 100.\n"
        "- Spending more than the after-tax profit on ads (a lower ROAS) loses money.\n\n"
        "Railway: `uvicorn main:app --host 0.0.0.0 --port $PORT`"
    ),
    version="1.0.0",
    openapi_tags=[
        {
            "name": "margin",
            "description": "판매가 역산과 채널 비교. Reverse pricing and channel comparison.",
        },
        {
            "name": "meta",
            "description": "서비스 상태. Service status.",
        },
    ],
)


@app.get(
    "/",
    tags=["meta"],
    summary="서비스 상태 / Service status",
    description="Railway 헬스체크용 상태와 문서 경로. Health payload and the docs path.",
)
def service_status() -> dict:
    return {
        "status": "ok",
        "docs": "/docs",
        "calculate": "/calculate-margin",
        "compare": "/compare-channels",
    }


@app.post(
    "/calculate-margin",
    response_model=MarginResult,
    responses={400: {"model": ErrorResponse, "description": "목표 마진을 만족하는 판매가가 없음 / No price can hit the target margin."}},
    tags=["margin"],
    summary="단일 채널 판매가 역산 / Reverse-calculate one channel",
    description=(
        "한 채널의 수수료와 과세 유형으로 목표 세후 순마진을 달성하는 판매가를 구합니다. "
        "응답 금액은 100원 단위로 올린 권장 판매가에서 다시 계산한 값입니다.\n\n"
        "Solves one channel for the shelf price that hits the target after-tax margin. "
        "Returned amounts are recomputed from the price after it is rounded up to 100 KRW."
    ),
)
def calculate_margin_endpoint(body: MarginRequest) -> dict:
    try:
        return calculate_margin(
            cost=body.cost,
            target_margin_rate=body.target_margin_rate,
            platform=body.platform,
            tax_type=body.tax_type,
            shipping_cost=body.shipping_cost,
            custom_fee_rate=body.custom_fee_rate,
        )
    except UnreachableMarginError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc


@app.get(
    "/compare-channels",
    response_model=CompareResponse,
    tags=["margin"],
    summary="6개 채널 권장 판매가·순수익 비교 / Compare six channels",
    description=(
        "같은 원가, 목표 마진, 과세 유형, 택배비로 여섯 채널의 기본 수수료를 적용해 "
        "권장 판매가와 세후 순수익을 한 번에 반환합니다. "
        "수수료가 너무 높아 역산이 불가능한 채널은 `status=unreachable`과 오류 문구만 담습니다. "
        "채널별 수수료를 직접 덮어쓰려면 POST /calculate-margin의 custom_fee_rate를 사용하세요.\n\n"
        "Compares recommended prices and after-tax profit for all six default fee rates. "
        "A channel that cannot hit the margin is returned as unreachable instead of failing the whole response. "
        "Use POST /calculate-margin with custom_fee_rate to override one channel."
    ),
)
def compare_channels(
    cost: float = Query(
        ...,
        gt=0,
        description="매입 원가(원, VAT 포함). Purchase cost in KRW, VAT included.",
        examples=[10000],
    ),
    target_margin_rate: float = Query(
        ...,
        ge=0,
        lt=100,
        description="목표 세후 순마진율(%). 여섯 채널에 동일하게 적용합니다. Target after-tax margin percent, applied to every channel.",
        examples=[25],
    ),
    tax_type: TaxType = Query(
        "general",
        description="general(일반과세) 또는 simplified(간이과세, 공급대가의 1.5%). Tax type applied to every channel.",
    ),
    shipping_cost: float = Query(
        3000,
        ge=0,
        description="셀러 부담 실택배비(원, VAT 포함). 기본값 3000. Seller-paid shipping in KRW, VAT included.",
    ),
) -> dict:
    channels: list[dict] = []
    for platform in PLATFORM_FEE_RATES:
        try:
            result = calculate_margin(
                cost=cost,
                target_margin_rate=target_margin_rate,
                platform=platform,
                tax_type=tax_type,
                shipping_cost=shipping_cost,
            )
            channels.append({"status": "ok", **result})
        except UnreachableMarginError as exc:
            channels.append(
                {
                    "status": "unreachable",
                    "platform": platform,
                    "error": exc.message,
                }
            )
    return {
        "cost": _to_won(_decimal(cost)),
        "target_margin_rate": target_margin_rate,
        "tax_type": tax_type,
        "shipping_cost": _to_won(_decimal(shipping_cost)),
        "channels": channels,
    }


if __name__ == "__main__":
    # Local run and a Railway start command of `python main.py`.
    # 로컬 실행과 Railway에서 `python main.py`로 기동할 때 사용한다.
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
    )
