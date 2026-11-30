"""Simulated discount and contribution-margin unit-economics analysis."""

from typing import Dict
import pandas as pd


def simulate_order_unit_economics(
    order_value_inr: float,
    commission_pct: float = 22.0,
    platform_discount_pct: float = 10.0,
    delivery_cost_inr: float = 35.0,
    customer_delivery_fee_inr: float = 15.0,
    payment_gateway_pct: float = 2.0,
) -> Dict[str, float]:
    """Simulate per-order platform contribution margin under explicit assumptions.

    Clearly labeled as a financial simulation, not observed Swiggy internal economics.
    """
    gross_commission = order_value_inr * (commission_pct / 100.0)
    discount_cost = order_value_inr * (platform_discount_pct / 100.0)
    pg_fee = order_value_inr * (payment_gateway_pct / 100.0)

    total_revenue = gross_commission + customer_delivery_fee_inr
    total_variable_cost = discount_cost + delivery_cost_inr + pg_fee
    contribution_margin = total_revenue - total_variable_cost
    margin_pct = (contribution_margin / order_value_inr * 100.0) if order_value_inr > 0 else 0.0

    return {
        "order_value_inr": round(order_value_inr, 2),
        "gross_commission_inr": round(gross_commission, 2),
        "customer_delivery_fee_inr": round(customer_delivery_fee_inr, 2),
        "platform_discount_cost_inr": round(discount_cost, 2),
        "delivery_cost_inr": round(delivery_cost_inr, 2),
        "payment_gateway_fee_inr": round(pg_fee, 2),
        "contribution_margin_inr": round(contribution_margin, 2),
        "contribution_margin_pct": round(margin_pct, 2),
    }


def discount_sensitivity_grid(
    order_values: list[float] | None = None,
    discount_pcts: list[float] | None = None,
    commission_pct: float = 22.0,
    delivery_cost_inr: float = 35.0,
    customer_delivery_fee_inr: float = 15.0,
) -> pd.DataFrame:
    """Generate a sensitivity table across basket sizes and platform discount levels."""
    if order_values is None:
        order_values = [150.0, 200.0, 250.0, 350.0, 500.0]
    if discount_pcts is None:
        discount_pcts = [0.0, 5.0, 10.0, 15.0, 20.0]

    rows = []
    for ov in order_values:
        for disc in discount_pcts:
            rows.append(
                {
                    "discount_pct": disc,
                    **simulate_order_unit_economics(
                        order_value_inr=ov,
                        commission_pct=commission_pct,
                        platform_discount_pct=disc,
                        delivery_cost_inr=delivery_cost_inr,
                        customer_delivery_fee_inr=customer_delivery_fee_inr,
                    ),
                }
            )
    return pd.DataFrame(rows)
