"""Deterministic cost and timing feasibility for a proposed A/B test.

The LLM extracts the raw numbers (media per arm, fees, start date, sample
requirements); the arithmetic is done here so it is exact and auditable.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Dict, Optional

from ..schemas import TestPricing
from .allocator import money


def plan_test_feasibility(pricing: Optional[TestPricing], available_after_rollout: float) -> Dict[str, Any]:
    if pricing is None or pricing.media_per_arm_usd is None:
        return {}
    arms = max(int(pricing.arms or 2), 2)
    fees = float(pricing.one_time_fees_usd or 0.0)
    cost = arms * float(pricing.media_per_arm_usd) + fees
    out: Dict[str, Any] = {
        "estimated_cost_usd": money(cost),
        "cost_breakdown": f"{arms} arms x ${money(pricing.media_per_arm_usd)} media" + (f" + ${money(fees)} one-time fees" if fees else ""),
        "available_for_test_usd": money(available_after_rollout),
        "fits_budget": cost <= available_after_rollout + 1e-9,
    }
    if not out["fits_budget"]:
        out["shortfall_usd"] = money(cost - available_after_rollout)
        out["affordable_media_per_arm_usd"] = money(max(available_after_rollout - fees, 0.0) / arms)
    else:
        out["headroom_usd"] = money(available_after_rollout - cost)

    if pricing.required_per_arm:
        out["sample_size_per_arm"] = pricing.required_per_arm
        if pricing.available_per_arm is not None:
            out["sample_available_per_arm"] = pricing.available_per_arm
            out["sample_feasible"] = pricing.available_per_arm >= pricing.required_per_arm
        if pricing.assign_per_arm_per_day:
            delivery_days = math.ceil(pricing.required_per_arm / pricing.assign_per_arm_per_day)
            out["delivery_days"] = delivery_days
            if pricing.review_days is not None:
                out["review_days"] = pricing.review_days
            if pricing.start_date:
                try:
                    start = date.fromisoformat(pricing.start_date)
                    result = start + timedelta(days=delivery_days + int(pricing.review_days or 0))
                    out["start_date"] = start.isoformat()
                    out["expected_result_date"] = result.isoformat()
                    if pricing.result_needed_by:
                        out["result_needed_by"] = pricing.result_needed_by
                        out["fits_deadline"] = result <= date.fromisoformat(pricing.result_needed_by)
                except ValueError:
                    pass
    elif pricing.result_needed_by and pricing.start_date and pricing.review_days is not None:
        try:
            result = date.fromisoformat(pricing.start_date) + timedelta(days=int(pricing.review_days))
            out["expected_result_date"] = result.isoformat()
            out["fits_deadline"] = result <= date.fromisoformat(pricing.result_needed_by)
        except ValueError:
            pass
    return out
