"""Constraint-respecting budget allocation.

Greedy fill in order of primary-metric efficiency, subject to:
  * the request budget,
  * each scope's shared spend cap (``case_scopes.max_spend_usd``),
  * each ad's own cap inside a scope (latest ``ad_limits`` row effective by ``as_of``),
  * hard gates (eligibility, settled outcome, settled and passing secondary metric),
  * request directives (minimum outcomes, creative requirements, excluded regions/ads).

Greedy is optimal here because every candidate has a constant marginal
efficiency (historical cost per outcome) and the constraints are box/knapsack
caps per scope. The highest-efficiency dollar is always placed first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .metrics import CandidateMetric


@dataclass
class AllocationLine:
    ad_id: str
    scope_id: str
    amount_usd: float
    binding_constraint: str  # scope_cap | ad_cap | budget


@dataclass
class AllocationResult:
    lines: List[AllocationLine]
    unallocated_usd: float
    ranking: List[str]
    scope_room_left: Dict[str, float]
    excluded: Dict[str, List[str]] = field(default_factory=dict)


def money(x: float) -> float:
    v = round(x + 1e-9, 2)
    return float(int(v)) if abs(v - int(v)) < 1e-9 else v


def apply_directive_gates(
    cands: List[CandidateMetric],
    scopes: Dict[str, dict],
    min_outcomes: Optional[int] = None,
    excluded_ads: Optional[Dict[str, str]] = None,
    excluded_regions: Optional[List[str]] = None,
    restrict_to_ads: Optional[List[str]] = None,
) -> None:
    excluded_ads = excluded_ads or {}
    regions = [r.lower() for r in (excluded_regions or []) if r]
    restrict: Set[str] = set(restrict_to_ads or [])
    for c in cands:
        if not c.fundable:
            continue
        if min_outcomes is not None and (c.qualifying_outcomes or 0) < min_outcomes:
            c.block_reasons.append(f"only {c.qualifying_outcomes} confirmed outcomes, below the required {min_outcomes}")
        if c.ad_id in excluded_ads:
            c.block_reasons.append(excluded_ads[c.ad_id])
        reg = (scopes.get(c.scope_id, {}).get("region") or "").lower()
        if reg and any(r == reg or r in reg for r in regions):
            c.block_reasons.append(f"{scopes[c.scope_id]['region']} is closed for this buy per the request")
        if restrict and c.ad_id not in restrict:
            c.block_reasons.append("request restricts the decision to other ad variants")
        c.fundable = not c.block_reasons


def allocate(cands: List[CandidateMetric], scopes: Dict[str, dict], budget: float) -> AllocationResult:
    fundable = [c for c in cands if c.fundable]
    fundable.sort(key=lambda c: (c.efficiency, -(c.qualifying_outcomes or 0), c.ad_id, c.scope_id))
    room = {sid: float(s.get("max_spend_usd") or 0.0) for sid, s in scopes.items() if s.get("eligible")}
    left = float(budget)
    lines: List[AllocationLine] = []
    for c in fundable:
        caps = {"scope_cap": room.get(c.scope_id, 0.0), "budget": left}
        if c.ad_cap_usd is not None:
            caps["ad_cap"] = float(c.ad_cap_usd)
        binding = min(caps, key=caps.get)
        amt = caps[binding]
        if amt <= 1e-9:
            continue
        lines.append(AllocationLine(c.ad_id, c.scope_id, money(amt), binding))
        room[c.scope_id] -= amt
        left -= amt
    return AllocationResult(
        lines=lines,
        unallocated_usd=money(max(left, 0.0)),
        ranking=[c.key for c in fundable],
        scope_room_left={k: money(v) for k, v in room.items()},
        excluded={c.key: c.block_reasons for c in cands if not c.fundable},
    )
