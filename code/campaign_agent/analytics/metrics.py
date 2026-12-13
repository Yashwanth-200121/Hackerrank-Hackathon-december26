"""Deterministic metric reconstruction for every (ad variant, scope) pair in a case.

The agent's LLM nodes never do the arithmetic themselves: they get these
verified numbers, which carry the source IDs they came from.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from ..data.repository import DataRepository, Row

EPS = 1e-9


def r2(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x) + 0.0, 2)


def meets(rate: Optional[float], op: str, limit: float) -> Optional[bool]:
    if rate is None:
        return None
    return rate <= limit + EPS if op == "<=" else rate >= limit - EPS


@dataclass
class DeliveryEvidence:
    delivery_id: str
    delivery_date: str
    spend_usd: float
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    outcome_report_id: Optional[str]
    outcome_count: Optional[int]
    outcome_status: str  # confirmed | pending | unavailable
    outcome_settles_on: Optional[str]
    measurement_definition: Optional[str]
    secondary_report_id: Optional[str]
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_window_days: Optional[int]
    secondary_status: str
    secondary_settles_on: Optional[str]
    funnel: List[Dict[str, Any]] = field(default_factory=list)
    later_reports: List[Dict[str, Any]] = field(default_factory=list)
    ab_tests: List[str] = field(default_factory=list)
    has_video_segments: bool = False


@dataclass
class CandidateMetric:
    ad_id: str
    scope_id: str
    eligible: bool
    scope_cap_usd: Optional[float]
    deliveries: List[DeliveryEvidence]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_name: str
    primary_unit: str
    primary_value: Optional[float]
    primary_status: str
    outcome_status: str
    secondary_name: str
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_value: Optional[float]
    secondary_status: str
    secondary_operator: str
    secondary_limit: float
    meets_limit: Optional[bool]
    ad_limit_id: Optional[str] = None
    ad_cap_usd: Optional[float] = None
    ad_limit_reason: Optional[str] = None
    unit_value_usd: Optional[float] = None
    efficiency: Optional[float] = None  # lower is better, used for ranking
    fundable: bool = False
    block_reasons: List[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.ad_id}@{self.scope_id}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["key"] = self.key
        return d


def _status(report: Optional[Row], value_field: str) -> str:
    if report is None:
        return "unavailable"
    if report.get(value_field) is None:
        return "pending" if report.get("settles_on") else "unavailable"
    return "confirmed"


def compute_case_metrics(
    repo: DataRepository,
    req: Row,
    unit_values: Optional[Dict[str, float]] = None,
) -> List[CandidateMetric]:
    """Build a CandidateMetric for every ad that delivered in each case scope by ``as_of``."""
    as_of = req["as_of"]
    event = req["success_event"]
    sec_metric = req["secondary_metric"]
    op = req["secondary_operator"]
    limit = float(req["secondary_limit_pct"])
    objective = req["objective"]
    default_value = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    incentive = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
    unit_values = unit_values or {}

    out: List[CandidateMetric] = []
    for scope in repo.case_scopes(req["case_id"]):
        by_ad: Dict[str, List[DeliveryEvidence]] = {}
        for d in repo.deliveries_for_scope(scope["scope_id"], as_of):
            o = repo.outcome_report(d["delivery_id"], event, as_of)
            s = repo.secondary_report(d["delivery_id"], sec_metric, as_of)
            later = [
                {"report_id": r["report_id"], "event": r["event"], "reported_on": r["reported_on"], "count": r["count"]}
                for r in repo.future_outcome_reports(d["delivery_id"], as_of)
            ]
            later += [
                {"report_id": r["report_id"], "metric": r["metric"], "reported_on": r["reported_on"],
                 "numerator": r["numerator"], "denominator": r["denominator"]}
                for r in repo.secondary_by_delivery.get(d["delivery_id"], []) if r["reported_on"] > as_of
            ]
            ev = DeliveryEvidence(
                delivery_id=d["delivery_id"], delivery_date=d["delivery_date"], spend_usd=float(d["spend_usd"]),
                impressions=d["impressions"], clicks=d["clicks"], interactions=d["interactions"],
                video_starts=d["video_starts"],
                outcome_report_id=o["report_id"] if o else None, outcome_count=o["count"] if o else None,
                outcome_status=_status(o, "count"), outcome_settles_on=o.get("settles_on") if o else None,
                measurement_definition=o.get("measurement_definition") if o else None,
                secondary_report_id=s["report_id"] if s else None,
                secondary_numerator=s["numerator"] if s else None,
                secondary_denominator=s["denominator"] if s else None,
                secondary_window_days=s["window_days"] if s else None,
                secondary_status=_status(s, "numerator"), secondary_settles_on=s.get("settles_on") if s else None,
                funnel=[{"report_id": f["report_id"], "event": f["event"], "stage": f["stage"], "count": f["count"],
                         "reported_on": f["reported_on"], "measurement_definition": f["measurement_definition"]}
                        for f in repo.funnel_reports(d["delivery_id"], as_of)],
                later_reports=later,
                ab_tests=sorted({a["comparison_id"] for a in repo.ab_by_delivery.get(d["delivery_id"], []) if a["reported_on"] <= as_of}),
                has_video_segments=bool(repo.video_segments(d["delivery_id"], as_of)),
            )
            by_ad.setdefault(d["ad_id"], []).append(ev)

        for ad_id, evs in sorted(by_ad.items()):
            spend = sum(e.spend_usd for e in evs)
            o_status = "confirmed"
            if any(e.outcome_status == "pending" for e in evs):
                o_status = "pending"
            elif any(e.outcome_status == "unavailable" for e in evs):
                o_status = "unavailable"
            outcomes = sum(e.outcome_count for e in evs) if o_status == "confirmed" else None

            s_status = "confirmed"
            if any(e.secondary_status == "pending" for e in evs):
                s_status = "pending"
            elif any(e.secondary_status == "unavailable" for e in evs):
                s_status = "unavailable"
            num = sum(e.secondary_numerator for e in evs) if s_status == "confirmed" else None
            den = sum(e.secondary_denominator for e in evs) if s_status == "confirmed" else None
            if s_status == "confirmed" and not den:
                s_status, num_rate = "unavailable", None
            else:
                num_rate = (100.0 * num / den) if s_status == "confirmed" else None

            value = unit_values.get(ad_id, default_value)
            primary_value: Optional[float] = None
            efficiency: Optional[float] = None
            if objective == "cost_per_outcome":
                p_name, p_unit = "cost_per_outcome", "USD"
                if outcomes:
                    primary_value = spend / outcomes
                    efficiency = primary_value
            elif objective == "max_confirmed_outcomes":
                p_name, p_unit = "max_confirmed_outcomes", "count"
                if outcomes is not None:
                    primary_value = float(outcomes)
                    efficiency = spend / outcomes if outcomes else None
            else:  # net_value
                p_name, p_unit = "net_value", "USD"
                if outcomes is not None and value is not None:
                    primary_value = (value - incentive) * outcomes - spend
                    efficiency = -(primary_value / spend) if spend else None
                elif outcomes:
                    efficiency = spend / outcomes  # fall back to cost ranking when value unknown

            lim_row = repo.ad_limit(scope["scope_id"], ad_id, as_of)
            cm = CandidateMetric(
                ad_id=ad_id, scope_id=scope["scope_id"], eligible=bool(scope["eligible"]),
                scope_cap_usd=scope["max_spend_usd"], deliveries=evs, spend_usd=r2(spend),
                qualifying_outcomes=outcomes, primary_name=p_name, primary_unit=p_unit,
                primary_value=r2(primary_value),
                primary_status=o_status if o_status != "confirmed" else ("confirmed" if primary_value is not None else "unavailable"),
                outcome_status=o_status,
                secondary_name=sec_metric, secondary_numerator=num, secondary_denominator=den,
                secondary_value=r2(num_rate), secondary_status=s_status, secondary_operator=op,
                secondary_limit=limit, meets_limit=meets(num_rate, op, limit),
                ad_limit_id=lim_row["limit_id"] if lim_row else None,
                ad_cap_usd=lim_row["max_spend_usd"] if lim_row else None,
                ad_limit_reason=lim_row["reason"] if lim_row else None,
                unit_value_usd=value, efficiency=efficiency,
            )
            _assess(cm, repo.ads.get(ad_id))
            out.append(cm)
    return out


def _assess(cm: CandidateMetric, ad: Optional[Row]) -> None:
    """Hard eligibility gates. Directive-based gates are applied later by the allocator."""
    reasons = cm.block_reasons
    if ad is not None and ad["ad_source"] != "campaign":
        reasons.append("peer ad: benchmark only, not client inventory")
    if not cm.eligible:
        reasons.append("scope is not eligible for booking")
    elif not cm.scope_cap_usd:
        reasons.append("scope has no spend room (cap $0)")
    if cm.outcome_status != "confirmed":
        reasons.append(f"qualifying outcome is {cm.outcome_status} at cutoff")
    elif not cm.qualifying_outcomes:
        reasons.append("no confirmed qualifying outcomes")
    if cm.secondary_status != "confirmed":
        reasons.append(f"secondary metric is {cm.secondary_status} at cutoff")
    elif cm.meets_limit is False:
        reasons.append(f"secondary {cm.secondary_value}% fails {cm.secondary_operator} {cm.secondary_limit:g}% limit")
    if cm.ad_cap_usd is not None and cm.ad_cap_usd <= 0:
        reasons.append(f"ad limit {cm.ad_limit_id} sets $0 spend")
    if cm.efficiency is None and not reasons:
        reasons.append("primary metric cannot be computed")
    cm.fundable = not reasons
