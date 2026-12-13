"""Agent tools: the only way the agent reads the archive.

Each tool is a LangChain ``@tool`` (so it can be bound to a tool-calling model)
and is also invoked directly by the LangGraph nodes. Every invocation is
written to the case trace, so the evaluator can audit *what evidence was
retrieved* and confirm it respected the ``as_of`` cutoff.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import tool

from .analytics.metrics import CandidateMetric, compute_case_metrics, r2
from .data.repository import DataRepository
from .llm.media import fmt_ts

_REPO: Optional[DataRepository] = None


def bind_repository(repo: DataRepository) -> None:
    global _REPO
    _REPO = repo


def repo() -> DataRepository:
    if _REPO is None:
        raise RuntimeError("repository not bound")
    return _REPO


# ----------------------------------------------------------------------------- brief & scope
@tool
def get_campaign_brief(campaign_id: str) -> str:
    """Return the client's campaign brief (goal, audience, qualifying outcome, budget, deadline)."""
    return repo().get_brief(campaign_id) or "No brief found."


@tool
def list_case_scopes(case_id: str) -> List[Dict[str, Any]]:
    """List the markets/audiences/placements for a case, with eligibility and spend caps."""
    return repo().case_scopes(case_id)


@tool
def list_campaign_ads(campaign_id: str) -> List[Dict[str, Any]]:
    """List client and peer creatives for a campaign: copy, CTA, media files, source."""
    return repo().campaign_ads(campaign_id)


# ----------------------------------------------------------------------------- performance
@tool
def query_performance(case_id: str, unit_values_json: str = "{}") -> List[Dict[str, Any]]:
    """Reconstruct primary and secondary metrics for every ad x scope in the case, using only
    reports published on or before the request's as_of date."""
    r = repo()
    req = r.get_request(case_id)
    vals = json.loads(unit_values_json or "{}")
    return [c.to_dict() for c in compute_case_metrics(r, req, vals)]


@tool
def get_ad_limits(scope_id: str, as_of: str) -> List[Dict[str, Any]]:
    """Ad-specific spend/fulfillment limits in a scope, latest effective by as_of."""
    return repo().ad_limits_for_scope(scope_id, as_of)


@tool
def get_ab_test(comparison_id: str, as_of: str, success_event: str, secondary_metric: str,
                secondary_operator: str, secondary_limit: float) -> Dict[str, Any]:
    """Analyze a completed A/B comparison: per-arm deliveries, spend, outcomes, cost per outcome and
    secondary rate, with each arm's status at the cutoff."""
    return analyze_ab_test(repo(), comparison_id, as_of, success_event, secondary_metric, secondary_operator, secondary_limit)


@tool
def get_video_segments(delivery_id: str, as_of: str) -> List[Dict[str, Any]]:
    """Timestamped playback retention and CTA clicks for a video delivery."""
    return summarize_segments(repo(), delivery_id, as_of)


@tool
def get_peer_benchmarks(campaign_id: str, as_of: str) -> List[Dict[str, Any]]:
    """Peer (competitor) ads for the campaign with their delivery and outcome records, for benchmarking only."""
    return peer_benchmarks(repo(), campaign_id, as_of)


ALL_TOOLS = [get_campaign_brief, list_case_scopes, list_campaign_ads, query_performance, get_ad_limits,
             get_ab_test, get_video_segments, get_peer_benchmarks]


# ----------------------------------------------------------------------------- helpers
def analyze_ab_test(r: DataRepository, comparison_id: str, as_of: str, event: str, metric: str, op: str, limit: float) -> Dict[str, Any]:
    rows = [a for a in r.ab_by_comparison.get(comparison_id, []) if a["reported_on"] <= as_of]
    arms: Dict[str, Dict[str, Any]] = {}
    for a in rows:
        d = r.deliveries[a["delivery_id"]]
        o = r.outcome_report(d["delivery_id"], event, as_of)
        s = r.secondary_report(d["delivery_id"], metric, as_of)
        arm = arms.setdefault(a["arm_id"], {
            "arm_id": a["arm_id"], "deliveries": [], "ads": set(), "scopes": set(), "spend_usd": 0.0,
            "outcomes": 0, "outcome_status": "confirmed", "sec_num": 0, "sec_den": 0, "secondary_status": "confirmed",
            "source_ids": [], "assignment": a["assignment_method"], "changed_element": a["changed_element"],
            "held_fixed": a["held_fixed"], "reported_on": a["reported_on"],
        })
        arm["deliveries"].append(d["delivery_id"])
        arm["ads"].add(d["ad_id"])
        arm["scopes"].add(d["scope_id"])
        arm["spend_usd"] += float(d["spend_usd"])
        if o is None or o["count"] is None:
            arm["outcome_status"] = "pending" if (o and o.get("settles_on")) else "unavailable"
        else:
            arm["outcomes"] += o["count"]
            arm["source_ids"].append(o["report_id"])
        if s is None or s["numerator"] is None:
            arm["secondary_status"] = "pending" if (s and s.get("settles_on")) else "unavailable"
            if s:
                arm["source_ids"].append(s["report_id"])
                arm["secondary_settles_on"] = s.get("settles_on")
        else:
            arm["sec_num"] += s["numerator"]
            arm["sec_den"] += s["denominator"]
            arm["source_ids"].append(s["report_id"])
    out_arms = []
    for arm in sorted(arms.values(), key=lambda x: x["arm_id"]):
        cpo = arm["spend_usd"] / arm["outcomes"] if arm["outcome_status"] == "confirmed" and arm["outcomes"] else None
        rate = 100.0 * arm["sec_num"] / arm["sec_den"] if arm["secondary_status"] == "confirmed" and arm["sec_den"] else None
        ok = None if rate is None else (rate <= limit + 1e-9 if op == "<=" else rate >= limit - 1e-9)
        out_arms.append({
            "arm_id": arm["arm_id"], "ad_ids": sorted(arm["ads"]), "scope_ids": sorted(arm["scopes"]),
            "deliveries": arm["deliveries"], "spend_usd": r2(arm["spend_usd"]),
            "qualifying_outcomes": arm["outcomes"] if arm["outcome_status"] == "confirmed" else None,
            "outcome_status": arm["outcome_status"], "cost_per_outcome": r2(cpo),
            "secondary_numerator": arm["sec_num"] if rate is not None else None,
            "secondary_denominator": arm["sec_den"] if rate is not None else None,
            "secondary_rate_pct": r2(rate), "secondary_status": arm["secondary_status"],
            "secondary_settles_on": arm.get("secondary_settles_on"),
            "meets_limit": ok, "source_ids": arm["source_ids"],
            "assignment": arm["assignment"], "changed_element": arm["changed_element"], "held_fixed_note": arm["held_fixed"],
        })
    return {"comparison_id": comparison_id, "reported_on": rows[0]["reported_on"] if rows else None, "arms": out_arms}


def summarize_segments(r: DataRepository, delivery_id: str, as_of: str) -> List[Dict[str, Any]]:
    out = []
    for s in r.video_segments(delivery_id, as_of):
        start = s["playbacks_at_start"]
        out.append({
            "segment_report_id": s["segment_report_id"], "delivery_id": delivery_id,
            "window": f"{fmt_ts(s['segment_start_ms'])}–{fmt_ts(s['segment_end_ms'])}",
            "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
            "playbacks_at_start": start, "playbacks_at_end": s["playbacks_at_end"],
            "retention_pct": r2(100.0 * s["playbacks_at_end"] / start) if start else None,
            "cta_clicks": s["cta_clicks"],
            "cta_clicks_per_100_playbacks": r2(100.0 * s["cta_clicks"] / start) if (start and s["cta_clicks"] is not None) else None,
        })
    return out


def peer_benchmarks(r: DataRepository, campaign_id: str, as_of: str) -> List[Dict[str, Any]]:
    out = []
    for ad in r.campaign_ads(campaign_id, "peer"):
        dels = [d for d in r.deliveries.values() if d["ad_id"] == ad["ad_id"] and d["delivery_date"] <= as_of]
        recs = []
        for d in dels:
            sc = r.scopes.get(d["scope_id"], {})
            recs.append({
                "delivery_id": d["delivery_id"], "scope_id": d["scope_id"], "region": sc.get("region"),
                "audience": sc.get("audience"), "date": d["delivery_date"], "spend_usd": d["spend_usd"],
                "impressions": d["impressions"], "clicks": d["clicks"],
                "reports": [{"report_id": f["report_id"], "event": f["event"], "count": f["count"],
                             "measurement_definition": f["measurement_definition"]} for f in r.funnel_reports(d["delivery_id"], as_of)],
            })
        out.append({"ad_id": ad["ad_id"], "brand": ad["brand"], "copy": ad["ad_copy"], "cta": ad["cta"],
                    "media": ad["media_path"], "deliveries": recs})
    return out


def run_tool(trace: List[Dict[str, Any]], fn, summarize: Optional[Callable[[Any], Any]] = None, **kwargs) -> Any:
    """Invoke a tool and record the call in the case trace."""
    result = fn.invoke(kwargs)
    trace.append({"type": "tool_call", "tool": fn.name, "args": kwargs,
                  "result_summary": summarize(result) if summarize else _default_summary(result)})
    return result


def _default_summary(res: Any) -> Any:
    if isinstance(res, list):
        return {"count": len(res)}
    if isinstance(res, str):
        return res[:160]
    if isinstance(res, dict):
        return {k: res[k] for k in list(res)[:4]}
    return str(res)[:160]
