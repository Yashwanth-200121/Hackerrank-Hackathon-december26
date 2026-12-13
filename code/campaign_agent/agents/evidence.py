"""Evidence pack assembly, decision-metric records and baseline citations.

Everything here is deterministic and computed from cutoff-filtered records, so
the numbers the planner LLM sees are exactly the numbers written to the CSV.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..analytics.allocator import AllocationResult, money
from ..analytics.metrics import CandidateMetric, r2
from ..data.repository import DataRepository


def decision_metric_rows(cands: List[CandidateMetric]) -> List[Dict[str, Any]]:
    rows = []
    ordered = sorted(cands, key=lambda c: (c.scope_id, c.efficiency if c.efficiency is not None else 1e9, c.ad_id))
    for c in ordered:
        if not c.eligible:
            continue
        sec: Dict[str, Any] = {
            "name": c.secondary_name, "value": c.secondary_value, "unit": "percent", "status": c.secondary_status,
            "operator": c.secondary_operator, "limit": c.secondary_limit, "meets_limit": c.meets_limit,
        }
        if c.secondary_numerator is not None:
            sec["numerator"], sec["denominator"] = c.secondary_numerator, c.secondary_denominator
        pending_dates = sorted({d.secondary_settles_on for d in c.deliveries if d.secondary_settles_on} |
                               {d.outcome_settles_on for d in c.deliveries if d.outcome_settles_on})
        if pending_dates:
            sec["expected_on"] = pending_dates[-1]
        prim: Dict[str, Any] = {"name": c.primary_name, "value": c.primary_value, "unit": c.primary_unit, "status": c.primary_status}
        row: Dict[str, Any] = {
            "ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id},
            "spend_usd": c.spend_usd, "qualifying_outcomes": c.qualifying_outcomes,
            "primary": prim, "secondary": sec,
        }
        if c.primary_name == "net_value" and c.unit_value_usd is not None:
            row["unit_value_usd"] = c.unit_value_usd
        rows.append(row)
    return rows


def candidate_table(cands: List[CandidateMetric], scopes: Dict[str, dict]) -> List[Dict[str, Any]]:
    out = []
    for c in cands:
        sc = scopes.get(c.scope_id, {})
        out.append({
            "ad": c.ad_id, "scope": c.scope_id, "region": sc.get("region"), "audience": sc.get("audience"),
            "os": sc.get("os"), "language": sc.get("language"), "eligible_scope": c.eligible, "scope_cap": c.scope_cap_usd,
            "ad_cap": c.ad_cap_usd, "ad_limit_id": c.ad_limit_id, "ad_limit_reason": (c.ad_limit_reason or "")[:240] or None,
            "spend": c.spend_usd, "outcomes": c.qualifying_outcomes, "primary": c.primary_value, "primary_status": c.primary_status,
            "sec_num": c.secondary_numerator, "sec_den": c.secondary_denominator, "sec_rate": c.secondary_value,
            "sec_status": c.secondary_status, "meets_limit": c.meets_limit, "fundable": c.fundable, "blocked_by": c.block_reasons,
            "deliveries": [{
                "id": d.delivery_id, "date": d.delivery_date, "spend": d.spend_usd, "impr": d.impressions, "clicks": d.clicks,
                "video_starts": d.video_starts, "outcome_report": d.outcome_report_id, "outcomes": d.outcome_count,
                "outcome_status": d.outcome_status, "measurement_definition": d.measurement_definition,
                "secondary_report": d.secondary_report_id, "sec": f"{d.secondary_numerator}/{d.secondary_denominator}",
                "sec_status": d.secondary_status, "sec_window_days": d.secondary_window_days,
                "pending_until": d.secondary_settles_on or d.outcome_settles_on,
                "funnel": [f"{f['event']}={f['count']} ({f['report_id']})" for f in d.funnel if f["stage"] == "funnel"],
                "ab_tests": d.ab_tests,
            } for d in c.deliveries],
        })
    return out


def baseline_evidence_refs(req: Dict[str, Any], cands: List[CandidateMetric], alloc: AllocationResult,
                           scopes: Dict[str, dict], ab: List[Dict[str, Any]], segments_cited: List[str]) -> List[Dict[str, Any]]:
    """Guaranteed citations for every number the decision depends on."""
    refs: List[Dict[str, Any]] = [{
        "source_id": req["case_id"],
        "detail": f"Budget ${money(float(req['budget_usd']))}, objective {req['objective']} on {req['success_event']}, "
                  f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%, cutoff {req['as_of']}.",
    }]
    funded = {(l.ad_id, l.scope_id) for l in alloc.lines}
    for sid in sorted({l.scope_id for l in alloc.lines}):
        s = scopes[sid]
        refs.append({"source_id": sid, "detail": f"Eligible {s.get('region')} placement ({s.get('audience')}); scope cap ${money(s.get('max_spend_usd') or 0)}."})
    for c in cands:
        if not c.eligible:
            continue
        tag = "funded" if (c.ad_id, c.scope_id) in funded else ("not funded: " + "; ".join(c.block_reasons) if c.block_reasons else "ranked below funded options")
        region = scopes.get(c.scope_id, {}).get("region")
        for d in c.deliveries:
            if d.outcome_report_id:
                cnt = d.outcome_count if d.outcome_count is not None else f"pending until {d.outcome_settles_on}"
                refs.append({"source_id": d.outcome_report_id, "detail": f"{c.ad_id} in {region} ({d.delivery_id}, ${money(d.spend_usd)} spend): {cnt} {req['success_event']} ({tag})."})
            if d.secondary_report_id:
                val = f"{d.secondary_numerator} of {d.secondary_denominator}" if d.secondary_numerator is not None else f"pending until {d.secondary_settles_on}"
                refs.append({"source_id": d.secondary_report_id, "detail": f"{c.ad_id} in {region}: {req['secondary_metric']} {val} over {d.secondary_window_days} days."})
        if c.ad_limit_id:
            refs.append({"source_id": c.ad_limit_id, "detail": f"{c.ad_id} in {region} capped at ${money(c.ad_cap_usd or 0)}: {(c.ad_limit_reason or '')[:120]}"})
    for t in ab:
        refs.append({"source_id": t["comparison_id"], "detail": f"Completed comparison of {', '.join(a['arm_id'] for a in t['arms'])} reported {t['reported_on']}."})
    for sid in segments_cited:
        refs.append({"source_id": sid, "detail": "Video segment engagement used for the creative recommendation."})
    return dedupe_refs(refs)


def dedupe_refs(refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for r in refs:
        sid = r.get("source_id")
        if not sid or sid in seen:
            continue
        seen.add(sid)
        out.append({"source_id": sid, "detail": r.get("detail", "")})
    return out


def known_ids(req: Dict[str, Any], cands: List[CandidateMetric], scopes: Dict[str, dict], ab: List[Dict[str, Any]],
              segments: Dict[str, List[Dict[str, Any]]], ads: List[Dict[str, Any]], peers: List[Dict[str, Any]],
              limit_ids: List[str]) -> set:
    ids = {req["case_id"], req["campaign_id"]} | set(scopes) | {a["ad_id"] for a in ads} | set(limit_ids)
    for c in cands:
        ids.add(c.ad_id)
        if c.ad_limit_id:
            ids.add(c.ad_limit_id)
        for d in c.deliveries:
            ids.add(d.delivery_id)
            ids.update(x for x in (d.outcome_report_id, d.secondary_report_id) if x)
            ids.update(f["report_id"] for f in d.funnel)
    for t in ab:
        ids.add(t["comparison_id"])
        for a in t["arms"]:
            ids.add(a["arm_id"])
            ids.update(a["deliveries"])
            ids.update(a["source_ids"])
    for segs in segments.values():
        ids.update(s["segment_report_id"] for s in segs)
    for p in peers:
        ids.add(p["ad_id"])
        for d in p["deliveries"]:
            ids.add(d["delivery_id"])
            ids.add(d["scope_id"])
            ids.update(r["report_id"] for r in d["reports"])
    return ids
