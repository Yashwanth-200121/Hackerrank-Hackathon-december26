"""Campaign Planner agent: writes comparisons, creative recommendations, citations and the
rationale from the verified evidence pack. The allocation itself is fixed upstream.

The deterministic fallback writes a complete, evidence-backed narrative, so offline runs
and failed LLM calls still produce a valid plan."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analytics.allocator import AllocationResult, money
from ..analytics.metrics import CandidateMetric
from ..llm.client import LLMClient
from ..schemas import Comparison, CreativeRecommendation, EvidenceRef, PlanNarrative, RequestDirectives

PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "planner.md").read_text(encoding="utf-8")


def write_plan(llm: LLMClient, pack: Dict[str, Any], issues: Optional[List[str]] = None) -> Optional[PlanNarrative]:
    text = "Evidence pack:\n" + json.dumps(pack, ensure_ascii=False, default=str, separators=(",", ":"))
    if issues:
        text += "\n\nYour previous draft failed verification. Fix these issues:\n- " + "\n- ".join(issues)
    return llm.structured(role="reasoning", schema=PlanNarrative, system=PROMPT, content=text,
                          case_id=pack["request"]["case_id"], node="planner" + ("_repair" if issues else ""))


# ---------------------------------------------------------------------------- deterministic fallback
def fallback_plan(req: Dict[str, Any], d: RequestDirectives, cands: List[CandidateMetric], alloc: AllocationResult,
                  scopes: Dict[str, dict], ab: List[Dict[str, Any]], segments: Dict[str, List[Dict[str, Any]]],
                  test_feas: Dict[str, Any]) -> PlanNarrative:
    op, lim, metric = req["secondary_operator"], float(req["secondary_limit_pct"]), req["secondary_metric"]
    word = "at or below" if op == "<=" else "at or above"
    by_key = {c.key: c for c in cands}
    comps: List[Comparison] = []
    for t in ab:
        arms = t["arms"]
        parts = []
        for a in arms:
            p = f"${a['cost_per_outcome']} per outcome ({a['qualifying_outcomes']} on ${a['spend_usd']})" if a["cost_per_outcome"] is not None else f"outcomes {a['outcome_status']}"
            s = f"{a['secondary_rate_pct']}% {metric} ({a['secondary_numerator']}/{a['secondary_denominator']}), {'meets' if a['meets_limit'] else 'misses'} the limit" if a["secondary_rate_pct"] is not None else f"{metric} {a['secondary_status']}"
            parts.append(f"{a['arm_id']} ({'/'.join(a['ad_ids'])}): {p}; {s}")
        comps.append(Comparison(status="analyzed", comparison_id=t["comparison_id"], arms=[a["arm_id"] for a in arms],
                                varied=[(arms[0]["changed_element"] if arms else "")[:200]],
                                held_fixed=[(arms[0]["held_fixed_note"] if arms else "")[:200]],
                                finding=". ".join(parts) + "."))
    recs: List[CreativeRecommendation] = []
    best_seg = None
    for did, segs in segments.items():
        for s in segs:
            if s["cta_clicks_per_100_playbacks"] is not None and (best_seg is None or s["cta_clicks_per_100_playbacks"] > best_seg[1]["cta_clicks_per_100_playbacks"]):
                best_seg = (did, s)
    if best_seg and (d.needs_creative_inspection or d.needs_proposed_test):
        did, s = best_seg
        ad_id = next((c.ad_id for c in cands for dl in c.deliveries if dl.delivery_id == did), None)
        if s["start_ms"] > 0:
            recs.append(CreativeRecommendation(ad_variant_id=ad_id, element="video opening", reference=s["window"],
                                               proposed_change=f"Test a cut that opens with the {s['window']} moment.",
                                               reason=f"That window drew {s['cta_clicks_per_100_playbacks']} CTA clicks per 100 playbacks.",
                                               source_id=s["segment_report_id"]))
    if d.needs_proposed_test:
        top = alloc.lines[0].ad_id if alloc.lines else None
        comps.append(Comparison(status="proposed", comparison_id=None,
                                arms=[f"current {top or 'creative'}", "single proposed change"],
                                varied=[recs[0].element if recs else "one creative element"],
                                held_fixed=["audience", "placement", "offer", "CTA", "spend per arm"],
                                decision_rule=f"Switch if the variant improves {req['objective'].replace('_', ' ')} on {req['success_event']} and {metric} stays {word} {lim:g}% after both arms settle."))
    lines = []
    for l in alloc.lines:
        c = by_key[f"{l.ad_id}@{l.scope_id}"]
        region = scopes[l.scope_id].get("region")
        lines.append(f"Fund {l.ad_id} in {region} with ${money(l.amount_usd)} ({c.primary_name} {c.primary_value}, {metric} {c.secondary_value}% vs {op} {lim:g}%; limited by {l.binding_constraint.replace('_', ' ')}).")
    if not lines:
        lines.append("Hold the budget: no eligible ad and placement has settled results that meet the secondary limit at the cutoff.")
    if alloc.unallocated_usd > 0:
        lines.append(f"${alloc.unallocated_usd} stays unallocated because caps or the secondary limit leave no further supported placement; a new cap or a settling pending report would change this.")
    if test_feas:
        lines.append(f"The proposed test costs ${test_feas['estimated_cost_usd']} against ${test_feas['available_for_test_usd']} left after rollout ({'fits' if test_feas['fits_budget'] else 'does not fit'}).")
    return PlanNarrative(creative_recommendations=recs, comparisons=comps, evidence_refs=[], rationale=" ".join(lines))
