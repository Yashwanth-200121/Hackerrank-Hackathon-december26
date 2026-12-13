"""Request Analyst agent: free-text question -> structured RequestDirectives (LLM),
with a conservative rule-based fallback for offline runs."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from ..llm.client import LLMClient
from ..schemas import AdValue, RequestDirectives, TestPricing

PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "request_analyst.md").read_text(encoding="utf-8")


def analyze_request(llm: LLMClient, req: Dict[str, Any], brief: str, scopes: List[Dict[str, Any]],
                    ads: List[Dict[str, Any]], limit_notes: List[Dict[str, Any]], ab_ids: List[str]) -> RequestDirectives:
    context = {
        "request": req,
        "scopes": [{k: s[k] for k in ("scope_id", "region", "country", "audience", "channel", "os", "language", "eligible", "max_spend_usd")} for s in scopes],
        "client_ads": [{"ad_id": a["ad_id"], "copy": (a["ad_copy"] or "")[:220], "cta": a["cta"], "has_media": bool(a["media_path"]), "source": a["ad_source"]} for a in ads],
        "ad_limit_notes": limit_notes,
        "completed_ab_tests_in_scope": ab_ids,
        "brief_excerpt": brief[:1800],
    }
    res = llm.structured(role="reasoning", schema=RequestDirectives, system=PROMPT,
                         content="Analyze this request.\n" + json.dumps(context, ensure_ascii=False, default=str),
                         case_id=req["case_id"], node="request_analyst")
    fallback = heuristic_directives(req, scopes, limit_notes, ab_ids)
    if res is None:
        return fallback
    # Safety: keep only IDs/regions that exist; LLM-extracted values must appear literally in the text.
    valid_ads = {a["ad_id"] for a in ads}
    res.unit_values = [u for u in res.unit_values if u.ad_id in valid_ads and _num_in_text(u.value_usd, req["question"])]
    res.restrict_to_ads = [a for a in res.restrict_to_ads if a in valid_ads]
    regions = {(s.get("region") or "").lower(): s.get("region") for s in scopes}
    res.excluded_regions = [regions[r.lower()] for r in res.excluded_regions if r and r.lower() in regions]
    if not res.unit_values and fallback.unit_values:
        res.unit_values = fallback.unit_values
    res.needs_completed_comparison = res.needs_completed_comparison or bool(ab_ids) and fallback.needs_completed_comparison
    return res


def _num_in_text(v: float, text: str) -> bool:
    s = f"{v:g}"
    return s in text or f"{v:.2f}" in text


def heuristic_directives(req: Dict[str, Any], scopes: List[Dict[str, Any]], limit_notes: List[Dict[str, Any]], ab_ids: List[str]) -> RequestDirectives:
    q = req["question"]
    ql = q.lower()
    vals: Dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)(?: per qualifying unit)? for (ad_\d+)", q):
        vals[m.group(2)] = float(m.group(1))
    m = re.search(r"at least (\d+) confirmed outcomes", ql)
    regions = []
    for s in scopes:
        reg = s.get("region") or ""
        if reg and re.search(rf"{re.escape(reg.lower())}\s+(is|are)\s+closed\b", ql):
            regions.append(reg)
        if reg and re.search(rf"\bout of {re.escape(reg.lower())}\b", ql):
            regions.append(reg)
    pricing = None
    pm = re.search(r"\$(\d+(?:\.\d+)?) of media for each arm|\$(\d+(?:\.\d+)?)[- ]per[- ]arm|media (?:floor )?is \$(\d+(?:\.\d+)?) (?:for each|per) arm", ql)
    if pm:
        pricing = TestPricing(media_per_arm_usd=float(next(g for g in pm.groups() if g)), source_ids=[req["case_id"]])
    test_words = ("test", "experiment", "follow-up", "a/b")
    return RequestDirectives(
        intent_summary=q[:200],
        unit_values=[AdValue(ad_id=k, value_usd=v) for k, v in vals.items()],
        min_confirmed_outcomes=int(m.group(1)) if m else None,
        excluded_regions=sorted(set(regions)),
        needs_creative_inspection=any(w in ql for w in ("timestamp", "image", "opening", "creative", "copy", "video", "visible", "still")),
        needs_completed_comparison=bool(ab_ids) and any(w in ql for w in ("test", "readout", "comparison", "arm", "finished")),
        needs_proposed_test=any(w in ql for w in test_words) and any(w in ql for w in ("propose", "follow-up", "draft", "sketch", "specify", "recommend", "next", "design")),
        needs_new_creative_brief="new creative" in ql or "brief" in ql,
        test_pricing=pricing,
    )
