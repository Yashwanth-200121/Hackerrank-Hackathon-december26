"""Verifier: deterministic guardrails on the planner's narrative before it is published.

Issues found here go back to the planner once (LangGraph repair edge). Anything that
remains is repaired mechanically (invalid IDs dropped, deterministic numbers enforced).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from ..schemas import PlanNarrative

ID_RE = re.compile(r"\b(?:outcome-report|secondary-report|ab-test|video-segment|ad-limit)_\d+\b|\b(?:scope|delivery|ad|case)_\d+\b")


def verify_narrative(n: PlanNarrative, known: Set[str], ab_ids: Set[str], ab_arms: Dict[str, Set[str]],
                     needs_test: bool, req: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    for r in n.evidence_refs:
        if r.source_id not in known:
            issues.append(f"evidence_refs cites unknown or out-of-scope id '{r.source_id}'")
    for c in n.comparisons:
        if c.status == "analyzed":
            if c.comparison_id not in ab_ids:
                issues.append(f"analyzed comparison '{c.comparison_id}' is not a completed test available at the cutoff")
            elif not set(c.arms) <= ab_arms.get(c.comparison_id, set()):
                issues.append(f"comparison {c.comparison_id} arms must be the recorded arm IDs {sorted(ab_arms[c.comparison_id])}")
            if not c.finding:
                issues.append(f"analyzed comparison {c.comparison_id} needs a finding")
        else:
            if c.comparison_id is not None:
                issues.append("proposed comparisons must have comparison_id null")
            if not c.decision_rule:
                issues.append("proposed comparison needs a decision_rule naming primary metric and secondary limit")
            elif not re.search(r"\d", c.decision_rule):
                issues.append("decision_rule must state the secondary limit value")
    if needs_test and not any(c.status == "proposed" for c in n.comparisons):
        issues.append("the request asks for a test: add one proposed comparison")
    for rec in n.creative_recommendations:
        if rec.ad_variant_id and rec.ad_variant_id not in known:
            issues.append(f"creative recommendation references unknown ad '{rec.ad_variant_id}'")
    for tok in set(ID_RE.findall(n.rationale)):
        if tok not in known:
            issues.append(f"rationale mentions unknown id '{tok}'")
    if not n.rationale.strip():
        issues.append("rationale is empty")
    return issues


def sanitize(n: PlanNarrative, known: Set[str], ab_ids: Set[str]) -> Tuple[PlanNarrative, List[str]]:
    dropped: List[str] = []
    refs = []
    for r in n.evidence_refs:
        (refs.append(r) if r.source_id in known else dropped.append(r.source_id))
    n.evidence_refs = refs
    comps = []
    for c in n.comparisons:
        if c.status == "analyzed" and c.comparison_id not in ab_ids:
            dropped.append(str(c.comparison_id))
            continue
        if c.status == "proposed":
            c.comparison_id = None
        comps.append(c)
    n.comparisons = comps
    for rec in n.creative_recommendations:
        if rec.ad_variant_id and rec.ad_variant_id not in known:
            dropped.append(rec.ad_variant_id)
            rec.ad_variant_id = None
        if rec.source_id and rec.source_id not in known:
            rec.source_id = None
    return n, dropped
