"""LangGraph orchestration of the campaign-planning agent.

    load_case -> analyze_request -> retrieve_evidence -> inspect_creatives? -> allocate
              -> plan_test -> write_plan -> verify --(issues, 1 retry)--> write_plan
                                                  \\-> finalize

Deterministic nodes own every number and constraint (budget, caps, cutoff,
secondary limit). LLM/VLM nodes own interpretation, creative understanding
and the written plan. The verifier sits between the two.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from .agents.creative_inspector import apply_feature_gates, inspect_ads
from .agents.evidence import (baseline_evidence_refs, candidate_table, decision_metric_rows, dedupe_refs, known_ids)
from .agents.planner import fallback_plan, write_plan
from .agents.request_analyst import analyze_request
from .agents.verifier import sanitize, verify_narrative
from .analytics.allocator import AllocationResult, allocate, apply_directive_gates, money
from .analytics.metrics import CandidateMetric, compute_case_metrics
from .analytics.test_planner import plan_test_feasibility
from .data.repository import DataRepository
from .llm.client import LLMClient
from .schemas import CampaignPlan, CreativeFinding, PlanNarrative, RequestDirectives
from . import tools as T


class CaseState(TypedDict, total=False):
    case_id: str
    request: Dict[str, Any]
    brief: str
    scopes: Dict[str, dict]
    ads: List[Dict[str, Any]]
    limit_notes: List[Dict[str, Any]]
    directives: RequestDirectives
    candidates: List[CandidateMetric]
    ab_tests: List[Dict[str, Any]]
    segments: Dict[str, List[Dict[str, Any]]]
    peers: List[Dict[str, Any]]
    creative: List[CreativeFinding]
    allocation: AllocationResult
    test_feasibility: Dict[str, Any]
    narrative: PlanNarrative
    issues: List[str]
    attempts: int
    plan: CampaignPlan
    trace: List[Dict[str, Any]]


class CampaignAgent:
    def __init__(self, repo: DataRepository, llm: LLMClient, video_frames: int = 6):
        self.repo, self.llm, self.video_frames = repo, llm, video_frames
        T.bind_repository(repo)
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(CaseState)
        g.add_node("load_case", self.load_case)
        g.add_node("analyze_request", self.analyze_request)
        g.add_node("retrieve_evidence", self.retrieve_evidence)
        g.add_node("inspect_creatives", self.inspect_creatives)
        g.add_node("allocate", self.allocate)
        g.add_node("plan_test", self.plan_test)
        g.add_node("write_plan", self.write_plan)
        g.add_node("verify", self.verify)
        g.add_node("finalize", self.finalize)
        g.set_entry_point("load_case")
        g.add_edge("load_case", "analyze_request")
        g.add_edge("analyze_request", "retrieve_evidence")
        g.add_conditional_edges("retrieve_evidence", self._needs_creative, {"inspect": "inspect_creatives", "skip": "allocate"})
        g.add_edge("inspect_creatives", "allocate")
        g.add_edge("allocate", "plan_test")
        g.add_edge("plan_test", "write_plan")
        g.add_edge("write_plan", "verify")
        g.add_conditional_edges("verify", self._after_verify, {"retry": "write_plan", "done": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()

    def run(self, case_id: str) -> CaseState:
        return self.graph.invoke({"case_id": case_id, "trace": [], "attempts": 0}, {"recursion_limit": 25})

    @staticmethod
    def _log(state: CaseState, node: str, **data: Any) -> None:
        state["trace"].append({"type": "node", "node": node, "t": round(time.time(), 3), **data})

    # ------------------------------------------------------------------ nodes
    def load_case(self, s: CaseState) -> CaseState:
        req = self.repo.get_request(s["case_id"])
        tr = s["trace"]
        brief = T.run_tool(tr, T.get_campaign_brief, campaign_id=req["campaign_id"])
        scopes = T.run_tool(tr, T.list_case_scopes, summarize=lambda r: [(x["scope_id"], x["region"], x["eligible"], x["max_spend_usd"]) for x in r], case_id=s["case_id"])
        ads = T.run_tool(tr, T.list_campaign_ads, summarize=lambda r: [(a["ad_id"], a["ad_source"]) for a in r], campaign_id=req["campaign_id"])
        notes = []
        for sc in scopes:
            for l in T.run_tool(tr, T.get_ad_limits, summarize=lambda r: [x["limit_id"] for x in r], scope_id=sc["scope_id"], as_of=req["as_of"]):
                notes.append({"limit_id": l["limit_id"], "scope_id": l["scope_id"], "ad_id": l["ad_id"], "max_spend_usd": l["max_spend_usd"],
                              "effective_on": l["effective_on"], "reason": l["reason"]})
        self._log(s, "load_case", as_of=req["as_of"], budget=req["budget_usd"])
        return {"request": req, "brief": brief, "scopes": {x["scope_id"]: x for x in scopes}, "ads": ads, "limit_notes": notes}

    def analyze_request(self, s: CaseState) -> CaseState:
        req = s["request"]
        dels = [d["delivery_id"] for sid in s["scopes"] for d in self.repo.deliveries_for_scope(sid, req["as_of"])]
        ab_ids = sorted(self.repo.ab_tests_for_deliveries(dels, req["as_of"]))
        d = analyze_request(self.llm, req, s["brief"], list(s["scopes"].values()), s["ads"], s["limit_notes"], ab_ids)
        self._log(s, "analyze_request", directives=d.model_dump(exclude_none=True))
        return {"directives": d}

    def retrieve_evidence(self, s: CaseState) -> CaseState:
        req, d = s["request"], s["directives"]
        vals = {u.ad_id: u.value_usd for u in d.unit_values}
        cands = compute_case_metrics(self.repo, req, vals)
        s["trace"].append({"type": "tool_call", "tool": "query_performance", "args": {"case_id": req["case_id"], "unit_values": vals},
                           "result_summary": [{"key": c.key, "eligible": c.eligible, "spend": c.spend_usd, "outcomes": c.qualifying_outcomes,
                                               "primary": c.primary_value, "sec": c.secondary_value, "sec_status": c.secondary_status,
                                               "fundable": c.fundable, "blocked": c.block_reasons,
                                               "records": [x for dl in c.deliveries for x in (dl.delivery_id, dl.outcome_report_id, dl.secondary_report_id) if x]}
                                              for c in cands]})
        dels = [dl.delivery_id for c in cands for dl in c.deliveries]
        ab = [T.run_tool(s["trace"], T.get_ab_test, summarize=lambda r: [(a["arm_id"], a["ad_ids"], a["cost_per_outcome"], a["secondary_rate_pct"]) for a in r["arms"]],
                         comparison_id=cid, as_of=req["as_of"], success_event=req["success_event"], secondary_metric=req["secondary_metric"],
                         secondary_operator=req["secondary_operator"], secondary_limit=float(req["secondary_limit_pct"]))
              for cid in sorted(self.repo.ab_tests_for_deliveries(dels, req["as_of"]))]
        segs = {}
        for did in dels:
            if self.repo.video_segments(did, req["as_of"]):
                segs[did] = T.run_tool(s["trace"], T.get_video_segments, summarize=lambda r: [(x["segment_report_id"], x["window"], x["cta_clicks_per_100_playbacks"]) for x in r],
                                       delivery_id=did, as_of=req["as_of"])
        peers = T.run_tool(s["trace"], T.get_peer_benchmarks, summarize=lambda r: [p["ad_id"] for p in r], campaign_id=req["campaign_id"], as_of=req["as_of"])
        return {"candidates": cands, "ab_tests": ab, "segments": segs, "peers": peers}

    def _needs_creative(self, s: CaseState) -> str:
        d = s["directives"]
        need = d.needs_creative_inspection or d.required_creative_features or d.forbidden_creative_features or d.needs_new_creative_brief or bool(s["segments"])
        return "inspect" if need else "skip"

    def inspect_creatives(self, s: CaseState) -> CaseState:
        d = s["directives"]
        priority: List[str] = []
        fundable = sorted((c for c in s["candidates"] if c.fundable), key=lambda c: c.efficiency)
        if d.required_creative_features or d.forbidden_creative_features:
            priority += [c.ad_id for c in fundable]
        delivery_ad = {dl.delivery_id: c.ad_id for c in s["candidates"] for dl in c.deliveries}
        priority += [delivery_ad[x] for x in s["segments"] if x in delivery_ad]
        for t in s["ab_tests"]:
            for a in t["arms"]:
                priority += a["ad_ids"]
        priority += [c.ad_id for c in fundable]
        bounds: Dict[str, List[float]] = {}
        for did, segs in s["segments"].items():
            if did in delivery_ad:
                bounds.setdefault(delivery_ad[did], []).extend(x["start_ms"] for x in segs)
        max_ads = 6 if (d.required_creative_features or d.forbidden_creative_features) else 3
        # Placement rules in force at the cutoff (signed handoffs, inventory specs) per ad, eligible scopes only:
        # these carry the concrete visual requirement the creative must be checked against.
        rules: Dict[str, Dict[str, str]] = {}
        for c in s["candidates"]:
            if c.eligible and c.ad_limit_reason:
                rules.setdefault(c.ad_id, {})[c.scope_id] = c.ad_limit_reason
        findings = inspect_ads(self.llm, self.repo, s["case_id"], priority, d, bounds, self.video_frames, max_ads=max_ads,
                               request_text=s["request"].get("question", ""), placement_rules=rules)
        s["trace"].append({"type": "tool_call", "tool": "inspect_creative", "args": {"ad_ids": [f.ad_id for f in findings]},
                           "result_summary": [f.model_dump(exclude_none=True) for f in findings]})
        return {"creative": findings}

    def allocate(self, s: CaseState) -> CaseState:
        req, d = s["request"], s["directives"]
        blocked = apply_feature_gates(s.get("creative", []), d)
        apply_directive_gates(s["candidates"], s["scopes"], d.min_confirmed_outcomes, blocked, d.excluded_regions, d.restrict_to_ads)
        res = allocate(s["candidates"], s["scopes"], float(req["budget_usd"]))
        self._log(s, "allocate", lines=[l.__dict__ for l in res.lines], unallocated=res.unallocated_usd,
                  ranking=res.ranking, excluded=res.excluded, scope_room_left=res.scope_room_left)
        return {"allocation": res}

    def plan_test(self, s: CaseState) -> CaseState:
        d = s["directives"]
        feas = plan_test_feasibility(d.test_pricing, s["allocation"].unallocated_usd) if d.needs_proposed_test else {}
        self._log(s, "plan_test", feasibility=feas)
        return {"test_feasibility": feas}

    def _pack(self, s: CaseState) -> Dict[str, Any]:
        req, alloc = s["request"], s["allocation"]
        return {
            "request": req,
            "directives": s["directives"].model_dump(exclude_none=True),
            "brief": s["brief"][:2500],
            "scopes": [{k: v for k, v in sc.items()} for sc in s["scopes"].values()],
            "ads": [{"ad_id": a["ad_id"], "source": a["ad_source"], "brand": a["brand"], "copy": a["ad_copy"], "cta": a["cta"], "media": a["media_path"]} for a in s["ads"]],
            "metrics_table": candidate_table(s["candidates"], s["scopes"]),
            "final_allocation": {"lines": [l.__dict__ for l in alloc.lines], "unallocated_usd": alloc.unallocated_usd,
                                 "scope_room_left_after": alloc.scope_room_left, "ranking_by_efficiency": alloc.ranking},
            "completed_ab_tests": s["ab_tests"],
            "video_segments": s["segments"],
            "creative_findings": [f.model_dump(exclude_none=True) for f in s.get("creative", [])],
            "peer_benchmarks": s["peers"],
            "ad_limit_notes": s["limit_notes"],
            "test_feasibility": s.get("test_feasibility") or None,
        }

    def write_plan(self, s: CaseState) -> CaseState:
        attempts = s.get("attempts", 0) + 1
        n = write_plan(self.llm, self._pack(s), s.get("issues") if attempts > 1 else None)
        source = "llm"
        if n is None:
            n = fallback_plan(s["request"], s["directives"], s["candidates"], s["allocation"], s["scopes"], s["ab_tests"], s["segments"], s.get("test_feasibility", {}))
            source = "deterministic_fallback"
        self._log(s, "write_plan", attempt=attempts, source=source)
        return {"narrative": n, "attempts": attempts}

    def _ids(self, s: CaseState):
        known = known_ids(s["request"], s["candidates"], s["scopes"], s["ab_tests"], s["segments"], s["ads"], s["peers"],
                          [n["limit_id"] for n in s["limit_notes"]])
        ab_ids = {t["comparison_id"] for t in s["ab_tests"]}
        arms = {t["comparison_id"]: {a["arm_id"] for a in t["arms"]} for t in s["ab_tests"]}
        return known, ab_ids, arms

    def verify(self, s: CaseState) -> CaseState:
        known, ab_ids, arms = self._ids(s)
        issues = verify_narrative(s["narrative"], known, ab_ids, arms, s["directives"].needs_proposed_test, s["request"])
        self._log(s, "verify", attempt=s["attempts"], issues=issues)
        return {"issues": issues}

    def _after_verify(self, s: CaseState) -> str:
        return "retry" if s["issues"] and s["attempts"] < 2 and self.llm.enabled else "done"

    def finalize(self, s: CaseState) -> CaseState:
        req, alloc, n = s["request"], s["allocation"], s["narrative"]
        known, ab_ids, _ = self._ids(s)
        n, dropped = sanitize(n, known, ab_ids)
        comps = [c.model_dump(exclude_none=True) for c in n.comparisons]
        feas = s.get("test_feasibility") or {}
        for c in comps:
            if c["status"] == "proposed":
                c["comparison_id"] = None
                if feas:
                    c.update({k: v for k, v in feas.items() if k in (
                        "estimated_cost_usd", "cost_breakdown", "available_for_test_usd", "fits_budget", "shortfall_usd",
                        "affordable_media_per_arm_usd", "headroom_usd", "sample_size_per_arm", "sample_available_per_arm",
                        "sample_feasible", "delivery_days", "review_days", "start_date", "expected_result_date", "fits_deadline")})
                break
        cited_segments = [r.source_id for r in n.creative_recommendations if r.source_id and r.source_id.startswith("video-segment")]
        base_refs = baseline_evidence_refs(req, s["candidates"], alloc, s["scopes"], s["ab_tests"], cited_segments)
        refs = dedupe_refs([r.model_dump() for r in n.evidence_refs] + base_refs)
        plan = CampaignPlan(
            case_id=req["case_id"],
            allocations=[{"ad_variant_id": l.ad_id, "scope": {"scope_id": l.scope_id}, "allocation_usd": money(l.amount_usd)} for l in alloc.lines],
            unallocated_budget_usd=alloc.unallocated_usd,
            decision_metrics=decision_metric_rows(s["candidates"]),
            creative_recommendations=[r.model_dump(exclude_none=True) for r in n.creative_recommendations],
            comparisons=comps,
            evidence_refs=refs,
            rationale=" ".join(n.rationale.split()),
        )
        self._log(s, "finalize", dropped_invalid_ids=dropped, n_refs=len(refs))
        return {"plan": plan}
