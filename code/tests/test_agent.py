import csv
import json
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "evaluation"))

from campaign_agent.analytics.allocator import allocate  # noqa: E402
from campaign_agent.analytics.metrics import compute_case_metrics  # noqa: E402
from campaign_agent.analytics.test_planner import plan_test_feasibility  # noqa: E402
from campaign_agent.config import get_settings  # noqa: E402
from campaign_agent.data.repository import DataRepository  # noqa: E402
from campaign_agent.graph import CampaignAgent  # noqa: E402
from campaign_agent.llm.client import LLMClient, UsageLedger  # noqa: E402
from campaign_agent.runner import plan_to_row  # noqa: E402
from campaign_agent.schemas import (Comparison, EvidenceRef, PlanNarrative, RequestDirectives, TestPricing)  # noqa: E402
from evaluator import Archive, evaluate_case  # noqa: E402

DATA = CODE.parent / "dataset"


@pytest.fixture(scope="module")
def repo():
    return DataRepository(DATA)


def _samples():
    with open(DATA / "sample_output.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_allocation_matches_all_worked_samples(repo):
    for ref in _samples():
        req = repo.get_request(ref["case_id"])
        scopes = {s["scope_id"]: s for s in repo.case_scopes(req["case_id"])}
        res = allocate(compute_case_metrics(repo, req), scopes, float(req["budget_usd"]))
        got = sorted((l.ad_id, l.scope_id, l.amount_usd) for l in res.lines)
        exp = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(ref["allocations_json"]))
        assert got == exp, ref["case_id"]
        assert res.unallocated_usd == pytest.approx(float(ref["unallocated_budget_usd"]))


def test_no_evidence_after_cutoff(repo):
    for cid, req in list(repo.requests.items())[:120]:
        for c in compute_case_metrics(repo, req):
            for d in c.deliveries:
                assert d.delivery_date <= req["as_of"]
                for rid in (d.outcome_report_id, d.secondary_report_id):
                    if rid:
                        rows = [r for r in repo._outcomes + repo._secondary if r["report_id"] == rid]
                        assert rows[0]["reported_on"] <= req["as_of"], (cid, rid)


def test_pending_secondary_blocks_funding(repo):
    req = repo.get_request("case_01")  # Seattle text uninstall report settles after cutoff
    c = {x.key: x for x in compute_case_metrics(repo, req)}["ad_12@scope_29"]
    assert c.secondary_status == "pending" and not c.fundable


def test_test_planner_arithmetic():
    f = plan_test_feasibility(TestPricing(media_per_arm_usd=22, one_time_fees_usd=6, required_per_arm=15, available_per_arm=34,
                                          assign_per_arm_per_day=18, review_days=2, start_date="2026-01-28",
                                          result_needed_by="2026-01-30"), available_after_rollout=40)
    assert f["estimated_cost_usd"] == 50 and f["fits_budget"] is False and f["shortfall_usd"] == 10
    assert f["delivery_days"] == 1 and f["expected_result_date"] == "2026-01-31" and f["fits_deadline"] is False


class StubLLM(LLMClient):
    """Exercises the LLM branches (directives, repair loop, sanitizer) without network calls."""

    def __init__(self):
        self.settings = get_settings()
        self.ledger = UsageLedger()
        self.provider = "stub"
        self.calls = []

    @property
    def enabled(self):
        return True

    def structured(self, *, role, schema, system, content, case_id, node):
        self.calls.append(node)
        if schema is RequestDirectives:
            return RequestDirectives(intent_summary="x", needs_proposed_test=True, excluded_regions=["Atlantis"],
                                     test_pricing=TestPricing(media_per_arm_usd=25))
        if schema is PlanNarrative:
            bad = node == "planner"  # first draft cites a fabricated id; repair draft is clean
            return PlanNarrative(
                comparisons=[Comparison(status="proposed", arms=["A", "B"], varied=["opening"], held_fixed=["audience"],
                                        decision_rule="Switch if cheaper and the limit of 6% holds.")],
                evidence_refs=[EvidenceRef(source_id="outcome-report_999999" if bad else "case_636", detail="d")],
                rationale="Keep the funded ad.")
        return None


def test_graph_with_stub_llm_repairs_and_sanitizes(repo):
    llm = StubLLM()
    agent = CampaignAgent(repo, llm)
    st = agent.run("case_636")
    assert llm.calls.count("planner") == 1 and llm.calls.count("planner_repair") == 1
    plan = st["plan"]
    assert all(r["source_id"] != "outcome-report_999999" for r in plan.evidence_refs)
    prop = [c for c in plan.comparisons if c["status"] == "proposed"][0]
    assert prop["estimated_cost_usd"] == 50 and prop["fits_budget"] is True  # 150 budget - 90 rollout = 60
    assert st["directives"].excluded_regions == []  # hallucinated region removed
    res = evaluate_case(plan_to_row(plan), repo.get_request("case_636"), Archive(DATA),
                        {"trace": st["trace"], "llm_calls": []})
    assert res.verdict in ("PASS", "WARN"), res.notes


def test_video_frames_extract(repo):
    from campaign_agent.llm.media import video_blocks
    ad = next(a for a in repo.ads.values() if a["media_path"].endswith(".mp4"))
    blocks = video_blocks(repo.media_files(ad["ad_id"])[0], n_frames=3)
    assert sum(b["type"] == "image_url" for b in blocks) >= 3
