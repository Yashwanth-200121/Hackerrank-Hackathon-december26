"""Typed contracts shared by the agents, the allocator, the verifier and the evaluator."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- request analysis
class AdValue(BaseModel):
    ad_id: str
    value_usd: float = Field(description="Contribution per qualifying unit stated in the request for this ad")


class TestPricing(BaseModel):
    __test__ = False  # not a pytest class
    """Numbers needed to cost and time a proposed A/B test. Every field is optional:
    fill only what the request text or an ad-limit note actually states."""
    media_per_arm_usd: Optional[float] = None
    arms: int = 2
    one_time_fees_usd: Optional[float] = None
    start_date: Optional[str] = Field(None, description="ISO date the test slot starts (day zero)")
    result_needed_by: Optional[str] = Field(None, description="ISO date by which the result must be usable")
    required_per_arm: Optional[int] = Field(None, description="Distinct eligible people/units each arm must book")
    available_per_arm: Optional[int] = None
    assign_per_arm_per_day: Optional[int] = None
    review_days: Optional[int] = Field(None, description="Days after delivery needed for fulfillment/eligibility reporting")
    source_ids: List[str] = Field(default_factory=list, description="IDs (case_id or ad-limit_xx) the numbers came from")


class RequestDirectives(BaseModel):
    """Constraints and deliverables that the free-text question adds on top of the CSV fields."""
    intent_summary: str = Field(description="One sentence: what the client is really asking")
    deliverables: List[str] = Field(default_factory=list, description="Specific asks, e.g. 'percentage-point cushion', 'claims per $100', 'propose opening test with timestamp'")
    unit_values: List[AdValue] = Field(default_factory=list, description="Per-ad contribution values stated in the question (net_value objectives)")
    min_confirmed_outcomes: Optional[int] = Field(None, description="Minimum confirmed outcomes required before funding an option, if stated")
    required_creative_features: List[str] = Field(default_factory=list, description="Creative content the funded ad MUST show/say for approval, e.g. 'AirPods Max 2 creative'")
    forbidden_creative_features: List[str] = Field(default_factory=list, description="Creative content that disqualifies an ad, e.g. 'names the other market's parlour'")
    excluded_regions: List[str] = Field(default_factory=list, description="Markets/regions the request explicitly closes for this buy")
    restrict_to_ads: List[str] = Field(default_factory=list, description="If the question restricts the decision to specific ad IDs, list them")
    needs_creative_inspection: bool = Field(False, description="True if a creative detail (image, video timestamp, copy line) could change the decision or is asked for")
    needs_completed_comparison: bool = Field(False, description="True if a completed A/B test is relevant or referenced")
    needs_proposed_test: bool = Field(False, description="True if the client asks for (or would benefit from) a future A/B test")
    needs_new_creative_brief: bool = Field(False, description="True if the client asks for a new creative")
    test_pricing: Optional[TestPricing] = None


# --------------------------------------------------------------------------- creative inspection
class CreativeFinding(BaseModel):
    ad_id: str
    medium: Literal["image", "video", "text", "none"]
    description: str = Field(description="What a viewer actually sees/hears/reads, concrete and short")
    key_details: List[str] = Field(default_factory=list, description="Specific details with timestamps (mm:ss) for video, or exact copy lines")
    satisfies_required_features: Optional[bool] = Field(None, description="Does it satisfy every required creative feature? null if none required")
    violates_forbidden_features: Optional[bool] = None
    feature_notes: Optional[str] = None


class CreativeReport(BaseModel):
    findings: List[CreativeFinding] = Field(default_factory=list)


# --------------------------------------------------------------------------- planner narrative
class CreativeRecommendation(BaseModel):
    ad_variant_id: Optional[str]
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ArmResult(BaseModel):
    """One arm of a comparison. Typed (not a free dict) so strict JSON-schema providers accept it."""

    arm: str
    spend_usd: Optional[float] = None
    outcomes: Optional[float] = None
    cost_per_outcome_usd: Optional[float] = None
    note: Optional[str] = None


class Comparison(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: List[str]
    varied: List[str]
    held_fixed: List[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    arm_results: Optional[List[ArmResult]] = None


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


class PlanNarrative(BaseModel):
    creative_recommendations: List[CreativeRecommendation] = Field(default_factory=list)
    comparisons: List[Comparison] = Field(default_factory=list)
    evidence_refs: List[EvidenceRef] = Field(default_factory=list)
    rationale: str


# --------------------------------------------------------------------------- final plan row
class Allocation(BaseModel):
    ad_variant_id: str
    scope: Dict[str, str]
    allocation_usd: float


class CampaignPlan(BaseModel):
    case_id: str
    allocations: List[Dict[str, Any]]
    unallocated_budget_usd: float
    decision_metrics: List[Dict[str, Any]]
    creative_recommendations: List[Dict[str, Any]]
    comparisons: List[Dict[str, Any]]
    evidence_refs: List[Dict[str, Any]]
    rationale: str
