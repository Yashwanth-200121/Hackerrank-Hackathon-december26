"""Read-only, cutoff-aware access to the campaign archive.

All SQLite databases are small, so they are loaded once into indexed in-memory
structures (thread-safe for concurrent case processing). Every accessor that
returns time-stamped evidence takes the request's ``as_of`` cutoff and never
returns a record published after it. That is the main guard against using
future information.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

Row = Dict[str, Any]


def _load(db: Path, table: str) -> List[Row]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')]
    finally:
        con.close()


def latest_on_or_before(rows: Iterable[Row], as_of: str, key: str = "reported_on") -> Optional[Row]:
    eligible = [r for r in rows if r.get(key) and r[key] <= as_of]
    if not eligible:
        return None
    # Tie-break on the record id so selection is deterministic.
    return max(eligible, key=lambda r: (r[key], str(next(iter(r.values())))))


@dataclass
class DataRepository:
    dataset_dir: Path
    requests: Dict[str, Row] = field(default_factory=dict)
    sample_requests: Dict[str, Row] = field(default_factory=dict)

    def __post_init__(self) -> None:
        d = Path(self.dataset_dir)
        self.ads: Dict[str, Row] = {r["ad_id"]: r for r in _load(d / "ads.sqlite", "ads")}
        self.scopes: Dict[str, Row] = {r["scope_id"]: r for r in _load(d / "case_scopes.sqlite", "case_scopes")}
        self.deliveries: Dict[str, Row] = {r["delivery_id"]: r for r in _load(d / "delivery_report.sqlite", "delivery_report")}
        self._outcomes = _load(d / "outcome_reports.sqlite", "outcome_reports")
        self._secondary = _load(d / "secondary_reports.sqlite", "secondary_reports")
        self._limits = _load(d / "ad_limits.sqlite", "ad_limits")
        self._ab = _load(d / "ab_tests.sqlite", "ab_tests")
        self._segments = _load(d / "video_segment_metrics.sqlite", "video_segment_metrics")

        self.scopes_by_case: Dict[str, List[Row]] = defaultdict(list)
        for s in self.scopes.values():
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s)
        self.deliveries_by_scope: Dict[str, List[Row]] = defaultdict(list)
        for dl in self.deliveries.values():
            self.deliveries_by_scope[dl["scope_id"]].append(dl)
        self.outcomes_by_delivery: Dict[str, List[Row]] = defaultdict(list)
        for o in self._outcomes:
            self.outcomes_by_delivery[o["delivery_id"]].append(o)
        self.secondary_by_delivery: Dict[str, List[Row]] = defaultdict(list)
        for o in self._secondary:
            self.secondary_by_delivery[o["delivery_id"]].append(o)
        self.limits_by_scope_ad: Dict[tuple, List[Row]] = defaultdict(list)
        for l in self._limits:
            self.limits_by_scope_ad[(l["scope_id"], l["ad_id"])].append(l)
        self.ab_by_comparison: Dict[str, List[Row]] = defaultdict(list)
        self.ab_by_delivery: Dict[str, List[Row]] = defaultdict(list)
        for a in self._ab:
            self.ab_by_comparison[a["comparison_id"]].append(a)
            self.ab_by_delivery[a["delivery_id"]].append(a)
        self.segments_by_delivery: Dict[str, List[Row]] = defaultdict(list)
        for s in self._segments:
            self.segments_by_delivery[s["delivery_id"]].append(s)
        for s in self.segments_by_delivery.values():
            s.sort(key=lambda r: r["segment_start_ms"])

        self.requests = self._read_csv(d / "marketing_requests.csv")
        sample = d / "sample_marketing_requests.csv"
        self.sample_requests = self._read_csv(sample) if sample.exists() else {}
        self.briefs_dir = d / "campaign_briefs"
        self._brief_index = self._index_briefs()

    # ------------------------------------------------------------------ basics
    @staticmethod
    def _read_csv(path: Path) -> Dict[str, Row]:
        with open(path, encoding="utf-8", newline="") as f:
            return {r["case_id"]: r for r in csv.DictReader(f)}

    def _index_briefs(self) -> Dict[str, Path]:
        idx: Dict[str, Path] = {}
        for p in sorted(self.briefs_dir.glob("*.md")):
            text = p.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "Campaign ID" in line and "`" in line:
                    idx[line.split("`")[1].strip()] = p
                    break
        return idx

    def get_request(self, case_id: str) -> Row:
        if case_id in self.requests:
            return self.requests[case_id]
        return self.sample_requests[case_id]

    def get_brief(self, campaign_id: str) -> Optional[str]:
        p = self._brief_index.get(campaign_id)
        return p.read_text(encoding="utf-8") if p else None

    def brief_path(self, campaign_id: str) -> Optional[Path]:
        return self._brief_index.get(campaign_id)

    # ----------------------------------------------------------------- scopes
    def case_scopes(self, case_id: str) -> List[Row]:
        return sorted(self.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])

    def campaign_ads(self, campaign_id: str, source: Optional[str] = None) -> List[Row]:
        ads = [a for a in self.ads.values() if a["campaign_id"] == campaign_id]
        if source:
            ads = [a for a in ads if a["ad_source"] == source]
        return sorted(ads, key=lambda a: int(a["ad_id"].split("_")[1]))

    def peer_deliveries(self, campaign_id: str, as_of: str) -> List[Row]:
        peer_ids = {a["ad_id"] for a in self.campaign_ads(campaign_id, "peer")}
        return [d for d in self.deliveries.values() if d["ad_id"] in peer_ids and d["delivery_date"] <= as_of]

    # --------------------------------------------------------------- evidence
    def deliveries_for_scope(self, scope_id: str, as_of: str) -> List[Row]:
        return sorted(
            (d for d in self.deliveries_by_scope.get(scope_id, []) if d["delivery_date"] <= as_of),
            key=lambda d: (d["ad_id"], d["delivery_date"], d["delivery_id"]),
        )

    def outcome_report(self, delivery_id: str, event: str, as_of: str) -> Optional[Row]:
        return latest_on_or_before((o for o in self.outcomes_by_delivery.get(delivery_id, []) if o["event"] == event), as_of)

    def funnel_reports(self, delivery_id: str, as_of: str) -> List[Row]:
        by_event: Dict[str, List[Row]] = defaultdict(list)
        for o in self.outcomes_by_delivery.get(delivery_id, []):
            by_event[o["event"]].append(o)
        out = []
        for rows in by_event.values():
            r = latest_on_or_before(rows, as_of)
            if r:
                out.append(r)
        return sorted(out, key=lambda r: r["report_id"])

    def future_outcome_reports(self, delivery_id: str, as_of: str) -> List[Row]:
        """Reports published after the cutoff. Used only to explain *timing*
        (e.g. "arrives Jun 8"), never as decision evidence."""
        return [o for o in self.outcomes_by_delivery.get(delivery_id, []) if o["reported_on"] > as_of]

    def secondary_report(self, delivery_id: str, metric: str, as_of: str) -> Optional[Row]:
        return latest_on_or_before((o for o in self.secondary_by_delivery.get(delivery_id, []) if o["metric"] == metric), as_of)

    def ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> Optional[Row]:
        rows = [l for l in self.limits_by_scope_ad.get((scope_id, ad_id), []) if l["reported_on"] <= as_of]
        return latest_on_or_before(rows, as_of, key="effective_on")

    def ad_limits_for_scope(self, scope_id: str, as_of: str) -> List[Row]:
        ads = {ad for (s, ad) in self.limits_by_scope_ad if s == scope_id}
        out = [self.ad_limit(scope_id, ad, as_of) for ad in sorted(ads)]
        return [l for l in out if l]

    def ab_tests_for_deliveries(self, delivery_ids: Iterable[str], as_of: str) -> Dict[str, List[Row]]:
        comps: Dict[str, List[Row]] = {}
        for did in delivery_ids:
            for a in self.ab_by_delivery.get(did, []):
                if a["reported_on"] <= as_of:
                    comps[a["comparison_id"]] = [r for r in self.ab_by_comparison[a["comparison_id"]] if r["reported_on"] <= as_of]
        return comps

    def video_segments(self, delivery_id: str, as_of: str) -> List[Row]:
        return [s for s in self.segments_by_delivery.get(delivery_id, []) if s["reported_on"] <= as_of]

    def media_files(self, ad_id: str) -> List[Path]:
        """An ad's media_path may list several files (carousels), one per line."""
        ad = self.ads.get(ad_id) or {}
        out = []
        for part in (ad.get("media_path") or "").splitlines():
            p = Path(self.dataset_dir) / part.strip()
            if part.strip() and p.exists():
                out.append(p)
        return out
