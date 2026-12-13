"""Evaluator for the campaign-planning agent.

Reviews every case from evidence retrieval to the final decision, using an
implementation that is independent of the agent's analytics code. It reads
the raw SQLite files itself, so a bug in the agent cannot hide from it.

Layers
  1. Contract   - header, coverage, JSON types, required keys.
  2. Evidence   - the trace shows brief, scope and performance retrieval; every cited
                  source exists, belongs to this case/campaign and was published by as_of.
  3. Reasoning  - decision metrics recomputed from raw records; completed comparisons are
                  real tests with their recorded arms; proposed tests carry a decision rule
                  with the secondary limit; test cost arithmetic is consistent.
  4. Decision   - budget reconciles; funded scopes are eligible; scope and ad caps hold;
                  funded variants have settled outcomes and pass the secondary limit;
                  no strictly better fundable option is left with room (optimality check).
  5. LLM judge  - optional rubric score of the rationale against the question (--judge).
  6. Benchmark  - for sample cases, agreement with the worked plans.
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
EPS = 0.011


def _rows(db: Path, table: str) -> List[Dict[str, Any]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')]
    finally:
        con.close()


class Archive:
    """Independent read of the dataset for verification."""

    def __init__(self, d: Path):
        self.d = d
        self.ads = {r["ad_id"]: r for r in _rows(d / "ads.sqlite", "ads")}
        self.scopes = {r["scope_id"]: r for r in _rows(d / "case_scopes.sqlite", "case_scopes")}
        self.deliv = {r["delivery_id"]: r for r in _rows(d / "delivery_report.sqlite", "delivery_report")}
        self.out = {r["report_id"]: r for r in _rows(d / "outcome_reports.sqlite", "outcome_reports")}
        self.sec = {r["report_id"]: r for r in _rows(d / "secondary_reports.sqlite", "secondary_reports")}
        self.lim = {r["limit_id"]: r for r in _rows(d / "ad_limits.sqlite", "ad_limits")}
        self.ab = _rows(d / "ab_tests.sqlite", "ab_tests")
        self.seg = {r["segment_report_id"]: r for r in _rows(d / "video_segment_metrics.sqlite", "video_segment_metrics")}
        self.out_by_del = defaultdict(list)
        for r in self.out.values():
            self.out_by_del[r["delivery_id"]].append(r)
        self.sec_by_del = defaultdict(list)
        for r in self.sec.values():
            self.sec_by_del[r["delivery_id"]].append(r)
        self.lim_by = defaultdict(list)
        for r in self.lim.values():
            self.lim_by[(r["scope_id"], r["ad_id"])].append(r)
        self.ab_ids = defaultdict(set)
        for r in self.ab:
            self.ab_ids[r["comparison_id"]].add(r["arm_id"])
        self.ab_reported = {r["comparison_id"]: r["reported_on"] for r in self.ab}

    def latest(self, rows, as_of, key="reported_on"):
        rows = [r for r in rows if r[key] <= as_of]
        return max(rows, key=lambda r: r[key]) if rows else None

    def pair_metrics(self, scope_id: str, ad_id: str, req: Dict[str, str]) -> Dict[str, Any]:
        as_of = req["as_of"]
        spend, outc, num, den, ostat, sstat = 0.0, 0, 0, 0, "confirmed", "confirmed"
        n = 0
        for d in self.deliv.values():
            if d["scope_id"] != scope_id or d["ad_id"] != ad_id or d["delivery_date"] > as_of:
                continue
            n += 1
            o = self.latest([r for r in self.out_by_del[d["delivery_id"]] if r["event"] == req["success_event"]], as_of)
            s = self.latest([r for r in self.sec_by_del[d["delivery_id"]] if r["metric"] == req["secondary_metric"]], as_of)
            spend += d["spend_usd"]
            if not o or o["count"] is None:
                ostat = "not_confirmed"
            else:
                outc += o["count"]
            if not s or s["numerator"] is None:
                sstat = "not_confirmed"
            else:
                num += s["numerator"]; den += s["denominator"]
        rate = 100.0 * num / den if (sstat == "confirmed" and den) else None
        lim = float(req["secondary_limit_pct"])
        ok = None if rate is None else (rate <= lim + 1e-9 if req["secondary_operator"] == "<=" else rate >= lim - 1e-9)
        return {"n": n, "spend": spend, "outcomes": outc if ostat == "confirmed" else None, "rate": rate, "meets": ok,
                "ostat": ostat, "sstat": sstat}

    def ad_cap(self, scope_id: str, ad_id: str, as_of: str) -> Optional[float]:
        l = self.latest([r for r in self.lim_by[(scope_id, ad_id)] if r["reported_on"] <= as_of], as_of, "effective_on")
        return None if l is None else l["max_spend_usd"]

    def published_on(self, sid: str) -> Optional[str]:
        for table, key in ((self.out, "reported_on"), (self.sec, "reported_on"), (self.seg, "reported_on")):
            if sid in table:
                return table[sid][key]
        if sid in self.lim:
            return self.lim[sid]["reported_on"]
        if sid in self.ab_reported:
            return self.ab_reported[sid]
        if sid in self.deliv:
            return self.deliv[sid]["delivery_date"]
        return None


@dataclass
class CaseResult:
    case_id: str
    checks: Dict[str, str] = field(default_factory=dict)  # name -> PASS/WARN/FAIL
    notes: List[str] = field(default_factory=list)
    steps: List[str] = field(default_factory=list)
    judge: Optional[Dict[str, Any]] = None
    benchmark: Optional[Dict[str, Any]] = None

    def mark(self, name: str, status: str, note: Optional[str] = None) -> None:
        prev = self.checks.get(name, "PASS")
        order = {"PASS": 0, "WARN": 1, "FAIL": 2}
        self.checks[name] = status if order[status] >= order[prev] else prev
        if note:
            self.notes.append(f"[{name}:{status}] {note}")

    @property
    def verdict(self) -> str:
        v = set(self.checks.values())
        return "FAIL" if "FAIL" in v else ("WARN" if "WARN" in v else "PASS")


def _arr(cell: str) -> Tuple[Optional[list], Optional[str]]:
    try:
        v = json.loads(cell)
    except Exception as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        return None, "not an array of objects"
    return v, None


def evaluate_case(row: Dict[str, str], req: Dict[str, str], A: Archive, trace: Optional[Dict[str, Any]]) -> CaseResult:
    cid = row["case_id"]
    R = CaseResult(cid)
    budget, as_of = float(req["budget_usd"]), req["as_of"]
    parsed: Dict[str, list] = {}
    # ---------------- 1. contract
    for col in HEADER[1:]:
        if col.endswith("_json"):
            v, err = _arr(row[col])
            if err:
                R.mark("contract", "FAIL", f"{col}: {err}")
                parsed[col] = []
            else:
                parsed[col] = v
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except ValueError:
        R.mark("contract", "FAIL", "unallocated_budget_usd is not numeric")
        unalloc = float("nan")
    if not row["rationale"].strip():
        R.mark("contract", "FAIL", "empty rationale")
    for a in parsed.get("allocations_json", []):
        if not {"ad_variant_id", "scope", "allocation_usd"} <= set(a) or "scope_id" not in (a.get("scope") or {}):
            R.mark("contract", "FAIL", f"allocation missing keys: {a}")
    for m in parsed.get("decision_metrics_json", []):
        if not {"ad_variant_id", "scope", "primary", "secondary"} <= set(m):
            R.mark("contract", "FAIL", "decision metric missing keys")
            break
    R.mark("contract", "PASS")

    # ---------------- 2. evidence retrieval (trace audit)
    case_scopes = {s for s, v in A.scopes.items() if v["case_id"] == cid}
    camp_ads = {a for a, v in A.ads.items() if v["campaign_id"] == req["campaign_id"]}
    if trace:
        tools = [e.get("tool") for e in trace.get("trace", []) if e.get("type") == "tool_call"]
        for need in ("get_campaign_brief", "list_case_scopes", "query_performance"):
            if need not in tools:
                R.mark("evidence", "FAIL", f"trace lacks {need}")
        R.steps.append("retrieved: " + ", ".join(sorted(set(tools))))
        calls = trace.get("llm_calls", [])
        if calls:
            R.steps.append("model calls: " + ", ".join(f"{c['node']}{'(cache)' if c['cached'] else ''}{'' if c['ok'] else '(failed)'}" for c in calls))
    else:
        R.mark("evidence", "WARN", "no trace found for case")
    for ref in parsed.get("evidence_refs_json", []):
        sid = ref.get("source_id", "")
        if sid in (cid, req["campaign_id"]):
            continue
        if sid.startswith("scope_"):
            if sid not in A.scopes:
                R.mark("evidence", "FAIL", f"unknown scope {sid}")
            elif A.scopes[sid]["case_id"] not in (cid, None):
                R.mark("evidence", "FAIL", f"{sid} belongs to another case")
            continue
        if sid.startswith("ad_"):
            if sid not in A.ads:
                R.mark("evidence", "FAIL", f"unknown ad {sid}")
            continue
        pub = A.published_on(sid)
        if pub is None:
            R.mark("evidence", "FAIL", f"unknown source id {sid}")
        elif pub > as_of:
            R.mark("evidence", "FAIL", f"{sid} was published {pub}, after the {as_of} cutoff")
        did = None
        if sid in A.out:
            did = A.out[sid]["delivery_id"]
        elif sid in A.sec:
            did = A.sec[sid]["delivery_id"]
        elif sid in A.deliv:
            did = sid
        if did and A.deliv[did]["ad_id"] not in camp_ads and A.deliv[did]["scope_id"] not in case_scopes:
            R.mark("evidence", "WARN", f"{sid} is outside this case's campaign and scopes")
    R.mark("evidence", "PASS")

    # ---------------- 4. decision
    allocs = parsed.get("allocations_json", [])
    total = sum(float(a.get("allocation_usd", 0)) for a in allocs)
    if abs(total + unalloc - budget) > EPS:
        R.mark("decision", "FAIL", f"allocations ${total:.2f} + unallocated ${unalloc:.2f} != budget ${budget:.2f}")
    if unalloc < -EPS:
        R.mark("decision", "FAIL", "negative unallocated budget")
    by_scope = defaultdict(float)
    funded = set()
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
        funded.add((ad, sid))
        by_scope[sid] += amt
        sc = A.scopes.get(sid)
        if not sc or sc["case_id"] != cid:
            R.mark("decision", "FAIL", f"{sid} is not a scope of {cid}")
            continue
        if not sc["eligible"]:
            R.mark("decision", "FAIL", f"{sid} is not eligible")
        if ad not in camp_ads or A.ads[ad]["ad_source"] != "campaign":
            R.mark("decision", "FAIL", f"{ad} is not a client ad of {req['campaign_id']}")
        cap = A.ad_cap(sid, ad, as_of)
        if cap is not None and amt > cap + EPS:
            R.mark("decision", "FAIL", f"{ad}@{sid} ${amt} exceeds ad limit ${cap}")
        m = A.pair_metrics(sid, ad, req)
        if m["n"] == 0:
            R.mark("decision", "FAIL", f"{ad}@{sid} has no delivery evidence by cutoff")
        elif m["ostat"] != "confirmed" or not m["outcomes"]:
            R.mark("decision", "FAIL", f"{ad}@{sid} outcomes not settled at cutoff")
        elif m["meets"] is not True:
            R.mark("decision", "FAIL", f"{ad}@{sid} secondary {'pending' if m['meets'] is None else 'fails limit'}")
    for sid, amt in by_scope.items():
        cap = (A.scopes.get(sid) or {}).get("max_spend_usd")
        if cap is not None and amt > cap + EPS:
            R.mark("decision", "FAIL", f"{sid} allocations ${amt} exceed scope cap ${cap}")
    # optimality: a fully-qualifying, strictly cheaper option with unused room while money is unallocated
    if unalloc > 1:
        for sid in case_scopes:
            sc = A.scopes[sid]
            if not sc["eligible"] or not sc["max_spend_usd"] or sc["max_spend_usd"] - by_scope[sid] <= 1:
                continue
            for ad in camp_ads:
                if A.ads[ad]["ad_source"] != "campaign" or (ad, sid) in funded:
                    continue
                cap = A.ad_cap(sid, ad, as_of)
                if cap is not None and cap <= 0:
                    continue
                m = A.pair_metrics(sid, ad, req)
                if m["n"] and m["meets"] and m["outcomes"]:
                    R.mark("decision", "WARN", f"{ad}@{sid} qualifies and {sid} has room, but budget left unallocated (check the request's own constraints)")
    R.mark("decision", "PASS")
    R.steps.append(f"decision: {len(allocs)} allocation(s), ${total:g} allocated, ${unalloc:g} unallocated of ${budget:g}")

    # ---------------- 3. reasoning
    for m in parsed.get("decision_metrics_json", []):
        try:
            sid, ad = m["scope"]["scope_id"], m["ad_variant_id"]
        except Exception:
            continue
        ref = A.pair_metrics(sid, ad, req)
        sec = m.get("secondary", {})
        if ref["rate"] is not None and sec.get("value") is not None and abs(ref["rate"] - float(sec["value"])) > 0.02:
            R.mark("reasoning", "FAIL", f"{ad}@{sid} secondary {sec['value']} != recomputed {ref['rate']:.2f}")
        if ref["rate"] is None and sec.get("status") == "confirmed":
            R.mark("reasoning", "FAIL", f"{ad}@{sid} secondary marked confirmed but not settled at cutoff")
        prim = m.get("primary", {})
        if req["objective"] == "cost_per_outcome" and ref["outcomes"] and prim.get("value") is not None:
            if abs(ref["spend"] / ref["outcomes"] - float(prim["value"])) > 0.02:
                R.mark("reasoning", "FAIL", f"{ad}@{sid} cost per outcome {prim['value']} != recomputed {ref['spend']/ref['outcomes']:.2f}")
        if sec.get("meets_limit") is not None and ref["meets"] is not None and sec["meets_limit"] != ref["meets"]:
            R.mark("reasoning", "FAIL", f"{ad}@{sid} meets_limit inconsistent")
    q = req["question"].lower()
    comps = parsed.get("comparisons_json", [])
    for c in comps:
        if c.get("status") == "analyzed":
            cid2 = c.get("comparison_id")
            if cid2 not in A.ab_ids:
                R.mark("reasoning", "FAIL", f"analyzed comparison {cid2} does not exist")
            else:
                if A.ab_reported[cid2] > as_of:
                    R.mark("reasoning", "FAIL", f"{cid2} reported after cutoff")
                if not set(c.get("arms", [])) <= A.ab_ids[cid2]:
                    R.mark("reasoning", "WARN", f"{cid2} arms {c.get('arms')} are not the recorded arm IDs")
            if not c.get("finding"):
                R.mark("reasoning", "WARN", "analyzed comparison has no finding")
        elif c.get("status") == "proposed":
            rule = c.get("decision_rule") or ""
            if not rule or not re.search(r"\d", rule):
                R.mark("reasoning", "WARN", "proposed test lacks a decision rule with the secondary limit")
            if not c.get("varied") or not c.get("held_fixed"):
                R.mark("reasoning", "WARN", "proposed test must state what varies and what is held fixed")
            if "estimated_cost_usd" in c and "available_for_test_usd" in c and "fits_budget" in c:
                expect = float(c["estimated_cost_usd"]) <= float(c["available_for_test_usd"]) + EPS
                if expect != bool(c["fits_budget"]):
                    R.mark("reasoning", "FAIL", "fits_budget inconsistent with cost and available budget")
                if abs(float(c["available_for_test_usd"]) - unalloc) > EPS:
                    R.mark("reasoning", "WARN", "available_for_test_usd should equal budget left after rollout")
        else:
            R.mark("reasoning", "FAIL", f"comparison status {c.get('status')!r} invalid")
    asks_test = re.search(r"\b(propose|draft|sketch|specify|recommend|design)\b[^.]*\b(test|experiment|comparison|follow-up)\b", q) or "follow-up a/b test" in q
    if asks_test and not any(c.get("status") == "proposed" for c in comps):
        R.mark("reasoning", "WARN", "question asks for a test but no proposed comparison was returned")
    if "timestamp" in q and not any(r.get("reference") for r in parsed.get("creative_recommendations_json", [])):
        R.mark("reasoning", "WARN", "question asks for a timestamp/detail but no creative reference was given")
    for a in allocs:
        if not any(r.get("source_id") == a["scope"]["scope_id"] for r in parsed.get("evidence_refs_json", [])):
            R.mark("reasoning", "WARN", f"funded scope {a['scope']['scope_id']} is not cited")
    R.mark("reasoning", "PASS")
    return R


# ------------------------------------------------------------------------------- benchmark vs worked samples
def benchmark(row: Dict[str, str], ref: Dict[str, str]) -> Dict[str, Any]:
    got = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(row["allocations_json"])}
    exp = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(ref["allocations_json"])}
    inter = set(got) & set(exp)
    p = len(inter) / len(got) if got else (1.0 if not exp else 0.0)
    r = len(inter) / len(exp) if exp else (1.0 if not got else 0.0)
    exact = got == exp and abs(float(row["unallocated_budget_usd"]) - float(ref["unallocated_budget_usd"])) < EPS
    cs = lambda cell: sorted(c.get("status") for c in json.loads(cell))
    ref_ids = {e["source_id"] for e in json.loads(ref["evidence_refs_json"])}
    got_ids = {e["source_id"] for e in json.loads(row["evidence_refs_json"])}
    return {
        "allocation_exact": exact,
        "pair_f1": round(2 * p * r / (p + r), 3) if (p + r) else 0.0,
        "comparison_types_match": cs(row["comparisons_json"]) == cs(ref["comparisons_json"]),
        "evidence_recall": round(len(ref_ids & got_ids) / len(ref_ids), 3) if ref_ids else 1.0,
    }
