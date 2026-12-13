"""Batch runner: executes the agent over a request file, writes output.csv, per-case traces
and the token/cost usage report."""
from __future__ import annotations

import csv
import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from .config import Settings
from .data.repository import DataRepository
from .graph import CampaignAgent
from .llm.client import LLMClient, price_for
from .schemas import CampaignPlan

log = logging.getLogger("campaign_agent")

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def _num(x: float):
    return int(x) if float(x).is_integer() else round(x, 2)


def plan_to_row(p: CampaignPlan) -> Dict[str, str]:
    return {
        "case_id": p.case_id,
        "allocations_json": _j(p.allocations),
        "unallocated_budget_usd": str(_num(p.unallocated_budget_usd)),
        "decision_metrics_json": _j(p.decision_metrics),
        "creative_recommendations_json": _j(p.creative_recommendations),
        "comparisons_json": _j(p.comparisons),
        "evidence_refs_json": _j(p.evidence_refs),
        "rationale": p.rationale,
    }


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)


def run_batch(settings: Settings, request_file: str = "marketing_requests.csv", case_ids: Optional[List[str]] = None,
              output: Optional[Path] = None, traces_dir: Optional[Path] = None, usage_report: Optional[Path] = None) -> Path:
    repo = DataRepository(settings.dataset_dir)
    llm = LLMClient(settings)
    agent = CampaignAgent(repo, llm, video_frames=settings.video_frames)

    reqs = repo.requests if request_file == "marketing_requests.csv" else repo.sample_requests
    ids = case_ids or list(reqs.keys())
    traces_dir = traces_dir or settings.traces_dir
    traces_dir.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Dict[str, str]] = {}
    failures: Dict[str, str] = {}
    t0 = time.time()

    def work(cid: str):
        st = agent.run(cid)
        calls = [r.__dict__ for r in llm.ledger.for_case(cid)]
        (traces_dir / f"{cid}.json").write_text(json.dumps({
            "case_id": cid, "request": st["request"], "trace": st["trace"], "llm_calls": calls,
            "plan": st["plan"].model_dump(),
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return cid, plan_to_row(st["plan"])

    with ThreadPoolExecutor(max_workers=max(1, settings.max_workers)) as ex:
        futs = {ex.submit(work, cid): cid for cid in ids}
        for i, f in enumerate(as_completed(futs), 1):
            cid = futs[f]
            try:
                _, row = f.result()
                rows[cid] = row
            except Exception as e:  # never silently drop a case: surface and fail the run
                failures[cid] = f"{type(e).__name__}: {e}"
                log.exception("case %s failed", cid)
            if i % 25 == 0 or i == len(ids):
                log.info("%d/%d cases done (%.0fs)", i, len(ids), time.time() - t0)
    if failures:
        raise RuntimeError(f"{len(failures)} cases failed: {list(failures.items())[:5]}")

    out = output or settings.output_csv
    write_csv(out, [rows[c] for c in ids])
    if usage_report:
        write_usage_report(usage_report, llm, settings, len(ids), time.time() - t0, request_file)
    return out


def write_usage_report(path: Path, llm: LLMClient, settings: Settings, n_requests: int, wall_s: float, request_file: str) -> None:
    recs = llm.ledger.records
    by_model: Dict[tuple, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_node: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in recs:
        m = by_model[(r.provider, r.model)]
        m["calls"] += 1
        m["cached"] += r.cached
        m["failed"] += (not r.ok)
        m["in"] += r.input_tokens
        m["out"] += r.output_tokens
        n = by_node[r.node]
        n["calls"] += 1
        n["in"] += r.input_tokens
        n["out"] += r.output_tokens
    lines = [
        "# Token Usage and Cost Report", "",
        f"Run: `{request_file}`, {n_requests} requests, provider `{settings.llm_provider}`, wall time {wall_s:.0f}s.",
        "Token counts come from each provider response's `usage_metadata`. Cached calls replay the token counts of the original call, so totals describe the full cost of producing this output.",
        "Costs are estimates from public list prices (USD per 1M tokens) or PRICE_*_PER_MTOK overrides.", "",
        "## Per model", "",
        "| Provider | Model | Calls | Cache hits | Failed | Input tokens | Output tokens | Total tokens | $/1M in | $/1M out | Est. cost (USD) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tot = defaultdict(float)
    for (prov, model), m in sorted(by_model.items()):
        pin, pout = price_for(model, settings)
        cost = m["in"] / 1e6 * pin + m["out"] / 1e6 * pout
        tot["calls"] += m["calls"]; tot["in"] += m["in"]; tot["out"] += m["out"]; tot["cost"] += cost
        lines.append(f"| {prov} | {model} | {int(m['calls'])} | {int(m['cached'])} | {int(m['failed'])} | {int(m['in']):,} | {int(m['out']):,} | {int(m['in']+m['out']):,} | {pin} | {pout} | {cost:.4f} |")
    if not by_model:
        lines.append("| offline | deterministic fallback | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0000 |")
    total_tokens = tot["in"] + tot["out"]
    n = max(n_requests, 1)
    lines += [
        "", "## Overall", "",
        f"- Model calls: {int(tot['calls'])}",
        f"- Input tokens: {int(tot['in']):,}",
        f"- Output tokens: {int(tot['out']):,}",
        f"- Total tokens: {int(total_tokens):,}",
        f"- Average tokens per request: {total_tokens / n:,.0f}",
        f"- Estimated total cost: ${tot['cost']:.4f}",
        f"- Estimated cost per request: ${tot['cost'] / n:.5f}",
        "", "## Per agent node", "",
        "| Node | Calls | Input tokens | Output tokens |", "|---|---:|---:|---:|",
    ]
    for node, m in sorted(by_node.items()):
        lines.append(f"| {node} | {int(m['calls'])} | {int(m['in']):,} | {int(m['out']):,} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
