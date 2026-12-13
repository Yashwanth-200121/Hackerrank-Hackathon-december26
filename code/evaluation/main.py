"""Run the evaluator over the agent's output and write evaluation/evaluation.md.

    python code/evaluation/main.py                       # scored run: ./output.csv + code/traces/scored
    python code/evaluation/main.py --samples             # sample run vs dataset/sample_output.csv
    python code/evaluation/main.py --judge               # add the LLM rubric judge (needs a provider key)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from evaluator import HEADER, Archive, benchmark, evaluate_case  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402


class JudgeScore(BaseModel):
    answers_question: int = Field(ge=1, le=5, description="Does the plan answer every specific ask in the question?")
    evidence_supports_claims: int = Field(ge=1, le=5, description="Do the cited numbers and comparisons support the claims?")
    respects_limits: int = Field(ge=1, le=5, description="Does the rationale respect the objective, budget and secondary limit?")
    comment: str = Field(description="One or two sentences naming the main weakness, if any")


JUDGE_PROMPT = (
    "You are a strict marketing-analytics reviewer. Score the agent's plan for ONE client request on a 1–5 scale for each "
    "criterion. A deterministic checker has already verified the arithmetic, caps and cutoffs, so focus on whether the "
    "written reasoning answers the question, whether completed-test findings credit only what the test isolated, whether "
    "any proposed test states what changes, what is held fixed and a decision rule tied to the primary metric and the "
    "secondary limit, and whether the rationale is specific."
)


def read_csv(p: Path) -> Dict[str, Dict[str, str]]:
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != HEADER:
            raise SystemExit(f"header mismatch in {p}: {rd.fieldnames}")
        return {r["case_id"]: r for r in rd}


def main() -> None:
    from campaign_agent.config import get_settings
    from campaign_agent.llm.client import LLMClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--judge", action="store_true", help="add LLM rubric scores (uses LLM_PROVIDER)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    s = get_settings()
    A = Archive(s.dataset_dir)
    req_file = s.dataset_dir / ("sample_marketing_requests.csv" if args.samples else "marketing_requests.csv")
    with open(req_file, encoding="utf-8", newline="") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}
    pred_path = args.predictions or (s.evaluation_dir / "sample_output_pred.csv" if args.samples else s.output_csv)
    preds = read_csv(pred_path)
    trace_dir = s.traces_dir / ("samples" if args.samples else "scored")
    refs = read_csv(s.dataset_dir / "sample_output.csv") if args.samples else {}

    missing = [c for c in reqs if c not in preds]
    extra = [c for c in preds if c not in reqs]
    results = []
    for cid in reqs:
        if cid not in preds:
            continue
        tp = trace_dir / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        r = evaluate_case(preds[cid], reqs[cid], A, trace)
        if cid in refs:
            r.benchmark = benchmark(preds[cid], refs[cid])
        results.append(r)

    llm: Optional[Any] = None
    if args.judge:
        llm = LLMClient(s)
        if llm.enabled:
            def judge(r):
                row, req = preds[r.case_id], reqs[r.case_id]
                content = json.dumps({"question": req["question"], "request": {k: req[k] for k in req if k != "question"},
                                      "plan": {k: row[k] for k in HEADER[1:]}}, ensure_ascii=False)
                res = llm.structured(role="reasoning", schema=JudgeScore, system=JUDGE_PROMPT, content=content,
                                     case_id=r.case_id, node="llm_judge")
                if res:
                    r.judge = res.model_dump()
                    if min(res.answers_question, res.evidence_supports_claims, res.respects_limits) <= 2:
                        r.mark("judge", "WARN", res.comment)
            with ThreadPoolExecutor(max_workers=s.max_workers) as ex:
                list(ex.map(judge, results))

    out = args.out or (s.evaluation_dir / ("evaluation_samples.md" if args.samples else "evaluation.md"))
    write_report(out, results, reqs, missing, extra, pred_path, args.samples)
    if llm is not None and llm.enabled:
        from campaign_agent.runner import write_usage_report
        write_usage_report(out.with_name(out.stem + "_judge_usage.md"), llm, s, len(results), 0, "evaluation judge")
    c = Counter(r.verdict for r in results)
    print(f"{out}: {dict(c)}; missing={len(missing)} extra={len(extra)}")


def write_report(out: Path, results, reqs, missing, extra, pred_path: Path, samples: bool) -> None:
    c = Counter(r.verdict for r in results)
    checks = Counter((k, v) for r in results for k, v in r.checks.items())
    L: List[str] = [
        "# Evaluation Report" + (" (sample requests)" if samples else ""), "",
        f"Predictions: `{pred_path.name}`. Requests: {len(reqs)}. Evaluated: {len(results)}. Missing: {len(missing)}. Extra: {len(extra)}.", "",
        "## How the agent is reviewed", "",
        "Each case is reviewed by an implementation that is independent of the agent and reads the raw SQLite files:",
        "- **Contract**: exact header, one row per case, every `_json` cell is an array of objects with the required keys.",
        "- **Evidence**: the agent trace shows brief, scope, performance (and, where used, A/B, video segment and creative) retrieval. Every cited source exists, belongs to the case/campaign and was published on or before `as_of`.",
        "- **Reasoning**: decision metrics (cost per outcome, secondary rate, `meets_limit`, status) are recomputed from raw records. Analyzed comparisons are real completed tests reported by the cutoff, with their recorded arms. Proposed tests state what varies and what is held fixed, plus a decision rule. Test-cost arithmetic (`fits_budget`, `available_for_test_usd`) is consistent. Asked-for timestamps and tests are present.",
        "- **Decision**: allocations + unallocated = budget. Funded scopes are eligible and belong to the case. Scope and ad caps hold. Funded ads are client creatives with settled outcomes that pass the secondary limit. An optimality probe flags qualifying options left unused while money sits unallocated.",
        "- **LLM judge** (optional `--judge`): rubric scores for answering the question, evidence support and respect for limits.",
        "", "Verdicts: **PASS** = all checks pass; **WARN** = valid plan with a review note; **FAIL** = contract, evidence, reasoning or decision violation.",
        "", "## Summary", "",
        f"- PASS: {c.get('PASS', 0)}  WARN: {c.get('WARN', 0)}  FAIL: {c.get('FAIL', 0)}",
    ]
    for name in ("contract", "evidence", "reasoning", "decision", "judge"):
        vals = {v: checks[(name, v)] for v in ("PASS", "WARN", "FAIL") if checks[(name, v)]}
        if vals:
            L.append(f"- {name}: " + ", ".join(f"{k} {n}" for k, n in vals.items()))
    bm = [r.benchmark for r in results if r.benchmark]
    if bm:
        n = len(bm)
        L += [f"- Benchmark vs worked samples ({n} cases): allocation exact match {sum(b['allocation_exact'] for b in bm)}/{n}; "
              f"mean funded-pair F1 {sum(b['pair_f1'] for b in bm)/n:.3f}; comparison types match {sum(b['comparison_types_match'] for b in bm)}/{n}; "
              f"mean evidence recall {sum(b['evidence_recall'] for b in bm)/n:.3f}"]
    js = [r.judge for r in results if r.judge]
    if js:
        L.append(f"- LLM judge means ({len(js)} cases): answers_question {sum(j['answers_question'] for j in js)/len(js):.2f}, "
                 f"evidence {sum(j['evidence_supports_claims'] for j in js)/len(js):.2f}, limits {sum(j['respects_limits'] for j in js)/len(js):.2f}")
    if missing:
        L.append(f"- Missing case IDs: {', '.join(missing[:20])}")
    L += ["", "## Verdict per case", "", "| case_id | verdict | reason | relevant steps |", "|---|---|---|---|"]
    for r in results:
        reason = "; ".join(r.notes[:4]) if r.notes else "All checks passed: evidence by cutoff, recomputed metrics match, budget and limits respected."
        if r.judge:
            reason += f" Judge {r.judge['answers_question']}/{r.judge['evidence_supports_claims']}/{r.judge['respects_limits']}: {r.judge['comment']}"
        if r.benchmark:
            reason += f" Benchmark: exact={r.benchmark['allocation_exact']}, F1={r.benchmark['pair_f1']}."
        steps = " → ".join(r.steps)
        L.append(f"| {r.case_id} | {r.verdict} | {reason.replace('|', '/')} | {steps.replace('|', '/')} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
