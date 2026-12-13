"""Build the three upload artifacts at the repository root.

    python code/scripts/package_submission.py            # code.zip (+ checks output.csv)
    python code/scripts/package_submission.py --transcript   # also agent-trace.zip + chat_transcript.zip

code.zip is staged in submission-stage/ with the solution, prompts, dependency manifest,
README, evaluation reports and the scored agent traces. Secrets (.env), caches, virtualenvs,
the dataset and generated submissions are excluded.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
EXCLUDE_DIRS = {".venv", "__pycache__", ".cache", ".pytest_cache", "node_modules", ".git"}
EXCLUDE_FILES = {".env"}
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def check_output_csv() -> None:
    raw = (ROOT / "output.csv").read_bytes()
    assert b"\r\n" not in raw, "output.csv must use LF line endings"
    with open(ROOT / "output.csv", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == HEADER, rd.fieldnames
        rows = list(rd)
    with open(ROOT / "dataset" / "marketing_requests.csv", encoding="utf-8", newline="") as f:
        ids = [r["case_id"] for r in csv.DictReader(f)]
    assert [r["case_id"] for r in rows] == ids or sorted(r["case_id"] for r in rows) == sorted(ids), "case_id coverage mismatch"
    for r in rows:
        for col in HEADER:
            if col.endswith("_json"):
                v = json.loads(r[col])
                assert isinstance(v, list) and all(isinstance(x, dict) for x in v), (r["case_id"], col)
    print(f"output.csv OK: {len(rows)} rows, header exact, JSON arrays valid, LF endings")


def build_code_zip() -> None:
    stage = ROOT / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    for p in CODE.rglob("*"):
        rel = p.relative_to(CODE)
        if any(part in EXCLUDE_DIRS for part in rel.parts) or p.name in EXCLUDE_FILES or p.is_dir():
            continue
        if rel.parts[0] == "traces" and (len(rel.parts) < 2 or rel.parts[1] != "scored"):
            continue  # ship only the scored-run traces
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    for must in ("README.md", "main.py", "requirements.txt", "evaluation/evaluation.md", "evaluation/usage_report.md"):
        assert (stage / must).exists(), f"missing {must} in code.zip staging"
    out = ROOT / "code.zip"
    if out.exists():
        out.replace(ROOT / "code.previous.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(stage).as_posix())
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        names = z.namelist()
    assert not any(n.endswith(".env") for n in names)
    print(f"code.zip OK: {len(names)} files")


def build_transcript_zip() -> None:
    trace_dir = ROOT / "agent-trace"
    assert (ROOT / "log.txt").exists(), "log.txt missing"
    assert trace_dir.exists() and any(trace_dir.rglob("*.jsonl")), "stage agent-trace/<tool>/ session files first (see agent_trace_instructions.md)"
    with zipfile.ZipFile(ROOT / "agent-trace.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(trace_dir.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ROOT / "chat_transcript.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "log.txt", "log.txt")
        z.write(ROOT / "agent-trace.zip", "agent-trace.zip")
    print("chat_transcript.zip OK: log.txt + agent-trace.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", action="store_true")
    a = ap.parse_args()
    check_output_csv()
    build_code_zip()
    if a.transcript:
        build_transcript_zip()
    sys.exit(0)
