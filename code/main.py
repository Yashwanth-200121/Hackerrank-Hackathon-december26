"""Entry point: generate output.csv for the scored marketing requests.

    python code/main.py                      # all 500 scored requests -> ./output.csv
    python code/main.py --provider offline   # deterministic fallbacks only (no API key)
    python code/main.py --samples            # the 37 sample requests -> code/evaluation/sample_output_pred.csv
    python code/main.py --cases case_36 case_37
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_agent.config import get_settings  # noqa: E402
from campaign_agent.runner import run_batch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Campaign budget planning agent")
    ap.add_argument("--provider", choices=["anthropic", "openai", "google", "offline"])
    ap.add_argument("--samples", action="store_true", help="run the sample requests instead of the scored ones")
    ap.add_argument("--cases", nargs="*", help="only these case IDs")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = get_settings()
    if args.provider:
        s.llm_provider = args.provider
    if args.workers:
        s.max_workers = args.workers

    if args.samples:
        out = run_batch(s, "sample_marketing_requests.csv", args.cases,
                        output=args.output or s.evaluation_dir / "sample_output_pred.csv",
                        traces_dir=s.traces_dir / "samples",
                        usage_report=s.evaluation_dir / "usage_report_samples.md")
    else:
        out = run_batch(s, "marketing_requests.csv", args.cases, output=args.output or s.output_csv,
                        traces_dir=s.traces_dir / "scored",
                        usage_report=None if args.cases else s.evaluation_dir / "usage_report.md")
    logging.info("wrote %s", out)


if __name__ == "__main__":
    main()
