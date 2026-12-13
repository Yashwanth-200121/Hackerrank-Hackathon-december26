# Campaign Budget Planning Agent — HackerRank Orchestrate (December 2026)

An agent that decides, for each client request, **which ads to fund, where, and how much**. It respects the client's primary metric, secondary-metric limit, budget, scope caps, ad limits and the `as_of` evidence cutoff. It also analyzes completed A/B tests, inspects creatives (images and video frames) and proposes costed follow-up tests.

## Architecture

```
               ┌──────────────── LangGraph StateGraph (one run per case) ────────────────┐
 request ─►  load_case ─► analyze_request ─► retrieve_evidence ─►(inspect_creatives)─► allocate
               tools        LLM: directives     tools: metrics,        VLM: images,      deterministic
               brief,       (per-ad values,     A/B arms, video        video frames      greedy optimizer
               scopes,      min outcomes,       segments, peers        w/ timestamps     under caps/limits
               ad limits    creative reqs,                                                    │
                            test pricing)                                                     ▼
                                     finalize ◄─ verify ◄──(repair ×1)── write_plan ◄── plan_test
                                     CSV row     guardrails               LLM planner    test cost/timing
```

| Layer | Owns | Why |
|---|---|---|
| `data/repository.py` | Read-only, **cutoff-aware** access to all SQLite tables, briefs and media | No accessor returns a record published after `as_of` |
| `analytics/metrics.py` | Primary/secondary reconstruction per ad × scope, settled/pending/unavailable status, eligibility gates | Exact, auditable numbers |
| `analytics/allocator.py` | Budget split under the budget, shared scope caps, per-ad caps and directive gates | Greedy by efficiency is optimal for constant marginal cost with box caps |
| `analytics/test_planner.py` | Test cost (arms × media + fees), budget fit, sample feasibility, result date vs deadline | The LLM extracts the numbers; the code does the arithmetic |
| `agents/request_analyst.py` (LLM) | Turns the free-text question into `RequestDirectives`: per-ad contribution values, minimum outcomes, required or forbidden creative content, closed regions, deliverables, test pricing | The questions add constraints the CSV fields do not carry |
| `agents/creative_inspector.py` (VLM) | Describes the images, carousels and video frames viewers saw (mm:ss labels) and checks required/forbidden creative features against the request text and the placement rule in force at the cutoff (signed handoff, inventory spec) | Creative approval gates and timestamped edit ideas |
| `agents/planner.py` (LLM) | Comparisons (analyzed + proposed), creative recommendations, citations, rationale | Answers each specific ask with pack numbers |
| `agents/verifier.py` | Unknown IDs, out-of-cutoff tests, wrong arm IDs, missing decision rules, missing requested test. One LLM repair round, then mechanical sanitizing | Guardrail between the LLM and the CSV |
| `tools.py` | LangChain `@tool`s: `get_campaign_brief`, `list_case_scopes`, `list_campaign_ads`, `query_performance`, `get_ad_limits`, `get_ab_test`, `get_video_segments`, `get_peer_benchmarks`, plus `inspect_creative` | Every call is written to the case trace |
| `llm/client.py` | Provider-agnostic structured output (Anthropic / OpenAI / Gemini / offline), retries, on-disk cache, token ledger | Swap models without code changes |

**Design principle:** the LLM never computes a number. Allocations, metrics and cap/limit checks are deterministic and verified. The models handle what code cannot: reading the request (constraints are validated against the text), judging whether a creative meets a stated requirement (a yes/no gate with the deciding evidence recorded in the trace), and explaining the decision. This is also what makes the plan reproducible and auditable.

### How comparisons are used
* **Completed A/B tests** (`ab_tests.sqlite`) available by `as_of` are analyzed per arm: deliveries pooled per arm, spend, qualifying outcomes, cost per outcome, secondary rate vs limit, and pending status. The planner reports both arms and credits a specific element only when `changed_element`/`held_fixed` show the test isolated it.
* **Proposed tests** name the single change, what is held fixed and a decision rule tied to the primary metric and the secondary limit. When the request (or a signed ad-limit note) gives prices, `estimated_cost_usd`, `available_for_test_usd` (= budget left after the rollout), `fits_budget`, any shortfall, sample feasibility and `fits_deadline` are computed deterministically. The test never changes today's allocation.
* **Video segments** give retention and CTA clicks per 100 playbacks by window. They suggest *what to test* (e.g. open with the strongest window), while funding follows qualifying outcomes.

### Decision rules (validated: 37/37 worked samples reproduced exactly)
1. Only eligible scopes of the case with a spend cap > 0, and only client (not peer) ads.
2. For each delivery, use the latest outcome and secondary reports **published on or before `as_of`**. A report that settles later is *pending*. Pooled per ad × scope.
3. Fund only when outcomes are settled and the secondary metric is settled and meets the operator/limit (`<=` or `>=`, inclusive).
4. Rank by efficiency: cost per outcome; outcomes per dollar for `max_confirmed_outcomes`; net value per dollar `((value − incentive) × outcomes − spend) / spend` for `net_value`.
5. Fill greedily: `min(scope room, latest ad limit, budget left)`. Leftover money stays in `unallocated_budget_usd`, and the rationale says what would change it.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r code\requirements.txt
copy code\.env.example code\.env   # then set LLM_PROVIDER and that provider's API key
```

## Reproduce `output.csv`

```powershell
.\.venv\Scripts\python code\main.py
```
Writes `output.csv` at the repository root, per-case traces to `code/traces/scored/` and `code/evaluation/usage_report.md`.

Other modes: `--provider offline` (no key, deterministic fallbacks), `--samples` (37 sample requests), `--cases case_36 case_37`, `--workers 8`.

## Run the evaluator

```powershell
.\.venv\Scripts\python code\evaluation\main.py              # scored run -> code/evaluation/evaluation.md
.\.venv\Scripts\python code\evaluation\main.py --samples    # sample run + benchmark vs worked plans
.\.venv\Scripts\python code\evaluation\main.py --judge      # add the LLM rubric judge
.\.venv\Scripts\python -m pytest code\tests -q
```

The evaluator (`evaluation/evaluator.py`) is **independent of the agent's code**: it re-reads the raw SQLite files and checks every case at five levels:
* **Contract**: exact header, coverage, JSON arrays of objects with the required keys.
* **Evidence**: the trace shows brief, scope and performance retrieval; every cited ID exists, belongs to the case and was published by `as_of`.
* **Reasoning**: cost per outcome, rates and `meets_limit` are recomputed; analyzed tests are real and reported by the cutoff, with their recorded arms; proposed tests carry varied / held-fixed / decision rule; test-cost arithmetic is consistent; asked-for timestamps and tests are present.
* **Decision**: budget reconciliation, eligibility, scope and ad caps, settled-and-passing funded variants, and an optimality probe (a qualifying option with room left unused).
* **LLM judge** (optional): rubric scores.

On samples it also benchmarks against `sample_output.csv` (allocation exact match, funded-pair F1, comparison types, evidence recall). Running it on the reference `sample_output.csv` itself gives 36 PASS / 1 WARN, a sanity check that the evaluator is calibrated.

## Package the submission

```powershell
.\.venv\Scripts\python code\scripts\package_submission.py               # checks output.csv, builds code.zip
.\.venv\Scripts\python code\scripts\package_submission.py --transcript  # + agent-trace.zip, chat_transcript.zip
```

## Reproducibility, cost and nondeterminism
* **Submitted run:** `LLM_PROVIDER=openai`, `gpt-6.1-terra` for both reasoning and vision (`OPENAI_REASONING_MODEL` / `OPENAI_VISION_MODEL` in `code/.env`). GPT-5+/o-series models reject a non-default temperature, so the client omits it for them; their output is therefore less deterministic than at temperature 0, which the cache below compensates for.
* Creative requirements are checked against the placement rule in force at the cutoff (the ad-limit `reason`, e.g. a signed handoff naming the approved SKU colour) and the request text (e.g. an approved crop), not just the extracted feature list. A concept requirement ("weekend retailer availability multipack video") is judged on the ad's message (copy) with the visual checked for conflicts, not for literally picturing every qualifier. The 3 remaining evaluator WARNs (case_513, case_595, case_639) are deliberate holds: the only performance-qualifying ads break the placement rule (wrong artwork, wrong store address, or an uncropped image showing another address).
* Temperature 0 where supported, structured (schema-validated) outputs and an on-disk response cache (`code/.cache/llm`), so a rerun replays identical model outputs. Delete the cache to force fresh calls.
* Provider nondeterminism can still change the *wording* of narratives between uncached runs. **Allocations, unallocated budget and decision metrics are deterministic**: they do not depend on the model, except where the request analyst extracts a constraint from the question text (per-ad values, minimum outcomes, creative requirements). Those extractions are validated against the text (values must appear literally, regions/ads must exist).
* Any failed model call falls back to a deterministic path for that node. The case still produces a valid, evidence-backed plan, and the trace records the fallback.
* Token usage and estimated cost for the final run are in `evaluation/usage_report.md` (per model, per node, totals and per-request averages).

## Repository layout
```
code/
  main.py                    entry point
  campaign_agent/            agent package (graph, agents, analytics, data, llm, prompts, tools)
  evaluation/                evaluator, evaluation.md, usage_report.md
  tests/                     pytest suite (sample reproduction, cutoff, repair loop, media)
  scripts/package_submission.py
  traces/scored/             one JSON trace per scored case (tool calls, directives, allocation, model calls)
```
