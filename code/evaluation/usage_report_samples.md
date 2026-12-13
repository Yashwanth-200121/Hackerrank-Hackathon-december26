# Token Usage and Cost Report

Run: `sample_marketing_requests.csv`, 37 requests, provider `openai`, wall time 121s.
Token counts come from each provider response's `usage_metadata`. Cached calls replay the token counts of the original call, so totals describe the full cost of producing this output.
Costs are estimates from public list prices (USD per 1M tokens) or PRICE_*_PER_MTOK overrides.

## Per model

| Provider | Model | Calls | Cache hits | Failed | Input tokens | Output tokens | Total tokens | $/1M in | $/1M out | Est. cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai | gpt-6.1-terra | 132 | 51 | 0 | 530,535 | 64,286 | 594,821 | 1.0 | 5.0 | 0.8520 |

## Overall

- Model calls: 132
- Input tokens: 530,535
- Output tokens: 64,286
- Total tokens: 594,821
- Average tokens per request: 16,076
- Estimated total cost: $0.8520
- Estimated cost per request: $0.02303

## Per agent node

| Node | Calls | Input tokens | Output tokens |
|---|---:|---:|---:|
| creative_inspector | 58 | 141,995 | 13,397 |
| planner | 37 | 295,201 | 40,778 |
| request_analyst | 37 | 93,339 | 10,111 |
