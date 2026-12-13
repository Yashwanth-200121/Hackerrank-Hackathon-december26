# Token Usage and Cost Report

Run: `marketing_requests.csv`, 500 requests, provider `openai`, wall time 948s.
Token counts come from each provider response's `usage_metadata`. Cached calls replay the token counts of the original call, so totals describe the full cost of producing this output.
Costs are estimates from public list prices (USD per 1M tokens) or PRICE_*_PER_MTOK overrides.

## Per model

| Provider | Model | Calls | Cache hits | Failed | Input tokens | Output tokens | Total tokens | $/1M in | $/1M out | Est. cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai | gpt-6.1-terra | 1410 | 926 | 0 | 4,047,599 | 822,252 | 4,869,851 | 1.0 | 5.0 | 8.1589 |

## Overall

- Model calls: 1410
- Input tokens: 4,047,599
- Output tokens: 822,252
- Total tokens: 4,869,851
- Average tokens per request: 9,740
- Estimated total cost: $8.1589
- Estimated cost per request: $0.01632

## Per agent node

| Node | Calls | Input tokens | Output tokens |
|---|---:|---:|---:|
| creative_inspector | 396 | 728,761 | 97,227 |
| planner | 500 | 2,025,807 | 566,583 |
| planner_repair | 14 | 62,343 | 22,050 |
| request_analyst | 500 | 1,230,688 | 136,392 |
