# Aborted run: Gemini 3.8 Flash baseline

This run is kept for transparency. It is not used in any reported number or chart.

The Gemini 3.8 Flash baseline failed on 43 of 55 requests: 177 HTTP 429 responses and 1 HTTP 503 across 190 attempts.
The 429 body says the API key is on a free tier capped at 20 generate-content requests per model per day
(`generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash`). The 12 requests that succeeded took
26 to 62 seconds each because the model was under heavy demand.

Because 78% of that baseline's requests failed, its accuracy numbers would only reflect quota errors, not model quality.
The reported run repeats all 40 tasks for every system and uses Gemini 3.5 Flash-Lite as the second baseline.
This run's ScaleDown and Claude Haiku 5.5 traces are complete and can be compared with the reported run to check how
much results vary between runs.
