# Aborted run: Gemini 3.8 Flash baseline

This run is kept for transparency. It is not used in any reported number or chart.

The Gemini 3.8 Flash baseline failed on 43 of 55 requests: 177 HTTP 429 responses and 1 HTTP 503 across 190 attempts.
The 429 body says the API key is on a free tier capped at 20 generate-content requests per model per day
(`generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash`). The 12 requests that succeeded took
26 to 62 seconds each because the model was under heavy demand.

Because 78% of that baseline's requests failed, its accuracy numbers would only reflect quota errors, not model quality.
This run used a smaller, earlier task set (15 + 15 + 10 tasks) with a single compression rate, so it is not comparable
with the reported results and is excluded from every number and chart.
