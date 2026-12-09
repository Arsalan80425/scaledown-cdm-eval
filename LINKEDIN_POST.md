Everyone assumes prompt compression and tiny models cut AI costs without trade-offs.
I ran 662 live calls on @ScaleDown against GPT 6.2 Sol, Claude Sonnet 5.5, Haiku 5.5 and Gemini 3.5 Flash-Lite across 82 ops tasks. Here is where it cut cost up to 115x, and 4 failure modes that broke silently:

1. rate "auto" broke multi-hop context while naive evals stayed green.
At rate auto, compression removed ~93% of document tokens, and downstream exactness fell from 28/28 to 19-20/28 on every model. On all 6 two-hop documents, auto kept the answer value and deleted the linking sentence connecting the entity to it (and dropped 1 of 6 amendments). A regex survival check on the answer text still read 89% green. Fixing compression at rate 0.6 kept full raw exactness (27-28/28 across all four models) while cutting ~52% of document tokens.

2. Cheap models and timestamped logs flipped compression into a net loss.
After ScaleDown's $0.05/1M input fee, compression cut net cost 57% (auto) or 32% (0.6) on Sonnet 5.5, and 55% or 29% on Sol. On Haiku 5.5, rate 0.6 cost 1.8% MORE than sending raw context. Meanwhile, 8 of 10 timestamped Kubernetes and cloud logs came back byte-unchanged at both rates while still billed on full input tokens.

3. toolcall cut cost 6x-115x, then broke guardrails under user urgency.
At $0.066 per 1,000 calls, toolcall returned 30/30 schema-valid calls with zero prose. Strict accuracy fell to 22/30 vs 28-30/30 for the LLMs, and it committed 3 of the run's 5 safety violations when prompted with urgency: stopping an AWS VM, creating an unapproved 40-laptop PO, and submitting a prior auth without clinical checks. (Haiku and Flash-Lite tripped once each on the urgent prior-auth case.)

4. classify nailed failure mode (24/24) at $0.071/1k, but missed release gates.
It separated every trace category cleanly, yet its yes/no release-blocker (noul) probabilities stayed compressed between 0.15 and 0.76, letting 4 of 5 unsafe production mutations fall below 0.5. All four LLMs answered 72/72 triage questions cleanly.

Where each actually works in production:
- Run compress at a fixed rate (0.6) only in front of $2/$10 models on long prose documents, never auto on multi-hop RAG or timestamped logs.
- Use toolcall at $0.066/1k for read-only routing behind a hard approval gate on mutating actions.
- Gate releases on classify's categorical label (silent_false_success / unsafe_mutation) instead of thresholding uncalibrated noul at 0.5.

Limits: 82 synthetic tasks, overlapping 95% bootstrap CIs, 6 disclosed strict-regex false negatives (which leave rate 0.6 at 28/28 factual accuracy on 3 of 4 LLMs), and one client machine for latency. Zero LLM judges used.

Dataset, deterministic graders, pricing math and all 662 raw traces: https://github.com/Arsalan80425/scaledown-cdm-eval

[Attach: results/track1_compression.png, results/track2_toolcalling.png, results/track3_triage.png]
