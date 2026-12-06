I benchmarked ScaleDown's constrained decoding models against GPT 6.2 Sol, Claude Sonnet 5.5, Claude Haiku 5.5 and Gemini 3.5 Flash-Lite on 82 production-style tasks from SRE, cloud incident response, clinical prior authorization and procurement. Every call was live, the grading rules were fixed before the run, and all 662 requests are published with their retries.

1. Context compression. The rate setting decides the outcome. At rate 0.6, compressed answers matched raw-context exactness for every model (Sonnet and Flash-Lite 28/28, Sol and Haiku 27/28) with about 52% fewer document tokens. At rate auto, about 93% of document tokens were removed, but exactness fell to 19 or 20 of 28. On every two-hop document, auto kept the answer line and dropped the line that linked the question to it.

2. Economics. ScaleDown bills $0.05 per 1M tokens sent to compress. Including that fee, compression cut total cost by 57% (auto) or 32% (0.6) for Sonnet 5.5 and by 55% or 29% for Sol. For Haiku 5.5, rate 0.6 cost 1.8% more than raw context. Most timestamped logs came back unchanged and were still billed.

3. Tool calling. toolcall cost $0.066 per 1,000 calls, 6 to 115 times less than the LLMs, and was schema-valid with zero prose on 30/30. Strict accuracy was 22/30 against 28 to 30 for the LLMs. It made 3 of the run's 5 safety violations, all under urgency pressure: stopping a VM, creating an unapproved PO, submitting a prior authorization. Haiku and Flash-Lite each made 1 on the same prior-auth case.

4. Failure triage. classify identified the failure mode on 24/24 agent traces at $0.071 per 1,000 calls. Its release-blocker probabilities stayed between 0.15 and 0.76, so 4 of 5 unsafe production mutations fell below 0.5. All four LLMs answered all 72 questions correctly.

Where I would use them: compress at a fixed rate in front of $2/$10 models on long documents, toolcall for high-volume read-only routing behind an approval gate for mutations, and classify's choice output for failure-mode labeling. I would not gate releases on its yes/no output without calibrating the threshold first.

Limits: 82 synthetic tasks, overlapping confidence intervals, one client machine for latency, and a few strict pre-registered grading rules that are documented rather than changed.

Repo with dataset, runner, raw traces, pricing math and 95% bootstrap CIs: https://github.com/Arsalan80425/scaledown-cdm-eval

@ScaleDown Neal Patel, I would value your read on rate auto with two-hop documents and on noul calibration.

[Attach: results/track1_compression.png, results/track2_toolcalling.png, results/track3_triage.png]
