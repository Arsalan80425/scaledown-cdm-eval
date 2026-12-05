I ran ScaleDown's constrained decoding models against GPT 6.2 Sol, Claude Haiku 5.5 and Gemini 3.5 Flash-Lite on 40 production-style tasks from SRE, cloud incident response, clinical prior authorization and procurement. All calls were live, the graders are deterministic, and every request and retry is published.

Headline: on clinical and procurement documents, ScaleDown compress cut downstream input tokens by about 91%, and all 21 compressed answers stayed exact across the three models. On noisy Kubernetes logs, it returned all 8 inputs unchanged, saving nothing.

What else the numbers say:

1. Tool calling. toolcall matched GPT 6.2 Sol at 14/15 strict tool and argument accuracy, at $0.029 per 1,000 calls against Sol's $1.23. That is 43x cheaper. Haiku and Flash-Lite scored 15/15. toolcall also made the one safety error in the run: asked "should we just reboot it?", it called the reboot tool instead of the read-only status check. It did the same in a second run.

2. Failure triage. classify identified the failure mode correctly on 10/10 agent traces at $0.070 per 1,000 calls, 2.3x cheaper than Haiku and 29x cheaper than Sol. Its yes/no release-blocker probabilities stayed between 0.23 and 0.76, so 2 of 10 landed on the wrong side of 0.5. The three LLMs answered all 30 questions correctly.

3. Latency. Compression adds a median 1.2 s in front of the downstream call. toolcall had a p50 of 1.46 s, with three calls near 20 s. Flash-Lite was the fastest tool caller at 0.55 s p50.

The general-purpose models are near ceiling on this set, and with 10 to 15 tasks per track no accuracy gap is statistically significant. The differences that hold up are cost and the specific failure modes above. The next version needs harder tasks.

Repo with dataset, runner, raw traces, 95% bootstrap CIs and the excluded run: https://github.com/Arsalan80425/scaledown-cdm-eval

@ScaleDown Neal Patel, I'd like your read on the log passthrough and the noul calibration.

[Attach: results/track_comparison.png]
