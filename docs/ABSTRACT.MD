# How Much Do Serving Optimizations Cut the Cost of Running an LLM? Chat vs. Agent Traffic on a Low-Cost GPU

**Team:** OptLM.

**Members:** Sreya Karuturi (sk5884), Joshita Reddy Guvvala (jg5150), Mikul Saravanan (ms6858), Raghav Sampath (rs4760).

**Topic:** Idea 18.

## Summary

Serving a language model to many users is expensive because answers are generated one token at a time on GPUs rented by the hour. Serving engines such as vLLM and SGLang cut this cost with four main techniques: continuous batching, PagedAttention, prefix caching, and speculative decoding. Each was evaluated alone, mostly on chat traffic and high-end GPUs, so teams rarely know what each saves in dollars on a cheap GPU. AI agents now send a growing share of traffic, and their requests look different: long prompts that repeat and grow at every step. We measure whether that changes which optimizations save the most. We serve Llama 3.1 8B on an NVIDIA L4, isolate each technique in vLLM, and compare with SGLang and an A100, replaying bursty real-world arrivals of chat prompts and recorded agent requests. We expect continuous batching to matter most for chat and prefix caching to matter most for agents. The result is a per-technique cost breakdown for each workload, and a small calculator that applies our measurements to a team's traffic.

## Motivation and related work

Serving is the recurring bill for anyone self-hosting an open model, such as a hospital that cannot send data to an outside API, and they choose an engine, optimizations, and a GPU without measured numbers for their traffic. Orca [1] introduced continuous batching, vLLM [2] introduced PagedAttention, SGLang [3] introduced prefix reuse through RadixAttention, and Leviathan et al. [4] speculative decoding; TurboSpec [11] showed that speculative decoding can slow serving down at high load. BurstGPT [5] showed that bursty traffic hurts systems tested only on steady load, and Mélange [12] showed that the cheapest GPU depends on request size, rate, and latency target. Agent studies report prefix-cache hit rates above 90% [9, 10] that collapse once concurrent agents exceed KV cache memory, on 27 to 31B models and H100S [9]. Unlike these, we attribute dollar savings to each technique and compare chat with agents on a GPU where memory runs out early.

## Research question and hypotheses

**Question:** On one L4 serving an 8B model under bursty traffic, how much does each optimization cut the cost per million output tokens, and how does this differ between chat and agent traffic?

- **H1 (main):** The ranking flips between workloads. Removing continuous batching from the full vLLM setup raises the cost the most on chat, while removing prefix caching raises it the most on agent traffic.

- **H2:** On agent traffic, KV cache memory limits concurrency, so the hit-rate collapse in [9] appears with only a few concurrent agents on the L4. PagedAttention saves less on agents, whose long prompts and short outputs waste less reserved memory.

- **H3:** Speculative decoding lowers time per output token at low load, but stops paying off at a lower request rate on agent traffic, where the draft model competes with the KV cache for memory.

- **H4:** The L4 is cheaper than the A100 on chat but not on agent traffic, where the A100's 4 to 5 times larger KV cache outweighs the L4's higher compute per dollar.

## Approach

Model: Llama 3.1 8B Instruct [8] in BF16, with Llama 3.2 1B Instruct as the draft model (Llama 3.1 and 3.2 Community Licenses). Engines: Hugging Face Transformers (baseline), vLLM (main), and SGLang (comparison), all Apache 2.0. A shared harness sends identical pre-rendered prompts to every engine through an OpenAI-compatible API and logs per-request timings. Chat traffic: 1,000 first-turn prompts from LMSYS-Chat-1M [6] (LMSYS-Chat-1M Dataset License; gated, kept out of our repository) and a shared system prompt. Agent traffic: about 1,000 requests from a LangGraph ReAct agent (Qwen2.5-7B-Instruct, Wikipedia search tool) answering 200 HotpotQA questions [7] (CC BY-SA 4.0). Arrivals: the BurstGPT trace [5] (CC BY 4.0), scaled to 0.5 to 8 requests per second; for agents,it sets session start times, and each step is sent only after the previous one returns. Isolation: continuous batching by releasing requests in fixed groups that finish before the next starts; PagedAttention, which vLLM cannot switch off, by capping concurrency at what max-length memory reservation allows; prefix caching and speculative decoding by engine flags. All four are week 12 serving methods.

## Evaluation plan

Main metric: dollars per million output tokens at capacity, the highest request rate at which p99 time to first token stays under 2 s and p99 time per output token under 100 ms. Cost = hourly GPU price ($0.71 L4, $3.67 A100 40 GB) ÷ (output tokens per second at capacity × 3,600) × 1,000,000. These fit the question because cost at a latency target is what a team pays to keep users satisfied; we also report dollars per 1,000 requests, since agent requests have long prompts and short outputs. Also: throughput, peak memory, concurrency, prefix-cache hit rate, draft acceptance,ce and goodput [11]. Baselines: the full vLLM setup minus each technique, and Hugging Face generated with static padded batches as the end-to-end starting point. Protocol: temperature 0, each request's output length fixed to its recorded length, 20 warm-up requests excluded, three repeats (mean ± standard deviation), cumulative and leave-one-out views, and a greedy output-match check for speculative decoding. Not captured: answer quality, multi-GPU serving, and live agent behavior, since recorded steps are replayed.

## Compute and cost plan

Measured runs cost about $113 of the $400 budget (28%, under the 80% limit). L4, 67 hours ($48): agent trace recording 4 h ($3), Hugging Face baseline on 200 requests 8 h ($6), vLLM technique sweeps (2 workloads × 5 rates × 3 repeats) 45 h ($32), SGLang 10 h ($7). A100 40 GB: final comparison 15 h ($55). Storage: about $10. Spending tracked with alerts at 50,75 and 90%.

## Timeline and roles

Harness and pilot by Nov 10; technique runs Nov 10 to 17; TA checkpoint week of Nov 18; combined SGLang and A100 runs by Dec 4; slides Dec 8, talk Dec 9, report Dec 18. Sreya: continuous batching and the Hugging Face baseline. Mikul: PagedAttention, GCP setup and A100 runs. Raghav: prefix caching and the traffic data. Joshita: speculative decoding, cost analysis, figures and the SGLang comparison.

## Risks, fallback and extensions

The most likely failure is memory: the 8B model uses about 16 GB of the L4's 24 GB, leaving about 30,000 tokens of KV cache, which the 1B draft cuts to about 10,000. Fallbacks are FP8 weights for every configuration, an EAGLE-3 draft head, or n-gram speculation. If Llama or A100 access is delayed, we use an ungated model and estimate A100 cost from published ratios. Stretch goals: agent-aware scheduling and quantized serving (idea 10).

**AI use:** Claude helped check arithmetic and references and edit wording; the team reviewed all content.

## References

1. G.-I. Yu et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI, 2022.

2. W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP, 2023.

3. L. Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS, 2024.

4. Y. Leviathan, M. Kalman, and Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML, 2023.

5. Y. Wang et al. BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems. KDD, 2025. https://github.com/HPMLL/BurstGPT

6. L. Zheng et al. LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation Dataset. ICLR, 2024. https://huggingface.co/datasets/lmsys/lmsys-chat-1m

7. Z. Yang et al. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. EMNLP, 2018. https://hotpotqa.github.io

8. A. Grattafiori et al. The Llama 3 Herd of Models. arXiv:2407.21783, 2024. Models: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct and https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct

9. Y. Yuan, A. Nayak, S. Kundu and N. Talati. Agentic AI Workload Characteristics. arXiv:2605.26297, 2026.

10. K. Zhu et al. TraceLab: Characterizing Coding Agent Workloads for LLM Serving. arXiv:2606.30560, 2026.

11. X. Liu et al. TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput. arXiv:2406.14066, 2024.

12. T. Griggs et al. Mélange: Cost-Efficient Large Language Model Serving by Exploiting GPU Heterogeneity. arXiv:2404.14527, 2024.
