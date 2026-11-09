"""Synthetic chat and agent workloads for the T4 pilot, in the same format the
real data (LMSYS-Chat-1M prompts, recorded Qwen agent traces) will use.

chat.jsonl : {"prompt", "out_len"}
agent.jsonl: {"session_id", "step", "prompt", "out_len", "tool_delay_s"}
Agent prompts grow each step and share a system prompt + tool schema prefix,
so prefix caching has real reuse to find.
"""
import argparse, json, os, random

WORDS = ("model serving cache memory token batch request agent tool search answer "
         "question context latency throughput budget prefix decode prefill block").split()


def words(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--chat", type=int, default=1000)
    p.add_argument("--sessions", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)

    system = "You are a helpful assistant. " + words(rng, 60)
    with open(os.path.join(a.out, "chat.jsonl"), "w") as f:
        for _ in range(a.chat):
            plen = int(min(2000, rng.lognormvariate(4.5, 0.9)))
            olen = int(min(1024, max(16, rng.lognormvariate(5.3, 0.7))))
            f.write(json.dumps({"prompt": system + "\nUser: " + words(rng, plen), "out_len": olen}) + "\n")

    agent_prefix = "You are a research agent with a Wikipedia search tool. Tools: " + words(rng, 400)
    with open(os.path.join(a.out, "agent.jsonl"), "w") as f:
        for s in range(a.sessions):
            history = agent_prefix + "\nQuestion: " + words(rng, 30)
            for step in range(rng.randint(3, 8)):
                olen = rng.randint(30, 120)
                f.write(json.dumps({"session_id": s, "step": step, "prompt": history,
                                    "out_len": olen,
                                    "tool_delay_s": round(rng.uniform(0.2, 1.5), 2)}) + "\n")
                history += "\nThought/Action: " + words(rng, olen) + "\nObservation: " + words(rng, rng.randint(80, 300))
    print(f"wrote {a.chat} chat requests and {a.sessions} agent sessions to {a.out}/")


if __name__ == "__main__":
    main()
