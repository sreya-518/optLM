"""Copy a pulled run's logs to a folder that Git tracks, with timing and token data only.

  python3 speculativedecoding/export_logs.py speculativedecoding/results/sd-r2 speculativedecoding/logs/sd-r2

results/ is git-ignored (it holds outputs.jsonl, which has LMSYS-derived output text and logprobs).
This copies everything else: run.json, session.json/session.log, vLLM logs, and per repeat
trials.jsonl, requests.jsonl, metrics_series.jsonl. It refuses to write anything that still has
text: JSON rows with a text/prompt/tokens/top_logprobs key fail the export, and vLLM log lines
that echo a request (prompt) are dropped.
"""
import json, os, re, shutil, sys

SKIP_FILES = {"outputs.jsonl"}
TEXT_KEYS = {"text", "prompt", "tokens", "top_logprobs", "prompt_token_ids"}
REQUEST_LINE = re.compile(r"prompt|Received request", re.I)


def check_jsonl(path):
    with open(path) as f:
        for i, line in enumerate(f, 1):
            bad = TEXT_KEYS & set(json.loads(line))
            if bad:
                sys.exit(f"refusing to export {path}: line {i} has {sorted(bad)}")


def main(src, dst):
    copied, dropped_lines = [], 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if ".incomplete" not in d]
        for name in sorted(files):
            if name in SKIP_FILES or name.endswith(".tmp"):
                continue
            s = os.path.join(root, name)
            d = os.path.join(dst, os.path.relpath(s, src))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if name.endswith(".jsonl"):
                check_jsonl(s)
            if name.startswith("vllm") and name.endswith(".log"):
                with open(s, errors="replace") as fi, open(d, "w") as fo:
                    for line in fi:
                        if REQUEST_LINE.search(line):
                            dropped_lines += 1
                        else:
                            fo.write(line)
            else:
                shutil.copy2(s, d)
            copied.append(os.path.relpath(d, dst))
    print(f"exported {len(copied)} files to {dst} (skipped {sorted(SKIP_FILES)}; "
          f"dropped {dropped_lines} vLLM log lines mentioning prompts/requests)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
