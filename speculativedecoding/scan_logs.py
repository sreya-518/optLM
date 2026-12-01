"""Check an exported log folder for prompt text, output text or secrets before it goes into Git.

  python3 speculativedecoding/scan_logs.py <exported dir> <results dir> [<results dir> ...]

Text to look for: every prompt's user/tool content from the shared traffic bundle (chat and agent)
and every output text saved in the results dirs' outputs.jsonl. Any 40-character run of that text
found in an exported file is a leak. Also flags Hugging Face tokens and API-key-looking strings.
Exits 1 on any hit and prints where it was found.
"""
import glob, json, os, re, sys

BUNDLE = os.path.join(os.path.dirname(__file__), "..", "traffic", "data", "shared-v1")
HEADER = re.compile(r"<\|[^|]+\|>")
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|HF_TOKEN\s*=\s*\S+|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}")
RUN = re.compile(r"[A-Za-z][A-Za-z0-9 ,.'?!:;()-]{39,}")  # candidate natural-language runs
SYSTEM = "You are a helpful assistant."
W = 40


def corpus(results_dirs):
    texts = []
    for name in ("chat.jsonl", "agent.jsonl"):
        with open(os.path.join(BUNDLE, name)) as f:
            for line in f:
                p = json.loads(line)["prompt"]
                # keep user/tool content only; the system prompt and chat template are public
                for part in HEADER.split(p):
                    part = part.strip()
                    if len(part) >= W and SYSTEM not in part and "Cutting Knowledge Date" not in part:
                        texts.append(part)
    for d in results_dirs:
        for path in glob.glob(os.path.join(d, "**", "outputs.jsonl"), recursive=True):
            with open(path) as f:
                for line in f:
                    t = (json.loads(line).get("text") or "").strip()
                    if len(t) >= W:
                        texts.append(t)
    return "\x00".join(texts)


def main(export_dir, results_dirs):
    big = corpus(results_dirs)
    hits, seen, nfiles = [], {}, 0
    for path in sorted(glob.glob(os.path.join(export_dir, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        nfiles += 1
        with open(path, errors="replace") as f:
            for i, line in enumerate(f, 1):
                for m in SECRET.finditer(line):
                    hits.append(f"{path}:{i}: secret-like string {m.group()[:12]}...")
                for m in RUN.finditer(line):
                    s = m.group()
                    for k in range(0, len(s) - W + 1, W // 2):
                        win = s[k:k + W]
                        if sum(c.isalpha() for c in win) < W // 2:
                            continue  # padding/table whitespace, not prose
                        if win not in seen:
                            seen[win] = win in big
                        if seen[win]:
                            hits.append(f"{path}:{i}: matches prompt/output text: {win!r}")
                            break
    print(f"scanned {nfiles} files in {export_dir} against {len(big):,} chars of prompt/output text")
    if hits:
        print(f"{len(hits)} hit(s):")
        print("\n".join(hits[:50]))
        sys.exit(1)
    print("no prompt text, output text or secrets found")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
