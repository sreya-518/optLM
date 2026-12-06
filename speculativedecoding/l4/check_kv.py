"""Exit 0 only if every pilot trial.json under DIR is valid and SGLang reserved exactly WANT KV tokens."""
import json, sys
from pathlib import Path
trials = [json.loads(p.read_text()) for p in Path(sys.argv[1]).rglob("trial.json")]
got = sorted({t.get("kv_cache_tokens") for t in trials}, key=str)
print("pilot trials", len(trials), "kv_cache_tokens", got)
sys.exit(0 if trials and got == [int(sys.argv[2])] else 1)
