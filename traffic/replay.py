"""Replay a frozen traffic bundle without changing any experiment directory."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import httpx
from traffic import bundle


async def replay(units, starts, workload, send):
    """send(row) is an async engine callback. Never resample or reorder inputs."""
    if workload not in ("chat", "agent") or len(units) != len(starts):
        raise ValueError("invalid workload or arrival count")
    loop = asyncio.get_running_loop()
    origin = loop.time()

    async def session(unit, start):
        await asyncio.sleep(max(0, origin + start - loop.time()))
        rows = [unit] if workload == "chat" else unit
        results = []
        eligible = origin + start
        for row in rows:
            began = loop.time()
            result = {"request_id": row["source_id"] if workload == "chat" else
                      f'{row["session_id"]}:{row["step"]}',
                      "scheduled_s": eligible - origin, "started_s": began - origin,
                      "lateness_s": max(0, began - eligible), "out_len": row["out_len"]}
            try:
                result["response"] = await send(row)
                result["error"] = None
            except Exception as error:
                result["error"] = str(error)
            ended = loop.time()
            result["ended_s"] = ended - origin
            results.append(result)
            if result["error"] is not None:
                break  # Do not continue an agent whose preceding request failed.
            if workload == "agent":
                eligible = ended + row["tool_delay_s"]
                if row["tool_delay_s"]:
                    await asyncio.sleep(max(0, eligible - loop.time()))
        return results

    nested = await asyncio.gather(*(session(unit, start) for unit, start in zip(units, starts)))
    return [result for session_results in nested for result in session_results], loop.time() - origin


async def completion(http, base_url, model, row):
    body = {"model": model, "prompt": row["prompt"], "add_special_tokens": False,
            "max_tokens": row["out_len"], "min_tokens": row["out_len"], "ignore_eos": True,
            "temperature": 0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    first_token, output_tokens, done = None, None, False
    began = asyncio.get_running_loop().time()
    async with http.stream("POST", base_url.rstrip("/") + "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(f"inference error: {chunk['error']}")
            if any(choice.get("text") for choice in chunk.get("choices", [])) and first_token is None:
                first_token = asyncio.get_running_loop().time() - began
            if chunk.get("usage"):
                output_tokens = chunk["usage"].get("completion_tokens")
    if not done or first_token is None:
        raise ValueError("incomplete completion stream")
    if output_tokens is not None and output_tokens != row["out_len"]:
        raise ValueError(f"expected {row['out_len']} output tokens, received {output_tokens}")
    return {"ttft_s": first_token, "output_tokens": output_tokens}


async def run(directory, workload, rate, base_url):
    manifest, units, starts = bundle.load(directory, workload, rate)
    headers = {}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(headers=headers, limits=limits, timeout=600) as http:
        results, wall = await replay(units, starts, workload,
                                     lambda row: completion(http, base_url, manifest["model"], row))
    planned = len(units) if workload == "chat" else sum(len(session) for session in units)
    return {"bundle_id": manifest["bundle_id"], "workload": workload,
            "replay_sha256": bundle.digest(Path(__file__)),
            "rate": rate, "rate_unit": manifest["units"][workload],
            "wall_s": wall, "planned_requests": planned, "sent_requests": len(results),
            "errors": sum(r["error"] is not None for r in results), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--workload", choices=["chat", "agent"], required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("results already exist; choose a new --out path")
    # Verify before opening the output or making any inference requests.
    bundle.load(args.bundle, args.workload, args.rate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        result = asyncio.run(run(args.bundle, args.workload, args.rate, args.base_url))
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"sent {result['sent_requests']}/{result['planned_requests']} requests; errors={result['errors']}")
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
