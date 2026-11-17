"""Freeze shared chat/agent workloads and BurstGPT arrival schedules."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

RATES = [0.5, 1, 2, 4, 8]
TRACE_URL = "https://raw.githubusercontent.com/HPMLL/BurstGPT/v2.0/data/BurstGPT_1.csv"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate(rows, workload, max_context):
    if not rows:
        raise ValueError(f"empty {workload} workload")
    sessions = {}
    seen = set()
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("prompt must be a nonempty string")
        for key in ("prompt_len", "out_len"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if row["prompt_len"] + row["out_len"] > max_context:
            raise ValueError("request exceeds the context limit")
        if workload == "chat":
            if not isinstance(row.get("source_id"), str) or row["source_id"] in seen:
                raise ValueError("chat source IDs must be unique strings")
            seen.add(row["source_id"])
        else:
            if not isinstance(row.get("session_id"), str) or not row["session_id"]:
                raise ValueError("session ID must be a nonempty string")
            steps = sessions.setdefault(row["session_id"], [])
            if type(row.get("step")) is not int or row["step"] != len(steps):
                raise ValueError("agent steps must be ordered and contiguous from zero")
            delay = row.get("tool_delay_s")
            if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0:
                raise ValueError("tool delay must be finite and nonnegative")
            if steps and (not row["prompt"].startswith(steps[-1]["prompt"])
                          or row["prompt_len"] <= steps[-1]["prompt_len"]):
                raise ValueError("agent history must grow without changing its prefix")
            steps.append(row)
    for steps in sessions.values():
        if steps[-1]["tool_delay_s"] != 0:
            raise ValueError("final agent step must have zero tool delay")
    return list(sessions.values()) if workload == "agent" else rows


def trace_times(path):
    times = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Timestamp" not in reader.fieldnames:
            raise ValueError("BurstGPT CSV must contain a Timestamp column (seconds)")
        for line, row in enumerate(reader, 2):
            try:
                value = float(row["Timestamp"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid Timestamp on CSV line {line}") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid Timestamp on CSV line {line}")
            times.append(value)
    # Stable ordering preserves simultaneous requests; never add jitter.
    return sorted(times)


def arrivals(window, count, rate):
    if not math.isfinite(rate) or rate <= 0 or count < 1 or len(window) < count + 1:
        raise ValueError("need positive rate/count and count + 1 trace timestamps")
    selected = window[:count + 1]
    if any(not math.isfinite(t) or t < 0 for t in selected):
        raise ValueError("timestamps must be finite and nonnegative")
    if any(b < a for a, b in zip(selected, selected[1:])):
        raise ValueError("timestamps must be ordered")
    span = selected[-1] - selected[0]
    if span <= 0:
        raise ValueError("trace window has zero duration; select a different offset")
    scale = count / (rate * span)
    return [(t - selected[0]) * scale for t in selected[1:]]


def identity(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def build(data_dir, trace, out, rates=RATES, seed=0, offset=None, trace_source=None):
    if out.exists():
        raise ValueError("bundle output exists; use a new directory")
    if not rates or len(set(rates)) != len(rates) or any(not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError("rates must be distinct, finite, and positive")
    metadata, units, files = {}, {}, []
    for workload in ("chat", "agent"):
        metadata[workload] = json.loads((data_dir / f"{workload}.manifest.json").read_text())
        rows = read_jsonl(data_dir / f"{workload}.jsonl")
        units[workload] = validate(rows, workload, metadata[workload]["max_context"])
        if metadata[workload]["requests"] != len(rows):
            raise ValueError(f"{workload} manifest request count mismatch")
        if workload == "agent" and metadata[workload]["sessions"] != len(units[workload]):
            raise ValueError("agent manifest session count mismatch")
        files.extend([f"{workload}.jsonl", f"{workload}.manifest.json"])
    for key in ("model", "tokenizer_commit", "max_context"):
        if not metadata["chat"].get(key) or metadata["chat"][key] != metadata["agent"].get(key):
            raise ValueError(f"chat and agent {key} must match")
    times = trace_times(trace)
    count = max(len(units["chat"]), len(units["agent"]))
    if len(times) < count + 1:
        raise ValueError("BurstGPT trace is too short; it will not be tiled or synthesized")
    offset = random.Random(seed).randrange(len(times) - count) if offset is None else offset
    if offset < 0 or offset + count >= len(times):
        raise ValueError("trace offset is outside the available window")
    window = times[offset:offset + count + 1]
    schedules = {str(float(rate)): {kind: arrivals(window, len(rows), rate)
                                  for kind, rows in units.items()} for rate in rates}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".traffic-", dir=out.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        for name in files:
            shutil.copyfile(data_dir / name, stage / name)
        for name, value in (("arrivals.json", schedules), ("burst_window.json", window)):
            (stage / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
            files.append(name)
        # The raw recording is provenance only; never read during replay.
        if (data_dir / "agent.raw.jsonl").exists():
            shutil.copyfile(data_dir / "agent.raw.jsonl", stage / "agent.raw.jsonl")
            files.append("agent.raw.jsonl")
        manifest = {"schema_version": 1, "model": metadata["chat"]["model"],
                    "builder_sha256": digest(Path(__file__)),
                    "tokenizer_commit": metadata["chat"]["tokenizer_commit"],
                    "max_context": metadata["chat"]["max_context"],
                    "seed": seed, "rates": rates, "units": {"chat": "requests/s", "agent": "sessions/s"},
                    "counts": {kind: len(rows) for kind, rows in units.items()},
                    "trace": {"source": trace_source, "sha256": digest(trace),
                              "sorted_row_offset": offset, "timestamp_unit": "seconds"},
                    "files": {name: digest(stage / name) for name in sorted(files)}}
        manifest["bundle_id"] = identity(manifest)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(out)
    return manifest


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    unsigned = {k: v for k, v in manifest.items() if k != "bundle_id"}
    if manifest.get("schema_version") != 1 or identity(unsigned) != manifest.get("bundle_id"):
        raise ValueError("invalid bundle manifest or identity")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError(f"bundle checksum mismatch: {name}")
    return manifest


def load(directory, workload, rate):
    manifest = verify(directory)
    if workload not in ("chat", "agent"):
        raise ValueError("workload must be chat or agent")
    schedules = json.loads((directory / "arrivals.json").read_text())
    try:
        schedule = schedules[str(float(rate))][workload]
    except KeyError as error:
        raise ValueError("rate is not frozen in this bundle") from error
    units = validate(read_jsonl(directory / f"{workload}.jsonl"), workload, manifest["max_context"])
    if len(units) != len(schedule):
        raise ValueError("workload and arrival counts differ")
    return manifest, units, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build")
    create.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    create.add_argument("--trace", type=Path, required=True)
    create.add_argument("--trace-source", default=TRACE_URL)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--rates", nargs="+", type=float, default=RATES)
    create.add_argument("--seed", type=int, default=0)
    create.add_argument("--offset", type=int)
    check = sub.add_parser("verify")
    check.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        manifest = verify(args.directory)
    else:
        manifest = build(args.data_dir, args.trace, args.out, args.rates, args.seed,
                         args.offset, args.trace_source)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
