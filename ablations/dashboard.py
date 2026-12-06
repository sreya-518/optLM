"""Read-only local dashboard: python -m ablations.dashboard, then localhost:8765."""
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time

PROJECT = "coms-4995-514220"
VM = "optlm-rate6"
ZONE = "asia-southeast1-c"
REMOTE = "~/optlm-ablations-raghav-20261202"


def trial_snapshot(root):
    """Executed on the VM; return summaries only, never prompts or model outputs."""
    import json
    from pathlib import Path
    from ablations.run import ASSIGNMENTS, check_trial

    root = Path(root).expanduser()
    result = {"configs": list(ASSIGNMENTS["raghav"]), "trials": {},
              "invalid_attempts": 0, "read_errors": [], "active": None}
    attempts = list((root / "ablations/results/full").glob("**/protocol.json"))
    for path in (root / "ablations/results/full").glob("**/trial.json"):
        try:
            trial = json.loads(path.read_text())
            if trial["config"] not in result["configs"]:
                continue
            valid = check_trial(trial)
            result["invalid_attempts"] += not valid
            key = f'{trial["config"]}/{trial["workload"]}/{trial["rate"]:g}/{trial["repeat"]}'
            entry = {k: trial[k] for k in ("config", "workload", "rate", "repeat", "summary")}
            entry.update(valid=valid, attempt=path.parent.name,
                         retries=(trial.get("gate") or {}).get("upstream_retries", 0))
            old = result["trials"].get(key)
            if old is None or (valid, entry["attempt"]) > (old["valid"], old["attempt"]):
                result["trials"][key] = entry
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["read_errors"].append(f"{path.name}: {error}")
    if attempts:
        latest = max(attempts, key=lambda p: p.stat().st_mtime)
        if not (latest.parent / "trial.json").exists():
            meta = json.loads(latest.read_text())
            result["active"] = {k: meta[k] for k in ("config", "workload", "rate", "repeat")}
            result["active"]["attempt"] = latest.parent.name
    logs = []
    if attempts:
        log = max(attempts, key=lambda p: p.stat().st_mtime).parent / "progress.log"
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 12000))
                logs = stream.read().decode(errors="replace").splitlines()
    result["log"] = [line for line in logs if "HTTP Request:" not in line][-8:]
    result["runner_exit"] = None
    for name in ("resumed.exit", "all-repeats.exit", "repeat0.exit"):
        marker = root / name
        log = root / name.replace(".exit", ".log")
        if marker.exists() and (not log.exists() or marker.stat().st_mtime >= log.stat().st_mtime):
            # Earlier runners can have failed before the current resume.
            if not attempts or marker.stat().st_mtime >= max(p.stat().st_mtime for p in attempts):
                result["runner_exit"] = marker.read_text().strip()
                break
    return result


def remote_snapshot():
    import json
    import re
    import subprocess
    import urllib.request

    result = trial_snapshot("~/optlm-ablations-raghav-20261202")
    result["runner_active"] = subprocess.run(
        ["pgrep", "-f", "(^|/)python[0-9.]* (-m ablations[.]run|launch_wait[.]py)( |$)"],
        capture_output=True).returncode == 0
    try:
        result["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().split(", ")
    except (OSError, subprocess.SubprocessError):
        result["gpu"] = None
    result["metrics"] = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8012/metrics", timeout=5) as response:
            metrics = response.read().decode()
        for key, name in {"running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting",
                          "finished": "vllm:request_success_total"}.items():
            values = re.findall(r"^" + re.escape(name) + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$", metrics, re.M)
            if values:
                result["metrics"][key] = sum(float(value) for value in values)
        if "finished" in result["metrics"]:
            result["metrics"]["finished"] = max(0, result["metrics"]["finished"] - 20)
    except (OSError, ValueError):
        pass  # Metrics are unavailable while the next server starts.
    print(json.dumps(result))


state = {"refreshing": False, "snapshot": None, "error": None, "checked_at": None}
lock = threading.Lock()


def refresh():
    command = ["gcloud", "--quiet", "--project=" + PROJECT, "compute"]
    try:
        vm = json.loads(subprocess.check_output(command + ["instances", "describe", VM,
            "--zone=" + ZONE, "--format=json(status,lastStartTimestamp,scheduling.maxRunDuration)"],
            text=True, stderr=subprocess.PIPE, timeout=30))
        update = {"vm": vm, "project": PROJECT, "name": VM, "zone": ZONE}
        if vm["status"] == "RUNNING":
            script = inspect.getsource(trial_snapshot) + "\n" + inspect.getsource(remote_snapshot) + "\nremote_snapshot()"
            remote = f"cd {REMOTE} && ~/optlm-serve/bin/python -c {shlex.quote(script)}"
            update.update(json.loads(subprocess.check_output(command + ["ssh", VM, "--zone=" + ZONE,
                "--tunnel-through-iap", "--command=" + remote], text=True,
                stderr=subprocess.PIPE, timeout=60)))
        else:
            with lock:
                old = state["snapshot"] or {}
                update = {**old, **update, "runner_active": False, "active": None, "metrics": {}, "gpu": None}
        with lock:
            update["updated_at"] = datetime.now(timezone.utc).isoformat()
            state.update(snapshot=update, error=None)
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        message = getattr(error, "stderr", None) or str(error)
        with lock:
            state["error"] = message.strip()[-1500:]
    finally:
        with lock:
            state.update(refreshing=False, checked_at=time.time())


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            with lock:
                if not state["refreshing"] and (state["checked_at"] is None or time.time() - state["checked_at"] >= 30):
                    state["refreshing"] = True
                    threading.Thread(target=refresh, daemon=True).start()
                body = json.dumps(state).encode()
            content_type = "application/json"
        elif self.path in ("/", "/index.html"):
            body = Path(__file__).with_name("dashboard.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Ablation dashboard: http://localhost:8765", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
