"""Start and stop a vLLM server for one configuration, and read its KV budget."""
import re, subprocess, time, os, signal
import httpx


def kv_bytes_per_token(model=None, layers=32, kv_heads=8, head_dim=128, dtype_bytes=2):
    """K+V bytes per token. Reads the model's HF config when given; else Llama 3.1 8B
    defaults (2 x 32 x 8 x 128 x 2 = 128 KiB). Qwen2.5-7B: 2 x 28 x 4 x 128 x 2 = 56 KiB."""
    if model:
        try:
            from transformers import AutoConfig
            c = AutoConfig.from_pretrained(model)
            layers = c.num_hidden_layers
            kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
            head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        except Exception:
            pass
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def parse_kv_tokens(log_text, block_size=16):
    """Total KV cache capacity in tokens, from vLLM's startup log.
    V1 prints 'GPU KV cache size: 28,432 tokens'; V0 prints '# GPU blocks: 1777'."""
    m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log_text)
    if m:
        return int(m.group(1).replace(",", ""))
    m = re.search(r"# GPU blocks:\s*(\d+)", log_text)
    if m:
        return int(m.group(1)) * block_size
    return None


def static_max_seqs(kv_tokens, max_model_len):
    """Concurrency a reservation-based server could allow: every request
    reserves a full max-length KV region up front (the pre-PagedAttention way)."""
    return max(1, kv_tokens // max_model_len)


class VLLMServer:
    def __init__(self, model, port=8000, max_model_len=8192, gpu_mem=0.90,
                 max_num_seqs=None, block_size=None, prefix_caching=False,
                 extra_args=None, log_path="vllm.log"):
        self.base_url = f"http://localhost:{port}"
        self.log_path = log_path
        self.block_size = block_size or 16
        self.cmd = ["vllm", "serve", model, "--port", str(port),
                    "--max-model-len", str(max_model_len),
                    "--gpu-memory-utilization", str(gpu_mem)]
        if max_num_seqs:
            self.cmd += ["--max-num-seqs", str(max_num_seqs)]
        if block_size:
            self.cmd += ["--block-size", str(block_size)]
        self.cmd += ["--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching"]
        self.cmd += list(extra_args or [])
        self.proc = None

    def start(self, timeout=900):
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     preexec_fn=os.setsid)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early; see {self.log_path}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(3)
        self.stop()
        raise TimeoutError(f"vLLM not ready after {timeout}s; see {self.log_path}")

    def kv_tokens(self):
        with open(self.log_path) as f:
            return parse_kv_tokens(f.read(), self.block_size)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        if getattr(self, "_log", None):
            self._log.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
