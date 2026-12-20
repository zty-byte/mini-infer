import os
import sys
import urllib.request
from pathlib import Path

# Auto-detect reachable HF endpoint (prefer HF_ENDPOINT env if already set)
if "HF_ENDPOINT" not in os.environ:
    for endpoint in ("https://hf-mirror.com", "https://huggingface.co"):
        try:
            req = urllib.request.Request(endpoint, method="HEAD")
            with urllib.request.urlopen(req, timeout=5):
                os.environ["HF_ENDPOINT"] = endpoint
                print(f"Using HF_ENDPOINT={endpoint}", flush=True)
                break
        except Exception as e:
            print(f"Probe {endpoint} failed: {e}", flush=True)

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models"
MODELS = sys.argv[1:] or ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]

for repo_id in MODELS:
    local_dir = ROOT / repo_id.split("/")[-1]
    print(f"\n=== Downloading {repo_id} -> {local_dir} ===", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab.json", "merges.txt"],
    )
    size_gb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / 1024**3
    print(f"Done: {local_dir.name} ({size_gb:.2f} GiB)", flush=True)
