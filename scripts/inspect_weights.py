import json
from pathlib import Path
from safetensors.torch import load_file

model_dir = Path("models/Qwen2.5-0.5B-Instruct")

# 1. 读取 config.json 的核心超参
keys = [
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "rms_norm_eps",
    "rope_theta",
    "tie_word_embeddings",
]
with open(model_dir / "config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

print("=== Config ===")
for k in keys:
    print(f"{k:<25}: {cfg.get(k)}")

# 2. 读取 safetensors 权重（纯 CPU 内存，不占显存）
weights = load_file(model_dir / "model.safetensors")

print("\n=== Top-level & Layer 0 Weights ===")
for name in sorted(weights):
    if (not name.startswith("model.layers.")) or name.startswith("model.layers.0."):
        t = weights[name]
        print(f"{name:<50} {str(tuple(t.shape)):<20} {t.dtype}")

# 3. 统计总参数量和总字节大小
total_params = sum(t.numel() for t in weights.values())
total_bytes = sum(t.numel() * t.element_size() for t in weights.values())
print(f"\n总张量数: {len(weights)}")
print(f"总参数量: {total_params:,} ({total_params / 1e6:.2f}M)")
print(f"权重大小: {total_bytes / (1024 ** 2):.2f} MiB")
