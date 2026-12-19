"""Zero-OOM 流式 meta-device 权重量化加载器。

核心设计动机：
在 7.4 GiB 系统内存 + 8 GiB 显存的笔记本上，常规 `from_pretrained("Qwen2.5-7B")`
试图先在内存/显存中实例化 14.5 GB BF16 权重，会直接触发 OOM Kill。

流式加载流程：
1. 在 `torch.device("meta")` 上构建空模型骨架（0 字节内存 / 0 字节显存）；
2. 通过 `safetensors.safe_open` 按分片逐个张量 mmap 懒读取，每次仅将单个权重张量
   （最大 ~130 MB）搬至 GPU → 立即量化为 INT4/INT8 → 丢弃原 BF16 权重；
3. 重新在目标设备上初始化非持久化 buffer（如 RoPE 的 `inv_freq`）并绑定共享词表。
最终 7B 模型加载峰值内存 < 500 MiB，峰值显存仅 ~4.8–5.3 GiB。
"""
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mini_infer.quant.int4 import Int4QuantLinear
from mini_infer.quant.int8 import Int8QuantLinear


@dataclass
class LoadStats:
    model_path: str
    quant: str
    quant_lm_head: str | None
    load_time_s: float
    weight_mib: float
    num_quant_layers: int


def model_tensor_bytes(model: nn.Module) -> int:
    """统计模型所有唯一 parameter + buffer 的总显存字节数（自动去重共享权重）。"""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.device.type == "meta":
            continue
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


def _resolve_parent(model: nn.Module, key: str) -> tuple[nn.Module, str, nn.Module, str]:
    """解析权重 key (如 'model.layers.0.self_attn.q_proj.weight')。

    返回 (grandparent_module, parent_attr_name, parent_module, param_name)
    """
    parts = key.split(".")
    param_name = parts[-1]
    parent_attr = parts[-2]
    grandparent = model
    for p in parts[:-2]:
        grandparent = getattr(grandparent, p)
    parent = getattr(grandparent, parent_attr)
    return grandparent, parent_attr, parent, param_name


def _list_shard_keys(model_dir: Path) -> list[tuple[Path, list[str]]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard_name in weight_map.items():
            by_shard.setdefault(shard_name, []).append(k)
        return [(model_dir / shard_name, keys) for shard_name, keys in by_shard.items()]

    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return [(single, list(f.keys()))]

    raise FileNotFoundError(f"在 {model_dir} 中未找到 model.safetensors 或 index.json")


def _materialize_rotary_emb(model: nn.Module, config, device: torch.device) -> None:
    """在目标设备上重建 RoPE 非持久化 buffer（meta 设备上不会保存 inv_freq 数值）。"""
    base_model = getattr(model, "model", model)
    rotary = getattr(base_model, "rotary_emb", None)
    if rotary is not None:
        new_rotary = type(rotary)(config=config).to(device)
        base_model.rotary_emb = new_rotary


@torch.inference_mode()
def load_model(
    model_path: str | Path,
    quant: str = "bf16",
    group_size: int = 128,
    int4_backend: str = "tinygemm",
    quant_lm_head: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, AutoTokenizer, LoadStats]:
    """流式加载并按需即时量化 Qwen2.5 模型，全流程零多余内存拷贝。

    参数:
        quant        : 'bf16' | 'int8' | 'int4'（作用于所有 Transformer 层线性层）
        quant_lm_head: None (保持 BF16) | 'int8' | 'int4'（7B 显存紧张时推荐 'int8' 省 520 MiB）
    """
    if quant not in ("bf16", "int8", "int4"):
        raise ValueError(f"不支持的 quant 模式: {quant!r}")
    if quant_lm_head not in (None, "int8", "int4"):
        raise ValueError(f"不支持的 quant_lm_head 模式: {quant_lm_head!r}")

    t0 = time.perf_counter()
    model_dir = Path(model_path)
    dev = torch.device(device)

    config = AutoConfig.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # 1. meta 设备构建 0 字节空壳
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    shards = _list_shard_keys(model_dir)
    pending_bias: dict[str, torch.Tensor] = {}
    num_quant_layers = 0

    # 2. 按分片流式加载并逐层即时量化
    for shard_path, keys in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in keys:
                grandparent, parent_attr, parent, param_name = _resolve_parent(model, key)
                module_path = key.rsplit(".", 1)[0]
                tensor = f.get_tensor(key).to(device=dev, dtype=dtype)

                is_lm_head = (module_path == "lm_head")
                target_quant = quant_lm_head if is_lm_head else quant

                if isinstance(parent, nn.Linear) and param_name == "weight":
                    bias = pending_bias.pop(module_path, None)
                    if target_quant == "int4":
                        qmod = Int4QuantLinear.from_weight(
                            tensor, bias=bias, group_size=group_size, backend=int4_backend
                        )
                        setattr(grandparent, parent_attr, qmod)
                        num_quant_layers += 1
                    elif target_quant == "int8":
                        qmod = Int8QuantLinear.from_weight(tensor, bias=bias)
                        setattr(grandparent, parent_attr, qmod)
                        num_quant_layers += 1
                    else:
                        parent.weight = nn.Parameter(tensor, requires_grad=False)
                        if bias is not None:
                            parent.bias = nn.Parameter(bias, requires_grad=False)
                    del tensor
                elif param_name == "bias" and isinstance(
                    parent, (Int4QuantLinear, Int8QuantLinear)
                ):
                    parent.register_buffer("bias", tensor)
                elif param_name == "bias" and isinstance(parent, nn.Linear):
                    if parent.weight.device.type == "meta":
                        pending_bias[module_path] = tensor
                    else:
                        parent.bias = nn.Parameter(tensor, requires_grad=False)
                else:
                    # Embedding, RMSNorm 等普通参数
                    setattr(parent, param_name, nn.Parameter(tensor, requires_grad=False))

    # 3. 处理共享词表 (tie_word_embeddings=True 时 safetensors 里不含 lm_head.weight)
    if getattr(config, "tie_word_embeddings", False):
        if isinstance(model.lm_head, nn.Linear) and model.lm_head.weight.device.type == "meta":
            model.lm_head.weight = model.model.embed_tokens.weight

    # 4. 重建 RoPE 非持久化 buffer
    _materialize_rotary_emb(model, config, dev)

    # 5. 严格检查：不能残留任何 meta 张量或未绑定 bias
    assert not pending_bias, f"仍有未绑定的 bias: {list(pending_bias.keys())}"
    leftover_meta = [
        name
        for name, t in list(model.named_parameters()) + list(model.named_buffers())
        if t.device.type == "meta"
    ]
    assert not leftover_meta, f"仍残留 meta 张量: {leftover_meta}"

    model.eval()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    weight_mib = model_tensor_bytes(model) / (1024 ** 2)
    stats = LoadStats(
        model_path=str(model_dir),
        quant=quant,
        quant_lm_head=quant_lm_head,
        load_time_s=elapsed,
        weight_mib=weight_mib,
        num_quant_layers=num_quant_layers,
    )
    return model, tokenizer, stats
