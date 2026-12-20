"""Zero-OOM 流式 meta-device 权重量化加载器（v0.2.1：消除静默配置不一致）。

核心原则：实际执行配置必须与返回给用户的 LoadStats 100% 一致：
- 当模型使用共享词表 (tie_word_embeddings=True，如 Qwen2.5-0.5B / 3B) 且用户请求
  quant_lm_head != None 时：
  * 默认 untie_lm_head=False：直接抛出 ValueError，绝不静默忽略！
  * 若显式传 untie_lm_head=True：显式解除共享，将 embed_tokens.weight 拷贝并量化为
    独立的 lm_head 量化层，同时在 LoadStats 中如实记录 is_weight_tied=False。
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
    requested_lm_head_quant: str | None
    effective_lm_head_quant: str | None
    is_weight_tied: bool
    load_time_s: float
    weight_mib: float
    num_quant_layers: int

    @property
    def quant_lm_head(self) -> str | None:
        """向后兼容别名：始终返回真实生效的 lm_head 量化模式。"""
        return self.effective_lm_head_quant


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
    *,
    untie_lm_head: bool = False,
) -> tuple[nn.Module, AutoTokenizer, LoadStats]:
    """流式加载并按需即时量化 Qwen2.5 模型，保证汇报配置与实际生效配置严格一致。"""
    if quant not in ("bf16", "int8", "int4"):
        raise ValueError(f"不支持的 quant 模式: {quant!r}")
    if quant_lm_head not in (None, "int8", "int4"):
        raise ValueError(f"不支持的 quant_lm_head 模式: {quant_lm_head!r}")
    if not isinstance(untie_lm_head, bool):
        raise TypeError(f"untie_lm_head 必须是 bool，收到 {type(untie_lm_head).__name__}: {untie_lm_head!r}")

    t0 = time.perf_counter()
    model_dir = Path(model_path)
    dev = torch.device(device)

    config = AutoConfig.from_pretrained(model_dir)
    is_tied_cfg = bool(getattr(config, "tie_word_embeddings", False))
    if is_tied_cfg and quant_lm_head is not None and not untie_lm_head:
        raise ValueError(
            f"模型 {model_dir.name} 开启了 tie_word_embeddings=True（lm_head 与 embed_tokens 共享权重），"
            f"直接请求 quant_lm_head={quant_lm_head!r} 会破坏权重共享并额外增加独立 lm_head 显存。"
            f"请传 quant_lm_head=None 保留共享 BF16 权重，或显式传 untie_lm_head=True 解绑并量化。"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    shards = _list_shard_keys(model_dir)
    pending_bias: dict[str, torch.Tensor] = {}
    num_quant_layers = 0
    lm_head_loaded_independently = False

    for shard_path, keys in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in keys:
                grandparent, parent_attr, parent, param_name = _resolve_parent(model, key)
                module_path = key.rsplit(".", 1)[0]
                tensor = f.get_tensor(key).to(device=dev, dtype=dtype)

                is_lm_head = (module_path == "lm_head")
                target_quant = quant_lm_head if is_lm_head else quant

                if isinstance(parent, nn.Linear) and param_name == "weight":
                    if is_lm_head:
                        lm_head_loaded_independently = True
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
                    setattr(parent, param_name, nn.Parameter(tensor, requires_grad=False))

    # 处理共享词表 (tie_word_embeddings=True 时 safetensors 里不含独立的 lm_head.weight)
    is_weight_tied = False
    effective_lm_head_quant: str | None = quant_lm_head if lm_head_loaded_independently else None

    if is_tied_cfg and not lm_head_loaded_independently:
        emb_w = model.model.embed_tokens.weight
        if quant_lm_head is None:
            model.lm_head.weight = emb_w
            is_weight_tied = True
            effective_lm_head_quant = None
        else:
            # 用户已显式传入 untie_lm_head=True：独立量化一份 lm_head
            if quant_lm_head == "int4":
                model.lm_head = Int4QuantLinear.from_weight(
                    emb_w, bias=None, group_size=group_size, backend=int4_backend
                )
            elif quant_lm_head == "int8":
                model.lm_head = Int8QuantLinear.from_weight(emb_w, bias=None)
            num_quant_layers += 1
            is_weight_tied = False
            effective_lm_head_quant = quant_lm_head
            model.config.tie_word_embeddings = False

    _materialize_rotary_emb(model, config, dev)

    assert not pending_bias, f"仍有未绑定的 bias: {list(pending_bias.keys())}"
    leftover_meta = [
        name
        for name, t in list(model.named_parameters()) + list(model.named_buffers())
        if t.device.type == "meta"
    ]
    assert not leftover_meta, f"仍残留 meta 张量: {leftover_meta}"

    # 最终自检：实际 lm_head 类型必须与 effective_lm_head_quant 严格匹配
    if effective_lm_head_quant == "int4":
        assert isinstance(model.lm_head, Int4QuantLinear)
    elif effective_lm_head_quant == "int8":
        assert isinstance(model.lm_head, Int8QuantLinear)
    else:
        assert isinstance(model.lm_head, nn.Linear)

    model.eval()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    weight_mib = model_tensor_bytes(model) / (1024 ** 2)
    stats = LoadStats(
        model_path=str(model_dir),
        quant=quant,
        requested_lm_head_quant=quant_lm_head,
        effective_lm_head_quant=effective_lm_head_quant,
        is_weight_tied=is_weight_tied,
        load_time_s=elapsed,
        weight_mib=weight_mib,
        num_quant_layers=num_quant_layers,
    )
    return model, tokenizer, stats
