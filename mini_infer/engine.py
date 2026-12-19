"""统一推理引擎：支持 Dynamic / Static / Static-INT8 KV Cache、Chunked Prefill 与 torch.compile。"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import DynamicCache, StaticCache

from mini_infer.kv_cache import Int8KVCache, StaticInt8KVCache


@dataclass
class GenResult:
    token_ids: list[int]
    ttft_ms: float
    tpot_ms: float
    decode_tps: float
    kv_mib: float
    peak_vram_mib: float


def get_kv_cache_bytes(cache) -> int:
    """统计 DynamicCache / StaticCache / (Static)Int8KVCache 实际占用的 KV 显存字节数（含 scale 元数据）。"""
    if cache is None:
        return 0
    if hasattr(cache, "layers"):
        tensors = []
        for layer in cache.layers:
            for attr in ("keys", "values", "k_scales", "v_scales"):
                t = getattr(layer, attr, None)
                if t is not None:
                    tensors.append(t)
        return sum(t.numel() * t.element_size() for t in tensors)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return sum(
            t.numel() * t.element_size()
            for t in list(cache.key_cache) + list(cache.value_cache)
        )
    return 0


def get_cache_seq_len(cache) -> int:
    """兼容 transformers 5.x 各类 Cache，返回 Python int 当前有效长度。"""
    if cache is None:
        return 0
    seq_len = cache.get_seq_length()
    return int(seq_len.item()) if isinstance(seq_len, torch.Tensor) else int(seq_len)


def rollback_cache(cache, new_len: int) -> None:
    """将 KV Cache 精确回滚到长度 new_len（供投机采样拒绝草稿后回滚使用）。"""
    cur_len = get_cache_seq_len(cache)
    if new_len > cur_len:
        raise ValueError(f"无法回滚到更长位置: cur_len={cur_len}, new_len={new_len}")
    if new_len == cur_len:
        return
    cache.crop(-(cur_len - new_len))


class InferenceEngine:
    """轻量级统一单流推理引擎。

    支持的缓存模式：
    - cache_mode="dynamic"     : 默认 BF16 DynamicCache
    - cache_mode="static"      : 预分配 BF16 StaticCache（可配合 compile_decode=True 启用 CUDA Graph）
    - cache_mode="int8"        : 动态拼接 INT8 KV Cache（对照基线）
    - cache_mode="static_int8" : 预分配原地写入 INT8 KV Cache（零 torch.cat，长上下文显存 -49%）

    同时内置 `prefill_chunk_size` 参数，支持将长 Prompt 分块预填充并跳过中间 token 的 lm_head 投影。
    """

    def __init__(
        self,
        model: nn.Module,
        cache_mode: str = "static",
        max_cache_len: int = 1024,
        compile_decode: bool = False,
        compile_mode: str = "reduce-overhead",
    ):
        if cache_mode not in ("dynamic", "static", "int8", "static_int8"):
            raise ValueError(f"不支持的 cache_mode: {cache_mode!r}")
        if compile_decode and cache_mode != "static":
            raise ValueError("compile_decode=True 需要配合 cache_mode='static' 以保持静态显存地址")

        self.model = model
        self.cache_mode = cache_mode
        self.max_cache_len = max_cache_len
        self.compile_decode = compile_decode
        self.device = next(model.parameters()).device

        self._static_cache: StaticCache | None = None
        self._static_int8_cache: StaticInt8KVCache | None = None
        if cache_mode == "static":
            self._static_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        elif cache_mode == "static_int8":
            self._static_int8_cache = StaticInt8KVCache(
                num_hidden_layers=model.config.num_hidden_layers,
                max_cache_len=max_cache_len,
            )

        def _decode_one(token_ids: torch.Tensor, cache_position: torch.Tensor, cache):
            out = self.model(
                input_ids=token_ids,
                cache_position=cache_position,
                cache=cache,
                use_cache=True,
            )
            return out.logits[:, -1, :]

        if compile_decode:
            self._decode_step_fn = torch.compile(_decode_one, mode=compile_mode, fullgraph=False)
        else:
            self._decode_step_fn = _decode_one

    def new_cache(self):
        if self.cache_mode == "static":
            assert self._static_cache is not None
            self._static_cache.reset()
            return self._static_cache
        if self.cache_mode == "static_int8":
            assert self._static_int8_cache is not None
            self._static_int8_cache.reset()
            return self._static_int8_cache
        if self.cache_mode == "int8":
            return Int8KVCache(num_hidden_layers=self.model.config.num_hidden_layers)
        return DynamicCache()

    @torch.inference_mode()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        cache,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """执行 Prefill（支持可选 Chunked Prefill 跳过中间 lm_head 投影），返回末位 logits (B, V)。"""
        seq_len = prompt_ids.shape[1]
        if chunk_size is not None and chunk_size > 0 and seq_len > chunk_size:
            last_hidden = None
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                chunk = prompt_ids[:, start:end]
                pos = torch.arange(start, end, dtype=torch.long, device=self.device)
                base_out = self.model.model(
                    input_ids=chunk, cache_position=pos, cache=cache, use_cache=True
                )
                last_hidden = base_out.last_hidden_state[:, -1:, :]
                del base_out
            return self.model.lm_head(last_hidden)[:, 0, :]

        if self.cache_mode in ("static", "static_int8"):
            cache_pos = torch.arange(seq_len, dtype=torch.long, device=self.device)
            out = self.model(
                input_ids=prompt_ids,
                cache_position=cache_pos,
                cache=cache,
                use_cache=True,
            )
        else:
            out = self.model(input_ids=prompt_ids, cache=cache, use_cache=True)
        return out.logits[:, -1, :]

    @torch.inference_mode()
    def decode_one(self, token_id: torch.Tensor, pos: int, cache) -> torch.Tensor:
        """单步 Decode，返回 logits (B, vocab_size)。"""
        if self.cache_mode == "static":
            cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
            logits = self._decode_step_fn(token_id, cache_pos, cache)
            return logits.clone() if self.compile_decode else logits
        if self.cache_mode == "static_int8":
            cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
            out = self.model(input_ids=token_id, cache_position=cache_pos, cache=cache, use_cache=True)
            return out.logits[:, -1, :]
        out = self.model(input_ids=token_id, cache=cache, use_cache=True)
        return out.logits[:, -1, :]

    @torch.inference_mode()
    def warmup(self, prompt_len: int = 16, decode_steps: int = 4) -> None:
        dummy = torch.ones((1, prompt_len), dtype=torch.long, device=self.device)
        self.generate(dummy, max_new_tokens=decode_steps)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
        prefill_chunk_size: int | None = None,
    ) -> GenResult:
        """贪心生成并精确拆分记录 TTFT、TPOT 与峰值显存。"""
        if (
            self.cache_mode in ("static", "static_int8")
            and prompt_ids.shape[1] + max_new_tokens > self.max_cache_len
        ):
            raise ValueError(
                f"prompt({prompt_ids.shape[1]}) + gen({max_new_tokens}) 超出 max_cache_len({self.max_cache_len})"
            )

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        cache = self.new_cache()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)

        e0.record()
        logits = self.prefill(prompt_ids, cache, chunk_size=prefill_chunk_size)
        next_token = logits.argmax(dim=-1, keepdim=True)
        e1.record()

        generated = [next_token]
        cur_pos = prompt_ids.shape[1]
        steps = 0

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
            logits = self.decode_one(next_token, cur_pos, cache)
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            cur_pos += 1
            steps += 1
        e2.record()
        torch.cuda.synchronize()

        ttft_ms = e0.elapsed_time(e1)
        decode_ms = e1.elapsed_time(e2)
        tpot_ms = decode_ms / max(steps, 1)
        decode_tps = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0
        kv_mib = get_kv_cache_bytes(cache) / (1024 ** 2)
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        token_ids = torch.cat(generated, dim=1)[0].tolist()

        return GenResult(
            token_ids=token_ids,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            decode_tps=decode_tps,
            kv_mib=kv_mib,
            peak_vram_mib=peak_mib,
        )
