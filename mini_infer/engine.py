"""统一推理引擎（v0.2.1）：严格单流边界校验 + 准确 Decode 统计 + Chunked Prefill + StaticInt8KV。"""
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import DynamicCache, StaticCache

from mini_infer.kv_cache import Int8KVCache, StaticInt8KVCache


@dataclass
class GenResult:
    token_ids: list[int]
    ttft_ms: float
    tpot_ms: float | None       # 若 decode_steps == 0（如 max_new_tokens=1 或首词 EOS），返回 None
    decode_tps: float | None
    decode_steps: int
    kv_mib: float
    peak_vram_mib: float


def get_kv_cache_bytes(cache) -> int:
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
    if cache is None:
        return 0
    seq_len = cache.get_seq_length()
    return int(seq_len.item()) if isinstance(seq_len, torch.Tensor) else int(seq_len)


def rollback_cache(cache, new_len: int) -> None:
    if new_len < 0:
        raise ValueError(f"new_len 不能为负数: {new_len}")
    cur_len = get_cache_seq_len(cache)
    if new_len > cur_len:
        raise ValueError(f"无法回滚到更长位置: cur_len={cur_len}, new_len={new_len}")
    if new_len == cur_len:
        return
    cache.crop(-(cur_len - new_len))


class InferenceEngine:
    """轻量级单流推理引擎（当前明确限定 batch_size == 1）。"""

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
        if max_cache_len <= 0:
            raise ValueError(f"max_cache_len 必须是正整数，收到 {max_cache_len}")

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

        self._decode_step_fn = (
            torch.compile(_decode_one, mode=compile_mode, fullgraph=False)
            if compile_decode
            else _decode_one
        )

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
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError(f"当前单流引擎仅支持 shape=(1, S>=1)，收到 {prompt_ids.shape}")
        if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1):
            raise ValueError(f"chunk_size 必须为正整数或 None，收到 {chunk_size!r}")

        seq_len = prompt_ids.shape[1]
        if self.cache_mode == "static_int8":
            cur_len = get_cache_seq_len(cache)
            if cur_len != 0:
                raise ValueError(
                    f"static_int8 prefill 要求空缓存 (seq_len=0)，当前 seq_len={cur_len}"
                )
        if chunk_size is not None and seq_len > chunk_size:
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
        if token_id.shape != (1, 1):
            raise ValueError(f"decode_one 要求 shape=(1, 1)，收到 {token_id.shape}")
        if self.cache_mode == "static":
            cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
            logits = self._decode_step_fn(token_id, cache_pos, cache)
            return logits.clone() if self.compile_decode else logits
        if self.cache_mode == "static_int8":
            expected = get_cache_seq_len(cache)
            if isinstance(pos, bool) or not isinstance(pos, int) or pos != expected:
                raise ValueError(
                    f"static_int8 decode_one 要求连续位置 {expected}，收到 pos={pos!r}"
                )
            cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
            out = self.model(input_ids=token_id, cache_position=cache_pos, cache=cache, use_cache=True)
            return out.logits[:, -1, :]
        out = self.model(input_ids=token_id, cache=cache, use_cache=True)
        return out.logits[:, -1, :]

    @torch.inference_mode()
    def warmup(self, prompt_len: int = 16, decode_steps: int = 4) -> None:
        dummy = torch.ones((1, prompt_len), dtype=torch.long, device=self.device)
        self.generate(dummy, max_new_tokens=max(decode_steps, 2))

    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if temperature == 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits.float() / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = (cum_probs - sorted_probs) >= top_p
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        return torch.multinomial(probs, 1, generator=generator)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
        prefill_chunk_size: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> GenResult:
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError(f"当前单流引擎仅支持 batch_size=1 且长度>=1，收到 shape={prompt_ids.shape}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError(f"max_new_tokens 必须是 >= 1 的整数，收到 {max_new_tokens!r}")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0.0:
            raise ValueError(f"temperature 必须 >= 0.0，收到 {temperature!r}")
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p 必须满足 0 < top_p <= 1.0，收到 {top_p!r}")
        if (
            self.cache_mode in ("static", "static_int8")
            and prompt_ids.shape[1] + max_new_tokens > self.max_cache_len
        ):
            raise ValueError(
                f"prompt({prompt_ids.shape[1]}) + gen({max_new_tokens}) 超出 max_cache_len({self.max_cache_len})"
            )

        gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        cache = self.new_cache()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)

        e0.record()
        logits = self.prefill(prompt_ids, cache, chunk_size=prefill_chunk_size)
        next_token = self._sample_from_logits(logits, temperature, top_p, gen)
        e1.record()

        generated = [next_token]
        if on_token is not None:
            on_token(int(next_token.item()))
        cur_pos = prompt_ids.shape[1]
        steps = 0

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
            logits = self.decode_one(next_token, cur_pos, cache)
            next_token = self._sample_from_logits(logits, temperature, top_p, gen)
            generated.append(next_token)
            if on_token is not None:
                on_token(int(next_token.item()))
            cur_pos += 1
            steps += 1
        e2.record()
        torch.cuda.synchronize()

        ttft_ms = e0.elapsed_time(e1)
        decode_ms = e1.elapsed_time(e2)
        if steps == 0:
            tpot_ms = None
            decode_tps = None
        else:
            tpot_ms = decode_ms / steps
            decode_tps = 1000.0 / tpot_ms if tpot_ms > 0 else None

        kv_mib = get_kv_cache_bytes(cache) / (1024 ** 2)
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        token_ids = torch.cat(generated, dim=1)[0].tolist()

        return GenResult(
            token_ids=token_ids,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            decode_tps=decode_tps,
            decode_steps=steps,
            kv_mib=kv_mib,
            peak_vram_mib=peak_mib,
        )
