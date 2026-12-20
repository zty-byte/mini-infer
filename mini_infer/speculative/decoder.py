"""Stage 3 / Stage 4 (v0.2.1): Speculative Decoding 引擎。

v0.2.1 加固内容：
1. 严格参数边界校验：max_new_tokens >= 1、batch_size == 1、temperature >= 0、0 < top_p <= 1、
   gamma_levels 非空正整数；当 decode_tokens == 0（如 max_new_tokens=1 或首词 EOS）时
   tpot_ms / decode_tps 返回 None，杜绝 20 万 tok/s 失真统计；
2. 向量化 Rejection Sampling（rejection_sample_batch）：对 (K+1, V) 批量做 Softmax/Top-p、
   批量生成 K 个均匀随机数并定位首个拒绝点，减少随 K 增长的 CPU-GPU 同步次数。
"""
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, StaticCache

from mini_infer.engine import get_kv_cache_bytes, rollback_cache


@dataclass
class SpeculativeResult:
    token_ids: list[int]
    ttft_ms: float
    decode_ms: float
    tpot_ms: float | None
    decode_tps: float | None
    decode_tokens: int
    num_rounds: int
    total_draft_tokens: int
    total_accepted_draft: int
    acceptance_rate: float
    mean_tokens_per_round: float
    avg_gamma: float
    peak_vram_mib: float
    kv_mib: float


def logits_to_probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    """将 (..., V) logits 批量转为浮点采样分布（支持 1D 或 2D (K+1, V) 批量输入）。"""
    scaled = logits.float() / temperature
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) >= top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
    return probs


def rejection_sample_batch(
    draft_ids_1d: torch.Tensor,
    draft_probs_2d: torch.Tensor,
    target_probs_2d: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """向量化 Rejection Sampling 核函数。

    参数:
        draft_ids_1d   : (k,) long 张量，k 个草稿 token ID
        draft_probs_2d : (k, V) float32 张量，Draft 对应 k 步概率分布 q_0..q_{k-1}
        target_probs_2d: (k + 1, V) float32 张量，Target 对应 k+1 步概率分布 p_0..p_k
    返回:
        (n_accepted, next_token_id)
    """
    k = draft_ids_1d.shape[0]
    device = target_probs_2d.device
    row_idx = torch.arange(k, device=device)

    # 将逐候选 token 的拒绝判定向量化，减少随 K 增长的 CPU-GPU 同步次数
    p_x = target_probs_2d[row_idx, draft_ids_1d]
    q_x = draft_probs_2d[row_idx, draft_ids_1d]
    u = torch.rand(k, device=device, generator=generator)
    rejected = (u * q_x > p_x).nonzero(as_tuple=False)

    if rejected.numel() == 0:
        next_tok_id = torch.multinomial(target_probs_2d[k], 1, generator=generator).item()
        return k, next_tok_id

    first_rej = int(rejected[0].item())
    residual = (target_probs_2d[first_rej] - draft_probs_2d[first_rej]).clamp(min=0.0)
    res_sum = residual.sum()
    if res_sum.item() > 1e-12:
        residual = residual / res_sum
    else:
        residual = target_probs_2d[first_rej]
    next_tok_id = torch.multinomial(residual, 1, generator=generator).item()
    return first_rej, next_tok_id


def rejection_sample_step(
    draft_token_ids: list[int],
    draft_probs: list[torch.Tensor],
    target_probs: list[torch.Tensor],
    bonus_target_prob: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """兼容旧列表签名的薄封装，内部直接调用向量化 rejection_sample_batch。"""
    device = bonus_target_prob.device
    draft_ids_1d = torch.tensor(draft_token_ids, dtype=torch.long, device=device)
    draft_probs_2d = torch.stack(draft_probs, dim=0)
    target_probs_2d = torch.stack(target_probs + [bonus_target_prob], dim=0)
    return rejection_sample_batch(draft_ids_1d, draft_probs_2d, target_probs_2d, generator=generator)


def verify_tokenizer_compatibility(draft_tokenizer, target_tokenizer) -> int:
    if draft_tokenizer is None or target_tokenizer is None:
        return 0
    v_draft = draft_tokenizer.get_vocab()
    v_target = target_tokenizer.get_vocab()
    if v_draft != v_target:
        raise ValueError(
            f"Draft 与 Target 的 tokenizer 词表映射不一致！"
            f"(len_draft={len(v_draft)}, len_target={len(v_target)})"
        )
    return len(v_target)


class SpeculativeDecoder:
    """Draft + Target 联合投机采样解码器（支持跨词表对齐、双端编译与自适应 gamma）。"""

    def __init__(
        self,
        draft_model: nn.Module,
        target_model: nn.Module,
        max_cache_len: int = 1024,
        draft_cache_mode: str = "static",
        target_cache_mode: str = "static",
        compile_draft: bool = True,
        compile_target_verify: bool = False,
        compile_mode: str = "reduce-overhead",
        draft_tokenizer=None,
        target_tokenizer=None,
        valid_vocab_size: int | None = None,
    ):
        if draft_cache_mode not in ("dynamic", "static"):
            raise ValueError(f"不支持的 draft_cache_mode: {draft_cache_mode!r}")
        if target_cache_mode not in ("dynamic", "static"):
            raise ValueError(f"不支持的 target_cache_mode: {target_cache_mode!r}")
        if max_cache_len <= 0:
            raise ValueError(f"max_cache_len 必须为正整数，收到 {max_cache_len}")

        self.draft_model = draft_model
        self.target_model = target_model
        self.max_cache_len = max_cache_len
        self.draft_cache_mode = draft_cache_mode
        self.target_cache_mode = target_cache_mode
        self.compile_draft = compile_draft and (draft_cache_mode == "static")
        self.compile_target_verify = compile_target_verify and (target_cache_mode == "static")
        self.compile_mode = compile_mode
        self.device = next(target_model.parameters()).device

        tok_valid = verify_tokenizer_compatibility(draft_tokenizer, target_tokenizer)
        if valid_vocab_size is None and tok_valid > 0:
            valid_vocab_size = tok_valid

        self.draft_vocab_size = int(draft_model.config.vocab_size)
        self.target_vocab_size = int(target_model.config.vocab_size)
        self.shared_vocab_size = min(self.draft_vocab_size, self.target_vocab_size)
        self.valid_vocab_size = (
            min(int(valid_vocab_size), self.shared_vocab_size)
            if valid_vocab_size is not None
            else self.shared_vocab_size
        )

        self._draft_static_cache = (
            StaticCache(config=draft_model.config, max_cache_len=max_cache_len)
            if draft_cache_mode == "static"
            else None
        )
        self._target_static_cache = (
            StaticCache(config=target_model.config, max_cache_len=max_cache_len)
            if target_cache_mode == "static"
            else None
        )

        def _draft_step(token_id: torch.Tensor, cache_position: torch.Tensor, cache):
            out = self.draft_model(
                input_ids=token_id,
                cache_position=cache_position,
                cache=cache,
                use_cache=True,
            )
            return out.logits[:, -1, :]

        self._draft_step_fn = (
            torch.compile(_draft_step, mode=compile_mode, fullgraph=False)
            if self.compile_draft
            else _draft_step
        )
        self._compiled_target_verify: dict[int, object] = {}

    def _align_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] > self.shared_vocab_size:
            logits = logits[..., : self.shared_vocab_size]
        if self.valid_vocab_size < self.shared_vocab_size:
            logits = logits.clone()
            logits[..., self.valid_vocab_size :] = float("-inf")
        return logits

    def _get_target_verify_fn(self, width: int):
        if width not in self._compiled_target_verify:
            def _verify_fixed(verify_ids: torch.Tensor, cache_position: torch.Tensor, cache):
                out = self.target_model(
                    input_ids=verify_ids,
                    cache_position=cache_position,
                    cache=cache,
                    use_cache=True,
                )
                return out.logits

            self._compiled_target_verify[width] = torch.compile(
                _verify_fixed, mode=self.compile_mode, fullgraph=False
            )
        return self._compiled_target_verify[width]

    def _new_draft_cache(self):
        if self.draft_cache_mode == "static":
            assert self._draft_static_cache is not None
            self._draft_static_cache.reset()
            return self._draft_static_cache
        return DynamicCache()

    def _new_target_cache(self):
        if self.target_cache_mode == "static":
            assert self._target_static_cache is not None
            self._target_static_cache.reset()
            return self._target_static_cache
        return DynamicCache()

    @torch.inference_mode()
    def _draft_one(self, token_id: torch.Tensor, pos: int, cache) -> torch.Tensor:
        if self.draft_cache_mode == "static":
            cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
            logits = self._draft_step_fn(token_id, cache_pos, cache)
            logits = logits.clone() if self.compile_draft else logits
        else:
            out = self.draft_model(input_ids=token_id, cache=cache, use_cache=True)
            logits = out.logits[:, -1, :]
        return self._align_logits(logits)

    @torch.inference_mode()
    def _prefill_model(self, model: nn.Module, prompt_ids: torch.Tensor, cache, mode: str) -> torch.Tensor:
        if mode == "static":
            cache_pos = torch.arange(prompt_ids.shape[1], dtype=torch.long, device=self.device)
            out = model(input_ids=prompt_ids, cache_position=cache_pos, cache=cache, use_cache=True)
        else:
            out = model(input_ids=prompt_ids, cache=cache, use_cache=True)
        return self._align_logits(out.logits[:, -1, :])

    @torch.inference_mode()
    def _verify_target(
        self, verify_ids: torch.Tensor, start_pos: int, cache, use_compiled: bool
    ) -> torch.Tensor:
        k_plus_1 = verify_ids.shape[1]
        if self.target_cache_mode == "static":
            cache_pos = torch.arange(start_pos, start_pos + k_plus_1, dtype=torch.long, device=self.device)
            if use_compiled and self.compile_target_verify:
                fn = self._get_target_verify_fn(k_plus_1)
                logits = fn(verify_ids, cache_pos, cache).clone()
            else:
                out = self.target_model(
                    input_ids=verify_ids, cache_position=cache_pos, cache=cache, use_cache=True
                )
                logits = out.logits
        else:
            out = self.target_model(input_ids=verify_ids, cache=cache, use_cache=True)
            logits = out.logits
        return self._align_logits(logits)

    @torch.inference_mode()
    def warmup(self, prompt_len: int = 16, gamma: int = 5, gamma_levels: tuple[int, ...] | None = None) -> None:
        dummy = torch.ones((1, prompt_len), dtype=torch.long, device=self.device)
        levels = gamma_levels if gamma_levels is not None else (gamma,)
        for g in levels:
            self.generate(dummy, max_new_tokens=g * 2 + 2, gamma=g, temperature=0.0)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        gamma: int = 5,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        adaptive_gamma: bool = False,
        gamma_levels: tuple[int, ...] = (1, 2, 3, 5),
        ema_decay: float = 0.6,
        up_threshold: float = 0.68,
        down_threshold: float = 0.42,
        on_token: Callable[[int], None] | None = None,
    ) -> SpeculativeResult:
        # 严格参数边界校验
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError(f"当前投机解码仅支持 shape=(1, S>=1)，收到 {prompt_ids.shape}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError(f"max_new_tokens 必须是 >= 1 的整数，收到 {max_new_tokens!r}")
        if isinstance(gamma, bool) or not isinstance(gamma, int) or gamma < 1:
            raise ValueError(f"gamma 必须是 >= 1 的整数，收到 {gamma!r}")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0.0:
            raise ValueError(f"temperature 必须 >= 0.0，收到 {temperature!r}")
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p 必须满足 0 < top_p <= 1.0，收到 {top_p!r}")

        if adaptive_gamma:
            if not gamma_levels or any(
                isinstance(g, bool) or not isinstance(g, int) or g < 1 for g in gamma_levels
            ):
                raise ValueError(f"gamma_levels 必须为非空正整数序列，收到 {gamma_levels!r}")
            if not (0.0 <= ema_decay < 1.0):
                raise ValueError(f"ema_decay 必须在 [0, 1) 内，收到 {ema_decay!r}")
            if not (0.0 <= down_threshold <= up_threshold <= 1.0):
                raise ValueError(
                    f"必须满足 0 <= down_threshold <= up_threshold <= 1，收到 {down_threshold}, {up_threshold}"
                )
            sorted_levels = tuple(sorted(set(gamma_levels)))
        else:
            sorted_levels = (gamma,)

        max_possible_g = max(sorted_levels) if adaptive_gamma else gamma
        if prompt_ids.shape[1] + max_new_tokens + max_possible_g + 1 > self.max_cache_len and (
            self.draft_cache_mode == "static" or self.target_cache_mode == "static"
        ):
            raise ValueError(
                f"序列可能超出 max_cache_len={self.max_cache_len}，请调大 max_cache_len"
            )

        gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        draft_cache = self._new_draft_cache()
        target_cache = self._new_target_cache()

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)

        # 1. 双模型 Prefill
        e0.record()
        _ = self._prefill_model(self.draft_model, prompt_ids, draft_cache, self.draft_cache_mode)
        t_logits0 = self._prefill_model(self.target_model, prompt_ids, target_cache, self.target_cache_mode)
        if temperature == 0.0:
            last_token = t_logits0.argmax(dim=-1, keepdim=True)
        else:
            p0 = logits_to_probs(t_logits0[0], temperature, top_p)
            last_token = torch.multinomial(p0, 1, generator=gen).view(1, 1)
        e1.record()

        first_tok_id = int(last_token.item())
        generated: list[int] = [first_tok_id]
        if on_token is not None:
            on_token(first_tok_id)
        cache_len = prompt_ids.shape[1]

        num_rounds = 0
        total_draft = 0
        total_accepted_draft = 0
        gamma_sum = 0

        if adaptive_gamma:
            level_idx = min(range(len(sorted_levels)), key=lambda idx: abs(sorted_levels[idx] - gamma))
            cur_gamma = sorted_levels[level_idx]
        else:
            level_idx = 0
            cur_gamma = gamma
        ema_alpha = 0.60

        # 2. Speculative Decode 主循环
        while len(generated) < max_new_tokens:
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break

            remaining = max_new_tokens - len(generated)
            k = min(cur_gamma, remaining)
            num_rounds += 1
            total_draft += k
            gamma_sum += k

            draft_tokens: list[torch.Tensor] = []
            draft_probs: list[torch.Tensor] = []
            d_in = last_token
            for i in range(k):
                d_logits = self._draft_one(d_in, cache_len + i, draft_cache)
                if temperature == 0.0:
                    d_tok = d_logits.argmax(dim=-1, keepdim=True)
                else:
                    q_i = logits_to_probs(d_logits[0], temperature, top_p)
                    d_tok = torch.multinomial(q_i, 1, generator=gen).view(1, 1)
                    draft_probs.append(q_i)
                draft_tokens.append(d_tok)
                d_in = d_tok

            verify_ids = torch.cat([last_token] + draft_tokens, dim=1)
            use_compiled = (k == cur_gamma) and ((not adaptive_gamma) or (k in sorted_levels))
            target_logits = self._verify_target(
                verify_ids, cache_len, target_cache, use_compiled=use_compiled
            )[0]

            draft_ids_1d = torch.cat(draft_tokens, dim=1)[0]
            if temperature == 0.0:
                target_preds = target_logits.argmax(dim=-1)
                mismatch = (draft_ids_1d != target_preds[:k]).nonzero(as_tuple=False)
                if mismatch.numel() == 0:
                    n_accepted = k
                    next_tok_id = target_preds[k].item()
                else:
                    n_accepted = int(mismatch[0].item())
                    next_tok_id = target_preds[n_accepted].item()
            else:
                # 向量化批量概率计算与 Rejection Sampling
                target_probs_2d = logits_to_probs(target_logits, temperature, top_p)  # (k+1, V)
                draft_probs_2d = torch.stack(draft_probs, dim=0)                      # (k, V)
                n_accepted, next_tok_id = rejection_sample_batch(
                    draft_ids_1d, draft_probs_2d, target_probs_2d, generator=gen
                )

            total_accepted_draft += n_accepted

            if adaptive_gamma:
                round_alpha = n_accepted / max(k, 1)
                ema_alpha = ema_decay * ema_alpha + (1.0 - ema_decay) * round_alpha
                if ema_alpha >= up_threshold and level_idx < len(sorted_levels) - 1:
                    level_idx += 1
                    cur_gamma = sorted_levels[level_idx]
                elif ema_alpha <= down_threshold and level_idx > 0:
                    level_idx -= 1
                    cur_gamma = sorted_levels[level_idx]

            round_tokens = [draft_tokens[i].item() for i in range(n_accepted)] + [next_tok_id]
            for tid in round_tokens:
                generated.append(tid)
                if on_token is not None:
                    on_token(tid)
                if len(generated) >= max_new_tokens or (eos_token_id is not None and tid == eos_token_id):
                    break

            if len(generated) >= max_new_tokens or (eos_token_id is not None and generated[-1] == eos_token_id):
                break

            new_cache_len = cache_len + n_accepted + 1
            if n_accepted == k:
                _ = self._draft_one(draft_tokens[-1], cache_len + k, draft_cache)
            else:
                rollback_cache(target_cache, new_cache_len)
                rollback_cache(draft_cache, new_cache_len)

            cache_len = new_cache_len
            last_token = torch.tensor([[next_tok_id]], dtype=torch.long, device=self.device)

        e2.record()
        torch.cuda.synchronize()

        ttft_ms = e0.elapsed_time(e1)
        decode_ms = e1.elapsed_time(e2)
        decode_tokens = len(generated) - 1
        if decode_tokens <= 0:
            tpot_ms = None
            decode_tps = None
            acc_rate = 0.0
            mean_per_round = 0.0
            avg_gamma = 0.0
        else:
            tpot_ms = decode_ms / decode_tokens
            decode_tps = 1000.0 / tpot_ms if tpot_ms > 0 else None
            acc_rate = total_accepted_draft / max(total_draft, 1)
            mean_per_round = decode_tokens / max(num_rounds, 1)
            avg_gamma = gamma_sum / max(num_rounds, 1)

        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        kv_mib = (get_kv_cache_bytes(draft_cache) + get_kv_cache_bytes(target_cache)) / (1024 ** 2)

        return SpeculativeResult(
            token_ids=generated,
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
            tpot_ms=tpot_ms,
            decode_tps=decode_tps,
            decode_tokens=decode_tokens,
            num_rounds=num_rounds,
            total_draft_tokens=total_draft,
            total_accepted_draft=total_accepted_draft,
            acceptance_rate=acc_rate,
            mean_tokens_per_round=mean_per_round,
            avg_gamma=avg_gamma,
            peak_vram_mib=peak_mib,
            kv_mib=kv_mib,
        )
