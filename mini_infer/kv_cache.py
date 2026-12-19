"""Stage 2.3 / Stage 4: Per-Token-Head 对称 INT8 KV Cache（支持 Dynamic 与 Static 预分配原地写入）。

提供两种实现以供对照：
1. Int8KVCache (Dynamic): 每次追加执行 torch.cat（用于对照组）；
2. StaticInt8KVCache (推荐): 首次写入时按 max_cache_len 一次性预分配固定显存，
   后续每步原地切片写入（零 torch.cat 内存重分配与历史拷贝），O(1) 时间完成 crop(-n) 回滚。
"""
import torch
from transformers.cache_utils import Cache, DynamicLayer


def _quant_int8_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_f = x.float()
    scale = (x_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = (x_f / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.to(x.dtype)


class Int8KVLayer(DynamicLayer):
    """动态拼接版单层 INT8 KV Cache（每步 torch.cat，作为消融对照基线）。"""

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.orig_dtype = key_states.dtype
        self.keys = torch.empty(0, dtype=torch.int8, device=self.device)
        self.values = torch.empty(0, dtype=torch.int8, device=self.device)
        self.k_scales = torch.empty(0, dtype=self.orig_dtype, device=self.device)
        self.v_scales = torch.empty(0, dtype=self.orig_dtype, device=self.device)
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        qk, sk = _quant_int8_per_token(key_states)
        qv, sv = _quant_int8_per_token(value_states)

        if self.keys.numel() == 0:
            self.keys, self.k_scales = qk, sk
            self.values, self.v_scales = qv, sv
        else:
            self.keys = torch.cat([self.keys, qk], dim=-2)
            self.k_scales = torch.cat([self.k_scales, sk], dim=-2)
            self.values = torch.cat([self.values, qv], dim=-2)
            self.v_scales = torch.cat([self.v_scales, sv], dim=-2)

        k_deq = self.keys.to(self.orig_dtype) * self.k_scales
        v_deq = self.values.to(self.orig_dtype) * self.v_scales
        return k_deq, v_deq

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(f"请传负整数表示回退步数，收到 {tokens_to_remove}")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        cut = -abs(tokens_to_remove)
        self.keys = self.keys[..., :cut, :]
        self.k_scales = self.k_scales[..., :cut, :]
        self.values = self.values[..., :cut, :]
        self.v_scales = self.v_scales[..., :cut, :]

    def reset(self) -> None:
        self.keys = self.values = self.k_scales = self.v_scales = None
        self.is_initialized = False
        super().reset()


class Int8KVCache(Cache):
    """动态版全模型 INT8 KV Cache。"""

    def __init__(self, num_hidden_layers: int):
        super().__init__(layers=[Int8KVLayer() for _ in range(num_hidden_layers)])


class StaticInt8KVLayer(DynamicLayer):
    """预分配原地写入版单层 INT8 KV Cache（零 torch.cat 拷贝 + O(1) 回滚）。"""

    def __init__(self, max_cache_len: int):
        super().__init__()
        self.max_cache_len = max_cache_len
        self.seq_len = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        bsz, n_kv_heads, _, head_dim = key_states.shape
        self.device = key_states.device
        self.orig_dtype = key_states.dtype
        self.keys = torch.empty(
            (bsz, n_kv_heads, self.max_cache_len, head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        self.values = torch.empty(
            (bsz, n_kv_heads, self.max_cache_len, head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        self.k_scales = torch.empty(
            (bsz, n_kv_heads, self.max_cache_len, 1),
            dtype=self.orig_dtype,
            device=self.device,
        )
        self.v_scales = torch.empty(
            (bsz, n_kv_heads, self.max_cache_len, 1),
            dtype=self.orig_dtype,
            device=self.device,
        )
        self.seq_len = 0
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        qk, sk = _quant_int8_per_token(key_states)
        qv, sv = _quant_int8_per_token(value_states)
        n_new = qk.shape[-2]

        cache_position = kwargs.get("cache_position", None)
        if cache_position is None and args and isinstance(args[0], dict):
            cache_position = args[0].get("cache_position", None)
        if cache_position is not None:
            start = int(cache_position[0].item())
            end = start + n_new
        else:
            start = self.seq_len
            end = start + n_new

        if end > self.max_cache_len:
            raise ValueError(
                f"StaticInt8KVLayer 越界: 写入 [{start}, {end}) 超出 max_cache_len={self.max_cache_len}"
            )

        # 原地写入预分配缓冲区（零内存重分配、零历史数据搬运）
        self.keys[:, :, start:end, :].copy_(qk)
        self.k_scales[:, :, start:end, :].copy_(sk)
        self.values[:, :, start:end, :].copy_(qv)
        self.v_scales[:, :, start:end, :].copy_(sv)
        self.seq_len = max(self.seq_len, end)

        k_deq = self.keys[:, :, : self.seq_len, :].to(self.orig_dtype) * self.k_scales[:, :, : self.seq_len, :]
        v_deq = self.values[:, :, : self.seq_len, :].to(self.orig_dtype) * self.v_scales[:, :, : self.seq_len, :]
        return k_deq, v_deq

    def get_seq_length(self) -> int:
        return self.seq_len if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(f"请传负整数表示回退步数，收到 {tokens_to_remove}")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        self.seq_len = max(0, self.seq_len - abs(tokens_to_remove))

    def reset(self) -> None:
        self.seq_len = 0


class StaticInt8KVCache(Cache):
    """预分配原地写入版全模型 INT8 KV Cache（支持直接复用于多轮请求与 O(1) 回滚）。"""

    def __init__(self, num_hidden_layers: int, max_cache_len: int):
        self.max_cache_len = max_cache_len
        super().__init__(
            layers=[StaticInt8KVLayer(max_cache_len=max_cache_len) for _ in range(num_hidden_layers)]
        )
