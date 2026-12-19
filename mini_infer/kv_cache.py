"""Stage 2.3 / Stage 4 (v0.2.1): Per-Token-Head 对称 INT8 KV Cache。

v0.2.1 边界加固（StaticInt8KVLayer）：
- 严格禁止不连续/跳格/负数 cache_position 写入，彻底杜绝跨请求读取上一轮残留脏数据；
- 校验 batch_size / num_kv_heads / head_dim 与初始化形状一致；
- 校验 crop(-n) 回退步数不得超过当前有效长度 self.seq_len。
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
        n_remove = abs(tokens_to_remove)
        cur = self.get_seq_length()
        if n_remove > cur:
            raise ValueError(f"回退步数 {n_remove} 超出当前缓存长度 {cur}")
        if n_remove == cur:
            self.keys = self.keys[..., :0, :]
            self.k_scales = self.k_scales[..., :0, :]
            self.values = self.values[..., :0, :]
            self.v_scales = self.v_scales[..., :0, :]
        else:
            self.keys = self.keys[..., :-n_remove, :]
            self.k_scales = self.k_scales[..., :-n_remove, :]
            self.values = self.values[..., :-n_remove, :]
            self.v_scales = self.v_scales[..., :-n_remove, :]

    def reset(self) -> None:
        self.keys = self.values = self.k_scales = self.v_scales = None
        self.is_initialized = False
        super().reset()


class Int8KVCache(Cache):
    """动态版全模型 INT8 KV Cache。"""

    def __init__(self, num_hidden_layers: int):
        super().__init__(layers=[Int8KVLayer() for _ in range(num_hidden_layers)])


class StaticInt8KVLayer(DynamicLayer):
    """预分配原地写入版单层 INT8 KV Cache（零 torch.cat + 严格连续写入校验 + O(1) 回滚）。"""

    def __init__(self, max_cache_len: int):
        super().__init__()
        if not isinstance(max_cache_len, int) or isinstance(max_cache_len, bool) or max_cache_len <= 0:
            raise ValueError(f"max_cache_len 必须是正整数，收到 {max_cache_len!r}")
        self.max_cache_len = max_cache_len
        self.seq_len = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        bsz, n_kv_heads, _, head_dim = key_states.shape
        self.device = key_states.device
        self.orig_dtype = key_states.dtype
        self.batch_size_init = bsz
        self.num_kv_heads_init = n_kv_heads
        self.head_dim_init = head_dim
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
        if key_states.ndim != 4 or value_states.shape != key_states.shape:
            raise ValueError(
                f"key/value 必须同为 4D 张量，收到 K={key_states.shape}, V={value_states.shape}"
            )
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            bsz, n_kv_heads, _, head_dim = key_states.shape
            if (bsz, n_kv_heads, head_dim) != (
                self.batch_size_init,
                self.num_kv_heads_init,
                self.head_dim_init,
            ):
                raise ValueError(
                    f"输入形状 (B={bsz}, H_kv={n_kv_heads}, D={head_dim}) 与缓存初始化形状 "
                    f"({self.batch_size_init}, {self.num_kv_heads_init}, {self.head_dim_init}) 不匹配"
                )

        n_new = key_states.shape[-2]
        cache_position = kwargs.get("cache_position", None)
        if cache_position is None and args and isinstance(args[0], dict):
            cache_position = args[0].get("cache_position", None)

        if cache_position is not None:
            if cache_position.ndim != 1 or cache_position.numel() != n_new:
                raise ValueError(
                    f"cache_position 必须为长度 {n_new} 的 1D 张量，收到 shape={cache_position.shape}"
                )
            start = int(cache_position[0].item())
            if start < 0:
                raise ValueError(f"cache_position 不能包含负数: start={start}")
            expected = torch.arange(start, start + n_new, dtype=cache_position.dtype, device=cache_position.device)
            if not torch.equal(cache_position, expected):
                raise ValueError(f"StaticInt8KVLayer 仅支持连续 cache_position，收到 {cache_position.tolist()}")
            if start != self.seq_len:
                raise ValueError(
                    f"StaticInt8KVLayer 要求严格连续追加以防止读取残留脏数据: "
                    f"期望起始位置 {self.seq_len}，收到 {start}"
                )
            end = start + n_new
        else:
            start = self.seq_len
            end = start + n_new

        if end > self.max_cache_len:
            raise ValueError(
                f"StaticInt8KVLayer 越界: 写入 [{start}, {end}) 超出 max_cache_len={self.max_cache_len}"
            )

        qk, sk = _quant_int8_per_token(key_states)
        qv, sv = _quant_int8_per_token(value_states)

        self.keys[:, :, start:end, :].copy_(qk)
        self.k_scales[:, :, start:end, :].copy_(sk)
        self.values[:, :, start:end, :].copy_(qv)
        self.v_scales[:, :, start:end, :].copy_(sv)
        self.seq_len = end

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
        n_remove = abs(tokens_to_remove)
        if n_remove > self.seq_len:
            raise ValueError(f"回退步数 {n_remove} 超出当前有效长度 {self.seq_len}")
        self.seq_len -= n_remove

    def reset(self) -> None:
        self.seq_len = 0


class StaticInt8KVCache(Cache):
    """预分配原地写入版全模型 INT8 KV Cache（严格连续追加 + O(1) 回滚）。"""

    def __init__(self, num_hidden_layers: int, max_cache_len: int):
        self.max_cache_len = max_cache_len
        super().__init__(
            layers=[StaticInt8KVLayer(max_cache_len=max_cache_len) for _ in range(num_hidden_layers)]
        )
