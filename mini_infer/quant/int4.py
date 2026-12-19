"""Stage 2.2: Group-wise Asymmetric INT4 Weight-Only Quantization.

支持两种后端：
1. backend="pytorch" : 纯 PyTorch uint8 位打包（2 个 4-bit 打包进 1 字节）+ 显式反量化，
                       跨 CPU/GPU 可读性强，适合作为数学参考实现。
2. backend="tinygemm": PyTorch 原生 CUDA 融合算子 `torch.ops.aten._weight_int4pack_mm`，
                       在片上寄存器内完成 INT4 解包与矩阵乘（无中间 BF16 权重写回 HBM），
                       在 RTX 5060 上 M=1 GEMV 可达 ~4x 加速，且零第三方依赖。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _supports_tinygemm(
    out_features: int, in_features: int, group_size: int, device: torch.device
) -> bool:
    return (
        device.type == "cuda"
        and hasattr(torch.ops.aten, "_convert_weight_to_int4pack")
        and hasattr(torch.ops.aten, "_weight_int4pack_mm")
        and group_size in (32, 64, 128, 256)
        and out_features % 8 == 0
        and in_features % 64 == 0
    )


def quantize_weight_int4(
    weight: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 2D 权重 (O, I) 按 group_size 分组量化为非对称 [0, 15] uint8。

    返回:
        q_int : (O, I) uint8，每个元素取值 [0, 15]
        scales: (O, I // group_size) float32，每组缩放因子
        w_min : (O, I // group_size) float32，每组最小值
    """
    w = weight.detach().float()
    out_features, in_features = w.shape
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size 必须是正偶数，收到 {group_size}")
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) 必须能被 group_size ({group_size}) 整除"
        )
    n_groups = in_features // group_size
    w_grouped = w.view(out_features, n_groups, group_size)
    w_min = w_grouped.amin(dim=-1, keepdim=True)
    w_max = w_grouped.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-8)
    q_int = ((w_grouped - w_min) / scales).round().clamp(0, 15).to(torch.uint8)
    return (
        q_int.view(out_features, in_features),
        scales.squeeze(-1),
        w_min.squeeze(-1),
    )


class Int4QuantLinear(nn.Module):
    """Group-wise 非对称 INT4 权重量化线性层（支持 pytorch / tinygemm 双后端）。"""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        group_size: int,
        backend: str,
        packed_weight: torch.Tensor,
        scales: torch.Tensor | None = None,
        zeros: torch.Tensor | None = None,
        scales_and_zeros: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if backend not in ("pytorch", "tinygemm"):
            raise ValueError(f"不支持的 INT4 backend: {backend!r}")
        if in_features % group_size != 0:
            raise ValueError(f"in_features ({in_features}) 必须能被 group_size ({group_size}) 整除")

        self.out_features = out_features
        self.in_features = in_features
        self.group_size = group_size
        self.n_groups = in_features // group_size
        self.backend = backend

        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        self.register_buffer("scales_and_zeros", scales_and_zeros)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
        backend: str = "auto",
        inner_k_tiles: int = 8,
    ) -> "Int4QuantLinear":
        """直接从权重张量构建 Int4QuantLinear（可供流式加载器逐层调用，无需先建 nn.Linear）。"""
        out_features, in_features = weight.shape
        device = weight.device

        if backend == "auto":
            resolved_backend = (
                "tinygemm"
                if _supports_tinygemm(out_features, in_features, group_size, device)
                else "pytorch"
            )
        else:
            resolved_backend = backend

        q_int, scales_f32, w_min_f32 = quantize_weight_int4(weight, group_size=group_size)
        bias_buf = bias.detach().clone() if bias is not None else None

        if resolved_backend == "tinygemm":
            if not _supports_tinygemm(out_features, in_features, group_size, device):
                raise ValueError(
                    f"tinygemm 后端要求 CUDA 张量且 O%8==0, I%64==0, gs in (32,64,128,256)，"
                    f"收到 device={device}, shape=({out_features}, {in_features}), gs={group_size}"
                )
            # PyTorch CUDA tinygemm 位序：偶数索引在高 4 位，奇数索引在低 4 位
            packed_u8 = ((q_int[:, 0::2] << 4) | q_int[:, 1::2]).contiguous()
            packed_weight = torch.ops.aten._convert_weight_to_int4pack(
                packed_u8, inner_k_tiles
            )
            # tinygemm 反量化公式：w = (q - 8) * scale + mid_point，故 mid_point = w_min + 8 * scale
            # scales_and_zeros 布局为 (K // group_size, N, 2) in bfloat16
            mid_point = w_min_f32 + 8.0 * scales_f32
            scales_and_zeros = (
                torch.stack((scales_f32.T, mid_point.T), dim=-1)
                .to(torch.bfloat16)
                .contiguous()
            )
            if bias_buf is not None:
                bias_buf = bias_buf.to(torch.bfloat16)
            return cls(
                out_features=out_features,
                in_features=in_features,
                group_size=group_size,
                backend="tinygemm",
                packed_weight=packed_weight,
                scales_and_zeros=scales_and_zeros,
                bias=bias_buf,
            )

        # 纯 PyTorch 参考后端：偶数位放低 4 bit，奇数位放高 4 bit
        packed_weight = (q_int[:, 0::2] | (q_int[:, 1::2] << 4)).contiguous()
        meta_dtype = (
            weight.dtype
            if weight.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        scales = scales_f32.to(meta_dtype).contiguous()
        zeros = w_min_f32.to(meta_dtype).contiguous()
        return cls(
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
            backend="pytorch",
            packed_weight=packed_weight,
            scales=scales,
            zeros=zeros,
            bias=bias_buf,
        )

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        backend: str = "auto",
        inner_k_tiles: int = 8,
    ) -> "Int4QuantLinear":
        return cls.from_weight(
            linear.weight,
            linear.bias,
            group_size=group_size,
            backend=backend,
            inner_k_tiles=inner_k_tiles,
        )

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        """纯 PyTorch 后端反量化为 (out_features, in_features)。"""
        if self.backend != "pytorch":
            raise RuntimeError("tinygemm 后端在融合算子内实时反量化，不调用 dequantize()")
        q_low = self.packed_weight & 0x0F
        q_high = (self.packed_weight >> 4) & 0x0F
        q = torch.stack((q_low, q_high), dim=-1).view(
            self.out_features, self.n_groups, self.group_size
        )
        w = (
            q.to(dtype) * self.scales.to(dtype).unsqueeze(-1)
            + self.zeros.to(dtype).unsqueeze(-1)
        )
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "tinygemm":
            orig_shape = x.shape
            orig_dtype = x.dtype
            x_2d = x.reshape(-1, self.in_features)
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            x_2d = x_2d.contiguous()
            out = torch.ops.aten._weight_int4pack_mm(
                x_2d, self.packed_weight, self.group_size, self.scales_and_zeros
            )
            if self.bias is not None:
                out = out + self.bias
            out = out.view(*orig_shape[:-1], self.out_features)
            return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        w = self.dequantize(x.dtype)
        bias = (
            self.bias.to(x.dtype)
            if self.bias is not None and self.bias.dtype != x.dtype
            else self.bias
        )
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"group_size={self.group_size}, "
            f"bias={self.bias is not None}, backend={self.backend}"
        )


def quantize_model_int4(
    model: nn.Module,
    group_size: int = 128,
    backend: str = "auto",
    skip_names: tuple[str, ...] = ("lm_head",),
    inner_k_tiles: int = 8,
) -> nn.Module:
    """递归将模型中不在 skip_names 内的 nn.Linear 原地替换为 Int4QuantLinear。"""
    for name, child in list(model.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(
                model,
                name,
                Int4QuantLinear.from_linear(
                    child,
                    group_size=group_size,
                    backend=backend,
                    inner_k_tiles=inner_k_tiles,
                ),
            )
        else:
            quantize_model_int4(
                child,
                group_size=group_size,
                backend=backend,
                skip_names=skip_names,
                inner_k_tiles=inner_k_tiles,
            )
    return model
