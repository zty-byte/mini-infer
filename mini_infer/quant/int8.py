"""Stage 2.1: Per-Channel Symmetric INT8 Weight-Only Quantization."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8QuantLinear(nn.Module):
    """Per-Channel 对称 INT8 权重量化线性层（Weight-Only）。

    每个输出通道（权重矩阵的每一行）独立维护一个 float32 缩放因子 scale，
    将权重对称映射到 [-127, 127] 的 int8 整数存储，前向时再反量化回输入精度计算。
    """

    def __init__(
        self,
        q_weight: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if q_weight.ndim != 2 or q_weight.dtype != torch.int8:
            raise ValueError(
                f"q_weight 必须是 2D int8 张量，但收到 shape={q_weight.shape}, dtype={q_weight.dtype}"
            )
        out_features, in_features = q_weight.shape
        if scale.shape != (out_features, 1):
            raise ValueError(
                f"scale 形状必须是 ({out_features}, 1)，但收到 {scale.shape}"
            )
        if bias is not None and bias.shape != (out_features,):
            raise ValueError(
                f"bias 形状必须是 ({out_features},)，但收到 {bias.shape}"
            )

        self.out_features = out_features
        self.in_features = in_features
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> "Int8QuantLinear":
        """直接从权重张量构建 Int8QuantLinear（可供流式加载器调用）。"""
        w = weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = (max_abs / 127.0).clamp(min=1e-8)
        q_weight = (w / scale).round().clamp(-127, 127).to(torch.int8)
        bias_buf = bias.detach().clone() if bias is not None else None
        return cls(q_weight, scale, bias_buf)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "Int8QuantLinear":
        return cls.from_weight(linear.weight, linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.q_weight.to(self.scale.dtype) * self.scale).to(x.dtype)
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
            f"bias={self.bias is not None}, dtype=int8"
        )


def quantize_model_int8(
    model: nn.Module,
    skip_names: tuple[str, ...] = ("lm_head",),
) -> nn.Module:
    """递归遍历模型子树，将不在 skip_names 中的 nn.Linear 原地替换为 Int8QuantLinear。"""
    for name, child in list(model.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(model, name, Int8QuantLinear.from_linear(child))
        else:
            quantize_model_int8(child, skip_names=skip_names)
    return model
