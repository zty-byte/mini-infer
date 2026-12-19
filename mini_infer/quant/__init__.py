from .int4 import Int4QuantLinear, quantize_model_int4
from .int8 import Int8QuantLinear, quantize_model_int8

__all__ = [
    "Int8QuantLinear",
    "quantize_model_int8",
    "Int4QuantLinear",
    "quantize_model_int4",
]
