"""Stage 2.1 黑盒验收测试：验证 Int8QuantLinear 与整模型量化替换。

可以直接在 VS Code 点运行，或在终端执行：
  python tests/test_int8.py
  python tests/test_int8.py --unit-only   # 仅跑合成单元测试（0.5 秒出结果，适合 Debug）
"""
import argparse
import sys
from pathlib import Path

# 保证无论从哪个目录直接运行，都能找到项目根目录下的 mini_infer
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_infer.quant.int8 import Int8QuantLinear, quantize_model_int8


def model_tensor_bytes(model: nn.Module) -> int:
    """统计模型所有唯一 parameter + buffer 占用的总字节数（去重共享权重）。"""
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


def rel_l2_error(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f, b_f = a.float(), b.float()
    return ((a_f - b_f).norm() / (b_f.norm() + 1e-12)).item()


@torch.inference_mode()
def test_synthetic_unit():
    print("[Test 1] 合成单元测试（有/无 bias、全零行安全、buffer 注册）...")
    torch.manual_seed(42)
    for use_bias in (True, False):
        lin = nn.Linear(128, 64, bias=use_bias, dtype=torch.bfloat16)
        # 故意把第 0 行权重置全 0，测试防除零保护
        lin.weight.data[0].zero_()

        qlin = Int8QuantLinear.from_linear(lin)
        assert qlin.q_weight.dtype == torch.int8, f"期望 int8，收到 {qlin.q_weight.dtype}"
        assert qlin.q_weight.shape == (64, 128), f"q_weight 形状错误: {qlin.q_weight.shape}"
        assert qlin.scale.shape == (64, 1), f"scale 形状应为 (64, 1)，收到 {qlin.scale.shape}"
        assert list(qlin.parameters()) == [], "q_weight / scale / bias 应注册为 buffer，而非 Parameter"
        assert (qlin.bias is not None) == use_bias

        x = torch.randn(2, 8, 128, dtype=torch.bfloat16)
        y_ref = lin(x)
        y_q = qlin(x)
        assert y_q.shape == y_ref.shape and y_q.dtype == y_ref.dtype
        assert torch.isfinite(y_q).all(), "输出出现 NaN/Inf（请检查全零行 clamp）"

        err = rel_l2_error(y_q, y_ref)
        print(f"  bias={str(use_bias):5s} -> rel_L2_err = {err:.5f}")
        assert err < 0.02, f"相对误差过大: {err:.5f}"

    print("  ✅ Test 1 通过！\n")


@torch.inference_mode()
def test_qwen_single_layers(model):
    print("[Test 2] Qwen2.5 Layer 0 真权重单层测试（q_proj 带 bias / gate_proj 无 bias）...")
    layer0 = model.model.layers[0]
    x = torch.randn(1, 16, model.config.hidden_size, device="cuda", dtype=torch.bfloat16)

    for name, mod in [("q_proj", layer0.self_attn.q_proj), ("gate_proj", layer0.mlp.gate_proj)]:
        qmod = Int8QuantLinear.from_linear(mod).to("cuda")
        y_ref = mod(x)
        y_q = qmod(x)
        err = rel_l2_error(y_q, y_ref)
        max_diff = (y_q - y_ref).abs().max().item()
        print(f"  {name:10s} (bias={mod.bias is not None}) -> rel_L2={err:.5f}, max_abs={max_diff:.5f}")
        assert err < 0.02, f"{name} 相对误差过大: {err:.5f}"

    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def test_full_model_quant(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model_bf16 = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to("cuda").eval()

    test_qwen_single_layers(model_bf16)

    print("[Test 3] 整模型替换、lm_head 保护与显存瘦身检查...")
    prompt = "Explain why GPUs are much faster than CPUs for large matrix multiplication:"
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

    # 先跑 BF16 基线首步 logits 和贪心生成 30 token
    logits_bf16 = model_bf16(prompt_ids).logits[:, -1, :]
    gen_bf16 = greedy_generate(model_bf16, prompt_ids, max_new_tokens=30)
    bytes_before = model_tensor_bytes(model_bf16)

    # 原地量化替换
    model_int8 = quantize_model_int8(model_bf16, skip_names=("lm_head",))
    torch.cuda.empty_cache()
    bytes_after = model_tensor_bytes(model_int8)

    # 校验 lm_head 未被替换，且所有 Transformer 线性层均已替换
    assert isinstance(model_int8.lm_head, nn.Linear), "lm_head 应该被跳过，保持 nn.Linear！"
    num_quant = sum(1 for m in model_int8.modules() if isinstance(m, Int8QuantLinear))
    expected_layers = model_int8.config.num_hidden_layers * 7
    assert num_quant == expected_layers, f"期望替换 {expected_layers} 个线性层，实际替换 {num_quant} 个"

    mib_before = bytes_before / (1024 ** 2)
    mib_after = bytes_after / (1024 ** 2)
    saving_pct = (1.0 - bytes_after / bytes_before) * 100.0
    print(f"  已替换线性层数 : {num_quant}")
    print(f"  量化前权重显存 : {mib_before:.2f} MiB")
    print(f"  量化后权重显存 : {mib_after:.2f} MiB  (节省 {saving_pct:.1f}%)")
    assert bytes_after < bytes_before * 0.75, "显存下降幅度异常，请检查原权重是否仍被引用"
    print("  ✅ Test 3 通过！\n")

    print("[Test 4] 整模型端到端 Logits 与生成一致性测试...")
    logits_int8 = model_int8(prompt_ids).logits[:, -1, :]
    top1_bf16 = logits_bf16.argmax(dim=-1).item()
    top1_int8 = logits_int8.argmax(dim=-1).item()
    logit_err = rel_l2_error(logits_int8, logits_bf16)
    gen_int8 = greedy_generate(model_int8, prompt_ids, max_new_tokens=30)

    print(f"  末位 logits 相对误差 : {logit_err:.5f}")
    print(f"  Top-1 token 匹配     : BF16={top1_bf16} ({tokenizer.decode([top1_bf16])!r}) vs INT8={top1_int8} ({tokenizer.decode([top1_int8])!r})")
    print(f"  BF16 生成 : {tokenizer.decode(gen_bf16, skip_special_tokens=True)!r}")
    print(f"  INT8 生成 : {tokenizer.decode(gen_int8, skip_special_tokens=True)!r}")
    assert logit_err < 0.05, f"整模型 logits 相对误差过大: {logit_err:.5f}"
    print("  ✅ Test 4 通过！全部验收完成！")


@torch.inference_mode()
def greedy_generate(model, prompt_ids: torch.Tensor, max_new_tokens: int = 30) -> list[int]:
    out = model(input_ids=prompt_ids, use_cache=True)
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_kv = out.past_key_values
    tokens = [next_token.item()]
    for _ in range(max_new_tokens - 1):
        out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_kv = out.past_key_values
        tokens.append(next_token.item())
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument("--unit-only", action="store_true", help="仅跑合成单元测试")
    args = parser.parse_args()

    test_synthetic_unit()
    if not args.unit_only:
        test_full_model_quant(args.model)


if __name__ == "__main__":
    main()
