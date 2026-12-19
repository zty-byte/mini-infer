"""Stage 2.2 验收测试：验证 Group-wise INT4 双后端（pytorch + tinygemm）精度、显存与算子加速。"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_infer.quant.int4 import Int4QuantLinear, quantize_model_int4


def model_tensor_bytes(model: nn.Module) -> int:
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
def test_dual_backend_unit():
    print("[Test 1] 双后端单元测试（pytorch vs tinygemm 数值对齐、全零/常数行安全、压缩率）...")
    torch.manual_seed(42)
    for use_bias in (True, False):
        lin = nn.Linear(512, 256, bias=use_bias, dtype=torch.bfloat16, device="cuda")
        lin.weight.data[0].zero_()
        lin.weight.data[1].fill_(2.5)

        q_pt = Int4QuantLinear.from_linear(lin, group_size=128, backend="pytorch")
        q_tg = Int4QuantLinear.from_linear(lin, group_size=128, backend="tinygemm")

        assert list(q_pt.parameters()) == [] and list(q_tg.parameters()) == []

        x = torch.randn(2, 8, 512, dtype=torch.bfloat16, device="cuda")
        y_ref = lin(x)
        y_pt = q_pt(x)
        y_tg = q_tg(x)

        assert torch.isfinite(y_pt).all() and torch.isfinite(y_tg).all()
        err_pt = rel_l2_error(y_pt, y_ref)
        err_tg = rel_l2_error(y_tg, y_ref)
        err_cross = rel_l2_error(y_tg, y_pt)

        orig_b = lin.weight.numel() * lin.weight.element_size()
        tg_b = (
            q_tg.packed_weight.numel() * q_tg.packed_weight.element_size()
            + q_tg.scales_and_zeros.numel() * q_tg.scales_and_zeros.element_size()
        )
        ratio = tg_b / orig_b
        print(
            f"  bias={str(use_bias):5s} -> ratio={ratio:.3f} ({ratio*16:.2f} bit/w) | "
            f"pt_err={err_pt:.5f}, tg_err={err_tg:.5f}, pt_vs_tg={err_cross:.5f}"
        )
        assert ratio < 0.28
        assert err_pt < 0.08 and err_tg < 0.08
        assert err_cross < 0.01, f"pytorch 与 tinygemm 输出不一致: {err_cross:.5f}"

    print("  ✅ Test 1 通过！\n")


@torch.inference_mode()
def test_gemv_speedup():
    print("[Test 2] 单层 4096x4096 M=1 GEMV 速度对比（BF16 vs PyTorch INT4 vs CUDA TinyGEMM INT4）...")
    lin = nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16, device="cuda")
    q_pt = Int4QuantLinear.from_linear(lin, group_size=128, backend="pytorch")
    q_tg = Int4QuantLinear.from_linear(lin, group_size=128, backend="tinygemm")
    x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device="cuda")

    def bench(fn, iters=300):
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters * 1000.0  # us

    t_bf16 = bench(lambda: lin(x))
    t_pt = bench(lambda: q_pt(x))
    t_tg = bench(lambda: q_tg(x))
    print(f"  BF16 Linear    : {t_bf16:6.1f} us")
    print(f"  INT4 PyTorch   : {t_pt:6.1f} us  ({t_bf16 / t_pt:.2f}x)")
    print(f"  INT4 TinyGEMM  : {t_tg:6.1f} us  ({t_bf16 / t_tg:.2f}x)")
    assert t_tg < t_bf16 * 0.5, f"TinyGEMM 预期至少 2x 加速，实测 {t_bf16 / t_tg:.2f}x"
    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def greedy_generate(model, prompt_ids: torch.Tensor, max_new_tokens: int = 30) -> list[int]:
    out = model(input_ids=prompt_ids, use_cache=True)
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    cache = out.past_key_values
    tokens = [next_token.item()]
    for _ in range(max_new_tokens - 1):
        out = model(input_ids=next_token, cache=cache, use_cache=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache = out.past_key_values
        tokens.append(next_token.item())
    return tokens


@torch.inference_mode()
def test_full_model_int4(model_path: str, group_size: int):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16
    ).to("cuda").eval()

    print(f"[Test 3] Qwen2.5 整模型 TinyGEMM INT4 替换与显存瘦身检查 (gs={group_size})...")
    prompt = "Explain why GPUs are much faster than CPUs for large matrix multiplication:"
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

    logits_bf16 = model(prompt_ids).logits[:, -1, :]
    gen_bf16 = greedy_generate(model, prompt_ids, max_new_tokens=30)
    bytes_before = model_tensor_bytes(model)

    quantize_model_int4(model, group_size=group_size, backend="tinygemm", skip_names=("lm_head",))
    torch.cuda.empty_cache()
    bytes_after = model_tensor_bytes(model)

    assert isinstance(model.lm_head, nn.Linear)
    num_quant = sum(1 for m in model.modules() if isinstance(m, Int4QuantLinear))
    expected = model.config.num_hidden_layers * 7
    assert num_quant == expected

    mib_before = bytes_before / (1024 ** 2)
    mib_after = bytes_after / (1024 ** 2)
    saving_pct = (1.0 - bytes_after / bytes_before) * 100.0
    print(f"  已替换线性层数 : {num_quant} (backend=tinygemm)")
    print(f"  BF16 权重显存  : {mib_before:.2f} MiB")
    print(f"  INT4 权重显存  : {mib_after:.2f} MiB  (节省 {saving_pct:.1f}%)")
    assert bytes_after < bytes_before * 0.55

    logits_int4 = model(prompt_ids).logits[:, -1, :]
    top1_bf16 = logits_bf16.argmax(dim=-1).item()
    top1_int4 = logits_int4.argmax(dim=-1).item()
    top5_bf16 = logits_bf16.topk(5, dim=-1).indices[0].tolist()
    logit_err = rel_l2_error(logits_int4, logits_bf16)
    gen_int4 = greedy_generate(model, prompt_ids, max_new_tokens=30)

    print(f"  末位 logits 相对误差 : {logit_err:.5f}")
    print(
        f"  Top-1 对比           : BF16={top1_bf16} ({tokenizer.decode([top1_bf16])!r}) "
        f"vs INT4={top1_int4} ({tokenizer.decode([top1_int4])!r}) | 在Top-5内={top1_int4 in top5_bf16}"
    )
    print(f"  BF16 生成 : {tokenizer.decode(gen_bf16, skip_special_tokens=True)!r}")
    print(f"  INT4 生成 : {tokenizer.decode(gen_int4, skip_special_tokens=True)!r}")
    assert torch.isfinite(logits_int4).all()
    print("  ✅ Test 3 通过！全部验收完成！")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    test_dual_backend_unit()
    test_gemv_speedup()
    test_full_model_int4(args.model, args.group_size)


if __name__ == "__main__":
    main()
