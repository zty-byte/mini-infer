"""Stage 3 / v0.2.1 投机采样核心验证测试：
1. 向量化 Rejection Sampling 统计分布证明（V=8, N=60,000, TV < 0.01）；
2. 严格 FP32（关 TF32）高频回滚 64/64 一致证明 + 全部边界参数校验（max_new=0/1, B=2, temperature/top_p/gamma_levels）；
3. 0.5B (151936) -> 7B (152064) 跨词表 P0 回归 + 双端编译 + Adaptive + 随机采样联合测试！
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model
from mini_infer.speculative.decoder import (
    SpeculativeDecoder,
    rejection_sample_batch,
    verify_tokenizer_compatibility,
)

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"
MODEL_7B = PROJECT_ROOT / "models" / "Qwen2.5-7B-Instruct"


def _assert_raises(exc_type, fn, msg: str):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"预期抛出 {exc_type.__name__} ({msg})，但未抛出！")


@torch.inference_mode()
def test_vectorized_rejection_sampling_distribution_proof():
    print("[Test 1] 向量化 Rejection Sampling 统计分布无损证明（V=8, N=60,000）...")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    p_true = torch.tensor([0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02], dtype=torch.float32)
    q_draft = torch.tensor([0.05, 0.10, 0.40, 0.20, 0.05, 0.10, 0.05, 0.05], dtype=torch.float32)
    q_2d = q_draft.unsqueeze(0)                    # (1, 8)
    p_2d = torch.stack([p_true, p_true], dim=0)    # (2, 8)

    N = 60_000
    counts = torch.zeros(len(p_true), dtype=torch.long)
    accepted_cnt = 0

    for _ in range(N):
        d_tok = torch.multinomial(q_draft, 1, generator=gen)  # (1,)
        n_acc, next_tok = rejection_sample_batch(d_tok, q_2d, p_2d, generator=gen)
        if n_acc == 1:
            accepted_cnt += 1
            out_tok = int(d_tok.item())
        else:
            out_tok = next_tok
        counts[out_tok] += 1

    p_emp = counts.float() / N
    tv_dist = 0.5 * (p_emp - p_true).abs().sum().item()
    max_err = (p_emp - p_true).abs().max().item()
    expected_acc = torch.minimum(p_true, q_draft).sum().item()
    emp_acc = accepted_cnt / N
    print(f"  理论接受率={expected_acc:.4f} vs 实测={emp_acc:.4f} | TV距离={tv_dist:.5f} | 最大误差={max_err:.5f}")
    assert abs(emp_acc - expected_acc) < 0.01
    assert tv_dist < 0.01 and max_err < 0.01

    # 多步确定性拒绝分支测试：覆盖 K in (2, 3, 5, 7) 的全部首拒位置 + 全接受分支（共 21 个用例）
    det_gen = torch.Generator(device="cpu").manual_seed(12345)
    V = 8
    total_cases = 0
    for K in (2, 3, 5, 7):
        for rej_idx in range(K + 1):
            draft_ids = torch.zeros(K, dtype=torch.long)
            q_2d_k = torch.zeros((K, V), dtype=torch.float32)
            p_2d_k = torch.zeros((K + 1, V), dtype=torch.float32)
            for i in range(K):
                if i < rej_idx:
                    # 必然接受：q(1)=1, p(1)=1 -> u * 1 <= 1 恒成立
                    draft_ids[i] = 1
                    q_2d_k[i, 1] = 1.0
                    p_2d_k[i, 1] = 1.0
                else:
                    # 必然拒绝：q(2)=1, p(5)=1, p(2)=0 -> 残差全部落在 token 5
                    draft_ids[i] = 2
                    q_2d_k[i, 2] = 1.0
                    p_2d_k[i, 5] = 1.0
            # bonus 位置全概率落在 token 7
            p_2d_k[K, 7] = 1.0

            n_acc, next_tok = rejection_sample_batch(draft_ids, q_2d_k, p_2d_k, generator=det_gen)
            if rej_idx < K:
                assert n_acc == rej_idx and next_tok == 5, (
                    f"K={K}, rej_idx={rej_idx}: got n_acc={n_acc}, next_tok={next_tok}"
                )
            else:
                assert n_acc == K and next_tok == 7, (
                    f"K={K}, all-accept: got n_acc={n_acc}, next_tok={next_tok}"
                )
            total_cases += 1
    print(f"  多步确定性拒绝/全接受分支全覆盖: {total_cases}/21 用例通过 (K=2,3,5,7)")
    print("  ✅ Test 1 通过！\n")


@torch.inference_mode()
def test_fp32_exact_and_parameter_boundaries():
    print("[Test 2] 严格 FP32 高频回滚 64/64 对齐 + 边界参数校验 (max_new=0/1, B=2, 非法采样参数)...")
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        target_fp32, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda", dtype=torch.float32)
        draft_int4, _, _ = load_model(
            MODEL_05B, quant="int4", int4_backend="pytorch", device="cuda", dtype=torch.float32
        )
        prompt = tok(
            "Explain why GPUs are much faster than CPUs for matrix multiplication in neural networks:",
            return_tensors="pt",
        ).input_ids.to("cuda")

        t_eng = InferenceEngine(target_fp32, cache_mode="dynamic", compile_decode=False)
        ref = t_eng.generate(prompt, max_new_tokens=64)

        for mode in ("dynamic", "static"):
            spec = SpeculativeDecoder(
                draft_model=draft_int4,
                target_model=target_fp32,
                max_cache_len=256,
                draft_cache_mode="static",
                target_cache_mode=mode,
                compile_draft=False,
                draft_tokenizer=tok,
                target_tokenizer=tok,
            )
            res = spec.generate(prompt, max_new_tokens=64, gamma=5, temperature=0.0)
            assert res.token_ids == ref.token_ids, f"FP32 投机采样不一致 (mode={mode})"

            if mode == "static":
                # 边界校验
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=0), "max_new_tokens=0")
                _assert_raises(ValueError, lambda: spec.generate(torch.cat([prompt, prompt], dim=0), max_new_tokens=4), "B=2")
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=4, temperature=-0.1), "temp<0")
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=4, top_p=0.0), "top_p=0")
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=4, top_p=1.2), "top_p>1")
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=4, adaptive_gamma=True, gamma_levels=()), "空 gamma_levels")
                _assert_raises(ValueError, lambda: spec.generate(prompt, max_new_tokens=4, adaptive_gamma=True, gamma_levels=(0, 3)), "0 in gamma_levels")

                # max_new_tokens=1 应只算 Prefill，tpot_ms=None, decode_tps=None
                r1 = spec.generate(prompt, max_new_tokens=1, gamma=3)
                assert len(r1.token_ids) == 1 and r1.decode_tokens == 0
                assert r1.tpot_ms is None and r1.decode_tps is None
                print("  FP32 Dynamic/Static 64/64=100% | 全部非法边界均拦截 | max_new=1 -> decode_tps=None (OK)")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        del target_fp32, draft_int4
        torch.cuda.empty_cache()
    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def test_cross_vocab_05b_to_7b_dual_compiled_adaptive_stochastic():
    """P0 + 完整组合回归测试：0.5B (151936) -> 7B (152064) 双端编译 + Adaptive + 随机采样。"""
    if not MODEL_7B.exists():
        print("[Test 3] 跳过（本地未发现 Qwen2.5-7B-Instruct）")
        return
    print("[Test 3] 0.5B -> 7B 跨词表 P0 + 双端编译 + Adaptive + 随机采样 (T=0.8, p=0.9) 回归测试...")
    target_7b, tok_7b, _ = load_model(MODEL_7B, quant="int4", quant_lm_head="int4", device="cuda")
    draft_05b, tok_05b, _ = load_model(MODEL_05B, quant="int4", device="cuda")

    valid_v = verify_tokenizer_compatibility(tok_05b, tok_7b)
    levels = (1, 2, 3, 5)
    spec = SpeculativeDecoder(
        draft_model=draft_05b,
        target_model=target_7b,
        max_cache_len=256,
        draft_cache_mode="static",
        target_cache_mode="static",
        compile_draft=True,
        compile_target_verify=True,
        draft_tokenizer=tok_05b,
        target_tokenizer=tok_7b,
    )
    spec.warmup(prompt_len=16, gamma_levels=levels)

    prompt = tok_7b(
        "Explain briefly why speculative decoding preserves the target model's output distribution:",
        return_tensors="pt",
    ).input_ids.to("cuda")

    res = spec.generate(
        prompt,
        max_new_tokens=48,
        gamma=3,
        temperature=0.8,
        top_p=0.9,
        seed=42,
        adaptive_gamma=True,
        gamma_levels=levels,
    )
    assert len(res.token_ids) == 48
    assert all(0 <= tid < valid_v for tid in res.token_ids)
    assert res.decode_tps is not None and res.decode_tps > 0
    print(
        f"  Dual-Compiled + Adaptive + Stochastic -> OK! {res.decode_tps:.1f} tok/s | "
        f"avg_K={res.avg_gamma:.2f} | alpha={res.acceptance_rate*100:.1f}% | Peak={res.peak_vram_mib:.1f} MiB"
    )
    del spec, draft_05b, target_7b
    torch.cuda.empty_cache()
    print("  ✅ Test 3 通过！\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-7b", action="store_true")
    args = parser.parse_args()

    test_vectorized_rejection_sampling_distribution_proof()
    test_fp32_exact_and_parameter_boundaries()
    if not args.skip_7b:
        test_cross_vocab_05b_to_7b_dual_compiled_adaptive_stochastic()
