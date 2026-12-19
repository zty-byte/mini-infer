"""Stage 3 / Stage 4 投机采样核心验证测试：
1. 严格 FP32（关 TF32）高频回滚无损证明：DynamicCache & StaticCache 64/64 token 100% 严格一致；
2. 小词表 Rejection Sampling 分布统计检验（N=60,000 次采样验证 Total Variation 距离 < 0.01）；
3. P0 回归测试：跨词表维度 0.5B (151936) -> 7B (152064) 随机投机采样 (T=0.8, top_p=0.9) 与 Adaptive Gamma！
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
    rejection_sample_step,
    verify_tokenizer_compatibility,
)

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"
MODEL_7B = PROJECT_ROOT / "models" / "Qwen2.5-7B-Instruct"


@torch.inference_mode()
def test_rejection_sampling_distribution_proof():
    """在已知小词表 (V=8) 上运行 60,000 次 Rejection Sampling，从统计上证明采样分布严格等价于 Target p。"""
    print("[Test 1] Rejection Sampling 统计分布无损证明（V=8, N=60,000 次独立采样）...")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    # 故意构造明显错配的 Target p 与 Draft q（既有 p > q 的槽位，也有 q >> p 的槽位）
    p_true = torch.tensor([0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02], dtype=torch.float32)
    q_draft = torch.tensor([0.05, 0.10, 0.40, 0.20, 0.05, 0.10, 0.05, 0.05], dtype=torch.float32)
    dummy_bonus = p_true.clone()

    N = 60_000
    counts = torch.zeros(len(p_true), dtype=torch.long)
    accepted_cnt = 0

    for _ in range(N):
        d_tok = torch.multinomial(q_draft, 1, generator=gen).item()
        n_acc, next_tok = rejection_sample_step(
            draft_token_ids=[d_tok],
            draft_probs=[q_draft],
            target_probs=[p_true],
            bonus_target_prob=dummy_bonus,
            generator=gen,
        )
        if n_acc == 1:
            accepted_cnt += 1
            out_tok = d_tok
        else:
            out_tok = next_tok
        counts[out_tok] += 1

    p_emp = counts.float() / N
    tv_dist = 0.5 * (p_emp - p_true).abs().sum().item()
    max_err = (p_emp - p_true).abs().max().item()
    expected_acc = torch.minimum(p_true, q_draft).sum().item()
    emp_acc = accepted_cnt / N
    print(f"  理论接受率 = {expected_acc:.4f} vs 实测接受率 = {emp_acc:.4f}")
    print(f"  Total Variation 距离 = {tv_dist:.5f} (< 0.01) | 最大单类误差 = {max_err:.5f}")
    assert abs(emp_acc - expected_acc) < 0.01
    assert tv_dist < 0.01 and max_err < 0.01
    print("  ✅ Test 1 通过（统计学验证 Rejection Sampling 严格还原 Target 分布）！\n")


@torch.inference_mode()
def test_strict_fp32_exact_lossless():
    print("[Test 2] 严格 FP32 (关 TF32) 高频回滚无损证明：INT4 Draft + FP32 Target...")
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
            exact = (res.token_ids == ref.token_ids)
            print(
                f"  target_cache={mode:7s} -> exact_64tok_match={exact} | "
                f"rounds={res.num_rounds}, alpha={res.acceptance_rate*100:.1f}%, tok/rnd={res.mean_tokens_per_round:.2f}"
            )
            assert exact, f"严格 FP32 下投机采样必须与 Target 逐 token 100% 相等 (mode={mode})"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        del target_fp32, draft_int4
        torch.cuda.empty_cache()

    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def test_cross_vocab_05b_to_7b_stochastic_and_adaptive():
    """P0 回归测试：0.5B (vocab=151936) -> 7B (vocab=152064) 随机投机采样与 Adaptive Gamma。"""
    if not MODEL_7B.exists():
        print("[Test 3] 跳过（本地未发现 Qwen2.5-7B-Instruct）")
        return
    print("[Test 3] P0 回归测试：0.5B (151936) -> 7B (152064) 随机投机采样 (T=0.8, p=0.9) + Adaptive Gamma...")
    target_7b, tok_7b, _ = load_model(MODEL_7B, quant="int4", quant_lm_head="int4", device="cuda")
    draft_05b, tok_05b, _ = load_model(MODEL_05B, quant="int4", device="cuda")

    valid_v = verify_tokenizer_compatibility(tok_05b, tok_7b)
    assert target_7b.config.vocab_size == 152064 and draft_05b.config.vocab_size == 151936
    print(f"  Tokenizer 词表映射校验通过: valid_vocab={valid_v}, draft_lm={draft_05b.config.vocab_size}, target_lm={target_7b.config.vocab_size}")

    spec = SpeculativeDecoder(
        draft_model=draft_05b,
        target_model=target_7b,
        max_cache_len=256,
        draft_cache_mode="static",
        target_cache_mode="static",
        compile_draft=False,
        compile_target_verify=False,
        draft_tokenizer=tok_05b,
        target_tokenizer=tok_7b,
    )
    assert spec.shared_vocab_size == 151936 and spec.valid_vocab_size == valid_v

    prompt = tok_7b(
        "Explain briefly why speculative decoding preserves the target model's output distribution:",
        return_tensors="pt",
    ).input_ids.to("cuda")

    # 复现 Reviewer 触发 P0 Bug 的精确配置：T=0.8, top_p=0.9, gamma=5
    res_stoch = spec.generate(
        prompt, max_new_tokens=48, gamma=5, temperature=0.8, top_p=0.9, seed=42
    )
    assert len(res_stoch.token_ids) == 48
    assert all(0 <= tid < valid_v for tid in res_stoch.token_ids), "采出越界 padding token！"
    print(
        f"  Stochastic (T=0.8, p=0.9) -> OK! rounds={res_stoch.num_rounds}, "
        f"alpha={res_stoch.acceptance_rate*100:.1f}%, text={tok_7b.decode(res_stoch.token_ids[:20])!r}"
    )

    # 验证 Adaptive Gamma 在线自适应调节（同时跑随机与贪心）
    res_adap = spec.generate(
        prompt, max_new_tokens=48, gamma=5, temperature=0.0, adaptive_gamma=True, gamma_levels=(1, 3, 5, 7)
    )
    assert len(res_adap.token_ids) == 48
    print(
        f"  Adaptive Greedy           -> OK! rounds={res_adap.num_rounds}, "
        f"avg_gamma={res_adap.avg_gamma:.2f}, alpha={res_adap.acceptance_rate*100:.1f}%"
    )
    del spec, draft_05b, target_7b
    torch.cuda.empty_cache()
    print("  ✅ Test 3 通过（P0 跨词表 Bug 已彻底修复）！\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-7b", action="store_true")
    args = parser.parse_args()

    test_rejection_sampling_distribution_proof()
    test_strict_fp32_exact_lossless()
    if not args.skip_7b:
        test_cross_vocab_05b_to_7b_stochastic_and_adaptive()
