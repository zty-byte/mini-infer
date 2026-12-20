"""Mini-Infer 统一命令行演示入口：支持 BF16/INT8/INT4、Chunked Prefill、StaticInt8KV 与自适应投机采样。"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model
from mini_infer.speculative.decoder import SpeculativeDecoder


def main():
    parser = argparse.ArgumentParser(description="Mini-Infer: 8GB GPU LLM Inference Engine")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--quant", type=str, default="int4", choices=["bf16", "int8", "int4"])
    parser.add_argument("--quant-lm-head", type=str, default=None, choices=[None, "int8", "int4"])
    parser.add_argument("--compile", action="store_true", help="开启 StaticCache + torch.compile (CUDA Graph)")
    parser.add_argument("--cache-mode", type=str, default="auto", choices=["auto", "dynamic", "static", "static_int8"])
    parser.add_argument("--prefill-chunk-size", type=int, default=None, help="长提示词分块预填充大小（如 512）")
    parser.add_argument("--draft", type=str, default=None, help="指定草稿模型路径以开启投机采样")
    parser.add_argument("--draft-quant", type=str, default="int4", choices=["bf16", "int4"])
    parser.add_argument("--gamma", type=int, default=5, help="投机采样每轮初始/固定草稿步数 K")
    parser.add_argument("--adaptive", action="store_true", help="开启 Adaptive Speculative Decoding 动态调 K")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 为贪心解码，>0 为无损随机采样")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new", type=int, default=160)
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain in 3 concise bullet points how INT4 quantization and speculative decoding speed up LLM inference:",
    )
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        print("[错误] 未检测到可用 CUDA GPU。纯 CPU 环境请运行: python tests/test_cpu_unit.py", file=sys.stderr)
        sys.exit(1)
    if not Path(args.model).exists():
        print(f"[错误] 未找到模型目录 {args.model}，请先运行: python scripts/download_models.py Qwen/{Path(args.model).name}", file=sys.stderr)
        sys.exit(1)
    if args.draft and not Path(args.draft).exists():
        print(f"[错误] 未找到草稿模型目录 {args.draft}，请先运行: python scripts/download_models.py Qwen/{Path(args.draft).name}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading target model: {args.model} (quant={args.quant}, lm_head={args.quant_lm_head})...")
    target, tok_t, t_stats = load_model(
        args.model, quant=args.quant, quant_lm_head=args.quant_lm_head, device="cuda"
    )
    print(f"  Loaded in {t_stats.load_time_s:.2f}s | Weight VRAM: {t_stats.weight_mib:.1f} MiB")

    prompt_ids = tok_t(args.prompt, return_tensors="pt").input_ids.to("cuda")
    eos_id = tok_t.eos_token_id

    if args.draft:
        print(f"Loading draft model : {args.draft} (quant={args.draft_quant})...")
        draft, tok_d, d_stats = load_model(args.draft, quant=args.draft_quant, device="cuda")
        print(f"  Loaded in {d_stats.load_time_s:.2f}s | Weight VRAM: {d_stats.weight_mib:.1f} MiB")
        decoder = SpeculativeDecoder(
            draft_model=draft,
            target_model=target,
            max_cache_len=prompt_ids.shape[1] + args.max_new + max(args.gamma, 7) + 32,
            draft_cache_mode="static",
            target_cache_mode="static",
            compile_draft=True,
            compile_target_verify=True,
            draft_tokenizer=tok_d,
            target_tokenizer=tok_t,
        )
        levels = (1, 2, 3, 5) if args.adaptive else (args.gamma,)
        print(f"Warming up compiled speculative graphs (levels={levels})...")
        decoder.warmup(prompt_len=16, gamma_levels=levels)
        res = decoder.generate(
            prompt_ids,
            max_new_tokens=args.max_new,
            gamma=args.gamma,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=eos_id,
            adaptive_gamma=args.adaptive,
            gamma_levels=levels,
        )
        print("\n=== Output ===")
        print(tok_t.decode(res.token_ids, skip_special_tokens=True))
        print("\n=== Speculative Stats ===")
        print(
            f"TTFT={res.ttft_ms:.1f} ms | Decode={f'{res.decode_tps:.1f} tok/s ({res.tpot_ms:.2f} ms/tok)' if res.decode_tps is not None else 'N/A (prefill-only)'} | "
            f"avg_K={res.avg_gamma:.2f} | alpha={res.acceptance_rate*100:.1f}% | "
            f"tok/round={res.mean_tokens_per_round:.2f} | Peak VRAM={res.peak_vram_mib:.1f} MiB"
        )
    else:
        cmode = ("static" if args.compile else "dynamic") if args.cache_mode == "auto" else args.cache_mode
        engine = InferenceEngine(
            target,
            cache_mode=cmode,
            max_cache_len=prompt_ids.shape[1] + args.max_new + 32,
            compile_decode=args.compile and cmode == "static",
        )
        engine.warmup(prompt_len=16, decode_steps=4)
        res = engine.generate(
            prompt_ids,
            max_new_tokens=args.max_new,
            eos_token_id=eos_id,
            prefill_chunk_size=args.prefill_chunk_size,
        )
        print("\n=== Output ===")
        print(tok_t.decode(res.token_ids, skip_special_tokens=True))
        print("\n=== Engine Stats ===")
        print(
            f"TTFT={res.ttft_ms:.1f} ms | Decode={f'{res.decode_tps:.1f} tok/s ({res.tpot_ms:.2f} ms/tok)' if res.decode_tps is not None else 'N/A (prefill-only)'} | "
            f"Peak VRAM={res.peak_vram_mib:.1f} MiB"
        )


if __name__ == "__main__":
    main()
