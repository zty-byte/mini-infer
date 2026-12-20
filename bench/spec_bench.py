"""Stage 3 投机采样综合评测脚本：
公平对比 Target-only (Eager 与 Static+Compile 双基线!) vs Speculative Decoding
(Compiled Draft + Compiled Target Verify) 在 3 类任务与不同 K 值下的端到端吞吐、加速比与接受率。
"""
import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model
from mini_infer.speculative.decoder import SpeculativeDecoder

PROMPTS = {
    "code_python": (
        "Write a clean Python implementation of binary search and merge sort with type annotations "
        "and docstrings:\n\n```python\n"
    ),
    "tech_explain": (
        "Explain step by step how FlashAttention reduces GPU HBM memory traffic using tiling "
        "and online softmax:"
    ),
    "structured_summary": (
        "Summarize the following technical points into a numbered checklist:\n"
        "- Weight-only INT4 quantization packs two 4-bit integers into one uint8 byte.\n"
        "- Group-wise scaling with group_size=128 preserves accuracy with 4.25 bits per weight.\n"
        "- Speculative decoding uses a small draft model to propose K tokens and a target model to verify in parallel.\n"
        "- Rejection sampling guarantees mathematically identical output distributions.\n\nChecklist:\n1."
    ),
}


@dataclass
class SpecRow:
    task: str
    gamma: int
    target_eager_tps: float
    target_compiled_tps: float
    spec_tps: float
    speedup_vs_eager: float
    speedup_vs_compiled: float
    acceptance_rate_pct: float
    mean_toks_per_round: float
    prefix_match_len: int
    gen_len: int
    peak_vram_mib: float


def prefix_match(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", type=str, default=str(PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--draft-quant", type=str, default="int4", choices=["bf16", "int4"])
    parser.add_argument("--target-quant", type=str, default="int4", choices=["bf16", "int4"])
    parser.add_argument("--target-quant-lm-head", type=str, default=None, choices=[None, "int8", "int4"])
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--gammas", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--compile-target-verify", action="store_true", default=True)
    parser.add_argument("--no-compile-target-verify", dest="compile_target_verify", action="store_false")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()
    if args.gen_len < 2:
        parser.error("--gen-len must be >= 2 for decode throughput benchmarking")

    draft_name = Path(args.draft).name
    target_name = Path(args.target).name
    print(
        f"=== Speculative Decoding Benchmark: {draft_name}({args.draft_quant}) -> "
        f"{target_name}({args.target_quant}, lm_head={args.target_quant_lm_head}) ===",
        flush=True,
    )

    target_model, tokenizer, t_stats = load_model(
        args.target, quant=args.target_quant, quant_lm_head=args.target_quant_lm_head, device="cuda"
    )
    print(f"Loaded Target: {t_stats.weight_mib:.1f} MiB in {t_stats.load_time_s:.1f}s", flush=True)

    draft_model, _, d_stats = load_model(args.draft, quant=args.draft_quant, device="cuda")
    print(f"Loaded Draft : {d_stats.weight_mib:.1f} MiB in {d_stats.load_time_s:.1f}s", flush=True)

    max_cache_len = 512

    # 1. 基线 A: Target Eager
    t_eager = InferenceEngine(target_model, cache_mode="dynamic", max_cache_len=max_cache_len, compile_decode=False)
    t_eager.warmup(prompt_len=32, decode_steps=4)

    # 2. 基线 B: Target Static + Compile（最强单模型基线！）
    t_compiled = InferenceEngine(target_model, cache_mode="static", max_cache_len=max_cache_len, compile_decode=True)
    t_compiled.warmup(prompt_len=32, decode_steps=4)

    # 3. 投机采样（Compiled Draft + Compiled Target Verify）
    spec_dec = SpeculativeDecoder(
        draft_model=draft_model,
        target_model=target_model,
        max_cache_len=max_cache_len,
        draft_cache_mode="static",
        target_cache_mode="static",
        compile_draft=True,
        compile_target_verify=args.compile_target_verify,
    )
    for g in args.gammas:
        spec_dec.warmup(prompt_len=32, gamma=g)

    rows: list[SpecRow] = []

    for task_name, text in PROMPTS.items():
        prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")

        eager_tps = statistics.median(
            t_eager.generate(prompt_ids, max_new_tokens=args.gen_len).decode_tps for _ in range(args.runs)
        )
        comp_runs = [t_compiled.generate(prompt_ids, max_new_tokens=args.gen_len) for _ in range(args.runs)]
        comp_tps = statistics.median(r.decode_tps for r in comp_runs)
        ref_tokens = comp_runs[-1].token_ids

        for gamma in args.gammas:
            s_runs = [
                spec_dec.generate(prompt_ids, max_new_tokens=args.gen_len, gamma=gamma, temperature=0.0)
                for _ in range(args.runs)
            ]
            med_s_tps = statistics.median(r.decode_tps for r in s_runs)
            row = SpecRow(
                task=task_name,
                gamma=gamma,
                target_eager_tps=round(eager_tps, 1),
                target_compiled_tps=round(comp_tps, 1),
                spec_tps=round(med_s_tps, 1),
                speedup_vs_eager=round(med_s_tps / eager_tps, 2),
                speedup_vs_compiled=round(med_s_tps / comp_tps, 2),
                acceptance_rate_pct=round(statistics.median(r.acceptance_rate * 100.0 for r in s_runs), 1),
                mean_toks_per_round=round(statistics.median(r.mean_tokens_per_round for r in s_runs), 2),
                prefix_match_len=prefix_match(s_runs[-1].token_ids, ref_tokens),
                gen_len=args.gen_len,
                peak_vram_mib=round(statistics.median(r.peak_vram_mib for r in s_runs), 1),
            )
            rows.append(row)
            print(
                f"  [{task_name:18s} | K={gamma}] Eager={row.target_eager_tps:5.1f} | Comp={row.target_compiled_tps:5.1f} -> "
                f"Spec={row.spec_tps:5.1f} tok/s (vsComp {row.speedup_vs_compiled:.2f}x, vsEager {row.speedup_vs_eager:.2f}x) | "
                f"alpha={row.acceptance_rate_pct:4.1f}% | tok/rnd={row.mean_toks_per_round:.2f} | Peak={row.peak_vram_mib:.0f} MiB",
                flush=True,
            )

    print("\n| 任务 | K | Target Eager (tok/s) | Target Compile (tok/s) | 投机采样 (tok/s) | vs Compile 加速 | vs Eager 加速 | 接受率 α | 每轮均值 tok | 联合峰值显存 (MiB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r.task} | {r.gamma} | {r.target_eager_tps:.1f} | {r.target_compiled_tps:.1f} | "
            f"**{r.spec_tps:.1f}** | **{r.speedup_vs_compiled:.2f}x** | {r.speedup_vs_eager:.2f}x | "
            f"{r.acceptance_rate_pct:.1f}% | {r.mean_toks_per_round:.2f} | {r.peak_vram_mib:.0f} |"
        )

    tag = f"{draft_name}_{args.draft_quant}_to_{target_name}_{args.target_quant}"
    out_path = Path(args.out_json) if args.out_json else (PROJECT_ROOT / "reports" / f"spec_bench_{tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "draft": draft_name,
                "draft_quant": args.draft_quant,
                "draft_mib": round(d_stats.weight_mib, 1),
                "target": target_name,
                "target_quant": args.target_quant,
                "target_lm_head": args.target_quant_lm_head,
                "target_mib": round(t_stats.weight_mib, 1),
                "compile_target_verify": args.compile_target_verify,
                "rows": [asdict(r) for r in rows],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
