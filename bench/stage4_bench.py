"""Stage 4 专项性能对照基准（全部 3 次中位数）：
Part A: Dynamic Int8KVCache (torch.cat) vs StaticInt8KVCache (原地预分配) 长上下文 Decode 速度对比；
Part B: Adaptive Speculative Decoding (gamma_levels=(1,2,3,5)) vs 固定 K=3/5/7 在 3 类任务上的峰值/均值/最低值对比！
"""
import gc
import json
import statistics
import sys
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


@torch.inference_mode()
def bench_static_vs_dynamic_int8_kv(model_path: Path, quant_lm_head: str | None = None, runs: int = 3):
    print(f"\n=== Part A: StaticInt8KVCache vs Dynamic Int8KVCache ({model_path.name}, gen=64, median/{runs}) ===", flush=True)
    model, tok, _ = load_model(model_path, quant="int4", quant_lm_head=quant_lm_head, device="cuda")
    base = "Static pre-allocated INT8 KV cache avoids O(S^2) torch.cat reallocations on long contexts. "
    base_ids = tok.encode(base, add_special_tokens=False)

    rows = []
    for seq_len in (2048, 4096, 8192):
        ids = base_ids * ((seq_len // len(base_ids)) + 2)
        prompt_ids = torch.tensor([ids[:seq_len]], dtype=torch.long, device="cuda")
        tps_map = {"int8": [], "static_int8": []}
        kv_mib, peak_mib = 0.0, 0.0

        # 轮换顺序执行 runs 轮消除温度漂移偏差
        for r_idx in range(runs):
            order = ("int8", "static_int8") if r_idx % 2 == 0 else ("static_int8", "int8")
            for mode in order:
                gc.collect()
                torch.cuda.empty_cache()
                eng = InferenceEngine(model, cache_mode=mode, max_cache_len=seq_len + 96)
                if r_idx == 0:
                    _ = eng.generate(prompt_ids[:, :128], max_new_tokens=8, prefill_chunk_size=512)
                res = eng.generate(prompt_ids, max_new_tokens=64, prefill_chunk_size=512)
                tps_map[mode].append(res.decode_tps)
                if mode == "static_int8":
                    kv_mib, peak_mib = res.kv_mib, res.peak_vram_mib
                del eng

        dyn_tps = statistics.median(tps_map["int8"])
        sta_tps = statistics.median(tps_map["static_int8"])
        row = {
            "model": model_path.name,
            "seq_len": seq_len,
            "dynamic_int8_tps": round(dyn_tps, 1),
            "static_int8_tps": round(sta_tps, 1),
            "speedup": round(sta_tps / max(dyn_tps, 1e-6), 2),
            "kv_mib": round(kv_mib, 1),
            "peak_mib": round(peak_mib, 1),
        }
        rows.append(row)
        print(
            f"  S={seq_len:5d} | Dynamic INT8={row['dynamic_int8_tps']:5.1f} tok/s -> "
            f"Static INT8={row['static_int8_tps']:5.1f} tok/s ({row['speedup']:.2f}x) | "
            f"KV={row['kv_mib']:.1f} MiB | Peak={row['peak_mib']:.1f} MiB",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def bench_adaptive_speculative(draft_path: Path, target_path: Path, target_lm_head: str | None = "int4", runs: int = 3):
    print(f"\n=== Part B: Adaptive Speculative Decoding ({draft_path.name} -> {target_path.name}, median/{runs}) ===", flush=True)
    target, tok_t, _ = load_model(target_path, quant="int4", quant_lm_head=target_lm_head, device="cuda")
    draft, tok_d, _ = load_model(draft_path, quant="int4", device="cuda")

    max_cache_len = 512
    t_compiled = InferenceEngine(target, cache_mode="static", max_cache_len=max_cache_len, compile_decode=True)
    t_compiled.warmup(prompt_len=32, decode_steps=4)

    adaptive_levels = (1, 2, 3, 5)
    warmup_levels = (1, 2, 3, 5, 7)
    spec = SpeculativeDecoder(
        draft_model=draft,
        target_model=target,
        max_cache_len=max_cache_len,
        draft_cache_mode="static",
        target_cache_mode="static",
        compile_draft=True,
        compile_target_verify=True,
        draft_tokenizer=tok_d,
        target_tokenizer=tok_t,
    )
    spec.warmup(prompt_len=32, gamma_levels=warmup_levels)

    rows = []
    for task_name, text in PROMPTS.items():
        prompt_ids = tok_t(text, return_tensors="pt").input_ids.to("cuda")
        comp_tps = statistics.median(t_compiled.generate(prompt_ids, max_new_tokens=128).decode_tps for _ in range(runs))

        for cfg_name, adaptive, init_g in [
            ("Fixed K=3", False, 3),
            ("Fixed K=5", False, 5),
            ("Fixed K=7", False, 7),
            ("Adaptive (1,2,3,5)", True, 3),
        ]:
            s_runs = [
                spec.generate(
                    prompt_ids,
                    max_new_tokens=128,
                    gamma=init_g,
                    temperature=0.0,
                    adaptive_gamma=adaptive,
                    gamma_levels=adaptive_levels,
                )
                for _ in range(runs)
            ]
            tps = statistics.median(r.decode_tps for r in s_runs)
            row = {
                "task": task_name,
                "strategy": cfg_name,
                "target_compiled_tps": round(comp_tps, 1),
                "spec_tps": round(tps, 1),
                "speedup_vs_compiled": round(tps / comp_tps, 2),
                "alpha_pct": round(statistics.median(r.acceptance_rate * 100.0 for r in s_runs), 1),
                "avg_gamma": round(statistics.median(r.avg_gamma for r in s_runs), 2),
                "tok_per_round": round(statistics.median(r.mean_tokens_per_round for r in s_runs), 2),
            }
            rows.append(row)
            print(
                f"  [{task_name:18s} | {cfg_name:18s}] Target={row['target_compiled_tps']:5.1f} -> "
                f"Spec={row['spec_tps']:5.1f} tok/s ({row['speedup_vs_compiled']:.2f}x) | "
                f"avg_K={row['avg_gamma']:.2f} | alpha={row['alpha_pct']:4.1f}%",
                flush=True,
            )

    print("\n=== Strategy Summary Across 3 Tasks (Peak / Mean / Min tok/s) ===")
    for strat in ("Fixed K=3", "Fixed K=5", "Fixed K=7", "Adaptive (1,2,3,5)"):
        sub = [r for r in rows if r["strategy"] == strat]
        speeds = [r["spec_tps"] for r in sub]
        spds = [r["speedup_vs_compiled"] for r in sub]
        print(
            f"  {strat:18s} -> Mean={sum(speeds)/len(speeds):5.1f} tok/s (Peak={max(speeds):5.1f}, Min={min(speeds):5.1f}) | "
            f"Mean Speedup={sum(spds)/len(spds):.2f}x"
        )

    del spec, t_compiled, draft, target
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    models = PROJECT_ROOT / "models"
    kv_rows = bench_static_vs_dynamic_int8_kv(models / "Qwen2.5-7B-Instruct", quant_lm_head="int4", runs=3)
    adap_rows_7b = bench_adaptive_speculative(
        models / "Qwen2.5-0.5B-Instruct", models / "Qwen2.5-7B-Instruct", target_lm_head="int4", runs=3
    )
    out = PROJECT_ROOT / "reports" / "stage4_bench.json"
    out.write_text(
        json.dumps({"static_int8_kv_7b": kv_rows, "adaptive_spec_7b": adap_rows_7b}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved JSON -> {out}")


if __name__ == "__main__":
    main()
