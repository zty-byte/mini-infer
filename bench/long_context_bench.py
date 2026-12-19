"""长上下文 8 GB 显存对比基准：
实证验证“短上下文 vs 长上下文（512 ~ 16384）”的瓶颈迁移：
对比 1) 朴素一次性 Prefill + BF16 KV
     2) Chunked Prefill (chunk=512，跳过中间 token lm_head) + BF16 KV
     3) Chunked Prefill (chunk=512) + INT8 KV Cache
记录不同上下文长度下的峰值显存、KV 显存、TTFT、Decode 吞吐以及 OOM 临界点。
"""
import argparse
import gc
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import DynamicCache

from mini_infer.engine import get_kv_cache_bytes
from mini_infer.kv_cache import Int8KVCache
from mini_infer.loader import load_model


@dataclass
class LongCtxRow:
    seq_len: int
    mode: str
    status: str
    kv_mib: float
    peak_vram_mib: float
    ttft_ms: float
    decode_tps: float
    top1_match: bool


@torch.inference_mode()
def run_prefill_and_decode(
    model,
    prompt_ids: torch.Tensor,
    mode: str,
    chunk_size: int = 512,
    gen_len: int = 16,
) -> tuple[float, float, float, float, int]:
    """mode: 'naive_bf16' | 'chunked_bf16' | 'chunked_int8'"""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cache = (
        Int8KVCache(model.config.num_hidden_layers)
        if mode == "chunked_int8"
        else DynamicCache()
    )
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)

    seq_len = prompt_ids.shape[1]
    e0.record()
    if mode == "naive_bf16":
        out = model(input_ids=prompt_ids, cache=cache, use_cache=True)
        logits = out.logits[:, -1, :]
        del out
    else:
        # Chunked Prefill：按 chunk_size 喂入 backbone，仅对最后一个 token 跑 lm_head！
        last_hidden = None
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk = prompt_ids[:, start:end]
            pos = torch.arange(start, end, dtype=torch.long, device=prompt_ids.device)
            base_out = model.model(
                input_ids=chunk, cache_position=pos, cache=cache, use_cache=True
            )
            last_hidden = base_out.last_hidden_state[:, -1:, :]
            del base_out
        logits = model.lm_head(last_hidden)[:, 0, :]
        del last_hidden

    next_tok = logits.argmax(dim=-1, keepdim=True)
    first_tok = next_tok.item()
    e1.record()

    for _ in range(gen_len - 1):
        out = model(input_ids=next_tok, cache=cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    e2.record()
    torch.cuda.synchronize()

    ttft_ms = e0.elapsed_time(e1)
    decode_ms = e1.elapsed_time(e2)
    decode_tps = ((gen_len - 1) / (decode_ms * 1e-3)) if decode_ms > 0 else 0.0
    kv_mib = get_kv_cache_bytes(cache) / (1024 ** 2)
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    del cache
    gc.collect()
    torch.cuda.empty_cache()
    return kv_mib, peak_mib, ttft_ms, decode_tps, first_tok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--quant", type=str, default="int4", choices=["bf16", "int4"])
    parser.add_argument("--quant-lm-head", type=str, default=None, choices=[None, "int8", "int4"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 4096, 8192, 16384])
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    # 限制在物理 8GB 显存内（禁用 WSL2/WDDM 静默溢写到慢速共享内存），确保真实反映 OOM 临界点
    torch.cuda.set_per_process_memory_fraction(0.95)
    model_name = Path(args.model).name
    model, tok, stats = load_model(
        args.model, quant=args.quant, quant_lm_head=args.quant_lm_head, device="cuda"
    )
    print(f"=== Long-Context Benchmark: {model_name} ({args.quant}, weight={stats.weight_mib:.1f} MiB) ===", flush=True)

    # 预热一次
    warm_ids = torch.ones((1, 64), dtype=torch.long, device="cuda")
    run_prefill_and_decode(model, warm_ids, "chunked_bf16", chunk_size=64, gen_len=4)

    base = (
        "Long context inference on 8GB consumer GPUs exposes two memory walls: "
        "prefill intermediate activations (especially logits over 150k vocab) and "
        "growing key-value caches. Chunked prefill and INT8 KV quantization address both. "
    )
    base_ids = tok.encode(base, add_special_tokens=False)

    rows: list[LongCtxRow] = []
    for seq_len in args.lengths:
        ids = base_ids * ((seq_len // len(base_ids)) + 2)
        prompt_ids = torch.tensor([ids[:seq_len]], dtype=torch.long, device="cuda")
        ref_tok = None
        for mode in ("naive_bf16", "chunked_bf16", "chunked_int8"):
            try:
                kv_mib, peak_mib, ttft_ms, dec_tps, first_tok = run_prefill_and_decode(
                    model, prompt_ids, mode, chunk_size=args.chunk_size, gen_len=16
                )
                if mode == "chunked_bf16" or (ref_tok is None and mode == "naive_bf16"):
                    ref_tok = first_tok
                row = LongCtxRow(
                    seq_len=seq_len,
                    mode=mode,
                    status="OK",
                    kv_mib=round(kv_mib, 1),
                    peak_vram_mib=round(peak_mib, 1),
                    ttft_ms=round(ttft_ms, 1),
                    decode_tps=round(dec_tps, 1),
                    top1_match=(first_tok == ref_tok),
                )
                print(
                    f"  S={seq_len:5d} | {mode:13s} -> OK  | KV={row.kv_mib:6.1f} MiB | "
                    f"Peak={row.peak_vram_mib:6.1f} MiB | TTFT={row.ttft_ms:7.1f} ms | "
                    f"Dec={row.decode_tps:5.1f} tok/s | top1_match={row.top1_match}",
                    flush=True,
                )
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                row = LongCtxRow(
                    seq_len=seq_len,
                    mode=mode,
                    status="OOM",
                    kv_mib=0.0,
                    peak_vram_mib=0.0,
                    ttft_ms=0.0,
                    decode_tps=0.0,
                    top1_match=False,
                )
                print(f"  S={seq_len:5d} | {mode:13s} -> OOM (>8GB)!", flush=True)
            rows.append(row)

    print("\n| 上下文长度 | 模式 | 状态 | KV 显存 (MiB) | 峰值显存 (MiB) | TTFT (ms) | Decode (tok/s) | 首词一致 |")
    print("|---:|---|:---:|---:|---:|---:|---:|:---:|")
    for r in rows:
        if r.status == "OOM":
            print(f"| {r.seq_len} | {r.mode} | **OOM** | — | >8151 | — | — | — |")
        else:
            print(
                f"| {r.seq_len} | {r.mode} | OK | {r.kv_mib:.1f} | **{r.peak_vram_mib:.1f}** | "
                f"{r.ttft_ms:.1f} | {r.decode_tps:.1f} | {'✅' if r.top1_match else '⚠️'} |"
            )

    out_path = Path(args.out_json) if args.out_json else (PROJECT_ROOT / "reports" / f"long_ctx_{model_name}_{args.quant}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"model": model_name, "quant": args.quant, "weight_mib": round(stats.weight_mib, 1), "rows": [asdict(r) for r in rows]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
