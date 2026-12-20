import argparse
import statistics
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def measure_gpu_bandwidth_gbps(size_mb: int = 256, iters: int = 100) -> float:
    """用设备内大块显存拷贝实测显卡真实带宽上限（GB/s，十进制 1e9）。"""
    numel = (size_mb * 1024 * 1024) // 4  # float32 = 4 bytes
    src = torch.empty(numel, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)

    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize()

    elapsed_s = start.elapsed_time(end) * 1e-3
    # 一次 copy_ = 读 src + 写 dst，搬运 2 倍张量大小
    bytes_moved = 2 * src.numel() * src.element_size() * iters
    del src, dst
    torch.cuda.empty_cache()
    return bytes_moved / elapsed_s / 1e9


def get_kv_cache_bytes(past_kv) -> int:
    """兼容不同版本 transformers 的 DynamicCache / tuple 结构，统计 KV Cache 真实字节数。"""
    if past_kv is None:
        return 0
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        tensors = list(past_kv.key_cache) + list(past_kv.value_cache)
    elif hasattr(past_kv, "layers"):
        tensors = []
        for layer in past_kv.layers:
            if getattr(layer, "keys", None) is not None:
                tensors.append(layer.keys)
            if getattr(layer, "values", None) is not None:
                tensors.append(layer.values)
    else:
        tensors = [t for layer in past_kv for t in layer]
    return sum(t.numel() * t.element_size() for t in tensors)


@torch.inference_mode()
def run_once(model, prompt_ids: torch.Tensor, gen_len: int):
    """手动 Prefill + Decode 贪心生成，拆开测量 TTFT 与 TPOT。"""
    if gen_len < 2:
        raise ValueError(f"Baseline decode benchmark requires gen_len >= 2, got {gen_len}")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)

    # 1. Prefill：吞下整段 prompt，产出第 1 个新 token
    e0.record()
    out = model(input_ids=prompt_ids, use_cache=True)
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_kv = out.past_key_values
    e1.record()

    generated = [next_token]

    # 2. Decode：每步只喂 1 个新 token + past_kv
    for _ in range(gen_len - 1):
        out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_kv = out.past_key_values
        generated.append(next_token)
    e2.record()
    torch.cuda.synchronize()

    ttft_ms = e0.elapsed_time(e1)
    decode_ms = e1.elapsed_time(e2)
    tpot_ms = decode_ms / max(gen_len - 1, 1)
    kv_bytes_end = get_kv_cache_bytes(past_kv)
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    gen_ids = torch.cat(generated, dim=1)[0].tolist()

    del past_kv, out
    return ttft_ms, tpot_ms, kv_bytes_end, peak_mib, gen_ids


def build_prompt_ids(tokenizer, prompt_len: int) -> torch.Tensor:
    base = (
        "Large language model inference on an 8GB GPU is constrained by "
        "memory capacity and memory bandwidth. Explain how quantization works: "
    )
    ids = tokenizer.encode(base, add_special_tokens=False)
    while len(ids) < prompt_len:
        ids = ids + ids
    return torch.tensor([ids[:prompt_len]], dtype=torch.long, device="cuda")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="本地模型目录或 HF repo")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.gen_len < 2:
        parser.error("--gen-len must be >= 2 for decode throughput benchmarking")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_bw_gbps = measure_gpu_bandwidth_gbps()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16
    ).to("cuda").eval()

    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    weight_mib = weight_bytes / (1024 ** 2)
    attn_impl = getattr(model.config, "_attn_implementation", "unknown")

    prompt_ids = build_prompt_ids(tokenizer, args.prompt_len)

    # Warmup
    for _ in range(args.warmup):
        run_once(model, prompt_ids, min(args.gen_len, 16))

    # 正式多次测量取中位数
    ttfts, tpots, peaks = [], [], []
    kv_bytes_end = 0
    gen_ids = []
    for _ in range(args.runs):
        ttft_ms, tpot_ms, kv_bytes_end, peak_mib, gen_ids = run_once(
            model, prompt_ids, args.gen_len
        )
        ttfts.append(ttft_ms)
        tpots.append(tpot_ms)
        peaks.append(peak_mib)

    med_ttft = statistics.median(ttfts)
    med_tpot = statistics.median(tpots)
    med_peak = statistics.median(peaks)
    decode_tps = 1000.0 / med_tpot

    # Decode 阶段平均每步读取：全部模型权重 + 平均长度的 KV Cache
    total_kv_len = args.prompt_len + args.gen_len - 1
    avg_kv_len = args.prompt_len + (args.gen_len - 1) / 2.0
    avg_kv_bytes = kv_bytes_end * (avg_kv_len / total_kv_len) if total_kv_len > 0 else 0.0
    eff_bw_gbps = (weight_bytes + avg_kv_bytes) / (med_tpot * 1e-3) / 1e9
    mbu_pct = (eff_bw_gbps / gpu_bw_gbps) * 100.0

    print(f"=== Baseline Inference Report ===")
    print(f"GPU                 : {gpu_name}")
    print(f"GPU 実测带宽上限     : {gpu_bw_gbps:.1f} GB/s")
    print(f"Model               : {args.model} (BF16, attn={attn_impl})")
    print(f"Prompt / Gen Len    : {args.prompt_len} / {args.gen_len}")
    print(f"---------------------------------")
    print(f"TTFT (median)       : {med_ttft:.2f} ms")
    print(f"TPOT (median)       : {med_tpot:.2f} ms/tok  ({decode_tps:.1f} tok/s)")
    print(f"Weights VRAM        : {weight_mib:.2f} MiB")
    print(f"KV Cache VRAM (end) : {kv_bytes_end / (1024 ** 2):.2f} MiB")
    print(f"Peak VRAM (median)  : {med_peak:.2f} MiB")
    print(f"Effective Decode BW : {eff_bw_gbps:.1f} GB/s  (MBU = {mbu_pct:.1f}%)")
    print(f"---------------------------------")
    print(f"Sample output       : {tokenizer.decode(gen_ids[:40], skip_special_tokens=True)!r}")


if __name__ == "__main__":
    main()