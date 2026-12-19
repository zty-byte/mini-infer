"""Stage 3 验收测试：流式 meta 加载器逐 bit 对齐 + KV 回滚校验 + StaticCache/torch.compile 提速与数值验证。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache

from mini_infer.engine import InferenceEngine, get_cache_seq_len, rollback_cache
from mini_infer.loader import load_model

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"


@torch.inference_mode()
def test_streaming_loader_exact_bf16():
    print("[Test 1] 流式 meta 加载器 BF16 与 HF 官方 from_pretrained 逐 bit 数值对齐...")
    m_hf = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16).to("cuda").eval()
    m_stream, tok, stats = load_model(MODEL_05B, quant="bf16", device="cuda")

    ids = tok("Explain KV cache rollback in speculative decoding:", return_tensors="pt").input_ids.to("cuda")
    logits_hf = m_hf(ids).logits
    logits_st = m_stream(ids).logits
    max_diff = (logits_hf - logits_st).abs().max().item()
    print(f"  load_time={stats.load_time_s:.2f}s, weight={stats.weight_mib:.2f} MiB, logits max_diff={max_diff:.6f}")
    assert max_diff == 0.0, f"BF16 流式加载应与官方完全一致，但 max_diff={max_diff}"
    del m_hf, m_stream
    torch.cuda.empty_cache()
    print("  ✅ Test 1 通过！\n")


@torch.inference_mode()
def test_cache_rollback_both_modes():
    print("[Test 2] DynamicCache 与 StaticCache 精确回滚校验（投机采样核心基石）...")
    model, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda")
    prompt = tok("The quick brown fox jumps over", return_tensors="pt").input_ids.to("cuda")
    p_len = prompt.shape[1]

    for mode in ("dynamic", "static"):
        cache = StaticCache(config=model.config, max_cache_len=128) if mode == "static" else DynamicCache()
        pos0 = torch.arange(p_len, device="cuda")
        out = model(input_ids=prompt, cache_position=pos0, cache=cache, use_cache=True)
        t1 = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_t = t1
        saved_logits_step1 = None
        for step in range(3):
            pos = torch.tensor([p_len + step], device="cuda")
            o = model(input_ids=cur_t, cache_position=pos, cache=cache, use_cache=True)
            if step == 0:
                saved_logits_step1 = o.logits[:, -1, :].clone()
            cur_t = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        assert get_cache_seq_len(cache) == p_len + 3

        rollback_cache(cache, p_len)
        assert get_cache_seq_len(cache) == p_len
        pos_replay = torch.tensor([p_len], device="cuda")
        o_replay = model(input_ids=t1, cache_position=pos_replay, cache=cache, use_cache=True)
        diff = (o_replay.logits[:, -1, :] - saved_logits_step1).abs().max().item()
        print(f"  cache_mode={mode:7s} -> 回滚后重放 logits max_diff = {diff:.6f}")
        assert diff == 0.0, f"{mode} 回滚重放数值不一致: {diff}"

    del model
    torch.cuda.empty_cache()
    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def test_compile_breaks_launch_wall():
    print("[Test 3] Qwen2.5-0.5B 打破调度墙测试（Dynamic Eager vs Static Eager vs Static + torch.compile）...")
    model, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda")
    prompt = tok(
        "Write a concise technical explanation of how speculative decoding accelerates LLM inference:",
        return_tensors="pt",
    ).input_ids.to("cuda")

    results = {}
    engines = {}
    for label, mode, comp in [
        ("Dynamic Eager", "dynamic", False),
        ("Static Eager", "static", False),
        ("Static + Compile", "static", True),
    ]:
        eng = InferenceEngine(model, cache_mode=mode, max_cache_len=512, compile_decode=comp)
        eng.warmup(prompt_len=prompt.shape[1], decode_steps=4)
        _ = eng.generate(prompt, max_new_tokens=32)
        res = eng.generate(prompt, max_new_tokens=128)
        results[label] = res
        engines[label] = eng
        print(
            f"  {label:17s} -> TTFT={res.ttft_ms:5.2f} ms | "
            f"TPOT={res.tpot_ms:5.2f} ms/tok ({res.decode_tps:6.1f} tok/s) | Peak={res.peak_vram_mib:.1f} MiB"
        )

    # 校验 teacher-forced 逐 step logits 误差（排除自回归 tie-break 级联放大）
    e_sta, e_cmp = engines["Static Eager"], engines["Static + Compile"]
    c_sta, c_cmp = e_sta.new_cache(), e_cmp.new_cache()
    _ = e_sta.prefill(prompt, c_sta)
    _ = e_cmp.prefill(prompt, c_cmp)
    max_step_diff = 0.0
    pos = prompt.shape[1]
    for step in range(16):
        tid = torch.tensor([[results["Static Eager"].token_ids[step]]], dtype=torch.long, device="cuda")
        ls = e_sta.decode_one(tid, pos + step, c_sta)
        lc = e_cmp.decode_one(tid, pos + step, c_cmp)
        max_step_diff = max(max_step_diff, (ls - lc).abs().max().item())

    base_tps = results["Dynamic Eager"].decode_tps
    comp_tps = results["Static + Compile"].decode_tps
    print(f"  编译+静态缓存提速比            : {comp_tps / base_tps:.2f}x")
    print(f"  Static vs Compiled 16步最大误差: {max_step_diff:.4f} (BF16 融合正常容差 < 0.5)")
    assert comp_tps > base_tps * 2.0, f"预期编译提速 >2.0x，实测 {comp_tps / base_tps:.2f}x"
    assert max_step_diff < 0.5, f"编译融合 logits 误差过大: {max_step_diff:.4f}"
    print("  ✅ Test 3 通过！\n")


if __name__ == "__main__":
    test_streaming_loader_exact_bf16()
    test_cache_rollback_both_modes()
    test_compile_breaks_launch_wall()
